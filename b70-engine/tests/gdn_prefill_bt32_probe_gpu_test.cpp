// gdn_prefill_bt32_probe_gpu_test.cpp — isolated one-B580 probe of the single-launch
// BT=32 GDN prefill kernel prototype against public production WY XMX (issue #189,
// epic #101).
//
// Production TP=2 rank-local geometry: S=128, H_k=8, H_v=16, hv_offset=0,
// hf_v_per_k=2 (HF grouped layout), M=512/1024/1839/2048. Production balanced
// prefill with B70_GDN_WY_XMX=1 runs GdnWyPrepC64XmxKernel + GdnWyRecurC64XmxKernel
// (two launches per layer, BF16 XMX, 256 GRF, global/L2 scratch). The candidate
// (shared/gdn_prefill_fast.hpp) runs one work-group per v-head, BT=32, single-pass
// FP16 XMX DPAS, 128 GRF, 121,856 B SLM, zero global scratch.
//
// Build (AOT G21, host-only compile; no GPU needed until run):
//   source /opt/intel/oneapi/setvars.sh
//   eval "$(OCLOC_DIR=.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/gdn_prefill_bt32_probe_gpu_test.cpp -o /tmp/gdn_prefill_bt32_probe
// Run with ZE_AFFINITY_MASK=<card>:
//   ./gdn_prefill_bt32_probe [gate | bench [iters]]
#include "device.hpp"
#include "xe2_ops.hpp"
#include "gdn_prefill_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace b70;

namespace {

constexpr int kS = 128;
constexpr int kHk = 8;       // TP=2 local K heads
constexpr int kHv = 16;      // TP=2 local V heads
constexpr int kHvOff = 0;
constexpr int kHfPerK = 2;   // HF grouped: 2 V heads per K head
constexpr double kAccBound = 1e-3;

template <class T>
struct DevBuf {
    sycl::queue* q = nullptr;
    T* raw = nullptr;
    T* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(sycl::queue& qq, size_t nn) : q(&qq), n(nn) {
        raw = sycl::malloc_device<T>(nn + 16, qq);
        if (!raw) throw std::runtime_error("malloc_device failed");
        const uintptr_t a = (reinterpret_cast<uintptr_t>(raw) + 63u) & ~uintptr_t(63u);
        p = reinterpret_cast<T*>(a);
    }
    ~DevBuf() { if (raw) sycl::free(raw, *q); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void up(const std::vector<T>& h) {
        q->memcpy(p, h.data(), h.size() * sizeof(T));
        q->wait_and_throw();
    }
    std::vector<T> down(size_t cnt) const {
        std::vector<T> h(cnt);
        q->memcpy(h.data(), p, cnt * sizeof(T));
        q->wait_and_throw();
        return h;
    }
};

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / (den + 1e-20));
}

bool finite_all(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

uint64_t hash_f32(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    for (size_t i = 0; i < v.size() * 4; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Inputs {
    int M;
    std::vector<float> Q, K, V, g, beta, S0;
};

Inputs make_inputs(int M, uint32_t seed) {
    Inputs in;
    in.M = M;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto sym = [&]() { return 2.0f * u01(rng) - 1.0f; };
    in.Q.resize(static_cast<size_t>(M) * kHk * kS);
    in.K.resize(static_cast<size_t>(M) * kHk * kS);
    in.V.resize(static_cast<size_t>(M) * kHv * kS);
    in.g.resize(static_cast<size_t>(M) * kHv);
    in.beta.resize(static_cast<size_t>(M) * kHv);
    in.S0.resize(static_cast<size_t>(kHv) * kS * kS);
    for (auto& x : in.Q) x = sym();
    for (auto& x : in.K) x = sym();
    for (auto& x : in.V) x = 0.15f * sym();
    for (auto& x : in.g) x = -0.001f - 0.01f * std::fabs(sym());
    for (auto& x : in.beta) x = 0.05f + 0.9f * (0.5f * sym() + 0.5f);
    for (auto& x : in.S0) x = 0.05f * sym();
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < kHk; ++h) {
            float* qr = in.Q.data() + (static_cast<size_t>(m) * kHk + h) * kS;
            float* kr = in.K.data() + (static_cast<size_t>(m) * kHk + h) * kS;
            float qn = 0.0f, kn = 0.0f;
            for (int d = 0; d < kS; ++d) { qn += qr[d] * qr[d]; kn += kr[d] * kr[d]; }
            const float qi = 1.0f / std::sqrt(qn + 1e-12f);
            const float ki = 1.0f / std::sqrt(kn + 1e-12f);
            for (int d = 0; d < kS; ++d) { qr[d] *= qi; kr[d] *= ki; }
        }
    }
    return in;
}

struct DevCase {
    sycl::queue& q;
    Inputs in;
    DevBuf<float> Q, K, V, g, beta;
    DevBuf<float> S_exact_a, S_exact_b, O_exact_a, O_exact_b;
    DevBuf<float> S_wy, O_wy;
    DevBuf<float> S_cand_a, S_cand_b, O_cand_a, O_cand_b;
    const size_t state_n, out_n;

    DevCase(sycl::queue& qq, int M, uint32_t seed)
        : q(qq), in(make_inputs(M, seed)),
          Q(q, in.Q.size()), K(q, in.K.size()), V(q, in.V.size()),
          g(q, in.g.size()), beta(q, in.beta.size()),
          S_exact_a(q, in.S0.size()), S_exact_b(q, in.S0.size()),
          O_exact_a(q, static_cast<size_t>(M) * kHv * kS),
          O_exact_b(q, static_cast<size_t>(M) * kHv * kS),
          S_wy(q, in.S0.size()), O_wy(q, static_cast<size_t>(M) * kHv * kS),
          S_cand_a(q, in.S0.size()), S_cand_b(q, in.S0.size()),
          O_cand_a(q, static_cast<size_t>(M) * kHv * kS),
          O_cand_b(q, static_cast<size_t>(M) * kHv * kS),
          state_n(in.S0.size()), out_n(static_cast<size_t>(M) * kHv * kS) {
        Q.up(in.Q); K.up(in.K); V.up(in.V); g.up(in.g); beta.up(in.beta);
    }

    void reset_state() {
        S_exact_a.up(in.S0); S_exact_b.up(in.S0);
        S_wy.up(in.S0);
        S_cand_a.up(in.S0); S_cand_b.up(in.S0);
    }

    void run_exact(DevBuf<float>& S, DevBuf<float>& O) {
        launch_gdn_chunkwise_prefill_128(q, Q.p, K.p, V.p, g.p, beta.p, S.p, O.p,
                                         in.M, kHk, kHv, kHvOff, kHfPerK);
    }

    void run_wy(DevBuf<float>& S, DevBuf<float>& O) {
        launch_gdn_step_qwen4_wy_xmx_128(q, Q.p, K.p, V.p, g.p, beta.p, S.p, O.p,
                                         in.M, kHk, kHv, kHvOff, kHfPerK);
    }

    bool run_cand(DevBuf<float>& S, DevBuf<float>& O) {
        qwen4_gdn_fast::Args a;
        a.Q = Q.p; a.K = K.p; a.V = V.p; a.g = g.p; a.beta = beta.p;
        a.state = S.p; a.dst = S.p; a.out = O.p;
        a.M = in.M; a.H_k = kHk; a.H_v = kHv; a.hv_off = kHvOff; a.hf_v_per_k = kHfPerK;
        if (!qwen4_gdn_fast::applicable(q, a)) return false;
        qwen4_gdn_fast::submit(q, a);
        return true;
    }
};

int failures = 0;

// Sequential FP32 GDN reference: S <- exp(g) S; delta = beta (v - S_decayed k); S <- S + delta k^T.
void seq_gdn_ref(const Inputs& in, std::vector<float>& S, std::vector<float>& O) {
    for (int hv = 0; hv < kHv; ++hv) {
        const int hk = (kHvOff + hv) / kHfPerK % kHk;
        float* st = S.data() + static_cast<size_t>(hv) * kS * kS;
        for (int m = 0; m < in.M; ++m) {
            const float decay = std::exp(in.g[static_cast<size_t>(m) * kHv + hv]);
            const float bv = in.beta[static_cast<size_t>(m) * kHv + hv];
            const float* kp = in.K.data() + (static_cast<size_t>(m) * kHk + hk) * kS;
            const float* qp = in.Q.data() + (static_cast<size_t>(m) * kHk + hk) * kS;
            const float* vp = in.V.data() + (static_cast<size_t>(m) * kHv + hv) * kS;
            for (int v = 0; v < kS; ++v) {
                float* row = st + static_cast<size_t>(v) * kS;
                for (int k = 0; k < kS; ++k) row[k] *= decay;
                float pred = 0.0f;
                for (int k = 0; k < kS; ++k) pred += row[k] * kp[k];
                const float delta = (vp[v] - pred) * bv;
                float o = 0.0f;
                for (int k = 0; k < kS; ++k) {
                    row[k] += delta * kp[k];
                    o += row[k] * qp[k];
                }
                O[(static_cast<size_t>(m) * kHv + hv) * kS + v] = o * gdn_wy_q_scale;
            }
        }
    }
}

void gate_case(sycl::queue& q, int M, uint32_t seed) {
    DevCase c(q, M, seed);
    const size_t state_n = c.state_n, out_n = c.out_n;
    std::vector<float> S_seq = c.in.S0, O_seq(out_n);
    seq_gdn_ref(c.in, S_seq, O_seq);

    // Exact GDN control before the candidate; repeat after to prove path unchanged.
    c.reset_state();
    c.run_exact(c.S_exact_a, c.O_exact_a);
    q.wait_and_throw();
    auto S_ea = c.S_exact_a.down(state_n), O_ea = c.O_exact_a.down(out_n);
    // Production WY XMX path.
    c.run_wy(c.S_wy, c.O_wy);
    q.wait_and_throw();
    auto S_wy_dev = c.S_wy.down(state_n), O_wy_dev = c.O_wy.down(out_n);
    // Candidate, then repeat from the same initial state for determinism.
    const bool applicable = c.run_cand(c.S_cand_a, c.O_cand_a);
    q.wait_and_throw();
    auto S_ca = c.S_cand_a.down(state_n), O_ca = c.O_cand_a.down(out_n);
    c.S_cand_b.up(c.in.S0);
    c.run_cand(c.S_cand_b, c.O_cand_b);
    q.wait_and_throw();
    auto S_cb = c.S_cand_b.down(state_n), O_cb = c.O_cand_b.down(out_n);
    // Exact control after candidate.
    c.S_exact_b.up(c.in.S0);
    c.run_exact(c.S_exact_b, c.O_exact_b);
    q.wait_and_throw();
    auto S_eb = c.S_exact_b.down(state_n), O_eb = c.O_exact_b.down(out_n);

    const bool fin = finite_all(O_ca) && finite_all(S_ca) && finite_all(O_wy_dev) &&
                     finite_all(S_wy_dev) && finite_all(O_ea) && finite_all(S_ea);
    const double c_out = rel_l2(O_ca, O_seq), c_state = rel_l2(S_ca, S_seq);
    const double w_out = rel_l2(O_wy_dev, O_seq), w_state = rel_l2(S_wy_dev, S_seq);
    const double e_out = rel_l2(O_ea, O_seq), e_state = rel_l2(S_ea, S_seq);
    const double cw_out = rel_l2(O_ca, O_wy_dev), cw_state = rel_l2(S_ca, S_wy_dev);
    const bool det = same_bits(O_ca, O_cb) && same_bits(S_ca, S_cb);
    const bool exact_same = same_bits(O_ea, O_eb) && same_bits(S_ea, S_eb);
    const bool exact_ok = exact_same && e_out <= 1e-4 && e_state <= 1e-4;
    const bool acc_ok = c_out <= kAccBound && c_state <= kAccBound;
    const bool pass = applicable && fin && det && exact_ok && acc_ok;
    std::printf("GATE M=%d applicable=%d finite=%d det=%d acc=%d exact_ok=%d | "
                "cand-vs-seq out=%.3e state=%.3e | wy-vs-seq out=%.3e state=%.3e | "
                "cand-vs-wy out=%.3e state=%.3e | exact-vs-seq out=%.3e state=%.3e | "
                "exact_md5=%016llx %016llx | cand_md5=%016llx %016llx => %s\n",
                M, applicable, fin, det, acc_ok, exact_ok, c_out, c_state, w_out, w_state,
                cw_out, cw_state, e_out, e_state,
                static_cast<unsigned long long>(hash_f32(O_ea)),
                static_cast<unsigned long long>(hash_f32(S_ea)),
                static_cast<unsigned long long>(hash_f32(O_ca)),
                static_cast<unsigned long long>(hash_f32(S_ca)),
                pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!pass) ++failures;
}

template <class F>
double time_calls(sycl::queue& q, int calls, F&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) fn();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(calls);
}

void bench_case(sycl::queue& q, int M, uint32_t seed, int reps, int calls) {
    DevCase c(q, M, seed);
    c.reset_state();
    auto run_c = [&] { c.run_cand(c.S_cand_a, c.O_cand_a); };
    auto run_w = [&] { c.run_wy(c.S_wy, c.O_wy); };
    auto run_e = [&] { c.run_exact(c.S_exact_a, c.O_exact_a); };
    for (int i = 0; i < 3; ++i) { run_c(); run_w(); run_e(); }
    q.wait_and_throw();
    std::vector<double> vc, vw, ve;
    for (int r = 0; r < reps; ++r) {
        if ((r & 1) == 0) {
            vw.push_back(time_calls(q, calls, run_w));
            vc.push_back(time_calls(q, calls, run_c));
            ve.push_back(time_calls(q, calls, run_e));
        } else {
            ve.push_back(time_calls(q, calls, run_e));
            vc.push_back(time_calls(q, calls, run_c));
            vw.push_back(time_calls(q, calls, run_w));
        }
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double mw = med(vw), mc = med(vc), me = med(ve);
    std::printf("BENCH M=%d wy_us=%.1f cand_us=%.1f cand_gain_vs_wy=%+.2f%% speedup_vs_wy=%.3fx exact_us=%.1f\n",
                M, mw, mc, 100.0 * (mw - mc) / mw, mw / mc, me);
    std::printf("  wy=[");
    for (size_t i = 0; i < vw.size(); ++i) std::printf("%s%.1f", i ? " " : "", vw[i]);
    std::printf("] cand=[");
    for (size_t i = 0; i < vc.size(); ++i) std::printf("%s%.1f", i ? " " : "", vc[i]);
    std::printf("] exact=[");
    for (size_t i = 0; i < ve.size(); ++i) std::printf("%s%.1f", i ? " " : "", ve[i]);
    std::printf("]\n");
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("[SKIP] no GPU\n"); return 0; }
        sycl::queue q(gpus[0], sycl::property::queue::in_order{});
        std::printf("device: %s\n", gpus[0].get_info<sycl::info::device::name>().c_str());
        std::printf("geometry: TP=2 rank-local S=%d Hk=%d Hv=%d hv_off=%d hf_v_per_k=%d\n",
                    kS, kHk, kHv, kHvOff, kHfPerK);
        const char* mode = argc > 1 ? argv[1] : "gate";
        if (std::strcmp(mode, "bench") == 0) {
            const int iters = argc > 2 ? std::max(1, std::atoi(argv[2])) : 7;
            for (int M : {512, 1024, 1839, 2048}) {
                bench_case(q, M, 189100u + static_cast<uint32_t>(M), iters, 4);
            }
            std::printf("GDN PREFILL BT32 PROBE BENCH DONE\n");
            return 0;
        }
        for (int M : {512, 1024, 1839, 2048}) {
            gate_case(q, M, 189000u + static_cast<uint32_t>(M));
        }
        std::printf(failures == 0 ? "ALL GDN PREFILL BT32 PROBE GATES PASSED\n"
                                  : "GDN PREFILL BT32 PROBE GATE FAILED\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
}
