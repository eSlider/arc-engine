// gdn_conv1d_tiled_probe_gpu_test.cpp — isolated one-B580 probe of the Qwen4
// flat-prefill GDN conv1d + SiLU + L2-norm + split stage (issue #187, epic #101).
//
// Production TP=2 rank-local geometry: S=128, H_k=8, H_v=16, qk_dim=1024,
// v_dim=2048, conv_dim=4096, fused QKVZ row stride 6144. The public prefill
// kernel launches one 128-thread workgroup per (row, head), so every row
// reloads conv_w and the three history taps from global memory. The candidate
// keeps the same per-channel arithmetic, expression order, subgroup reductions
// and separate race-free conv-state tail, but tiles R consecutive rows in each
// workgroup: conv_w is loaded once per tile and the three causal taps stay in
// registers across rows.
//
// Build (AOT G21, host-only compile; no GPU needed until run):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/gdn_conv1d_tiled_probe_gpu_test.cpp -o /tmp/gdn_conv1d_tiled_probe
// Run with ZE_AFFINITY_MASK=<card>:
//   ./gdn_conv1d_tiled_probe [gate | bench [iters]]
#include "device.hpp"
#include "xe2_ops.hpp"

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
constexpr int kHk = 8;
constexpr int kHv = 16;
constexpr int kQkDim = kHk * kS;
constexpr int kVDim = kHv * kS;
constexpr int kConvDim = 2 * kQkDim + kVDim;
constexpr int kQkvzStride = kConvDim + kVDim;
constexpr int kHeadsTot = 2 * kHk + kHv;
constexpr float kEps = 1e-6f;

template <int R>
struct TiledConv1dSiluL2NormSplitKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = kS / SG;
    static constexpr int WG = kS;
    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    const float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int M;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int tile = static_cast<int>(it.get_group(0));
        const int h_tot = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const int c = h_tot * kS + tid;
        const int r0 = tile * R;
        const int rows = (M - r0 < R) ? (M - r0) : R;
        if (rows <= 0) return;

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const float* st = conv_state + static_cast<size_t>(c) * 3;
        float s0, s1, s2;
        if (r0 >= 3) {
            s0 = qkvz_in[static_cast<size_t>(r0 - 3) * in_row_stride + c];
            s1 = qkvz_in[static_cast<size_t>(r0 - 2) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(r0 - 1) * in_row_stride + c];
        } else if (r0 == 2) {
            s0 = st[2];
            s1 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(1) * in_row_stride + c];
        } else if (r0 == 1) {
            s0 = st[1];
            s1 = st[2];
            s2 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
        } else {
            s0 = st[0];
            s1 = st[1];
            s2 = st[2];
        }

        const bool is_q = (h_tot < kHk);
        const bool is_k = (!is_q) && (h_tot < 2 * kHk);
        const bool do_l2 = is_q || is_k;
        const int dst_col = is_q ? c : (is_k ? (c - kQkDim) : (c - 2 * kQkDim));

        for (int i = 0; i < rows; ++i) {
            const int m = r0 + i;
            const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
            const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));

            if (do_l2) {
                const int buf = i & 1;
                const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
                if (lane == 0) ssum[buf * NSG + sg_id] = sg_s;
                it.barrier(sycl::access::fence_space::local_space);
                const float v = (lane < NSG) ? ssum[buf * NSG + lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                act *= sycl::rsqrt(tot + eps);
                if (is_q) q_out[static_cast<size_t>(m) * kQkDim + dst_col] = act;
                else      k_out[static_cast<size_t>(m) * kQkDim + dst_col] = act;
            } else {
                v_out[static_cast<size_t>(m) * kVDim + dst_col] = act;
            }
        }
    }
};

template <int R>
inline void launch_conv1d_tiled(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, float eps
) {
    constexpr int WG = TiledConv1dSiluL2NormSplitKernel<R>::WG;
    constexpr int NSG = TiledConv1dSiluL2NormSplitKernel<R>::NSG;
    const int tiles = (M + R - 1) / R;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(2 * NSG, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tiles), static_cast<size_t>(kHeadsTot) * WG),
                              sycl::range<2>(1, WG)),
            TiledConv1dSiluL2NormSplitKernel<R>{
                qkvz_in, in_row_stride, conv_w, conv_state,
                q_out, k_out, v_out, M, eps, ssum
            }
        );
    }));
    constexpr int UWG = 256;
    const int uglob = ((kConvDim + UWG - 1) / UWG) * UWG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(uglob, UWG), [=](sycl::nd_item<1> it) {
        const int c = static_cast<int>(it.get_global_id(0));
        if (c >= kConvDim) return;
        float* st = conv_state + static_cast<size_t>(c) * 3;
        st[0] = qkvz_in[static_cast<size_t>(M - 3) * in_row_stride + c];
        st[1] = qkvz_in[static_cast<size_t>(M - 2) * in_row_stride + c];
        st[2] = qkvz_in[static_cast<size_t>(M - 1) * in_row_stride + c];
    }));
}

struct Bufs {
    sycl::queue& q;
    std::vector<void*> ptrs;
    void* alloc(size_t bytes, const void* src = nullptr) {
        void* p = sycl::malloc_device(bytes ? bytes : 1, q);
        if (!p) throw std::runtime_error("malloc_device failed");
        if (src) q.memcpy(p, src, bytes);
        ptrs.push_back(p);
        return p;
    }
    ~Bufs() { for (void* p : ptrs) sycl::free(p, q); }
};

struct Case {
    int M;
    Bufs b;
    sycl::queue& q;
    const float* x;
    const float* w;
    std::vector<float> hstate;
    float* st0;
    float* st1;
    float* q0; float* k0; float* v0;
    float* q1; float* k1; float* v1;

    Case(sycl::queue& qq, int M_, uint32_t seed, bool bad_values = false)
        : M(M_), b{qq}, q(qq) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dv(-3.0f, 3.0f);
        std::uniform_real_distribution<float> dw(-0.6f, 0.6f);
        std::uniform_real_distribution<float> ds(-1.0f, 1.0f);
        std::vector<float> hx(static_cast<size_t>(M) * kQkvzStride);
        for (auto& v : hx) v = dv(rng);
        if (bad_values) {
            hx[0] = 0.0f;
            hx[1] = -0.0f;
            hx[2] = 30.0f;
            hx[3] = -30.0f;
            hx[static_cast<size_t>(M / 2) * kQkvzStride + 5] = 0.0f;
        }
        std::vector<float> hw(static_cast<size_t>(kConvDim) * 4);
        for (auto& v : hw) v = dw(rng);
        hstate.resize(static_cast<size_t>(kConvDim) * 3);
        for (auto& v : hstate) v = ds(rng);
        x = static_cast<const float*>(b.alloc(hx.size() * 4, hx.data()));
        w = static_cast<const float*>(b.alloc(hw.size() * 4, hw.data()));
        st0 = static_cast<float*>(b.alloc(hstate.size() * 4, hstate.data()));
        st1 = static_cast<float*>(b.alloc(hstate.size() * 4, hstate.data()));
        const size_t qn = static_cast<size_t>(M) * kQkDim;
        const size_t vn = static_cast<size_t>(M) * kVDim;
        q0 = static_cast<float*>(b.alloc(qn * 4));
        k0 = static_cast<float*>(b.alloc(qn * 4));
        v0 = static_cast<float*>(b.alloc(vn * 4));
        q1 = static_cast<float*>(b.alloc(qn * 4));
        k1 = static_cast<float*>(b.alloc(qn * 4));
        v1 = static_cast<float*>(b.alloc(vn * 4));
    }

    void run_ref() {
        launch_conv1d_silu_l2norm_split_strided<kS>(
            q, x, kQkvzStride, w, st0, q0, k0, v0, M, kHk, kHv, kEps);
    }
    template <int R>
    void run_new(bool reset_state = false) {
        if (reset_state) q.memcpy(st1, hstate.data(), hstate.size() * 4);
        launch_conv1d_tiled<R>(q, x, kQkvzStride, w, st1, q1, k1, v1, M, kEps);
    }
    template <class T>
    std::vector<T> down(const T* p, size_t n) const {
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T));
        q.wait_and_throw();
        return h;
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

struct Diff {
    bool exact = true;
    int mismatches = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_d2 = 0.0, sum_r2 = 0.0;
};

Diff compare_bits(const std::vector<float>& ref, const std::vector<float>& got) {
    Diff d;
    if (ref.size() != got.size()) { d.exact = false; return d; }
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint32_t a = *reinterpret_cast<const uint32_t*>(&ref[i]);
        const uint32_t b = *reinterpret_cast<const uint32_t*>(&got[i]);
        if (a != b) {
            ++d.mismatches;
            d.exact = false;
            const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            d.max_abs = std::max(d.max_abs, diff);
            const double denom = std::max(1e-30, std::fabs(static_cast<double>(ref[i])));
            d.max_rel = std::max(d.max_rel, diff / denom);
        }
        const double dd = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        d.sum_d2 += dd * dd;
        d.sum_r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return d;
}

template <class T>
bool finite_all(const std::vector<T>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

int failures = 0;

template <int R>
void gate_case(sycl::queue& q, int M, uint32_t seed, bool bad_values = false) {
    Case c(q, M, seed, bad_values);
    c.run_ref();
    c.run_new<R>();
    q.wait_and_throw();
    const size_t qn = static_cast<size_t>(M) * kQkDim;
    const size_t vn = static_cast<size_t>(M) * kVDim;
    const size_t sn = static_cast<size_t>(kConvDim) * 3;
    auto rq = c.down(c.q0, qn), gq = c.down(c.q1, qn);
    auto rk = c.down(c.k0, qn), gk = c.down(c.k1, qn);
    auto rv = c.down(c.v0, vn), gv = c.down(c.v1, vn);
    auto rs = c.down(c.st0, sn), gs = c.down(c.st1, sn);
    const Diff dq = compare_bits(rq, gq), dk = compare_bits(rk, gk), dv = compare_bits(rv, gv);
    const Diff ds = compare_bits(rs, gs);
    const bool fin = finite_all(gq) && finite_all(gk) && finite_all(gv) && finite_all(gs);
    const bool exact = dq.exact && dk.exact && dv.exact && ds.exact;
    if (!exact) {
        auto dump = [&](const char* name, const std::vector<float>& ref, const std::vector<float>& got, int cols) {
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                    std::printf("  first %s diff m=%zu col=%zu ref=%.9g got=%.9g\n", name, i / cols, i % cols, ref[i], got[i]);
                    break;
                }
            }
        };
        dump("q", rq, gq, kQkDim);
        dump("k", rk, gk, kQkDim);
        dump("v", rv, gv, kVDim);
    }
    // Repeated-run determinism of the candidate from the same initial conv_state.
    c.run_new<R>(true);
    q.wait_and_throw();
    auto gq2 = c.down(c.q1, qn), gk2 = c.down(c.k1, qn), gv2 = c.down(c.v1, vn);
    const bool det = same_bits(gq, gq2) && same_bits(gk, gk2) && same_bits(gv, gv2);
    std::printf("GATE R=%d M=%d%s exact=%d state_exact=%d det=%d finite=%d "
                "q[mm=%d max_abs=%.3e] k[mm=%d] v[mm=%d] => %s\n",
                R, M, bad_values ? " bad" : "", dq.exact, ds.exact, det, fin,
                dq.mismatches, dq.max_abs, dk.mismatches, dv.mismatches,
                (exact && det && fin) ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!exact || !det || !fin) ++failures;
}

template <class F>
double time_calls(sycl::queue& q, int calls, F&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) fn();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(calls);
}

template <class FA, class FB>
void bench_pair(sycl::queue& q, const char* tag, FA&& a, FB&& b, int reps, int calls) {
    std::vector<double> va, vb;
    for (int r = 0; r < reps; ++r) {
        if ((r & 1) == 0) { va.push_back(time_calls(q, calls, a)); vb.push_back(time_calls(q, calls, b)); }
        else              { vb.push_back(time_calls(q, calls, b)); va.push_back(time_calls(q, calls, a)); }
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double ma = med(va), mb = med(vb);
    std::printf("BENCH %-22s old_us=%7.1f new_us=%7.1f gain=%+5.2f%% speedup=%5.3fx old=[", tag, ma, mb,
                100.0 * (ma - mb) / ma, ma / mb);
    for (size_t i = 0; i < va.size(); ++i) std::printf("%s%.1f", i ? " " : "", va[i]);
    std::printf("] new=[");
    for (size_t i = 0; i < vb.size(); ++i) std::printf("%s%.1f", i ? " " : "", vb[i]);
    std::printf("]\n");
    std::fflush(stdout);
}

bool gate(sycl::queue& q) {
    for (int M : {64, 2001, 2039, 2048, 2051, 4096}) {
        gate_case<4>(q, M, 187000u + static_cast<uint32_t>(M));
    }
    gate_case<4>(q, 2048, 187999u, true);
    gate_case<2>(q, 2048, 187002u);
    gate_case<8>(q, 2048, 187008u);
    return failures == 0;
}

void bench(sycl::queue& q, int iters) {
    const int reps = std::max(5, iters);
    const int calls = 8;
    for (int M : {2048, 4096}) {
        Case c(q, M, 187100u + static_cast<uint32_t>(M));
        c.run_ref();
        c.run_new<4>();
        q.wait_and_throw();
        bench_pair(q, (std::string("M=") + std::to_string(M) + " R=2").c_str(),
                   [&] { c.run_ref(); }, [&] { c.run_new<2>(); }, reps, calls);
        bench_pair(q, (std::string("M=") + std::to_string(M) + " R=4").c_str(),
                   [&] { c.run_ref(); }, [&] { c.run_new<4>(); }, reps, calls);
        bench_pair(q, (std::string("M=") + std::to_string(M) + " R=8").c_str(),
                   [&] { c.run_ref(); }, [&] { c.run_new<8>(); }, reps, calls);
        bench_pair(q, (std::string("M=") + std::to_string(M) + " R=16").c_str(),
                   [&] { c.run_ref(); }, [&] { c.run_new<16>(); }, reps, calls);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("[SKIP] no GPU\n"); return 0; }
        sycl::queue q(gpus[0], sycl::property::queue::in_order{});
        std::printf("device: %s\n", gpus[0].get_info<sycl::info::device::name>().c_str());
        std::printf("geometry: TP=2 rank-local S=%d Hk=%d Hv=%d conv_dim=%d stride=%d\n",
                    kS, kHk, kHv, kConvDim, kQkvzStride);
        const char* mode = argc > 1 ? argv[1] : "gate";
        if (std::strcmp(mode, "bench") == 0) {
            const int iters = argc > 2 ? std::max(1, std::atoi(argv[2])) : 9;
            bench(q, iters);
            std::printf("GDN CONV1D TILED PROBE BENCH DONE\n");
            return 0;
        }
        const bool ok = gate(q);
        std::printf(ok ? "ALL GDN CONV1D TILED PROBE GATES PASSED\n"
                       : "GDN CONV1D TILED PROBE GATE FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
}
