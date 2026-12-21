// b70-engine/tests/gdn_f16_state_gpu_test.cpp — isolated FP32 vs FP16 GDN SSM-state proof (#149).
//
// Microbenchmarks the public fused GDN step (shared/xe2_gdn_fused.hpp) with FP32 and deterministic
// FP16 SSM state at the production TP=2 single-slot geometry (S=128, H_k=8, H_v=16): decode M=1
// and MTP4 verify M=5. Also reports FP16 state quality (max abs / rel-L2 / cosine / final-state
// rel-L2), bit determinism, state bytes, and host-side snapshot copy + CRC time.
//
// Build (JIT; the engine itself is AOT G21):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/gdn_f16_state_gpu_test.cpp -o gdn_f16_state_gpu_test
// Run per card with ZE_AFFINITY_MASK=<card>; no prod service is stopped by this binary itself.
#include <sycl/sycl.hpp>
#include "xe2_gdn_fused.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

using namespace b70;
namespace gf = b70::gdn_fused;

namespace {

constexpr int kLayers = 30;     // Qwen4 recurrent layers per decode step
constexpr int kS = 128;
constexpr int kHk = 8;          // TP=2 local K heads
constexpr int kHv = 16;         // TP=2 local V heads
constexpr float kEps = 1e-6f;

template <class T>
struct Dev {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& qq, size_t nn) : q(&qq), n(nn) {
        p = sycl::malloc_device<T>(nn ? nn : 1, qq);
        if (!p) throw std::runtime_error("malloc_device failed");
    }
    ~Dev() { if (p) sycl::free(p, *q); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h, size_t off = 0) {
        q->memcpy(p + off, h.data(), h.size() * sizeof(T));
        q->wait_and_throw();
    }
    std::vector<T> down(size_t off = 0, size_t cnt = static_cast<size_t>(-1)) const {
        if (cnt == static_cast<size_t>(-1)) cnt = n - off;
        std::vector<T> h(cnt);
        q->memcpy(h.data(), p + off, cnt * sizeof(T));
        q->wait_and_throw();
        return h;
    }
    void fill_bytes(int v) { q->memset(p, v, n * sizeof(T)); q->wait_and_throw(); }
};

struct ErrStats {
    double max_abs = 0.0, rel_l2 = 0.0, cosine = 1.0, max_ref = 0.0;
    long long nonfinite = 0;
};

ErrStats diff_stats(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrStats s;
    double num = 0.0, den = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    const size_t n = std::min(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        const float a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) ++s.nonfinite;
        const double d = static_cast<double>(b) - static_cast<double>(a);
        s.max_abs = std::max(s.max_abs, std::abs(d));
        num += d * d;
        den += static_cast<double>(a) * static_cast<double>(a);
        dot += static_cast<double>(a) * static_cast<double>(b);
        nr += static_cast<double>(a) * static_cast<double>(a);
        ng += static_cast<double>(b) * static_cast<double>(b);
        s.max_ref = std::max(s.max_ref, std::abs(static_cast<double>(a)));
    }
    s.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    s.cosine = (nr > 0.0 && ng > 0.0) ? dot / std::sqrt(nr * ng) : 1.0;
    return s;
}

uint32_t fnv1a(const void* p, size_t bytes) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 16777619u;
    return h;
}

struct Geo {
    const char* name;
    int hf;
};

struct BenchFixture {
    int M = 1;
    int n_ssm = 1;
    Dev<float>* d_w = nullptr;
    std::vector<Dev<float>*> w, cs, nrm;
    std::vector<Dev<uint16_t>*> ss16;
    std::vector<Dev<float>*> ss32;
    Dev<float>* d_qkvz = nullptr;
    Dev<float>* d_g = nullptr;
    Dev<float>* d_beta = nullptr;
    Dev<float>* d_out = nullptr;
    Dev<int8_t>* d_sg = nullptr;
    Dev<uint32_t>* d_ctr = nullptr;
    gf::Plan plan;
    int in_stride = 0, conv_dim = 0, v_dim = 0;
    size_t conv_stride = 0, ssm_stride = 0;
    int conv_ring_n = 0, ssm_ring_n = 0;

    BenchFixture(sycl::queue& q, Geo geo, int M_, int ring_n, unsigned seed) : M(M_), n_ssm(ring_n) {
        plan = gf::Plan::make(kS, kHk, kHv, 0, geo.hf);
        if (!plan.fusable()) throw std::runtime_error("plan not fusable");
        const int qk_dim = kHk * kS;
        conv_dim = 2 * qk_dim + kHv * kS;
        v_dim = kHv * kS;
        in_stride = conv_dim + v_dim;
        conv_stride = static_cast<size_t>(conv_dim) * 3;
        ssm_stride = static_cast<size_t>(kHv) * kS * kS;
        conv_ring_n = ring_n > 1 ? ring_n : 0;
        ssm_ring_n = ring_n > 1 ? ring_n : 0;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        auto make_f = [&](size_t n, float sc) {
            std::vector<float> h(n);
            for (auto& x : h) x = nd(rng) * sc;
            return h;
        };
        d_qkvz = new Dev<float>(q, static_cast<size_t>(M) * in_stride);
        auto qh = make_f(static_cast<size_t>(M) * in_stride, 1.2f);
        d_qkvz->up(qh);
        d_g = new Dev<float>(q, static_cast<size_t>(M) * kHv);
        d_beta = new Dev<float>(q, static_cast<size_t>(M) * kHv);
        std::vector<float> gh(d_g->n), bh(d_beta->n);
        for (auto& x : gh) x = -0.2f - 1.5f * ud(rng);
        for (auto& x : bh) x = 0.05f + 0.9f * ud(rng);
        d_g->up(gh);
        d_beta->up(bh);
        d_out = new Dev<float>(q, static_cast<size_t>(M) * v_dim);
        d_sg = new Dev<int8_t>(q, static_cast<size_t>(kHv) * kS);
        std::vector<int8_t> sgh(d_sg->n);
        for (auto& x : sgh) x = (rng() & 1u) ? int8_t(1) : int8_t(-1);
        d_sg->up(sgh);
        d_ctr = new Dev<uint32_t>(q, plan.counters_needed(1));
        d_ctr->fill_bytes(0);
        for (int l = 0; l < kLayers; ++l) {
            w.push_back(new Dev<float>(q, static_cast<size_t>(conv_dim) * 4));
            w.back()->up(make_f(w.back()->n, 0.25f));
            cs.push_back(new Dev<float>(q, static_cast<size_t>(std::max(1, conv_ring_n)) * conv_stride));
            cs.back()->up(make_f(cs.back()->n, 0.5f));
            const size_t nst = static_cast<size_t>(std::max(1, ssm_ring_n)) * ssm_stride;
            ss32.push_back(new Dev<float>(q, nst));
            ss32.back()->up(make_f(nst, 0.05f));
            ss16.push_back(new Dev<uint16_t>(q, nst));
            std::vector<uint16_t> h16(nst);
            const auto src = ss32.back()->down();
            for (size_t i = 0; i < nst; ++i) h16[i] = gf::f32_to_f16_rne(src[i]);
            ss16.back()->up(h16);
            nrm.push_back(new Dev<float>(q, kS));
            auto nh = make_f(kS, 0.1f);
            for (auto& x : nh) x += 1.0f;
            nrm.back()->up(nh);
        }
    }
    ~BenchFixture() {
        delete d_qkvz; delete d_g; delete d_beta; delete d_out; delete d_sg; delete d_ctr;
        for (auto* p : w) delete p;
        for (auto* p : cs) delete p;
        for (auto* p : nrm) delete p;
        for (auto* p : ss32) delete p;
        for (auto* p : ss16) delete p;
    }

    void launch(sycl::queue& q, int l, bool f16) {
        const bool ring = ssm_ring_n > 1;
        gf::StepArgs a;
        a.qkvz_in = d_qkvz->p;
        a.in_row_stride = in_stride;
        a.conv_w = w[static_cast<size_t>(l)]->p;
        a.conv_state = cs[static_cast<size_t>(l)]->p;
        a.conv_snap_stride = conv_stride;
        a.conv_ring_n = conv_ring_n;
        a.conv_ring_active = 0;
        a.g = d_g->p;
        a.beta = d_beta->p;
        a.z_base = d_qkvz->p;
        a.z_row_stride = in_stride;
        a.z_col_offset = conv_dim;
        a.ssm_norm = nrm[static_cast<size_t>(l)]->p;
        a.ssm_snap_stride = ssm_stride;
        a.ssm_ring_n = ssm_ring_n;
        a.ssm_ring_active = 0;
        a.norm_out = d_out->p;
        a.xebit4_signs = d_sg->p;
        a.xebit4_sign_off = 0;
        a.M = M;
        a.eps = kEps;
        a.qk_arrive = d_ctr->p;
        a.qk_arrive_count = d_ctr->n;
        if (f16) {
            a.ssm_state_f16 = ss16[static_cast<size_t>(l)]->p;
            if (ring) a.ssm_ring_n = ssm_ring_n;  // ring mode writes slabs, no final_only_dst
            if (kS == 128) gf::launch_step_f16<128>(q, plan, a);
            else           gf::launch_step_f16<64>(q, plan, a);
        } else {
            a.ssm_state = ss32[static_cast<size_t>(l)]->p;
            (void)ring;
            if (kS == 128) gf::launch_step<128>(q, plan, a);
            else           gf::launch_step<64>(q, plan, a);
        }
    }
};

void run_quality(sycl::queue& q, Geo geo) {
    // One layer, T=64 successive steps, FP32 state vs FP16 state (same inputs/weights/initial state).
    const int T = 64;
    const unsigned seed = 20261221u + static_cast<unsigned>(geo.hf);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    const int qk_dim = kHk * kS, conv_dim = 2 * qk_dim + kHv * kS, v_dim = kHv * kS, in_stride = conv_dim + v_dim;
    const size_t conv_stride = static_cast<size_t>(conv_dim) * 3, ssm_stride = static_cast<size_t>(kHv) * kS * kS;
    const gf::Plan plan = gf::Plan::make(kS, kHk, kHv, 0, geo.hf);
    std::vector<float> w(static_cast<size_t>(conv_dim) * 4), nrm(kS), cs0(conv_stride), ss0(ssm_stride);
    for (auto& x : w) x = nd(rng) * 0.5f;
    for (auto& x : nrm) x = 1.0f + 0.2f * nd(rng);
    for (auto& x : cs0) x = nd(rng) * 1.5f;
    for (auto& x : ss0) x = 0.1f * nd(rng);
    Dev<float> d_w(q, w.size()), d_nrm(q, nrm.size()), d_cs(q, cs0.size());
    Dev<float> d_ss32(q, ss0.size());
    Dev<uint16_t> d_ss16(q, ss0.size());
    d_w.up(w); d_nrm.up(nrm); d_cs.up(cs0); d_ss32.up(ss0);
    std::vector<uint16_t> h16(ss0.size());
    for (size_t i = 0; i < ss0.size(); ++i) h16[i] = gf::f32_to_f16_rne(ss0[i]);
    d_ss16.up(h16);
    Dev<float> d_qkvz(q, in_stride), d_g(q, kHv), d_b(q, kHv), d_out(q, v_dim), d_out2(q, v_dim);
    Dev<uint32_t> d_ctr(q, plan.counters_needed(1));
    d_ctr.fill_bytes(0);
    Dev<int8_t> d_sg(q, static_cast<size_t>(kHv) * kS);
    std::vector<int8_t> sgh(d_sg.n);
    for (auto& x : sgh) x = (rng() & 1u) ? int8_t(1) : int8_t(-1);
    d_sg.up(sgh);
    // The two arms need independent conv state copies.
    Dev<float> d_cs32(q, cs0.size()), d_cs16(q, cs0.size());
    d_cs32.up(cs0); d_cs16.up(cs0);
    // Inputs for T steps are uploaded one step at a time; the kernel is launched in-order.
    auto make_step = [&]() {
        std::vector<float> qkvz(in_stride), g(kHv), b(kHv);
        for (auto& x : qkvz) x = nd(rng) * 1.2f;
        for (auto& x : g) x = -2.5f * ud(rng) - 0.01f;
        for (auto& x : b) x = ud(rng);
        return std::make_tuple(qkvz, g, b);
    };
    std::vector<float> out_ref(static_cast<size_t>(T) * v_dim), out_f16(static_cast<size_t>(T) * v_dim),
        out_f16_b(static_cast<size_t>(T) * v_dim);
    std::vector<std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>> steps;
    steps.reserve(T);
    for (int t = 0; t < T; ++t) steps.push_back(make_step());
    auto reset_arm = [&]() {
        d_ss32.up(ss0); d_ss16.up(h16);
        d_cs32.up(cs0); d_cs16.up(cs0);
        d_ctr.fill_bytes(0);
    };
    auto run_arm = [&](bool f16, Dev<float>& cs, std::vector<float>& out, std::vector<float>* out_b, bool second) {
        for (int t = 0; t < T; ++t) {
            const auto& [qkvz, g, b] = steps[static_cast<size_t>(t)];
            d_qkvz.up(qkvz); d_g.up(g); d_b.up(b);
            gf::StepArgs a;
            a.qkvz_in = d_qkvz.p; a.in_row_stride = in_stride; a.conv_w = d_w.p;
            a.conv_state = cs.p; a.conv_snap_stride = conv_stride;
            a.g = d_g.p; a.beta = d_b.p; a.z_base = d_qkvz.p; a.z_row_stride = in_stride;
            a.z_col_offset = conv_dim; a.ssm_norm = d_nrm.p; a.ssm_snap_stride = ssm_stride;
            a.norm_out = d_out.p; a.xebit4_signs = d_sg.p; a.xebit4_sign_off = 0;
            a.M = 1; a.eps = kEps; a.qk_arrive = d_ctr.p; a.qk_arrive_count = d_ctr.n;
            if (f16) {
                a.ssm_state_f16 = d_ss16.p;
                gf::launch_step_f16<128>(q, plan, a);
            } else {
                a.ssm_state = d_ss32.p;
                gf::launch_step<128>(q, plan, a);
            }
            q.wait_and_throw();
            std::vector<float> row = d_out.down();
            auto& dest = second ? *out_b : out;
            std::copy(row.begin(), row.end(), dest.begin() + static_cast<size_t>(t) * v_dim);
        }
    };
    reset_arm();
    run_arm(false, d_cs32, out_ref, nullptr, false);
    const auto st32 = d_ss32.down();
    reset_arm();
    run_arm(true, d_cs16, out_f16, nullptr, false);
    const auto st16h = d_ss16.down();
    reset_arm();
    run_arm(true, d_cs16, out_f16, &out_f16_b, true);
    std::vector<float> st16(st16h.size());
    for (size_t i = 0; i < st16h.size(); ++i) st16[i] = gf::f16_to_f32(st16h[i]);
    const ErrStats out_err = diff_stats(out_ref, out_f16);
    const ErrStats st_err = diff_stats(st32, st16);
    size_t det_bad = 0;
    for (size_t i = 0; i < out_f16.size(); ++i)
        if (std::memcmp(&out_f16[i], &out_f16_b[i], sizeof(float)) != 0) ++det_bad;
    std::printf("quality geo=%s T=%d out_max_abs=%.6f out_rel_l2=%.6f out_cos=%.8f state_max_abs=%.6f "
                "state_rel_l2=%.6f state_cos=%.8f nonfinite=%lld det_mismatch=%zu\n",
                geo.name, T, out_err.max_abs, out_err.rel_l2, out_err.cosine, st_err.max_abs,
                st_err.rel_l2, st_err.cosine, out_err.nonfinite + st_err.nonfinite, det_bad);
}

void run_bench(sycl::queue& q, Geo geo, int M, int ring_n, int iters) {
    BenchFixture fx(q, geo, M, ring_n, 7u + static_cast<unsigned>(M) * 31u + static_cast<unsigned>(geo.hf));
    auto timeit = [&](bool f16) {
        for (int l = 0; l < kLayers; ++l) fx.launch(q, l, f16);
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            for (int l = 0; l < kLayers; ++l) fx.launch(q, l, f16);
        q.wait_and_throw();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    const double a1 = timeit(false), b1 = timeit(true), b2 = timeit(true), a2 = timeit(false);
    const double A = 0.5 * (a1 + a2), B = 0.5 * (b1 + b2);
    // 30 layers x (1 read + 1 write) of the state; ring verify writes M slabs per layer (read 1).
    const double state_rw_bytes = 2.0 * kLayers * static_cast<double>(kHv) * kS * kS * 4.0;
    std::printf("bench geo=%s M=%d ring=%d iters=%d fp32_ms=%.4f fp16_ms=%.4f saved_ms=%.4f speedup=%.3fx "
                "fp32_tok_state_gbs=%.1f fp16_state_rw_gbs=%.1f [A %.4f/%.4f B %.4f/%.4f]\n",
                geo.name, M, ring_n, iters, A, B, A - B, A / B, state_rw_bytes / (A * 1e6),
                (state_rw_bytes * 0.5) / (B * 1e6), a1, a2, b1, b2);
    std::fflush(stdout);
}

void snapshot_copy_bench() {
    // Host-side snapshot copy + CRC proxy for one rank's SSM slab (30 layers x H_v x S x S).
    const size_t elems = static_cast<size_t>(kLayers) * kHv * kS * kS;
    const size_t bytes32 = elems * sizeof(float), bytes16 = elems * sizeof(uint16_t);
    std::vector<uint8_t> src(bytes32), dst(bytes32);
    for (size_t i = 0; i < bytes32; ++i) src[i] = static_cast<uint8_t>(i * 131u + 17u);
    auto time_block = [&](size_t bytes) {
        const int reps = 20;
        volatile uint32_t sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            std::memcpy(dst.data(), src.data(), bytes);
            sink ^= fnv1a(dst.data(), bytes);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        (void)sink;
        return ms;
    };
    const double ms32 = time_block(bytes32), ms16 = time_block(bytes16);
    std::printf("snapshot per_rank_ssm_bytes_fp32=%zu fp32_bytes=%zu fp16_bytes=%zu copy_crc_fp32_ms=%.4f "
                "copy_crc_fp16_ms=%.4f save_ms=%.4f save_pct=%.1f two_ranks_fp32=%zu two_ranks_fp16=%zu\n",
                elems, bytes32, bytes16, ms32, ms16, ms32 - ms16, 100.0 * (ms32 - ms16) / ms32,
                bytes32 * 2, bytes16 * 2);
}

} // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    snapshot_copy_bench();
    const Geo geos[] = {{"tp2-grouped", 2}, {"tp2-tiled", 0}};
    if (what == "all" || what == "quality") {
        for (const Geo& g : geos) run_quality(q, g);
    }
    if (what == "all" || what == "bench") {
        for (const Geo& g : geos) {
            run_bench(q, g, 1, 1, iters);
            run_bench(q, g, 5, 5, iters);   // production MTP4 verify geometry: 5 rows, 5-slab ring
        }
    }
    return 0;
}
