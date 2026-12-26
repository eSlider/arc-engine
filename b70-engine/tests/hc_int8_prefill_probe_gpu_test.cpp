// hc_int8_prefill_probe_gpu_test.cpp - isolated B580 probe: public B70_HC_TRAFFIC=1 HC chain
// (combine + down + up, Q8_0_P weights, FP32 residual) vs the opt-in INT8 Xn / INT8 SiLU(lo)
// prototype in shared/hc_int8_prefill.hpp. Reports finite outputs, deterministic repeat, accuracy
// (rel-L2 against the current path) and the isolated chain timing at M rows.
//
// Build (AOT G21):
//   eval "$(OCLOC_DIR=../arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/hc_int8_prefill_probe_gpu_test.cpp -o /tmp/hc_int8_prefill_probe
// Run (idle GPU only): /tmp/hc_int8_prefill_probe 0 2048 20
#include "device.hpp"
#include "xe2_ops.hpp"
#include "xe2_gemv.hpp"
#include "hc_int8_prefill.hpp"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace i8 = b70::hc_int8;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
}

static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if ((x & 0x7fffffffu) == 0) return static_cast<uint16_t>(sign);
    if (exp <= 0) { if (exp < -10) return static_cast<uint16_t>(sign); mant |= 0x800000u; return static_cast<uint16_t>(sign | (mant >> (14 - exp))); }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 1u : 0u));
    uint32_t m = mant + 0x1000u;
    if (m & 0x800000u) { m = 0; exp++; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (m >> 13));
}

static sycl::half host_half(float f) {
    uint16_t h = f2h(f);
    sycl::half out;
    std::memcpy(&out, &h, 2);
    return out;
}

static void make_q8p(std::vector<uint8_t>& W, int N, int K, uint32_t seed) {
    W.assign(static_cast<size_t>(N) * K + static_cast<size_t>(N) * (K / 32) * 2u, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> us(0.0008f, 0.0035f);
    for (int r = 0; r < N; ++r) {
        int8_t* q = reinterpret_cast<int8_t*>(W.data() + static_cast<size_t>(r) * K);
        for (int k = 0; k < K; ++k) q[k] = static_cast<int8_t>(qi(rng));
        sycl::half* d = reinterpret_cast<sycl::half*>(W.data() + static_cast<size_t>(N) * K) + static_cast<size_t>(r) * (K / 32);
        for (int b = 0; b < K / 32; ++b) d[b] = host_half(us(rng));
    }
}

struct Arm {
    float* res = nullptr;
    float* block = nullptr;
    float* inject = nullptr;
    float* norm = nullptr;
    float* cur = nullptr;
    float* inj_out = nullptr;
    float* lo_f32 = nullptr;
    float* inv = nullptr;
    float* xn_f32 = nullptr;
    void* xn_i8 = nullptr;
    void* lo_i8 = nullptr;
    sycl::half* packed = nullptr;
    const int8_t* signs = nullptr;
    uint8_t* W_down = nullptr;
    uint8_t* W_up = nullptr;
};

int main(int argc, char** argv) {
    int card = argc > 1 ? std::atoi(argv[1]) : 0;
    int M = argc > 2 ? std::atoi(argv[2]) : 2048;
    int reps = argc > 3 ? std::atoi(argv[3]) : 20;
    const char* mode = argc > 4 ? argv[4] : "both";
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("no Intel GPU\n"); return 2; }
        if (card < 0 || card >= static_cast<int>(gpus.size())) card = 0;
        b70::DeviceContext d(gpus.at(static_cast<size_t>(card)), card);
        auto& q = d.q;
        std::printf("dev=%s M=%d reps=%d\n", d.dev.get_info<sycl::info::device::name>().c_str(), M, reps);

        constexpr int HC = 4, E = 2048, LR = 256, HD = HC * E;
        const int mpad = ((M + 31) / 32) * 32;
        const int nblocks = HD / 32;
        const size_t res_n = static_cast<size_t>(M) * HD;
        const size_t block_n = static_cast<size_t>(M) * E;
        const size_t inj_n = static_cast<size_t>(M) * HC;
        const size_t wdown_bytes = static_cast<size_t>(LR + HC) * HD + static_cast<size_t>(LR + HC) * nblocks * 2u;
        const size_t wup_bytes = static_cast<size_t>(HD) * LR + static_cast<size_t>(HD) * (LR / 32) * 2u;
        const size_t xn_i8_bytes = static_cast<size_t>(M) * HD + static_cast<size_t>(M) * (HD / 128) * 4u;
        const size_t lo_i8_bytes = static_cast<size_t>(LR) * 4u * static_cast<size_t>(M);
        const size_t packed_bytes = static_cast<size_t>(mpad) * E * sizeof(sycl::half);

        std::vector<uint8_t> wd_h, wu_h;
        make_q8p(wd_h, LR + HC, HD, 0x191u);
        make_q8p(wu_h, HD, LR, 0x192u);

        std::mt19937 rng(0x26Au);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> res_h(res_n), block_h(block_n), inj_h(inj_n), norm_h(HD);
        for (auto& v : res_h) v = nd(rng);
        for (auto& v : block_h) v = nd(rng);
        for (auto& v : inj_h) v = nd(rng);
        for (auto& v : norm_h) v = 0.5f + 0.5f * std::fabs(nd(rng));
        std::vector<float> zeros_b(block_n, 0.0f);

        auto alloc = [&](size_t bytes) -> void* {
            void* p = sycl::malloc_device(static_cast<size_t>(bytes), q);
            if (!p) throw std::runtime_error("alloc failed");
            q.memset(p, 0, bytes);
            return p;
        };
        Arm a;
        a.W_down = static_cast<uint8_t*>(alloc(wdown_bytes));
        a.W_up = static_cast<uint8_t*>(alloc(wup_bytes));
        a.res = static_cast<float*>(alloc(res_n * sizeof(float)));
        a.block = static_cast<float*>(alloc(block_n * sizeof(float)));
        a.inject = static_cast<float*>(alloc(inj_n * sizeof(float)));
        a.norm = static_cast<float*>(alloc(HD * sizeof(float)));
        a.cur = static_cast<float*>(alloc(block_n * sizeof(float)));
        a.inj_out = static_cast<float*>(alloc(inj_n * sizeof(float)));
        a.lo_f32 = static_cast<float*>(alloc(static_cast<size_t>(M) * LR * sizeof(float)));
        a.inv = static_cast<float*>(alloc(static_cast<size_t>(mpad) * HC * sizeof(float)));
        a.xn_f32 = static_cast<float*>(alloc(res_n * sizeof(float)));
        a.xn_i8 = alloc(xn_i8_bytes);
        a.lo_i8 = alloc(lo_i8_bytes);
        a.packed = static_cast<sycl::half*>(alloc(packed_bytes));
        a.signs = b70::xebit4_scratch_pool().get_signs(q, 101, E);
        q.memcpy(a.W_down, wd_h.data(), wdown_bytes);
        q.memcpy(a.W_up, wu_h.data(), wup_bytes);
        q.memcpy(a.norm, norm_h.data(), norm_h.size() * sizeof(float));
        q.memcpy(a.inject, inj_h.data(), inj_h.size() * sizeof(float));
        q.memcpy(a.block, block_h.data(), block_h.size() * sizeof(float));
        q.memcpy(a.res, res_h.data(), res_h.size() * sizeof(float));
        q.wait();

        // Scratch P plane for the public traffic path (combine writes it, down reuses it, up reads P_lo).
        sycl::ext::oneapi::bfloat16* dP = nullptr;
        float* dSX = nullptr;
        const size_t p_elems = static_cast<size_t>(M) * HD;
        b70::xmx_scratch_pool().acquire(q, p_elems, 0, dP, dSX);
        sycl::half* p_fp16 = reinterpret_cast<sycl::half*>(dP);

        const bool dbg = std::getenv("HC_DEBUG") != nullptr;
        auto dbg_p = [&](const char* s) { if (dbg) { std::printf("  %s\n", s); std::fflush(stdout); } };
        auto run_public = [&]() {
            dbg_p("pub: combine");
            b70::launch_hc_post_combine_and_norm(q, a.res, a.block, a.inject, a.norm, a.xn_f32,
                                                 M, HC, E, 1e-6f, p_fp16, nullptr, 0,
                                                 nullptr, 0.0f, -1, true, a.inv, mpad);
            q.wait_and_throw();
            dbg_p("pub: down");
            b70::launch_hc_down_inject_silu_xmx(q, b70::GGML_Q8_0_P, a.W_down, a.xn_f32,
                                                a.lo_f32, a.inj_out, LR, HC, HD, M,
                                                /*reuse_p=*/true, /*emit_up_p1=*/true, true);
            q.wait_and_throw();
            dbg_p("pub: up");
            bool ok = b70::try_launch_esimd_xmx_hc_up_pre_mean_fwht(
                q, b70::GGML_Q8_0_P, a.W_up, nullptr, a.cur, E, LR, M, 101,
                a.res, a.norm, a.inv, mpad);
            if (!ok) throw std::runtime_error("public up launch rejected shape");
            q.wait_and_throw();
        };
        auto run_int8 = [&]() {
            dbg_p("i8: combine");
            i8::launch_combine_norm(q, a.res, a.block, a.inject, a.norm, a.xn_i8, M, 1e-6f);
            q.wait_and_throw();
            dbg_p("i8: down");
            i8::launch_down(q, a.W_down, a.xn_i8, a.lo_i8, a.inj_out, M);
            q.wait_and_throw();
            dbg_p("i8: up");
            i8::launch_up<true>(q, a.W_up, a.lo_i8, a.xn_i8, a.signs, a.cur, a.packed, M, mpad);
            q.wait_and_throw();
        };
        if (!std::strcmp(mode, "public_only")) {
            std::printf("checkpoint: public_only\n"); std::fflush(stdout);
            run_public();
            std::printf("checkpoint: public_only ok\n");
            return 0;
        }
        if (!std::strcmp(mode, "int8_only")) {
            std::printf("checkpoint: int8_only\n"); std::fflush(stdout);
            run_int8();
            std::printf("checkpoint: int8_only ok\n");
            return 0;
        }

        // Accuracy: one run of each arm from the same residual.
        std::printf("checkpoint: run_public\n"); std::fflush(stdout);
        run_public();
        q.wait();
        std::vector<float> cur_pub(block_n), inj_pub(inj_n), packed_pub(static_cast<size_t>(mpad) * E);
        q.memcpy(cur_pub.data(), a.cur, cur_pub.size() * sizeof(float));
        q.memcpy(inj_pub.data(), a.inj_out, inj_pub.size() * sizeof(float));
        sycl::half* prot = b70::xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * E);
        q.memcpy(packed_pub.data(), prot, packed_pub.size() * sizeof(sycl::half));
        q.memcpy(a.res, res_h.data(), res_h.size() * sizeof(float));
        q.wait();
        std::printf("checkpoint: run_int8\n"); std::fflush(stdout);
        run_int8();
        q.wait();
        std::vector<float> cur_i8(block_n), inj_i8(inj_n), packed_i8(static_cast<size_t>(mpad) * E);
        q.memcpy(cur_i8.data(), a.cur, cur_i8.size() * sizeof(float));
        q.memcpy(inj_i8.data(), a.inj_out, inj_i8.size() * sizeof(float));
        q.memcpy(packed_i8.data(), a.packed, packed_i8.size() * sizeof(sycl::half));
        q.wait();

        auto rel_l2 = [](const std::vector<float>& x, const std::vector<float>& y, double* worst_row, int row_len) {
            double num = 0.0, den = 0.0, wo = 0.0;
            for (size_t i = 0; i < x.size(); ++i) {
                double a = x[i], b = y[i];
                if (!std::isfinite(b)) return std::numeric_limits<double>::quiet_NaN();
                double dd = a - b;
                num += dd * dd; den += b * b;
            }
            if (worst_row && row_len > 0) {
                for (size_t r = 0; r < x.size(); r += static_cast<size_t>(row_len)) {
                    double rn = 0.0, rd = 0.0;
                    for (int j = 0; j < row_len && r + j < x.size(); ++j) {
                        double dd = static_cast<double>(x[r + j]) - static_cast<double>(y[r + j]);
                        rn += dd * dd; rd += static_cast<double>(y[r + j]) * static_cast<double>(y[r + j]);
                    }
                    wo = std::max(wo, std::sqrt(rn / std::max(rd, 1e-300)));
                }
                *worst_row = wo;
            }
            return std::sqrt(num / std::max(den, 1e-300));
        };
        double worst_cur = 0.0, worst_inj = 0.0, worst_pack = 0.0;
        double cur_r = rel_l2(cur_i8, cur_pub, &worst_cur, E);
        double inj_r = rel_l2(inj_i8, inj_pub, &worst_inj, HC);
        std::vector<float> pf_i8(packed_i8.size()), pf_pub(packed_pub.size());
        auto h2f = [](sycl::half h) { float f; uint16_t u; std::memcpy(&u, &h, 2); memcpy(&f, &u, 2); return f; };
        for (size_t i = 0; i < packed_i8.size(); ++i) { pf_i8[i] = static_cast<float>(packed_i8[i]); pf_pub[i] = static_cast<float>(packed_pub[i]); }
        (void)h2f;
        double pack_r = rel_l2(pf_i8, pf_pub, &worst_pack, E);
        bool finite = std::isfinite(cur_r) && std::isfinite(inj_r) && std::isfinite(pack_r);
        std::printf("accuracy int8-vs-public: cur_relL2=%.4f%% worst_row=%.4f%% inj_relL2=%.4f%% packed=%.4f%% finite=%d\n",
                    100.0 * cur_r, 100.0 * worst_cur, 100.0 * inj_r, 100.0 * pack_r, finite ? 1 : 0);
        check(finite, "finite outputs");
        check(cur_r <= 5e-4 && inj_r <= 5e-4 && pack_r <= 5e-4, "cur/inject/P_rot rel-L2 <= 5e-4 near-lossless bound");

        // Determinism: repeat int8 chain and compare bit-exact.
        q.memcpy(a.res, res_h.data(), res_h.size() * sizeof(float));
        q.wait();
        run_int8(); q.wait();
        std::vector<float> cur_b(block_n);
        q.memcpy(cur_b.data(), a.cur, cur_b.size() * sizeof(float));
        q.wait();
        bool exact = std::memcmp(cur_b.data(), cur_i8.data(), cur_b.size() * sizeof(float)) == 0;
        check(exact, "int8 chain repeat bit-identical");

        // Timing with zero block so the residual does not drift across iterations.
        q.memcpy(a.block, zeros_b.data(), zeros_b.size() * sizeof(float));
        q.memcpy(a.res, res_h.data(), res_h.size() * sizeof(float));
        q.wait();
        auto median_ms = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto time_arm = [&](const char* name, auto&& fn) {
            for (int i = 0; i < 3; ++i) { fn(); q.wait(); }
            std::vector<double> ms;
            for (int i = 0; i < reps; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                fn();
                q.wait();
                auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            double med = median_ms(ms);
            std::printf("time %-8s median=%.4f ms  min=%.4f ms  max=%.4f ms\n", name, med, ms.front(), ms.back());
            return med;
        };
        // Avoid data drift: combine adds block * g, block is zero.
        double pub_ms = time_arm("public", run_public);
        // reset residual not needed (zero block leaves res bit-identical; norm/inv unchanged)
        double i8_ms = time_arm("int8", run_int8);
        double gain = (pub_ms - i8_ms) / pub_ms * 100.0;
        std::printf("RESULT public=%.4f ms int8=%.4f ms gain=%.2f%% (>=5%% gate %s)\n",
                    pub_ms, i8_ms, gain, gain >= 5.0 ? "PASS" : "FAIL");
        if (failures) { std::printf("HARNESS FAILURES=%d\n", failures); return 1; }
        std::printf("HARNESS OK\n");
        return gain >= 5.0 ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
