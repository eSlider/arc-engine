// hc_traffic_fwht_gpu_test.cpp — GPU parity test for B70_HC_TRAFFIC's recompute-Xn hc_up path.
//
// Runs EsimdXmxHcUpPreMeanFwhtKernel with zero Q8_0_P up weights (gate == 0 -> sigmoid 0.5),
// so CurOut = 0.125 * sum_s Xn[s, e] and P_rot = FWHT128(CurOut). Compares:
//   - XN_MODE=1 (residual Res * inv[s,m] * NormW[s,e]) against XN_MODE=0 on the same FP32 Xn
//     (must be bit-identical: the same per-element multiply order as hc_post_combine_and_norm),
//   - both against the host reference and the CPU FWHT sign vector.
// Build (AOT):
//   eval "$(OCLOC_DIR=../arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/hc_traffic_fwht_gpu_test.cpp -o /tmp/hc_traffic_fwht_gpu_test
// JIT: replace -fsycl-targets with spir64.
#include "device.hpp"
#include "safetensors.hpp"
#include "xe2_xebit4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int failures = 0;

static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
}

static void run_case(b70::DeviceContext& d, int M, uint32_t seed) {
    auto& q = d.q;
    constexpr int E = 128;
    constexpr int K = 256;            // hc_lr (hc = 4 -> N = 4E = 512)
    constexpr int N = 4 * E;
    constexpr int had_seed = 101;
    const int mpad = b70::xebit4_xmx_mpad(M);
    const size_t w_bytes = static_cast<size_t>(N) * K + static_cast<size_t>(N) * (K / 32) * 2u;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sym(-2.0f, 2.0f);
    std::uniform_real_distribution<float> pos(0.3f, 1.7f);
    std::vector<float> res(static_cast<size_t>(M) * N);
    std::vector<float> norm_w(static_cast<size_t>(4) * E);
    std::vector<float> inv(static_cast<size_t>(4) * mpad, 0.0f);
    for (auto& v : res) v = sym(rng);
    for (auto& v : norm_w) v = 0.5f + pos(rng);
    for (int s = 0; s < 4; ++s)
        for (int m = 0; m < M; ++m)
            inv[static_cast<size_t>(s) * mpad + m] = pos(rng);
    std::vector<float> xn32(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int s = 0; s < 4; ++s)
            for (int e = 0; e < E; ++e) {
                const size_t col = static_cast<size_t>(s) * E + e;
                const float r = res[static_cast<size_t>(m) * N + col];
                xn32[static_cast<size_t>(m) * N + col] =
                    (r * inv[static_cast<size_t>(s) * mpad + m]) * norm_w[col];
            }
    std::vector<float> cur_ref(static_cast<size_t>(M) * E, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < E; ++e) {
            float sum = 0.0f;
            for (int s = 0; s < 4; ++s) sum += xn32[static_cast<size_t>(m) * N + s * E + e];
            cur_ref[static_cast<size_t>(m) * E + e] = 0.125f * sum;
        }
    }
    const std::vector<int8_t> signs = b70::xebit4_generate_signs(E, had_seed);
    std::vector<float> rot_ref(static_cast<size_t>(M) * E, 0.0f);
    for (int m = 0; m < M; ++m) {
        b70::xebit4_fwht_cpu(cur_ref.data() + static_cast<size_t>(m) * E,
                             rot_ref.data() + static_cast<size_t>(m) * E, E, signs.data(), 128);
    }

    std::vector<uint8_t> w_host(w_bytes, 0);
    std::vector<sycl::half> plo(static_cast<size_t>(mpad) * K, static_cast<sycl::half>(0.0f));
    uint8_t* dW = sycl::malloc_device<uint8_t>(w_bytes, q);
    sycl::half* dPlo = sycl::malloc_device<sycl::half>(plo.size(), q);
    float* dRes = sycl::malloc_device<float>(res.size(), q);
    float* dNorm = sycl::malloc_device<float>(norm_w.size(), q);
    float* dInv = sycl::malloc_device<float>(inv.size(), q);
    float* dXn = sycl::malloc_device<float>(xn32.size(), q);
    float* dCur0 = sycl::malloc_device<float>(cur_ref.size(), q);
    float* dCur1 = sycl::malloc_device<float>(cur_ref.size(), q);
    q.memcpy(dW, w_host.data(), w_bytes);
    q.memcpy(dPlo, plo.data(), plo.size() * sizeof(sycl::half));
    q.memcpy(dRes, res.data(), res.size() * sizeof(float));
    q.memcpy(dNorm, norm_w.data(), norm_w.size() * sizeof(float));
    q.memcpy(dInv, inv.data(), inv.size() * sizeof(float));
    q.memcpy(dXn, xn32.data(), xn32.size() * sizeof(float));
    q.memset(dCur0, 0, cur_ref.size() * sizeof(float));
    q.memset(dCur1, 0, cur_ref.size() * sizeof(float));
    q.wait();

    const bool ok0 = b70::launch_xebit4_esimd_xmx_hc_up_pre_mean_fwht(
        q, dW, dPlo, dXn, dCur0, E, K, M, had_seed);
    check(ok0, "launch XN_MODE=0 (FP32 Xn)");
    sycl::half* p_rot = b70::xebit4_scratch_pool().acquire_rot_f16(
        q, static_cast<size_t>(mpad) * E);
    std::vector<sycl::half> rot0(static_cast<size_t>(mpad) * E);
    q.memcpy(rot0.data(), p_rot, rot0.size() * sizeof(sycl::half));
    q.wait();

    const bool ok1 = b70::launch_xebit4_esimd_xmx_hc_up_pre_mean_fwht(
        q, dW, dPlo, nullptr, dCur1, E, K, M, had_seed, dRes, dNorm, dInv, mpad);
    check(ok1, "launch XN_MODE=1 (residual + inv + norm)");
    p_rot = b70::xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad) * E);
    std::vector<sycl::half> rot1(static_cast<size_t>(mpad) * E);
    q.memcpy(rot1.data(), p_rot, rot1.size() * sizeof(sycl::half));
    q.wait();

    std::vector<float> cur0(cur_ref.size()), cur1(cur_ref.size());
    q.memcpy(cur0.data(), dCur0, cur0.size() * sizeof(float));
    q.memcpy(cur1.data(), dCur1, cur1.size() * sizeof(float));
    q.wait();

    double max_ref = 0.0, max_rot = 0.0, max_diff = 0.0, max_rdiff = 0.0;
    for (size_t i = 0; i < cur0.size(); ++i) {
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(cur0[i] - cur_ref[i])));
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(cur0[i] - cur1[i])));
    }
    for (size_t i = 0; i < rot0.size(); ++i)
        max_rdiff = std::max(max_rdiff,
                             static_cast<double>(std::fabs(static_cast<float>(rot0[i]) -
                                                           static_cast<float>(rot1[i]))));
    for (int m = 0; m < M; ++m)
        for (int e = 0; e < E; ++e)
            max_rot = std::max(max_rot,
                               static_cast<double>(std::fabs(static_cast<float>(rot1[static_cast<size_t>(m) * E + e]) -
                                                             rot_ref[static_cast<size_t>(m) * E + e])));
    std::printf("  M=%d: max|cur-cpu|=%.3e max|rot-cpu|=%.3e max|m1-m0|=%.3e max|rot m1-m0|=%.3e\n",
                M, max_ref, max_rot, max_diff, max_rdiff);
    check(max_ref < 1e-4, "XN_MODE=0 CurOut matches host reference (zero-weight formula)");
    check(max_rot < 2e-2, "XN_MODE=1 P_rot matches host FWHT reference (FP16 storage tolerance)");
    check(max_diff < 1e-6 && max_rdiff < 1e-3, "XN_MODE=1 matches XN_MODE=0 within FP32 rounding");

    sycl::free(dW, q); sycl::free(dPlo, q); sycl::free(dRes, q); sycl::free(dNorm, q);
    sycl::free(dInv, q); sycl::free(dXn, q); sycl::free(dCur0, q); sycl::free(dCur1, q);
}

int main() {
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) {
            std::printf("need one Intel GPU, found none\n");
            return 2;
        }
        b70::DeviceContext d(gpus.at(0), 0);
        std::printf("dev=%s\n", d.dev.get_info<sycl::info::device::name>().c_str());
        run_case(d, 35, 0x5A17u);
        run_case(d, 64, 0x91B3u);
        if (failures) {
            std::printf("HC TRAFFIC FWHT GPU TEST FAILED (%d)\n", failures);
            return 1;
        }
        std::printf("ALL HC TRAFFIC FWHT GPU TESTS PASSED\n");
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL error: %s\n", e.what());
        return 2;
    }
}
