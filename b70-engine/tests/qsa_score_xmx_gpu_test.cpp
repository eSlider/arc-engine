// qsa_score_xmx_gpu_test.cpp — GPU correctness gate for the E4M3 indexer pool on the
// QSA prefill XMX score path (B70_IDX_POOL_FP8=1 + B70_QSA_IDX_XMX=1).
//
// Copies the E4M3 pool codes into the F16 score scratch (every E4M3 code is exact in
// F16), runs launch_qsa_score_128 on the same Q with the per-row f16 scale applied once
// after the head sum, and compares the visible cells with the FP32 scalar reference over
// the dequantized pool. Masked cells must stay untouched; repeated launches must match.
//
// Build (AOT):
//   eval "$(OCLOC_DIR=./.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/qsa_score_xmx_gpu_test.cpp -o /tmp/qsa_score_xmx_gpu_test
#include "device.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
}

void run_case(b70::DeviceContext& d, int M, int pos0, int kpool, int n_top_pool,
              int scan_w, int stride, int b_lo, uint32_t seed) {
    constexpr int D = 128;
    constexpr int H = 4;
    const int max_b = b_lo + scan_w + b70::qsa_score_xmx_pad_rows;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qd(-1.25f, 1.25f);
    std::uniform_real_distribution<float> kd(-1.0f, 1.0f);

    std::vector<float> q(static_cast<size_t>(M) * H * D);
    for (auto& v : q) v = qd(rng);

    std::vector<uint8_t> kq(static_cast<size_t>(max_b) * D);
    std::vector<sycl::half> ksc(static_cast<size_t>(max_b));
    std::vector<float> kref(static_cast<size_t>(max_b) * D);
    for (int b = 0; b < max_b; ++b) {
        float amax = 0.0f;
        std::vector<float> row(D);
        for (int i = 0; i < D; ++i) {
            row[i] = kd(rng);
            amax = std::max(amax, std::fabs(row[i]));
        }
        const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
        const float inv = 1.0f / scale;
        ksc[b] = static_cast<sycl::half>(scale);
        const float sc = static_cast<float>(ksc[b]);
        for (int i = 0; i < D; ++i) {
            const uint8_t code = b70::e4m3_encode(row[i] * inv);
            kq[static_cast<size_t>(b) * D + i] = code;
            kref[static_cast<size_t>(b) * D + i] = b70::e4m3_to_f32(code) * sc;
        }
    }

    const size_t score_n = static_cast<size_t>(M) * stride;
    std::vector<float> ref(score_n, -777.0f);
    b70::qsa_score_128_scalar_ref(q.data(), kref.data(), ref.data(), M, pos0, kpool, n_top_pool,
                                  scan_w, stride, b_lo, H);

    const int mpad = ((M + 15) / 16) * 16;
    const size_t qf16_n = static_cast<size_t>(2) * mpad * H * D;
    const size_t kf16_n = static_cast<size_t>(scan_w + b70::qsa_score_xmx_pad_rows) * D;

    float* dQ = sycl::malloc_device<float>(q.size(), d.q);
    uint8_t* dKq = sycl::malloc_device<uint8_t>(kq.size(), d.q);
    sycl::half* dKs = sycl::malloc_device<sycl::half>(ksc.size(), d.q);
    float* dScores = sycl::malloc_device<float>(score_n, d.q);
    sycl::half* dQf16 = sycl::malloc_device<sycl::half>(qf16_n, d.q);
    sycl::half* dKf16 = sycl::malloc_device<sycl::half>(kf16_n, d.q);

    d.q.memcpy(dQ, q.data(), q.size() * sizeof(float));
    d.q.memcpy(dKq, kq.data(), kq.size());
    d.q.memcpy(dKs, ksc.data(), ksc.size() * sizeof(sycl::half));
    d.q.memset(dScores, 0xFF, score_n * sizeof(float));  // deterministic NaN sentinel
    d.q.wait();

    b70::launch_qsa_score_128_chunk(d.q, dQ, nullptr, dScores, M, pos0, kpool, n_top_pool,
                                    scan_w, stride, b_lo, H, dKq, dKs, dQf16, dKf16);
    d.q.wait();
    std::vector<float> got(score_n);
    d.q.memcpy(got.data(), dScores, score_n * sizeof(float));
    d.q.wait();

    // Re-run into a fresh sentinel buffer to check bit-identical output on all cells.
    d.q.memset(dScores, 0xFF, score_n * sizeof(float));
    d.q.wait();
    b70::launch_qsa_score_128_chunk(d.q, dQ, nullptr, dScores, M, pos0, kpool, n_top_pool,
                                    scan_w, stride, b_lo, H, dKq, dKs, dQf16, dKf16);
    d.q.wait();
    std::vector<float> got2(score_n);
    d.q.memcpy(got2.data(), dScores, score_n * sizeof(float));
    d.q.wait();

    double sum_d2 = 0.0, sum_r2 = 0.0, max_abs = 0.0;
    int bad = 0, nan_n = 0, masked_bad = 0;
    for (int m = 0; m < M; ++m) {
        const int nv = (pos0 + m + 1) / kpool;
        for (int g = 0; g < stride; ++g) {
            const size_t idx = static_cast<size_t>(m) * stride + g;
            const bool visible = nv > n_top_pool && g < scan_w && (b_lo + g) < nv;
            if (!visible) {
                if (ref[idx] == -777.0f && !(std::isnan(got[idx]) && std::isnan(got2[idx]))) ++masked_bad;
                continue;
            }
            const double a = got[idx], r = ref[idx];
            if (!std::isfinite(a) || !std::isfinite(r)) { ++nan_n; continue; }
            const double diff = std::fabs(a - r);
            max_abs = std::max(max_abs, diff);
            sum_d2 += diff * diff;
            sum_r2 += r * r;
            if (diff > 1e-4 * (1.0 + std::fabs(r))) ++bad;
        }
    }
    const double rel_l2 = std::sqrt(sum_d2 / (sum_r2 + 1e-20));
    const bool deterministic = std::memcmp(got.data(), got2.data(), score_n * sizeof(float)) == 0;
    char buf[360];
    std::snprintf(buf, sizeof buf,
                  "M=%d pos0=%d scan_w=%d stride=%d b_lo=%d: max_abs=%.3e rel_l2=%.3e bad=%d nan=%d masked_bad=%d",
                  M, pos0, scan_w, stride, b_lo, max_abs, rel_l2, bad, nan_n, masked_bad);
    check(nan_n == 0, buf);
    check(bad == 0, "E4M3 XMX visible scores within 1e-4 relative of dequantized FP32 reference");
    check(rel_l2 < 1e-4, "E4M3 XMX relative L2 drift below 1e-4");
    check(masked_bad == 0, "masked score cells stay untouched");
    check(deterministic, "two E4M3 XMX launches are bit-identical");

    sycl::free(dQ, d.q); sycl::free(dKq, d.q); sycl::free(dKs, d.q);
    sycl::free(dScores, d.q); sycl::free(dQf16, d.q); sycl::free(dKf16, d.q);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    setenv("B70_QSA_IDX_XMX", "1", 1);
    setenv("B70_QSA_IDX_DECODE_SCALAR", "0", 1);
    b70::DeviceContext d(gpus[0], 0);
    run_case(d, 32, 20, 4, 8, 300, 320, 0, 0x5151u);
    run_case(d, 37, 7, 4, 3, 13, 17, 2, 0x9e37u);
    run_case(d, 64, 2048, 4, 512, 513, 513, 0, 0x1234u);
    run_case(d, 64, 2051, 4, 512, 17, 33, 500, 0x4321u);
    if (failures) {
        std::printf("QSA SCORE XMX E4M3 GPU TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL QSA SCORE XMX E4M3 GPU TESTS PASSED\n");
    return 0;
}
