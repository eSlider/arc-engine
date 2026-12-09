// gemm_iq4xs_xmx_gpu_test.cpp — GPU correctness gate for the IQ4_XS XMX DPAS
// dense GEMM (the prefill kernel family Q4_K already used).
//
// The XMX path rounds X to a 2-part bf16 split and keeps the 16-entry IQ4_XS
// codebook values as exact small integers in MatB, folding dl = d * (ls - 32)
// into the fp32 accumulator once per 32-value group. That is not bit-identical
// to the fp32 SIMD dot product it replaces at M >= 33, so this test bounds the
// drift instead:
//
//   cpu   : dequant_row + double dot (reference)
//   simd  : launch_gemm_typed<IQ4_XS, 8> per 8 rows (the pre-XMX prefill path)
//   xmx   : launch_gemm(IQ4_XS) at M >= 33 (the new path)
//
// simd and xmx must both stay within 2e-4 of the CPU reference measured against
// the sum of |terms| (random payloads cancel heavily), and xmx must stay within
// 2e-3 of simd on the same weights.
//
// Build (AOT G21, same toolchain as the engine):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 \
//        b70-engine/tests/gemm_iq4xs_xmx_gpu_test.cpp -o /tmp/gemm_iq4xs_test
// Run:
//   /tmp/gemm_iq4xs_test
#include "device.hpp"
#include "xe2_gemv.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kK = 2048;   // K % 256 == 0, 8 blocks per row
constexpr int kN = 256;    // two 128-column work-groups
constexpr int kM = 64;     // >= 33 -> XMX family; two 32-row tiles

// Random IQ4_XS rows with a controlled scale range: d = 1.0, 6-bit group scales
// in [-31, 31] so dl is never zero and the reference stays well conditioned.
std::vector<uint8_t> random_iq4xs_weights(int rows, int k, std::mt19937& rng) {
    const int nb = k / 256;
    const size_t rb = static_cast<size_t>(nb) * 136u;
    std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
    std::uniform_int_distribution<int> by(0, 255);
    for (auto& b : w) b = static_cast<uint8_t>(by(rng));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 136u;
            blk[0] = 0x00;
            blk[1] = 0x3C;                 // f16 1.0 super-scale
            for (int ib = 0; ib < 8; ++ib) {
                // ls in 1..63 (never 32): scales_h bits 0..1, scales_l nibble.
                const int ls = 1 + ((ib * 7 + b * 5) % 62);
                blk[2 + (ib >> 1)] = static_cast<uint8_t>(blk[2 + (ib >> 1)] |
                    static_cast<uint8_t>(((ls >> 4) & 3) << (2 * ib)));
                const int hi_nib = (ib & 1) ? 1 : 0;
                const int shift = 4 * hi_nib;
                blk[4 + (ib >> 1)] = static_cast<uint8_t>((blk[4 + (ib >> 1)] & ~(0x0Fu << shift)) |
                                                          (((ls & 0x0F) << shift) & 0xFF));
            }
        }
    }
    return w;
}

void check_shape(b70::DeviceContext& d, std::mt19937& rng) {
    auto W = random_iq4xs_weights(kN, kK, rng);
    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    std::vector<float> X(static_cast<size_t>(kM) * kK);
    for (auto& v : X) v = xd(rng);

    auto* dW = sycl::malloc_device<uint8_t>(W.size(), d.q);
    auto* dX = sycl::malloc_device<float>(X.size(), d.q);
    auto* dYxmx = sycl::malloc_device<float>(static_cast<size_t>(kM) * kN, d.q);
    auto* dYsimd = sycl::malloc_device<float>(static_cast<size_t>(kM) * kN, d.q);
    d.q.memcpy(dW, W.data(), W.size());
    d.q.memcpy(dX, X.data(), X.size() * sizeof(float));
    d.q.wait();

    // New XMX path (M >= 33 dispatches launch_gemm_xmx_dpas<IQ4_XS, ...>).
    b70::launch_gemm(d.q, b70::GGML_IQ4_XS, dW, dX, dYxmx, kN, kK, kM);
    // Pre-XMX prefill path: the M=8 template family the SIMD dispatch used.
    for (int off = 0; off < kM; off += 8) {
        b70::launch_gemm_typed<b70::GGML_IQ4_XS, 8>(
            d.q, dW, dX + static_cast<size_t>(off) * kK,
            dYsimd + static_cast<size_t>(off) * kN, kN, kK, 8);
    }
    d.q.wait();

    std::vector<float> Yxmx(static_cast<size_t>(kM) * kN), Ysimd(Yxmx.size());
    d.q.memcpy(Yxmx.data(), dYxmx, Yxmx.size() * sizeof(float));
    d.q.memcpy(Ysimd.data(), dYsimd, Ysimd.size() * sizeof(float));
    d.q.wait();

    // CPU reference on a sparse grid (dequant_row + double dot).
    const size_t rb = static_cast<size_t>(kK / 256) * 136u;
    std::vector<float> dq(256);
    auto cpu_dot = [&](int n, int m) {
        const uint8_t* rowp = W.data() + static_cast<size_t>(n) * rb;
        const float* x = X.data() + static_cast<size_t>(m) * kK;
        double v = 0.0, l1 = 0.0;
        for (int b = 0; b < kK / 256; ++b) {
            b70::dequant_row(b70::GGML_IQ4_XS, rowp + static_cast<size_t>(b) * 136u, dq.data(), 256);
            for (int i = 0; i < 256; ++i) {
                const double term = static_cast<double>(dq[i]) * x[b * 256 + i];
                v += term;
                l1 += std::fabs(term);
            }
        }
        return std::pair<double, double>{v, l1};
    };

    double simd_rel = 0.0, xmx_rel = 0.0, xmx_vs_simd = 0.0;
    for (int m = 0; m < kM; m += 7) {
        for (int n = 0; n < kN; n += 31) {
            const auto [ref, l1] = cpu_dot(n, m);
            const double s = Ysimd[static_cast<size_t>(m) * kN + n];
            const double x = Yxmx[static_cast<size_t>(m) * kN + n];
            simd_rel = std::max(simd_rel, std::fabs(s - ref) / (1.0 + l1));
            xmx_rel  = std::max(xmx_rel,  std::fabs(x - ref) / (1.0 + l1));
            xmx_vs_simd = std::max(xmx_vs_simd, std::fabs(x - s) / (1.0 + l1));
        }
    }

    bool bad = false;
    for (size_t i = 0; i < Yxmx.size(); ++i) {
        if (!std::isfinite(Yxmx[i])) { bad = true; break; }
    }
    std::printf("IQ4_XS M=%d N=%d K=%d: simd_cpu=%.2e xmx_cpu=%.2e xmx_simd=%.2e%s\n",
                kM, kN, kK, simd_rel, xmx_rel, xmx_vs_simd, bad ? " NONFINITE" : "");
    if (bad || !(simd_rel <= 2e-4) || !(xmx_rel <= 2e-4) || !(xmx_vs_simd <= 2e-3)) {
        std::printf("FAIL: IQ4_XS XMX GEMM outside the lossless-enough bound\n");
        for (size_t i = 0, shown = 0; i < Yxmx.size() && shown < 6; ++i) {
            if (!std::isfinite(Yxmx[i]) || std::fabs(Yxmx[i] - Ysimd[i]) > 1.0) {
                std::printf("  y[%zu] (m=%zu n=%zu) simd=%.8g xmx=%.8g\n",
                            i, i / kN, i % kN, Ysimd[i], Yxmx[i]);
                ++shown;
            }
        }
        std::exit(1);
    }

    sycl::free(dW, d.q);
    sycl::free(dX, d.q);
    sycl::free(dYxmx, d.q);
    sycl::free(dYsimd, d.q);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    std::mt19937 rng(20261209);
    check_shape(d, rng);
    std::printf("ALL IQ4_XS XMX GEMM GPU TESTS PASSED\n");
    return 0;
}
