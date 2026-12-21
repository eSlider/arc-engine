// b70-engine/tests/vit_prepack_gpu_test.cpp — GPU parity gate for one-time
// 16-bit ViT weight prepack (b70::vit_xe2::matmul_packed vs raw matmul).
//
// For F16 and BF16 weights, exact (2-part) and FAST_FP16 (1-part) modes, the
// packed kernel must be bitwise identical to the raw transposed-load kernel.
// Shapes cover multiple row/K tiles, a non-tile-multiple token count, bias and
// both bias-only and GELU epilogues.
//
// Build (AOT G21):
//   source /opt/intel/oneapi/setvars.sh
//   eval "$(OCLOC_DIR=./.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 -I shared \
//        b70-engine/tests/vit_prepack_gpu_test.cpp -o /tmp/vit_prepack_gpu_test
// Run:
//   /tmp/vit_prepack_gpu_test [card]

#include "device.hpp"
#include "xe2_vit_ops.hpp"
#include "vit_pack.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

template <class WT, class Conv>
static void run_case(b70::DeviceContext& dc, const char* tag, int rows, int cols, int n,
                     b70::vit_xe2::Activation act, bool add_to_y, Conv convert, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wd(-1.0f, 1.0f), xd(-1.5f, 1.5f);
    std::vector<WT> w(static_cast<size_t>(rows) * cols);
    for (auto& v : w) v = convert(wd(rng));
    const auto packed = b70::vit_pack::pack_dpas_b_16(reinterpret_cast<const uint16_t*>(w.data()), rows, cols);
    std::vector<float> x(static_cast<size_t>(n) * cols), bias(rows), scale(rows, 1.0f);
    std::vector<float> y0(static_cast<size_t>(n) * rows), y1(y0.size());
    for (auto& v : x) v = xd(rng);
    for (auto& v : bias) v = wd(rng);
    for (auto& v : y0) v = 0.25f * wd(rng);
    y1 = y0;

    WT* dW = sycl::malloc_device<WT>(w.size(), dc.q);
    uint16_t* dP = sycl::malloc_device<uint16_t>(packed.size(), dc.q);
    float* dX = sycl::malloc_device<float>(x.size(), dc.q);
    float* dB = sycl::malloc_device<float>(bias.size(), dc.q);
    float* dS = sycl::malloc_device<float>(scale.size(), dc.q);
    float* dY0 = sycl::malloc_device<float>(y0.size(), dc.q);
    float* dY1 = sycl::malloc_device<float>(y1.size(), dc.q);
    dc.q.memcpy(dW, w.data(), w.size() * sizeof(WT));
    dc.q.memcpy(dP, packed.data(), packed.size() * sizeof(uint16_t));
    dc.q.memcpy(dX, x.data(), x.size() * sizeof(float));
    dc.q.memcpy(dB, bias.data(), bias.size() * sizeof(float));
    dc.q.memcpy(dS, scale.data(), scale.size() * sizeof(float));
    dc.q.memcpy(dY0, y0.data(), y0.size() * sizeof(float));
    dc.q.memcpy(dY1, y0.data(), y0.size() * sizeof(float));
    dc.q.wait();

    // A/B toggled by the caller (setenv before first call or set_vit_fast_fp16).
    b70::vit_xe2::matmul(dc.q, dW, dX, dY0, dB, dS, rows, cols, n, add_to_y, act);
    b70::vit_xe2::matmul_packed(dc.q, reinterpret_cast<const WT*>(dP), dX, dY1, dB, dS, rows, cols, n,
                                add_to_y, act);
    dc.q.wait();
    dc.q.memcpy(y0.data(), dY0, y0.size() * sizeof(float));
    dc.q.memcpy(y1.data(), dY1, y1.size() * sizeof(float));
    dc.q.wait();
    const bool same = std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float)) == 0;
    CHECK(same, "%s rows=%d cols=%d n=%d: packed output differs from raw", tag, rows, cols, n);
    std::printf("%-18s rows=%-4d cols=%-4d n=%-3d %s\n", tag, rows, cols, n, same ? "bit-exact" : "DIFF");

    sycl::free(dW, dc.q);
    sycl::free(dP, dc.q);
    sycl::free(dX, dc.q);
    sycl::free(dB, dc.q);
    sycl::free(dS, dc.q);
    sycl::free(dY0, dc.q);
    sycl::free(dY1, dc.q);
}

int main(int argc, char** argv) {
    const auto gpus = b70::enumerate_intel_gpus();
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    if (card < 0 || size_t(card) >= gpus.size()) {
        std::printf("need Intel GPU %d, found %zu\n", card, gpus.size());
        return 2;
    }
    b70::DeviceContext dc(gpus[size_t(card)], card, false, nullptr);
    const char* fast_env = std::getenv("B70_VIT_FAST_FP16");
    if (fast_env && *fast_env) {
        std::fprintf(stderr, "unset B70_VIT_FAST_FP16 for this test (it toggles both modes internally)\n");
        return 2;
    }
    auto f16 = [](float v) { return sycl::half(v); };
    const struct { int rows, cols, n; } shapes[] = {{32, 32, 8}, {96, 128, 33}};
    for (int fast = 0; fast < 2; ++fast) {
        b70::set_vit_fast_fp16(fast != 0);
        for (const auto& s : shapes) {
            const char* tag = fast ? "f16/fast" : "f16/exact";
            run_case<sycl::half>(dc, tag, s.rows, s.cols, s.n, b70::vit_xe2::Activation::none, false, f16,
                                 100u + s.rows + fast);
        }
        run_case<sycl::half>(dc, fast ? "f16/fast/gelu" : "f16/exact/gelu", 64, 64, 19,
                             b70::vit_xe2::Activation::gelu_tanh, false, f16, 200u + fast);
        run_case<sycl::half>(dc, fast ? "f16/fast/resid" : "f16/exact/resid", 64, 64, 17,
                             b70::vit_xe2::Activation::none, true, f16, 300u + fast);
        for (const auto& s : shapes) {
            const char* tag = fast ? "bf16/fast" : "bf16/exact";
            run_case<uint16_t>(dc, tag, s.rows, s.cols, s.n, b70::vit_xe2::Activation::none, false,
                               [&](float v) -> uint16_t {
                                   b70::vit_xe2::bf h(v);
                                   uint16_t bits = 0;
                                   std::memcpy(&bits, &h, sizeof(bits));
                                   return bits;
                               },
                               400u + s.rows + fast);
        }
        run_case<uint16_t>(dc, fast ? "bf16/fast/gelu" : "bf16/exact/gelu", 64, 64, 19,
                           b70::vit_xe2::Activation::gelu_erf, false,
                           [&](float v) -> uint16_t {
                               b70::vit_xe2::bf h(v);
                               uint16_t bits = 0;
                               std::memcpy(&bits, &h, sizeof(bits));
                               return bits;
                           },
                           500u + fast);
    }
    b70::set_vit_fast_fp16(false);
    if (g_fail) {
        std::fprintf(stderr, "vit_prepack_gpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("vit_prepack_gpu_test: ALL PASSED\n");
    return 0;
}
