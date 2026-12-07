// xmx_test.cpp — DG2 XMX bottom-up check + throughput, no abstractions.
//
// Correctness: one DPAS tile (8 rows x N=8 x K) through the ESIMD intrinsic,
// compared with a plain CPU dot product.  hf and bf use K=16 (SD 8, OPC 2),
// s8 uses K=32 (SD 8, OPC 4).  s4 (K=64) needs inline vISA - separate step.
//
// Throughput: 256 sub-groups x 4 accumulators x ITER DPAS, hf.
//
// Build (JIT, ~4 s): icpx -fsycl -fsycl-targets=spir64 -O2 tools/xmx_test.cpp -o /tmp/xmx_test
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {
constexpr int RC = 8;   // rows of A / C (repeat count)
constexpr int NW = 8;   // exec size on Xe-HPG
constexpr int HF_K = 16;
constexpr int S8_K = 32;

template <typename T, int K>
bool check_case(sycl::queue& q, const char* name) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<T> A(RC * K), B(K * NW);
    for (auto& v : A) v = static_cast<T>(dist(rng));
    for (auto& v : B) v = static_cast<T>(dist(rng));

    using Tacc = std::conditional_t<std::is_integral_v<T>, int, float>;
    auto* dA = sycl::malloc_device<T>(A.size(), q);
    auto* dB = sycl::malloc_device<T>(B.size(), q);
    auto* dC = sycl::malloc_device<Tacc>(RC * NW, q);
    q.memcpy(dA, A.data(), A.size() * sizeof(T));
    q.memcpy(dB, B.data(), B.size() * sizeof(T)).wait();

    q.parallel_for(sycl::nd_range<1>(NW, NW), [=](sycl::nd_item<1>) {
         simd<T, RC * K> a = block_load<T, RC * K>(dA);
         simd<T, K * NW> b = block_load<T, K * NW>(dB);
         simd<Tacc, RC * NW> c = 0;
         c = xmx::dpas<8, RC, Tacc>(c, b, a);
         block_store(dC, c);
     }).wait();

    std::vector<Tacc> C(RC * NW, 0);
    q.memcpy(C.data(), dC, C.size() * sizeof(Tacc)).wait();

    double max_err = 0.0, max_ref = 0.0;
    constexpr int OPC = 4 / sizeof(T);  // elements per 32-bit channel
    for (int r = 0; r < RC; ++r) {
        for (int n = 0; n < NW; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(static_cast<float>(A[r * K + k])) *
                       static_cast<double>(static_cast<float>(
                           B[(k / OPC) * NW * OPC + n * OPC + (k % OPC)]));
            }
            const double err = std::fabs(static_cast<double>(C[r * NW + n]) - acc);
            max_err = err > max_err ? err : max_err;
            max_ref = std::fabs(acc) > max_ref ? std::fabs(acc) : max_ref;
        }
    }
    const double rel = max_ref > 0 ? max_err / max_ref : max_err;
    std::printf("%-6s RC=%d NW=%d K=%d  rel=%.3g  %s\n", name, RC, NW, K, rel,
                rel < 1e-2 ? "PASS" : "FAIL");

    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    return rel < 1e-2;
}

// hf throughput: FLOP per DPAS = 2 * RC * NW * HF_K.  Eight independent
// accumulator chains so the measurement is throughput, not DPAS latency.
void bench_hf(sycl::queue& q, int groups, int iters) {
    auto* dA = sycl::malloc_device<sycl::half>(RC * HF_K, q);
    auto* dB = sycl::malloc_device<sycl::half>(HF_K * NW, q);
    auto* dC = sycl::malloc_device<float>(RC * NW, q);

    auto t0 = std::chrono::steady_clock::now();
    q.parallel_for(sycl::nd_range<1>(groups * NW, NW), [=](sycl::nd_item<1>) {
         simd<sycl::half, RC * HF_K> a = block_load<sycl::half, RC * HF_K>(dA);
         simd<sycl::half, HF_K * NW> b = block_load<sycl::half, HF_K * NW>(dB);
         simd<float, RC * NW> c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
         simd<float, RC * NW> c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
         for (int i = 0; i < iters; ++i) {
             c0 = xmx::dpas<8, RC, float, float>(c0, b, a);
             c1 = xmx::dpas<8, RC, float, float>(c1, b, a);
             c2 = xmx::dpas<8, RC, float, float>(c2, b, a);
             c3 = xmx::dpas<8, RC, float, float>(c3, b, a);
             c4 = xmx::dpas<8, RC, float, float>(c4, b, a);
             c5 = xmx::dpas<8, RC, float, float>(c5, b, a);
             c6 = xmx::dpas<8, RC, float, float>(c6, b, a);
             c7 = xmx::dpas<8, RC, float, float>(c7, b, a);
         }
         block_store(dC, c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7);
     }).wait();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const double flops = 8.0 * iters * groups * 2.0 * RC * NW * HF_K;
    std::printf("bench: groups=%d iters=%d  %.3f ms  %.1f TFLOPS\n", groups, iters,
                sec * 1e3, flops / sec / 1e12);
    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
}

// Tiled throughput: A (8x16) shared across NT column tiles, the way a GEMM
// kernel reuses the activation row-block.  NT accumulators, NT weight tiles.
template <int NT>
void bench_tiles(sycl::queue& q, int groups, int iters) {
    auto* dA = sycl::malloc_device<sycl::half>(RC * HF_K, q);
    auto* dB = sycl::malloc_device<sycl::half>(NT * HF_K * NW, q);
    auto* dC = sycl::malloc_device<float>(RC * NW, q);

    auto t0 = std::chrono::steady_clock::now();
    q.parallel_for(sycl::nd_range<1>(groups * NW, NW), [=](sycl::nd_item<1>) {
         simd<sycl::half, RC * HF_K> a = block_load<sycl::half, RC * HF_K>(dA);
         simd<sycl::half, HF_K * NW> b[NT];
         simd<float, RC * NW> c[NT];
#pragma unroll
         for (int t = 0; t < NT; ++t) {
             b[t] = block_load<sycl::half, HF_K * NW>(dB + t * HF_K * NW);
             c[t] = 0.0f;
         }
         for (int i = 0; i < iters; ++i) {
#pragma unroll
             for (int t = 0; t < NT; ++t) c[t] = xmx::dpas<8, RC, float, float>(c[t], b[t], a);
         }
         simd<float, RC * NW> sum = 0.0f;
#pragma unroll
         for (int t = 0; t < NT; ++t) sum = sum + c[t];
         block_store(dC, sum);
     }).wait();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double flops = (double)NT * iters * groups * 2.0 * RC * NW * HF_K;
    std::printf("tiles: NT=%d groups=%d iters=%d  %.3f ms  %.1f TFLOPS\n", NT, groups, iters,
                sec * 1e3, flops / sec / 1e12);
    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q);
}
}  // namespace

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    bool ok = true;
    ok &= check_case<sycl::half, HF_K>(q, "hf");
    ok &= check_case<sycl::ext::oneapi::bfloat16, HF_K>(q, "bf16");
    ok &= check_case<int8_t, S8_K>(q, "s8");

    bench_hf(q, 8192, 500);
    bench_hf(q, 1024, 2000);
    bench_tiles<2>(q, 1024, 2000);
    bench_tiles<4>(q, 1024, 2000);
    bench_tiles<8>(q, 1024, 2000);
    return ok ? 0 : 1;
}
