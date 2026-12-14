// qsa_sparse_attn_xmx_gpu_test.cpp — GPU correctness gate for the tile8-union XMX sparse
// QSA attention prefill kernel (B70_QSA_ATTN_XMX) on Q8_0 KV.
//
// Compares the new FP16 XMX kernel (dequantised Q8_0 K/V, tile8 union + tail) with the current
// FP32 scalar shared-KV kernel (launch_qsa_sparse_attn_256<true>) on the same random Q/K/V/top_blocks:
//   - mixed dense/sparse rows (position crossing the top_k threshold),
//   - sparse rows with partial 8-row query tiles,
//   - repeated launches are bit-identical (deterministic).
// The XMX path rounds dequantised K/V to FP16, so it is not bit-identical to the FP32 path; the gate
// bounds max_abs drift and checks no OOB / NaN / zero rows.
//
// Build (JIT, like tools/xmx_test.cpp):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 b70-engine/tests/qsa_sparse_attn_xmx_gpu_test.cpp -o /tmp/qsa_xmx_test
// Run:
//   /tmp/qsa_xmx_test
#include "device.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
}

struct Shape {
    int M, pos0, n_top_pool;
};

void run_shape(b70::DeviceContext& d, const Shape& s, std::mt19937& rng) {
    constexpr int HD = 256;
    constexpr int kpool = 4;
    constexpr int n_heads = 16;
    constexpr int n_kv_heads = 2;
    constexpr int kv_dim = n_kv_heads * HD;
    const int max_seq = s.pos0 + s.M;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int union_cap = b70::qsa_tile8_union_cap(s.n_top_pool);

    std::uniform_real_distribution<float> qd(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8d(-64, 63);
    std::uniform_real_distribution<float> scd(0.02f, 0.06f);

    std::vector<float> Q(static_cast<size_t>(s.M) * n_heads * HD);
    for (auto& v : Q) v = qd(rng);
    std::vector<int8_t> K(static_cast<size_t>(max_seq) * kv_dim), V(K.size());
    for (auto& v : K) v = static_cast<int8_t>(i8d(rng));
    for (auto& v : V) v = static_cast<int8_t>(i8d(rng));
    const int kv_blks = kv_dim / 32;
    std::vector<sycl::half> Ksc(static_cast<size_t>(max_seq) * kv_blks), Vsc(Ksc.size());
    for (auto& v : Ksc) v = static_cast<sycl::half>(scd(rng));
    for (auto& v : Vsc) v = static_cast<sycl::half>(scd(rng));

    std::vector<int32_t> top_blocks(static_cast<size_t>(s.M) * s.n_top_pool, 0);
    for (int m = 0; m < s.M; ++m) {
        const int p = s.pos0 + m;
        const int nv = (p + 1) / kpool;
        if (nv > s.n_top_pool) {
            std::vector<int32_t> pool(static_cast<size_t>(nv));
            for (int g = 0; g < nv; ++g) pool[static_cast<size_t>(g)] = g;
            std::vector<int32_t> pick(static_cast<size_t>(s.n_top_pool));
            for (int j = 0; j < s.n_top_pool; ++j) {
                const int k = j + static_cast<int>(rng() % static_cast<uint32_t>(nv - j));
                std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(k)]);
                pick[static_cast<size_t>(j)] = pool[static_cast<size_t>(j)];
            }
            std::sort(pick.begin(), pick.end()); // merge emits top_blocks ascending
            for (int j = 0; j < s.n_top_pool; ++j)
                top_blocks[static_cast<size_t>(m) * s.n_top_pool + j] = pick[static_cast<size_t>(j)];
        }
    }

    auto* dQ = sycl::malloc_device<float>(Q.size(), d.q);
    auto* dK = sycl::malloc_device<int8_t>(K.size(), d.q);
    auto* dV = sycl::malloc_device<int8_t>(V.size(), d.q);
    auto* dKs = sycl::malloc_device<sycl::half>(Ksc.size(), d.q);
    auto* dVs = sycl::malloc_device<sycl::half>(Vsc.size(), d.q);
    auto* dTb = sycl::malloc_device<int32_t>(top_blocks.size(), d.q);
    const int n_tiles = (s.M + 7) / 8;
    auto* dUg = sycl::malloc_device<int32_t>(static_cast<size_t>(n_tiles) * union_cap, d.q);
    auto* dUm = sycl::malloc_device<uint8_t>(static_cast<size_t>(n_tiles) * union_cap, d.q);
    auto* dUc = sycl::malloc_device<int32_t>(static_cast<size_t>(n_tiles), d.q);
    auto* dOutRef = sycl::malloc_device<float>(Q.size(), d.q);
    auto* dOutXmx = sycl::malloc_device<float>(Q.size(), d.q);
    auto* dOutXmx2 = sycl::malloc_device<float>(Q.size(), d.q);

    d.q.memcpy(dQ, Q.data(), Q.size() * sizeof(float));
    d.q.memcpy(dK, K.data(), K.size());
    d.q.memcpy(dV, V.data(), V.size());
    d.q.memcpy(dKs, Ksc.data(), Ksc.size() * sizeof(sycl::half));
    d.q.memcpy(dVs, Vsc.data(), Vsc.size() * sizeof(sycl::half));
    d.q.memcpy(dTb, top_blocks.data(), top_blocks.size() * sizeof(int32_t));
    d.q.wait();

    // Baseline: current FP32 shared-KV q8 kernel (flag off by default in this process).
    b70::launch_qsa_sparse_attn_256<true>(
        d.q, dQ, nullptr, nullptr, dK, dKs, dV, dVs, dTb, dOutRef,
        s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    // New XMX tile8-union kernel, launched directly (independent of the env gate).
    b70::launch_qsa_sparse_attn_256_xmx_q8(
        d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx,
        s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    b70::launch_qsa_sparse_attn_256_xmx_q8(
        d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx2,
        s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    d.q.wait();

    std::vector<float> ref(Q.size()), got(Q.size()), got2(Q.size());
    d.q.memcpy(ref.data(), dOutRef, ref.size() * sizeof(float));
    d.q.memcpy(got.data(), dOutXmx, got.size() * sizeof(float));
    d.q.memcpy(got2.data(), dOutXmx2, got2.size() * sizeof(float));
    d.q.wait();

    double max_abs = 0.0, max_ref = 0.0, sum_abs = 0.0;
    int bad = 0, nan_n = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++nan_n; continue; }
        const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        max_abs = std::max(max_abs, diff);
        sum_abs += diff;
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
        if (diff > 2e-2) ++bad;
    }
    bool deterministic = (std::memcmp(got.data(), got2.data(), got.size() * sizeof(float)) == 0);
    const double mean_abs = sum_abs / static_cast<double>(ref.size());

    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "shape M=%d pos0=%d n_top_pool=%d: max_abs=%.3e mean_abs=%.3e max_ref=%.3f bad(>2e-2)=%d nan=%d",
                  s.M, s.pos0, s.n_top_pool, max_abs, mean_abs, max_ref, bad, nan_n);
    check(nan_n == 0, buf);
    check(bad == 0, "all outputs within 2e-2 of the FP32 scalar reference");
    check(deterministic, "two XMX launches are bit-identical");

    sycl::free(dQ, d.q); sycl::free(dK, d.q); sycl::free(dV, d.q);
    sycl::free(dKs, d.q); sycl::free(dVs, d.q); sycl::free(dTb, d.q);
    sycl::free(dUg, d.q); sycl::free(dUm, d.q); sycl::free(dUc, d.q);
    sycl::free(dOutRef, d.q); sycl::free(dOutXmx, d.q); sycl::free(dOutXmx2, d.q);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    std::mt19937 rng(20261214);
    // Mixed dense/sparse rows crossing the sparse threshold, partial 8-row tiles, full sparse tiles.
    run_shape(d, {24, 30, 8}, rng);
    run_shape(d, {40, 2048, 32}, rng);
    run_shape(d, {17, 300, 8}, rng);
    if (failures) {
        std::printf("QSA SPARSE XMX GPU TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL QSA SPARSE XMX GPU TESTS PASSED\n");
    return 0;
}
