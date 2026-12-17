// qsa_sparse_attn_xmx_gpu_test.cpp — GPU correctness gate for the QSA sparse attention XMX
// kernels (prefill tile8-union B70_QSA_ATTN_XMX and small-M split-K B70_QSA_ATTN_DECODE_XMX).
//
// Compares the new FP16 XMX kernels (dequantised Q8_0 K/V, tile8 union + tail) with the current
// FP32 scalar shared-KV kernel (launch_qsa_sparse_attn_256<true>) on the same random Q/K/V/top_blocks:
//   - mixed dense/sparse rows (position crossing the top_k threshold),
//   - sparse rows with partial 8-row query tiles,
//   - small M=1..8 decode/verify shapes with independent top_blocks / high union / mixed tails,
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
#include <cstdlib>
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

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::atoi(v) != 0;
}

struct CompareStats {
    double max_abs, mean_abs, max_ref, rel_l2;
    int bad, nan_n;
};

CompareStats compare_out(const std::vector<float>& ref, const std::vector<float>& got) {
    CompareStats st{0.0, 0.0, 0.0, 0.0, 0, 0};
    double sum_d2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++st.nan_n; continue; }
        const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        st.max_abs = std::max(st.max_abs, diff);
        st.mean_abs += diff;
        st.max_ref = std::max(st.max_ref, std::fabs(static_cast<double>(ref[i])));
        if (diff > 2e-2) ++st.bad;
        sum_d2 += diff * diff;
        sum_r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.mean_abs /= static_cast<double>(ref.size());
    st.rel_l2 = std::sqrt(sum_d2 / (sum_r2 + 1e-12));
    return st;
}

struct Shape {
    int M, pos0, n_top_pool;
    bool q4v = false;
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
    if (s.q4v) {
        std::uniform_int_distribution<int> ub(0, 255);
        for (size_t i = 0; i < V.size() / 2; ++i) V[i] = static_cast<int8_t>(ub(rng));
        V.resize(V.size() / 2);
    } else {
        for (auto& v : V) v = static_cast<int8_t>(i8d(rng));
    }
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
    auto* dOutV2 = sycl::malloc_device<float>(Q.size(), d.q);

    d.q.memcpy(dQ, Q.data(), Q.size() * sizeof(float));
    d.q.memcpy(dK, K.data(), K.size());
    d.q.memcpy(dV, V.data(), V.size());
    d.q.memcpy(dKs, Ksc.data(), Ksc.size() * sizeof(sycl::half));
    d.q.memcpy(dVs, Vsc.data(), Vsc.size() * sizeof(sycl::half));
    d.q.memcpy(dTb, top_blocks.data(), top_blocks.size() * sizeof(int32_t));
    d.q.wait();

    // Baseline: current FP32 shared-KV kernel with the same KV codec pair (flag off by default).
    if (s.q4v) {
        b70::launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q4>(
            d.q, dQ, nullptr, nullptr, dK, dKs, dV, dVs, dTb, dOutRef,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    } else {
        b70::launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q8>(
            d.q, dQ, nullptr, nullptr, dK, dKs, dV, dVs, dTb, dOutRef,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    }
    // New XMX tile8-union kernel, launched directly (independent of the env gate).
    if (s.q4v) {
        b70::launch_qsa_sparse_attn_256_xmx_q8<b70::B70_KV_Q4>(
            d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
        b70::launch_qsa_sparse_attn_256_xmx_q8<b70::B70_KV_Q4>(
            d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx2,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    } else {
        b70::launch_qsa_sparse_attn_256_xmx_q8(
            d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
        b70::launch_qsa_sparse_attn_256_xmx_q8(
            d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap, dOutXmx2,
            s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale);
    }
    if (s.M >= 32) {
        // V2 prefill path (B70_QSA_ATTN_XMX_V2): precision-safe BK16 double-V, bit-exact to V1.
        if (s.q4v) {
            b70::launch_qsa_sparse_attn_256_xmx_q8_v2_grf<256, b70::B70_KV_Q4>(
                d.q, dQ, dK, dKs, dV, dVs, dUg, dUm, dUc, union_cap, dOutV2,
                s.M, s.pos0, n_heads, n_kv_heads, scale);
        } else {
            b70::launch_qsa_sparse_attn_256_xmx_q8_v2_grf<256>(
                d.q, dQ, dK, dKs, dV, dVs, dUg, dUm, dUc, union_cap, dOutV2,
                s.M, s.pos0, n_heads, n_kv_heads, scale);
        }
    }
    d.q.wait();

    std::vector<float> ref(Q.size()), got(Q.size()), got2(Q.size()), got_v2(Q.size());
    d.q.memcpy(ref.data(), dOutRef, ref.size() * sizeof(float));
    d.q.memcpy(got.data(), dOutXmx, got.size() * sizeof(float));
    d.q.memcpy(got2.data(), dOutXmx2, got2.size() * sizeof(float));
    if (s.M >= 32) d.q.memcpy(got_v2.data(), dOutV2, got_v2.size() * sizeof(float));
    d.q.wait();

    const CompareStats st = compare_out(ref, got);
    const bool deterministic = (std::memcmp(got.data(), got2.data(), got.size() * sizeof(float)) == 0);
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "shape%s M=%d pos0=%d n_top_pool=%d: max_abs=%.3e mean_abs=%.3e rel_l2=%.3e max_ref=%.3f bad(>2e-2)=%d nan=%d",
                  s.q4v ? " q4v" : "", s.M, s.pos0, s.n_top_pool, st.max_abs, st.mean_abs, st.rel_l2,
                  st.max_ref, st.bad, st.nan_n);
    check(st.nan_n == 0, buf);
    check(st.bad == 0, "all outputs within 2e-2 of the FP32 scalar reference");
    check(st.rel_l2 < 2e-2, "relative L2 drift below 2e-2");
    check(deterministic, "two XMX launches are bit-identical");
    if (s.M >= 32) {
        check(std::memcmp(got.data(), got_v2.data(), got.size() * sizeof(float)) == 0,
              "V2 (B70_QSA_ATTN_XMX_V2) is bit-identical to V1 XMX");
    }

    if (s.M <= 8) {
        const int max_splits = 32;
        const size_t scratch_floats = static_cast<size_t>(s.M) * n_heads * max_splits * (256u + 2u);
        float* dPart = sycl::malloc_device<float>(scratch_floats, d.q);
        float* dOutSplit = sycl::malloc_device<float>(Q.size(), d.q);
        float* dOutSplit2 = sycl::malloc_device<float>(Q.size(), d.q);
        float* dOutDisp = sycl::malloc_device<float>(Q.size(), d.q);
        float* dOutPipe = sycl::malloc_device<float>(Q.size(), d.q);
        for (int n_splits : {32, 7}) {
            const size_t o_floats = static_cast<size_t>(s.M) * n_heads * n_splits * 256u;
            float* part_o = dPart;
            float* part_ms = dPart + o_floats;
            if (s.q4v) {
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8<b70::B70_KV_Q4>(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutSplit,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits);
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8<b70::B70_KV_Q4>(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutSplit2,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits);
            } else {
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutSplit,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits);
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutSplit2,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits);
            }
            d.q.wait();
            std::vector<float> split_got(Q.size()), split_got2(Q.size());
            d.q.memcpy(split_got.data(), dOutSplit, split_got.size() * sizeof(float));
            d.q.memcpy(split_got2.data(), dOutSplit2, split_got2.size() * sizeof(float));
            d.q.wait();
            const CompareStats sst = compare_out(ref, split_got);
            const bool sdet = (std::memcmp(split_got.data(), split_got2.data(),
                                           split_got.size() * sizeof(float)) == 0);
            std::snprintf(buf, sizeof buf,
                          "split M=%d pos0=%d n_top_pool=%d splits=%d: max_abs=%.3e mean_abs=%.3e rel_l2=%.3e bad(>2e-2)=%d nan=%d",
                          s.M, s.pos0, s.n_top_pool, n_splits, sst.max_abs, sst.mean_abs,
                          sst.rel_l2, sst.bad, sst.nan_n);
            check(sst.nan_n == 0, buf);
            check(sst.bad == 0, "split-K XMX outputs within 2e-2 of the FP32 reference");
            check(sst.rel_l2 < 2e-2, "split-K relative L2 drift below 2e-2");
            check(sdet, "two split-K XMX launches are bit-identical");
            if (s.q4v) {
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8<b70::B70_KV_Q4>(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutPipe,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits, true);
            } else {
                b70::launch_qsa_sparse_attn_256_decode_xmx_q8(
                    d.q, dQ, dK, dKs, dV, dVs, dTb, dUg, dUm, dUc, union_cap,
                    part_o, part_ms, dOutPipe,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale, n_splits, true);
            }
            d.q.wait();
            std::vector<float> pipe_got(Q.size());
            d.q.memcpy(pipe_got.data(), dOutPipe, pipe_got.size() * sizeof(float));
            d.q.wait();
            const CompareStats pst = compare_out(ref, pipe_got);
            const bool pexact = (std::memcmp(split_got.data(), pipe_got.data(),
                                             split_got.size() * sizeof(float)) == 0);
            std::snprintf(buf, sizeof buf,
                          "pipe M=%d pos0=%d n_top_pool=%d splits=%d: max_abs=%.3e mean_abs=%.3e rel_l2=%.3e bad(>2e-2)=%d nan=%d",
                          s.M, s.pos0, s.n_top_pool, n_splits, pst.max_abs, pst.mean_abs,
                          pst.rel_l2, pst.bad, pst.nan_n);
            check(pst.nan_n == 0, buf);
            check(pst.bad == 0, "pipe split-K XMX outputs within 2e-2 of the FP32 reference");
            check(pst.rel_l2 < 2e-2, "pipe split-K relative L2 drift below 2e-2");
            check(pexact, "pipe split-K XMX is bit-identical to the V1 split-K XMX kernel");
        }
        if (s.M >= 2 && (env_on("B70_QSA_ATTN_DECODE_XMX") || env_on("B70_QSA_ATTN_DECODE_PIPE"))) {
            // Exercise the env dispatcher path with the graph's argument shape (verify M=2..8).
            if (s.q4v) {
                b70::launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                    d.q, dQ, nullptr, nullptr, dK, dKs, dV, dVs, dTb, dOutDisp,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale,
                    b70::DdTreePlan{}, dUg, dUm, dUc, union_cap, dPart, scratch_floats);
            } else {
                b70::launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q8>(
                    d.q, dQ, nullptr, nullptr, dK, dKs, dV, dVs, dTb, dOutDisp,
                    s.M, s.pos0, kpool, s.n_top_pool, n_heads, n_kv_heads, scale,
                    b70::DdTreePlan{}, dUg, dUm, dUc, union_cap, dPart, scratch_floats);
            }
            d.q.wait();
            std::vector<float> disp(Q.size());
            d.q.memcpy(disp.data(), dOutDisp, disp.size() * sizeof(float));
            d.q.wait();
            const CompareStats dst = compare_out(ref, disp);
            std::snprintf(buf, sizeof buf,
                          "dispatch M=%d pos0=%d: max_abs=%.3e rel_l2=%.3e bad=%d nan=%d",
                          s.M, s.pos0, dst.max_abs, dst.rel_l2, dst.bad, dst.nan_n);
            check(dst.nan_n == 0, buf);
            check(dst.bad == 0, "env-dispatched decode XMX within 2e-2 of the FP32 reference");
            if (env_on("B70_QSA_ATTN_DECODE_PIPE")) {
                const CompareStats pst = compare_out(ref, disp);
                check(pst.nan_n == 0 && pst.bad == 0,
                      "env-dispatched decode pipe XMX within 2e-2 of the FP32 reference");
            }
        }
        sycl::free(dPart, d.q);
        sycl::free(dOutSplit, d.q);
        sycl::free(dOutSplit2, d.q);
        sycl::free(dOutDisp, d.q);
        sycl::free(dOutPipe, d.q);
    }

    sycl::free(dQ, d.q); sycl::free(dK, d.q); sycl::free(dV, d.q);
    sycl::free(dKs, d.q); sycl::free(dVs, d.q); sycl::free(dTb, d.q);
    sycl::free(dUg, d.q); sycl::free(dUm, d.q); sycl::free(dUc, d.q);
    sycl::free(dOutRef, d.q); sycl::free(dOutXmx, d.q); sycl::free(dOutXmx2, d.q);
    sycl::free(dOutV2, d.q);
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
    // Small-M decode/verify shapes (M=1..8): dense, mixed dense/sparse, mixed tails,
    // full 8-row tiles, and divergent top_blocks (high union ~5x512 blocks).
    run_shape(d, {1, 30, 8}, rng);
    run_shape(d, {1, 2048, 32}, rng);
    run_shape(d, {2, 2048, 32}, rng);
    run_shape(d, {3, 2051, 32}, rng);
    run_shape(d, {5, 2047, 512}, rng);
    run_shape(d, {5, 8192, 512}, rng);
    run_shape(d, {8, 300, 8}, rng);
    run_shape(d, {8, 2048, 64}, rng);
    // q4v (K q8_0 + V packed nibbles) on the same shapes: shared-KV reference vs XMX prefill/decode.
    run_shape(d, {24, 30, 8, true}, rng);
    run_shape(d, {40, 2048, 32, true}, rng);
    run_shape(d, {1, 30, 8, true}, rng);
    run_shape(d, {1, 2048, 32, true}, rng);
    run_shape(d, {2, 2048, 32, true}, rng);
    run_shape(d, {5, 8192, 512, true}, rng);
    run_shape(d, {8, 300, 8, true}, rng);
    if (failures) {
        std::printf("QSA SPARSE XMX GPU TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL QSA SPARSE XMX GPU TESTS PASSED\n");
    return 0;
}
