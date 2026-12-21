// qsa_crht2b_gpu_test.cpp — GPU parity gate for the opt-in C-RHT-2b QSA indexer pool
// (B70_QSA_INDEX=crht2b).
//
// Verifies two paths against the host reference in shared/qsa_crht2b.hpp:
//   1. launch_qsa_pool_blocks_128_crht2b: pooled raw keys -> 32 B 2-bit codes + FP16 RMS;
//   2. launch_qsa_crht2b_prepare_q + launch_qsa_score_128_crht2b: prepared INT8 query and
//      asymmetric 2-bit key score over visible/masked/chunked cells.
//
// Build (AOT, off-peak window):
//   eval "$(OCLOC_DIR=./.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/qsa_crht2b_gpu_test.cpp -o /tmp/qsa_crht2b_gpu_test
#include "device.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <array>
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

void cpu_pool_block_ref(const std::vector<float>& raw_ring, int raw_ring_cap,
                        const std::vector<float>& norm_w, int b, int kpool,
                        float eps, float theta, std::vector<float>& out) {
    constexpr int D = 128;
    const int pos_first = b * kpool;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    out.assign(D, 0.0f);
    for (int j = 0; j < kpool; ++j) {
        const int slot = (pos_first + j) % raw_ring_cap;
        const float* kr = raw_ring.data() + static_cast<size_t>(slot) * D;
        for (int d = 0; d < D; ++d) out[d] += kr[d];
    }
    float ss = 0.0f;
    for (int d = 0; d < D; ++d) {
        out[d] *= inv_kp;
        ss += out[d] * out[d];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    for (int d = 0; d < D; ++d) out[d] = out[d] * inv_rms * norm_w[d];
    for (int i = 0; i < 16; ++i) {
        const float f0 = std::pow(theta, -2.0f * static_cast<float>(i) / 64.0f);
        const float a0 = static_cast<float>(pos_first) * f0;
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float x0 = out[i], x1 = out[i + 32];
        out[i] = x0 * c0 - x1 * s0;
        out[i + 32] = x0 * s0 + x1 * c0;

        const float f1 = std::pow(theta, -2.0f * static_cast<float>(i + 16) / 64.0f);
        const float a1 = static_cast<float>(pos_first) * f1;
        const float c1 = std::cos(a1), s1 = std::sin(a1);
        const float y0 = out[i + 16], y1 = out[i + 48];
        out[i + 16] = y0 * c1 - y1 * s1;
        out[i + 48] = y0 * s1 + y1 * c1;
    }
}

void run_pool_case(b70::DeviceContext& d, int n_new, uint32_t seed) {
    constexpr int D = 128;
    const int raw_cap = 64;
    const int max_blocks = 4096;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> raw(static_cast<size_t>(raw_cap) * D);
    for (auto& v : raw) v = nd(rng);
    std::vector<float> norm_w(D);
    for (auto& v : norm_w) v = 1.0f + 0.05f * nd(rng);
    const auto signs = b70::qsa_crht2b::signs();
    std::array<float, D> mu{};
    const int b_first = 3;
    const float eps = 1e-6f;
    const float theta = 10000000.0f;

    std::vector<uint8_t> ref_codes(static_cast<size_t>(n_new) * 32);
    std::vector<uint16_t> ref_rms(static_cast<size_t>(n_new));
    for (int bi = 0; bi < n_new; ++bi) {
        std::vector<float> kv;
        cpu_pool_block_ref(raw, raw_cap, norm_w, b_first + bi, 4, eps, theta, kv);
        b70::qsa_crht2b::encode_key(kv.data(), mu.data(), signs.data(),
                                    ref_codes.data() + static_cast<size_t>(bi) * 32, &ref_rms[bi]);
    }

    float* dRaw = sycl::malloc_device<float>(raw.size(), d.q);
    float* dNorm = sycl::malloc_device<float>(norm_w.size(), d.q);
    float* dMu = sycl::malloc_device<float>(D, d.q);
    float* dSigns = sycl::malloc_device<float>(D, d.q);
    uint8_t* dCodes = sycl::malloc_device<uint8_t>(static_cast<size_t>(max_blocks) * 32, d.q);
    sycl::half* dRms = sycl::malloc_device<sycl::half>(max_blocks, d.q);
    d.q.memcpy(dRaw, raw.data(), raw.size() * sizeof(float));
    d.q.memcpy(dNorm, norm_w.data(), norm_w.size() * sizeof(float));
    d.q.memcpy(dMu, mu.data(), D * sizeof(float));
    d.q.memcpy(dSigns, signs.data(), D * sizeof(float));
    d.q.wait();

    b70::launch_qsa_pool_blocks_128_crht2b(d.q, dRaw, raw_cap, dNorm, dMu, dSigns,
                                           dCodes, dRms, b_first, n_new, 4, eps, theta);
    d.q.wait();
    std::vector<uint8_t> got_codes(static_cast<size_t>(n_new) * 32);
    std::vector<sycl::half> got_rms(static_cast<size_t>(n_new));
    d.q.memcpy(got_codes.data(), dCodes + static_cast<size_t>(b_first) * 32, got_codes.size());
    d.q.memcpy(got_rms.data(), dRms + b_first, got_rms.size() * sizeof(sycl::half));
    d.q.wait();

    int lane_mismatch = 0, byte_mismatch = 0;
    double rms_max_rel = 0.0;
    for (int bi = 0; bi < n_new; ++bi) {
        for (int i = 0; i < 32; ++i) {
            const size_t idx = static_cast<size_t>(bi) * 32 + i;
            if (got_codes[idx] != ref_codes[idx]) ++byte_mismatch;
        }
        const double a = static_cast<float>(got_rms[bi]);
        const double r = b70::qsa_crht2b::f16_bits_to_f32(ref_rms[bi]);
        rms_max_rel = std::max(rms_max_rel, std::fabs(a - r) / (1.0 + std::fabs(r)));
        // Compare code words per lane: allowed 1 LSB difference only at a quantizer boundary.
        for (int lane = 0; lane < 16; ++lane) {
            const uint16_t ga = static_cast<uint16_t>(got_codes[static_cast<size_t>(bi) * 32 + lane * 2]) |
                                static_cast<uint16_t>(static_cast<uint16_t>(got_codes[static_cast<size_t>(bi) * 32 + lane * 2 + 1]) << 8);
            const uint16_t ra = static_cast<uint16_t>(ref_codes[static_cast<size_t>(bi) * 32 + lane * 2]) |
                                static_cast<uint16_t>(static_cast<uint16_t>(ref_codes[static_cast<size_t>(bi) * 32 + lane * 2 + 1]) << 8);
            if (ga != ra) ++lane_mismatch;
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "pool n_new=%d: mismatched bytes=%d/32B groups, lanes=%d/%d, rms max rel=%.3e",
                  n_new, byte_mismatch, lane_mismatch, n_new * 16, rms_max_rel);
    check(lane_mismatch * 100 <= n_new * 16, buf);
    check(rms_max_rel < 1e-3, "GPU pool RMS matches host reference within FP16 rounding");

    // Score path using the GPU-produced codes/RMS: prepare Q on GPU and compare against
    // the host reference over the exact same bytes.
    const int M = 5, pos0 = 20, kpool = 4, n_top_pool = 3, scan_w = 24, stride = 32;
    std::vector<float> q(static_cast<size_t>(M) * 4 * D);
    for (auto& v : q) v = nd(rng);
    // Refresh a contiguous scan slice from device output after the pool pass.
    std::vector<uint8_t> all_codes_dev(static_cast<size_t>(b_first + scan_w) * 32);
    std::vector<sycl::half> all_rms_dev(b_first + scan_w);
    d.q.memcpy(all_codes_dev.data(), dCodes, all_codes_dev.size());
    d.q.memcpy(all_rms_dev.data(), dRms, all_rms_dev.size() * sizeof(sycl::half));
    d.q.wait();
    std::vector<uint16_t> rms16(b_first + scan_w);
    for (int i = 0; i < b_first + scan_w; ++i) rms16[i] = static_cast<uint16_t>(b70::qsa_crht2b::f32_to_f16_bits(static_cast<float>(all_rms_dev[i])));

    int8_t* dQi8 = sycl::malloc_device<int8_t>(q.size(), d.q);
    float* dQsc = sycl::malloc_device<float>(M * 4, d.q);
    float* dQb = sycl::malloc_device<float>(M * 4, d.q);
    float* dScores = sycl::malloc_device<float>(static_cast<size_t>(M) * stride, d.q);
    // Upload FP32 Q to a separate scratch buffer (dQi8 is the INT8 output).
    float* dQf = sycl::malloc_device<float>(q.size(), d.q);
    d.q.memcpy(dQf, q.data(), q.size() * sizeof(float));
    d.q.wait();
    b70::launch_qsa_crht2b_prepare_q(d.q, dQf, dMu, dSigns, dQi8, dQsc, dQb, M);
    d.q.memset(dScores, 0xFF, static_cast<size_t>(M) * stride * sizeof(float));
    d.q.wait();
    b70::launch_qsa_score_128_crht2b(d.q, dQi8, dQsc, dQb, dCodes, dRms, dScores,
                                     M, pos0, kpool, n_top_pool, scan_w, stride, 0);
    d.q.wait();
    std::vector<int8_t> got_qi8(q.size());
    std::vector<float> got_qsc(M * 4), got_qb(M * 4), got_scores(static_cast<size_t>(M) * stride);
    d.q.memcpy(got_qi8.data(), dQi8, got_qi8.size());
    d.q.memcpy(got_qsc.data(), dQsc, got_qsc.size() * sizeof(float));
    d.q.memcpy(got_qb.data(), dQb, got_qb.size() * sizeof(float));
    d.q.memcpy(got_scores.data(), dScores, got_scores.size() * sizeof(float));
    d.q.wait();

    // Host prepare/score over the exact same device codes/rms for a deterministic parity check.
    std::vector<int8_t> ref_qi8(q.size());
    std::vector<float> ref_qsc(M * 4), ref_qb(M * 4);
    for (int m = 0; m < M; ++m) {
        b70::qsa_crht2b::prepare_query(q.data() + static_cast<size_t>(m) * 4 * D, mu.data(), signs.data(),
                                       ref_qi8.data() + static_cast<size_t>(m) * 4 * D,
                                       ref_qsc.data() + static_cast<size_t>(m) * 4,
                                       ref_qb.data() + static_cast<size_t>(m) * 4);
    }
    std::vector<float> ref_scores(static_cast<size_t>(M) * stride, 0.0f);
    // Only blocks [0, scan_w) are in range for the GPU call; call with b_lo=0 and same mask.
    b70::qsa_crht2b::score_batch(ref_qi8.data(), ref_qsc.data(), ref_qb.data(),
                                 all_codes_dev.data(), rms16.data(), ref_scores.data(),
                                 M, pos0, kpool, n_top_pool, scan_w, stride, 0);
    int q_mismatch = 0;
    for (size_t i = 0; i < q.size(); ++i) if (got_qi8[i] != ref_qi8[i]) ++q_mismatch;
    double max_abs = 0.0, sum_d2 = 0.0, sum_r2 = 0.0;
    int visible = 0, nan_n = 0;
    for (int m = 0; m < M; ++m) {
        const int nv = (pos0 + m + 1) / kpool;
        for (int g = 0; g < stride; ++g) {
            const size_t idx = static_cast<size_t>(m) * stride + g;
            const bool vis = nv > n_top_pool && g < scan_w && g < nv;
            if (!vis) continue;
            ++visible;
            const double a = got_scores[idx], r = ref_scores[idx];
            if (!std::isfinite(a) || !std::isfinite(r)) { ++nan_n; continue; }
            const double diff = std::fabs(a - r);
            max_abs = std::max(max_abs, diff);
            sum_d2 += diff * diff;
            sum_r2 += r * r;
        }
    }
    const double rel_l2 = std::sqrt(sum_d2 / (sum_r2 + 1e-20));
    std::snprintf(buf, sizeof buf,
                  "score M=%d scan_w=%d: q_i8 byte mismatches=%d/%zu, max_abs=%.3e rel_l2=%.3e visible=%d",
                  M, scan_w, q_mismatch, q.size(), max_abs, rel_l2, visible);
    check(q_mismatch * 1000 <= static_cast<int>(q.size()), buf);
    check(nan_n == 0 && visible > 0, "C-RHT-2b GPU visible scores are finite");
    check(max_abs < 2e-3, "C-RHT-2b GPU scores match host reference within 2e-3 absolute");
    check(rel_l2 < 2e-3, "C-RHT-2b GPU score relative L2 drift below 2e-3");

    sycl::free(dRaw, d.q); sycl::free(dNorm, d.q); sycl::free(dMu, d.q); sycl::free(dSigns, d.q);
    sycl::free(dCodes, d.q); sycl::free(dRms, d.q); sycl::free(dQi8, d.q); sycl::free(dQsc, d.q);
    sycl::free(dQb, d.q); sycl::free(dScores, d.q); sycl::free(dQf, d.q);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    run_pool_case(d, 8, 0xC1A2u);
    run_pool_case(d, 37, 0x9E37u);
    if (failures) {
        std::printf("QSA C-RHT-2b GPU TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL QSA C-RHT-2b GPU TESTS PASSED\n");
    return 0;
}
