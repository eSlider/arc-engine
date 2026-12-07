// moe_iq_grouped_gpu_test.cpp — GPU correctness gate for the E14 weight-once
// grouped IQ MoE prefill path.
//
// The grouped path may only replace the scalar per-(token, expert) kernels if it
// reproduces them BIT-FOR-BIT: same group decode, same per-lane fp32 order, same
// ascending-k weighted reduce. This test builds random IQ2/IQ3 weight bytes (all
// scale exponents normalised to 1.0), routes M >= 33 tokens over a small expert
// set, and compares:
//
//   scalar  : launch_moe_gate_up_act_scalar + launch_moe_down_reduce_scalar
//   grouped : launch_moe_ffn_iq_grouped
//   cpu     : dequant + double dot per (token, expert, row)
//
// Scalar == grouped must hold exactly (memcmp); both must sit within 2e-4
// relative of the CPU reference.
//
// Build (AOT G21, same toolchain as the engine):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 \
//        b70-engine/tests/moe_iq_grouped_gpu_test.cpp -o /tmp/moe_iq_gpu_test
// Run:
//   /tmp/moe_iq_gpu_test
#include "device.hpp"
#include "xe2_gemv.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHidden = 512;  // E
constexpr int kFF     = 256;  // FF_exp
constexpr int kExperts = 8;
constexpr int kTopK    = 3;
constexpr int kM       = 40;  // prefill-sized, > kMoeIqMt

std::vector<uint8_t> random_iq_weights(uint32_t type, int rows, int k, std::mt19937& rng) {
    const size_t bb = b70::iq_block_bytes(type);
    const int nb = k / 256;
    const size_t rb = static_cast<size_t>(nb) * bb;
    std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
    std::uniform_int_distribution<int> by(0, 255);
    for (auto& b : w) b = static_cast<uint8_t>(by(rng));
    // Normalise scales to 1.0 so random payload bytes stay in a sane fp32 range.
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
            if (type == b70::GGML_IQ1_M) {
                for (int i = 48; i < 56; ++i) blk[i] = 0;
                blk[53] = 0xC0;
                blk[55] = 0x30;
            } else {
                blk[0] = 0x00;
                blk[1] = 0x3C; // f16 1.0
            }
        }
    }
    return w;
}

template <uint32_t T>
void check_type(b70::DeviceContext& d, std::mt19937& rng) {
    const size_t gu_rb = b70::ggml_row_bytes(T, kHidden);
    const size_t dn_rb = b70::ggml_row_bytes(T, kFF);
    // Fused gate+up layout [2*FF, E] per expert, as the qwen4 graph passes it (W_up == nullptr).
    auto Wgu = random_iq_weights(T, kExperts * 2 * kFF, kHidden, rng);
    // W_down is [E rows, FF_exp] per expert (output dim = hidden), unlike gate/up.
    auto Wdn = random_iq_weights(T, kExperts * kHidden, kFF, rng);

    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    std::vector<float> X(static_cast<size_t>(kM) * kHidden);
    for (auto& v : X) v = xd(rng);
    std::vector<int32_t> ids(static_cast<size_t>(kM) * kTopK);
    std::vector<float> wts(static_cast<size_t>(kM) * kTopK);
    for (int m = 0; m < kM; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            ids[static_cast<size_t>(m) * kTopK + k] = (m * 5 + k * 3) % kExperts;
            wts[static_cast<size_t>(m) * kTopK + k] = 0.1f + 0.01f * static_cast<float>((m + k) % 9);
        }
    }

    auto* dWgu = sycl::malloc_device<uint8_t>(Wgu.size(), d.q);
    auto* dWdn = sycl::malloc_device<uint8_t>(Wdn.size(), d.q);
    auto* dX   = sycl::malloc_device<float>(X.size(), d.q);
    auto* dIds = sycl::malloc_device<int32_t>(ids.size(), d.q);
    auto* dWts = sycl::malloc_device<float>(wts.size(), d.q);
    auto* dActS = sycl::malloc_device<float>(static_cast<size_t>(kM) * kTopK * kFF, d.q);
    auto* dActG = sycl::malloc_device<float>(static_cast<size_t>(kM) * kTopK * kFF, d.q);
    auto* dOutS = sycl::malloc_device<float>(static_cast<size_t>(kM) * kHidden, d.q);
    auto* dOutG = sycl::malloc_device<float>(static_cast<size_t>(kM) * kHidden, d.q);
    d.q.memcpy(dWgu, Wgu.data(), Wgu.size());
    d.q.memcpy(dWdn, Wdn.data(), Wdn.size());
    d.q.memcpy(dX, X.data(), X.size() * sizeof(float));
    d.q.memcpy(dIds, ids.data(), ids.size() * sizeof(int32_t));
    d.q.memcpy(dWts, wts.data(), wts.size() * sizeof(float));
    d.q.wait();

    // Scalar path (exact reference for the pre-E14 prefill).
    b70::launch_moe_gate_up_act_scalar(d.q, T, false, dWgu, nullptr, dX, dIds, dActS,
                                       kM, kTopK, kFF, kHidden, 0, kExperts);
    b70::launch_moe_down_reduce_scalar(d.q, T, dWdn, dActS, dIds, dWts, dOutS,
                                       kM, kTopK, kHidden, kFF, false, 0, kExperts);

    // Grouped path.
    b70::launch_moe_ffn_iq_grouped(d.q, T, T, false, dWgu, nullptr, dWdn, dX, dIds, dWts,
                                   dActG, dOutG, kM, kTopK, kFF, kHidden, false, 0, kExperts);
    d.q.wait();

    std::vector<float> actS(static_cast<size_t>(kM) * kTopK * kFF), actG(actS.size());
    std::vector<float> outS(static_cast<size_t>(kM) * kHidden), outG(outS.size());
    d.q.memcpy(actS.data(), dActS, actS.size() * sizeof(float));
    d.q.memcpy(actG.data(), dActG, actG.size() * sizeof(float));
    d.q.memcpy(outS.data(), dOutS, outS.size() * sizeof(float));
    d.q.memcpy(outG.data(), dOutG, outG.size() * sizeof(float));
    d.q.wait();

    int act_diff = 0, out_diff = 0;
    for (size_t i = 0; i < actS.size(); ++i) {
        if (std::memcmp(&actS[i], &actG[i], sizeof(float)) != 0) ++act_diff;
    }
    for (size_t i = 0; i < outS.size(); ++i) {
        if (std::memcmp(&outS[i], &outG[i], sizeof(float)) != 0) ++out_diff;
    }

    // CPU reference (double dot) on the first few tokens: bounds both paths.
    // Random IQ payloads give huge signed sums, so a plain relative error is
    // meaningless under cancellation; bound by the sum of |terms| instead.
    struct Dot { double v; double l1; };
    auto cpu_dot = [&](const uint8_t* rowp, int k, const float* x) -> Dot {
        Dot out{0.0, 0.0};
        std::vector<float> dq(256);
        for (int b = 0; b < k / 256; ++b) {
            b70::dequant_row(T, rowp + static_cast<size_t>(b) * b70::iq_block_bytes(T), dq.data(), 256);
            for (int i = 0; i < 256; ++i) {
                const double term = static_cast<double>(dq[i]) * x[b * 256 + i];
                out.v += term;
                out.l1 += std::fabs(term);
            }
        }
        return out;
    };
    double max_rel = 0.0;
    for (int m = 0; m < 3; ++m) {
        for (int r = 0; r < kFF; r += 29) {
            const int k = m % kTopK;
            const int eid = ids[static_cast<size_t>(m) * kTopK + k];
            const uint8_t* base = Wgu.data() + static_cast<size_t>(eid) * (gu_rb * 2 * kFF);
            const Dot g = cpu_dot(base + static_cast<size_t>(r) * gu_rb, kHidden,
                                  X.data() + static_cast<size_t>(m) * kHidden);
            const Dot u = cpu_dot(base + static_cast<size_t>(kFF + r) * gu_rb, kHidden,
                                  X.data() + static_cast<size_t>(m) * kHidden);
            const double sup = std::fabs(g.v) * u.l1 + std::fabs(u.v) * g.l1;
            const double ref = (g.v / (1.0 + std::exp(-g.v))) * u.v;
            const double got = actS[(static_cast<size_t>(m) * kTopK + k) * kFF + r];
            max_rel = std::max(max_rel, std::fabs(got - ref) / (1.0 + sup + std::fabs(ref)));
        }
        for (int r = 0; r < kHidden; r += 37) {
            double ref = 0.0, scale = 1.0;
            for (int k = 0; k < kTopK; ++k) {
                const int eid = ids[static_cast<size_t>(m) * kTopK + k];
                const uint8_t* rowp = Wdn.data() + static_cast<size_t>(eid * kHidden + r) * dn_rb;
                const double wt = wts[static_cast<size_t>(m) * kTopK + k];
                const Dot d = cpu_dot(rowp, kFF, actS.data() + (static_cast<size_t>(m) * kTopK + k) * kFF);
                ref += wt * d.v;
                scale += std::fabs(wt) * d.l1;
            }
            const double got = outS[static_cast<size_t>(m) * kHidden + r];
            max_rel = std::max(max_rel, std::fabs(got - ref) / scale);
        }
    }

    std::printf("type=%-8s act_diff=%d/%zu out_diff=%d/%zu cpu_rel=%.2e\n",
                b70::ggml_type_name(T), act_diff, actS.size(), out_diff, outS.size(), max_rel);
    if (act_diff || out_diff) {
        for (size_t i = 0, shown = 0; i < actS.size() && shown < 6; ++i) {
            if (std::memcmp(&actS[i], &actG[i], sizeof(float)) != 0) {
                std::printf("  act[%zu] slot=%zu row=%zu  scalar=%.8g grouped=%.8g\n",
                            i, i / kFF, i % kFF, actS[i], actG[i]);
                ++shown;
            }
        }
        for (size_t i = 0, shown = 0; i < outS.size() && shown < 6; ++i) {
            if (std::memcmp(&outS[i], &outG[i], sizeof(float)) != 0) {
                std::printf("  out[%zu] m=%zu col=%zu  scalar=%.8g grouped=%.8g\n",
                            i, i / kHidden, i % kHidden, outS[i], outG[i]);
                ++shown;
            }
        }
    }
    if (act_diff != 0 || out_diff != 0) {
        std::printf("FAIL: grouped IQ MoE path is not bit-identical to the scalar path\n");
        std::exit(1);
    }
    if (!(max_rel <= 2e-4)) {
        std::printf("FAIL: both paths drifted from the CPU reference\n");
        std::exit(1);
    }

    sycl::free(dWgu, d.q);
    sycl::free(dWdn, d.q);
    sycl::free(dX, d.q);
    sycl::free(dIds, d.q);
    sycl::free(dWts, d.q);
    sycl::free(dActS, d.q);
    sycl::free(dActG, d.q);
    sycl::free(dOutS, d.q);
    sycl::free(dOutG, d.q);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    std::mt19937 rng(20261207);
    check_type<b70::GGML_IQ2_XXS>(d, rng);
    check_type<b70::GGML_IQ2_XS>(d, rng);
    check_type<b70::GGML_IQ2_S>(d, rng);
    check_type<b70::GGML_IQ3_XXS>(d, rng);
    check_type<b70::GGML_IQ3_S>(d, rng);
    check_type<b70::GGML_IQ1_S>(d, rng);
    check_type<b70::GGML_IQ1_M>(d, rng);
    std::printf("ALL MOE IQ GROUPED GPU TESTS PASSED\n");
    return 0;
}
