// moe_iq3_dpas_gpu_test.cpp — GPU correctness gate for the Wave-15K IQ3_S/IQ3_XXS
// MoE ESIMD DPAS decode path.
//
// Checks, per quant type and per FF_local used by Qwen4 (256 = TP2 FF-split,
// 512 = single card):
//   1. repack -> unrepack is a byte-identical round trip (weight memcmp == 0);
//   2. DPAS output vs the current scalar per-(token, expert) path
//      (launch_moe_gate_up_act_scalar + launch_moe_down_reduce_scalar).
//
// The DPAS kernels accumulate in a different fp32 order than the scalar GEMV, so
// (2) reports the exact bit-diff count and bounds the deviation; byte equality is
// not expected from a different dot-product order. Token-level parity is gated
// end-to-end by the B70_IQ3_MOE_DPAS=0|1 TOKENS md5 run.
//
// Build (AOT G21, same toolchain as the engine):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 \
//        -Ishared b70-engine/tests/moe_iq3_dpas_gpu_test.cpp -o /tmp/moe_iq3_dpas_test
// Run:
//   /tmp/moe_iq3_dpas_test
#include "device.hpp"
#include "xe2_gemv.hpp"
#include "xe2_iq3_moe_dpas_m8.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHidden = 2048;  // E
constexpr int kExperts = 8;
constexpr int kTopK = 8;
constexpr int kM = 8;          // decode / verify block

constexpr int kRows = 8, kSlots = kRows * kTopK, kMaxFF = 512;

std::vector<uint8_t> random_iq3_weights(uint32_t type, int rows, int k, std::mt19937& rng) {
    const size_t bb = b70::iq_block_bytes(type);
    const int nb = k / 256;
    const size_t rb = static_cast<size_t>(nb) * bb;
    std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
    std::uniform_int_distribution<int> by(0, 255);
    for (auto& b : w) b = static_cast<uint8_t>(by(rng));
    // Normalise the block scale to f16 1.0 so random payload bytes stay in range.
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
            blk[0] = 0x00;
            blk[1] = 0x3C;  // f16 1.0
        }
    }
    return w;
}

template <uint32_t T>
void check_ff(b70::DeviceContext& d, int ff, std::mt19937& rng) {
    const size_t gu_rb = b70::ggml_row_bytes(T, kHidden);
    const size_t dn_rb = b70::ggml_row_bytes(T, ff);
    auto Wgu = random_iq3_weights(T, kExperts * ff, kHidden, rng);
    auto Wup = random_iq3_weights(T, kExperts * ff, kHidden, rng);
    auto Wdn = random_iq3_weights(T, kExperts * kHidden, ff, rng);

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
    auto* dWup = sycl::malloc_device<uint8_t>(Wup.size(), d.q);
    auto* dWdn = sycl::malloc_device<uint8_t>(Wdn.size(), d.q);
    auto* dX   = sycl::malloc_device<float>(X.size(), d.q);
    auto* dIds = sycl::malloc_device<int32_t>(ids.size(), d.q);
    auto* dWts = sycl::malloc_device<float>(wts.size(), d.q);
    auto* dActS = sycl::malloc_device<float>(static_cast<size_t>(kM) * kTopK * ff, d.q);
    auto* dOutS = sycl::malloc_device<float>(static_cast<size_t>(kM) * kHidden, d.q);
    auto* dOutD = sycl::malloc_device<float>(static_cast<size_t>(kM) * kHidden, d.q);

    // DPAS scratch (same sizes as Qwen4Graph::KquantMoeStorage).
    auto* dSlot = sycl::malloc_device<float>(static_cast<size_t>(kSlots) * kHidden, d.q);
    auto* dPx   = sycl::malloc_device<sycl::half>(static_cast<size_t>(kRows) * kHidden, d.q);
    auto* dSx   = sycl::malloc_device<float>(static_cast<size_t>(kRows) * (kHidden / 32), d.q);
    auto* dActH = sycl::malloc_device<sycl::half>(static_cast<size_t>(kSlots) * kMaxFF, d.q);
    auto* dExp  = sycl::malloc_device<int32_t>(kSlots, d.q);
    auto* dCnt  = sycl::malloc_device<int32_t>(kSlots, d.q);
    auto* dTok  = sycl::malloc_device<int32_t>(static_cast<size_t>(kSlots) * kRows, d.q);
    auto* dSid  = sycl::malloc_device<int32_t>(static_cast<size_t>(kSlots) * kRows, d.q);
    auto* dUniq = sycl::malloc_device<int32_t>(1, d.q);
    auto* dGs   = sycl::malloc_device<uint32_t>(b70::iq3_moe_dpas::iq3s_hf.size(), d.q);
    auto* dGx   = sycl::malloc_device<uint32_t>(b70::iq3_moe_dpas::iq3xxs_hf.size(), d.q);

    d.q.memcpy(dWgu, Wgu.data(), Wgu.size());
    d.q.memcpy(dWup, Wup.data(), Wup.size());
    d.q.memcpy(dWdn, Wdn.data(), Wdn.size());
    d.q.memcpy(dX, X.data(), X.size() * sizeof(float));
    d.q.memcpy(dIds, ids.data(), ids.size() * sizeof(int32_t));
    d.q.memcpy(dWts, wts.data(), wts.size() * sizeof(float));
    d.q.memcpy(dGs, b70::iq3_moe_dpas::iq3s_hf.data(), b70::iq3_moe_dpas::iq3s_hf.size() * sizeof(uint32_t));
    d.q.memcpy(dGx, b70::iq3_moe_dpas::iq3xxs_hf.data(), b70::iq3_moe_dpas::iq3xxs_hf.size() * sizeof(uint32_t));
    d.q.wait();

    // Scalar reference on the raw GGUF bytes.
    b70::launch_moe_gate_up_act_scalar(d.q, T, false, dWgu, dWup, dX, dIds, dActS,
                                       kM, kTopK, ff, kHidden, 0, kExperts);
    b70::launch_moe_down_reduce_scalar(d.q, T, dWdn, dActS, dIds, dWts, dOutS,
                                       kM, kTopK, kHidden, ff, false, 0, kExperts);
    d.q.wait();

    // Repack in place, run DPAS, then unrepack and verify the round trip byte-for-byte.
    const bool rp1 = b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(d.q, T, dWgu, kExperts, ff, kHidden);
    const bool rp2 = b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(d.q, T, dWup, kExperts, ff, kHidden);
    const bool rp3 = b70::iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace(d.q, T, dWdn, kExperts, kHidden, ff);
    if (!rp1 || !rp2 || !rp3) {
        std::printf("FAIL: repack refused type=%s ff=%d\n", b70::ggml_type_name(T), ff);
        std::exit(1);
    }

    b70::kquant_moe_dpas::MoeDpasScratchM8 base{
        .d_n_unique = dUniq, .d_u_exp = dExp, .d_u_cnt = dCnt, .d_u_tok = dTok,
        .d_u_slot = dSid, .d_px = dPx, .d_sx_t = dSx, .d_act_hf = dActH, .d_down_slot = dSlot};
    b70::iq3_moe_dpas::MoeIq3ScratchM8 ws{base, dGs, dGx};

    auto ev = b70::iq3_moe_dpas::launch_iq3_moe_ffn_dpas_m8(
        d.q, T, T, dWgu, dWup, dWdn, dX, dIds, dWts, dOutD, ws,
        kM, kTopK, kHidden, ff, kHidden, false, 0, kExperts);
    ev.pack.wait();
    ev.gate_up.wait();
    ev.down.wait();
    ev.reduce.wait();

    const bool up1 = b70::iq3_moe_dpas::unrepack_iq3_from_xmx_gpu_inplace(d.q, T, dWgu, kExperts, ff, kHidden);
    const bool up2 = b70::iq3_moe_dpas::unrepack_iq3_from_xmx_gpu_inplace(d.q, T, dWup, kExperts, ff, kHidden);
    const bool up3 = b70::iq3_moe_dpas::unrepack_iq3_from_xmx_gpu_inplace(d.q, T, dWdn, kExperts, kHidden, ff);

    std::vector<uint8_t> gu_rt(Wgu.size()), up_rt(Wup.size()), dn_rt(Wdn.size());
    d.q.memcpy(gu_rt.data(), dWgu, gu_rt.size());
    d.q.memcpy(up_rt.data(), dWup, up_rt.size());
    d.q.memcpy(dn_rt.data(), dWdn, dn_rt.size());
    std::vector<float> outS(static_cast<size_t>(kM) * kHidden), outD(outS.size());
    d.q.memcpy(outS.data(), dOutS, outS.size() * sizeof(float));
    d.q.memcpy(outD.data(), dOutD, outD.size() * sizeof(float));
    d.q.wait();

    const bool rt_ok = up1 && up2 && up3 &&
                       std::memcmp(gu_rt.data(), Wgu.data(), Wgu.size()) == 0 &&
                       std::memcmp(up_rt.data(), Wup.data(), Wup.size()) == 0 &&
                       std::memcmp(dn_rt.data(), Wdn.data(), Wdn.size()) == 0;

    int bit_diff = 0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < outS.size(); ++i) {
        if (std::memcmp(&outS[i], &outD[i], sizeof(float)) != 0) ++bit_diff;
        const double a = static_cast<double>(outS[i]);
        const double b = static_cast<double>(outD[i]);
        max_abs = std::max(max_abs, std::fabs(a - b));
        max_rel = std::max(max_rel, std::fabs(a - b) / (1.0 + std::fabs(a)));
    }

    std::printf("type=%-8s ff=%-3d roundtrip=%s out_bits_diff=%d/%zu max_abs=%.3e max_rel=%.3e\n",
                b70::ggml_type_name(T), ff, rt_ok ? "OK" : "FAIL", bit_diff, outS.size(), max_abs, max_rel);
    if (bit_diff) {
        for (size_t i = 0, shown = 0; i < outS.size() && shown < 4; ++i) {
            if (std::memcmp(&outS[i], &outD[i], sizeof(float)) != 0) {
                std::printf("  out[%zu] m=%zu col=%zu  scalar=%.9g dpas=%.9g\n",
                            i, i / kHidden, i % kHidden, outS[i], outD[i]);
                ++shown;
            }
        }
    }

    sycl::free(dWgu, d.q);
    sycl::free(dWup, d.q);
    sycl::free(dWdn, d.q);
    sycl::free(dX, d.q);
    sycl::free(dIds, d.q);
    sycl::free(dWts, d.q);
    sycl::free(dActS, d.q);
    sycl::free(dOutS, d.q);
    sycl::free(dOutD, d.q);
    sycl::free(dSlot, d.q);
    sycl::free(dPx, d.q);
    sycl::free(dSx, d.q);
    sycl::free(dActH, d.q);
    sycl::free(dExp, d.q);
    sycl::free(dCnt, d.q);
    sycl::free(dTok, d.q);
    sycl::free(dSid, d.q);
    sycl::free(dUniq, d.q);
    sycl::free(dGs, d.q);
    sycl::free(dGx, d.q);

    if (!rt_ok) {
        std::printf("FAIL: IQ3 repack/unrepack round trip is not byte-identical\n");
        std::exit(1);
    }
    if (!(max_rel <= 2e-5)) {
        std::printf("FAIL: DPAS drifted from the scalar path\n");
        std::exit(1);
    }
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    std::mt19937 rng(20261211);
    for (int ff : {256, 512}) {
        check_ff<b70::GGML_IQ3_S>(d, ff, rng);
        check_ff<b70::GGML_IQ3_XXS>(d, ff, rng);
    }
    std::printf("PASS: IQ3 MoE DPAS round trip + scalar agreement\n");
    return 0;
}
