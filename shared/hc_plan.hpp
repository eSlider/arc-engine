#pragma once
// shared/hc_plan.hpp — Qwen4 hyper-connection chain: kernels-per-stage plan.
//
// The HC mixer runs twice per layer (attention, FFN). Its stages are
//   hc_post_combine(+grouped RMSNorm) -> hc_down(+inject, 2*sigmoid)+SiLU -> hc_up(+pre-gated mean)
// Two device-wide dependencies tie the stages together: `xn` between combine and
// down, and the hc_lr-wide `lo` vector between down and up. Neither pair can
// share a kernel without a grid barrier, so one launch per stage is the floor.
// The only question a stage launcher has to answer is whether it actually costs
// one launch: the wide-batch XMX family spends three (split_x -> XMX GEMM ->
// k-split reduce) because it stages X as BF16 parts.
//
// Every width the decode loop can reach — M = 1 anchor + up to 7 speculative
// rows — has a single-launch SIMD/ESIMD family for this stage. The fold width
// is therefore a property of the *plan*, not of each call site: it used to be
// split between the graph gate (`Md <= 7`) and the launcher chunk loop, and the
// two disagreed at M = 8, where the widest verify step silently paid two extra
// kernels on every HC mix of the step (~82 per verify step, ~46 launches per
// decode token on the steps that reach the widest fold).

#include "dispatch_m.hpp"

namespace b70 {

// Widest decode/verify row block: one anchor plus the MTP/DFlash-2 draft window.
// Same number as kVerifyChunkMax by construction — one meaning, no drift.
inline constexpr int kHcChainMaxM = kVerifyChunkMax;

// Row ceiling of the fused Q8_0_P down(+inject)+SiLU ESIMD family. It has the
// M_CONST = 1..8 instantiations and every row's bits are independent of the fold
// width, so the family serves the whole plan, not only its M <= 4 half. The MTP
// verify step reaches M = 8 outside VerifyScope; before #626 that row block fell
// through the M <= 4 gate onto the `_rx` family, whose 8-row fold is not per-row
// identical to M = 1 (#617).
inline constexpr int kHcEsimdChunkMax = kVerifyChunkMax;
static_assert(kHcEsimdChunkMax >= kHcChainMaxM,
              "the fused ESIMD family must serve every fold width the plan allows");

// Exact row ceiling of the `_rx` row-block family (the Q8_0 / Q5_K weight types
// and any Q8_0_P shape the ESIMD kernel cannot take). Its 8-row instantiation is
// not per-row identical to M = 1 (#617); 1..7 are. A launcher that lands there at
// the widest fold splits it (7 + 1) instead of serving it inexactly (#626).
inline constexpr int kHcRxExactChunkMax = kVerifyChunkMax - 1;
static_assert(kHcRxExactChunkMax < kHcChainMaxM,
              "the `_rx` family is not exact over the whole fold, so it must stay split");

struct HcStagePlan {
    bool fused;    // true: the single-launch SIMD/ESIMD family serves this stage
    int  chunk;    // rows per launch on the fused path (<= max_m)
    int  kernels;  // device kernels the stage costs (0: neither family fits)
    // A launcher may still split these rows into more launches for weight types
    // whose per-row K mapping is not proven identical across the fold (the
    // Q5_K vmax = 1 case); that is a launcher cap, not a plan decision.
};

// `fusable`: this weight type/shape has a single-launch family at all (the
// caller owns the GGML type predicates). `xmx_ok`: the three-launch XMX family
// fits this shape, which is what a fold wider than `max_m` has to fall back to.
//
// `max_m` exists so the fold width can be A/B'd from one place: passing 7
// restores the pre-#617 gate that sent M >= 8 to the XMX family.
inline HcStagePlan hc_stage_plan(int m, bool fusable, bool xmx_ok,
                                 int max_m = kHcChainMaxM) noexcept {
    if (fusable && m >= 1 && m <= max_m) return HcStagePlan{true, m, 1};
    return HcStagePlan{false, 0, xmx_ok ? 3 : 0};
}

// Logical traffic accounting for the Qwen4 HC prefill chain (B70_PROF byte ledger).
// Counts are issued read/write bytes, not DRAM traffic: weight tiles are re-read for
// every M tile (gm = Mpad / m_tile), so weight_read exposes reuse headroom and
// weight_unpack exposes the in-register Q8 -> FP16 expansion work.
struct HcCombineTraffic {
    double res_read = 0, res_write = 0, block_read = 0, norm_w_read = 0;
    double p_write = 0, xn_write = 0, inv_write = 0;
    double total() const {
        return res_read + res_write + block_read + norm_w_read + p_write + xn_write + inv_write;
    }
};

inline HcCombineTraffic hc_combine_traffic(int M, int hc, int E, int p_bytes, bool traffic_p) {
    const double m = static_cast<double>(M);
    const double hc_dim = static_cast<double>(hc) * static_cast<double>(E);
    HcCombineTraffic t;
    t.res_read = m * hc_dim * 4.0;
    t.res_write = m * hc_dim * 4.0;
    t.block_read = m * static_cast<double>(E) * 4.0;
    t.norm_w_read = m * hc_dim * 4.0;
    t.p_write = p_bytes > 0 ? m * hc_dim * static_cast<double>(p_bytes) : 0.0;
    t.xn_write = traffic_p ? 0.0 : m * hc_dim * 4.0;
    t.inv_write = traffic_p ? m * static_cast<double>(hc) * 4.0 : 0.0;
    return t;
}

struct HcDownGemmTraffic {
    double split_x_read = 0, split_x_write = 0;
    double act_read = 0, weight_read = 0, weight_unpack = 0, partial_write = 0;
    double total() const {
        return split_x_read + split_x_write + act_read + weight_read + partial_write;
    }
};

inline HcDownGemmTraffic hc_down_gemm_traffic(int M, int K, int N, int k_splits,
                                              int m_tile, int row_bytes, int p_bytes,
                                              bool reuse_p, bool quant_unpack) {
    const int Mpad = ((M + m_tile - 1) / m_tile) * m_tile;
    const double gm = static_cast<double>(Mpad / m_tile);
    const double dM = static_cast<double>(M);
    const double dK = static_cast<double>(K);
    const double dN = static_cast<double>(N);
    HcDownGemmTraffic t;
    if (!reuse_p) {
        t.split_x_read = dM * dK * 4.0;
        t.split_x_write = static_cast<double>(Mpad) * dK * static_cast<double>(p_bytes);
    }
    t.act_read = dM * dK * static_cast<double>(p_bytes);
    t.weight_read = dN * static_cast<double>(row_bytes) * gm;
    t.weight_unpack = quant_unpack ? dN * dK * 2.0 * gm : 0.0;
    t.partial_write = dM * dN * 4.0 * static_cast<double>(k_splits);
    return t;
}

struct HcDownReduceTraffic {
    double partial_read = 0, lo_write = 0, inject_write = 0, p_lo_write = 0;
    double total() const { return partial_read + lo_write + inject_write + p_lo_write; }
};

inline HcDownReduceTraffic hc_down_reduce_traffic(int M, int N, int hc_lr, int hc,
                                                  int k_splits, bool emit_inject,
                                                  bool emit_p1, int p_lo_bytes) {
    const double dM = static_cast<double>(M);
    HcDownReduceTraffic t;
    t.partial_read = dM * static_cast<double>(N) * 4.0 * static_cast<double>(k_splits);
    t.lo_write = dM * static_cast<double>(hc_lr) * 4.0;
    t.inject_write = emit_inject ? dM * static_cast<double>(hc) * 4.0 : 0.0;
    t.p_lo_write = emit_p1 ? dM * static_cast<double>(hc_lr) * static_cast<double>(p_lo_bytes) : 0.0;
    return t;
}

struct HcUpPrefillTraffic {
    double weight_read = 0, weight_unpack = 0, p_lo_read = 0;
    double residual_read = 0, xn_read = 0, norm_w_read = 0, inv_read = 0;
    double cur_write = 0, p_rot_write = 0;
    double total() const {
        return weight_read + p_lo_read + residual_read + xn_read + norm_w_read + inv_read +
               cur_write + p_rot_write;
    }
};

inline HcUpPrefillTraffic hc_up_prefill_traffic(int M, int Mpad, int E, int K, int m_tile,
                                                int row_bytes, bool traffic_p, bool quant_unpack) {
    const double gm = static_cast<double>(Mpad / m_tile);
    const double dM = static_cast<double>(M);
    const double dN = static_cast<double>(4) * static_cast<double>(E);
    const double dK = static_cast<double>(K);
    HcUpPrefillTraffic t;
    t.weight_read = dN * static_cast<double>(row_bytes) * gm;
    t.weight_unpack = quant_unpack ? dN * dK * 2.0 * gm : 0.0;
    t.p_lo_read = dM * dK * 2.0;
    if (traffic_p) {
        t.residual_read = dM * dN * 4.0;
        t.norm_w_read = dN * 4.0 * gm;
        t.inv_read = dM * 4.0 * 4.0;
    } else {
        t.xn_read = dM * dN * 4.0;
    }
    t.cur_write = dM * static_cast<double>(E) * 4.0;
    t.p_rot_write = static_cast<double>(Mpad) * static_cast<double>(E) * 2.0;
    return t;
}

} // namespace b70
