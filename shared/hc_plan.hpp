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

} // namespace b70
