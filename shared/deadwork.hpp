#pragma once
// Host-testable predicates for the opt-in Qwen4 dead-work skips (Wave-16L).
// Kept header-only and SYCL-free so shared/test_shared_cpu.cpp covers the exact
// dispatch conditions used by qwen4_graph.hpp.

namespace b70 {
namespace deadwork {

// MTP draft steps j >= 1, a single query row and no DDTree verify may reuse the
// previous draft step's blk.40 top-k block selection while the visible complete
// pooled-block count is unchanged.
inline bool mtp_qsa_index_track(bool flag, int mtp_draft_j, int M, bool tree) noexcept {
    return flag && mtp_draft_j >= 0 && M == 1 && !tree;
}

inline bool mtp_qsa_index_reuse(bool track, int mtp_draft_j, int prev_nv, int nv_blocks) noexcept {
    return track && mtp_draft_j > 0 && prev_nv >= 0 && prev_nv == nv_blocks;
}

// The sampling caller overwrites every out_ids row and consumes logits itself;
// when there is no out_best_vals consumer, no draft-logit gather and no JSON
// mask path, the full-vocab greedy argmax launch and its D2H are dead.
inline bool skip_dead_argmax(bool flag, bool sampling_overwrites_ids, bool has_out_best_vals,
                             int draft_gather, bool json_apply) noexcept {
    return flag && sampling_overwrites_ids && !has_out_best_vals && draft_gather <= 0 && !json_apply;
}

// KV-only MTP resync returns before launch_hc_post_combine_and_norm, the sole
// reader of d_hc_inject. Dropping only the split inject GEMM keeps kernel
// selection (want_inject/up P1 emit/DPAS gate) and d_hc_lo/d_cur unchanged.
inline bool skip_split_inject_dead(bool flag, bool compute_last_logit) noexcept {
    return flag && !compute_last_logit;
}

// Opt-in deferred-commit GDN for MTP verify M=2..MV_MAX: only DFlash uses
// DC-GDN by default, and the flag leaves DFlash and default MTP unchanged.
inline bool mtp_defer_gdn_enabled(bool flag, int spec_max, int mtp_draft) noexcept {
    return flag && spec_max == 0 && mtp_draft > 0;
}

// True when a verify batch takes the 2-slab DC-GDN path (final-only state write
// + full-accept flip / partial-accept replay). Legacy MTP M=2 lazy-M2 is handled
// separately by the caller when neither mode is on.
inline bool gdn_verify_uses_dc(bool df2_dcgdn, bool mtp_defer, int M, int max_rows, int n_ssm_slabs) noexcept {
    if (M < 2 || M > max_rows || n_ssm_slabs != 2) return false;
    return df2_dcgdn || mtp_defer;
}

} // namespace deadwork
} // namespace b70
