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

} // namespace deadwork
} // namespace b70
