#pragma once
// shared/prefill_warmup.hpp — host-safe gating for load-time prefill warmup/rewarm (#228).
// Ported from upstream 644070b10; this tree keeps the constructor pass on B70_PREWARM
// (default on) and gates the extra post-load rewarm on B70_PREFILL_WARMUP (default off).
// Pure host logic so gating, one-shot rewarm and the profiling bucket split are testable
// without SYCL or a GPU.

#include <utility>

namespace b70 {

enum class PrefillWarmupGate {
    Run,
    Disabled,
    WideSlots,
    NotFresh,
};

// Only a fresh single-slot graph can run the warmup prefill: reset() below must not end
// a sequence, and no sampler, JSON mask or profile step may see the dummy rows.
inline PrefillWarmupGate prefill_warmup_gate(bool enabled, int wide_slots, int max_ctx, int cur_pos,
                                             bool wide_state_dirty, bool prof_active,
                                             bool logits_selection_active) noexcept {
    if (!enabled) return PrefillWarmupGate::Disabled;
    if (wide_slots > 1) return PrefillWarmupGate::WideSlots;
    if (max_ctx < 64 || cur_pos != 0 || wide_state_dirty || prof_active || logits_selection_active)
        return PrefillWarmupGate::NotFresh;
    return PrefillWarmupGate::Run;
}

// The constructor pass runs the Lossless kernels; non-Lossless modes, an attached
// DFlash-2/XeDraft drafter or PLE-in-VRAM take other prefill kernels/attachments and
// need the one-shot post-load rewarm.
inline bool prefill_rewarm_needed(bool quality_non_lossless, bool dflash_attached,
                                  bool ple_in_vram) noexcept {
    return quality_non_lossless || dflash_attached || ple_in_vram;
}

// One-shot rewarm: the first call consumes the attempt even when it does nothing, so a
// later runtime mode switch cannot trigger an unexpected warmup.
inline bool prefill_rewarm_attempt(bool& done, bool warmup_ok, bool flag_on, bool needed) noexcept {
    if (std::exchange(done, true)) return false;
    return warmup_ok && flag_on && needed;
}

enum class PrefillProfBucket {
    Decode,
    PrefillFirst,
    Prefill,
};

// The first M > 1 forward after reset has its own bucket: whatever is still cold stays
// out of the steady-state prefill averages.
inline PrefillProfBucket forward_chunk_prof_bucket(int M, bool prefill_first_done) noexcept {
    if (M <= 1) return PrefillProfBucket::Decode;
    return prefill_first_done ? PrefillProfBucket::Prefill : PrefillProfBucket::PrefillFirst;
}

} // namespace b70
