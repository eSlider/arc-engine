#pragma once
// shared/checkpoint.hpp — host-side running-state checkpoints for `b70_engine --serve` (#582).
//
// The KV cache and every other per-position cell (QSA pooled indexer keys, the DFlash-2 drafter's
// FP16 ring) are positional: a cell is written once for its position and only read by later
// positions. A sequence can therefore be rewound by writing from a position again - no KV copy.
// What cannot be rewound is the RUNNING state: the GDN recursion and conv history, the PLE conv
// history, the unfinished QSA block's raw keys and the MTP pending hidden state. A checkpoint is a
// copy of exactly those, ~151 MiB per checkpoint for Qwen4-35B-A3B at TP=2.
//
// A checkpoint is valid only while the positional cells below it still hold ITS tokens; the serve
// loop keeps only checkpoints that are prefixes of the tokens the session holds now (see
// internal/arcserve/checkpoint.go). This header owns the byte layout, the host buffers and the LRU;
// the graph owns the device copies.
//
// Host RAM is bounded by two caps, whichever binds first: the slot count and a byte budget. The
// pinned root (id 0) is the one point that is kept even when it alone is over budget: it is the
// prefix every request shares, so dropping it would turn each new session into a full prefill.
// An opt-in LCP retention/matching helper (#139) adds deterministic prefix validation, candidate
// selection and bounded multi-root pinning; default off preserves the single-root/LRU behavior.
// An opt-in prompt-boundary helper (#145) adds bounded pre-decode end-of-prompt anchor retention
// and deterministic neighbor-closeness eviction; default off preserves both behaviors above.

#include "host_buffer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace b70 {

// RunningStateLayout is the byte size of one checkpoint's running state per rank. Every field is a
// per-rank size; total() multiplies by the TP width.
struct RunningStateLayout {
    int tp = 1;
    std::size_t conv_bytes = 0;       // active GDN conv slab (all recurrent layers)
    std::size_t ssm_bytes = 0;        // active GDN SSM slab (all recurrent layers)
    std::size_t ple_bytes = 0;        // active PLE conv slab of every PLE layer
    std::size_t idx_layer_bytes = 0;  // one QSA layer's raw-key tail
    int idx_layers = 0;               // number of QSA layers
    int32_t idx_pool_tag = 0;         // QSA pool codec tag (0 F16, 1 E4M3, 2 C-RHT-2b)
    std::size_t last_h_bytes = 0;     // MTP pending hidden state (0 without MTP)

    std::size_t idx_tail_bytes() const { return idx_layer_bytes * static_cast<std::size_t>(idx_layers); }
    std::size_t per_rank() const {
        return conv_bytes + ssm_bytes + ple_bytes + idx_tail_bytes() + last_h_bytes;
    }
    std::size_t total() const { return per_rank() * static_cast<std::size_t>(tp < 1 ? 1 : tp); }

    std::size_t rank_off(int r) const { return per_rank() * static_cast<std::size_t>(r); }
    std::size_t conv_off(int r) const { return rank_off(r); }
    std::size_t ssm_off(int r) const { return conv_off(r) + conv_bytes; }
    std::size_t ple_off(int r) const { return ssm_off(r) + ssm_bytes; }
    std::size_t idx_off(int r) const { return ple_off(r) + ple_bytes; }
    std::size_t last_h_off(int r) const { return idx_off(r) + idx_tail_bytes(); }
    std::size_t idx_layer_off(int r, int layer) const {
        return idx_off(r) + idx_layer_bytes * static_cast<std::size_t>(layer);
    }
};

// RunningState is one saved point: the position it describes, the token ids the sequence held up to
// it (the server matches on them) and the copied running state.
struct RunningState {
    int pos = 0;
    int32_t idx_pool_tag = -1;        // written from RunningStateLayout::idx_pool_tag on put()
    std::vector<int32_t> history;
    HostBytes bytes;
};

// Deterministic longest-common-prefix length of two token histories, clipped to `limit`.
inline std::size_t lcp_history_length(
        const std::vector<int32_t>& a, const std::vector<int32_t>& b,
        std::size_t limit = std::numeric_limits<std::size_t>::max()) {
    const std::size_t n = std::min({a.size(), b.size(), limit});
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Fail-closed validation of a stored checkpoint point: positive in-range position, exact history
// length, running-state byte size and indexer pool tag geometry, and non-negative token ids.
// max_history <= 0 disables the explicit length cap (the graph still enforces its context).
inline bool validate_checkpoint_state(const RunningState& state,
                                      const RunningStateLayout& layout,
                                      int max_history = 0,
                                      std::string* why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (state.pos <= 0) return fail("non-positive checkpoint position");
    if (state.history.size() != static_cast<std::size_t>(state.pos))
        return fail("checkpoint history length mismatch");
    if (max_history > 0 && state.pos > max_history)
        return fail("checkpoint position exceeds history limit");
    if (layout.total() == 0 || state.bytes.size() != layout.total())
        return fail("checkpoint running-state size mismatch");
    if (state.idx_pool_tag != layout.idx_pool_tag)
        return fail("checkpoint indexer pool tag mismatch");
    for (int32_t token : state.history) {
        if (token < 0) return fail("negative checkpoint history token");
    }
    return true;
}

// Fail-closed check before a checkpoint restore: the stored state must validate and its full
// history must be an exact prefix of the incoming session history (a non-prefix restore is never
// allowed). Incoming token ids are validated as non-negative as well.
inline bool validate_checkpoint_prefix_restore(const RunningState& state,
                                               const std::vector<int32_t>& incoming_history,
                                               const RunningStateLayout& layout,
                                               int max_ctx = 0,
                                               std::string* why = nullptr) {
    if (!validate_checkpoint_state(state, layout, max_ctx, why)) return false;
    for (int32_t token : incoming_history) {
        if (token < 0) {
            if (why) *why = "negative incoming history token";
            return false;
        }
    }
    if (state.history.size() > incoming_history.size()) {
        if (why) *why = "checkpoint history longer than incoming history";
        return false;
    }
    if (lcp_history_length(state.history, incoming_history, state.history.size()) !=
        state.history.size()) {
        if (why) *why = "checkpoint history is not a prefix of incoming history";
        return false;
    }
    return true;
}

// Opt-in LCP-aware retention policy. Default off: id 0 is the only pinned root and every other
// entry rotates by plain LRU exactly as before. When enabled, callers may pin up to max_pinned
// shared-prefix roots in total (including root id 0) and use deterministic history-prefix matching;
// max_history bounds accepted checkpoint positions (0 = no explicit cap).
struct LcpRetentionPolicy {
    bool enabled = false;
    int max_pinned = 1;
    int max_history = 0;
};

// Opt-in prompt-boundary retention and deterministic eviction policy (#145). Default off: the
// store behaves exactly like the #139 policy above. When enabled, the caller can mark checkpoints
// saved at the pre-decode end-of-prompt boundary with mark_prompt_boundary(); up to max_anchors
// non-root anchors are exempt from eviction (bounded, oldest anchor released beyond the cap), while
// still counting toward slot/byte budgets and still evictable when no unprotected entry remains.
// neighbor_eviction selects the unprotected entry closest to a neighboring checkpoint instead of
// the oldest by LRU (ties: larger position, then smaller id), so early prompt-boundary anchors
// survive rolling-tail churn and edited/compacted histories.
struct PromptBoundaryPolicy {
    bool enabled = false;
    int max_anchors = 0;
    bool neighbor_eviction = false;
};

// Result of history-prefix candidate selection. id == -1 means no valid prefix checkpoint exists.
struct LcpCandidate {
    int id = -1;
    int prefix_len = 0;
    int lcp_len = 0;
    bool found() const { return id >= 0; }
};

// CheckpointStore is the small LRU of saved points. id 0 is the root (the end of the system prompt
// every request shares) and is pinned: the rest rotate by last use, and a put that would exceed
// either cap evicts the least recently used non-root points first (reporting each id so the serve
// loop can drop its own record). With the opt-in LcpRetentionPolicy enabled, additional shared-
// prefix roots may be pinned, bounded by max_pinned, and matching can select the longest valid
// stored history prefix deterministically.
class CheckpointStore {
public:
    static constexpr int kRootId = 0;

    // budget_bytes == 0 disables the byte cap (the slot count still applies).
    CheckpointStore(int slots, std::size_t budget_bytes, RunningStateLayout layout,
                    LcpRetentionPolicy lcp = {}, PromptBoundaryPolicy prompt = {})
        : slots_(std::max(0, slots)), budget_(budget_bytes), layout_(layout), lcp_(lcp),
          prompt_(prompt) {
        if (lcp_.enabled) {
            lcp_.max_pinned = std::max(1, std::min(lcp_.max_pinned, std::max(1, slots_)));
        } else {
            lcp_.max_pinned = 1;
        }
        if (lcp_.max_history < 0) lcp_.max_history = 0;
        if (prompt_.enabled) {
            prompt_.max_anchors =
                std::max(0, std::min(prompt_.max_anchors, std::max(0, slots_ - 1)));
        } else {
            prompt_.max_anchors = 0;
            prompt_.neighbor_eviction = false;
        }
    }

    int slots() const { return slots_; }
    const RunningStateLayout& layout() const { return layout_; }
    std::size_t layout_bytes() const { return layout_.total(); }
    std::size_t budget_bytes() const { return budget_; }
    int size() const { return static_cast<int>(entries_.size()); }
    const LcpRetentionPolicy& lcp_policy() const { return lcp_; }
    bool lcp_enabled() const { return lcp_.enabled; }
    const PromptBoundaryPolicy& prompt_boundary_policy() const { return prompt_; }
    bool prompt_boundary_enabled() const { return prompt_.enabled; }
    // Allocated host bytes: what the engine holds for the checkpoints right now.
    std::size_t bytes() const {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.state.bytes.size();
        return n;
    }
    // Pinned entries currently resident (root id 0 plus any extra pinned roots).
    int pinned_count() const {
        int n = 0;
        for (const Entry& e : entries_) {
            if (e.id == kRootId || (lcp_.enabled && e.pinned)) ++n;
        }
        return n;
    }
    // Prompt-boundary anchors currently retained (non-root entries only).
    int anchored_count() const {
        int n = 0;
        for (const Entry& e : entries_) {
            if (e.id != kRootId && e.anchor) ++n;
        }
        return n;
    }
    bool is_prompt_anchor(int id) const {
        if (id == kRootId) return false;
        for (const Entry& e : entries_) {
            if (e.id == id) return e.anchor;
        }
        return false;
    }

    // put reserves (or replaces) id and returns its buffer sized to layout_bytes(). Points that no
    // longer fit the slot count or the byte budget are evicted (LRU non-root first) and their ids
    // appended to *evicted. The root (id 0) is never evicted and is allowed to exceed the budget;
    // a non-root point is refused when it cannot fit even after every other non-root point is gone.
    RunningState* put(int id, std::vector<int>* evicted = nullptr) {
        if (slots_ <= 0 || layout_.total() == 0) return nullptr;
        Entry* e = find_entry(id);
        const bool is_root = (id == kRootId);
        const std::size_t total = layout_.total();
        if (e == nullptr) {
            if (!is_root) {
                // Make room: count and bytes. Never the root. Anchors are preferred victims last
                // (when no unprotected entry remains) and are still reported through *evicted.
                while (static_cast<int>(entries_.size()) >= slots_ || !fits(total)) {
                    int victim = eviction_victim(false);
                    if (victim < 0 && prompt_.enabled) victim = eviction_victim(true);
                    if (victim < 0) return nullptr;   // only the root / protected roots are left
                    if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
                    unpin_entry(entries_[static_cast<std::size_t>(victim)]);
                    entries_.erase(entries_.begin() + victim);
                }
            } else if (static_cast<int>(entries_.size()) >= slots_) {
                int victim = eviction_victim(false);
                if (victim < 0 && lcp_.enabled) victim = oldest_extra_pinned();
                if (victim < 0 && prompt_.enabled) victim = oldest_anchor();
                if (victim >= 0) {
                    if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
                    unpin_entry(entries_[static_cast<std::size_t>(victim)]);
                    entries_.erase(entries_.begin() + victim);
                }
            }
            entries_.push_back(Entry{});
            e = &entries_.back();
            e->id = id;
            e->state.pos = 0;
            e->state.history.clear();
        }
        e->state.idx_pool_tag = layout_.idx_pool_tag;
        // resize, not assign: every byte is overwritten by the device copies that follow.
        e->state.bytes.resize(total);
        e->used = ++clock_;
        return &e->state;
    }

    // find returns the state and marks it used; null for an unknown id.
    RunningState* find(int id) {
        for (Entry& e : entries_) {
            if (e.id != id) continue;
            e.used = ++clock_;
            return &e.state;
        }
        return nullptr;
    }

    // peek is find without touching the LRU (tests and diagnostics).
    const RunningState* peek(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return &e.state;
        }
        return nullptr;
    }

    // pin marks a stored checkpoint as an additional shared-prefix root when LCP retention is
    // enabled. The root id 0 is always pinned; extra roots are bounded to max_pinned - 1 and
    // pinning beyond the cap unpins the oldest extra root (reported in *unpinned). Invalid
    // state/geometry is rejected fail-closed.
    bool pin(int id, int* unpinned = nullptr) {
        if (!lcp_.enabled) return false;
        if (id == kRootId) return find_entry(kRootId) != nullptr;
        Entry* target = find_entry(id);
        if (target == nullptr) return false;
        if (!validate_checkpoint_state(target->state, layout_, lcp_.max_history)) return false;
        if (target->pinned) {
            target->pin_tick = ++pin_clock_;
            return true;
        }
        const int max_extra = std::max(0, lcp_.max_pinned - 1);
        if (max_extra <= 0) return false;
        while (extra_pinned_count() >= max_extra) {
            int victim = oldest_extra_pinned();
            if (victim < 0) break;
            Entry& v = entries_[static_cast<std::size_t>(victim)];
            if (unpinned) *unpinned = v.id;
            unpin_entry(v);
        }
        target = find_entry(id);   // vector is stable here, but re-fetch after loop for clarity
        if (target == nullptr) return false;
        target->pinned = true;
        target->pin_tick = ++pin_clock_;
        target->anchor = false;   // an additional pinned root is protected by the LCP policy
        target->anchor_tick = 0;
        return true;
    }

    // unpin releases an additional pinned root (never the permanent root id 0).
    bool unpin(int id) {
        if (!lcp_.enabled || id == kRootId) return false;
        Entry* e = find_entry(id);
        if (e == nullptr || !e->pinned) return false;
        unpin_entry(*e);
        return true;
    }

    // mark_prompt_boundary retains a pre-decode prompt-boundary checkpoint when the opt-in
    // PromptBoundaryPolicy is enabled. The stored state is validated fail-closed first (same
    // checks as #139); the root id 0 and currently pinned roots are already protected and are
    // rejected here. Anchors are bounded by max_anchors: marking beyond the cap releases the
    // oldest anchor (smallest anchor tick, then smallest id) and reports its id in *released
    // without deleting the entry. Marking an existing anchor refreshes its deterministic tick.
    bool mark_prompt_boundary(int id, int* released = nullptr) {
        if (!prompt_.enabled || prompt_.max_anchors <= 0 || id == kRootId) return false;
        Entry* target = find_entry(id);
        if (target == nullptr || target->pinned) return false;
        if (!validate_checkpoint_state(target->state, layout_, lcp_.max_history)) return false;
        if (target->anchor) {
            target->anchor_tick = ++anchor_clock_;
            return true;
        }
        while (anchored_count() >= prompt_.max_anchors) {
            int victim = oldest_anchor();
            if (victim < 0) break;
            Entry& v = entries_[static_cast<std::size_t>(victim)];
            if (released) *released = v.id;
            v.anchor = false;
            v.anchor_tick = 0;
        }
        target = find_entry(id);
        if (target == nullptr) return false;
        target->anchor = true;
        target->anchor_tick = ++anchor_clock_;
        return true;
    }

    // unmark releases a prompt-boundary anchor without deleting the entry.
    bool unmark_prompt_boundary(int id) {
        if (!prompt_.enabled || id == kRootId) return false;
        Entry* e = find_entry(id);
        if (e == nullptr || !e->anchor) return false;
        e->anchor = false;
        e->anchor_tick = 0;
        return true;
    }

    // Deterministic history-prefix candidate selection. Only checkpoints that validate (history,
    // size/tag geometry and max history cap) and whose stored history is an exact prefix of
    // `incoming_history` qualify. Longest prefix wins; ties break to the smallest id. Pure query:
    // the LRU is not touched (call find(id) to restore and mark used).
    LcpCandidate select_lcp_candidate(const std::vector<int32_t>& incoming_history,
                                      int max_ctx = 0, std::string* why = nullptr) const {
        for (int32_t token : incoming_history) {
            if (token < 0) {
                if (why) *why = "negative incoming history token";
                return {};
            }
        }
        int cap = lcp_.max_history > 0 ? lcp_.max_history : 0;
        if (max_ctx > 0) cap = (cap > 0) ? std::min(cap, max_ctx) : max_ctx;
        int best_id = -1;
        int best_prefix = 0;
        std::string reject_why;
        for (const Entry& e : entries_) {
            std::string local_why;
            if (!validate_checkpoint_state(e.state, layout_, cap, &local_why)) {
                if (reject_why.empty()) reject_why = local_why;
                continue;
            }
            if (e.state.history.size() > incoming_history.size()) {
                if (reject_why.empty()) reject_why = "checkpoint history longer than incoming";
                continue;
            }
            if (!incoming_history.empty() &&
                lcp_history_length(e.state.history, incoming_history, e.state.history.size()) !=
                    e.state.history.size()) {
                if (reject_why.empty()) reject_why = "checkpoint history is not a prefix";
                continue;
            }
            const int prefix = e.state.pos;
            if (prefix > best_prefix || (prefix == best_prefix && (best_id < 0 || e.id < best_id))) {
                best_prefix = prefix;
                best_id = e.id;
            }
        }
        if (best_id < 0) {
            if (why) *why = reject_why.empty() ? "no matching checkpoint prefix" : reject_why;
            return {};
        }
        return LcpCandidate{best_id, best_prefix, best_prefix};
    }

    // Convenience wrapper: select the deterministic LCP candidate and mark it used.
    RunningState* find_lcp(const std::vector<int32_t>& incoming_history,
                           LcpCandidate* match = nullptr, int max_ctx = 0) {
        const LcpCandidate c = select_lcp_candidate(incoming_history, max_ctx);
        if (!c.found()) return nullptr;
        RunningState* state = find(c.id);
        if (state == nullptr) return nullptr;
        if (match) *match = c;
        return state;
    }

    // Longest-common-prefix boundary between a stored checkpoint's history and an incoming history,
    // regardless of whether the checkpoint is a valid prefix. -1 for an unknown id. Diagnostic /
    // save-boundary planning helper; never a restore authorization.
    int history_lcp_boundary(int id, const std::vector<int32_t>& incoming_history,
                             int max_ctx = 0) const {
        const RunningState* state = peek(id);
        if (state == nullptr) return -1;
        for (int32_t token : incoming_history) {
            if (token < 0) return -1;
        }
        int cap = lcp_.max_history > 0 ? lcp_.max_history : 0;
        if (max_ctx > 0) cap = (cap > 0) ? std::min(cap, max_ctx) : max_ctx;
        if (!validate_checkpoint_state(*state, layout_, cap)) return -1;
        return static_cast<int>(lcp_history_length(state->history, incoming_history));
    }

    bool drop(int id) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->id != id) continue;
            entries_.erase(it);
            return true;
        }
        return false;
    }

    void clear() { entries_.clear(); }

private:
    struct Entry {
        int id = -1;
        uint64_t used = 0;
        uint64_t pin_tick = 0;
        uint64_t anchor_tick = 0;
        bool pinned = false;   // extra pinned root when lcp_.enabled; root id 0 is always pinned
        bool anchor = false;   // prompt-boundary anchor when prompt_.enabled
        RunningState state;
    };

    // fits reports whether one more point of need bytes stays inside the budget (0 = no cap).
    bool fits(std::size_t need) const {
        if (budget_ == 0) return true;
        if (bytes() + need <= budget_) return true;
        // A root already alone over budget is tolerated; anything else must fit.
        return false;
    }

    Entry* find_entry(int id) {
        for (Entry& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    int extra_pinned_count() const {
        int n = 0;
        for (const Entry& e : entries_) {
            if (e.id != kRootId && e.pinned) ++n;
        }
        return n;
    }

    int oldest_extra_pinned() const {
        int best = -1;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.id == kRootId || !e.pinned) continue;
            if (e.pin_tick < best_tick ||
                (e.pin_tick == best_tick && best >= 0 && e.id < entries_[static_cast<std::size_t>(best)].id)) {
                best_tick = e.pin_tick;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    void unpin_entry(Entry& e) {
        e.pinned = false;
        e.pin_tick = 0;
    }

    int oldest_anchor() const {
        int best = -1;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.id == kRootId || !e.anchor) continue;
            if (e.anchor_tick < best_tick ||
                (e.anchor_tick == best_tick && best >= 0 &&
                 e.id < entries_[static_cast<std::size_t>(best)].id)) {
                best_tick = e.anchor_tick;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    bool protected_entry(const Entry& e, bool include_anchors) const {
        if (e.id == kRootId) return true;
        if (lcp_.enabled && e.pinned) return true;
        if (!include_anchors && prompt_.enabled && e.anchor) return true;
        return false;
    }

    // Oldest evictable entry. Policy off: oldest non-root by LRU (original behavior). Policy on:
    // oldest unpinned non-root and, unless include_anchors is set, skip prompt-boundary anchors.
    int lru_victim(bool include_anchors = false) const {
        int best = -1;
        uint64_t best_used = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (protected_entry(e, include_anchors)) continue;
            if (e.used < best_used) {
                best_used = e.used;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    // Neighbor-closeness eviction: pick the evictable entry closest to any neighboring stored
    // checkpoint by absolute position; ties prefer the larger position (newer), then smaller id.
    int neighbor_victim(bool include_anchors) const {
        int best = -1;
        long long best_dist = std::numeric_limits<long long>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (protected_entry(e, include_anchors)) continue;
            long long nearest = std::numeric_limits<long long>::max();
            for (std::size_t j = 0; j < entries_.size(); ++j) {
                if (i == j) continue;
                long long d = static_cast<long long>(e.state.pos) -
                              static_cast<long long>(entries_[j].state.pos);
                if (d < 0) d = -d;
                if (d < nearest) nearest = d;
            }
            if (best < 0 || nearest < best_dist ||
                (nearest == best_dist &&
                 (e.state.pos > entries_[static_cast<std::size_t>(best)].state.pos ||
                  (e.state.pos == entries_[static_cast<std::size_t>(best)].state.pos &&
                   e.id < entries_[static_cast<std::size_t>(best)].id)))) {
                best_dist = nearest;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    int eviction_victim(bool include_anchors) const {
        if (prompt_.enabled && prompt_.neighbor_eviction)
            return neighbor_victim(include_anchors);
        return lru_victim(include_anchors);
    }

    int slots_ = 0;
    std::size_t budget_ = 0;
    uint64_t clock_ = 0;
    uint64_t pin_clock_ = 0;
    uint64_t anchor_clock_ = 0;
    RunningStateLayout layout_;
    LcpRetentionPolicy lcp_;
    PromptBoundaryPolicy prompt_;
    std::vector<Entry> entries_;
};

} // namespace b70
