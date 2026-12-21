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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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
    std::vector<uint8_t> bytes;
};

// CheckpointStore is the small LRU of saved points. id 0 is the root (the end of the system prompt
// every request shares) and is pinned: the rest rotate by last use, and a put that would exceed
// either cap evicts the least recently used non-root points first (reporting each id so the serve
// loop can drop its own record).
class CheckpointStore {
public:
    static constexpr int kRootId = 0;

    // budget_bytes == 0 disables the byte cap (the slot count still applies).
    CheckpointStore(int slots, std::size_t budget_bytes, RunningStateLayout layout)
        : slots_(std::max(0, slots)), budget_(budget_bytes), layout_(layout) {}

    int slots() const { return slots_; }
    const RunningStateLayout& layout() const { return layout_; }
    std::size_t layout_bytes() const { return layout_.total(); }
    std::size_t budget_bytes() const { return budget_; }
    int size() const { return static_cast<int>(entries_.size()); }
    // Allocated host bytes: what the engine holds for the checkpoints right now.
    std::size_t bytes() const {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.state.bytes.size();
        return n;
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
                // Make room: count and bytes. Never the root.
                while (static_cast<int>(entries_.size()) >= slots_ || !fits(total)) {
                    int victim = lru_victim();
                    if (victim < 0) return nullptr;   // only the root is left
                    if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
                    entries_.erase(entries_.begin() + victim);
                }
            } else if (static_cast<int>(entries_.size()) >= slots_) {
                int victim = lru_victim();
                if (victim >= 0) {
                    if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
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

    // Oldest non-root entry; -1 when every entry is the pinned root.
    int lru_victim() const {
        int best = -1;
        uint64_t best_used = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == kRootId) continue;
            if (entries_[i].used < best_used) {
                best_used = entries_[i].used;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    int slots_ = 0;
    std::size_t budget_ = 0;
    uint64_t clock_ = 0;
    RunningStateLayout layout_;
    std::vector<Entry> entries_;
};

} // namespace b70
