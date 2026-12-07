#pragma once
// shared/checkpoint.hpp — host-side running-state checkpoints for `b70_engine --serve` (#582).
//
// The KV cache and every other per-position cell (QSA pooled indexer keys, the DFlash-2 drafter's
// FP16 ring) are positional: a cell is written once for its position and only read by later
// positions. A sequence can therefore be rewound by writing from a position again - no KV copy.
// What cannot be rewound is the RUNNING state: the GDN recursion and conv history, the PLE conv
// history, the unfinished QSA block's raw keys and the MTP pending hidden state. A checkpoint is a
// copy of exactly those, ~80 MiB per rank for Qwen4-35B-A3B.
//
// A checkpoint is valid only while the positional cells below it still hold ITS tokens; the serve
// loop keeps only checkpoints that are prefixes of the tokens the session holds now (see
// internal/arcserve/checkpoint.go). This header owns the byte layout, the host buffers and the LRU;
// the graph owns the device copies.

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
    std::vector<int32_t> history;
    std::vector<uint8_t> bytes;
};

// CheckpointStore is the small LRU of saved points. id 0 is the root (the end of the system prompt
// every request shares) and is pinned: the rest rotate by last use.
class CheckpointStore {
public:
    static constexpr int kRootId = 0;

    CheckpointStore(int slots, RunningStateLayout layout)
        : slots_(std::max(0, slots)), layout_(layout) {}

    int slots() const { return slots_; }
    const RunningStateLayout& layout() const { return layout_; }
    std::size_t layout_bytes() const { return layout_.total(); }
    int size() const { return static_cast<int>(entries_.size()); }
    // Allocated host bytes: what the engine holds for the checkpoints right now.
    std::size_t bytes() const {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.state.bytes.size();
        return n;
    }

    // put reserves (or replaces) id and returns its buffer sized to layout_bytes(). When the store is
    // full it evicts the least recently used non-root entry and reports its id in *evicted (-1 when
    // nothing was evicted). Null when the store is disabled or only the root is left.
    RunningState* put(int id, int* evicted = nullptr) {
        if (evicted) *evicted = -1;
        if (slots_ <= 0 || layout_.total() == 0) return nullptr;
        Entry* e = find_entry(id);
        if (e == nullptr) {
            if (static_cast<int>(entries_.size()) >= slots_) {
                int victim = lru_victim();
                if (victim < 0) return nullptr;
                if (evicted) *evicted = entries_[static_cast<std::size_t>(victim)].id;
                e = &entries_[static_cast<std::size_t>(victim)];
            } else {
                entries_.push_back(Entry{});
                e = &entries_.back();
            }
            e->id = id;
            e->state.pos = 0;
            e->state.history.clear();
        }
        // resize, not assign: every byte is overwritten by the device copies that follow.
        e->state.bytes.resize(layout_.total());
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
    uint64_t clock_ = 0;
    RunningStateLayout layout_;
    std::vector<Entry> entries_;
};

} // namespace b70
