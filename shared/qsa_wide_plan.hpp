#pragma once
// shared/qsa_wide_plan.hpp — host-testable contract for per-slot sparse QSA in Qwen4
// wide-batch mode (#113).
//
// The wide path currently uses a dense per-slot KV layout [slot * slot_ctx + pos] and
// plans no indexer state: Qwen4Graph disables qsa_can_trigger / the indexer when
// wide_slots > 1 and clamps slot_ctx to the dense threshold. This header is the pure
// host model of the row plans and memory accounting a per-slot sparse path needs. It
// changes no engine behavior; the CPU suite pins the boundaries before a GPU path is
// attempted.

#include "xe2_ops.hpp"
#include "xe2_qsa_decode.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b70 {
namespace qsa_wide {

inline constexpr int kMaxWideSlots = 64;
inline constexpr int kMaxWideRows = kMaxWideSlots;
inline constexpr int kMaxWideChunkRows = 256;  // matches Qwen4 wide prefill scratch rows

enum class Guard : int {
    ok = 0,
    bad_geometry,
    bad_batch_size,
    duplicate_slot,
    slot_out_of_range,
    pos_out_of_range,
    sparse_requires_opt_in,
    prefill_requires_opt_in,
    duplicate_row,
    non_contiguous_chunk,
    chunk_rows_exceeded,
    sparse_unsupported,
};

inline const char* guard_name(Guard g) noexcept {
    switch (g) {
        case Guard::ok: return "ok";
        case Guard::bad_geometry: return "bad_geometry";
        case Guard::bad_batch_size: return "bad_batch_size";
        case Guard::duplicate_slot: return "duplicate_slot";
        case Guard::slot_out_of_range: return "slot_out_of_range";
        case Guard::pos_out_of_range: return "pos_out_of_range";
        case Guard::sparse_requires_opt_in: return "sparse_requires_opt_in";
        case Guard::prefill_requires_opt_in: return "prefill_requires_opt_in";
        case Guard::duplicate_row: return "duplicate_row";
        case Guard::non_contiguous_chunk: return "non_contiguous_chunk";
        case Guard::chunk_rows_exceeded: return "chunk_rows_exceeded";
        case Guard::sparse_unsupported: return "sparse_unsupported";
    }
    return "unknown";
}

struct RowPlan {
    int row = 0;
    int slot = 0;
    int pos = 0;
    int slot_base = 0;      // physical KV offset slot * slot_ctx
    int seq_len = 0;        // logical keys visible to this row (pos + 1)
    int nv_blocks = 0;      // complete kpool blocks visible
    int n_tail = 0;         // incomplete tail keys in [0, kpool)
    bool sparse = false;
    int n_attend = 0;       // keys attended (dense: seq_len, sparse: top_k + tail)
    int n_chains = 0;       // dense flash-decode splits / sparse streams
    int blk = 0;            // dense keys per split (0 for sparse)
    int top_blocks = 0;     // n_top_pool block ids the row selects (0 for dense)
};

struct BatchPlan {
    Guard status = Guard::ok;
    int bad_row = -1;
    int n_rows = 0;
    int dense_rows = 0;
    int sparse_rows = 0;
    bool mixed_paths = false;
    bool needs_indexer = false;
    bool needs_topk = false;
    int max_seq_len = 0;
    int max_slot_base = 0;
    RowPlan rows[kMaxWideRows]{};
};

// One row's dense/sparse plan from its logical sequence length. Reuses the single-slot
// row_plan so a wide row and a single-slot decode at the same position take the same
// kernel family and key partition.
inline bool sparse_row_for_seq(int seq_len, int kpool, int n_top_pool) noexcept {
    return kpool > 0 && n_top_pool > 0 && (seq_len / kpool) > n_top_pool;
}

inline BatchPlan plan_wide_batch(const int32_t* slots, const int32_t* pos, int B,
                                 int wide_slots, int slot_ctx, int kpool, int top_k,
                                 bool sparse_opt_in) {
    BatchPlan bp;
    const int n_top_pool = (kpool > 0 && top_k > 0) ? (top_k / kpool) : 0;
    if (wide_slots <= 0 || wide_slots > kMaxWideSlots || slot_ctx <= 0 ||
        kpool <= 0 || top_k <= 0 || (top_k % kpool) != 0 || n_top_pool <= 0) {
        bp.status = Guard::bad_geometry;
        return bp;
    }
    if (!slots || !pos || B <= 0 || B > wide_slots || B > kMaxWideSlots) {
        bp.status = Guard::bad_batch_size;
        return bp;
    }

    uint64_t seen = 0u;
    bp.n_rows = B;
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        const int p = pos[b];
        if (s < 0 || s >= wide_slots) {
            bp.status = Guard::slot_out_of_range;
            bp.bad_row = b;
            return bp;
        }
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(s);
        if (seen & bit) {
            bp.status = Guard::duplicate_slot;
            bp.bad_row = b;
            return bp;
        }
        seen |= bit;
        if (p < 0 || p >= slot_ctx) {
            bp.status = Guard::pos_out_of_range;
            bp.bad_row = b;
            return bp;
        }

        RowPlan rp;
        rp.row = b;
        rp.slot = s;
        rp.pos = p;
        rp.slot_base = s * slot_ctx;
        rp.seq_len = p + 1;
        rp.nv_blocks = rp.seq_len / kpool;
        rp.n_tail = rp.seq_len % kpool;
        rp.sparse = sparse_row_for_seq(rp.seq_len, kpool, n_top_pool);
        if (rp.sparse && !sparse_opt_in) {
            bp.status = Guard::sparse_requires_opt_in;
            bp.bad_row = b;
            return bp;
        }
        const qsa_decode::RowPlan qrp =
            qsa_decode::row_plan(rp.seq_len, sparse_opt_in, kpool, n_top_pool);
        if (qrp.sparse != rp.sparse) {
            throw std::logic_error("qsa_wide: row_plan disagrees with sparse threshold");
        }
        rp.n_chains = qrp.n_chains;
        rp.blk = qrp.blk;
        rp.n_attend = qrp.n_attend;
        rp.top_blocks = rp.sparse ? n_top_pool : 0;

        bp.rows[b] = rp;
        if (rp.sparse) {
            ++bp.sparse_rows;
            bp.needs_indexer = true;
            bp.needs_topk = true;
        } else {
            ++bp.dense_rows;
        }
        bp.max_seq_len = std::max(bp.max_seq_len, rp.seq_len);
        bp.max_slot_base = std::max(bp.max_slot_base, rp.slot_base);
    }
    bp.mixed_paths = bp.dense_rows > 0 && bp.sparse_rows > 0;
    return bp;
}

// Opt-in slot-aware multi-token dense wide prefill chunk plan (#127). Rows for the same
// slot must cover a contiguous, strictly ascending position range; canonical output
// orders rows by ascending slot then ascending position and keeps src_index so the
// engine can reorder its token buffer deterministically. Wide chunk prefill stays
// dense-only (positions below min(slot_ctx, top_k + kpool - 1)) and never shares the
// single-token duplicate-slot restriction.
struct ChunkRowPlan {
    int row = 0;            // canonical row index (slot ascending, position ascending)
    int src_index = 0;      // caller row index
    int slot = 0;
    int pos = 0;
    int slot_base = 0;      // physical KV offset slot * slot_ctx
    int seq_len = 0;        // logical keys visible to this row (pos + 1)
    int in_chunk = 0;       // token offset inside this slot's chunk
    int chunk_len = 0;      // number of tokens for this slot in the chunk
    bool first_in_slot = false;
    bool last_in_slot = false;
};

struct ChunkPlan {
    Guard status = Guard::ok;
    int bad_row = -1;
    int n_rows = 0;
    int n_active_slots = 0;
    int max_chunk_len = 0;
    int max_seq_len = 0;
    int max_slot_base = 0;
    int active_slots[kMaxWideSlots]{};   // ascending slot ids
    int slot_row_start[kMaxWideSlots]{}; // indexed by slot id
    int slot_row_len[kMaxWideSlots]{};   // indexed by slot id
    int slot_last_row[kMaxWideSlots]{};  // indexed by slot id
    ChunkRowPlan rows[kMaxWideChunkRows]{};
};

inline int wide_dense_pos_limit(int slot_ctx, int kpool, int top_k) noexcept {
    const int dense_limit = top_k + kpool - 1;  // exclusive position bound, matches forward_wide_batch
    return slot_ctx < dense_limit ? slot_ctx : dense_limit;
}

// Exclusive flat KV row bound for a wide batch in the [slot * slot_ctx + pos] layout.
// Paged KV must commit every page up to this bound before a wide kernel touches any slot.
inline int wide_kv_flat_end(const int32_t* slots, const int32_t* pos, int rows, int slot_ctx) noexcept {
    if (!slots || !pos || rows <= 0 || slot_ctx <= 0) return 0;
    int end = 0;
    for (int r = 0; r < rows; ++r) {
        const int s = slots[r];
        const int p = pos[r];
        if (s < 0 || p < 0) continue;
        const int row_end = s * slot_ctx + p + 1;
        if (row_end > end) end = row_end;
    }
    return end;
}

inline ChunkPlan plan_wide_prefill_chunk(const int32_t* slots, const int32_t* pos, int R,
                                         int wide_slots, int slot_ctx, int max_rows,
                                         int kpool, int top_k, bool opt_in) {
    ChunkPlan cp;
    if (wide_slots <= 0 || wide_slots > kMaxWideSlots || slot_ctx <= 0 ||
        max_rows <= 0 || max_rows > kMaxWideChunkRows ||
        kpool <= 0 || top_k <= 0 || (top_k % kpool) != 0) {
        cp.status = Guard::bad_geometry;
        return cp;
    }
    if (!opt_in) {
        cp.status = Guard::prefill_requires_opt_in;
        return cp;
    }
    if (!slots || !pos || R <= 0) {
        cp.status = Guard::bad_batch_size;
        return cp;
    }
    if (R > max_rows || R > kMaxWideChunkRows) {
        cp.status = Guard::chunk_rows_exceeded;
        return cp;
    }

    const int pos_limit = wide_dense_pos_limit(slot_ctx, kpool, top_k);
    int slot_counts[kMaxWideSlots]{};
    int slot_pos_min[kMaxWideSlots]{};
    int seen_pos[kMaxWideChunkRows]{};
    int seen_slot[kMaxWideChunkRows]{};
    for (int i = 0; i < R; ++i) {
        const int s = slots[i];
        const int p = pos[i];
        if (s < 0 || s >= wide_slots) {
            cp.status = Guard::slot_out_of_range;
            cp.bad_row = i;
            return cp;
        }
        if (p < 0 || p >= slot_ctx) {
            cp.status = Guard::pos_out_of_range;
            cp.bad_row = i;
            return cp;
        }
        if (p >= pos_limit) {
            cp.status = Guard::sparse_unsupported;
            cp.bad_row = i;
            return cp;
        }
        for (int j = 0; j < i; ++j) {
            if (seen_slot[j] == s && seen_pos[j] == p) {
                cp.status = Guard::duplicate_row;
                cp.bad_row = i;
                return cp;
            }
        }
        seen_slot[i] = s;
        seen_pos[i] = p;
        if (slot_counts[s] == 0) slot_pos_min[s] = p;
        else slot_pos_min[s] = std::min(slot_pos_min[s], p);
        ++slot_counts[s];
    }

    // Validate every active slot's chunk is contiguous and build canonical row order.
    int row = 0;
    for (int s = 0; s < wide_slots; ++s) {
        const int count = slot_counts[s];
        if (count == 0) continue;
        bool used[kMaxWideChunkRows]{};
        const int p_min = slot_pos_min[s];
        for (int k = 0; k < count; ++k) {
            const int want = p_min + k;
            int found = -1;
            for (int i = 0; i < R; ++i) {
                if (slots[i] == s && pos[i] == want) { found = i; break; }
            }
            if (found < 0) {
                cp.status = Guard::non_contiguous_chunk;
                cp.bad_row = -1;
                for (int i = 0; i < R; ++i) {
                    if (slots[i] == s && !used[i]) { cp.bad_row = i; break; }
                }
                return cp;
            }
            used[found] = true;
            ChunkRowPlan rp;
            rp.row = row;
            rp.src_index = found;
            rp.slot = s;
            rp.pos = want;
            rp.slot_base = s * slot_ctx;
            rp.seq_len = want + 1;
            rp.in_chunk = k;
            rp.chunk_len = count;
            rp.first_in_slot = (k == 0);
            rp.last_in_slot = (k == count - 1);
            cp.rows[row++] = rp;
            cp.max_seq_len = std::max(cp.max_seq_len, rp.seq_len);
            cp.max_slot_base = std::max(cp.max_slot_base, rp.slot_base);
        }
        cp.slot_row_start[s] = row - count;
        cp.slot_row_len[s] = count;
        cp.slot_last_row[s] = row - 1;
        cp.active_slots[cp.n_active_slots++] = s;
        cp.max_chunk_len = std::max(cp.max_chunk_len, count);
    }
    cp.n_rows = row;
    return cp;
}

// Per-forward row/work accounting for a dense wide chunk. State slabs stay per wide
// slot; only compute rows scale with the chunk length.
struct ChunkAccounting {
    int rows = 0;
    int active_slots = 0;
    int state_slabs = 0;
    int ple_rows = 0;
    int kv_write_rows = 0;
    int gdn_rows = 0;
    int lm_head_rows = 0;
};

inline ChunkAccounting compute_chunk_accounting(const ChunkPlan& p, int wide_slots,
                                                int ple_n_heads, int n_qsa_layers,
                                                int n_gdn_layers) {
    if (p.status != Guard::ok || wide_slots <= 0 || wide_slots > kMaxWideSlots ||
        ple_n_heads < 0 || n_qsa_layers < 0 || n_gdn_layers < 0 || p.n_rows <= 0 ||
        p.n_active_slots <= 0 || p.n_active_slots > wide_slots) {
        throw std::invalid_argument("qsa_wide: invalid chunk accounting inputs");
    }
    ChunkAccounting a;
    a.rows = p.n_rows;
    a.active_slots = p.n_active_slots;
    a.state_slabs = wide_slots;  // per-slot KV/GDN/PLE slabs are not multiplied by chunk rows
    a.ple_rows = p.n_rows * ple_n_heads;
    a.kv_write_rows = p.n_rows * n_qsa_layers;
    a.gdn_rows = p.n_rows * n_gdn_layers;
    a.lm_head_rows = p.n_active_slots;  // only the last row of each active slot emits logits
    return a;
}

// Physical KV row for a logical position inside a slot. The wide kernels already use
// slot * slot_ctx + pos; sparse rows keep the same per-slot region and only restrict
// the visited logical positions to the selected complete blocks plus the tail.
inline size_t slot_kv_index(int slot, int slot_ctx, int pos) noexcept {
    return static_cast<size_t>(slot) * static_cast<size_t>(slot_ctx) +
           static_cast<size_t>(pos);
}

inline size_t block_key_index(int slot, int slot_ctx, int block, int kpool) noexcept {
    return slot_kv_index(slot, slot_ctx, block * kpool);
}

// Deterministic block selection for one row over its slot's pooled-block scores. Uses
// the same radix select reference as the single-slot kernels (ascending block ids,
// ties to the lowest block). nv must be the row's visible complete-block count.
inline int select_row_blocks(const float* scores, int nv_blocks, int n_top_pool,
                             int32_t* out) noexcept {
    if (!scores || !out || n_top_pool <= 0 || nv_blocks <= n_top_pool) return 0;
    qsa_topk_global_ref(scores, nv_blocks, n_top_pool, out);
    return n_top_pool;
}

enum class FeatureGuard : int {
    ok = 0,
    mtp_unsupported,
    vision_unsupported,
    dflash_unsupported,
    checkpoint_unsupported,
    base_snapshot_unsupported,
};

struct WideFeatures {
    bool mtp = false;
    bool vision = false;
    bool dflash = false;
    bool checkpoints = false;
    bool base_snapshots = false;
};

// Features the wide-slot Qwen4 path keeps single-sequence today. A sparse-QSA wide
// prototype must keep these fail-closed until each one has its own per-slot state.
inline FeatureGuard wide_feature_guard(int wide_slots, const WideFeatures& f) noexcept {
    if (wide_slots <= 1) return FeatureGuard::ok;
    if (f.mtp) return FeatureGuard::mtp_unsupported;
    if (f.vision) return FeatureGuard::vision_unsupported;
    if (f.dflash) return FeatureGuard::dflash_unsupported;
    if (f.checkpoints) return FeatureGuard::checkpoint_unsupported;
    if (f.base_snapshots) return FeatureGuard::base_snapshot_unsupported;
    return FeatureGuard::ok;
}

struct WideCapacityInputs {
    int slots = 1;
    int slot_ctx = 8192;
    int kpool = 4;
    int top_k = 2048;
    int idx_dim = 128;
    int idx_n_head = 4;
    int n_idx_layers = 10;      // Qwen4 trunk QSA layers (MTP layer is not loaded wide)
    int kv_heads_local = 1;     // per-rank KV heads (TP=2 shards Qwen4's 2 heads 1/rank)
    int head_dim = 256;
    int kv_mode = 1;            // 0 f16, 1 q8_0, 2 q4v
    int idx_pool_codec = 0;     // 0 f16, 1 e4m3, 2 crht2b
    int raw_ring_cap = 1024;
    bool raw_ring_per_slot = true;
    int scratch_rows = 256;     // wide prefill_mb_cap default
    int score_chunk_cap = 0;    // B70_QSA_SCORE_CHUNK (0 = single shot)
    int xmx_pool_pad_rows = 32; // F16 pool XMX tail rows
    int tp = 2;
};

struct WideCapacity {
    size_t blocks_per_slot = 0;
    size_t kv_bytes_per_rank = 0;
    size_t sink_bytes_per_rank = 0;
    size_t indexer_pool_bytes_per_rank = 0;
    size_t raw_ring_bytes_per_rank = 0;
    size_t score_bytes_per_rank = 0;
    size_t top_blocks_bytes_per_rank = 0;
    size_t idx_q_bytes_per_rank = 0;
    size_t candidate_bytes_per_rank = 0;

    size_t per_rank_total() const noexcept {
        return kv_bytes_per_rank + sink_bytes_per_rank + indexer_pool_bytes_per_rank +
               raw_ring_bytes_per_rank + score_bytes_per_rank +
               top_blocks_bytes_per_rank + idx_q_bytes_per_rank +
               candidate_bytes_per_rank;
    }
    size_t all_ranks_total(int tp) const noexcept {
        return per_rank_total() * static_cast<size_t>(tp < 1 ? 1 : tp);
    }
};

inline size_t kv_row_bytes_per_head(int kv_mode, int head_dim) {
    if (head_dim <= 0 || (head_dim % 32) != 0) {
        throw std::invalid_argument("qsa_wide: head_dim must be a positive multiple of 32");
    }
    const size_t hd = static_cast<size_t>(head_dim);
    if (kv_mode == 0) return 2u * hd * 2u;                         // K+V f16
    if (kv_mode == 1) return 2u * hd + 2u * (hd / 32u) * 2u;       // K+V q8_0 + scales
    if (kv_mode == 2) return hd + hd / 2u + 2u * (hd / 32u) * 2u;  // K q8_0 + V q4 + scales
    throw std::invalid_argument("qsa_wide: kv_mode must be 0 (f16), 1 (q8_0) or 2 (q4v)");
}

inline size_t indexer_block_bytes(int codec, int idx_dim) {
    if (idx_dim <= 0) throw std::invalid_argument("qsa_wide: idx_dim must be positive");
    const size_t d = static_cast<size_t>(idx_dim);
    if (codec == 0) return d * 2u;          // F16 row
    if (codec == 1) return d + 2u;          // E4M3 codes + F16 scale
    if (codec == 2) return 32u + 2u;        // C-RHT-2b codes + F16 RMS
    throw std::invalid_argument("qsa_wide: idx_pool_codec must be 0 (f16), 1 (e4m3) or 2 (crht2b)");
}

// Per-rank device accounting for a per-slot sparse wide layout. The pool and raw ring
// scale with slots; the score/top-k/Q scratch is shared across layers and sized by the
// widest row batch. MTP is absent in wide mode, so n_idx_layers counts trunk QSA layers.
inline WideCapacity compute_wide_capacity(const WideCapacityInputs& in) {
    if (in.slots <= 0 || in.slots > kMaxWideSlots || in.slot_ctx <= 0 ||
        in.kpool <= 0 || in.top_k <= 0 || (in.top_k % in.kpool) != 0 ||
        in.n_idx_layers < 0 || in.kv_heads_local <= 0 || in.idx_n_head <= 0 ||
        in.raw_ring_cap <= 0 || in.scratch_rows <= 0 || in.tp <= 0) {
        throw std::invalid_argument("qsa_wide: invalid capacity geometry");
    }
    WideCapacity c;
    const size_t slots = static_cast<size_t>(in.slots);
    const size_t ctx = static_cast<size_t>(in.slot_ctx);
    const size_t layers = static_cast<size_t>(in.n_idx_layers);
    const size_t n_top_pool = static_cast<size_t>(in.top_k / in.kpool);
    c.blocks_per_slot = ctx / static_cast<size_t>(in.kpool) + 1u;

    c.kv_bytes_per_rank = slots * ctx * layers * static_cast<size_t>(in.kv_heads_local) *
                          kv_row_bytes_per_head(in.kv_mode, in.head_dim);
    c.sink_bytes_per_rank = (in.kv_mode == 2)
        ? slots * layers * 2u * 4u * static_cast<size_t>(in.kv_heads_local) *
              static_cast<size_t>(in.head_dim) * 2u
        : 0u;
    const size_t pool_block = indexer_block_bytes(in.idx_pool_codec, in.idx_dim);
    const size_t pool_pad = (in.idx_pool_codec == 0)
        ? static_cast<size_t>(std::max(0, in.xmx_pool_pad_rows)) * static_cast<size_t>(in.idx_dim) * 2u
        : 0u;
    c.indexer_pool_bytes_per_rank = slots * layers * (c.blocks_per_slot * pool_block + pool_pad);
    c.raw_ring_bytes_per_rank = (in.raw_ring_per_slot ? slots : 1u) * layers *
                                static_cast<size_t>(in.raw_ring_cap) *
                                static_cast<size_t>(in.idx_dim) * sizeof(float);

    const QsaScoreChunkPlan plan =
        qsa_score_chunk_plan(static_cast<int>(c.blocks_per_slot),
                             static_cast<int>(n_top_pool), in.score_chunk_cap);
    const size_t scan_w = plan.cap > 0 ? static_cast<size_t>(plan.cap) : c.blocks_per_slot;
    const size_t rows = static_cast<size_t>(in.scratch_rows);
    c.score_bytes_per_rank = rows * scan_w * sizeof(float);
    c.top_blocks_bytes_per_rank = rows * n_top_pool * sizeof(int32_t);
    c.idx_q_bytes_per_rank = rows * static_cast<size_t>(in.idx_n_head) *
                             static_cast<size_t>(in.idx_dim) * sizeof(float);
    c.candidate_bytes_per_rank = plan.cap > 0
        ? rows * static_cast<size_t>(plan.cand_w) * (sizeof(float) + sizeof(int32_t))
        : 0u;
    return c;
}

inline size_t capacity_with_fixed(size_t fixed_bytes, const WideCapacity& c,
                                  int tp) noexcept {
    return fixed_bytes + c.all_ranks_total(tp);
}

inline bool capacity_fits(size_t fixed_bytes, const WideCapacity& c,
                          int tp, size_t wall_bytes) noexcept {
    if (fixed_bytes > wall_bytes) return false;
    return c.all_ranks_total(tp) <= wall_bytes - fixed_bytes;
}

} // namespace qsa_wide
} // namespace b70
