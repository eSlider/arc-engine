#pragma once
// shared/xe2_ops.hpp — Shared Xe2 SYCL Norms, RoPE, KV Attention (Single + Wide B<=32 + SWA + HD<=512),
// Activations (SwiGLU / GeGLU / Softcap), Qwen 3.5 Gated DeltaNet, & Deterministic MoE Routing.
//
// Host-safe subset under -DB70_SHARED_HOST_ONLY exposes moe_route_cpu_ref() for CPU CI verification.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "qsa_crht2b.hpp"

namespace b70 {
// KV cache block-32 codec ids (used by the templated QSA V2 kernels included below).
constexpr int B70_KV_F16 = 0;
constexpr int B70_KV_Q8  = 1;   // block-32 int8, scale = amax / 127
constexpr int B70_KV_Q4  = 2;   // block-32 nibbles, scale = amax / 7

// -----------------------------------------------------------------------------
// q4v quality upgrade (V FWHT-256 rotation + 4 exact BF16 attention sinks, revision 1).
// FWHT-256 is orthonormal (H/16; H^2 = 256 I, so the inverse is the same transform), exact in
// real arithmetic and the 1/16 factor is a power of two. V is rotated before the block-32 q4
// quantizer and the attention output is un-rotated after the PV reduction. Positions 0..3 of each
// layer keep exact BF16 K and rotated V rows in a tiny side buffer (k_sink/v_sink), indexed as
// [slot][pos][kv_head][256]. Host-safe helpers are used by the CPU reference tests.
// -----------------------------------------------------------------------------
constexpr int B70_KV_SINK_POS = 4;
constexpr int B70_KV_SINK_HD  = 256;

inline float b70_kv_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

// Round-to-nearest-even FP32 -> BF16 bits (same as gguf.hpp bf_rn).
inline uint16_t b70_kv_f32_to_bf16(float f) {
#ifndef B70_SHARED_HOST_ONLY
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
#else
    const uint32_t u = std::bit_cast<uint32_t>(f);
#endif
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Scalar orthonormal FWHT-256 reference (host tests + CPU oracle).
inline void b70_kv_fwht256_host(float* x) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= 0.0625f;
}

inline size_t b70_kv_sink_elems(int slots, int n_kv_heads, int head_dim = B70_KV_SINK_HD) {
    return static_cast<size_t>(slots) * static_cast<size_t>(B70_KV_SINK_POS) *
           static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
}

inline size_t b70_kv_sink_index(int slot, int pos, int kvh, int n_kv_heads, int d,
                                int head_dim = B70_KV_SINK_HD) {
    return (((static_cast<size_t>(slot) * B70_KV_SINK_POS + static_cast<size_t>(pos)) *
             static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kvh)) *
            static_cast<size_t>(head_dim)) + static_cast<size_t>(d);
}

inline float b70_kv_sink_read(const uint16_t* sink, int slot, int pos, int kvh, int n_kv_heads, int d) {
    return b70_kv_bf16_to_f32(sink[b70_kv_sink_index(slot, pos, kvh, n_kv_heads, d)]);
}
}

#ifndef B70_SHARED_HOST_ONLY
  #include "arch_config.hpp"
  #include "device.hpp"
  #include <sycl/sycl.hpp>
  #include <sycl/ext/intel/esimd.hpp>
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
  #include <sycl/ext/oneapi/matrix/matrix.hpp>
  #include <sycl/ext/oneapi/sub_group_mask.hpp>
  #include "xe2_qsa_v2_kernels.hpp"
  #include "xe2_qsa_int8_prefill.hpp"
#endif

namespace b70 {

// -----------------------------------------------------------------------------
// Host-Testable Deterministic IEEE MoE Router Reference (matches GPU kernel bit-for-bit!)
// Tie-break contract (matches inkling2/src/moe_route_opt.hpp):
//   larger score first; ties broken by lower expert index.
// -----------------------------------------------------------------------------
inline void moe_route_cpu_ref(
    const float* logits,          // [n_experts]
    int n_experts,
    int top_k,
    bool use_sigmoid,             // false = softmax (Gemma 4, Qwen 3/3.5/3.6 MoE), true = sigmoid
    bool norm_topk,               // renormalize top-k weights to sum to 1.0
    const float* per_expert_scale,// optional [n_experts] post-multiplier (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,             // [top_k]
    float* out_wts                // [top_k]
) {
    std::vector<float> probs(n_experts, 0.0f);
    if (use_sigmoid) {
        for (int e = 0; e < n_experts; ++e) probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
    } else {
        float mx = -1e38f;
        for (int e = 0; e < n_experts; ++e) if (logits[e] > mx) mx = logits[e];
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            probs[e] = std::exp(logits[e] - mx);
            sum += probs[e];
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int e = 0; e < n_experts; ++e) probs[e] *= inv;
    }

    std::vector<float> rem = probs;
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = 0;
        for (int e = 0; e < n_experts; ++e) {
            if (rem[e] > best_v) { best_v = rem[e]; best_e = e; }
        }
        out_ids[k] = best_e;
        out_wts[k] = probs[best_e];
        wsum += probs[best_e];
        rem[best_e] = -1e38f;
    }
    if (norm_topk) {
        float inv = 1.0f / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) out_wts[k] *= inv;
    }
    if (per_expert_scale) {
        for (int k = 0; k < top_k; ++k) out_wts[k] *= per_expert_scale[out_ids[k]];
    }
}

// -----------------------------------------------------------------------------
// Qwen4 (qwen4exp) Host-Safe Helpers & CPU References (shared by Qwen4Graph & CPU unit tests!)
// Exact match to llama.cpp/src/models/qwen4exp.cpp!
// -----------------------------------------------------------------------------

// Token ID bounds validation (throws std::out_of_range on invalid token IDs)
inline void validate_token_ids(const int32_t* tokens, int count, int vocab_size) {
    if (vocab_size <= 0) {
        throw std::out_of_range("Invalid vocab_size " + std::to_string(vocab_size));
    }
    if (count > 0 && !tokens) {
        throw std::invalid_argument("Null token buffer");
    }
    for (int i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size) {
            throw std::out_of_range(
                "Token ID " + std::to_string(tokens[i]) +
                " out of range [0, " + std::to_string(vocab_size) + ")"
            );
        }
    }
}

// Validate PLE n-gram metadata against per_layer_token_embd.weight geometry
inline void validate_ple_metadata(
    int ngram_size,
    int heads_per_ngram,
    int ple_n_heads,
    int ple_head_dim,
    uint64_t ple_tensor_ne0,
    int64_t ple_n_rows,
    const std::vector<uint64_t>& layer_multipliers,
    const std::vector<uint32_t>& head_offsets,
    const std::vector<uint32_t>& head_vocab_sizes
) {
    if (ngram_size < 2 || heads_per_ngram <= 0 || ple_n_heads != (ngram_size - 1) * heads_per_ngram) {
        throw std::runtime_error("Invalid PLE ngram_size / heads_per_ngram / ple_n_heads metadata");
    }
    if (static_cast<int>(layer_multipliers.size()) < ngram_size) {
        throw std::runtime_error("PLE layer_multipliers too short (need >= ngram_size)");
    }
    if (static_cast<int>(head_offsets.size()) < ple_n_heads ||
        static_cast<int>(head_vocab_sizes.size()) < ple_n_heads) {
        throw std::runtime_error("PLE head_offsets/head_vocab_sizes too short (need >= ple_n_heads)");
    }
    if (ple_head_dim <= 0 || static_cast<uint64_t>(ple_head_dim) != ple_tensor_ne0) {
        throw std::runtime_error("PLE head_dim mismatch with per_layer_token_embd.weight ne[0]");
    }
    if (ple_n_rows <= 0) {
        throw std::runtime_error("PLE table has zero rows");
    }
    for (int h = 0; h < ple_n_heads; ++h) {
        uint64_t vs = head_vocab_sizes[static_cast<size_t>(h)];
        uint64_t off = head_offsets[static_cast<size_t>(h)];
        if (vs == 0) {
            throw std::runtime_error("PLE head_vocab_sizes[" + std::to_string(h) + "] == 0");
        }
        if (off > static_cast<uint64_t>(ple_n_rows) || vs > static_cast<uint64_t>(ple_n_rows) - off) {
            throw std::runtime_error("PLE head " + std::to_string(h) + " range exceeds table rows");
        }
        if (off + vs - 1 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("PLE head " + std::to_string(h) + " row index overflows int32");
        }
    }
}

// Host-testable DeltaNet softplus reference (matches llama.cpp element_wise.cpp:182 even at a = -17)
inline float gdn_softplus_f32(float a) {
    return (a > 20.0f) ? a : std::log1p(std::exp(a));
}

// Host-testable Layer-40 MTP position-0 pairing descriptor (matches llama.cpp speculative.cpp:2036, 2155, 2278)
// For a trunk chunk at [pos0 .. pos0 + M - 1], Layer 40 receives ALL M tokens at positions [pos0 .. pos0 + M - 1]:
//   - index 0: (tokens[0], h = zeros if pos0 == 0 else h_trunk[pos0 - 1])
//   - index i >= 1: (tokens[i], h_trunk[pos0 + i - 1])
// Maintaining invariant mtp_pos == cur_pos == pos0 + M!
struct MtpPairEntry {
    int mtp_pos = 0;
    int32_t token = 0;
    int trunk_h_pos = -1; // -1 means zero hidden state (position 0), >= 0 means trunk hidden at that global pos
};

inline std::vector<MtpPairEntry> mtp_chunk_pairs(const int32_t* tokens, int pos0, int M) {
    std::vector<MtpPairEntry> out;
    out.reserve(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        int p = pos0 + i;
        out.push_back(MtpPairEntry{ p, tokens[i], p - 1 });
    }
    return out;
}

// PLE n-gram hash row indices for tokens at global positions [pos0 .. pos0 + M - 1]
// history[0 .. pos0 + M - 1] contains the token sequence up through the current chunk.
// Exact match to qwen4exp.cpp:1344-1370 (EOS resets preceding window; EOS itself does not cut its own context).
inline void ple_compute_ngram_rows(
    const int32_t* history,
    int pos0,
    int M,
    int ngram_size,
    int heads_per_ngram,
    int eos_token_id,
    const uint64_t* layer_multipliers,
    const uint32_t* head_offsets,
    const uint32_t* head_vocab_sizes,
    int32_t* out_rows // [M * (ngram_size - 1) * heads_per_ngram]
) {
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    for (int h = 0; h < n_heads; ++h) {
        if (head_vocab_sizes[h] == 0) {
            throw std::runtime_error("PLE head_vocab_sizes[" + std::to_string(h) + "] == 0");
        }
    }
    std::vector<int64_t> ctx(static_cast<size_t>(ngram_size));
    for (int i = 0; i < M; ++i) {
        const int p = pos0 + i;
        ctx[0] = static_cast<int64_t>(history[p]);
        bool cut = false;
        for (int s = 1; s < ngram_size; ++s) {
            const int32_t t = (cut || p < s) ? -1 : history[p - s];
            cut = cut || (t < 0) || (t == eos_token_id);
            ctx[static_cast<size_t>(s)] = cut ? static_cast<int64_t>(eos_token_id) : static_cast<int64_t>(t);
        }
        for (int n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * layer_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * layer_multipliers[static_cast<size_t>(j)];
            }
            const int base = (n - 2) * heads_per_ngram;
            for (int g = 0; g < heads_per_ngram; ++g) {
                const int h_i = base + g;
                uint64_t row_u64 = (mixed % static_cast<uint64_t>(head_vocab_sizes[h_i])) +
                                   static_cast<uint64_t>(head_offsets[h_i]);
                out_rows[static_cast<size_t>(i) * n_heads + h_i] = static_cast<int32_t>(row_u64);
            }
        }
    }
}

// Wide-batch per-slot PLE n-gram hash row indices for B concurrent sequences at slots[b], pos_arr[b].
// When pos_arr[b] == 0, preceding history is empty (matches fresh sequence start without reading stale slot history).
// Exact bit-for-bit match to calling ple_compute_ngram_rows independently on each slot's sequence.
inline void ple_compute_ngram_rows_wide(
    const std::vector<std::vector<int32_t>>& slot_histories,
    const int32_t* tokens,
    const int32_t* slots,
    const int32_t* pos_arr,
    int B,
    int ngram_size,
    int heads_per_ngram,
    int eos_token_id,
    const uint64_t* layer_multipliers,
    const uint32_t* head_offsets,
    const uint32_t* head_vocab_sizes,
    int32_t* out_rows // [B * (ngram_size - 1) * heads_per_ngram]
) {
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    std::vector<int32_t> win(static_cast<size_t>(ngram_size));
    // Rows for the same slot may carry consecutive chunk tokens; pending holds tokens
    // already consumed in this batch so later rows see the in-chunk history.
    std::vector<std::vector<int32_t>> pending(slot_histories.size());
    std::vector<int> pending_start(slot_histories.size(), -1);
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        const int pos = pos_arr[b];
        if (s < 0 || static_cast<size_t>(s) >= slot_histories.size()) {
            throw std::out_of_range("PLE wide slot index out of range");
        }
        if (pos < 0) {
            throw std::out_of_range("PLE wide position negative");
        }
        const auto& hist = slot_histories[static_cast<size_t>(s)];
        auto& pend = pending[static_cast<size_t>(s)];
        int& pstart = pending_start[static_cast<size_t>(s)];
        if (pstart < 0) pstart = pos;
        auto read_hist = [&](int hp) -> int32_t {
            if (hp >= pstart) {
                const size_t pi = static_cast<size_t>(hp - pstart);
                if (pi < pend.size()) return pend[pi];
            }
            const size_t h = static_cast<size_t>(hp);
            return (h < hist.size()) ? hist[h] : eos_token_id;
        };
        const int pre_len = std::min(pos, ngram_size - 1);
        for (int i = 0; i < pre_len; ++i) {
            win[static_cast<size_t>(i)] = read_hist(pos - pre_len + i);
        }
        win[static_cast<size_t>(pre_len)] = tokens[b];
        ple_compute_ngram_rows(
            win.data(), pre_len, 1,
            ngram_size, heads_per_ngram, eos_token_id,
            layer_multipliers, head_offsets, head_vocab_sizes,
            out_rows + static_cast<size_t>(b) * n_heads
        );
        if (pos >= pstart) {
            const size_t pi = static_cast<size_t>(pos - pstart);
            if (pend.size() <= pi) pend.resize(pi + 1, eos_token_id);
            pend[pi] = tokens[b];
        }
    }
}

// Hyper-Connection mix CPU reference (matches qwen4exp.cpp:361-428)
inline void hc_mix_cpu_ref(
    const float* x,       // [hc, E]
    const float* w_norm,  // [hc, E]
    const float* w_down,  // [hc_lr, hc*E] row-major
    const float* w_up,    // [hc*E, hc_lr] row-major
    const float* w_inject,// [hc, hc*E] row-major (nullable)
    int hc, int E, int hc_lr, float eps,
    float* out_mixed,     // [E]
    float* out_inject     // [hc] (nullable)
) {
    const int hc_dim = hc * E;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> xn(static_cast<size_t>(hc_dim));
    for (int s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (int e = 0; e < E; ++e) {
            float v = x[s * E + e];
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(E)) + eps);
        for (int e = 0; e < E; ++e) {
            xn[static_cast<size_t>(s * E + e)] = x[s * E + e] * inv * w_norm[s * E + e];
        }
    }
    std::vector<float> lo(static_cast<size_t>(hc_lr), 0.0f);
    for (int r = 0; r < hc_lr; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < hc_dim; ++c) acc += w_down[static_cast<size_t>(r) * hc_dim + c] * xn[static_cast<size_t>(c)];
        float v = acc * inv_hc;
        lo[static_cast<size_t>(r)] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> gate(static_cast<size_t>(hc_dim), 0.0f);
    for (int r = 0; r < hc_dim; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < hc_lr; ++c) acc += w_up[static_cast<size_t>(r) * hc_lr + c] * lo[static_cast<size_t>(c)];
        gate[static_cast<size_t>(r)] = acc;
    }
    for (int e = 0; e < E; ++e) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            float g = gate[static_cast<size_t>(s * E + e)];
            sum += xn[static_cast<size_t>(s * E + e)] * (1.0f / (1.0f + std::exp(-g)));
        }
        out_mixed[e] = sum * inv_hc;
    }
    if (w_inject && out_inject) {
        for (int s = 0; s < hc; ++s) {
            float acc = 0.0f;
            for (int c = 0; c < hc_dim; ++c) acc += w_inject[static_cast<size_t>(s) * hc_dim + c] * xn[static_cast<size_t>(c)];
            out_inject[s] = acc * inv_hc;
        }
    }
}

// Hyper-Connection combine CPU reference (matches qwen4exp.cpp:430-458)
inline void hc_combine_cpu_ref(
    float* residual,      // [hc, E] updated in-place
    const float* block_out,// [E]
    const float* inject,  // [hc]
    int hc, int E
) {
    for (int s = 0; s < hc; ++s) {
        float w = 2.0f / (1.0f + std::exp(-inject[s]));
        for (int e = 0; e < E; ++e) {
            residual[s * E + e] += block_out[e] * w;
        }
    }
}

// QSA kpool block pooling & tail selection planner (exact match to llama-memory-hybrid-idx.cpp:884-1002)
struct QsaKpoolPlan {
    int b_first = 0;      // first newly completed block index
    int b_last_excl = 0;  // exclusive end of newly completed block indices
    int nv_blocks = 0;    // visible complete blocks for a token at pos
    int n_tail = 0;       // incomplete tail token count in [0 .. kpool-1]
    int tail_start = 0;   // first tail token position (nv_blocks * kpool)
    bool needs_sparse = false;
};

// QSA tile8-union buffer capacity: at most 8 rows x n_top_pool unique blocks per 8-query tile.
inline constexpr int qsa_tile8_union_cap(int n_top_pool) { return 8 * n_top_pool; }

// Host-testable mirror of the Q8/q4v small-M XMX sparse decode dispatch predicate. The QSA_FAST
// path uses it to compose with the existing XMX decode flags: when the current selector would
// launch the XMX split-K decode kernel (M=2..8, non-tree, q8_0/q4v KV), the fast path stays out
// of the way so prod-env tokens stay identical; without the XMX flags the fast path replaces the
// legacy scalar kernels. Keep this predicate in sync with launch_qsa_sparse_attn_256.
inline bool qsa_sparse_decode_xmx_selected(
    bool has_xmx, bool tiled_q8, bool tree, int M, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, bool union_ready, int union_cap,
    bool split_ready, size_t split_scratch_floats,
    bool decode_xmx_flag, bool decode_pipe_flag, int req_splits) noexcept {
    if (!has_xmx || tree || !tiled_q8) return false;
    if (!(decode_xmx_flag || decode_pipe_flag)) return false;
    if (M < 2 || M > 8 || kpool != 4 || n_kv_heads <= 0 || n_heads != n_kv_heads * 8) return false;
    if (!union_ready || union_cap < qsa_tile8_union_cap(n_top_pool)) return false;
    if (!split_ready || split_scratch_floats == 0) return false;
    int n_splits = std::max(1, std::min(req_splits, 32));
    const int max_by_pool = std::max(1, (n_top_pool + 7) / 8);
    if (n_splits > max_by_pool) n_splits = max_by_pool;
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * 258u;
    if (n_splits > static_cast<int>(split_scratch_floats / need))
        n_splits = static_cast<int>(split_scratch_floats / need);
    return n_splits >= 1;
}

inline QsaKpoolPlan qsa_kpool_plan_chunk(int pos0, int M, int kpool, int top_k) {
    QsaKpoolPlan pl;
    pl.b_first     = pos0 / kpool;
    pl.b_last_excl = (pos0 + M) / kpool;
    int last_pos   = pos0 + M - 1;
    pl.nv_blocks   = (last_pos + 1) / kpool;
    pl.n_tail      = (last_pos + 1) % kpool;
    pl.tail_start  = pl.nv_blocks * kpool;
    pl.needs_sparse = (pl.nv_blocks > (top_k / kpool));
    return pl;
}

// First position whose attention takes the sparse QSA path: the number of visible complete kpool
// blocks exceeds top_k / kpool. With top_k=2048, kpool=4 this is 2051 (positions <= 2050 are dense).
inline int qsa_first_sparse_pos(int kpool, int top_k) {
    return (top_k / kpool + 1) * kpool - 1;
}

// Wave-9F TP QSA prefill row sharding: each TP rank scores/top-ks a contiguous slice of the
// micro-batch rows, then the ranks exchange the sparse rows' top blocks through host staging.
// Only whole prefill micro-batches (M >= tp*16, >= 32 rows/rank) above the pooled-block threshold
// shard; decode/verify, DDTree, wide and KV-only/MTP paths keep the full-row path.
struct QsaTpShardPlan {
    bool shard = false;
    int row_off = 0;
    int rows = 0;
};
inline QsaTpShardPlan qsa_tp_shard_plan(int tp, int r, int M, int nv_blocks, int n_top_pool,
                                        int min_blocks, bool enabled, bool allowed) {
    QsaTpShardPlan p;
    if (!enabled || !allowed || tp <= 1 || r < 0 || r >= tp || M < tp * 16 ||
        (M / tp) < 32 || nv_blocks <= n_top_pool || nv_blocks < std::max(1, min_blocks)) {
        return p;
    }
    p.shard = true;
    p.row_off = r * (M / tp) + std::min(r, M % tp);
    p.rows = M / tp + (r < M % tp ? 1 : 0);
    return p;
}

// Opt-in async TP PLE staging plan (B70_PLE_ASYNC_TP): on TP>1 small-M decode/verify
// launches, rank 0 gathers the remaining rows [row_start, n_rows) of the shared host PLE
// staging buffer with io_uring after embed_init while both ranks queue all of Layer 0.
// After Layer 0 the ranks synchronize before uploading the shared buffer, removing the
// per-rank synchronous slice from the Layer-0 attention allreduce. Legacy sync path is
// used when disabled, on TP=1, wide slots, prefill pipeline, M > 8, or io_uring absent.
struct PleAsyncTpPlan {
    bool active = false;
    bool deferred_upload = false;
    bool uring_rows = false;
    int row_start = 0;
    int row_end = 0;
};
inline PleAsyncTpPlan ple_async_tp_plan(bool opt_in, bool has_ple, bool defer_to_l0, int tp,
                                        int m, bool wide, bool pipeline, bool uring_enabled,
                                        int row_start, int n_rows) noexcept {
    PleAsyncTpPlan p;
    if (!opt_in || !has_ple || !defer_to_l0 || tp <= 1 || wide || pipeline || !uring_enabled ||
        m <= 0 || m > 8 || n_rows <= 0) {
        return p;
    }
    p.row_start = std::clamp(row_start, 0, n_rows);
    p.row_end = n_rows;
    p.active = true;
    p.deferred_upload = true;
    p.uring_rows = p.row_start < n_rows;
    return p;
}

// Disjoint contiguous rank slice of PLE staging rows [row_start, n_rows_total). Legacy
// synchronous TP>1 PLE gather keeps this exact partition; async TP uses rank 0 for the suffix.
inline void ple_rank_slice(int r, int tp, int n_rows_total, int row_start, int& i0, int& i1) noexcept {
    row_start = std::clamp(row_start, 0, std::max(0, n_rows_total));
    const int span = n_rows_total - row_start;
    if (span <= 0 || tp <= 0 || r < 0 || r >= tp) {
        i0 = i1 = row_start;
        return;
    }
    i0 = row_start + (span * r) / tp;
    i1 = row_start + (span * (r + 1)) / tp;
}

// Speculative verify [pos, pos + k] selects one attention path for the whole span from its last
// row, so a dense span must not cross into sparse QSA (upstream xe-serve PR #152). At the last
// dense position (first_sparse_pos - 1) this returns k=0: a target-only step, then full drafts
// resume at first_sparse_pos. Mirrors Q4QsaIndexGeometry::cap_verify_draft.
inline int qsa_cap_verify_draft(int pos, int k, int kpool, int top_k) {
    const int first = qsa_first_sparse_pos(kpool, top_k);
    return pos < first ? std::min(k, first - 1 - pos) : k;
}

// Forced/structured runs budget the anchor row inside rows (> 0). Mirrors cap_verify_rows.
inline int qsa_cap_verify_rows(int pos, int rows, int kpool, int top_k) {
    return rows > 0 ? 1 + qsa_cap_verify_draft(pos, rows - 1, kpool, top_k) : 0;
}

// Flash-decode (HD = 256) split block size. Host-safe: xe2_qsa_decode.hpp plans its rows with it.
// Pure M-invariant split block size depending ONLY on seq_len (guarantees 0-ULP bit-exact MTP=0 == MTP=1..7 == Adapt5!)
inline int fd256_block_size(int seq_len) noexcept {
    if (seq_len <= 128)  return 8;   // 1..16 splits (100% M-invariant!)
    if (seq_len <= 256)  return 16;  // 9..16 splits
    if (seq_len <= 512)  return 32;  // 9..16 splits
    if (seq_len <= 2048) return 64;  // 9..32 splits (full 40-Xe2-core saturation at pos=512..2048!)
    if (seq_len <= 4096) return 128; // 17..32 splits up to 4096
    return (seq_len + 31) / 32;      // <= 32 splits for any ctx > 4096 (100% M-invariant!)
}

// ---------------------------------------------------------------------------------------------
// QSA indexer score-matrix chunking (E28 step 2). Host-safe: no SYCL.
//
// The score matrix is [rows, visible_blocks] and is sized by the *context*, not by the batch:
// prefill_mb_cap(512) x max_blocks x 4 B = 0.50 GiB/rank at 1M ctx. Keeping only `cap` block
// columns live and walking the block axis in chunks removes that term without changing which
// blocks the top-k selects:
//   * a block dropped by its own chunk's top-k can never be in the global top-k, because the
//     chunk already holds k blocks that outrank it (see qsa_topk_chunked_ref);
//   * the merge runs the same 8-pass radix select over the union of the per-chunk candidates,
//     so the output set and its ascending order are identical to the single-shot select.
// ---------------------------------------------------------------------------------------------
struct QsaScoreChunkPlan {
    int cap = 0;        // block columns per chunk (0 = single-shot: the whole row is live)
    int n_chunks = 1;   // chunks covering max_blocks
    int cand_w = 0;     // candidate slots per row = sum over chunks of min(chunk width, n_top_pool)
};

// Bit pattern of a score as the top-k radix sees it: non-positive values rank as 0u.
inline uint32_t qsa_score_bits(float v) {
    if (!(v > 0.0f)) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

inline QsaScoreChunkPlan qsa_score_chunk_plan(int max_blocks, int n_top_pool, int cap) {
    QsaScoreChunkPlan p;
    if (cap <= 0 || n_top_pool <= 0 || cap >= max_blocks) return p;
    p.cap = cap;
    p.n_chunks = (max_blocks + cap - 1) / cap;
    for (int c = 0; c < p.n_chunks; ++c) {
        const int lo = c * cap;
        const int hi = (c + 1) * cap < max_blocks ? (c + 1) * cap : max_blocks;
        p.cand_w += (hi - lo) < n_top_pool ? (hi - lo) : n_top_pool;
    }
    return p;
}

// Qwen4 prefill chunk/micro-batch caps (mirrors Qwen4Graph's constructor policy).
inline constexpr int kQsaPrefillChunkMin = 256;
inline constexpr int kQsaPrefillChunkTpMbDefault = 512;
inline constexpr int kQsaPrefillChunkTpMbMax = 1024;
inline constexpr int kQsaPrefillChunkTpMax = 2048;
inline constexpr int kQsaPrefillChunk1xMax = 2048;

struct QsaPrefillChunkCaps {
    int chunk_cap = kQsaPrefillChunkMin;
    int mb_cap = kQsaPrefillChunkMin;
};

// Pure host resolution of B70_TP_PREFILL_CHUNK / B70_TP_PIPE_MB_CAP / B70_PREFILL_CHUNK.
// Keeps the constructor arithmetic unchanged while letting CPU tests cover TP1/TP2 and overrides.
inline QsaPrefillChunkCaps qsa_prefill_chunk_caps(
    int tp, int wide_slots, int max_ctx, bool pipelined,
    int req_tp_chunk, int req_tp_mb_cap, int req_1x_chunk) {
    QsaPrefillChunkCaps caps;
    if (pipelined) {
        const int clamped_tp = std::max(kQsaPrefillChunkMin, std::min(req_tp_chunk, kQsaPrefillChunkTpMax));
        caps.chunk_cap = std::max(kQsaPrefillChunkMin, std::min(clamped_tp, std::max(kQsaPrefillChunkMin, max_ctx)));
        caps.mb_cap = std::max(kQsaPrefillChunkMin,
                               std::min(req_tp_mb_cap, std::min(kQsaPrefillChunkTpMbMax, caps.chunk_cap)));
    } else if (tp == 1 && wide_slots == 1) {
        const int clamped = std::max(kQsaPrefillChunkMin, std::min(req_1x_chunk, kQsaPrefillChunk1xMax));
        caps.chunk_cap = std::max(kQsaPrefillChunkMin, std::min(clamped, std::max(kQsaPrefillChunkMin, max_ctx)));
        caps.mb_cap = caps.chunk_cap;
    }
    return caps;
}

// Fail-closed guard for the QSA indexer score launch. The scalar score kernel maps one
// 16-lane sub-group per (row, block) pair and packs 16 SGs per work-group, so the 1-D
// nd_range carries ceil(M * scan_w / 16) * 256 work-items (= M * scan_w * 16 when aligned).
// DPC++ compiles id queries with -fsycl-id-queries-range=int by default and aborts at launch
// once the range exceeds INT_MAX (llama.cpp #34326: 2^31 work-items at deep prefill).
// All products use uint64_t saturation so INT_MAX inputs cannot overflow the check itself.
struct QsaScoreLaunchPlan {
    uint64_t pairs = 0;       // M * scan_w row/block pairs (int * int < 2^62)
    uint64_t num_wgs = 0;     // work-groups in the 1-D launch
    uint64_t work_items = 0;  // exact when <= INT_MAX; INT_MAX + 1 sentinel otherwise
    bool exceeds_int = false;
};

inline QsaScoreLaunchPlan qsa_score_launch_plan(int M, int scan_w) {
    QsaScoreLaunchPlan p;
    if (M <= 0 || scan_w <= 0) return p;
    constexpr uint64_t kWgSg = 16;
    constexpr uint64_t kSg = 16;
    constexpr uint64_t kWorkItemsPerWg = kWgSg * kSg;
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
    p.pairs = static_cast<uint64_t>(M) * static_cast<uint64_t>(scan_w);
    p.num_wgs = (p.pairs + kWgSg - 1) / kWgSg;
    if (p.num_wgs > limit / kWorkItemsPerWg) {
        p.exceeds_int = true;
        p.work_items = limit + 1u;
    } else {
        p.work_items = p.num_wgs * kWorkItemsPerWg;
    }
    return p;
}

inline void qsa_score_check_launch(int M, int scan_w, const char* what = "Qwen4 QSA indexer score launch") {
    const QsaScoreLaunchPlan p = qsa_score_launch_plan(M, scan_w);
    if (!p.exceeds_int) return;
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
    throw std::length_error(
        std::string(what) +
        " exceeds SYCL int id-query range (-fsycl-id-queries-range=int): M=" + std::to_string(M) +
        " scan_w=" + std::to_string(scan_w) +
        " work_items > " + std::to_string(limit) +
        "; reduce ctx or prefill chunk (B70_PREFILL_CHUNK/B70_TP_PREFILL_CHUNK/B70_TP_PIPE_MB_CAP)"
        " or set B70_QSA_SCORE_CHUNK");
}

inline void qsa_score_validate_prefill(int max_ctx, int kpool, int prefill_rows, int score_chunk_cap = 0) {
    if (max_ctx <= 0 || kpool <= 0 || prefill_rows <= 0) return;
    const int max_blocks = max_ctx / kpool + (max_ctx % kpool != 0 ? 1 : 0) + 1;
    const int scan_w = (score_chunk_cap > 0 && score_chunk_cap < max_blocks)
                           ? score_chunk_cap : max_blocks;
    const QsaScoreLaunchPlan p = qsa_score_launch_plan(prefill_rows, scan_w);
    if (!p.exceeds_int) return;
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
    throw std::length_error(
        "Qwen4 QSA prefill launch exceeds SYCL int id-query range (-fsycl-id-queries-range=int): "
        "ctx=" + std::to_string(max_ctx) + " kpool=" + std::to_string(kpool) +
        " rows=" + std::to_string(prefill_rows) + " scan_w=" + std::to_string(scan_w) +
        (score_chunk_cap > 0 ? " (B70_QSA_SCORE_CHUNK=" + std::to_string(score_chunk_cap) + ")" : "") +
        " work_items > " + std::to_string(limit) +
        "; reduce ctx or prefill chunk (B70_PREFILL_CHUNK/B70_TP_PREFILL_CHUNK/B70_TP_PIPE_MB_CAP)"
        " or set B70_QSA_SCORE_CHUNK");
}

// Candidate slots row `nv` (visible blocks) spends on chunk c: the chunk's visible blocks, capped at k.
inline int qsa_chunk_cand_count(int nv, int cap, int c, int k) {
    const int lo = c * cap;
    const int hi = (lo + cap) < nv ? (lo + cap) : nv;
    if (hi <= lo) return 0;
    const int w = hi - lo;
    return w < k ? w : k;
}

// First candidate slot of chunk c in row `nv` (earlier chunks first, so the row stays index-ascending).
inline int qsa_chunk_cand_offset(int nv, int cap, int c, int k) {
    int off = 0;
    for (int j = 0; j < c; ++j) off += qsa_chunk_cand_count(nv, cap, j, k);
    return off;
}

inline int qsa_chunk_cand_total(int nv, int cap, int n_chunks, int k) {
    int total = 0;
    for (int c = 0; c < n_chunks; ++c) total += qsa_chunk_cand_count(nv, cap, c, k);
    return total;
}

// Opt-in M=1 long-context (chunked) QSA indexer decode split across TP ranks: each rank scores/top-ks
// the chunks it owns (c % tp == rank), the chunk candidate slices are exchanged through shared host
// staging and both ranks run the unchanged exact merge (bit-identical top blocks). Decode only:
// M=1, non-tree, more than one active score chunk. Default off (B70_QSA_IDX_TP_SPLIT=1).
inline int qsa_decode_chunk_owner(int chunk, int tp) noexcept {
    return (tp > 0) ? (chunk % tp) : 0;
}
inline bool qsa_idx_decode_chunk_shard(int tp, int r, int M, bool tree, int n_chunks, int nv,
                                       int n_top_pool, int cap, bool enabled, bool staging_ready) noexcept {
    if (!enabled || !staging_ready || tp <= 1 || r < 0 || r >= tp || tree || M != 1) return false;
    if (cap <= 0 || n_chunks <= 1 || nv <= n_top_pool || n_top_pool <= 0) return false;
    for (int c = 0; c < n_chunks; ++c) {
        const int cnt = qsa_chunk_cand_count(nv, cap, c, n_top_pool);
        if (cnt <= 0 || cnt > n_top_pool) return false;
    }
    return true;
}

// Deterministic host reference of the GPU 8-pass 4-bit MSB radix select (launch_qsa_topk_blocks):
// non-positive scores rank as 0u, ties are settled by the lowest block index.
struct QsaRadixSel {
    uint32_t thresh = 0u;  // bit pattern of the k-th largest score
    int tie_budget = 0;    // exact ties at `thresh` that still fit
};

inline QsaRadixSel qsa_radix_select_ref(const float* s, int n, int k) {
    QsaRadixSel sel;
    if (!s || n <= 0 || k <= 0) return sel;
    uint32_t prefix = 0u, prefix_mask = 0u;
    int remaining = k;
    for (int shift = 28; shift >= 0; shift -= 4) {
        uint32_t hist[16] = {};
        for (int b = 0; b < n; ++b) {
            const uint32_t u = qsa_score_bits(s[b]);
            if ((u & prefix_mask) == prefix) hist[(u >> shift) & 0xFu]++;
        }
        for (int bin = 15; bin >= 0; --bin) {
            if (static_cast<int>(hist[bin]) < remaining) {
                remaining -= static_cast<int>(hist[bin]);
            } else {
                prefix |= static_cast<uint32_t>(bin) << shift;
                break;
            }
        }
        prefix_mask |= 0xFu << shift;
    }
    sel.thresh = prefix;
    sel.tie_budget = remaining;
    return sel;
}

// Single-shot select (== launch_qsa_topk_blocks): ascending block indices, `k` of them when n > k.
inline void qsa_topk_global_ref(const float* s, int n, int k, int32_t* out) {
    if (!s || !out || k <= 0 || n <= k) return;
    const QsaRadixSel sel = qsa_radix_select_ref(s, n, k);
    int slot = 0, ties = 0;
    for (int b = 0; b < n; ++b) {
        const uint32_t u = qsa_score_bits(s[b]);
        if (u > sel.thresh || (u == sel.thresh && ties < sel.tie_budget)) out[slot++] = b;
        ties += (u == sel.thresh);
    }
}

// Chunked select (== score-range kernel + chunk top-k + merge). Must match qsa_topk_global_ref exactly.
inline void qsa_topk_chunked_ref(const float* s, int n, int k, int cap, int n_chunks, int32_t* out) {
    if (!s || !out || k <= 0 || n <= k) return;
    std::vector<float> cs;
    std::vector<int32_t> cb;
    for (int c = 0; c < n_chunks; ++c) {
        const int lo = c * cap;
        const int hi = (lo + cap) < n ? (lo + cap) : n;
        const int count = qsa_chunk_cand_count(n, cap, c, k);
        if (count <= 0) continue;
        if (hi - lo <= count) {                       // whole chunk survives
            for (int b = lo; b < hi; ++b) { cs.push_back(s[b]); cb.push_back(b); }
            continue;
        }
        const QsaRadixSel sel = qsa_radix_select_ref(s + lo, hi - lo, count);
        int ties = 0;
        for (int b = lo; b < hi; ++b) {
            const uint32_t u = qsa_score_bits(s[b]);
            if (u > sel.thresh || (u == sel.thresh && ties < sel.tie_budget)) {
                cs.push_back(s[b]);
                cb.push_back(b);
            }
            ties += (u == sel.thresh);
        }
    }
    const int total = static_cast<int>(cs.size());
    if (total <= k) {                                  // no merge needed
        for (int j = 0; j < total; ++j) out[j] = cb[static_cast<size_t>(j)];
        return;
    }
    const QsaRadixSel sel = qsa_radix_select_ref(cs.data(), total, k);
    int slot = 0, ties = 0;
    for (int j = 0; j < total; ++j) {
        const uint32_t u = qsa_score_bits(cs[static_cast<size_t>(j)]);
        if (u > sel.thresh || (u == sel.thresh && ties < sel.tie_budget)) out[slot++] = cb[static_cast<size_t>(j)];
        ties += (u == sel.thresh);
    }
}

// XMX QSA score kernel reads whole 8-block DPAS tiles at the end of the score range; the F16 indexer pool
// allocation therefore carries this many spare rows past max_blocks. The score mask drops those rows, so
// the load is only about staying inside the allocation.
inline constexpr int qsa_score_xmx_pad_rows = 32;

// Prefill XMX score kernel eligibility: the F16 pool is loaded directly; the E4M3 pool
// codes are copied into an F16 scratch (with 8-block tile padding) and then use the same
// kernel. Decode/verify (small M), non-4-head models, DDTree and empty scans stay scalar.
inline bool qsa_score_xmx_eligible(int M, int idx_n_head, int scan_w,
                                   bool has_f16_pool, bool has_e4m3_pool,
                                   bool has_q_f16, bool has_k_f16) {
    if (M < 32 || idx_n_head != 4 || scan_w <= 0 || !has_q_f16) return false;
    if (has_f16_pool) return true;
    return has_e4m3_pool && has_k_f16;
}

// Host mirror of the decode/verify scalar score kernel: one subgroup owns block column g = b - b_lo
// and scores all M rows (M <= 8) from a single K read. Row m is visible only when it owns block b
// (comp = (pos0 + m + 1) / kpool > n_top_pool and b < comp); other cells stay untouched.
inline void qsa_score_128_scalar_ref(
    const float* q_idx,      // [M, idx_n_head, 128]
    const float* k_pooled,   // [max_blocks, 128]
    float* scores,           // [M, stride]
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head
) {
    constexpr int D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int g = 0; g < scan_w; ++g) {
        const int b = b_lo + g;
        const float* kp = k_pooled + static_cast<size_t>(b) * D;
        for (int m = 0; m < M; ++m) {
            const int nv = (pos0 + m + 1) / kpool;
            if (nv <= n_top_pool || b >= nv) continue;
            float total_s = 0.0f;
            for (int h = 0; h < idx_n_head; ++h) {
                const float* qp = q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                if (dot > 0.0f) total_s += dot;
            }
            scores[static_cast<size_t>(m) * stride + g] = total_s * scale;
        }
    }
}

// Host mirror of the XMX QSA score kernel's grid/mask/indexing: 16 queries per WG (one per subgroup lane),
// 8 SGs x 4 tiles x 8 K-rows = 256 block columns per WG. `k_pooled` is the full [max_blocks, 128] pool
// (F16 values widened to float); `scores` entries outside the kernel mask are left untouched.
inline void qsa_score_128_xmx_ref(
    const float* q_idx,      // [M, 4, 128]
    const float* k_pooled,   // [max_blocks, 128]
    float* scores,           // [M, stride]
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head
) {
    constexpr int D = 128;
    constexpr int BLOCKS_PER_SG = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int n_qb = (M + 15) / 16;
    const int n_gx = (scan_w + 255) / 256;
    for (int qb = 0; qb < n_qb; ++qb) {
        for (int gx = 0; gx < n_gx; ++gx) {
            const int g_wg = gx * 256;
            int max_cg = 0;
            for (int lane = 0; lane < 16; ++lane) {
                const int m = qb * 16 + lane;
                if (m >= M) continue;
                const int comp_abs = (pos0 + m + 1) / kpool;
                const int comp_rel = (comp_abs > n_top_pool) ? (comp_abs - b_lo) : 0;
                if (comp_rel > max_cg) max_cg = comp_rel;
            }
            if (max_cg <= 0 || g_wg >= max_cg || g_wg >= scan_w) continue;
            for (int sg = 0; sg < 8; ++sg) {
                const int g0 = g_wg + sg * BLOCKS_PER_SG;
                if (g0 >= max_cg || g0 >= scan_w) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int m = qb * 16 + lane;
                    if (m >= M) continue;
                    const int comp_abs = (pos0 + m + 1) / kpool;
                    if (comp_abs <= n_top_pool) continue;
                    const int comp_rel = comp_abs - b_lo;
                    for (int tile = 0; tile < 4; ++tile) {
                        for (int r = 0; r < 8; ++r) {
                            const int g = g0 + tile * 8 + r;
                            if (g < 0 || g >= comp_rel || g >= scan_w || g >= stride) continue;
                            const float* kp = k_pooled + static_cast<size_t>(b_lo + g) * D;
                            float total_s = 0.0f;
                            for (int h = 0; h < idx_n_head; ++h) {
                                const float* qp = q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D;
                                float dot = 0.0f;
                                for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                                if (dot > 0.0f) total_s += dot;
                            }
                            scores[static_cast<size_t>(m) * stride + g] = total_s * scale;
                        }
                    }
                }
            }
        }
    }
}

// Exact Milakov-Gimelshein global (argmax, max_logit, sum_exp, p_max) reduction across TP >= 1 shards.
// Breaks logit ties deterministically by lower global token ID (bit-exact match to argmax!).
struct ArgmaxProbResult {
    int32_t best_id   = 0;
    float   max_logit = -1e38f;
    float   sum_exp   = 1.0f;
    float   p_max     = 1.0f;
};

inline ArgmaxProbResult combine_tp_argmax_prob(
    const int32_t* ids, const float* max_logits, const float* sum_exps, int tp
) {
    ArgmaxProbResult res{};
    if (tp <= 0 || !ids || !max_logits || !sum_exps) return res;
    for (int r = 0; r < tp; ++r) {
        if (r == 0 || max_logits[r] > res.max_logit ||
            (max_logits[r] == res.max_logit && ids[r] < res.best_id)) {
            res.max_logit = max_logits[r];
            res.best_id   = ids[r];
        }
    }
    double total_se = 0.0;
    for (int r = 0; r < tp; ++r) {
        if (sum_exps[r] > 0.0f) {
            const double scale = (max_logits[r] == res.max_logit) ? 1.0 :
                std::exp(static_cast<double>(max_logits[r]) - static_cast<double>(res.max_logit));
            total_se += static_cast<double>(sum_exps[r]) * scale;
        }
    }
    res.sum_exp = static_cast<float>(total_se);
    res.p_max   = (total_se > 0.0) ? static_cast<float>(1.0 / total_se) : 0.0f;
    return res;
}

// 100% Lossless Confidence-Gated Adaptive MTP configuration & per-draft stopping decision.
// Target trunk always verifies with exact greedy argmax over full vocab -> 0% quality loss!
struct AdaptiveMtpConfig {
    bool  enabled     = false;
    float tau_step    = 0.70f; // stop drafting further once p_max_d < tau_step
    float tau_cum     = 0.30f; // stop drafting further once discounted cum_prob < tau_cum
    float tau_skip    = 0.0f;  // if > 0 and d == 0 && p_max_0 < tau_skip, skip draft 0 (verify M=1 only)
    float depth_decay = 0.70f; // per-step Markov confidence discount for recursive drafts d >= 1
    bool  drop_tail   = true;  // if true and stopping due to cum_prob < tau_cum (d > 0), drop low-conf tail draft d

    // Opt-in calibrated cost-aware depth policy (#153). Inactive unless enabled && cost_policy.
    // Defaults are calibrated on the 2x B580 XeBit3 q8_0 production profile (see docs/mtp-depth-audit.md);
    // env overrides exist only for calibration experiments and leave the default policy untouched.
    bool  cost_policy    = false;
    float cost_cal[5]    = {0.10f, 0.28f, 0.48f, 0.68f, 0.95f}; // q(p_max) knots at p=0,.25,.5,.75,1
    float cost_pos[4]    = {1.00f, 0.60f, 0.30f, 0.15f};       // per-draft-position conditional survival factor
    float cost_row_ms    = 1.00f;  // marginal verify cost of the first extra row (M=1 -> M=2)
    float cost_row_decay = 0.86f;  // concave marginal-row decay: next extra row costs *decay
    float cost_draft_ms  = 1.50f;  // one MTP draft pass cost
    float cost_token_ms  = 6.00f;  // reference per-token step time for expected-token value
    float cost_margin    = 1.00f;  // safety multiplier applied to marginal cost
};

// Runtime `O mtp_tau_milli <int>` / `O mtp_tau_cum_milli <int>` for serve policy (P4):
// only when adaptive MTP is enabled; thousandths map to tau_step / tau_cum.
inline bool set_adaptive_mtp_tau_milli(AdaptiveMtpConfig& cfg, const char* key, int val) {
    if (!cfg.enabled || val < 0 || val > 1000) return false;
    if (std::strcmp(key, "mtp_tau_milli") == 0) {
        cfg.tau_step = static_cast<float>(val) / 1000.0f;
        return true;
    }
    if (std::strcmp(key, "mtp_tau_cum_milli") == 0) {
        cfg.tau_cum = static_cast<float>(val) / 1000.0f;
        return true;
    }
    return false;
}

struct AdaptiveMtpStepDecision {
    bool  keep_draft    = true;  // whether to include draft d in the verify batch (cur_nd = d + 1 vs d)
    bool  continue_next = false; // whether to proceed to draft d + 1
    float new_cum_prob  = 1.0f;
};

inline AdaptiveMtpStepDecision adaptive_mtp_step_decision(
    const AdaptiveMtpConfig& cfg, int d, int max_nd, float p_max_d, float prev_cum_prob
) {
    AdaptiveMtpStepDecision dec{};
    const float p = (p_max_d < 0.0f) ? 0.0f : ((p_max_d > 1.0f) ? 1.0f : p_max_d);
    const float gamma = (d > 0) ? ((cfg.depth_decay < 0.0f) ? 0.0f : ((cfg.depth_decay > 1.0f) ? 1.0f : cfg.depth_decay)) : 1.0f;
    const float cum = prev_cum_prob * p * gamma;
    dec.new_cum_prob = cum;
    if (!cfg.enabled) {
        dec.keep_draft    = true;
        dec.continue_next = (d + 1 < max_nd);
        return dec;
    }
    if (d == 0 && cfg.tau_skip > 0.0f && p < cfg.tau_skip) {
        dec.keep_draft    = false;
        dec.continue_next = false;
        return dec;
    }
    const bool low_conf = (p < cfg.tau_step) || (cum < cfg.tau_cum);
    if (low_conf) {
        dec.keep_draft    = !(cfg.drop_tail && d > 0 && cum < cfg.tau_cum);
        dec.continue_next = false;
        return dec;
    }
    dec.keep_draft    = true;
    dec.continue_next = (d + 1 < max_nd);
    return dec;
}

// ---- Calibrated cost-aware adaptive MTP draft-depth policy (#153) ----
// Maps the draft model's per-step p_max through an empirical piecewise-linear acceptance curve,
// compares expected accepted-token value against a concave marginal verify-row cost plus the
// next draft pass cost, and keeps/drops/continues within bounded [0, max_nd] depth. Target
// verification is unchanged and exact. The per-request EWMA scale adapts the calibrated curve
// to the observed acceptance ratio (fast drop after a miss, fast retry/recovery after a hit)
// without wall-clock or random state, so one request/seed stays deterministic.
struct AdaptiveMtpCostState {
    float cal_scale  = 1.0f; // EWMA correction to the calibrated acceptance curve
    int   low_streak = 0;    // consecutive steps with zero accepted drafts
    int   steps      = 0;
    void reset() { cal_scale = 1.0f; low_streak = 0; steps = 0; }
};

inline float adaptive_mtp_cost_accept(const AdaptiveMtpConfig& cfg, float p_max) {
    const float p = (p_max < 0.0f) ? 0.0f : ((p_max > 1.0f) ? 1.0f : p_max);
    constexpr int kKnots = 5;
    const float x = p * static_cast<float>(kKnots - 1);
    int i = static_cast<int>(x);
    if (i < 0) i = 0;
    if (i > kKnots - 2) i = kKnots - 2;
    const float t = x - static_cast<float>(i);
    const float q = cfg.cost_cal[i] + (cfg.cost_cal[i + 1] - cfg.cost_cal[i]) * t;
    return (q < 0.0f) ? 0.0f : ((q > 1.0f) ? 1.0f : q);
}

// marginal verify cost of extra row index d (0-based: d=0 is M=1 -> M=2), concave in row count.
inline float adaptive_mtp_cost_row_ms(const AdaptiveMtpConfig& cfg, int d) {
    float c = cfg.cost_row_ms;
    const float decay = (cfg.cost_row_decay < 0.0f) ? 0.0f : ((cfg.cost_row_decay > 1.0f) ? 1.0f : cfg.cost_row_decay);
    for (int i = 0; i < d && i < 16; ++i) c *= decay;
    return c;
}

inline float adaptive_mtp_cost_clamp_scale(float v) {
    return (v < 0.35f) ? 0.35f : ((v > 1.60f) ? 1.60f : v);
}

inline float adaptive_mtp_cost_pos(const AdaptiveMtpConfig& cfg, int d) {
    if (d < 0) d = 0;
    if (d > 3) d = 3;
    const float s = cfg.cost_pos[d];
    return (s < 0.0f) ? 0.0f : ((s > 1.0f) ? 1.0f : s);
}

inline AdaptiveMtpStepDecision adaptive_mtp_cost_step_decision(
    const AdaptiveMtpConfig& cfg, const AdaptiveMtpCostState& st,
    int d, int max_nd, float p_max_d, float prev_cum_prob
) {
    AdaptiveMtpStepDecision dec{};
    const float scale = adaptive_mtp_cost_clamp_scale(st.cal_scale);
    const float base_q = adaptive_mtp_cost_accept(cfg, p_max_d) * scale;
    float q = base_q * adaptive_mtp_cost_pos(cfg, d);
    q = (q < 0.0f) ? 0.0f : ((q > 1.0f) ? 1.0f : q);
    const float prev = (prev_cum_prob < 0.0f) ? 0.0f : ((prev_cum_prob > 1.0f) ? 1.0f : prev_cum_prob);
    const float cum = prev * q;
    dec.new_cum_prob = cum;
    const float token_ms = (cfg.cost_token_ms > 1e-3f) ? cfg.cost_token_ms : 1e-3f;
    const float margin = (cfg.cost_margin > 0.1f) ? cfg.cost_margin : 0.1f;
    const float keep_cost = adaptive_mtp_cost_row_ms(cfg, d) * margin;
    const bool keep = (cum * token_ms >= keep_cost);
    dec.keep_draft = keep;
    if (!keep) {
        dec.continue_next = false;
        return dec;
    }
    const float next_q = base_q * adaptive_mtp_cost_pos(cfg, d + 1);
    const float next_gain = cum * next_q * token_ms;
    const float next_cost = (cfg.cost_draft_ms + adaptive_mtp_cost_row_ms(cfg, d + 1)) * margin;
    dec.continue_next = (d + 1 < max_nd) && (next_gain >= next_cost);
    return dec;
}

inline void adaptive_mtp_cost_observe(
    AdaptiveMtpCostState& st, int drafted, int accepted_n, float pred_accepted
) {
    st.steps += 1;
    if (pred_accepted > 1e-4f) {
        float ratio = static_cast<float>(accepted_n) / pred_accepted;
        if (ratio < 0.0f) ratio = 0.0f;
        if (ratio > 2.0f) ratio = 2.0f;
        // Faster correction after a miss, quicker retry/recovery after a good step.
        const bool down = ratio < st.cal_scale || st.low_streak > 0;
        const float alpha = down ? 0.55f : 0.40f;
        st.cal_scale = adaptive_mtp_cost_clamp_scale(st.cal_scale + alpha * (ratio - st.cal_scale));
    }
    if (drafted > 0 && accepted_n == 0) st.low_streak += 1;
    else st.low_streak = 0;
}

// Opt-in per-step MTP trace (B70_MTP_TRACE=1) for offline acceptance/cost calibration.
struct MtpStepTrace {
    int   pos = 0;
    int   nd = 0;
    int   accepted = 0;
    int   verify_m = 0;
    float step_ms = 0.0f;
    float draft_ms = 0.0f;
    float verify_ms = 0.0f;
    float pmax[7] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
};

// Opt-in per-request MTP decode diagnostics (B70_MTP_STATS=1): draft-depth histogram,
// per-draft-position acceptance, and how often the adaptive depth changed between steps.
struct MtpRequestStats {
    static constexpr int kMaxDraft = 7;
    static constexpr int kProbBins = 8;
    long long steps = 0;
    long long drafted = 0;
    long long accepted = 0;
    long long depth_hist[kMaxDraft + 1]{};
    long long pos_drafted[kMaxDraft]{};
    long long pos_accepted[kMaxDraft]{};
    long long prob_drafted[kProbBins]{};
    long long prob_accepted[kProbBins]{};
    long long depth_switches = 0;
    long long tau_switches = 0;   // session-level: runtime `O mtp_tau_milli` / `O mtp_tau_cum_milli` changes
    // #164: opt-in per-step trace for offline acceptance/cost calibration (B70_MTP_TRACE=1).
    bool trace_enabled = false;
    std::vector<MtpStepTrace> trace;
    // #155: opt-in MTP prompt-lookup accounting (appended to the line only when enabled).
    bool lookup_enabled = false;
    long long lookup_steps = 0;
    long long lookup_drafted = 0;
    long long lookup_accepted = 0;
    float lookup_yield = 0.0f;
    float mtp_yield = 0.0f;
    int prev_nd = -1;

    void reset_request() {
        steps = drafted = accepted = 0;
        for (int i = 0; i <= kMaxDraft; ++i) depth_hist[i] = 0;
        for (int i = 0; i < kMaxDraft; ++i) pos_drafted[i] = pos_accepted[i] = 0;
        for (int b = 0; b < kProbBins; ++b) prob_drafted[b] = prob_accepted[b] = 0;
        depth_switches = 0;
        trace.clear();
        lookup_steps = lookup_drafted = lookup_accepted = 0;
        prev_nd = -1;
    }

    void add_step(int pos, int nd, int accepted, const float* pmax,
                  float step_ms, float draft_ms, float verify_ms) {
        if (!trace_enabled) return;
        if (nd < 0) nd = 0;
        if (nd > kMaxDraft) nd = kMaxDraft;
        if (accepted < 0) accepted = 0;
        if (accepted > nd) accepted = nd;
        MtpStepTrace t{};
        t.pos = pos;
        t.nd = nd;
        t.accepted = accepted;
        t.verify_m = nd + 1;
        t.step_ms = step_ms;
        t.draft_ms = draft_ms;
        t.verify_ms = verify_ms;
        for (int j = 0; j < kMaxDraft; ++j) {
            t.pmax[j] = (pmax && j < nd) ? pmax[j] : -1.0f;
        }
        trace.push_back(t);
    }

    std::string trace_desc() const {
        if (trace.empty()) return {};
        std::string out;
        char buf[512];
        for (const auto& t : trace) {
            const int n = std::snprintf(
                buf, sizeof(buf),
                "MTP_TRACE pos=%d nd=%d accepted=%d verify_m=%d step_ms=%.3f draft_ms=%.3f verify_ms=%.3f pmax=",
                t.pos, t.nd, t.accepted, t.verify_m,
                static_cast<double>(t.step_ms), static_cast<double>(t.draft_ms),
                static_cast<double>(t.verify_ms));
            if (n > 0) out.append(buf, static_cast<size_t>(n));
            for (int j = 0; j < t.nd; ++j) {
                if (j) out.push_back(',');
                const int m = std::snprintf(buf, sizeof(buf), "%.5f",
                                            static_cast<double>(t.pmax[j]));
                if (m > 0) out.append(buf, static_cast<size_t>(m));
            }
            out.push_back('\n');
        }
        return out;
    }

    void observe(int nd, int accepted_n, const float* pmax = nullptr, bool is_lookup = false) {
        if (nd < 0) nd = 0;
        if (nd > kMaxDraft) nd = kMaxDraft;
        if (accepted_n < 0) accepted_n = 0;
        if (accepted_n > nd) accepted_n = nd;
        if (prev_nd >= 0 && nd != prev_nd) ++depth_switches;
        prev_nd = nd;
        ++steps;
        ++depth_hist[nd];
        drafted += nd;
        accepted += accepted_n;
        if (is_lookup) {
            ++lookup_steps;
            lookup_drafted += nd;
            lookup_accepted += accepted_n;
        }
        for (int d = 0; d < nd; ++d) {
            ++pos_drafted[d];
            if (d < accepted_n) ++pos_accepted[d];
            if (pmax && pmax[d] >= 0.0f) {
                float p = pmax[d];
                if (p > 0.999999f) p = 0.999999f;
                int b = static_cast<int>(p * static_cast<float>(kProbBins));
                if (b < 0) b = 0;
                if (b >= kProbBins) b = kProbBins - 1;
                ++prob_drafted[b];
                if (d < accepted_n) ++prob_accepted[b];
            }
        }
    }

    void note_tau_change() { ++tau_switches; }

    std::string format(const AdaptiveMtpConfig& cfg, int max_nd) const {
        if (max_nd < 0) max_nd = 0;
        if (max_nd > kMaxDraft) max_nd = kMaxDraft;
        const double avg_nd = steps > 0 ? static_cast<double>(drafted) / static_cast<double>(steps) : 0.0;
        const double tok_step = steps > 0 ? static_cast<double>(steps + accepted) / static_cast<double>(steps) : 0.0;
        char buf[2048];
        int pos = std::snprintf(buf, sizeof(buf),
                                "adaptive=%d cost_policy=%d max_nd=%d steps=%lld drafted=%lld accepted=%lld "
                                "avg_nd=%.2f tok_per_step=%.2f nd_hist=",
                                cfg.enabled ? 1 : 0, cfg.cost_policy ? 1 : 0, max_nd, steps, drafted, accepted, avg_nd, tok_step);
        for (int d = 0; d <= max_nd && pos > 0 && static_cast<size_t>(pos) < sizeof(buf); ++d) {
            pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                                 "%s%d:%lld", d ? "," : "", d, depth_hist[d]);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), " pos_accept=");
        for (int d = 0; d < max_nd && pos > 0 && static_cast<size_t>(pos) < sizeof(buf); ++d) {
            pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                                 "%s%d:%lld/%lld", d ? "," : "", d, pos_accepted[d], pos_drafted[d]);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), " pmax_bins=");
        for (int b = 0; b < kProbBins && pos > 0 && static_cast<size_t>(pos) < sizeof(buf); ++b) {
            pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                                 "%s%d:%lld/%lld", b ? "," : "", b, prob_accepted[b], prob_drafted[b]);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                             " depth_switches=%lld tau=%.3f tau_cum=%.3f decay=%.3f tau_skip=%.3f "
                             "drop_tail=%d tau_switches=%lld",
                             depth_switches, static_cast<double>(cfg.tau_step), static_cast<double>(cfg.tau_cum),
                             static_cast<double>(cfg.depth_decay), static_cast<double>(cfg.tau_skip),
                             cfg.drop_tail ? 1 : 0, tau_switches);
        if (lookup_enabled && pos > 0 && static_cast<size_t>(pos) < sizeof(buf)) {
            pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                                 " lookup_steps=%lld lookup_drafted=%lld lookup_accepted=%lld "
                                 "lookup_accept=%.3f lookup_yield=%.2f mtp_yield=%.2f",
                                 lookup_steps, lookup_drafted, lookup_accepted,
                                 lookup_drafted > 0
                                     ? static_cast<double>(lookup_accepted) / static_cast<double>(lookup_drafted)
                                     : 0.0,
                                 static_cast<double>(lookup_yield), static_cast<double>(mtp_yield));
        }
        return std::string(buf);
    }
};

// -----------------------------------------------------------------------------
// Wave-8I DDTree verify plan (host + device). A DFlash-2 verify block of n <= 8 rows may be a draft TREE in DFS
// pre-order (row i = node i, row 0 = the anchor). Everything a kernel needs is packed into scalars so no kernel
// ever indexes a private array at run time (grf_size<128>, 0 B spill):
//   parent4 / depth4 / save4 / restore4 : 4 bits per row (0xF = none); anc8: 8 bits per row (ancestor mask, row
//   itself and the root included). Logical position of row r = pos0 + depth(r); its K/V, raw indexer key and tap
//   rows live at the PHYSICAL slot pos0 + r. The key at logical position t >= pos0 seen by row r is the ancestor
//   of r at depth t - pos0, i.e. physical slot pos0 + ddt_anc_at_depth(anc(r), t - pos0).
// A chain (parent(r) == r - 1 for all r) maps every logical position to itself, so the tree kernels reduce to the
// chain ones; the engine nevertheless keeps the unchanged chain path whenever a step's tree does not branch.
// -----------------------------------------------------------------------------
inline constexpr int kDdTreeRows  = 8;   // anchor + 7 drafts = one verify block
inline constexpr int kDdTreeSlots = 4;   // DC-GDN state save slots (at most 3 live in an 8-node tree)

struct DdTreePlan {
    int n = 0;                       // rows (2..8 for a branching tree)
    int final_row = -1;              // DC-GDN: row whose post-state goes to the spare slab (first leaf)
    uint32_t parent4  = 0xFFFFFFFFu;
    uint32_t depth4   = 0u;
    uint32_t save4    = 0xFFFFFFFFu;
    uint32_t restore4 = 0xFFFFFFFFu;
    uint64_t anc8     = 0u;
};

inline int ddt_nib(uint32_t v, int r) noexcept { return static_cast<int>((v >> (4 * r)) & 0xFu); }
inline int ddt_depth(const DdTreePlan& t, int r) noexcept { return ddt_nib(t.depth4, r); }
inline int ddt_parent(const DdTreePlan& t, int r) noexcept {
    const int p = ddt_nib(t.parent4, r);
    return (p == 0xF) ? -1 : p;
}
inline int ddt_save(const DdTreePlan& t, int r) noexcept {
    const int s = ddt_nib(t.save4, r);
    return (s == 0xF) ? -1 : s;
}
inline int ddt_restore(const DdTreePlan& t, int r) noexcept {
    const int s = ddt_nib(t.restore4, r);
    return (s == 0xF) ? -1 : s;
}
inline uint32_t ddt_anc(const DdTreePlan& t, int r) noexcept {
    return static_cast<uint32_t>((t.anc8 >> (8 * r)) & 0xFFu);
}
// Index of the j-th (0-based) set bit of an 8-bit ancestor mask = the ancestor at depth j (ancestors are numbered
// in depth order in a DFS pre-order tree). -1 when the mask has <= j bits.
inline int ddt_anc_at_depth(uint32_t anc, int j) noexcept {
    int seen = 0;
    for (int b = 0; b < kDdTreeRows; ++b) {
        if (((anc >> b) & 1u) != 0u) {
            if (seen == j) return b;
            ++seen;
        }
    }
    return -1;
}
// Physical cache slot of logical key position lt (< pos0: committed history; else the row's ancestor at depth lt - pos0).
inline int ddt_key_slot(const DdTreePlan& t, int r, int pos0, int lt) noexcept {
    return (lt < pos0) ? lt : (pos0 + ddt_anc_at_depth(ddt_anc(t, r), lt - pos0));
}

// Packs a validated tree meta (int8 arrays as produced by qdf2::finalize_ddtree_meta). Host only.
inline DdTreePlan ddtree_pack(const int8_t* parent, const int8_t* depth, const uint8_t* anc,
                              const int8_t* save, const int8_t* restore, int n, int final_row) {
    if (n < 1 || n > kDdTreeRows) throw std::invalid_argument("ddtree_pack: row count out of range");
    if (final_row < 0 || final_row >= n) throw std::invalid_argument("ddtree_pack: final row out of range");
    DdTreePlan t;
    t.n = n;
    t.final_row = final_row;
    t.parent4 = 0xFFFFFFFFu;
    t.depth4 = 0u;
    t.save4 = 0xFFFFFFFFu;
    t.restore4 = 0xFFFFFFFFu;
    t.anc8 = 0u;
    for (int r = 0; r < n; ++r) {
        const int p = parent[r];
        if ((r == 0) != (p < 0) || p >= r || depth[r] < 0 || depth[r] > r ||
            save[r] >= kDdTreeSlots || restore[r] >= kDdTreeSlots || (anc[r] & (1u << r)) == 0u || (anc[r] & 1u) == 0u)
            throw std::invalid_argument("ddtree_pack: invalid tree meta");
        const uint32_t sh = 4u * static_cast<uint32_t>(r);
        t.parent4 = (t.parent4 & ~(0xFu << sh)) | (static_cast<uint32_t>(p < 0 ? 0xF : p) << sh);
        t.depth4 |= static_cast<uint32_t>(depth[r]) << sh;
        t.save4 = (t.save4 & ~(0xFu << sh)) | (static_cast<uint32_t>(save[r] < 0 ? 0xF : save[r]) << sh);
        t.restore4 = (t.restore4 & ~(0xFu << sh)) | (static_cast<uint32_t>(restore[r] < 0 ? 0xF : restore[r]) << sh);
        t.anc8 |= static_cast<uint64_t>(anc[r]) << (8u * static_cast<uint32_t>(r));
    }
    return t;
}

// Accepted path (path[0] = 0, strictly increasing node indices) packed 4 bits per entry; k = 1..8.
inline uint32_t ddtree_pack_path(const int32_t* path, int k) {
    if (k < 1 || k > kDdTreeRows || path[0] != 0) throw std::invalid_argument("ddtree_pack_path: invalid path");
    uint32_t v = 0u;
    for (int j = 0; j < k; ++j) {
        if (path[j] < j || path[j] >= kDdTreeRows || (j > 0 && path[j] <= path[j - 1]))
            throw std::invalid_argument("ddtree_pack_path: path must be increasing node indices");
        v |= static_cast<uint32_t>(path[j]) << (4 * j);
    }
    return v;
}
inline bool ddtree_path_identity(uint32_t path4, int k) noexcept {
    for (int j = 0; j < k; ++j)
        if (ddt_nib(path4, j) != j) return false;
    return true;
}

// Host reference of the in-place row compaction the commit runs on device (launch_ddtree_compact_rows):
// for j = 0 .. k - 1 ascending, slot(j) <- slot(path[j]). Safe in place because path[j] >= j and the path is
// strictly increasing, so a source slot is never overwritten before it is read.
template <class T>
inline void ddtree_compact_rows_ref(T* base, size_t row_elems, size_t slot0, int ring, uint32_t path4, int k) {
    for (size_t e = 0; e < row_elems; ++e) {
        for (int j = 0; j < k; ++j) {
            const int src = ddt_nib(path4, j);
            if (src == j) continue;
            const size_t ds = ring > 0 ? (slot0 + static_cast<size_t>(j)) % static_cast<size_t>(ring) : slot0 + static_cast<size_t>(j);
            const size_t ss = ring > 0 ? (slot0 + static_cast<size_t>(src)) % static_cast<size_t>(ring) : slot0 + static_cast<size_t>(src);
            base[ds * row_elems + e] = base[ss * row_elems + e];
        }
    }
}

// PLE n-gram rows of a DDTree verify block: row r's window is its own ancestor path (tokens of parent, grandparent,
// ...) continued by the committed history hist[0 .. pos0) once the walk leaves the root. Each row is hashed by
// ple_compute_ngram_rows over exactly the tokens a serial decode at logical position pos0 + depth[r] sees, so a chain
// gives the rows of the windowed chain computation bit for bit.
inline void ple_compute_ngram_rows_tree(
    const int32_t* hist, int pos0, const int32_t* toks, const int8_t* parent, const int8_t* depth, int M,
    int ngram_size, int heads_per_ngram, int eos_token_id,
    const uint64_t* layer_multipliers, const uint32_t* head_offsets, const uint32_t* head_vocab_sizes,
    int32_t* out_rows
) {
    constexpr int kMaxNgram = 16;
    if (ngram_size < 2 || ngram_size > kMaxNgram) throw std::invalid_argument("ple_compute_ngram_rows_tree: ngram size");
    if (M < 1 || M > kDdTreeRows || pos0 < 0) throw std::invalid_argument("ple_compute_ngram_rows_tree: rows");
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    int32_t win[kMaxNgram];
    for (int r = 0; r < M; ++r) {
        const int p = pos0 + depth[r];
        const int pre = (p < ngram_size - 1) ? p : (ngram_size - 1);
        int node = r;
        for (int j = 1; j <= pre; ++j) {
            node = (node >= 0) ? parent[node] : -1;
            win[pre - j] = (node >= 0) ? toks[node] : hist[p - j];
        }
        win[pre] = toks[r];
        ple_compute_ngram_rows(win, pre, 1, ngram_size, heads_per_ngram, eos_token_id,
                               layer_multipliers, head_offsets, head_vocab_sizes,
                               out_rows + static_cast<size_t>(r) * n_heads);
    }
}

// -----------------------------------------------------------------------------
// Qwen4 GDN WY (chunked DeltaNet) host reference — mirrors the B70_GDN_WY_XMX device
// prep/recurrence path (BF16 operands, exact FP32 inversion, FP32 accumulation/state).
// Layouts:
//   Q, K: [M, H_k, 128] FP32; V: [M, H_v, 128] FP32; g, beta: [M, H_v] FP32
//   wy_w, wy_u, wy_qd: [H_v, n_chunks, 64, 128] BF16; wy_kd: [H_v, n_chunks, 128, 64] BF16;
//   wy_qk: [H_v, n_chunks, 64, 64] BF16; chunk_g_end: [H_v, n_chunks] FP32;
//   ssm_state: [H_v, 128, 128] FP32 (row v, col k); out: [M, H_v, 128] FP32.
// -----------------------------------------------------------------------------
inline constexpr int gdn_wy_chunk = 64;
inline constexpr float gdn_wy_q_scale = 0.08838834764831845f;  // 1/sqrt(128)

inline uint16_t gdn_wy_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}
inline float gdn_wy_bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline float gdn_wy_bf16_round_f32(float x) {
    return gdn_wy_bf16_bits_to_f32(gdn_wy_f32_to_bf16_rne(x));
}

inline void gdn_wy_prep_cpu_ref(
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k,
    uint16_t* wy_w, uint16_t* wy_u, uint16_t* wy_kd, uint16_t* wy_qd, uint16_t* wy_qk,
    float* chunk_g_end
) {
    const int n_chunks = (M + 63) / 64;
    const size_t mat_elems = static_cast<size_t>(64) * 128;
    const size_t kd_elems = static_cast<size_t>(128) * 64;
    const size_t qk_elems = static_cast<size_t>(64) * 64;
    std::vector<float> kf(mat_elems), qf(mat_elems), vf(mat_elems);
    std::vector<float> Lstrict(qk_elems), Tinv(qk_elems);
    std::vector<uint16_t> Tw_bf(qk_elems), Tu_bf(qk_elems);
    std::vector<float> G(64), B(64);

    for (int hv = 0; hv < H_v; ++hv) {
        const int hk = (hf_v_per_k > 0) ? (((hv_offset + hv) / hf_v_per_k) % H_k)
                                        : ((hv_offset + hv) % H_k);
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L = (t0 + 64 <= M) ? 64 : (M - t0);
            const size_t off128 = (static_cast<size_t>(hv) * n_chunks + c) * mat_elems;
            const size_t offkd  = (static_cast<size_t>(hv) * n_chunks + c) * kd_elems;
            const size_t off64  = (static_cast<size_t>(hv) * n_chunks + c) * qk_elems;
            uint16_t* w_out   = wy_w + off128;
            uint16_t* u_out   = wy_u + off128;
            uint16_t* qd_out  = wy_qd + off128;
            uint16_t* kd_out  = wy_kd + offkd;
            uint16_t* qk_out  = wy_qk + off64;

            float gacc = 0.0f;
            for (int t = 0; t < 64; ++t) {
                if (t < L) {
                    gacc += g[static_cast<size_t>(t0 + t) * H_v + hv];
                    B[t] = beta[static_cast<size_t>(t0 + t) * H_v + hv];
                } else {
                    B[t] = 0.0f;
                }
                G[t] = gacc;
            }
            const float G_end = G[L - 1];
            chunk_g_end[static_cast<size_t>(hv) * n_chunks + c] = std::exp(G_end);

            for (size_t i = 0; i < mat_elems; ++i) {
                qf[i] = 0.0f; kf[i] = 0.0f; vf[i] = 0.0f; qd_out[i] = 0;
            }
            for (int t = 0; t < L; ++t) {
                const size_t qk_row = (static_cast<size_t>(t0 + t) * H_k + hk) * 128;
                const size_t v_row  = (static_cast<size_t>(t0 + t) * H_v + hv) * 128;
                const float eg = std::exp(G[t]);
                for (int d = 0; d < 128; ++d) {
                    const float qs = Q[qk_row + d] * gdn_wy_q_scale;
                    const float ks = K[qk_row + d];
                    const size_t idx = static_cast<size_t>(t) * 128 + d;
                    qf[idx] = gdn_wy_bf16_round_f32(qs);
                    kf[idx] = gdn_wy_bf16_round_f32(ks);
                    vf[idx] = gdn_wy_bf16_round_f32(V[v_row + d]);
                    qd_out[idx] = gdn_wy_f32_to_bf16_rne(qs * eg);
                }
            }
            for (size_t i = 0; i < kd_elems; ++i) kd_out[i] = 0;
            for (int t = 0; t < L; ++t) {
                const float sc = std::exp(G_end - G[t]);
                for (int k = 0; k < 128; ++k) {
                    const float v = kf[static_cast<size_t>(t) * 128 + k] * sc;
                    kd_out[static_cast<size_t>(t) * 128 + k] = gdn_wy_f32_to_bf16_rne(v);
                }
            }

            std::fill(Lstrict.begin(), Lstrict.end(), 0.0f);
            std::fill(qk_out, qk_out + qk_elems, static_cast<uint16_t>(0));
            for (int i = 0; i < L; ++i) {
                const size_t ki = static_cast<size_t>(i) * 128;
                for (int j = 0; j <= i; ++j) {
                    const size_t kj = static_cast<size_t>(j) * 128;
                    float dot_kk = 0.0f, dot_qk = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dot_kk += kf[ki + d] * kf[kj + d];
                        dot_qk += qf[ki + d] * kf[kj + d];
                    }
                    const float e = std::exp(G[i] - G[j]);
                    if (j < i) Lstrict[static_cast<size_t>(i) * 64 + j] = B[i] * e * dot_kk;
                    qk_out[static_cast<size_t>(i) * 64 + j] =
                        gdn_wy_f32_to_bf16_rne(e * dot_qk);
                }
            }

            // T = (I + A_lower)^-1, exact FP32 forward substitution.
            std::fill(Tinv.begin(), Tinv.end(), 0.0f);
            for (int i = 0; i < 64; ++i) Tinv[static_cast<size_t>(i) * 64 + i] = 1.0f;
            for (int i = 1; i < 64; ++i) {
                for (int j = 0; j < i; ++j) {
                    float s = 0.0f;
                    for (int k = j; k < i; ++k) {
                        s += Lstrict[static_cast<size_t>(i) * 64 + k] *
                             Tinv[static_cast<size_t>(k) * 64 + j];
                    }
                    Tinv[static_cast<size_t>(i) * 64 + j] = -s;
                }
            }
            for (int i = 0; i < 64; ++i) {
                for (int j = 0; j < 64; ++j) {
                    const size_t ij = static_cast<size_t>(i) * 64 + j;
                    const bool live = (i < L) && (j < L) && (j <= i);
                    const float tv = live ? Tinv[ij] : 0.0f;
                    const float bj = (j < L) ? B[j] : 0.0f;
                    Tw_bf[ij] = gdn_wy_f32_to_bf16_rne(tv * bj * std::exp(G[j]));
                    Tu_bf[ij] = gdn_wy_f32_to_bf16_rne(tv * bj);
                }
            }
            std::fill(w_out, w_out + mat_elems, static_cast<uint16_t>(0));
            std::fill(u_out, u_out + mat_elems, static_cast<uint16_t>(0));
            for (int i = 0; i < L; ++i) {
                for (int d = 0; d < 128; ++d) {
                    float aw = 0.0f, au = 0.0f;
                    for (int j = 0; j <= i; ++j) {
                        const size_t tj = static_cast<size_t>(j) * 128 + d;
                        aw += gdn_wy_bf16_bits_to_f32(Tw_bf[static_cast<size_t>(i) * 64 + j]) * kf[tj];
                        au += gdn_wy_bf16_bits_to_f32(Tu_bf[static_cast<size_t>(i) * 64 + j]) * vf[tj];
                    }
                    w_out[static_cast<size_t>(i) * 128 + d] = gdn_wy_f32_to_bf16_rne(aw);
                    u_out[static_cast<size_t>(i) * 128 + d] = gdn_wy_f32_to_bf16_rne(au);
                }
            }
        }
    }
}

inline void gdn_wy_recur_cpu_ref(
    const uint16_t* wy_w, const uint16_t* wy_u, const uint16_t* wy_kd,
    const uint16_t* wy_qd, const uint16_t* wy_qk, const float* chunk_g_end,
    float* ssm_state, float* out, int M, int H_v
) {
    const int n_chunks = (M + 63) / 64;
    const size_t mat_elems = static_cast<size_t>(64) * 128;
    const size_t kd_elems = static_cast<size_t>(128) * 64;
    const size_t qk_elems = static_cast<size_t>(64) * 64;
    std::vector<float> Sbf(128 * 128), Ubf(64 * 128), ws(64 * 128);
    for (int hv = 0; hv < H_v; ++hv) {
        float* S = ssm_state + static_cast<size_t>(hv) * 128 * 128;
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L = (t0 + 64 <= M) ? 64 : (M - t0);
            const size_t off128 = (static_cast<size_t>(hv) * n_chunks + c) * mat_elems;
            const size_t offkd  = (static_cast<size_t>(hv) * n_chunks + c) * kd_elems;
            const size_t off64  = (static_cast<size_t>(hv) * n_chunks + c) * qk_elems;
            const uint16_t* w_p  = wy_w + off128;
            const uint16_t* u_p  = wy_u + off128;
            const uint16_t* qd_p = wy_qd + off128;
            const uint16_t* kd_p = wy_kd + offkd;
            const uint16_t* qk_p = wy_qk + off64;
            const float g_end = chunk_g_end[static_cast<size_t>(hv) * n_chunks + c];

            for (int v = 0; v < 128; ++v) {
                for (int k = 0; k < 128; ++k) {
                    Sbf[static_cast<size_t>(v) * 128 + k] =
                        gdn_wy_bf16_round_f32(S[static_cast<size_t>(v) * 128 + k]);
                }
            }
            for (int i = 0; i < L; ++i) {
                for (int v = 0; v < 128; ++v) {
                    float dot = 0.0f;
                    for (int k = 0; k < 128; ++k) {
                        dot += gdn_wy_bf16_bits_to_f32(w_p[static_cast<size_t>(i) * 128 + k]) *
                               Sbf[static_cast<size_t>(v) * 128 + k];
                    }
                    ws[static_cast<size_t>(i) * 128 + v] = dot;
                    const float ub = gdn_wy_bf16_bits_to_f32(u_p[static_cast<size_t>(i) * 128 + v]);
                    Ubf[static_cast<size_t>(i) * 128 + v] =
                        gdn_wy_bf16_round_f32(ub - dot);
                }
            }
            for (int i = 0; i < L; ++i) {
                for (int v = 0; v < 128; ++v) {
                    float dot = 0.0f;
                    for (int k = 0; k < 128; ++k) {
                        dot += gdn_wy_bf16_bits_to_f32(qd_p[static_cast<size_t>(i) * 128 + k]) *
                               Sbf[static_cast<size_t>(v) * 128 + k];
                    }
                    for (int j = 0; j <= i; ++j) {
                        dot += gdn_wy_bf16_bits_to_f32(qk_p[static_cast<size_t>(i) * 64 + j]) *
                               Ubf[static_cast<size_t>(j) * 128 + v];
                    }
                    out[(static_cast<size_t>(t0 + i) * H_v + hv) * 128 + v] = dot;
                }
            }
            for (int v = 0; v < 128; ++v) {
                for (int k = 0; k < 128; ++k) {
                    float val = g_end * S[static_cast<size_t>(v) * 128 + k];
                    for (int t = 0; t < L; ++t) {
                        val += gdn_wy_bf16_bits_to_f32(kd_p[static_cast<size_t>(t) * 128 + k]) *
                               Ubf[static_cast<size_t>(t) * 128 + v];
                    }
                    S[static_cast<size_t>(v) * 128 + k] = val;
                }
            }
        }
    }
}

// Sequential per-token FP32 recurrence reference (old B70 GDN chunk path arithmetic: Q is
// scaled by 1/sqrt(128) here so outputs match the WY path, which folds q_scale into Q).
inline void gdn_wy_seq_step_cpu_ref(
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k
) {
    for (int hv = 0; hv < H_v; ++hv) {
        const int hk = (hf_v_per_k > 0) ? (((hv_offset + hv) / hf_v_per_k) % H_k)
                                        : ((hv_offset + hv) % H_k);
        float* S = ssm_state + static_cast<size_t>(hv) * 128 * 128;
        for (int m = 0; m < M; ++m) {
            const float decay = std::exp(g[static_cast<size_t>(m) * H_v + hv]);
            const float bv = beta[static_cast<size_t>(m) * H_v + hv];
            const float* kp = K + (static_cast<size_t>(m) * H_k + hk) * 128;
            const float* qp = Q + (static_cast<size_t>(m) * H_k + hk) * 128;
            const float* vp = V + (static_cast<size_t>(m) * H_v + hv) * 128;
            for (int v = 0; v < 128; ++v) {
                float* row = S + static_cast<size_t>(v) * 128;
                float pred = 0.0f;
                for (int k = 0; k < 128; ++k) pred += row[k] * kp[k];
                const float delta = (vp[v] - pred) * bv;
                float o = 0.0f;
                for (int k = 0; k < 128; ++k) {
                    row[k] = decay * row[k] + delta * kp[k];
                    o += row[k] * qp[k];
                }
                out[(static_cast<size_t>(m) * H_v + hv) * 128 + v] = o * gdn_wy_q_scale;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// KV cache codecs (block-32): F16, Q8_0 (int8 + FP16 scale) and Q4 (nibbles + FP16 scale).
// The 4-bit block reuses the q4_0 packing of the weight kernels: 32 values in 16 bytes, byte j holds
// value j in its low nibble and value j + 16 in its high nibble, value = (nibble - 8) * scale. Its
// per-32 scale lands in the same k_sc/v_sc array the Q8_0 cache uses, so a 4-bit row keeps the q8
// scale layout and halves only the value bytes (K q8_0 + V q4 = 832 B/token/layer instead of 1088).
// Host-safe: the CPU reference test in test_shared_cpu.cpp uses exactly these functions.
// (Codec ids B70_KV_F16/Q8/Q4 are defined near the top before the QSA V2 include.)
// -----------------------------------------------------------------------------

// Engine-level KV mode (the --kv flag): 0 = f16, 1 = q8_0 (both int8), 2 = q4v (K q8_0 + V 4-bit).
// Kernels take the per-cache codec pair <KVK, KVV>; this maps the mode onto it.
template <int KVMODE>
struct b70_kv_mode {
    static_assert(KVMODE >= 0 && KVMODE <= 2, "b70_kv_mode: expected 0..2");
    static constexpr int k = (KVMODE == 0) ? B70_KV_F16 : B70_KV_Q8;
    static constexpr int v = (KVMODE == 0) ? B70_KV_F16 : (KVMODE == 2) ? B70_KV_Q4 : B70_KV_Q8;
};

// Run fn(std::integral_constant<int, KVMODE>{}) for the runtime KV mode so callers dispatch once.
template <class Fn>
inline void b70_kv_dispatch(int mode, Fn&& fn) {
    switch (mode) {
        case 0: fn(std::integral_constant<int, 0>{}); break;
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        default: throw std::invalid_argument("KV mode must be 0 (f16), 1 (q8_0) or 2 (q4v)");
    }
}

inline const char* b70_kv_mode_name(int mode) {
    switch (mode) {
        case 0: return "f16";
        case 1: return "q8_0";
        case 2: return "q4v";
        default: return "?";
    }
}

// Same as b70_kv_dispatch for the quantised modes only, for call sites whose f16 path is separate.
template <class Fn>
inline void b70_kv_dispatch_q(int mode, Fn&& fn) {
    switch (mode) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        default: throw std::invalid_argument("quantised KV mode must be 1 (q8_0) or 2 (q4v)");
    }
}

// Round half away from zero: identical on host and device, no libm dependency.
inline int b70_kv_round(float x) {
    return static_cast<int>((x >= 0.0f) ? (x + 0.5f) : (x - 0.5f));
}

// One 32-value block -> 16 nibble bytes. Returns the block scale d = amax / 7 (0 for an all-zero block).
inline float b70_kv_q4_quant32(const float* src, uint8_t* dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = (src[i] < 0.0f) ? -src[i] : src[i];
        if (a > amax) amax = a;
    }
    const float d = amax / 7.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    for (int i = 0; i < 16; ++i) dst[i] = 0;
    for (int i = 0; i < 32; ++i) {
        // |src| <= amax => |src * inv| <= 7, so the round needs no clamp. That is deliberate: clamping
        // the rounded int into the 4-bit range makes the compiler emit a saturating float -> i4
        // conversion (llvm.fptosi.sat.i4), which drags SPV_INTEL_int4 into the module that the
        // vendored ocloc and the JIT runtime both reject. The CPU reference test proves the range on
        // random and extreme blocks.
        const int q = b70_kv_round(src[i] * inv);
        const uint8_t n = static_cast<uint8_t>(q + 8);
        dst[i & 15] = static_cast<uint8_t>(dst[i & 15] | ((i < 16) ? n : static_cast<uint8_t>(n << 4)));
    }
    return d;
}

// Inverse of b70_kv_q4_quant32 (device read staging + CPU reference).
inline void b70_kv_q4_dequant32(const uint8_t* src, float d, float* out) {
    for (int i = 0; i < 32; ++i) {
        const uint8_t b = src[i & 15];
        out[i] = d * static_cast<float>(static_cast<int>((i < 16) ? (b & 0x0F) : (b >> 4)) - 8);
    }
}

// One element of a 4-bit block: `blk` points at the 32-value block base (16 packed bytes), d is the
// element index whose low 5 bits select the byte (d & 15) and the nibble (d & 16).
inline float b70_kv_q4_get(const uint8_t* blk, int d, float sc) {
    const uint8_t b = blk[d & 15];
    return sc * static_cast<float>(static_cast<int>((d & 16) ? (b >> 4) : (b & 0x0F)) - 8);
}

// 8 consecutive values starting at an 8-aligned d (the decode lane layout d0 = lane*8, d1 = 128 + lane*8):
// elements m..m+7 are the same nibble of bytes m..m+7, i.e. two aligned words (sh selects low or high).
inline void b70_kv_q4_get8(const uint8_t* blk, int d, float sc, float* out) {
    const int sh = (d & 16) ? 4 : 0;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk + (d & 15));
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk + (d & 15) + 4);
    out[0] = sc * static_cast<float>(static_cast<int>((w0 >> (sh + 0)) & 0x0Fu) - 8);
    out[1] = sc * static_cast<float>(static_cast<int>((w0 >> (sh + 8)) & 0x0Fu) - 8);
    out[2] = sc * static_cast<float>(static_cast<int>((w0 >> (sh + 16)) & 0x0Fu) - 8);
    out[3] = sc * static_cast<float>(static_cast<int>((w0 >> (sh + 24)) & 0x0Fu) - 8);
    out[4] = sc * static_cast<float>(static_cast<int>((w1 >> (sh + 0)) & 0x0Fu) - 8);
    out[5] = sc * static_cast<float>(static_cast<int>((w1 >> (sh + 8)) & 0x0Fu) - 8);
    out[6] = sc * static_cast<float>(static_cast<int>((w1 >> (sh + 16)) & 0x0Fu) - 8);
    out[7] = sc * static_cast<float>(static_cast<int>((w1 >> (sh + 24)) & 0x0Fu) - 8);
}

#ifndef B70_SHARED_HOST_ONLY

// -----------------------------------------------------------------------------
// KV cache readers shared by every attention kernel: 8 consecutive values (8-aligned d) of one cache
// row as two float4s, and one whole 32-value block as 32 floats (SLM / fp32 staging). KVMODE is the
// per-cache codec; the element offset is the q8_0 index math, halved into the nibble buffer for Q4.
// See b70_kv_q4_get8 / b70_kv_q4_dequant32 for the packing.
// -----------------------------------------------------------------------------
template <int KVMODE>
inline void b70_kv_row8(const int8_t* base, size_t elem_off, const sycl::half* sc_row, int sc_blk, int d,
                        sycl::vec<float, 4>& lo, sycl::vec<float, 4>& hi) {
    using f4 = sycl::vec<float, 4>;
    const float sc = static_cast<float>(sc_row[sc_blk]);
    if constexpr (KVMODE == B70_KV_Q8) {
        const auto q = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(base + elem_off + d);
        lo = f4(sc * static_cast<float>(q.s0()), sc * static_cast<float>(q.s1()),
                sc * static_cast<float>(q.s2()), sc * static_cast<float>(q.s3()));
        hi = f4(sc * static_cast<float>(q.s4()), sc * static_cast<float>(q.s5()),
                sc * static_cast<float>(q.s6()), sc * static_cast<float>(q.s7()));
    } else {
        static_assert(KVMODE == B70_KV_Q4, "b70_kv_row8: codec must be B70_KV_Q8 or B70_KV_Q4");
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(base) +
                             (((elem_off + static_cast<size_t>(d)) >> 5) * 16u);
        const int off = d & 15;
        const int sh = (d & 16) ? 4 : 0;
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk + off);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk + off + 4);
        lo = f4(sc * static_cast<float>(static_cast<int>((w0 >> (sh + 0)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w0 >> (sh + 8)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w0 >> (sh + 16)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w0 >> (sh + 24)) & 0x0Fu) - 8));
        hi = f4(sc * static_cast<float>(static_cast<int>((w1 >> (sh + 0)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w1 >> (sh + 8)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w1 >> (sh + 16)) & 0x0Fu) - 8),
                sc * static_cast<float>(static_cast<int>((w1 >> (sh + 24)) & 0x0Fu) - 8));
    }
}

// One element of a cache row (Q8: int8 * scale, Q4: nibble * scale). Strided d (d = lane + j * SG).
template <int KVMODE>
inline float b70_kv_get(const int8_t* base, size_t elem_off, const sycl::half* sc_row, int sc_blk, int d) {
    if constexpr (KVMODE == B70_KV_Q8) {
        return static_cast<float>(sc_row[sc_blk]) * static_cast<float>(base[elem_off + d]);
    } else {
        static_assert(KVMODE == B70_KV_Q4, "b70_kv_get: codec must be B70_KV_Q8 or B70_KV_Q4");
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(base) +
                             (((elem_off + static_cast<size_t>(d)) >> 5) * 16u);
        return b70_kv_q4_get(blk, d, static_cast<float>(sc_row[sc_blk]));
    }
}

// 32-value cache block -> 32 consecutive floats (scalar scale already folded in).
template <int KVMODE>
inline void b70_kv_block32(const int8_t* base, size_t elem_off, float sc, float* out) {
    using f4 = sycl::vec<float, 4>;
    if constexpr (KVMODE == B70_KV_Q8) {
        const int8_t* kb = base + elem_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto q = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(kb + i * 4);
            *reinterpret_cast<f4*>(out + i * 4) =
                f4(sc * static_cast<float>(q[0]), sc * static_cast<float>(q[1]),
                   sc * static_cast<float>(q[2]), sc * static_cast<float>(q[3]));
        }
    } else {
        static_assert(KVMODE == B70_KV_Q4, "b70_kv_block32: codec must be B70_KV_Q8 or B70_KV_Q4");
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(base) + (elem_off >> 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(kb + i * 4);
            *reinterpret_cast<f4*>(out + i * 4) =
                f4(sc * static_cast<float>(static_cast<int>((w >> 0) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 8) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 16) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 24) & 0x0Fu) - 8));
            *reinterpret_cast<f4*>(out + 16 + i * 4) =
                f4(sc * static_cast<float>(static_cast<int>((w >> 4) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 12) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 20) & 0x0Fu) - 8),
                   sc * static_cast<float>(static_cast<int>((w >> 28) & 0x0Fu) - 8));
        }
    }
}

// -----------------------------------------------------------------------------
// RMSNorm: out[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * (weight ? weight[i] : 1) * post_scale
// -----------------------------------------------------------------------------
inline void launch_rmsnorm(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    int M, int D, float eps,
    float post_scale = 1.0f
) {
    constexpr int WG = 256;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(WG, h);
        h.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
            int m = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* xm = x + static_cast<size_t>(m) * D;
            float* om = out + static_cast<size_t>(m) * D;
            float s = 0.0f;
            for (int i = tid; i < D; i += WG) {
                float v = xm[i];
                s += v * v;
            }
            ssum[tid] = s;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) ssum[tid] += ssum[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv = sycl::rsqrt(ssum[0] / static_cast<float>(D) + eps) * post_scale;
            for (int i = tid; i < D; i += WG) {
                float w = weight ? weight[i] : 1.0f;
                om[i] = xm[i] * inv * w;
            }
        });
    }));
}

// -----------------------------------------------------------------------------
// Per-head RMSNorm in-place (supports weight == nullptr for Gemma 4 unit V-norm!)
// -----------------------------------------------------------------------------
inline void launch_head_rmsnorm(
    sycl::queue& q,
    float* buf,
    const float* weight,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) {
                float v = hptr[i];
                s += v * v;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float w = weight ? weight[i] : 1.0f;
                hptr[i] = hptr[i] * inv * w;
            }
        }
    ));
}

// -----------------------------------------------------------------------------
// RoPE in-place (Single Sequence contiguous positions pos0..pos0+M-1)
// -----------------------------------------------------------------------------
inline void launch_rope(
    sycl::queue& q,
    float* buf,
    int M, int n_heads, int head_dim, int rope_dim,
    int pos0, float theta, bool neox,
    const float* rope_factors = nullptr,
    uint32_t pos_map4 = 0u   // Wave-8I: != 0 => row m rotates at pos0 + nibble m (DDTree depth map, M <= 8)
) {
    if (pos_map4 != 0u && M > 8) throw std::invalid_argument("launch_rope: position map needs M <= 8");
    const int half = rope_dim / 2;
    const int total = M * n_heads * half;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) {
            int g = static_cast<int>(it.get_global_id(0));
            if (g >= total) return;
            int i = g % half;
            int tmp = g / half;
            int h = tmp % n_heads;
            int m = tmp / n_heads;
            int pos = pos0 + ((pos_map4 != 0u) ? ddt_nib(pos_map4, m) : m);

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle);
            float s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    ));
}

// -----------------------------------------------------------------------------
// Wide-Batch RoPE in-place (B concurrent sequences with independent d_pos[B])
// -----------------------------------------------------------------------------
inline void launch_rope_wide(
    sycl::queue& q,
    float* buf,
    int B, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_pos, float theta, bool neox,
    const float* rope_factors = nullptr
) {
    const int half = rope_dim / 2;
    const int total = B * n_heads * half;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) {
            int g = static_cast<int>(it.get_global_id(0));
            if (g >= total) return;
            int i = g % half;
            int tmp = g / half;
            int h = tmp % n_heads;
            int b = tmp / n_heads;
            int pos = d_pos[b];

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle), s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(b) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    ));
}

// -----------------------------------------------------------------------------
// Unpack fused QKV [M, q_dim + 2*kv_dim] -> separate Q, K, V (Phi-3 / Phi-4)
// -----------------------------------------------------------------------------
inline void launch_split_qkv(
    sycl::queue& q,
    const float* qkv, float* Q, float* K, float* V,
    int M, int q_dim, int kv_dim
) {
    const int total_dim = q_dim + 2 * kv_dim;
    const int total = M * total_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / total_dim, c = g % total_dim;
        float v = qkv[g];
        if (c < q_dim)               Q[static_cast<size_t>(m) * q_dim  + c] = v;
        else if (c < q_dim + kv_dim) K[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = v;
        else                         V[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = v;
    }));
}

// -----------------------------------------------------------------------------
// KV Cache Write: Single Sequence (FP16 / Q8_0) & Wide Batch (B <= 32 slots)
// -----------------------------------------------------------------------------
inline void launch_kv_write_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = M * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / kv_dim, c = g % kv_dim;
        size_t dst = static_cast<size_t>(pos0 + m) * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }));
}

// One 32-value KV block -> the K/V cache in codec KVK/KVV (B70_KV_Q8 or B70_KV_Q4; F16 has its own
// kernels). The int8_t* cache pointers carry the nibble buffer for B70_KV_Q4 (half the bytes of int8).
template <int KVMODE>
inline void kv_quant_store32(const float* src, int8_t* dst, sycl::half* sc_out) {
    if constexpr (KVMODE == B70_KV_Q4) {
        *sc_out = static_cast<sycl::half>(b70_kv_q4_quant32(src, reinterpret_cast<uint8_t*>(dst)));
    } else {
        static_assert(KVMODE == B70_KV_Q8, "kv_quant_store32: codec must be B70_KV_Q8 or B70_KV_Q4");
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        *sc_out = static_cast<sycl::half>(d);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int qv = static_cast<int>(sycl::round(src[i] * inv));
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            dst[i] = static_cast<int8_t>(qv);
        }
    }
}

// Byte (element) offset of element `elem` of a cache row: Q8 stores one byte per element, Q4 packs two.
inline size_t kv_elem_off(int kvmode, size_t elem) {
    return (kvmode == B70_KV_Q4) ? (elem >> 1) : elem;
}

template <int KVK, int KVV>
inline void launch_kv_write_qx(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = M * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int m = gb / n_blks, b = gb % n_blks;
        size_t src0 = static_cast<size_t>(m) * kv_dim + b * 32;
        size_t dst0 = static_cast<size_t>(pos0 + m) * kv_dim + b * 32;
        size_t sc_i = static_cast<size_t>(pos0 + m) * n_blks + b;

        kv_quant_store32<KVK>(K + src0, k_q8 + kv_elem_off(KVK, dst0), k_sc + sc_i);
        kv_quant_store32<KVV>(V + src0, v_q8 + kv_elem_off(KVV, dst0), v_sc + sc_i);
    }));
}

inline void launch_kv_write_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    launch_kv_write_qx<B70_KV_Q8, B70_KV_Q8>(q, K, V, k_q8, k_sc, v_q8, v_sc, M, pos0, n_kv_heads, head_dim);
}

// K q8_0 + V 4-bit (q4v).
inline void launch_kv_write_q4v(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q4, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    launch_kv_write_qx<B70_KV_Q8, B70_KV_Q4>(q, K, V, k_q8, k_sc, v_q4, v_sc, M, pos0, n_kv_heads, head_dim);
}

// Wide-batch KV write: slot s = d_slot[b] writes to (s * slot_ctx + d_pos[b]) * kv_dim
inline void launch_kv_write_wide_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = B * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int b = g / kv_dim, c = g % kv_dim;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst = pos_global * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }));
}

template <int KVK, int KVV>
inline void launch_kv_write_wide_qx(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = B * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int b = gb / n_blks, blk = gb % n_blks;
        size_t src0 = static_cast<size_t>(b) * kv_dim + blk * 32;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst0 = pos_global * kv_dim + blk * 32;
        size_t sc_i = pos_global * n_blks + blk;

        kv_quant_store32<KVK>(K + src0, k_q8 + kv_elem_off(KVK, dst0), k_sc + sc_i);
        kv_quant_store32<KVV>(V + src0, v_q8 + kv_elem_off(KVV, dst0), v_sc + sc_i);
    }));
}

inline void launch_kv_write_wide_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    launch_kv_write_wide_qx<B70_KV_Q8, B70_KV_Q8>(q, K, V, k_q8, k_sc, v_q8, v_sc,
                                                  B, d_slot, d_pos, slot_ctx, n_kv_heads, head_dim);
}

// -----------------------------------------------------------------------------
// q4v revision-1 rotation/sinks and output unrotation kernels.
// The subgroup layout is dim = lane + p * 16 (16 lanes x 16 values = 256 dims): the p bits are
// the upper 4 FWHT stages (in-lane), the lane bits are the lower 4 stages (select_from_group).
// -----------------------------------------------------------------------------
inline void b70_kv_fwht256_sg(const sycl::sub_group& sg, int lane, float x[16]) {
    #pragma unroll
    for (int pb = 0; pb < 4; ++pb) {
        const int step = 1 << pb;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            if ((p & step) == 0) {
                const float a = x[p];
                const float b = x[p | step];
                x[p] = a + b;
                x[p | step] = a - b;
            }
        }
    }
    #pragma unroll
    for (int lb = 0; lb < 4; ++lb) {
        const int stride = 1 << lb;
        const bool hi = (lane & stride) != 0;
        const uint32_t partner = static_cast<uint32_t>(lane ^ stride);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const float other = sycl::select_from_group(sg, x[p], partner);
            x[p] = hi ? (other - x[p]) : (x[p] + other);
        }
    }
    #pragma unroll
    for (int p = 0; p < 16; ++p) x[p] *= 0.0625f;
}

// In-place V FWHT-256 rotation and exact BF16 sink capture for positions 0..3 (K exact unrotated,
// V exact rotated). K must already be normed+RoPE'd and V unrotated; used for non-fused and wide
// KV write paths (the fused QSA prep kernel does the same rotation internally).
struct KvQ4RotateSinkKernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    const float* K;
    float* V;
    uint16_t* k_sink;
    uint16_t* v_sink;
    int M, pos0, n_kv_heads;
    const int32_t* d_slot;
    const int32_t* d_pos;   // null for the single-sequence path
    int sink_slots;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= M * n_kv_heads) return;
        const int m   = idx / n_kv_heads;
        const int kvh = idx % n_kv_heads;
        const int slot = d_pos ? d_slot[m] : 0;
        const int pos  = d_pos ? d_pos[m] : (pos0 + m);
        const size_t row = (static_cast<size_t>(m) * n_kv_heads + static_cast<size_t>(kvh)) * 256u;
        float x[16];
        #pragma unroll
        for (int p = 0; p < 16; ++p) x[p] = V[row + static_cast<size_t>(lane + p * 16)];
        b70_kv_fwht256_sg(sg, lane, x);
        #pragma unroll
        for (int p = 0; p < 16; ++p) V[row + static_cast<size_t>(lane + p * 16)] = x[p];
        if (pos < B70_KV_SINK_POS && pos >= 0 && slot >= 0 && slot < sink_slots) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int d = lane + p * 16;
                v_sink[b70_kv_sink_index(slot, pos, kvh, n_kv_heads, d)] = b70_kv_f32_to_bf16(x[p]);
                k_sink[b70_kv_sink_index(slot, pos, kvh, n_kv_heads, d)] =
                    b70_kv_f32_to_bf16(K[row + static_cast<size_t>(d)]);
            }
        }
    }
};

inline void launch_kv_q4v_rotate_sinks(
    sycl::queue& q,
    const float* K, float* V, uint16_t* k_sink, uint16_t* v_sink,
    int M, int pos0, int n_kv_heads, int sink_slots = 1
) {
    if (!k_sink || !v_sink || M <= 0) return;
    const int total = M * n_kv_heads;
    constexpr int SG = KvQ4RotateSinkKernel::SG;
    constexpr int WG_SG = KvQ4RotateSinkKernel::WG_SG;
    const int num_wgs = (total + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        KvQ4RotateSinkKernel{K, V, k_sink, v_sink, M, pos0, n_kv_heads, nullptr, nullptr, sink_slots}
    ));
}

inline void launch_kv_q4v_rotate_sinks_wide(
    sycl::queue& q,
    const float* K, float* V, uint16_t* k_sink, uint16_t* v_sink,
    int B, const int32_t* d_slot, const int32_t* d_pos, int n_kv_heads, int sink_slots
) {
    if (!k_sink || !v_sink || B <= 0) return;
    const int total = B * n_kv_heads;
    constexpr int SG = KvQ4RotateSinkKernel::SG;
    constexpr int WG_SG = KvQ4RotateSinkKernel::WG_SG;
    const int num_wgs = (total + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        KvQ4RotateSinkKernel{K, V, k_sink, v_sink, B, 0, n_kv_heads, d_slot, d_pos, sink_slots}
    ));
}

// Post-attention orthonormal unrotation for q4v V (same H/16 transform; H^2 = 256 I).
struct KvQ4UnrotateOutKernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    float* out;
    int M, n_heads;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= M * n_heads) return;
        const size_t row = static_cast<size_t>(idx) * 256u;
        float x[16];
        #pragma unroll
        for (int p = 0; p < 16; ++p) x[p] = out[row + static_cast<size_t>(lane + p * 16)];
        b70_kv_fwht256_sg(sg, lane, x);
        #pragma unroll
        for (int p = 0; p < 16; ++p) out[row + static_cast<size_t>(lane + p * 16)] = x[p];
    }
};

inline void launch_kv_q4v_unrotate_out(sycl::queue& q, float* out, int M, int n_heads) {
    if (!out || M <= 0 || n_heads <= 0) return;
    const int total = M * n_heads;
    constexpr int SG = KvQ4UnrotateOutKernel::SG;
    constexpr int WG_SG = KvQ4UnrotateOutKernel::WG_SG;
    const int num_wgs = (total + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        KvQ4UnrotateOutKernel{out, M, n_heads}
    ));
}

// -----------------------------------------------------------------------------
// Parallel Online-Softmax GQA Attention (Single Sequence & Wide Batch B <= 32)
// -----------------------------------------------------------------------------
template <int KVK, int KVV, int NSG, bool WIDE>
inline void launch_gqa_attn_kernel(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int M, int pos0,
    const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    constexpr int SG = 16;
    constexpr int MAX_HD_PER_LANE = 32;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = head_dim / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * head_dim, h);

        h.parallel_for(
            sycl::nd_range<1>(total_wg * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int seq_len = WIDE ? (d_pos[m] + 1) : (pos0 + m + 1);
                size_t base_pos = WIDE ? (static_cast<size_t>(d_slot[m]) * slot_ctx) : 0u;
                int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                float q_reg[MAX_HD_PER_LANE];
                float acc[MAX_HD_PER_LANE];
                int n_per_lane = head_dim / SG;
                for (int j = 0; j < n_per_lane; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int t = t_start + sg_id; t < seq_len; t += NSG) {
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * head_dim;
                    const int sink_slot = WIDE ? d_slot[m] : 0;
                    const bool use_sink = (KVV == B70_KV_Q4) && k_sink && v_sink &&
                                          head_dim == B70_KV_SINK_HD && t >= 0 && t < B70_KV_SINK_POS;
                    float dot = 0.0f;
                    if constexpr (KVV == B70_KV_Q4) {
                        if (use_sink) {
                            for (int j = 0; j < n_per_lane; ++j) {
                                const int d = lane + j * SG;
                                dot += q_reg[j] * b70_kv_sink_read(k_sink, sink_slot, t, kvh, n_kv_heads, d);
                            }
                        } else if constexpr (KVK == B70_KV_F16) {
                            const sycl::half* kp = k_f16 + kv_off;
                            for (int j = 0; j < n_per_lane; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                        } else if constexpr (KVK == B70_KV_Q8) {
                            const int8_t* kp = k_q8 + kv_off;
                            const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                            for (int j = 0; j < n_per_lane; ++j) {
                                int d = lane + j * SG;
                                dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                            }
                        } else {
                            const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                            for (int j = 0; j < n_per_lane; ++j) {
                                int d = lane + j * SG;
                                dot += q_reg[j] * b70_kv_get<KVK>(k_q8, kv_off, ksp, d >> 5, d);
                            }
                        }
                    } else if constexpr (KVK == B70_KV_F16) {
                        const sycl::half* kp = k_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else if constexpr (KVK == B70_KV_Q8) {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    } else {
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * b70_kv_get<KVK>(k_q8, kv_off, ksp, d >> 5, d);
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (KVV == B70_KV_Q4) {
                        if (use_sink) {
                            for (int j = 0; j < n_per_lane; ++j) {
                                const int d = lane + j * SG;
                                acc[j] = acc[j] * alpha + beta * b70_kv_sink_read(v_sink, sink_slot, t, kvh, n_kv_heads, d);
                            }
                        } else {
                            const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                            for (int j = 0; j < n_per_lane; ++j) {
                                int d = lane + j * SG;
                                acc[j] = acc[j] * alpha + beta * b70_kv_get<KVV>(v_q8, kv_off, vsp, d >> 5, d);
                            }
                        }
                    } else if constexpr (KVV == B70_KV_F16) {
                        const sycl::half* vp = v_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else if constexpr (KVV == B70_KV_Q8) {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    } else {
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * b70_kv_get<KVV>(v_q8, kv_off, vsp, d >> 5, d);
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                for (int j = 0; j < n_per_lane; ++j) sout[sg_id * head_dim + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f, w[NSG];
                    for (int s = 0; s < NSG; ++s) {
                        w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        g_sum += ssum[s] * w[s];
                    }
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                    for (int j = 0; j < n_per_lane; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + d] * w[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

// -----------------------------------------------------------------------------
// Tiled Xe2 XMX FP16 FlashAttention for Dense GQA Prefill (HD=256, FP16 KV, M >= 32)
// Register-tiled Q (4 MatA) and O (4 MatC) split across 4 D-slices (64 dims/SG) x 2 GQA heads/WG = 8 SGs/WG!
// Only 25.7 KB SLM/WG -> 4 WGs x 8 SGs = 32 SGs/Xe2-core (100% occupancy at grf_size<256>, 0 B spill!).
// Q8_KV = false: FP16 KV (this body, unchanged). Q8_KV = true: Wave-8E Q8_0 KV specialization further below.
// -----------------------------------------------------------------------------
template <bool Q8_KV, int KVV = B70_KV_Q8> struct GqaFlashAttn256XmxKernel;

template <>
struct GqaFlashAttn256XmxKernel<false, B70_KV_Q8> {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;        // 2 GQA heads x 4 D-slices (64 dims/SG)
    static constexpr int H_WG = 2;       // 2 GQA heads per WG (sharing same kvh!)
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 260;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;    // 32 * 260      (16.6 KB, also Q-preload staging)
    sycl::local_accessor<float, 1>      s_slm;     // 8 * 8 * 32    (8 KB, partial S & final O store)
    sycl::local_accessor<sycl::half, 1> p_slm;     // 2 * 8 * 32    (1 KB, softmax P)
    sycl::local_accessor<float, 1>      alpha_slm; // 2 * 8         (64 B, online softmax rescale)
    sycl::local_accessor<float, 1>      inv_slm;   // 2 * 8         (64 B, final 1/sum_e)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int q_blk = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int h_sub  = sg_id >> 2;       // 0 or 1
        const int d_sub  = sg_id & 3;        // 0..3 -> 64 dims/SG
        const int d_base = d_sub * 64;
        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + h_sub;
        const int kvh    = qh / gqa_ratio;   // uniform across all 8 SGs!
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(h_sub) * (BQ * BK);

        // 1. Preload scaled Q[8, 64] into 4 MatA registers (qa0..qa3) using kv_slm as temporary staging (0 persistent q_slm!)
        {
            hf* q_tmp = &kv_slm[0] + static_cast<size_t>(sg_id) * (BQ * 64);
            for (int r = 0; r < BQ; ++r) {
                const int mr = m0 + r;
                const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD + d_base) : nullptr;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * SG + lane;
                    q_tmp[r * 64 + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
                }
            }
            sycl::group_barrier(sg);
        }
        auto q_tmp_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * 64);
        MatA qa0, qa1, qa2, qa3;
        jm::joint_matrix_load(sg, qa0, q_tmp_mp + 0,  64);
        jm::joint_matrix_load(sg, qa1, q_tmp_mp + 16, 64);
        jm::joint_matrix_load(sg, qa2, q_tmp_mp + 32, 64);
        jm::joint_matrix_load(sg, qa3, q_tmp_mp + 48, 64);
        it.barrier(sycl::access::fence_space::local_space);

        // 4 register MatC accumulators for O[8, d_base..d_base+63] (0 o_slm!)
        MatC oa0, oa1, oa2, oa3;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);
        jm::joint_matrix_fill(sg, oa2, 0.0f);
        jm::joint_matrix_fill(sg, oa3, 0.0f);

        // Online softmax state owned by d_sub == 0 (8 rows = 8 scalar registers, no dynamic array indexing!)
        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        MatB mb0, mb1;
        MatC sc0, sc1;
        jm::joint_matrix_fill(sg, mb0, static_cast<hf>(0.0f));
        jm::joint_matrix_fill(sg, mb1, static_cast<hf>(0.0f));

        // 2. Causal FlashAttention K/V tile loop
        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // 2a. Cooperative load K[k0..k0+31, kvh, 0..255] -> kv_slm (128 threads x 16 half4 = 8192 halfs)
            for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                const int tk = idx / (HD / 4);
                const int d4 = (idx % (HD / 4)) * 4;
                const int kt = k0 + tk;
                hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                if (kt <= max_k) {
                    const hf* src = k_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                } else {
                    dst[0] = static_cast<hf>(0.0f); dst[1] = static_cast<hf>(0.0f);
                    dst[2] = static_cast<hf>(0.0f); dst[3] = static_cast<hf>(0.0f);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2b. Partial S[8, 32] over this SG's 64 dims via 8 FP16 XMX DPAS!
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                const hf* kr0 = &kv_slm[lane * KV_STRIDE + d_base + d_off];
                const hf* kr1 = &kv_slm[(16 + lane) * KV_STRIDE + d_base + d_off];
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kr0[ei0++]; });
                jm::joint_matrix_mad(sg, sc0, qa, mb0, sc0);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kr1[ei1++]; });
                jm::joint_matrix_mad(sg, sc1, qa, mb1, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            qk_step(qa2, 32);
            qk_step(qa3, 48);

            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            // 2c. Reduce 4 D-slices + causal mask + online FP32 softmax (d_sub == 0 per head)
            if (d_sub == 0) {
                const float* s0p = &s_slm[static_cast<size_t>(h_sub * 4 + 0) * (BQ * BK)];
                const float* s1p = &s_slm[static_cast<size_t>(h_sub * 4 + 1) * (BQ * BK)];
                const float* s2p = &s_slm[static_cast<size_t>(h_sub * 4 + 2) * (BQ * BK)];
                const float* s3p = &s_slm[static_cast<size_t>(h_sub * 4 + 3) * (BQ * BK)];
                hf* p_h = &p_slm[static_cast<size_t>(h_sub) * (BQ * BK)];

                auto sm_row = [&](int r, float& ms, float& se) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                    const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const float x0 = v0 ? (((s0p[i0] + s1p[i0]) + (s2p[i0] + s3p[i0])) * scale) : -1e38f;
                    const float x1 = v1 ? (((s0p[i1] + s1p[i1]) + (s2p[i1] + s3p[i1])) * scale) : -1e38f;
                    const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = a;
                        p_h[i0] = static_cast<hf>(e0);
                        p_h[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = 1.0f;
                        p_h[i0] = static_cast<hf>(0.0f);
                        p_h[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0); sm_row(1, ms1, se1); sm_row(2, ms2, se2); sm_row(3, ms3, se3);
                sm_row(4, ms4, se4); sm_row(5, ms5, se5); sm_row(6, ms6, se6); sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2d. Rescale register O accumulators by alpha_slm[h_sub][0..7] & cooperatively load V -> kv_slm
            {
                const float* a_h = &alpha_slm[h_sub * BQ];
                auto rescale = [&](MatC& m) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, m, [&](float& x) { x *= a_h[e++]; });
                };
                rescale(oa0); rescale(oa1); rescale(oa2); rescale(oa3);
            }
            for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                const int tk = idx / (HD / 4);
                const int d4 = (idx % (HD / 4)) * 4;
                const int kt = k0 + tk;
                hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                if (kt <= max_k) {
                    const hf* src = v_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                } else {
                    dst[0] = static_cast<hf>(0.0f); dst[1] = static_cast<hf>(0.0f);
                    dst[2] = static_cast<hf>(0.0f); dst[3] = static_cast<hf>(0.0f);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2e. XMX DPAS: O[8, d_base..d_base+63] += P[8, 32] @ V[32, d_base..d_base+63] (ZERO SLM stores/barriers!)
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_h_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_h_mp + 16, BK);
            auto pv_step = [&](MatC& oa, int d_off) {
                const int col = d_base + d_off + lane;
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kv_slm[(ei0++) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa0, mb0, oa);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kv_slm[(16 + (ei1++)) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa1, mb1, oa);
            };
            pv_step(oa0, 0);
            pv_step(oa1, 16);
            pv_step(oa2, 32);
            pv_step(oa3, 48);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 3. Broadcast 1/sum_e from d_sub == 0 and writeback normalized O[8, d_base..d_base+63]
        if (d_sub == 0 && lane == 0) {
            inv_slm[h_sub * BQ + 0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[h_sub * BQ + 1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[h_sub * BQ + 2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[h_sub * BQ + 3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[h_sub * BQ + 4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[h_sub * BQ + 5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[h_sub * BQ + 6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[h_sub * BQ + 7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[h_sub * BQ];
        auto store_tile = [&](MatC& oa, int d_off) {
            int e = 0;
            jm::joint_matrix_apply(sg, oa, [&](float& x) { x *= inv_h[e++]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, oa,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d_base + d_off),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, oa, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d_base + d_off + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(oa0, 0);
        store_tile(oa1, 16);
        store_tile(oa2, 32);
        store_tile(oa3, 48);
    }
};

// FlashAttention-2 Style 8-Head Shared-KV XMX Kernel for HD=256 (grf_size<256>, 0 B spill!)
// 1 SG owns a FULL HD=256 head for BQ=8 queries (NSG=8 = all 8 GQA heads sharing 1 kvh!):
//   - Preloaded FP16 Q in q_slm (0 B spill at grf_size<256>, 61 KB SLM => 2 WGs/core in 128 KB SLM!)
//   - Full tiles use DIRECT global hardware 2D block loads for K^T (col_major) & V (row_major) -> ZERO WG barriers!
//   - Tail tile (<= 1/WG) falls back to bounds-safe kv_slm -> 100% OOB-safe at any max_ctx!
// Q8_KV = false: FP16 KV (this body, unchanged). Q8_KV = true: Wave-8E Q8_0 KV specialization below.
template <bool Q8_KV, int KVV = B70_KV_Q8> struct GqaFlashAttn256Fa2Kernel;

template <>
struct GqaFlashAttn256Fa2Kernel<false, B70_KV_Q8> {
    static constexpr int SG = 16;
    static constexpr int H_WG = 8;       // All 8 GQA heads per WG (sharing same kvh!)
    static constexpr int NSG = H_WG;     // 8 SGs = 128 threads/WG
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 264; // 16B aligned + 8-half bank-conflict pad (tail tile only)

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> q_slm;  // 8 * 8 * 256 (32 KB, preloaded FP16 Q)
    sycl::local_accessor<sycl::half, 1> kv_slm; // 32 * 264 (16.9 KB, tail tile fallback only)
    sycl::local_accessor<float, 1>      s_slm;  // 8 * 8 * 32 (8 KB, per-SG S & tail O)
    sycl::local_accessor<sycl::half, 1> p_slm;  // 8 * 8 * 32 (4 KB, per-SG softmax P)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA     = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB_Col = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatB_Row = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC     = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT (Longest-Processing-Time-First) reverse causal scheduling: launch longest k=2048 blocks first!
        const int q_blk = (n_q_blocks - 1) - static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int tid   = sg_id * SG + lane; // 0..127

        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + sg_id;
        const int kvh    = qh / gqa_ratio;
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        auto gp = [](const hf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };

        // 1. Preload this SG's Q[m0..m0+7, qh, 0..255] into q_slm[sg_id] as FP16 (0 WG barriers!)
        hf* q_sg = &q_slm[0] + static_cast<size_t>(sg_id) * (BQ * HD);
        for (int r = 0; r < BQ; ++r) {
            const int mr = m0 + r;
            const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD) : nullptr;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * SG + lane;
                q_sg[r * HD + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
            }
        }
        sycl::group_barrier(sg);

        auto q_sg_mp = q_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * HD);
        auto kv_mp   = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_sg_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        float* s_sg  = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* p_sg     = &p_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);

        // 16 register MatC accumulators covering ALL 256 dims of O[8, 256] (128 GRFs)
        MatC o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15;
        auto get_o = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return o0;   else if constexpr (I == 1) return o1;
            else if constexpr (I == 2) return o2;  else if constexpr (I == 3) return o3;
            else if constexpr (I == 4) return o4;  else if constexpr (I == 5) return o5;
            else if constexpr (I == 6) return o6;  else if constexpr (I == 7) return o7;
            else if constexpr (I == 8) return o8;  else if constexpr (I == 9) return o9;
            else if constexpr (I == 10) return o10; else if constexpr (I == 11) return o11;
            else if constexpr (I == 12) return o12; else if constexpr (I == 13) return o13;
            else if constexpr (I == 14) return o14; else return o15;
        };
        for_const<0, 16>([&](auto ic) { jm::joint_matrix_fill(sg, get_o(ic), 0.0f); });

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            const bool full_tile = (k0 + BK <= max_k + 1);
            const size_t kv_base = static_cast<size_t>(k0) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;

            // 2a-b. S[8, 32] = Q[8, 256] @ K^T[256, 32]
            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            if (full_tile) {
                // Direct hardware 2D block loads from L1/L2-cached global k_f16 (0 WG barriers, compact loop!)
                const hf* kp0 = k_f16 + kv_base;
                const hf* kp1 = kp0 + static_cast<size_t>(16) * static_cast<size_t>(kv_dim);
                for (int d = 0; d < HD; d += 16) {
                    MatA qa;
                    MatB_Col kb;
                    jm::joint_matrix_load(sg, qa, q_sg_mp + d, HD);
                    jm::joint_matrix_load(sg, kb, gp(kp0 + d), kv_dim);
                    jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                    jm::joint_matrix_load(sg, kb, gp(kp1 + d), kv_dim);
                    jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
                }
            } else {
                // Bounds-safe tail tile (at most 1 per WG)
                for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                    const int tk = idx / (HD / 4);
                    const int d4 = (idx % (HD / 4)) * 4;
                    const int kt = k0 + tk;
                    hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                    if (kt <= max_k) {
                        *reinterpret_cast<sycl::half4*>(dst) = *reinterpret_cast<const sycl::half4*>(
                            k_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4);
                    } else {
                        *reinterpret_cast<sycl::half4*>(dst) = sycl::half4(static_cast<hf>(0.0f));
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int d = 0; d < HD; d += 16) {
                    MatA qa;
                    MatB_Col kb;
                    jm::joint_matrix_load(sg, qa, q_sg_mp + d,              HD);
                    jm::joint_matrix_load(sg, kb, kv_mp + d,                KV_STRIDE);
                    jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                    jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                    jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
                }
            }
            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            sycl::group_barrier(sg);

            // 2c. Per-SG parallel online softmax (ALL 8 SGs execute in parallel, 0 WG barriers!)
            float al0, al1, al2, al3, al4, al5, al6, al7;
            auto sm_row = [&](int r, float& ms, float& se, float& al_out) {
                const int mr = m0 + r;
                const int q_pos = pos0 + mr;
                const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                const int i0 = r * BK + lane;
                const int i1 = r * BK + 16 + lane;
                const float x0 = v0 ? (s_sg[i0] * scale) : -1e38f;
                const float x1 = v1 ? (s_sg[i1] * scale) : -1e38f;
                const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                if (tmax > -1e30f) {
                    const float nmax = (tmax > ms) ? tmax : ms;
                    const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                    const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                    const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                    const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                    se = se * a + tsum;
                    ms = nmax;
                    al_out = a;
                    p_sg[i0] = static_cast<hf>(e0);
                    p_sg[i1] = static_cast<hf>(e1);
                } else {
                    al_out = 1.0f;
                    p_sg[i0] = static_cast<hf>(0.0f);
                    p_sg[i1] = static_cast<hf>(0.0f);
                }
            };
            sm_row(0, ms0, se0, al0); sm_row(1, ms1, se1, al1); sm_row(2, ms2, se2, al2); sm_row(3, ms3, se3, al3);
            sm_row(4, ms4, se4, al4); sm_row(5, ms5, se5, al5); sm_row(6, ms6, se6, al6); sm_row(7, ms7, se7, al7);
            sycl::group_barrier(sg);

            // Rescale all 16 O tiles in registers (stage al0..al7 in s_sg[0..7] for 0 B private_size!)
            const bool need_rescale = (al0 != 1.0f) || (al1 != 1.0f) || (al2 != 1.0f) || (al3 != 1.0f)
                                   || (al4 != 1.0f) || (al5 != 1.0f) || (al6 != 1.0f) || (al7 != 1.0f);
            if (need_rescale) {
                if (lane == 0) {
                    s_sg[0] = al0; s_sg[1] = al1; s_sg[2] = al2; s_sg[3] = al3;
                    s_sg[4] = al4; s_sg[5] = al5; s_sg[6] = al6; s_sg[7] = al7;
                }
                sycl::group_barrier(sg);
                for_const<0, 16>([&](auto ic) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, get_o(ic), [&](float& x) { x *= s_sg[e++]; });
                });
            }

            // 2d-e. O[8, 256] += P[8, 32] @ V[32, 256]
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_sg_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_sg_mp + 16, BK);
            if (full_tile) {
                const hf* vp0 = v_f16 + kv_base;
                const hf* vp1 = vp0 + static_cast<size_t>(16) * static_cast<size_t>(kv_dim);
                for_const<0, 16>([&](auto ic) {
                    constexpr int d = decltype(ic)::value * 16;
                    MatC& om = get_o(ic);
                    MatB_Row vb;
                    jm::joint_matrix_load(sg, vb, gp(vp0 + d), kv_dim);
                    jm::joint_matrix_mad(sg, om, pa0, vb, om);
                    jm::joint_matrix_load(sg, vb, gp(vp1 + d), kv_dim);
                    jm::joint_matrix_mad(sg, om, pa1, vb, om);
                });
            } else {
                it.barrier(sycl::access::fence_space::local_space);
                for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                    const int tk = idx / (HD / 4);
                    const int d4 = (idx % (HD / 4)) * 4;
                    const int kt = k0 + tk;
                    hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                    if (kt <= max_k) {
                        *reinterpret_cast<sycl::half4*>(dst) = *reinterpret_cast<const sycl::half4*>(
                            v_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4);
                    } else {
                        *reinterpret_cast<sycl::half4*>(dst) = sycl::half4(static_cast<hf>(0.0f));
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for_const<0, 16>([&](auto ic) {
                    constexpr int d = decltype(ic)::value * 16;
                    MatC& om = get_o(ic);
                    MatB_Row vb;
                    jm::joint_matrix_load(sg, vb, kv_mp + d,                  KV_STRIDE);
                    jm::joint_matrix_mad(sg, om, pa0, vb, om);
                    jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                    jm::joint_matrix_mad(sg, om, pa1, vb, om);
                });
            }
        }

        // 3. Final normalize & writeback O[8, 256] (stage inv[0..7] at s_sg[248..255] for 0 B private_size!)
        if (lane == 0) {
            s_sg[248] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            s_sg[249] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            s_sg[250] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            s_sg[251] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            s_sg[252] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            s_sg[253] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            s_sg[254] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            s_sg[255] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        sycl::group_barrier(sg);
        for_const<0, 16>([&](auto ic) {
            constexpr int d = decltype(ic)::value * 16;
            MatC& om = get_o(ic);
            int e = 0;
            jm::joint_matrix_apply(sg, om, [&](float& x) { x *= s_sg[248 + (e++)]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, om,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, om, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// -----------------------------------------------------------------------------
// Wave-8E: Q8_0 KV FlashAttention XMX prefill (HD = 256, M >= 32).
// The Q8_0 cache (block-32 int8 + FP16 scale, written by launch_kv_write_q8 / launch_qsa_prep_qkv_q8) is
// dequantised while a 32-key tile is staged into kv_slm as FP16, sycl::half(float(q8) * float(scale)); the
// FP16 XMX DPAS code of the FP16 kernels then runs unchanged on the staged tile. HBM reads KV at ~1.06 B
// per element instead of 2 B. Index math (identical to launch_kv_write_q8 / GqaFlashDecode256SplitKernel<true>):
//   element (t, kvh, d) at q8[t * kv_dim + kvh * 256 + d]           with kv_dim  = n_kv_heads * 256
//   its scale           at sc[t * kv_blks + kvh * 8 + (d >> 5)]      with kv_blks = kv_dim >> 5
// Rows t > max_k are zero-filled (bounds-safe at any max_ctx, as the FP16 tail tile).
// VEC_STORE: two half4 SLM stores per 8-dim unit (Fa2 layout, as its FP16 tail tile) or 8 scalar half
// stores (Xmx layout, as its FP16 loader). Loads/stores go through sycl::vec::load/store on the scalar
// int8_t / sycl::half pointers (address_space_cast), never a vec-typed pointer cast (no alignment /
// strict-aliasing UB).
// -----------------------------------------------------------------------------
template <int KVMODE, int KV_STRIDE, int BK, int N_THREADS, bool VEC_STORE, bool SINKABLE = false>
inline void gqa_fa256_stage_tile_qx(
    sycl::half* kv_tile, const int8_t* src_q8, const sycl::half* src_sc,
    int k0, int max_k, int kv_dim, int kvh, int tid, const uint16_t* sink = nullptr
) {
    using hf = sycl::half;
    using i8x8 = sycl::vec<int8_t, 8>;
    constexpr int HD = 256;
    constexpr int UNITS = HD / 8;  // 32 units of 8 dims per key row
    const int kv_blks = kv_dim >> 5;
    for (int idx = tid; idx < BK * UNITS; idx += N_THREADS) {
        const int tk = idx / UNITS;
        const int d8 = (idx % UNITS) * 8;
        const int kt = k0 + tk;
        hf* dst = kv_tile + tk * KV_STRIDE + d8;
        // 8 named scalars (no indexable register array -> 0 B private, hardware law #3).
        hf h0 = static_cast<hf>(0.0f), h1 = h0, h2 = h0, h3 = h0, h4 = h0, h5 = h0, h6 = h0, h7 = h0;
        bool sink_tok = false;
        if constexpr (SINKABLE) {
            sink_tok = (kt <= max_k) && sink && (kt < B70_KV_SINK_POS);
        }
        if (sink_tok) {
            const int n_kvh = kv_dim >> 8;
            const size_t sb = b70_kv_sink_index(0, kt, kvh, n_kvh, d8);
            h0 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 0]));
            h1 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 1]));
            h2 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 2]));
            h3 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 3]));
            h4 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 4]));
            h5 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 5]));
            h6 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 6]));
            h7 = static_cast<hf>(b70_kv_bf16_to_f32(sink[sb + 7]));
        } else if (kt <= max_k) {
            const size_t row = static_cast<size_t>(kt) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            const float sc = static_cast<float>(src_sc[static_cast<size_t>(kt) * static_cast<size_t>(kv_blks) +
                                                       static_cast<size_t>(kvh) * (HD / 32) +
                                                       static_cast<size_t>(d8 >> 5)]);
            if constexpr (KVMODE == B70_KV_Q4) {
                const uint8_t* blk = reinterpret_cast<const uint8_t*>(src_q8) +
                                     (((row + static_cast<size_t>(d8)) >> 5) * 16u);
                const int sh = (d8 & 16) ? 4 : 0;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk + (d8 & 15));
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk + (d8 & 15) + 4);
                h0 = static_cast<hf>(static_cast<float>(static_cast<int>((w0 >> (sh + 0)) & 0x0Fu) - 8) * sc);
                h1 = static_cast<hf>(static_cast<float>(static_cast<int>((w0 >> (sh + 8)) & 0x0Fu) - 8) * sc);
                h2 = static_cast<hf>(static_cast<float>(static_cast<int>((w0 >> (sh + 16)) & 0x0Fu) - 8) * sc);
                h3 = static_cast<hf>(static_cast<float>(static_cast<int>((w0 >> (sh + 24)) & 0x0Fu) - 8) * sc);
                h4 = static_cast<hf>(static_cast<float>(static_cast<int>((w1 >> (sh + 0)) & 0x0Fu) - 8) * sc);
                h5 = static_cast<hf>(static_cast<float>(static_cast<int>((w1 >> (sh + 8)) & 0x0Fu) - 8) * sc);
                h6 = static_cast<hf>(static_cast<float>(static_cast<int>((w1 >> (sh + 16)) & 0x0Fu) - 8) * sc);
                h7 = static_cast<hf>(static_cast<float>(static_cast<int>((w1 >> (sh + 24)) & 0x0Fu) - 8) * sc);
            } else {
                i8x8 qv;
                qv.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(src_q8 + row + d8));
                h0 = static_cast<hf>(static_cast<float>(qv.s0()) * sc);
                h1 = static_cast<hf>(static_cast<float>(qv.s1()) * sc);
                h2 = static_cast<hf>(static_cast<float>(qv.s2()) * sc);
                h3 = static_cast<hf>(static_cast<float>(qv.s3()) * sc);
                h4 = static_cast<hf>(static_cast<float>(qv.s4()) * sc);
                h5 = static_cast<hf>(static_cast<float>(qv.s5()) * sc);
                h6 = static_cast<hf>(static_cast<float>(qv.s6()) * sc);
                h7 = static_cast<hf>(static_cast<float>(qv.s7()) * sc);
            }
        }
        if constexpr (VEC_STORE) {
            const auto dst_lp =
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(dst);
            sycl::half4(h0, h1, h2, h3).store(0, dst_lp);
            sycl::half4(h4, h5, h6, h7).store(1, dst_lp);
        } else {
            dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
            dst[4] = h4; dst[5] = h5; dst[6] = h6; dst[7] = h7;
        }
    }
}

// Quantised twin of GqaFlashAttn256XmxKernel<false> (2 GQA heads x 4 D-slices per WG, 25.7 KB SLM,
// grf_size<256>): identical softmax / DPAS / writeback; only the K and V tile loaders dequantise the
// cache into kv_slm, each with its own codec (K q8_0 + V 4-bit = B70_KV_Q8 + B70_KV_Q4).
template <int KVV>
struct GqaFlashAttn256XmxKernel<true, KVV> {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;        // 2 GQA heads x 4 D-slices (64 dims/SG)
    static constexpr int H_WG = 2;       // 2 GQA heads per WG (sharing same kvh!)
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 260;

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    sycl::local_accessor<sycl::half, 1> kv_slm;    // 32 * 260      (16.6 KB, also Q-preload staging)
    sycl::local_accessor<float, 1>      s_slm;     // 8 * 8 * 32    (8 KB, partial S & final O store)
    sycl::local_accessor<sycl::half, 1> p_slm;     // 2 * 8 * 32    (1 KB, softmax P)
    sycl::local_accessor<float, 1>      alpha_slm; // 2 * 8         (64 B, online softmax rescale)
    sycl::local_accessor<float, 1>      inv_slm;   // 2 * 8         (64 B, final 1/sum_e)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int q_blk = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int h_sub  = sg_id >> 2;       // 0 or 1
        const int d_sub  = sg_id & 3;        // 0..3 -> 64 dims/SG
        const int d_base = d_sub * 64;
        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + h_sub;
        const int kvh    = qh / gqa_ratio;   // uniform across all 8 SGs!
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(h_sub) * (BQ * BK);
        hf* kv_tile  = &kv_slm[0];

        // 1. Preload scaled Q[8, 64] into 4 MatA registers (qa0..qa3) using kv_slm as temporary staging
        {
            hf* q_tmp = &kv_slm[0] + static_cast<size_t>(sg_id) * (BQ * 64);
            for (int r = 0; r < BQ; ++r) {
                const int mr = m0 + r;
                const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD + d_base) : nullptr;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * SG + lane;
                    q_tmp[r * 64 + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
                }
            }
            sycl::group_barrier(sg);
        }
        auto q_tmp_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * 64);
        MatA qa0, qa1, qa2, qa3;
        jm::joint_matrix_load(sg, qa0, q_tmp_mp + 0,  64);
        jm::joint_matrix_load(sg, qa1, q_tmp_mp + 16, 64);
        jm::joint_matrix_load(sg, qa2, q_tmp_mp + 32, 64);
        jm::joint_matrix_load(sg, qa3, q_tmp_mp + 48, 64);
        it.barrier(sycl::access::fence_space::local_space);

        MatC oa0, oa1, oa2, oa3;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);
        jm::joint_matrix_fill(sg, oa2, 0.0f);
        jm::joint_matrix_fill(sg, oa3, 0.0f);

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        MatB mb0, mb1;
        MatC sc0, sc1;
        jm::joint_matrix_fill(sg, mb0, static_cast<hf>(0.0f));
        jm::joint_matrix_fill(sg, mb1, static_cast<hf>(0.0f));

        // 2. Causal FlashAttention K/V tile loop (each iteration ends on a WG barrier -> kv_slm reuse is safe)
        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // 2a. Cooperative Q8_0 -> FP16 dequant load of K[k0..k0+31, kvh, 0..255] into kv_slm
            if constexpr (KVV == B70_KV_Q4) {
                if (k0 < B70_KV_SINK_POS)
                    gqa_fa256_stage_tile_qx<B70_KV_Q8, KV_STRIDE, BK, NSG * SG, false, true>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid, k_sink);
                else
                    gqa_fa256_stage_tile_qx<B70_KV_Q8, KV_STRIDE, BK, NSG * SG, false, false>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            } else {
                gqa_fa256_stage_tile_qx<B70_KV_Q8, KV_STRIDE, BK, NSG * SG, false, false>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2b. Partial S[8, 32] over this SG's 64 dims via 8 FP16 XMX DPAS
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                const hf* kr0 = &kv_slm[lane * KV_STRIDE + d_base + d_off];
                const hf* kr1 = &kv_slm[(16 + lane) * KV_STRIDE + d_base + d_off];
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kr0[ei0++]; });
                jm::joint_matrix_mad(sg, sc0, qa, mb0, sc0);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kr1[ei1++]; });
                jm::joint_matrix_mad(sg, sc1, qa, mb1, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            qk_step(qa2, 32);
            qk_step(qa3, 48);

            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            // 2c. Reduce 4 D-slices + causal mask + online FP32 softmax (d_sub == 0 per head)
            if (d_sub == 0) {
                const float* s0p = &s_slm[static_cast<size_t>(h_sub * 4 + 0) * (BQ * BK)];
                const float* s1p = &s_slm[static_cast<size_t>(h_sub * 4 + 1) * (BQ * BK)];
                const float* s2p = &s_slm[static_cast<size_t>(h_sub * 4 + 2) * (BQ * BK)];
                const float* s3p = &s_slm[static_cast<size_t>(h_sub * 4 + 3) * (BQ * BK)];
                hf* p_h = &p_slm[static_cast<size_t>(h_sub) * (BQ * BK)];

                auto sm_row = [&](int r, float& ms, float& se) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                    const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const float x0 = v0 ? (((s0p[i0] + s1p[i0]) + (s2p[i0] + s3p[i0])) * scale) : -1e38f;
                    const float x1 = v1 ? (((s0p[i1] + s1p[i1]) + (s2p[i1] + s3p[i1])) * scale) : -1e38f;
                    const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = a;
                        p_h[i0] = static_cast<hf>(e0);
                        p_h[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = 1.0f;
                        p_h[i0] = static_cast<hf>(0.0f);
                        p_h[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0); sm_row(1, ms1, se1); sm_row(2, ms2, se2); sm_row(3, ms3, se3);
                sm_row(4, ms4, se4); sm_row(5, ms5, se5); sm_row(6, ms6, se6); sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2d. Rescale register O accumulators & cooperatively dequant-load V -> kv_slm
            {
                const float* a_h = &alpha_slm[h_sub * BQ];
                auto rescale = [&](MatC& m) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, m, [&](float& x) { x *= a_h[e++]; });
                };
                rescale(oa0); rescale(oa1); rescale(oa2); rescale(oa3);
            }
            if constexpr (KVV == B70_KV_Q4) {
                if (k0 < B70_KV_SINK_POS)
                    gqa_fa256_stage_tile_qx<KVV, KV_STRIDE, BK, NSG * SG, false, true>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid, v_sink);
                else
                    gqa_fa256_stage_tile_qx<KVV, KV_STRIDE, BK, NSG * SG, false, false>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            } else {
                gqa_fa256_stage_tile_qx<KVV, KV_STRIDE, BK, NSG * SG, false, false>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2e. XMX DPAS: O[8, d_base..d_base+63] += P[8, 32] @ V[32, d_base..d_base+63]
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_h_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_h_mp + 16, BK);
            auto pv_step = [&](MatC& oa, int d_off) {
                const int col = d_base + d_off + lane;
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kv_slm[(ei0++) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa0, mb0, oa);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kv_slm[(16 + (ei1++)) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa1, mb1, oa);
            };
            pv_step(oa0, 0);
            pv_step(oa1, 16);
            pv_step(oa2, 32);
            pv_step(oa3, 48);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 3. Broadcast 1/sum_e from d_sub == 0 and writeback normalized O[8, d_base..d_base+63]
        if (d_sub == 0 && lane == 0) {
            inv_slm[h_sub * BQ + 0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[h_sub * BQ + 1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[h_sub * BQ + 2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[h_sub * BQ + 3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[h_sub * BQ + 4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[h_sub * BQ + 5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[h_sub * BQ + 6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[h_sub * BQ + 7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[h_sub * BQ];
        auto store_tile = [&](MatC& oa, int d_off) {
            int e = 0;
            jm::joint_matrix_apply(sg, oa, [&](float& x) { x *= inv_h[e++]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, oa,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d_base + d_off),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, oa, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d_base + d_off + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(oa0, 0);
        store_tile(oa1, 16);
        store_tile(oa2, 32);
        store_tile(oa3, 48);
    }
};

// Quantised twin of GqaFlashAttn256Fa2Kernel<false> (8 GQA heads/WG, 1 SG per full HD=256 head, 61 KB SLM,
// grf_size<256>): every tile takes the FP16 kernel's bounds-safe kv_slm path (its tail-tile code), with the
// loaders dequantising the cache (K q8_0, V codec KVV). Barriers per 32-key tile: K staged | K reads done ->
// V staged | V reads done (before the next K overwrites kv_slm). One tile serves all 8 heads of the WG.
template <int KVV>
struct GqaFlashAttn256Fa2Kernel<true, KVV> {
    static constexpr int SG = 16;
    static constexpr int H_WG = 8;       // All 8 GQA heads per WG (sharing same kvh!)
    static constexpr int NSG = H_WG;     // 8 SGs = 128 threads/WG
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 264; // 16B aligned + 8-half bank-conflict pad

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> q_slm;  // 8 * 8 * 256 (32 KB, preloaded FP16 Q)
    sycl::local_accessor<sycl::half, 1> kv_slm; // 32 * 264 (16.9 KB, dequantised K or V tile)
    sycl::local_accessor<float, 1>      s_slm;  // 8 * 8 * 32 (8 KB, per-SG S & tail O)
    sycl::local_accessor<sycl::half, 1> p_slm;  // 8 * 8 * 32 (4 KB, per-SG softmax P)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA     = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB_Col = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatB_Row = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC     = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT (Longest-Processing-Time-First) reverse causal scheduling: launch longest blocks first!
        const int q_blk = (n_q_blocks - 1) - static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int tid   = sg_id * SG + lane; // 0..127

        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + sg_id;
        const int kvh    = qh / gqa_ratio;
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        // 1. Preload this SG's Q[m0..m0+7, qh, 0..255] into q_slm[sg_id] as FP16 (0 WG barriers!)
        hf* q_sg = &q_slm[0] + static_cast<size_t>(sg_id) * (BQ * HD);
        for (int r = 0; r < BQ; ++r) {
            const int mr = m0 + r;
            const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD) : nullptr;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * SG + lane;
                q_sg[r * HD + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
            }
        }
        sycl::group_barrier(sg);

        auto q_sg_mp = q_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * HD);
        auto kv_mp   = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_sg_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        float* s_sg  = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* p_sg     = &p_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* kv_tile  = &kv_slm[0];

        // 16 register MatC accumulators covering ALL 256 dims of O[8, 256] (128 GRFs)
        MatC o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15;
        auto get_o = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return o0;   else if constexpr (I == 1) return o1;
            else if constexpr (I == 2) return o2;  else if constexpr (I == 3) return o3;
            else if constexpr (I == 4) return o4;  else if constexpr (I == 5) return o5;
            else if constexpr (I == 6) return o6;  else if constexpr (I == 7) return o7;
            else if constexpr (I == 8) return o8;  else if constexpr (I == 9) return o9;
            else if constexpr (I == 10) return o10; else if constexpr (I == 11) return o11;
            else if constexpr (I == 12) return o12; else if constexpr (I == 13) return o13;
            else if constexpr (I == 14) return o14; else return o15;
        };
        for_const<0, 16>([&](auto ic) { jm::joint_matrix_fill(sg, get_o(ic), 0.0f); });

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // kv_slm still holds the previous V tile: wait until every SG finished its P @ V reads.
            if (k0 > 0) it.barrier(sycl::access::fence_space::local_space);

            // 2a-b. Dequantise K[k0..k0+31] into kv_slm, then S[8, 32] = Q[8, 256] @ K^T[256, 32]
            gqa_fa256_stage_tile_qx<B70_KV_Q8, KV_STRIDE, BK, NSG * SG, true>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);
            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            for (int d = 0; d < HD; d += 16) {
                MatA qa;
                MatB_Col kb;
                jm::joint_matrix_load(sg, qa, q_sg_mp + d,              HD);
                jm::joint_matrix_load(sg, kb, kv_mp + d,                KV_STRIDE);
                jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
            }
            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            sycl::group_barrier(sg);

            // 2c. Per-SG parallel online softmax (ALL 8 SGs execute in parallel, 0 WG barriers!)
            float al0, al1, al2, al3, al4, al5, al6, al7;
            auto sm_row = [&](int r, float& ms, float& se, float& al_out) {
                const int mr = m0 + r;
                const int q_pos = pos0 + mr;
                const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                const int i0 = r * BK + lane;
                const int i1 = r * BK + 16 + lane;
                const float x0 = v0 ? (s_sg[i0] * scale) : -1e38f;
                const float x1 = v1 ? (s_sg[i1] * scale) : -1e38f;
                const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                if (tmax > -1e30f) {
                    const float nmax = (tmax > ms) ? tmax : ms;
                    const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                    const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                    const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                    const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                    se = se * a + tsum;
                    ms = nmax;
                    al_out = a;
                    p_sg[i0] = static_cast<hf>(e0);
                    p_sg[i1] = static_cast<hf>(e1);
                } else {
                    al_out = 1.0f;
                    p_sg[i0] = static_cast<hf>(0.0f);
                    p_sg[i1] = static_cast<hf>(0.0f);
                }
            };
            sm_row(0, ms0, se0, al0); sm_row(1, ms1, se1, al1); sm_row(2, ms2, se2, al2); sm_row(3, ms3, se3, al3);
            sm_row(4, ms4, se4, al4); sm_row(5, ms5, se5, al5); sm_row(6, ms6, se6, al6); sm_row(7, ms7, se7, al7);
            sycl::group_barrier(sg);

            // Rescale all 16 O tiles in registers (stage al0..al7 in s_sg[0..7] for 0 B private_size!)
            const bool need_rescale = (al0 != 1.0f) || (al1 != 1.0f) || (al2 != 1.0f) || (al3 != 1.0f)
                                   || (al4 != 1.0f) || (al5 != 1.0f) || (al6 != 1.0f) || (al7 != 1.0f);
            if (need_rescale) {
                if (lane == 0) {
                    s_sg[0] = al0; s_sg[1] = al1; s_sg[2] = al2; s_sg[3] = al3;
                    s_sg[4] = al4; s_sg[5] = al5; s_sg[6] = al6; s_sg[7] = al7;
                }
                sycl::group_barrier(sg);
                for_const<0, 16>([&](auto ic) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, get_o(ic), [&](float& x) { x *= s_sg[e++]; });
                });
            }

            // 2d-e. Dequantise V[k0..k0+31] into kv_slm (after every SG's K reads), then O += P @ V
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_sg_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_sg_mp + 16, BK);
            it.barrier(sycl::access::fence_space::local_space);
            gqa_fa256_stage_tile_qx<KVV, KV_STRIDE, BK, NSG * SG, true>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);
            for_const<0, 16>([&](auto ic) {
                constexpr int d = decltype(ic)::value * 16;
                MatC& om = get_o(ic);
                MatB_Row vb;
                jm::joint_matrix_load(sg, vb, kv_mp + d,                  KV_STRIDE);
                jm::joint_matrix_mad(sg, om, pa0, vb, om);
                jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                jm::joint_matrix_mad(sg, om, pa1, vb, om);
            });
        }

        // 3. Final normalize & writeback O[8, 256] (stage inv[0..7] at s_sg[248..255] for 0 B private_size!)
        if (lane == 0) {
            s_sg[248] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            s_sg[249] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            s_sg[250] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            s_sg[251] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            s_sg[252] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            s_sg[253] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            s_sg[254] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            s_sg[255] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        sycl::group_barrier(sg);
        for_const<0, 16>([&](auto ic) {
            constexpr int d = decltype(ic)::value * 16;
            MatC& om = get_o(ic);
            int e = 0;
            jm::joint_matrix_apply(sg, om, [&](float& x) { x *= s_sg[248 + (e++)]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, om,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, om, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// Dense GQA XMX FlashAttention prefill (HD = 256, M >= 32). KVMODE = 0 reads k_f16/v_f16 exactly as before
// Wave-8E; KVMODE = 1 reads the q8_0 cache (k_q8/k_sc/v_q8/v_sc); KVMODE = 2 reads K q8_0 and V 4-bit.
// Same kernel family choice for all: FA2 (8 heads/WG) when gqa == 8, else the 2-head XMX kernel.
template <int KVMODE>
inline void launch_gqa_flash_attn_256_xmx(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    (void)k_f16; (void)v_f16; (void)k_q8; (void)k_sc; (void)v_q8; (void)v_sc;
    constexpr bool Q8_KV = (KVMODE != 0);
    constexpr int KVV = (KVMODE == 0) ? B70_KV_Q8 : b70_kv_mode<KVMODE>::v;
    const int gqa_ratio = n_heads / n_kv_heads;
    static const bool use_fa2 = env_flag("B70_FA2_XMX", true);
    if constexpr (KVV == B70_KV_Q8) {
    if (use_fa2 && M >= 32 && (gqa_ratio == 8) && (n_heads % 8) == 0) {
        using KType = GqaFlashAttn256Fa2Kernel<Q8_KV, KVV>;
        const int n_h_groups = n_heads / KType::H_WG;
        const int n_q_blocks = (M + KType::BQ - 1) / KType::BQ;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> q_slm(KType::NSG * KType::BQ * KType::HD, h);
            sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
            sycl::local_accessor<float, 1>      s_slm(KType::NSG * KType::BQ * KType::BK, h);
            sycl::local_accessor<sycl::half, 1> p_slm(KType::NSG * KType::BQ * KType::BK, h);
            const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(n_h_groups),
                                                      static_cast<size_t>(n_q_blocks) * KType::NSG * KType::SG),
                                       sycl::range<2>(1, KType::NSG * KType::SG));
            if constexpr (Q8_KV) {
                h.parallel_for(nr, KType{Q, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                         q_slm, kv_slm, s_slm, p_slm});
            } else {
                h.parallel_for(nr, KType{Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                         q_slm, kv_slm, s_slm, p_slm});
            }
        }));
        return;
    }
    }
    using KType = GqaFlashAttn256XmxKernel<Q8_KV, KVV>;
    const int n_h_groups = n_heads / KType::H_WG;
    const int n_q_blocks = (M + KType::BQ - 1) / KType::BQ;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1>      s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::H_WG * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1>      alpha_slm(KType::H_WG * KType::BQ, h);
        sycl::local_accessor<float, 1>      inv_slm(KType::H_WG * KType::BQ, h);
        const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(n_h_groups),
                                                  static_cast<size_t>(n_q_blocks) * KType::NSG * KType::SG),
                                   sycl::range<2>(1, KType::NSG * KType::SG));
        if constexpr (Q8_KV) {
            h.parallel_for(nr, KType{Q, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                     k_sink, v_sink, kv_slm, s_slm, p_slm, alpha_slm, inv_slm});
        } else {
            h.parallel_for(nr, KType{Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                     kv_slm, s_slm, p_slm, alpha_slm, inv_slm});
        }
    }));
}

// FP16-KV form (pre-Wave-8E signature).
inline void launch_gqa_flash_attn_256_xmx(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale
) {
    launch_gqa_flash_attn_256_xmx<0>(q, Q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                     out, M, pos0, n_heads, n_kv_heads, scale);
}

// -----------------------------------------------------------------------------
// High-Occupancy GQA-8 / GQA-4 L1-Shared Split-K FlashDecoding for HD=256 (FP16 & Q8_0 KV)
// - 8 GQA query heads/WG on 1x/2x (gqa%8==0) or 4 GQA heads/WG on 4x (gqa%4==0) share the EXACT same kvh
//   in Xe2 L1 cache -> theoretical minimum 1x L2/VRAM K+V traffic!
// - ZERO SLM, ZERO workgroup barriers, 128-bit coalesced half8 / 64-bit int8x8 loads -> 0 B spill / 0 B private!
// - V vector loads overlapped ahead of reduce_over_group + exp; 0-ULP exact uniform `score > max_s` cuts exp()
//   and accumulator muls in HALF (1 exp/token instead of 2)!
// - Dynamic Split-K across kv_len fills all 40 Xe2 cores on 1x (H=16), 2x (H=8), AND 4x TP=4 (H=4)!
// - When n_splits == 1, writes directly to `out` in ONE single kernel launch.
// -----------------------------------------------------------------------------
// fd256_block_size (the split size, a pure function of seq_len) is defined in the host-safe section above.

// Wave-8I TREE = true (DDTree verify): row m sits at logical position pos0 + depth(m) (its split grid is the one a
// serial decode at that position uses) and a key at logical position t >= pos0 is read from the physical slot of
// m's ancestor at depth t - pos0. Same per-key arithmetic, same split boundaries -> 0 ULP vs serial decode.
template <int KVK, int KVV, int NSG, bool TREE = false>
struct GqaFlashDecode256SplitKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;      // [M * n_heads * n_splits * HD] when n_splits > 1, else unused
    float* part_ms;     // [M * n_heads * n_splits * 2]  when n_splits > 1, else unused
    float* out;         // [M * n_heads * HD]            used directly when n_splits == 1
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits;
    float scale;
    DdTreePlan tree{};
    const uint16_t* k_sink;
    const uint16_t* v_sink;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h8  = sycl::vec<sycl::half, 8>;
        using i88 = sycl::vec<int8_t, 8>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        const int sp    = wg_id % n_splits;
        const int tmp   = wg_id / n_splits;
        const int h_grp = tmp % n_h_groups;
        const int m     = tmp / n_h_groups;

        const int qh  = h_grp * NSG + sg_id;
        const int kvh = qh / gqa_ratio;
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;
        int row_off = m;
        [[maybe_unused]] uint32_t anc_m = 0u;
        if constexpr (TREE) {
            row_off = ddt_depth(tree, m);
            anc_m = ddt_anc(tree, m);
        }
        const int seq_len = pos0 + row_off + 1;

        const int blk  = (n_splits == 1) ? seq_len : fd256_block_size(seq_len);
        const int t_lo = sp * blk;
        const int t_hi = (t_lo + blk < seq_len) ? (t_lo + blk) : seq_len;

        const size_t head_idx = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        if (t_lo >= t_hi && n_splits > 1) {
            if (lane == 0) {
                const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
                part_ms[sp_idx * 2 + 0] = -1e38f;
                part_ms[sp_idx * 2 + 1] = 0.0f;
            }
            return;
        }
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;

        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);

        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;

        const int blk0 = lane >> 2;
        const int blk1 = 4 + (lane >> 2);

        // Exact BF16 attention sinks for the first 4 keys run outside the hot key loop so the
        // dense decode/tree/wide inner loop has no per-token sink branch.
        if constexpr (KVV == B70_KV_Q4) {
            if (k_sink && v_sink) {
                const int t_sink_hi = (t_hi < B70_KV_SINK_POS) ? t_hi : B70_KV_SINK_POS;
                for (int t = t_lo; t < t_sink_hi; ++t) {
                    const float dot =
                        q0[0] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 0) +
                        q0[1] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 1) +
                        q0[2] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 2) +
                        q0[3] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 3) +
                        q1[0] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 4) +
                        q1[1] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 5) +
                        q1[2] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 6) +
                        q1[3] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d0 + 7) +
                        q2[0] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 0) +
                        q2[1] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 1) +
                        q2[2] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 2) +
                        q2[3] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 3) +
                        q3[0] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 4) +
                        q3[1] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 5) +
                        q3[2] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 6) +
                        q3[3] * b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d1 + 7);
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                    if (score > max_s) {
                        const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                        sum_e = sum_e * alpha + 1.0f;
                        max_s = score;
                        #define SINK_V_ACC(field, idx, dd) \
                            (field)[idx] = (field)[idx] * alpha + b70_kv_sink_read(v_sink, 0, t, kvh, n_kv_heads, (dd))
                        SINK_V_ACC(a0, 0, d0 + 0); SINK_V_ACC(a0, 1, d0 + 1); SINK_V_ACC(a0, 2, d0 + 2); SINK_V_ACC(a0, 3, d0 + 3);
                        SINK_V_ACC(a1, 0, d0 + 4); SINK_V_ACC(a1, 1, d0 + 5); SINK_V_ACC(a1, 2, d0 + 6); SINK_V_ACC(a1, 3, d0 + 7);
                        SINK_V_ACC(a2, 0, d1 + 0); SINK_V_ACC(a2, 1, d1 + 1); SINK_V_ACC(a2, 2, d1 + 2); SINK_V_ACC(a2, 3, d1 + 3);
                        SINK_V_ACC(a3, 0, d1 + 4); SINK_V_ACC(a3, 1, d1 + 5); SINK_V_ACC(a3, 2, d1 + 6); SINK_V_ACC(a3, 3, d1 + 7);
                        #undef SINK_V_ACC
                    } else {
                        const float beta = sycl::exp(score - max_s);
                        sum_e += beta;
                        #define SINK_V_ADD(field, idx, dd) \
                            (field)[idx] += beta * b70_kv_sink_read(v_sink, 0, t, kvh, n_kv_heads, (dd))
                        SINK_V_ADD(a0, 0, d0 + 0); SINK_V_ADD(a0, 1, d0 + 1); SINK_V_ADD(a0, 2, d0 + 2); SINK_V_ADD(a0, 3, d0 + 3);
                        SINK_V_ADD(a1, 0, d0 + 4); SINK_V_ADD(a1, 1, d0 + 5); SINK_V_ADD(a1, 2, d0 + 6); SINK_V_ADD(a1, 3, d0 + 7);
                        SINK_V_ADD(a2, 0, d1 + 0); SINK_V_ADD(a2, 1, d1 + 1); SINK_V_ADD(a2, 2, d1 + 2); SINK_V_ADD(a2, 3, d1 + 3);
                        SINK_V_ADD(a3, 0, d1 + 4); SINK_V_ADD(a3, 1, d1 + 5); SINK_V_ADD(a3, 2, d1 + 6); SINK_V_ADD(a3, 3, d1 + 7);
                        #undef SINK_V_ADD
                    }
                }
            }
        }
        int t_main_lo = t_lo;
        if constexpr (KVV == B70_KV_Q4) {
            if (k_sink && v_sink && t_lo < B70_KV_SINK_POS)
                t_main_lo = (t_hi < B70_KV_SINK_POS) ? t_hi : B70_KV_SINK_POS;
        }
        for (int t = t_main_lo; t < t_hi; ++t) {
            size_t tg = static_cast<size_t>(t);
            if constexpr (TREE) {
                if (t >= pos0) tg = static_cast<size_t>(pos0 + ddt_anc_at_depth(anc_m, t - pos0));
            }
            const size_t kv_off = tg * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            if constexpr (KVK == B70_KV_F16 && KVV == B70_KV_F16) {
                const sycl::half* kp = k_f16 + kv_off;
                const h8 k0 = *reinterpret_cast<const h8*>(kp + d0);
                const h8 k1 = *reinterpret_cast<const h8*>(kp + d1);
                const float dot =
                    (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                     q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                    (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                     q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                    (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                     q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                    (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                     q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));

                // Issue V loads BEFORE reduce_over_group + exp() to hide memory latency!
                const sycl::half* vp = v_f16 + kv_off;
                const h8 v0 = *reinterpret_cast<const h8*>(vp + d0);
                const h8 v1 = *reinterpret_cast<const h8*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                // Uniform across all 16 lanes: 0-ULP exact 1-exp fast path!
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + static_cast<float>(v0[0]);
                    a0[1] = a0[1] * alpha + static_cast<float>(v0[1]);
                    a0[2] = a0[2] * alpha + static_cast<float>(v0[2]);
                    a0[3] = a0[3] * alpha + static_cast<float>(v0[3]);
                    a1[0] = a1[0] * alpha + static_cast<float>(v0[4]);
                    a1[1] = a1[1] * alpha + static_cast<float>(v0[5]);
                    a1[2] = a1[2] * alpha + static_cast<float>(v0[6]);
                    a1[3] = a1[3] * alpha + static_cast<float>(v0[7]);
                    a2[0] = a2[0] * alpha + static_cast<float>(v1[0]);
                    a2[1] = a2[1] * alpha + static_cast<float>(v1[1]);
                    a2[2] = a2[2] * alpha + static_cast<float>(v1[2]);
                    a2[3] = a2[3] * alpha + static_cast<float>(v1[3]);
                    a3[0] = a3[0] * alpha + static_cast<float>(v1[4]);
                    a3[1] = a3[1] * alpha + static_cast<float>(v1[5]);
                    a3[2] = a3[2] * alpha + static_cast<float>(v1[6]);
                    a3[3] = a3[3] * alpha + static_cast<float>(v1[7]);
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * static_cast<float>(v0[0]);
                    a0[1] += beta * static_cast<float>(v0[1]);
                    a0[2] += beta * static_cast<float>(v0[2]);
                    a0[3] += beta * static_cast<float>(v0[3]);
                    a1[0] += beta * static_cast<float>(v0[4]);
                    a1[1] += beta * static_cast<float>(v0[5]);
                    a1[2] += beta * static_cast<float>(v0[6]);
                    a1[3] += beta * static_cast<float>(v0[7]);
                    a2[0] += beta * static_cast<float>(v1[0]);
                    a2[1] += beta * static_cast<float>(v1[1]);
                    a2[2] += beta * static_cast<float>(v1[2]);
                    a2[3] += beta * static_cast<float>(v1[3]);
                    a3[0] += beta * static_cast<float>(v1[4]);
                    a3[1] += beta * static_cast<float>(v1[5]);
                    a3[2] += beta * static_cast<float>(v1[6]);
                    a3[3] += beta * static_cast<float>(v1[7]);
                }
            } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q8) {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float ks0 = static_cast<float>(ksp[blk0]);
                const float ks1 = static_cast<float>(ksp[blk1]);
                const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                const float dot =
                    (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                     q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                    (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                     q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                    (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                     q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                    (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                     q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));

                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float vs0 = static_cast<float>(vsp[blk0]);
                const float vs1 = static_cast<float>(vsp[blk1]);
                const i88 v0 = *reinterpret_cast<const i88*>(vp + d0);
                const i88 v1 = *reinterpret_cast<const i88*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + (vs0 * static_cast<float>(v0[0]));
                    a0[1] = a0[1] * alpha + (vs0 * static_cast<float>(v0[1]));
                    a0[2] = a0[2] * alpha + (vs0 * static_cast<float>(v0[2]));
                    a0[3] = a0[3] * alpha + (vs0 * static_cast<float>(v0[3]));
                    a1[0] = a1[0] * alpha + (vs0 * static_cast<float>(v0[4]));
                    a1[1] = a1[1] * alpha + (vs0 * static_cast<float>(v0[5]));
                    a1[2] = a1[2] * alpha + (vs0 * static_cast<float>(v0[6]));
                    a1[3] = a1[3] * alpha + (vs0 * static_cast<float>(v0[7]));
                    a2[0] = a2[0] * alpha + (vs1 * static_cast<float>(v1[0]));
                    a2[1] = a2[1] * alpha + (vs1 * static_cast<float>(v1[1]));
                    a2[2] = a2[2] * alpha + (vs1 * static_cast<float>(v1[2]));
                    a2[3] = a2[3] * alpha + (vs1 * static_cast<float>(v1[3]));
                    a3[0] = a3[0] * alpha + (vs1 * static_cast<float>(v1[4]));
                    a3[1] = a3[1] * alpha + (vs1 * static_cast<float>(v1[5]));
                    a3[2] = a3[2] * alpha + (vs1 * static_cast<float>(v1[6]));
                    a3[3] = a3[3] * alpha + (vs1 * static_cast<float>(v1[7]));
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * (vs0 * static_cast<float>(v0[0]));
                    a0[1] += beta * (vs0 * static_cast<float>(v0[1]));
                    a0[2] += beta * (vs0 * static_cast<float>(v0[2]));
                    a0[3] += beta * (vs0 * static_cast<float>(v0[3]));
                    a1[0] += beta * (vs0 * static_cast<float>(v0[4]));
                    a1[1] += beta * (vs0 * static_cast<float>(v0[5]));
                    a1[2] += beta * (vs0 * static_cast<float>(v0[6]));
                    a1[3] += beta * (vs0 * static_cast<float>(v0[7]));
                    a2[0] += beta * (vs1 * static_cast<float>(v1[0]));
                    a2[1] += beta * (vs1 * static_cast<float>(v1[1]));
                    a2[2] += beta * (vs1 * static_cast<float>(v1[2]));
                    a2[3] += beta * (vs1 * static_cast<float>(v1[3]));
                    a3[0] += beta * (vs1 * static_cast<float>(v1[4]));
                    a3[1] += beta * (vs1 * static_cast<float>(v1[5]));
                    a3[2] += beta * (vs1 * static_cast<float>(v1[6]));
                    a3[3] += beta * (vs1 * static_cast<float>(v1[7]));
                }
            } else {
                // Mixed / 4-bit cache: K and V each read with their own codec. q4v keeps K q8_0, so the
                // K dot stays on the direct int8x8 path and only V goes through the 4-bit reader.
                float dot;
                if constexpr (KVK == B70_KV_Q8) {
                    const int8_t* kp = k_q8 + kv_off;
                    const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                    const float ks0 = static_cast<float>(ksp[blk0]);
                    const float ks1 = static_cast<float>(ksp[blk1]);
                    const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                    const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                    dot =
                        (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                         q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                        (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                         q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                        (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                         q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                        (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                         q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));
                } else {
                    const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                    f4 k0a, k0b, k1a, k1b;
                    b70_kv_row8<KVK>(k_q8, kv_off, ksp, blk0, d0, k0a, k0b);
                    b70_kv_row8<KVK>(k_q8, kv_off, ksp, blk1, d1, k1a, k1b);
                    dot =
                        (q0[0] * k0a[0] + q0[1] * k0a[1] + q0[2] * k0a[2] + q0[3] * k0a[3]) +
                        (q1[0] * k0b[0] + q1[1] * k0b[1] + q1[2] * k0b[2] + q1[3] * k0b[3]) +
                        (q2[0] * k1a[0] + q2[1] * k1a[1] + q2[2] * k1a[2] + q2[3] * k1a[3]) +
                        (q3[0] * k1b[0] + q3[1] * k1b[1] + q3[2] * k1b[2] + q3[3] * k1b[3]);
                }

                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                f4 v0a, v0b, v1a, v1b;
                b70_kv_row8<KVV>(v_q8, kv_off, vsp, blk0, d0, v0a, v0b);
                b70_kv_row8<KVV>(v_q8, kv_off, vsp, blk1, d1, v1a, v1b);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0 = a0 * alpha + v0a;
                    a1 = a1 * alpha + v0b;
                    a2 = a2 * alpha + v1a;
                    a3 = a3 * alpha + v1b;
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0 += v0a * beta;
                    a1 += v0b * beta;
                    a2 += v1a * beta;
                    a3 += v1b * beta;
                }
            }
        }

        if (n_splits == 1) {
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* optr = out + head_idx * HD;
            if constexpr (KVV == B70_KV_Q4) {
                const f4 o0 = a0 * inv, o1 = a1 * inv, o2 = a2 * inv, o3 = a3 * inv;
                float x[16];
                for (int i = 0; i < 4; ++i) {
                    x[i] = o0[i]; x[4 + i] = o1[i]; x[8 + i] = o2[i]; x[12 + i] = o3[i];
                }
                b70_kv_fwht256_sg(sg, lane, x);
                *reinterpret_cast<f4*>(optr + d0)     = f4(x[0], x[1], x[2], x[3]);
                *reinterpret_cast<f4*>(optr + d0 + 4) = f4(x[4], x[5], x[6], x[7]);
                *reinterpret_cast<f4*>(optr + d1)     = f4(x[8], x[9], x[10], x[11]);
                *reinterpret_cast<f4*>(optr + d1 + 4) = f4(x[12], x[13], x[14], x[15]);
            } else {
                *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
                *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
                *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
                *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
            }
        } else {
            const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
            float* pptr = part_o + sp_idx * HD;
            *reinterpret_cast<f4*>(pptr + d0)     = a0;
            *reinterpret_cast<f4*>(pptr + d0 + 4) = a1;
            *reinterpret_cast<f4*>(pptr + d1)     = a2;
            *reinterpret_cast<f4*>(pptr + d1 + 4) = a3;
            if (lane == 0) {
                part_ms[sp_idx * 2 + 0] = max_s;
                part_ms[sp_idx * 2 + 1] = sum_e;
            }
        }
    }
};

// Shared-KV decode tile: one WG per (m, split, kv-head), NSG subgroups = the NSG Q-heads of that
// kv-head. The split-K grid, split boundaries and key order are those of
// GqaFlashDecode256SplitKernel; only WHERE the K/V row comes from changes: the WG stages BK rows
// into fp32 SLM ONCE (q8_0 dequantised with the same per-32-block scale product, f16 converted)
// and the NSG subgroups reuse it. The hot-loop arithmetic is the exact expression of the prod
// kernel (same lane dot reassociation, same V accumulate, same `score > max_s` online softmax),
// so the result is bit-identical. B70_GQA_DECODE_TILED=1 selects it (GQA ratio from the args).
template <int KVK, int KVV, int NSG, bool TREE = false>
struct GqaFlashDecode256SplitKTiledKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;
    static constexpr int BK = 16;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;
    float* part_ms;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits;
    float scale;
    DdTreePlan tree{};
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    sycl::local_accessor<float, 1> k_slm; // BK * HD fp32
    sycl::local_accessor<float, 1> v_slm; // BK * HD fp32

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h4  = sycl::vec<sycl::half, 4>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;

        const int sp    = wg_id % n_splits;
        const int tmp   = wg_id / n_splits;
        const int h_grp = tmp % n_h_groups;
        const int m     = tmp / n_h_groups;

        const int qh  = h_grp * NSG + sg_id;
        // The launcher only takes this kernel when NSG divides gqa_ratio, so all NSG Q-heads of the
        // WG share the same kv-head and the tile is valid for every subgroup.
        const int kvh = (h_grp * NSG) / gqa_ratio;
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;
        int row_off = m;
        [[maybe_unused]] uint32_t anc_m = 0u;
        if constexpr (TREE) {
            row_off = ddt_depth(tree, m);
            anc_m = ddt_anc(tree, m);
        }
        const int seq_len = pos0 + row_off + 1;

        const int blk  = (n_splits == 1) ? seq_len : fd256_block_size(seq_len);
        const int t_lo = sp * blk;
        const int t_hi = (t_lo + blk < seq_len) ? (t_lo + blk) : seq_len;

        const size_t head_idx = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        if (t_lo >= t_hi && n_splits > 1) {
            if (lane == 0) {
                const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
                part_ms[sp_idx * 2 + 0] = -1e38f;
                part_ms[sp_idx * 2 + 1] = 0.0f;
            }
            return;
        }
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;

        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);

        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;

        for (int base = t_lo; base < t_hi; base += BK) {
            const int cnt = (base + BK <= t_hi) ? BK : (t_hi - base);
            // Cooperative staging of cnt K and V rows: one thread per (row, 32-element block) for
            // q8_0 (the per-32 scale is applied once), one per (row, half4) for f16. The stored
            // float is exactly the value the prod kernel forms per element, so the consumers below
            // keep their arithmetic unchanged.
            if constexpr (KVK != B70_KV_F16 && KVV != B70_KV_F16) {
                constexpr int BLK32 = HD / 32; // 8
                for (int e = tid; e < cnt * BLK32; e += NSG * SG) {
                    const int j = e / BLK32;
                    const int d = (e % BLK32) * 32;
                    const int tlog = base + j;
                    float* ko = &k_slm[j * HD + d];
                    float* vo = &v_slm[j * HD + d];
                    if constexpr (KVV == B70_KV_Q4) {
                        if (k_sink && v_sink && tlog >= 0 && tlog < B70_KV_SINK_POS) {
                            for (int i = 0; i < 32; ++i) {
                                ko[i] = b70_kv_sink_read(k_sink, 0, tlog, kvh, n_kv_heads, d + i);
                                vo[i] = b70_kv_sink_read(v_sink, 0, tlog, kvh, n_kv_heads, d + i);
                            }
                            continue;
                        }
                    }
                    int t = tlog;
                    if constexpr (TREE) {
                        if (t >= pos0) t = pos0 + static_cast<int>(ddt_anc_at_depth(anc_m, t - pos0));
                    }
                    const size_t row = static_cast<size_t>(t) * static_cast<size_t>(kv_dim)
                                     + static_cast<size_t>(kvh) * HD + static_cast<size_t>(d);
                    const size_t sc  = static_cast<size_t>(t) * static_cast<size_t>(kv_blks)
                                     + static_cast<size_t>(kvh) * hd_blks + static_cast<size_t>(d >> 5);
                    b70_kv_block32<KVK>(k_q8, row, static_cast<float>(k_sc[sc]), ko);
                    b70_kv_block32<KVV>(v_q8, row, static_cast<float>(v_sc[sc]), vo);
                }
            } else {
                constexpr int D4 = HD / 4; // 64
                for (int e = tid; e < cnt * D4; e += NSG * SG) {
                    const int j = e / D4;
                    const int d = (e % D4) * 4;
                    int t = base + j;
                    if constexpr (TREE) {
                        if (t >= pos0) t = pos0 + static_cast<int>(ddt_anc_at_depth(anc_m, t - pos0));
                    }
                    const size_t row = static_cast<size_t>(t) * static_cast<size_t>(kv_dim)
                                     + static_cast<size_t>(kvh) * HD + static_cast<size_t>(d);
                    const h4 kx = *reinterpret_cast<const h4*>(k_f16 + row);
                    const h4 vx = *reinterpret_cast<const h4*>(v_f16 + row);
                    *reinterpret_cast<f4*>(&k_slm[j * HD + d]) =
                        f4(static_cast<float>(kx[0]), static_cast<float>(kx[1]),
                           static_cast<float>(kx[2]), static_cast<float>(kx[3]));
                    *reinterpret_cast<f4*>(&v_slm[j * HD + d]) =
                        f4(static_cast<float>(vx[0]), static_cast<float>(vx[1]),
                           static_cast<float>(vx[2]), static_cast<float>(vx[3]));
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            for (int j = 0; j < cnt; ++j) {
                const float* kp = &k_slm[j * HD];
                const float dot =
                    (q0[0] * kp[d0]     + q0[1] * kp[d0 + 1] +
                     q0[2] * kp[d0 + 2] + q0[3] * kp[d0 + 3]) +
                    (q1[0] * kp[d0 + 4] + q1[1] * kp[d0 + 5] +
                     q1[2] * kp[d0 + 6] + q1[3] * kp[d0 + 7]) +
                    (q2[0] * kp[d1]     + q2[1] * kp[d1 + 1] +
                     q2[2] * kp[d1 + 2] + q2[3] * kp[d1 + 3]) +
                    (q3[0] * kp[d1 + 4] + q3[1] * kp[d1 + 5] +
                     q3[2] * kp[d1 + 6] + q3[3] * kp[d1 + 7]);

                const float* vp = &v_slm[j * HD];

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + vp[d0];
                    a0[1] = a0[1] * alpha + vp[d0 + 1];
                    a0[2] = a0[2] * alpha + vp[d0 + 2];
                    a0[3] = a0[3] * alpha + vp[d0 + 3];
                    a1[0] = a1[0] * alpha + vp[d0 + 4];
                    a1[1] = a1[1] * alpha + vp[d0 + 5];
                    a1[2] = a1[2] * alpha + vp[d0 + 6];
                    a1[3] = a1[3] * alpha + vp[d0 + 7];
                    a2[0] = a2[0] * alpha + vp[d1];
                    a2[1] = a2[1] * alpha + vp[d1 + 1];
                    a2[2] = a2[2] * alpha + vp[d1 + 2];
                    a2[3] = a2[3] * alpha + vp[d1 + 3];
                    a3[0] = a3[0] * alpha + vp[d1 + 4];
                    a3[1] = a3[1] * alpha + vp[d1 + 5];
                    a3[2] = a3[2] * alpha + vp[d1 + 6];
                    a3[3] = a3[3] * alpha + vp[d1 + 7];
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * vp[d0];
                    a0[1] += beta * vp[d0 + 1];
                    a0[2] += beta * vp[d0 + 2];
                    a0[3] += beta * vp[d0 + 3];
                    a1[0] += beta * vp[d0 + 4];
                    a1[1] += beta * vp[d0 + 5];
                    a1[2] += beta * vp[d0 + 6];
                    a1[3] += beta * vp[d0 + 7];
                    a2[0] += beta * vp[d1];
                    a2[1] += beta * vp[d1 + 1];
                    a2[2] += beta * vp[d1 + 2];
                    a2[3] += beta * vp[d1 + 3];
                    a3[0] += beta * vp[d1 + 4];
                    a3[1] += beta * vp[d1 + 5];
                    a3[2] += beta * vp[d1 + 6];
                    a3[3] += beta * vp[d1 + 7];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (n_splits == 1) {
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* optr = out + head_idx * HD;
            if constexpr (KVV == B70_KV_Q4) {
                const f4 o0 = a0 * inv, o1 = a1 * inv, o2 = a2 * inv, o3 = a3 * inv;
                float x[16];
                for (int i = 0; i < 4; ++i) {
                    x[i] = o0[i]; x[4 + i] = o1[i]; x[8 + i] = o2[i]; x[12 + i] = o3[i];
                }
                b70_kv_fwht256_sg(sg, lane, x);
                *reinterpret_cast<f4*>(optr + d0)     = f4(x[0], x[1], x[2], x[3]);
                *reinterpret_cast<f4*>(optr + d0 + 4) = f4(x[4], x[5], x[6], x[7]);
                *reinterpret_cast<f4*>(optr + d1)     = f4(x[8], x[9], x[10], x[11]);
                *reinterpret_cast<f4*>(optr + d1 + 4) = f4(x[12], x[13], x[14], x[15]);
            } else {
                *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
                *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
                *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
                *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
            }
        } else {
            const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
            float* pptr = part_o + sp_idx * HD;
            *reinterpret_cast<f4*>(pptr + d0)     = a0;
            *reinterpret_cast<f4*>(pptr + d0 + 4) = a1;
            *reinterpret_cast<f4*>(pptr + d1)     = a2;
            *reinterpret_cast<f4*>(pptr + d1 + 4) = a3;
            if (lane == 0) {
                part_ms[sp_idx * 2 + 0] = max_s;
                part_ms[sp_idx * 2 + 1] = sum_e;
            }
        }
    }
};

template <bool MAX16, bool UNROTATE = false>
struct GqaFlashDecode256ReduceKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* part_o;
    const float* part_ms;
    float* out;
    int n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;
        auto sg = it.get_sub_group();
        const size_t head_idx = static_cast<size_t>(it.get_group(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float* ms_base = part_ms + head_idx * static_cast<size_t>(n_splits) * 2;
        float m0 = -1e38f, se0 = 0.0f;
        if (lane < n_splits) {
            m0  = ms_base[lane * 2 + 0];
            se0 = ms_base[lane * 2 + 1];
        }
        const float lm0 = (se0 > 0.0f) ? m0 : -1e38f;

        float m1 = -1e38f, se1 = 0.0f;
        float g_max = lm0;
        if constexpr (!MAX16) {
            if (lane + 16 < n_splits) {
                m1  = ms_base[(lane + 16) * 2 + 0];
                se1 = ms_base[(lane + 16) * 2 + 1];
            }
            const float lm1 = (se1 > 0.0f) ? m1 : -1e38f;
            if (lm1 > g_max) g_max = lm1;
        }
        g_max = sycl::reduce_over_group(sg, g_max, sycl::maximum<float>());

        const float w0 = (se0 > 0.0f) ? sycl::exp(m0 - g_max) : 0.0f;
        float w1 = 0.0f;
        float my_sum = se0 * w0;
        if constexpr (!MAX16) {
            w1 = (se1 > 0.0f) ? sycl::exp(m1 - g_max) : 0.0f;
            my_sum += se1 * w1;
        }
        const float g_sum = sycl::reduce_over_group(sg, my_sum, sycl::plus<float>());
        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;
        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        const float* po_base = part_o + head_idx * static_cast<size_t>(n_splits) * HD;

        for (int s = 0; s < n_splits; ++s) {
            float ws;
            if constexpr (MAX16) {
                ws = sycl::select_from_group(sg, w0, static_cast<uint32_t>(s));
            } else {
                ws = (s < 16)
                    ? sycl::select_from_group(sg, w0, static_cast<uint32_t>(s))
                    : sycl::select_from_group(sg, w1, static_cast<uint32_t>(s - 16));
            }
            if (ws == 0.0f) continue;
            const float* pp = po_base + static_cast<size_t>(s) * HD;
            a0 += (*reinterpret_cast<const f4*>(pp + d0))     * ws;
            a1 += (*reinterpret_cast<const f4*>(pp + d0 + 4)) * ws;
            a2 += (*reinterpret_cast<const f4*>(pp + d1))     * ws;
            a3 += (*reinterpret_cast<const f4*>(pp + d1 + 4)) * ws;
        }

        float* optr = out + head_idx * HD;
        if constexpr (UNROTATE) {
            const f4 o0 = a0 * inv, o1 = a1 * inv, o2 = a2 * inv, o3 = a3 * inv;
            float x[16];
            for (int i = 0; i < 4; ++i) {
                x[i] = o0[i]; x[4 + i] = o1[i]; x[8 + i] = o2[i]; x[12 + i] = o3[i];
            }
            b70_kv_fwht256_sg(sg, lane, x);
            *reinterpret_cast<f4*>(optr + d0)     = f4(x[0], x[1], x[2], x[3]);
            *reinterpret_cast<f4*>(optr + d0 + 4) = f4(x[4], x[5], x[6], x[7]);
            *reinterpret_cast<f4*>(optr + d1)     = f4(x[8], x[9], x[10], x[11]);
            *reinterpret_cast<f4*>(optr + d1 + 4) = f4(x[12], x[13], x[14], x[15]);
        } else {
            *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
            *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
            *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
            *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
        }
    }
};

template <int KVK, int KVV, int NSG, bool TREE = false>
inline void launch_gqa_flash_decode_256_nsg(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int M, int pos0, int n_heads, int n_kv_heads, float scale,
    [[maybe_unused]] DdTreePlan tree = DdTreePlan{},
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    using SplitK = GqaFlashDecode256SplitKernel<KVK, KVV, NSG, TREE>;

    const int gqa_ratio  = n_heads / n_kv_heads;
    const int n_h_groups = n_heads / NSG;
    const int base_wgs   = M * n_h_groups;

    // Compute exact M-invariant grid n_splits = max_m ceil(seq_len(m) / fd256_block_size(seq_len(m)))
    int n_splits = 1;
    for (int m = 0; m < M; ++m) {
        int row_off = m;
        if constexpr (TREE) row_off = ddt_depth(tree, m);
        const int sl = pos0 + row_off + 1;
        const int b  = fd256_block_size(sl);
        const int sp = (sl + b - 1) / b;
        if (sp > n_splits) n_splits = sp;
    }
    if (n_splits > 32) n_splits = 32;

    if (n_splits > 1) {
        const size_t need = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(n_splits) * (256u + 2u);
        if (split_scratch == nullptr || split_scratch_floats < need) {
            n_splits = 1;
        }
    }

    const size_t part_o_floats = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(n_splits) * 256u;
    float* part_o  = (n_splits > 1) ? split_scratch : nullptr;
    float* part_ms = (n_splits > 1) ? (split_scratch + part_o_floats) : nullptr;

    const size_t total_wgs = static_cast<size_t>(base_wgs) * static_cast<size_t>(n_splits);
    constexpr size_t WG_SZ = static_cast<size_t>(NSG) * static_cast<size_t>(SplitK::SG);
    // One shared K/V tile per WG: valid only when every Q-head of the WG maps to the same kv-head,
    // i.e. NSG divides the GQA ratio (8 divides 8/16, 4 divides 4/12/20...). Other ratios keep the
    // per-subgroup-read split-K kernel.
    static const bool tiled_kv = env_flag("B70_GQA_DECODE_TILED", false);
    if (tiled_kv && (gqa_ratio % NSG) == 0) {
        using Tiled = GqaFlashDecode256SplitKTiledKernel<KVK, KVV, NSG, TREE>;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> k_slm(Tiled::BK * Tiled::HD, h);
            sycl::local_accessor<float, 1> v_slm(Tiled::BK * Tiled::HD, h);
            h.parallel_for(
                sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
                Tiled{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, part_o, part_ms, out,
                      M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits, scale, tree,
                      k_sink, v_sink, k_slm, v_slm}
            );
        }));
    } else {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
            SplitK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, part_o, part_ms, out,
                   M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits, scale, tree,
                   k_sink, v_sink}
        ));
    }
    if (n_splits > 1) {
        const size_t red_wgs = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
        constexpr bool kUnrotate = (KVK == B70_KV_Q8 && KVV == B70_KV_Q4);
        if (n_splits <= 16) {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(red_wgs * 16u, 16u),
                GqaFlashDecode256ReduceKernel<true, kUnrotate>{part_o, part_ms, out, n_splits}
            ));
        } else {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(red_wgs * 16u, 16u),
                GqaFlashDecode256ReduceKernel<false, kUnrotate>{part_o, part_ms, out, n_splits}
            ));
        }
    }
}

template <int KVK, int KVV>
inline bool launch_gqa_flash_decode_256(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int M, int pos0, int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    static const bool use_gqa8 = env_flag("B70_FD_GQA8", true);
    const int gqa_ratio = n_heads / n_kv_heads;
    if (use_gqa8 && (gqa_ratio % 8) == 0) {
        launch_gqa_flash_decode_256_nsg<KVK, KVV, 8>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale, DdTreePlan{}, k_sink, v_sink);
    } else {
        launch_gqa_flash_decode_256_nsg<KVK, KVV, 4>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale, DdTreePlan{}, k_sink, v_sink);
    }
    return (KVK == B70_KV_Q8 && KVV == B70_KV_Q4);
}

// Wave-8I DDTree verify twin of launch_gqa_flash_decode_256 (same GQA-8 / GQA-4 family choice as serial decode).
// usable() tells the engine whether serial M=1 decode takes the flash-decode family for this geometry (otherwise
// the tree would not reproduce its bits and the step stays a chain).
inline bool gqa_flash_decode_256_tree_usable(int n_heads, int n_kv_heads, int head_dim, bool have_split_scratch) {
    static const bool use_flash_dec = env_flag("B70_FLASH_DECODE", true);
    return use_flash_dec && head_dim == 256 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 &&
           ((n_heads / n_kv_heads) % 4) == 0 && have_split_scratch;
}

template <int KVK, int KVV>
inline bool launch_gqa_flash_decode_256_tree(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int pos0, int n_heads, int n_kv_heads, float scale, const DdTreePlan& tree,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    if (tree.n < 2 || tree.n > kDdTreeRows || split_scratch == nullptr ||
        !gqa_flash_decode_256_tree_usable(n_heads, n_kv_heads, 256, true))
        throw std::invalid_argument("launch_gqa_flash_decode_256_tree: invalid tree launch");
    static const bool use_gqa8 = env_flag("B70_FD_GQA8", true);
    const int gqa_ratio = n_heads / n_kv_heads;
    if (use_gqa8 && (gqa_ratio % 8) == 0) {
        launch_gqa_flash_decode_256_nsg<KVK, KVV, 8, true>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, tree.n, pos0, n_heads, n_kv_heads, scale, tree, k_sink, v_sink);
    } else {
        launch_gqa_flash_decode_256_nsg<KVK, KVV, 4, true>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, tree.n, pos0, n_heads, n_kv_heads, scale, tree, k_sink, v_sink);
    }
    return (KVK == B70_KV_Q8 && KVV == B70_KV_Q4);
}

template <int KVMODE>
inline bool launch_gqa_attn_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0,
    float* split_scratch = nullptr, size_t split_scratch_floats = 0,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    constexpr int KVK = b70_kv_mode<KVMODE>::k;
    constexpr int KVV = b70_kv_mode<KVMODE>::v;
    if constexpr (KVMODE == 0) {
        static const bool use_fa_xmx = env_flag("B70_FA_XMX", true);
        if (use_fa_xmx && M >= 32 && head_dim == 256 && swa_window == 0 &&
            (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 2) == 0) {
            launch_gqa_flash_attn_256_xmx(q, Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, scale);
            return false;
        }
    } else {
        // Wave-8E: quantised KV prefill on the same XMX FlashAttention family (dequantised while staging the
        // K/V tiles in SLM) instead of the SIMD split-K path. B70_FA_XMX_Q8=0 restores the old route.
        static const bool use_fa_xmx_q8 = env_flag("B70_FA_XMX", true) && env_flag("B70_FA_XMX_Q8", true);
        if (use_fa_xmx_q8 && M >= 32 && head_dim == 256 && swa_window == 0 &&
            (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 2) == 0) {
            launch_gqa_flash_attn_256_xmx<KVMODE>(q, Q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                                 out, M, pos0, n_heads, n_kv_heads, scale, k_sink, v_sink);
            return false;
        }
    }
    static const bool use_flash_dec = env_flag("B70_FLASH_DECODE", true);
    if (use_flash_dec && head_dim == 256 && swa_window == 0 &&
        (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 4) == 0 &&
        (split_scratch != nullptr || M * (n_heads / 4) >= 32)) {
        return launch_gqa_flash_decode_256<KVK, KVV>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale, k_sink, v_sink);
    }
    if (head_dim > 256)
        launch_gqa_attn_kernel<KVK, KVV, 8, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window, k_sink, v_sink);
    else
        launch_gqa_attn_kernel<KVK, KVV, 16, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window, k_sink, v_sink);
    return false;
}

template <int KVMODE>
inline void launch_gqa_attn_wide_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    constexpr int KVK = b70_kv_mode<KVMODE>::k;
    constexpr int KVV = b70_kv_mode<KVMODE>::v;
    if (head_dim > 256)
        launch_gqa_attn_kernel<KVK, KVV, 8, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window, k_sink, v_sink);
    else
        launch_gqa_attn_kernel<KVK, KVV, 16, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window, k_sink, v_sink);
}

// -----------------------------------------------------------------------------
// Deterministic GPU MoE Router (handles up to 512 experts, top_k <= 16)
// Exact IEEE tie-break matching moe_route_cpu_ref & inkling2/src/moe_route_opt.hpp!
// -----------------------------------------------------------------------------
// Zero-barrier ESIMD 256-expert Softmax + Deterministic Top-K (1 thread/token, grf_size<128>, 0 B spill!)
struct MoeRoute256EsimdKernel {
    const float* logits;
    int32_t* out_ids;
    float* out_wts;
    int M, top_k;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int m = static_cast<int>(it.get_global_id(0));
        if (m >= M) return;
        const float* lm = logits + static_cast<size_t>(m) * 256u;

        es::simd<float, 64> v0 = es::block_load<float, 64>(lm +   0, al);
        es::simd<float, 64> v1 = es::block_load<float, 64>(lm +  64, al);
        es::simd<float, 64> v2 = es::block_load<float, 64>(lm + 128, al);
        es::simd<float, 64> v3 = es::block_load<float, 64>(lm + 192, al);

        const float gmax = es::hmax<float>(es::max<float>(es::max<float>(v0, v1), es::max<float>(v2, v3)));
        v0 = es::exp(v0 - gmax); v1 = es::exp(v1 - gmax);
        v2 = es::exp(v2 - gmax); v3 = es::exp(v3 - gmax);
        const float gsum = es::reduce<float>(v0 + v1 + v2 + v3, std::plus<>{});
        const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;

        es::simd<int32_t, 64> idx0(0, 1), idx1(64, 1), idx2(128, 1), idx3(192, 1);
        int32_t pick_e[16];
        float   pick_w[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float m0 = es::hmax<float>(v0), m1 = es::hmax<float>(v1);
            const float m2 = es::hmax<float>(v2), m3 = es::hmax<float>(v3);
            float gm = m0; if (m1 > gm) gm = m1; if (m2 > gm) gm = m2; if (m3 > gm) gm = m3;
            int32_t we = 256;
            if (m0 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx0, v0 == gm); we = es::hmin<int32_t>(c); v0.merge(-1e38f, idx0 == we);
            } else if (m1 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx1, v1 == gm); we = es::hmin<int32_t>(c); v1.merge(-1e38f, idx1 == we);
            } else if (m2 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx2, v2 == gm); we = es::hmin<int32_t>(c); v2.merge(-1e38f, idx2 == we);
            } else {
                es::simd<int32_t, 64> c = 256; c.merge(idx3, v3 == gm); we = es::hmin<int32_t>(c); v3.merge(-1e38f, idx3 == we);
            }
            pick_e[k] = we; pick_w[k] = gm; wsum += gm;
        }
        const float inv_w = 1.0f / (wsum + 1e-20f);
        int32_t* oid = out_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        float* owt   = out_wts + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        for (int k = 0; k < top_k; ++k) { oid[k] = pick_e[k]; owt[k] = pick_w[k] * inv_w; }
    }
};

inline void launch_moe_route(
    sycl::queue& q,
    const float* logits,           // [M, n_experts]
    int M, int n_experts, int top_k,
    bool use_sigmoid,
    bool norm_topk,
    const float* per_expert_scale, // optional [n_experts] (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,              // [M, top_k]
    float* out_wts                 // [M, top_k]
) {
    constexpr int SG = 16;
    constexpr int MAX_PER_LANE = 32; // supports up to 512 experts
    if (n_experts <= 0 || n_experts > SG * MAX_PER_LANE || top_k <= 0 || top_k > 16 || top_k > n_experts) {
        throw std::runtime_error("launch_moe_route: unsupported n_experts=" + std::to_string(n_experts) +
                                 " top_k=" + std::to_string(top_k));
    }
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    if (use_esimd && M >= 128 && n_experts == 256 && !use_sigmoid && norm_topk && per_expert_scale == nullptr &&
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        const size_t wg = (M >= 16) ? 16u : 1u;
        const size_t glob = ((static_cast<size_t>(M) + wg - 1u) / wg) * wg;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(glob, wg),
            MoeRoute256EsimdKernel{logits, out_ids, out_wts, M, top_k}
        ));
        return;
    }
    if (n_experts <= 256) {
        // High-parallelism 1-expert-per-thread path (16 SGs = 256 threads/WG, 0 arrays, 16x parallel exp!)
        constexpr int NSG = 16;
        constexpr int WG = NSG * SG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG, h);
            sycl::local_accessor<int32_t, 1> win_e_slm(1, h);
            sycl::local_accessor<int32_t, 1> pick_e(16, h);
            sycl::local_accessor<float, 1> pick_w(16, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int m     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int e     = sg_id * SG + lane;
                    const float* lm = logits + static_cast<size_t>(m) * n_experts;

                    bool active = (e < n_experts);
                    float v = active ? lm[e] : -1e38f;
                    float prob = -1e38f;

                    if (use_sigmoid) {
                        prob = active ? (1.0f / (1.0f + sycl::exp(-v))) : -1e38f;
                    } else {
                        float sg_mx = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        if (lane == 0) smax[sg_id] = sg_mx;
                        it.barrier(sycl::access::fence_space::local_space);
                        float gmax = sycl::reduce_over_group(sg, smax[lane], sycl::maximum<float>());

                        float ex = active ? sycl::exp(v - gmax) : 0.0f;
                        float sg_sm = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
                        if (lane == 0) smax[sg_id] = sg_sm;
                        it.barrier(sycl::access::fence_space::local_space);
                        float gsum = sycl::reduce_over_group(sg, smax[lane], sycl::plus<float>());
                        float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                        prob = active ? (ex * inv) : -1e38f;
                    }

                    float cur_v = prob;
                    float wsum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        float sg_m = sycl::reduce_over_group(sg, cur_v, sycl::maximum<float>());
                        int32_t cand = (active && cur_v == sg_m) ? e : n_experts;
                        int32_t sg_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                        if (lane == 0) { smax[sg_id] = sg_m; sidx[sg_id] = sg_e; }
                        it.barrier(sycl::access::fence_space::local_space);

                        if (sg_id == 0) {
                            float sv = smax[lane];
                            int32_t se = sidx[lane];
                            float gm = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                            int32_t gc = (sv == gm) ? se : n_experts;
                            int32_t we = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                            if (lane == 0) {
                                win_e_slm[0] = we;
                                pick_e[k] = we;
                                pick_w[k] = gm;
                                wsum += gm;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        if (e == win_e_slm[0]) cur_v = -1e38f;
                    }

                    if (sg_id == 0 && lane == 0) {
                        float inv_w = norm_topk ? (1.0f / (wsum + 1e-20f)) : 1.0f;
                        int32_t* oid = out_ids + static_cast<size_t>(m) * top_k;
                        float* owt = out_wts + static_cast<size_t>(m) * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            int32_t pe = pick_e[k];
                            oid[k] = pe;
                            float w = pick_w[k] * inv_w;
                            if (per_expert_scale) w *= per_expert_scale[pe];
                            owt[k] = w;
                        }
                    }
                }
            );
        }));
        return;
    }
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(M * SG, SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int m = static_cast<int>(it.get_group(0));
            int lane = static_cast<int>(sg.get_local_linear_id());
            const float* lm = logits + static_cast<size_t>(m) * n_experts;

            float vals[MAX_PER_LANE];
            float probs[MAX_PER_LANE];
            int n_u = (n_experts + SG - 1) / SG;

            float local_max = -1e38f;
            for (int u = 0; u < n_u; ++u) {
                int e = lane + u * SG;
                float v = (e < n_experts) ? lm[e] : -1e38f;
                vals[u] = v;
                if (e < n_experts && v > local_max) local_max = v;
            }

            if (use_sigmoid) {
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (1.0f / (1.0f + sycl::exp(-vals[u]))) : -1e38f;
                    vals[u] = probs[u];
                }
            } else {
                float gmax = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                float lsum = 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    float ex = (e < n_experts) ? sycl::exp(vals[u] - gmax) : 0.0f;
                    probs[u] = ex;
                    lsum += ex;
                }
                float gsum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (probs[u] * inv) : -1e38f;
                    vals[u] = probs[u];
                }
            }

            int32_t picked_e[16];
            float picked_w[16];
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float lm_v = -1e38f;
                int lm_e = n_experts;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    if (e < n_experts && vals[u] > lm_v) {
                        lm_v = vals[u];
                        lm_e = e;
                    }
                }
                float gm_v = sycl::reduce_over_group(sg, lm_v, sycl::maximum<float>());
                int cand = (lm_v == gm_v) ? lm_e : n_experts;
                int win_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                int win_lane = win_e % SG;
                int win_u = win_e / SG;
                float my_p = (lane == win_lane && win_u < n_u) ? probs[win_u] : 0.0f;
                float win_p = sycl::select_from_group(sg, my_p, static_cast<uint32_t>(win_lane));
                if (lane == win_lane && win_u < n_u) vals[win_u] = -1e38f;

                picked_e[k] = win_e;
                picked_w[k] = win_p;
                wsum += win_p;
            }

            if (lane == 0) {
                float inv_w = norm_topk ? (1.0f / (wsum + 1e-20f)) : 1.0f;
                int32_t* oid = out_ids + static_cast<size_t>(m) * top_k;
                float* owt = out_wts + static_cast<size_t>(m) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    oid[k] = picked_e[k];
                    float w = picked_w[k] * inv_w;
                    if (per_expert_scale) w *= per_expert_scale[picked_e[k]];
                    owt[k] = w;
                }
            }
        }
    ));
}

// Qwen 3.5/3.6/4 MoE shared-expert scalar sigmoid gate: out[m, i] += sigmoid(dot(x[m], w_gate)) * shexp[m, i]
// Optimized 1-barrier subgroup-reduced float4 kernel (0 B spill / 0 B private).
inline void launch_add_sigmoid_gated_shexp(
    sycl::queue& q,
    const float* x,           // [M, E]
    const float* w_gate,      // [E] (optional; if nullptr, gate = 1.0)
    const float* shexp_out,   // [M, E]
    float* dst,               // [M, E]
    int M, int E
) {
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    const bool vec4 = ((E & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(shexp_out) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                      (!w_gate || ((reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0u));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int m     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* xm = x + static_cast<size_t>(m) * E;
                const float* sm = shexp_out + static_cast<size_t>(m) * E;
                float* dm       = dst + static_cast<size_t>(m) * E;

                float g = 1.0f;
                if (w_gate) {
                    float s = 0.0f;
                    if (vec4) {
                        const int e4 = E >> 2;
                        const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(xm);
                        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_gate);
                        for (int i = tid; i < e4; i += WG) {
                            sycl::float4 xv = x4[i], wv = w4[i];
                            s += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                        }
                    } else {
                        for (int i = tid; i < E; i += WG) s += xm[i] * w_gate[i];
                    }
                    float sg_s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
                    if (lane == 0) ssum[sg_id] = sg_s;
                    it.barrier(sycl::access::fence_space::local_space);
                    float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                    g = 1.0f / (1.0f + sycl::exp(-tot));
                }
                if (vec4) {
                    const int e4 = E >> 2;
                    const sycl::float4* s4 = reinterpret_cast<const sycl::float4*>(sm);
                    sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dm);
                    for (int i = tid; i < e4; i += WG) {
                        sycl::float4 dv = d4[i], sv = s4[i];
                        d4[i] = sycl::float4(dv.x() + g * sv.x(), dv.y() + g * sv.y(),
                                             dv.z() + g * sv.z(), dv.w() + g * sv.w());
                    }
                } else {
                    for (int i = tid; i < E; i += WG) dm[i] += g * sm[i];
                }
            }
        );
    }));
}

// -----------------------------------------------------------------------------
// Activations & Elementwise Helpers
// -----------------------------------------------------------------------------
inline void launch_swiglu(
    sycl::queue& q, const float* gate, const float* up, float* out,
    int M, int n_ff, bool fused_gate_up = false
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / n_ff, i = g % n_ff;
        float gv, uv;
        if (fused_gate_up) {
            const float* row = gate + static_cast<size_t>(m) * (2 * n_ff);
            gv = row[i]; uv = row[n_ff + i];
        } else {
            gv = gate[g]; uv = up[g];
        }
        out[g] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    }));
}

inline void launch_geglu(
    sycl::queue& q, const float* gate, const float* up, float* out, int M, int n_ff
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        float x = gate[g];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float gelu = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        out[g] = gelu * up[g];
    }));
}

inline void launch_add_inplace(sycl::queue& q, float* dst, const float* src, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] += src[i];
    }));
}

inline void launch_scale_by_dev_scalar(sycl::queue& q, float* dst, const float* scalar_ptr, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] *= scalar_ptr[0];
    }));
}

inline void launch_logit_softcap(sycl::queue& q, float* logits, int count, float cap) {
    if (cap <= 0.0f) return;
    const int wg = 256;
    const int glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = cap * sycl::tanh(logits[i] / cap);
    }));
}

// -----------------------------------------------------------------------------
// Qwen 3.5 / 3.6 / 3.8 Gated Full-Attention & Gated DeltaNet Kernels
// -----------------------------------------------------------------------------
inline void launch_split_q_gate(
    sycl::queue& q, const float* q_full, float* Q, float* gate,
    int M, int n_heads, int head_dim
) {
    const int total = M * n_heads * head_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int d = g % head_dim, mh = g / head_dim;
        const float* src = q_full + static_cast<size_t>(mh) * (2 * head_dim);
        Q[g]    = src[d];
        gate[g] = src[head_dim + d];
    }));
}

inline void launch_mul_sigmoid_gate(sycl::queue& q, float* x, const float* gate, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) x[i] *= 1.0f / (1.0f + sycl::exp(-gate[i]));
    }));
}

inline void launch_gdn_beta_g(
    sycl::queue& q,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int M, int H_v
) {
    const int total = M * H_v;
    const int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int h = idx % H_v;
        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-beta_raw[idx]));
        float a = alpha_raw[idx] + dt_bias[h];
        float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
        g_out[idx] = sp * ssm_a[h];
    }));
}

inline void launch_conv1d_silu_split(
    sycl::queue& q,
    const float* qkv_in, const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int qk_dim, int v_dim
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkv_in[static_cast<size_t>(m) * conv_dim + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    }));
}

inline void launch_head_l2_norm(
    sycl::queue& q, float* buf, int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = hptr[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s + eps);
            for (int i = lane; i < head_dim; i += SG) hptr[i] *= inv;
        }
    ));
}

inline void launch_gdn_step(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int S, int hv_offset = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int MAX_P = 16;
    const int total_rows = H_v * S;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (row >= total_rows) return;

            int h_v = row / S, j = row % S;
            int h_k = (hv_offset + h_v) % H_k;
            int n_p = S / SG;

            float* mptr = ssm_state + static_cast<size_t>(row) * S;
            float m_reg[MAX_P];
            for (int p = 0; p < n_p; ++p) m_reg[p] = mptr[lane + p * SG];

            for (int m = 0; m < M; ++m) {
                float decay = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
                float bv    = beta[static_cast<size_t>(m) * H_v + h_v];
                float vv    = V[(static_cast<size_t>(m) * H_v + h_v) * S + j];
                const float* kp = K + (static_cast<size_t>(m) * H_k + h_k) * S;
                const float* qp = Q + (static_cast<size_t>(m) * H_k + h_k) * S;

                float k_reg[MAX_P];
                float dot_mk = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] *= decay;
                    k_reg[p] = kp[d];
                    dot_mk += m_reg[p] * k_reg[p];
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vv - pred) * bv;

                float dot_mq = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * qp[d];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) out[(static_cast<size_t>(m) * H_v + h_v) * S + j] = o;
            }

            for (int p = 0; p < n_p; ++p) mptr[lane + p * SG] = m_reg[p];
        }
    ));
}

inline void launch_gated_rmsnorm_silu(
    sycl::queue& q,
    const float* x, const float* z, const float* weight, float* out,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            const float* xp = x + static_cast<size_t>(idx) * head_dim;
            const float* zp = z + static_cast<size_t>(idx) * head_dim;
            float* op       = out + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = xp[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float zv = zp[i];
                op[i] = xp[i] * inv * weight[i] * (zv / (1.0f + sycl::exp(-zv)));
            }
        }
    ));
}

// =============================================================================
// Qwen4 (qwen4exp) Fused Xe2 Kernels (0 B spill / 0 B private memory verified!)
// =============================================================================

// Broadcast [M, E] token embeddings -> [M, hc, E] wide Hyper-Connection residual
inline void launch_hc_init(
    sycl::queue& q, const float* emb, float* res_hc, int M, int hc, int E
) {
    const size_t total = static_cast<size_t>(M) * hc * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t e = g % static_cast<size_t>(E);
        size_t m = g / (static_cast<size_t>(hc) * E);
        res_hc[g] = emb[m * static_cast<size_t>(E) + e];
    }));
}

// Grouped RMSNorm over each HC stream independently: xn[m, s, e] = rmsnorm(x[m, s]) * w[s, e]
// Optimized 1-pass in-register float4 + 1-barrier subgroup reduction (0 B spill / 0 B private).
inline void launch_hc_grouped_rmsnorm(
    sycl::queue& q, const float* x, const float* w_norm, float* xn,
    int M, int hc, int E, float eps
) {
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    const int n_groups = M * hc;
    const bool vec4 = ((E & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u);
    if (vec4 && E == 2048) {
        // Exact 1-pass Qwen4 fast path: 2048 floats = 512 float4 = 2 float4/thread held in registers!
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int ms    = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;
                    int s     = ms % hc;
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x + static_cast<size_t>(ms) * 2048);
                    const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_norm + static_cast<size_t>(s) * 2048);
                    sycl::float4* o4       = reinterpret_cast<sycl::float4*>(xn + static_cast<size_t>(ms) * 2048);

                    sycl::float4 v0 = x4[tid];
                    sycl::float4 v1 = x4[tid + 256];
                    float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                              + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
                    float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) ssum[sg_id] = sg_s;
                    it.barrier(sycl::access::fence_space::local_space);
                    float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                    float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

                    sycl::float4 wv0 = w4[tid];
                    sycl::float4 wv1 = w4[tid + 256];
                    o4[tid]       = sycl::float4(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                                                 v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
                    o4[tid + 256] = sycl::float4(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                                                 v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
                }
            );
        }));
        return;
    }

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int ms    = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                int s     = ms % hc;
                const float* xp = x + static_cast<size_t>(ms) * E;
                const float* wp = w_norm + static_cast<size_t>(s) * E;
                float* op       = xn + static_cast<size_t>(ms) * E;

                float acc = 0.0f;
                for (int i = tid; i < E; i += WG) {
                    float v = xp[i];
                    acc += v * v;
                }
                float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_s;
                it.barrier(sycl::access::fence_space::local_space);
                float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                float inv = sycl::rsqrt(tot / static_cast<float>(E) + eps);
                for (int i = tid; i < E; i += WG) {
                    op[i] = xp[i] * inv * wp[i];
                }
            }
        );
    }));
}

// Scale by 1/hc + SiLU on hc_down rows + optional split of hc_inject rows
inline void launch_hc_silu_scale_split(
    sycl::queue& q, const float* lo_inject, float* lo_out, float* inject_out,
    int M, int hc_lr, int hc
) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int wg = 256;
    if (inject_out != nullptr) {
        const int stride = hc_lr + hc;
        const size_t total = static_cast<size_t>(M) * stride;
        const size_t glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            size_t g = it.get_global_id(0);
            if (g >= total) return;
            int m = static_cast<int>(g / static_cast<size_t>(stride));
            int c = static_cast<int>(g % static_cast<size_t>(stride));
            float v = lo_inject[g] * inv_hc;
            if (c < hc_lr) {
                lo_out[static_cast<size_t>(m) * hc_lr + c] = v / (1.0f + sycl::exp(-v));
            } else {
                inject_out[static_cast<size_t>(m) * hc + (c - hc_lr)] = v;
            }
        }));
    } else {
        const size_t total = static_cast<size_t>(M) * hc_lr;
        const size_t glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            size_t g = it.get_global_id(0);
            if (g >= total) return;
            float v = lo_inject[g] * inv_hc;
            lo_out[g] = v / (1.0f + sycl::exp(-v));
        }));
    }
}

// Pre-gated mean across HC streams: mixed[m, e] = (1/hc) * sum_s xn[m, s, e] * sigmoid(gate[m, s, e])
// Vectorized float4 fast path for hc=4 & 16B-aligned E%4==0 (4x fewer memory ops, 0 B spill!).
// Optional mixed_fp16 dual-stores clamped FP16 directly into XMX dP to eliminate downstream split_x<1>!
inline void launch_hc_pre_gated_mean(
    sycl::queue& q, const float* xn, const float* gate, float* mixed,
    int M, int hc, int E, sycl::half* mixed_fp16 = nullptr
) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const bool vec4_hc4 = (hc == 4) && ((E & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(mixed) & 15u) == 0u) &&
                          (!mixed_fp16 || ((reinterpret_cast<uintptr_t>(mixed_fp16) & 7u) == 0u));
    if (vec4_hc4) {
        const int E4 = E >> 2;
        const size_t total4 = static_cast<size_t>(M) * static_cast<size_t>(E4);
        constexpr size_t wg = 256;
        const size_t glob = ((total4 + wg - 1) / wg) * wg;
        const sycl::float4* xn4   = reinterpret_cast<const sycl::float4*>(xn);
        const sycl::float4* gate4 = reinterpret_cast<const sycl::float4*>(gate);
        sycl::float4* mix4        = reinterpret_cast<sycl::float4*>(mixed);
        sycl::half4* mix4_h       = reinterpret_cast<sycl::half4*>(mixed_fp16);
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            if (g >= total4) return;
            const size_t m  = g / static_cast<size_t>(E4);
            const size_t e4 = g % static_cast<size_t>(E4);
            const size_t base = m * (4u * static_cast<size_t>(E4)) + e4;
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t idx = base + static_cast<size_t>(s) * static_cast<size_t>(E4);
                const sycl::float4 gv = gate4[idx];
                const sycl::float4 xv = xn4[idx];
                ax += xv.x() * (1.0f / (1.0f + sycl::exp(-gv.x())));
                ay += xv.y() * (1.0f / (1.0f + sycl::exp(-gv.y())));
                az += xv.z() * (1.0f / (1.0f + sycl::exp(-gv.z())));
                aw += xv.w() * (1.0f / (1.0f + sycl::exp(-gv.w())));
            }
            const float ox = ax * 0.25f, oy = ay * 0.25f, oz = az * 0.25f, ow = aw * 0.25f;
            mix4[g] = sycl::float4(ox, oy, oz, ow);
            if (mix4_h) {
                mix4_h[g] = sycl::half4(
                    static_cast<sycl::half>(sycl::clamp(ox, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(oy, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(oz, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(ow, -65504.0f, 65504.0f))
                );
            }
        }));
        return;
    }
    const size_t total = static_cast<size_t>(M) * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t m = g / static_cast<size_t>(E);
        size_t e = g % static_cast<size_t>(E);
        const size_t base = m * static_cast<size_t>(hc) * E + e;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            size_t idx = base + static_cast<size_t>(s) * E;
            float gv = gate[idx];
            acc += xn[idx] * (1.0f / (1.0f + sycl::exp(-gv)));
        }
        const float outv = acc * inv_hc;
        mixed[g] = outv;
        if (mixed_fp16) mixed_fp16[g] = static_cast<sycl::half>(sycl::clamp(outv, -65504.0f, 65504.0f));
    }));
}

// Control vector (project mode): h <- h - s (h . v) v on every residual stream of every token.
// One work-group per (token, stream); the E == 2048 path is a float4 register sweep. A null
// direction or s == 0 launches nothing, so an unsteered run keeps the stock launch sequence.
// See shared/cvec.hpp for the loader and NOTICE for the Strata attribution.
inline void launch_hc_cvec_project(
    sycl::queue& q, float* res_hc, const float* dir, float s,
    int64_t layer, int M, int hc, int E
) {
    if (dir == nullptr || s == 0.0f || layer < 0 || M <= 0) return;
    constexpr int SG = 16, NSG = 16, WG = NSG * SG;
    const int n_groups = M * hc;
    const float* v = dir + layer * static_cast<int64_t>(E);
    const bool vec4 = (E == 2048) &&
                      ((reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);
    if (vec4) {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    const int ms    = static_cast<int>(it.get_group(0));
                    const int sg_id = static_cast<int>(sg.get_group_linear_id());
                    const int lane  = static_cast<int>(sg.get_local_linear_id());
                    const int tid   = sg_id * SG + lane;
                    sycl::float4* r4       = reinterpret_cast<sycl::float4*>(res_hc + static_cast<size_t>(ms) * 2048);
                    const sycl::float4* v4 = reinterpret_cast<const sycl::float4*>(v);
                    const sycl::float4 x0 = r4[tid];
                    const sycl::float4 x1 = r4[tid + 256];
                    const sycl::float4 d0 = v4[tid];
                    const sycl::float4 d1 = v4[tid + 256];
                    const float dot = x0.x() * d0.x() + x0.y() * d0.y() + x0.z() * d0.z() + x0.w() * d0.w()
                                    + x1.x() * d1.x() + x1.y() * d1.y() + x1.z() * d1.z() + x1.w() * d1.w();
                    const float sg_d = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (lane == 0) ssum[sg_id] = sg_d;
                    it.barrier(sycl::access::fence_space::local_space);
                    const float qv = s * sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                    r4[tid]       = sycl::float4(x0.x() - qv * d0.x(), x0.y() - qv * d0.y(),
                                                 x0.z() - qv * d0.z(), x0.w() - qv * d0.w());
                    r4[tid + 256] = sycl::float4(x1.x() - qv * d1.x(), x1.y() - qv * d1.y(),
                                                 x1.z() - qv * d1.z(), x1.w() - qv * d1.w());
                }
            );
        }));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int ms    = static_cast<int>(it.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane  = static_cast<int>(sg.get_local_linear_id());
                const int tid   = sg_id * SG + lane;
                float* r = res_hc + static_cast<size_t>(ms) * E;
                float dot = 0.0f;
                for (int i = tid; i < E; i += WG) dot += r[i] * v[i];
                const float sg_d = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_d;
                it.barrier(sycl::access::fence_space::local_space);
                const float qv = s * sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                for (int i = tid; i < E; i += WG) r[i] -= qv * v[i];
            }
        );
    }));
}

// Post-combine scatter: res_hc[m, s, e] += block_out[m, e] * (2 * sigmoid(inject[m, s]))
// Optional control vector: the same write, then the project kernel on res_hc (opt-in, default off).
inline void launch_hc_post_combine(
    sycl::queue& q, float* res_hc, const float* block_out, const float* inject,
    int M, int hc, int E,
    const float* cvec_dir = nullptr, float cvec_scale = 0.0f, int cvec_layer = -1
) {
    const size_t total = static_cast<size_t>(M) * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t m = g / static_cast<size_t>(E);
        size_t e = g % static_cast<size_t>(E);
        float bv = block_out[g];
        const float* inj = inject + m * static_cast<size_t>(hc);
        float* rhc = res_hc + m * static_cast<size_t>(hc) * E + e;
        for (int s = 0; s < hc; ++s) {
            float w = 2.0f / (1.0f + sycl::exp(-inj[s]));
            rhc[static_cast<size_t>(s) * E] += bv * w;
        }
    }));
    launch_hc_cvec_project(q, res_hc, cvec_dir, cvec_scale, cvec_layer, M, hc, E);
}

// Fused HC Post-Combine + Next HC Grouped RMSNorm (eliminates 79 launches/step + 79x32KB res_hc re-reads!)
// Updates res_hc[m, s, e] += block_out[m, e] * (2 * sigmoid(inject[m, s])) AND writes next_xn[m, s, e]
// in ONE 1-pass float4 register sweep (0-ULP bit-exact to separate hc_post_combine + hc_grouped_rmsnorm, 0 B spill!).
struct HcPostCombineAndNorm2048Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int WG = NSG * SG;
    float* res_hc;
    const float* block_out;
    const float* inject;
    const float* next_w_norm;
    float* next_xn;
    sycl::half* next_xn_fp16;
    sycl::ext::oneapi::bfloat16* next_xn_bf16;
    size_t next_xn_bf16_plane;
    bool skip_fp32_xn;       // B70_HC_TRAFFIC: hc_up recomputes Xn from res_hc
    float* next_inv;         // [hc, next_inv_stride]: rsqrt(mean-square + eps) per (stream, row)
    int next_inv_stride;
    int hc;
    float eps;
    const float* cvec_dir;   // [n_layers * 2048] unit directions, or null
    float cvec_scale;        // s_layer (0 = not steered)
    int cvec_layer;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int ms    = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int m     = ms / hc;
        const int s     = ms % hc;

        const float w_inj = 2.0f / (1.0f + sycl::exp(-inject[ms]));
        sycl::float4* r4       = reinterpret_cast<sycl::float4*>(res_hc      + static_cast<size_t>(ms) * 2048);
        const sycl::float4* b4 = reinterpret_cast<const sycl::float4*>(block_out   + static_cast<size_t>(m)  * 2048);
        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(next_w_norm + static_cast<size_t>(s)  * 2048);

        const sycl::float4 rv0 = r4[tid];
        const sycl::float4 rv1 = r4[tid + 256];
        const sycl::float4 bv0 = b4[tid];
        const sycl::float4 bv1 = b4[tid + 256];

        sycl::float4 v0(rv0.x() + bv0.x() * w_inj, rv0.y() + bv0.y() * w_inj,
                        rv0.z() + bv0.z() * w_inj, rv0.w() + bv0.w() * w_inj);
        sycl::float4 v1(rv1.x() + bv1.x() * w_inj, rv1.y() + bv1.y() * w_inj,
                        rv1.z() + bv1.z() * w_inj, rv1.w() + bv1.w() * w_inj);
        if (cvec_dir != nullptr) {
            // Control vector (project): h <- h - s_l (h . v_l) v_l on this stream after the FFN write.
            const sycl::float4* c4 = reinterpret_cast<const sycl::float4*>(
                cvec_dir + static_cast<size_t>(cvec_layer) * 2048);
            const sycl::float4 d0 = c4[tid];
            const sycl::float4 d1 = c4[tid + 256];
            const float dot = v0.x() * d0.x() + v0.y() * d0.y() + v0.z() * d0.z() + v0.w() * d0.w()
                            + v1.x() * d1.x() + v1.y() * d1.y() + v1.z() * d1.z() + v1.w() * d1.w();
            const float sg_d = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            if (lane == 0) ssum[sg_id] = sg_d;
            it.barrier(sycl::access::fence_space::local_space);
            const float qv = cvec_scale * sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
            it.barrier(sycl::access::fence_space::local_space);
            v0 = sycl::float4(v0.x() - qv * d0.x(), v0.y() - qv * d0.y(),
                              v0.z() - qv * d0.z(), v0.w() - qv * d0.w());
            v1 = sycl::float4(v1.x() - qv * d1.x(), v1.y() - qv * d1.y(),
                              v1.z() - qv * d1.z(), v1.w() - qv * d1.w());
        }
        r4[tid]       = v0;
        r4[tid + 256] = v1;

        const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                        + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
        const float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) ssum[sg_id] = sg_s;
        it.barrier(sycl::access::fence_space::local_space);
        const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
        const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);
        if (next_inv != nullptr) {
            next_inv[static_cast<size_t>(s) * static_cast<size_t>(next_inv_stride) + static_cast<size_t>(m)] = inv;
        }

        const sycl::float4 wv0 = w4[tid];
        const sycl::float4 wv1 = w4[tid + 256];
        const sycl::float4 y0(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                              v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
        const sycl::float4 y1(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                              v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
        if (!skip_fp32_xn) {
            sycl::float4* o4 = reinterpret_cast<sycl::float4*>(next_xn + static_cast<size_t>(ms) * 2048);
            o4[tid]       = y0;
            o4[tid + 256] = y1;
        }
        if (next_xn_fp16) {
            sycl::half4* h4 = reinterpret_cast<sycl::half4*>(next_xn_fp16 + static_cast<size_t>(ms) * 2048);
            h4[tid]       = sycl::half4(static_cast<sycl::half>(y0.x()), static_cast<sycl::half>(y0.y()),
                                        static_cast<sycl::half>(y0.z()), static_cast<sycl::half>(y0.w()));
            h4[tid + 256] = sycl::half4(static_cast<sycl::half>(y1.x()), static_cast<sycl::half>(y1.y()),
                                        static_cast<sycl::half>(y1.z()), static_cast<sycl::half>(y1.w()));
        } else if (next_xn_bf16) {
            auto pack_bf4 = [](sycl::float4 v, sycl::uint2& p0, sycl::uint2& p1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
                bf16_split2(v.x(), a0, b0);
                bf16_split2(v.y(), a1, b1);
                bf16_split2(v.z(), a2, b2);
                bf16_split2(v.w(), a3, b3);
                p0 = sycl::uint2(static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u),
                                 static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16u));
                p1 = sycl::uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                                 static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
            };
            sycl::uint2 p0a, p1a, p0b, p1b;
            pack_bf4(y0, p0a, p1a);
            pack_bf4(y1, p0b, p1b);
            sycl::uint2* q0 = reinterpret_cast<sycl::uint2*>(next_xn_bf16 + static_cast<size_t>(ms) * 2048);
            sycl::uint2* q1 = reinterpret_cast<sycl::uint2*>(next_xn_bf16 + next_xn_bf16_plane + static_cast<size_t>(ms) * 2048);
            q0[tid]       = p0a;
            q0[tid + 256] = p0b;
            q1[tid]       = p1a;
            q1[tid + 256] = p1b;
        }
    }
};

inline void launch_hc_post_combine_and_norm(
    sycl::queue& q,
    float* res_hc, const float* block_out, const float* inject,
    const float* next_w_norm, float* next_xn,
    int M, int hc, int E, float eps,
    sycl::half* next_xn_fp16 = nullptr,
    sycl::ext::oneapi::bfloat16* next_xn_bf16 = nullptr,
    size_t next_xn_bf16_plane = 0,
    const float* cvec_dir = nullptr, float cvec_scale = 0.0f, int cvec_layer = -1,
    bool skip_fp32_xn = false,
    float* next_inv = nullptr, int next_inv_stride = 0
) {
    const bool vec4_2048 = (E == 2048) &&
                           ((reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(next_w_norm) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(next_xn) & 15u) == 0u) &&
                           (!next_xn_fp16 || ((reinterpret_cast<uintptr_t>(next_xn_fp16) & 7u) == 0u)) &&
                           (!next_xn_bf16 || ((reinterpret_cast<uintptr_t>(next_xn_bf16) & 7u) == 0u && ((next_xn_bf16_plane & 3u) == 0u))) &&
                           (!cvec_dir || ((reinterpret_cast<uintptr_t>(cvec_dir) & 15u) == 0u));
    if (vec4_2048) {
        const int n_groups = M * hc;
        constexpr int WG = HcPostCombineAndNorm2048Kernel::WG;
        constexpr int NSG = HcPostCombineAndNorm2048Kernel::NSG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
                HcPostCombineAndNorm2048Kernel{res_hc, block_out, inject, next_w_norm, next_xn, next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, skip_fp32_xn && next_xn_fp16 != nullptr, next_inv, next_inv_stride, hc, eps, cvec_dir, cvec_scale, cvec_layer, ssum}
            );
        }));
        return;
    }
    launch_hc_post_combine(q, res_hc, block_out, inject, M, hc, E, cvec_dir, cvec_scale, cvec_layer);
    launch_hc_grouped_rmsnorm(q, res_hc, next_w_norm, next_xn, M, hc, E, eps);
}

// Fused PLE gate + value gating + conv pre-norm (replaces 7 ops with 1 WG kernel, 0 B spill!)
// Exact match to qwen4exp.cpp:1454-1480.
inline void launch_ple_gate_norm(
    sycl::queue& q,
    const float* key,          // [M, hc, E]
    const float* hidden,       // [M, hc, E]
    const float* value,        // [M, E]
    const float* w_norm_key,   // [hc, E]
    const float* w_norm_query, // [hc, E]
    const float* w_norm_conv,  // [hc, E]
    float* gated_out,          // [M, hc, E]
    float* norm_conv_out,      // [M, hc, E]
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * hc;
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sk(WG, h);
        sycl::local_accessor<float, 1> sq(WG, h);
        sycl::local_accessor<float, 1> sdot(WG, h);
        sycl::local_accessor<float, 1> sgate(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            int ms  = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            int m   = ms / hc;
            int s   = ms % hc;
            const float* kp = key    + static_cast<size_t>(ms) * E;
            const float* qp = hidden + static_cast<size_t>(ms) * E;
            const float* vp = value  + static_cast<size_t>(m)  * E;
            const float* wk = w_norm_key   + static_cast<size_t>(s) * E;
            const float* wq = w_norm_query + static_cast<size_t>(s) * E;
            const float* wc = w_norm_conv  + static_cast<size_t>(s) * E;
            float* go = gated_out     + static_cast<size_t>(ms) * E;
            float* no = norm_conv_out + static_cast<size_t>(ms) * E;

            // Pass 1: RMS norms of key and hidden simultaneously (dedicated sk/sq SLM buffers)
            float acc_k = 0.0f, acc_q = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float kv = kp[i], qv = qp[i];
                acc_k += kv * kv;
                acc_q += qv * qv;
            }
            sk[tid] = acc_k;
            sq[tid] = acc_q;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) { sk[tid] += sk[tid + st]; sq[tid] += sq[tid + st]; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_k = sycl::rsqrt(sk[0] / static_cast<float>(E) + eps);
            float inv_q = sycl::rsqrt(sq[0] / static_cast<float>(E) + eps);

            // Pass 2: per-stream dot product of normed key & normed query (dedicated sdot SLM buffer)
            float acc_dot = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float kn = kp[i] * inv_k * wk[i];
                float qn = qp[i] * inv_q * wq[i];
                acc_dot += kn * qn;
            }
            sdot[tid] = acc_dot;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) sdot[tid] += sdot[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float sc = sdot[0] * inv_sqrt_e;
            float asc = sycl::fabs(sc);
            float mag = sycl::sqrt(asc > 1e-6f ? asc : 1e-6f);
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            float gate = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));

            // Pass 3: gated = value * gate, plus RMS norm sum of gated (dedicated sgate SLM buffer)
            float acc_g = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float gv = vp[i] * gate;
                go[i] = gv;
                acc_g += gv * gv;
            }
            sgate[tid] = acc_g;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) sgate[tid] += sgate[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_g = sycl::rsqrt(sgate[0] / static_cast<float>(E) + eps);

            // Pass 4: normalized gated value for dilated conv1d
            for (int i = tid; i < E; i += WG) {
                no[i] = go[i] * inv_g * wc[i];
            }
        });
    }));
}

// Fused PLE Dilated Causal Conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// All 9 history slots held in pure scalar SSA registers (0 B spill / 0 B private memory!).
// Exact match to qwen4exp.cpp:1482-1513.
// Wave-8I TREE = true (DDTree verify, ring mode only): row m (depth d) reads its taps at lags 3/6/9 from its own
// ancestors' rows (norm_conv_in[anc]) or, past the root, from the committed state held in registers; it writes its
// own post-row 9-tap state (its ancestor path) to ring slab (ring_active + m), so the commit only rotates the slab
// index to the accepted leaf. The tap arithmetic is the chain's own expression on the same values (0 ULP).
template <bool TREE>
inline void launch_ple_dilated_conv1d_add_impl(
    sycl::queue& q,
    const float* norm_conv_in, const float* gated_in, const float* conv_w,
    float* conv_state, float* res_hc, int M, int hc_dim,
    float* state_snaps, int ring_n_slabs, int ring_active, DdTreePlan tree
) {
    constexpr int WG = 256;
    const size_t glob = ((static_cast<size_t>(hc_dim) + WG - 1) / WG) * WG;
    const size_t snap_stride = static_cast<size_t>(hc_dim) * 9;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= hc_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 9;
        float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];
        float s5 = st[5], s6 = st[6], s7 = st[7], s8 = st[8];

        for (int m = 0; m < M; ++m) {
            size_t idx = static_cast<size_t>(m) * hc_dim + c;
            float cur = norm_conv_in[idx];
            if constexpr (TREE) {
                // Value at logical offset x (relative to pos0) on row m's ancestor path; x < 0 -> committed state
                // slot 9 + x (s8 = pos0 - 1 ... s0 = pos0 - 9), selected without any private-array indexing.
                const uint32_t anc = ddt_anc(tree, m);
                auto tap = [&](int x) -> float {
                    if (x >= 0) {
                        const int a = ddt_anc_at_depth(anc, x);
                        return norm_conv_in[static_cast<size_t>(a) * hc_dim + c];
                    }
                    const int i = 9 + x;
                    return i == 0 ? s0 : i == 1 ? s1 : i == 2 ? s2 : i == 3 ? s3 : i == 4 ? s4
                         : i == 5 ? s5 : i == 6 ? s6 : i == 7 ? s7 : s8;
                };
                const int d = ddt_depth(tree, m);
                const float t9 = tap(d - 9), t6 = tap(d - 6), t3 = tap(d - 3);
                float y = t9 * w0 + t6 * w1 + t3 * w2 + cur * w3;
                float act = y / (1.0f + sycl::exp(-y));
                res_hc[idx] += gated_in[idx] + act;
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 9;
                sp[0] = tap(d - 8); sp[1] = tap(d - 7); sp[2] = tap(d - 6); sp[3] = tap(d - 5); sp[4] = tap(d - 4);
                sp[5] = tap(d - 3); sp[6] = tap(d - 2); sp[7] = tap(d - 1); sp[8] = cur;
            } else {
                float y = s0 * w0 + s3 * w1 + s6 * w2 + cur * w3;
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5;
                s5 = s6; s6 = s7; s7 = s8; s8 = cur;
                float act = y / (1.0f + sycl::exp(-y));
                res_hc[idx] += gated_in[idx] + act;
                if (ring_mode) {
                    int dst_slot = (ring_active + m) % ring_n_slabs;
                    float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 9;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4;
                    sp[5] = s5; sp[6] = s6; sp[7] = s7; sp[8] = s8;
                } else if (state_snaps && m < M - 1) {
                    float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 9;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4;
                    sp[5] = s5; sp[6] = s6; sp[7] = s7; sp[8] = s8;
                }
            }
        }
        if constexpr (!TREE) {
            if (!ring_mode) {
                st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4;
                st[5] = s5; st[6] = s6; st[7] = s7; st[8] = s8;
            }
        }
    }));
}

inline void launch_ple_dilated_conv1d_add(
    sycl::queue& q,
    const float* norm_conv_in, // [M, hc_dim]
    const float* gated_in,     // [M, hc_dim]
    const float* conv_w,       // [hc_dim, 4]
    float* conv_state,         // [hc_dim, 9] (or ring base [ring_n_slabs, hc_dim, 9] when ring_n_slabs > 1)
    float* res_hc,             // [M, hc_dim] updated in-place
    int M, int hc_dim,
    float* state_snaps = nullptr, // optional [(M-1), hc_dim, 9] legacy snapshot mode
    int ring_n_slabs = 0,         // >1 => zero-copy ring-slab mode: write step m state to (ring_active + m) % ring_n_slabs
    int ring_active = 0
) {
    launch_ple_dilated_conv1d_add_impl<false>(q, norm_conv_in, gated_in, conv_w, conv_state, res_hc, M, hc_dim,
                                              state_snaps, ring_n_slabs, ring_active, DdTreePlan{});
}

// Wave-8I DDTree verify twin (ring mode required: ring_n_slabs >= M; row m's post-state -> slab ring_active + m).
inline void launch_ple_dilated_conv1d_add_tree(
    sycl::queue& q, const float* norm_conv_in, const float* gated_in, const float* conv_w,
    float* conv_state_ring, float* res_hc, int M, int hc_dim, int ring_n_slabs, int ring_active, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || ring_n_slabs < M)
        throw std::invalid_argument("launch_ple_dilated_conv1d_add_tree: needs a ring of >= M slabs and M == tree rows");
    launch_ple_dilated_conv1d_add_impl<true>(q, norm_conv_in, gated_in, conv_w, conv_state_ring, res_hc, M, hc_dim,
                                             nullptr, ring_n_slabs, ring_active, tree);
}

// Wide-batch PLE Dilated Causal Conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// Reads/updates conv_state[d_slots[b]] independently per sequence b in 0..B-1 (auto-zeroes when d_pos[b] == 0).
// Pure scalar SSA registers: 0 B spill / 0 B private memory.
inline void launch_ple_dilated_conv1d_add_wide(
    sycl::queue& q,
    const float* norm_conv_in, // [B, hc_dim]
    const float* gated_in,     // [B, hc_dim]
    const float* conv_w,       // [hc_dim, 4]
    float* conv_state,         // [wide_slots, hc_dim, 9]
    float* res_hc,             // [B, hc_dim] updated in-place
    int B, int hc_dim,
    const int32_t* d_slots,    // [B]
    const int32_t* d_pos       // [B]
) {
    constexpr int WG = 256;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(hc_dim);
    const size_t glob = ((total + WG - 1) / WG) * WG;
    const size_t slot_stride = static_cast<size_t>(hc_dim) * 9;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int b = static_cast<int>(idx / static_cast<size_t>(hc_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(hc_dim));
        int s = d_slots[b];
        int p = d_pos[b];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(c) * 9;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
        float s5 = 0.0f, s6 = 0.0f, s7 = 0.0f, s8 = 0.0f;
        if (p > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2]; s3 = st[3]; s4 = st[4];
            s5 = st[5]; s6 = st[6]; s7 = st[7]; s8 = st[8];
        }

        float cur = norm_conv_in[idx];
        float y = s0 * w0 + s3 * w1 + s6 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));
        res_hc[idx] += gated_in[idx] + act;

        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = s4; st[4] = s5;
        st[5] = s6; st[6] = s7; st[7] = s8; st[8] = cur;
    }));
}

// Slot-aware multi-token dense wide prefill twin: rows [slot_start[a], +slot_len[a])
// advance one slot's PLE conv state sequentially in position order (bit-exact with
// repeated one-token launches). Only selected by the #127 opt-in chunk path.
inline void launch_ple_dilated_conv1d_add_wide_chunk(
    sycl::queue& q,
    const float* norm_conv_in, // [R, hc_dim]
    const float* gated_in,     // [R, hc_dim]
    const float* conv_w,       // [hc_dim, 4]
    float* conv_state,         // [wide_slots, hc_dim, 9]
    float* res_hc,             // [R, hc_dim] updated in-place
    int n_active_slots, int hc_dim,
    const int32_t* d_slots, const int32_t* d_pos,
    const int32_t* d_slot_start, const int32_t* d_slot_len
) {
    if (n_active_slots <= 0 || hc_dim <= 0) return;
    constexpr int WG = 256;
    const size_t total = static_cast<size_t>(n_active_slots) * static_cast<size_t>(hc_dim);
    const size_t glob = ((total + WG - 1) / WG) * WG;
    const size_t slot_stride = static_cast<size_t>(hc_dim) * 9;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int a = static_cast<int>(idx / static_cast<size_t>(hc_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(hc_dim));
        int row0 = d_slot_start[a];
        int len = d_slot_len[a];
        int s = d_slots[row0];
        int p0 = d_pos[row0];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(c) * 9;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
        float s5 = 0.0f, s6 = 0.0f, s7 = 0.0f, s8 = 0.0f;
        if (p0 > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2]; s3 = st[3]; s4 = st[4];
            s5 = st[5]; s6 = st[6]; s7 = st[7]; s8 = st[8];
        }
        for (int k = 0; k < len; ++k) {
            size_t row = static_cast<size_t>(row0 + k);
            size_t ridx = row * static_cast<size_t>(hc_dim) + static_cast<size_t>(c);
            float cur = norm_conv_in[ridx];
            float y = s0 * w0 + s3 * w1 + s6 * w2 + cur * w3;
            float act = y / (1.0f + sycl::exp(-y));
            res_hc[ridx] += gated_in[ridx] + act;
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5;
            s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        }
        st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4;
        st[5] = s5; st[6] = s6; st[7] = s7; st[8] = s8;
    }));
}

// Qwen4 GDN beta & gate from merged [M, 2*H_v] (rows 0..H_v-1 = beta, H_v..2*H_v-1 = alpha)
inline void launch_gdn_beta_g_merged(
    sycl::queue& q,
    const float* ba_raw,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int M, int H_v
) {
    const int total = M * H_v;
    const int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int m = idx / H_v;
        int h = idx % H_v;
        const float* row = ba_raw + static_cast<size_t>(m) * (2 * H_v);
        float br = row[h];
        float ar = row[H_v + h];
        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-br));
        float a = ar + dt_bias[h];
        float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
        g_out[idx] = sp * ssm_a[h];
    }));
}

// Strided GDN Conv1d + SiLU + Q/K/V split with optional per-step snapshot OR zero-copy ring-slab rotation
inline void launch_conv1d_silu_split_strided(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int qk_dim, int v_dim,
    float* state_snaps = nullptr,       // optional [(M-1), snap_stride] legacy snapshot mode
    size_t snap_stride_elems = 0,       // 0 => default conv_dim * 3
    int ring_n_slabs = 0,               // >1 => zero-copy ring-slab mode on conv_state[0..ring_n_slabs-1]
    int ring_active = 0
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(conv_dim) * 3);
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
            if (ring_mode) {
                int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            } else if (state_snaps && m < M - 1) {
                float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            }
        }
        if (!ring_mode) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        }
    }));
}

// Wide-batch strided GDN Conv1d + SiLU + Q/K/V split: reads/updates slot d_slots[b] independently.
// Auto-zeroes history when d_pos[b] == 0 so slots can be reused across requests without memset.
// Pure scalar SSA registers: 0 B spill / 0 B private memory.
inline void launch_conv1d_silu_split_strided_wide(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state_base, // slot 0's [conv_dim, 3] for this layer
    size_t slot_stride_elems,                    // stride in floats between slot s and slot s+1
    float* q_out, float* k_out, float* v_out,
    int B, int qk_dim, int v_dim,
    const int32_t* d_slots, const int32_t* d_pos
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(conv_dim);
    constexpr int WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int b = static_cast<int>(idx / static_cast<size_t>(conv_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(conv_dim));
        int s = d_slots[b];
        int p = d_pos[b];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state_base + static_cast<size_t>(s) * slot_stride_elems + static_cast<size_t>(c) * 3;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (p > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2];
        }

        float cur = qkvz_in[static_cast<size_t>(b) * in_row_stride + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));
        if (c < qk_dim)          q_out[static_cast<size_t>(b) * qk_dim + c] = act;
        else if (c < 2 * qk_dim) k_out[static_cast<size_t>(b) * qk_dim + (c - qk_dim)] = act;
        else                     v_out[static_cast<size_t>(b) * v_dim  + (c - 2 * qk_dim)] = act;

        st[0] = s1; st[1] = s2; st[2] = cur;
    }));
}

// Slot-aware multi-token dense wide prefill twin of the wide GDN conv split.
inline void launch_conv1d_silu_split_strided_wide_chunk(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state_base,
    size_t slot_stride_elems,
    float* q_out, float* k_out, float* v_out,
    int n_active_slots, int qk_dim, int v_dim,
    const int32_t* d_slots, const int32_t* d_pos,
    const int32_t* d_slot_start, const int32_t* d_slot_len
) {
    if (n_active_slots <= 0 || qk_dim <= 0 || v_dim <= 0) return;
    const int conv_dim = 2 * qk_dim + v_dim;
    const size_t total = static_cast<size_t>(n_active_slots) * static_cast<size_t>(conv_dim);
    constexpr int WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int a = static_cast<int>(idx / static_cast<size_t>(conv_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(conv_dim));
        int row0 = d_slot_start[a];
        int len = d_slot_len[a];
        int s = d_slots[row0];
        int p0 = d_pos[row0];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state_base + static_cast<size_t>(s) * slot_stride_elems + static_cast<size_t>(c) * 3;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (p0 > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2];
        }
        for (int k = 0; k < len; ++k) {
            size_t b = static_cast<size_t>(row0 + k);
            float cur = qkvz_in[b * static_cast<size_t>(in_row_stride) + static_cast<size_t>(c)];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[b * static_cast<size_t>(qk_dim) + static_cast<size_t>(c)] = act;
            else if (c < 2 * qk_dim) k_out[b * static_cast<size_t>(qk_dim) + static_cast<size_t>(c - qk_dim)] = act;
            else                     v_out[b * static_cast<size_t>(v_dim) + static_cast<size_t>(c - 2 * qk_dim)] = act;
            s0 = s1; s1 = s2; s2 = cur;
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    }));
}

// High-Occupancy 0-ULP Bit-Exact SLM-Batched Qwen4 GDN Prefill (S=128, T=16 tokens/batch, 4 rows/SG).
//   - 8 SGs/WG x 4 rows/SG = 32 rows/WG -> 4 WGs/head x 32 heads = 128 WGs (grf_size<128>, 0 B spill!).
//   - 18.5 KB SLM per WG: loads K[16,128], Q[16,128], V[16,32], decay[16], beta[16] cooperatively ONCE per 16 tokens:
//     * 16x fewer global K/Q loads & 0-cycle SLM 1-to-8 broadcast across all 8 SGs!
//     * 128x fewer sycl::exp() calls (only 16 threads in SG0 compute exp(g) per 16 tokens)!
//     * 4 rows/SG quadruples FMA ILP (hiding reduce_over_group latency) and quarters SLM K/Q reads!
//     * 100% coalesced 64B global stores of out via in-place V_slm reuse!
//   - Identical IEEE FP32 recurrence order to launch_gdn_step_qwen4_impl -> 0-ULP bit-exact, 0 B spill/private/scratch!
struct GdnPrefillSlm128Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 16;   // 256 threads/WG -> 128 WGs x 16 SGs = 2048 SGs = 100% BMG occupancy!
    static constexpr int S = 128;
    static constexpr int N_P = S / SG; // 8 floats/lane
    static constexpr int T = 16;       // 16 tokens per SLM batch (1 token/SG cooperative load, 72.5 KB/core <= 128 KB!)
    static constexpr int ROWS_WG = 32; // 2 rows per SG x 16 SGs

    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    float* ssm_state;
    float* out;
    int M, H_k, H_v, hv_offset;
    int hf_v_per_k; // 0 => GGUF planar (hv_offset+h_v)%H_k; >0 => HF grouped ((hv_offset+h_v)/hf_v_per_k)%H_k
    float q_scale;
    sycl::local_accessor<float, 1> K_slm; // T * S = 2048 f32 (8 KB)
    sycl::local_accessor<float, 1> Q_slm; // T * S = 2048 f32 (8 KB)
    sycl::local_accessor<float, 1> V_slm; // T * 32 = 512 f32 (2 KB, reused as out_slm)
    sycl::local_accessor<float, 1> D_slm; // T f32 (decay)
    sycl::local_accessor<float, 1> B_slm; // T f32 (beta)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..15
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int wg_id = static_cast<int>(it.get_group(0));
        const int h_v   = wg_id >> 2;             // 0..H_v-1
        const int j_wg  = (wg_id & 3) * ROWS_WG;  // 0, 32, 64, 96
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const int j0    = j_wg + sg_id * 2 + 0;
        const int j1    = j_wg + sg_id * 2 + 1;
        const float qs  = q_scale;

        float* mptr0 = ssm_state + (static_cast<size_t>(h_v) * S + j0) * S;
        float* mptr1 = ssm_state + (static_cast<size_t>(h_v) * S + j1) * S;

        float m0_reg[N_P], m1_reg[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            const int d = lane + p * SG;
            m0_reg[p] = mptr0[d];
            m1_reg[p] = mptr1[d];
        }

        for (int m0 = 0; m0 < M; m0 += T) {
            const int L = (m0 + T <= M) ? T : (M - m0);

            // 1. Cooperative coalesced load of T=16 tokens of K, Q, V, decay, beta into SLM (1 token/SG!)
            if (sg_id < L) {
                const int m = m0 + sg_id;
                const size_t kq_base = (static_cast<size_t>(m) * H_k + h_k) * S;
                const float* kp = K + kq_base;
                const float* qp = Q + kq_base;
                float* ks   = &K_slm[sg_id * S];
                float* qs_p = &Q_slm[sg_id * S];
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    ks[d]   = kp[d];
                    qs_p[d] = qp[d];
                }
                const float* vp = V + (static_cast<size_t>(m) * H_v + h_v) * S + j_wg;
                float* vs = &V_slm[sg_id * ROWS_WG];
                vs[lane]      = vp[lane];
                vs[16 + lane] = vp[16 + lane];
            }
            if (sg_id == 0 && lane < L) {
                const size_t gb_idx = static_cast<size_t>(m0 + lane) * H_v + h_v;
                D_slm[lane] = sycl::exp(g[gb_idx]);
                B_slm[lane] = beta[gb_idx];
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2. Pure-SLM, zero-branch, 2-row-per-SG recurrence across L <= 16 tokens (100% BMG occupancy!)
            for (int t = 0; t < L; ++t) {
                const float decay = D_slm[t];
                const float bv    = B_slm[t];
                const int voff    = t * ROWS_WG + sg_id * 2;
                const float vv0   = V_slm[voff + 0];
                const float vv1   = V_slm[voff + 1];
                const float* ks   = &K_slm[t * S];
                const float* qs_p = &Q_slm[t * S];

                float k_reg[N_P];
                float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float kv = ks[d];
                    k_reg[p] = kv;
                    m0_reg[p] *= decay;
                    m1_reg[p] *= decay;
                    dot_mk0 += m0_reg[p] * kv;
                    dot_mk1 += m1_reg[p] * kv;
                }
                const float delta0 = (vv0 - sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>())) * bv;
                const float delta1 = (vv1 - sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>())) * bv;

                float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float qv = qs_p[d];
                    const float kv = k_reg[p];
                    m0_reg[p] += delta0 * kv;
                    m1_reg[p] += delta1 * kv;
                    dot_mq0 += m0_reg[p] * qv;
                    dot_mq1 += m1_reg[p] * qv;
                }
                const float o0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * qs;
                const float o1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * qs;
                if (lane == 0) {
                    V_slm[voff + 0] = o0;
                    V_slm[voff + 1] = o1;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 3. Cooperative coalesced 64B global store of out[m0..m0+L-1, h_v, j_wg..j_wg+31]
            if (sg_id < L) {
                const int m = m0 + sg_id;
                float* op = out + (static_cast<size_t>(m) * H_v + h_v) * S + j_wg;
                const float* os = &V_slm[sg_id * ROWS_WG];
                op[lane]      = os[lane];
                op[16 + lane] = os[16 + lane];
            }
            if (m0 + T < M) it.barrier(sycl::access::fence_space::local_space);
        }

        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            const int d = lane + p * SG;
            mptr0[d] = m0_reg[p];
            mptr1[d] = m1_reg[p];
        }
    }
};

// High-BW ESIMD GDN Prefill Kernel (S=128, T=16, R=2 rows/thread, WG=16 -> zero subgroup shuffles, 1.26x faster, grf_size<128>, 0 B spill!)
struct GdnPrefill128EsimdKernel {
    static constexpr int S = 128;
    static constexpr int T = 16;
    static constexpr int WG_TH = 16;
    static constexpr int ROWS_WG = 32;
    static constexpr int SLM_K = 0;
    static constexpr int SLM_Q = T * S * 4;
    static constexpr int SLM_V = 2 * T * S * 4;
    static constexpr int SLM_D = SLM_V + T * ROWS_WG * 4;
    static constexpr int SLM_B = SLM_D + T * 4;
    static constexpr int SLM_TOT = SLM_B + T * 4;

    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    float* ssm_state;
    float* out;
    int M, H_k, H_v, hv_offset, hf_v_per_k;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<SLM_TOT>();

        const int wg_id = static_cast<int>(it.get_group(0));
        const int tid   = static_cast<int>(it.get_local_id(0));
        const int h_v   = wg_id >> 2;
        const int j_wg  = (wg_id & 3) * ROWS_WG;
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const float qs  = q_scale;

        float* mp0 = ssm_state + (static_cast<size_t>(h_v) * S + static_cast<size_t>(j_wg + tid * 2 + 0)) * S;
        float* mp1 = ssm_state + (static_cast<size_t>(h_v) * S + static_cast<size_t>(j_wg + tid * 2 + 1)) * S;
        es::simd<float, 64> m0l = es::block_load<float, 64>(mp0 +  0, al);
        es::simd<float, 64> m0h = es::block_load<float, 64>(mp0 + 64, al);
        es::simd<float, 64> m1l = es::block_load<float, 64>(mp1 +  0, al);
        es::simd<float, 64> m1h = es::block_load<float, 64>(mp1 + 64, al);

        for (int m0 = 0; m0 < M; m0 += T) {
            const int L = (m0 + T <= M) ? T : (M - m0);
            if (tid < L) {
                const int m = m0 + tid;
                const size_t kq_base = (static_cast<size_t>(m) * static_cast<size_t>(H_k) + static_cast<size_t>(h_k)) * S;
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_K + (tid * S +  0) * 4), es::block_load<float, 64>(K + kq_base +  0, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_K + (tid * S + 64) * 4), es::block_load<float, 64>(K + kq_base + 64, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_Q + (tid * S +  0) * 4), es::block_load<float, 64>(Q + kq_base +  0, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_Q + (tid * S + 64) * 4), es::block_load<float, 64>(Q + kq_base + 64, al));
                const float* vp = V + (static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S + j_wg;
                es::slm_block_store<float, ROWS_WG>(static_cast<uint32_t>(SLM_V + (tid * ROWS_WG) * 4), es::block_load<float, ROWS_WG>(vp, al));
                const size_t gb_idx = static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v);
                es::slm_scalar_store<float>(static_cast<uint32_t>(SLM_D + tid * 4), es::exp(g[gb_idx]));
                es::slm_scalar_store<float>(static_cast<uint32_t>(SLM_B + tid * 4), beta[gb_idx]);
            }
            es::barrier();

            for (int t = 0; t < L; ++t) {
                const float decay = es::slm_scalar_load<float>(static_cast<uint32_t>(SLM_D + t * 4));
                const float bv    = es::slm_scalar_load<float>(static_cast<uint32_t>(SLM_B + t * 4));
                const es::simd<float, 64> kl = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_K + (t * S +  0) * 4));
                const es::simd<float, 64> kh = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_K + (t * S + 64) * 4));
                const es::simd<float, 64> ql = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_Q + (t * S +  0) * 4));
                const es::simd<float, 64> qh = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_Q + (t * S + 64) * 4));
                const uint32_t voff = static_cast<uint32_t>(SLM_V + (t * ROWS_WG + tid * 2) * 4);
                es::simd<float, 2> vv = es::slm_block_load<float, 2>(voff);

                m0l *= decay; m0h *= decay;
                m1l *= decay; m1h *= decay;
                const es::simd<float, 64> p0 = m0l * kl + m0h * kh;
                const es::simd<float, 64> p1 = m1l * kl + m1h * kh;
                const float d0 = (float(vv[0]) - es::reduce<float>(p0, std::plus<>{})) * bv;
                const float d1 = (float(vv[1]) - es::reduce<float>(p1, std::plus<>{})) * bv;
                m0l += d0 * kl; m0h += d0 * kh;
                m1l += d1 * kl; m1h += d1 * kh;
                const es::simd<float, 64> o0v = m0l * ql + m0h * qh;
                const es::simd<float, 64> o1v = m1l * ql + m1h * qh;
                es::simd<float, 2> ov;
                ov[0] = es::reduce<float>(o0v, std::plus<>{}) * qs;
                ov[1] = es::reduce<float>(o1v, std::plus<>{}) * qs;
                es::slm_block_store<float, 2>(voff, ov);
            }
            es::barrier();

            if (tid < L) {
                const int m = m0 + tid;
                float* op = out + (static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S + j_wg;
                es::block_store<float, ROWS_WG>(op, es::slm_block_load<float, ROWS_WG>(static_cast<uint32_t>(SLM_V + (tid * ROWS_WG) * 4)), al);
            }
            if (m0 + T < M) es::barrier();
        }
        es::block_store<float, 64>(mp0 +  0, m0l, al);
        es::block_store<float, 64>(mp0 + 64, m0h, al);
        es::block_store<float, 64>(mp1 +  0, m1l, al);
        es::block_store<float, 64>(mp1 + 64, m1h, al);
    }
};

inline void launch_gdn_chunkwise_prefill_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset = 0,
    int hf_v_per_k = 0
) {
    using KType = GdnPrefillSlm128Kernel;
    const int num_wgs = H_v * 4;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(KType::S));
    static const bool use_esimd_gdn = env_flag("B70_ESIMD_GDN", true);
    if (use_esimd_gdn &&
        ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(K) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(V) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ssm_state) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * GdnPrefill128EsimdKernel::WG_TH, GdnPrefill128EsimdKernel::WG_TH),
            GdnPrefill128EsimdKernel{Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k, q_scale}
        ));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> K_slm(KType::T * KType::S, h);
        sycl::local_accessor<float, 1> Q_slm(KType::T * KType::S, h);
        sycl::local_accessor<float, 1> V_slm(KType::T * KType::ROWS_WG, h);
        sycl::local_accessor<float, 1> D_slm(KType::T, h);
        sycl::local_accessor<float, 1> B_slm(KType::T, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * KType::WG_SG * KType::SG, KType::WG_SG * KType::SG),
            KType{Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k, q_scale,
                  K_slm, Q_slm, V_slm, D_slm, B_slm}
        );
    }));
}

// -----------------------------------------------------------------------------
// Qwen4 GDN WY XMX prefill (B70_GDN_WY_XMX=1, S=128, chunked prefill M >= 32).
// Port of xe-serve qwen4_gdn_wy_prep_c64 + qwen4_gdn_wy_recur_c64 (Apache-2.0):
//   prep  : per (hv, 64-token chunk): BF16 Q/K/V operands, BF16 XMX DPAS for
//           K·Kᵀ/Q·Kᵀ and W/U, exact FP32 16x16 block triangular inversion;
//   recur : 4 WGs/head (32 v-rows each), FP32 state in registers, BF16 XMX DPAS
//           for W@S/Qd@S/QK@U/Kdᵀ@U (FP32 accumulation, FP32 state/output).
// Small prefill (M < 32), decode/verify (M <= 8), ring/snapshot/DC-GDN/driver-tree
// paths stay on the legacy kernels.
// Adopted from xe-serve PR #101 / main d87f7ed: hardware FP32->BF16 RTNE conversion
// (sycl::ext::oneapi::bfloat16 lowers to a BF16 mov, vectorized across SIMD16).
// Per-WG K/Q/S/U scratch lives in global/L2 memory, not SLM: IGC lowers
// joint_matrix_load from local SLM to 16 scalar block loads per tile, while global
// loads become one hardware 2D block load. PR #101's conflict-free U_blk[8*128]
// packed layout targets OpenCL sub_group block intrinsics and is not used here;
// the BF16 math and accumulation order match the xe-serve algorithm.
// -----------------------------------------------------------------------------
namespace gdn_wy_dev {
using bf16 = sycl::ext::oneapi::bfloat16;

// Hardware RTNE FP32->BF16 conversion (sycl::ext::oneapi::bfloat16 lowers to
// __devicelib_ConvertFToBF16INTEL on Xe2; mirrors xe-serve #101 / main d87f7ed).
inline bf16 to_bf16(float x) { return bf16(x); }
inline float from_bf16(bf16 x) { return static_cast<float>(x); }

inline int slot_bi(int slot) {
    switch (slot) {
        case 0: return 0;
        case 1: return 1; case 2: return 1;
        case 3: return 2; case 4: return 2; case 5: return 2;
        case 6: return 3; case 7: return 3; case 8: return 3; case 9: return 3;
        case 10: return 0; case 11: return 0; case 12: return 0;
        case 13: return 1; default: return 1;
    }
}
inline int slot_bj(int slot) {
    switch (slot) {
        case 0: return 0;
        case 1: return 0; case 2: return 1;
        case 3: return 0; case 4: return 1; case 5: return 2;
        case 6: return 0; case 7: return 1; case 8: return 2; case 9: return 3;
        case 10: return 1; case 11: return 2; case 12: return 3;
        case 13: return 2; default: return 3;
    }
}
inline int gdn_slot(int bi, int jb) {
    if (jb == 1 && bi == 2) return 10;
    if (jb == 1 && bi == 3) return 11;
    if (jb == 2 && bi == 3) return 12;
    return ((bi * (bi + 1)) >> 1) + jb;
}
inline float* blk_ptr(float* T, int slot) {
    return T + (slot_bi(slot) * 16) * 64 + slot_bj(slot) * 16;
}
inline const float* blk_ptr(const float* T, int slot) {
    return T + (slot_bi(slot) * 16) * 64 + slot_bj(slot) * 16;
}
inline void blk_load(const float* blk, int lane, float* row) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) row[r] = blk[r * 64 + lane];
}
inline void blk_store(float* blk, int lane, const float* row) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) blk[r * 64 + lane] = row[r];
}
inline void blk_acc_reg(const sycl::sub_group& sg, const float* a_row, const float* b_row, float* acc) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float bk = b_row[k];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float a = sycl::select_from_group(sg, a_row[r], static_cast<uint32_t>(k));
            acc[r] = mac(acc[r], a, bk);
        }
    }
}
inline void blk_acc(const sycl::sub_group& sg, const float* T, int aslot, int bslot, float* acc) {
    float a_row[16], b_row[16];
    blk_load(blk_ptr(T, aslot), sg.get_local_linear_id(), a_row);
    blk_load(blk_ptr(T, bslot), sg.get_local_linear_id(), b_row);
    // NOTE: blk_acc_reg expects a_row[r] at lane k = A[r][k]; blk_load gives that.
    blk_acc_reg(sg, a_row, b_row, acc);
}
inline void blk_finish(const sycl::sub_group& sg, float* T, int dslot, int out, const float* m) {
    const int lane = static_cast<int>(sg.get_local_linear_id());
    float d_row[16], t_acc[16];
    blk_load(blk_ptr(T, dslot), lane, d_row);
    #pragma unroll
    for (int r = 0; r < 16; ++r) t_acc[r] = 0.0f;
    blk_acc_reg(sg, d_row, m, t_acc);
    #pragma unroll
    for (int r = 0; r < 16; ++r) t_acc[r] = -t_acc[r];
    blk_store(blk_ptr(T, out), lane, t_acc);
}
inline void blk_acc_r4(const sycl::sub_group& sg, const float* T, int aslot, int bslot,
                       int r0, int lane, float* acc) {
    const float* ap = blk_ptr(T, aslot) + r0 * 64 + lane;
    const float a0 = ap[0], a1 = ap[64], a2 = ap[128], a3 = ap[192];
    float b_row[16];
    blk_load(blk_ptr(T, bslot), lane, b_row);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float bk = b_row[k];
        acc[0] = mac(acc[0], sycl::select_from_group(sg, a0, static_cast<uint32_t>(k)), bk);
        acc[1] = mac(acc[1], sycl::select_from_group(sg, a1, static_cast<uint32_t>(k)), bk);
        acc[2] = mac(acc[2], sycl::select_from_group(sg, a2, static_cast<uint32_t>(k)), bk);
        acc[3] = mac(acc[3], sycl::select_from_group(sg, a3, static_cast<uint32_t>(k)), bk);
    }
}
inline void blk_finish_r4(const sycl::sub_group& sg, float* T, int dslot, int mslot, int out,
                          int r0, int lane) {
    float t_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    blk_acc_r4(sg, T, dslot, mslot, r0, lane, t_acc);
    float* op = blk_ptr(T, out) + r0 * 64 + lane;
    op[0] = -t_acc[0]; op[64] = -t_acc[1]; op[128] = -t_acc[2]; op[192] = -t_acc[3];
}
inline void blk_acc_r2(const sycl::sub_group& sg, const float* T, int aslot, int bslot,
                       int r0, int lane, float* acc) {
    const float* ap = blk_ptr(T, aslot) + r0 * 64 + lane;
    const float a0 = ap[0], a1 = ap[64];
    float b_row[16];
    blk_load(blk_ptr(T, bslot), lane, b_row);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float bk = b_row[k];
        acc[0] = mac(acc[0], sycl::select_from_group(sg, a0, static_cast<uint32_t>(k)), bk);
        acc[1] = mac(acc[1], sycl::select_from_group(sg, a1, static_cast<uint32_t>(k)), bk);
    }
}
inline void blk_finish_r2(const sycl::sub_group& sg, float* T, int dslot, int mslot, int out,
                          int r0, int lane) {
    float t_acc[2] = {0.0f, 0.0f};
    blk_acc_r2(sg, T, dslot, mslot, r0, lane, t_acc);
    float* op = blk_ptr(T, out) + r0 * 64 + lane;
    op[0] = -t_acc[0]; op[64] = -t_acc[1];
}

struct ScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        bf16* bf = nullptr;
        size_t bf_cap = 0;
        bf16* tmp = nullptr;   // per-WG global K/Q (prep) and S/U (recur) scratch
        size_t tmp_cap = 0;
        float* g_end = nullptr;
        size_t g_cap = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;

    ~ScratchPool() {
        for (auto& e : entries) {
            try { if (e.bf || e.tmp || e.g_end) { sycl::queue q(e.ctx, e.dev); q.wait(); } } catch (...) {}
            if (e.bf) { try { sycl::free(e.bf, e.ctx); } catch (...) {} }
            if (e.tmp) { try { sycl::free(e.tmp, e.ctx); } catch (...) {} }
            if (e.g_end) { try { sycl::free(e.g_end, e.ctx); } catch (...) {} }
        }
    }

    void acquire(sycl::queue& q, size_t need_bf, size_t need_g, size_t need_tmp,
                 bf16*& bf, float*& g_end, bf16*& tmp) {
        std::lock_guard<std::mutex> lk(mu);
        const sycl::device dev = q.get_device();
        const sycl::context ctx = q.get_context();
        Entry* found = nullptr;
        for (auto& e : entries) {
            if (e.dev == dev) { found = &e; break; }
        }
        if (!found) {
            entries.push_back(Entry{dev, ctx});
            found = &entries.back();
        } else if (found->ctx != ctx) {
            try { q.wait(); } catch (...) {}
            if (found->bf) sycl::free(found->bf, found->ctx);
            if (found->tmp) sycl::free(found->tmp, found->ctx);
            if (found->g_end) sycl::free(found->g_end, found->ctx);
            found->bf = nullptr; found->bf_cap = 0;
            found->tmp = nullptr; found->tmp_cap = 0;
            found->g_end = nullptr; found->g_cap = 0;
            found->ctx = ctx;
        }
        if (need_bf > found->bf_cap) {
            if (found->bf) { q.wait(); sycl::free(found->bf, ctx); found->bf = nullptr; found->bf_cap = 0; }
            found->bf = sycl::malloc_device<bf16>(need_bf, dev, ctx);
            if (!found->bf) throw std::runtime_error("GdnWyScratchPool: failed to allocate WY scratch");
            found->bf_cap = need_bf;
        }
        if (need_tmp > found->tmp_cap) {
            if (found->tmp) { q.wait(); sycl::free(found->tmp, ctx); found->tmp = nullptr; found->tmp_cap = 0; }
            found->tmp = sycl::malloc_device<bf16>(need_tmp, dev, ctx);
            if (!found->tmp) throw std::runtime_error("GdnWyScratchPool: failed to allocate tmp scratch");
            found->tmp_cap = need_tmp;
        }
        if (need_g > found->g_cap) {
            if (found->g_end) { q.wait(); sycl::free(found->g_end, ctx); found->g_end = nullptr; found->g_cap = 0; }
            found->g_end = sycl::malloc_device<float>(need_g, dev, ctx);
            if (!found->g_end) throw std::runtime_error("GdnWyScratchPool: failed to allocate g_end scratch");
            found->g_cap = need_g;
        }
        bf = found->bf;
        tmp = found->tmp;
        g_end = found->g_end;
    }
};

inline ScratchPool& scratch_pool() {
    static ScratchPool pool;
    return pool;
}
}  // namespace gdn_wy_dev

struct GdnWyPrepC64XmxKernel {
    static constexpr int WG = 128;
    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    sycl::ext::oneapi::bfloat16* wy_w;
    sycl::ext::oneapi::bfloat16* wy_u;
    sycl::ext::oneapi::bfloat16* wy_kd;
    sycl::ext::oneapi::bfloat16* wy_qd;
    sycl::ext::oneapi::bfloat16* wy_qk;
    float* chunk_g_end;
    int M, H_k, H_v, hv_offset, hf_v_per_k, n_chunks;
    sycl::ext::oneapi::bfloat16* kq_base;                      // [2, Hv, n_chunks, 64, 128] global tmp
    sycl::local_accessor<float, 1> T_s;                        // 64*64
    sycl::local_accessor<float, 1> G_s;                        // 64
    sycl::local_accessor<float, 1> B_s;                        // 64
    sycl::local_accessor<float, 1> E_s;                        // 64: exp(G[t])
    sycl::local_accessor<float, 1> F_s;                        // 64: exp(G_end - G[t])

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using namespace gdn_wy_dev;
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf16 = sycl::ext::oneapi::bfloat16;
        using MatA_r = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB_c = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatB_r = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int sg_id = tid >> 4;
        const int lane = tid & 15;
        const int gid = static_cast<int>(it.get_group(0));
        const int c = gid % n_chunks;
        const int hv = gid / n_chunks;
        const int hk = (hf_v_per_k > 0) ? (((hv_offset + hv) / hf_v_per_k) % H_k)
                                        : ((hv_offset + hv) % H_k);
        const int t0 = c * 64;
        const int L = (t0 + 64 <= M) ? 64 : (M - t0);
        const int i0 = sg_id * 8;
        const int bi = sg_id >> 1;
        const size_t off128 = (static_cast<size_t>(hv) * n_chunks + c) * (64 * 128);
        const size_t offkd  = (static_cast<size_t>(hv) * n_chunks + c) * (128 * 64);
        const size_t off64  = (static_cast<size_t>(hv) * n_chunks + c) * (64 * 64);
        const bf16 zero_bf = to_bf16(0.0f);

        if (tid < 64) {
            const size_t gh = static_cast<size_t>(t0 + tid) * H_v + hv;
            G_s[tid] = (tid < L) ? g[gh] : 0.0f;
            B_s[tid] = (tid < L) ? beta[gh] : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid < 64) {
            const float scan = sycl::inclusive_scan_over_group(sg, G_s[tid], sycl::plus<float>());
            G_s[tid] = scan;
            if ((tid & 15) == 15) F_s[tid >> 4] = scan;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid < 64) {
            float prefix = 0.0f;
            const int grp = tid >> 4;
            if (grp > 0) prefix += F_s[0];
            if (grp > 1) prefix += F_s[1];
            if (grp > 2) prefix += F_s[2];
            G_s[tid] += prefix;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float G_end = G_s[L - 1];
        if (tid < 64) {
            E_s[tid] = (tid < L) ? sycl::exp(G_s[tid]) : 0.0f;
            F_s[tid] = (tid < L) ? sycl::exp(G_end - G_s[tid]) : 0.0f;
        }
        if (tid == 0) chunk_g_end[static_cast<size_t>(hv) * n_chunks + c] = sycl::exp(G_end);
        it.barrier(sycl::access::fence_space::local_space);

        const size_t mat_scratch = static_cast<size_t>(H_v) * n_chunks * 64 * 128;
        bf16* Kg = kq_base + off128;                      // K / V BF16 scratch
        bf16* Qg = kq_base + mat_scratch + off128;        // Q / A_T BF16 scratch
        auto gp = [](const bf16* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        float* Tp = T_s.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto pack2 = [](bf16 a, bf16 b) -> uint32_t {
            return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(a)) |
                   (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(b)) << 16);
        };
        auto store4 = [&](bf16* p, bf16 a, bf16 b, bf16 c, bf16 d) {
            *reinterpret_cast<sycl::uint2*>(p) = sycl::uint2(pack2(a, b), pack2(c, d));
        };
        const sycl::uint2 zero4(0u, 0u);
        for (int idx4 = tid; idx4 < 64 * 32; idx4 += WG) {
            const int t = idx4 >> 5;
            const int d = (idx4 & 31) * 4;
            const size_t row4 = static_cast<size_t>(t) * 128 + d;
            if (t < L) {
                const size_t qk_row = (static_cast<size_t>(t0 + t) * H_k + hk) * 128 + d;
                const sycl::float4 qv = *reinterpret_cast<const sycl::float4*>(Q + qk_row);
                const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(K + qk_row);
                const float sc_q = gdn_wy_q_scale;
                const bf16 k0 = to_bf16(kv.x()), k1 = to_bf16(kv.y()), k2 = to_bf16(kv.z()), k3 = to_bf16(kv.w());
                const float q0 = qv.x() * sc_q, q1 = qv.y() * sc_q, q2 = qv.z() * sc_q, q3 = qv.w() * sc_q;
                const float et = E_s[t], ft = F_s[t];
                store4(Kg + row4, k0, k1, k2, k3);
                store4(Qg + row4, to_bf16(q0), to_bf16(q1), to_bf16(q2), to_bf16(q3));
                store4(wy_qd + off128 + row4, to_bf16(q0 * et), to_bf16(q1 * et), to_bf16(q2 * et), to_bf16(q3 * et));
                // Kd stored row-major [t][k] (scaled K); recur loads it as MatA col_major.
                store4(wy_kd + offkd + row4,
                       to_bf16(from_bf16(k0) * ft), to_bf16(from_bf16(k1) * ft),
                       to_bf16(from_bf16(k2) * ft), to_bf16(from_bf16(k3) * ft));
            } else {
                *reinterpret_cast<sycl::uint2*>(Kg + row4) = zero4;
                *reinterpret_cast<sycl::uint2*>(Qg + row4) = zero4;
                *reinterpret_cast<sycl::uint2*>(wy_qd + off128 + row4) = zero4;
                *reinterpret_cast<sycl::uint2*>(wy_kd + offkd + row4) = zero4;
            }
        }
        it.barrier(sycl::access::fence_space::global_and_local);

        // K·Kᵀ and Q·Kᵀ via BF16 XMX DPAS; build (I+A) lower triangle and QK.
        // Row operands (K/Q rows i0..i0+7 across K=128) are independent of jb: load once.
        MatA_r ka[8], qa[8];
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            jm::joint_matrix_load(sg, ka[kb], gp(Kg + i0 * 128 + kb * 16), 128);
            jm::joint_matrix_load(sg, qa[kb], gp(Qg + i0 * 128 + kb * 16), 128);
        }
        for (int jb = 0; jb < 4; ++jb) {
            const int jbase = jb * 16;
            if (jb <= bi) {
                MatC acc_kk, acc_qk;
                jm::joint_matrix_fill(sg, acc_kk, 0.0f);
                jm::joint_matrix_fill(sg, acc_qk, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < 8; ++kb) {
                    const int koff = kb * 16;
                    MatB_c kbm;
                    jm::joint_matrix_load(sg, kbm, gp(Kg + jbase * 128 + koff), 128);
                    jm::joint_matrix_mad(sg, acc_kk, ka[kb], kbm, acc_kk);
                    jm::joint_matrix_mad(sg, acc_qk, qa[kb], kbm, acc_qk);
                }
                float tv[8], qv[8];
                int r = 0;
                jm::joint_matrix_apply(sg, acc_kk, [&](float& x) { tv[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, acc_qk, [&](float& x) { qv[r++] = x; });
                const int j = jbase + lane;
                const float gj = G_s[j];
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int i = i0 + rr;
                    float tval = 0.0f;
                    bf16 qval = zero_bf;
                    if (i < L && j <= i) {
                        const float e = sycl::exp(G_s[i] - gj);
                        if (j < i) tval = B_s[i] * e * tv[rr];
                        else if (i == j) tval = 1.0f;
                        qval = to_bf16(e * qv[rr]);
                    } else if (i == j) {
                        tval = 1.0f;
                    }
                    Tp[i * 64 + j] = tval;
                    wy_qk[off64 + static_cast<size_t>(i) * 64 + j] = qval;
                }
            } else {
                const int j = jbase + lane;
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int i = i0 + rr;
                    Tp[i * 64 + j] = 0.0f;
                    wy_qk[off64 + static_cast<size_t>(i) * 64 + j] = zero_bf;
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Exact FP32 block-16 triangular inversion T = (I + A)^-1 (same block order as xe-serve).
        if (sg_id < 4) {
            const int slot = (sg_id * (sg_id + 3)) >> 1;
            float col_t[16];
            blk_load(blk_ptr(Tp, slot), lane, col_t);
            for (int i = 1; i < 16; ++i) {
                float s = (lane < i) ? -col_t[i] : ((lane == i) ? 1.0f : 0.0f);
                for (int m = 0; m < i; ++m) {
                    const float a_im = sycl::select_from_group(sg, col_t[i], static_cast<uint32_t>(m));
                    if (lane < m) s = mac(s, -a_im, col_t[m]);
                }
                col_t[i] = s;
            }
            blk_store(blk_ptr(Tp, slot), lane, col_t);
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id < 3) {
            float m_acc[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) m_acc[r] = 0.0f;
            if (sg_id == 0) {
                blk_acc(sg, Tp, 1, 0, m_acc);
                blk_finish(sg, Tp, 2, 1, m_acc);
            } else if (sg_id == 1) {
                blk_acc(sg, Tp, 4, 2, m_acc);
                blk_finish(sg, Tp, 5, 10, m_acc);
            } else {
                blk_acc(sg, Tp, 8, 5, m_acc);
                blk_finish(sg, Tp, 9, 12, m_acc);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        {
            const int r0 = (sg_id < 4) ? (sg_id * 4) : ((sg_id - 4) * 4);
            float m_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sg_id < 4) {
                blk_acc_r4(sg, Tp, 3, 0, r0, lane, m_acc);
                blk_acc_r4(sg, Tp, 4, 1, r0, lane, m_acc);
                float* mp = blk_ptr(Tp, 13) + r0 * 64 + lane;
                mp[0] = m_acc[0]; mp[64] = m_acc[1]; mp[128] = m_acc[2]; mp[192] = m_acc[3];
            } else {
                blk_acc_r4(sg, Tp, 7, 2, r0, lane, m_acc);
                blk_acc_r4(sg, Tp, 8, 10, r0, lane, m_acc);
                float* mp = blk_ptr(Tp, 14) + r0 * 64 + lane;
                mp[0] = m_acc[0]; mp[64] = m_acc[1]; mp[128] = m_acc[2]; mp[192] = m_acc[3];
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id < 4) blk_finish_r4(sg, Tp, 5, 13, 3, sg_id * 4, lane);
        else          blk_finish_r4(sg, Tp, 9, 14, 11, (sg_id - 4) * 4, lane);
        it.barrier(sycl::access::fence_space::local_space);

        {
            const int r0 = sg_id * 2;
            float m_acc[2] = {0.0f, 0.0f};
            blk_acc_r2(sg, Tp, 6, 0, r0, lane, m_acc);
            blk_acc_r2(sg, Tp, 7, 1, r0, lane, m_acc);
            blk_acc_r2(sg, Tp, 8, 3, r0, lane, m_acc);
            float* mp = blk_ptr(Tp, 13) + r0 * 64 + lane;
            mp[0] = m_acc[0]; mp[64] = m_acc[1];
        }
        it.barrier(sycl::access::fence_space::local_space);
        blk_finish_r2(sg, Tp, 9, 13, 6, sg_id * 2, lane);
        it.barrier(sycl::access::fence_space::local_space);

        // A_TW = T @ diag(bet * exp(G)) in Q_s (64x64 BF16), using the packed inverse slots.
        for (int idx4 = tid; idx4 < 64 * 16; idx4 += WG) {
            const int i = idx4 >> 4;
            const int j = (idx4 & 15) * 4;
            float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (i < L && j < L && j <= i) {
                const int bi2 = i >> 4, bj2 = j >> 4;
                const int sl = gdn_slot(bi2, bj2);
                const float* tp = blk_ptr(Tp, sl) + (i & 15) * 64 + (j & 15);
                tv[0] = tp[0];
                if (j + 1 <= i && j + 1 < L) tv[1] = tp[1];
                if (j + 2 <= i && j + 2 < L) tv[2] = tp[2];
                if (j + 3 <= i && j + 3 < L) tv[3] = tp[3];
            }
            bf16 out[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sc = (j + e < L) ? (B_s[j + e] * E_s[j + e]) : 0.0f;
                out[e] = to_bf16(tv[e] * sc);
            }
            store4(Qg + static_cast<size_t>(i) * 64 + j, out[0], out[1], out[2], out[3]);
        }
        it.barrier(sycl::access::fence_space::global_and_local);

        // W = A_TW @ K (2 row-groups x 4 col-groups: B reused across 4 m-blocks,
        // A reused across the SG's 2 column tiles).
        {
            const int rg = sg_id & 1;      // rows [rg*32, rg*32+31] (4 m-blocks)
            const int cg = sg_id >> 1;     // cols [cg*32, cg*32+31] (2 N tiles)
            MatB_r b[2][4];
            #pragma unroll
            for (int db = 0; db < 2; ++db) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    jm::joint_matrix_load(sg, b[db][kb],
                        gp(Kg + (kb * 16) * 128 + (cg * 2 + db) * 16), 128);
                }
            }
            for (int mb = 0; mb < 4; ++mb) {
                const int mbase = rg * 32 + mb * 8;
                MatA_r a[4];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    jm::joint_matrix_load(sg, a[kb], gp(Qg + mbase * 64 + kb * 16), 64);
                }
                #pragma unroll
                for (int db = 0; db < 2; ++db) {
                    MatC acc;
                    jm::joint_matrix_fill(sg, acc, 0.0f);
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        jm::joint_matrix_mad(sg, acc, a[kb], b[db][kb], acc);
                    }
                    float ov[8];
                    int r = 0;
                    jm::joint_matrix_apply(sg, acc, [&](float& x) { ov[r++] = x; });
                    const int col = (cg * 2 + db) * 16 + lane;
                    #pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        const int i = mbase + rr;
                        wy_w[off128 + static_cast<size_t>(i) * 128 + col] =
                            (i < L) ? to_bf16(ov[rr]) : zero_bf;
                    }
                }
            }
        }
        it.barrier(sycl::access::fence_space::global_and_local);

        // Stage V into K scratch (free after W), build A_TU = T @ diag(bet) in Q scratch.
        for (int idx4 = tid; idx4 < 64 * 32; idx4 += WG) {
            const int t = idx4 >> 5;
            const int d = (idx4 & 31) * 4;
            const size_t row4 = static_cast<size_t>(t) * 128 + d;
            if (t < L) {
                const size_t v_row = (static_cast<size_t>(t0 + t) * H_v + hv) * 128 + d;
                const sycl::float4 vv = *reinterpret_cast<const sycl::float4*>(V + v_row);
                store4(Kg + row4, to_bf16(vv.x()), to_bf16(vv.y()), to_bf16(vv.z()), to_bf16(vv.w()));
            } else {
                *reinterpret_cast<sycl::uint2*>(Kg + row4) = zero4;
            }
        }
        for (int idx4 = tid; idx4 < 64 * 16; idx4 += WG) {
            const int i = idx4 >> 4;
            const int j = (idx4 & 15) * 4;
            float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (i < L && j < L && j <= i) {
                const int bi2 = i >> 4, bj2 = j >> 4;
                const int sl = gdn_slot(bi2, bj2);
                const float* tp = blk_ptr(Tp, sl) + (i & 15) * 64 + (j & 15);
                tv[0] = tp[0];
                if (j + 1 <= i && j + 1 < L) tv[1] = tp[1];
                if (j + 2 <= i && j + 2 < L) tv[2] = tp[2];
                if (j + 3 <= i && j + 3 < L) tv[3] = tp[3];
            }
            bf16 out[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float bj = (j + e < L) ? B_s[j + e] : 0.0f;
                out[e] = to_bf16(tv[e] * bj);
            }
            store4(Qg + static_cast<size_t>(i) * 64 + j, out[0], out[1], out[2], out[3]);
        }
        it.barrier(sycl::access::fence_space::global_and_local);

        // U = A_TU @ V (same 2x4 SG tiling as W).
        {
            const int rg = sg_id & 1;
            const int cg = sg_id >> 1;
            MatB_r b[2][4];
            #pragma unroll
            for (int db = 0; db < 2; ++db) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    jm::joint_matrix_load(sg, b[db][kb],
                        gp(Kg + (kb * 16) * 128 + (cg * 2 + db) * 16), 128);
                }
            }
            for (int mb = 0; mb < 4; ++mb) {
                const int mbase = rg * 32 + mb * 8;
                MatA_r a[4];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    jm::joint_matrix_load(sg, a[kb], gp(Qg + mbase * 64 + kb * 16), 64);
                }
                #pragma unroll
                for (int db = 0; db < 2; ++db) {
                    MatC acc;
                    jm::joint_matrix_fill(sg, acc, 0.0f);
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        jm::joint_matrix_mad(sg, acc, a[kb], b[db][kb], acc);
                    }
                    float ov[8];
                    int r = 0;
                    jm::joint_matrix_apply(sg, acc, [&](float& x) { ov[r++] = x; });
                    const int col = (cg * 2 + db) * 16 + lane;
                    #pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        const int i = mbase + rr;
                        wy_u[off128 + static_cast<size_t>(i) * 128 + col] =
                            (i < L) ? to_bf16(ov[rr]) : zero_bf;
                    }
                }
            }
        }
    }
};

struct GdnWyRecurC64XmxKernel {
    static constexpr int WG = 128;
    const sycl::ext::oneapi::bfloat16* wy_w;
    const sycl::ext::oneapi::bfloat16* wy_u;
    const sycl::ext::oneapi::bfloat16* wy_kd;
    const sycl::ext::oneapi::bfloat16* wy_qd;
    const sycl::ext::oneapi::bfloat16* wy_qk;
    const float* chunk_g_end;
    float* ssm_state;
    float* out;
    int M, H_v, n_chunks;
    sycl::ext::oneapi::bfloat16* su_base;  // per-WG global S_blk[128*32] + U_blk[64*32]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using namespace gdn_wy_dev;
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf16 = sycl::ext::oneapi::bfloat16;
        using MatA = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatA_c = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::col_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int sg_id = tid >> 4;
        const int lane = tid & 15;
        const int gid = static_cast<int>(it.get_group(0));
        const int vblk = gid & 3;
        const int hv = gid >> 2;
        const int v0 = vblk * 32;
        const int i0 = sg_id * 8;

        float sA0[8], sA1[8], sB0[8], sB1[8];
        {
            const size_t kbase = static_cast<size_t>(sg_id) * 16;
            for (int r = 0; r < 8; ++r) {
                sA0[r] = ssm_state[(static_cast<size_t>(hv) * 128 + v0 + lane) * 128 + kbase + r];
                sA1[r] = ssm_state[(static_cast<size_t>(hv) * 128 + v0 + lane) * 128 + kbase + 8 + r];
                sB0[r] = ssm_state[(static_cast<size_t>(hv) * 128 + v0 + 16 + lane) * 128 + kbase + r];
                sB1[r] = ssm_state[(static_cast<size_t>(hv) * 128 + v0 + 16 + lane) * 128 + kbase + 8 + r];
            }
        }
        bf16* Sg = su_base + static_cast<size_t>(gid) * (128 * 32 + 64 * 32);
        bf16* Ug = Sg + 128 * 32;
        auto gp = [](const bf16* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const bf16 zero_bf = to_bf16(0.0f);

        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L = (t0 + 64 <= M) ? 64 : (M - t0);
            const size_t off128 = (static_cast<size_t>(hv) * n_chunks + c) * (64 * 128);
            const size_t offkd  = (static_cast<size_t>(hv) * n_chunks + c) * (128 * 64);
            const size_t off64  = (static_cast<size_t>(hv) * n_chunks + c) * (64 * 64);
            const float g_end = chunk_g_end[static_cast<size_t>(hv) * n_chunks + c];

            // 1. Pack BF16 state into S scratch [k=128][v=32] (global/L2; joint_matrix
            //    loads from local SLM are emulated by IGC with 16 scalar loads per tile,
            //    while global row_major loads compile to one hardware 2D block load).
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                Sg[(sg_id * 16 + r) * 32 + lane] = to_bf16(sA0[r]);
                Sg[(sg_id * 16 + 8 + r) * 32 + lane] = to_bf16(sA1[r]);
                Sg[(sg_id * 16 + r) * 32 + 16 + lane] = to_bf16(sB0[r]);
                Sg[(sg_id * 16 + 8 + r) * 32 + 16 + lane] = to_bf16(sB1[r]);
            }
            it.barrier(sycl::access::fence_space::global_and_local);

            // 2. ws = W @ Sᵀ and o = Qd @ Sᵀ (2 v-tiles of 16 columns each).
            MatC ws0, ws1, o0, o1;
            jm::joint_matrix_fill(sg, ws0, 0.0f);
            jm::joint_matrix_fill(sg, ws1, 0.0f);
            jm::joint_matrix_fill(sg, o0, 0.0f);
            jm::joint_matrix_fill(sg, o1, 0.0f);
            for (int kb = 0; kb < 8; ++kb) {
                const int koff = kb * 16;
                MatA aw, aq;
                MatB b0, b1;
                jm::joint_matrix_load(sg, aw, gp(wy_w + off128 + static_cast<size_t>(i0) * 128 + koff), 128);
                jm::joint_matrix_load(sg, aq, gp(wy_qd + off128 + static_cast<size_t>(i0) * 128 + koff), 128);
                jm::joint_matrix_load(sg, b0, gp(Sg + koff * 32 + 0), 32);
                jm::joint_matrix_load(sg, b1, gp(Sg + koff * 32 + 16), 32);
                jm::joint_matrix_mad(sg, ws0, aw, b0, ws0);
                jm::joint_matrix_mad(sg, ws1, aw, b1, ws1);
                jm::joint_matrix_mad(sg, o0, aq, b0, o0);
                jm::joint_matrix_mad(sg, o1, aq, b1, o1);
            }
            float wsv0[8], wsv1[8];
            {
                int r = 0;
                jm::joint_matrix_apply(sg, ws0, [&](float& x) { wsv0[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, ws1, [&](float& x) { wsv1[r++] = x; });
            }
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int i = i0 + rr;
                #pragma unroll
                for (int vt = 0; vt < 2; ++vt) {
                    const int vcol = vt * 16 + lane;
                    bf16 ubf = zero_bf;
                    if (i < L) {
                        const float ub = from_bf16(wy_u[off128 + static_cast<size_t>(i) * 128 + v0 + vcol]);
                        const float wv = (vt == 0) ? wsv0[rr] : wsv1[rr];
                        ubf = to_bf16(ub - wv);
                    }
                    Ug[i * 32 + vcol] = ubf;
                }
            }
            it.barrier(sycl::access::fence_space::global_and_local);

            // 3. o += QK @ U (causal tiles only).
            for (int tb = 0; tb < 4; ++tb) {
                const int tk = tb * 16;
                if (tk > i0 + 7) break;
                MatA aqk;
                MatB bu0, bu1;
                jm::joint_matrix_load(sg, aqk, gp(wy_qk + off64 + static_cast<size_t>(i0) * 64 + tk), 64);
                jm::joint_matrix_load(sg, bu0, gp(Ug + tk * 32 + 0), 32);
                jm::joint_matrix_load(sg, bu1, gp(Ug + tk * 32 + 16), 32);
                jm::joint_matrix_mad(sg, o0, aqk, bu0, o0);
                jm::joint_matrix_mad(sg, o1, aqk, bu1, o1);
            }
            float ov0[8], ov1[8];
            {
                int r = 0;
                jm::joint_matrix_apply(sg, o0, [&](float& x) { ov0[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, o1, [&](float& x) { ov1[r++] = x; });
            }
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int i = i0 + rr;
                if (i < L) {
                    float* op = out + (static_cast<size_t>(t0 + i) * H_v + hv) * 128 + v0;
                    op[lane] = ov0[rr];
                    op[16 + lane] = ov1[rr];
                }
            }

            // 4. S = g_end * S + Kdᵀ @ U (FP32 state, BF16 DPAS).
            MatC c00, c01, c10, c11;
            jm::joint_matrix_fill(sg, c00, 0.0f);
            jm::joint_matrix_fill(sg, c01, 0.0f);
            jm::joint_matrix_fill(sg, c10, 0.0f);
            jm::joint_matrix_fill(sg, c11, 0.0f);
            {
                int r = 0;
                jm::joint_matrix_apply(sg, c00, [&](float& x) { x = g_end * sA0[r++]; });
                r = 0;
                jm::joint_matrix_apply(sg, c01, [&](float& x) { x = g_end * sA1[r++]; });
                r = 0;
                jm::joint_matrix_apply(sg, c10, [&](float& x) { x = g_end * sB0[r++]; });
                r = 0;
                jm::joint_matrix_apply(sg, c11, [&](float& x) { x = g_end * sB1[r++]; });
            }
            for (int tb = 0; tb < 4; ++tb) {
                const int tk = tb * 16;
                MatA_c a0, a1;
                MatB bu0, bu1;
                jm::joint_matrix_load(sg, a0, gp(wy_kd + offkd + static_cast<size_t>(tk) * 128 + sg_id * 16 + 0), 128);
                jm::joint_matrix_load(sg, a1, gp(wy_kd + offkd + static_cast<size_t>(tk) * 128 + sg_id * 16 + 8), 128);
                jm::joint_matrix_load(sg, bu0, gp(Ug + tk * 32 + 0), 32);
                jm::joint_matrix_load(sg, bu1, gp(Ug + tk * 32 + 16), 32);
                jm::joint_matrix_mad(sg, c00, a0, bu0, c00);
                jm::joint_matrix_mad(sg, c01, a1, bu0, c01);
                jm::joint_matrix_mad(sg, c10, a0, bu1, c10);
                jm::joint_matrix_mad(sg, c11, a1, bu1, c11);
            }
            {
                int r = 0;
                jm::joint_matrix_apply(sg, c00, [&](float& x) { sA0[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, c01, [&](float& x) { sA1[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, c10, [&](float& x) { sB0[r++] = x; });
                r = 0;
                jm::joint_matrix_apply(sg, c11, [&](float& x) { sB1[r++] = x; });
            }
        }
        {
            const size_t kbase = static_cast<size_t>(sg_id) * 16;
            for (int r = 0; r < 8; ++r) {
                ssm_state[(static_cast<size_t>(hv) * 128 + v0 + lane) * 128 + kbase + r] = sA0[r];
                ssm_state[(static_cast<size_t>(hv) * 128 + v0 + lane) * 128 + kbase + 8 + r] = sA1[r];
                ssm_state[(static_cast<size_t>(hv) * 128 + v0 + 16 + lane) * 128 + kbase + r] = sB0[r];
                ssm_state[(static_cast<size_t>(hv) * 128 + v0 + 16 + lane) * 128 + kbase + 8 + r] = sB1[r];
            }
        }
    }
};

inline void launch_gdn_wy_prep_xmx_128_raw(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    sycl::ext::oneapi::bfloat16* wy_w, sycl::ext::oneapi::bfloat16* wy_u,
    sycl::ext::oneapi::bfloat16* wy_kd, sycl::ext::oneapi::bfloat16* wy_qd,
    sycl::ext::oneapi::bfloat16* wy_qk, float* chunk_g_end,
    sycl::ext::oneapi::bfloat16* kq_base,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k
) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const int n_chunks = (M + gdn_wy_chunk - 1) / gdn_wy_chunk;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> T_s(64 * 64, h);
        sycl::local_accessor<float, 1> G_s(64, h);
        sycl::local_accessor<float, 1> B_s(64, h);
        sycl::local_accessor<float, 1> E_s(64, h);
        sycl::local_accessor<float, 1> F_s(64, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_chunks) * H_v * GdnWyPrepC64XmxKernel::WG,
                              GdnWyPrepC64XmxKernel::WG),
            GdnWyPrepC64XmxKernel{Q, K, V, g, beta, wy_w, wy_u, wy_kd, wy_qd, wy_qk, chunk_g_end,
                                  M, H_k, H_v, hv_offset, hf_v_per_k, n_chunks, kq_base,
                                  T_s, G_s, B_s, E_s, F_s}
        );
    }));
}

inline void launch_gdn_wy_prep_xmx_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    sycl::ext::oneapi::bfloat16* wy_w, sycl::ext::oneapi::bfloat16* wy_u,
    sycl::ext::oneapi::bfloat16* wy_kd, sycl::ext::oneapi::bfloat16* wy_qd,
    sycl::ext::oneapi::bfloat16* wy_qk, float* chunk_g_end,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k
) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const int n_chunks = (M + gdn_wy_chunk - 1) / gdn_wy_chunk;
    const size_t mat = static_cast<size_t>(H_v) * n_chunks * 64 * 128;
    bf16* unused_bf = nullptr;
    float* unused_g = nullptr;
    bf16* kq_base = nullptr;
    gdn_wy_dev::scratch_pool().acquire(q, 0, 0, 2 * mat, unused_bf, unused_g, kq_base);
    launch_gdn_wy_prep_xmx_128_raw(q, Q, K, V, g, beta, wy_w, wy_u, wy_kd, wy_qd, wy_qk,
                                   chunk_g_end, kq_base, M, H_k, H_v, hv_offset, hf_v_per_k);
}

inline void launch_gdn_wy_recur_xmx_128_raw(
    sycl::queue& q,
    const sycl::ext::oneapi::bfloat16* wy_w, const sycl::ext::oneapi::bfloat16* wy_u,
    const sycl::ext::oneapi::bfloat16* wy_kd, const sycl::ext::oneapi::bfloat16* wy_qd,
    const sycl::ext::oneapi::bfloat16* wy_qk, const float* chunk_g_end,
    float* ssm_state, float* out, sycl::ext::oneapi::bfloat16* su_base, int M, int H_v
) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const int n_chunks = (M + gdn_wy_chunk - 1) / gdn_wy_chunk;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(4) * H_v * GdnWyRecurC64XmxKernel::WG,
                          GdnWyRecurC64XmxKernel::WG),
        GdnWyRecurC64XmxKernel{wy_w, wy_u, wy_kd, wy_qd, wy_qk, chunk_g_end, ssm_state, out,
                               M, H_v, n_chunks, su_base}
    ));
}

inline void launch_gdn_wy_recur_xmx_128(
    sycl::queue& q,
    const sycl::ext::oneapi::bfloat16* wy_w, const sycl::ext::oneapi::bfloat16* wy_u,
    const sycl::ext::oneapi::bfloat16* wy_kd, const sycl::ext::oneapi::bfloat16* wy_qd,
    const sycl::ext::oneapi::bfloat16* wy_qk, const float* chunk_g_end,
    float* ssm_state, float* out, int M, int H_v
) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const size_t su_elems = static_cast<size_t>(4) * H_v * (128 * 32 + 64 * 32);
    bf16* unused_bf = nullptr;
    float* unused_g = nullptr;
    bf16* su_base = nullptr;
    gdn_wy_dev::scratch_pool().acquire(q, 0, 0, su_elems, unused_bf, unused_g, su_base);
    launch_gdn_wy_recur_xmx_128_raw(q, wy_w, wy_u, wy_kd, wy_qd, wy_qk, chunk_g_end,
                                    ssm_state, out, su_base, M, H_v);
}

inline void launch_gdn_step_qwen4_wy_xmx_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k
) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const int n_chunks = (M + gdn_wy_chunk - 1) / gdn_wy_chunk;
    const size_t mat = static_cast<size_t>(H_v) * n_chunks * 64 * 128;
    const size_t qk  = static_cast<size_t>(H_v) * n_chunks * 64 * 64;
    const size_t prep_tmp = 2 * mat;
    const size_t recur_tmp = static_cast<size_t>(4) * H_v * (128 * 32 + 64 * 32);
    bf16* base = nullptr;
    float* chunk_g_end = nullptr;
    bf16* tmp = nullptr;
    gdn_wy_dev::scratch_pool().acquire(q, 4 * mat + qk, static_cast<size_t>(H_v) * n_chunks,
                                       prep_tmp + recur_tmp, base, chunk_g_end, tmp);
    bf16* wy_w  = base;
    bf16* wy_u  = wy_w + mat;
    bf16* wy_kd = wy_u + mat;
    bf16* wy_qd = wy_kd + mat;
    bf16* wy_qk = wy_qd + mat;
    launch_gdn_wy_prep_xmx_128_raw(q, Q, K, V, g, beta, wy_w, wy_u, wy_kd, wy_qd, wy_qk,
                                   chunk_g_end, tmp, M, H_k, H_v, hv_offset, hf_v_per_k);
    launch_gdn_wy_recur_xmx_128_raw(q, wy_w, wy_u, wy_kd, wy_qd, wy_qk, chunk_g_end,
                                    ssm_state, out, tmp + prep_tmp, M, H_v);
}

// Compile-time unrolled 0-spill Qwen4 GDN recurrence with optional MTP ring-slab OR lazy-replay final-only write
template <int S_CONST>
inline void launch_gdn_step_qwen4_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset = 0,
    float* state_snaps = nullptr,       // optional [(M-1), snap_stride] legacy snapshot mode
    size_t snap_stride_elems = 0,       // 0 => default H_v * S_CONST * S_CONST
    int ring_n_slabs = 0,               // >1 => zero-copy ring-slab mode on ssm_state[0..ring_n_slabs-1]
    int ring_active = 0,
    float* final_only_dst = nullptr,    // non-null => read ssm_state (untouched!), write ONLY final S_M to final_only_dst
    int hf_v_per_k = 0,
    uint32_t row_map4 = 0u              // Wave-8I: != 0 => step m reads input row nibble m (DDTree path replay, M <= 8)
) {
    if (row_map4 != 0u && M > 8) throw std::invalid_argument("launch_gdn_step_qwen4_impl: row map needs M <= 8");
    if constexpr (S_CONST == 128) {
        static const bool use_chunk_gdn = env_flag("B70_GDN_CHUNK", true);
        static const bool use_wy_xmx = env_flag("B70_GDN_WY_XMX", false);
        if (use_chunk_gdn && M >= 16 && row_map4 == 0u && ring_n_slabs <= 1 &&
            state_snaps == nullptr && final_only_dst == nullptr) {
            // WY XMX owns prefill-sized chunks; small prefill (M < 32), decode (M=1),
            // verify (M<=8) and snapshot/DDTree paths keep the legacy kernels.
            if (use_wy_xmx && M >= 32) {
                launch_gdn_step_qwen4_wy_xmx_128(q, Q, K, V, g, beta, ssm_state, out,
                                                 M, H_k, H_v, hv_offset, hf_v_per_k);
                return;
            }
            launch_gdn_chunkwise_prefill_128(q, Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k);
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int N_P = S_CONST / SG;
    const int total_rows = H_v * S_CONST;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(H_v) * S_CONST * S_CONST);

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (row >= total_rows) return;

            int h_v = row / S_CONST, j = row % S_CONST;
            int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);

            const bool ring_mode = (final_only_dst == nullptr) && (ring_n_slabs > 1);
            float* mptr = ssm_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                                    + static_cast<size_t>(row) * S_CONST;
            float m_reg[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) m_reg[p] = mptr[lane + p * SG];

            for (int m = 0; m < M; ++m) {
                const int mi = (row_map4 != 0u) ? ddt_nib(row_map4, m) : m;   // input row (DDTree path replay)
                float decay = sycl::exp(g[static_cast<size_t>(mi) * H_v + h_v]);
                float bv    = beta[static_cast<size_t>(mi) * H_v + h_v];
                float vv    = V[(static_cast<size_t>(mi) * H_v + h_v) * S_CONST + j];
                const float* kp = K + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;
                const float* qp = Q + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;

                float k_reg[N_P];
                float dot_mk = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] *= decay;
                    k_reg[p] = kp[d];
                    dot_mk += m_reg[p] * k_reg[p];
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vv - pred) * bv;

                float dot_mq = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * qp[d];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) out[(static_cast<size_t>(m) * H_v + h_v) * S_CONST + j] = o;

                if (ring_mode) {
                    int dst_slot = (ring_active + m) % ring_n_slabs;
                    float* sptr = ssm_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(row) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) sptr[lane + p * SG] = m_reg[p];
                } else if (final_only_dst == nullptr && state_snaps && m < M - 1) {
                    float* sptr = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) sptr[lane + p * SG] = m_reg[p];
                }
            }

            if (!ring_mode) {
                float* wptr = final_only_dst ? (final_only_dst + static_cast<size_t>(row) * S_CONST) : mptr;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) wptr[lane + p * SG] = m_reg[p];
            }
        }
    ));
}

// Wide-batch compile-time unrolled 0-spill Qwen4 GDN recurrence: 1 WG per (b, h_v) = B * H_v WGs
// (e.g. 32 * 32 = 1,024 WGs x 256 threads at B=32 -> 100% GPU occupancy!).
// Loads K and Q once per WG into registers and streams through S_CONST rows (8 rows/SG for S=128).
// Auto-zeroes state when d_pos[b] == 0 so slots can be reused without memset. 0 B spill / 0 B private.
template <int S_CONST>
inline void launch_gdn_step_qwen4_wide_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base,              // slot 0's [H_v, S_CONST, S_CONST] for this layer
    size_t slot_stride_elems,           // stride in floats between slot s and slot s+1
    float* out,
    int B, int H_k, int H_v, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    int hf_v_per_k = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int N_P = S_CONST / SG;
    const int num_wgs = B * H_v;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int wg_id = static_cast<int>(it.get_group(0));
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int b     = wg_id / H_v;
            int h_v   = wg_id % H_v;
            int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
            int s     = d_slots[b];
            int pos   = d_pos[b];

            float decay = sycl::exp(g[static_cast<size_t>(b) * H_v + h_v]);
            float bv    = beta[static_cast<size_t>(b) * H_v + h_v];
            const float* kp = K + (static_cast<size_t>(b) * H_k + h_k) * S_CONST;
            const float* qp = Q + (static_cast<size_t>(b) * H_k + h_k) * S_CONST;
            const float* vp = V + (static_cast<size_t>(b) * H_v + h_v) * S_CONST;
            float* op       = out + (static_cast<size_t>(b) * H_v + h_v) * S_CONST;
            float* state_h  = ssm_state_base + static_cast<size_t>(s) * slot_stride_elems
                            + static_cast<size_t>(h_v) * S_CONST * S_CONST;

            float k_reg[N_P];
            float q_reg[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                int d = lane + p * SG;
                k_reg[p] = kp[d];
                q_reg[p] = qp[d];
            }

            for (int j = sg_id; j < S_CONST; j += WG_SG) {
                float* mptr = state_h + static_cast<size_t>(j) * S_CONST;
                float m_reg[N_P];
                float dot_mk = 0.0f;
                if (pos > 0) {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] = mptr[lane + p * SG] * decay;
                        dot_mk += m_reg[p] * k_reg[p];
                    }
                } else {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] = 0.0f;
                    }
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vp[j] - pred) * bv;

                float dot_mq = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * q_reg[p];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) op[j] = o;

                #pragma unroll
                for (int p = 0; p < N_P; ++p) mptr[lane + p * SG] = m_reg[p];
            }
        }
    ));
}

inline void launch_gdn_step_qwen4_wide(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base, size_t slot_stride_elems, float* out,
    int B, int H_k, int H_v, int S, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    int hf_v_per_k = 0
) {
    if (S == 128) {
        launch_gdn_step_qwen4_wide_impl<128>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                             B, H_k, H_v, hv_offset, d_slots, d_pos, hf_v_per_k);
    } else {
        launch_gdn_step_qwen4_wide_impl<64>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                            B, H_k, H_v, hv_offset, d_slots, d_pos, hf_v_per_k);
    }
}

// Slot-aware multi-token dense wide prefill twin of the wide GDN recurrence.
// One WG per (active slot, H_v); the state registers carry across the slot's chunk
// rows in position order, matching repeated one-token launches bit-for-bit.
template <int S_CONST>
inline void launch_gdn_step_qwen4_wide_chunk_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base, size_t slot_stride_elems, float* out,
    int n_active_slots, int H_k, int H_v, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    const int32_t* d_slot_start, const int32_t* d_slot_len,
    int hf_v_per_k = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int N_P = S_CONST / SG;
    const int num_wgs = n_active_slots * H_v;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int wg_id = static_cast<int>(it.get_group(0));
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int a     = wg_id / H_v;
            int h_v   = wg_id % H_v;
            int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
            int row0  = d_slot_start[a];
            int len   = d_slot_len[a];
            int s     = d_slots[row0];
            int p0    = d_pos[row0];
            float* state_h = ssm_state_base + static_cast<size_t>(s) * slot_stride_elems
                            + static_cast<size_t>(h_v) * S_CONST * S_CONST;

            for (int j = sg_id; j < S_CONST; j += WG_SG) {
                float* mptr = state_h + static_cast<size_t>(j) * S_CONST;
                float m_reg[N_P];
                if (p0 > 0) {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) m_reg[p] = mptr[lane + p * SG];
                } else {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) m_reg[p] = 0.0f;
                }
                for (int k = 0; k < len; ++k) {
                    const size_t row = static_cast<size_t>(row0 + k);
                    float decay = sycl::exp(g[row * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)]);
                    float bv    = beta[row * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)];
                    const float* kp = K + (row * static_cast<size_t>(H_k) + static_cast<size_t>(h_k)) * S_CONST;
                    const float* qp = Q + (row * static_cast<size_t>(H_k) + static_cast<size_t>(h_k)) * S_CONST;
                    const float* vp = V + (row * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S_CONST;
                    float* op       = out + (row * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S_CONST;

                    float k_reg[N_P];
                    float q_reg[N_P];
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        int d = lane + p * SG;
                        k_reg[p] = kp[d];
                        q_reg[p] = qp[d];
                    }
                    float dot_mk = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] *= decay;
                        dot_mk += m_reg[p] * k_reg[p];
                    }
                    float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                    float delta = (vp[j] - pred) * bv;
                    float dot_mq = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] += delta * k_reg[p];
                        dot_mq += m_reg[p] * q_reg[p];
                    }
                    float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                    if (lane == 0) op[j] = o;
                }
                #pragma unroll
                for (int p = 0; p < N_P; ++p) mptr[lane + p * SG] = m_reg[p];
            }
        }
    ));
}

inline void launch_gdn_step_qwen4_wide_chunk(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base, size_t slot_stride_elems, float* out,
    int n_active_slots, int H_k, int H_v, int S, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    const int32_t* d_slot_start, const int32_t* d_slot_len,
    int hf_v_per_k = 0
) {
    if (S == 128) {
        launch_gdn_step_qwen4_wide_chunk_impl<128>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                                   n_active_slots, H_k, H_v, hv_offset, d_slots, d_pos,
                                                   d_slot_start, d_slot_len, hf_v_per_k);
    } else {
        launch_gdn_step_qwen4_wide_chunk_impl<64>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                                  n_active_slots, H_k, H_v, hv_offset, d_slots, d_pos,
                                                  d_slot_start, d_slot_len, hf_v_per_k);
    }
}

// 0-ULP Exact 7-stage Sylvester FWHT_128 in-register across a 16-lane subgroup (8 floats/lane, ZERO SLM, ZERO barriers!)
// Matches FwhtSignEsimdKernel<128> IEEE-754 operation order bit-for-bit!
inline void fwht_128_sg16_inplace(sycl::sub_group sg, int lane, float (&v)[8]) {
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    // Stages 0..3 (strides 1, 2, 4, 8): subgroup XOR shuffle
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float x = v[p];
        { float y = sycl::permute_group_by_xor(sg, x, 1u); x = ((lane & 1) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 2u); x = ((lane & 2) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 4u); x = ((lane & 4) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 8u); x = ((lane & 8) == 0) ? (x + y) : (y - x); }
        v[p] = x;
    }
    // Stage 4 (stride 16)
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[4], b = v[5]; v[4] = a + b; v[5] = a - b; }
    { float a = v[6], b = v[7]; v[6] = a + b; v[7] = a - b; }
    // Stage 5 (stride 32)
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; }
    { float a = v[1], b = v[3]; v[1] = a + b; v[3] = a - b; }
    { float a = v[4], b = v[6]; v[4] = a + b; v[6] = a - b; }
    { float a = v[5], b = v[7]; v[5] = a + b; v[7] = a - b; }
    // Stage 6 (stride 64) + 1/sqrt(128)
    { float a = v[0], b = v[4]; v[0] = (a + b) * inv_sqrt128; v[4] = (a - b) * inv_sqrt128; }
    { float a = v[1], b = v[5]; v[1] = (a + b) * inv_sqrt128; v[5] = (a - b) * inv_sqrt128; }
    { float a = v[2], b = v[6]; v[2] = (a + b) * inv_sqrt128; v[6] = (a - b) * inv_sqrt128; }
    { float a = v[3], b = v[7]; v[3] = (a + b) * inv_sqrt128; v[7] = (a - b) * inv_sqrt128; }
}

// Fused Qwen4 GDN Gated RMSNorm + Sigmoid + Block-128 Signed FWHT -> FP16 P_rot (prefill, 0 B spill!)
inline void launch_gated_rmsnorm_sigmoid_fwht_f16_strided(
    sycl::queue& q,
    const float* x, const float* z_base, int z_row_stride, int z_col_offset,
    const float* weight, const int8_t* xebit4_signs, int xebit4_sign_off,
    sycl::half* out_f16,
    int M, int Mpad, int n_heads, float eps
) {
    constexpr int SG = 16;
    constexpr int D = 128;
    const int total_heads = Mpad * n_heads;
    constexpr int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane  = static_cast<int>(sg.get_local_linear_id());
            const int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            const int m = idx / n_heads;
            const int h = idx % n_heads;
            sycl::half* op = out_f16 + static_cast<size_t>(idx) * D;
            if (m >= M) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) op[lane + p * SG] = static_cast<sycl::half>(0.0f);
                return;
            }
            const float* xp = x + static_cast<size_t>(idx) * D;
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h) * D;
            const int8_t* sp = xebit4_signs + xebit4_sign_off + h * D;
            float v[8];
            float s = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float xv = xp[lane + p * SG];
                v[p] = xv;
                s += xv * xv;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(s * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lane + p * SG;
                const float zv = zp[i];
                v[p] = v[p] * inv * weight[i] * (1.0f / (1.0f + sycl::exp(-zv))) * static_cast<float>(sp[i]);
            }
            fwht_128_sg16_inplace(sg, lane, v);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                op[lane + p * SG] = static_cast<sycl::half>(sycl::clamp(v[p], -65504.0f, 65504.0f));
            }
        }
    ));
}

// Qwen4 GDN Gated RMSNorm with SIGMOID gate (qwen4exp.cpp:719-724), reading Z from strided qkvz buffer
inline void launch_gated_rmsnorm_sigmoid_strided(
    sycl::queue& q,
    const float* x, const float* z_base, int z_row_stride, int z_col_offset,
    const float* weight, float* out,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            int m = idx / n_heads;
            int h = idx % n_heads;
            const float* xp = x + static_cast<size_t>(idx) * head_dim;
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h) * head_dim;
            float* op       = out + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = xp[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float zv = zp[i];
                op[i] = xp[i] * inv * weight[i] * (1.0f / (1.0f + sycl::exp(-zv)));
            }
        }
    ));
}

// Fused Strided GDN Conv1d + SiLU + Per-Head L2-Norm(Q, K) + Q/K/V Split (0 B spill, grf_size<128>!)
// Eliminates 2 head_l2_norm launches/layer (60 launches/step) and 60x16KB Q/K global round-trips!
// Wave-8I TREE = true (DDTree verify, ring mode): row m (depth d) takes its three taps from its own ancestors'
// inputs (qkvz_in rows) or, past the root, from the committed state held in registers, and writes its post-row
// state (its ancestor path's last three inputs) to ring slab ring_active + m. Same arithmetic as the chain.
template <int S_CONST, bool TREE = false>
struct Conv1dSiluL2NormSplitKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = S_CONST / SG; // 8 for S=128, 4 for S=64
    static constexpr int WG = S_CONST;
    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int M, H_k, H_v, qk_dim, v_dim;
    float eps;
    float* state_snaps;
    size_t snap_stride;
    int ring_n_slabs;
    int ring_active;
    sycl::local_accessor<float, 1> ssum;
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int h_tot = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int c     = h_tot * S_CONST + tid;

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        const bool is_q = (h_tot < H_k);
        const bool is_k = (!is_q) && (h_tot < 2 * H_k);
        const bool do_l2 = is_q || is_k; // uniform across WG!
        const int dst_col = is_q ? c : (is_k ? (c - qk_dim) : (c - 2 * qk_dim));

        [[maybe_unused]] const float i0 = s0, i1 = s1, i2 = s2;   // committed taps (pos0 - 3, pos0 - 2, pos0 - 1) for TREE rows
        for (int m = 0; m < M; ++m) {
            const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
            if constexpr (TREE) {
                const uint32_t anc = ddt_anc(tree, m);
                const int d = ddt_depth(tree, m);
                auto tap = [&](int x) -> float {   // input at logical offset x on row m's ancestor path
                    if (x >= 0) return qkvz_in[static_cast<size_t>(ddt_anc_at_depth(anc, x)) * in_row_stride + c];
                    return x == -3 ? i0 : (x == -2 ? i1 : i2);
                };
                s0 = tap(d - 3); s1 = tap(d - 2); s2 = tap(d - 1);
            }
            const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));

            if (do_l2) {
                const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_s;
                it.barrier(sycl::access::fence_space::local_space);
                const float v = (lane < NSG) ? ssum[lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (M > 1) it.barrier(sycl::access::fence_space::local_space);
                act *= sycl::rsqrt(tot + eps);
                if (is_q) q_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
                else      k_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
            } else {
                v_out[static_cast<size_t>(m) * v_dim + dst_col] = act;
            }

            if (ring_mode) {
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            } else if (state_snaps && m < M - 1) {
                float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            }
        }
        if (!ring_mode) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        }
    }
};

// Parallel Prefill Conv1d + SiLU + L2-Norm + Split (M >= 16, non-ring, non-snap):
// Embarrassingly parallel across all M tokens x (2*H_k + H_v) heads (zero sequential token loop!).
// Strictly race-free: reads conv_state[0..2] read-only for m < 3, then tiny tail kernel updates conv_state.
template <int S_CONST>
struct Conv1dSiluL2NormSplitPrefillKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = S_CONST / SG;
    static constexpr int WG = S_CONST;
    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    const float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int M, H_k, H_v, qk_dim, v_dim;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int m     = static_cast<int>(it.get_group(0));
        const int h_tot = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int c     = h_tot * S_CONST + tid;

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const float* st = conv_state + static_cast<size_t>(c) * 3;

        const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
        float s0, s1, s2;
        if (m >= 3) {
            s0 = qkvz_in[static_cast<size_t>(m - 3) * in_row_stride + c];
            s1 = qkvz_in[static_cast<size_t>(m - 2) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(m - 1) * in_row_stride + c];
        } else if (m == 2) {
            s0 = st[2];
            s1 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(1) * in_row_stride + c];
        } else if (m == 1) {
            s0 = st[1];
            s1 = st[2];
            s2 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
        } else {
            s0 = st[0];
            s1 = st[1];
            s2 = st[2];
        }

        const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));

        const bool is_q = (h_tot < H_k);
        const bool is_k = (!is_q) && (h_tot < 2 * H_k);
        const int dst_col = is_q ? c : (is_k ? (c - qk_dim) : (c - 2 * qk_dim));
        if (is_q || is_k) {
            const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
            if (lane == 0) ssum[sg_id] = sg_s;
            it.barrier(sycl::access::fence_space::local_space);
            const float v = (lane < NSG) ? ssum[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            act *= sycl::rsqrt(tot + eps);
            if (is_q) q_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
            else      k_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
        } else {
            v_out[static_cast<size_t>(m) * v_dim + dst_col] = act;
        }
    }
};

template <int S_CONST>
inline void launch_conv1d_silu_l2norm_split_strided(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int H_k, int H_v, float eps,
    float* state_snaps = nullptr,
    size_t snap_stride_elems = 0,
    int ring_n_slabs = 0,
    int ring_active = 0
) {
    const int qk_dim = H_k * S_CONST;
    const int v_dim  = H_v * S_CONST;
    const int n_heads_tot = 2 * H_k + H_v;
    if (M >= 16 && ring_n_slabs <= 1 && state_snaps == nullptr) {
        constexpr int WG  = Conv1dSiluL2NormSplitPrefillKernel<S_CONST>::WG;
        constexpr int NSG = Conv1dSiluL2NormSplitPrefillKernel<S_CONST>::NSG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(n_heads_tot) * WG),
                                  sycl::range<2>(1, WG)),
                Conv1dSiluL2NormSplitPrefillKernel<S_CONST>{
                    qkvz_in, in_row_stride, conv_w, conv_state,
                    q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps, ssum
                }
            );
        }));
        const int conv_dim = 2 * qk_dim + v_dim;
        constexpr int UWG = 256;
        const int uglob = ((conv_dim + UWG - 1) / UWG) * UWG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(uglob, UWG), [=](sycl::nd_item<1> it) {
            const int c = static_cast<int>(it.get_global_id(0));
            if (c >= conv_dim) return;
            float* st = conv_state + static_cast<size_t>(c) * 3;
            st[0] = qkvz_in[static_cast<size_t>(M - 3) * in_row_stride + c];
            st[1] = qkvz_in[static_cast<size_t>(M - 2) * in_row_stride + c];
            st[2] = qkvz_in[static_cast<size_t>(M - 1) * in_row_stride + c];
        }));
        return;
    }
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(2 * qk_dim + v_dim) * 3);
    constexpr int WG  = Conv1dSiluL2NormSplitKernel<S_CONST>::WG;
    constexpr int NSG = Conv1dSiluL2NormSplitKernel<S_CONST>::NSG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_heads_tot) * WG, WG),
            Conv1dSiluL2NormSplitKernel<S_CONST>{
                qkvz_in, in_row_stride, conv_w, conv_state,
                q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps,
                state_snaps, snap_stride, ring_n_slabs, ring_active, ssum
            }
        );
    }));
}

// Wave-8I DDTree verify twin of launch_conv1d_silu_l2norm_split_strided (M <= 8, ring mode: ring_n_slabs >= M).
template <int S_CONST>
inline void launch_conv1d_silu_l2norm_split_tree(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state_ring,
    float* q_out, float* k_out, float* v_out,
    int M, int H_k, int H_v, float eps,
    size_t snap_stride_elems, int ring_n_slabs, int ring_active, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || ring_n_slabs < M)
        throw std::invalid_argument("launch_conv1d_silu_l2norm_split_tree: needs a ring of >= M slabs and M == tree rows");
    const int qk_dim = H_k * S_CONST;
    const int v_dim  = H_v * S_CONST;
    const int n_heads_tot = 2 * H_k + H_v;
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(2 * qk_dim + v_dim) * 3);
    using KT = Conv1dSiluL2NormSplitKernel<S_CONST, true>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(KT::NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_heads_tot) * KT::WG, KT::WG),
            KT{qkvz_in, in_row_stride, conv_w, conv_state_ring,
               q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps,
               nullptr, snap_stride, ring_n_slabs, ring_active, ssum, tree}
        );
    }));
}

// Fused Qwen4 GDN Recurrence + Gated RMSNorm + Sigmoid Gate for decode M<=4 (grf_size<128>, 0 B spill!)
// 1 WG per V-head (64 SGs x 2 rows/SG for S=128): ZERO barriers inside the token loop (Q/K hit L1 directly!),
// ONE single WG barrier after all M tokens, then M SGs normalize all M tokens in parallel (0-ULP bit-exact!).
// Wave-8I TREE = true (DDTree verify, DC-GDN final_only_dst required): before row m the state registers are reloaded
// from tree_S[restore(m)] when row m is a later child; after row m they are stored to tree_S[save(m)] when row m has
// >= 2 children, and to final_only_dst when m == tree.final_row. tree_S = [kDdTreeSlots][H_v][S][S] floats (one
// scratch per rank shared by all layers). The recurrence and the norm are the chain's own code (0 ULP).
template <int S_CONST, bool TREE = false>
struct GdnStepNormSigQwen4Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = S_CONST / 2; // 64 SGs (1024 threads) for S=128, 32 SGs (512 threads) for S=64
    static constexpr int N_P = S_CONST / SG;  // 8 for S=128, 4 for S=64
    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    const float* z_base;
    int z_row_stride;
    int z_col_offset;
    const float* ssm_norm;
    float* ssm_state;
    float* norm_out;
    int M, H_k, H_v, hv_offset;
    int hf_v_per_k;
    float eps, q_scale;
    float* state_snaps;
    size_t snap_stride;
    int ring_n_slabs;
    int ring_active;
    float* final_only_dst;
    const int8_t* xebit4_signs; // optional: when non-null & S_CONST==128, fuses Block-128 Signed FWHT into norm_out!
    int xebit4_sign_off;
    sycl::local_accessor<float, 1> s_o; // [M * S_CONST]
    float* tree_S = nullptr;            // TREE only: [kDdTreeSlots][H_v * S_CONST * S_CONST]
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int h_v   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);

        const int j0 = sg_id;
        const int j1 = sg_id + WG_SG;
        const int row0 = h_v * S_CONST + j0;
        const int row1 = h_v * S_CONST + j1;

        const bool ring_mode = (final_only_dst == nullptr) && (ring_n_slabs > 1);
        const size_t base_off = ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u;
        float* mptr0 = ssm_state + base_off + static_cast<size_t>(row0) * S_CONST;
        float* mptr1 = ssm_state + base_off + static_cast<size_t>(row1) * S_CONST;
        float m0[N_P], m1[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            m0[p] = mptr0[lane + p * SG];
            m1[p] = mptr1[lane + p * SG];
        }

        [[maybe_unused]] const size_t tree_slot_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
        // Completely barrier-free token recurrence loop (Q/K are 512B and broadcast from L1 in 1 cycle!)
        for (int m = 0; m < M; ++m) {
            if constexpr (TREE) {
                const int rs = ddt_restore(tree, m);
                if (rs >= 0) {
                    const float* rp0 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    const float* rp1 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m0[p] = rp0[lane + p * SG];
                        m1[p] = rp1[lane + p * SG];
                    }
                }
            }
            const float decay = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
            const float bv    = beta[static_cast<size_t>(m) * H_v + h_v];
            const size_t v_base = (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            const float vv0 = V[v_base + j0];
            const float vv1 = V[v_base + j1];
            const float* kp = K + (static_cast<size_t>(m) * H_k + h_k) * S_CONST;
            const float* qp = Q + (static_cast<size_t>(m) * H_k + h_k) * S_CONST;

            float k_reg[N_P];
            float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float kv = kp[d];
                k_reg[p] = kv;
                m0[p] *= decay;
                m1[p] *= decay;
                dot_mk0 += m0[p] * kv;
                dot_mk1 += m1[p] * kv;
            }
            const float pred0 = sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>());
            const float pred1 = sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>());
            const float delta0 = (vv0 - pred0) * bv;
            const float delta1 = (vv1 - pred1) * bv;

            float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float qv = qp[d];
                m0[p] += delta0 * k_reg[p];
                m1[p] += delta1 * k_reg[p];
                dot_mq0 += m0[p] * qv;
                dot_mq1 += m1[p] * qv;
            }
            const float o0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * q_scale;
            const float o1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * q_scale;
            if (lane == 0) {
                s_o[m * S_CONST + j0] = o0;
                s_o[m * S_CONST + j1] = o1;
            }

            if constexpr (TREE) {
                const int ss = ddt_save(tree, m);
                if (ss >= 0) {
                    float* wp0 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
                if (m == tree.final_row) {
                    float* wp0 = final_only_dst + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = final_only_dst + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
            } else if (ring_mode) {
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                const size_t dst_off = static_cast<size_t>(dst_slot) * snap_stride;
                float* sptr0 = ssm_state + dst_off + static_cast<size_t>(row0) * S_CONST;
                float* sptr1 = ssm_state + dst_off + static_cast<size_t>(row1) * S_CONST;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    sptr0[lane + p * SG] = m0[p];
                    sptr1[lane + p * SG] = m1[p];
                }
            } else if (final_only_dst == nullptr && state_snaps && m < M - 1) {
                float* sptr0 = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row0) * S_CONST;
                float* sptr1 = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row1) * S_CONST;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    sptr0[lane + p * SG] = m0[p];
                    sptr1[lane + p * SG] = m1[p];
                }
            }
        }

        // Write updated state back to global memory BEFORE the single barrier to overlap latency!
        if (!TREE && !ring_mode) {
            float* wptr0 = final_only_dst ? (final_only_dst + static_cast<size_t>(row0) * S_CONST) : mptr0;
            float* wptr1 = final_only_dst ? (final_only_dst + static_cast<size_t>(row1) * S_CONST) : mptr1;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                wptr0[lane + p * SG] = m0[p];
                wptr1[lane + p * SG] = m1[p];
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        // Normalize all M tokens in parallel (1 SG per token m -> exact 0-ULP summation order!)
        if (sg_id < M) {
            const int m = sg_id;
            float ov[N_P];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float v = s_o[m * S_CONST + lane + p * SG];
                ov[p] = v;
                sq += v * v;
            }
            const float tot = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot / static_cast<float>(S_CONST) + eps);
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h_v) * S_CONST;
            float* op       = norm_out + (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            if constexpr (S_CONST == 128) {
                if (xebit4_signs != nullptr) {
                    const int8_t* sp = xebit4_signs + xebit4_sign_off + h_v * 128;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int i = lane + p * SG;
                        const float zv = zp[i];
                        ov[p] = ov[p] * inv * ssm_norm[i] * (1.0f / (1.0f + sycl::exp(-zv))) * static_cast<float>(sp[i]);
                    }
                    fwht_128_sg16_inplace(sg, lane, ov);
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        op[lane + p * SG] = ov[p];
                    }
                    return;
                }
            }
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int i = lane + p * SG;
                const float zv = zp[i];
                op[i] = ov[p] * inv * ssm_norm[i] * (1.0f / (1.0f + sycl::exp(-zv)));
            }
        }
    }
};

template <int S_CONST>
inline void launch_gdn_step_norm_sig_qwen4_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    const float* z_base, int z_row_stride, int z_col_offset,
    const float* ssm_norm,
    float* ssm_state, float* norm_out,
    int M, int H_k, int H_v, int hv_offset, float eps,
    float* state_snaps = nullptr,
    size_t snap_stride_elems = 0,
    int ring_n_slabs = 0,
    int ring_active = 0,
    float* final_only_dst = nullptr,
    int hf_v_per_k = 0,
    const int8_t* xebit4_signs = nullptr,
    int xebit4_sign_off = 0
) {
    constexpr int SG    = GdnStepNormSigQwen4Kernel<S_CONST>::SG;
    constexpr int WG_SG = GdnStepNormSigQwen4Kernel<S_CONST>::WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(H_v) * S_CONST * S_CONST);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_o(static_cast<size_t>(M) * S_CONST, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(H_v) * WG_SG * SG, WG_SG * SG),
            GdnStepNormSigQwen4Kernel<S_CONST>{
                Q, K, V, g, beta, z_base, z_row_stride, z_col_offset, ssm_norm,
                ssm_state, norm_out, M, H_k, H_v, hv_offset, hf_v_per_k, eps, q_scale,
                state_snaps, snap_stride, ring_n_slabs, ring_active, final_only_dst,
                xebit4_signs, xebit4_sign_off, s_o
            }
        );
    }));
}

// Wave-8I DDTree verify twin of launch_gdn_step_norm_sig_qwen4_impl (DC-GDN: ssm_state = S_0 slab, untouched;
// the post-state of tree.final_row goes to final_only_dst). tree_S: [kDdTreeSlots][H_v * S * S] scratch.
template <int S_CONST>
inline void launch_gdn_step_norm_sig_qwen4_tree(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    const float* z_base, int z_row_stride, int z_col_offset,
    const float* ssm_norm,
    float* ssm_state, float* norm_out,
    int M, int H_k, int H_v, int hv_offset, float eps,
    float* final_only_dst, int hf_v_per_k,
    const int8_t* xebit4_signs, int xebit4_sign_off,
    float* tree_S, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || final_only_dst == nullptr || tree_S == nullptr ||
        tree.final_row < 0 || tree.final_row >= M)
        throw std::invalid_argument("launch_gdn_step_norm_sig_qwen4_tree: invalid tree verify launch");
    using KT = GdnStepNormSigQwen4Kernel<S_CONST, true>;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_o(static_cast<size_t>(M) * S_CONST, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(H_v) * KT::WG_SG * KT::SG, KT::WG_SG * KT::SG),
            KT{Q, K, V, g, beta, z_base, z_row_stride, z_col_offset, ssm_norm,
               ssm_state, norm_out, M, H_k, H_v, hv_offset, hf_v_per_k, eps, q_scale,
               nullptr, snap_stride, 0, 0, final_only_dst,
               xebit4_signs, xebit4_sign_off, s_o, tree_S, tree}
        );
    }));
}

// Fused QSA Split(Q, Gate) + Head RMSNorm(Q) + NeoX RoPE(Q) for head_dim=256, rope_dim=64 (grf_size<128>, 0 B spill!)
// 1 SG (16 lanes) per (m, h) head: holds all 256 floats in 16 regs/lane -> 0-ULP bit-exact, eliminates 2 launches/layer!
struct QsaSplitNormRopeQ256Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 8;
    const float* q_full;
    const float* q_norm; // nullable
    float* Q_out;
    float* gate_out;
    int total_heads, n_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m (DDTree depth)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_heads) return;

        const int m = idx / n_heads;
        const int pos = pos0 + ((rope_map4 != 0u) ? ddt_nib(rope_map4, m) : m);
        const float* src_q = q_full + static_cast<size_t>(idx) * 512;
        const float* src_g = src_q + 256;
        float* dst_q = Q_out + static_cast<size_t>(idx) * 256;
        float* dst_g = gate_out + static_cast<size_t>(idx) * 256;

        float v[16];
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int i = lane + p * 16;
            const float qv = src_q[i];
            v[p] = qv;
            s += qv * qv;
            dst_g[i] = src_g[i];
        }
        if (q_norm) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * q_norm[lane + p * 16];
            }
        }
        // NeoX RoPE for rope_dim=64 (half=32): pairs (v[0], v[2]) at i=lane, and (v[1], v[3]) at i=lane+16!
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(pos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(pos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            dst_q[lane + p * 16] = v[p];
        }
    }
};

inline void launch_qsa_split_norm_rope_q(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    int M, int n_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_split_norm_rope_q: position map needs M <= 8");
    const int total_heads = M * n_heads;
    constexpr int SG = QsaSplitNormRopeQ256Kernel::SG;
    constexpr int WG_SG = QsaSplitNormRopeQ256Kernel::WG_SG;
    const int num_wgs = (total_heads + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaSplitNormRopeQ256Kernel{q_full, q_norm, Q_out, gate_out, total_heads, n_heads, pos0, eps, theta, rope_map4}
    ));
}

// Fused QSA Head RMSNorm(K) + NeoX RoPE(K) + FP16 KV Cache Write(K, V) for head_dim=256, rope_dim=64 (0 B spill!)
// Eliminates 2 launches/layer (k_norm + k_rope + kv_write_f16 -> 1 launch!) and skips intermediate d_k global writes!
struct QsaNormRopeKvWriteF16Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 8;
    const float* K_in;
    const float* V_in;
    const float* k_norm; // nullable
    sycl::half* k_cache;
    sycl::half* v_cache;
    int total_heads, n_kv_heads, pos0;
    float eps, theta;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_heads) return;

        const int m = idx / n_kv_heads;
        const int h = idx % n_kv_heads;
        const int pos = pos0 + m;
        const float* src_k = K_in + static_cast<size_t>(idx) * 256;
        const float* src_v = V_in + static_cast<size_t>(idx) * 256;
        const size_t dst_off = (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
        sycl::half* dst_k = k_cache + dst_off;
        sycl::half* dst_v = v_cache + dst_off;

        float v[16];
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int i = lane + p * 16;
            const float kv = src_k[i];
            v[p] = kv;
            s += kv * kv;
            dst_v[i] = static_cast<sycl::half>(src_v[i]);
        }
        if (k_norm) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * k_norm[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(pos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(pos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            dst_k[lane + p * 16] = static_cast<sycl::half>(v[p]);
        }
    }
};

inline void launch_qsa_norm_rope_kv_write_f16(
    sycl::queue& q,
    const float* K_in, const float* V_in, const float* k_norm,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int n_kv_heads, int pos0, float eps, float theta
) {
    const int total_heads = M * n_kv_heads;
    constexpr int SG = QsaNormRopeKvWriteF16Kernel::SG;
    constexpr int WG_SG = QsaNormRopeKvWriteF16Kernel::WG_SG;
    const int num_wgs = (total_heads + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaNormRopeKvWriteF16Kernel{K_in, V_in, k_norm, k_cache, v_cache, total_heads, n_kv_heads, pos0, eps, theta}
    ));
}

// Single-launch fused QSA Q(split+norm+RoPE) + K(norm+RoPE+f16 write) + V(f16 write) for HD=256, rope_dim=64!
// Cuts 10 launches/step (20 -> 10) with 0-ULP bit-exact parity and 0 B spill!
struct QsaPrepQkvF16Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    const float* q_full;
    const float* q_norm;
    float* Q_out;
    float* gate_out;
    const float* K_in;
    const float* V_in;
    const float* k_norm;
    sycl::half* k_cache;
    sycl::half* v_cache;
    int total_q_heads, total_all_heads, n_heads, n_kv_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m; its K/V slot stays pos0 + m

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_all_heads) return;

        const bool is_q = (idx < total_q_heads);
        const int h_idx = is_q ? idx : (idx - total_q_heads);
        const int m     = is_q ? (h_idx / n_heads) : (h_idx / n_kv_heads);
        const int pos   = pos0 + m;                                                   // K/V cache slot
        const int rpos  = (rope_map4 != 0u) ? (pos0 + ddt_nib(rope_map4, m)) : pos;   // RoPE position

        const float* src_main = is_q ? (q_full + static_cast<size_t>(h_idx) * 512)
                                     : (K_in   + static_cast<size_t>(h_idx) * 256);
        const float* norm_w   = is_q ? q_norm : k_norm;

        float v[16];
        float s = 0.0f;
        if (is_q) {
            const float* src_g = src_main + 256;
            float* dst_g = gate_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_g[i] = src_g[i];
            }
        } else {
            const int h = h_idx % n_kv_heads;
            const float* src_v = V_in + static_cast<size_t>(h_idx) * 256;
            sycl::half* dst_v = v_cache + (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_v[i] = static_cast<sycl::half>(src_v[i]);
            }
        }
        if (norm_w) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * norm_w[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(rpos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(rpos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        if (is_q) {
            float* dst_q = Q_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_q[lane + p * 16] = v[p];
            }
        } else {
            const int h = h_idx % n_kv_heads;
            sycl::half* dst_k = k_cache + (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_k[lane + p * 16] = static_cast<sycl::half>(v[p]);
            }
        }
    }
};

inline void launch_qsa_prep_qkv_f16(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    const float* K_in, const float* V_in, const float* k_norm,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int n_heads, int n_kv_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_prep_qkv_f16: position map needs M <= 8");
    const int total_q   = M * n_heads;
    const int total_all = M * (n_heads + n_kv_heads);
    constexpr int SG    = QsaPrepQkvF16Kernel::SG;
    constexpr int WG_SG = QsaPrepQkvF16Kernel::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvF16Kernel{q_full, q_norm, Q_out, gate_out, K_in, V_in, k_norm, k_cache, v_cache,
                            total_q, total_all, n_heads, n_kv_heads, pos0, eps, theta, rope_map4}
    ));
}

// Wave-8E: single-launch fused QSA prep for the quantised KV cache (HD = 256, rope_dim = 64):
//   Q heads (idx <  total_q_heads): split + RMSNorm + NeoX RoPE, exactly QsaPrepQkvF16Kernel's Q path;
//   K/V heads (idx >= total_q_heads): K RMSNorm + RoPE (QsaPrepQkvF16Kernel's math) and V, each quantised
//   per 32-element block with the per-cache codec (KVK / KVV):
//     B70_KV_Q8: amax = max |x|, d = amax / 127, sc = half(d), q = clamp(round(x / d), +-127)
//     B70_KV_Q4: amax = max |x|, d = amax / 7,   sc = half(d), nibble = round(x / d) + 8
//   so the cache bytes are those of head_rmsnorm + rope + launch_kv_write_qx (the 4-launch path it replaces).
// Lane l holds element l + 16 p (p = 0..15), so block b (elements 32b..32b+31) is v[2b] and v[2b + 1] across
// the 16 lanes and its amax is one exact sub-group max; that pair is exactly q4_0's byte (low = j, high = j+16).
// total_q_heads == 0 -> K/V only (kv_only layers). grf_size<128>, 16 floats/lane of live state (0 B spill).
template <int KVK, int KVV>
struct QsaPrepQkvQxKernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    const float* q_full;   // nullable when total_q_heads == 0
    const float* q_norm;
    float* Q_out;
    float* gate_out;
    const float* K_in;
    const float* V_in;
    const float* k_norm;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    int total_q_heads, total_all_heads, n_heads, n_kv_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m; its K/V slot stays pos0 + m
    uint16_t* k_sink = nullptr;   // q4v rev1: [slot=0][pos 0..3][kv_head][256] exact K BF16
    uint16_t* v_sink = nullptr;   // q4v rev1: exact rotated V BF16
    int sink_slots = 1;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    // One 32-value block: x0 = element lane, x1 = element 16 + lane of the block (launch_kv_write_qx's
    // quant step), stored with the per-cache codec.
    template <int KVMODE>
    static inline void quant_block32(const sycl::sub_group& sg, int lane, float x0, float x1,
                                     int8_t* dst, sycl::half* sc_dst) {
        const float a0 = sycl::fabs(x0), a1 = sycl::fabs(x1);
        const float amax = sycl::reduce_over_group(sg, (a1 > a0) ? a1 : a0, sycl::maximum<float>());
        if constexpr (KVMODE == B70_KV_Q4) {
            // Same scale bound as b70_kv_q4_quant32: |x| <= amax => |x * inv| <= 7, no clamp needed (a
            // clamp here would make IGC emit a saturating float -> i4 conversion, i.e. SPV_INTEL_int4).
            const float d = amax / 7.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const int q0 = static_cast<int>(sycl::round(x0 * inv));
            const int q1 = static_cast<int>(sycl::round(x1 * inv));
            reinterpret_cast<uint8_t*>(dst)[lane] =
                static_cast<uint8_t>((q0 + 8) | static_cast<int>((q1 + 8) << 4));
            if (lane == 0) *sc_dst = static_cast<sycl::half>(d);
        } else {
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int q0 = static_cast<int>(sycl::round(x0 * inv));
            int q1 = static_cast<int>(sycl::round(x1 * inv));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            dst[lane]      = static_cast<int8_t>(q0);
            dst[16 + lane] = static_cast<int8_t>(q1);
            if (lane == 0) *sc_dst = static_cast<sycl::half>(d);
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_all_heads) return;

        const bool is_q = (idx < total_q_heads);
        const int h_idx = is_q ? idx : (idx - total_q_heads);
        const int m     = is_q ? (h_idx / n_heads) : (h_idx / n_kv_heads);
        const int pos   = pos0 + m;                                                   // K/V cache slot
        const int rpos  = (rope_map4 != 0u) ? (pos0 + ddt_nib(rope_map4, m)) : pos;   // RoPE position

        const float* src_main = is_q ? (q_full + static_cast<size_t>(h_idx) * 512)
                                     : (K_in   + static_cast<size_t>(h_idx) * 256);
        const float* norm_w   = is_q ? q_norm : k_norm;
        // Q8_0 cache row of this (pos, kv head): 256 int8 + 8 scales (kv_blks = n_kv_heads * 8).
        const size_t kv_head = is_q ? 0 : (static_cast<size_t>(pos) * n_kv_heads + static_cast<size_t>(h_idx % n_kv_heads));

        float v[16];
        float s = 0.0f;
        if (is_q) {
            const float* src_g = src_main + 256;
            float* dst_g = gate_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_g[i] = src_g[i];
            }
        } else {
            // V: quantise block by block straight from V_in (2 live values per lane). q4v rev1
            // rotates the 256-dim head with orthonormal FWHT-256 first and keeps pos 0..3 exact.
            const float* src_v = V_in + static_cast<size_t>(h_idx) * 256;
            int8_t* dst_v = v_q8 + kv_head * ((KVV == B70_KV_Q4) ? 128u : 256u);
            sycl::half* dst_vs = v_sc + kv_head * 8;
            constexpr int VB = (KVV == B70_KV_Q4) ? 16 : 32;   // packed bytes per 32-value block
            if constexpr (KVV == B70_KV_Q4) {
                #pragma unroll
                for (int p = 0; p < 16; ++p) v[p] = src_v[lane + p * 16];
                b70_kv_fwht256_sg(sg, lane, v);
                if (v_sink && pos < B70_KV_SINK_POS) {
                    const int kvh = h_idx % n_kv_heads;
                    #pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const int d = lane + p * 16;
                        v_sink[b70_kv_sink_index(0, pos, kvh, n_kv_heads, d)] = b70_kv_f32_to_bf16(v[p]);
                    }
                }
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    quant_block32<KVV>(sg, lane, v[2 * b], v[2 * b + 1], dst_v + VB * b, dst_vs + b);
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    quant_block32<KVV>(sg, lane, src_v[32 * b + lane], src_v[32 * b + 16 + lane],
                                       dst_v + VB * b, dst_vs + b);
                }
            }
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
            }
        }
        if (norm_w) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * norm_w[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(rpos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(rpos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        if (is_q) {
            float* dst_q = Q_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_q[lane + p * 16] = v[p];
            }
        } else {
            if constexpr (KVV == B70_KV_Q4) {
                if (k_sink && pos < B70_KV_SINK_POS) {
                    const int kvh = h_idx % n_kv_heads;
                    #pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const int d = lane + p * 16;
                        k_sink[b70_kv_sink_index(0, pos, kvh, n_kv_heads, d)] = b70_kv_f32_to_bf16(v[p]);
                    }
                }
            }
            int8_t* dst_k = k_q8 + kv_head * ((KVK == B70_KV_Q4) ? 128u : 256u);
            sycl::half* dst_ks = k_sc + kv_head * 8;
            constexpr int KB = (KVK == B70_KV_Q4) ? 16 : 32;   // packed bytes per 32-value block
            quant_block32<KVK>(sg, lane, v[0],  v[1],  dst_k + 0 * KB, dst_ks + 0);
            quant_block32<KVK>(sg, lane, v[2],  v[3],  dst_k + 1 * KB, dst_ks + 1);
            quant_block32<KVK>(sg, lane, v[4],  v[5],  dst_k + 2 * KB, dst_ks + 2);
            quant_block32<KVK>(sg, lane, v[6],  v[7],  dst_k + 3 * KB, dst_ks + 3);
            quant_block32<KVK>(sg, lane, v[8],  v[9],  dst_k + 4 * KB, dst_ks + 4);
            quant_block32<KVK>(sg, lane, v[10], v[11], dst_k + 5 * KB, dst_ks + 5);
            quant_block32<KVK>(sg, lane, v[12], v[13], dst_k + 6 * KB, dst_ks + 6);
            quant_block32<KVK>(sg, lane, v[14], v[15], dst_k + 7 * KB, dst_ks + 7);
        }
    }
};

// Quantised twin of launch_qsa_prep_qkv_f16 (1 launch instead of split/norm/RoPE(Q) + norm(K) + RoPE(K) + kv_write).
template <int KVK = B70_KV_Q8, int KVV = B70_KV_Q8>
inline void launch_qsa_prep_qkv_qx(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_heads, int n_kv_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u,
    uint16_t* k_sink = nullptr, uint16_t* v_sink = nullptr, int sink_slots = 1
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_prep_qkv_qx: position map needs M <= 8");
    const int total_q   = M * n_heads;
    const int total_all = M * (n_heads + n_kv_heads);
    constexpr int SG    = QsaPrepQkvQxKernel<KVK, KVV>::SG;
    constexpr int WG_SG = QsaPrepQkvQxKernel<KVK, KVV>::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvQxKernel<KVK, KVV>{q_full, q_norm, Q_out, gate_out, K_in, V_in, k_norm, k_q8, k_sc, v_q8, v_sc,
                                     total_q, total_all, n_heads, n_kv_heads, pos0, eps, theta, rope_map4,
                                     k_sink, v_sink, sink_slots}
    ));
}

inline void launch_qsa_prep_qkv_q8(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_heads, int n_kv_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    launch_qsa_prep_qkv_qx<B70_KV_Q8, B70_KV_Q8>(q, q_full, q_norm, Q_out, gate_out, K_in, V_in, k_norm,
                                                 k_q8, k_sc, v_q8, v_sc, M, n_heads, n_kv_heads, pos0, eps, theta,
                                                 rope_map4);
}

// Quantised twin of launch_qsa_norm_rope_kv_write_f16 (kv_only layers): the same kernel with no Q heads.
template <int KVK = B70_KV_Q8, int KVV = B70_KV_Q8>
inline void launch_qsa_norm_rope_kv_write_qx(
    sycl::queue& q,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_kv_heads, int pos0, float eps, float theta,
    uint16_t* k_sink = nullptr, uint16_t* v_sink = nullptr, int sink_slots = 1
) {
    const int total_all = M * n_kv_heads;
    constexpr int SG    = QsaPrepQkvQxKernel<KVK, KVV>::SG;
    constexpr int WG_SG = QsaPrepQkvQxKernel<KVK, KVV>::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvQxKernel<KVK, KVV>{nullptr, nullptr, nullptr, nullptr, K_in, V_in, k_norm, k_q8, k_sc, v_q8, v_sc,
                                     0, total_all, 1, n_kv_heads, pos0, eps, theta, 0u, k_sink, v_sink, sink_slots}
    ));
}

inline void launch_qsa_norm_rope_kv_write_q8(
    sycl::queue& q,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_kv_heads, int pos0, float eps, float theta
) {
    launch_qsa_norm_rope_kv_write_qx<B70_KV_Q8, B70_KV_Q8>(q, K_in, V_in, k_norm, k_q8, k_sc, v_q8, v_sc,
                                                            M, n_kv_heads, pos0, eps, theta);
}

// QSA Indexer: store raw un-normed un-rotated indexer keys into circular ring buffer
inline void launch_qsa_store_k_raw(
    sycl::queue& q, const float* k_raw, float* k_raw_ring,
    int M, int pos0, int raw_ring, int idx_dim
) {
    const size_t total = static_cast<size_t>(M) * idx_dim;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        int m = static_cast<int>(g / static_cast<size_t>(idx_dim));
        int d = static_cast<int>(g % static_cast<size_t>(idx_dim));
        int slot = (pos0 + m) % raw_ring;
        k_raw_ring[static_cast<size_t>(slot) * idx_dim + d] = k_raw[g];
    }));
}

// QSA Indexer block pooling body, one 16-lane sub-group per block (mean over kpool raw keys -> RMSNorm -> partial
// NeoX RoPE (rope_dim 64) at pos_first -> F16). slot_of(t) = raw-ring slot of logical position t. Shared by the
// chain launcher and the Wave-8I DDTree launcher so both run the very same arithmetic.
template <class SlotFn>
inline void qsa_pool_block_128_vals_sg(const sycl::sub_group& sg, int lane, const float* k_raw_ring,
                                       const float* k_norm_w, float* val, int pos_first, int kpool,
                                       float inv_kp, float eps, float theta, SlotFn slot_of) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    #pragma unroll
    for (int p = 0; p < N_P; ++p) val[p] = 0.0f;

    for (int j = 0; j < kpool; ++j) {
        int slot = slot_of(pos_first + j);
        const float* kr = k_raw_ring + static_cast<size_t>(slot) * D;
        #pragma unroll
        for (int p = 0; p < N_P; ++p) val[p] += kr[lane + p * SG];
    }

    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < N_P; ++p) {
        val[p] *= inv_kp;
        ss += val[p] * val[p];
    }
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    float inv_rms = sycl::rsqrt(ss / static_cast<float>(D) + eps);
    #pragma unroll
    for (int p = 0; p < N_P; ++p) {
        val[p] = val[p] * inv_rms * k_norm_w[lane + p * SG];
    }

    // Partial NEOX RoPE (rope_dim = 64, half = 32): pairs (val[0], val[2]) and (val[1], val[3])
    {
        float f0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
        float a0 = static_cast<float>(pos_first) * f0;
        float c0 = sycl::cos(a0), s0 = sycl::sin(a0);
        float x0 = val[0], x1 = val[2];
        val[0] = x0 * c0 - x1 * s0;
        val[2] = x0 * s0 + x1 * c0;

        float f1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
        float a1 = static_cast<float>(pos_first) * f1;
        float c1 = sycl::cos(a1), s1 = sycl::sin(a1);
        float y0 = val[1], y1 = val[3];
        val[1] = y0 * c1 - y1 * s1;
        val[3] = y0 * s1 + y1 * c1;
    }
}

template <class SlotFn>
inline void qsa_pool_block_128_sg(const sycl::sub_group& sg, int lane, const float* k_raw_ring, const float* k_norm_w,
                                  sycl::half* dst, int pos_first, int kpool, float inv_kp, float eps, float theta,
                                  SlotFn slot_of) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    float val[N_P];
    qsa_pool_block_128_vals_sg(sg, lane, k_raw_ring, k_norm_w, val, pos_first, kpool, inv_kp, eps, theta, slot_of);
    #pragma unroll
    for (int p = 0; p < N_P; ++p) dst[lane + p * SG] = static_cast<sycl::half>(val[p]);
}

// E28 step 3: the same row stored as E4M3 codes plus one per-row scale (amax / 448). One byte per value keeps
// the indexer scan, which is memory bound at depth (704 MiB/rank/token at 1M), proportionally cheaper.
template <class SlotFn>
inline void qsa_pool_block_128_fp8_sg(const sycl::sub_group& sg, int lane, const float* k_raw_ring,
                                      const float* k_norm_w, uint8_t* dst_q, sycl::half* dst_scale,
                                      int pos_first, int kpool, float inv_kp, float eps, float theta,
                                      SlotFn slot_of) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    float val[N_P];
    qsa_pool_block_128_vals_sg(sg, lane, k_raw_ring, k_norm_w, val, pos_first, kpool, inv_kp, eps, theta, slot_of);
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < N_P; ++p) amax = sycl::max(amax, sycl::fabs(val[p]));
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    const float scale = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    const float inv = 1.0f / scale;
    #pragma unroll
    for (int p = 0; p < N_P; ++p) dst_q[lane + p * SG] = e4m3_encode(val[p] * inv);
    if (lane == 0) dst_scale[0] = static_cast<sycl::half>(scale);
}

// C-RHT-2b 34 B/group indexer pool (opt-in B70_QSA_INDEX=crht2b, adapted from xe-serve PR #257).
// See shared/qsa_crht2b.hpp for the host reference, constants and lane-major packing contract.
inline int qsa_crht2b_decode_s8(uint32_t code) {
    return code == 0u ? -50 : code == 1u ? -15 : code == 2u ? 15 : 50;
}

inline int qsa_crht2b_dot_lane(sycl::uint2 q, uint16_t pk) {
    const uint32_t qw[2] = {q.x(), q.y()};
    int acc = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int qv = static_cast<int>(static_cast<int8_t>((qw[p >> 2] >> (8 * (p & 3))) & 0xFFu));
        acc += qv * qsa_crht2b_decode_s8((static_cast<uint32_t>(pk) >> (2 * p)) & 3u);
    }
    return acc;
}

// prepare_q: [M, 4, 128] FP32 query -> lane-major INT8 + per-(row,head) scale/bias.
// One 16-lane subgroup per (row, head); 4 subgroups per 64-work-item work-group.
inline void launch_qsa_crht2b_prepare_q(
    sycl::queue& q,
    const float* q_idx,      // [M, 4, 128] FP32
    const float* mu,         // [128] FP32 (zero in this slice; exact bias is still applied)
    const float* rht_signs,  // [128] FP32 {-1, +1}
    int8_t* q_i8,            // [M, 4, 128] lane-major INT8
    float* q_scale,          // [M, 4] FP32
    float* q_bias,           // [M, 4] FP32
    int M
) {
    if (M <= 0) return;
    constexpr int SG = 16;
    constexpr int WG = 64;
    constexpr int SG_PER_WG = WG / SG;
    const int total = M * qsa_crht2b::kHeads;
    const int num_wgs = (total + SG_PER_WG - 1) / SG_PER_WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int idx = static_cast<int>(it.get_group(0)) * SG_PER_WG + sg_id;
            if (idx >= total) return;
            const float* qh = q_idx + static_cast<size_t>(idx) * qsa_crht2b::kDim;
            float qr[8];
            float qmu = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int d = lane + p * 16;
                const float qv = qh[d];
                qmu += qv * mu[d];
                qr[p] = qv * rht_signs[d];
            }
            qmu = sycl::reduce_over_group(sg, qmu, sycl::plus<float>()) * qsa_crht2b::kInvSqrtD;
            fwht_128_sg16_inplace(sg, lane, qr);
            float qmax = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) qmax = sycl::max(qmax, sycl::fabs(qr[p]));
            qmax = sycl::max(sycl::reduce_over_group(sg, qmax, sycl::maximum<float>()), 1e-20f);
            const float qsc = qmax * (1.0f / 127.0f);
            const float inv = 127.0f / qmax;
            int8_t* dst = q_i8 + static_cast<size_t>(idx) * qsa_crht2b::kDim + static_cast<size_t>(lane) * 8u;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float v = sycl::clamp(sycl::rint(qr[p] * inv), -127.0f, 127.0f);
                dst[p] = static_cast<int8_t>(static_cast<int>(v));
            }
            if (lane == 0) {
                q_scale[idx] = qsc * qsa_crht2b::kCb2I8Scale * qsa_crht2b::kInvSqrtD;
                q_bias[idx] = qmu;
            }
        }));
}

// Pool + RMSNorm + partial RoPE (existing reference arithmetic) -> center -> diag signs ->
// FWHT-128 -> RMS + 2-bit Lloyd-Max -> 32 B codes + FP16 RMS per block group.
inline void launch_qsa_pool_blocks_128_crht2b(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    const float* mu,
    const float* rht_signs,
    uint8_t* codes_out,       // [max_blocks, 32]
    sycl::half* rms_out,      // [max_blocks]
    int b_first, int n_new, int kpool,
    float eps, float theta
) {
    if (n_new <= 0) return;
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    const int num_wgs = (n_new + WG_SG - 1) / WG_SG;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG,
                          static_cast<size_t>(WG_SG) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int bi = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (bi >= n_new) return;
            const int b = b_first + bi;
            const int pos_first = b * kpool;
            float val[8];
            qsa_pool_block_128_vals_sg(sg, lane, k_raw_ring, k_norm_w, val, pos_first, kpool,
                                       inv_kp, eps, theta, [=](int t) { return t % raw_ring; });
            float kr[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int d = lane + p * 16;
                kr[p] = (val[p] - mu[d]) * rht_signs[d];
            }
            fwht_128_sg16_inplace(sg, lane, kr);
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) ss += kr[p] * kr[p];
            const float rms = sycl::sqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) *
                                         qsa_crht2b::kInvD + 1e-20f);
            const float inv_rms = 1.0f / rms;
            uint16_t pk = 0;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float z = kr[p] * inv_rms;
                const float a = sycl::fabs(z);
                const uint32_t hi = (a > qsa_crht2b::kLloyd2Threshold) ? 1u : 0u;
                const uint32_t code = (z < 0.0f) ? (1u - hi) : (2u + hi);
                pk = static_cast<uint16_t>(pk | (static_cast<uint16_t>(code) << (2 * p)));
            }
            uint8_t* cdst = codes_out + static_cast<size_t>(b) * qsa_crht2b::kCodeBytes;
            cdst[lane * 2] = static_cast<uint8_t>(pk & 0xFFu);
            cdst[lane * 2 + 1] = static_cast<uint8_t>(pk >> 8);
            if (lane == 0) rms_out[b] = static_cast<sycl::half>(rms);
        }));
}

// Asymmetric INT8-Q x 2-bit-K score kernel for the C-RHT-2b pool. One work-group handles one
// row and up to 128 blocks (8 subgroups x 16 blocks). Q is prepared once per score pass.
inline void launch_qsa_score_128_crht2b(
    sycl::queue& q,
    const int8_t* q_i8,       // [M, 4, 128] lane-major
    const float* q_scale,     // [M, 4]
    const float* q_bias,      // [M, 4]
    const uint8_t* k_codes,   // [max_blocks, 32]
    const sycl::half* k_rms,  // [max_blocks]
    float* scores,            // [M, stride]
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo
) {
    if (M <= 0 || scan_w <= 0) return;
    constexpr int SG = 16;
    constexpr int WG = 128;
    constexpr int SG_PER_WG = WG / SG;   // 8
    const int n_wg_x = (scan_w + WG - 1) / WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_wg_x) * WG, static_cast<size_t>(M)),
                          sycl::range<2>(WG, 1)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int m = static_cast<int>(it.get_group(1));
            const int nv = (pos0 + m + 1) / kpool;
            if (nv <= n_top_pool) return;
            const int g0 = static_cast<int>(it.get_group(0)) * WG + sg_id * SG;
            const int vis_end = std::min(scan_w, nv - b_lo);
            if (g0 >= vis_end) return;
            const int count = std::min(SG, vis_end - g0);
            const size_t qbase = static_cast<size_t>(m) * qsa_crht2b::kHeads * qsa_crht2b::kDim;
            const auto* qv = reinterpret_cast<const sycl::uint2*>(q_i8 + qbase);
            const sycl::uint2 qh0 = qv[0 * 16 + lane];
            const sycl::uint2 qh1 = qv[1 * 16 + lane];
            const sycl::uint2 qh2 = qv[2 * 16 + lane];
            const sycl::uint2 qh3 = qv[3 * 16 + lane];
            const float qsc0 = q_scale[m * 4 + 0], qsc1 = q_scale[m * 4 + 1];
            const float qsc2 = q_scale[m * 4 + 2], qsc3 = q_scale[m * 4 + 3];
            const float qb0 = q_bias[m * 4 + 0], qb1 = q_bias[m * 4 + 1];
            const float qb2 = q_bias[m * 4 + 2], qb3 = q_bias[m * 4 + 3];
            float* dst = scores + static_cast<size_t>(m) * stride + g0;
            for (int i = 0; i < count; ++i) {
                const int b = b_lo + g0 + i;
                const uint16_t pk = reinterpret_cast<const uint16_t*>(
                    k_codes + static_cast<size_t>(b) * qsa_crht2b::kCodeBytes)[lane];
                int d0 = qsa_crht2b_dot_lane(qh0, pk);
                int d1 = qsa_crht2b_dot_lane(qh1, pk);
                int d2 = qsa_crht2b_dot_lane(qh2, pk);
                int d3 = qsa_crht2b_dot_lane(qh3, pk);
                d0 = sycl::reduce_over_group(sg, d0, sycl::plus<int>());
                d1 = sycl::reduce_over_group(sg, d1, sycl::plus<int>());
                d2 = sycl::reduce_over_group(sg, d2, sycl::plus<int>());
                d3 = sycl::reduce_over_group(sg, d3, sycl::plus<int>());
                if (lane == 0) {
                    const float rms = static_cast<float>(k_rms[b]);
                    const float s0 = sycl::fmax(0.0f, sycl::fma(static_cast<float>(d0) * qsc0, rms, qb0));
                    const float s1 = sycl::fmax(0.0f, sycl::fma(static_cast<float>(d1) * qsc1, rms, qb1));
                    const float s2 = sycl::fmax(0.0f, sycl::fma(static_cast<float>(d2) * qsc2, rms, qb2));
                    const float s3 = sycl::fmax(0.0f, sycl::fma(static_cast<float>(d3) * qsc3, rms, qb3));
                    dst[i] = (s0 + s1) + (s2 + s3);
                }
            }
        }));
}

// QSA Indexer: pool newly completed blocks [b_first .. b_last_excl - 1]
// Exact match to qwen4exp.cpp:852-868 (mean over kpool -> RMSNorm -> partial NEOX RoPE=64 at pos=b*kpool -> F16)
inline void launch_qsa_pool_blocks_128(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    sycl::half* idx_k_pooled,
    int b_first, int n_new, int kpool,
    float eps, float theta
) {
    if (n_new <= 0) return;
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int WG_SG = 16;
    const int num_wgs = (n_new + WG_SG - 1) / WG_SG;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int bi    = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (bi >= n_new) return;
            int b = b_first + bi;
            int pos_first = b * kpool;
            qsa_pool_block_128_sg(sg, lane, k_raw_ring, k_norm_w, idx_k_pooled + static_cast<size_t>(b) * D,
                                  pos_first, kpool, inv_kp, eps, theta,
                                  [=](int t) { return t % raw_ring; });
        }
    ));
}

// E28 step 3: E4M3 variant of the chain launcher (one byte per pooled value + one scale per block row).
inline void launch_qsa_pool_blocks_128_fp8(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    uint8_t* idx_k_pooled_q, sycl::half* idx_k_pooled_sc,
    int b_first, int n_new, int kpool,
    float eps, float theta
) {
    if (n_new <= 0) return;
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int WG_SG = 16;
    const int num_wgs = (n_new + WG_SG - 1) / WG_SG;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int bi    = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (bi >= n_new) return;
            int b = b_first + bi;
            int pos_first = b * kpool;
            qsa_pool_block_128_fp8_sg(sg, lane, k_raw_ring, k_norm_w, idx_k_pooled_q + static_cast<size_t>(b) * D,
                                      idx_k_pooled_sc + b, pos_first, kpool, inv_kp, eps, theta,
                                      [=](int t) { return t % raw_ring; });
        }
    ));
}

// Wave-8I DDTree verify: per-row pooled copy of the block each tree row COMPLETES. Row a (logical position
// pos0 + depth(a)) completes block b = (pos0 + depth(a)) / kpool when (pos0 + depth(a) + 1) % kpool == 0; that block
// pools the raw keys of row a's own ancestor path (physical ring slots pos0 + ancestor) plus committed positions
// < pos0, exactly the keys a serial decode would have pooled. Output: tree_pooled[a][128] (rows that complete no
// block are left untouched and never read). The committed idx_k_pooled is not written during a tree verify.
inline void launch_qsa_pool_blocks_128_tree(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    sycl::half* tree_pooled,   // [kDdTreeRows][128]
    int pos0, int kpool, float eps, float theta, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_pool_blocks_128_tree: tree rows");
    constexpr int SG = 16;
    constexpr int D = 128;
    const int n = tree.n;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    const DdTreePlan t = tree;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(kDdTreeRows) * SG, static_cast<size_t>(kDdTreeRows) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int a    = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            if (a >= n) return;
            const int lp = pos0 + ddt_depth(t, a);   // logical position of row a
            if (((lp + 1) % kpool) != 0) return;
            const int b = lp / kpool;
            const uint32_t anc = ddt_anc(t, a);
            qsa_pool_block_128_sg(sg, lane, k_raw_ring, k_norm_w, tree_pooled + static_cast<size_t>(a) * D,
                                  b * kpool, kpool, inv_kp, eps, theta,
                                  [=](int lt) {
                                      const int phys = (lt < pos0) ? lt : (pos0 + ddt_anc_at_depth(anc, lt - pos0));
                                      return phys % raw_ring;
                                  });
        }
    ));
}

// XMX FP16 QSA indexer score: port of xe-serve qwen4_qsa_indexer_score_xmx_bf16_nb4.
// One WG = 8 SGs; every SG owns the same 16 queries (one per lane) and 4 DPAS tiles of 8 K-blocks.
// MatA = K[8 blocks, 16 dims] (loaded directly from the F16 pool), MatB = Q[16 dims, 16 queries]
// (loaded directly from the converted F16 Q scratch via hardware 2D block loads; SLM staging cost more
// instructions than the matrix loads themselves), MatC = 4 heads x 4 tiles (8 blocks x 16 queries).
// Each lane's 8 accumulator elements are the 8 block rows for its query; relu per head, sum, * 1/sqrt(128).
struct QsaScore128XmxKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int D = 128;
    static constexpr int HEADS = 4;
    static constexpr int BLOCKS_PER_SG = 32;   // 4 tiles x 8 blocks
    static constexpr int BLOCKS_PER_WG = NSG * BLOCKS_PER_SG; // 256

    const sycl::half* q_f16;   // [Mpad, 4, 128] F16 (Mpad rounded up to 16)
    const sycl::half* k_pool;  // [rows, 128] F16, already offset by b_lo
    const sycl::half* k_scale; // [rows] per-block E4M3 row scale after head sum (null for F16)
    float* scores;             // [M, stride] FP32
    int M, pos0, kpool, n_top_pool, b_lo, scan_w, stride;
    sycl::local_accessor<float, 1> st_slm; // [NSG][16][17] coalesced score store transpose

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int g_wg  = static_cast<int>(it.get_group(0)) * BLOCKS_PER_WG;
        const int m_wg  = static_cast<int>(it.get_group(1)) * 16;
        const int m     = m_wg + lane;
        const int g0    = g_wg + sg_id * BLOCKS_PER_SG;

        const int comp_abs = (m < M) ? (pos0 + m + 1) / kpool : 0;
        const int comp_rel = (m < M && comp_abs > n_top_pool) ? (comp_abs - b_lo) : 0;
        const int max_cg = sycl::reduce_over_group(sg, comp_rel, sycl::maximum<int>());
        if (max_cg <= 0 || g_wg >= max_cg || g_wg >= scan_w) return;
        if (g0 >= max_cg || g0 >= scan_w) return;

        MatC a00, a01, a02, a03;
        MatC a10, a11, a12, a13;
        MatC a20, a21, a22, a23;
        MatC a30, a31, a32, a33;
        jm::joint_matrix_fill(sg, a00, 0.0f); jm::joint_matrix_fill(sg, a01, 0.0f);
        jm::joint_matrix_fill(sg, a02, 0.0f); jm::joint_matrix_fill(sg, a03, 0.0f);
        jm::joint_matrix_fill(sg, a10, 0.0f); jm::joint_matrix_fill(sg, a11, 0.0f);
        jm::joint_matrix_fill(sg, a12, 0.0f); jm::joint_matrix_fill(sg, a13, 0.0f);
        jm::joint_matrix_fill(sg, a20, 0.0f); jm::joint_matrix_fill(sg, a21, 0.0f);
        jm::joint_matrix_fill(sg, a22, 0.0f); jm::joint_matrix_fill(sg, a23, 0.0f);
        jm::joint_matrix_fill(sg, a30, 0.0f); jm::joint_matrix_fill(sg, a31, 0.0f);
        jm::joint_matrix_fill(sg, a32, 0.0f); jm::joint_matrix_fill(sg, a33, 0.0f);

        auto gp = [](const hf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const hf* kp = k_pool + static_cast<size_t>(g0) * D;
        const int mpad = ((M + 15) / 16) * 16;
        const size_t q_plane = static_cast<size_t>(mpad) * HEADS * D;
        const hf* qp = q_f16 + static_cast<size_t>(m_wg) * HEADS * D;
        const hf* qlp = q_f16 + q_plane + static_cast<size_t>(m_wg) * HEADS * D;
        for (int d = 0; d < D; d += 16) {
            MatB qb0, qb1, qb2, qb3, ql0, ql1, ql2, ql3;
            jm::joint_matrix_load(sg, qb0, gp(qp + 0 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, qb1, gp(qp + 1 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, qb2, gp(qp + 2 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, qb3, gp(qp + 3 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, ql0, gp(qlp + 0 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, ql1, gp(qlp + 1 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, ql2, gp(qlp + 2 * D + d), HEADS * D);
            jm::joint_matrix_load(sg, ql3, gp(qlp + 3 * D + d), HEADS * D);
            {
                MatA ka;
                jm::joint_matrix_load(sg, ka, gp(kp + 0 * 8 * D + d), D);
                jm::joint_matrix_mad(sg, a00, ka, qb0, a00);
                jm::joint_matrix_mad(sg, a01, ka, qb1, a01);
                jm::joint_matrix_mad(sg, a02, ka, qb2, a02);
                jm::joint_matrix_mad(sg, a03, ka, qb3, a03);
                jm::joint_matrix_mad(sg, a00, ka, ql0, a00);
                jm::joint_matrix_mad(sg, a01, ka, ql1, a01);
                jm::joint_matrix_mad(sg, a02, ka, ql2, a02);
                jm::joint_matrix_mad(sg, a03, ka, ql3, a03);
            }
            {
                MatA ka;
                jm::joint_matrix_load(sg, ka, gp(kp + 1 * 8 * D + d), D);
                jm::joint_matrix_mad(sg, a10, ka, qb0, a10);
                jm::joint_matrix_mad(sg, a11, ka, qb1, a11);
                jm::joint_matrix_mad(sg, a12, ka, qb2, a12);
                jm::joint_matrix_mad(sg, a13, ka, qb3, a13);
                jm::joint_matrix_mad(sg, a10, ka, ql0, a10);
                jm::joint_matrix_mad(sg, a11, ka, ql1, a11);
                jm::joint_matrix_mad(sg, a12, ka, ql2, a12);
                jm::joint_matrix_mad(sg, a13, ka, ql3, a13);
            }
            {
                MatA ka;
                jm::joint_matrix_load(sg, ka, gp(kp + 2 * 8 * D + d), D);
                jm::joint_matrix_mad(sg, a20, ka, qb0, a20);
                jm::joint_matrix_mad(sg, a21, ka, qb1, a21);
                jm::joint_matrix_mad(sg, a22, ka, qb2, a22);
                jm::joint_matrix_mad(sg, a23, ka, qb3, a23);
                jm::joint_matrix_mad(sg, a20, ka, ql0, a20);
                jm::joint_matrix_mad(sg, a21, ka, ql1, a21);
                jm::joint_matrix_mad(sg, a22, ka, ql2, a22);
                jm::joint_matrix_mad(sg, a23, ka, ql3, a23);
            }
            {
                MatA ka;
                jm::joint_matrix_load(sg, ka, gp(kp + 3 * 8 * D + d), D);
                jm::joint_matrix_mad(sg, a30, ka, qb0, a30);
                jm::joint_matrix_mad(sg, a31, ka, qb1, a31);
                jm::joint_matrix_mad(sg, a32, ka, qb2, a32);
                jm::joint_matrix_mad(sg, a33, ka, qb3, a33);
                jm::joint_matrix_mad(sg, a30, ka, ql0, a30);
                jm::joint_matrix_mad(sg, a31, ka, ql1, a31);
                jm::joint_matrix_mad(sg, a32, ka, ql2, a32);
                jm::joint_matrix_mad(sg, a33, ka, ql3, a33);
            }
        }

        constexpr float inv_s = 0.08838834764831845f;
        auto relu = [&](MatC& mat) {
            jm::joint_matrix_apply(sg, mat, [](float& x) { x = (x > 0.0f) ? x : 0.0f; });
        };
        auto add = [&](MatC& dst, MatC& src) {
            jm::joint_matrix_apply(sg, dst, src, [](float& x, float& y) { x += y; });
        };
        float* st_sg = &st_slm[0] + static_cast<size_t>(sg_id) * (16 * 17);
        auto store_tile_slm = [&](MatC& mat, int r_off) {
            int r = 0;
            jm::joint_matrix_apply(sg, mat, [&](float& x) {
                st_sg[lane * 17 + r_off + r] = x * inv_s;
                ++r;
            });
        };
        auto finish_tile_slm = [&](MatC& h0, MatC& h1, MatC& h2, MatC& h3, int r_off) {
            relu(h0); relu(h1); relu(h2); relu(h3);
            add(h0, h1); add(h0, h2); add(h0, h3);
            store_tile_slm(h0, r_off);
        };
        const int r_lim = sycl::min(16, M - m_wg);
        auto write_half = [&](int g_base) {
            const int g_col = g_base + lane;
            const bool g_ok = (g_col < scan_w && g_col < stride);
            // E4M3 rows carry one non-negative scale per block: multiplying after the
            // ReLU/head sum is the same arithmetic with the scale kept in FP32.
            const float kscale = (g_ok && k_scale != nullptr)
                ? static_cast<float>(k_scale[g_col]) : 1.0f;
            for (int rr = 0; rr < r_lim; ++rr) {
                const int mrow = m_wg + rr;
                const int ca = (pos0 + mrow + 1) / kpool;
                const int cr = (ca > n_top_pool) ? (ca - b_lo) : 0;
                if (g_ok && g_col < cr) {
                    scores[static_cast<size_t>(mrow) * stride + g_col] = st_sg[rr * 17 + lane] * kscale;
                }
            }
        };
        // Intra-SG SLM transpose: 16 scattered 4B stores -> coalesced 64B bursts along stride,
        // bit-identical values; 8.5 KiB total, no WG barriers.
        finish_tile_slm(a00, a01, a02, a03, 0);
        finish_tile_slm(a10, a11, a12, a13, 8);
        sycl::group_barrier(sg);
        write_half(g0);
        sycl::group_barrier(sg);
        finish_tile_slm(a20, a21, a22, a23, 0);
        finish_tile_slm(a30, a31, a32, a33, 8);
        sycl::group_barrier(sg);
        write_half(g0 + 16);
    }
};

// Convert the FP32 indexer Q [M, 4, 128] to a two-plane F16 scratch [2*Mpad, 4, 128] (Mpad rounded
// up to 16): plane 0 = F16 high part, plane 1 = F16 residual (q - hi). Two DPAS passes recover ~20
// mantissa bits and keep top-k selection/quality on the FP32 reference; the score kernel loads MatB
// with hardware 2D block loads instead of scalar SLM reads.
inline void launch_qsa_q_f16_convert(
    sycl::queue& q,
    const float* q_idx,      // [M, 4, 128] FP32
    sycl::half* q_f16,       // [Mpad, 4, 128] F16
    int M, int Mpad
) {
    if (M <= 0) return;
    constexpr int WG = 256;
    const size_t total = static_cast<size_t>(M) * 4 * 128;
    const size_t padded = static_cast<size_t>(Mpad) * 4 * 128;
    const size_t num_wgs = (padded + WG - 1) / WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG, WG),
        [=](sycl::nd_item<1> it) {
            const size_t idx = static_cast<size_t>(it.get_group(0)) * WG + it.get_local_linear_id();
            if (idx < padded) {
                const float v = (idx < total) ? q_idx[idx] : 0.0f;
                const sycl::half hi = static_cast<sycl::half>(v);
                q_f16[idx] = hi;
                const uint16_t hb = sycl::bit_cast<uint16_t>(hi);
                const uint32_t sign = static_cast<uint32_t>(hb & 0x8000u) << 16;
                uint32_t exp = (hb >> 10) & 0x1Fu;
                uint32_t mant = hb & 0x03FFu;
                uint32_t bits = 0u;
                if (exp == 0u) {
                    if (mant != 0u) {
                        exp = 1u;
                        while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
                        mant &= 0x03FFu;
                        bits = sign | ((exp + 112u) << 23) | (mant << 13);
                    } else {
                        bits = sign;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                const float hi_f = sycl::bit_cast<float>(bits);
                q_f16[padded + idx] = static_cast<sycl::half>(v - hi_f);
            }
        }
    ));
}

// E4M3 indexer codes -> F16 scratch for the XMX score kernel. Every E4M3 code decodes
// exactly to F16 (3 mantissa bits), so the scratch holds the code value and the XMX
// kernel applies the row scale (amax/448) once per block after the ReLU/head sum.
inline void launch_qsa_e4m3_codes_to_f16(
    sycl::queue& q,
    const uint8_t* k_pooled_q,   // [max_blocks, 128] E4M3
    sycl::half* dst,             // [scan_w + pad, 128] F16
    int b_lo, int scan_w
) {
    if (scan_w <= 0) return;
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    constexpr int WG_SG = 16;
    const int num_wgs = (scan_w + WG_SG - 1) / WG_SG;
    const uint8_t* src_q = k_pooled_q + static_cast<size_t>(b_lo) * D;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int bi = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (bi >= scan_w) return;
            const uint8_t* kq = src_q + static_cast<size_t>(bi) * D;
            sycl::half* out = dst + static_cast<size_t>(bi) * D;
            #pragma unroll
            for (int p = 0; p < N_P; ++p)
                out[lane + p * SG] = static_cast<sycl::half>(e4m3_to_f32(kq[lane + p * SG]));
        }
    ));
}

inline void launch_qsa_score_128_xmx(
    sycl::queue& q,
    const sycl::half* q_f16,   // [Mpad, 4, 128] F16
    const sycl::half* k_pooled,// [rows, 128] F16 (pool + b_lo*D or code scratch)
    float* scores,             // [M, stride] FP32
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo,
    const sycl::half* k_scale = nullptr  // [rows] E4M3 row scale, offset to b_lo (null for F16)
) {
    if (M <= 0 || scan_w <= 0) return;
    const int n_gx = (scan_w + QsaScore128XmxKernel::BLOCKS_PER_WG - 1) /
                     QsaScore128XmxKernel::BLOCKS_PER_WG;
    const int n_qb = (M + 15) / 16;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> st_slm(
            QsaScore128XmxKernel::NSG * 16 * 17, h);
        const sycl::nd_range<2> nr(
            sycl::range<2>(static_cast<size_t>(n_gx),
                           static_cast<size_t>(n_qb) * QsaScore128XmxKernel::NSG * QsaScore128XmxKernel::SG),
            sycl::range<2>(1, QsaScore128XmxKernel::NSG * QsaScore128XmxKernel::SG));
        h.parallel_for(nr, QsaScore128XmxKernel{q_f16, k_pooled, k_scale, scores, M, pos0, kpool, n_top_pool,
                                                b_lo, scan_w, stride, st_slm});
    }));
}

// Decode M=1 bit-exact score kernel: one SG owns a block column, preloads the 4-head Q row into
// registers once and walks blocks with a grid-stride loop (at most 4096 SGs / 256 WGs). Keeps the
// scalar lane/head accumulation order and E4M3/F16 values bit-identical to the M<=8 kernel.
template <bool FP8>
inline void launch_qsa_score_128_decode_m1(
    sycl::queue& q,
    const float* q_idx,          // [1, 4, 128]
    const sycl::half* k_pooled,  // [max_blocks, 128] F16 pool (null when fp8)
    const uint8_t* k_pooled_q,   // [max_blocks, 128] E4M3 codes (null when F16)
    const sycl::half* k_pooled_sc, // [max_blocks] per-row E4M3 scale
    float* scores,               // [1, stride]
    int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo
) {
    (void)stride;
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    constexpr int WG_SG = 16;
    const int nv = (pos0 + 1) / kpool;
    if (nv <= n_top_pool || scan_w <= 0) return;
    const int num_sgs = scan_w < 4096 ? scan_w : 4096;
    const int num_wgs = (num_sgs + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane  = static_cast<int>(sg.get_local_linear_id());
            const int total_sgs = num_wgs * WG_SG;
            const int g0 = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            float qv[4][N_P];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float* qp = q_idx + static_cast<size_t>(h) * D;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) qv[h][p] = qp[lane + p * SG];
            }
            for (int g = g0; g < scan_w; g += total_sgs) {
                const int b = b_lo + g;
                if (b >= nv) continue;
                float kv[N_P];
                if constexpr (FP8) {
                    const uint8_t* kq = k_pooled_q + static_cast<size_t>(b) * D;
                    const float ksc = static_cast<float>(k_pooled_sc[b]);
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) kv[p] = e4m3_to_f32(kq[lane + p * SG]) * ksc;
                } else {
                    const sycl::half* kp = k_pooled + static_cast<size_t>(b) * D;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) kv[p] = static_cast<float>(kp[lane + p * SG]);
                }
                float total_s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) dot += qv[h][p] * kv[p];
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (dot > 0.0f) total_s += dot;
                }
                if (lane == 0) scores[static_cast<size_t>(g)] = total_s * scale;
            }
        }
    ));
}

// Decode/verify (M <= 8) bit-exact score kernel: one SG owns a block column and scores every row
// against one K_pooled read, preserving the scalar lane/head accumulation order exactly.
// E4M3 pools are dequantized once per block, same values as the legacy per-(m, b) kernel.
inline void launch_qsa_score_128_decode_scalar(
    sycl::queue& q,
    const float* q_idx,          // [M, idx_n_head, 128]
    const sycl::half* k_pooled,  // [max_blocks, 128] F16 pool (null when fp8)
    const uint8_t* k_pooled_q,   // [max_blocks, 128] E4M3 codes (null when F16)
    const sycl::half* k_pooled_sc, // [max_blocks] per-row E4M3 scale
    float* scores,               // [M, stride]
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head
) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    constexpr int WG_SG = 16;
    const int num_wgs = (scan_w + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int g     = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (g >= scan_w) return;
            int b = b_lo + g;

            const sycl::half* kp = k_pooled ? k_pooled + static_cast<size_t>(b) * D : nullptr;
            const uint8_t* kq = k_pooled_q ? k_pooled_q + static_cast<size_t>(b) * D : nullptr;
            float ksc = k_pooled_q ? static_cast<float>(k_pooled_sc[b]) : 0.0f;
            float kv[N_P];
            if (kq) {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = e4m3_to_f32(kq[lane + p * SG]) * ksc;
            } else {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = static_cast<float>(kp[lane + p * SG]);
            }

            for (int m = 0; m < M; ++m) {
                int nv = (pos0 + m + 1) / kpool;
                if (nv <= n_top_pool || b >= nv) continue;
                float total_s = 0.0f;
                for (int h = 0; h < idx_n_head; ++h) {
                    const float* qp = q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) dot += qp[lane + p * SG] * kv[p];
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (dot > 0.0f) total_s += dot;
                }
                if (lane == 0) scores[static_cast<size_t>(m) * stride + static_cast<size_t>(g)] = total_s * scale;
            }
        }
    ));
}

// QSA Indexer Scoring: score[m, b] = (1/sqrt(128)) * sum_{h=0..idx_n_head-1} max(dot(q_idx[m,h], idx_k_pooled[b]), 0)
// Wave-8I TREE: row m sits at logical position pos0 + depth(m); a visible block that contains positions >= pos0 is
// read from tree_pooled[ancestor of m that completed it] instead of the committed idx_k_pooled.
// E28: only blocks [b_lo, b_lo + scan_w) are scored into a row of `stride` columns; the single-shot path passes
// b_lo = 0, scan_w = stride = visible blocks. When k_pooled_q != nullptr the committed pool is E4M3 + per-row
// scale (step 3) and is dequantized on read; the tree scratch stays F16.
template <bool TREE>
inline void launch_qsa_score_128_impl(
    sycl::queue& q,
    const float* q_idx,          // [M, idx_n_head, 128]
    const sycl::half* k_pooled,  // [max_blocks, 128] F16 pool (null when fp8)
    const uint8_t* k_pooled_q,   // [max_blocks, 128] E4M3 codes (null when F16)
    const sycl::half* k_pooled_sc, // [max_blocks] per-row E4M3 scale
    float* scores,               // [M, stride]
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head,
    [[maybe_unused]] DdTreePlan tree, [[maybe_unused]] const sycl::half* tree_pooled,
    [[maybe_unused]] sycl::half* q_f16_scratch,
    [[maybe_unused]] sycl::half* k_f16_scratch
) {
    qsa_score_check_launch(M, scan_w);
    constexpr int SG = 16;
    constexpr int D = 128;
    static const bool use_xmx = env_flag("B70_QSA_IDX_XMX", false);
    if constexpr (!TREE) {
        static const bool use_decode_scalar = env_flag("B70_QSA_IDX_DECODE_SCALAR", false);
        if (use_decode_scalar && M >= 1 && M <= 8 && scan_w > 0 &&
            (k_pooled != nullptr || k_pooled_q != nullptr)) {
            if (M == 1 && idx_n_head == 4) {
                if (k_pooled_q != nullptr) {
                    launch_qsa_score_128_decode_m1<true>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc,
                                                         scores, pos0, kpool, n_top_pool, scan_w, stride, b_lo);
                } else {
                    launch_qsa_score_128_decode_m1<false>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc,
                                                          scores, pos0, kpool, n_top_pool, scan_w, stride, b_lo);
                }
            } else {
                launch_qsa_score_128_decode_scalar(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc, scores,
                                                   M, pos0, kpool, n_top_pool, scan_w, stride, b_lo, idx_n_head);
            }
            return;
        }
        // Tombstone: small-M (M=1..8) XMX indexer score with two-plane F16 Q (QsaScore128XmxSmallMKernel) was
        // tried 2026-12-14: 60K decode -1.54% ms/step (below 2-3% threshold), 4K slightly worse; quality green
        // (PPL -0.06%, greedy 100%, md5/needle match). Not enabled: decode/verify stays on the bit-exact scalar path.
        // The XMX path owns prefill-sized batches (4 heads) for both pool formats; E4M3 is
        // dequantized into the F16 scratch before the same kernel. Decode/verify (M <= 8) and
        // the DDTree verify scratch stay on the scalar kernel.
        if (use_xmx && qsa_score_xmx_eligible(
                M, idx_n_head, scan_w,
                k_pooled != nullptr,
                k_pooled_q != nullptr && k_pooled_sc != nullptr,
                q_f16_scratch != nullptr, k_f16_scratch != nullptr)) {
            const int mpad = ((M + 15) / 16) * 16;
            launch_qsa_q_f16_convert(q, q_idx, q_f16_scratch, M, mpad);
            const sycl::half* k_xmx;
            const sycl::half* k_scale = nullptr;
            if (k_pooled != nullptr) {
                k_xmx = k_pooled + static_cast<size_t>(b_lo) * D;
            } else {
                launch_qsa_e4m3_codes_to_f16(q, k_pooled_q, k_f16_scratch, b_lo, scan_w);
                k_xmx = k_f16_scratch;
                k_scale = k_pooled_sc + b_lo;
            }
            launch_qsa_score_128_xmx(q, q_f16_scratch, k_xmx, scores,
                                     M, pos0, kpool, n_top_pool, scan_w, stride, b_lo, k_scale);
            return;
        }
    }
    constexpr int N_P = D / SG; // 8
    constexpr int WG_SG = 16;
    const int total = M * scan_w;
    const int num_wgs = (total + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int mb    = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (mb >= total) return;
            int m = mb / scan_w;
            int b = b_lo + (mb % scan_w);
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            int nv = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool || b >= nv) return;

            const sycl::half* kp = k_pooled ? k_pooled + static_cast<size_t>(b) * D : nullptr;
            const uint8_t* kq = k_pooled_q ? k_pooled_q + static_cast<size_t>(b) * D : nullptr;
            float ksc = k_pooled_q ? static_cast<float>(k_pooled_sc[b]) : 0.0f;
            if constexpr (TREE) {
                const int last = b * kpool + kpool - 1;
                if (last >= pos0) {
                    kp = tree_pooled + static_cast<size_t>(ddt_anc_at_depth(ddt_anc(tree, m), last - pos0)) * D;
                    kq = nullptr;
                }
            }
            float kv[N_P];
            if (kq) {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = e4m3_to_f32(kq[lane + p * SG]) * ksc;
            } else {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = static_cast<float>(kp[lane + p * SG]);
            }

            float total_s = 0.0f;
            for (int h = 0; h < idx_n_head; ++h) {
                const float* qp = q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D;
                float dot = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) dot += qp[lane + p * SG] * kv[p];
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (dot > 0.0f) total_s += dot;
            }
            if (lane == 0) scores[static_cast<size_t>(m) * stride + static_cast<size_t>(b - b_lo)] = total_s * scale;
        }
    ));
}

inline void launch_qsa_score_128(
    sycl::queue& q,
    const float* q_idx,         // [M, idx_n_head, 128]
    const sycl::half* k_pooled, // [max_blocks, 128]
    float* scores,              // [M, n_pool_stride]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head,
    const uint8_t* k_pooled_q = nullptr, const sycl::half* k_pooled_sc = nullptr,
    sycl::half* q_f16_scratch = nullptr, sycl::half* k_f16_scratch = nullptr
) {
    launch_qsa_score_128_impl<false>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc, scores, M, pos0, kpool, n_top_pool,
                                     n_pool_stride, n_pool_stride, 0, idx_n_head, DdTreePlan{}, nullptr,
                                     q_f16_scratch, k_f16_scratch);
}

inline void launch_qsa_score_128_tree(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, const sycl::half* tree_pooled, float* scores,
    int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head, const DdTreePlan& tree,
    const uint8_t* k_pooled_q = nullptr, const sycl::half* k_pooled_sc = nullptr
) {
    if (tree.n < 2 || tree.n > kDdTreeRows || tree_pooled == nullptr)
        throw std::invalid_argument("launch_qsa_score_128_tree: invalid tree launch");
    launch_qsa_score_128_impl<true>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc, scores, tree.n, pos0, kpool,
                                    n_top_pool, n_pool_stride, n_pool_stride, 0, idx_n_head, tree, tree_pooled,
                                    nullptr, nullptr);
}

// E28 chunked scoring: blocks [b_lo, b_lo + scan_w) into a row of `stride` columns (>= cap block columns).
inline void launch_qsa_score_128_chunk(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, float* scores,
    int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head,
    const uint8_t* k_pooled_q = nullptr, const sycl::half* k_pooled_sc = nullptr,
    sycl::half* q_f16_scratch = nullptr, sycl::half* k_f16_scratch = nullptr
) {
    if (scan_w <= 0) return;
    launch_qsa_score_128_impl<false>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc, scores, M, pos0, kpool, n_top_pool,
                                     scan_w, stride, b_lo, idx_n_head, DdTreePlan{}, nullptr,
                                     q_f16_scratch, k_f16_scratch);
}

inline void launch_qsa_score_128_chunk_tree(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, const sycl::half* tree_pooled, float* scores,
    int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int idx_n_head, const DdTreePlan& tree,
    const uint8_t* k_pooled_q = nullptr, const sycl::half* k_pooled_sc = nullptr
) {
    if (tree.n < 2 || tree.n > kDdTreeRows || tree_pooled == nullptr)
        throw std::invalid_argument("launch_qsa_score_128_chunk_tree: invalid tree launch");
    if (scan_w <= 0) return;
    launch_qsa_score_128_impl<true>(q, q_idx, k_pooled, k_pooled_q, k_pooled_sc, scores, tree.n, pos0, kpool,
                                    n_top_pool, scan_w, stride, b_lo, idx_n_head, tree, tree_pooled,
                                    nullptr, nullptr);
}

// Selected threshold of a radix select: the k-th largest score (as raw bits) and how many exact
// ties with it still fit.
struct QsaRadixSelWg {
    uint32_t thresh = 0u;
    uint32_t tie_budget = 0u;
};

// Opt-in subgroup-aggregated histogram atomic (B70_QSA_TOPK_AGG=1, default off). Score rows
// concentrate in the top two radix buckets: each subgroup step (16 or 32 lanes) finds the two
// highest distinct bins with subgroup max reductions and contributes each bucket's lane count
// with one leader atomic; remaining lanes fall back to one atomic each. The integer histogram,
// threshold bits, tie budget and selected block set are unchanged. Requires a matching subgroup
// size attribute on the kernel.
template <typename HistPtr>
inline void qsa_hist_add_sg(sycl::sub_group sg, HistPtr hist, uint32_t hist_base, uint32_t bin,
                            bool valid) {
    const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
    const uint32_t key = valid ? (bin + 1u) : 0u;
    const uint32_t k1 = sycl::reduce_over_group(sg, key, sycl::maximum<uint32_t>());
    if (k1 == 0u) return;   // subgroup-uniform: no active lane in this step
    const uint32_t k2 =
        sycl::reduce_over_group(sg, (key < k1) ? key : 0u, sycl::maximum<uint32_t>());
    uint64_t m1 = 0;
    sycl::ext::oneapi::group_ballot(sg, key == k1).extract_bits(m1);
    uint64_t m2 = 0;
    if (k2 != 0u) sycl::ext::oneapi::group_ballot(sg, key == k2).extract_bits(m2);
    if (lane == 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
            sycl::memory_scope::work_group, sycl::access::address_space::local_space>
            aref1(hist[hist_base + k1 - 1u]);
        aref1.fetch_add(static_cast<uint32_t>(__builtin_popcountll(m1)));
        if (k2 != 0u) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                aref2(hist[hist_base + k2 - 1u]);
            aref2.fetch_add(static_cast<uint32_t>(__builtin_popcountll(m2)));
        }
    }
    if (valid && key != k1 && key != k2) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
            sycl::memory_scope::work_group, sycl::access::address_space::local_space>
            aref(hist[hist_base + bin]);
        aref.fetch_add(1u);
    }
}

inline bool qsa_topk_agg_enabled() {
    return env_flag("B70_QSA_TOPK_AGG", false);
}

// Deterministic MSB radix select of the k-th largest score among `n` contiguous floats.
// Non-positive scores rank as 0u and exact ties are settled by the lowest position, matching the
// pre-E28 inline kernel exactly. BITS=4 gives the original 8-pass 4-bit selection used by the
// chunk/merge kernels; BITS=8 gives the same threshold bits and tie budget in 4 passes.
// `hist_acc` needs 1<<BITS u32 and `state_acc` 2 u32 of work-group local memory; both are passed as
// accessors because local_accessor::get_multi_ptr() is device-only and must be reached from inside
// the kernel lambda, never from the host scope. Every work-item must call it.
template <int BITS = 4, bool AGG = false, typename HistAcc, typename StateAcc>
inline QsaRadixSelWg qsa_radix_select_wg(sycl::nd_item<1> it, const HistAcc& hist_acc,
                                         const StateAcc& state_acc, const float* s, int n, int k) {
    constexpr int NBINS = 1 << BITS;
    constexpr uint32_t DIGIT_MASK = static_cast<uint32_t>(NBINS - 1);
    auto hist  = hist_acc.template get_multi_ptr<sycl::access::decorated::no>();
    auto state = state_acc.template get_multi_ptr<sycl::access::decorated::no>();
    const int tid = static_cast<int>(it.get_local_id(0));
    const int wg  = static_cast<int>(it.get_local_range(0));
    if (tid == 0) {
        state[0] = 0u;
        state[1] = static_cast<uint32_t>(k);
    }
    it.barrier(sycl::access::fence_space::local_space);
    uint32_t prefix_mask = 0u;
    for (int shift = 32 - BITS; shift >= 0; shift -= BITS) {
        if (tid < NBINS) hist[tid] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        const uint32_t cur_prefix = state[0];
        bool use_agg = false;
        if constexpr (AGG) use_agg = (BITS != 8) || (shift == 24);
        if (use_agg) {
            const auto sg = it.get_sub_group();
            const int loop_end = ((n + wg - 1) / wg) * wg;
            for (int base = 0; base < loop_end; base += wg) {
                const int b = base + tid;
                uint32_t bin = 0u;
                bool valid = b < n;
                if (valid) {
                    const float v = s[b];
                    const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                    valid = (u & prefix_mask) == cur_prefix;
                    if (valid) bin = (u >> shift) & DIGIT_MASK;
                }
                qsa_hist_add_sg(sg, hist, 0u, bin, valid);
            }
        } else {
            for (int b = tid; b < n; b += wg) {
                const float v = s[b];
                const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                if ((u & prefix_mask) == cur_prefix) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                        aref(hist[(u >> shift) & DIGIT_MASK]);
                    aref.fetch_add(1u);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            uint32_t rem = state[1];
            for (int bin = NBINS - 1; bin >= 0; --bin) {
                const uint32_t cnt = hist[bin];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    state[0] = cur_prefix | (static_cast<uint32_t>(bin) << shift);
                    state[1] = rem;
                    break;
                }
            }
        }
        prefix_mask |= (DIGIT_MASK << shift);
        it.barrier(sycl::access::fence_space::local_space);
    }
    QsaRadixSelWg sel;
    sel.thresh = state[0];
    sel.tie_budget = state[1];
    return sel;
}

// Decode/verify (M <= 8) single-shot top-k: same deterministic 4x8-bit radix threshold and
// tie_budget as launch_qsa_topk_blocks, but 512 threads per row and one 256-bin histogram per
// SG (32 x 1 KiB SLM) to remove the 256-lane atomic histogram contention.
template <bool AGG, int HWSG>
inline void qsa_topk_blocks_decode_persg_body(
    sycl::nd_item<1> it,
    const sycl::local_accessor<uint32_t, 1>& hist,
    const sycl::local_accessor<uint32_t, 1>& comb,
    const sycl::local_accessor<uint32_t, 1>& state,
    const float* scores, int32_t* top_blocks, int pos0, int kpool, int n_top_pool, int n_pool_stride
) {
    constexpr int WG = 512;
    constexpr int NSG = WG / HWSG;
    const int m = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sg_id = tid / HWSG;
    const int nv = (pos0 + m + 1) / kpool;
    if (nv <= n_top_pool) return;

    const float* srow = scores + static_cast<size_t>(m) * n_pool_stride;
    int32_t* out_row = top_blocks + static_cast<size_t>(m) * n_top_pool;
    auto hraw = hist.get_multi_ptr<sycl::access::decorated::no>();
    auto craw = comb.get_multi_ptr<sycl::access::decorated::no>();
    auto st = state.get_multi_ptr<sycl::access::decorated::no>();
    if (tid == 0) {
        st[0] = 0u;
        st[1] = static_cast<uint32_t>(n_top_pool);
    }
    it.barrier(sycl::access::fence_space::local_space);
    uint32_t prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < NSG * 256; i += WG) hraw[i] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        const uint32_t cur_prefix = st[0];
        bool use_agg = false;
        if constexpr (AGG) use_agg = (shift == 24);
        if (use_agg) {
            const auto sg = it.get_sub_group();
            const int loop_end = ((nv + WG - 1) / WG) * WG;
            for (int base = 0; base < loop_end; base += WG) {
                const int b = base + tid;
                uint32_t bin = 0u;
                bool valid = b < nv;
                if (valid) {
                    const float v = srow[b];
                    const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                    valid = (u & prefix_mask) == cur_prefix;
                    if (valid) bin = (u >> shift) & 0xFFu;
                }
                qsa_hist_add_sg(sg, hraw, static_cast<uint32_t>(sg_id * 256), bin, valid);
            }
        } else {
            for (int b = tid; b < nv; b += WG) {
                const float v = srow[b];
                const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                if ((u & prefix_mask) == cur_prefix) {
                    const int bin = (u >> shift) & 0xFF;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                        aref(hraw[sg_id * 256 + bin]);
                    aref.fetch_add(1u);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid < 256) {
            uint32_t sum = 0;
            #pragma unroll
            for (int s = 0; s < NSG; ++s) sum += hraw[s * 256 + tid];
            craw[tid] = sum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            uint32_t rem = st[1];
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t cnt = craw[bin];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    st[0] = cur_prefix | (static_cast<uint32_t>(bin) << shift);
                    st[1] = rem;
                    break;
                }
            }
        }
        prefix_mask |= (0xFFu << shift);
        it.barrier(sycl::access::fence_space::local_space);
    }
    const uint32_t thresh = st[0];
    const uint32_t tie_budget = st[1];
    const int whole = nv / WG, extra = nv % WG;
    const int begin = tid * whole + sycl::min(tid, extra);
    const int end = begin + whole + static_cast<int>(tid < extra);
    uint32_t greater = 0, equal = 0;
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        greater += u > thresh;
        equal += u == thresh;
    }
    uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
    uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
    slot += sycl::min(ties, tie_budget);
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        if (u > thresh || (u == thresh && ties < tie_budget)) out_row[slot++] = b;
        ties += u == thresh;
    }
}

inline void launch_qsa_topk_blocks_decode_persg(
    sycl::queue& q,
    const float* scores,   // [M, n_pool_stride]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride
) {
    constexpr int WG = 512;
    constexpr int SG = 16;
    constexpr int NSG = WG / SG;
    const bool agg = qsa_topk_agg_enabled();
    if (agg) {
        // Decode/verify (M <= 8) uses 16-lane aggregation (lower latency, one WG per row);
        // larger row batches use 32-lane aggregation with half the SLM. Both are exact.
        if (M <= 8) {
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> hist(NSG * 256, h);
                sycl::local_accessor<uint32_t, 1> comb(256, h);
                sycl::local_accessor<uint32_t, 1> state(2, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    qsa_topk_blocks_decode_persg_body<true, SG>(it, hist, comb, state, scores, top_blocks,
                                                                pos0, kpool, n_top_pool, n_pool_stride);
                });
            }));
        } else {
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> hist((WG / 32) * 256, h);
                sycl::local_accessor<uint32_t, 1> comb(256, h);
                sycl::local_accessor<uint32_t, 1> state(2, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    qsa_topk_blocks_decode_persg_body<true, 32>(it, hist, comb, state, scores, top_blocks,
                                                                pos0, kpool, n_top_pool, n_pool_stride);
                });
            }));
        }
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(NSG * 256, h);
        sycl::local_accessor<uint32_t, 1> comb(256, h);
        sycl::local_accessor<uint32_t, 1> state(2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            qsa_topk_blocks_decode_persg_body<false, SG>(it, hist, comb, state, scores, top_blocks, pos0,
                                                         kpool, n_top_pool, n_pool_stride);
        });
    }));
}

// Decode/verify (M <= 8) chunk top-k: same exact 4x8-bit MSB radix threshold and tie budget as
// launch_qsa_topk_chunk_impl, with 512 threads per row and one 256-bin histogram per SG (32 x 1 KiB
// SLM). Candidates are emitted ascending by block index into the chunk's slot of the candidate row.
template <bool AGG, int HWSG>
inline void qsa_topk_chunk_decode_persg_body(
    sycl::nd_item<1> it,
    const sycl::local_accessor<uint32_t, 1>& hist,
    const sycl::local_accessor<uint32_t, 1>& comb,
    const sycl::local_accessor<uint32_t, 1>& state,
    const float* scores, float* cand_s, int32_t* cand_b, int pos0, int kpool, int n_top_pool, int cap,
    int cand_w, int b_lo, int chunk
) {
    constexpr int WG = 512;
    constexpr int NSG = WG / HWSG;
    const int m = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sg_id = tid / HWSG;
    const int nv = (pos0 + m + 1) / kpool;
    if (nv <= n_top_pool) return;
    const int hi = (b_lo + cap) < nv ? (b_lo + cap) : nv;
    const int n_loc = hi - b_lo;
    if (n_loc <= 0) return;

    const float* srow = scores + static_cast<size_t>(m) * cap;
    const int count = qsa_chunk_cand_count(nv, cap, chunk, n_top_pool);
    const int off = m * cand_w + qsa_chunk_cand_offset(nv, cap, chunk, n_top_pool);
    if (n_loc <= count) {   // the whole chunk survives; keep it ascending
        for (int j = tid; j < n_loc; j += WG) {
            cand_s[off + j] = srow[j];
            cand_b[off + j] = b_lo + j;
        }
        return;
    }

    auto hraw = hist.get_multi_ptr<sycl::access::decorated::no>();
    auto craw = comb.get_multi_ptr<sycl::access::decorated::no>();
    auto st = state.get_multi_ptr<sycl::access::decorated::no>();
    if (tid == 0) {
        st[0] = 0u;
        st[1] = static_cast<uint32_t>(count);
    }
    it.barrier(sycl::access::fence_space::local_space);
    uint32_t prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < NSG * 256; i += WG) hraw[i] = 0u;
        it.barrier(sycl::access::fence_space::local_space);
        const uint32_t cur_prefix = st[0];
        bool use_agg = false;
        if constexpr (AGG) use_agg = (shift == 24);
        if (use_agg) {
            const auto sg = it.get_sub_group();
            const int loop_end = ((n_loc + WG - 1) / WG) * WG;
            for (int base = 0; base < loop_end; base += WG) {
                const int b = base + tid;
                uint32_t bin = 0u;
                bool valid = b < n_loc;
                if (valid) {
                    const float v = srow[b];
                    const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                    valid = (u & prefix_mask) == cur_prefix;
                    if (valid) bin = (u >> shift) & 0xFFu;
                }
                qsa_hist_add_sg(sg, hraw, static_cast<uint32_t>(sg_id * 256), bin, valid);
            }
        } else {
            for (int b = tid; b < n_loc; b += WG) {
                const float v = srow[b];
                const uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                if ((u & prefix_mask) == cur_prefix) {
                    const int bin = (u >> shift) & 0xFF;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                        aref(hraw[sg_id * 256 + bin]);
                    aref.fetch_add(1u);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid < 256) {
            uint32_t sum = 0;
            #pragma unroll
            for (int s = 0; s < NSG; ++s) sum += hraw[s * 256 + tid];
            craw[tid] = sum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            uint32_t rem = st[1];
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t cnt = craw[bin];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    st[0] = cur_prefix | (static_cast<uint32_t>(bin) << shift);
                    st[1] = rem;
                    break;
                }
            }
        }
        prefix_mask |= (0xFFu << shift);
        it.barrier(sycl::access::fence_space::local_space);
    }
    const uint32_t thresh = st[0];
    const uint32_t tie_budget = st[1];
    const int whole = n_loc / WG, extra = n_loc % WG;
    const int begin = tid * whole + sycl::min(tid, extra);
    const int end = begin + whole + static_cast<int>(tid < extra);
    uint32_t greater = 0, equal = 0;
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        greater += u > thresh;
        equal += u == thresh;
    }
    uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
    uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
    slot += sycl::min(ties, tie_budget);
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        if (u > thresh || (u == thresh && ties < tie_budget)) {
            cand_s[off + slot] = v;
            cand_b[off + slot] = b_lo + b;
            ++slot;
        }
        ties += u == thresh;
    }
}

inline void launch_qsa_topk_chunk_decode_persg(
    sycl::queue& q,
    const float* scores,   // [M, cap]
    float* cand_s,         // [M, cand_w]
    int32_t* cand_b,       // [M, cand_w]
    int M, int pos0, int kpool, int n_top_pool, int cap, int cand_w, int b_lo
) {
    constexpr int WG = 512;
    constexpr int SG = 16;
    constexpr int NSG = WG / SG;
    const int chunk = b_lo / cap;
    const bool agg = qsa_topk_agg_enabled();
    if (agg) {
        if (M <= 8) {
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> hist(NSG * 256, h);
                sycl::local_accessor<uint32_t, 1> comb(256, h);
                sycl::local_accessor<uint32_t, 1> state(2, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    qsa_topk_chunk_decode_persg_body<true, SG>(it, hist, comb, state, scores, cand_s, cand_b,
                                                               pos0, kpool, n_top_pool, cap, cand_w, b_lo, chunk);
                });
            }));
        } else {
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> hist((WG / 32) * 256, h);
                sycl::local_accessor<uint32_t, 1> comb(256, h);
                sycl::local_accessor<uint32_t, 1> state(2, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    qsa_topk_chunk_decode_persg_body<true, 32>(it, hist, comb, state, scores, cand_s, cand_b,
                                                               pos0, kpool, n_top_pool, cap, cand_w, b_lo, chunk);
                });
            }));
        }
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(NSG * 256, h);
        sycl::local_accessor<uint32_t, 1> comb(256, h);
        sycl::local_accessor<uint32_t, 1> state(2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            qsa_topk_chunk_decode_persg_body<false, SG>(it, hist, comb, state, scores, cand_s, cand_b, pos0,
                                                        kpool, n_top_pool, cap, cand_w, b_lo, chunk);
        });
    }));
}

// QSA Top-K Block Selection via MSB Radix Select in SLM (single-shot: 4 passes of 8 bits; the
// E28 chunk/merge kernels below keep 8 passes of 4 bits; the decode chunk path uses per-SG 8-bit
// histograms above). Break ties by lowest block index and emit selected indices ascending.
// Wave-8I TREE: row m's visible block count follows its logical position pos0 + depth(m).
template <int BITS, bool AGG>
inline void qsa_topk_blocks_row(
    sycl::nd_item<1> it,
    const sycl::local_accessor<uint32_t, 1>& hist,
    const sycl::local_accessor<uint32_t, 1>& state,
    const float* srow, int32_t* out_row, int nv, int n_top_pool
) {
    constexpr int WG = 256;
    const int tid = static_cast<int>(it.get_local_id(0));
    const QsaRadixSelWg sel = qsa_radix_select_wg<BITS, AGG>(it, hist, state, srow, nv, n_top_pool);
    const uint32_t thresh = sel.thresh;
    const uint32_t tie_budget = sel.tie_budget;
    const int whole = nv / WG, extra = nv % WG;
    const int begin = tid * whole + sycl::min(tid, extra);
    const int end = begin + whole + static_cast<int>(tid < extra);
    uint32_t greater = 0, equal = 0;
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        greater += u > thresh;
        equal += u == thresh;
    }
    uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
    uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
    slot += sycl::min(ties, tie_budget);
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        if (u > thresh || (u == thresh && ties < tie_budget)) out_row[slot++] = b;
        ties += u == thresh;
    }
}

template <bool TREE>
inline void launch_qsa_topk_blocks_impl(
    sycl::queue& q,
    const float* scores,   // [M, n_pool_stride]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, [[maybe_unused]] DdTreePlan tree
) {
    constexpr int WG = 256;
    constexpr int SG = 32;
    if constexpr (!TREE) {
        static const bool use_decode_topk = env_flag("B70_QSA_IDX_DECODE_SCALAR", false);
        if (use_decode_topk && M >= 1 && M <= 8) {
            launch_qsa_topk_blocks_decode_persg(q, scores, top_blocks, M, pos0, kpool,
                                                n_top_pool, n_pool_stride);
            return;
        }
    }
    if (qsa_topk_agg_enabled()) {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(256, h);
            sycl::local_accessor<uint32_t, 1> state(2, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                int m = static_cast<int>(it.get_group(0));
                int row_off = m;
                if constexpr (TREE) row_off = ddt_depth(tree, m);
                int nv = (pos0 + row_off + 1) / kpool;
                if (nv <= n_top_pool) return;
                const float* srow = scores + static_cast<size_t>(m) * n_pool_stride;
                int32_t* out_row = top_blocks + static_cast<size_t>(m) * n_top_pool;
                qsa_topk_blocks_row<8, true>(it, hist, state, srow, out_row, nv, n_top_pool);
            });
        }));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        // Single-shot top-k (and the E28 single-chunk fallback): 4 passes of 8 bits scan the score row
        // half as many times as the 4-bit radix. The selected threshold bits and tie budget are identical;
        // the chunk/merge kernels keep their 4-bit histograms untouched.
        sycl::local_accessor<uint32_t, 1> hist(256, h);
        sycl::local_accessor<uint32_t, 1> state(2, h); // [0]=prefix, [1]=remaining rank within prefix
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            int m   = static_cast<int>(it.get_group(0));
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            int nv  = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool) return;

            const float* srow = scores + static_cast<size_t>(m) * n_pool_stride;
            int32_t* out_row  = top_blocks + static_cast<size_t>(m) * n_top_pool;
            qsa_topk_blocks_row<8, false>(it, hist, state, srow, out_row, nv, n_top_pool);
        });
    }));
}

inline void launch_qsa_topk_blocks(
    sycl::queue& q,
    const float* scores,   // [M, n_pool_stride]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride
) {
    launch_qsa_topk_blocks_impl<false>(q, scores, top_blocks, M, pos0, kpool, n_top_pool, n_pool_stride, DdTreePlan{});
}

inline void launch_qsa_topk_blocks_tree(
    sycl::queue& q, const float* scores, int32_t* top_blocks,
    int pos0, int kpool, int n_top_pool, int n_pool_stride, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_topk_blocks_tree: tree rows");
    launch_qsa_topk_blocks_impl<true>(q, scores, top_blocks, tree.n, pos0, kpool, n_top_pool, n_pool_stride, tree);
}

// E28 chunked top-k, stage 1: keep chunk [b_lo, b_lo + cap) of row `m`'s scored blocks as candidates.
// A chunk wider than k contributes its own top-k (at slot qsa_chunk_cand_offset of the compact row);
// a chunk no wider than k contributes every block. Either way the row stays ascending by block index,
// so the merge can walk it in order. TREE: per-row visibility from pos0 + depth(m), as above.
template <bool AGG>
inline void qsa_topk_chunk_row(
    sycl::nd_item<1> it,
    const sycl::local_accessor<uint32_t, 1>& hist,
    const sycl::local_accessor<uint32_t, 1>& state,
    const float* scores, float* cand_s, int32_t* cand_b, int m, int nv, int kpool, int n_top_pool,
    int cap, int cand_w, int b_lo, int chunk
) {
    constexpr int WG = 256;
    const int tid = static_cast<int>(it.get_local_id(0));
    const int hi = sycl::min(nv, b_lo + cap);
    const int n_loc = hi - b_lo;
    if (n_loc <= 0) return;

    const float* srow = scores + static_cast<size_t>(m) * cap;
    const int count = qsa_chunk_cand_count(nv, cap, chunk, n_top_pool);
    const int off   = m * cand_w + qsa_chunk_cand_offset(nv, cap, chunk, n_top_pool);
    if (n_loc <= count) {   // the whole chunk survives; keep it ascending
        for (int j = tid; j < n_loc; j += WG) {
            cand_s[off + j] = srow[j];
            cand_b[off + j] = b_lo + j;
        }
        return;
    }

    const QsaRadixSelWg sel = qsa_radix_select_wg<4, AGG>(it, hist, state, srow, n_loc, count);
    const uint32_t thresh = sel.thresh;
    const uint32_t tie_budget = sel.tie_budget;
    const int whole = n_loc / WG, extra = n_loc % WG;
    const int begin = tid * whole + sycl::min(tid, extra);
    const int end = begin + whole + static_cast<int>(tid < extra);
    uint32_t greater = 0, equal = 0;
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        greater += u > thresh;
        equal += u == thresh;
    }
    uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
    uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
    slot += sycl::min(ties, tie_budget);
    for (int b = begin; b < end; ++b) {
        const float v = srow[b];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        if (u > thresh || (u == thresh && ties < tie_budget)) {
            cand_s[off + slot] = v;
            cand_b[off + slot] = b_lo + b;
            ++slot;
        }
        ties += u == thresh;
    }
}

template <bool TREE>
inline void launch_qsa_topk_chunk_impl(
    sycl::queue& q,
    const float* scores,   // [M, cap] — this chunk's columns only
    float* cand_s,         // [M, cand_w] scores of the surviving blocks
    int32_t* cand_b,       // [M, cand_w] their global block ids
    int M, int pos0, int kpool, int n_top_pool, int cap, int cand_w, int b_lo, [[maybe_unused]] DdTreePlan tree
) {
    constexpr int WG = 256;
    constexpr int SG = 32;
    if constexpr (!TREE) {
        static const bool use_decode_topk = env_flag("B70_QSA_IDX_DECODE_SCALAR", false);
        static const bool use_fast_topk = env_flag("B70_QSA_TOPK_FAST", true);
        if ((use_decode_topk && M >= 1 && M <= 8) || (use_fast_topk && M > 8)) {
            launch_qsa_topk_chunk_decode_persg(q, scores, cand_s, cand_b, M, pos0, kpool, n_top_pool,
                                               cap, cand_w, b_lo);
            return;
        }
    }
    const int chunk = b_lo / cap;
    if (qsa_topk_agg_enabled()) {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(16, h);
            sycl::local_accessor<uint32_t, 1> state(2, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                int m = static_cast<int>(it.get_group(0));
                int row_off = m;
                if constexpr (TREE) row_off = ddt_depth(tree, m);
                const int nv = (pos0 + row_off + 1) / kpool;
                if (nv <= n_top_pool) return;
                qsa_topk_chunk_row<true>(it, hist, state, scores, cand_s, cand_b, m, nv, kpool, n_top_pool,
                                         cap, cand_w, b_lo, chunk);
            });
        }));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(16, h);
        sycl::local_accessor<uint32_t, 1> state(2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            int m   = static_cast<int>(it.get_group(0));
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            const int nv = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool) return;
            qsa_topk_chunk_row<false>(it, hist, state, scores, cand_s, cand_b, m, nv, kpool, n_top_pool,
                                      cap, cand_w, b_lo, chunk);
        });
    }));
}

// E28 chunked top-k, stage 2: select the global top-k out of the per-chunk candidates, ascending by block
// index (identical to launch_qsa_topk_blocks over the full score row; see qsa_topk_chunked_ref).
template <int BITS, bool AGG>
inline void qsa_topk_merge_row(
    sycl::nd_item<1> it,
    const sycl::local_accessor<uint32_t, 1>& hist,
    const sycl::local_accessor<uint32_t, 1>& state,
    const float* cand_s, const int32_t* cand_b, int32_t* top_blocks, int m, int nv, int kpool,
    int n_top_pool, int cap, int cand_w, int n_chunks
) {
    constexpr int WG = 256;
    const int tid = static_cast<int>(it.get_local_id(0));
    const float* srow = cand_s + static_cast<size_t>(m) * cand_w;
    const int32_t* brow = cand_b + static_cast<size_t>(m) * cand_w;
    int32_t* out_row = top_blocks + static_cast<size_t>(m) * n_top_pool;
    const int total = qsa_chunk_cand_total(nv, cap, n_chunks, n_top_pool);
    if (total <= n_top_pool) {   // one candidate chunk: already the answer, ascending
        for (int j = tid; j < total; j += WG) out_row[j] = brow[j];
        return;
    }

    const QsaRadixSelWg sel = qsa_radix_select_wg<BITS, AGG>(it, hist, state, srow, total, n_top_pool);
    const uint32_t thresh = sel.thresh;
    const uint32_t tie_budget = sel.tie_budget;
    const int whole = total / WG, extra = total % WG;
    const int begin = tid * whole + sycl::min(tid, extra);
    const int end = begin + whole + static_cast<int>(tid < extra);
    uint32_t greater = 0, equal = 0;
    for (int j = begin; j < end; ++j) {
        const float v = srow[j];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        greater += u > thresh;
        equal += u == thresh;
    }
    uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
    uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
    slot += sycl::min(ties, tie_budget);
    for (int j = begin; j < end; ++j) {
        const float v = srow[j];
        const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
        if (u > thresh || (u == thresh && ties < tie_budget)) out_row[slot++] = brow[j];
        ties += u == thresh;
    }
}

template <bool TREE>
inline void launch_qsa_merge_impl(
    sycl::queue& q,
    const float* cand_s,   // [M, cand_w]
    const int32_t* cand_b, // [M, cand_w]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int cap, int cand_w, int n_chunks, [[maybe_unused]] DdTreePlan tree
) {
    constexpr int WG = 256;
    constexpr int SG = 32;
    const bool fast_merge = (M > 8) && env_flag("B70_QSA_TOPK_FAST", true);
    if (qsa_topk_agg_enabled()) {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(256, h);
            sycl::local_accessor<uint32_t, 1> state(2, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                int m = static_cast<int>(it.get_group(0));
                int row_off = m;
                if constexpr (TREE) row_off = ddt_depth(tree, m);
                const int nv = (pos0 + row_off + 1) / kpool;
                if (nv <= n_top_pool) return;
                if (fast_merge) {
                    qsa_topk_merge_row<8, true>(it, hist, state, cand_s, cand_b, top_blocks, m, nv, kpool,
                                                n_top_pool, cap, cand_w, n_chunks);
                } else {
                    qsa_topk_merge_row<4, true>(it, hist, state, cand_s, cand_b, top_blocks, m, nv, kpool,
                                                n_top_pool, cap, cand_w, n_chunks);
                }
            });
        }));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(256, h);
        sycl::local_accessor<uint32_t, 1> state(2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            int m   = static_cast<int>(it.get_group(0));
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            const int nv = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool) return;
            if (fast_merge) {
                qsa_topk_merge_row<8, false>(it, hist, state, cand_s, cand_b, top_blocks, m, nv, kpool,
                                             n_top_pool, cap, cand_w, n_chunks);
            } else {
                qsa_topk_merge_row<4, false>(it, hist, state, cand_s, cand_b, top_blocks, m, nv, kpool,
                                             n_top_pool, cap, cand_w, n_chunks);
            }
        });
    }));
}

inline void launch_qsa_topk_chunk(
    sycl::queue& q, const float* scores, float* cand_s, int32_t* cand_b,
    int M, int pos0, int kpool, int n_top_pool, int cap, int cand_w, int b_lo
) {
    launch_qsa_topk_chunk_impl<false>(q, scores, cand_s, cand_b, M, pos0, kpool, n_top_pool, cap, cand_w, b_lo,
                                      DdTreePlan{});
}

inline void launch_qsa_topk_chunk_tree(
    sycl::queue& q, const float* scores, float* cand_s, int32_t* cand_b,
    int pos0, int kpool, int n_top_pool, int cap, int cand_w, int b_lo, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_topk_chunk_tree: tree rows");
    launch_qsa_topk_chunk_impl<true>(q, scores, cand_s, cand_b, tree.n, pos0, kpool, n_top_pool, cap, cand_w, b_lo, tree);
}

inline void launch_qsa_merge(
    sycl::queue& q, const float* cand_s, const int32_t* cand_b, int32_t* top_blocks,
    int M, int pos0, int kpool, int n_top_pool, int cap, int cand_w, int n_chunks
) {
    launch_qsa_merge_impl<false>(q, cand_s, cand_b, top_blocks, M, pos0, kpool, n_top_pool, cap, cand_w, n_chunks,
                                 DdTreePlan{});
}

inline void launch_qsa_merge_tree(
    sycl::queue& q, const float* cand_s, const int32_t* cand_b, int32_t* top_blocks,
    int pos0, int kpool, int n_top_pool, int cap, int cand_w, int n_chunks, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_merge_tree: tree rows");
    launch_qsa_merge_impl<true>(q, cand_s, cand_b, top_blocks, tree.n, pos0, kpool, n_top_pool, cap, cand_w, n_chunks,
                                tree);
}

// GQA-8 XMX DPAS Sparse Attention for HD=256 FP16 prefill (M >= 16, grf_size<256>, 0 B spill/private!)
// 1 WG per (m, kvh): 8 SGs (each owns a 32-dim D-slice), BK=32 keys/tile, 25.06 KiB aliased K/V SLM
// (4 resident WGs = 32 SGs/Xe-core), FP16 Q/K/V/P DPAS + FP32 online softmax & O accumulators.
// Validated on Arc Pro B70: 13.36 ms vs 25.93 ms scalar (1.94x speedup, 669 GB/s, max_abs=1.4e-5).
struct GqaSparseAttn256Gqa8FastXmxKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int GQA = 8;
    static constexpr int BK = 32;
    static constexpr int HD = 256;
    static constexpr int D_SLICE = HD / NSG; // 32
    static constexpr int KV_STRIDE = 264;    // 256 + 8 halfs pad for SLM bank-conflict avoidance

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int32_t* top_blocks;
    float* out;
    int M, pos0, kpool, n_top_pool, n_heads, n_kv_heads;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;   // 32*264 halfs; Q staging aliases it
    sycl::local_accessor<float, 1> s_slm;         // 8 partial [8 heads,32 keys]
    sycl::local_accessor<sycl::half, 1> p_slm;    // [8 heads,32 keys]
    sycl::local_accessor<float, 1> alpha_slm;     // [8 heads]
    sycl::local_accessor<float, 1> inv_slm;       // [8 heads]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a,
                                      GQA, 16, jm::layout::row_major>;
        using MatBCol = jm::joint_matrix<sycl::sub_group, hf, jm::use::b,
                                         16, 16, jm::layout::col_major>;
        using MatBRow = jm::joint_matrix<sycl::sub_group, hf, jm::use::b,
                                         16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator,
                                      GQA, 16>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int m = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh0 = kvh * GQA;
        const int d_base = sg_id * D_SLICE;
        const int kv_dim = n_kv_heads * HD;

        const int seq_len = pos0 + m + 1;
        const int nv = seq_len / kpool;
        const bool use_sparse = (nv > n_top_pool);
        const int n_top_toks = use_sparse ? (n_top_pool * kpool) : 0;
        const int n_tail = seq_len % kpool;
        const int tail_start = nv * kpool;
        const int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

        hf* q_tmp = &kv_slm[static_cast<size_t>(sg_id) * GQA * D_SLICE];
        for (int r = 0; r < GQA; ++r) {
            const float* qsrc = Q + (static_cast<size_t>(m) * n_heads + qh0 + r) * HD + d_base;
            #pragma unroll
            for (int j = 0; j < D_SLICE / SG; ++j) {
                const int d = j * SG + lane;
                q_tmp[r * D_SLICE + d] = static_cast<hf>(sycl::clamp(qsrc[d], -65504.0f, 65504.0f));
            }
        }
        sycl::group_barrier(sg);
        auto kv_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto q_mp = kv_mp + static_cast<size_t>(sg_id) * GQA * D_SLICE;
        MatA qa0, qa1;
        jm::joint_matrix_load(sg, qa0, q_mp, D_SLICE);
        jm::joint_matrix_load(sg, qa1, q_mp + 16, D_SLICE);
        it.barrier(sycl::access::fence_space::local_space);

        MatC oa0, oa1;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        auto s_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>()
                  + static_cast<size_t>(sg_id) * GQA * BK;
        auto p_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>();
        hf* p = &p_slm[0];

        for (int base = 0; base < n_attend; base += BK) {
            const int rem = n_attend - base;
            const int cnt = (rem < BK) ? rem : BK;

            auto token_for = [&](int j_local) {
                const int j = sg_id * 4 + j_local;
                int t = 0;
                if (lane == 0 && j < cnt) {
                    const int idx = base + j;
                    if (!use_sparse) {
                        t = idx;
                    } else if (idx < n_top_toks) {
                        t = tb[idx / kpool] * kpool + (idx % kpool);
                    } else {
                        t = tail_start + (idx - n_top_toks);
                    }
                }
                return sycl::group_broadcast(sg, t, uint32_t{0});
            };
            const int t0 = token_for(0);
            const int t1 = token_for(1);
            const int t2 = token_for(2);
            const int t3 = token_for(3);

            auto load_tile = [&](const hf* src) {
                auto load_row = [&](int j_local, int t) {
                    const int j = sg_id * 4 + j_local;
                    #pragma unroll
                    for (int n = 0; n < HD / (SG * 4); ++n) {
                        const int d4 = (lane + n * SG) * 4;
                        sycl::half4 x(static_cast<hf>(0.0f));
                        if (j < cnt) {
                            const size_t off = static_cast<size_t>(t) * kv_dim
                                             + static_cast<size_t>(kvh) * HD + d4;
                            auto g_mp = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(src + off);
                            x.load(0, g_mp);
                        }
                        x.store(0, kv_mp + j * KV_STRIDE + d4);
                    }
                };
                load_row(0, t0);
                load_row(1, t1);
                load_row(2, t2);
                load_row(3, t3);
            };

            load_tile(k_f16);
            it.barrier(sycl::access::fence_space::local_space);

            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                MatBCol kb;
                jm::joint_matrix_load(sg, kb, kv_mp + d_base + d_off, KV_STRIDE);
                jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d_base + d_off,
                                      KV_STRIDE);
                jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            jm::joint_matrix_store(sg, sc0, s_mp, BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            if (sg_id == 0) {
                const float* s0p = &s_slm[0 * GQA * BK];
                const float* s1p = &s_slm[1 * GQA * BK];
                const float* s2p = &s_slm[2 * GQA * BK];
                const float* s3p = &s_slm[3 * GQA * BK];
                const float* s4p = &s_slm[4 * GQA * BK];
                const float* s5p = &s_slm[5 * GQA * BK];
                const float* s6p = &s_slm[6 * GQA * BK];
                const float* s7p = &s_slm[7 * GQA * BK];
                auto sm_row = [&](int r, float& ms, float& se) {
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const bool v0 = lane < cnt;
                    const bool v1 = 16 + lane < cnt;
                    auto reduced_score = [&](int i) {
                        return ((((s0p[i] + s1p[i]) + (s2p[i] + s3p[i]))
                               + ((s4p[i] + s5p[i]) + (s6p[i] + s7p[i]))) * scale);
                    };
                    const float x0 = v0 ? reduced_score(i0) : -1e38f;
                    const float x1 = v1 ? reduced_score(i1) : -1e38f;
                    const float tmax = sycl::reduce_over_group(
                        sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[r] = a;
                        p[i0] = static_cast<hf>(e0);
                        p[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[r] = 1.0f;
                        p[i0] = static_cast<hf>(0.0f);
                        p[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0);
                sm_row(1, ms1, se1);
                sm_row(2, ms2, se2);
                sm_row(3, ms3, se3);
                sm_row(4, ms4, se4);
                sm_row(5, ms5, se5);
                sm_row(6, ms6, se6);
                sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            int ae0 = 0, ae1 = 0;
            jm::joint_matrix_apply(sg, oa0, [&](float& x) { x *= alpha_slm[ae0++]; });
            jm::joint_matrix_apply(sg, oa1, [&](float& x) { x *= alpha_slm[ae1++]; });

            load_tile(v_f16);
            it.barrier(sycl::access::fence_space::local_space);

            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_mp, BK);
            jm::joint_matrix_load(sg, pa1, p_mp + 16, BK);
            MatBRow vb;
            jm::joint_matrix_load(sg, vb, kv_mp + d_base, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa0, pa0, vb, oa0);
            jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d_base, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa0, pa1, vb, oa0);
            jm::joint_matrix_load(sg, vb, kv_mp + d_base + 16, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa1, pa0, vb, oa1);
            jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d_base + 16, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa1, pa1, vb, oa1);
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (sg_id == 0 && lane == 0) {
            inv_slm[0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        int ie0 = 0, ie1 = 0;
        jm::joint_matrix_apply(sg, oa0, [&](float& x) { x *= inv_slm[ie0++]; });
        jm::joint_matrix_apply(sg, oa1, [&](float& x) { x *= inv_slm[ie1++]; });
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh0) * HD + d_base;
        auto out_mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                               sycl::access::decorated::no>(optr);
        jm::joint_matrix_store(sg, oa0, out_mp, HD, jm::layout::row_major);
        jm::joint_matrix_store(sg, oa1, out_mp + 16, HD, jm::layout::row_major);
    }
};

// GQA-8 Shared-KV SLM Sparse Attention for HD=256 FP16 prefill (M >= 16, grf_size<128>, 0 B spill!)
// 1 WG per (m, kvh): 8 SGs (1 per Q-head) cooperatively load BK=16 selected K & V rows into 16 KB SLM ONCE,
// cutting global K/V DRAM traffic by 8x for P8192+ sparse prefill!
struct GqaSparseAttn256Gqa8Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int HD = 256;
    static constexpr int BK = 16;
    static constexpr int N_PER_LANE = HD / SG; // 16

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int32_t* top_blocks;
    float* out;
    int M, pos0, kpool, n_top_pool, n_heads, n_kv_heads;
    float scale;
    sycl::local_accessor<sycl::half, 1> k_slm; // BK * HD = 4096 halfs (8 KB)
    sycl::local_accessor<sycl::half, 1> v_slm; // BK * HD = 4096 halfs (8 KB)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7 -> Q-head offset inside GQA group
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int m   = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh  = kvh * NSG + sg_id;
        const int kv_dim = n_kv_heads * HD;

        const int p = pos0 + m;
        const int seq_len = p + 1;
        const int nv = seq_len / kpool;
        const int n_tail = seq_len % kpool;
        const bool use_sparse = (nv > n_top_pool);
        const int n_top_toks = n_top_pool * kpool;
        const int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

        const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
        float q_reg[N_PER_LANE];
        float acc[N_PER_LANE];
        #pragma unroll
        for (int j = 0; j < N_PER_LANE; ++j) {
            q_reg[j] = qptr[lane + j * SG];
            acc[j] = 0.0f;
        }

        float max_s = -1e38f;
        float sum_e = 0.0f;

        for (int base = 0; base < n_attend; base += BK) {
            const int cnt = (base + BK <= n_attend) ? BK : (n_attend - base);
            // Cooperative coalesced half4 load of cnt K and V vectors (128 threads x 8 half4 = 4096 halfs!)
            for (int e = tid; e < cnt * (HD / 4); e += NSG * SG) {
                const int j = e / (HD / 4);
                const int d4 = (e % (HD / 4)) * 4;
                const int idx = base + j;
                int t;
                if (!use_sparse) {
                    t = idx;
                } else if (idx < n_top_toks) {
                    t = tb[idx / kpool] * kpool + (idx % kpool);
                } else {
                    t = nv * kpool + (idx - n_top_toks);
                }
                const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                *reinterpret_cast<sycl::half4*>(&k_slm[j * HD + d4]) = *reinterpret_cast<const sycl::half4*>(k_f16 + kv_off);
                *reinterpret_cast<sycl::half4*>(&v_slm[j * HD + d4]) = *reinterpret_cast<const sycl::half4*>(v_f16 + kv_off);
            }
            it.barrier(sycl::access::fence_space::local_space);

            for (int j = 0; j < cnt; ++j) {
                const sycl::half* kp = &k_slm[j * HD];
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < N_PER_LANE; ++r) {
                    dot += q_reg[r] * static_cast<float>(kp[lane + r * SG]);
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float new_max = (score > max_s) ? score : max_s;
                const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                const float beta  = sycl::exp(score - new_max);
                sum_e = sum_e * alpha + beta;
                max_s = new_max;

                const sycl::half* vp = &v_slm[j * HD];
                #pragma unroll
                for (int r = 0; r < N_PER_LANE; ++r) {
                    acc[r] = acc[r] * alpha + beta * static_cast<float>(vp[lane + r * SG]);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
        #pragma unroll
        for (int r = 0; r < N_PER_LANE; ++r) {
            optr[lane + r * SG] = acc[r] * inv;
        }
    }
};

// GQA-8 Shared-KV Q8_0 Sparse Attention for HD=256 prefill (M >= 16, grf_size<128>, 0 B spill).
// One WG per (m, kvh): the 8 SGs own the 8 Q-heads of the GQA group and cooperatively stage BK
// selected K and V rows into fp32 SLM ONCE - the same 8x cut in K/V DRAM traffic that
// GqaSparseAttn256Gqa8Kernel gives f16 KV, which the q8_0 path never had (it fell back to the
// 16-way split-K kernel, re-reading every K/V byte once per head). Staging to fp32 keeps the
// per-element math bit-identical to the split-K kernel: dot += q * (sc * int8) both times.
// The hot loop reads K/V as float4 (one 256 B coalesced SLM transaction per instruction) and
// writes/accumulates V per dim, so only the QK dot reassociates its 256-term sum.
template <int BK_, int KVK = B70_KV_Q8, int KVV = B70_KV_Q8>
struct GqaSparseAttn256Gqa8Q8Kernel {
    static constexpr int BK = BK_;
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int HD = 256;
    static constexpr int V4 = HD / (SG * 4);   // 4 float4 per lane: this lane owns d in [lane*16, lane*16+16)

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t* top_blocks;
    float* out;
    int M, pos0, kpool, n_top_pool, n_heads, n_kv_heads;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    sycl::local_accessor<float, 1> k_slm; // BK * HD fp32
    sycl::local_accessor<float, 1> v_slm; // BK * HD fp32

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7 -> Q-head inside the GQA group
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int m   = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh  = kvh * NSG + sg_id;
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim / 32;
        const int hd_blks = HD / 32;

        const int p = pos0 + m;
        const int seq_len = p + 1;
        const int nv = seq_len / kpool;
        const int n_tail = seq_len % kpool;
        const bool use_sparse = (nv > n_top_pool);
        const int n_top_toks = n_top_pool * kpool;
        const int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

        // This SG owns Q-head qh over the 16 dims [lane*16, lane*16+16): the K/V row is then read as
        // 4 float4 per lane (one coalesced 256 B SLM transaction per instruction) instead of 16 strided
        // scalar loads, and V/acc keep the exact per-dim arithmetic of the split-K kernel.
        const int d0 = lane * (4 * V4);
        const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD + d0;
        f4 q4[V4];
        f4 a4[V4];
        #pragma unroll
        for (int i = 0; i < V4; ++i) {
            q4[i] = *reinterpret_cast<const f4*>(qptr + i * 4);
            a4[i] = f4(0.0f);
        }

        float max_s = -1e38f;
        float sum_e = 0.0f;

        for (int base = 0; base < n_attend; base += BK) {
            const int cnt = (base + BK <= n_attend) ? BK : (n_attend - base);
            // Cooperative load of cnt K and V rows: int8 -> fp32 SLM with the per-32-block scale folded
            // in (the exact product the split-K kernel forms per element, so downstream math is unchanged).
            // One thread per (row, 32-element block): the q8_0 scale is constant inside a block, so it is
            // loaded and applied once per 32 values, and the row/token index is resolved once per row -
            // the runtime 64/32 divisions never enter the element loop.
            {
                const int j_row   = tid >> 3;             // ROWS_PER_THREAD=16 tile rows, 8 threads each
                const int d_block = (tid & 7) * 32;       // 8 blocks of 32 dims per row
                if (j_row < cnt) {
                    const int idx = base + j_row;
                    int t;
                    if (!use_sparse) {
                        t = idx;
                    } else if (idx < n_top_toks) {
                        t = tb[idx / kpool] * kpool + (idx % kpool);
                    } else {
                        t = nv * kpool + (idx - n_top_toks);
                    }
                    float* kout = &k_slm[j_row * HD + d_block];
                    float* vout = &v_slm[j_row * HD + d_block];
                    if constexpr (KVV == B70_KV_Q4) {
                        if (k_sink && v_sink && t >= 0 && t < B70_KV_SINK_POS) {
                            for (int i = 0; i < 32; ++i) {
                                kout[i] = b70_kv_sink_read(k_sink, 0, t, kvh, n_kv_heads, d_block + i);
                                vout[i] = b70_kv_sink_read(v_sink, 0, t, kvh, n_kv_heads, d_block + i);
                            }
                        } else {
                            const size_t row_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD + d_block;
                            const size_t sc_off  = static_cast<size_t>(t) * kv_blks + static_cast<size_t>(kvh) * hd_blks
                                                 + (d_block >> 5);
                            b70_kv_block32<KVK>(k_q8, row_off, static_cast<float>(k_sc[sc_off]), kout);
                            b70_kv_block32<KVV>(v_q8, row_off, static_cast<float>(v_sc[sc_off]), vout);
                        }
                    } else {
                        const size_t row_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD + d_block;
                        const size_t sc_off  = static_cast<size_t>(t) * kv_blks + static_cast<size_t>(kvh) * hd_blks
                                             + (d_block >> 5);
                        const float ks = static_cast<float>(k_sc[sc_off]);
                        const float vs = static_cast<float>(v_sc[sc_off]);
                        b70_kv_block32<KVK>(k_q8, row_off, ks, kout);
                        b70_kv_block32<KVV>(v_q8, row_off, vs, vout);
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            for (int j = 0; j < cnt; ++j) {
                const float* kp = &k_slm[j * HD + d0];
                f4 k0 = *reinterpret_cast<const f4*>(kp);
                f4 k1 = *reinterpret_cast<const f4*>(kp + 4);
                f4 k2 = *reinterpret_cast<const f4*>(kp + 8);
                f4 k3 = *reinterpret_cast<const f4*>(kp + 12);
                f4 p01 = q4[0] * k0 + q4[1] * k1;
                f4 p23 = q4[2] * k2 + q4[3] * k3;
                f4 ps  = p01 + p23;
                const float dot = (ps[0] + ps[1]) + (ps[2] + ps[3]);
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                // exp2(x*log2e) instead of expf: one MUFU.EX2 per call instead of IGC's two-MUFU
                // range-reduced expf (~12 instructions). alpha is exactly 1 when the running max holds
                // and exactly 0 on the first key, so the old "sum_e > 0" guard is not needed.
                const float new_max = (score > max_s) ? score : max_s;
                const float alpha = sycl::exp2((max_s - new_max) * 1.4426950408889634f);
                const float beta  = sycl::exp2((score - new_max) * 1.4426950408889634f);
                sum_e = sum_e * alpha + beta;
                max_s = new_max;

                const float* vp = &v_slm[j * HD + d0];
                #pragma unroll
                for (int i = 0; i < V4; ++i) {
                    a4[i] = a4[i] * alpha + beta * (*reinterpret_cast<const f4*>(vp + i * 4));
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD + d0;
        #pragma unroll
        for (int i = 0; i < V4; ++i) {
            *reinterpret_cast<f4*>(optr + i * 4) = a4[i] * inv;
        }
    }
};

// QSA tile8-union XMX sparse prefill attention for Q8_0 KV (port of xe-serve
// qwen4_qsa_xmx_prefill_v2_i8 + qwen4_qsa_tile8_union).
// One WG (16 SGs = 256 threads, 256 GRF) per (8-query tile, kv head):
//   - SGs (2 per GQA head) own the two 128-dim halves; Q is preloaded into 8 MatA operands.
//   - The union kernel deduplicates selected blocks of the 8 rows: each block is kpool=4 tokens with an 8-bit
//     row mask; a 16-key tile holds 4 union entries. The unfinished tail blocks are one extra dense tile.
//   - K/V Q8_0 rows (int8 + block-32 half scale) are dequantised to FP16 in SLM; QK and PV use FP16 XMX DPAS,
//     softmax / online state / O accumulators stay FP32. SLM 31 KiB/WG.
// SPLIT_OUT=true is the small-M decode/verify variant (B70_QSA_ATTN_DECODE_XMX; the dispatcher
// enables verify rows M=2..8 so M=1 MTP0/draft stays bit-identical): one WG per (8-query tile,
// kv head, split); each split writes unnormalised partial O + (max, sum) into the shared split
// scratch, reduced by GqaFlashDecode256ReduceKernel.
template <int GRF, bool SPLIT_OUT = false, int KVV = B70_KV_Q8, bool SHARE_QS = false>
struct QsaSparseAttn256XmxQ8Kernel {
    static_assert(GRF == 128 || GRF == 256, "QSA XMX kernel GRF must be 128 or 256");
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int GQA = 8;
    static constexpr int BQ = 8;
    static constexpr int BK = 16;
    static constexpr int HD = 256;
    static constexpr int D_SLICE = 128;
    static constexpr int KV_STRIDE = 264;

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t* union_g;
    const uint8_t* union_mask;
    const int32_t* union_cnt;
    float* out;
    int M, pos0, n_heads, n_kv_heads, union_cap;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    float* part_o;   // SPLIT_OUT: [M * n_heads * n_splits * HD]
    float* part_ms;  // SPLIT_OUT: [M * n_heads * n_splits * 2] (max, sum)
    int n_splits;
    sycl::local_accessor<sycl::half, 1> q_stage;   // NSG * BQ * 16 halfs (4 KiB)
    sycl::local_accessor<sycl::half, 1> k_slm;     // BK * KV_STRIDE halfs (8.25 KiB)
    sycl::local_accessor<sycl::half, 1> v_slm;     // BK * KV_STRIDE halfs (8.25 KiB)
    sycl::local_accessor<float, 1> s_slm;          // NSG * BQ * BK floats (8 KiB)
    sycl::local_accessor<sycl::half, 1> p_slm;     // GQA * BQ * BK halfs (2 KiB)
    sycl::local_accessor<float, 1> alpha_slm;      // GQA * BQ floats
    sycl::local_accessor<float, 1> inv_slm;        // GQA * BQ floats

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using i8x8 = sycl::vec<int8_t, 8>;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, BQ, 16, jm::layout::row_major>;
        using MatBCol = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatBRow = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, BQ, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const int gqa_h = sg_id >> 1;
        const int dh = sg_id & 1;
        const int d_half = dh * D_SLICE;

        const int wg_id = static_cast<int>(it.get_group(0));
        int q_tile, kvh, split = 0;
        if constexpr (SPLIT_OUT) {
            const int wg_hi = wg_id / n_splits;
            split = wg_id % n_splits;
            q_tile = wg_hi / n_kv_heads;
            kvh = wg_hi % n_kv_heads;
        } else {
            q_tile = wg_id / n_kv_heads;
            kvh = wg_id % n_kv_heads;
        }
        const int qh = kvh * GQA + gqa_h;
        const int m0 = q_tile * BQ;
        const int q_cnt = (m0 + BQ <= M) ? BQ : (M - m0);
        if (q_cnt <= 0) return;

        const int kv_dim = n_kv_heads * HD;
        const bool have_sink = (KVV == B70_KV_Q4) && k_sink && v_sink;
        const int kv_blks = kv_dim >> 5;
        const int n_union = union_cnt[q_tile];
        const int n_main = (n_union + 3) >> 2;
        const int pos_last = pos0 + m0 + q_cnt - 1;
        const int tail_min = ((pos0 + m0 + 1) >> 2) << 2;
        const int tail_span_raw = pos_last - tail_min + 1;
        const int tail_span = tail_span_raw > 16 ? 16 : (tail_span_raw > 0 ? tail_span_raw : 0);
        const int n_tiles = n_main + (tail_span > 0 ? 1 : 0);
        const size_t union_base = static_cast<size_t>(q_tile) * static_cast<size_t>(union_cap);

        auto k_mp = k_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto q_stage_mp = SHARE_QS ? k_mp : q_stage.template get_multi_ptr<sycl::access::decorated::no>();
        auto v_mp = v_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>()
                     + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>()
                    + static_cast<size_t>(gqa_h) * (BQ * BK);
        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);

        // 1. Stage this SG's Q[8 rows, 128 dims] as 8 MatA operands.
        MatA qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
        #define QSA_XMX_LOAD_QA(J, QA) do { \
            hf* qbuf = (SHARE_QS ? &k_slm[0] : &q_stage[0]) + static_cast<size_t>(sg_id) * (BQ * 16); \
            _Pragma("unroll") \
            for (int r = 0; r < BQ; ++r) { \
                const int mr = m0 + r; \
                const float val = (mr < M) \
                    ? Q[(static_cast<size_t>(mr) * n_heads + qh) * HD + d_half + (J) * 16 + lane] \
                    : 0.0f; \
                qbuf[r * 16 + lane] = static_cast<hf>(sycl::clamp(val, -65504.0f, 65504.0f)); \
            } \
            sycl::group_barrier(sg); \
            jm::joint_matrix_load(sg, QA, \
                q_stage_mp + static_cast<size_t>(sg_id) * (BQ * 16), 16); \
            sycl::group_barrier(sg); \
        } while (0)
        QSA_XMX_LOAD_QA(0, qa0); QSA_XMX_LOAD_QA(1, qa1);
        QSA_XMX_LOAD_QA(2, qa2); QSA_XMX_LOAD_QA(3, qa3);
        QSA_XMX_LOAD_QA(4, qa4); QSA_XMX_LOAD_QA(5, qa5);
        QSA_XMX_LOAD_QA(6, qa6); QSA_XMX_LOAD_QA(7, qa7);
        #undef QSA_XMX_LOAD_QA
        // SHARE_QS reuses k_slm for Q staging; every SG finishes its MatA loads before the first
        // K tile overwrites k_slm.
        if constexpr (SHARE_QS) it.barrier(sycl::access::fence_space::local_space);

        // 2. O accumulators: 8 MatC = 8 query rows x 128 dims of this SG's head half.
        MatC o0, o1, o2, o3, o4, o5, o6, o7;
        jm::joint_matrix_fill(sg, o0, 0.0f); jm::joint_matrix_fill(sg, o1, 0.0f);
        jm::joint_matrix_fill(sg, o2, 0.0f); jm::joint_matrix_fill(sg, o3, 0.0f);
        jm::joint_matrix_fill(sg, o4, 0.0f); jm::joint_matrix_fill(sg, o5, 0.0f);
        jm::joint_matrix_fill(sg, o6, 0.0f); jm::joint_matrix_fill(sg, o7, 0.0f);

        // Each D-half SG owns 4 of the 8 query rows for the online-softmax state (dh=0: rows 0..3,
        // dh=1: rows 4..7); both halves cooperate so all 16 SGs stay active during softmax.
        const int row_base = dh * (BQ / 2);
        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;

        const int key0 = tid >> 5;          // 0..7
        const int d8 = (tid & 31) * 8;      // 0..248, step 8
        const int blk = d8 >> 5;

        const int tile_begin = SPLIT_OUT ? (split * n_tiles) / n_splits : 0;
        const int tile_end = SPLIT_OUT ? ((split + 1) * n_tiles) / n_splits : n_tiles;
        for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int key = key0 + pass * 8;
                int tok;
                if (tile_idx < n_main) {
                    const int entry = tile_idx * 4 + (key >> 2);
                    tok = (entry < n_union)
                        ? (union_g[union_base + entry] * 4 + (key & 3)) : -1;
                } else {
                    tok = (key < tail_span) ? (tail_min + key) : -1;
                }
                hf hk0 = static_cast<hf>(0.0f), hk1 = hk0, hk2 = hk0, hk3 = hk0;
                hf hk4 = hk0, hk5 = hk0, hk6 = hk0, hk7 = hk0;
                hf hv0 = hk0, hv1 = hk0, hv2 = hk0, hv3 = hk0;
                hf hv4 = hk0, hv5 = hk0, hv6 = hk0, hv7 = hk0;
                if (tok >= 0) {
                    if constexpr (KVV == B70_KV_Q4) {
                        if (have_sink && tok < B70_KV_SINK_POS) {
                            const size_t sb = b70_kv_sink_index(0, tok, kvh, n_kv_heads, d8);
                            hk0 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 0]));
                            hk1 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 1]));
                            hk2 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 2]));
                            hk3 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 3]));
                            hk4 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 4]));
                            hk5 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 5]));
                            hk6 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 6]));
                            hk7 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[sb + 7]));
                            hv0 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 0]));
                            hv1 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 1]));
                            hv2 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 2]));
                            hv3 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 3]));
                            hv4 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 4]));
                            hv5 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 5]));
                            hv6 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 6]));
                            hv7 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[sb + 7]));
                        } else {
                            const size_t row_base = static_cast<size_t>(tok) * static_cast<size_t>(kv_dim)
                                                  + static_cast<size_t>(kvh) * HD;
                            const size_t row = row_base + d8;
                            i8x8 qk, qv;
                            qk.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                sycl::access::decorated::no>(k_q8 + row));
                            const size_t boff = ((row_base + d8) >> 5) * 16u + static_cast<size_t>(d8 & 15);
                            qv.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                sycl::access::decorated::no>(
                                reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(v_q8) + boff)));
                            const size_t sc_off = static_cast<size_t>(tok) * static_cast<size_t>(kv_blks)
                                                + static_cast<size_t>(kvh) * (HD >> 5) + blk;
                            const float ks = static_cast<float>(k_sc[sc_off]);
                            const float vs = static_cast<float>(v_sc[sc_off]);
                            hk0 = static_cast<hf>(static_cast<float>(qk.s0()) * ks);
                            hk1 = static_cast<hf>(static_cast<float>(qk.s1()) * ks);
                            hk2 = static_cast<hf>(static_cast<float>(qk.s2()) * ks);
                            hk3 = static_cast<hf>(static_cast<float>(qk.s3()) * ks);
                            hk4 = static_cast<hf>(static_cast<float>(qk.s4()) * ks);
                            hk5 = static_cast<hf>(static_cast<float>(qk.s5()) * ks);
                            hk6 = static_cast<hf>(static_cast<float>(qk.s6()) * ks);
                            hk7 = static_cast<hf>(static_cast<float>(qk.s7()) * ks);
                            const int sh = (d8 & 16) ? 4 : 0;
                            hv0 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s0()) >> sh) & 0x0Fu) - 8) * vs);
                            hv1 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s1()) >> sh) & 0x0Fu) - 8) * vs);
                            hv2 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s2()) >> sh) & 0x0Fu) - 8) * vs);
                            hv3 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s3()) >> sh) & 0x0Fu) - 8) * vs);
                            hv4 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s4()) >> sh) & 0x0Fu) - 8) * vs);
                            hv5 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s5()) >> sh) & 0x0Fu) - 8) * vs);
                            hv6 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s6()) >> sh) & 0x0Fu) - 8) * vs);
                            hv7 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>(qv.s7()) >> sh) & 0x0Fu) - 8) * vs);
                        }
                    } else {
                        const size_t row_base = static_cast<size_t>(tok) * static_cast<size_t>(kv_dim)
                                              + static_cast<size_t>(kvh) * HD;
                        const size_t row = row_base + d8;
                        i8x8 qk, qv;
                        qk.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                            sycl::access::decorated::no>(k_q8 + row));
                        if constexpr (KVV == B70_KV_Q8) {
                            qv.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                sycl::access::decorated::no>(v_q8 + row));
                        }
                        const size_t sc_off = static_cast<size_t>(tok) * static_cast<size_t>(kv_blks)
                                            + static_cast<size_t>(kvh) * (HD >> 5) + blk;
                        const float ks = static_cast<float>(k_sc[sc_off]);
                        const float vs = static_cast<float>(v_sc[sc_off]);
                        hk0 = static_cast<hf>(static_cast<float>(qk.s0()) * ks);
                        hk1 = static_cast<hf>(static_cast<float>(qk.s1()) * ks);
                        hk2 = static_cast<hf>(static_cast<float>(qk.s2()) * ks);
                        hk3 = static_cast<hf>(static_cast<float>(qk.s3()) * ks);
                        hk4 = static_cast<hf>(static_cast<float>(qk.s4()) * ks);
                        hk5 = static_cast<hf>(static_cast<float>(qk.s5()) * ks);
                        hk6 = static_cast<hf>(static_cast<float>(qk.s6()) * ks);
                        hk7 = static_cast<hf>(static_cast<float>(qk.s7()) * ks);
                        if constexpr (KVV == B70_KV_Q8) {
                            hv0 = static_cast<hf>(static_cast<float>(qv.s0()) * vs);
                            hv1 = static_cast<hf>(static_cast<float>(qv.s1()) * vs);
                            hv2 = static_cast<hf>(static_cast<float>(qv.s2()) * vs);
                            hv3 = static_cast<hf>(static_cast<float>(qv.s3()) * vs);
                            hv4 = static_cast<hf>(static_cast<float>(qv.s4()) * vs);
                            hv5 = static_cast<hf>(static_cast<float>(qv.s5()) * vs);
                            hv6 = static_cast<hf>(static_cast<float>(qv.s6()) * vs);
                            hv7 = static_cast<hf>(static_cast<float>(qv.s7()) * vs);
                        }
                    }
                }
                hf* kd = &k_slm[0] + static_cast<size_t>(key) * KV_STRIDE + d8;
                hf* vd = &v_slm[0] + static_cast<size_t>(key) * KV_STRIDE + d8;
                const auto kd_lp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                            sycl::access::decorated::no>(kd);
                const auto vd_lp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                            sycl::access::decorated::no>(vd);
                sycl::half4(hk0, hk1, hk2, hk3).store(0, kd_lp);
                sycl::half4(hk4, hk5, hk6, hk7).store(1, kd_lp);
                sycl::half4(hv0, hv1, hv2, hv3).store(0, vd_lp);
                sycl::half4(hv4, hv5, hv6, hv7).store(1, vd_lp);
            }
            it.barrier(sycl::access::fence_space::local_space);

            MatC sc;
            jm::joint_matrix_fill(sg, sc, 0.0f);
            {
                MatBCol kb;
                #pragma unroll 1
                for (int j = 0; j < D_SLICE / 16; ++j) {
                    jm::joint_matrix_load(sg, kb, k_mp + d_half + j * 16, KV_STRIDE);
                    switch (j) {
                        case 0: jm::joint_matrix_mad(sg, sc, qa0, kb, sc); break;
                        case 1: jm::joint_matrix_mad(sg, sc, qa1, kb, sc); break;
                        case 2: jm::joint_matrix_mad(sg, sc, qa2, kb, sc); break;
                        case 3: jm::joint_matrix_mad(sg, sc, qa3, kb, sc); break;
                        case 4: jm::joint_matrix_mad(sg, sc, qa4, kb, sc); break;
                        case 5: jm::joint_matrix_mad(sg, sc, qa5, kb, sc); break;
                        case 6: jm::joint_matrix_mad(sg, sc, qa6, kb, sc); break;
                        default: jm::joint_matrix_mad(sg, sc, qa7, kb, sc); break;
                    }
                }
            }
            jm::joint_matrix_store(sg, sc, s_sg_mp, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            {
                uint32_t kmask;
                if (tile_idx < n_main) {
                    const int entry = tile_idx * 4 + (lane >> 2);
                    kmask = (entry < n_union)
                        ? static_cast<uint32_t>(union_mask[union_base + entry]) : 0u;
                } else {
                    const int tok = (lane < tail_span) ? (tail_min + lane) : -1;
                    kmask = 0u;
                    if (tok >= 0) {
                        #pragma unroll
                        for (int r = 0; r < BQ; ++r) {
                            if (r < q_cnt) {
                                const int p = pos0 + m0 + r;
                                const int ts = ((p + 1) >> 2) << 2;
                                if (tok >= ts && tok <= p) kmask |= 1u << r;
                            }
                        }
                    }
                }
                const float* sp0 = s_sg;
                const float* sp1 = &s_slm[0] + static_cast<size_t>(sg_id ^ 1) * (BQ * BK);
                hf* p_h = &p_slm[0] + static_cast<size_t>(gqa_h) * (BQ * BK);
                float* a_h = &alpha_slm[0] + static_cast<size_t>(gqa_h) * BQ;
                #define QSA_XMX_SM_ROW(LR, R, MS, SE) do { \
                    const int i = (R) * BK + lane; \
                    if constexpr (SPLIT_OUT) { \
                        if ((R) >= q_cnt) { \
                            if (lane == 0) a_h[(R)] = 1.0f; \
                            p_h[i] = static_cast<hf>(0.0f); \
                            break; \
                        } \
                    } \
                    const bool v = ((kmask >> (R)) & 1u) != 0u; \
                    const float x = v ? ((sp0[i] + sp1[i]) * scale) : -1e38f; \
                    const float tmax = sycl::reduce_over_group(sg, x, sycl::maximum<float>()); \
                    if (tmax > -1e30f) { \
                        float a = 1.0f; \
                        if (tmax > (MS)) { \
                            a = sycl::exp2(((MS) - tmax) * 1.4426950408889634f); \
                            (MS) = tmax; \
                        } \
                        const float e = v ? sycl::exp2((x - (MS)) * 1.4426950408889634f) : 0.0f; \
                        const float tsum = sycl::reduce_over_group(sg, e, sycl::plus<float>()); \
                        (SE) = (SE) * a + tsum; \
                        if (lane == 0) a_h[(R)] = a; \
                        p_h[i] = static_cast<hf>(e); \
                    } else { \
                        if (lane == 0) a_h[(R)] = 1.0f; \
                        p_h[i] = static_cast<hf>(0.0f); \
                    } \
                } while (0)
                QSA_XMX_SM_ROW(0, row_base + 0, ms0, se0);
                QSA_XMX_SM_ROW(1, row_base + 1, ms1, se1);
                QSA_XMX_SM_ROW(2, row_base + 2, ms2, se2);
                QSA_XMX_SM_ROW(3, row_base + 3, ms3, se3);
                #undef QSA_XMX_SM_ROW
            }
            it.barrier(sycl::access::fence_space::local_space);

            const float* a_h = &alpha_slm[0] + static_cast<size_t>(gqa_h) * BQ;
            bool need_scale = false;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) need_scale = need_scale || (a_h[r] != 1.0f);
            if (need_scale) {
                #define QSA_XMX_SCALE(O) do { \
                    int e = 0; \
                    jm::joint_matrix_apply(sg, O, [&](float& x) { x *= a_h[e++]; }); \
                } while (0)
                QSA_XMX_SCALE(o0); QSA_XMX_SCALE(o1); QSA_XMX_SCALE(o2); QSA_XMX_SCALE(o3);
                QSA_XMX_SCALE(o4); QSA_XMX_SCALE(o5); QSA_XMX_SCALE(o6); QSA_XMX_SCALE(o7);
                #undef QSA_XMX_SCALE
            }

            MatA pa;
            jm::joint_matrix_load(sg, pa, p_h_mp, BK);
            #pragma unroll 1
            for (int j = 0; j < D_SLICE / 16; ++j) {
                MatBRow vb;
                jm::joint_matrix_load(sg, vb, v_mp + d_half + j * 16, KV_STRIDE);
                switch (j) {
                    case 0: jm::joint_matrix_mad(sg, o0, pa, vb, o0); break;
                    case 1: jm::joint_matrix_mad(sg, o1, pa, vb, o1); break;
                    case 2: jm::joint_matrix_mad(sg, o2, pa, vb, o2); break;
                    case 3: jm::joint_matrix_mad(sg, o3, pa, vb, o3); break;
                    case 4: jm::joint_matrix_mad(sg, o4, pa, vb, o4); break;
                    case 5: jm::joint_matrix_mad(sg, o5, pa, vb, o5); break;
                    case 6: jm::joint_matrix_mad(sg, o6, pa, vb, o6); break;
                    default: jm::joint_matrix_mad(sg, o7, pa, vb, o7); break;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if constexpr (!SPLIT_OUT) {
            if (lane == 0) {
                float* inv = &inv_slm[0] + static_cast<size_t>(gqa_h) * BQ + row_base;
                inv[0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
                inv[1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
                inv[2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
                inv[3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);

            const float* inv_h = &inv_slm[0] + static_cast<size_t>(gqa_h) * BQ;
            #define QSA_XMX_STORE(J, O) do { \
                int e = 0; \
                jm::joint_matrix_apply(sg, O, [&](float& x) { x *= inv_h[e++]; }); \
                const int dglob = d_half + (J) * 16; \
                if (m0 + BQ <= M) { \
                    jm::joint_matrix_store( \
                        sg, O, \
                        sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                 sycl::access::decorated::no>( \
                            out + (static_cast<size_t>(m0) * n_heads + qh) * HD + dglob), \
                        static_cast<size_t>(n_heads) * HD, jm::layout::row_major); \
                } else { \
                    jm::joint_matrix_store(sg, O, s_sg_mp, BK, jm::layout::row_major); \
                    sycl::group_barrier(sg); \
                    for (int r = 0; r < BQ; ++r) { \
                        if (m0 + r < M) { \
                            out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + dglob + lane] = \
                                s_sg[r * BK + lane]; \
                        } \
                    } \
                    sycl::group_barrier(sg); \
                } \
            } while (0)
            QSA_XMX_STORE(0, o0); QSA_XMX_STORE(1, o1); QSA_XMX_STORE(2, o2); QSA_XMX_STORE(3, o3);
            QSA_XMX_STORE(4, o4); QSA_XMX_STORE(5, o5); QSA_XMX_STORE(6, o6); QSA_XMX_STORE(7, o7);
            #undef QSA_XMX_STORE
        } else {
            if (lane == 0) {
                #define QSA_XMX_PART_MS(I, MS, SE) do { \
                    const int mr = m0 + row_base + (I); \
                    if (mr < M) { \
                        const size_t idx = \
                            ((static_cast<size_t>(mr) * n_heads + qh) * n_splits + split) * 2; \
                        part_ms[idx + 0] = (MS); \
                        part_ms[idx + 1] = (SE); \
                    } \
                } while (0)
                QSA_XMX_PART_MS(0, ms0, se0);
                QSA_XMX_PART_MS(1, ms1, se1);
                QSA_XMX_PART_MS(2, ms2, se2);
                QSA_XMX_PART_MS(3, ms3, se3);
                #undef QSA_XMX_PART_MS
            }
            if (tile_begin < tile_end) {
                #define QSA_XMX_STORE_PART(J, O) do { \
                    const int dglob = d_half + (J) * 16; \
                    const size_t head_base = static_cast<size_t>(m0) * n_heads + qh; \
                    if (m0 + BQ <= M) { \
                        float* dst = part_o + \
                            ((head_base * n_splits + split) * HD + dglob); \
                        jm::joint_matrix_store( \
                            sg, O, \
                            sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                     sycl::access::decorated::no>(dst), \
                            static_cast<size_t>(n_heads) * n_splits * HD, jm::layout::row_major); \
                    } else { \
                        jm::joint_matrix_store(sg, O, s_sg_mp, BK, jm::layout::row_major); \
                        sycl::group_barrier(sg); \
                        for (int r = 0; r < BQ; ++r) { \
                            if (m0 + r < M) { \
                                const size_t hi = static_cast<size_t>(m0 + r) * n_heads + qh; \
                                part_o[((hi * n_splits + split) * HD + dglob + lane)] = \
                                    s_sg[r * BK + lane]; \
                            } \
                        } \
                        sycl::group_barrier(sg); \
                    } \
                } while (0)
                QSA_XMX_STORE_PART(0, o0); QSA_XMX_STORE_PART(1, o1);
                QSA_XMX_STORE_PART(2, o2); QSA_XMX_STORE_PART(3, o3);
                QSA_XMX_STORE_PART(4, o4); QSA_XMX_STORE_PART(5, o5);
                QSA_XMX_STORE_PART(6, o6); QSA_XMX_STORE_PART(7, o7);
                #undef QSA_XMX_STORE_PART
            }
        }
    }
};

// QSA 8-query tile union builder (port of xe-serve qwen4_qsa_tile8_union) for our top_blocks layout:
// rows in a tile with nv > n_top_pool contribute their selected top_blocks; dense rows (nv <= n_top_pool)
// contribute all complete blocks [0, nv). Output is ascending by block id with an 8-bit row mask per block.
inline void launch_qsa_tile8_union(
    sycl::queue& q,
    const int32_t* top_blocks, // [M, n_top_pool]
    int32_t* union_g,          // [ceil(M/8), union_cap]
    uint8_t* union_mask,       // [ceil(M/8), union_cap]
    int32_t* union_cnt,        // [ceil(M/8)]
    int M, int pos0, int kpool, int n_top_pool, int union_cap
) {
    const int n_tiles = (M + 7) >> 3;
    if (n_tiles <= 0) return;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> mask_words(4096, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 256u, 256u),
                       [=](sycl::nd_item<1> it) {
            const int tile = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int m0 = tile * 8;
            const int m_end = (m0 + 8 < M) ? (m0 + 8) : M;
            const int q_cnt = m_end - m0;
            if (q_cnt <= 0) return;
            const int pos_last = pos0 + m_end - 1;
            const int max_comp_g = (pos_last + 1) / kpool;
            const size_t out_base = static_cast<size_t>(tile) * static_cast<size_t>(union_cap);
            uint32_t running = 0u;

            for (int s_base = 0; s_base < max_comp_g; s_base += 16384) {
                int s_len = max_comp_g - s_base;
                if (s_len > 16384) s_len = 16384;
                const int n_words = (s_len + 3) >> 2;
                for (int w = lid; w < n_words; w += 256) mask_words[w] = 0u;
                it.barrier(sycl::access::fence_space::local_space);

                for (int r = 0; r < q_cnt; ++r) {
                    const int p = pos0 + m0 + r;
                    const int nv = (p + 1) / kpool;
                    const uint32_t bit = 1u << r;
                    if (nv > n_top_pool) {
                        const int32_t* tb = top_blocks + static_cast<size_t>(m0 + r) * n_top_pool;
                        for (int j = lid; j < n_top_pool; j += 256) {
                            const int g = tb[j];
                            if (g >= s_base && g < s_base + s_len) {
                                const int lg = g - s_base;
                                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                    sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>
                                    aref(mask_words[lg >> 2]);
                                aref.fetch_or(bit << ((lg & 3) * 8));
                            }
                        }
                    } else {
                        const int hi = (nv < s_base + s_len) ? nv : (s_base + s_len);
                        for (int g = s_base + lid; g < hi; g += 256) {
                            const int lg = g - s_base;
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                sycl::memory_scope::work_group,
                                sycl::access::address_space::local_space>
                                aref(mask_words[lg >> 2]);
                            aref.fetch_or(bit << ((lg & 3) * 8));
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int w0 = 0; w0 < n_words; w0 += 256) {
                    const int w = w0 + lid;
                    const uint32_t mw = (w < n_words) ? mask_words[w] : 0u;
                    const uint32_t c = ((mw & 0xFFu) != 0u ? 1u : 0u)
                                     + (((mw >> 8) & 0xFFu) != 0u ? 1u : 0u)
                                     + (((mw >> 16) & 0xFFu) != 0u ? 1u : 0u)
                                     + (((mw >> 24) & 0xFFu) != 0u ? 1u : 0u);
                    const uint32_t scan = sycl::exclusive_scan_over_group(
                        it.get_group(), c, sycl::plus<uint32_t>());
                    const uint32_t total = sycl::reduce_over_group(
                        it.get_group(), c, sycl::plus<uint32_t>());
                    if (mw != 0u) {
                        uint32_t slot = running + scan;
                        const int g_base = s_base + (w << 2);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t m8 = (mw >> (b * 8)) & 0xFFu;
                            if (m8 != 0u) {
                                if (slot < static_cast<uint32_t>(union_cap)) {
                                    union_g[out_base + slot] = g_base + b;
                                    union_mask[out_base + slot] = static_cast<uint8_t>(m8);
                                }
                                ++slot;
                            }
                        }
                    }
                    running += total;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (lid == 0) union_cnt[tile] = static_cast<int32_t>(running);
        });
    }));
}

template <int GRF, int KVV = B70_KV_Q8>
inline void launch_qsa_sparse_attn_256_xmx_q8_grf(
    sycl::queue& q,
    const float* Q,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    [[maybe_unused]] const int32_t* top_blocks,
    int32_t* union_g, uint8_t* union_mask, int32_t* union_cnt, int union_cap,
    float* out,
    int M, int pos0, [[maybe_unused]] int kpool, [[maybe_unused]] int n_top_pool,
    int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    using KType = QsaSparseAttn256XmxQ8Kernel<GRF, false, KVV>;
    const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_q_tiles) * static_cast<size_t>(n_kv_heads);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> q_stage(KType::NSG * KType::BQ * 16, h);
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(
            sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
            KType{Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt, out,
                  M, pos0, n_heads, n_kv_heads, union_cap, scale,
                  k_sink, v_sink,
                  nullptr, nullptr, 1,
                  q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm}
        );
    }));
}

template <int KVV = B70_KV_Q8>
inline void launch_qsa_sparse_attn_256_xmx_q8(
    sycl::queue& q,
    const float* Q,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks,
    int32_t* union_g, uint8_t* union_mask, int32_t* union_cnt, int union_cap,
    float* out,
    int M, int pos0, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    launch_qsa_tile8_union(q, top_blocks, union_g, union_mask, union_cnt,
                           M, pos0, kpool, n_top_pool, union_cap);
    static const bool attn_xmx_v2 = env_flag("B70_QSA_ATTN_XMX_V2", false);
    if (attn_xmx_v2) {
        launch_qsa_sparse_attn_256_xmx_q8_v2_grf<256, KVV>(
            q, Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt,
            union_cap, out, M, pos0, n_heads, n_kv_heads, scale, k_sink, v_sink);
        return;
    }
    // 256-GRF only: the old GRF=128 prefill branch spilled (1152 B) and was removed for the AOT
    // spill-free gate (#174).
    launch_qsa_sparse_attn_256_xmx_q8_grf<256, KVV>(
        q, Q, k_q8, k_sc, v_q8, v_sc, top_blocks, union_g, union_mask, union_cnt,
        union_cap, out, M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale, k_sink, v_sink);
}

// Small-M (M=1..8) decode/verify sparse attention: build the 8-row union once, run the
// same XMX tile kernel as a split-K grid over union tiles (n_splits WGs per kv head),
// then merge the partial (O, max, sum) with the existing flash-decode reducer.
// GRF=256 only: the old GRF=128 prefill branch was removed (it spilled); decode must not
// add a spilling image (B70_SPILL_GATE=report).
template <int KVV = B70_KV_Q8>
inline void launch_qsa_sparse_attn_256_decode_xmx_q8(
    sycl::queue& q,
    const float* Q,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks,
    int32_t* union_g, uint8_t* union_mask, int32_t* union_cnt, int union_cap,
    float* part_o, float* part_ms,
    float* out,
    int M, int pos0, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, float scale, int n_splits, bool pipe = false,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    if (n_splits < 1 || n_splits > 32) throw std::invalid_argument("qsa decode split count");
    launch_qsa_tile8_union(q, top_blocks, union_g, union_mask, union_cnt,
                           M, pos0, kpool, n_top_pool, union_cap);
    if (pipe) {
        launch_qsa_sparse_attn_256_xmx_q8_decode_pipe_grf<256, KVV>(
            q, Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt, union_cap,
            part_o, part_ms, M, pos0, n_heads, n_kv_heads, scale, n_splits, k_sink, v_sink);
    } else {
        using KType = QsaSparseAttn256XmxQ8Kernel<256, true, KVV>;
        const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
        const size_t total_wg = static_cast<size_t>(n_q_tiles) * static_cast<size_t>(n_kv_heads)
                              * static_cast<size_t>(n_splits);
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> q_stage(KType::NSG * KType::BQ * 16, h);
            sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
            sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
            sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
            sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
            sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
            sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
            h.parallel_for(
                sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                KType{Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt, out,
                      M, pos0, n_heads, n_kv_heads, union_cap, scale,
                      k_sink, v_sink,
                      part_o, part_ms, n_splits,
                      q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm}
            );
        }));
    }
    const size_t red_wgs = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
    if (n_splits <= 16) {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(red_wgs * 16u, 16u),
            GqaFlashDecode256ReduceKernel<true>{part_o, part_ms, out, n_splits}
        ));
    } else {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(red_wgs * 16u, 16u),
            GqaFlashDecode256ReduceKernel<false>{part_o, part_ms, out, n_splits}
        ));
    }
}

// Direct Sparse QSA GQA Attention (HD=256 compile-time unrolled, 0 B spill / 0 B private!)
// Attends ONLY over the <= n_top_pool*kpool + n_tail selected positions (no O(n_kv) dense mask!).
// Wave-8I TREE = true (DDTree verify, M <= 8 -> generic kernel only): row m sits at logical position pos0 + depth(m);
// a key at logical position t >= pos0 is read from the physical slot of m's ancestor at depth t - pos0.
template <int KVK, int KVV, bool TREE = false>
inline bool launch_qsa_sparse_attn_256(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks, // [M, n_top_pool]
    float* out,
    int M, int pos0, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, float scale,
    [[maybe_unused]] DdTreePlan tree = DdTreePlan{},
    [[maybe_unused]] int32_t* union_g = nullptr,
    [[maybe_unused]] uint8_t* union_mask = nullptr,
    [[maybe_unused]] int32_t* union_cnt = nullptr,
    [[maybe_unused]] int union_cap = 0,
    [[maybe_unused]] float* split_scratch = nullptr,
    [[maybe_unused]] size_t split_scratch_floats = 0,
    [[maybe_unused]] const uint16_t* k_sink = nullptr,
    [[maybe_unused]] const uint16_t* v_sink = nullptr,
    [[maybe_unused]] bool allow_int8 = false
) {
    if constexpr (TREE) {
        if (M != tree.n || M < 2 || M > kDdTreeRows) throw std::invalid_argument("launch_qsa_sparse_attn_256: tree rows");
    }
    if constexpr (KVK != B70_KV_F16 && KVV != B70_KV_F16 && !TREE) {
        // q8_0 KV used to fall through to the 16-way split-K kernel below, which re-reads every
        // K/V byte once per Q-head: for GQA-8 that is 8x the DRAM traffic of the shared-KV tile.
        // Default on: +5.9 % prefill at 14 256 tok (qsa_attn 267.3 -> 164.3 ms/step), TOKENS md5
        // identical on q8_0 and f16. B70_QSA_TILED=0 restores the split-K path.
        static const bool tiled_q8 = env_flag("B70_QSA_TILED", true);
        if constexpr (KVK == B70_KV_Q8) {
            static const bool attn_xmx_q8 = env_flag("B70_QSA_ATTN_XMX", false);
            static const bool attn_xmx_q8_v2 = env_flag("B70_QSA_ATTN_XMX_V2", false);
            static const bool attn_decode_xmx_q8 = env_flag("B70_QSA_ATTN_DECODE_XMX", false);
            static const bool attn_decode_pipe_q8 = env_flag("B70_QSA_ATTN_DECODE_PIPE", false);
            if constexpr (B70_HAS_XMX) {
                const bool xmx_ok = tiled_q8 && kpool == 4 && n_heads == n_kv_heads * 8 &&
                    union_g && union_mask && union_cnt &&
                    union_cap >= qsa_tile8_union_cap(n_top_pool);
                if (xmx_ok && (attn_xmx_q8 || attn_xmx_q8_v2) && M >= 32) {
                    if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q8) {
                        if (allow_int8) {
                            qsa_int8_prefill::Args a{
                                Q, k_q8, k_sc, v_q8, v_sc, top_blocks, out,
                                M, pos0, n_top_pool, n_heads, n_kv_heads, scale};
                            if (qsa_int8_prefill::try_launch(q, a, 256, kpool)) return false;
                        }
                    }
                    launch_qsa_sparse_attn_256_xmx_q8<KVV>(
                        q, Q, k_q8, k_sc, v_q8, v_sc, top_blocks,
                        union_g, union_mask, union_cnt, union_cap, out,
                        M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale, k_sink, v_sink);
                    return false;
                }
                // M=1 draft/MTP0 stays on the old path: its XMX gain (~0.2 ms/step) is offset by a
                // 4K accept drop (78.5->74.0 %), and keeping M=1 exact preserves PPL/MTP0 md5.
                if (xmx_ok && (attn_decode_xmx_q8 || attn_decode_pipe_q8) && M >= 2 && M <= 8 &&
                    split_scratch && split_scratch_floats > 0) {
                    static const int req_splits = env_int("B70_QSA_ATTN_DECODE_SPLIT", 32);
                    int n_splits = std::max(1, std::min(req_splits, 32));
                    const int max_by_pool = std::max(1, (n_top_pool + 7) / 8);
                    if (n_splits > max_by_pool) n_splits = max_by_pool;
                    const size_t need_per_split =
                        static_cast<size_t>(M) * static_cast<size_t>(n_heads) * 258u;
                    const int max_by_scratch =
                        static_cast<int>(split_scratch_floats / need_per_split);
                    if (n_splits > max_by_scratch) n_splits = max_by_scratch;
                    if (n_splits >= 1) {
                        const size_t part_o_floats =
                            static_cast<size_t>(M) * static_cast<size_t>(n_heads) *
                            static_cast<size_t>(n_splits) * 256u;
                        launch_qsa_sparse_attn_256_decode_xmx_q8<KVV>(
                            q, Q, k_q8, k_sc, v_q8, v_sc, top_blocks,
                            union_g, union_mask, union_cnt, union_cap,
                            split_scratch, split_scratch + part_o_floats, out,
                            M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale, n_splits,
                            attn_decode_pipe_q8, k_sink, v_sink);
                        return false;
                    }
                }
            }
        }
        if (tiled_q8 && M >= 16 && n_kv_heads > 0 && n_heads == n_kv_heads * 8) {
            using KType = GqaSparseAttn256Gqa8Q8Kernel<16, KVK, KVV>;
            const size_t total_wg = static_cast<size_t>(M) * static_cast<size_t>(n_kv_heads);
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> k_slm(KType::BK * KType::HD, h);
                sycl::local_accessor<float, 1> v_slm(KType::BK * KType::HD, h);
                h.parallel_for(
                    sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                    KType{Q, k_q8, k_sc, v_q8, v_sc, top_blocks, out, M, pos0, kpool, n_top_pool,
                          n_heads, n_kv_heads, scale, k_sink, v_sink, k_slm, v_slm}
                );
            }));
            return false;
        }
    }
    if constexpr (KVK == B70_KV_F16 && KVV == B70_KV_F16 && !TREE) {
        if (M >= 16 && n_kv_heads > 0 && (n_heads == n_kv_heads * 8)) {
            static const bool use_xmx_sparse = []() {
                auto parse_flag = [](const char* s) {
                    if (!s || !*s) return 1;
                    char* end = nullptr;
                    long v = std::strtol(s, &end, 10);
                    return (end != s && v == 0) ? 0 : 1;
                };
                if (const char* e = std::getenv("B70_XMX_SPARSE_ATTN")) return parse_flag(e) != 0;
                if (const char* ep = std::getenv("B70_XMX_PREFILL")) return parse_flag(ep) != 0;
                return true;
            }();
            const size_t total_wg = static_cast<size_t>(M) * static_cast<size_t>(n_kv_heads);
            if constexpr (B70_HAS_XMX) {
            if (use_xmx_sparse) {
                using KType = GqaSparseAttn256Gqa8FastXmxKernel;
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
                    sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::GQA * KType::BK, h);
                    sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BK, h);
                    sycl::local_accessor<float, 1> alpha_slm(KType::GQA, h);
                    sycl::local_accessor<float, 1> inv_slm(KType::GQA, h);
                    h.parallel_for(
                        sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                        KType{Q, k_f16, v_f16, top_blocks, out, M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale,
                              kv_slm, s_slm, p_slm, alpha_slm, inv_slm}
                    );
                }));
                return false;
            }
            }  // B70_HAS_XMX
            using KType = GqaSparseAttn256Gqa8Kernel;
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::HD, h);
                sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::HD, h);
                h.parallel_for(
                    sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                    KType{Q, k_f16, v_f16, top_blocks, out, M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale, k_slm, v_slm}
                );
            }));
            return false;
        }
    }
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int HD = 256;
    constexpr int N_PER_LANE = HD / SG; // 16
    const int kv_dim = n_kv_heads * HD;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = HD / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sscale(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * HD, h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(total_wg) * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int row_off = m;
                [[maybe_unused]] uint32_t anc_m = 0u;
                if constexpr (TREE) {
                    row_off = ddt_depth(tree, m);
                    anc_m = ddt_anc(tree, m);
                }
                int p = pos0 + row_off;
                int seq_len = p + 1;
                int nv = seq_len / kpool;
                int n_tail = seq_len % kpool;
                bool use_sparse = (nv > n_top_pool);
                int n_top_toks = n_top_pool * kpool;
                int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
                const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
                float q_reg[N_PER_LANE];
                float acc[N_PER_LANE];
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;
                const bool have_sink = (KVV == B70_KV_Q4) && k_sink && v_sink;
                constexpr int sink_slot = 0;

                // Exact BF16 sinks for positions 0..3 run before the hot selected-key loop so the
                // cache readers keep their original branch-free body.
                if constexpr (KVV == B70_KV_Q4) {
                    if (have_sink && sg_id == 0) {
                        const bool include_sinks = !use_sparse ||
                            (n_top_pool > 0 && tb != nullptr && tb[0] == 0);
                        if (include_sinks) {
                            const int n_sink_tok = use_sparse ? B70_KV_SINK_POS
                                : ((p + 1 < B70_KV_SINK_POS) ? (p + 1) : B70_KV_SINK_POS);
                            for (int t = 0; t < n_sink_tok; ++t) {
                                float dot_s = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < N_PER_LANE; ++j) {
                                    dot_s += q_reg[j] * b70_kv_sink_read(k_sink, sink_slot, t, kvh, n_kv_heads,
                                                                         lane + j * SG);
                                }
                                const float score_s = sycl::reduce_over_group(sg, dot_s, sycl::plus<float>()) * scale;
                                const float new_max = (score_s > max_s) ? score_s : max_s;
                                const float alpha_s = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                                const float beta_s = sycl::exp(score_s - new_max);
                                sum_e = sum_e * alpha_s + beta_s;
                                max_s = new_max;
                                #pragma unroll
                                for (int j = 0; j < N_PER_LANE; ++j) {
                                    const int d = lane + j * SG;
                                    acc[j] = acc[j] * alpha_s + beta_s *
                                             b70_kv_sink_read(v_sink, sink_slot, t, kvh, n_kv_heads, d);
                                }
                            }
                        }
                    }
                }

                for (int idx = sg_id; idx < n_attend; idx += NSG) {
                    int t;
                    if (!use_sparse) {
                        t = idx;
                    } else if (idx < n_top_toks) {
                        t = tb[idx / kpool] * kpool + (idx % kpool);
                    } else {
                        t = nv * kpool + (idx - n_top_toks);
                    }
                    if constexpr (KVV == B70_KV_Q4) {
                        if (have_sink && t < B70_KV_SINK_POS) continue;
                    }
                    size_t tg = static_cast<size_t>(t);
                    if constexpr (TREE) {
                        if (t >= pos0) tg = static_cast<size_t>(pos0 + ddt_anc_at_depth(anc_m, t - pos0));
                    }
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    if constexpr (KVK == B70_KV_F16) {
                        const sycl::half* kp = k_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q4) {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int b = 0; b < HD / 32; ++b) {
                            const int d0 = b * 32 + lane;
                            const float ks = static_cast<float>(ksp[b]);
                            dot += q_reg[2 * b] * (ks * static_cast<float>(kp[d0]));
                            dot += q_reg[2 * b + 1] * (ks * static_cast<float>(kp[d0 + 16]));
                        }
                    } else if constexpr (KVK == B70_KV_Q8) {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    } else {
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * b70_kv_get<KVK>(k_q8, kv_off, ksp, d >> 5, d);
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (KVV == B70_KV_F16) {
                        const sycl::half* vp = v_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q4) {
                        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v_q8) + (kv_off >> 1) +
                                            static_cast<size_t>(lane);
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int b = 0; b < HD / 32; ++b) {
                            const float vs = static_cast<float>(vsp[b]);
                            const uint8_t byte = vb[b * 16];
                            const float vlo = vs * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                            const float vhi = vs * static_cast<float>(static_cast<int>(byte >> 4) - 8);
                            acc[2 * b]     = acc[2 * b]     * alpha + beta * vlo;
                            acc[2 * b + 1] = acc[2 * b + 1] * alpha + beta * vhi;
                        }
                    } else if constexpr (KVV == B70_KV_Q8) {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    } else {
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * b70_kv_get<KVV>(v_q8, kv_off, vsp, d >> 5, d);
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) sout[sg_id * HD + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f;
                    for (int s = 0; s < NSG; ++s) {
                        float ws = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        if (lane == 0) sscale[s] = ws;
                        g_sum += ssum[s] * ws;
                    }
                    sycl::group_barrier(sg);
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
                    if constexpr (KVV == B70_KV_Q4) {
                        if (k_sink && v_sink) {
                            float x[16];
                            #pragma unroll
                            for (int j = 0; j < N_PER_LANE; ++j) {
                                const int d = lane + j * SG;
                                float val = 0.0f;
                                for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                                x[j] = val * inv_sum;
                            }
                            b70_kv_fwht256_sg(sg, lane, x);
                            #pragma unroll
                            for (int j = 0; j < N_PER_LANE; ++j) optr[lane + j * SG] = x[j];
                        } else {
                            #pragma unroll
                            for (int j = 0; j < N_PER_LANE; ++j) {
                                int d = lane + j * SG;
                                float val = 0.0f;
                                for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                                optr[d] = val * inv_sum;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            float val = 0.0f;
                            for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                            optr[d] = val * inv_sum;
                        }
                    }
                }
            }
        );
    }));
    if constexpr (KVV == B70_KV_Q4) {
        return k_sink != nullptr && v_sink != nullptr;
    }
    return false;
}

// Wide-batch QSA KV Cache Write (slot s = d_slot[b] writes to s * slot_ctx + d_pos[b])
template <int KVK, int KVV>
inline void launch_qsa_kv_write_wide(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_f16, sycl::half* v_f16,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    if constexpr (KVK == B70_KV_F16 && KVV == B70_KV_F16) {
        launch_kv_write_wide_f16(q, K, V, k_f16, v_f16, B, d_slot, d_pos, slot_ctx, n_kv_heads, head_dim);
    } else {
        launch_kv_write_wide_qx<KVK, KVV>(q, K, V, k_q8, k_sc, v_q8, v_sc,
                                          B, d_slot, d_pos, slot_ctx, n_kv_heads, head_dim);
    }
}

// High-Occupancy GQA-8 / GQA-4 L1-Shared Wide-Batch Attention (HD=256, FP16 & Q8_0 KV, 0 SLM, 0 barriers, 0 B spill!)
template <int KVK, int KVV, int NSG>
struct GqaFlashDecode256WideKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    const int32_t* d_slot;
    const int32_t* d_pos;
    int slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h8  = sycl::vec<sycl::half, 8>;
        using i88 = sycl::vec<int8_t, 8>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        const int b     = wg_id / n_h_groups;
        const int h_grp = wg_id % n_h_groups;
        const int qh    = h_grp * NSG + sg_id;
        const int kvh   = qh / gqa_ratio;

        const int seq_len = d_pos[b] + 1;
        const size_t base_pos = static_cast<size_t>(d_slot[b]) * static_cast<size_t>(slot_ctx);
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;

        const size_t head_idx = static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;

        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);

        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;

        const int blk0 = lane >> 2;
        const int blk1 = 4 + (lane >> 2);

        for (int t = 0; t < seq_len; ++t) {
            const size_t tg = base_pos + static_cast<size_t>(t);
            const size_t kv_off = tg * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            if constexpr (KVV == B70_KV_Q4) {
                if (k_sink && v_sink && t >= 0 && t < B70_KV_SINK_POS) {
                    const int slot = d_slot[b];
                    const float dot =
                        q0[0] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 0) +
                        q0[1] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 1) +
                        q0[2] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 2) +
                        q0[3] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 3) +
                        q1[0] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 4) +
                        q1[1] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 5) +
                        q1[2] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 6) +
                        q1[3] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d0 + 7) +
                        q2[0] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 0) +
                        q2[1] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 1) +
                        q2[2] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 2) +
                        q2[3] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 3) +
                        q3[0] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 4) +
                        q3[1] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 5) +
                        q3[2] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 6) +
                        q3[3] * b70_kv_sink_read(k_sink, slot, t, kvh, n_kv_heads, d1 + 7);
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                    if (score > max_s) {
                        const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                        sum_e = sum_e * alpha + 1.0f;
                        max_s = score;
                        #define WSINK_ACC(field, idx, dd) \
                            (field)[idx] = (field)[idx] * alpha + b70_kv_sink_read(v_sink, slot, t, kvh, n_kv_heads, (dd))
                        WSINK_ACC(a0, 0, d0 + 0); WSINK_ACC(a0, 1, d0 + 1); WSINK_ACC(a0, 2, d0 + 2); WSINK_ACC(a0, 3, d0 + 3);
                        WSINK_ACC(a1, 0, d0 + 4); WSINK_ACC(a1, 1, d0 + 5); WSINK_ACC(a1, 2, d0 + 6); WSINK_ACC(a1, 3, d0 + 7);
                        WSINK_ACC(a2, 0, d1 + 0); WSINK_ACC(a2, 1, d1 + 1); WSINK_ACC(a2, 2, d1 + 2); WSINK_ACC(a2, 3, d1 + 3);
                        WSINK_ACC(a3, 0, d1 + 4); WSINK_ACC(a3, 1, d1 + 5); WSINK_ACC(a3, 2, d1 + 6); WSINK_ACC(a3, 3, d1 + 7);
                        #undef WSINK_ACC
                    } else {
                        const float beta = sycl::exp(score - max_s);
                        sum_e += beta;
                        #define WSINK_ADD(field, idx, dd) \
                            (field)[idx] += beta * b70_kv_sink_read(v_sink, slot, t, kvh, n_kv_heads, (dd))
                        WSINK_ADD(a0, 0, d0 + 0); WSINK_ADD(a0, 1, d0 + 1); WSINK_ADD(a0, 2, d0 + 2); WSINK_ADD(a0, 3, d0 + 3);
                        WSINK_ADD(a1, 0, d0 + 4); WSINK_ADD(a1, 1, d0 + 5); WSINK_ADD(a1, 2, d0 + 6); WSINK_ADD(a1, 3, d0 + 7);
                        WSINK_ADD(a2, 0, d1 + 0); WSINK_ADD(a2, 1, d1 + 1); WSINK_ADD(a2, 2, d1 + 2); WSINK_ADD(a2, 3, d1 + 3);
                        WSINK_ADD(a3, 0, d1 + 4); WSINK_ADD(a3, 1, d1 + 5); WSINK_ADD(a3, 2, d1 + 6); WSINK_ADD(a3, 3, d1 + 7);
                        #undef WSINK_ADD
                    }
                    continue;
                }
            }
            if constexpr (KVK == B70_KV_F16 && KVV == B70_KV_F16) {
                const sycl::half* kp = k_f16 + kv_off;
                const h8 k0 = *reinterpret_cast<const h8*>(kp + d0);
                const h8 k1 = *reinterpret_cast<const h8*>(kp + d1);
                const float dot =
                    (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                     q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                    (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                     q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                    (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                     q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                    (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                     q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));

                const sycl::half* vp = v_f16 + kv_off;
                const h8 v0 = *reinterpret_cast<const h8*>(vp + d0);
                const h8 v1 = *reinterpret_cast<const h8*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + static_cast<float>(v0[0]);
                    a0[1] = a0[1] * alpha + static_cast<float>(v0[1]);
                    a0[2] = a0[2] * alpha + static_cast<float>(v0[2]);
                    a0[3] = a0[3] * alpha + static_cast<float>(v0[3]);
                    a1[0] = a1[0] * alpha + static_cast<float>(v0[4]);
                    a1[1] = a1[1] * alpha + static_cast<float>(v0[5]);
                    a1[2] = a1[2] * alpha + static_cast<float>(v0[6]);
                    a1[3] = a1[3] * alpha + static_cast<float>(v0[7]);
                    a2[0] = a2[0] * alpha + static_cast<float>(v1[0]);
                    a2[1] = a2[1] * alpha + static_cast<float>(v1[1]);
                    a2[2] = a2[2] * alpha + static_cast<float>(v1[2]);
                    a2[3] = a2[3] * alpha + static_cast<float>(v1[3]);
                    a3[0] = a3[0] * alpha + static_cast<float>(v1[4]);
                    a3[1] = a3[1] * alpha + static_cast<float>(v1[5]);
                    a3[2] = a3[2] * alpha + static_cast<float>(v1[6]);
                    a3[3] = a3[3] * alpha + static_cast<float>(v1[7]);
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * static_cast<float>(v0[0]);
                    a0[1] += beta * static_cast<float>(v0[1]);
                    a0[2] += beta * static_cast<float>(v0[2]);
                    a0[3] += beta * static_cast<float>(v0[3]);
                    a1[0] += beta * static_cast<float>(v0[4]);
                    a1[1] += beta * static_cast<float>(v0[5]);
                    a1[2] += beta * static_cast<float>(v0[6]);
                    a1[3] += beta * static_cast<float>(v0[7]);
                    a2[0] += beta * static_cast<float>(v1[0]);
                    a2[1] += beta * static_cast<float>(v1[1]);
                    a2[2] += beta * static_cast<float>(v1[2]);
                    a2[3] += beta * static_cast<float>(v1[3]);
                    a3[0] += beta * static_cast<float>(v1[4]);
                    a3[1] += beta * static_cast<float>(v1[5]);
                    a3[2] += beta * static_cast<float>(v1[6]);
                    a3[3] += beta * static_cast<float>(v1[7]);
                }
            } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q8) {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float ks0 = static_cast<float>(ksp[blk0]);
                const float ks1 = static_cast<float>(ksp[blk1]);
                const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                const float dot =
                    (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                     q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                    (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                     q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                    (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                     q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                    (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                     q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));

                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float vs0 = static_cast<float>(vsp[blk0]);
                const float vs1 = static_cast<float>(vsp[blk1]);
                const i88 v0 = *reinterpret_cast<const i88*>(vp + d0);
                const i88 v1 = *reinterpret_cast<const i88*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + (vs0 * static_cast<float>(v0[0]));
                    a0[1] = a0[1] * alpha + (vs0 * static_cast<float>(v0[1]));
                    a0[2] = a0[2] * alpha + (vs0 * static_cast<float>(v0[2]));
                    a0[3] = a0[3] * alpha + (vs0 * static_cast<float>(v0[3]));
                    a1[0] = a1[0] * alpha + (vs0 * static_cast<float>(v0[4]));
                    a1[1] = a1[1] * alpha + (vs0 * static_cast<float>(v0[5]));
                    a1[2] = a1[2] * alpha + (vs0 * static_cast<float>(v0[6]));
                    a1[3] = a1[3] * alpha + (vs0 * static_cast<float>(v0[7]));
                    a2[0] = a2[0] * alpha + (vs1 * static_cast<float>(v1[0]));
                    a2[1] = a2[1] * alpha + (vs1 * static_cast<float>(v1[1]));
                    a2[2] = a2[2] * alpha + (vs1 * static_cast<float>(v1[2]));
                    a2[3] = a2[3] * alpha + (vs1 * static_cast<float>(v1[3]));
                    a3[0] = a3[0] * alpha + (vs1 * static_cast<float>(v1[4]));
                    a3[1] = a3[1] * alpha + (vs1 * static_cast<float>(v1[5]));
                    a3[2] = a3[2] * alpha + (vs1 * static_cast<float>(v1[6]));
                    a3[3] = a3[3] * alpha + (vs1 * static_cast<float>(v1[7]));
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * (vs0 * static_cast<float>(v0[0]));
                    a0[1] += beta * (vs0 * static_cast<float>(v0[1]));
                    a0[2] += beta * (vs0 * static_cast<float>(v0[2]));
                    a0[3] += beta * (vs0 * static_cast<float>(v0[3]));
                    a1[0] += beta * (vs0 * static_cast<float>(v0[4]));
                    a1[1] += beta * (vs0 * static_cast<float>(v0[5]));
                    a1[2] += beta * (vs0 * static_cast<float>(v0[6]));
                    a1[3] += beta * (vs0 * static_cast<float>(v0[7]));
                    a2[0] += beta * (vs1 * static_cast<float>(v1[0]));
                    a2[1] += beta * (vs1 * static_cast<float>(v1[1]));
                    a2[2] += beta * (vs1 * static_cast<float>(v1[2]));
                    a2[3] += beta * (vs1 * static_cast<float>(v1[3]));
                    a3[0] += beta * (vs1 * static_cast<float>(v1[4]));
                    a3[1] += beta * (vs1 * static_cast<float>(v1[5]));
                    a3[2] += beta * (vs1 * static_cast<float>(v1[6]));
                    a3[3] += beta * (vs1 * static_cast<float>(v1[7]));
                }
            } else {
                // Mixed / 4-bit cache: K and V each read with their own codec. q4v keeps K q8_0, so the
                // K dot stays on the direct int8x8 path and only V goes through the 4-bit reader.
                float dot;
                if constexpr (KVK == B70_KV_Q8) {
                    const int8_t* kp = k_q8 + kv_off;
                    const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                    const float ks0 = static_cast<float>(ksp[blk0]);
                    const float ks1 = static_cast<float>(ksp[blk1]);
                    const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                    const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                    dot =
                        (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                         q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                        (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                         q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                        (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                         q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                        (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                         q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));
                } else {
                    const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                    f4 k0a, k0b, k1a, k1b;
                    b70_kv_row8<KVK>(k_q8, kv_off, ksp, blk0, d0, k0a, k0b);
                    b70_kv_row8<KVK>(k_q8, kv_off, ksp, blk1, d1, k1a, k1b);
                    dot =
                        (q0[0] * k0a[0] + q0[1] * k0a[1] + q0[2] * k0a[2] + q0[3] * k0a[3]) +
                        (q1[0] * k0b[0] + q1[1] * k0b[1] + q1[2] * k0b[2] + q1[3] * k0b[3]) +
                        (q2[0] * k1a[0] + q2[1] * k1a[1] + q2[2] * k1a[2] + q2[3] * k1a[3]) +
                        (q3[0] * k1b[0] + q3[1] * k1b[1] + q3[2] * k1b[2] + q3[3] * k1b[3]);
                }

                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                f4 v0a, v0b, v1a, v1b;
                b70_kv_row8<KVV>(v_q8, kv_off, vsp, blk0, d0, v0a, v0b);
                b70_kv_row8<KVV>(v_q8, kv_off, vsp, blk1, d1, v1a, v1b);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0 = a0 * alpha + v0a;
                    a1 = a1 * alpha + v0b;
                    a2 = a2 * alpha + v1a;
                    a3 = a3 * alpha + v1b;
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0 += v0a * beta;
                    a1 += v0b * beta;
                    a2 += v1a * beta;
                    a3 += v1b * beta;
                }
            }
        }

        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* optr = out + head_idx * HD;
        *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
        *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
        *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
        *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
    }
};

// Wide-batch QSA Dense GQA Attention (HD=256 compile-time unrolled, 0 B spill / 0 B private!)
// Exact match to launch_gqa_attn_impl<KVMODE> for head_dim == 256 (NSG=16, SG=16) with slot_ctx <= 2051.
template <int KVMODE>
inline void launch_qsa_attn_wide(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    constexpr int KVK = b70_kv_mode<KVMODE>::k;
    constexpr int KVV = b70_kv_mode<KVMODE>::v;
    static const bool use_fd_wide = env_flag("B70_FLASH_DECODE_WIDE", true);
    if (use_fd_wide && (n_heads % n_kv_heads) == 0) {
        const int gqa_ratio = n_heads / n_kv_heads;
        if ((gqa_ratio % 8) == 0 && B * (n_heads / 8) >= 80) {
            using WideK = GqaFlashDecode256WideKernel<KVK, KVV, 8>;
            const int n_h_groups = n_heads / 8;
            const size_t total_wgs = static_cast<size_t>(B) * static_cast<size_t>(n_h_groups);
            constexpr size_t WG_SZ = 8u * 16u;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
                WideK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                      d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups, scale,
                      k_sink, v_sink}
            ));
            return;
        }
        if ((gqa_ratio % 4) == 0 && B * (n_heads / 4) >= 40) {
            using WideK = GqaFlashDecode256WideKernel<KVK, KVV, 4>;
            const int n_h_groups = n_heads / 4;
            const size_t total_wgs = static_cast<size_t>(B) * static_cast<size_t>(n_h_groups);
            constexpr size_t WG_SZ = 4u * 16u;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
                WideK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                      d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups, scale,
                      k_sink, v_sink}
            ));
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int HD = 256;
    constexpr int N_PER_LANE = HD / SG; // 16
    const int kv_dim = n_kv_heads * HD;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = HD / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = B * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sscale(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * HD, h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(total_wg) * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int b = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int seq_len = d_pos[b] + 1;
                size_t base_pos = static_cast<size_t>(d_slot[b]) * static_cast<size_t>(slot_ctx);

                const float* qptr = Q + (static_cast<size_t>(b) * n_heads + qh) * HD;
                float q_reg[N_PER_LANE];
                float acc[N_PER_LANE];
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;
                const bool have_sink = (KVV == B70_KV_Q4) && k_sink && v_sink;
                const int sink_slot = d_slot[b];

                if constexpr (KVV == B70_KV_Q4) {
                    if (have_sink && sg_id == 0) {
                        const int n_sink_tok = (seq_len < B70_KV_SINK_POS) ? seq_len : B70_KV_SINK_POS;
                        for (int t = 0; t < n_sink_tok; ++t) {
                            float dot_s = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < N_PER_LANE; ++j) {
                                dot_s += q_reg[j] * b70_kv_sink_read(k_sink, sink_slot, t, kvh, n_kv_heads,
                                                                     lane + j * SG);
                            }
                            const float score_s = sycl::reduce_over_group(sg, dot_s, sycl::plus<float>()) * scale;
                            const float new_max = (score_s > max_s) ? score_s : max_s;
                            const float alpha_s = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                            const float beta_s = sycl::exp(score_s - new_max);
                            sum_e = sum_e * alpha_s + beta_s;
                            max_s = new_max;
                            #pragma unroll
                            for (int j = 0; j < N_PER_LANE; ++j) {
                                const int d = lane + j * SG;
                                acc[j] = acc[j] * alpha_s + beta_s *
                                         b70_kv_sink_read(v_sink, sink_slot, t, kvh, n_kv_heads, d);
                            }
                        }
                    }
                }

                for (int t = sg_id; t < seq_len; t += NSG) {
                    if constexpr (KVV == B70_KV_Q4) {
                        if (have_sink && t < B70_KV_SINK_POS) continue;
                    }
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    if constexpr (KVK == B70_KV_F16) {
                        const sycl::half* kp = k_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q4) {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int b = 0; b < HD / 32; ++b) {
                            const int d0 = b * 32 + lane;
                            const float ks = static_cast<float>(ksp[b]);
                            dot += q_reg[2 * b] * (ks * static_cast<float>(kp[d0]));
                            dot += q_reg[2 * b + 1] * (ks * static_cast<float>(kp[d0 + 16]));
                        }
                    } else if constexpr (KVK == B70_KV_Q8) {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    } else {
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * b70_kv_get<KVK>(k_q8, kv_off, ksp, d >> 5, d);
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (KVV == B70_KV_F16) {
                        const sycl::half* vp = v_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else if constexpr (KVK == B70_KV_Q8 && KVV == B70_KV_Q4) {
                        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v_q8) + (kv_off >> 1) +
                                            static_cast<size_t>(lane);
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int b = 0; b < HD / 32; ++b) {
                            const float vs = static_cast<float>(vsp[b]);
                            const uint8_t byte = vb[b * 16];
                            const float vlo = vs * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                            const float vhi = vs * static_cast<float>(static_cast<int>(byte >> 4) - 8);
                            acc[2 * b]     = acc[2 * b]     * alpha + beta * vlo;
                            acc[2 * b + 1] = acc[2 * b + 1] * alpha + beta * vhi;
                        }
                    } else if constexpr (KVV == B70_KV_Q8) {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    } else {
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * b70_kv_get<KVV>(v_q8, kv_off, vsp, d >> 5, d);
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) sout[sg_id * HD + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f;
                    for (int s = 0; s < NSG; ++s) {
                        float ws = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        if (lane == 0) sscale[s] = ws;
                        g_sum += ssum[s] * ws;
                    }
                    sycl::group_barrier(sg);
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(b) * n_heads + qh) * HD;
                    #pragma unroll
                    for (int j = 0; j < N_PER_LANE; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

// MTP input prep: eh_cat[m*hc + s] = [rmsnorm(tok_embd[m], enorm), rmsnorm(h[m, s], hnorm[s])]
inline void launch_mtp_eh_concat(
    sycl::queue& q,
    const float* tok_embd, // [M, E]
    const float* h_in,     // [M, hc, E]
    const float* enorm,    // [E]
    const float* hnorm,    // [hc, E]
    float* eh_cat,         // [M * hc, 2 * E]
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * hc;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> se(WG, h);
        sycl::local_accessor<float, 1> sh(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            int ms  = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            int m   = ms / hc;
            int s   = ms % hc;
            const float* ep = tok_embd + static_cast<size_t>(m)  * E;
            const float* hp = h_in     + static_cast<size_t>(ms) * E;
            const float* wn = hnorm    + static_cast<size_t>(s)  * E;
            float* out_row  = eh_cat   + static_cast<size_t>(ms) * (2 * E);

            float ae = 0.0f, ah = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float ev = ep[i], hv = hp[i];
                ae += ev * ev;
                ah += hv * hv;
            }
            se[tid] = ae;
            sh[tid] = ah;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) { se[tid] += se[tid + st]; sh[tid] += sh[tid + st]; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_e = sycl::rsqrt(se[0] / static_cast<float>(E) + eps);
            float inv_h = sycl::rsqrt(sh[0] / static_cast<float>(E) + eps);
            for (int i = tid; i < E; i += WG) {
                out_row[i]     = ep[i] * inv_e * enorm[i];
                out_row[E + i] = hp[i] * inv_h * wn[i];
            }
        });
    }));
}

// Split MTP input norm for separate fc_embedding [E, E] and fc_hidden [E, E]:
//   emb_out[m]     = rmsnorm(tok_embd[m], enorm)     (M rows)
//   h_out[m*hc+s]  = rmsnorm(h_in[m*hc+s], hnorm[s]) (M*hc rows)
inline void launch_mtp_eh_norm_split(
    sycl::queue& q,
    const float* tok_embd,
    const float* h_in,
    const float* enorm,
    const float* hnorm,
    float* emb_out,
    float* h_out,
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * (hc + 1); // groups 0..M-1: emb, groups M..M*(hc+1)-1: h
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ss(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            const int g   = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* src = nullptr;
            const float* w   = nullptr;
            float* dst       = nullptr;
            if (g < M) {
                src = tok_embd + static_cast<size_t>(g) * E;
                w   = enorm;
                dst = emb_out + static_cast<size_t>(g) * E;
            } else {
                const int ms = g - M;
                const int s  = ms % hc;
                src = h_in  + static_cast<size_t>(ms) * E;
                w   = hnorm + static_cast<size_t>(s)  * E;
                dst = h_out + static_cast<size_t>(ms) * E;
            }
            float acc = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float v = src[i];
                acc += v * v;
            }
            ss[tid] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) ss[tid] += ss[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float inv = sycl::rsqrt(ss[0] / static_cast<float>(E) + eps);
            for (int i = tid; i < E; i += WG) dst[i] = src[i] * inv * w[i];
        });
    }));
}

// Broadcast-add emb_proj[m, i] into res_hc[(m*hc + s)*E + i] for all streams s in [0, hc)
inline void launch_mtp_add_emb_broadcast(
    sycl::queue& q,
    const float* emb_proj, // [M, E]
    float* res_hc,         // [M * hc, E]
    int M, int hc, int E
) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(hc) * static_cast<size_t>(E);
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t i = idx % static_cast<size_t>(E);
        const size_t m = idx / static_cast<size_t>(hc * E);
        res_hc[idx] += emb_proj[m * static_cast<size_t>(E) + i];
    }));
}

// Vocab-sharded batched deterministic argmax: returns global vocab ID + max logit value per row.
// When tmp_vals/tmp_ids (>= B * 128) are provided and local_vocab >= 4096, runs a deterministic
// 2-stage 128-WG parallel argmax (~450+ GB/s vs 3.1 GB/s 1-WG scan), breaking ties by lower index.
constexpr int B70_ARGMAX_PARTS = 128;

inline void launch_argmax_val_batched(
    sycl::queue& q, const float* logits, int B, int local_vocab, int vocab_offset,
    int32_t* out_ids, float* out_vals,
    float* tmp_vals = nullptr, int32_t* tmp_ids = nullptr,
    const int32_t* id_map = nullptr
) {
    constexpr int SG = 16;
    if (local_vocab <= 0) throw std::invalid_argument("argmax requires a nonempty vocabulary shard");
    const int base_off = id_map ? 0 : vocab_offset;
    if (tmp_vals != nullptr && tmp_ids != nullptr && local_vocab >= 4096) {
        constexpr int PARTS = B70_ARGMAX_PARTS;
        constexpr int NSG1 = 16;
        constexpr int WG1 = NSG1 * SG;
        const int chunk = (local_vocab + PARTS - 1) / PARTS;

        // Stage 1: B * 128 WGs scan contiguous chunks in parallel (1 barrier/WG)
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG1, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG1, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS * WG1, WG1),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int wg_id = static_cast<int>(it.get_group(0));
                    int b     = wg_id / PARTS;
                    int part  = wg_id % PARTS;
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    int start = part * chunk;
                    int end   = start + chunk;
                    if (end > local_vocab) end = local_vocab;

                    const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_i = 0x7FFFFFFF;
                    for (int i = start + tid; i < end; i += WG1) {
                        float v = lb[i];
                        int32_t gi = base_off + i;
                        if (v > best_v || (v == best_v && gi < best_i)) {
                            best_v = v;
                            best_i = gi;
                        }
                    }

                    float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                    int32_t cand = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
                    int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float v = smax[lane];
                        int32_t idx = sidx[lane];
                        float wg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        int32_t wc = (v == wg_max) ? idx : 0x7FFFFFFF;
                        int32_t wg_i = sycl::reduce_over_group(sg, wc, sycl::minimum<int32_t>());
                        if (lane == 0) {
                            tmp_vals[static_cast<size_t>(b) * PARTS + part] = wg_max;
                            tmp_ids[static_cast<size_t>(b) * PARTS + part]  = wg_i;
                        }
                    }
                }
            );
        }));

        // Stage 2: B WGs x 128 threads reduce the 128 partial (val, idx) pairs (1 barrier/WG)
        constexpr int NSG2 = PARTS / SG; // 8
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG2, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG2, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS, PARTS),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int b     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    float v = tmp_vals[static_cast<size_t>(b) * PARTS + tid];
                    int32_t idx = tmp_ids[static_cast<size_t>(b) * PARTS + tid];
                    float sg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    int32_t cand = (v == sg_max) ? idx : 0x7FFFFFFF;
                    int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float sv = (lane < NSG2) ? smax[lane] : -std::numeric_limits<float>::infinity();
                        int32_t si = (lane < NSG2) ? sidx[lane] : 0x7FFFFFFF;
                        float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                        int32_t gc = (sv == g_max) ? si : 0x7FFFFFFF;
                        int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                        if (lane == 0) {
                            if (id_map) {
                                const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                                out_ids[b] = id_map[li];
                            } else {
                                out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                            }
                            out_vals[b] = g_max;
                        }
                    }
                }
            );
        }));
        return;
    }

    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<int32_t, 1> sidx(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int b     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_i = 0x7FFFFFFF;
                for (int i = tid; i < local_vocab; i += WG) {
                    float v = lb[i];
                    int32_t gi = base_off + i;
                    if (v > best_v || (v == best_v && gi < best_i)) { best_v = v; best_i = gi; }
                }
                float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                int32_t cand = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
                int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    float v = smax[lane];
                    int32_t idx = sidx[lane];
                    float g_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    int32_t gc = (v == g_max) ? idx : 0x7FFFFFFF;
                    int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                    if (lane == 0) {
                        if (id_map) {
                            const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                            out_ids[b] = id_map[li];
                        } else {
                            out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                        }
                        out_vals[b] = g_max;
                    }
                }
            }
        );
    }));
}

// E32: JSON-schema mask applied in place to a vocab shard's logits before the
// existing deterministic argmax. Disallowed tokens become -inf; every rank
// checks the same global mask bitset (mask_bits = full vocabulary width).
inline sycl::event launch_apply_allowed_mask(
    sycl::queue& q, float* logits, int B, int local_vocab, int vocab_offset,
    const uint32_t* mask_words, uint32_t mask_bits, uint32_t mask_stride
) {
    if (B <= 0 || local_vocab <= 0 || vocab_offset < 0 || !logits || !mask_words)
        throw std::invalid_argument("apply_allowed_mask: invalid arguments");
    const uint32_t need_words = mask_bits / 32u + (mask_bits % 32u != 0u);
    if (mask_bits == 0 || mask_stride < need_words)
        throw std::invalid_argument("apply_allowed_mask: mask width mismatch");
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(local_vocab);
    constexpr int WG = 256;
    const size_t global = ((total + WG - 1) / WG) * WG;
    return prof_emit(q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int b = static_cast<int>(idx / static_cast<size_t>(local_vocab));
            const int i = static_cast<int>(idx % static_cast<size_t>(local_vocab));
            const uint32_t gid = static_cast<uint32_t>(vocab_offset + i);
            bool allowed = false;
            if (gid < mask_bits) {
                const uint32_t* row = mask_words + static_cast<size_t>(b) * mask_stride;
                allowed = ((row[gid >> 5u] >> (gid & 31u)) & 1u) != 0u;
            }
            if (!allowed) logits[idx] = -std::numeric_limits<float>::infinity();
        });
    }));
}

// Rescale a partial softmax sum. Equal infinite maxima also have unit weight.
inline float argmax_rescale_sum(float sum, float from_max, float to_max) {
    if (sum == 0.0f || from_max == to_max) return sum;
    return sum * sycl::exp(from_max - to_max);
}

// Exact deterministic 2-stage 128-WG online Milakov-Gimelshein (argmax_id, max_logit, sum_exp) kernel!
// Computes sum_i exp(logit_i - max_logit) in a single pass (~2-3 us on 80K shortlist, 0 B spill)
// so exact softmax confidence p_max = 1 / sum_exp (or TP-combined global p_max) costs ~0.000 ms!
inline void launch_argmax_prob_batched(
    sycl::queue& q, const float* logits, int B, int local_vocab, int vocab_offset,
    int32_t* out_ids, float* out_vals, float* out_sums,
    float* tmp_vals = nullptr, int32_t* tmp_ids = nullptr, float* tmp_sums = nullptr,
    const int32_t* id_map = nullptr
) {
    constexpr int SG = 16;
    if (local_vocab <= 0) throw std::invalid_argument("argmax requires a nonempty vocabulary shard");
    const int base_off = id_map ? 0 : vocab_offset;
    if (tmp_vals != nullptr && tmp_ids != nullptr && tmp_sums != nullptr && local_vocab >= 4096) {
        constexpr int PARTS = B70_ARGMAX_PARTS;
        constexpr int NSG1 = 16;
        constexpr int WG1 = NSG1 * SG;
        const int chunk = (local_vocab + PARTS - 1) / PARTS;

        // Stage 1: B * 128 WGs compute exact partial (max, argmax_id, sum_exp) in parallel
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG1, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG1, h);
            sycl::local_accessor<float, 1> ssum(NSG1, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS * WG1, WG1),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int wg_id = static_cast<int>(it.get_group(0));
                    int b     = wg_id / PARTS;
                    int part  = wg_id % PARTS;
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    int start = part * chunk;
                    int end   = start + chunk;
                    if (end > local_vocab) end = local_vocab;

                    const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_i = 0x7FFFFFFF;
                    float sum_e = 0.0f;
                    for (int i = start + tid; i < end; i += WG1) {
                        const float v = lb[i];
                        if (sycl::isnan(v)) continue;
                        const int32_t gi = base_off + i;
                        if (sum_e == 0.0f) {
                            best_v = v;
                            best_i = gi;
                            sum_e  = 1.0f;
                        } else if (v > best_v) {
                            sum_e  = sum_e * sycl::exp(best_v - v) + 1.0f;
                            best_v = v;
                            best_i = gi;
                        } else {
                            if (v == best_v && gi < best_i) best_i = gi;
                            sum_e += (v == best_v) ? 1.0f : sycl::exp(v - best_v);
                        }
                    }

                    const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                    const int32_t cand = (sum_e > 0.0f && best_v == sg_max) ? best_i : 0x7FFFFFFF;
                    const int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    const float lane_se = argmax_rescale_sum(sum_e, best_v, sg_max);
                    const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const float v     = smax[lane];
                        const int32_t idx = sidx[lane];
                        const float se    = ssum[lane];
                        const float wg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        const int32_t wc   = (se > 0.0f && v == wg_max) ? idx : 0x7FFFFFFF;
                        const int32_t wg_i = sycl::reduce_over_group(sg, wc, sycl::minimum<int32_t>());
                        const float wse    = argmax_rescale_sum(se, v, wg_max);
                        const float wg_se  = sycl::reduce_over_group(sg, wse, sycl::plus<float>());
                        if (lane == 0) {
                            tmp_vals[static_cast<size_t>(b) * PARTS + part] = wg_max;
                            tmp_ids[static_cast<size_t>(b) * PARTS + part]  = wg_i;
                            tmp_sums[static_cast<size_t>(b) * PARTS + part] = wg_se;
                        }
                    }
                }
            );
        }));

        // Stage 2: B WGs x 128 threads merge the 128 partial (val, idx, sum_exp) triples
        constexpr int NSG2 = PARTS / SG; // 8
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG2, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG2, h);
            sycl::local_accessor<float, 1> ssum(NSG2, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS, PARTS),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int b     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    const float v     = tmp_vals[static_cast<size_t>(b) * PARTS + tid];
                    const int32_t idx = tmp_ids[static_cast<size_t>(b) * PARTS + tid];
                    const float se    = tmp_sums[static_cast<size_t>(b) * PARTS + tid];
                    const float sg_max  = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const int32_t cand  = (se > 0.0f && v == sg_max) ? idx : 0x7FFFFFFF;
                    const int32_t sg_i  = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    const float lane_se = argmax_rescale_sum(se, v, sg_max);
                    const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const float sv    = (lane < NSG2) ? smax[lane] : -std::numeric_limits<float>::infinity();
                        const int32_t si  = (lane < NSG2) ? sidx[lane] : 0x7FFFFFFF;
                        const float sse   = (lane < NSG2) ? ssum[lane] : 0.0f;
                        const float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                        const int32_t gc  = (sse > 0.0f && sv == g_max) ? si : 0x7FFFFFFF;
                        const int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                        const float gse   = argmax_rescale_sum(sse, sv, g_max);
                        const float g_se  = sycl::reduce_over_group(sg, gse, sycl::plus<float>());
                        if (lane == 0) {
                            if (id_map) {
                                const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                                out_ids[b] = id_map[li];
                            } else {
                                out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                            }
                            out_vals[b] = g_max;
                            out_sums[b] = g_se;
                        }
                    }
                }
            );
        }));
        return;
    }

    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<int32_t, 1> sidx(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int b     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_i = 0x7FFFFFFF;
                float sum_e = 0.0f;
                for (int i = tid; i < local_vocab; i += WG) {
                    const float v = lb[i];
                    if (sycl::isnan(v)) continue;
                    const int32_t gi = base_off + i;
                    if (sum_e == 0.0f) {
                        best_v = v;
                        best_i = gi;
                        sum_e  = 1.0f;
                    } else if (v > best_v) {
                        sum_e  = sum_e * sycl::exp(best_v - v) + 1.0f;
                        best_v = v;
                        best_i = gi;
                    } else {
                        if (v == best_v && gi < best_i) best_i = gi;
                        sum_e += (v == best_v) ? 1.0f : sycl::exp(v - best_v);
                    }
                }
                const float sg_max  = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const int32_t cand  = (sum_e > 0.0f && best_v == sg_max) ? best_i : 0x7FFFFFFF;
                const int32_t sg_i  = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                const float lane_se = argmax_rescale_sum(sum_e, best_v, sg_max);
                const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float v     = smax[lane];
                    const int32_t idx = sidx[lane];
                    const float se    = ssum[lane];
                    const float g_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const int32_t gc  = (se > 0.0f && v == g_max) ? idx : 0x7FFFFFFF;
                    const int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                    const float gse   = argmax_rescale_sum(se, v, g_max);
                    const float g_se  = sycl::reduce_over_group(sg, gse, sycl::plus<float>());
                    if (lane == 0) {
                        if (id_map) {
                            const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                            out_ids[b] = id_map[li];
                        } else {
                            out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                        }
                        out_vals[b] = g_max;
                        out_sums[b] = g_se;
                    }
                }
            }
        );
    }));
}


// -----------------------------------------------------------------------------
// Wave-8I DDTree commit helpers
// -----------------------------------------------------------------------------
// In-place row compaction along an accepted tree path (path[j] >= j, strictly increasing): for j = 0 .. k - 1
// ascending, row slot(j) <- row slot(path[j]) in a (and b when non-null). slot(x) = slot0 + x, or (slot0 + x) % ring
// when ring > 0 (indexer raw-key ring). One work-item per element walks j in order, so a source row is always read
// before any later step could overwrite it (see ddtree_compact_rows_ref). Pure copies: the bytes are unchanged.
template <class T>
inline void launch_ddtree_compact_rows(sycl::queue& q, T* a, T* b, size_t row_elems, size_t slot0, int ring,
                                       uint32_t path4, int k) {
    if (k > kDdTreeRows) throw std::invalid_argument("launch_ddtree_compact_rows: path longer than 8");
    if (k <= 1 || ddtree_path_identity(path4, k) || row_elems == 0) return;
    constexpr size_t WG = 256;
    const size_t glob = ((row_elems + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t e = it.get_global_id(0);
        if (e >= row_elems) return;
        for (int j = 0; j < k; ++j) {
            const int src = ddt_nib(path4, j);
            if (src == j) continue;
            const size_t ds = (ring > 0) ? ((slot0 + static_cast<size_t>(j)) % static_cast<size_t>(ring))
                                         : (slot0 + static_cast<size_t>(j));
            const size_t ss = (ring > 0) ? ((slot0 + static_cast<size_t>(src)) % static_cast<size_t>(ring))
                                         : (slot0 + static_cast<size_t>(src));
            a[ds * row_elems + e] = a[ss * row_elems + e];
            if (b != nullptr) b[ds * row_elems + e] = b[ss * row_elems + e];
        }
    }));
}

// Draft tokens of a verify block passed by value (constant-index select only: 0 B private memory).
struct DdTreeToks8 {
    int32_t ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// Wave-8I speed mode on a DDTree: out_vals[j] = logit of toks.ids[j] (node j + 1) on verify row rows4 nibble j
// (= parent[j + 1]) of this vocab shard, else -1e38f (a max over TP ranks is the exact logit). Tree twin of
// launch_gather_draft_logits (xe2_gemv.hpp), which reads row j for draft j.
inline void launch_gather_draft_logits_tree(
    sycl::queue& q, const float* logits, int local_vocab, int vocab_offset,
    DdTreeToks8 toks, uint32_t rows4, int n_draft, float* out_vals
) {
    if (n_draft <= 0) return;
    if (n_draft > 8) throw std::invalid_argument("launch_gather_draft_logits_tree: n_draft must be <= 8");
    prof_emit(q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
        const int j = static_cast<int>(it.get_global_id(0));
        if (j >= n_draft) return;
        const int32_t tok = (j == 0 ? toks.ids[0]
                           : j == 1 ? toks.ids[1]
                           : j == 2 ? toks.ids[2]
                           : j == 3 ? toks.ids[3]
                           : j == 4 ? toks.ids[4]
                           : j == 5 ? toks.ids[5]
                           : j == 6 ? toks.ids[6]
                                    : toks.ids[7]);
        const int row = ddt_nib(rows4, j);
        const int64_t li = static_cast<int64_t>(tok) - static_cast<int64_t>(vocab_offset);
        out_vals[j] = (li >= 0 && li < static_cast<int64_t>(local_vocab))
            ? logits[static_cast<size_t>(row) * static_cast<size_t>(local_vocab) + static_cast<size_t>(li)]
            : -1e38f;
    }));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
