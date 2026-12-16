#pragma once
// b70-engine/src/models/qwen4_xedraft_host.hpp — host-only contract for the Qwen4 XeDraft v2 / Glimpse v1
// drafter (format_version = 2, AR32 gru_attn_v1, causal_open, slot_pos_embed, inj_gate). No SYCL:
// slot planning/embeddings, open-key causal mask, suffix-copy ring, vocab-map helpers and the
// VRAM/host-RAM budget estimate. Unit-tested on CPU in shared/test_shared_cpu.cpp.
//
// Geometry and tensor manifest validation live in shared/safetensors.hpp (b70::validate_xedraft_set).
// The GPU proposal path (W4A16/Q4 trunk, causal_open attention, AR32 host decoder, compact in-place
// LM head) is the next integration phase; this header fixes the host contract and budget first.

#include "../../../shared/safetensors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::xedraft {

inline constexpr int kMaxSlots = 16;
inline constexpr int kSuffixCap = 4096;
inline constexpr int kSuffixMaxN = 32;
inline constexpr int kSuffixMaxCand = 64;
inline constexpr int kMaxHints = 6;
inline constexpr int kKvRing = 4096; // power-of-two ring >= context_window(2048) + block_size(8)

[[noreturn]] inline void fail(const std::string& why) {
    throw std::runtime_error("XeDraft: " + why + " (fail-closed)");
}

// BF16 round-to-nearest-even widening/cast, bit-identical to the reference (dspine_f32_to_bf16 / dspine_bf16).
inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct SlotIn {
    int32_t known_tok = -1; // >= 0: fixed token (slot 0 anchor, then forced tokens)
    int32_t hint_tok = -1;  // >= 0: suffix-matcher proposal
    uint8_t hint_len = 0;   // clamped to hint_max_len - 1
};

struct Slots {
    std::array<SlotIn, kMaxSlots> slot{};
    int n = 0;      // block_size
    int known = 0;  // leading known slots, anchor included
    int hinted = 0;
};

inline Slots build_slots(const XeDraftConfig& cfg, int vocab_size, int32_t anchor_tok,
                         std::span<const int32_t> forced, std::span<const int32_t> hint,
                         int hint_match_len) {
    if (cfg.block_size < 2 || cfg.block_size > kMaxSlots) fail("block_size outside [2, 16]");
    if (cfg.hint_max_len < 1 || cfg.hint_max_len > kMaxSlots) fail("hint_max_len outside [1, 16]");
    auto check_tok = [&](int32_t t, const char* what) {
        if (t < 0 || t >= vocab_size) fail(std::string(what) + " token " + std::to_string(t) + " outside vocab");
    };
    if (hint_match_len < 0) fail("negative hint match length");
    Slots s;
    s.n = cfg.block_size;
    check_tok(anchor_tok, "anchor");
    s.slot[0].known_tok = anchor_tok;
    s.known = 1;
    for (const int32_t t : forced) {
        check_tok(t, "forced");
        if (s.known == s.n) break;
        s.slot[static_cast<size_t>(s.known++)].known_tok = t;
    }
    const uint8_t len = static_cast<uint8_t>(std::min(hint_match_len, cfg.hint_max_len - 1));
    for (const int32_t t : hint) {
        check_tok(t, "hint");
        const int i = s.known + s.hinted;
        if (i == s.n) break;
        s.slot[static_cast<size_t>(i)].hint_tok = t;
        s.slot[static_cast<size_t>(i)].hint_len = len;
        ++s.hinted;
    }
    return s;
}

// B-bit query mask for union key index u: context keys are visible to every row; known/hint block
// keys (bit set in open_mask) are visible to every row; mask keys stay causal (query row r >= key j).
constexpr uint32_t open_key_mask(int u, int n_ctx_union, int n_tot_union, int B, uint32_t open_mask) {
    if (u >= n_tot_union || B <= 0) return 0u;
    const uint32_t all_rows = (B >= 16) ? 0xFFFFu : ((1u << B) - 1u);
    if (u < n_ctx_union) return all_rows;
    const int j = u - n_ctx_union;
    if ((open_mask >> j) & 1u) return all_rows;
    return all_rows & ~((1u << j) - 1u);
}

// BF16 [B, H] slot embeddings + open-key mask:
//   known: embed_tokens[known_tok] exact (slot_pos_embed is NEVER added to known slots)
//   hint : bf16(bf16(emb * hint_gate) + hint_len_embed[min(len, h-1)]) + slot_pos_embed[i] (v2)
//   mask : bf16(mask_embed + slot_pos_embed[i]) (v2), or precomputed_mask_pos[i] if supplied
inline uint32_t fill_slot_embeddings(const Slots& slots, int B, const uint16_t* embed_tokens,
                                     const uint16_t* hint_gate, const uint16_t* hint_len_embed,
                                     const uint16_t* mask_embed, int H, int V, int hint_max_len,
                                     uint16_t* out_blk_emb, const uint16_t* slot_pos_embed = nullptr,
                                     const uint16_t* precomputed_mask_pos = nullptr) {
    if (B < 1 || B > kMaxSlots || B > slots.n) fail("slot embed B out of range");
    if (H <= 0 || V <= 0 || hint_max_len < 1) fail("slot embed geometry invalid");
    if (!embed_tokens || !hint_gate || !hint_len_embed || !mask_embed || !out_blk_emb) fail("slot embed null pointer");
    if (slots.slot[0].known_tok < 0) fail("slot 0 must be a known anchor token");
    uint32_t open_mask = 0u;
    for (int i = 0; i < B; ++i) {
        const SlotIn& s = slots.slot[static_cast<size_t>(i)];
        if (s.known_tok >= 0 && s.hint_tok >= 0) fail("slot " + std::to_string(i) + " both known and hinted");
        uint16_t* dst = out_blk_emb + static_cast<size_t>(i) * static_cast<size_t>(H);
        const uint16_t* pos_row =
            slot_pos_embed ? (slot_pos_embed + static_cast<size_t>(i) * static_cast<size_t>(H)) : nullptr;
        if (s.known_tok >= 0) {
            if (s.known_tok >= V) fail("known_tok out of vocab range");
            const uint16_t* src = embed_tokens + static_cast<size_t>(s.known_tok) * static_cast<size_t>(H);
            std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(uint16_t));
            open_mask |= (1u << i);
        } else if (s.hint_tok >= 0) {
            if (s.hint_tok >= V) fail("hint_tok out of vocab range");
            const int bucket = std::min(static_cast<int>(s.hint_len), hint_max_len - 1);
            const uint16_t* emb = embed_tokens + static_cast<size_t>(s.hint_tok) * static_cast<size_t>(H);
            const uint16_t* len_row = hint_len_embed + static_cast<size_t>(bucket) * static_cast<size_t>(H);
            for (int c = 0; c < H; ++c) {
                const uint16_t prod = f32_to_bf16_bits(bf16_to_f32(emb[c]) * bf16_to_f32(hint_gate[c]));
                const uint16_t base = f32_to_bf16_bits(bf16_to_f32(prod) + bf16_to_f32(len_row[c]));
                dst[c] = pos_row ? f32_to_bf16_bits(bf16_to_f32(base) + bf16_to_f32(pos_row[c])) : base;
            }
            open_mask |= (1u << i);
        } else if (precomputed_mask_pos) {
            std::memcpy(dst, precomputed_mask_pos + static_cast<size_t>(i) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(uint16_t));
        } else if (pos_row) {
            for (int c = 0; c < H; ++c)
                dst[c] = f32_to_bf16_bits(bf16_to_f32(mask_embed[c]) + bf16_to_f32(pos_row[c]));
        } else {
            std::memcpy(dst, mask_embed, static_cast<size_t>(H) * sizeof(uint16_t));
        }
    }
    return open_mask;
}

// Longest-suffix matcher over the last kSuffixCap committed tokens (mirrors train_xedraft.py:suffix_match).
struct SuffixMatch {
    int match_len = 0;
    int end_idx = -1;
};

class SuffixHistory {
public:
    void clear() { head_ = 0; size_ = 0; }
    int size() const { return size_; }
    int32_t at(int idx) const { return ring_[static_cast<size_t>((head_ + idx) & (kSuffixCap - 1))]; }

    void push(int32_t tok) {
        if (size_ < kSuffixCap) {
            ring_[static_cast<size_t>((head_ + size_) & (kSuffixCap - 1))] = tok;
            ++size_;
        } else {
            ring_[static_cast<size_t>(head_)] = tok;
            head_ = (head_ + 1) & (kSuffixCap - 1);
        }
    }
    void push(const int32_t* ids, int n) {
        if (!ids || n <= 0) return;
        const int skip = (n > kSuffixCap) ? (n - kSuffixCap) : 0;
        for (int i = skip; i < n; ++i) push(ids[i]);
    }

    SuffixMatch match_latest_with_suffix(std::span<const int32_t> pending, int max_n = kSuffixMaxN,
                                         int max_cand = kSuffixMaxCand) const {
        const int p_len = static_cast<int>(pending.size());
        const int total = size_ + p_len;
        if (total < 2 || max_n < 1 || max_cand < 1) return {};
        auto get_at = [&](int i) -> int32_t {
            return (i < size_) ? at(i) : pending[static_cast<size_t>(i - size_)];
        };
        const int a = total - 1;
        const int32_t anchor = get_at(a);
        int best_n = 0;
        int best_e = -1;
        int seen = 0;
        for (int e = a - 1; e >= 0 && seen < max_cand; --e) {
            if (get_at(e) != anchor) continue;
            ++seen;
            int n = 1;
            while (n < max_n && e - n >= 0 && get_at(e - n) == get_at(a - n)) ++n;
            if (n > best_n) { best_n = n; best_e = e; }
        }
        return {best_n, best_e};
    }

    SuffixMatch match_latest(int max_n = kSuffixMaxN, int max_cand = kSuffixMaxCand) const {
        return match_latest_with_suffix({}, max_n, max_cand);
    }

    void collect_hints_with_suffix(std::span<const int32_t> pending, int K, int known_count, int max_hints,
                                   std::vector<int32_t>& hints_out, int& match_len_out,
                                   int min_match_len = 1) const {
        hints_out.clear();
        match_len_out = 0;
        if (K < known_count || max_hints <= 0) return;
        const SuffixMatch m = match_latest_with_suffix(pending);
        if (m.end_idx < 0 || m.match_len < std::max(1, min_match_len)) return;
        const int p_len = static_cast<int>(pending.size());
        const int a = size_ + p_len - 1;
        auto get_at = [&](int i) -> int32_t {
            return (i < size_) ? at(i) : pending[static_cast<size_t>(i - size_)];
        };
        match_len_out = m.match_len;
        const int limit = std::min(K, known_count + max_hints - 1);
        for (int j = known_count; j <= limit; ++j) {
            if (m.end_idx + j > a) break;
            hints_out.push_back(get_at(m.end_idx + j));
        }
    }

    void collect_hints(int K, int known_count, int max_hints, std::vector<int32_t>& hints_out,
                       int& match_len_out, int min_match_len = 1) const {
        collect_hints_with_suffix({}, K, known_count, max_hints, hints_out, match_len_out, min_match_len);
    }

private:
    static_assert((kSuffixCap & (kSuffixCap - 1)) == 0, "suffix ring capacity must be a power of 2");
    std::array<int32_t, kSuffixCap> ring_{};
    int head_ = 0;
    int size_ = 0;
};

// ---- memory budget (layout mirrors qdf2::Qwen4DFlash2 loader accounting) ----
enum class WeightMode { Q4, Q8, BF16 };

struct MemoryBudget {
    uint64_t vram_weights_per_rank = 0;    // trunk + AR32 hidden_proj (projections only)
    uint64_t vram_kv_rings_per_rank = 0;   // 5 layers x K,V fp16 rings
    uint64_t vram_tap_staging_per_rank = 0; // tap_rows x (FCAT + E + KVS) fp32
    uint64_t vram_total = 0;                // tp * (weights + rings + staging)
    uint64_t host_ar32_bf16 = 0;            // v_in + v_out + b_out + small f32 matrices
    uint64_t host_ar32_i8 = 0;              // v_in + packed i8 v_out + b_out + f32 + i8 core
};

inline uint64_t mat_bytes(uint32_t type, int64_t N, int64_t K) {
    if (N <= 0 || K <= 0) fail("invalid matrix extent");
    return static_cast<uint64_t>(N) * static_cast<uint64_t>(ggml_row_bytes(type, static_cast<uint64_t>(K)));
}

inline MemoryBudget memory_budget(const XeDraftConfig& cfg, WeightMode mode, int tp, int tap_rows,
                                  int kv_ring = kKvRing) {
    if (tp < 1) fail("tp must be >= 1");
    if (tap_rows < 0) fail("tap_rows must be >= 0");
    if (kv_ring < cfg.context_window + cfg.block_size || (kv_ring & (kv_ring - 1)) != 0)
        fail("kv ring must be a power of two >= context_window + block_size");
    const int64_t E = cfg.hidden, I = cfg.intermediate, L = cfg.n_layers;
    const int64_t QD = static_cast<int64_t>(cfg.n_heads) * cfg.head_dim;
    const int64_t KVD = static_cast<int64_t>(cfg.n_kv_heads) * cfg.head_dim;
    const int64_t n_taps = static_cast<int64_t>(cfg.target_layer_ids.size());
    const int64_t conv_n = 4 * (E / cfg.conv_group_size);
    const uint32_t qbig = (mode == WeightMode::Q4) ? GGML_Q4_0_P : (mode == WeightMode::Q8 ? GGML_Q8_0_P : GGML_BF16);
    const uint32_t qsmall = (mode == WeightMode::BF16) ? GGML_BF16 : GGML_Q8_0_P;
    auto q4_or = [&](int64_t N, int64_t K) -> uint64_t {
        return mat_bytes(qbig, N, K);
    };
    auto small = [&](int64_t N, int64_t K) -> uint64_t {
        return mat_bytes(qsmall, N, K);
    };
    uint64_t w = q4_or(E, n_taps * E); // fc.weight
    for (int64_t l = 0; l < L; ++l) {
        w += q4_or(QD, E);       // q_proj
        w += small(2 * KVD, E);  // fused [k | v] (q8 in the q4 path, like qdf2)
        w += q4_or(E, QD);       // o_proj
        w += q4_or(2 * I, E);    // fused [gate | up]
        w += q4_or(E, I);        // down_proj
        w += small(conv_n, E);   // attention_conv.kernel_projection
        w += small(conv_n, E);   // mlp_conv.kernel_projection
        // norms/base kernels/inj_gate are converted to F32 on upload (same as qdf2 upf()):
        w += static_cast<uint64_t>(2 * E + 2 * 128 + 2 * 2 * 2 * E + E) * 4u;
    }
    // hidden_norm/norm and AR32 hidden_proj [3*ar_dim, hidden]
    w += static_cast<uint64_t>(2 * E) * 4u;
    w += small(3 * static_cast<int64_t>(cfg.ar_dim), E);
    // slot embedding rows live on host; tiny GPU staging for mask rows (B*E bf16) + hint tables
    w += static_cast<uint64_t>(cfg.block_size * E + cfg.hint_max_len * E + 2 * E) * 2u;
    const uint64_t kv = static_cast<uint64_t>(L) * 2u * static_cast<uint64_t>(kv_ring) *
                        static_cast<uint64_t>(KVD) * 2u;
    const int64_t fcat = n_taps * E;
    const int64_t kvs = 2 * KVD;
    const uint64_t staging = static_cast<uint64_t>(tap_rows) * static_cast<uint64_t>(fcat + E + kvs) * 4u;

    MemoryBudget out;
    out.vram_weights_per_rank = w;
    out.vram_kv_rings_per_rank = kv;
    out.vram_tap_staging_per_rank = staging;
    out.vram_total = static_cast<uint64_t>(tp) * (w + kv + staging);

    const int64_t D = cfg.ar_dim, F = cfg.ar_ffn_dim, HA = cfg.ar_heads, C = cfg.ar_cal_hidden;
    const int64_t V = cfg.vocab, B = cfg.block_size;
    const uint64_t v_in = static_cast<uint64_t>(V * D) * 2u;
    const uint64_t v_out = static_cast<uint64_t>(V * D) * 2u;
    const uint64_t b_out = static_cast<uint64_t>(V) * 4u;
    uint64_t small_elems = 0;
    small_elems += D * 2 * D + D + (B - 1) * D + D;       // w_hist, rms_hist, e_depth, rms_in
    small_elems += (2 * D) * (2 * D) + 2 * D;              // w_rg, b_rg
    small_elems += D * 2 * D + D;                          // w_h, b_h
    small_elems += 4 * D * D;                              // w_q, w_k, w_v, w_o
    small_elems += 2 * (F * 2 * D) + D * F + D;            // w_gate, w_up, w_down, rms_out
    small_elems += D * D;                                  // w_sel
    small_elems += HA * D + HA;                            // w_gamma, b_gamma
    small_elems += C * (D + 5) + C + 4 * C + 4;            // cal1/cal2
    const uint64_t small_f32 = static_cast<uint64_t>(small_elems) * 4u;
    out.host_ar32_bf16 = v_in + v_out + b_out + small_f32;

    uint64_t i8_elems = 0;
    i8_elems += D * 2 * D + (2 * D) * (2 * D) + D * 2 * D; // hist, rg, h
    i8_elems += 3 * D * D + D * D;                         // qkv fused, o
    i8_elems += 2 * (F * 2 * D) + 2 * F * 2 * D + D * F;   // gate, up, fused gate_up, down
    i8_elems += D * D;                                     // sel
    const uint64_t i8_rows = D + 2 * D + D + D + D + D + 3 * D + D + F + F + 2 * F + D + D;
    const uint64_t i8_bytes = static_cast<uint64_t>(i8_elems) + i8_rows * 8u; // int8 + scale/rsum
    out.host_ar32_i8 = v_in + static_cast<uint64_t>(V * D) + static_cast<uint64_t>(V) * 4u + b_out +
                       small_f32 + i8_bytes;
    return out;
}

} // namespace b70::xedraft
