#pragma once
// Host-only reference for the dithered two-bit output-head sketch and the
// screened-row selector (issue #185). No SYCL/GPU dependencies; used by the
// CPU suite and as the layout/arithmetic spec for a future device probe.
//
// Sketch: values in blocks of 32 share a scale s >= max |w| with 8-bit float
// scale code above a 128-byte header base. With u_j a fixed dithered number in
// [0,1) per column, each value is coded as
//   c = floor(1.5 (w / s + 1) + u_j) clipped to 0..3
// and reconstructed as
//   w' = s ((c + 0.5 - u_j) / 1.5 - 1).
// The quantization error w - w' is uniform in [-s/3, s/3] over u_j, so the
// row dot error against x has variance sum_b s_b^2 |x_b|^2 / 27. The upper
// bound uses kDeviations = sqrt(100 ln 2), giving a per-row/input failure
// probability at most 2^-50, plus float rounding slack.
//
// Byte layout (2-bit sketch), matching the upstream 2-bit sketch format:
//   Header: uint32 base (float bits of scale code 0), 31 uint32 pad = 128 B
//   Dither: cols low bytes then cols high bytes (2^16 u_j)
//   Codes:  rows * cols/4 bytes (2 bits/value, 16 values per uint32 word)
//   Scales: rows * cols/32 bytes (one scale code per 32-value block)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace b70::lm_head_screen {

constexpr int kBlock = 32;
constexpr float kDeviations = 8.3256f;  // sqrt(100 ln 2)
constexpr float kRounding = 2e-3f;
constexpr float kSlack = kDeviations * 0.1924501f;  // 1/sqrt(27)
constexpr float kMargin = 2e-5f;
constexpr int kScaleShift = 18;
constexpr uint32_t kMaxTop = 64;
constexpr size_t kKeptStride = 2048;
constexpr uint32_t kNoRow = 0xFFFFFFFFu;

struct SketchHeader {
    uint32_t base;
    uint32_t pad[31];
};
static_assert(sizeof(SketchHeader) == 128);

inline size_t sketch_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || (cols % kBlock) != 0) return 0;
    return sizeof(SketchHeader) + static_cast<size_t>(2) * static_cast<size_t>(cols) +
           static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 4 +
                                        static_cast<size_t>(cols) / kBlock);
}

inline uint32_t dither_bits(int column) {
    uint32_t h = static_cast<uint32_t>(column + 1) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h >> 16;
}

inline float dither(int column) {
    return (static_cast<float>(dither_bits(column)) + 0.5f) * 0x1p-16f;
}

inline float scale_from_bits(uint32_t base, unsigned code) {
    const uint32_t bits = base + (code << kScaleShift);
    float s = 0.0f;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

inline float half_to_float(uint16_t h) {
    const _Float16 f = std::bit_cast<_Float16>(h);
    return static_cast<float>(f);
}

struct SketchRefusal {
    bool ok{false};
    const char* why{"unsupported"};
};

// Builds the sketch from Q8_0_P planar storage: [rows*cols] int8 codes
// followed by [rows*cols/32] FP16 scales. Returns false when the head has a
// non-finite value or scales outside the normal representable range.
inline bool build_q8p_sketch(const uint8_t* planar, int rows, int cols, std::vector<uint8_t>& out) {
    if (rows <= 0 || cols <= 0 || (cols % kBlock) != 0 || planar == nullptr) return false;
    const int blocks = cols / kBlock;
    const int8_t* qs = reinterpret_cast<const int8_t*>(planar);
    const uint8_t* sc_bytes = planar + static_cast<size_t>(rows) * static_cast<size_t>(cols);

    uint32_t peak = 0;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint16_t hb = 0;
            std::memcpy(&hb, sc_bytes + (static_cast<size_t>(r) * blocks + b) * 2, 2);
            const float s = half_to_float(hb);
            if (!std::isfinite(s)) return false;
            for (int j = 0; j < kBlock; ++j) {
                const float w = s * static_cast<float>(qs[static_cast<size_t>(r) * cols + b * kBlock + j]);
                uint32_t bits = 0;
                std::memcpy(&bits, &w, sizeof(bits));
                bits &= 0x7FFFFFFFu;
                if (bits >= 0x7F800000u) return false;
                peak = std::max(peak, bits);
            }
        }
    }
    constexpr uint32_t kStep = 1u << kScaleShift;
    constexpr uint32_t kSpan = 255u << kScaleShift;
    const uint32_t top = (peak + kStep - 1u) / kStep * kStep;
    if (top >= 0x7F800000u || top < 0x30000000u || top <= kSpan) return false;
    const uint32_t base = top - kSpan;

    out.assign(sketch_bytes(rows, cols), 0);
    SketchHeader hdr{};
    hdr.base = base;
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    uint8_t* dither_bytes = out.data() + sizeof(SketchHeader);
    for (int c = 0; c < cols; ++c) {
        const uint32_t u = dither_bits(c);
        dither_bytes[c] = static_cast<uint8_t>(u);
        dither_bytes[cols + c] = static_cast<uint8_t>(u >> 8);
    }
    uint32_t* code_words = reinterpret_cast<uint32_t*>(dither_bytes + 2 * cols);
    uint8_t* scales = reinterpret_cast<uint8_t*>(code_words) + static_cast<size_t>(rows) * (cols / 4);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint16_t hb = 0;
            std::memcpy(&hb, sc_bytes + (static_cast<size_t>(r) * blocks + b) * 2, 2);
            const float in_scale = half_to_float(hb);
            float w[kBlock];
            uint32_t top_bits = 0;
            for (int j = 0; j < kBlock; ++j) {
                w[j] = in_scale * static_cast<float>(qs[static_cast<size_t>(r) * cols + b * kBlock + j]);
                uint32_t bits = 0;
                std::memcpy(&bits, &w[j], sizeof(bits));
                top_bits = std::max(top_bits, bits & 0x7FFFFFFFu);
            }
            const uint32_t code = top_bits <= base ? 0u : (top_bits - base + kStep - 1u) >> kScaleShift;
            const float s = scale_from_bits(base, code);
            uint32_t words[2] = {0u, 0u};
            for (int j = 0; j < kBlock; ++j) {
                const float at = 1.5f * (w[j] / s + 1.0f) + dither(b * kBlock + j);
                const int c = std::min(std::max(static_cast<int>(std::floor(at)), 0), 3);
                words[j / 16] |= static_cast<uint32_t>(c) << (8 * (j % 4) + 2 * ((j % 16) / 4));
            }
            const size_t word_at = (static_cast<size_t>(r) * blocks + b) * 2;
            code_words[word_at] = words[0];
            code_words[word_at + 1] = words[1];
            scales[static_cast<size_t>(r) * blocks + b] = static_cast<uint8_t>(code);
        }
    }
    return true;
}

inline uint32_t code_at(const uint8_t* sketch, int rows, int cols, int row, int col) {
    (void)rows;
    const int blocks = cols / kBlock;
    const int b = col / kBlock;
    const int j = col % kBlock;
    const uint8_t* dither_bytes = sketch + sizeof(SketchHeader);
    const uint32_t* code_words = reinterpret_cast<const uint32_t*>(dither_bytes + 2 * cols);
    const size_t word_at = (static_cast<size_t>(row) * blocks + b) * 2 + (j / 16);
    const uint32_t word = code_words[word_at];
    const unsigned shift = static_cast<unsigned>(8 * (j % 4) + 2 * ((j % 16) / 4));
    return (word >> shift) & 3u;
}

inline float dequant_sketch(const uint8_t* sketch, int rows, int cols, int row, int col) {
    const int blocks = cols / kBlock;
    const uint32_t base = reinterpret_cast<const SketchHeader*>(sketch)->base;
    const uint8_t* dither_bytes = sketch + sizeof(SketchHeader);
    const uint8_t* scales =
        dither_bytes + 2 * cols + static_cast<size_t>(rows) * (cols / 4);
    const uint32_t code = scales[static_cast<size_t>(row) * blocks + col / kBlock];
    const float s = scale_from_bits(base, code);
    const uint32_t c = code_at(sketch, rows, cols, row, col);
    const float u = (static_cast<float>(dither_bits(col)) + 0.5f) * 0x1p-16f;
    return s * ((static_cast<float>(c) + 0.5f - u) / 1.5f - 1.0f);
}

// Computes the sketch dot and its upper bound for one row against x.
// Returns false if x contains a non-finite value (the caller must fall back).
inline bool sketch_bound(const uint8_t* sketch, int rows, int cols, int row, const float* x,
                         float& upper, float& value) {
    if (cols <= 0 || (cols % kBlock) != 0) return false;
    for (int j = 0; j < cols; ++j)
        if (!std::isfinite(x[j])) return false;
    const int blocks = cols / kBlock;
    const uint32_t base = reinterpret_cast<const SketchHeader*>(sketch)->base;
    const uint8_t* dither_bytes = sketch + sizeof(SketchHeader);
    const uint32_t* code_words = reinterpret_cast<const uint32_t*>(dither_bytes + 2 * cols);
    const uint8_t* scales =
        dither_bytes + 2 * cols + static_cast<size_t>(rows) * (cols / 4);
    double dot = 0.0;
    double var = 0.0;
    for (int b = 0; b < blocks; ++b) {
        const float s = scale_from_bits(base, scales[static_cast<size_t>(row) * blocks + b]);
        const uint32_t w0 = code_words[(static_cast<size_t>(row) * blocks + b) * 2];
        const uint32_t w1 = code_words[(static_cast<size_t>(row) * blocks + b) * 2 + 1];
        double norm = 0.0;
        for (int j = 0; j < kBlock; ++j) {
            const uint32_t word = j < 16 ? w0 : w1;
            const int jj = j % 16;
            const unsigned shift = static_cast<unsigned>(8 * (jj % 4) + 2 * (jj / 4));
            const uint32_t c = (word >> shift) & 3u;
            const int col = b * kBlock + j;
            const float u = (static_cast<float>(dither_bits(col)) + 0.5f) * 0x1p-16f;
            const double wp = static_cast<double>(s) *
                              ((static_cast<double>(c) + 0.5 - static_cast<double>(u)) / 1.5 - 1.0);
            const double xj = static_cast<double>(x[col]);
            dot += wp * xj;
            norm += xj * xj;
        }
        var += static_cast<double>(s) * static_cast<double>(s) * norm;
    }
    value = static_cast<float>(dot);
    const float slack = static_cast<float>(static_cast<double>(kSlack) * std::sqrt(var));
    const float rounded = value + slack + kMargin * (std::fabs(value) + slack);
    upper = rounded;
    return true;
}

inline bool bit_test(const std::vector<uint64_t>& words, uint32_t row) {
    if (words.empty()) return true;
    const size_t w = row / 64;
    return w < words.size() && ((words[w] >> (row % 64)) & 1u) != 0;
}

struct RowPlan {
    uint32_t top{1};
    float span{std::numeric_limits<float>::infinity()};
    std::vector<uint64_t> allowed;  // empty = every row allowed
    std::vector<uint64_t> quiet;    // rows whose logit may be penalized
    float penalty{0.0f};
};

struct KeptEntry {
    uint32_t row{0};
    float value{0.0f};
};

struct ScreenResult {
    bool supported{false};
    float threshold{-std::numeric_limits<float>::infinity()};
    bool complete{false};
    std::vector<KeptEntry> entries;  // sorted value desc, row asc
};

// Screen one input x over `rows` rows. `exact_dot(row)` returns the full-head
// float logit of a row. `shards` is the number of nomination shards; the
// device uses min(256, row_blocks), and smaller tests match that effective
// set (unused shards contribute -inf).
inline ScreenResult screen_rows(const uint8_t* sketch, int rows, int cols, const float* x,
                                const RowPlan& plan,
                                const std::function<float(int)>& exact_dot) {
    ScreenResult result;
    if (rows <= 0 || cols <= 0 || (cols % kBlock) != 0 || sketch == nullptr) return result;
    const int block_rows = (rows + 31) / 32;
    const int shards = std::min(256, block_rows);

    std::vector<float> upper(static_cast<size_t>(rows));
    std::vector<float> values(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        if (!sketch_bound(sketch, rows, cols, r, x, upper[r], values[r])) return result;
    }
    result.supported = true;

    auto order_float = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
    };
    auto nomination = [&](float v, uint32_t row) -> uint64_t {
        return (static_cast<uint64_t>(order_float(v)) << 32) |
               (0xFFFFFFFFu - row);
    };
    auto nominated_row = [](uint64_t key) -> uint32_t {
        return 0xFFFFFFFFu - static_cast<uint32_t>(key);
    };

    std::vector<uint64_t> best(static_cast<size_t>(shards), 0);
    for (int r = 0; r < rows; ++r) {
        if (!bit_test(plan.allowed, static_cast<uint32_t>(r))) continue;
        float v = values[r];
        if (std::isnan(v)) continue;
        if (bit_test(plan.quiet, static_cast<uint32_t>(r))) v -= plan.penalty;
        const uint64_t key = nomination(v, static_cast<uint32_t>(r));
        uint64_t& slot = best[static_cast<size_t>((r / 32) % shards)];
        slot = std::max(slot, key);
    }
    std::vector<float> nominee(static_cast<size_t>(shards),
                               -std::numeric_limits<float>::infinity());
    for (int s = 0; s < shards; ++s) {
        if (best[static_cast<size_t>(s)] == 0) continue;
        const uint32_t row = nominated_row(best[static_cast<size_t>(s)]);
        float v = exact_dot(static_cast<int>(row));
        if (!std::isfinite(v)) {
            nominee[static_cast<size_t>(s)] = -std::numeric_limits<float>::infinity();
        } else {
            if (bit_test(plan.quiet, row)) v -= plan.penalty;
            nominee[static_cast<size_t>(s)] = v;
        }
    }
    const uint32_t top = std::clamp(plan.top, 1u, kMaxTop);
    std::vector<float> sorted_nominee = nominee;
    std::sort(sorted_nominee.begin(), sorted_nominee.end(), std::greater<float>());
    const float rank_value =
        top <= sorted_nominee.size()
            ? sorted_nominee[top - 1]
            : -std::numeric_limits<float>::infinity();
    const float best_nominee = sorted_nominee.empty() ? -std::numeric_limits<float>::infinity()
                                                      : sorted_nominee.front();
    float threshold = -std::numeric_limits<float>::infinity();
    if (std::isfinite(best_nominee)) {
        const float span_cut = std::isfinite(plan.span) ? best_nominee - plan.span
                                                        : -std::numeric_limits<float>::infinity();
        threshold = std::max(rank_value, span_cut);
    }
    result.threshold = threshold;

    const size_t max_kept = kKeptStride - 1;  // slot 0 is the threshold header
    bool overflow = false;
    std::vector<KeptEntry> kept;
    for (int r = 0; r < rows; ++r) {
        if (!bit_test(plan.allowed, static_cast<uint32_t>(r))) continue;
        const bool candidate = !(upper[r] < threshold);  // NaN bound is a candidate
        if (!candidate) continue;
        const float v = exact_dot(r);
        if (!std::isfinite(v) || !(v >= threshold)) continue;
        if (kept.size() >= max_kept) {
            overflow = true;
            break;
        }
        kept.push_back({static_cast<uint32_t>(r), v});
    }
    std::sort(kept.begin(), kept.end(), [](const KeptEntry& a, const KeptEntry& b) {
        return a.value > b.value || (a.value == b.value && a.row < b.row);
    });
    result.entries = std::move(kept);
    result.complete = !overflow && result.entries.size() < max_kept;
    return result;
}

// Penalty model for the host selector: frequency/presence penalties only
// (repetition penalty >= 1 is also monotone but its bound needs the row max,
// so plans with it fall back to the full row, as the probe specifies).
struct PenaltyModel {
    float frequency{0.0f};
    float presence{0.0f};
    float repetition{1.0f};
    std::vector<std::pair<uint32_t, uint32_t>> history;  // token -> occurrence count
    bool enabled() const { return frequency != 0.0f || presence != 0.0f || repetition != 1.0f; }
};

inline float penalty_upper_bound(const PenaltyModel& p, const std::vector<uint32_t>& quiet_tokens) {
    (void)quiet_tokens;
    if (p.repetition != 1.0f) return std::numeric_limits<float>::infinity();
    uint32_t max_count = 0;
    for (const auto& [tok, count] : p.history) {
        (void)tok;
        max_count = std::max(max_count, count);
    }
    const float most = p.frequency * static_cast<float>(max_count) + p.presence;
    return most * 1.001f + 1e-3f;
}

inline float apply_penalty(float v, const PenaltyModel& p, uint32_t token) {
    if (!std::isfinite(v)) return v;
    uint32_t count = 0;
    for (const auto& [tok, c] : p.history)
        if (tok == token) count = c;
    if (p.repetition != 1.0f) {
        if (v > 0.0f) v /= p.repetition;
        else if (v < 0.0f) v *= p.repetition;
    }
    if (p.frequency != 0.0f) v -= p.frequency * static_cast<float>(count);
    if (count != 0) v -= p.presence;
    return v;
}

struct Selection {
    bool ok{false};
    bool from_screen{false};
    std::vector<uint32_t> tokens;
    std::vector<float> penalized_logits;
    std::vector<float> raw_logits;
};

struct Constraint {
    std::vector<uint64_t> allowed;  // local-row bitset; empty = unrestricted
};

inline Selection full_select(int rows, const std::vector<float>& logits, const RowPlan& plan,
                             const Constraint& constraint, const PenaltyModel& penalty,
                             uint32_t k, uint32_t id_base) {
    (void)plan;
    Selection out;
    std::vector<KeptEntry> cand;
    cand.reserve(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        if (!constraint.allowed.empty() && !bit_test(constraint.allowed, static_cast<uint32_t>(r))) continue;
        const uint32_t token = id_base + static_cast<uint32_t>(r);
        const float v = logits[static_cast<size_t>(r)];
        if (!std::isfinite(v)) continue;
        const float pv = apply_penalty(v, penalty, token);
        if (!std::isfinite(pv)) continue;
        cand.push_back({token, pv});
    }
    if (cand.empty()) return out;
    std::sort(cand.begin(), cand.end(), [](const KeptEntry& a, const KeptEntry& b) {
        return a.value > b.value || (a.value == b.value && a.row < b.row);
    });
    const size_t take = (k == 0 || k > cand.size()) ? cand.size() : k;
    out.ok = true;
    out.from_screen = false;
    for (size_t i = 0; i < take; ++i) {
        out.tokens.push_back(cand[i].row);
        out.penalized_logits.push_back(cand[i].value);
        out.raw_logits.push_back(logits[cand[i].row - id_base]);
    }
    return out;
}

// Select greedy (k=1) or top-k (k>1) from a screened row. Returns ok=false
// when the screened row cannot prove the exact result; the caller then reads
// the full row. This is the host analogue of the fail-closed contract.
inline Selection screened_select(int rows, const ScreenResult& screened, const RowPlan& plan,
                                 const Constraint& constraint, const PenaltyModel& penalty,
                                 uint32_t k, uint32_t id_base) {
    (void)rows;
    Selection out;
    if (!screened.complete || screened.entries.empty()) return out;
    if (!constraint.allowed.empty() && plan.allowed != constraint.allowed) return out;
    std::vector<KeptEntry> scored;
    scored.reserve(screened.entries.size());
    for (const auto& e : screened.entries) {
        if (!constraint.allowed.empty() && !bit_test(constraint.allowed, e.row)) continue;
        if (!std::isfinite(e.value)) continue;
        const uint32_t token = id_base + e.row;
        if (bit_test(plan.quiet, e.row) && penalty.enabled()) {
            const float pv = apply_penalty(e.value, penalty, token);
            if (!std::isfinite(pv)) continue;
            scored.push_back({e.row, pv});
        } else {
            scored.push_back(e);
        }
    }
    if (scored.empty()) return out;
    std::sort(scored.begin(), scored.end(), [](const KeptEntry& a, const KeptEntry& b) {
        return a.value > b.value || (a.value == b.value && a.row < b.row);
    });
    const bool all_kept = screened.threshold == -std::numeric_limits<float>::infinity();
    if (k == 1) {
        if (!all_kept && !(scored.front().value >= screened.threshold)) return out;
        out.ok = true;
        out.from_screen = true;
        out.tokens.push_back(id_base + scored.front().row);
        out.penalized_logits.push_back(scored.front().value);
        float raw = 0.0f;
        for (const auto& e : screened.entries)
            if (e.row == scored.front().row) {
                raw = e.value;
                break;
            }
        out.raw_logits.push_back(raw);
        return out;
    }
    if (!all_kept) {
        size_t above = 0;
        for (const auto& e : scored)
            if (e.value >= screened.threshold) ++above;
        if (above < k) return out;
    }
    const size_t take = std::min(static_cast<size_t>(k), scored.size());
    out.ok = true;
    out.from_screen = true;
    for (size_t i = 0; i < take; ++i) {
        out.tokens.push_back(id_base + scored[i].row);
        out.penalized_logits.push_back(scored[i].value);
        float raw = 0.0f;
        for (const auto& e : screened.entries)
            if (e.row == scored[i].row) {
                raw = e.value;
                break;
            }
        out.raw_logits.push_back(raw);
    }
    return out;
}

}  // namespace b70::lm_head_screen
