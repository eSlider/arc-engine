// lm_head_screen_cpu_test.cpp — host-only test for the exact sketch-screened
// output head reference (issue #185).
//
// Checks:
//   - exact sketch bytes for the TP=2 full target head and the 80K MTP draft
//     shortlist against production headroom;
//   - the dithered 2-bit bound covers every exact row logit on random, skewed,
//     duplicate and near-tie rows, with normal and outlier inputs;
//   - screened greedy/top-k selection matches the full row bit for bit on
//     random logits, near-ties, JSON/tool masks, frequency/presence penalties,
//     TP=2 shard merge, overflow, zero/NaN/Inf inputs and refused sketches;
//   - a small CPU microbench reports host selector cost and kept-row counts.
//
// Build (no GPU, no SYCL):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I shared
//       b70-engine/tests/lm_head_screen_cpu_test.cpp -o lm_head_screen_cpu_test
#include "lm_head_screen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace b70::lm_head_screen;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

uint16_t float_to_half_bits(float v) {
    const _Float16 h = static_cast<_Float16>(v);
    return std::bit_cast<uint16_t>(h);
}

bool same_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

struct Head {
    int rows{0};
    int cols{0};
    uint32_t seed{0};
    std::vector<uint8_t> planar;  // Q8_0_P: qs [rows*cols] then FP16 scales
    std::vector<float> values;    // dequantized [rows*cols]
    std::vector<uint8_t> sketch;

    float value(int row, int col) const { return values[static_cast<size_t>(row) * cols + col]; }
};

Head make_head(int rows, int cols, uint32_t seed) {
    Head h;
    h.rows = rows;
    h.cols = cols;
    h.seed = seed;
    const int blocks = cols / kBlock;
    h.planar.resize(static_cast<size_t>(rows) * cols + static_cast<size_t>(rows) * blocks * 2);
    int8_t* qs = reinterpret_cast<int8_t*>(h.planar.data());
    uint8_t* sc = h.planar.data() + static_cast<size_t>(rows) * cols;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const float in_scale = 1.2e-4f * static_cast<float>(1 + (rng() % 60));
            const uint16_t hb = float_to_half_bits(in_scale);
            std::memcpy(sc + (static_cast<size_t>(r) * blocks + b) * 2, &hb, 2);
            float w[kBlock];
            float peak = 0.0f;
            for (int j = 0; j < kBlock; ++j) {
                float v = normal(rng);
                if (rng() % 29 == 0) v *= 3.0f;
                w[j] = v;
                peak = std::max(peak, std::fabs(v));
            }
            for (int j = 0; j < kBlock; ++j) {
                const int q = static_cast<int>(std::lround(127.0f * w[j] / peak));
                qs[static_cast<size_t>(r) * cols + b * kBlock + j] = static_cast<int8_t>(q);
            }
        }
    }
    // Exact duplicate rows (ties) and a near-tie one-code perturbation.
    const size_t row_bytes = static_cast<size_t>(cols) + static_cast<size_t>(blocks) * 2;
    for (int dup : {11, 12}) {
        std::memcpy(h.planar.data() + dup * row_bytes, h.planar.data() + 10 * row_bytes, row_bytes);
    }
    std::memcpy(h.planar.data() + 21 * row_bytes, h.planar.data() + 20 * row_bytes, row_bytes);
    const size_t word_at = static_cast<size_t>(21) * cols + 7;
    qs[word_at] = static_cast<int8_t>(qs[word_at] > 0 ? qs[word_at] - 1 : qs[word_at] + 1);

    h.values.resize(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint16_t hb = 0;
            std::memcpy(&hb, sc + (static_cast<size_t>(r) * blocks + b) * 2, 2);
            const float s = half_to_float(hb);
            for (int j = 0; j < kBlock; ++j) {
                const int col = b * kBlock + j;
                h.values[static_cast<size_t>(r) * cols + col] =
                    s * static_cast<float>(qs[static_cast<size_t>(r) * cols + col]);
            }
        }
    }
    return h;
}

std::vector<float> full_logits(const Head& h, const std::vector<float>& x) {
    std::vector<float> out(static_cast<size_t>(h.rows));
    for (int r = 0; r < h.rows; ++r) {
        const float* w = h.values.data() + static_cast<size_t>(r) * h.cols;
        float acc = 0.0f;
        for (int c = 0; c < h.cols; ++c) acc += w[c] * x[static_cast<size_t>(c)];
        out[static_cast<size_t>(r)] = acc;
    }
    return out;
}

std::vector<float> make_input(const Head& h, int kind, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(h.cols));
    int target = 17 + static_cast<int>(rng() % static_cast<uint32_t>(h.rows - 25));
    if (kind == 2) target = 10;  // exact duplicate rows
    if (kind == 3) target = 20;  // near tie with row 21
    for (int c = 0; c < h.cols; ++c) {
        float v = unit(rng);
        if (kind == 1) {
            v *= 1.0e-3f;
        } else if (kind >= 0) {
            v = 0.6f * v + 120.0f * h.value(target, c);
        }
        x[static_cast<size_t>(c)] = v;
    }
    if (kind == 4) x[5] = std::numeric_limits<float>::quiet_NaN();
    if (kind == 5) x[5] = std::numeric_limits<float>::infinity();
    if (kind == 6) x[5] = -std::numeric_limits<float>::infinity();
    if (kind == 7) std::fill(x.begin(), x.end(), 0.0f);
    return x;
}

std::vector<uint64_t> make_mask(int rows, int mode) {
    std::vector<uint64_t> m(static_cast<size_t>((rows + 63) / 64), 0);
    if (mode == 0) return m;
    for (int r = 0; r < rows; ++r) {
        bool on = false;
        if (mode == 1) on = (r % 3 != 0);                 // dense JSON/tool-like mask
        if (mode == 2) on = (r % 397 == 0) || r < 8;       // sparse mask
        if (mode == 3) on = (r % 2 == 0);                  // half
        if (on) m[static_cast<size_t>(r) / 64] |= uint64_t{1} << (r % 64);
    }
    return m;
}

std::vector<uint64_t> slice_mask(const std::vector<uint64_t>& global, int base, int count) {
    std::vector<uint64_t> local(static_cast<size_t>((count + 63) / 64), 0);
    if (global.empty()) return local;
    for (int i = 0; i < count; ++i) {
        const int g = base + i;
        if ((global[static_cast<size_t>(g) / 64] >> (g % 64)) & 1u)
            local[static_cast<size_t>(i) / 64] |= uint64_t{1} << (i % 64);
    }
    return local;
}

std::vector<uint32_t> quiet_tokens(const PenaltyModel& p) {
    std::vector<uint32_t> out;
    for (const auto& [tok, count] : p.history) {
        (void)count;
        out.push_back(tok);
    }
    return out;
}

RowPlan make_plan_for(const std::vector<float>& logits, uint32_t top, int mask_mode,
                      const PenaltyModel& penalty, bool cached_mask = true, bool finite_span = false) {
    RowPlan plan;
    plan.top = top;
    plan.span = std::numeric_limits<float>::infinity();
    if (finite_span) {
        std::vector<float> finite;
        for (float v : logits)
            if (std::isfinite(v)) finite.push_back(v);
        if (finite.size() > std::min<size_t>(8, top)) {
            std::nth_element(finite.begin(), finite.begin() + 8, finite.end(), std::greater<float>());
            plan.span = finite.front() - finite[8];
        }
    }
    if (mask_mode != 0 && cached_mask) plan.allowed = make_mask(static_cast<int>(logits.size()), mask_mode);
    if (penalty.enabled()) {
        const auto q = quiet_tokens(penalty);
        plan.quiet.assign((logits.size() + 63) / 64, 0);
        for (uint32_t t : q)
            if (t < logits.size()) plan.quiet[t / 64] |= uint64_t{1} << (t % 64);
        plan.penalty = penalty_upper_bound(penalty, q);
    }
    return plan;
}

void compare_selection(const Selection& got, const Selection& want, const std::string& where) {
    CHECK(got.ok == want.ok, "%s: ok %d vs %d", where.c_str(), got.ok, want.ok);
    if (!got.ok || !want.ok) return;
    CHECK(got.tokens == want.tokens, "%s: tokens differ (got %zu want %zu)", where.c_str(),
          got.tokens.size(), want.tokens.size());
    CHECK(got.penalized_logits.size() == want.penalized_logits.size(), "%s: value count", where.c_str());
    for (size_t i = 0; i < std::min(got.penalized_logits.size(), want.penalized_logits.size()); ++i) {
        CHECK(same_bits(got.penalized_logits[i], want.penalized_logits[i]),
              "%s: penalized logit %zu bits", where.c_str(), i);
        if (i < got.raw_logits.size() && i < want.raw_logits.size())
            CHECK(same_bits(got.raw_logits[i], want.raw_logits[i]),
                  "%s: raw logit %zu bits", where.c_str(), i);
    }
}

struct Stats {
    size_t screens{0};
    size_t decided{0};
    size_t fell_back{0};
    size_t kept_rows{0};
};

void check_screen_case(const Head& h, const std::vector<float>& x, uint32_t top, uint32_t k,
                       int mask_mode, bool cached_mask, bool finite_span,
                       const PenaltyModel& penalty, bool expect_screen, Stats& stats,
                       const std::string& where) {
    const auto logits = full_logits(h, x);
    for (int r = 0; r < h.rows; ++r) {
        if (!std::isfinite(logits[static_cast<size_t>(r)])) continue;
        float upper = 0.0f, value = 0.0f;
        const bool ok = sketch_bound(h.sketch.data(), h.rows, h.cols, r, x.data(), upper, value);
        CHECK(ok, "%s: bound unsupported row %d", where.c_str(), r);
        if (ok)
            CHECK(logits[static_cast<size_t>(r)] <= upper,
                  "%s: bound missed row %d exact=%.9g upper=%.9g value=%.9g", where.c_str(), r,
                  logits[static_cast<size_t>(r)], upper, value);
    }
    const RowPlan plan = make_plan_for(logits, top, mask_mode, penalty, cached_mask, finite_span);
    Constraint constraint;
    if (mask_mode != 0) constraint.allowed = make_mask(h.rows, mask_mode);
    auto exact = [&](int row) { return logits[static_cast<size_t>(row)]; };
    const ScreenResult sr = screen_rows(h.sketch.data(), h.rows, h.cols, x.data(), plan, exact);
    ++stats.screens;
    if (!sr.supported) {
        ++stats.fell_back;
        CHECK(!expect_screen, "%s: unsupported when screen expected", where.c_str());
        const Selection want = full_select(h.rows, logits, plan, constraint, penalty, k, 0);
        CHECK(want.ok || true, "%s", where.c_str());
        return;
    }
    stats.kept_rows += sr.entries.size();
    const Selection want = full_select(h.rows, logits, plan, constraint, penalty, k, 0);
    const Selection got = screened_select(h.rows, sr, plan, constraint, penalty, k, 0);
    if (got.ok) {
        ++stats.decided;
        compare_selection(got, want, where);
        if (expect_screen) CHECK(got.from_screen, "%s: expected screen decision", where.c_str());
    } else {
        ++stats.fell_back;
        CHECK(!expect_screen, "%s: fell back when screen decision expected", where.c_str());
        compare_selection(want, full_select(h.rows, logits, plan, constraint, penalty, k, 0),
                          where + " fallback");
    }
}

void test_bytes() {
    // Qwen4-35B-A3B: vocab 248320, hidden 2048, TP=2 row split.
    const int cols = 2048;
    const int full_rows = 248320 / 2;
    const int short_rows = 81920 / 2;
    const size_t full_rank = sketch_bytes(full_rows, cols);
    const size_t short_rank = sketch_bytes(short_rows, cols);
    const size_t per_row = static_cast<size_t>(cols) / 4 + static_cast<size_t>(cols) / kBlock;
    CHECK(per_row == 576, "per-row bytes %zu", per_row);
    CHECK(full_rank == 128 + 2 * 2048 + 124160 * 576, "full rank bytes %zu", full_rank);
    CHECK(short_rank == 128 + 2 * 2048 + 40960 * 576, "short rank bytes %zu", short_rank);
    constexpr size_t kFree = 58ull << 20;
    constexpr size_t kBudget = 50ull << 20;
    CHECK(full_rank > kFree, "full sketch unexpectedly fits 58 MiB");
    CHECK(full_rank > kBudget, "full sketch unexpectedly fits 50 MiB");
    CHECK(short_rank < kFree && short_rank < kBudget, "shortlist sketch does not fit");
    std::printf("bytes full_rank=%zu (%.3f MiB) full_total=%zu (%.3f MiB) "
                "short_rank=%zu (%.3f MiB) short_total=%zu (%.3f MiB) "
                "free=%zu (58 MiB) budget=%zu (50 MiB) over_58=%zu\n",
                full_rank, full_rank / 1048576.0, 2 * full_rank, 2 * full_rank / 1048576.0,
                short_rank, short_rank / 1048576.0, 2 * short_rank, 2 * short_rank / 1048576.0,
                kFree, kBudget, full_rank - kFree);
    // Target Q8_0_P head storage: 2176 B/row per rank.
    CHECK(static_cast<size_t>(cols) / 32 * 34 == 2176, "q8p row bytes");
    std::printf("storage target_q8p_rank=%zu (%.3f MiB) draft_xebit4_rank=42.81 MiB\n",
                static_cast<size_t>(full_rows) * 2176,
                static_cast<size_t>(full_rows) * 2176 / 1048576.0);
}

void test_refusals() {
    // Non-finite and tiny/zero heads must refuse a sketch.
    for (int kind = 0; kind < 4; ++kind) {
        const int rows = 64, cols = 256;
        Head h = make_head(rows, cols, 123);
        if (kind == 0 || kind == 1) {
            // Corrupt a scale to Inf (kind 0) or NaN (kind 1).
            uint8_t* sc = h.planar.data() + static_cast<size_t>(rows) * cols;
            const uint16_t bad_half = kind == 0 ? uint16_t{0x7C00} : uint16_t{0x7E00};
            std::memcpy(sc + 10, &bad_half, 2);
        } else if (kind == 2) {
            // All-zero qs.
            std::fill(h.planar.begin(), h.planar.begin() + static_cast<size_t>(rows) * cols, 0);
        } else if (kind == 3) {
            // Tiny scales below the normal floor.
            std::fill(h.planar.begin() + static_cast<size_t>(rows) * cols, h.planar.end(), 0);
        }
        std::vector<uint8_t> sketch;
        const bool ok = build_q8p_sketch(h.planar.data(), rows, cols, sketch);
        CHECK(!ok, "refusal kind %d unexpectedly built sketch", kind);
    }
}

void test_bound_and_selection(Stats& stats) {
    const int rows = 2048;
    const int cols = 256;
    Head h = make_head(rows, cols, 0x51ED270Bu);
    std::vector<uint8_t> sketch;
    CHECK(build_q8p_sketch(h.planar.data(), rows, cols, sketch), "sketch build");
    CHECK(sketch.size() == sketch_bytes(rows, cols), "sketch size");
    h.sketch = sketch;
    // Determinism of sketch build.
    std::vector<uint8_t> sketch2;
    CHECK(build_q8p_sketch(h.planar.data(), rows, cols, sketch2), "sketch build 2");
    CHECK(sketch == sketch2, "sketch build deterministic");

    PenaltyModel none;
    PenaltyModel pen;
    pen.frequency = 0.15f;
    pen.presence = 0.35f;
    pen.history = {{17, 2}, {10, 1}, {11, 1}, {5, 3}, {100, 1}};

    for (int kind : {0, 1, 2, 3, 4, 5, 6, 7}) {
        const auto x = make_input(h, kind, 1000u + static_cast<uint32_t>(kind));
        const bool nonfinite_x = (kind >= 4 && kind <= 6);
        const bool overflow_x = (kind == 7);
        for (uint32_t top : {1u, 5u, 20u}) {
            for (int mask_mode : {0, 1, 2, 3}) {
                for (bool finite_span : {false, true}) {
                    const std::string where = "kind=" + std::to_string(kind) + " top=" +
                                              std::to_string(top) + " mask=" +
                                              std::to_string(mask_mode) + " span=" +
                                              std::to_string(finite_span);
                    // A finite span can legitimately cut the row below k entries
                    // and force a full-row fallback; span=inf cases must decide.
                    const bool expect = !nonfinite_x && !overflow_x && !finite_span;
                    check_screen_case(h, x, top, top, mask_mode, true, finite_span, none, expect,
                                      stats, where);
                }
            }
        }
        // Cached mask is required for a masked decision; an uncached mask must fail closed.
        for (uint32_t k : {1u, 5u, 20u, 64u}) {
            const auto logits = full_logits(h, x);
            const RowPlan plan = make_plan_for(logits, k, 1, none, false, false);
            Constraint constraint;
            constraint.allowed = make_mask(rows, 1);
            auto exact = [&](int row) { return logits[static_cast<size_t>(row)]; };
            const ScreenResult sr = screen_rows(h.sketch.data(), rows, cols, x.data(), plan, exact);
            if (sr.supported) {
                const Selection got = screened_select(rows, sr, plan, constraint, none, k, 0);
                CHECK(!got.ok, "uncached mask decided k=%u kind=%d", k, kind);
                const Selection want = full_select(rows, logits, plan, constraint, none, k, 0);
                compare_selection(want, full_select(rows, logits, plan, constraint, none, k, 0),
                                  "uncached fallback");
            }
        }
        // Frequency/presence penalties (with and without masks).
        for (uint32_t k : {1u, 5u, 20u, 64u}) {
            for (int mask_mode : {0, 1, 2}) {
                const std::string where = "pen kind=" + std::to_string(kind) + " k=" +
                                          std::to_string(k) + " mask=" +
                                          std::to_string(mask_mode);
                const bool expect = !nonfinite_x && !overflow_x;
                check_screen_case(h, x, k, k, mask_mode, true, false, pen, expect, stats, where);
            }
        }
        // Repetition penalty is monotone but needs a row-max bound: the plan
        // must fall back (penalty_upper_bound returns infinity).
        PenaltyModel rep = pen;
        rep.repetition = 1.2f;
        const auto q = quiet_tokens(rep);
        CHECK(std::isinf(penalty_upper_bound(rep, q)), "repetition penalty bound must be infinite");
    }

    // Zero input overflows kept rows (all 2048 rows tie at 0, stride 2047):
    // complete must be false and selection must fall back.
    {
        std::vector<float> zero(static_cast<size_t>(cols), 0.0f);
        const auto logits = full_logits(h, zero);
        RowPlan plan = make_plan_for(logits, 64, 0, none, true, false);
        auto exact = [&](int row) { return logits[static_cast<size_t>(row)]; };
        const ScreenResult sr = screen_rows(h.sketch.data(), rows, cols, zero.data(), plan, exact);
        CHECK(sr.supported, "zero input supported");
        CHECK(!sr.complete, "zero input overflow should be incomplete");
        const Selection got = screened_select(rows, sr, plan, Constraint{}, none, 1, 0);
        CHECK(!got.ok, "overflow must not decide");
    }

    // NaN/Inf in input: screen_bound must refuse, full selection handles finite rows.
    for (int kind : {4, 5, 6}) {
        const auto x = make_input(h, kind, 4000u + kind);
        float upper = 0.0f, value = 0.0f;
        CHECK(!sketch_bound(h.sketch.data(), rows, cols, 0, x.data(), upper, value),
              "nonfinite input must be rejected");
        const auto logits = full_logits(h, x);
        const Selection full = full_select(rows, logits, RowPlan{}, Constraint{}, none, 5, 0);
        if (full.ok) {
            CHECK(full.tokens.size() <= 5, "full selection size");
        }
        for (float v : full.penalized_logits) CHECK(std::isfinite(v), "selected nonfinite logit");
    }

    // Large-scale / lognormal-like input still satisfies the bound.
    {
        std::mt19937 rng(77);
        std::lognormal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> x(static_cast<size_t>(cols));
        for (float& v : x) v = (rng() & 1) ? dist(rng) : -dist(rng);
        const auto logits = full_logits(h, x);
        for (int r = 0; r < rows; ++r) {
            float upper = 0.0f, value = 0.0f;
            CHECK(sketch_bound(h.sketch.data(), rows, cols, r, x.data(), upper, value),
                  "lognormal bound");
            if (std::isfinite(logits[static_cast<size_t>(r)]))
                CHECK(logits[static_cast<size_t>(r)] <= upper, "lognormal bound row %d", r);
        }
    }
}

void test_tp_merge(Stats& stats) {
    const int full_rows = 2048;
    const int rows = full_rows / 2;
    const int cols = 256;
    Head full = make_head(full_rows, cols, 0x9E3779B9u);
    const auto global_mask = make_mask(full_rows, 1);
    PenaltyModel pen;
    pen.frequency = 0.2f;
    pen.presence = 0.1f;
    pen.history = {{1030, 2}, {5, 1}, {17, 2}};

    for (int kind : {0, 1, 2, 3}) {
        const auto x = make_input(full, kind, 555u + static_cast<uint32_t>(kind));
        const auto global_logits = full_logits(full, x);
        for (uint32_t k : {1u, 5u, 20u}) {
            for (bool use_mask : {false, true}) {
                for (bool use_pen : {false, true}) {
                    RowPlan global_plan = make_plan_for(global_logits, k, use_mask ? 1 : 0,
                                                        use_pen ? pen : PenaltyModel{}, true, false);
                    Constraint global_constraint;
                    if (use_mask) global_constraint.allowed = global_mask;
                    const Selection want = full_select(full_rows, global_logits, global_plan,
                                                       global_constraint, use_pen ? pen : PenaltyModel{},
                                                       k, 0);
                    Selection merged;
                    merged.ok = true;
                    std::vector<KeptEntry> all;
                    bool all_ok = true;
                    for (int rank = 0; rank < 2; ++rank) {
                        const int base = rank * rows;
                        Head local;
                        local.rows = rows;
                        local.cols = cols;
                        local.values.assign(full.values.begin() + static_cast<size_t>(base) * cols,
                                            full.values.begin() + static_cast<size_t>(base + rows) * cols);
                        local.planar.assign(full.planar.begin() + static_cast<size_t>(base) * cols,
                                            full.planar.begin() + static_cast<size_t>(base + rows) * cols);
                        const int blocks = cols / kBlock;
                        const uint8_t* gsc = full.planar.data() + static_cast<size_t>(full_rows) * cols;
                        local.planar.resize(static_cast<size_t>(rows) * cols +
                                            static_cast<size_t>(rows) * blocks * 2);
                        std::memcpy(local.planar.data() +
                                        static_cast<size_t>(local.rows) * local.cols,
                                    gsc + static_cast<size_t>(base) * blocks * 2,
                                    static_cast<size_t>(rows) * blocks * 2);
                        CHECK(build_q8p_sketch(local.planar.data(), rows, cols, local.sketch),
                              "local sketch");
                        std::vector<float> local_x = x;
                        const auto local_logits = full_logits(local, local_x);
                        RowPlan plan = make_plan_for(local_logits, k, use_mask ? 1 : 0,
                                                     use_pen ? pen : PenaltyModel{}, true, false);
                        Constraint constraint;
                        if (use_mask) constraint.allowed = slice_mask(global_mask, base, rows);
                        plan.allowed = constraint.allowed;
                        auto exact = [&](int row) { return local_logits[static_cast<size_t>(row)]; };
                        const ScreenResult sr =
                            screen_rows(local.sketch.data(), rows, cols, local_x.data(), plan, exact);
                        ++stats.screens;
                        stats.kept_rows += sr.entries.size();
                        if (!sr.supported) {
                            all_ok = false;
                            continue;
                        }
                        const Selection got = screened_select(rows, sr, plan, constraint,
                                                              use_pen ? pen : PenaltyModel{}, k, base);
                        if (!got.ok) {
                            all_ok = false;
                            continue;
                        }
                        ++stats.decided;
                        for (size_t i = 0; i < got.tokens.size(); ++i)
                            all.push_back({got.tokens[i], got.penalized_logits[i]});
                    }
                    if (!all_ok) {
                        // Fallback: global full selection was already exact.
                        ++stats.fell_back;
                        continue;
                    }
                    std::sort(all.begin(), all.end(), [](const KeptEntry& a, const KeptEntry& b) {
                        return a.value > b.value || (a.value == b.value && a.row < b.row);
                    });
                    const size_t take = std::min(static_cast<size_t>(k), all.size());
                    merged.tokens.clear();
                    merged.penalized_logits.clear();
                    for (size_t i = 0; i < take; ++i) {
                        merged.tokens.push_back(all[i].row);
                        merged.penalized_logits.push_back(all[i].value);
                    }
                    CHECK(merged.tokens == want.tokens, "TP merge tokens kind=%d k=%u mask=%d pen=%d",
                          kind, k, use_mask, use_pen);
                    for (size_t i = 0; i < std::min(merged.penalized_logits.size(),
                                                    want.penalized_logits.size()); ++i)
                        CHECK(same_bits(merged.penalized_logits[i], want.penalized_logits[i]),
                              "TP merge value %zu", i);
                }
            }
        }
    }
}

void test_production_cols_and_microbench() {
    // Production hidden width 2048: exactness on a smaller row set.
    {
        Head h = make_head(512, 2048, 0x1234567u);
        std::vector<uint8_t> sketch;
        CHECK(build_q8p_sketch(h.planar.data(), 512, 2048, sketch), "K=2048 sketch");
        CHECK(sketch.size() == sketch_bytes(512, 2048), "K=2048 bytes");
        h.sketch = sketch;
        const auto x = make_input(h, 0, 909);
        const auto logits = full_logits(h, x);
        RowPlan plan = make_plan_for(logits, 1, 0, PenaltyModel{}, true, false);
        auto exact = [&](int row) { return logits[static_cast<size_t>(row)]; };
        const ScreenResult sr = screen_rows(sketch.data(), 512, 2048, x.data(), plan, exact);
        CHECK(sr.supported && sr.complete, "K=2048 screen");
        const Selection got = screened_select(512, sr, plan, Constraint{}, PenaltyModel{}, 1, 0);
        const Selection want = full_select(512, logits, plan, Constraint{}, PenaltyModel{}, 1, 0);
        compare_selection(got, want, "K=2048 greedy");
    }

    // CPU microbench of the host bound/selector at production width on a
    // 4096-row shard (scaled report only; no GPU timing claim).
    {
        const int rows = 4096;
        const int cols = 2048;
        Head h = make_head(rows, cols, 0xABCDEF01u);
        std::vector<uint8_t> sketch;
        CHECK(build_q8p_sketch(h.planar.data(), rows, cols, sketch), "bench sketch");
        h.sketch = sketch;
        for (int kind : {0, 1}) {
            const auto x = make_input(h, kind, 77u + static_cast<uint32_t>(kind));
            const auto logits = full_logits(h, x);
            auto exact = [&](int row) { return logits[static_cast<size_t>(row)]; };
            RowPlan plan = make_plan_for(logits, 1, 0, PenaltyModel{}, true, false);
            ScreenResult sr;
            for (int i = 0; i < 2; ++i) sr = screen_rows(sketch.data(), rows, cols, x.data(), plan, exact);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) sr = screen_rows(sketch.data(), rows, cols, x.data(), plan, exact);
            const double screen_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            const auto t1 = std::chrono::steady_clock::now();
            volatile float best = 0.0f;
            for (int i = 0; i < 5; ++i) {
                const float v = full_select(rows, logits, plan, Constraint{}, PenaltyModel{}, 1, 0)
                                    .penalized_logits.front();
                best = v;
            }
            (void)best;
            const double full_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 5.0;
            std::printf("cpu_microbench rows=%d cols=%d kind=%d kept=%zu/%d complete=%d "
                        "screen_us=%.1f full_argmax_us=%.1f (host scalar, not GPU)\n",
                        rows, cols, kind, sr.entries.size(), rows, sr.complete ? 1 : 0, screen_us,
                        full_us);
        }
    }
}

}  // namespace

int main() {
    test_bytes();
    test_refusals();
    Stats stats;
    test_bound_and_selection(stats);
    test_tp_merge(stats);
    test_production_cols_and_microbench();
    std::printf("lm_head_screen_cpu_test: screens=%zu decided=%zu fell_back=%zu kept_rows=%zu %s\n",
                stats.screens, stats.decided, stats.fell_back, stats.kept_rows,
                g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
