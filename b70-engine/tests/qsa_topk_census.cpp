// qsa_topk_census.cpp — offline histogram-concentration census for QSA radix top-k score rows.
//
// Host-only (no SYCL). Generates deterministic engine-like QSA score rows (four head dot products,
// per-head ReLU, 1/sqrt(128) scale) at 60K/131K/262K/412K tokens plus uniform, tie-heavy,
// all-zero and NaN/inf rows, and reports the histogram concentration that drives SLM atomic
// contention in the radix top-k kernels (8-pass 4-bit chunk/merge and 4-pass 8-bit single-shot).
//
// Build:
//   g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -I shared b70-engine/tests/qsa_topk_census.cpp
//       -o /tmp/qsa_topk_census
// Run:
//   /tmp/qsa_topk_census

#define B70_SHARED_HOST_ONLY 1
#include "xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kSG = 16;
constexpr int kPersgWG = 512;
constexpr int kPersgNSG = kPersgWG / kSG;
constexpr int kBlocks = 512;

struct Concentr {
    int n = 0;
    double nonpos_frac = 0.0;
    double mode_frac = 0.0;       // most frequent exact score bit pattern
    double unique_frac = 0.0;
    // Worst radix pass (max over passes) of the row-wide max-bin fraction.
    int bits = 0;
    int worst_pass = 0;
    double worst_row_bin_frac = 0.0;
    double first_pass_row_bin_frac = 0.0;
    double worst_sg_bin_frac = 0.0;   // max over passes/SGs of an SG histogram's top bin share
    double first_pass_sg_bin_frac = 0.0;
    // Average over active passes of row-wide max-bin fraction (weighted by active count is not used).
    double mean_row_bin_frac = 0.0;
    // Atomic work estimates for the 4-bit and 8-bit passes (per row, across all passes):
    // total active elements vs number of atomic adds if each 16-lane SG aggregates equal bins.
    double atomic_saving_sg = 0.0;    // 1 - aggregated_atomics / legacy_atomics (row shared hist)
    // Per-pass breakdown (pass index < 8): active share of n, SG-step atomic saving.
    int pass_count = 0;
    double pass_active_frac[8] = {};
    double pass_sg_atomic_save[8] = {};
    double pass_sg_save_detailed[8] = {};
};

inline uint32_t score_bits(float v) {
    return b70::qsa_score_bits(v);
}

// Exact per-pass histogram census matching qsa_radix_select_wg / *_decode_persg (8-bit or 4-bit).
// The persg kernels assign elements b = tid + k*WG to one of 32 16-lane subgroups, so each SG
// owns the strided residue set {b : (b % WG) / SG == sg}. qsa_radix_select_wg (WG=256) has one
// shared histogram; we report both row-wide and per-SG (persg) concentration.
Concentr census(const std::vector<float>& s, int bits) {
    Concentr c;
    const int n = static_cast<int>(s.size());
    c.n = n;
    c.bits = bits;
    const int nbins = 1 << bits;

    if (n <= 0) return c;
    std::unordered_map<uint32_t, int> freq;
    freq.reserve(static_cast<size_t>(n) * 2u);
    int nonpos = 0;
    for (float v : s) {
        if (!(v > 0.0f)) ++nonpos;
        ++freq[score_bits(v)];
    }
    int mode = 0;
    for (const auto& kv : freq) mode = std::max(mode, kv.second);
    c.nonpos_frac = static_cast<double>(nonpos) / n;
    c.mode_frac = static_cast<double>(mode) / n;
    c.unique_frac = static_cast<double>(freq.size()) / n;

    uint32_t prefix = 0u, prefix_mask = 0u;
    int remaining = kBlocks;
    std::vector<float> active(static_cast<size_t>(n), 1.0f);
    double worst_row = 0.0, worst_sg = 0.0, first_row = 0.0, first_sg = 0.0;
    double sum_row = 0.0;
    int passes_counted = 0;
    double legacy_atomics = 0.0, aggregated_atomics = 0.0;

    for (int pass = 0, shift = 32 - bits; shift >= 0; shift -= bits, ++pass) {
        std::vector<int> hist(static_cast<size_t>(nbins), 0);
        std::vector<int> sg_hist(static_cast<size_t>(kPersgNSG) * nbins, 0);
        int active_total = 0;
        for (int b = 0; b < n; ++b) {
            if (active[static_cast<size_t>(b)] == 0.0f) continue;
            const uint32_t u = score_bits(s[static_cast<size_t>(b)]);
            if ((u & prefix_mask) != prefix) continue;
            ++active_total;
            const int bin = static_cast<int>((u >> shift) & (nbins - 1));
            ++hist[static_cast<size_t>(bin)];
            const int tid = b % kPersgWG;
            const int sg = tid / kSG;
            ++sg_hist[static_cast<size_t>(sg) * nbins + static_cast<size_t>(bin)];
        }
        if (active_total == 0) break;
        int max_bin = 0, max_bin_idx = 0;
        for (int bin = 0; bin < nbins; ++bin) {
            if (hist[static_cast<size_t>(bin)] > max_bin) {
                max_bin = hist[static_cast<size_t>(bin)];
                max_bin_idx = bin;
            }
        }
        const double row_frac = static_cast<double>(max_bin) / active_total;
        if (pass == 0) first_row = row_frac;
        worst_row = std::max(worst_row, row_frac);
        sum_row += row_frac;
        // Per-SG max-bin fraction over SGs with at least one active element.
        double sg_frac_max = 0.0;
        for (int sg = 0; sg < kPersgNSG; ++sg) {
            int sg_total = 0, sg_max = 0;
            const int base = sg * nbins;
            for (int bin = 0; bin < nbins; ++bin) {
                const int v = sg_hist[static_cast<size_t>(base + bin)];
                sg_total += v;
                sg_max = std::max(sg_max, v);
            }
            if (sg_total > 0) sg_frac_max = std::max(sg_frac_max, static_cast<double>(sg_max) / sg_total);
        }
        if (pass == 0) first_sg = sg_frac_max;
        worst_sg = std::max(worst_sg, sg_frac_max);
        // Per-step subgroup aggregation estimate: in each WG iteration a 16-lane SG handles
        // up to 16 elements; ballot/leader aggregation emits one atomic per distinct bin among
        // those lanes instead of one atomic per lane. Inactive lanes do not participate.
        double pass_legacy = 0.0, pass_agg = 0.0;
        const int n_steps = (n + kPersgWG - 1) / kPersgWG;
        for (int step = 0; step < n_steps; ++step) {
            const int step_base = step * kPersgWG;
            if (step_base >= n) break;
            for (int sg = 0; sg < kPersgNSG; ++sg) {
                int lane_bins[kSG];
                int n_active = 0;
                for (int lane = 0; lane < kSG; ++lane) {
                    const int b = step_base + sg * kSG + lane;
                    if (b >= n) continue;
                    if (active[static_cast<size_t>(b)] == 0.0f) continue;
                    const uint32_t u = score_bits(s[static_cast<size_t>(b)]);
                    if ((u & prefix_mask) != prefix) continue;
                    lane_bins[n_active++] = static_cast<int>((u >> shift) & (nbins - 1));
                }
                for (int i = 0; i < n_active; ++i) {
                    bool first = true;
                    for (int j = 0; j < i; ++j) first = first && (lane_bins[j] != lane_bins[i]);
                    if (first) pass_agg += 1.0;
                }
                pass_legacy += static_cast<double>(n_active);
            }
        }
        aggregated_atomics += pass_agg;
        legacy_atomics += pass_legacy;
        if (pass < 8) {
            c.pass_active_frac[pass] = static_cast<double>(active_total) / n;
            c.pass_sg_atomic_save[pass] = pass_legacy > 0.0 ? 1.0 - pass_agg / pass_legacy : 0.0;
        }

        // Advance the radix prefix exactly as the GPU selection does.
        int rem = remaining;
        bool picked = false;
        for (int bin = nbins - 1; bin >= 0; --bin) {
            const int cnt = hist[static_cast<size_t>(bin)];
            if (cnt < rem) {
                rem -= cnt;
            } else {
                prefix |= static_cast<uint32_t>(bin) << shift;
                remaining = rem;
                picked = true;
                break;
            }
        }
        if (!picked) break;
        prefix_mask |= (static_cast<uint32_t>(nbins - 1) << shift);
        for (int b = 0; b < n; ++b) {
            const uint32_t u = score_bits(s[static_cast<size_t>(b)]);
            active[static_cast<size_t>(b)] = ((u & prefix_mask) == prefix) ? 1.0f : 0.0f;
        }
        ++passes_counted;
        (void)max_bin_idx;
    }
    c.worst_pass = passes_counted;
    c.pass_count = passes_counted;
    c.worst_row_bin_frac = worst_row;
    c.first_pass_row_bin_frac = first_row;
    c.worst_sg_bin_frac = worst_sg;
    c.first_pass_sg_bin_frac = first_sg;
    c.mean_row_bin_frac = passes_counted ? sum_row / passes_counted : 0.0;
    c.atomic_saving_sg = legacy_atomics > 0.0 ? 1.0 - aggregated_atomics / legacy_atomics : 0.0;
    return c;
}

// Deterministic engine-like score row: four 128-dim dot products between unit-scale Gaussian
// query and key rows, per-head ReLU, sum, scale 1/sqrt(128) (matches the QSA scalar score kernel).
void fill_engine_like(std::vector<float>& s, int n, uint32_t seed) {
    constexpr int D = 128, kHeads = 4;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float q[kHeads][D];
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < D; ++d) q[h][d] = nd(rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    s.resize(static_cast<size_t>(n));
    // One normalized pooled key per block, four independent Gaussian query heads. The dot
    // distribution is N(0,1), matching real indexer score scales after RMS normalization.
    std::vector<float> keys(static_cast<size_t>(n) * D);
    for (auto& x : keys) x = nd(rng);
    for (int b = 0; b < n; ++b) {
        float* kb = keys.data() + static_cast<size_t>(b) * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += kb[d] * kb[d];
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        float total = 0.0f;
        for (int h = 0; h < kHeads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q[h][d] * kb[d] * inv;
            if (dot > 0.0f) total += dot;
        }
        s[static_cast<size_t>(b)] = total * scale;
    }
}

void fill_kind(std::vector<float>& s, int n, int kind, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    s.resize(static_cast<size_t>(n));
    if (kind == 0) {
        fill_engine_like(s, n, seed);
        return;
    }
    for (int i = 0; i < n; ++i) {
        switch (kind) {
            case 1: s[static_cast<size_t>(i)] = U(rng); break;                       // uniform positive
            case 2: s[static_cast<size_t>(i)] = static_cast<float>(rng() % 7u) * 0.25f; break; // tie-heavy
            case 3: s[static_cast<size_t>(i)] = 0.0f; break;                         // all zero
            case 4: {                                                               // NaN/inf sprinkled
                const uint32_t r = rng() % 64u;
                if (r == 0) s[static_cast<size_t>(i)] = std::numeric_limits<float>::quiet_NaN();
                else if (r == 1) s[static_cast<size_t>(i)] = std::numeric_limits<float>::infinity();
                else if (r == 2) s[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
                else s[static_cast<size_t>(i)] = 0.25f + 0.5f * U(rng);
                break;
            }
            default: s[static_cast<size_t>(i)] = 0.142857f + 0.001f * U(rng); break; // tight engine-like
        }
    }
}

void print_row(const std::string& kind, int tokens, int bits, const Concentr& c) {
    std::printf("%-12s %7d %4d | n=%6d zero=%.3f mode=%.3f uniq=%.3f | pass1 row=%.3f sg=%.3f | "
                "worst row=%.3f sg=%.3f mean=%.3f passes=%d | sg_atomic_save=%.3f\n",
                kind.c_str(), tokens, bits, c.n, c.nonpos_frac, c.mode_frac, c.unique_frac,
                c.first_pass_row_bin_frac, c.first_pass_sg_bin_frac, c.worst_row_bin_frac,
                c.worst_sg_bin_frac, c.mean_row_bin_frac, c.worst_pass, c.atomic_saving_sg);
}

}  // namespace

int main(int argc, char** argv) {
    const bool show_passes = argc > 1 && std::string(argv[1]) == "--passes";
    const int tokens[] = {60000, 131000, 262000, 412000};
    const char* kinds[] = {"engine-like", "uniform", "tie-heavy", "all-zero", "nan-inf"};
    std::printf("QSA radix top-k histogram concentration census (kpool=4, k=%d)\n", kBlocks);
    std::printf("row=row-wide max-bin/active; sg=max over 16-lane SG histograms (persg stride, 32 SGs/WG); "
                "sg_atomic_save=1 - distinct(SG,bin)/(active elements)\n");
    for (int ki = 0; ki < 5; ++ki) {
        for (int t : tokens) {
            const int n = t / 4;
            std::vector<float> s;
            fill_kind(s, n, ki, 0x12340000u + static_cast<uint32_t>(t));
            const Concentr c8 = census(s, 8);
            const Concentr c4 = census(s, 4);
            print_row(kinds[ki], t, 8, c8);
            print_row(kinds[ki], t, 4, c4);
            if (show_passes && ki == 0) {
                for (const Concentr* c : {&c8, &c4}) {
                    std::printf("  passes bits=%d:", c->bits);
                    for (int p = 0; p < c->pass_count; ++p)
                        std::printf(" p%d=%.3f/save %.3f", p + 1, c->pass_active_frac[p], c->pass_sg_atomic_save[p]);
                    std::printf("\n");
                }
            }
        }
    }
    return 0;
}
