#pragma once
// shared/qsa_virtual_pages.hpp — host-only reference for training-free virtual-page QSA
// indexer grouping (issue #125, offline CPU gate only).
//
// The exact QSA indexer scans every visible pooled block (kpool=4 -> up to 262k blocks at
// 1M tokens) and keeps the top n_top_pool=512 blocks. This reference builds deterministic
// causal virtual pages over the pooled block keys (key similarity + local block adjacency,
// capped at page_size blocks; no KV movement) and evaluates a two-stage selector:
//   1) score one representative key per visible page and select enough top pages to cover
//      a block budget (ceil(n_top_pool * oversample));
//   2) refine exact block scores only inside the selected pages and pick the global top-k.
//
// No production path includes this header; it exists for the CPU gate and future kernel
// planning. Keys and queries match the engine indexer score:
//   score(q, k) = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(q[h], k)).
// Ties break by lower block/page index (same ascending deterministic contract as the exact
// radix selector).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace b70 {
namespace qsa_virtual_pages {

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kPool = 4;
constexpr int kTopPool = 512;
constexpr float kInvSqrtD = 0.08838834764831845f;

enum class RepMode : int { Mean = 0, Medoid = 1, Centroid = 2 };
enum class GroupMode : int { Contiguous = 0, SimilarityCluster = 1 };
enum class PageScoreMode : int { Mean = 0, UpperBound = 1 };

struct Config {
    int page_size = 16;                 // max pooled blocks per virtual page
    float sim_threshold = -2.0f;        // cosine gate for appending; < -1 disables (fixed contiguous pages)
    bool center_similarity = false;     // subtract causal running mean before similarity
    RepMode rep_mode = RepMode::Mean;   // page representative: normalized mean or member medoid
    float oversample = 1.25f;           // selected-page block budget / n_top_pool
    GroupMode group_mode = GroupMode::Contiguous;
    int cluster_span = 1024;            // max first-to-last block span in similarity-cluster mode
    int cluster_candidates = 64;        // max open candidate pages kept for similarity matching
    PageScoreMode score_mode = PageScoreMode::Mean;
    float radius_weight = 1.0f;         // page-score upper bound residual weight (UpperBound mode)
};

struct Page {
    int first_block = 0;
    int count = 0;
    std::vector<int32_t> blocks;        // member block ids (ascending for online causal pages)
    std::array<float, kDim> rep{};
    std::array<float, kDim> centroid{}; // mean member key (used by cluster matching and upper bound)
    float residual_max = 0.0f;          // max member L2 distance from centroid
};

struct PageSet {
    Config cfg{};
    int total_blocks = 0;
    int append_tests = 0;   // online build comparisons (one 128-d cosine each)
    std::vector<Page> pages;
};

struct SelectionStats {
    int visible_blocks = 0;
    int pages_scored = 0;
    int pages_selected = 0;
    int refined_blocks = 0;
    int build_append_tests = 0;  // one-time online similarity tests over the whole page set
    int pages_total = 0;
    float oversample = 0.0f;
    float sim_threshold = 0.0f;
    int page_size = 0;
    bool center_similarity = false;
    int rep_mode = 0;
};

inline float dot128(const float* a, const float* b) noexcept {
    float s = 0.0f;
    for (int d = 0; d < kDim; ++d) s += a[d] * b[d];
    return s;
}

inline float norm128(const float* a) noexcept {
    return std::sqrt(dot128(a, a) + 1e-30f);
}

inline float score_qk(const float* q_row, const float* k_row) noexcept {
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float dot = dot128(q_row + static_cast<size_t>(h) * kDim, k_row);
        if (dot > 0.0f) total += dot;
    }
    return total * kInvSqrtD;
}

inline float cosine(const float* a, const float* b) noexcept {
    float dot = 0.0f, aa = 0.0f, bb = 0.0f;
    for (int d = 0; d < kDim; ++d) {
        dot += a[d] * b[d];
        aa += a[d] * a[d];
        bb += b[d] * b[d];
    }
    return dot / (std::sqrt(aa * bb) + 1e-30f);
}

inline void finalize_page_rep(const float* keys, Page& page, const Config& cfg) {
    if (page.blocks.empty()) return;
    const float* first_key = keys + static_cast<size_t>(page.blocks[0]) * kDim;
    if (page.blocks.size() == 1) {
        for (int d = 0; d < kDim; ++d) page.rep[static_cast<size_t>(d)] = first_key[d];
        return;
    }
    float sum[kDim] = {};
    double norm_sum = 0.0;
    for (int32_t b : page.blocks) {
        const float* k = keys + static_cast<size_t>(b) * kDim;
        norm_sum += norm128(k);
        for (int d = 0; d < kDim; ++d) sum[d] += k[d];
    }
    const float inv_count = 1.0f / static_cast<float>(page.blocks.size());
    for (int d = 0; d < kDim; ++d) page.centroid[static_cast<size_t>(d)] = sum[d] * inv_count;
    float rmax = 0.0f;
    for (int32_t b : page.blocks) {
        const float* k = keys + static_cast<size_t>(b) * kDim;
        float d2 = 0.0f;
        for (int d = 0; d < kDim; ++d) {
            const float diff = k[d] - page.centroid[static_cast<size_t>(d)];
            d2 += diff * diff;
        }
        rmax = std::max(rmax, std::sqrt(d2));
    }
    page.residual_max = rmax;
    if (cfg.rep_mode == RepMode::Centroid) {
        for (int d = 0; d < kDim; ++d) page.rep[static_cast<size_t>(d)] = page.centroid[static_cast<size_t>(d)];
        return;
    }
    if (cfg.rep_mode == RepMode::Medoid) {
        int32_t best = page.blocks[0];
        float best_cos = -std::numeric_limits<float>::infinity();
        for (int32_t b : page.blocks) {
            const float c = cosine(keys + static_cast<size_t>(b) * kDim, sum);
            if (c > best_cos) { best_cos = c; best = b; }
        }
        const float* mk = keys + static_cast<size_t>(best) * kDim;
        for (int d = 0; d < kDim; ++d) page.rep[static_cast<size_t>(d)] = mk[d];
        return;
    }
    // Normalized mean representative scaled to the page's mean member L2 norm so that
    // incoherent pages are not automatically down-ranked only by centroid shrinkage.
    const float sum_norm = norm128(sum);
    const float scale = sum_norm > 1e-20f
        ? static_cast<float>(norm_sum / static_cast<double>(page.blocks.size())) / sum_norm
        : 0.0f;
    for (int d = 0; d < kDim; ++d) page.rep[static_cast<size_t>(d)] = sum[d] * scale;
}

inline PageSet build_pages(const float* keys, int n_blocks, const Config& cfg) {
    PageSet out;
    out.cfg = cfg;
    out.total_blocks = n_blocks;
    if (n_blocks <= 0) return out;
    const int max_ps = std::max(1, cfg.page_size);
    const bool gate = cfg.sim_threshold > -1.0f;
    float running_mean[kDim] = {};
    int seen = 0;
    float tmp_a[kDim], tmp_b[kDim];

    if (cfg.group_mode == GroupMode::SimilarityCluster) {
        const int span = std::max(max_ps, cfg.cluster_span);
        const int max_open = std::max(1, cfg.cluster_candidates);
        std::vector<int32_t> open;
        for (int b = 0; b < n_blocks; ++b) {
            const float* key = keys + static_cast<size_t>(b) * kDim;
            // Drop full or expired candidate pages from matching.
            size_t w = 0;
            for (size_t i = 0; i < open.size(); ++i) {
                const Page& p = out.pages[static_cast<size_t>(open[i])];
                if (p.count < max_ps && b - p.first_block <= span) open[w++] = open[i];
            }
            open.resize(w);
            int best_idx = -1;
            float best_sim = -std::numeric_limits<float>::infinity();
            for (int32_t pid : open) {
                const Page& p = out.pages[static_cast<size_t>(pid)];
                const float inv = 1.0f / static_cast<float>(p.count);
                ++out.append_tests;
                if (cfg.center_similarity) {
                    for (int d = 0; d < kDim; ++d) {
                        tmp_a[d] = key[d] - running_mean[d];
                        tmp_b[d] = p.centroid[static_cast<size_t>(d)] * inv - running_mean[d];
                    }
                    const float sim = cosine(tmp_a, tmp_b);
                    if (sim > best_sim) { best_sim = sim; best_idx = pid; }
                } else {
                    for (int d = 0; d < kDim; ++d) tmp_b[d] = p.centroid[static_cast<size_t>(d)] * inv;
                    const float sim = cosine(key, tmp_b);
                    if (sim > best_sim) { best_sim = sim; best_idx = pid; }
                }
            }
            if (best_idx >= 0 && (!gate || best_sim >= cfg.sim_threshold)) {
                Page& p = out.pages[static_cast<size_t>(best_idx)];
                const float inv_new = 1.0f / static_cast<float>(p.count + 1);
                for (int d = 0; d < kDim; ++d)
                    p.centroid[static_cast<size_t>(d)] = (p.centroid[static_cast<size_t>(d)] + key[d]) * inv_new;
                p.blocks.push_back(b);
                p.count += 1;
            } else {
                Page p;
                p.first_block = b;
                p.count = 1;
                p.blocks.push_back(b);
                for (int d = 0; d < kDim; ++d) p.centroid[static_cast<size_t>(d)] = key[d];
                out.pages.push_back(std::move(p));
                open.push_back(static_cast<int32_t>(out.pages.size() - 1));
                if (static_cast<int>(open.size()) > max_open) open.erase(open.begin());
            }
            for (int d = 0; d < kDim; ++d)
                running_mean[d] = (running_mean[d] * seen + key[d]) / (seen + 1);
            ++seen;
        }
        for (Page& p : out.pages) finalize_page_rep(keys, p, cfg);
        return out;
    }

    Page cur;
    float sum[kDim] = {};
    for (int b = 0; b < n_blocks; ++b) {
        const float* key = keys + static_cast<size_t>(b) * kDim;
        bool append = false;
        if (cur.count > 0 && cur.count < max_ps) {
            if (!gate) {
                append = true;
            } else {
                const float inv = 1.0f / static_cast<float>(cur.count);
                ++out.append_tests;
                if (cfg.center_similarity) {
                    for (int d = 0; d < kDim; ++d) {
                        tmp_a[d] = key[d] - running_mean[d];
                        tmp_b[d] = sum[d] * inv - running_mean[d];
                    }
                    append = cosine(tmp_a, tmp_b) >= cfg.sim_threshold;
                } else {
                    for (int d = 0; d < kDim; ++d) tmp_b[d] = sum[d] * inv;
                    append = cosine(key, tmp_b) >= cfg.sim_threshold;
                }
            }
        }
        if (!append && cur.count > 0) {
            out.pages.push_back(cur);
            finalize_page_rep(keys, out.pages.back(), cfg);
            cur = Page{};
            for (int d = 0; d < kDim; ++d) sum[d] = 0.0f;
        }
        if (cur.count == 0) cur.first_block = b;
        cur.blocks.push_back(b);
        cur.count += 1;
        for (int d = 0; d < kDim; ++d) sum[d] += key[d];
        for (int d = 0; d < kDim; ++d)
            running_mean[d] = (running_mean[d] * seen + key[d]) / (seen + 1);
        ++seen;
    }
    if (cur.count > 0) {
        out.pages.push_back(cur);
        finalize_page_rep(keys, out.pages.back(), cfg);
    }
    return out;
}

// Top-k block indices from scores over `n` blocks; ties lower index first. `out` ascending.
inline void top_k_from_scores(const std::vector<float>& scores, int n, int k, std::vector<int32_t>* out,
                              int32_t* top1_out = nullptr) {
    out->clear();
    if (top1_out) *top1_out = -1;
    if (k <= 0 || n <= 0) return;
    if (k >= n) {
        out->resize(static_cast<size_t>(n));
        std::iota(out->begin(), out->end(), 0);
        if (top1_out) {
            int32_t best = 0;
            for (int32_t b = 1; b < n; ++b) {
                const float sb = scores[static_cast<size_t>(b)];
                const float sb_best = scores[static_cast<size_t>(best)];
                if (sb > sb_best || (sb == sb_best && b < best)) best = b;
            }
            *top1_out = best;
        }
        return;
    }
    std::vector<int32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        const float sa = scores[static_cast<size_t>(a)];
        const float sb = scores[static_cast<size_t>(b)];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    if (top1_out) *top1_out = idx[0];
    idx.resize(static_cast<size_t>(k));
    std::sort(idx.begin(), idx.end());
    *out = std::move(idx);
}

// Exact sparse selection baseline: score every visible block and keep total top-k.
inline void exact_select_topk(const float* q_row, const float* keys, int n_blocks, int k,
                              std::vector<int32_t>* topk, std::vector<float>* scores_out = nullptr,
                              int32_t* top1_out = nullptr) {
    std::vector<float> scores(static_cast<size_t>(std::max(0, n_blocks)));
    for (int b = 0; b < n_blocks; ++b)
        scores[static_cast<size_t>(b)] = score_qk(q_row, keys + static_cast<size_t>(b) * kDim);
    if (scores_out) *scores_out = scores;
    top_k_from_scores(scores, n_blocks, k, topk, top1_out);
}

// Two-stage virtual-page selection. Returns the refined top-k (ascending block indices).
// `pages` must be built over a key array covering at least `n_visible` blocks.
inline void virtual_page_select_topk(const float* q_row, const float* keys, const PageSet& pages,
                                     int n_visible, int k, float oversample,
                                     std::vector<int32_t>* topk, SelectionStats* stats = nullptr,
                                     int32_t* top1_out = nullptr,
                                     std::vector<uint8_t>* selected_mask_out = nullptr) {
    topk->clear();
    if (top1_out) *top1_out = -1;
    if (selected_mask_out) selected_mask_out->assign(static_cast<size_t>(std::max(0, n_visible)), 0);
    if (n_visible <= 0) return;
    if (k <= 0) {
        if (stats) { stats->visible_blocks = n_visible; }
        return;
    }
    // Visible pages are those starting before n_visible; a page may extend past the
    // visible prefix, so only member blocks < n_visible are refined.
    std::vector<int32_t> vis_pages;
    std::vector<int> vis_count;
    vis_pages.reserve(pages.pages.size());
    vis_count.reserve(pages.pages.size());
    for (size_t i = 0; i < pages.pages.size(); ++i) {
        const Page& p = pages.pages[i];
        if (p.first_block >= n_visible) break;
        int cnt = 0;
        for (int32_t b : p.blocks) {
            if (b >= n_visible) break;
            ++cnt;
        }
        if (cnt <= 0) continue;
        vis_pages.push_back(static_cast<int32_t>(i));
        vis_count.push_back(cnt);
    }
    float q_norm_sum = 0.0f;
    if (pages.cfg.score_mode == PageScoreMode::UpperBound) {
        for (int h = 0; h < kHeads; ++h)
            q_norm_sum += norm128(q_row + static_cast<size_t>(h) * kDim);
    }
    std::vector<float> page_scores(vis_pages.size());
    for (size_t i = 0; i < vis_pages.size(); ++i) {
        const Page& p = pages.pages[static_cast<size_t>(vis_pages[i])];
        if (pages.cfg.score_mode == PageScoreMode::UpperBound) {
            const float base = score_qk(q_row, p.centroid.data());
            page_scores[i] = base + pages.cfg.radius_weight * kInvSqrtD * p.residual_max * q_norm_sum;
        } else {
            page_scores[i] = score_qk(q_row, p.rep.data());
        }
    }
    const int min_blocks = std::min(n_visible, std::max(k, static_cast<int>(std::ceil(
        static_cast<double>(k) * static_cast<double>(std::max(1.0f, oversample))))));
    std::vector<int32_t> order(vis_pages.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const float sa = page_scores[static_cast<size_t>(a)];
        const float sb = page_scores[static_cast<size_t>(b)];
        if (sa != sb) return sa > sb;
        return vis_pages[static_cast<size_t>(a)] < vis_pages[static_cast<size_t>(b)];
    });
    std::vector<uint8_t> chosen(vis_pages.size(), 0);
    int accum = 0;
    int pages_selected = 0;
    for (int32_t ord : order) {
        if (accum >= min_blocks) break;
        const int cnt = vis_count[static_cast<size_t>(ord)];
        if (cnt <= 0) continue;
        chosen[static_cast<size_t>(ord)] = 1;
        accum += cnt;
        ++pages_selected;
    }
    if (accum < k) {
        // Oversample clamped or degenerate page set: extend with remaining pages deterministically.
        for (int32_t ord : order) {
            if (accum >= k) break;
            if (chosen[static_cast<size_t>(ord)]) continue;
            const int cnt = vis_count[static_cast<size_t>(ord)];
            if (cnt <= 0) continue;
            chosen[static_cast<size_t>(ord)] = 1;
            accum += cnt;
            ++pages_selected;
        }
    }
    // Refine exact block scores inside the selected pages.
    std::vector<int32_t> cand_blocks;
    cand_blocks.reserve(static_cast<size_t>(accum));
    for (size_t oi = 0; oi < vis_pages.size(); ++oi) {
        if (!chosen[oi]) continue;
        const Page& p = pages.pages[static_cast<size_t>(vis_pages[oi])];
        for (int32_t b : p.blocks) {
            if (b >= n_visible) break;
            cand_blocks.push_back(b);
            if (selected_mask_out) (*selected_mask_out)[static_cast<size_t>(b)] = 1;
        }
    }
    std::vector<float> cand_scores(cand_blocks.size());
    for (size_t i = 0; i < cand_blocks.size(); ++i)
        cand_scores[i] = score_qk(q_row, keys + static_cast<size_t>(cand_blocks[i]) * kDim);
    std::vector<int32_t> local;
    int32_t local_top1 = -1;
    top_k_from_scores(cand_scores, static_cast<int>(cand_blocks.size()),
                      std::min(k, static_cast<int>(cand_blocks.size())), &local, &local_top1);
    if (top1_out) *top1_out = local_top1 >= 0 ? cand_blocks[static_cast<size_t>(local_top1)] : -1;
    topk->reserve(local.size());
    for (int32_t li : local) topk->push_back(cand_blocks[static_cast<size_t>(li)]);
    std::sort(topk->begin(), topk->end());
    if (stats) {
        stats->visible_blocks = n_visible;
        stats->pages_scored = static_cast<int>(vis_pages.size());
        stats->pages_selected = pages_selected;
        stats->refined_blocks = static_cast<int>(cand_blocks.size());
        stats->oversample = oversample;
        stats->sim_threshold = pages.cfg.sim_threshold;
        stats->page_size = pages.cfg.page_size;
        stats->center_similarity = pages.cfg.center_similarity;
        stats->rep_mode = static_cast<int>(pages.cfg.rep_mode);
        stats->build_append_tests = pages.append_tests;
        stats->pages_total = static_cast<int>(pages.pages.size());
    }
}

}  // namespace qsa_virtual_pages
}  // namespace b70
