// qsa_virtual_pages_eval.cpp — offline host evaluation of the training-free virtual-page
// QSA indexer grouping (issue #125). No GPU, no SYCL, no production defaults changed.
//
// Build:
//   g++ -std=c++20 -O2 -I shared b70-engine/tests/qsa_virtual_pages_eval.cpp -o /tmp/qsa_virtual_pages_eval
// Run:
//   /tmp/qsa_virtual_pages_eval [snapshot.aeb1 ...] [--queries N] [--synthetic]
//
// Snapshot inputs are read-only AEB1 base snapshots with F16 pooled keys (kpool=4); only
// rank-0 pooled payload and aggregate metrics are read (no paths are stored or printed).
// --synthetic (or no arguments) generates deterministic fixtures at 60K/190K/412K-equivalent
// pooled-block counts (pos/4 blocks: 15,000 / 47,500 / 103,000).

#define B70_SHARED_HOST_ONLY 1
#include "base_snapshot.hpp"
#include "qsa_crht2b.hpp"
#include "qsa_virtual_pages.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace vp = b70::qsa_virtual_pages;

namespace {

struct Snapshot {
    int32_t pos = 0, tp = 0, idx_layers = 0, kpool = 0;
    int nb = 0;
    std::vector<uint8_t> pooled;
};

bool load_snapshot(const std::string& path, Snapshot* out, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (why) *why = "open failed"; return false; }
    uint8_t aeb1[b70::Aeb1Header::kBytes];
    f.read(reinterpret_cast<char*>(aeb1), sizeof aeb1);
    if (!f) { if (why) *why = "short AEB1 header"; return false; }
    b70::Aeb1Header ah;
    if (!b70::decode_aeb1_header(aeb1, sizeof aeb1, &ah, why)) return false;
    b70::BaseSnapshotHeader h;
    if (!b70::decode_base_snapshot_header(ah.inner.data(), ah.inner.size(), &h, why)) return false;
    if (h.idx_pool_fp8 != 0 || h.kpool != 4 || h.idx_layers <= 0 || h.pos < h.kpool || h.tp <= 0) {
        if (why) *why = "not an F16-pool kpool=4 snapshot";
        return false;
    }
    const int nb = h.pos / h.kpool;
    const size_t rank_bytes = static_cast<size_t>(h.idx_layers) * static_cast<size_t>(nb) * 128u * 2u;
    if (h.pooled_bytes < rank_bytes * static_cast<size_t>(h.tp)) {
        if (why) *why = "pooled payload too small";
        return false;
    }
    const size_t hist_bytes = static_cast<size_t>(h.pos) * sizeof(int32_t);
    const size_t pooled_off = b70::Aeb1Header::kPayloadOff + hist_bytes + h.running_bytes + h.kv_bytes;
    f.seekg(0, std::ios::end);
    const size_t fsize = static_cast<size_t>(f.tellg());
    if (fsize < pooled_off + rank_bytes) { if (why) *why = "truncated snapshot"; return false; }
    f.seekg(static_cast<std::streamoff>(pooled_off), std::ios::beg);
    out->pos = h.pos; out->tp = h.tp; out->idx_layers = h.idx_layers; out->kpool = h.kpool;
    out->nb = nb;
    out->pooled.resize(rank_bytes);
    f.read(reinterpret_cast<char*>(out->pooled.data()), static_cast<std::streamsize>(rank_bytes));
    return static_cast<bool>(f);
}

float ld_f16(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof bits);
    return b70::qsa_crht2b::f16_bits_to_f32(bits);
}

struct Query {
    std::vector<float> q;
    int target = -1;
    int kind = 0;  // 0 = Gaussian, 1 = perturbed-key (needle)
};

struct Aggregate {
    long queries = 0;
    long queries_g = 0;
    long queries_n = 0;
    long target_queries = 0;
    double recall = 0.0;
    double recall_g = 0.0;
    double recall_n = 0.0;
    double coverage = 0.0;
    double rank1 = 0.0;
    double target_top1 = 0.0;
    double pages_scored = 0.0;
    double refined = 0.0;
    double visible = 0.0;
    double build_tests = 0.0;
};

struct ConfigLabel {
    vp::Config cfg;
    const char* name;
};

std::vector<ConfigLabel> make_configs() {
    std::vector<ConfigLabel> cs;
    auto add = [&](const char* name, int ps, float thr, bool center, vp::RepMode rep, float ov) {
        ConfigLabel l;
        l.cfg.page_size = ps;
        l.cfg.sim_threshold = thr;
        l.cfg.center_similarity = center;
        l.cfg.rep_mode = rep;
        l.cfg.oversample = ov;
        l.name = name;
        cs.push_back(l);
    };
    add("fixed p4", 4, -2.0f, false, vp::RepMode::Mean, 1.25f);
    add("fixed p8", 8, -2.0f, false, vp::RepMode::Mean, 1.25f);
    add("fixed p16", 16, -2.0f, false, vp::RepMode::Mean, 1.25f);
    add("fixed p32", 32, -2.0f, false, vp::RepMode::Mean, 1.25f);
    add("fixed p8 ov2.0", 8, -2.0f, false, vp::RepMode::Mean, 2.0f);
    add("fixed p8 ov4.0", 8, -2.0f, false, vp::RepMode::Mean, 4.0f);
    add("fixed p8 ov8.0", 8, -2.0f, false, vp::RepMode::Mean, 8.0f);
    add("fixed p16 ov2.0", 16, -2.0f, false, vp::RepMode::Mean, 2.0f);
    add("medoid p16", 16, -2.0f, false, vp::RepMode::Medoid, 1.25f);
    add("c-sim .50 p16", 16, 0.50f, true, vp::RepMode::Mean, 1.25f);
    auto add_cluster = [&](const char* name, int ps, float thr, float ov, int span, int cand) {
        ConfigLabel l;
        l.cfg.page_size = ps;
        l.cfg.sim_threshold = thr;
        l.cfg.rep_mode = vp::RepMode::Mean;
        l.cfg.oversample = ov;
        l.cfg.group_mode = vp::GroupMode::SimilarityCluster;
        l.cfg.cluster_span = span;
        l.cfg.cluster_candidates = cand;
        l.name = name;
        cs.push_back(l);
    };
    add_cluster("clust p8 t.70", 8, 0.70f, 1.25f, 1024, 64);
    add_cluster("clust p8 t.80", 8, 0.80f, 1.25f, 1024, 64);
    auto add_ub = [&](const char* name, int ps, float weight) {
        ConfigLabel l;
        l.cfg.page_size = ps;
        l.cfg.sim_threshold = -2.0f;
        l.cfg.rep_mode = vp::RepMode::Mean;
        l.cfg.oversample = 1.25f;
        l.cfg.score_mode = vp::PageScoreMode::UpperBound;
        l.cfg.radius_weight = weight;
        l.name = name;
        cs.push_back(l);
    };
    add_ub("ub0.25 p8", 8, 0.25f);
    return cs;
}

struct KeyStats {
    double cos = 0.0;
    double adj_cos = 0.0;
    double dim_outlier = 0.0;
};

KeyStats key_stats(const std::vector<float>& keys, int n_blocks, std::mt19937* rng) {
    KeyStats s;
    if (n_blocks <= 1) return s;
    const int npair = std::min(256, std::max(32, n_blocks / 4));
    std::uniform_int_distribution<int> unif(0, n_blocks - 1);
    double cos_sum = 0.0, adj_sum = 0.0;
    for (int i = 0; i < npair; ++i) {
        const int a = unif(*rng), b = unif(*rng);
        cos_sum += vp::cosine(keys.data() + static_cast<size_t>(a) * vp::kDim,
                              keys.data() + static_cast<size_t>(b) * vp::kDim);
        const int a2 = std::min(n_blocks - 2, unif(*rng));
        adj_sum += vp::cosine(keys.data() + static_cast<size_t>(a2) * vp::kDim,
                              keys.data() + static_cast<size_t>(a2 + 1) * vp::kDim);
    }
    std::array<double, vp::kDim> ss{};
    const int sample = std::min(n_blocks, 2048);
    for (int i = 0; i < sample; ++i) {
        const float* k = keys.data() + static_cast<size_t>(i) * vp::kDim;
        for (int d = 0; d < vp::kDim; ++d) ss[d] += double(k[d]) * k[d];
    }
    double mn = 1e300, mx = 0.0;
    for (int d = 0; d < vp::kDim; ++d) {
        const double v = std::sqrt(ss[d] / sample + 1e-30);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    s.cos = cos_sum / npair;
    s.adj_cos = adj_sum / npair;
    s.dim_outlier = mx / std::max(mn, 1e-12);
    return s;
}

std::vector<float> generate_keys(int n_blocks, const char* dist, std::mt19937* rng) {
    std::vector<float> keys(static_cast<size_t>(n_blocks) * vp::kDim);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::string dname(dist);
    const bool aniso = dname != "isotropic";
    const bool outliers = dname == "aniso-outlier";
    std::array<float, vp::kDim> common{};
    std::array<float, vp::kDim> scales{};
    float cnorm = 0.0f;
    for (int d = 0; d < vp::kDim; ++d) {
        common[d] = nd(*rng);
        cnorm += common[d] * common[d];
        scales[d] = outliers ? 0.12f * std::pow(57.0f, static_cast<float>(d) / static_cast<float>(vp::kDim - 1)) : 1.0f;
    }
    cnorm = std::sqrt(cnorm);
    for (int d = 0; d < vp::kDim; ++d) common[d] /= cnorm;

    // Smooth latent trajectory: AR(1) unit-vector direction with decay 0.545 plus
    // occasional paragraph/topic jumps. Calibrated so independent anisotropic pairs
    // average cosine ~0.33 and adjacent blocks ~0.70, matching the measured real
    // snapshot pooled-key statistics. Isotropic uses independent keys instead.
    const float latent_decay = 0.545f;
    const float latent_innov = std::sqrt(1.0f - latent_decay * latent_decay);
    std::array<float, vp::kDim> latent{};
    for (int d = 0; d < vp::kDim; ++d) latent[d] = nd(*rng);
    auto renorm_latent = [&]() {
        float nn = 0.0f;
        for (int d = 0; d < vp::kDim; ++d) nn += latent[d] * latent[d];
        nn = std::sqrt(nn);
        for (int d = 0; d < vp::kDim; ++d) latent[d] /= nn;
    };
    renorm_latent();
    const float common_amp = 0.574f;   // sqrt(0.33)
    const float latent_amp = 0.819f;   // sqrt(0.67)

    for (int b = 0; b < n_blocks; ++b) {
        float* k = keys.data() + static_cast<size_t>(b) * vp::kDim;
        if (aniso) {
            if (b > 0) {
                const float unit_noise = 1.0f / std::sqrt(static_cast<float>(vp::kDim));
                for (int d = 0; d < vp::kDim; ++d)
                    latent[d] = latent_decay * latent[d] + latent_innov * unit_noise * nd(*rng);
                renorm_latent();
                if (((*rng)() % 97u) == 0u) {  // occasional topic/paragraph jump
                    for (int d = 0; d < vp::kDim; ++d) latent[d] += 0.8f * unit_noise * nd(*rng);
                    renorm_latent();
                }
            }
        }
        double ss = 0.0;
        for (int d = 0; d < vp::kDim; ++d) {
            float v;
            if (aniso) {
                v = (common_amp * common[d] + latent_amp * latent[d]) * scales[d];
            } else {
                v = nd(*rng);
            }
            k[d] = v;
            ss += double(v) * v;
        }
        const float inv = static_cast<float>(std::sqrt(static_cast<double>(vp::kDim) / std::max(ss, 1e-30)));
        for (int d = 0; d < vp::kDim; ++d) k[d] *= inv;
    }
    return keys;
}

void add_queries(std::vector<Query>* qs, const std::vector<float>& keys, int n_blocks, int per_type,
                 std::mt19937* rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> unif(0, n_blocks - 1);
    for (int i = 0; i < per_type; ++i) {
        Query q;
        q.kind = 0;
        q.q.resize(static_cast<size_t>(vp::kHeads) * vp::kDim);
        for (float& v : q.q) v = nd(*rng) * 0.2f;
        qs->push_back(std::move(q));
    }
    for (int i = 0; i < per_type; ++i) {
        Query q;
        q.kind = 1;
        q.target = unif(*rng);
        q.q.resize(static_cast<size_t>(vp::kHeads) * vp::kDim);
        const float* kt = keys.data() + static_cast<size_t>(q.target) * vp::kDim;
        for (int h = 0; h < vp::kHeads; ++h)
            for (int d = 0; d < vp::kDim; ++d)
                q.q[static_cast<size_t>(h) * vp::kDim + d] = kt[d] + 0.5f * nd(*rng);
        qs->push_back(std::move(q));
    }
}

void eval_layer(const std::vector<float>& keys, int nb, const std::vector<vp::Config>& cfgs,
                const std::vector<Query>& qs, std::vector<Aggregate>* aggs) {
    std::vector<vp::PageSet> sets;
    sets.reserve(cfgs.size());
    for (const auto& c : cfgs) sets.push_back(vp::build_pages(keys.data(), nb, c));
    const int k = std::min(vp::kTopPool, nb);
    for (const Query& q : qs) {
        std::vector<int32_t> exact_top;
        int32_t exact_top1 = -1;
        vp::exact_select_topk(q.q.data(), keys.data(), nb, k, &exact_top, nullptr, &exact_top1);
        std::vector<uint8_t> in_exact(static_cast<size_t>(nb), 0);
        for (int32_t b : exact_top) in_exact[static_cast<size_t>(b)] = 1;
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            std::vector<int32_t> approx;
            vp::SelectionStats st;
            int32_t approx_top1 = -1;
            std::vector<uint8_t> selected_mask;
            vp::virtual_page_select_topk(q.q.data(), keys.data(), sets[ci], nb, k,
                                         cfgs[ci].oversample, &approx, &st, &approx_top1, &selected_mask);
            int hit = 0;
            for (int32_t b : approx) hit += in_exact[static_cast<size_t>(b)];
            int cov = 0;
            for (int32_t b : exact_top) cov += selected_mask[static_cast<size_t>(b)] ? 1 : 0;
            Aggregate& a = (*aggs)[ci];
            a.queries += 1;
            const double kd = static_cast<double>(std::max(1, k));
            const double rec = static_cast<double>(hit) / kd;
            a.recall += rec;
            if (q.kind == 0) { a.recall_g += rec; a.queries_g += 1; }
            else { a.recall_n += rec; a.queries_n += 1; }
            a.coverage += static_cast<double>(cov) / kd;
            a.rank1 += (exact_top1 >= 0 && exact_top1 == approx_top1) ? 1.0 : 0.0;
            a.pages_scored += st.pages_scored;
            a.refined += st.refined_blocks;
            a.visible += nb;
            a.build_tests += st.build_append_tests;
            if (q.target >= 0) {
                ++a.target_queries;
                a.target_top1 += (!approx.empty() && approx_top1 == q.target) ? 1.0 : 0.0;
            }
        }
    }
}

void print_summary(const char* title, const std::vector<ConfigLabel>& labels,
                   const std::vector<Aggregate>& aggs) {
    std::printf("\n== %s ==\n", title);
    std::printf("%-20s %8s %8s %8s %8s %8s %8s %8s %8s %8s\n",
                "config", "recall", "recG", "recN", "rank1", "tgtTop1", "pgScanX",
                "keyReadX", "refine%", "bldCmp");
    for (size_t i = 0; i < labels.size(); ++i) {
        const Aggregate& a = aggs[i];
        const double nq = static_cast<double>(std::max(1L, a.queries));
        const double vis = a.visible;
        const double pg = a.pages_scored / nq;
        const double ref = a.refined / nq;
        const double pg_x = pg > 0 ? (a.visible / nq) / pg : 0.0;
        const double key_x = (pg + ref) > 0 ? (a.visible / nq) / (pg + ref) : 0.0;
        const double rg = a.queries_g > 0 ? a.recall_g / static_cast<double>(a.queries_g) : 0.0;
        const double rn = a.queries_n > 0 ? a.recall_n / static_cast<double>(a.queries_n) : 0.0;
        std::printf("%-20s %8.4f %8.4f %8.4f %8.4f %8.4f %8.2f %8.2f %7.2f%% %8.2f\n",
                    labels[i].name, a.recall / nq, rg, rn, a.rank1 / nq,
                    a.target_queries > 0 ? a.target_top1 / static_cast<double>(a.target_queries) : 0.0,
                    pg_x, key_x, 100.0 * ref / std::max(1.0, a.visible / nq),
                    a.build_tests / std::max(1.0, vis));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> paths;
    std::vector<int> contexts;
    int queries_per_layer = 1;
    bool synthetic = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--queries" && i + 1 < argc) { queries_per_layer = std::max(1, std::atoi(argv[++i])); continue; }
        if (a == "--ctx" && i + 1 < argc) { contexts.push_back(std::max(8, std::atoi(argv[++i]))); continue; }
        if (a == "--synthetic") { synthetic = true; continue; }
        paths.push_back(a);
    }
    if (contexts.empty()) contexts = {60000, 190000, 412000};
    if (paths.empty()) synthetic = true;
    const auto labels = make_configs();
    std::vector<vp::Config> cfgs;
    for (const auto& l : labels) cfgs.push_back(l.cfg);
    std::mt19937 rng(0x125C0DEu);

    if (!paths.empty()) {
        std::vector<Aggregate> aggs(labels.size());
        KeyStats real_ks;
        long real_queries = 0, real_layers = 0;
        int n_snap = 0;
        for (const std::string& path : paths) {
            Snapshot snap;
            std::string why;
            if (!load_snapshot(path, &snap, &why)) {
                std::fprintf(stderr, "skip snapshot: %s\n", why.c_str());
                continue;
            }
            ++n_snap;
            const size_t layer_bytes = static_cast<size_t>(snap.nb) * vp::kDim * 2u;
            for (int layer = 0; layer < snap.idx_layers; ++layer) {
                const uint8_t* raw = snap.pooled.data() + static_cast<size_t>(layer) * layer_bytes;
                std::vector<float> keys(static_cast<size_t>(snap.nb) * vp::kDim);
                for (int b = 0; b < snap.nb; ++b)
                    for (int d = 0; d < vp::kDim; ++d)
                        keys[static_cast<size_t>(b) * vp::kDim + d] = ld_f16(raw + (static_cast<size_t>(b) * vp::kDim + d) * 2u);
                const KeyStats ks = key_stats(keys, snap.nb, &rng);
                real_ks.cos += ks.cos; real_ks.adj_cos += ks.adj_cos; real_ks.dim_outlier += ks.dim_outlier;
                ++real_layers;
                std::vector<Query> qs;
                add_queries(&qs, keys, snap.nb, queries_per_layer, &rng);
                const long before = aggs.empty() ? 0 : aggs[0].queries;
                eval_layer(keys, snap.nb, cfgs, qs, &aggs);
                real_queries += aggs[0].queries - before;
            }
        }
        if (n_snap > 0) {
            const double nl = static_cast<double>(std::max(1L, real_layers));
            char title[256];
            std::snprintf(title, sizeof title,
                          "real pooled-key snapshots: %d snapshots, %ld layers, %ld queries, "
                          "mean cos=%.4f adj_cos=%.4f dimRMSratio=%.1f",
                          n_snap, real_layers, real_queries, real_ks.cos / nl, real_ks.adj_cos / nl,
                          real_ks.dim_outlier / nl);
            print_summary(title, labels, aggs);
        } else {
            std::fprintf(stderr, "no usable F16-pool snapshots\n");
        }
    }

    if (synthetic || paths.empty()) {
        const char* dists[] = {"isotropic", "anisotropic", "aniso-outlier"};
        for (const char* dist : dists) {
            std::vector<Aggregate> aggs(labels.size());
            KeyStats ks_sum;
            int measured = 0;
            for (int pos : contexts) {
                const int nb = pos / vp::kPool;
                std::vector<float> keys = generate_keys(nb, dist, &rng);
                const KeyStats ks = key_stats(keys, nb, &rng);
                ks_sum.cos += ks.cos; ks_sum.adj_cos += ks.adj_cos; ks_sum.dim_outlier += ks.dim_outlier;
                ++measured;
                std::vector<Query> qs;
                add_queries(&qs, keys, nb, 2, &rng);
                eval_layer(keys, nb, cfgs, qs, &aggs);
            }
            const double md = static_cast<double>(std::max(1, measured));
            char ctx_buf[96] = "";
            for (size_t ci = 0; ci < contexts.size(); ++ci) {
                char one[32];
                std::snprintf(one, sizeof one, "%s%d", ci ? "/" : "", contexts[ci]);
                std::strncat(ctx_buf, one, sizeof(ctx_buf) - std::strlen(ctx_buf) - 1);
            }
            char title[320];
            std::snprintf(title, sizeof title,
                          "synthetic %s keys: ctx pos=%s, mean cos=%.4f adj_cos=%.4f dimRMSratio=%.1f",
                          dist, ctx_buf, ks_sum.cos / md, ks_sum.adj_cos / md, ks_sum.dim_outlier / md);
            print_summary(title, labels, aggs);
        }
    }
    return 0;
}
