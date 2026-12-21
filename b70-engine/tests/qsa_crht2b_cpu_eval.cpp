// qsa_crht2b_cpu_eval.cpp — offline CPU evaluation of the opt-in C-RHT-2b QSA indexer pool
// against the F16 and E4M3 pools on real pooled-key snapshots (AEB1 base snapshots).
//
// Build/run (host only, no GPU):
//   g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Ishared \
//       b70-engine/tests/qsa_crht2b_cpu_eval.cpp -o /tmp/qsa_crht2b_cpu_eval
//   /tmp/qsa_crht2b_cpu_eval snapshot1.aeb1 [snapshot2.aeb1 ...]
//
// The snapshots are read-only inputs; nothing is written. Metrics:
//   - pooled-key anisotropy (cos_all, cos_nope dims 64..127, dim-RMS outlier ratio before/after RHT)
//   - key reconstruction rel-L2 / SQNR / cosine: E4M3 vs C-RHT-2b (mu=0 and per-layer mean mu)
//   - asymmetric INT8-query x 2-bit-key score and top-512 block recall vs exact F16 scores for
//     Gaussian queries and perturbed-key queries (needle-like target retrieval).

#define B70_SHARED_HOST_ONLY 1
#include "gguf.hpp"
#include "base_snapshot.hpp"
#include "qsa_crht2b.hpp"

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

namespace cr = b70::qsa_crht2b;

namespace {

struct PoolSnapshot {
    std::string path;
    int32_t pos = 0;
    int32_t idx_layers = 0;
    int32_t kpool = 0;
    int32_t idx_pool_fp8 = 0;
    int32_t rank = 0;
    std::vector<uint8_t> pooled;  // raw pooled payload for all ranks/layers
    size_t pooled_rank_bytes = 0;
    size_t pooled_layer_bytes = 0;
    int nb = 0;
};

bool load_snapshot(const std::string& path, PoolSnapshot* out, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (why) *why = "open failed"; return false; }
    uint8_t aeb1[512];
    f.read(reinterpret_cast<char*>(aeb1), sizeof aeb1);
    if (!f) { if (why) *why = "short AEB1 header"; return false; }
    b70::Aeb1Header ah;
    if (!b70::decode_aeb1_header(aeb1, sizeof aeb1, &ah, why)) return false;
    b70::BaseSnapshotHeader h;
    if (!b70::decode_base_snapshot_header(ah.inner.data(), ah.inner.size(), &h, why)) return false;
    if (h.pos <= 0 || h.max_ctx <= 0 || h.tp <= 0 || h.kpool <= 0 || h.idx_layers <= 0) {
        if (why) *why = "bad inner geometry";
        return false;
    }
    const size_t history_bytes = static_cast<size_t>(h.pos) * sizeof(int32_t);
    const size_t pooled_off = 512u + history_bytes + h.running_bytes + h.kv_bytes;
    if (h.pooled_bytes == 0 || static_cast<size_t>(ah.payload_bytes) <
                                   history_bytes + h.running_bytes + h.kv_bytes + h.pooled_bytes) {
        if (why) *why = "bad payload sizes";
        return false;
    }
    f.seekg(0, std::ios::end);
    const size_t fsize = static_cast<size_t>(f.tellg());
    if (fsize < pooled_off + h.pooled_bytes) { if (why) *why = "truncated payload"; return false; }
    f.seekg(static_cast<std::streamoff>(pooled_off), std::ios::beg);
    std::vector<uint8_t> pooled(h.pooled_bytes);
    f.read(reinterpret_cast<char*>(pooled.data()), static_cast<std::streamsize>(pooled.size()));
    if (!f) { if (why) *why = "read failed"; return false; }

    const int nb = h.pos / h.kpool;
    const size_t layer_bytes = (h.idx_pool_fp8 != 0)
        ? static_cast<size_t>(nb) * (128u + 2u)
        : static_cast<size_t>(nb) * 128u * 2u;
    const size_t rank_bytes = layer_bytes * static_cast<size_t>(h.idx_layers);
    if (pooled.size() != rank_bytes * static_cast<size_t>(h.tp)) {
        if (why) *why = "pooled size mismatch";
        return false;
    }
    out->path = path;
    out->pos = h.pos;
    out->idx_layers = h.idx_layers;
    out->kpool = h.kpool;
    out->idx_pool_fp8 = h.idx_pool_fp8;
    out->rank = h.tp;
    out->pooled = std::move(pooled);
    out->pooled_rank_bytes = rank_bytes;
    out->pooled_layer_bytes = layer_bytes;
    out->nb = nb;
    return true;
}

void extract_keys(const PoolSnapshot& s, int rank, int layer, std::vector<float>* keys) {
    keys->assign(static_cast<size_t>(s.nb) * 128u, 0.0f);
    const uint8_t* base = s.pooled.data() + static_cast<size_t>(rank) * s.pooled_rank_bytes +
                          static_cast<size_t>(layer) * s.pooled_layer_bytes;
    for (int b = 0; b < s.nb; ++b) {
        float* dst = keys->data() + static_cast<size_t>(b) * 128u;
        if (s.idx_pool_fp8 != 0) {
            const uint8_t* q = base + static_cast<size_t>(b) * 128u;
            const uint8_t* sc = base + static_cast<size_t>(s.nb) * 128u + static_cast<size_t>(b) * 2u;
            const uint16_t sb = static_cast<uint16_t>(sc[0]) | (static_cast<uint16_t>(sc[1]) << 8);
            const float scale = cr::f16_bits_to_f32(sb);
            for (int d = 0; d < 128; ++d) dst[d] = b70::e4m3_to_f32(q[d]) * scale;
        } else {
            const uint8_t* src = base + static_cast<size_t>(b) * 256u;
            for (int d = 0; d < 128; ++d) {
                const uint16_t hb = static_cast<uint16_t>(src[2 * d]) | (static_cast<uint16_t>(src[2 * d + 1]) << 8);
                dst[d] = cr::f16_bits_to_f32(hb);
            }
        }
    }
}

std::vector<int> topk_indices(const std::vector<float>& scores, int k) {
    std::vector<int> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    auto better = [&](int a, int b) {
        if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
            return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
        return a < b;
    };
    const int kk = std::min<int>(k, static_cast<int>(idx.size()));
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), better);
    idx.resize(static_cast<size_t>(kk));
    return idx;
}

struct ScoreAccum {
    double topk_overlap = 0.0;
    double rank1 = 0.0;
    double top1_rank = 0.0;
    double rel_l2 = 0.0;
    long n = 0;
};

struct KeyAccum {
    double rel_l2 = 0.0;
    double cos = 0.0;
    double signal = 0.0;
    double noise = 0.0;
};

struct LayerKeyStats {
    long n = 0;
    std::array<double, 128> mean{};
    std::array<double, 128> sq{};
    std::array<double, 128> rot_sq{};
    KeyAccum e4m3, crht0, crhtm;
    double cos_all = 0.0, cos_nope = 0.0, out_pre = 0.0, out_post = 0.0;
};

void add_key_recon(KeyAccum* a, const float* ref, const float* got) {
    double dot = 0.0, nk = 0.0, ng = 0.0, e2 = 0.0;
    for (int d = 0; d < 128; ++d) {
        dot += double(ref[d]) * got[d];
        nk += double(ref[d]) * ref[d];
        ng += double(got[d]) * got[d];
        const double e = double(got[d]) - ref[d];
        e2 += e * e;
    }
    a->rel_l2 += e2;
    a->signal += nk;
    a->noise += e2;
    a->cos += dot / std::sqrt(nk * ng + 1e-30);
}

double median_of(std::array<double, 128> v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (v[63] + v[64]);
}

double sqnr_db(double signal, double noise) {
    if (noise <= 1e-30) return 99.0;
    return 10.0 * std::log10((signal + 1e-30) / noise);
}

void print_score_row(const char* name, const ScoreAccum& a) {
    const double n = static_cast<double>(std::max(1L, a.n));
    std::printf("  %-18s top512=%.4f rank1=%.4f top1_rank=%.2f rel_l2=%.4f\n",
                name, a.topk_overlap / n, a.rank1 / n, a.top1_rank / n, a.rel_l2 / n);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <snapshot.aeb1> [more.aeb1 ...]\n", argv[0]);
        return 2;
    }
    std::vector<PoolSnapshot> snaps;
    for (int i = 1; i < argc; ++i) {
        PoolSnapshot s;
        std::string why;
        if (!load_snapshot(argv[i], &s, &why)) {
            std::fprintf(stderr, "skip %s: %s\n", argv[i], why.c_str());
            continue;
        }
        snaps.push_back(std::move(s));
    }
    if (snaps.empty()) {
        std::fprintf(stderr, "no usable snapshots\n");
        return 1;
    }
    int max_layers = 0;
    long total_tokens = 0;
    int min_nb = 1 << 30, max_nb = 0;
    for (const auto& s : snaps) {
        max_layers = std::max(max_layers, static_cast<int>(s.idx_layers));
        total_tokens += s.pos;
        min_nb = std::min(min_nb, s.nb);
        max_nb = std::max(max_nb, s.nb);
    }
    std::printf("snapshots=%zu tokens=%ld layers=%d ranks=%d blocks/group=[%d..%d] kpool=%d\n",
                snaps.size(), total_tokens, max_layers, snaps[0].rank, min_nb, max_nb, snaps[0].kpool);

    float signs[128];
    cr::make_signs(signs);
    constexpr int kHeads = 4;
    constexpr int kTopK = 512;
    const int n_rand_q = 8;
    const int n_key_q = 8;

    std::vector<LayerKeyStats> layer_stats(static_cast<size_t>(max_layers));
    // Aggregate score metrics per query family and codec mode.
    ScoreAccum rand_e4m3, rand_crht0, rand_crhtm, rand_scalar;
    ScoreAccum key_e4m3, key_crht0, key_crhtm, key_scalar;

    for (size_t si = 0; si < snaps.size(); ++si) {
        const PoolSnapshot& s = snaps[si];
        for (int rank = 0; rank < s.rank; ++rank) {
            for (int layer = 0; layer < s.idx_layers; ++layer) {
                std::vector<float> K;
                extract_keys(s, rank, layer, &K);
                const int nb = s.nb;
                LayerKeyStats& L = layer_stats[static_cast<size_t>(layer)];

                // Per-layer mean (oracle centering mu) over the evaluated pooled blocks.
                std::array<float, 128> mu{};
                for (int b = 0; b < nb; ++b) {
                    const float* k = K.data() + static_cast<size_t>(b) * 128u;
                    for (int d = 0; d < 128; ++d) mu[d] += k[d];
                }
                for (int d = 0; d < 128; ++d) mu[d] /= static_cast<float>(nb);

                std::vector<uint8_t> e4q(static_cast<size_t>(nb) * 128u);
                std::vector<uint16_t> e4s(static_cast<size_t>(nb));
                std::vector<uint8_t> cr0(static_cast<size_t>(nb) * 32u);
                std::vector<uint16_t> rms0(static_cast<size_t>(nb));
                std::vector<uint8_t> crm(static_cast<size_t>(nb) * 32u);
                std::vector<uint16_t> rmsm(static_cast<size_t>(nb));
                std::vector<float> K_e4(static_cast<size_t>(nb) * 128u);
                std::vector<float> K0(static_cast<size_t>(nb) * 128u);
                std::vector<float> Km(static_cast<size_t>(nb) * 128u);

                for (int b = 0; b < nb; ++b) {
                    const float* k = K.data() + static_cast<size_t>(b) * 128u;
                    float* ke = K_e4.data() + static_cast<size_t>(b) * 128u;
                    float* k0 = K0.data() + static_cast<size_t>(b) * 128u;
                    float* km = Km.data() + static_cast<size_t>(b) * 128u;
                    float amax = 0.0f;
                    for (int d = 0; d < 128; ++d) amax = std::max(amax, std::fabs(k[d]));
                    const float escale = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
                    const float einv = 1.0f / escale;
                    for (int d = 0; d < 128; ++d) {
                        const uint8_t code = b70::e4m3_encode(k[d] * einv);
                        e4q[static_cast<size_t>(b) * 128u + d] = code;
                        ke[d] = b70::e4m3_to_f32(code) * escale;
                    }
                    e4s[static_cast<size_t>(b)] = cr::f32_to_f16_bits(escale);
                    cr::encode_key(k, nullptr, signs, cr0.data() + static_cast<size_t>(b) * 32u,
                                   &rms0[static_cast<size_t>(b)]);
                    cr::encode_key(k, mu.data(), signs, crm.data() + static_cast<size_t>(b) * 32u,
                                   &rmsm[static_cast<size_t>(b)]);
                    cr::decode_key(cr0.data() + static_cast<size_t>(b) * 32u, rms0[static_cast<size_t>(b)],
                                   signs, nullptr, k0);
                    cr::decode_key(crm.data() + static_cast<size_t>(b) * 32u, rmsm[static_cast<size_t>(b)],
                                   signs, mu.data(), km);

                    add_key_recon(&L.e4m3, k, ke);
                    add_key_recon(&L.crht0, k, k0);
                    add_key_recon(&L.crhtm, k, km);

                    // Key anisotropy and dim-RMS outlier ratio before/after the centered RHT.
                    float rot[128];
                    for (int d = 0; d < 128; ++d) {
                        L.mean[d] += k[d];
                        L.sq[d] += double(k[d]) * k[d];
                        rot[d] = (k[d] - mu[d]) * signs[d];
                    }
                    cr::fwht128(rot);
                    for (int d = 0; d < 128; ++d) L.rot_sq[d] += double(rot[d]) * rot[d];
                    ++L.n;
                }
                for (int d = 0; d < 128; ++d) L.mean[d] /= static_cast<double>(L.n);

                // Query evaluation: Gaussian and perturbed-key queries.
                std::mt19937 rng(0xC0FFEEu + static_cast<uint32_t>(si * 131 + rank * 17 + layer));
                std::normal_distribution<float> nd(0.0f, 1.0f);
                auto eval_queries = [&](bool key_like, int nq, ScoreAccum* a_e4, ScoreAccum* a_c0,
                                        ScoreAccum* a_cm, ScoreAccum* a_sc) {
                    for (int qi = 0; qi < nq; ++qi) {
                        float q[kHeads][128];
                        if (key_like) {
                            const int t = static_cast<int>(rng() % static_cast<uint32_t>(nb));
                            const float* kt = K.data() + static_cast<size_t>(t) * 128u;
                            for (int h = 0; h < kHeads; ++h)
                                for (int d = 0; d < 128; ++d) q[h][d] = kt[d] + 0.5f * nd(rng);
                        } else {
                            for (int h = 0; h < kHeads; ++h)
                                for (int d = 0; d < 128; ++d) q[h][d] = nd(rng);
                        }
                        cr::PreparedQuery pq0{}, pqm{};
                        cr::prepare_query(q, nullptr, signs, &pq0);
                        cr::prepare_query(q, mu.data(), signs, &pqm);

                        std::vector<float> s_ref(static_cast<size_t>(nb));
                        std::vector<float> s_e4(static_cast<size_t>(nb));
                        std::vector<float> s_c0(static_cast<size_t>(nb));
                        std::vector<float> s_cm(static_cast<size_t>(nb));
                        for (int b = 0; b < nb; ++b) {
                            const float* k = K.data() + static_cast<size_t>(b) * 128u;
                            const float* ke = K_e4.data() + static_cast<size_t>(b) * 128u;
                            s_ref[static_cast<size_t>(b)] = cr::exact_score(q, k);
                            // E4M3 baseline keeps the FP32 query and dequantizes the E4M3 key.
                            float tot = 0.0f;
                            for (int h = 0; h < kHeads; ++h) {
                                float dot = 0.0f;
                                for (int d = 0; d < 128; ++d) dot += q[h][d] * ke[d];
                                if (dot > 0.0f) tot += dot;
                            }
                            s_e4[static_cast<size_t>(b)] = tot * cr::kInvSqrtD;
                            s_c0[static_cast<size_t>(b)] = cr::score_block(
                                pq0, cr0.data() + static_cast<size_t>(b) * 32u, rms0[static_cast<size_t>(b)]);
                            s_cm[static_cast<size_t>(b)] = cr::score_block(
                                pqm, crm.data() + static_cast<size_t>(b) * 32u, rmsm[static_cast<size_t>(b)]);
                        }
                        const std::vector<int> ref_top = topk_indices(s_ref, kTopK);
                        const float ref_best = s_ref[static_cast<size_t>(ref_top[0])];
                        auto score_mode = [&](const std::vector<float>& got, ScoreAccum* acc) {
                            const std::vector<int> top = topk_indices(got, kTopK);
                            std::vector<uint8_t> mark(static_cast<size_t>(nb), 0);
                            for (int b : top) mark[static_cast<size_t>(b)] = 1;
                            long overlap = 0;
                            for (int b : ref_top) overlap += mark[static_cast<size_t>(b)];
                            const int got_best = top[0];
                            long rank = 1;
                            const float gb = got[static_cast<size_t>(got_best)];
                            for (int b = 0; b < nb; ++b) {
                                if (b != ref_top[0] && got[static_cast<size_t>(b)] > ref_best) ++rank;
                            }
                            (void)gb;
                            double e2 = 0.0, r2 = 0.0;
                            for (int b = 0; b < nb; ++b) {
                                const double dd = double(got[static_cast<size_t>(b)]) -
                                                  double(s_ref[static_cast<size_t>(b)]);
                                e2 += dd * dd;
                                r2 += double(s_ref[static_cast<size_t>(b)]) * s_ref[static_cast<size_t>(b)];
                            }
                            acc->topk_overlap += double(overlap) / double(ref_top.size());
                            acc->rank1 += (got_best == ref_top[0]) ? 1.0 : 0.0;
                            acc->top1_rank += double(rank);
                            acc->rel_l2 += std::sqrt(e2 / (r2 + 1e-30));
                            ++acc->n;
                        };
                        // Scalar F16 control is the exact reference itself (sanity).
                        ScoreAccum* ae = key_like ? &key_e4m3 : &rand_e4m3;
                        ScoreAccum* ac0 = key_like ? &key_crht0 : &rand_crht0;
                        ScoreAccum* acm = key_like ? &key_crhtm : &rand_crhtm;
                        ScoreAccum* asc = key_like ? &key_scalar : &rand_scalar;
                        score_mode(s_e4, ae);
                        score_mode(s_c0, ac0);
                        score_mode(s_cm, acm);
                        score_mode(s_ref, asc);
                    }
                };
                eval_queries(false, n_rand_q, &rand_e4m3, &rand_crht0, &rand_crhtm, &rand_scalar);
                eval_queries(true, n_key_q, &key_e4m3, &key_crht0, &key_crhtm, &key_scalar);
            }
        }
    }

    std::printf("\nper-layer pooled-key stats (aggregated over snapshots/ranks):\n");
    std::printf("layer  cos_all cos_nope out_pre out_post | e4m3_cos e4m3_sqnr | crht_cos crht_sqnr | crhtm_cos crhtm_sqnr | relL2 e4/crht0/crhtm\n");
    for (int l = 0; l < max_layers; ++l) {
        LayerKeyStats& L = layer_stats[static_cast<size_t>(l)];
        if (L.n == 0) continue;
        std::array<double, 128> rms{}, rrot{};
        double mean_sq = 0.0, mean_sq_nope = 0.0, mean_norm = 0.0;
        for (int d = 0; d < 128; ++d) {
            rms[d] = std::sqrt(L.sq[d] / static_cast<double>(L.n));
            rrot[d] = std::sqrt(L.rot_sq[d] / static_cast<double>(L.n));
            mean_sq += L.mean[d] * L.mean[d];
            mean_norm += L.sq[d] / static_cast<double>(L.n);
            if (d >= 64) mean_sq_nope += L.mean[d] * L.mean[d];
        }
        // cos_all: ||mean||^2 / mean(||k||^2); cos_nope uses dims 64..127 only.
        double norm_nope = 0.0;
        for (int d = 64; d < 128; ++d) norm_nope += L.sq[d] / static_cast<double>(L.n);
        L.cos_all = mean_sq / (mean_norm + 1e-30);
        L.cos_nope = mean_sq_nope / (norm_nope + 1e-30);
        L.out_pre = (*std::max_element(rms.begin(), rms.end())) / (median_of(rms) + 1e-30);
        L.out_post = (*std::max_element(rrot.begin(), rrot.end())) / (median_of(rrot) + 1e-30);
        auto avg_cos = [&](const KeyAccum& a) { return a.cos / static_cast<double>(std::max(1L, L.n)); };
        auto rel = [&](const KeyAccum& a) { return std::sqrt(a.rel_l2 / (a.signal + 1e-30)); };
        std::printf("%5d  %.4f   %.4f    %.2f    %.2f   |  %.4f   %6.2f  |  %.4f   %6.2f  |  %.4f   %6.2f   | %.4f/%.4f/%.4f\n",
                    l, L.cos_all, L.cos_nope, L.out_pre, L.out_post,
                    avg_cos(L.e4m3), sqnr_db(L.e4m3.signal, L.e4m3.noise),
                    avg_cos(L.crht0), sqnr_db(L.crht0.signal, L.crht0.noise),
                    avg_cos(L.crhtm), sqnr_db(L.crhtm.signal, L.crhtm.noise),
                    rel(L.e4m3), rel(L.crht0), rel(L.crhtm));
    }

    std::printf("\nscore/top-k vs exact F16 pool (top-512 blocks = 2048 tokens, 4 QSA heads):\n");
    std::printf("Gaussian queries (n=%ld):\n", rand_e4m3.n);
    print_score_row("E4M3+FP32 Q", rand_e4m3);
    print_score_row("CRHT2b mu=0", rand_crht0);
    print_score_row("CRHT2b mu=mean", rand_crhtm);
    print_score_row("exact F16 control", rand_scalar);
    std::printf("perturbed-key queries (n=%ld, sigma=0.5):\n", key_e4m3.n);
    print_score_row("E4M3+FP32 Q", key_e4m3);
    print_score_row("CRHT2b mu=0", key_crht0);
    print_score_row("CRHT2b mu=mean", key_crhtm);
    print_score_row("exact F16 control", key_scalar);
    std::printf("\npool bytes/group: F16=256 E4M3=130 CRHT2b=34 (7.53x vs F16, 3.82x vs E4M3)\n");
    return 0;
}
