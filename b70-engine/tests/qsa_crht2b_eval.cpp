// qsa_crht2b_eval.cpp — offline host evaluation of the opt-in C-RHT-2b QSA indexer pool
// against the F16 and E4M3 pools using real pooled-key base snapshots (AEB1, F16 pool).
//
// Build (no SYCL, host only):
//   g++ -std=c++20 -O2 -I shared b70-engine/tests/qsa_crht2b_eval.cpp -o /tmp/qsa_crht2b_eval
// Run:
//   /tmp/qsa_crht2b_eval <snapshot.aeb1> [...] [--queries N]
//
// The snapshots are read-only inputs. Reports:
//   - pooled-key anisotropy (mean pairwise cosine, dim-RMS outlier ratio before/after RHT)
//   - key reconstruction SQNR/cosine for E4M3 and C-RHT-2b (mu=0 and per-layer mean mu)
//   - asymmetric INT8-query x 2-bit-key top-512 recall/rank1 vs exact F16 scores for
//     Gaussian queries and perturbed-key (needle-like target) queries.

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

struct Snapshot {
    int32_t pos = 0, tp = 0, idx_layers = 0, kpool = 0, idx_pool_tag = 0;
    int nb = 0;
    std::vector<uint8_t> pooled;  // rank 0 pooled payload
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
    out->idx_pool_tag = h.idx_pool_fp8; out->nb = nb;
    out->pooled.resize(rank_bytes);
    f.read(reinterpret_cast<char*>(out->pooled.data()), static_cast<std::streamsize>(rank_bytes));
    return static_cast<bool>(f);
}

float ld_f16(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof bits);
    return cr::f16_bits_to_f32(bits);
}

struct Metrics {
    double top512 = 0.0, rank1 = 0.0, rel_l2 = 0.0, top1_rank = 0.0;
};

std::vector<int32_t> top_k_indices(const std::vector<float>& s, int k) {
    std::vector<int32_t> idx(s.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        if (s[static_cast<size_t>(a)] != s[static_cast<size_t>(b)])
            return s[static_cast<size_t>(a)] > s[static_cast<size_t>(b)];
        return a < b;
    });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

float dot128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> paths;
    int queries_per_layer = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--queries" && i + 1 < argc) { queries_per_layer = std::max(1, std::atoi(argv[++i])); continue; }
        paths.push_back(a);
    }
    if (paths.empty()) {
        std::fprintf(stderr, "usage: %s <snapshot.aeb1> [...] [--queries N]\n", argv[0]);
        return 2;
    }

    const auto signs_arr = cr::signs();
    const float* signs = signs_arr.data();
    std::mt19937 rng(0x106C0DEu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    int n_snap = 0;
    long n_layers = 0, n_blocks = 0, n_gauss = 0, n_pert = 0;
    double sum_cos_all = 0.0, sum_cos_nope = 0.0;
    double sum_out_pre = 0.0, sum_out_post = 0.0;
    double sum_e4m3_sqnr = 0.0, sum_e4m3_cos = 0.0, sum_crht_sqnr = 0.0, sum_crht_cos = 0.0;
    double sum_crhtm_sqnr = 0.0, sum_crhtm_cos = 0.0;
    Metrics gauss_e4, gauss_crht, gauss_crhtm, pert_e4, pert_crht, pert_crhtm;
    long pert_e4_top1 = 0, pert_crht_top1 = 0, pert_crhtm_top1 = 0, pert_n = 0;

    auto add_metrics = [](Metrics& acc, const std::vector<float>& exact, const std::vector<float>& approx) {
        const int n = static_cast<int>(exact.size());
        const int k = std::min(512, n);
        const auto te = top_k_indices(exact, k);
        const auto ta = top_k_indices(approx, k);
        std::vector<uint8_t> in_e(static_cast<size_t>(n), 0);
        for (int32_t b : te) in_e[static_cast<size_t>(b)] = 1;
        int hit = 0;
        for (int32_t b : ta) hit += in_e[static_cast<size_t>(b)];
        acc.top512 += static_cast<double>(hit) / static_cast<double>(k);
        acc.rank1 += (te[0] == ta[0]) ? 1.0 : 0.0;
        // Rank of the exact top-1 block in the approximate ordering.
        int rank = 1;
        const float t1 = approx[static_cast<size_t>(te[0])];
        for (int b = 0; b < n; ++b) if (approx[static_cast<size_t>(b)] > t1) ++rank;
        acc.top1_rank += static_cast<double>(rank);
        double d2 = 0.0, r2 = 0.0;
        for (int b = 0; b < n; ++b) {
            const double d = double(exact[static_cast<size_t>(b)]) - double(approx[static_cast<size_t>(b)]);
            d2 += d * d;
            r2 += double(exact[static_cast<size_t>(b)]) * exact[static_cast<size_t>(b)];
        }
        acc.rel_l2 += std::sqrt(d2 / (r2 + 1e-30));
    };

    for (const std::string& path : paths) {
        Snapshot snap;
        std::string why;
        if (!load_snapshot(path, &snap, &why)) {
            std::fprintf(stderr, "skip snapshot: %s\n", why.c_str());
            continue;
        }
        ++n_snap;
        const size_t layer_bytes = static_cast<size_t>(snap.nb) * 128u * 2u;
        for (int layer = 0; layer < snap.idx_layers; ++layer) {
            ++n_layers;
            n_blocks += snap.nb;
            const uint8_t* raw = snap.pooled.data() + static_cast<size_t>(layer) * layer_bytes;
            std::vector<float> keys(static_cast<size_t>(snap.nb) * 128u);
            for (int b = 0; b < snap.nb; ++b)
                for (int d = 0; d < 128; ++d)
                    keys[static_cast<size_t>(b) * 128 + d] = ld_f16(raw + (static_cast<size_t>(b) * 128 + d) * 2);

            // Per-layer centering mean for the mu=mean comparison arm.
            std::array<float, 128> mu_mean{};
            for (int b = 0; b < snap.nb; ++b)
                for (int d = 0; d < 128; ++d) mu_mean[d] += keys[static_cast<size_t>(b) * 128 + d];
            for (float& v : mu_mean) v /= static_cast<float>(snap.nb);
            std::array<float, 128> mu_zero{};

            // Anisotropy + dim-RMS outlier ratio before/after RHT.
            double cos_sum = 0.0, cos_nope = 0.0, out_pre = 0.0, out_post = 0.0;
            const int npair = 64;
            for (int i = 0; i < npair; ++i) {
                const int a = static_cast<int>(rng() % static_cast<uint32_t>(snap.nb));
                const int b = static_cast<int>(rng() % static_cast<uint32_t>(snap.nb));
                const float* ka = keys.data() + static_cast<size_t>(a) * 128;
                const float* kb = keys.data() + static_cast<size_t>(b) * 128;
                const float denom = std::sqrt(dot128(ka, ka) * dot128(kb, kb)) + 1e-30f;
                cos_sum += dot128(ka, kb) / denom;
                cos_nope += dot128(ka + 64, kb + 64) / (std::sqrt(dot128(ka + 64, ka + 64) *
                                                                dot128(kb + 64, kb + 64)) + 1e-30f);
            }
            std::array<double, 128> rms_pre{};
            for (int b = 0; b < snap.nb; ++b) {
                const float* k = keys.data() + static_cast<size_t>(b) * 128;
                for (int d = 0; d < 128; ++d) rms_pre[d] += double(k[d] * k[d]);
            }
            auto outlier_ratio = [](const std::array<double, 128>& e) {
                double mn = 1e300, mx = 0.0;
                for (int d = 0; d < 128; ++d) {
                    const double v = std::sqrt(e[d] / 128.0 + 1e-30);
                    mn = std::min(mn, v); mx = std::max(mx, v);
                }
                return mx / std::max(mn, 1e-12);
            };
            out_pre = outlier_ratio(rms_pre);
            // Recompute post-RHT dimension RMS over blocks (FWHT mixes lanes).
            std::array<double, 128> post{};
            for (int b = 0; b < snap.nb; ++b) {
                float kr[128];
                const float* k = keys.data() + static_cast<size_t>(b) * 128;
                for (int d = 0; d < 128; ++d) kr[d] = k[d] * signs[d];
                cr::fwht128(kr);
                for (int d = 0; d < 128; ++d) post[d] += double(kr[d] * kr[d]);
            }
            out_post = outlier_ratio(post);
            sum_cos_all += cos_sum / npair;
            sum_cos_nope += cos_nope / npair;
            sum_out_pre += out_pre;
            sum_out_post += out_post;

            // Key reconstruction error: E4M3 and C-RHT-2b (mu=0 / mean-centered).
            std::vector<uint8_t> e4(static_cast<size_t>(snap.nb) * 128u);
            std::vector<float> e4_scale(static_cast<size_t>(snap.nb));
            std::vector<uint8_t> cc0(static_cast<size_t>(snap.nb) * 32u), ccm(static_cast<size_t>(snap.nb) * 32u);
            std::vector<uint16_t> rms0(static_cast<size_t>(snap.nb)), rmsm(static_cast<size_t>(snap.nb));
            std::vector<float> recon(128);
            double sig2 = 0.0, err4 = 0.0, err0 = 0.0, errm = 0.0, dot4 = 0.0, dot0 = 0.0, dotm = 0.0, normk = 0.0;
            for (int b = 0; b < snap.nb; ++b) {
                const float* k = keys.data() + static_cast<size_t>(b) * 128;
                float amax = 0.0f, nk = 0.0f;
                for (int d = 0; d < 128; ++d) { amax = std::max(amax, std::fabs(k[d])); nk += k[d] * k[d]; }
                const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
                e4_scale[static_cast<size_t>(b)] = sc;
                normk += nk;
                for (int d = 0; d < 128; ++d) {
                    const float v = k[d];
                    const uint8_t c = b70::e4m3_encode(v / sc);
                    e4[static_cast<size_t>(b) * 128 + d] = c;
                    const float r = b70::e4m3_to_f32(c) * sc;
                    err4 += double(v - r) * (v - r);
                    dot4 += double(v) * r;
                }
                cr::encode_key(k, mu_zero.data(), signs, &cc0[static_cast<size_t>(b) * 32], &rms0[static_cast<size_t>(b)]);
                cr::encode_key(k, mu_mean.data(), signs, &ccm[static_cast<size_t>(b) * 32], &rmsm[static_cast<size_t>(b)]);
                cr::decode_key(&cc0[static_cast<size_t>(b) * 32], rms0[static_cast<size_t>(b)], mu_zero.data(), signs, recon.data());
                for (int d = 0; d < 128; ++d) {
                    err0 += double(k[d] - recon[d]) * (k[d] - recon[d]);
                    dot0 += double(k[d]) * recon[d];
                }
                cr::decode_key(&ccm[static_cast<size_t>(b) * 32], rmsm[static_cast<size_t>(b)], mu_mean.data(), signs, recon.data());
                for (int d = 0; d < 128; ++d) {
                    errm += double(k[d] - recon[d]) * (k[d] - recon[d]);
                    dotm += double(k[d]) * recon[d];
                }
            }
            sig2 = normk;
            auto sqnr = [](double sig, double err) { return 10.0 * std::log10(sig / std::max(err, 1e-30)); };
            sum_e4m3_sqnr += sqnr(sig2, err4);
            sum_e4m3_cos += dot4 / std::max(sig2, 1e-30);
            sum_crht_sqnr += sqnr(sig2, err0);
            sum_crht_cos += dot0 / std::max(sig2, 1e-30);
            sum_crhtm_sqnr += sqnr(sig2, errm);
            sum_crhtm_cos += dotm / std::max(sig2, 1e-30);

            // Score/top-k recall on Gaussian and perturbed-key queries.
            for (int qi = 0; qi < 2 * queries_per_layer; ++qi) {
                const bool pert = qi >= queries_per_layer;
                int target = static_cast<int>(rng() % static_cast<uint32_t>(snap.nb));
                std::vector<float> q(4 * 128);
                if (pert) {
                    const float* kt = keys.data() + static_cast<size_t>(target) * 128;
                    for (int h = 0; h < 4; ++h)
                        for (int d = 0; d < 128; ++d) q[h * 128 + d] = kt[d] + 0.5f * nd(rng);
                } else {
                    for (float& v : q) v = nd(rng) * 0.2f;
                }
                std::vector<float> s_exact(static_cast<size_t>(snap.nb)), s_e4(static_cast<size_t>(snap.nb));
                std::vector<float> s_c0(static_cast<size_t>(snap.nb)), s_cm(static_cast<size_t>(snap.nb));
                int8_t q0[4 * 128], qm[4 * 128];
                float qsc0[4], qb0[4], qscm[4], qbm[4];
                cr::prepare_query(q.data(), mu_zero.data(), signs, q0, qsc0, qb0);
                cr::prepare_query(q.data(), mu_mean.data(), signs, qm, qscm, qbm);
                for (int b = 0; b < snap.nb; ++b) {
                    const float* k = keys.data() + static_cast<size_t>(b) * 128;
                    float se = 0.0f, s4 = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        const float* qh = q.data() + h * 128;
                        se += std::max(0.0f, dot128(qh, k));
                        const uint8_t* e4r = e4.data() + static_cast<size_t>(b) * 128;
                        float acc = 0.0f;
                        for (int d = 0; d < 128; ++d)
                            acc += qh[d] * (b70::e4m3_to_f32(e4r[d]) * e4_scale[static_cast<size_t>(b)]);
                        s4 += std::max(0.0f, acc);
                    }
                    const float inv = cr::kInvSqrtD;
                    s_exact[static_cast<size_t>(b)] = se * inv;
                    s_e4[static_cast<size_t>(b)] = s4 * inv;
                    s_c0[static_cast<size_t>(b)] = cr::score_group(q0, qsc0, qb0,
                                                                   &cc0[static_cast<size_t>(b) * 32], rms0[static_cast<size_t>(b)]);
                    s_cm[static_cast<size_t>(b)] = cr::score_group(qm, qscm, qbm,
                                                                   &ccm[static_cast<size_t>(b) * 32], rmsm[static_cast<size_t>(b)]);
                }
                if (!pert) {
                    ++n_gauss;
                    add_metrics(gauss_e4, s_exact, s_e4);
                    add_metrics(gauss_crht, s_exact, s_c0);
                    add_metrics(gauss_crhtm, s_exact, s_cm);
                } else {
                    ++n_pert;
                    add_metrics(pert_e4, s_exact, s_e4);
                    add_metrics(pert_crht, s_exact, s_c0);
                    add_metrics(pert_crhtm, s_exact, s_cm);
                    auto top1_is = [&](const std::vector<float>& s) {
                        int64_t best = 0;
                        for (int b = 1; b < snap.nb; ++b)
                            if (s[static_cast<size_t>(b)] > s[static_cast<size_t>(best)]) best = b;
                        return best == target;
                    };
                    pert_e4_top1 += top1_is(s_e4);
                    pert_crht_top1 += top1_is(s_c0);
                    pert_crhtm_top1 += top1_is(s_cm);
                }
            }
        }
    }
    if (n_snap == 0) { std::fprintf(stderr, "no usable F16-pool snapshots\n"); return 1; }

    auto show = [&](const char* name, const Metrics& m, long nq) {
        std::printf("  %-18s top512=%.4f rank1=%.4f top1_rank=%.2f rel_l2=%.4f\n",
                    name, m.top512 / nq, m.rank1 / nq, m.top1_rank / nq, m.rel_l2 / nq);
    };
    const double nl = static_cast<double>(n_layers);
    std::printf("snapshots=%d layers=%ld blocks=%ld gaussian_queries=%ld perturbed_queries=%ld "
                "(rank0 pooled keys)\n", n_snap, n_layers, n_blocks, n_gauss, n_pert);
    std::printf("key anisotropy: cos_all=%.4f cos_nope(dim64..127)=%.4f dimRMS_outlier(max/min) pre=%.2f post=%.2f\n",
                sum_cos_all / nl, sum_cos_nope / nl, sum_out_pre / nl, sum_out_post / nl);
    std::printf("key reconstruction (vs F16 pool):\n");
    std::printf("  E4M3      SQNR=%.2f dB cos=%.4f\n",
                sum_e4m3_sqnr / nl, sum_e4m3_cos / nl);
    std::printf("  C-RHT-2b  SQNR=%.2f dB cos=%.4f\n", sum_crht_sqnr / nl, sum_crht_cos / nl);
    std::printf("  C-RHT-2b(mu=mean) SQNR=%.2f dB cos=%.4f\n", sum_crhtm_sqnr / nl, sum_crhtm_cos / nl);
    std::printf("Gaussian queries:\n");
    show("E4M3+FP32 Q", gauss_e4, n_gauss);
    show("CRHT2b mu=0", gauss_crht, n_gauss);
    show("CRHT2b mu=mean", gauss_crhtm, n_gauss);
    std::printf("Perturbed-key queries (sigma=0.5, needle-like):\n");
    show("E4M3+FP32 Q", pert_e4, n_pert);
    show("CRHT2b mu=0", pert_crht, n_pert);
    show("CRHT2b mu=mean", pert_crhtm, n_pert);
    std::printf("  target top1 accuracy: E4M3=%.4f CRHT2b(mu=0)=%.4f CRHT2b(mu=mean)=%.4f (n=%ld)\n",
                double(pert_e4_top1) / std::max(1L, n_pert), double(pert_crht_top1) / std::max(1L, n_pert),
                double(pert_crhtm_top1) / std::max(1L, n_pert), n_pert);
    std::printf("pool bytes/group: F16=256 E4M3=130 C-RHT-2b=34 (7.53x vs F16, 3.82x vs E4M3)\n");
    return 0;
}
