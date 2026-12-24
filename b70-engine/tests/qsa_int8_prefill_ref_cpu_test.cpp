// qsa_int8_prefill_ref_cpu_test.cpp — host-only scalar reference for the INT8 XMX QSA sparse
// prefill attention math versus the current FP16-dequant QSA path (issue #183, epic #101).
//
// Geometry: production TP=2 rank-local QSA (H=8, KV=1, head_dim=256, kpool=4,
// n_top_pool=512, M=2001 rows, q8_0 KV layout) with shared/random top-k, lognormal and
// 40x outlier scales, negative v_sc, dense/sparse tails, masked blocks and non-finite queries.
// No GPU, no SYCL; plain C++20.
//
// Build: g++ -std=c++20 -O3 -pthread b70-engine/tests/qsa_int8_prefill_ref_cpu_test.cpp -o /tmp/qsa_i8_ref
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr int kHD = 256;
constexpr int kH = 8;
constexpr int kKV = 1;
constexpr int kPool = 4;
constexpr int kTopPool = 512;
constexpr int kRows = 2001;
constexpr float kScale = 0.0625f;          // 1/sqrt(256)
constexpr float kQ15 = 32512.0f;           // 127 * 256
constexpr float kMagic = 12582912.0f;      // 1.5 * 2^23
constexpr float kLow = -std::numeric_limits<float>::max();

inline float h16(float x) {
    return static_cast<float>(static_cast<_Float16>(x));
}

struct CaseData {
    int M;
    int pos0;
    int max_seq;
    std::vector<int8_t> k, v;          // [max_seq][256]
    std::vector<float> ksc, vsc;       // [max_seq][8], already half-rounded
    std::vector<float> Q;              // [M][8][256]
    std::vector<int32_t> tb;           // [M][512]
    std::vector<uint8_t> bad_head;     // [M][8] 1 when Q contains NaN/Inf
};

struct ScaleMode {
    bool lognormal = false;
    bool outlier40 = false;
    bool neg_vsc = false;
    bool mixed_sign = false;
};

CaseData make_data(int M, int pos0, bool shared_topk, ScaleMode sm, uint64_t seed,
                   bool poison_queries = false) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8d(-64, 63);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    CaseData d;
    d.M = M;
    d.pos0 = pos0;
    d.max_seq = pos0 + M + 8;
    d.k.resize(static_cast<size_t>(d.max_seq) * kHD);
    d.v.resize(d.k.size());
    for (auto& x : d.k) x = static_cast<int8_t>(i8d(rng));
    for (auto& x : d.v) x = static_cast<int8_t>(i8d(rng));
    d.ksc.resize(static_cast<size_t>(d.max_seq) * (kHD / 32));
    d.vsc.resize(d.ksc.size());
    for (size_t i = 0; i < d.ksc.size(); ++i) {
        float ks = 0.02f + 0.04f * std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        float vs = 0.02f + 0.04f * std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        if (sm.lognormal) {
            ks = 0.03f * std::exp(0.9f * nd(rng));
            vs = 0.03f * std::exp(0.9f * nd(rng));
        }
        if (sm.outlier40) {
            if ((rng() % 23) == 0) ks *= 40.0f;
            if ((rng() % 29) == 0) vs *= 40.0f;
        }
        if (sm.neg_vsc) vs = -vs;
        else if (sm.mixed_sign && (rng() & 1)) vs = -vs;
        d.ksc[i] = h16(ks);
        d.vsc[i] = h16(vs);
    }
    d.Q.resize(static_cast<size_t>(M) * kH * kHD);
    for (auto& x : d.Q) {
        x = static_cast<float>(uni(rng));
        if (sm.lognormal) {
            const float mag = std::exp(0.8f * nd(rng));
            x = (x < 0.0f ? -mag : mag);
        }
    }
    d.bad_head.assign(static_cast<size_t>(M) * kH, 0);
    if (poison_queries && M >= 4) {
        auto set_bad = [&](int m, int h, float val) {
            d.Q[(static_cast<size_t>(m) * kH + h) * kHD + 17] = val;
            d.bad_head[static_cast<size_t>(m) * kH + h] = 1;
        };
        set_bad(0, 0, std::numeric_limits<float>::quiet_NaN());
        set_bad(1, 3, std::numeric_limits<float>::infinity());
        set_bad(2, 7, -std::numeric_limits<float>::infinity());
        set_bad(3, 4, std::numeric_limits<float>::quiet_NaN());
    }
    d.tb.assign(static_cast<size_t>(M) * kTopPool, 0);
    auto pick = [&](int nv) {
        std::vector<int32_t> tbl(2048, -1);
        std::vector<int32_t> out;
        out.reserve(kTopPool);
        while (static_cast<int>(out.size()) < kTopPool) {
            int g = static_cast<int>(rng() % static_cast<uint32_t>(nv));
            int h = g & 2047;
            bool dup = false;
            while (tbl[h] != -1) {
                if (tbl[h] == g) { dup = true; break; }
                h = (h + 1) & 2047;
            }
            if (dup) continue;
            tbl[h] = g;
            out.push_back(g);
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    std::vector<int32_t> common;
    for (int m = 0; m < M; ++m) {
        const int nv = (pos0 + m + 1) / kPool;
        if (nv <= kTopPool) continue;
        if (shared_topk && common.empty()) common = pick(nv);
        const auto sel = shared_topk ? common : pick(nv);
        std::copy(sel.begin(), sel.end(), d.tb.begin() + static_cast<size_t>(m) * kTopPool);
    }
    return d;
}

struct Stats {
    double max_abs = 0.0, mean_abs = 0.0, rel_l2 = 0.0, max_ref = 0.0;
    int bad = 0, nan_n = 0, zero_mismatch = 0;
    size_t n = 0;
};

Stats compare(const std::vector<float>& ref, const std::vector<float>& got, double bad_frac) {
    Stats st;
    st.n = ref.size();
    double sum_d2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++st.nan_n; continue; }
        const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        st.max_abs = std::max(st.max_abs, diff);
        st.mean_abs += diff;
        st.max_ref = std::max(st.max_ref, std::fabs(static_cast<double>(ref[i])));
        sum_d2 += diff * diff;
        sum_r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.mean_abs /= static_cast<double>(std::max<size_t>(1, ref.size()));
    st.rel_l2 = std::sqrt(sum_d2 / (sum_r2 + 1e-12));
    const double bad_thr = bad_frac * std::max(1.0, st.max_ref);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) continue;
        if (std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])) > bad_thr) ++st.bad;
    }
    return st;
}

// Selected keys for one row, in ascending block order plus the partial tail block.
struct RowKeys {
    std::vector<int32_t> key;
    std::vector<uint8_t> valid;
    bool sparse = false;
    int nv = 0, tail = 0, n_sel = 0;
};

RowKeys row_keys(const CaseData& d, int m, bool mask_invalid_tb = false) {
    RowKeys rk;
    const int seq = d.pos0 + m + 1;
    rk.nv = seq / kPool;
    rk.tail = seq % kPool;
    rk.sparse = rk.nv > kTopPool;
    rk.n_sel = rk.sparse ? kTopPool : rk.nv;
    for (int j = 0; j < rk.n_sel; ++j) {
        int blk = rk.sparse ? d.tb[static_cast<size_t>(m) * kTopPool + j] : j;
        if (mask_invalid_tb && (blk < 0 || blk >= rk.nv)) continue;
        for (int t = 0; t < kPool; ++t) {
            rk.key.push_back(blk * kPool + t);
            rk.valid.push_back(1);
        }
    }
    if (rk.tail > 0) {
        for (int t = 0; t < rk.tail; ++t) {
            rk.key.push_back(rk.nv * kPool + t);
            rk.valid.push_back(1);
        }
    }
    return rk;
}

// Current production FP16-dequant QSA path: q8_0 K/V rounded to FP16 (as staged by V2),
// FP16 Q clamped to [-65504, 65504], FP32 score/softmax/PV accumulators with FP16 P.
void qsa_fp16_row(const CaseData& d, int m, const RowKeys& rk, float* out_row) {
    const size_t nk = rk.key.size();
    std::vector<float> qh(static_cast<size_t>(kH) * kHD);
    for (int h = 0; h < kH; ++h) {
        for (int x = 0; x < kHD; ++x) {
            const float v = d.Q[(static_cast<size_t>(m) * kH + h) * kHD + x];
            qh[static_cast<size_t>(h) * kHD + x] = h16(std::clamp(v, -65504.0f, 65504.0f));
        }
    }
    std::vector<float> scores(nk * kH);
    for (size_t ki = 0; ki < nk; ++ki) {
        const int tok = rk.key[ki];
        const int8_t* kp = &d.k[static_cast<size_t>(tok) * kHD];
        const float* ks = &d.ksc[static_cast<size_t>(tok) * (kHD / 32)];
        for (int h = 0; h < kH; ++h) {
            const float* qr = &qh[static_cast<size_t>(h) * kHD];
            float acc = 0.0f;
            for (int x = 0; x < kHD; ++x) {
                const float kf = h16(static_cast<float>(kp[x]) * ks[x >> 5]);
                acc += qr[x] * kf;
            }
            scores[ki * kH + h] = acc * kScale;
        }
    }
    for (int h = 0; h < kH; ++h) {
        float mx = -std::numeric_limits<float>::infinity();
        for (size_t ki = 0; ki < nk; ++ki) mx = std::max(mx, scores[ki * kH + h]);
        float sum = 0.0f;
        std::vector<float> p(nk);
        for (size_t ki = 0; ki < nk; ++ki) {
            const float e = std::exp(scores[ki * kH + h] - mx);
            sum += e;
            p[ki] = h16(e);
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int x = 0; x < kHD; ++x) {
            float acc = 0.0f;
            for (size_t ki = 0; ki < nk; ++ki) {
                const int tok = rk.key[ki];
                const int8_t* vp = &d.v[static_cast<size_t>(tok) * kHD];
                const float* vs = &d.vsc[static_cast<size_t>(tok) * (kHD / 32)];
                const float vf = h16(static_cast<float>(vp[x]) * vs[x >> 5]);
                acc += p[ki] * vf;
            }
            out_row[static_cast<size_t>(h) * kHD + x] = acc * inv;
        }
    }
}

// INT8 XMX sparse-prefill arithmetic: 16-bit Q hi/lo codes against raw int8 K; 16-bit
// weight*v_sc split into signed high/unsigned low byte and two chained INT8 DPAS;
// negative v_sc exact; non-finite query head emits clean zero.
void qsa_int8_row(const CaseData& d, int m, const RowKeys& rk, float* out_row) {
    const int n_blk = rk.n_sel + (rk.tail ? 1 : 0);
    // Per-slice Q codes [slice][head][64], qs [slice][head], dead head.
    std::vector<int8_t> qhi(static_cast<size_t>(4) * kH * 64);
    std::vector<int8_t> qlo(static_cast<size_t>(4) * kH * 64);
    std::vector<float> qs(static_cast<size_t>(4) * kH);
    std::vector<uint8_t> head_dead(kH, 0);
    for (int h = 0; h < kH; ++h) {
        if (d.bad_head[static_cast<size_t>(m) * kH + h]) { head_dead[h] = 1; continue; }
        for (int s = 0; s < 4; ++s) {
            const float* qv = &d.Q[(static_cast<size_t>(m) * kH + h) * kHD + s * 64];
            float mx = 0.0f;
            bool ok = true;
            for (int x = 0; x < 64; ++x) {
                if (!(std::fabs(qv[x]) <= std::numeric_limits<float>::max())) ok = false;
                mx = std::max(mx, std::fabs(qv[x]));
            }
            if (!ok) { head_dead[h] = 1; break; }
            const bool live = mx > 1e-30f;
            qs[static_cast<size_t>(s) * kH + h] = live ? mx * (kScale / kQ15) : 0.0f;
            for (int x = 0; x < 64; ++x) {
                int32_t c = 0;
                if (live) c = static_cast<int32_t>(std::nearbyint(qv[x] * (kQ15 / mx)));
                const int32_t hi = (c + 128) >> 8;
                const int32_t lo = c - (hi << 8);
                qhi[(static_cast<size_t>(s) * kH + h) * 64 + x] = static_cast<int8_t>(hi);
                qlo[(static_cast<size_t>(s) * kH + h) * 64 + x] = static_cast<int8_t>(lo);
            }
        }
    }
    std::vector<float> acc(static_cast<size_t>(kH) * kHD, 0.0f);
    std::vector<float> top(kH, kLow), sum(kH, 0.0f);
    std::vector<float> key_score(32 * kH);
    std::vector<uint8_t> key_valid(32);
    std::vector<uint8_t> key_slot(32);
    std::vector<int32_t> key_tok(32);

    for (int c = 0; c < n_blk; c += 8) {
        // Build the 32-key chunk: 8 pool blocks, then a partial tail block if it lands here.
        for (int q = 0; q < 32; ++q) {
            key_valid[q] = 0;
            key_slot[q] = 0;
            key_tok[q] = -1;
        }
        for (int b = 0; b < 8; ++b) {
            const int pos = c + b;
            if (pos < rk.n_sel) {
                int blk = rk.sparse ? d.tb[static_cast<size_t>(m) * kTopPool + pos] : pos;
                if (blk < 0 || blk >= rk.nv) continue;
                for (int t = 0; t < 4; ++t) {
                    const int q = b * 4 + t;
                    key_valid[q] = 1;
                    key_tok[q] = blk * kPool + t;
                    key_slot[q] = 1;
                }
            } else if (rk.tail > 0 && pos == rk.n_sel) {
                for (int t = 0; t < rk.tail; ++t) {
                    const int q = b * 4 + t;
                    key_valid[q] = 1;
                    key_tok[q] = rk.nv * kPool + t;
                    key_slot[q] = 1;
                }
            }
        }
        // QK for all live heads and valid keys.
        for (int q = 0; q < 32; ++q) {
            for (int h = 0; h < kH; ++h) key_score[q * kH + h] = 0.0f;
        }
        for (int q = 0; q < 32; ++q) {
            if (!key_valid[q]) continue;
            const int tok = key_tok[q];
            const int8_t* kp = &d.k[static_cast<size_t>(tok) * kHD];
            const float* ks = &d.ksc[static_cast<size_t>(tok) * (kHD / 32)];
            for (int h = 0; h < kH; ++h) {
                if (head_dead[h]) continue;
                float total = 0.0f;
                for (int s = 0; s < 4; ++s) {
                    float p_hi = 0.0f, p_lo = 0.0f;
                    for (int b = 0; b < 2; ++b) {
                        int32_t hi_dot = 0, lo_dot = 0;
                        const int d0 = s * 64 + b * 32;
                        const int8_t* qh = &qhi[(static_cast<size_t>(s) * kH + h) * 64 + b * 32];
                        const int8_t* ql = &qlo[(static_cast<size_t>(s) * kH + h) * 64 + b * 32];
                        for (int x = 0; x < 32; ++x) {
                            const int kv = static_cast<int>(kp[d0 + x]);
                            hi_dot += static_cast<int>(qh[x]) * kv;
                            lo_dot += static_cast<int>(ql[x]) * kv;
                        }
                        const float sc = ks[s * 2 + b];
                        p_hi += static_cast<float>(hi_dot) * sc;
                        p_lo += static_cast<float>(lo_dot) * sc;
                    }
                    const float y = (p_hi * 256.0f + p_lo) * qs[static_cast<size_t>(s) * kH + h];
                    total += y;
                }
                key_score[q * kH + h] = total;
            }
        }
        // Softmax: each of 4 logical threads owns 8 keys, normalizes to its own max,
        // then merges maxima/sums across the four threads into the running top/sum.
        float own_max[4][kH], own_sum[4][kH];
        float wq[4][8][kH];   // FP16-rounded exp(score - own_max), 0 for invalid keys
        for (int o = 0; o < 4; ++o) {
            for (int h = 0; h < kH; ++h) {
                if (head_dead[h]) { own_max[o][h] = kLow; own_sum[o][h] = 0.0f; continue; }
                float mx = kLow;
                for (int j = 0; j < 8; ++j) {
                    const int q = o * 8 + j;
                    if (key_valid[q]) mx = std::max(mx, key_score[q * kH + h]);
                }
                float s2 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const int q = o * 8 + j;
                    float e = 0.0f;
                    if (key_valid[q]) {
                        e = std::exp(key_score[q * kH + h] - mx);
                    }
                    s2 += e;
                    wq[o][j][h] = h16(e);
                }
                own_max[o][h] = mx;
                own_sum[o][h] = s2;
            }
        }
        float f[4][kH], keep[kH];
        for (int h = 0; h < kH; ++h) {
            if (head_dead[h]) { keep[h] = 1.0f; continue; }
            float nx = top[h];
            for (int o = 0; o < 4; ++o) nx = std::max(nx, own_max[o][h]);
            keep[h] = std::exp(top[h] - nx);
            sum[h] *= keep[h];
            for (int o = 0; o < 4; ++o) {
                f[o][h] = std::exp(own_max[o][h] - nx);
                sum[h] += f[o][h] * own_sum[o][h];
            }
            top[h] = nx;
        }
        for (int h = 0; h < kH; ++h) {
            for (int x = 0; x < kHD; ++x) acc[static_cast<size_t>(h) * kHD + x] *= keep[h];
        }
        // PV: build weights [head][32 keys], quantize weight * scaled v_sc to 16-bit
        // two's-complement codes, evaluate 256*hi + lo sums per 32-dim block.
        float w8[kH][32];
        for (int h = 0; h < kH; ++h) {
            for (int q = 0; q < 32; ++q) {
                if (head_dead[h]) { w8[h][q] = 0.0f; continue; }
                const int o = q >> 3;
                const int j = q & 7;
                w8[h][q] = wq[o][j][h] * f[o][h];
            }
        }
        for (int s = 0; s < 4; ++s) {
            for (int b = 0; b < 2; ++b) {
                const int blk32 = s * 2 + b;
                float sf[32];
                for (int q = 0; q < 32; ++q) {
                    float sc = 0.0f;
                    if (key_valid[q]) {
                        const int tok = key_tok[q];
                        const float raw = d.vsc[static_cast<size_t>(tok) * (kHD / 32) + blk32];
                        if (std::isfinite(raw) && std::fabs(raw) <= 65504.0f) sc = raw;
                    }
                    sf[q] = sc;
                }
                float smax = 0.0f;
                for (int q = 0; q < 32; ++q) smax = std::max(smax, std::fabs(sf[q]));
                const float scale_sf = smax > 0.0f ? kQ15 / smax : 0.0f;
                const float us = smax * (1.0f / kQ15);
                if (smax == 0.0f) continue;
                int16_t code[kH][32];
                for (int h = 0; h < kH; ++h) {
                    for (int q = 0; q < 32; ++q) {
                        const float sfq = sf[q] * scale_sf;
                        volatile float pv = w8[h][q] * sfq;
                        const float t = static_cast<float>(pv) + kMagic;
                        const uint32_t bits = std::bit_cast<uint32_t>(t);
                        code[h][q] = static_cast<int16_t>(static_cast<uint16_t>(bits & 0xFFFFu));
                    }
                }
                const int d0 = s * 64 + b * 32;
                for (int h = 0; h < kH; ++h) {
                    if (head_dead[h]) continue;
                    for (int x = 0; x < 32; ++x) {
                        int32_t z = 0;
                        for (int q = 0; q < 32; ++q) {
                            if (!key_valid[q]) continue;
                            const int16_t c16 = code[h][q];
                            if (c16 == 0) continue;
                            const int hi = static_cast<int>(static_cast<int8_t>(c16 >> 8));
                            const int lo = static_cast<int>(static_cast<uint8_t>(c16 & 0xFF));
                            const int8_t vv = d.v[static_cast<size_t>(key_tok[q]) * kHD + d0 + x];
                            z += static_cast<int32_t>(vv) * (hi * 256 + lo);
                        }
                        acc[static_cast<size_t>(h) * kHD + d0 + x] += static_cast<float>(z) * us;
                    }
                }
            }
        }
    }
    for (int h = 0; h < kH; ++h) {
        const bool live = !head_dead[h] && sum[h] > 0.0f;
        const float inv = live ? 1.0f / sum[h] : 0.0f;
        for (int x = 0; x < kHD; ++x) {
            out_row[static_cast<size_t>(h) * kHD + x] =
                live ? acc[static_cast<size_t>(h) * kHD + x] * inv : 0.0f;
        }
    }
}

void run_rows(const CaseData& d, const std::vector<int>& rows, bool mask_invalid_tb, bool run_fp16,
              std::vector<float>& out_fp16, std::vector<float>& out_int8) {
    out_fp16.assign(static_cast<size_t>(d.M) * kH * kHD, 0.0f);
    out_int8.assign(out_fp16.size(), 0.0f);
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned nt = std::min<unsigned>(hw, 16u);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&, t]() {
            for (size_t idx = t; idx < rows.size(); idx += nt) {
                const int m = rows[idx];
                const RowKeys rk = row_keys(d, m, mask_invalid_tb);
                if (run_fp16) qsa_fp16_row(d, m, rk, &out_fp16[static_cast<size_t>(m) * kH * kHD]);
                qsa_int8_row(d, m, rk, &out_int8[static_cast<size_t>(m) * kH * kHD]);
            }
        });
    }
    for (auto& x : th) x.join();
}

int failures = 0;

void report(const char* name, const Stats& st, double rel_gate, bool extra_ok = true,
            const char* extra = "") {
    const bool ok = st.nan_n == 0 && st.bad == 0 && st.rel_l2 <= rel_gate && extra_ok;
    std::printf("CASE %-24s n=%zu max_abs=%.4e mean_abs=%.4e rel_l2=%.4e max_ref=%.3f bad=%d nan=%d %s=> %s\n",
                name, st.n, st.max_abs, st.mean_abs, st.rel_l2, st.max_ref, st.bad, st.nan_n,
                extra, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!ok) ++failures;
}

std::vector<int> all_rows(int M) {
    std::vector<int> r(M);
    for (int i = 0; i < M; ++i) r[i] = i;
    return r;
}

std::vector<int> sample_rows(int M) {
    std::vector<int> r;
    for (int i = 0; i < M; i += std::max(1, M / 64)) r.push_back(i);
    if (r.empty() || r.back() != M - 1) r.push_back(M - 1);
    return r;
}

void run_case(const char* name, int M, int pos0, bool shared, ScaleMode sm, uint64_t seed,
              std::vector<int> rows, double rel_gate, double bad_frac, bool mask_invalid_tb = false) {
    CaseData d = make_data(M, pos0, shared, sm, seed);
    std::vector<float> f16, i8;
    run_rows(d, rows, mask_invalid_tb, true, f16, i8);
    const size_t n = static_cast<size_t>(M) * kH * kHD;
    std::vector<float> ref(n), got(n);
    // Only compare rows actually evaluated (sampled rows leave zeros in both, harmless).
    Stats st = compare(f16, i8, bad_frac);
    report(name, st, rel_gate);
}

}  // namespace

int main() {
    const uint64_t base = 0x183c0deULL;
    // Full M=2001 production geometry at 60K, shared and random top-k.
    run_case("normal_shared_60k_M2001", kRows, 60000, true, ScaleMode{}, base + 1,
             all_rows(kRows), 2e-2, 2e-2);
    run_case("normal_random_60k_M2001", kRows, 60000, false, ScaleMode{}, base + 2,
             all_rows(kRows), 2e-2, 2e-2);
    // Lognormal queries/scales and 40x outlier scales (M=2001 geometry, sampled rows).
    {
        ScaleMode lg; lg.lognormal = true;
        run_case("lognormal_shared_60k", kRows, 60000, true, lg, base + 3,
                 sample_rows(kRows), 3e-2, 3e-2);
    }
    {
        ScaleMode out; out.outlier40 = true;
        run_case("outlier40_shared_60k", kRows, 60000, true, out, base + 4,
                 sample_rows(kRows), 6e-2, 6e-2);
        run_case("outlier40_random_60k", kRows, 60000, false, out, base + 5,
                 sample_rows(kRows), 6e-2, 6e-2);
    }
    {
        ScaleMode neg; neg.neg_vsc = true;
        run_case("neg_vsc_shared_60k", kRows, 60000, true, neg, base + 6,
                 sample_rows(kRows), 2e-2, 2e-2);
        ScaleMode mix; mix.mixed_sign = true;
        run_case("mixed_vsc_random_60k", kRows, 60000, false, mix, base + 7,
                 sample_rows(kRows), 2e-2, 2e-2);
    }
    // Dense/sparse boundary and all tail lengths (pos0=2040 crosses nv=512 at row 7).
    run_case("boundary_dense_sparse", 64, 2040, false, ScaleMode{}, base + 8,
             all_rows(64), 2e-2, 2e-2);
    // Masked/future blocks: invalid top_blocks entries (-1, >= nv) must be excluded.
    {
        CaseData d = make_data(32, 60000, false, ScaleMode{}, base + 9);
        for (int m = 0; m < d.M; ++m) {
            const int nv = (d.pos0 + m + 1) / kPool;
            for (int j = 0; j < 12; ++j) {
                d.tb[static_cast<size_t>(m) * kTopPool + j * 37] = (j & 1) ? -1 : nv;
            }
            std::sort(d.tb.begin() + static_cast<size_t>(m) * kTopPool,
                      d.tb.begin() + static_cast<size_t>(m + 1) * kTopPool);
        }
        auto rows = all_rows(d.M);
        std::vector<float> f16, i8;
        run_rows(d, rows, true, true, f16, i8);
        Stats st = compare(f16, i8, 2e-2);
        report("masked_future_blocks", st, 2e-2);
    }
    // Non-finite queries: INT8 path emits clean zero for poisoned heads, finite elsewhere.
    {
        CaseData d = make_data(16, 60000, true, ScaleMode{}, base + 10, true);
        auto rows = all_rows(d.M);
        std::vector<float> f16, i8;
        run_rows(d, rows, false, false, f16, i8);
        bool finite = true, zero_bad = true;
        for (float x : i8) if (!std::isfinite(x)) finite = false;
        for (int m = 0; m < d.M; ++m) {
            for (int h = 0; h < kH; ++h) {
                if (!d.bad_head[static_cast<size_t>(m) * kH + h]) continue;
                for (int x = 0; x < kHD; ++x) {
                    const float v = i8[(static_cast<size_t>(m) * kH + h) * kHD + x];
                    if (v != 0.0f || !std::isfinite(v)) zero_bad = false;
                }
            }
        }
        const bool ok = finite && zero_bad;
        std::printf("CASE %-24s finite=%d zero_bad_heads=%d => %s\n",
                    "nonfinite_queries", finite, zero_bad, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
        if (!ok) {
            double max_nf = 0.0;
            for (float x : i8) if (std::isfinite(x)) max_nf = std::max(max_nf, std::fabs((double)x));
            std::printf("  nonfinite diagnostics max_finite_abs=%.3e\n", max_nf);
        }
    }
    if (failures) {
        std::printf("QSA INT8 PREFILL CPU REFERENCE TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL QSA INT8 PREFILL CPU REFERENCE TESTS PASSED\n");
    return 0;
}
