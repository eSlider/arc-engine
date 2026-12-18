// kv_q4v_quality_gpu_test.cpp — GPU oracle for the q4v rev1 quality upgrade:
//   V FWHT-256 rotation + output unrotation + 4 exact BF16 attention sinks (positions 0..3).
// Compares device rotation/sink capture and attention kernels against a CPU FP32 reference built
// from the same quantised cache + exact BF16 sinks, checks edge positions (queries inside 0..3),
// sparse/dense paths and bit-identical repeated launches (warm-state determinism).
//
// Build (JIT):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -Ishared \
//        b70-engine/tests/kv_q4v_quality_gpu_test.cpp -o /tmp/kv_q4v_quality_gpu_test
#include "device.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures;
}

struct Stats { double max_abs, rel_l2; int nan_n; };
Stats compare_vec(const std::vector<float>& ref, const std::vector<float>& got) {
    Stats st{0.0, 0.0, 0};
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++st.nan_n; continue; }
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        st.max_abs = std::max(st.max_abs, d);
        d2 += d * d;
        r2 += double(ref[i]) * ref[i];
    }
    st.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
    return st;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> to_host_f32(b70::DeviceContext& d, const float* dev, size_t n) {
    std::vector<float> out(n);
    d.q.memcpy(out.data(), dev, n * sizeof(float));
    d.q.wait();
    return out;
}

// CPU attention reference: K/V cache codec matches launch_kv_write_qx<Q8,Q4>; positions 0..3 use
// the exact BF16 sink buffers; all V values (cache + sinks) are rotated, output unrotated.
void cpu_attention(const std::vector<float>& Q,
                   const std::vector<float>& Q_unused,
                   const std::vector<int8_t>& k_cache,
                   const std::vector<sycl::half>& k_sc,
                   const std::vector<int8_t>& v_cache,
                   const std::vector<sycl::half>& v_sc,
                   const std::vector<uint16_t>& k_sink,
                   const std::vector<uint16_t>& v_sink,
                   const int32_t* top_blocks, int kpool, int n_top_pool,
                   int M, int pos0, int n_heads, int n_kv_heads,
                   float scale, std::vector<float>& out) {
    (void)Q_unused;
    constexpr int HD = 256;
    const int kv_dim = n_kv_heads * HD;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = HD / 32;
    const int gqa = n_heads / n_kv_heads;
    out.assign(static_cast<size_t>(M) * n_heads * HD, 0.0f);
    auto k_at = [&](int t, int kvh, int d) -> float {
        if (t < 4) return b70::b70_kv_sink_read(k_sink.data(), 0, t, kvh, n_kv_heads, d);
        const size_t sc = static_cast<size_t>(t) * kv_blks + static_cast<size_t>(kvh) * hd_blks + (d >> 5);
        const float s = static_cast<float>(k_sc[sc]);
        return s * static_cast<float>(k_cache[static_cast<size_t>(t) * kv_dim + kvh * HD + d]);
    };
    auto v_at = [&](int t, int kvh, int d) -> float {
        if (t < 4) return b70::b70_kv_sink_read(v_sink.data(), 0, t, kvh, n_kv_heads, d);
        const size_t row = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(v_cache.data()) +
                             (((row + static_cast<size_t>(d)) >> 5) * 16u);
        const float s = static_cast<float>(v_sc[static_cast<size_t>(t) * kv_blks +
                                                static_cast<size_t>(kvh) * hd_blks + (d >> 5)]);
        return b70::b70_kv_q4_get(blk, d, s);
    };
    for (int m = 0; m < M; ++m) {
        const int p = pos0 + m;
        const int seq_len = p + 1;
        const int nv = seq_len / kpool;
        const int n_tail = seq_len % kpool;
        const bool use_sparse = n_top_pool > 0 && nv > n_top_pool;
        std::vector<int> toks;
        if (!use_sparse) {
            for (int t = 0; t < seq_len; ++t) toks.push_back(t);
        } else {
            const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;
            for (int j = 0; j < n_top_pool; ++j) {
                const int b = tb[j];
                for (int i = 0; i < kpool; ++i) toks.push_back(b * kpool + i);
            }
            for (int t = nv * kpool; t < nv * kpool + n_tail; ++t) toks.push_back(t);
        }
        for (int qh = 0; qh < n_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* q = &Q[(static_cast<size_t>(m) * n_heads + qh) * HD];
            std::vector<double> logits(toks.size(), 0.0);
            double mx = -1e300;
            for (size_t i = 0; i < toks.size(); ++i) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += double(q[d]) * k_at(toks[i], kvh, d);
                logits[i] = dot * scale;
                mx = std::max(mx, logits[i]);
            }
            double z = 0.0;
            for (double l : logits) z += std::exp(l - mx);
            std::vector<float> acc(HD, 0.0f);
            for (size_t i = 0; i < toks.size(); ++i) {
                const double w = std::exp(logits[i] - mx) / z;
                for (int d = 0; d < HD; ++d) acc[d] += float(w) * v_at(toks[i], kvh, d);
            }
            b70::b70_kv_fwht256_host(acc.data());
            float* o = &out[(static_cast<size_t>(m) * n_heads + qh) * HD];
            for (int d = 0; d < HD; ++d) o[d] = acc[d];
        }
    }
}

void test_rotation_and_sinks(b70::DeviceContext& d, std::mt19937& rng) {
    std::printf("[1] device FWHT rotation/sinks vs host\n");
    const int M = 8, n_kvh = 2, HD = 256, kv_dim = n_kvh * HD;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> K(static_cast<size_t>(M) * kv_dim), V(K.size());
    for (auto& x : K) x = dist(rng);
    for (auto& x : V) x = dist(rng);
    std::vector<float> V_orig = V;

    auto* dK = sycl::malloc_device<float>(K.size(), d.q);
    auto* dV = sycl::malloc_device<float>(V.size(), d.q);
    const size_t sink_elems = b70::b70_kv_sink_elems(1, n_kvh);
    auto* dKs = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    auto* dVs = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    d.q.memcpy(dK, K.data(), K.size() * sizeof(float));
    d.q.memcpy(dV, V.data(), V.size() * sizeof(float));
    d.q.memset(dKs, 0, sink_elems * sizeof(uint16_t));
    d.q.memset(dVs, 0, sink_elems * sizeof(uint16_t));
    b70::launch_kv_q4v_rotate_sinks(d.q, dK, dV, dKs, dVs, M, 0, n_kvh, 1);
    d.q.wait();
    std::vector<float> V_rot = to_host_f32(d, dV, V.size());
    std::vector<uint16_t> ks(sink_elems), vs(sink_elems);
    d.q.memcpy(ks.data(), dKs, sink_elems * sizeof(uint16_t));
    d.q.memcpy(vs.data(), dVs, sink_elems * sizeof(uint16_t));
    d.q.wait();

    double max_err = 0.0;
    int vs_mismatch = 0, ks_mismatch = 0, first_idx = -1;
    uint16_t first_got = 0, first_want = 0;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_kvh; ++h) {
            float x[HD];
            for (int i = 0; i < HD; ++i) x[i] = V_orig[static_cast<size_t>(m) * kv_dim + h * HD + i];
            b70::b70_kv_fwht256_host(x);
            for (int i = 0; i < HD; ++i) {
                const float got = V_rot[static_cast<size_t>(m) * kv_dim + h * HD + i];
                max_err = std::max(max_err, std::fabs(double(got) - x[i]));
                if (m < 4) {
                    const uint16_t eb = b70::b70_kv_f32_to_bf16(got);
                    const size_t idx = b70::b70_kv_sink_index(0, m, h, n_kvh, i);
                    if (vs[idx] != eb) {
                        ++vs_mismatch;
                        if (first_idx < 0) { first_idx = static_cast<int>(idx); first_got = vs[idx]; first_want = eb; }
                    }
                    const uint16_t ek = b70::b70_kv_f32_to_bf16(K[static_cast<size_t>(m) * kv_dim + h * HD + i]);
                    if (ks[idx] != ek) ++ks_mismatch;
                }
            }
        }
    }
    char buf[200];
    std::snprintf(buf, sizeof(buf), "device FWHT-256 rotation matches host (max_abs=%.3e)", max_err);
    check(max_err < 1e-4, buf);
    std::snprintf(buf, sizeof(buf), "pos 0..3 BF16 K/V sinks captured (vs_mis=%d ks_mis=%d first=%d got=%04x want=%04x)",
                  vs_mismatch, ks_mismatch, first_idx, first_got, first_want);
    check(vs_mismatch == 0 && ks_mismatch == 0, buf);

    // Unrotate on device: apply the same transform to V_rot -> V_orig.
    auto* dOut = sycl::malloc_device<float>(V_rot.size(), d.q);
    d.q.memcpy(dOut, V_rot.data(), V_rot.size() * sizeof(float));
    b70::launch_kv_q4v_unrotate_out(d.q, dOut, M, n_kvh);
    d.q.wait();
    const std::vector<float> back = to_host_f32(d, dOut, V_orig.size());
    const Stats st = compare_vec(V_orig, back);
    std::snprintf(buf, sizeof(buf), "device unrotation restores V (max_abs=%.3e rel_l2=%.3e)", st.max_abs, st.rel_l2);
    check(st.nan_n == 0 && st.max_abs < 1e-4, buf);

    // Warm-state determinism: repeated rotation/sink capture is bit-identical.
    d.q.memcpy(dV, V_orig.data(), V_orig.size() * sizeof(float));
    d.q.memset(dVs, 0, sink_elems * sizeof(uint16_t));
    b70::launch_kv_q4v_rotate_sinks(d.q, dK, dV, dKs, dVs, M, 0, n_kvh, 1);
    d.q.wait();
    std::vector<float> V_rot2 = to_host_f32(d, dV, V.size());
    std::vector<uint16_t> vs2(sink_elems);
    d.q.memcpy(vs2.data(), dVs, sink_elems * sizeof(uint16_t));
    d.q.wait();
    check(bit_equal(V_rot, V_rot2) && vs == vs2, "repeated rotation/sink capture is bit-identical");

    sycl::free(dK, d.q); sycl::free(dV, d.q); sycl::free(dKs, d.q); sycl::free(dVs, d.q);
    sycl::free(dOut, d.q);
}

void test_fused_prep(b70::DeviceContext& d, std::mt19937& rng) {
    std::printf("[2] fused QSA prep q4v rotation/sinks\n");
    const int M = 8, n_kvh = 2, HD = 256, kv_dim = n_kvh * HD;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> K_in(static_cast<size_t>(M) * kv_dim, 0.0f), V_in(K_in.size());
    for (auto& x : V_in) x = dist(rng);
    std::vector<float> V_orig = V_in;
    auto* dKi = sycl::malloc_device<float>(K_in.size(), d.q);
    auto* dVi = sycl::malloc_device<float>(V_in.size(), d.q);
    auto* dK = sycl::malloc_device<int8_t>(static_cast<size_t>(M) * kv_dim, d.q);
    auto* dV = sycl::malloc_device<int8_t>(static_cast<size_t>(M) * kv_dim / 2, d.q);
    auto* dKs = sycl::malloc_device<sycl::half>(static_cast<size_t>(M) * (kv_dim / 32), d.q);
    auto* dVs = sycl::malloc_device<sycl::half>(static_cast<size_t>(M) * (kv_dim / 32), d.q);
    const size_t sink_elems = b70::b70_kv_sink_elems(1, n_kvh);
    auto* dSinkK = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    auto* dSinkV = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    d.q.memcpy(dKi, K_in.data(), K_in.size() * sizeof(float));
    d.q.memcpy(dVi, V_in.data(), V_in.size() * sizeof(float));
    d.q.memset(dSinkK, 0, sink_elems * sizeof(uint16_t));
    d.q.memset(dSinkV, 0, sink_elems * sizeof(uint16_t));
    b70::launch_qsa_norm_rope_kv_write_qx<b70::B70_KV_Q8, b70::B70_KV_Q4>(
        d.q, dKi, dVi, nullptr, dK, dKs, dV, dVs, M, n_kvh, 0, 1e-5f, 1000000.0f,
        dSinkK, dSinkV, 1);
    d.q.wait();
    std::vector<sycl::half> vs(static_cast<size_t>(M) * (kv_dim / 32));
    std::vector<int8_t> vc(static_cast<size_t>(M) * kv_dim / 2);
    std::vector<uint16_t> sk(sink_elems), sv(sink_elems);
    d.q.memcpy(vs.data(), dVs, vs.size() * sizeof(sycl::half));
    d.q.memcpy(vc.data(), dV, vc.size());
    d.q.memcpy(sk.data(), dSinkK, sink_elems * sizeof(uint16_t));
    d.q.memcpy(sv.data(), dSinkV, sink_elems * sizeof(uint16_t));
    d.q.wait();

    int mismatches = 0;
    double max_abs = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n_kvh; ++h) {
            float x[HD];
            for (int i = 0; i < HD; ++i) x[i] = V_orig[static_cast<size_t>(m) * kv_dim + h * HD + i];
            b70::b70_kv_fwht256_host(x);
            if (m < 4) {
                for (int i = 0; i < HD; ++i) {
                    const size_t idx = b70::b70_kv_sink_index(0, m, h, n_kvh, i);
                    if (sv[idx] != b70::b70_kv_f32_to_bf16(x[i])) ++mismatches;
                }
            }
            // Quantise the rotated V exactly as the write kernel and compare element domain.
            for (int b = 0; b < HD / 32; ++b) {
                float deq[32];
                const size_t blk = (static_cast<size_t>(m) * kv_dim + h * HD) / 32 + b;
                b70::b70_kv_q4_dequant32(reinterpret_cast<const uint8_t*>(vc.data()) + blk * 16,
                                         static_cast<float>(vs[static_cast<size_t>(m) * (kv_dim / 32) +
                                                               static_cast<size_t>(h) * (HD / 32) + b]),
                                         deq);
                for (int i = 0; i < 32; ++i) max_abs = std::max(max_abs, std::fabs(double(deq[i] - x[b * 32 + i])));
            }
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "fused prep V sink matches rotated BF16 (mismatches=%d)", mismatches);
    check(mismatches == 0, buf);
    check(max_abs <= 0.35, "fused prep rotated V cache within q4 error bound");
    int k_nonzero = 0;
    int first_nz = -1;
    uint16_t first_nz_val = 0;
    for (size_t i = 0; i < sk.size(); ++i) {
        if (sk[i] != 0 && sk[i] != 0x8000) {  // +0 and -0 are both exact zero BF16
            ++k_nonzero;
            if (first_nz < 0) { first_nz = static_cast<int>(i); first_nz_val = sk[i]; }
        }
    }
    std::snprintf(buf, sizeof(buf), "fused prep zero K yields zero BF16 K sinks (nonzero=%d first=%d val=%04x)",
                  k_nonzero, first_nz, first_nz_val);
    check(k_nonzero == 0, buf);

    sycl::free(dKi, d.q); sycl::free(dVi, d.q); sycl::free(dK, d.q); sycl::free(dV, d.q);
    sycl::free(dKs, d.q); sycl::free(dVs, d.q); sycl::free(dSinkK, d.q); sycl::free(dSinkV, d.q);
}

struct CacheFixture {
    int N, n_heads, n_kv_heads, kv_dim;
    float scale;
    std::vector<float> Q;
    std::vector<int8_t> k_cache, v_cache;
    std::vector<sycl::half> k_sc, v_sc;
    std::vector<uint16_t> k_sink, v_sink;
    int8_t* dKc = nullptr;
    int8_t* dVc = nullptr;
    sycl::half* dKs = nullptr;
    sycl::half* dVs = nullptr;
    float* dQ = nullptr;
    uint16_t* dSinkK = nullptr;
    uint16_t* dSinkV = nullptr;
    float* dOut = nullptr;
    float* dScratch = nullptr;
    std::vector<int32_t> top_blocks;
};

void build_fixture(b70::DeviceContext& d, CacheFixture& f, int N, int n_heads, int n_kv_heads,
                   int n_top_pool, std::mt19937& rng) {
    constexpr int HD = 256;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    f.N = N; f.n_heads = n_heads; f.n_kv_heads = n_kv_heads; f.kv_dim = n_kv_heads * HD;
    f.scale = 1.0f / std::sqrt(float(HD));
    const int kv_dim = f.kv_dim;
    const int Mq = std::max(64, N);
    f.Q.resize(static_cast<size_t>(Mq) * n_heads * HD);
    for (auto& x : f.Q) x = dist(rng);
    std::vector<float> K(static_cast<size_t>(N) * kv_dim), V(K.size());
    for (auto& x : K) x = dist(rng);
    for (auto& x : V) x = dist(rng);
    const size_t sink_elems = b70::b70_kv_sink_elems(1, n_kv_heads);
    auto* dKf = sycl::malloc_device<float>(K.size(), d.q);
    auto* dVf = sycl::malloc_device<float>(V.size(), d.q);
    auto* dSinkK = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    auto* dSinkV = sycl::malloc_device<uint16_t>(sink_elems, d.q);
    f.dKc = sycl::malloc_device<int8_t>(static_cast<size_t>(N) * kv_dim, d.q);
    f.dVc = sycl::malloc_device<int8_t>(static_cast<size_t>(N) * kv_dim / 2, d.q);
    f.dKs = sycl::malloc_device<sycl::half>(static_cast<size_t>(N) * (kv_dim / 32), d.q);
    f.dVs = sycl::malloc_device<sycl::half>(static_cast<size_t>(N) * (kv_dim / 32), d.q);
    d.q.memcpy(dKf, K.data(), K.size() * sizeof(float));
    d.q.memcpy(dVf, V.data(), V.size() * sizeof(float));
    d.q.memset(dSinkK, 0, sink_elems * sizeof(uint16_t));
    d.q.memset(dSinkV, 0, sink_elems * sizeof(uint16_t));
    b70::launch_kv_q4v_rotate_sinks(d.q, dKf, dVf, dSinkK, dSinkV, N, 0, n_kv_heads, 1);
    b70::launch_kv_write_qx<b70::B70_KV_Q8, b70::B70_KV_Q4>(
        d.q, dKf, dVf, f.dKc, f.dKs, f.dVc, f.dVs, N, 0, n_kv_heads, HD);
    d.q.wait();
    f.k_cache.resize(static_cast<size_t>(N) * kv_dim);
    f.v_cache.resize(static_cast<size_t>(N) * kv_dim / 2);
    f.k_sc.resize(static_cast<size_t>(N) * (kv_dim / 32));
    f.v_sc.resize(f.k_sc.size());
    f.k_sink.resize(sink_elems);
    f.v_sink.resize(sink_elems);
    d.q.memcpy(f.k_cache.data(), f.dKc, f.k_cache.size());
    d.q.memcpy(f.v_cache.data(), f.dVc, f.v_cache.size());
    d.q.memcpy(f.k_sc.data(), f.dKs, f.k_sc.size() * sizeof(sycl::half));
    d.q.memcpy(f.v_sc.data(), f.dVs, f.v_sc.size() * sizeof(sycl::half));
    d.q.memcpy(f.k_sink.data(), dSinkK, sink_elems * sizeof(uint16_t));
    d.q.memcpy(f.v_sink.data(), dSinkV, sink_elems * sizeof(uint16_t));
    d.q.wait();
    sycl::free(dKf, d.q); sycl::free(dVf, d.q);

    f.dQ = sycl::malloc_device<float>(static_cast<size_t>(Mq) * n_heads * HD, d.q);
    d.q.memcpy(f.dQ, f.Q.data(), static_cast<size_t>(Mq) * n_heads * HD * sizeof(float));
    f.dSinkK = dSinkK; f.dSinkV = dSinkV;
    const size_t out_n = static_cast<size_t>(Mq) * n_heads * HD;
    f.dOut = sycl::malloc_device<float>(out_n, d.q);
    f.dScratch = sycl::malloc_device<float>(out_n * 4u + 1024u, d.q);
    d.q.wait();

    // Deterministic top blocks per row (ascending, always includes block 0 = sinks); valid for the
    // long sparse rows used below (pos >= 64 -> at least 16 complete blocks > n_top_pool).
    f.top_blocks.assign(static_cast<size_t>(Mq) * n_top_pool, 0);
    for (int m = 0; m < Mq; ++m)
        for (int j = 0; j < n_top_pool; ++j)
            f.top_blocks[static_cast<size_t>(m) * n_top_pool + j] = j;
}

void free_fixture(b70::DeviceContext& d, CacheFixture& f) {
    sycl::free(f.dKc, d.q); sycl::free(f.dVc, d.q);
    sycl::free(f.dKs, d.q); sycl::free(f.dVs, d.q);
    sycl::free(f.dQ, d.q); sycl::free(f.dSinkK, d.q); sycl::free(f.dSinkV, d.q);
    sycl::free(f.dOut, d.q); sycl::free(f.dScratch, d.q);
}

void test_attention_oracle(b70::DeviceContext& d, std::mt19937& rng) {
    std::printf("[3] attention oracle (dense decode/prefill, sparse generic/XMX, edge positions)\n");
    const int N = 128, n_heads = 16, n_kv_heads = 2, HD = 256, kpool = 4, n_top_pool = 8;
    CacheFixture f;
    build_fixture(d, f, N, n_heads, n_kv_heads, n_top_pool, rng);
    const size_t out_n = static_cast<size_t>(f.Q.size() / n_heads);
    char buf[200];

    // Dense helper: compare one launch against the CPU reference.
    auto check_dense = [&](int M, int pos0, const char* label) {
        std::vector<float> ref;
        cpu_attention(f.Q, {}, f.k_cache, f.k_sc, f.v_cache, f.v_sc, f.k_sink, f.v_sink,
                      nullptr, kpool, 0, M, pos0, n_heads, n_kv_heads, f.scale, ref);
        const bool unrot_a = b70::launch_gqa_attn_impl<2>(d.q, f.dQ, nullptr, nullptr, f.dKc, f.dKs, f.dVc, f.dVs,
                                     f.dOut, M, pos0, n_heads, n_kv_heads, HD, f.scale, 0,
                                     f.dScratch, out_n * 4u + 1024u, f.dSinkK, f.dSinkV);
        if (!unrot_a) b70::launch_kv_q4v_unrotate_out(d.q, f.dOut, M, n_heads);
        d.q.wait();
        std::vector<float> got = to_host_f32(d, f.dOut, static_cast<size_t>(M) * n_heads * HD);
        const Stats st = compare_vec(ref, got);
        std::snprintf(buf, sizeof(buf), "%s M=%d pos0=%d: max_abs=%.3e rel_l2=%.3e",
                      label, M, pos0, st.max_abs, st.rel_l2);
        check(st.nan_n == 0 && st.max_abs < 2.5e-2, buf);
        // Warm-state determinism: launch again and require bit-identical output.
        std::vector<float> first = got;
        const bool unrot_b = b70::launch_gqa_attn_impl<2>(d.q, f.dQ, nullptr, nullptr, f.dKc, f.dKs, f.dVc, f.dVs,
                                     f.dOut, M, pos0, n_heads, n_kv_heads, HD, f.scale, 0,
                                     f.dScratch, out_n * 4u + 1024u, f.dSinkK, f.dSinkV);
        if (!unrot_b) b70::launch_kv_q4v_unrotate_out(d.q, f.dOut, M, n_heads);
        d.q.wait();
        got = to_host_f32(d, f.dOut, static_cast<size_t>(M) * n_heads * HD);
        std::snprintf(buf, sizeof(buf), "%s M=%d pos0=%d deterministic", label, M, pos0);
        check(bit_equal(first, got), buf);
    };

    // Edge positions: queries inside the exact sink prefix and just past it.
    check_dense(1, 0, "dense decode");
    check_dense(1, 2, "dense decode");
    check_dense(1, 3, "dense decode");
    check_dense(1, 4, "dense decode");
    check_dense(1, N - 1, "dense decode");
    check_dense(8, 4, "dense split-K");
    check_dense(40, 0, "dense prefill XMX");

    // Sparse generic (M=1): force selective block list (includes block 0 = sinks + tail).
    {
        const int M = 1, pos0 = N - 1;
        auto* dTb = sycl::malloc_device<int32_t>(static_cast<size_t>(M) * n_top_pool, d.q);
        std::vector<int32_t> tb(f.top_blocks.begin() + static_cast<size_t>(pos0) * n_top_pool,
                                f.top_blocks.begin() + static_cast<size_t>(pos0 + 1) * n_top_pool);
        d.q.memcpy(dTb, tb.data(), tb.size() * sizeof(int32_t));
        d.q.wait();
        std::vector<float> ref;
        cpu_attention(f.Q, {}, f.k_cache, f.k_sc, f.v_cache, f.v_sc, f.k_sink, f.v_sink,
                      tb.data(), kpool, n_top_pool, M, pos0, n_heads, n_kv_heads, f.scale, ref);
        const bool unrot_s = b70::launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q4>(
            d.q, f.dQ, nullptr, nullptr, f.dKc, f.dKs, f.dVc, f.dVs, dTb, f.dOut,
            M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, f.scale, b70::DdTreePlan{},
            nullptr, nullptr, nullptr, 0, f.dScratch, out_n * 4u + 1024u, f.dSinkK, f.dSinkV);
        if (!unrot_s) b70::launch_kv_q4v_unrotate_out(d.q, f.dOut, M, n_heads);
        d.q.wait();
        std::vector<float> got = to_host_f32(d, f.dOut, static_cast<size_t>(M) * n_heads * HD);
        const Stats st = compare_vec(ref, got);
        std::snprintf(buf, sizeof(buf), "sparse generic M=1 pos0=%d: max_abs=%.3e rel_l2=%.3e",
                      pos0, st.max_abs, st.rel_l2);
        check(st.nan_n == 0 && st.max_abs < 2.5e-3, buf);
        sycl::free(dTb, d.q);
    }

    // Sparse XMX V1/V2 (M=32, pos0=64): every row has > n_top_pool blocks and selects blocks 0..7
    // (block 0 contains the exact sink positions 0..3) plus the causal tail.
    {
        const int M = 32, pos0 = 64;
        const int union_cap = b70::qsa_tile8_union_cap(n_top_pool);
        const int n_tiles = (M + 7) / 8;
        auto* dTb = sycl::malloc_device<int32_t>(static_cast<size_t>(M) * n_top_pool, d.q);
        auto* dUg = sycl::malloc_device<int32_t>(static_cast<size_t>(n_tiles) * union_cap, d.q);
        auto* dUm = sycl::malloc_device<uint8_t>(static_cast<size_t>(n_tiles) * union_cap, d.q);
        auto* dUc = sycl::malloc_device<int32_t>(static_cast<size_t>(n_tiles), d.q);
        std::vector<int32_t> tb(static_cast<size_t>(M) * n_top_pool);
        for (int m = 0; m < M; ++m)
            for (int j = 0; j < n_top_pool; ++j)
                tb[static_cast<size_t>(m) * n_top_pool + j] = j;
        d.q.memcpy(dTb, tb.data(), tb.size() * sizeof(int32_t));
        d.q.wait();
        // Q rows for pos0..pos0+M-1 are fixture rows 0..M-1 (dQ is indexed by m in the kernels).
        std::vector<float> ref;
        cpu_attention(f.Q, {}, f.k_cache, f.k_sc, f.v_cache, f.v_sc, f.k_sink, f.v_sink,
                      tb.data(), kpool, n_top_pool, M, pos0, n_heads, n_kv_heads, f.scale, ref);
        auto check_xmx = [&](bool v2, const char* label) {
            b70::launch_qsa_tile8_union(d.q, dTb, dUg, dUm, dUc, M, pos0, kpool, n_top_pool, union_cap);
            if (v2) {
                b70::launch_qsa_sparse_attn_256_xmx_q8_v2_grf<256, b70::B70_KV_Q4>(
                    d.q, f.dQ, f.dKc, f.dKs, f.dVc, f.dVs, dUg, dUm, dUc, union_cap, f.dOut,
                    M, pos0, n_heads, n_kv_heads, f.scale, f.dSinkK, f.dSinkV);
            } else {
                b70::launch_qsa_sparse_attn_256_xmx_q8_grf<256, b70::B70_KV_Q4>(
                    d.q, f.dQ, f.dKc, f.dKs, f.dVc, f.dVs, dTb, dUg, dUm, dUc, union_cap, f.dOut,
                    M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, f.scale, f.dSinkK, f.dSinkV);
            }
            b70::launch_kv_q4v_unrotate_out(d.q, f.dOut, M, n_heads);
            d.q.wait();
            std::vector<float> got = to_host_f32(d, f.dOut, static_cast<size_t>(M) * n_heads * HD);
            const Stats st = compare_vec(ref, got);
            std::snprintf(buf, sizeof(buf), "sparse %s M=%d pos0=%d: max_abs=%.3e rel_l2=%.3e",
                          label, M, pos0, st.max_abs, st.rel_l2);
            check(st.nan_n == 0 && st.max_abs < 2.5e-2, buf);
            std::vector<float> first = got;
            if (v2) {
                b70::launch_qsa_tile8_union(d.q, dTb, dUg, dUm, dUc, M, pos0, kpool, n_top_pool, union_cap);
                b70::launch_qsa_sparse_attn_256_xmx_q8_v2_grf<256, b70::B70_KV_Q4>(
                    d.q, f.dQ, f.dKc, f.dKs, f.dVc, f.dVs, dUg, dUm, dUc, union_cap, f.dOut,
                    M, pos0, n_heads, n_kv_heads, f.scale, f.dSinkK, f.dSinkV);
            } else {
                b70::launch_qsa_tile8_union(d.q, dTb, dUg, dUm, dUc, M, pos0, kpool, n_top_pool, union_cap);
                b70::launch_qsa_sparse_attn_256_xmx_q8_grf<256, b70::B70_KV_Q4>(
                    d.q, f.dQ, f.dKc, f.dKs, f.dVc, f.dVs, dTb, dUg, dUm, dUc, union_cap, f.dOut,
                    M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, f.scale, f.dSinkK, f.dSinkV);
            }
            b70::launch_kv_q4v_unrotate_out(d.q, f.dOut, M, n_heads);
            d.q.wait();
            got = to_host_f32(d, f.dOut, static_cast<size_t>(M) * n_heads * HD);
            check(bit_equal(first, got), v2 ? "sparse XMX V2 deterministic" : "sparse XMX V1 deterministic");
        };
        check_xmx(false, "XMX V1");
        check_xmx(true, "XMX V2");
        sycl::free(dTb, d.q); sycl::free(dUg, d.q); sycl::free(dUm, d.q); sycl::free(dUc, d.q);
    }

    free_fixture(d, f);
}

} // namespace

int main() {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    std::mt19937 rng(20261218);
    test_rotation_and_sinks(d, rng);
    test_fused_prep(d, rng);
    test_attention_oracle(d, rng);
    if (failures) {
        std::printf("KV Q4V QUALITY GPU TEST FAILED (%d)\n", failures);
        return 1;
    }
    std::printf("ALL KV Q4V QUALITY GPU TESTS PASSED\n");
    return 0;
}
