// gdn_qkv_m3_work_split_probe_gpu_test.cpp — isolated B580 microbenchmark for the
// Qwen4 XeBit4 TP=2 GDN Q/K/V/Z projection M=3..5 work-split probe (#180).
//
// Production XeBit3 safetensors has XeBit4 dense projections: GDN Q/K/V/Z is one
// XeBit4 GEMM (N=6144, K=2048 per rank at TP=2) dispatched at M<=7 to
// GemvXeBit4EsimdKernel<M, 32, 4, 2> (low-WG TP=2 config, GS=4 sequential sum).
// The candidate changes only work split/load order and preserves the per-row
// arithmetic and KS=4 ascending reduction tree: 64-input activation loads, weight
// loads with L1 bypass/L2 cache hint, AHEAD prefetch, tile width/row split, and
// one thread per output row in the final sum. Requires bit-identical (0-ULP)
// output against the public kernel, then reports interleaved medians over 32
// rotating weight banks (cold-DRAM layer emulation).
//
// Build (AOT G21, host-only compile; no GPU needed until run):
//   eval "$(OCLOC_DIR=../arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/gdn_qkv_m3_work_split_probe_gpu_test.cpp -o /tmp/gdn_qkv_m3_probe
#include "device.hpp"
#include "xe2_xebit4.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace probe {
namespace es = sycl::ext::intel::esimd;
namespace ex = sycl::ext::oneapi::experimental;

template <int M> constexpr int rows_of(int groups, int g) {
    const int first = (M + groups - 1) / groups;
    return g == 0 ? first : M - first;
}

struct XbTile {
    const uint32_t* qp; const uint16_t* up; const float* dr; float* y;
    int n, n0;
};

template <int NT, class T>
inline es::simd<T, NT> xb_load(const T* p) {
    return es::block_load<T, NT>(p, es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                   es::cache_hint_L2<es::cache_hint::cached>});
}

// Preserves GemvXeBit4EsimdKernel's per-thread arithmetic and KL-step ascending reduction.
template <int ROWS, int NT, int KL>
SYCL_ESIMD_FUNCTION inline void dense_rows(const XbTile& t, const float* x, int K,
                                           int first, uint32_t part, int ks, float zero) SYCL_ESIMD_FUNCTION {
    const int units = K / 64;
    const uint32_t row_b = static_cast<uint32_t>(KL * NT * 4);
    const size_t n = static_cast<size_t>(t.n);
    const uint32_t* qp = t.qp + t.n0;
    const uint16_t* up = t.up + t.n0;
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;
    es::simd<uint32_t, NT> qw0 = xb_load<NT>(qp + static_cast<size_t>(ks * 8) * n);
    es::simd<uint32_t, NT> qw1 = xb_load<NT>(qp + static_cast<size_t>(ks * 8 + 1) * n);
    es::simd<uint16_t, NT> uw = xb_load<NT>(up + static_cast<size_t>(ks) * n);
    for (int ur = ks; ur < units; ur += KL) {
        const int r_ur = ur * 8;
        es::simd<float, 64> xu[ROWS];
        #pragma unroll
        for (int m = 0; m < ROWS; ++m)
            xu[m] = es::block_load<float, 64>(x + static_cast<size_t>(first + m) * K + ur * 64);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug =
                es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            es::simd<float, 16> xv[ROWS];
            float sx[ROWS];
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                xv[m] = xu[m].template select<16, 1>(g * 16);
                sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            }
            es::simd<uint32_t, NT> n0 = 0u, n1 = 0u;
            if (g < 3) {
                n0 = xb_load<NT>(qp + static_cast<size_t>(r_ur + 2 * g + 2) * n);
                n1 = xb_load<NT>(qp + static_cast<size_t>(r_ur + 2 * g + 3) * n);
            } else if (ur + KL < units) {
                uw = xb_load<NT>(up + static_cast<size_t>(ur + KL) * n);
                n0 = xb_load<NT>(qp + static_cast<size_t>(r_ur + 8 * KL) * n);
                n1 = xb_load<NT>(qp + static_cast<size_t>(r_ur + 8 * KL + 1) * n);
            }
            es::simd<float, NT> ga[ROWS];
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) ga[m] = 0.0f;
            const auto half = [&](es::simd<uint32_t, NT>& w, auto off) SYCL_ESIMD_FUNCTION {
                constexpr int o = decltype(off)::value;
                es::simd<uint32_t, NT> lo4 = w & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (w >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        ga[m] += ql * static_cast<float>(xv[m][o + b]);
                        ga[m] += qh * static_cast<float>(xv[m][o + 4 + b]);
                    }
                }
            };
            half(qw0, std::integral_constant<int, 0>{});
            half(qw1, std::integral_constant<int, 8>{});
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) acc[m] += (ga[m] - 8.0f * sx[m]) * ug;
            qw0 = n0;
            qw1 = n1;
        }
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m)
        es::slm_block_store<float, NT>(part + static_cast<uint32_t>(m) * row_b + ks * NT * 4, acc[m]);
    es::barrier();
    if (ks >= ROWS) return;
    const es::simd<float, NT> dv = es::block_load<float, NT>(t.dr + t.n0);
    const es::simd<float, NT> z = zero;
    for (int m = ks; m < ROWS; m += KL) {
        es::simd<float, NT> s;
        #pragma unroll
        for (int i = 0; i < KL; ++i) {
            const es::simd<float, NT> v = es::slm_block_load<float, NT>(part + m * row_b + i * NT * 4);
            if (i == 0) s = v;
            else        s += v;
        }
        s = s * dv + z;
        es::block_store<float, NT>(t.y + static_cast<size_t>(first + m) * t.n + t.n0, s);
    }
}

template <int M, int G, int NT, int KL, int TPW>
struct GdnQkvGateWorkSplitKernel {
    static constexpr int R0 = rows_of<M>(G, 0), R1 = M - R0, WG = TPW * KL;
    static constexpr uint32_t SLM = static_cast<uint32_t>(R0 * 4 * TPW * KL * NT);
    static_assert(M >= G && (G == 1 || G == 2));
    const uint32_t* qp; const uint16_t* up; const float* dr;
    const float* x; float* y;
    int n, K;
    float zero;
    auto get(ex::properties_tag) const {
        return ex::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    template <int ROWS>
    ESIMD_INLINE void rows(int first, int tile, int lid) const SYCL_ESIMD_FUNCTION {
        XbTile t{qp, up, dr, y, n, tile * NT};
        const uint32_t part = static_cast<uint32_t>(lid / KL * ROWS * KL * NT * 4);
        dense_rows<ROWS, NT, KL>(t, x, K, first, part, lid % KL, zero);
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(SLM);
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tile = wg / G * TPW + lid / KL;
        if (wg % G == 0) rows<R0>(0, tile, lid);
        else if constexpr (G == 2) rows<R1>(R0, tile, lid);
    }
};

template <int M, int G, int NT, int KL, int TPW>
inline void launch_work_split(sycl::queue& q, const uint8_t* w, const float* x, float* y,
                              int n, int K) {
    const int tiles = n / NT;
    const int n_wgs = (tiles + TPW - 1) / TPW * G;
    using Kn = GdnQkvGateWorkSplitKernel<M, G, NT, KL, TPW>;
    static_assert(Kn::WG <= 8, "TP>1 low-WG law: ESIMD WG <= 8");
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * Kn::WG, Kn::WG),
        Kn{reinterpret_cast<const uint32_t*>(w),
           reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(n, K)),
           reinterpret_cast<const float*>(w + b70::xebit4_d_offset(n, K)),
           x, y, n, K, 0.0f});
}
} // namespace probe

namespace {
constexpr int HID = 2048;
constexpr int N_QKVZ = 6144;
constexpr int NBANKS = 32;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("  [FAIL] %s\n", what); ++failures; }
}
struct Buf {
    sycl::queue& q;
    std::vector<void*> ptrs;
    void* alloc(size_t bytes, const void* src = nullptr) {
        void* p = sycl::malloc_device(bytes ? bytes : 1, q);
        if (!p) throw std::runtime_error("malloc_device failed");
        if (src) q.memcpy(p, src, bytes);
        ptrs.push_back(p);
        return p;
    }
    ~Buf() { for (void* p : ptrs) sycl::free(p, q); }
};
void fill_qkvz(std::vector<uint8_t>& bank, uint32_t seed) {
    const size_t eb = b70::xebit4_expert_bytes(N_QKVZ, HID);
    bank.assign(eb, 0);
    const size_t u_off = b70::xebit4_u_offset(N_QKVZ, HID);
    const size_t d_off = b70::xebit4_d_offset(N_QKVZ, HID);
    const size_t q_bytes = static_cast<size_t>(HID / 8) * static_cast<size_t>(N_QKVZ) * 4u;
    const size_t u_bytes = static_cast<size_t>(HID / 64) * static_cast<size_t>(N_QKVZ) * 2u;
    std::mt19937 rng(seed);
    for (size_t i = 0; i < q_bytes; ++i) bank[i] = static_cast<uint8_t>(rng());
    uint16_t* up = reinterpret_cast<uint16_t*>(bank.data() + u_off);
    for (size_t i = 0; i < u_bytes / 2; ++i) up[i] = static_cast<uint16_t>(rng());
    float* dr = reinterpret_cast<float*>(bank.data() + d_off);
    std::uniform_real_distribution<float> df(0.005f, 0.05f);
    for (int i = 0; i < N_QKVZ; ++i) dr[i] = df(rng);
}
template <class F>
double time_calls(sycl::queue& q, int calls, F&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) fn(i % NBANKS);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(calls);
}
template <class FA, class FB>
void bench_pair(sycl::queue& q, const char* tag, FA&& a, FB&& b, int reps = 9, int calls = 64) {
    std::vector<double> va, vb;
    for (int r = 0; r < reps; ++r) {
        if ((r & 1) == 0) { va.push_back(time_calls(q, calls, a)); vb.push_back(time_calls(q, calls, b)); }
        else              { vb.push_back(time_calls(q, calls, b)); va.push_back(time_calls(q, calls, a)); }
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double ma = med(va), mb = med(vb);
    std::printf("  %-38s ref=%7.2f us cand=%7.2f us speedup=%5.3fx\n", tag, ma, mb, ma / mb);
    std::fflush(stdout);
}
template <int M>
void run_case(sycl::queue& q, const std::vector<std::vector<uint8_t>>& hbanks,
              const std::vector<const uint8_t*>& dbanks) {
    const size_t out_n = static_cast<size_t>(M) * N_QKVZ;
    std::mt19937 rng(1800 + M * 31);
    std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
    std::vector<float> xrot(static_cast<size_t>(M) * HID);
    for (auto& v : xrot) v = dv(rng);
    Buf b{q};
    float* d_x = static_cast<float*>(b.alloc(xrot.size() * 4, xrot.data()));
    float* out_ref = static_cast<float*>(b.alloc(out_n * 4));
    float* out_cand = static_cast<float*>(b.alloc(out_n * 4));
    auto ref = [&](const uint8_t* w, float* out) {
        b70::launch_xebit4_gemm(q, w, d_x, out, N_QKVZ, HID, M, nullptr, false, true, d_x);
    };
    auto cand_a = [&](const uint8_t* w, float* out) {
        if constexpr (M >= 3) probe::launch_work_split<M, 2, 32, 4, 2>(q, w, d_x, out, N_QKVZ, HID);
    };
    auto cand_b = [&](const uint8_t* w, float* out) {
        if constexpr (M >= 3) probe::launch_work_split<M, 1, 16, 4, 2>(q, w, d_x, out, N_QKVZ, HID);
    };
    auto cand_c = [&](const uint8_t* w, float* out) {
        if constexpr (M >= 3) probe::launch_work_split<M, 1, 32, 4, 2>(q, w, d_x, out, N_QKVZ, HID);
    };
    std::vector<float> hr(out_n), hc(out_n);
    for (int bi = 0; bi < NBANKS; ++bi) {
        ref(dbanks[bi], out_ref);
        if constexpr (M >= 3) cand_b(dbanks[bi], out_cand);
        q.wait();
        q.memcpy(hr.data(), out_ref, out_n * 4).wait();
        q.memcpy(hc.data(), out_cand, out_n * 4).wait();
        char what[96];
        std::snprintf(what, sizeof(what), "gdn_qkv_gate M=%d G1 NT16 bank=%d parity", M, bi);
        check(std::memcmp(hr.data(), hc.data(), out_n * 4) == 0, what);
        if (bi == 0 && std::memcmp(hr.data(), hc.data(), out_n * 4) != 0) {
            for (size_t i = 0; i < out_n; ++i)
                if (std::memcmp(&hr[i], &hc[i], 4) != 0) {
                    std::printf("    first diff i=%zu ref=%.9g(%08x) cand=%.9g(%08x)\n", i, hr[i],
                                *reinterpret_cast<uint32_t*>(&hr[i]), hc[i],
                                *reinterpret_cast<uint32_t*>(&hc[i]));
                    break;
                }
        }
    }
    if constexpr (M >= 3) {
        // Verify the other candidate geometries too (bank 0 only; they share dense_rows).
        for (int which = 0; which < 2; ++which) {
            ref(dbanks[0], out_ref);
            if (which == 0) cand_a(dbanks[0], out_cand);
            else            cand_c(dbanks[0], out_cand);
            q.wait();
            q.memcpy(hr.data(), out_ref, out_n * 4).wait();
            q.memcpy(hc.data(), out_cand, out_n * 4).wait();
            check(std::memcmp(hr.data(), hc.data(), out_n * 4) == 0, "gdn_qkv_gate cand parity");
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "gdn_qkv_gate M=%d G2 NT32 TPW2", M);
        bench_pair(q, tag, [&](int bi) { ref(dbanks[bi], out_ref); },
                   [&](int bi) { cand_a(dbanks[bi], out_cand); });
        std::snprintf(tag, sizeof(tag), "gdn_qkv_gate M=%d G1 NT16 TPW2", M);
        bench_pair(q, tag, [&](int bi) { ref(dbanks[bi], out_ref); },
                   [&](int bi) { cand_b(dbanks[bi], out_cand); });
        std::snprintf(tag, sizeof(tag), "gdn_qkv_gate M=%d G1 NT32 TPW2", M);
        bench_pair(q, tag, [&](int bi) { ref(dbanks[bi], out_ref); },
                   [&](int bi) { cand_c(dbanks[bi], out_cand); });
    }
}
} // namespace

int main() {
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("[SKIP] no GPU\n"); return 0; }
        sycl::queue q(gpus[0], sycl::property::queue::in_order{});
        std::printf("device: %s\n", gpus[0].get_info<sycl::info::device::name>().c_str());
        b70::xebit4_set_multi_gpu(true);  // production TP=2 dispatch geometry
        std::vector<std::vector<uint8_t>> banks(NBANKS);
        for (int i = 0; i < NBANKS; ++i) fill_qkvz(banks[i], 18000u + static_cast<uint32_t>(i));
        Buf b{q};
        std::vector<const uint8_t*> dbanks;
        for (int i = 0; i < NBANKS; ++i)
            dbanks.push_back(static_cast<const uint8_t*>(b.alloc(banks[i].size(), banks[i].data())));
        q.wait();
        run_case<3>(q, banks, dbanks);
        run_case<4>(q, banks, dbanks);
        run_case<5>(q, banks, dbanks);
        std::printf("%s (failures=%d)\n",
                    failures == 0 ? "GDN QKV M3 WORK SPLIT PROBE PASSED"
                                  : "GDN QKV M3 WORK SPLIT PROBE FAILED", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
}
