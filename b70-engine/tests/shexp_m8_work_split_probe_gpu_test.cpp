// shexp_m8_work_split_probe_gpu_test.cpp — isolated B580 microbenchmark for the
// M=2..8 shared-expert gate/up/down and HC-up work-split candidates.
//
// Compares the current public kernels (XeBit4 shared-expert layout, E=2048,
// sff=128/256/512, TP=2/multi-GPU workgroup shapes and TP=1 HC shapes) against
// row-group work-split kernels that spread the gate dot/FWHT and rows over the
// workgroups. Requires bit-identical (0-ULP) outputs, then reports interleaved
// medians over 32 rotating weight banks (cold-DRAM layer emulation).
//
// Build (AOT, host-only compile; no GPU needed until run):
//   eval "$(OCLOC_DIR=../arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/shexp_m8_work_split_probe_gpu_test.cpp -o /tmp/shexp_m8_work_split_probe_gpu_test
#include "device.hpp"
#include "xe2_xebit4.hpp"
#include "xe2_gemv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace probe {
namespace es = sycl::ext::intel::esimd;
namespace ex = sycl::ext::oneapi::experimental;

// ---- Shared-expert gate+up row-split candidate (M_CONST rows per workgroup) ----
template <int M_CONST, int NT, int KS, bool ROW_SPLIT>
struct ShexpGateUpRowSplitKernel {
    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const float* X_rot;
    float* act_out;
    int sff, K, n_urows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int wg = static_cast<int>(it.get_group(0));
        const int n_tiles = sff / NT;
        const int n0 = ROW_SPLIT ? (wg % n_tiles) * NT : wg * NT;
        const int row0 = ROW_SPLIT ? (wg / n_tiles) * M_CONST : 0;
        const int tid = static_cast<int>(it.get_local_id(0));
        if (n0 >= sff) return;

        const int N_gu = 2 * sff;
        es::simd<float, NT> acc_g[M_CONST];
        es::simd<float, NT> acc_u[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int ur = tid; ur < n_urows; ur += KS) {
            const size_t u_row_base = static_cast<size_t>(ur) * static_cast<size_t>(N_gu) + n0;
            const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(u_pack + u_row_base);
            const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(u_pack + u_row_base + sff);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug_g =
                    es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, NT> ug_u =
                    es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const int k_g = ur * 64 + g * 16;
                es::simd<float, 16> xv[M_CONST];
                float sx[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = es::block_load<float, 16>(X_rot + static_cast<size_t>(row0 + m) * K + k_g);
                    sx[m] = es::reduce<float>(xv[m], std::plus<>{});
                }
                const int r_base = ur * 8 + g * 2;
                const size_t qb0 = static_cast<size_t>(r_base + 0) * static_cast<size_t>(N_gu) + n0;
                const size_t qb1 = static_cast<size_t>(r_base + 1) * static_cast<size_t>(N_gu) + n0;
                const es::simd<uint32_t, NT> qwg[2] = {
                    es::block_load<uint32_t, NT>(q_pack + qb0),
                    es::block_load<uint32_t, NT>(q_pack + qb1)};
                const es::simd<uint32_t, NT> qwu[2] = {
                    es::block_load<uint32_t, NT>(q_pack + qb0 + sff),
                    es::block_load<uint32_t, NT>(q_pack + qb1 + sff)};
                es::simd<float, NT> gg[M_CONST];
                es::simd<float, NT> gu[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) { gg[m] = 0.0f; gu[m] = 0.0f; }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwg[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwg[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gg[m] += q_lo * static_cast<float>(xv[m][sub * 8 + b]);
                            gg[m] += q_hi * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc_g[m] += (gg[m] - 8.0f * sx[m]) * ug_g;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwu[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwu[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gu[m] += q_lo * static_cast<float>(xv[m][sub * 8 + b]);
                            gu[m] += q_hi * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc_u[m] += (gu[m] - 8.0f * sx[m]) * ug_u;
            }
        }

        if constexpr (KS > 1) {
            constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(KS * M_CONST * 2 * NT * sizeof(float));
            es::slm_init(SLM_BYTES);
            const uint32_t off = static_cast<uint32_t>(tid * M_CONST * 2 * NT * sizeof(float));
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                es::slm_block_store<float, NT>(off + static_cast<uint32_t>((2 * m + 0) * NT * sizeof(float)), acc_g[m]);
                es::slm_block_store<float, NT>(off + static_cast<uint32_t>((2 * m + 1) * NT * sizeof(float)), acc_u[m]);
            }
            es::barrier();
            if (tid != 0) return;
            for (int t = 1; t < KS; ++t) {
                const uint32_t to = static_cast<uint32_t>(t * M_CONST * 2 * NT * sizeof(float));
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc_g[m] += es::slm_block_load<float, NT>(to + static_cast<uint32_t>((2 * m + 0) * NT * sizeof(float)));
                    acc_u[m] += es::slm_block_load<float, NT>(to + static_cast<uint32_t>((2 * m + 1) * NT * sizeof(float)));
                }
            }
        }

        const es::simd<float, NT> dg = es::block_load<float, NT>(d_row + n0);
        const es::simd<float, NT> du = es::block_load<float, NT>(d_row + sff + n0);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const es::simd<float, NT> gv = acc_g[m] * dg;
            const es::simd<float, NT> uv = acc_u[m] * du;
            const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
            es::block_store<float, NT>(act_out + static_cast<size_t>(row0 + m) * static_cast<size_t>(sff) + n0, gv * sig * uv);
        }
    }
};

template <int M_CONST, int SFF>
inline void launch_gate_up_candidate_m(sycl::queue& q, const uint8_t* W_gu, const float* X_rot, float* act_out,
                                       int K) {
    constexpr int N_gu = 2 * SFF;
    const int n_urows = K / 64;
    const auto* qp = reinterpret_cast<const uint32_t*>(W_gu);
    const auto* up = reinterpret_cast<const uint16_t*>(W_gu + b70::xebit4_u_offset(N_gu, K));
    const auto* dr = reinterpret_cast<const float*>(W_gu + b70::xebit4_d_offset(N_gu, K));
    constexpr int NT = 8, KS = 8;
    constexpr int R = (SFF == 128) ? 1
                    : (SFF == 256 ? ((M_CONST == 6 || M_CONST == 8) ? 2 : 1)
                                  : ((M_CONST == 8) ? 2 : 1));
    constexpr int n_tiles = SFF / NT;
    constexpr int n_wgs = n_tiles * (M_CONST / R);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * 8u, 8u),
        ShexpGateUpRowSplitKernel<R, NT, KS, true>{qp, up, dr, X_rot, act_out, SFF, K, n_urows});
}

// ---- Shared-expert down single-launch row-group candidate ----
template <int ROWS, int SFF, int TPW>
SYCL_ESIMD_FUNCTION inline void shexp_down_rows(
    const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* act, const int8_t* signs, const float* x,
    const float* wg_gate, float* dst, int first, int tile, int lid) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr int NT = 16, KS = SFF / 64, WG = TPW * KS, BLKS = SFF / 128, E = 2048;
    constexpr uint32_t ACT = ROWS * 16 * 4, RED = ACT + ROWS * SFF * 4;
    const int lt = lid / KS, ks = lid % KS, n0 = (tile * TPW + lt) * NT;
    const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(up + static_cast<size_t>(ks) * E + n0);
    es::simd<uint32_t, NT> qw[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) qw[r] = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(ks * 8 + r) * E + n0);
    for (int p = lid; p < 16; p += WG) {
        const es::simd<float, 64> w0 = es::block_load<float, 64>(wg_gate + p * 128, al);
        const es::simd<float, 64> w1 = es::block_load<float, 64>(wg_gate + p * 128 + 64, al);
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const float* xm = x + static_cast<size_t>(first + m) * E + p * 128;
            const es::simd<float, 64> v = es::block_load<float, 64>(xm, al) * w0 + es::block_load<float, 64>(xm + 64, al) * w1;
            es::slm_scalar_store<float>(static_cast<uint32_t>((m * 16 + p) * 4), es::reduce<float>(v, std::plus<>{}));
        }
    }
    for (int i = lid; i < BLKS * ROWS; i += WG) {
        const int m = i / BLKS, k0 = (i % BLKS) * 128;
        const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k0);
        es::simd<float, 128> v = es::block_load<float, 128>(act + static_cast<size_t>(first + m) * SFF + k0, al);
        b70::detail::fwht_inplace_esimd<128>(v, s8);
        es::slm_block_store<float, 128>(ACT + static_cast<uint32_t>((m * SFF + k0) * 4), v);
    }
    es::barrier();
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const es::simd<float, NT> ug = es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
        es::simd<float, 16> xv[ROWS];
        float sx[ROWS];
        es::simd<float, NT> ga[ROWS];
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            xv[m] = es::slm_block_load<float, 16>(ACT + static_cast<uint32_t>((m * SFF + ks * 64 + g * 16) * 4));
            sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            ga[m] = 0.0f;
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            es::simd<uint32_t, NT> lo4 = qw[2 * g + sub] & 0x0F0F0F0Fu;
            es::simd<uint32_t, NT> hi4 = (qw[2 * g + sub] >> 4u) & 0x0F0F0F0Fu;
            auto lb = lo4.template bit_cast_view<uint8_t>();
            auto hb = hi4.template bit_cast_view<uint8_t>();
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(b));
                const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(b));
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    ga[m] += ql * static_cast<float>(xv[m][sub * 8 + b]);
                    ga[m] += qh * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) acc[m] += (ga[m] - 8.0f * sx[m]) * ug;
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m)
        es::slm_block_store<float, NT>(RED + static_cast<uint32_t>((lid * ROWS + m) * NT * 4), acc[m]);
    es::barrier();
    if (ks != 0) return;
    for (int t = 1; t < KS; ++t)
        #pragma unroll
        for (int m = 0; m < ROWS; ++m)
            acc[m] += es::slm_block_load<float, NT>(RED + static_cast<uint32_t>(((lid + t) * ROWS + m) * NT * 4));
    const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const es::simd<float, 16> dp = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 16 * 4));
        const float gate = 1.0f / (1.0f + es::exp(-es::reduce<float>(dp, std::plus<>{})));
        float* out = dst + static_cast<size_t>(first + m) * E + n0;
        const es::simd<float, NT> prev = es::block_load<float, NT>(out);
        es::block_store<float, NT>(out, prev + (acc[m] * dv) * gate);
    }
}

template <int M, int G, int SFF>
struct ShexpDownCandidateKernel {
    static constexpr int TPW = 1024 / SFF;
    static constexpr int WG = TPW * (SFF / 64);
    static constexpr int R0 = (M + G - 1) / G;
    static constexpr int R1 = M - R0;
    const uint32_t* qp;
    const uint16_t* up;
    const float* dr;
    const float* act;
    const int8_t* signs;
    const float* x;
    const float* gate;
    float* dst;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(static_cast<uint32_t>(R0 * (16 + SFF + WG * 16) * sizeof(float)));
        const int wg = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        if (wg % G == 0) shexp_down_rows<R0, SFF, TPW>(qp, up, dr, act, signs, x, gate, dst, 0, wg / G, lid);
        else if constexpr (G == 2)
            shexp_down_rows<R1, SFF, TPW>(qp, up, dr, act, signs, x, gate, dst, R0, wg / G, lid);
    }
};

template <int M, int SFF>
inline void launch_shexp_down_candidate(sycl::queue& q, const uint8_t* w, const float* act, const int8_t* signs,
                                        const float* x, const float* gate, float* dst) {
    constexpr int G = (M <= (SFF == 512 ? 3 : 1)) ? 1 : 2;
    using K = ShexpDownCandidateKernel<M, G, SFF>;
    constexpr int TPW = 1024 / SFF;
    constexpr int WG = TPW * (SFF / 64);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(128 / TPW) * G * WG, WG),
        K{reinterpret_cast<const uint32_t*>(w),
          reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(2048, SFF)),
          reinterpret_cast<const float*>(w + b70::xebit4_d_offset(2048, SFF)),
          act, signs, x, gate, dst});
}

// ---- HC-up M=5 64-thread row-group candidate (E=2048, 4 streams, Q8_0_P) ----
template <int ROWS>
SYCL_ESIMD_FUNCTION inline void hc_up_rows(const uint8_t* w, const float* lo, const float* xn, const int8_t* signs,
                                           float* cur, float* rot, int first, int blk, int lid, bool do_fwht) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr int E = 2048, N = 4 * E;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(N) * 256u);
    const int e = blk * 128 + lid * 2;
    es::simd<uint32_t, 64> q[4][2];
    es::simd<uint16_t, 16> d[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = static_cast<size_t>(s * E + e);
        q[s][0] = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + row * 256u), al);
        q[s][1] = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + row * 256u + 256u), al);
        d[s] = es::block_load<uint16_t, 16>(scales + row * 8u, al);
    }
    es::simd<float, 8> gate[ROWS];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const es::simd<float, 16> df = es::simd<sycl::half, 16>(d[s].template bit_cast_view<sycl::half>());
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto cb = q[s][i].template bit_cast_view<int8_t>();
            es::simd<float, 32> a[2][ROWS];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const es::simd<float, 32> wfd =
                    es::simd<float, 32>(cb.template select<32, 1>(j * 32)) * float(df[i * 8 + j]);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const es::simd<float, 32> lv = es::block_load<float, 32>(lo + static_cast<size_t>(first + m) * 256u + j * 32, al);
                    if ((j & 3) == 0) a[j >> 2][m] = wfd * lv;
                    else              a[j >> 2][m] += wfd * lv;
                }
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) gate[m][i * 4 + s] = es::reduce<float>(a[0][m] + a[1][m], std::plus<>{});
        }
    }
    if (do_fwht) {
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            gate[m] = 1.0f / (1.0f + es::exp(-gate[m]));
            es::slm_block_store<float, 8>(static_cast<uint32_t>((m * 512 + lid * 8) * sizeof(float)), gate[m]);
        }
        es::barrier();
        if (lid >= ROWS) return;
        const size_t row = static_cast<size_t>(first + lid);
        es::simd<float, 128> v;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const es::simd<float, 128> xv = es::block_load<float, 128>(xn + row * N + s * E + blk * 128, al);
            es::simd<float, 128> g;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                es::simd<float, 128> part = es::slm_block_load<float, 128>(static_cast<uint32_t>((lid * 512 + p * 128) * sizeof(float)));
                g.template select<32, 1>(p * 32) = part.template select<32, 4>(s);
            }
            if (s == 0) v = xv * g;
            else        v = sycl::ext::intel::experimental::esimd::fma(xv, g, v);
        }
        v *= 0.25f;
        es::block_store<float, 128>(cur + row * E + blk * 128, v, al);
        const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + blk * 128);
        b70::detail::fwht_inplace_esimd<128>(v, s8);
        es::block_store<float, 128>(rot + row * E + blk * 128, v, al);
    } else {
        // cur-only: same gate math, no FWHT/rot store (for the TP=2 non-fused HC-up path)
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            gate[m] = 1.0f / (1.0f + es::exp(-gate[m]));
            es::slm_block_store<float, 8>(static_cast<uint32_t>((m * 512 + lid * 8) * sizeof(float)), gate[m]);
        }
        es::barrier();
        if (lid >= ROWS) return;
        const size_t row = static_cast<size_t>(first + lid);
        es::simd<float, 128> v;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const es::simd<float, 128> xv = es::block_load<float, 128>(xn + row * N + s * E + blk * 128, al);
            es::simd<float, 128> g;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                es::simd<float, 128> part = es::slm_block_load<float, 128>(static_cast<uint32_t>((lid * 512 + p * 128) * sizeof(float)));
                g.template select<32, 1>(p * 32) = part.template select<32, 4>(s);
            }
            if (s == 0) v = xv * g;
            else        v = sycl::ext::intel::experimental::esimd::fma(xv, g, v);
        }
        v *= 0.25f;
        es::block_store<float, 128>(cur + row * E + blk * 128, v, al);
    }
}

struct HcUpM5CandidateKernel {
    const uint8_t* w;
    const float *lo, *xn;
    const int8_t* signs;
    float *cur, *rot;
    int do_fwht;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(3 * 512 * sizeof(float));
        const int wg = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        if ((wg & 1) == 0) hc_up_rows<3>(w, lo, xn, signs, cur, rot, 0, wg >> 1, lid, do_fwht != 0);
        else               hc_up_rows<2>(w, lo, xn, signs, cur, rot, 3, wg >> 1, lid, do_fwht != 0);
    }
};

inline void launch_hc_up_candidate(sycl::queue& q, const uint8_t* w, const float* lo, const float* xn,
                                   const int8_t* signs, float* cur, float* rot, bool do_fwht) {
    q.parallel_for(sycl::nd_range<1>(32 * 64, 64),
        HcUpM5CandidateKernel{w, lo, xn, signs, cur, rot, do_fwht ? 1 : 0});
}

} // namespace probe

namespace {
constexpr int HID = 2048;
constexpr int E = 2048;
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

void fill_shexp_gu(std::vector<uint8_t>& bank, int sff, uint32_t seed) {
    const int N = 2 * sff, K = HID;
    const size_t eb = b70::xebit4_expert_bytes(N, K);
    bank.assign(eb, 0);
    const size_t u_off = b70::xebit4_u_offset(N, K);
    const size_t d_off = b70::xebit4_d_offset(N, K);
    const size_t q_bytes = static_cast<size_t>(K / 8) * static_cast<size_t>(N) * 4u;
    const size_t u_bytes = static_cast<size_t>(K / 64) * static_cast<size_t>(N) * 2u;
    std::mt19937 rng(seed);
    for (size_t i = 0; i < q_bytes; ++i) bank[i] = static_cast<uint8_t>(rng());
    uint16_t* up = reinterpret_cast<uint16_t*>(bank.data() + u_off);
    for (size_t i = 0; i < u_bytes / 2; ++i) up[i] = static_cast<uint16_t>(rng());
    float* dr = reinterpret_cast<float*>(bank.data() + d_off);
    std::uniform_real_distribution<float> df(0.005f, 0.05f);
    for (int i = 0; i < N; ++i) dr[i] = df(rng);
}

void fill_shexp_down(std::vector<uint8_t>& bank, int sff, uint32_t seed) {
    const int N = E, K = sff;
    const size_t eb = b70::xebit4_expert_bytes(N, K);
    bank.assign(eb, 0);
    const size_t u_off = b70::xebit4_u_offset(N, K);
    const size_t d_off = b70::xebit4_d_offset(N, K);
    const size_t q_bytes = static_cast<size_t>(K / 8) * static_cast<size_t>(N) * 4u;
    const size_t u_bytes = static_cast<size_t>(K / 64) * static_cast<size_t>(N) * 2u;
    std::mt19937 rng(seed);
    for (size_t i = 0; i < q_bytes; ++i) bank[i] = static_cast<uint8_t>(rng());
    uint16_t* up = reinterpret_cast<uint16_t*>(bank.data() + u_off);
    for (size_t i = 0; i < u_bytes / 2; ++i) up[i] = static_cast<uint16_t>(rng());
    float* dr = reinterpret_cast<float*>(bank.data() + d_off);
    std::uniform_real_distribution<float> df(0.005f, 0.05f);
    for (int i = 0; i < N; ++i) dr[i] = df(rng);
}

std::vector<uint8_t> make_hc_q8p(uint32_t seed) {
    const int N = 4 * E;
    const size_t total = static_cast<size_t>(N) * 272u;
    std::vector<uint8_t> w(total, 0);
    std::mt19937 rng(seed);
    for (int row = 0; row < N; ++row) {
        uint8_t* qrow = w.data() + static_cast<size_t>(row) * 256u;
        for (int i = 0; i < 256; ++i) qrow[i] = static_cast<uint8_t>(rng());
        uint16_t* drow = reinterpret_cast<uint16_t*>(w.data() + static_cast<size_t>(N) * 256u + static_cast<size_t>(row) * 16u);
        std::uniform_real_distribution<float> sf(0.002f, 0.02f);
        for (int i = 0; i < 8; ++i) {
            sycl::half h = static_cast<sycl::half>(sf(rng));
            drow[i] = *reinterpret_cast<uint16_t*>(&h);
        }
    }
    return w;
}

struct Stat { double med = 0, mn = 0, mx = 0; };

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
        const bool flip = (r & 1) != 0;
        if (!flip) { va.push_back(time_calls(q, calls, a)); vb.push_back(time_calls(q, calls, b)); }
        else       { vb.push_back(time_calls(q, calls, b)); va.push_back(time_calls(q, calls, a)); }
    }
    auto stat = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return Stat{v[v.size() / 2], v.front(), v.back()};
    };
    const Stat sa = stat(va), sb = stat(vb);
    std::printf("  %-34s ref=%7.2f us cand=%7.2f us speedup=%5.3fx (ref[min=%.2f max=%.2f] cand[min=%.2f max=%.2f])\n",
                tag, sa.med, sb.med, sa.med / sb.med, sa.mn, sa.mx, sb.mn, sb.mx);
    std::fflush(stdout);
}

template <int M>
void run_gate_up_case(sycl::queue& q,
                      const std::vector<std::vector<uint8_t>>& hbanks,
                      const std::vector<const uint8_t*>& dbanks,
                      int sff) {
    const int N_gu = 2 * sff;
    const size_t act_n = static_cast<size_t>(M) * sff;
    std::mt19937 rng(400 + M * 17 + sff);
    std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
    std::vector<float> xrot(static_cast<size_t>(M) * HID);
    for (auto& v : xrot) v = dv(rng);
    Buf b{q};
    float* d_xrot = static_cast<float*>(b.alloc(xrot.size() * 4, xrot.data()));
    float* out_ref = static_cast<float*>(b.alloc(act_n * 4));
    float* out_cand = static_cast<float*>(b.alloc(act_n * 4));

    auto ref = [&](const uint8_t* w, float* out) {
        const auto* qp = reinterpret_cast<const uint32_t*>(w);
        const auto* up = reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(N_gu, HID));
        const auto* dr = reinterpret_cast<const float*>(w + b70::xebit4_d_offset(N_gu, HID));
        const int n_urows = HID / 64;
        if (sff <= 256) {
            const int n_tiles = sff / 8;
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 8u, 8u),
                b70::ShexpGateUpSwigluXeBit4EsimdKernel<M, 8, 8>{qp, up, dr, d_xrot, out, sff, HID, n_urows});
        } else {
            const int n_tiles = sff / 16;
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 8u, 8u),
                b70::ShexpGateUpSwigluXeBit4EsimdKernel<M, 16, 8>{qp, up, dr, d_xrot, out, sff, HID, n_urows});
        }
    };
    auto cand = [&](const uint8_t* w, float* out) {
        if (sff == 128)      probe::launch_gate_up_candidate_m<M, 128>(q, w, d_xrot, out, HID);
        else if (sff == 256) probe::launch_gate_up_candidate_m<M, 256>(q, w, d_xrot, out, HID);
        else                 probe::launch_gate_up_candidate_m<M, 512>(q, w, d_xrot, out, HID);
    };

    ref(dbanks[0], out_ref);
    cand(dbanks[0], out_cand);
    q.wait();
    std::vector<float> hr(act_n), hc(act_n);
    q.memcpy(hr.data(), out_ref, act_n * 4).wait();
    q.memcpy(hc.data(), out_cand, act_n * 4).wait();
    check(std::memcmp(hr.data(), hc.data(), act_n * 4) == 0, "gate_up parity");
    if (std::memcmp(hr.data(), hc.data(), act_n * 4) != 0) {
        std::printf("  gate_up M=%d sff=%d first diff:\n", M, sff);
        for (size_t i = 0; i < act_n; ++i) {
            if (std::memcmp(&hr[i], &hc[i], 4) != 0) {
                std::printf("    i=%zu ref=%.9g(%08x) cand=%.9g(%08x)\n", i, hr[i],
                            *reinterpret_cast<uint32_t*>(&hr[i]), hc[i], *reinterpret_cast<uint32_t*>(&hc[i]));
                break;
            }
        }
    }
    char tag[96];
    std::snprintf(tag, sizeof(tag), "gate_up M=%d sff=%d (32 banks)", M, sff);
    bench_pair(q, tag,
               [&](int bi) { ref(dbanks[bi], out_ref); },
               [&](int bi) { cand(dbanks[bi], out_cand); });
}

template <int M, int SFF>
void run_down_case(sycl::queue& q,
                   const std::vector<std::vector<uint8_t>>& hbanks,
                   const std::vector<const uint8_t*>& dbanks) {
    constexpr int sff = SFF;
    const size_t out_n = static_cast<size_t>(M) * E;
    std::mt19937 rng(700 + M * 19 + sff);
    std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
    std::vector<float> act(static_cast<size_t>(M) * sff), x(out_n), gate(E), dst0(out_n);
    for (auto& v : act) v = dv(rng);
    for (auto& v : x) v = dv(rng);
    for (auto& v : gate) v = dv(rng);
    for (auto& v : dst0) v = dv(rng);
    const auto signs_h = b70::xebit4_generate_signs(sff, 4242);
    Buf b{q};
    float* d_act = static_cast<float*>(b.alloc(act.size() * 4, act.data()));
    float* d_x = static_cast<float*>(b.alloc(x.size() * 4, x.data()));
    float* d_gate = static_cast<float*>(b.alloc(gate.size() * 4, gate.data()));
    float* d_dst_ref = static_cast<float*>(b.alloc(out_n * 4, dst0.data()));
    float* d_dst_cand = static_cast<float*>(b.alloc(out_n * 4, dst0.data()));
    int8_t* d_signs = static_cast<int8_t*>(b.alloc(static_cast<size_t>(sff), signs_h.data()));
    float* d_wg_scratch = nullptr;
    float* d_gate_scratch = nullptr;
    if constexpr (SFF == 512 && M >= 6) {
        d_wg_scratch = static_cast<float*>(b.alloc(static_cast<size_t>(M) * 512 * 4));
        d_gate_scratch = static_cast<float*>(b.alloc(static_cast<size_t>(M) * 4));
    }

    auto ref_fused = [&](const uint8_t* w, float* dst) {
        constexpr int KS = sff / 64;
        constexpr int TPW = 8 / KS;
        constexpr size_t n_wgs = static_cast<size_t>(E / (16 * TPW));
        const auto* qp = reinterpret_cast<const uint32_t*>(w);
        const auto* up = reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(E, sff));
        const auto* dr = reinterpret_cast<const float*>(w + b70::xebit4_d_offset(E, sff));
        q.parallel_for(sycl::nd_range<1>(n_wgs * 8u, 8u),
            b70::ShexpDownGateAddXeBit4EsimdKernel<M, sff>{
                qp, up, dr, d_act, d_signs, d_x, d_gate, dst, E, 0});
    };
    auto ref_prod = [&](const uint8_t* w, float* dst) {
        if constexpr (SFF == 512 && M >= 6) {
            const auto* qp = reinterpret_cast<const uint32_t*>(w);
            const auto* up = reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(E, sff));
            const auto* dr = reinterpret_cast<const float*>(w + b70::xebit4_d_offset(E, sff));
            q.parallel_for(sycl::nd_range<1>(8u, 8u),
                b70::w8g_xebit4::ShexpPrepW8GKernel<M>{d_act, d_signs, d_x, d_gate, d_wg_scratch, d_gate_scratch, 0});
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2 * (E / 16)) * 8u, 8u),
                b70::w8g_xebit4::ShexpDownW8GKernel<M>{qp, up, dr, d_wg_scratch, d_gate_scratch, dst, E});
        } else {
            ref_fused(w, dst);
        }
    };
    auto cand = [&](const uint8_t* w, float* dst) {
        probe::launch_shexp_down_candidate<M, SFF>(q, w, d_act, d_signs, d_x, d_gate, dst);
    };

    // Parity: candidate == fused reference (and == production two-launch at sff=512 M=6..8).
    std::vector<float> ref0(out_n), refp(out_n), cand0(out_n);
    q.memcpy(d_dst_ref, dst0.data(), out_n * 4);
    q.memcpy(d_dst_cand, dst0.data(), out_n * 4);
    ref_fused(dbanks[0], d_dst_ref);
    cand(dbanks[0], d_dst_cand);
    q.wait();
    q.memcpy(ref0.data(), d_dst_ref, out_n * 4).wait();
    q.memcpy(cand0.data(), d_dst_cand, out_n * 4).wait();
    char what[96];
    std::snprintf(what, sizeof(what), "down M=%d sff=%d parity", M, sff);
    check(std::memcmp(ref0.data(), cand0.data(), out_n * 4) == 0, what);
    if (std::memcmp(ref0.data(), cand0.data(), out_n * 4) != 0) {
        for (size_t i = 0; i < out_n; ++i) {
            if (std::memcmp(&ref0[i], &cand0[i], 4) != 0) {
                std::printf("    i=%zu ref=%.9g(%08x) cand=%.9g(%08x)\n", i, ref0[i],
                            *reinterpret_cast<uint32_t*>(&ref0[i]), cand0[i], *reinterpret_cast<uint32_t*>(&cand0[i]));
                break;
            }
        }
    }
    if constexpr (SFF == 512 && M >= 6) {
        q.memcpy(d_dst_ref, dst0.data(), out_n * 4);
        ref_prod(dbanks[0], d_dst_ref);
        q.wait();
        q.memcpy(refp.data(), d_dst_ref, out_n * 4).wait();
        std::snprintf(what, sizeof(what), "down M=%d sff=%d w8g parity", M, sff);
        check(std::memcmp(refp.data(), cand0.data(), out_n * 4) == 0, what);
    }

    char tag[96];
    std::snprintf(tag, sizeof(tag), "down M=%d sff=%d (32 banks)", M, sff);
    bench_pair(q, tag,
               [&](int bi) { ref_prod(dbanks[bi], d_dst_ref); },
               [&](int bi) { cand(dbanks[bi], d_dst_cand); });
}

void run_hc_case(sycl::queue& q) {
    constexpr int M = 5;
    const size_t lo_n = static_cast<size_t>(M) * 256;
    const size_t xn_n = static_cast<size_t>(M) * 4 * E;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
    std::vector<float> lo(lo_n), xn(xn_n);
    for (auto& v : lo) v = dv(rng);
    for (auto& v : xn) v = dv(rng);
    const auto signs_h = b70::xebit4_generate_signs(E, 777);

    // One weight bank for HC (32-bank rotation is also emulated by cyclic overwrite? use 8 banks to limit host fill).
    constexpr int HCB = 8;
    std::vector<std::vector<uint8_t>> hw;
    for (int i = 0; i < HCB; ++i) hw.push_back(make_hc_q8p(10000 + i));
    Buf b{q};
    std::vector<const uint8_t*> dw;
    for (const auto& v : hw) dw.push_back(static_cast<const uint8_t*>(b.alloc(v.size(), v.data())));
    float* d_lo = static_cast<float*>(b.alloc(lo_n * 4, lo.data()));
    float* d_xn = static_cast<float*>(b.alloc(xn_n * 4, xn.data()));
    int8_t* d_signs = static_cast<int8_t*>(b.alloc(E, signs_h.data()));
    float* cur_ref = static_cast<float*>(b.alloc(static_cast<size_t>(M) * E * 4));
    float* cur_cand = static_cast<float*>(b.alloc(static_cast<size_t>(M) * E * 4));
    float* rot_ref = static_cast<float*>(b.alloc(static_cast<size_t>(M) * E * 4));
    float* rot_cand = static_cast<float*>(b.alloc(static_cast<size_t>(M) * E * 4));

    // TP=1 public fused HC+FWHT vs candidate fused.
    auto tp1_ref = [&](const uint8_t* w) {
        q.parallel_for(sycl::nd_range<1>(16u * 64u, 64u),
            b70::HcUpPreMeanFwhtQ8PEsimdKernel<5, 64>{w, d_lo, d_xn, d_signs, cur_ref, rot_ref, E});
    };
    auto hc_cand_fwht = [&](const uint8_t* w) {
        probe::launch_hc_up_candidate(q, w, d_lo, d_xn, d_signs, cur_cand, rot_cand, true);
    };
    auto tp2_ref = [&](const uint8_t* w) {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>((E + 7) / 8) * 8u, 8u),
            b70::HcUpPreMeanQ8PEsimdKernel<5>{w, d_lo, d_xn, cur_ref, E});
    };
    auto hc_cand_cur = [&](const uint8_t* w) {
        probe::launch_hc_up_candidate(q, w, d_lo, d_xn, d_signs, cur_cand, rot_cand, false);
    };

    tp1_ref(dw[0]);
    hc_cand_fwht(dw[0]);
    q.wait();
    std::vector<float> a(static_cast<size_t>(M) * E), c(a.size()), ar(a.size()), cr(a.size());
    q.memcpy(a.data(), cur_ref, a.size() * 4).wait();
    q.memcpy(c.data(), cur_cand, c.size() * 4).wait();
    q.memcpy(ar.data(), rot_ref, ar.size() * 4).wait();
    q.memcpy(cr.data(), rot_cand, cr.size() * 4).wait();
    check(std::memcmp(a.data(), c.data(), a.size() * 4) == 0, "hc_up M=5 fused cur parity");
    check(std::memcmp(ar.data(), cr.data(), ar.size() * 4) == 0, "hc_up M=5 fused rot parity");
    if (std::memcmp(a.data(), c.data(), a.size() * 4) != 0) {
        for (size_t i = 0; i < a.size(); ++i)
            if (std::memcmp(&a[i], &c[i], 4) != 0) {
                std::printf("    cur i=%zu ref=%.9g cand=%.9g\n", i, a[i], c[i]); break;
            }
    }
    if (std::memcmp(ar.data(), cr.data(), ar.size() * 4) != 0) {
        for (size_t i = 0; i < ar.size(); ++i)
            if (std::memcmp(&ar[i], &cr[i], 4) != 0) {
                std::printf("    rot i=%zu ref=%.9g cand=%.9g\n", i, ar[i], cr[i]); break;
            }
    }
    tp2_ref(dw[0]);
    hc_cand_cur(dw[0]);
    q.wait();
    std::vector<float> bcur(a.size()), ccur(a.size());
    q.memcpy(bcur.data(), cur_ref, a.size() * 4).wait();
    q.memcpy(ccur.data(), cur_cand, c.size() * 4).wait();
    check(std::memcmp(bcur.data(), a.data(), a.size() * 4) == 0, "hc_up M=5 tp2==tp1 cur parity");
    check(std::memcmp(bcur.data(), ccur.data(), a.size() * 4) == 0, "hc_up M=5 cur-only parity");

    auto run_pair = [&](const char* tag, auto fa, auto fb) {
        std::vector<double> va, vb;
        for (int r = 0; r < 9; ++r) {
            auto one = [&](auto fn) {
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 64; ++i) fn(dw[i % HCB]);
                q.wait();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 64.0;
            };
            if ((r & 1) == 0) { va.push_back(one(fa)); vb.push_back(one(fb)); }
            else              { vb.push_back(one(fb)); va.push_back(one(fa)); }
        }
        std::sort(va.begin(), va.end());
        std::sort(vb.begin(), vb.end());
        const double ma = va[va.size() / 2], mb = vb[vb.size() / 2];
        std::printf("  %-34s ref=%7.2f us cand=%7.2f us speedup=%5.3fx\n", tag, ma, mb, ma / mb);
    };
    run_pair("hc_up M=5 fused (TP1, 8 banks)", tp1_ref, hc_cand_fwht);
    run_pair("hc_up M=5 cur-only (TP2, 8 banks)", tp2_ref, hc_cand_cur);
}

} // namespace

int main() {
    try {
        auto gpus = b70::enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("[SKIP] no GPU\n"); return 0; }
        sycl::queue q(gpus[0], sycl::property::queue::in_order{});
        std::printf("device: %s\n", gpus[0].get_info<sycl::info::device::name>().c_str());
        b70::xebit4_set_multi_gpu(true);
        for (int sff : {128, 256, 512}) {
            std::vector<std::vector<uint8_t>> gu_banks(NBANKS), dn_banks(NBANKS);
            for (int i = 0; i < NBANKS; ++i) {
                fill_shexp_gu(gu_banks[i], sff, 1000u + static_cast<uint32_t>(sff * 100 + i));
                fill_shexp_down(dn_banks[i], sff, 2000u + static_cast<uint32_t>(sff * 100 + i));
            }
            Buf b{q};
            std::vector<const uint8_t*> dgu, ddn;
            for (int i = 0; i < NBANKS; ++i) {
                dgu.push_back(static_cast<const uint8_t*>(b.alloc(gu_banks[i].size(), gu_banks[i].data())));
                ddn.push_back(static_cast<const uint8_t*>(b.alloc(dn_banks[i].size(), dn_banks[i].data())));
            }
            q.wait();
            run_gate_up_case<2>(q, gu_banks, dgu, sff);
            run_gate_up_case<3>(q, gu_banks, dgu, sff);
            run_gate_up_case<4>(q, gu_banks, dgu, sff);
            run_gate_up_case<5>(q, gu_banks, dgu, sff);
            run_gate_up_case<6>(q, gu_banks, dgu, sff);
            run_gate_up_case<7>(q, gu_banks, dgu, sff);
            run_gate_up_case<8>(q, gu_banks, dgu, sff);
            if (sff == 128) {
                run_down_case<2, 128>(q, dn_banks, ddn); run_down_case<3, 128>(q, dn_banks, ddn);
                run_down_case<4, 128>(q, dn_banks, ddn); run_down_case<5, 128>(q, dn_banks, ddn);
                run_down_case<6, 128>(q, dn_banks, ddn); run_down_case<7, 128>(q, dn_banks, ddn);
                run_down_case<8, 128>(q, dn_banks, ddn);
            } else if (sff == 256) {
                run_down_case<2, 256>(q, dn_banks, ddn); run_down_case<3, 256>(q, dn_banks, ddn);
                run_down_case<4, 256>(q, dn_banks, ddn); run_down_case<5, 256>(q, dn_banks, ddn);
                run_down_case<6, 256>(q, dn_banks, ddn); run_down_case<7, 256>(q, dn_banks, ddn);
                run_down_case<8, 256>(q, dn_banks, ddn);
            } else {
                run_down_case<2, 512>(q, dn_banks, ddn); run_down_case<3, 512>(q, dn_banks, ddn);
                run_down_case<4, 512>(q, dn_banks, ddn); run_down_case<5, 512>(q, dn_banks, ddn);
                run_down_case<6, 512>(q, dn_banks, ddn); run_down_case<7, 512>(q, dn_banks, ddn);
                run_down_case<8, 512>(q, dn_banks, ddn);
            }
        }
        run_hc_case(q);
        std::printf("%s (failures=%d)\n",
                    failures == 0 ? "SHEXP M8 WORK SPLIT PROBE PASSED" : "SHEXP M8 WORK SPLIT PROBE FAILED",
                    failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FATAL: %s\n", e.what());
        return 2;
    }
}
