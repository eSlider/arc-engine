#pragma once
// Standalone isolated probe for a dense XeBit4 W8A8 (int8 activation x int8 weight)
// prefill GEMM (issue #182, clean negative). Not wired into the engine; kept for
// the bounded xebit4_dense_int8_probe_gpu_test.cpp measurement.
//
// XeBit4 integer weights (q - 8) * (u + 1) are exact in int8 ([-128, 112]), so
// the 4-bit packed weights unpack directly into int8 VNNI DPAS B tiles. The
// activation path consumes the already FWHT-128-rotated FP16 P_rot plane that
// the production HC-up prefill kernel emits for launch_xebit4_gemm(reuse_rot).
// Candidate: one per-row int8 quant kernel (P_rot -> Xi8 + Sx) followed by one
// int8 DPAS kernel (INT8 x INT8 -> INT32, GEMM-like, grf_size<128>, 4 KiB SLM).
#include "gguf.hpp"
#include "platform.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cstdint>

namespace b70::xebit4_dense_int8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>};
}

// P_rot [Mpad, K] FP16 (rows [M, Mpad) zero) -> Xi8 [Mpad, K] int8 + Sx [Mpad].
// Per-row amax over the full rotated row; rows >= M get zero int8 and Sx = 0.
struct RotF16QuantKernel {
    const sycl::half* P;
    int8_t* Xi8;
    float* Sx;
    int M, Mpad, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        const int m = static_cast<int>(it.get_global_id(0));
        if (m >= Mpad) return;
        const int nblk = K >> 7;
        const size_t row = static_cast<size_t>(m) * static_cast<size_t>(K);
        if (m >= M) {
            const es::simd<int8_t, 128> z = 0;
            for (int blk = 0; blk < nblk; ++blk)
                es::block_store<int8_t, 128>(Xi8 + row + static_cast<size_t>(blk << 7), z, al);
            Sx[m] = 0.0f;
            return;
        }
        float amax = 0.0f;
        for (int blk = 0; blk < nblk; ++blk) {
            const size_t off = row + static_cast<size_t>(blk << 7);
            const es::simd<hf, 128> h = es::block_load<hf, 128>(P + off, al);
            const es::simd<float, 128> v = es::simd<float, 128>(h);
            const float bm = es::hmax<float>(es::max<float>(v, -v));
            if (bm > amax) amax = bm;
        }
        if (!(amax > 1e-12f)) amax = 1e-12f;
        const float inv = 127.0f / amax;
        Sx[m] = amax / 127.0f;
        for (int blk = 0; blk < nblk; ++blk) {
            const size_t off = row + static_cast<size_t>(blk << 7);
            const es::simd<hf, 128> h = es::block_load<hf, 128>(P + off, al);
            es::simd<float, 128> qf = es::simd<float, 128>(h) * inv;
            qf = es::min<float>(es::max<float>(qf, -127.0f), 127.0f);
            qf = es::rnde<float>(qf);
            const es::simd<int8_t, 128> q8 = es::saturate<int8_t>(qf);
            es::block_store<int8_t, 128>(Xi8 + off, q8, al);
        }
    }
};

// Dense XeBit4 W8A8 prefill GEMM: Y[M,N] = (Xi8[M,K] * Sx[M]) @ (W_xebit4^T) * d_row[N].
// Geometry mirrors EsimdXeBit4XmxV2Kernel<false> (WG=8, BM_WG=128, BN_WG=64,
// 4 M tiles x 2 N tiles per thread, grf_size<128>). B tiles are unpacked to
// int8 VNNI [8][16][4] in SLM (4 KiB per K=64 step; half the FP16 V2 bytes).
struct XeBit4DenseInt8XmxKernel {
    static constexpr int TM = 4;
    static constexpr int TN = 2;
    static constexpr int WG_N = 2;
    static constexpr int WG_M = 4;
    static constexpr int BM_WG = TM * 8 * WG_M;   // 128
    static constexpr int BN_WG = TN * 16 * WG_N;  // 64
    static constexpr uint32_t BUF_BYTES = 8u * 512u; // 2 K halves x 4 col tiles x 512 B
    static constexpr uint32_t SLM_BYTES = BUF_BYTES;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int8_t* Xi8;
    const float* Sx;
    float* Y;
    int N, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    SYCL_ESIMD_FUNCTION static es::simd<int8_t, 512> unpack_u4(
        es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
        es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
        es::simd<uint16_t, 16> uw, int half
    ) {
        const es::simd<uint32_t, 16> uw32 = es::simd<uint32_t, 16>(uw);
        const es::simd<uint32_t, 16> u0 =
            ((uw32 >> static_cast<uint16_t>(8 * half)) & 0xFu) + 1u;
        const es::simd<uint32_t, 16> u1 =
            ((uw32 >> static_cast<uint16_t>(8 * half + 4)) & 0xFu) + 1u;
        auto s8_from_u4 = [](es::simd<uint32_t, 16> nib, es::simd<uint32_t, 16> u)
            SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, 16> {
            // (nib - 8) * u in [-128, 112] as signed byte; no byte carry/borrow.
            return (nib * u + (0x80808080u - u * 0x08080808u)) ^ 0x80808080u;
        };
        es::simd<int8_t, 512> b;
        auto emit = [&](int word_idx, es::simd<uint32_t, 16> word) SYCL_ESIMD_FUNCTION {
            b.template select<64, 1>(word_idx * 64) = word.template bit_cast_view<int8_t>();
        };
        const es::simd<uint32_t, 16> mlo = 0x0F0F0F0Fu;
        emit(0, s8_from_u4(w0 & mlo, u0));
        emit(1, s8_from_u4((w0 >> 4u) & mlo, u0));
        emit(2, s8_from_u4(w1 & mlo, u0));
        emit(3, s8_from_u4((w1 >> 4u) & mlo, u0));
        emit(4, s8_from_u4(w2 & mlo, u1));
        emit(5, s8_from_u4((w2 >> 4u) & mlo, u1));
        emit(6, s8_from_u4(w3 & mlo, u1));
        emit(7, s8_from_u4((w3 >> 4u) & mlo, u1));
        return b;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int lm = static_cast<int>(it.get_local_id(1));
        const int gn = static_cast<int>(it.get_group(0));
        const int n0 = (gn * WG_N + ln) * (TN * 16);
        const int m0 = (static_cast<int>(it.get_group(1)) * WG_M + lm) * (TM * 8);
        const size_t N_sz = static_cast<size_t>(N);
        const unsigned q_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned q_surf_h = static_cast<unsigned>(K / 8) - 1u;
        const unsigned x_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(Mpad) - 1u;
        const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<int32_t, 128> acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = 0;
        }

        auto store_b = [](uint32_t off, es::simd<int8_t, 512> b) SYCL_ESIMD_FUNCTION {
            es::slm_block_store<int8_t, 256>(off, b.template select<256, 1>(0));
            es::slm_block_store<int8_t, 256>(off + 256u, b.template select<256, 1>(256));
        };
        auto load_b = [](uint32_t off) SYCL_ESIMD_FUNCTION -> es::simd<int8_t, 512> {
            es::simd<int8_t, 512> b;
            b.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(off);
            b.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(off + 256u);
            return b;
        };

        const int tid = lm * WG_N + ln;
        const int nt = tid & 3;
        const int half = tid >> 2;
        const int pn = gn * BN_WG + nt * 16;

        for (int ur = 0; ur < K / 64; ++ur) {
            const int pr = ur * 8 + half * 4;
            const auto uw = es::block_load<uint16_t, 16>(
                u_pack + static_cast<size_t>(ur) * N_sz + static_cast<size_t>(pn));
            auto w = esx::lsc_load_2d<uint32_t, 16, 4, 1, false, false>(
                q_pack, q_surf_w, q_surf_h, q_surf_w, pn, pr);
            const es::simd<int8_t, 512> b = unpack_u4(
                w.template select<16, 1>(0), w.template select<16, 1>(16),
                w.template select<16, 1>(32), w.template select<16, 1>(48), uw, half);
            const uint32_t dst = static_cast<uint32_t>(half * 4 + nt) * 512u;
            store_b(dst, b);
            es::barrier();

            if (m0 < M) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<int8_t, 256> a[TM];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        a[mi] = esx::lsc_load_2d<int8_t, 32, 8, 1, false, false>(
                            Xi8, x_surf_w, x_surf_h, x_surf_w, ur * 64 + h * 32, m0 + mi * 8);
                    }
                    const uint32_t src = static_cast<uint32_t>(h * 4 + ln * 2) * 512u;
                    es::simd<int8_t, 512> bb = load_b(src);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi)
                        acc[mi][0] = xmx::dpas<8, 8, int32_t>(acc[mi][0], bb, a[mi]);
                    bb = load_b(src + 512u);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi)
                        acc[mi][1] = xmx::dpas<8, 8, int32_t>(acc[mi][1], bb, a[mi]);
                }
            }
            es::barrier();
        }

        if (m0 < M) {
            const es::simd<float, 16> dr0 = es::block_load<float, 16>(d_row + n0);
            const es::simd<float, 16> dr1 = es::block_load<float, 16>(d_row + n0 + 16);
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const int mt = m0 + mi * 8;
                const es::simd<float, 8> sxv = es::block_load<float, 8>(Sx + mt);
                es::simd<float, 128> f0 = es::simd<float, 128>(acc[mi][0]);
                es::simd<float, 128> f1 = es::simd<float, 128>(acc[mi][1]);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sx = sxv[r];
                    f0.template select<16, 1>(r * 16) = f0.template select<16, 1>(r * 16) * (dr0 * sx);
                    f1.template select<16, 1>(r * 16) = f1.template select<16, 1>(r * 16) * (dr1 * sx);
                }
                if (mt + 8 <= M) {
                    esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, mt, f0);
                    esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0 + 16, mt, f1);
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (mt + r < M) {
                            float* yrow = Y + static_cast<size_t>(mt + r) * N_sz + n0;
                            es::block_store<float, 16>(yrow, f0.template select<16, 1>(r * 16));
                            es::block_store<float, 16>(yrow + 16, f1.template select<16, 1>(r * 16));
                        }
                    }
                }
            }
        }
    }
};

inline void launch_rot_f16_quant(
    sycl::queue& q, const sycl::half* P, int8_t* Xi8, float* Sx, int M, int Mpad, int K
) {
    constexpr int WG = 8;
    const size_t glob = ((static_cast<size_t>(Mpad) + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(glob, WG),
                   RotF16QuantKernel{P, Xi8, Sx, M, Mpad, K});
}

inline void launch_xebit4_dense_int8_gemm(
    sycl::queue& q, const uint8_t* W, const int8_t* Xi8, const float* Sx, float* Y,
    int N, int K, int M, int Mpad
) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float*    dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    const int gn = N / XeBit4DenseInt8XmxKernel::BN_WG;
    const int gm = (M + XeBit4DenseInt8XmxKernel::BM_WG - 1) / XeBit4DenseInt8XmxKernel::BM_WG;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * XeBit4DenseInt8XmxKernel::WG_N,
                                         static_cast<size_t>(gm) * XeBit4DenseInt8XmxKernel::WG_M),
                          sycl::range<2>(XeBit4DenseInt8XmxKernel::WG_N, XeBit4DenseInt8XmxKernel::WG_M)),
        XeBit4DenseInt8XmxKernel{qp, up, dr, Xi8, Sx, Y, N, K, M, Mpad});
}

} // namespace b70::xebit4_dense_int8
