#pragma once
// Standalone probe prototype of a Qwen4 HC prefill INT8 Xn / FP32-residual chain
// (balanced flat prefill shape only; not wired into the engine, kept for the
// hc_int8_prefill_probe_gpu_test.cpp negative-result probe).
// Mechanism adapted from the public b70-optimization-lab Wave-26O report.
// Keeps the FP32 residual bit-identical; quantizes normed Xn (per 128 columns) and
// SiLU(lo) (per 64 columns) to signed int8 with per-group scales. Q8_0_P weights stay
// in their stored int8 planar form and run s8 x s8 -> s32 XMX DPAS with the
// 1.5 * 2^23 float-accumulation bias trick (exact for |dot| < 2^22).
// Producer and consumer must come from this header: Xn and lo buffers hold the
// int8+scale layout, not FP32/FP16.
#include "xe2_xebit4.hpp"
#include <algorithm>

namespace b70::hc_int8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kE = 2048, kHc = 4, kXnK = kE * kHc, kLr = 256;
inline constexpr int kMinRows = 192;
inline constexpr uint32_t kHalfMaxBits = 0x477fe000u;   // 65504.0f

inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

inline hf to_half_scalar(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v), a = u & 0x7fffffffu;
    const bool clamp = a > kHalfMaxBits && a <= 0x7f800000u;
    return static_cast<hf>(clamp ? sycl::bit_cast<float>((u & 0x80000000u) | kHalfMaxBits) : v);
}

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<hf, N> to_half(es::simd<float, N> v) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu;
    const es::simd<uint32_t, N> top = (u & 0x80000000u) | kHalfMaxBits;
    u.merge(top, (a > kHalfMaxBits) & (a <= 0x7f800000u));
    const es::simd<float, N> c = u.template bit_cast_view<float>();
    return es::simd<hf, N>(c);
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 64> sigmoid64(es::simd<float, 64> x) {
    es::simd<float, 64> nx = es::min<float>(es::max<float>(-x, -88.0f), 88.0f);
    es::simd<float, 64> kf = es::rnde<float>(nx * 1.4426950408889634f);
    es::simd<int32_t, 64> ki(kf);
    es::simd<float, 64> r = (nx - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
    es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
        + r * (0.0416666679084301f + r * (0.008333333767950535f
        + r * (0.0013888889225199819f + r * 0.00019841270113829523f))))));
    es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
    es::simd<float, 64> ex = p * sc.bit_cast_view<float>();
    ex.merge(0.0f, -x < -88.0f);
    es::simd<float, 64> one = 1.0f;
    es::simd<float, 64> denom = one + ex;
    es::simd<float, 64> y = es::inv(denom);
    y = y + y * (one - denom * y);
    y.merge(0.0f, -x > 88.0f);
    return y;
}

template <class T>
SYCL_ESIMD_FUNCTION inline void store_tile(T* y, int width, int M, int m, int c, es::simd<T, 128> v) {
    if (m + 8 <= M) {
        const unsigned w = static_cast<unsigned>(width * sizeof(T)) - 1u;
        esx::lsc_store_2d<T, 16, 8>(y, w, static_cast<unsigned>(M) - 1u, w, c, m, v);
        return;
    }
    #pragma unroll 1
    for (int r = 0; r < 8; ++r)
        if (m + r < M)
            es::block_store<T, 16>(y + static_cast<size_t>(m + r) * width + c, es::simd<T, 16>(v.template select<16, 1>(r * 16)));
}

inline constexpr int kXnG = 128, kLoG = 64, kXnGroups = kXnK / kXnG, kLoGroups = kLr / kLoG;
inline constexpr float kBias = 12582912.0f;   // 1.5 * 2^23
inline constexpr float kMinTop = 1e-18f;      // a smaller group has this scale and rounds towards zero
inline constexpr uint32_t kNanBits = 0x7fc00000u;

// Xn in d_hc_xn: bytes [M, 8192], then FP32 scales [M, 64]. 8448 of 32768 bytes per row.
struct XnRows {
    int8_t* x;
    float* scale;
    XnRows(void* p, int M) : x(static_cast<int8_t*>(p)), scale(reinterpret_cast<float*>(x + static_cast<size_t>(M) * kXnK)) {}
};
// SiLU(lo) in d_hc_lo: bytes [M, 256], then FP32 [4][rows, a multiple of 32]: [0] = scale[3], [g] = scale[g - 1] / scale[g].
// 272 of 1024 bytes per row.
struct LoRows {
    int8_t* x;
    float* mul;
    int rows;
    LoRows(void* p, int M) : x(static_cast<int8_t*>(p)), mul(reinterpret_cast<float*>(x + static_cast<size_t>(M) * kLr)), rows((M + 31) / 32 * 32) {}
};
static_assert(kXnK + kXnGroups * 4 <= kXnK * 4 && (kLr + kLoGroups * 4) * (kMinRows + 31) <= kLr * 4 * kMinRows);

// ---------------------------------------------------------------------------------------------------------------------
// HcNormFp16Base with a rounded Xn. A sub-group owns 128 consecutive columns, which is one scale group.
template <bool COMBINE>
struct HcNormInt8Base {
    static constexpr int SG = 16, NSG = 16, WG = NSG * SG;
    static_assert(NSG * kXnG == kE);
    float* res;
    const float *block, *inject, *w_norm;
    XnRows xn;
    float eps;
    const float* cvec_dir;
    float cvec_scale;
    int cvec_layer;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static uint32_t bits(const sycl::float4& v) {
        const sycl::uint4 u = v.as<sycl::uint4>() & 0x7fffffffu;
        return sycl::max(sycl::max(u.x(), u.y()), sycl::max(u.z(), u.w()));
    }
    static int8_t round(float v) { return static_cast<int8_t>(sycl::fmin(sycl::fmax(sycl::rint(v), -127.0f), 127.0f)); }
    static sycl::char4 round(const sycl::float4& v, float mul) {
        return sycl::char4(round(v.x() * mul), round(v.y() * mul), round(v.z() * mul), round(v.w() * mul));
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int ms    = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int i0 = sg_id * 32 + lane, i1 = i0 + 16;
        const int m = ms / kHc, s = ms % kHc;

        sycl::float4* r4       = reinterpret_cast<sycl::float4*>(res + static_cast<size_t>(ms) * kE);
        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_norm + static_cast<size_t>(s) * kE);
        sycl::float4 v0 = r4[i0];
        sycl::float4 v1 = r4[i1];
        if constexpr (COMBINE) {
            const float g = 2.0f / (1.0f + sycl::exp(-inject[ms]));
            const sycl::float4* b4 = reinterpret_cast<const sycl::float4*>(block + static_cast<size_t>(m) * kE);
            const sycl::float4 b0 = b4[i0];
            const sycl::float4 b1 = b4[i1];
            v0 = sycl::float4(v0.x() + b0.x() * g, v0.y() + b0.y() * g, v0.z() + b0.z() * g, v0.w() + b0.w() * g);
            v1 = sycl::float4(v1.x() + b1.x() * g, v1.y() + b1.y() * g, v1.z() + b1.z() * g, v1.w() + b1.w() * g);
            if (cvec_dir != nullptr) {
                const sycl::float4* c4 = reinterpret_cast<const sycl::float4*>(
                    cvec_dir + static_cast<size_t>(cvec_layer) * kE);
                const sycl::float4 d0 = c4[i0];
                const sycl::float4 d1 = c4[i1];
                const float dot = v0.x() * d0.x() + v0.y() * d0.y() + v0.z() * d0.z() + v0.w() * d0.w()
                                + v1.x() * d1.x() + v1.y() * d1.y() + v1.z() * d1.z() + v1.w() * d1.w();
                const float sg_d = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_d;
                it.barrier(sycl::access::fence_space::local_space);
                const float qv = cvec_scale * sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                it.barrier(sycl::access::fence_space::local_space);
                v0 = sycl::float4(v0.x() - qv * d0.x(), v0.y() - qv * d0.y(),
                                  v0.z() - qv * d0.z(), v0.w() - qv * d0.w());
                v1 = sycl::float4(v1.x() - qv * d1.x(), v1.y() - qv * d1.y(),
                                  v1.z() - qv * d1.z(), v1.w() - qv * d1.w());
            }
            r4[i0] = v0;
            r4[i1] = v1;
        }
        const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                        + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
        const float part = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) ssum[sg_id] = part;
        it.barrier(sycl::access::fence_space::local_space);
        const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
        const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

        const sycl::float4 n0 = v0 * inv * w4[i0];
        const sycl::float4 n1 = v1 * inv * w4[i1];
        // The largest |n| as bits: NaN > Inf > every number, whatever the FP mode.
        const uint32_t top = sycl::reduce_over_group(sg, sycl::max(bits(n0), bits(n1)), sycl::maximum<uint32_t>());
        const bool nan = top > 0x7f800000u;
        const float mag = sycl::fmax(sycl::bit_cast<float>(sycl::min(top, kHalfMaxBits)), kMinTop);
        const float mul = nan ? 0.0f : 127.0f / mag;
        sycl::char4* y4 = reinterpret_cast<sycl::char4*>(xn.x + static_cast<size_t>(ms) * kE);
        y4[i0] = round(n0, mul);
        y4[i1] = round(n1, mul);
        if (lane == 0) xn.scale[static_cast<size_t>(ms) * NSG + sg_id] = nan ? sycl::bit_cast<float>(kNanBits) : mag * (1.0f / 127.0f);
    }
};
using HcCombineNormInt8Kernel = HcNormInt8Base<true>;
using HcNormInt8Kernel        = HcNormInt8Base<false>;

inline sycl::event launch_combine_norm(sycl::queue& q, float* res, const float* block, const float* inject,
                                       const float* w_norm, void* xn, int M, float eps,
                                       const float* cvec_dir = nullptr, float cvec_scale = 0.0f,
                                       int cvec_layer = -1) {
    using K = HcCombineNormInt8Kernel;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(K::NSG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHc * K::WG, K::WG),
                       K{res, block, inject, w_norm, XnRows(xn, M), eps, cvec_dir, cvec_scale, cvec_layer, ssum});
    });
}

// Reads res only.
inline sycl::event launch_norm(sycl::queue& q, const float* res, const float* w_norm, void* xn, int M, float eps) {
    using K = HcNormInt8Kernel;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(K::NSG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHc * K::WG, K::WG),
                       K{const_cast<float*>(res), nullptr, nullptr, w_norm, XnRows(xn, M), eps, nullptr, 0.0f, -1, ssum});
    });
}

// acc[8 rows][16] = acc * mul[row] + add, a step into the next scale group.
SYCL_ESIMD_FUNCTION inline void rescale(es::simd<float, 128>& acc, es::simd<float, 8> mul, es::simd<float, 16> add) {
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(acc.template select<16, 1>(r * 16), es::simd<float, 16>(float(mul[r])), add);
}
// acc[8 rows][16] += (kBias + rows . block) * d
SYCL_ESIMD_FUNCTION inline void add_block(es::simd<float, 128>& acc, es::simd<int8_t, 512> w, es::simd<int8_t, 256> a, es::simd<float, 16> d) {
    const es::simd<int32_t, 128> bias = sycl::bit_cast<int32_t>(kBias);
    es::simd<int32_t, 128> s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, a);
    es::simd<float, 128> f = s.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(f.template select<16, 1>(r * 16), d, acc.template select<16, 1>(r * 16));
}

// ---------------------------------------------------------------------------------------------------------------------
// The work-group of HcDownInjectSlmFp16Kernel: 8 MT rows x all 256 lo columns, plus the 4 inject columns, with KS teams
// that own 1 / KS of K each. At the end the teams add up through SLM and every thread rounds a few rows of SiLU(lo).
// Rows from M on read as zero (2D surface bound) and are not written. No thread leaves before its last barrier.
template <int MT, int CT, int KS, int KB>
struct HcDownInjectInt8Kernel {
    static constexpr int COLS = CT * 16, LO_T = kLr / COLS, NT = LO_T + 1, WG = NT * KS, ROWS = MT * 8;
    static constexpr int N = kLr + kHc, BLOCKS = kXnK / KB, ROUNDS = (BLOCKS + KS - 1) / KS, GB = KB / kXnG;
    static constexpr uint32_t A_BYTES = ROWS * KB, BUF = A_BYTES + (GB * ROWS * 4 + 63) / 64 * 64, PART = MT * CT * 512;
    static constexpr uint32_t SLM_A = 2 * KS * BUF, SLM_P = NT * PART, SLM = SLM_A > SLM_P ? SLM_A : SLM_P;
    static_assert(WG <= 64 && SLM <= 128 * 1024 && (KB == 128 || KB == 256) && (CT == 1 || CT == 2));
    const uint8_t* W;
    XnRows xn;
    LoRows lo;
    float* inject;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    // SLM: bytes [KB / 32][MT] tiles of 8 rows x 32 K, then the step into each scale group, FP32 [GB][ROWS].
    SYCL_ESIMD_FUNCTION void stage(int t, int m0, int b, bool first, uint32_t buf) const {
        constexpr unsigned p = kXnK - 1u, sp = kXnGroups * 4 - 1u;
        constexpr auto al = es::properties{es::alignment<64>};
        const unsigned mh = static_cast<unsigned>(M) - 1u;
        #pragma unroll 1
        for (int u = t; u < MT * (KB / 64); u += NT) {
            const int mi = u % MT, kb = u / MT;
            es::simd<uint32_t, 128> a = esx::lsc_load_2d<uint32_t, 8, 8, 2, false, false>(
                reinterpret_cast<const uint32_t*>(xn.x), p, mh, p, (b * KB + kb * 64) / 4, m0 + mi * 8);
            es::slm_block_store<uint32_t, 64>(buf + static_cast<uint32_t>((kb * 2 + 0) * MT + mi) * 256u, a.template select<64, 1>(0), al);
            es::slm_block_store<uint32_t, 64>(buf + static_cast<uint32_t>((kb * 2 + 1) * MT + mi) * 256u, a.template select<64, 1>(64), al);
        }
        #pragma unroll 1
        for (int u = NT - 1 - t; u < MT * GB; u += NT) {
            const int mi = u % MT, gi = u / MT, g = b * GB + gi;
            es::simd<float, 8> mul = 0.0f;
            if (!first || gi) {
                es::simd<float, 16> s = esx::lsc_load_2d<float, 2, 8, 1, false, false>(xn.scale, sp, mh, sp, g - 1, m0 + mi * 8);
                mul = es::simd<float, 8>(s.template select<8, 2>(0)) / es::simd<float, 8>(s.template select<8, 2>(1));
            }
            es::slm_block_store<float, 8>(buf + A_BYTES + static_cast<uint32_t>((gi * MT + mi) * 32), mul, es::properties{es::alignment<32>});
        }
    }

    // Offset in SLM of 16 columns (group c) of row r in the threads' result tiles.
    static uint32_t result_at(int r, int c) {
        const int i = c % CT * MT + r / 8;
        return static_cast<uint32_t>(c / CT) * PART + static_cast<uint32_t>(i * 512 + r % 8 * 64);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lid = static_cast<int>(it.get_local_id(0));
        const int cn = lid % NT, ks = lid / NT;
        const int m0 = static_cast<int>(it.get_group(0)) * ROWS, n0 = cn * COLS;
        const int b0 = ks * ROUNDS;
        const uint32_t abuf = static_cast<uint32_t>(ks) * 2u * BUF;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * kXnK);
        constexpr unsigned wp = kXnK - 1u, dp = kXnK / 16 - 1u, wh = N - 1u;

        es::simd<float, 128> acc[MT * CT];
        #pragma unroll
        for (int i = 0; i < MT * CT; ++i) acc[i] = 0.0f;

        stage(cn, m0, b0, true, abuf);
        es::barrier();
        #pragma unroll 1
        for (int i = 0; i < ROUNDS; ++i) {
            const int b = b0 + i;
            if (i + 1 < ROUNDS && b + 1 < BLOCKS) stage(cn, m0, b + 1, false, abuf + static_cast<uint32_t>((i + 1) & 1) * BUF);
            if (b < BLOCKS) {
                const uint32_t buf = abuf + static_cast<uint32_t>(i & 1) * BUF;
                es::simd<uint32_t, KB / 64 * COLS> dd = esx::lsc_load_2d<uint32_t, KB / 64, COLS, 1, true, false>(
                    D32, dp, wh, dp, b * (KB / 64), n0);
                #pragma unroll 1
                for (int g = 0; g < GB; ++g) {
                    es::simd<float, COLS> d[4], pre = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        es::simd<uint32_t, COLS> d2 = dd.template select<COLS, 1>((g * 2 + (j >> 1)) * COLS);
                        es::simd<uint16_t, COLS> d16 = d2 >> ((j & 1) * 16);
                        d[j] = es::simd<float, COLS>(es::simd<hf, COLS>(d16.template bit_cast_view<hf>()));
                        pre += d[j];
                    }
                    pre *= -kBias;
                    es::simd<float, MT * 8> mul = es::slm_block_load<float, MT * 8>(
                        buf + A_BYTES + static_cast<uint32_t>(g * MT * 32), es::properties{es::alignment<32>});
                    #pragma unroll
                    for (int c = 0; c < CT; ++c)
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi)
                            rescale(acc[c * MT + mi], mul.template select<8, 1>(mi * 8), pre.template select<16, 1>(c * 16));
                    #pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        es::simd<uint32_t, 128> w[CT];
                        #pragma unroll
                        for (int c = 0; c < CT; ++c)
                            w[c] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, wp, wh, wp, b * (KB / 4) + (g * 4 + j) * 8, n0 + c * 16);
                        es::simd<float, COLS> dj = d[0];   // selects: a runtime index would put d in memory
                        if (j == 1) dj = d[1];
                        if (j == 2) dj = d[2];
                        if (j == 3) dj = d[3];
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            const es::simd<int8_t, 256> a = es::slm_block_load<int8_t, 256>(
                                buf + static_cast<uint32_t>((g * 4 + j) * MT + mi) * 256u, al);
                            #pragma unroll
                            for (int c = 0; c < CT; ++c)
                                add_block(acc[c * MT + mi], w[c].template bit_cast_view<int8_t>(), a, dj.template select<16, 1>(c * 16));
                        }
                    }
                }
            }
            es::barrier();
        }
        {   // out of the units of the team's last group
            constexpr unsigned sp = kXnGroups * 4 - 1u;
            const int last = std::min(b0 + ROUNDS, BLOCKS) * GB - 1;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 8> s = esx::lsc_load_2d<float, 1, 8, 1, false, false>(
                    xn.scale, sp, static_cast<unsigned>(M) - 1u, sp, last, m0 + mi * 8);
                #pragma unroll
                for (int c = 0; c < CT; ++c)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) acc[c * MT + mi].template select<16, 1>(r * 16) *= float(s[r]);
            }
        }

        // The activation buffers are free now: team 1 leaves its sums there, the next ones add theirs, team 0 comes last.
        const uint32_t part = static_cast<uint32_t>(cn) * PART;
        #pragma unroll 1
        for (int k = 1; k <= KS; ++k) {
            if (ks == k % KS) {
                if (k > 1)
                    #pragma unroll
                    for (int i = 0; i < MT * CT; ++i) acc[i] += es::slm_block_load<float, 128>(part + i * 512u, al);
                if (k < KS)
                    #pragma unroll
                    for (int i = 0; i < MT * CT; ++i) es::slm_block_store<float, 128>(part + i * 512u, acc[i], al);
            }
            if (k < KS) es::barrier();
        }
        if (ks == 0) {
            #pragma unroll
            for (int i = 0; i < MT * CT; ++i) {
                es::simd<float, 128> sv = acc[i] * 0.25f;
                if (cn < LO_T) {
                    es::simd<float, 128> g;
                    g.template select<64, 1>(0)  = sigmoid64(sv.template select<64, 1>(0));
                    g.template select<64, 1>(64) = sigmoid64(sv.template select<64, 1>(64));
                    es::slm_block_store<float, 128>(part + i * 512u, es::simd<float, 128>(g * sv), al);
                } else if (i < MT) {
                    const int m = m0 + i * 8;
                    es::simd<float, 32> v = sv.template bit_cast_view<float, 8, 16>().template select<8, 1, 4, 1>(0, 0);
                    if (m + 8 <= M) {
                        es::block_store<float, 32>(inject + m * kHc, v);
                    } else {
                        #pragma unroll 1
                        for (int r = 0; r < 8; ++r)
                            if (m + r < M) es::block_store<float, 4>(inject + (m + r) * kHc, es::simd<float, 4>(v.template select<4, 1>(r * 4)));
                    }
                }
            }
        }
        es::barrier();
        #pragma unroll 1
        for (int r = lid; r < ROWS; r += WG)
            if (m0 + r < M) round_lo(m0 + r, r);
    }

    SYCL_ESIMD_FUNCTION void round_lo(int m, int r) const {
        constexpr auto al = es::properties{es::alignment<64>};
        es::simd<float, kLr> v;
        #pragma unroll
        for (int c = 0; c < kLr / 16; ++c) v.template select<16, 1>(c * 16) = es::slm_block_load<float, 16>(result_at(r, c), al);
        es::simd<float, kLoGroups> s;
        es::simd<int8_t, kLr> y;
        #pragma unroll
        for (int g = 0; g < kLoGroups; ++g) {
            es::simd<float, kLoG> x = v.template select<kLoG, 1>(g * kLoG);
            const uint32_t top = es::hmax<uint32_t>(es::simd<uint32_t, kLoG>(x.template bit_cast_view<uint32_t>() & 0x7fffffffu));
            const bool nan = top > 0x7f800000u;
            const float mag = std::max(sycl::bit_cast<float>(std::min(top, kHalfMaxBits)), kMinTop);
            const float mul = nan ? 0.0f : 127.0f / mag;
            s[g] = nan ? sycl::bit_cast<float>(kNanBits) : mag * (1.0f / 127.0f);
            x = es::min<float>(es::max<float>(es::rnde<float>(es::simd<float, kLoG>(x * mul)), -127.0f), 127.0f);
            y.template select<kLoG, 1>(g * kLoG) = es::simd<int8_t, kLoG>(x);
        }
        es::block_store<int8_t, kLr>(lo.x + static_cast<size_t>(m) * kLr, y, al);
        #pragma unroll
        for (int g = 0; g < kLoGroups; ++g) {
            es::simd<float, 1> f = s.template select<1, 1>(g ? g - 1 : kLoGroups - 1);
            if (g) f = f / es::simd<float, 1>(s.template select<1, 1>(g));
            es::block_store<float, 1>(lo.mul + static_cast<size_t>(g) * lo.rows + m, f);
        }
    }
};

template <int MT, int CT, int KS, int KB>
inline sycl::event launch_down_tiled(sycl::queue& q, const uint8_t* W, const void* xn, void* lo, float* inject, int M) {
    using K = HcDownInjectInt8Kernel<MT, CT, KS, KB>;
    const size_t groups = static_cast<size_t>((M + K::ROWS - 1) / K::ROWS);
    return q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{W, XnRows(const_cast<void*>(xn), M), LoRows(lo, M), inject, M});
}

// Largest tile that still gives every Xe core of a B70 (32) a work-group.
inline sycl::event launch_down(sycl::queue& q, const uint8_t* W, const void* xn, void* lo, float* inject, int M) {
    if (M > 1024) return launch_down_tiled<8, 1, 3, 256>(q, W, xn, lo, inject, M);
    if (M > 512)  return launch_down_tiled<4, 1, 3, 256>(q, W, xn, lo, inject, M);
    if (M > 256)  return launch_down_tiled<2, 2, 4, 256>(q, W, xn, lo, inject, M);
    return launch_down_tiled<1, 1, 3, 256>(q, W, xn, lo, inject, M);
}

// ---------------------------------------------------------------------------------------------------------------------
SYCL_ESIMD_FUNCTION inline es::simd<float, 64> sigmoid_fast(es::simd<float, 64> x) {
    const es::simd<float, 64> z = es::exp(es::simd<float, 64>(es::min<float>(es::simd<float, 64>(-x), 87.0f)));
    return es::inv(es::simd<float, 64>(1.0f + z));
}

// HcUpPreMeanFp16XnKernel on the bytes of lo and Xn; the same tiles, outputs and rotation.
//   FWHT:  packed = rotated FP16 cur [Mpad, E], rows from M on are +0.
//   !FWHT: packed = FP16 cur [M, E], or null.
template <bool FWHT>
struct HcUpPreMeanInt8Kernel {
    static constexpr int MT = 4, WG_N = 8, ROWS = MT * 8;
    const uint8_t* W;
    LoRows lo;
    XnRows xn;
    const int8_t* signs;
    float* cur;
    hf* packed;
    int M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        if constexpr (FWHT) es::slm_init<8 * 128 * 4>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int c0 = static_cast<int>(it.get_group(0)) * (WG_N * 16), e0 = c0 + ln * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS;
        if (m0 >= M) {   // the same for the whole work-group, before any barrier
            if constexpr (FWHT) {
                const es::simd<hf, 128> z = static_cast<hf>(0.0f);
                #pragma unroll 1
                for (int r = m0 + ln; r < m0 + ROWS; r += 8)
                    if (r < Mpad) es::block_store<hf, 128>(packed + static_cast<size_t>(r) * kE + c0, z, al);
            }
            return;
        }
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const hf* D = reinterpret_cast<const hf*>(W + static_cast<size_t>(kXnK) * kLr);
        constexpr unsigned wp = kLr - 1u, wh = kXnK - 1u, lp = kLr - 1u, xp = kXnK - 1u, sp = kXnGroups * 4 - 1u;
        const unsigned mh = static_cast<unsigned>(M) - 1u;

        const float* mul = lo.mul + m0;
        es::simd<uint32_t, ROWS> bad = 0u;   // a NaN anywhere in a row of lo
        #pragma unroll 1
        for (int j = 0; j < kLoGroups; ++j) {
            es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul + static_cast<size_t>(j) * lo.rows, al);
            bad = es::max<uint32_t>(bad, es::simd<uint32_t, ROWS>(f.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }

        es::simd<float, 128> sum[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) sum[mi] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kHc; ++s) {
            const int n0 = s * kE + e0;
            es::simd<float, 128> g[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) g[mi] = 0.0f;
            es::simd<hf, 128> dh = es::block_load<hf, 128>(D + static_cast<size_t>(n0) * 8, al);   // [16 columns][8 blocks]
            #pragma unroll 1
            for (int j = 0; j < kLoGroups; ++j) {   // a scale group: two weight blocks
                es::simd<float, 32> d;
                d.template select<16, 1>(0)  = es::simd<float, 16>(es::simd<hf, 16>(dh.template select<16, 8>(j * 2)));
                d.template select<16, 1>(16) = es::simd<float, 16>(es::simd<hf, 16>(dh.template select<16, 8>(j * 2 + 1)));
                const es::simd<float, 16> pre = (d.template select<16, 1>(0) + d.template select<16, 1>(16)) * -kBias;
                es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul + static_cast<size_t>(j) * lo.rows, al);
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) rescale(g[mi], f.template select<8, 1>(mi * 8), pre);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, wp, wh, wp, (j * 2 + h) * 8, n0);
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        es::simd<uint32_t, 64> a = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(
                            reinterpret_cast<const uint32_t*>(lo.x), lp, mh, lp, (j * 2 + h) * 8, m0 + mi * 8);
                        add_block(g[mi], w.template bit_cast_view<int8_t>(), a.template bit_cast_view<int8_t>(), d.template select<16, 1>(h * 16));
                    }
                }
            }
            es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul, al);
            es::simd<float, ROWS> xs = esx::lsc_load_2d<float, 1, ROWS, 1, false, false>(xn.scale, sp, mh, sp, n0 / kXnG, m0);
            xs.merge(sycl::bit_cast<float>(kNanBits), bad > 0x7f800000u);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const es::simd<int8_t, 128> x8 = esx::lsc_load_2d<int8_t, 16, 8, 1, false, false>(xn.x, xp, mh, xp, n0, m0 + mi * 8);
                const es::simd<float, 128> x(x8);
                #pragma unroll
                for (int r = 0; r < 8; ++r) g[mi].template select<16, 1>(r * 16) *= float(f[mi * 8 + r]);
                es::simd<float, 128> sig;
                sig.template select<64, 1>(0)  = sigmoid_fast(g[mi].template select<64, 1>(0));
                sig.template select<64, 1>(64) = sigmoid_fast(g[mi].template select<64, 1>(64));
                #pragma unroll
                for (int r = 0; r < 8; ++r) sig.template select<16, 1>(r * 16) *= float(xs[mi * 8 + r]);
                sum[mi] = esx::fma<float, 128>(x, sig, sum[mi]);
            }
        }

        if constexpr (!FWHT) {
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> v = sum[mi] * 0.25f;
                store_tile<float>(cur, kE, M, m0 + mi * 8, e0, v);
                if (packed) store_tile<hf>(packed, kE, M, m0 + mi * 8, e0, to_half<128>(v));
            }
        } else {
            const es::simd<int8_t, 128> sg = es::block_load<int8_t, 128>(signs + c0);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> v = sum[mi] * 0.25f;
                store_tile<float>(cur, kE, M, m0 + mi * 8, e0, v);
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    es::slm_block_store<float, 16>(static_cast<uint32_t>(r * 512 + ln * 64), es::simd<float, 16>(v.template select<16, 1>(r * 16)));
                es::barrier();
                const int m = m0 + mi * 8 + ln;   // this thread rotates one row of 128 columns
                if (m < Mpad) {
                    es::simd<hf, 128> out = static_cast<hf>(0.0f);
                    if (m < M) {
                        es::simd<float, 128> row = es::slm_block_load<float, 128>(static_cast<uint32_t>(ln * 512));
                        ::b70::detail::fwht_inplace_esimd<128>(row, sg);
                        out = to_half<128>(row);
                    }
                    es::block_store<hf, 128>(packed + static_cast<size_t>(m) * kE + c0, out, al);
                }
                if (mi + 1 < MT) es::barrier();   // the next tile overwrites the rows just read
            }
        }
    }
};

// FWHT: Mpad is a multiple of 32 (xebit4_xmx_mpad). Otherwise pass Mpad = M rounded up to 32.
template <bool FWHT>
inline sycl::event launch_up(sycl::queue& q, const uint8_t* W, const void* lo, const void* xn, const int8_t* signs,
                             float* cur, hf* packed, int M, int Mpad) {
    using K = HcUpPreMeanInt8Kernel<FWHT>;
    return q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(kE / 16), static_cast<size_t>(Mpad / K::ROWS)}, {K::WG_N, 1}),
                          K{W, LoRows(const_cast<void*>(lo), M), XnRows(const_cast<void*>(xn), M), signs, cur, packed, M, Mpad});
}

} // namespace b70::hc_int8
