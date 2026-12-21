#pragma once
// shared/qsa_crht2b.hpp — host CPU reference for the opt-in C-RHT-2b QSA indexer pool codec.
//
// Adapted from the public xe-serve PR #257 design (Apache-2.0, see NOTICE):
//   key:   center mu -> diag(signs) -> orthonormal FWHT-128 -> RMS ->
//          2-bit N(0,1) Lloyd-Max codes (32 B) + IEEE FP16 RMS (2 B) = 34 B/group.
//   query: per-head bias (Q . mu) / sqrt(128) + RHT(Q) per-head max-abs INT8.
//   score: sum_h max(0, (Q_h . mu) + (R Q_h) . (R (K_g - mu))) / sqrt(128),
//          computed asymmetrically from INT8 query codes and 2-bit key codes.
//
// The 32 B key code layout follows the 16-lane subgroup layout of
// fwht_128_sg16_inplace(): lane l owns dimensions d = l + 16*p (p = 0..7) and stores
// the eight 2-bit codes of those dimensions in the little-endian uint16 at bytes
// [2*l, 2*l+1], code p at bit 2*p. INT8 queries use the matching lane-major layout
// [lane*8 + p] so a lane-local dot product is exact under permutation of dims.
//
// Host-only: no SYCL dependency. The GPU kernels follow the same constants, sign
// stream, FWHT stage order and packing order.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {
namespace qsa_crht2b {

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kPool = 4;
constexpr int kCodeBytes = 32;
constexpr int kRmsBytes = 2;
constexpr int kBytesPerGroup = kCodeBytes + kRmsBytes;

constexpr uint8_t kIdxPoolTagF16 = 0;
constexpr uint8_t kIdxPoolTagE4M3 = 1;
constexpr uint8_t kIdxPoolTagCrht2b = 2;

constexpr float kInvSqrtD = 0.08838834764831845f;
constexpr float kInvD = 0.0078125f;
constexpr float kLloyd2Threshold = 0.9815988f;
constexpr float kCb2I8Scale = 0.030206451f;
constexpr float kCb2[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
constexpr int8_t kCb2S8[4] = {-50, -15, 15, 50};
constexpr uint64_t kSignSeed = 0x18C0FFEEULL;

enum class PoolCodec : int { F16 = 0, E4M3 = 1, Crht2b = 2 };

inline PoolCodec parse_pool_codec(const char* mode, bool legacy_fp8) {
    if (mode == nullptr || *mode == '\0') return legacy_fp8 ? PoolCodec::E4M3 : PoolCodec::F16;
    const std::string m(mode);
    if (m == "auto" || m == "legacy") return legacy_fp8 ? PoolCodec::E4M3 : PoolCodec::F16;
    if (m == "f16" || m == "bf16") return PoolCodec::F16;
    if (m == "fp8" || m == "e4m3") return PoolCodec::E4M3;
    if (m == "crht2b" || m == "crht-2b") return PoolCodec::Crht2b;
    throw std::invalid_argument("Fail-closed: unknown B70_QSA_INDEX='" + m +
                                "' (expected auto|f16|e4m3|crht2b)");
}

inline const char* pool_codec_name(PoolCodec c) {
    switch (c) {
        case PoolCodec::F16: return "f16";
        case PoolCodec::E4M3: return "e4m3";
        case PoolCodec::Crht2b: return "crht2b";
    }
    return "unknown";
}

inline int32_t pool_codec_tag(PoolCodec c) { return static_cast<int32_t>(c); }

inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((a >> 13) & 0x03FFu));
    if (a >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (a >= 0x38800000u) {
        const uint32_t em = a - 0x38000000u;
        const uint32_t rb = 0x0FFFu + ((em >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((em + rb) >> 13));
    }
    if (a <= 0x33000000u) return static_cast<uint16_t>(sign);
    const uint32_t e = a >> 23;
    const uint32_t sh = 126u - e;
    const uint32_t mant = 0x00800000u | (a & 0x007FFFFFu);
    uint32_t q = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return static_cast<uint16_t>(sign | q);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return std::bit_cast<float>(s);
        uint32_t mant = m;
        uint32_t exp = 127u - 15u + 1u;
        while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
        mant &= 0x03FFu;
        return std::bit_cast<float>(s | (exp << 23) | (mant << 13));
    }
    if (e == 31u) return std::bit_cast<float>(s | 0x7F800000u | (m << 13));
    return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}

inline float round_f16(float x) noexcept {
    return f16_bits_to_f32(f32_to_f16_bits(x));
}

// SplitMix64 sign stream matching the public xe-serve PR #257 generator.
inline void make_signs(float out[kDim]) noexcept {
    uint64_t st = kSignSeed;
    for (int i = 0; i < kDim; ++i) {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        out[i] = (z & 1ULL) ? 1.0f : -1.0f;
    }
}

inline std::array<float, kDim> signs() {
    std::array<float, kDim> s{};
    make_signs(s.data());
    return s;
}

// Orthonormal Sylvester FWHT-128, same stage order and scaling point as the GPU helper
// fwht_128_sg16_inplace (strides 1..64; 1/sqrt(128) applied in the final stage).
inline void fwht128(float x[kDim]) noexcept {
    for (int stride = 1; stride <= 32; stride <<= 1) {
        for (int base = 0; base < kDim; base += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float a = x[base + j];
                const float b = x[base + j + stride];
                x[base + j] = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        const float a = x[i];
        const float b = x[i + 64];
        x[i] = (a + b) * kInvSqrtD;
        x[i + 64] = (a - b) * kInvSqrtD;
    }
}

inline uint8_t quant2b(float z) noexcept {
    const float a = std::fabs(z);
    const uint8_t hi = (a > kLloyd2Threshold) ? 1u : 0u;
    return (z < 0.0f) ? static_cast<uint8_t>(1u - hi) : static_cast<uint8_t>(2u + hi);
}

inline int8_t clamp_i8(float x) noexcept {
    const float r = std::nearbyint(x);
    const int v = static_cast<int>(std::clamp(r, -127.0f, 127.0f));
    return static_cast<int8_t>(v);
}

inline size_t lane_byte_off(int lane, int p) noexcept {
    return static_cast<size_t>(lane) * 8u + static_cast<size_t>(p);
}

// Prepare one query row [4, 128] (FP32, standard dim order) into the asymmetric INT8
// representation. Each head is stored lane-major (lane*8 + p) in q_i8 and gets one
// scale + one bias (both in score units).
inline void prepare_query(const float* q_row, const float* mu, const float* sign,
                          int8_t* q_i8, float* q_scale, float* q_bias) {
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_row + static_cast<size_t>(h) * kDim;
        float qr[kDim];
        float qmu = 0.0f;
        for (int d = 0; d < kDim; ++d) {
            qmu += qh[d] * mu[d];
            qr[d] = qh[d] * sign[d];
        }
        qmu *= kInvSqrtD;
        fwht128(qr);
        float qmax = 0.0f;
        for (int d = 0; d < kDim; ++d) qmax = std::max(qmax, std::fabs(qr[d]));
        qmax = std::max(qmax, 1e-20f);
        const float qsc = qmax * (1.0f / 127.0f);
        int8_t* dst = q_i8 + static_cast<size_t>(h) * kDim;
        for (int lane = 0; lane < 16; ++lane) {
            for (int p = 0; p < 8; ++p) {
                const int d = lane + p * 16;
                dst[lane_byte_off(lane, p)] = clamp_i8(qr[d] / qsc);
            }
        }
        q_scale[h] = qsc * kCb2I8Scale * kInvSqrtD;
        q_bias[h] = qmu;
    }
}

// Encode one already pooled, RMS-normalized and RoPE'd key row [128] into 32 B codes
// and one FP16 RMS value. `key` is in standard dim order.
inline void encode_key(const float* key, const float* mu, const float* sign,
                       uint8_t* codes_out, uint16_t* rms_f16_out) {
    float kr[kDim];
    for (int d = 0; d < kDim; ++d) kr[d] = (key[d] - mu[d]) * sign[d];
    fwht128(kr);
    float ss = 0.0f;
    for (int d = 0; d < kDim; ++d) ss += kr[d] * kr[d];
    const float rms = std::sqrt(ss * kInvD + 1e-20f);
    const float inv_rms = 1.0f / rms;
    for (int lane = 0; lane < 16; ++lane) {
        uint16_t pk = 0;
        for (int p = 0; p < 8; ++p) {
            const int d = lane + p * 16;
            const uint8_t c = quant2b(kr[d] * inv_rms);
            pk = static_cast<uint16_t>(pk | (static_cast<uint16_t>(c) << (2 * p)));
        }
        codes_out[lane * 2] = static_cast<uint8_t>(pk & 0xFFu);
        codes_out[lane * 2 + 1] = static_cast<uint8_t>(pk >> 8);
    }
    if (rms_f16_out) *rms_f16_out = f32_to_f16_bits(rms);
}

inline void decode_codes_word(uint16_t pk, int8_t out[8]) noexcept {
    for (int p = 0; p < 8; ++p) out[p] = kCb2S8[(pk >> (2 * p)) & 3u];
}

// Approximate key reconstruction for diagnostics: unrotate the 2-bit Lloyd-Max
// levels (using the exact centroid table) and add mu back. It does not requantize
// the query representation; score_keys() is the scoring reference.
inline void decode_key(const uint8_t* codes, uint16_t rms_f16, const float* mu, const float* sign,
                       float* key_out) {
    const float rms = f16_bits_to_f32(rms_f16);
    float kr[kDim];
    for (int lane = 0; lane < 16; ++lane) {
        const uint16_t pk = static_cast<uint16_t>(codes[lane * 2]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(codes[lane * 2 + 1]) << 8);
        for (int p = 0; p < 8; ++p) {
            const int d = lane + p * 16;
            kr[d] = kCb2[(pk >> (2 * p)) & 3u] * rms;
        }
    }
    fwht128(kr);  // self-inverse orthonormal transform
    for (int d = 0; d < kDim; ++d) key_out[d] = kr[d] * sign[d] + mu[d];
}

// Score one query (prepared) against one encoded key group.
inline float score_group(const int8_t* q_i8, const float* q_scale, const float* q_bias,
                         const uint8_t* codes, uint16_t rms_f16) noexcept {
    const float rms = f16_bits_to_f32(rms_f16);
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const int8_t* qh = q_i8 + static_cast<size_t>(h) * kDim;
        int acc = 0;
        for (int lane = 0; lane < 16; ++lane) {
            const uint16_t pk = static_cast<uint16_t>(codes[lane * 2]) |
                                static_cast<uint16_t>(static_cast<uint16_t>(codes[lane * 2 + 1]) << 8);
            int8_t kv[8];
            decode_codes_word(pk, kv);
            for (int p = 0; p < 8; ++p) {
                acc += static_cast<int>(qh[lane_byte_off(lane, p)]) * static_cast<int>(kv[p]);
            }
        }
        const float s = std::fma(static_cast<float>(acc) * q_scale[h], rms, q_bias[h]);
        total += std::max(0.0f, s);
    }
    return total;
}

// Batch scoring reference matching the QSA visibility contract: row m sees blocks
// [b_lo, min(b_lo + scan_w, (pos0 + m + 1) / kpool)); rows with <= n_top_pool
// visible blocks write nothing.
inline void score_batch(const int8_t* q_i8, const float* q_scale, const float* q_bias,
                        const uint8_t* k_codes, const uint16_t* k_rms,
                        float* scores, int M, int pos0, int kpool, int n_top_pool,
                        int scan_w, int stride, int b_lo) {
    for (int m = 0; m < M; ++m) {
        const int nv = (pos0 + m + 1) / kpool;
        if (nv <= n_top_pool) continue;
        const int b_end = std::min(b_lo + scan_w, nv);
        for (int b = b_lo; b < b_end; ++b) {
            const float s = score_group(
                q_i8 + static_cast<size_t>(m) * kHeads * kDim,
                q_scale + static_cast<size_t>(m) * kHeads,
                q_bias + static_cast<size_t>(m) * kHeads,
                k_codes + static_cast<size_t>(b) * kCodeBytes,
                k_rms[b]);
            scores[static_cast<size_t>(m) * stride + static_cast<size_t>(b - b_lo)] = s;
        }
    }
}

// Exact FP32/F16/E4M3 score references used by the host evaluation harness. Keys are
// stored in the engine's F16 or E4M3 layout (E4M3 codes + per-row FP16 scale).
inline float exact_score_f16(const float* q_row, const float* k_f16_row) noexcept {
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_row + static_cast<size_t>(h) * kDim;
        float dot = 0.0f;
        for (int d = 0; d < kDim; ++d) dot += qh[d] * k_f16_row[d];
        if (dot > 0.0f) total += dot;
    }
    return total * kInvSqrtD;
}

inline float exact_score_e4m3(const float* q_row, const uint8_t* k_codes_row, float scale) noexcept {
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q_row + static_cast<size_t>(h) * kDim;
        float dot = 0.0f;
        for (int d = 0; d < kDim; ++d) dot += qh[d] * k_codes_row[d];
        if (dot > 0.0f) total += dot * scale;
    }
    return total * kInvSqrtD;
}

}  // namespace qsa_crht2b
}  // namespace b70
