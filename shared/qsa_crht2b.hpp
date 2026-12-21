#pragma once
// shared/qsa_crht2b.hpp — Host CPU reference for the opt-in C-RHT-2b QSA indexer key pool.
//
// Design is adapted from the public xe-serve PR #257 (Apache-2.0, see NOTICE) to the
// arc-engine 128-dim, 4-head QSA indexer layout:
//   key:   center mu -> diag(signs) -> FWHT-128 / sqrt(128) -> per-group RMS ->
//          2-bit N(0,1) Lloyd-Max codes (16 x uint16 = 32 B) + IEEE FP16 RMS (2 B).
//   query: exact per-head mean-centering bias (Q . mu) / sqrt(128),
//          RHT(Q,) -> per-head max-abs INT8 (128 B/row), asymmetric scoring keeping
//          the bias inside each QSA ReLU.
//
// The 32 B code layout is lane-major in the 16-lane subgroup layout used by
// fwht_128_sg16_inplace (shared/xe2_ops.hpp): lane l owns dimensions d = l + 16*p
// for p = 0..7 and stores those 8 two-bit codes in the ushort word at bytes [2l, 2l+1],
// code p at bit 2*p. INT8 queries use the matching lane-major byte layout [l*8+p].
//
// Host-only: no SYCL dependency, usable from shared/test_shared_cpu.cpp and offline
// evaluation tools. The GPU kernels must follow the same constants, signs, FWHT
// stage order and packing order.

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace b70 {
namespace qsa_crht2b {

// Opt-in QSA indexer pool codec selection (`B70_QSA_INDEX`).
// Unset/empty keeps the legacy selection (B70_IDX_POOL_FP8 -> E4M3 else F16).
enum class PoolCodec : int {
    F16 = 0,
    E4M3 = 1,
    Crht2b = 2,
};

inline PoolCodec parse_pool_codec(const char* env_value, bool legacy_fp8_flag) {
    if (!env_value || !*env_value)
        return legacy_fp8_flag ? PoolCodec::E4M3 : PoolCodec::F16;
    std::string s(env_value);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "crht2b") return PoolCodec::Crht2b;
    if (s == "e4m3" || s == "fp8") return PoolCodec::E4M3;
    if (s == "f16" || s == "bf16" || s == "off") return PoolCodec::F16;
    throw std::invalid_argument("Fail-closed: unknown B70_QSA_INDEX='" + std::string(env_value) +
                                "' (expected f16|e4m3|crht2b)");
}

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kPool = 4;
constexpr int kCodeBytes = 32;
constexpr int kRmsBytes = 2;
constexpr int kBytesPerGroup = kCodeBytes + kRmsBytes;  // 34 B vs 130 B E4M3 / 256 B F16

constexpr float kInvSqrtD = 0.08838834764831845f;  // 1/sqrt(128)
constexpr float kInvD = 0.0078125f;                // 1/128
constexpr float kLloyd2Threshold = 0.9815988f;     // exact N(0,1) 2-bit Lloyd-Max boundary
// kCb2[4] ~= kCb2S8[4] * kCb2I8Scale; least-squares scale over the integer levels.
constexpr float kCb2I8Scale = 0.030206451f;
constexpr float kCb2[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
constexpr int8_t kCb2S8[4] = {-50, -15, 15, 50};
constexpr uint64_t kSignSeed = 0x18C0FFEEULL;

inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    if (abs_u >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u >= 0x38800000u) {
        const uint32_t exp_m = abs_u - 0x38000000u;
        const uint32_t round_bias = 0x0FFFu + ((exp_m >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((exp_m + round_bias) >> 13));
    }
    if (abs_u <= 0x33000000u) return static_cast<uint16_t>(sign);
    const uint32_t e = abs_u >> 23;
    const uint32_t sh = 126u - e;
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    uint32_t qv = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (qv & 1u) != 0u)) ++qv;
    return static_cast<uint16_t>(sign | qv);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return std::bit_cast<float>(s);
        uint32_t mant = m;
        uint32_t exp = 127u - 15u + 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(s | (exp << 23) | (mant << 13));
    }
    if (e == 31u) return std::bit_cast<float>(s | 0x7F800000u | (m << 13));
    return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}

// Deterministic orthonormal diagonal signs: SplitMix64 stream, +1 for odd z, -1 for even.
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

// Orthonormal Sylvester FWHT-128 with the exact stage order and rounding points of
// fwht_128_sg16_inplace: stages 1..8..64, then one multiply by 1/sqrt(128).
inline void fwht128(float x[kDim]) noexcept {
    for (int len = 1; len < kDim; len <<= 1) {
        for (int i = 0; i < kDim; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < kDim; ++i) x[i] *= kInvSqrtD;
}

inline uint32_t quant_2b(float z) noexcept {
    const float a = std::fabs(z);
    const uint32_t hi = (a > kLloyd2Threshold) ? 1u : 0u;
    return (z < 0.0f) ? (1u - hi) : (2u + hi);
}

inline uint8_t clamp_i8(float x) noexcept {
    float r = std::nearbyint(x);
    r = std::clamp(r, -127.0f, 127.0f);
    return static_cast<uint8_t>(static_cast<int8_t>(r));
}

struct PreparedQuery {
    int8_t q[kHeads][kDim];  // lane-major: q[h][lane*8 + p] is unrotated dim lane + 16*p
    float scale[kHeads];     // (q_max/127) * kCb2I8Scale / sqrt(128)
    float bias[kHeads];      // (Q_h . mu) / sqrt(128)
};

// Encode one pooled 128-dim key group to 32 B codes + 2 B IEEE FP16 RMS.
// mu may be null (zero-mean codec, the shipped xe-serve default).
inline void encode_key(const float k[kDim], const float* mu, const float signs[kDim],
                       uint8_t codes[kCodeBytes], uint16_t* rms_f16) noexcept {
    float v[kDim];
    for (int d = 0; d < kDim; ++d) {
        const float centered = k[d] - (mu ? mu[d] : 0.0f);
        v[d] = centered * signs[d];
    }
    fwht128(v);
    float sq = 0.0f;
    for (int d = 0; d < kDim; ++d) sq += v[d] * v[d];
    const float rms = std::sqrt(sq * kInvD + 1e-20f);
    const float inv = 1.0f / rms;
    for (int lane = 0; lane < 16; ++lane) {
        uint16_t word = 0;
        for (int p = 0; p < 8; ++p) {
            const int d = lane + p * 16;
            const uint32_t q = quant_2b(v[d] * inv);
            word = static_cast<uint16_t>(word | (q << (2 * p)));
        }
        codes[2 * lane] = static_cast<uint8_t>(word & 0xFFu);
        codes[2 * lane + 1] = static_cast<uint8_t>(word >> 8);
    }
    if (rms_f16) *rms_f16 = f32_to_f16_bits(rms);
}

// Decode one key group back to the original basis (diagnostics / score oracles):
// R^T (rms * cb2) + mu = diag(signs) * FWHT-128(rms * cb2 / sqrt(128)) + mu.
inline void decode_key(const uint8_t codes[kCodeBytes], uint16_t rms_f16, const float signs[kDim],
                       const float* mu, float out[kDim]) noexcept {
    const float rms = f16_bits_to_f32(rms_f16);
    for (int lane = 0; lane < 16; ++lane) {
        const uint16_t word = static_cast<uint16_t>(
            static_cast<uint16_t>(codes[2 * lane]) | (static_cast<uint16_t>(codes[2 * lane + 1]) << 8));
        for (int p = 0; p < 8; ++p) {
            const uint32_t q = (word >> (2 * p)) & 3u;
            out[lane + p * 16] = kCb2[q] * rms;
        }
    }
    fwht128(out);
    for (int d = 0; d < kDim; ++d) out[d] = out[d] * signs[d] + (mu ? mu[d] : 0.0f);
}

// Prepare one query row: 4 heads of 128 floats (post RMSNorm + partial RoPE).
inline void prepare_query(const float q[kHeads][kDim], const float* mu, const float signs[kDim],
                          PreparedQuery* out) noexcept {
    for (int h = 0; h < kHeads; ++h) {
        float qr[kDim];
        for (int d = 0; d < kDim; ++d) qr[d] = q[h][d] * signs[d];
        fwht128(qr);
        float qmax = 1e-20f;
        for (int d = 0; d < kDim; ++d) qmax = std::max(qmax, std::fabs(qr[d]));
        const float q_sc = qmax * (1.0f / 127.0f);
        const float inv = 127.0f / qmax;
        for (int lane = 0; lane < 16; ++lane) {
            for (int p = 0; p < 8; ++p) {
                const int d = lane + p * 16;
                out->q[h][lane * 8 + p] = static_cast<int8_t>(clamp_i8(qr[d] * inv));
            }
        }
        float qmu = 0.0f;
        if (mu) {
            for (int d = 0; d < kDim; ++d) qmu += q[h][d] * mu[d];
        }
        out->bias[h] = qmu * kInvSqrtD;
        out->scale[h] = q_sc * kCb2I8Scale * kInvSqrtD;
    }
}

// Asymmetric INT8-query x 2-bit-key score of one block, matching the planned GPU kernel:
//   score = sum_h max(0, bias_h + scale_h * rms * sum_i q_i8[h,i] * cb2_s8[code_i]).
inline float score_block(const PreparedQuery& pq, const uint8_t codes[kCodeBytes],
                         uint16_t rms_f16) noexcept {
    const float rms = f16_bits_to_f32(rms_f16);
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        int dot = 0;
        for (int lane = 0; lane < 16; ++lane) {
            const uint16_t word = static_cast<uint16_t>(
                static_cast<uint16_t>(codes[2 * lane]) | (static_cast<uint16_t>(codes[2 * lane + 1]) << 8));
            for (int p = 0; p < 8; ++p) {
                const int code = (word >> (2 * p)) & 3;
                dot += static_cast<int>(pq.q[h][lane * 8 + p]) * static_cast<int>(kCb2S8[code]);
            }
        }
        const float s = pq.bias[h] + pq.scale[h] * rms * static_cast<float>(dot);
        if (s > 0.0f) total += s;
    }
    return total;
}

// Exact F16-pool QSA score oracle: (1/sqrt(128)) * sum_h max(0, q_h . k).
inline float exact_score(const float q[kHeads][kDim], const float k[kDim]) noexcept {
    float total = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < kDim; ++d) dot += q[h][d] * k[d];
        if (dot > 0.0f) total += dot;
    }
    return total * kInvSqrtD;
}

}  // namespace qsa_crht2b
}  // namespace b70
