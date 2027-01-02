#pragma once
// shared/gguf.hpp — Canonical GGML Type Registry, IEEE-754 Dequant / BF16-Split Primitives,
// Zero-Copy GGUF v2/v3 Reader, and Unified ModelConfig (dense, Gemma 4 dense/MoE, Qwen 3.5/3.6/3.8 dense/MoE).
//
// Host-safe under -DB70_SHARED_HOST_ONLY (no SYCL dependency required for parsing/unit-tests).
// Bit-identical type IDs, block sizes, and scalar helpers to inkling2/src/{gguf,formats,bfsplit}.hpp.

#include "platform.hpp"
#include "iq_tables.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

// Canonical GGML tensor type IDs (matches ggml/include/ggml.h & inkling2/src/gguf.hpp bit-for-bit)
enum GGMLType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q5_0    = 6,
    GGML_Q5_1    = 7,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_Q8_K    = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_I8      = 24,
    GGML_I16     = 25,
    GGML_I32     = 26,
    GGML_I64     = 27,
    GGML_F64     = 28,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
    GGML_MXFP4   = 39,
    GGML_NVFP4   = 40,
    // Internal runtime-only repacked layouts (0 extra VRAM, never written to GGUF files)
    GGML_Q8_0_P  = 1008, // Planar Q8_0: [N, K] contiguous int8 qs followed by [N, K/32] contiguous fp16 scales
    GGML_Q4_0_P  = 1009, // Planar Q4_0: [K/16,2,N] interleaved-nibble dwords, then [K/32,N] fp16 scales
    GGML_Q4_K_P  = 1012, // Planar Q4_K (per-expert): [N*nb, 128B qs | 16B hdr], 0 extra VRAM, 16B-aligned
    GGML_Q5_K_P  = 1013, // Planar Q5_K (per-expert): [N*nb, 128B qs | 32B qh | 16B hdr], 0 extra VRAM, 16B-aligned
    GGML_Q6_K_P  = 1014, // Planar Q6_K (per-expert): [N*nb, 128B ql | 64B qh | 16B sc | 2B d], 0 extra VRAM, 16B-aligned
    GGML_XEBIT4  = 1040, // XeBit4 G16 column-major: per expert [q_pack(I32 [K/8,N]) | u_pack(U16 [K/64,N]) | d_row(F32 [N])]
    GGML_PLE_INT8_BF16 = 1041, // Host PLE INT8 row128: 128 int8 + 2B BF16 direct scale (130 B/row)
    GGML_PLE_BF16_SHARDED = 1042, // Sharded BF16 PLE table (128x BF16 = 256B/row across safetensors shards)
    GGML_PLE_LM4_BF16 = 1043, // Host PLE LM4 row128 (XE4NGR1 format 3): 64B = 128 4-bit codebook indices
    GGML_XEBIT3  = 1044, // XeBit3 G16 column-major (xebit3_g16_v1): per expert [q_pack(I32 [3K/32,N]) | u_pack(U16 [K/64,N]) | d_row(F32 [N])]
};

inline size_t xebit4_align64(size_t n) { return (n + 63u) & ~size_t(63u); }
// XeBit packed geometry by tier: q_pack rows = K * bits / 32, u_pack rows = K / 64, d_row = N floats.
inline size_t xebit_q_bytes(int N, int K, int bits) {
    return static_cast<size_t>(K) * static_cast<size_t>(bits) / 32u * static_cast<size_t>(N) * 4u;
}
inline size_t xebit4_q_bytes(int N, int K) { return xebit_q_bytes(N, K, 4); }
inline size_t xebit4_u_bytes(int N, int K) { return static_cast<size_t>(K / 64) * static_cast<size_t>(N) * 2u; }
inline size_t xebit4_d_bytes(int N)        { return static_cast<size_t>(N) * 4u; }
inline size_t xebit_u_offset(int N, int K, int bits) { return xebit4_align64(xebit_q_bytes(N, K, bits)); }
inline size_t xebit_d_offset(int N, int K, int bits) {
    return xebit_u_offset(N, K, bits) + xebit4_align64(xebit4_u_bytes(N, K));
}
inline size_t xebit_expert_bytes(int N, int K, int bits) {
    return xebit_d_offset(N, K, bits) + xebit4_align64(xebit4_d_bytes(N));
}
inline size_t xebit4_u_offset(int N, int K) { return xebit_u_offset(N, K, 4); }
inline size_t xebit4_d_offset(int N, int K) { return xebit_d_offset(N, K, 4); }
inline size_t xebit4_expert_bytes(int N, int K) { return xebit_expert_bytes(N, K, 4); }
inline int xebit_bits_of(uint32_t type) {
    return (type == GGML_XEBIT3) ? 3 : ((type == GGML_XEBIT4) ? 4 : 0);
}

struct XebitMoeTierPolicy {
    bool supported = false;        // both gate_up and down are packed XeBit 3/4-bit
    bool mixed = false;            // gate_up and down use different bit widths
    bool requires_3bit_flag = false; // at least one side needs B70_XEBIT3 or B70_XEBIT3_EXPAND
};

inline XebitMoeTierPolicy xebit_moe_tier_policy(int gu_bits, int dn_bits) {
    XebitMoeTierPolicy p;
    const bool gu_ok = (gu_bits == 3 || gu_bits == 4);
    const bool dn_ok = (dn_bits == 3 || dn_bits == 4);
    p.supported = gu_ok && dn_ok;
    p.mixed = p.supported && gu_bits != dn_bits;
    p.requires_3bit_flag = p.supported && (gu_bits == 3 || dn_bits == 3);
    return p;
}

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_PLE_BF16_SHARDED: return 1;
        case GGML_I32:    return 1;
        case GGML_Q4_0:   return 32;
        case GGML_Q5_0:   return 32;
        case GGML_Q8_0:   return 32;
        case GGML_Q8_0_P: return 32;
        case GGML_Q4_0_P: return 32;
        case GGML_Q4_K:   return 256;
        case GGML_Q4_K_P: return 256;
        case GGML_Q5_K:   return 256;
        case GGML_Q5_K_P: return 256;
        case GGML_Q6_K:   return 256;
        case GGML_Q6_K_P: return 256;
        case GGML_IQ4_NL: return 32;
        case GGML_IQ4_XS: return 256;
        case GGML_IQ2_XXS: return 256;
        case GGML_IQ2_XS:  return 256;
        case GGML_IQ2_S:   return 256;
        case GGML_IQ3_XXS: return 256;
        case GGML_IQ3_S:   return 256;
        case GGML_IQ1_S:   return 256;
        case GGML_IQ1_M:   return 256;
        case GGML_NVFP4:  return 64;
        case GGML_XEBIT4: return 64;
        case GGML_XEBIT3: return 64;
        case GGML_PLE_INT8_BF16: return 128;
        case GGML_PLE_LM4_BF16: return 128;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_PLE_BF16_SHARDED: return 2;
        case GGML_I32:    return 4;
        case GGML_Q4_0:   return 18;
        case GGML_Q5_0:   return 22;
        case GGML_Q8_0:   return 34;
        case GGML_Q8_0_P: return 34;
        case GGML_Q4_0_P: return 18;
        case GGML_Q4_K:   return 144;
        case GGML_Q4_K_P: return 144;
        case GGML_Q5_K:   return 176;
        case GGML_Q5_K_P: return 176;
        case GGML_Q6_K:   return 210;
        case GGML_Q6_K_P: return 210;
        case GGML_IQ4_NL: return 18;
        case GGML_IQ4_XS: return 136;
        case GGML_IQ2_XXS: return 66;
        case GGML_IQ2_XS:  return 74;
        case GGML_IQ2_S:   return 82;
        case GGML_IQ3_XXS: return 98;
        case GGML_IQ3_S:   return 110;
        case GGML_IQ1_S:   return 50;
        case GGML_IQ1_M:   return 56;
        case GGML_NVFP4:  return 36;
        case GGML_XEBIT4: return 34; // 32B q_pack + 2B u_pack per 64 elems (excluding 4B/row d_row)
        case GGML_XEBIT3: return 26; // 24B q_pack + 2B u_pack per 64 elems (excluding 4B/row d_row)
        case GGML_PLE_INT8_BF16: return 130;
        case GGML_PLE_LM4_BF16: return 64; // 128 x 4-bit codebook indices
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_row_bytes(uint32_t t, uint64_t ne0) {
    size_t bl = ggml_block_elems(t);
    size_t bb = ggml_block_bytes(t);
    if (ne0 % bl != 0) throw std::runtime_error("Tensor ne0 not divisible by block size");
    uint64_t n_blocks = ne0 / bl;
    if (n_blocks > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / bb)) {
        throw std::runtime_error("Tensor row byte size overflow");
    }
    return static_cast<size_t>(n_blocks) * bb;
}

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:    return "F32";
        case GGML_F16:    return "F16";
        case GGML_BF16:   return "BF16";
        case GGML_I32:    return "I32";
        case GGML_Q4_0:   return "Q4_0";
        case GGML_Q5_0:   return "Q5_0";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_Q8_0_P: return "Q8_0_P";
        case GGML_Q4_0_P: return "Q4_0_P";
        case GGML_Q4_K:   return "Q4_K";
        case GGML_Q4_K_P: return "Q4_K_P";
        case GGML_Q5_K:   return "Q5_K";
        case GGML_Q5_K_P: return "Q5_K_P";
        case GGML_Q6_K:   return "Q6_K";
        case GGML_Q6_K_P: return "Q6_K_P";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_IQ4_XS: return "IQ4_XS";
        case GGML_IQ2_XXS: return "IQ2_XXS";
        case GGML_IQ2_XS:  return "IQ2_XS";
        case GGML_IQ2_S:   return "IQ2_S";
        case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ3_S:   return "IQ3_S";
        case GGML_IQ1_S:   return "IQ1_S";
        case GGML_IQ1_M:   return "IQ1_M";
        case GGML_NVFP4:  return "NVFP4";
        case GGML_XEBIT4: return "XEBIT4";
        case GGML_XEBIT3: return "XEBIT3";
        case GGML_PLE_INT8_BF16: return "PLE_INT8_BF16";
        case GGML_PLE_LM4_BF16: return "PLE_LM4_BF16";
        case GGML_PLE_BF16_SHARDED: return "PLE_BF16_SHARDED";
        default:          return "UNKNOWN";
    }
}

// -----------------------------------------------------------------------------
// Shared Host+Device IEEE-754 Scalar Helpers (bit-identical to inkling2/src/{formats,bfsplit}.hpp)
// -----------------------------------------------------------------------------

inline float mac(float acc, float a, float b) {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#elif !defined(B70_SHARED_HOST_ONLY)
    return sycl::fma(a, b, acc);
#else
    return std::fma(a, b, acc);
#endif
}

inline float f16_bits_to_f32(uint16_t h) {
#ifndef B70_SHARED_HOST_ONLY
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
#endif
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

// Exact round-to-nearest-even FP32 -> BF16 bits & 3-part exact split (x = a + b + c exact!)
// Matches inkling2/src/bfsplit.hpp bit-for-bit.
inline uint16_t bf_rn(float f) {
#ifndef B70_SHARED_HOST_ONLY
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
#else
    const uint32_t u = std::bit_cast<uint32_t>(f);
#endif
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void bf16_split3(float x, uint16_t& a, uint16_t& b, uint16_t& c) {
    a = bf_rn(x);
    const float r1 = x - bf16_bits_to_f32(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf16_bits_to_f32(b));
}

inline void bf16_split2(float x, uint16_t& a, uint16_t& b) {
    a = bf_rn(x);
    b = bf_rn(x - bf16_bits_to_f32(a));
}

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline float rd_f32(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0])
               | (static_cast<uint32_t>(p[1]) << 8)
               | (static_cast<uint32_t>(p[2]) << 16)
               | (static_cast<uint32_t>(p[3]) << 24);
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float iq4nl_val(int idx) {
    constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return static_cast<float>(kvalues_iq4nl[idx & 15]);
}

inline float nvfp4_val(int idx) {
    constexpr int8_t kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    return static_cast<float>(kvalues_mxfp4[idx & 15]);
}

inline float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
#ifndef B70_SHARED_HOST_ONLY
    float raw = (e == 0) ? sycl::ldexp(static_cast<float>(m), -9)
                         : sycl::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#else
    float raw = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                         : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#endif
    return raw * 0.5f;
}

// Signed E4M3 (e4m3fn: S1E4M3, bias 7, max 448, 0x7F/0xFF are NaN) for the QSA indexer pool (E28 step 3).
// Symmetric values with 3 mantissa bits: |rel err| <= 2^-4 of the value, or <= 2^-4 of the row scale for
// subnormals. Decode is exact for every code the encoder emits.
inline float e4m3_to_f32(uint8_t b) {
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0xFu && m == 0x7u) return 0.0f;   // 0x7F/0xFF are NaN; e4m3_encode never emits them
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = sign;
        } else {
            // Subnormal: m * 2^-9, normalized to a float bit pattern (exact for m = 1..7).
            const int l = (m >= 4u) ? 2 : ((m >= 2u) ? 1 : 0);
            const uint32_t mant = (m - (1u << l)) << (23 - l);
            bits = sign | ((118u + static_cast<uint32_t>(l)) << 23) | mant;
        }
    } else {
        bits = sign | ((e + 120u) << 23) | (m << 20);
    }
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

// Round-to-nearest, saturating encode of a value already scaled into the e4m3 range (|v| <= 448).
inline uint8_t e4m3_encode(float v) {
#ifndef B70_SHARED_HOST_ONLY
    const bool neg = v < 0.0f;
    float a = sycl::fabs(v);
#else
    const bool neg = v < 0.0f;
    float a = std::fabs(v);
#endif
    const uint8_t sign = neg ? 0x80u : 0u;
    if (!(a > 0.0f)) return 0;                       // zero and NaN collapse to +0
    if (a > 448.0f) a = 448.0f;                      // e4m3fn saturates instead of going to inf
    if (a < 0.015625f) {                             // subnormal grid, step 2^-9
        const int m = static_cast<int>(a * 512.0f + 0.5f);
        return m < 8 ? static_cast<uint8_t>(sign | m) : static_cast<uint8_t>(sign | 8u);
    }
    int e = 0;
#ifndef B70_SHARED_HOST_ONLY
    float mant = sycl::frexp(a, &e) * 2.0f;   // a = mant * 2^e, mant in [1, 2)
#else
    float mant = std::frexp(a, &e) * 2.0f;
#endif
    --e;                                             // e in [-6, 8]
    int m = static_cast<int>((mant - 1.0f) * 8.0f + 0.5f);
    if (m >= 8) { m = 0; ++e; }
    int ef = e + 7;
    if (ef > 15) { ef = 15; m = 6; }                 // 448 = 1.75 * 2^8
    return static_cast<uint8_t>(sign | (static_cast<unsigned>(ef) << 3) | static_cast<unsigned>(m));
}

// Exact IEEE-754 negation by sign-bit flip. Unary minus on an IEEE-754 value is
// defined as "flip bit 31": magnitude, exponent, the NaN payload and ±0 all
// survive untouched, so this is bit-identical to -v for every 32-bit pattern
// while costing one integer XOR on Xe instead of predicate + select.
inline float f32_flip_sign(float v, uint32_t mask) {
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v) ^ mask);
#else
    return std::bit_cast<float>(std::bit_cast<uint32_t>(v) ^ mask);
#endif
}

// Apply weight sign bit `j` of a sign byte to a decoded value.
//   SIGN_XOR == false : predicate + select on the value (setp + sel). The
//                       full-block decoders used to multiply by a selected
//                       ±1.0f; v * ±1.0f is exact, so both forms are bit-equal
//                       and this one drops a multiply.
//   SIGN_XOR == true  : shift the isolated bit to 31 and XOR (exact negation)
// j is a per-unroll constant in the decoders, so `31 - j` folds to an immediate.
template <bool SIGN_XOR>
inline float iq_signed(float v, uint8_t signs, int j) {
    if constexpr (SIGN_XOR) {
        return f32_flip_sign(v, (static_cast<uint32_t>(signs) << (31 - j)) & 0x80000000u);
    } else {
        return (signs & kmask_iq2xs[j]) ? -v : v;
    }
}

// -----------------------------------------------------------------------------
// IQ1/IQ2/IQ3 block decoders — transcription of llama.cpp ggml-quants.c reference
// (MIT License, Copyright (c) 2023-2026 The ggml authors; see shared/iq_tables.hpp).
// Each decoder walks one 256-element block and calls store(i, value) with i in [0,256).
// SIGN_XOR selects the sign application (see iq_signed); default keeps the
// original predicate+select.
// -----------------------------------------------------------------------------
inline uint32_t iq_rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

template <bool SIGN_XOR = false, typename Store>
inline void iq_decode_iq2_xxs(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    const uint8_t* qs = blk + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t a0 = iq_rd_u32(qs + 8 * ib32);
        const uint32_t a1 = iq_rd_u32(qs + 8 * ib32 + 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t  signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const float v = db * static_cast<float>((grid >> (8 * j)) & 0xFFu);
                store(ib32 * 32 + l * 8 + j, iq_signed<SIGN_XOR>(v, signs, j));
            }
        }
    }
}

template <bool SIGN_XOR = false, typename Store>
inline void iq_decode_iq2_xs(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = blk[66 + ib32];
        const float db[2] = {d * (0.5f + static_cast<float>(sc & 0x0F)) * 0.25f,
                             d * (0.5f + static_cast<float>(sc >> 4))   * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd_u16(blk + 2 + 2 * (4 * ib32 + l));
            const uint64_t grid = iq2xs_grid[q & 511u];
            const uint8_t  signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) {
                const float v = db[l / 2] * static_cast<float>((grid >> (8 * j)) & 0xFFu);
                store(ib32 * 32 + l * 8 + j, iq_signed<SIGN_XOR>(v, signs, j));
            }
        }
    }
}

template <bool SIGN_XOR = false, typename Store>
inline void iq_decode_iq2_s(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = blk[74 + ib32];
        const uint8_t qh = blk[66 + ib32];
        const float db[2] = {d * (0.5f + static_cast<float>(sc & 0x0F)) * 0.25f,
                             d * (0.5f + static_cast<float>(sc >> 4))   * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const int idx = static_cast<int>(blk[2 + 4 * ib32 + l]) | ((qh << (8 - 2 * l)) & 0x300);
            const uint64_t grid = iq2s_grid[idx];
            const uint8_t  signs = blk[34 + 4 * ib32 + l];
            for (int j = 0; j < 8; ++j) {
                const float v = db[l / 2] * static_cast<float>((grid >> (8 * j)) & 0xFFu);
                store(ib32 * 32 + l * 8 + j, iq_signed<SIGN_XOR>(v, signs, j));
            }
        }
    }
}

template <bool SIGN_XOR = false, typename Store>
inline void iq_decode_iq3_xxs(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = iq_rd_u32(blk + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t* q8 = blk + 2 + 8 * ib32;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g1 = iq3xxs_grid[q8[2 * l + 0]];
            const uint32_t g2 = iq3xxs_grid[q8[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const float a = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                const float b = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                store(ib32 * 32 + l * 8 + j,     iq_signed<SIGN_XOR>(a, signs, j));
                store(ib32 * 32 + l * 8 + j + 4, iq_signed<SIGN_XOR>(b, signs, j + 4));
            }
        }
    }
}

template <bool SIGN_XOR = false, typename Store>
inline void iq_decode_iq3_s(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    for (int p = 0; p < 4; ++p) {
        const uint8_t sc = blk[106 + p];
        const float db[2] = {d * (1.0f + 2.0f * static_cast<float>(sc & 0x0F)),
                             d * (1.0f + 2.0f * static_cast<float>(sc >> 4))};
        for (int h = 0; h < 2; ++h) {
            const uint8_t qh = blk[66 + 2 * p + h];
            const uint8_t* qb = blk + 2 + 16 * p + 8 * h;
            const uint8_t* sb = blk + 74 + 8 * p + 4 * h;
            const int base = (2 * p + h) * 32;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = static_cast<uint32_t>(qb[2 * l + 0]) | (((qh >> (2 * l))     & 1u) << 8);
                const uint32_t i2 = static_cast<uint32_t>(qb[2 * l + 1]) | (((qh >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g1 = iq3s_grid[i1];
                const uint32_t g2 = iq3s_grid[i2];
                const uint8_t signs = sb[l];
                for (int j = 0; j < 4; ++j) {
                    const float a = db[h] * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float b = db[h] * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    store(base + l * 8 + j,     iq_signed<SIGN_XOR>(a, signs, j));
                    store(base + l * 8 + j + 4, iq_signed<SIGN_XOR>(b, signs, j + 4));
                }
            }
        }
    }
}

constexpr float kIq1sDelta = 0.125f;

template <typename Store>
inline void iq_decode_iq1_s(const uint8_t* blk, Store&& store) {
    const float d = f16_bits_to_f32(rd_u16(blk));
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = rd_u16(blk + 34 + 2 * ib);
        const float dl = d * (2.0f * static_cast<float>((qh >> 12) & 7) + 1.0f);
        const float delta = (qh & 0x8000) ? -kIq1sDelta : kIq1sDelta;
        for (int l = 0; l < 4; ++l) {
            const int idx = static_cast<int>(blk[2 + 4 * ib + l]) | (static_cast<int>((qh >> (3 * l)) & 7) << 8);
            const uint64_t grid = iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xFFu);
                store(ib * 32 + l * 8 + j, dl * (static_cast<float>(g) + delta));
            }
        }
    }
}

template <typename Store>
inline void iq_decode_iq1_m(const uint8_t* blk, Store&& store) {
    const uint16_t sc[4] = {rd_u16(blk + 48), rd_u16(blk + 50), rd_u16(blk + 52), rd_u16(blk + 54)};
    const uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                                     ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    const float d = f16_bits_to_f32(scale_u16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* qs = blk + 4 * ib;
        const uint8_t* qh = blk + 32 + 2 * ib;
        const uint16_t s = sc[ib / 2];
        const int sh = 6 * (ib % 2);
        const float dl1 = d * (2.0f * static_cast<float>((s >> (sh + 0)) & 7) + 1.0f);
        const float dl2 = d * (2.0f * static_cast<float>((s >> (sh + 3)) & 7) + 1.0f);
        const int idx[4] = {static_cast<int>(qs[0]) | ((qh[0] << 8) & 0x700),
                            static_cast<int>(qs[1]) | ((qh[0] << 4) & 0x700),
                            static_cast<int>(qs[2]) | ((qh[1] << 8) & 0x700),
                            static_cast<int>(qs[3]) | ((qh[1] << 4) & 0x700)};
        const float delta[4] = {(qh[0] & 0x08) ? -kIq1sDelta : kIq1sDelta,
                                (qh[0] & 0x80) ? -kIq1sDelta : kIq1sDelta,
                                (qh[1] & 0x08) ? -kIq1sDelta : kIq1sDelta,
                                (qh[1] & 0x80) ? -kIq1sDelta : kIq1sDelta};
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq1s_grid[idx[l]];
            const float dl = (l < 2) ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) {
                const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xFFu);
                store(ib * 32 + l * 8 + j, dl * (static_cast<float>(g) + delta[l]));
            }
        }
    }
}

// Host/device per-block helpers: full 256-element dequant and 256-element dot product.
inline void iq_dequant_block(uint32_t wtype, const uint8_t* blk, float* dst) {
    auto store = [dst](int i, float v) { dst[i] = v; };
    switch (wtype) {
        case GGML_IQ2_XXS: iq_decode_iq2_xxs(blk, store); break;
        case GGML_IQ2_XS:  iq_decode_iq2_xs(blk, store);  break;
        case GGML_IQ2_S:   iq_decode_iq2_s(blk, store);   break;
        case GGML_IQ3_XXS: iq_decode_iq3_xxs(blk, store); break;
        case GGML_IQ3_S:   iq_decode_iq3_s(blk, store);   break;
        case GGML_IQ1_S:   iq_decode_iq1_s(blk, store);   break;
        case GGML_IQ1_M:   iq_decode_iq1_m(blk, store);   break;
        default: throw std::runtime_error("iq_dequant_block unsupported type: " + std::to_string(wtype));
    }
}

// 256-element block dot product. SIGN_XOR selects the sign application in the
// full-block decoders (same flag as the g8 group decoders); the fp32
// accumulation order is the store order, identical for both settings.
template <uint32_t WType, bool SIGN_XOR = false>
inline float iq_dot_block(const uint8_t* blk, const float* x) {
    float acc = 0.0f;
    auto store = [&acc, x](int i, float v) { acc = mac(acc, v, x[i]); };
    if constexpr (WType == GGML_IQ2_XXS)      iq_decode_iq2_xxs<SIGN_XOR>(blk, store);
    else if constexpr (WType == GGML_IQ2_XS)  iq_decode_iq2_xs<SIGN_XOR>(blk, store);
    else if constexpr (WType == GGML_IQ2_S)   iq_decode_iq2_s<SIGN_XOR>(blk, store);
    else if constexpr (WType == GGML_IQ3_XXS) iq_decode_iq3_xxs<SIGN_XOR>(blk, store);
    else if constexpr (WType == GGML_IQ3_S)   iq_decode_iq3_s<SIGN_XOR>(blk, store);
    else if constexpr (WType == GGML_IQ1_S)   iq_decode_iq1_s(blk, store);
    else if constexpr (WType == GGML_IQ1_M)   iq_decode_iq1_m(blk, store);
    else static_assert(WType == GGML_IQ2_XXS, "iq_dot_block: unsupported IQ type");
    return acc;
}

// Fused per-group (8 values) IQ decoder. Every 256-element IQ2/IQ3/IQ1 block is
// 32 groups of 8 values; group gq in [0,32) always maps to x[gq*8 .. gq*8+7].
// One work-item decodes one group, so a 16-lane subgroup covers 32 groups (one
// whole superblock) in two iterations with no idle lanes - the layout used by the
// fast GEMV/MoE kernels (shared/xe2_gemv.hpp).
template <uint32_t WType, bool SIGN_XOR = false>
inline void iq_decode_group(const uint8_t* blk, int gq, float (&w)[8]) {
    if constexpr (WType == GGML_IQ3_S) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int p = gq >> 3, h = (gq >> 2) & 1, l = gq & 3;
        const uint8_t sc = blk[106 + p];
        const float db = d * (1.0f + 2.0f * static_cast<float>(h ? (sc >> 4) : (sc & 0x0F)));
        const uint8_t qh = blk[66 + 2 * p + h];
        const uint8_t* qb = blk + 2 + 16 * p + 8 * h;
        const uint32_t g1 = iq3s_grid[static_cast<uint32_t>(qb[2 * l]) |
                                      ((static_cast<uint32_t>(qh >> (2 * l)) & 1u) << 8)];
        const uint32_t g2 = iq3s_grid[static_cast<uint32_t>(qb[2 * l + 1]) |
                                      ((static_cast<uint32_t>(qh >> (2 * l + 1)) & 1u) << 8)];
        const uint8_t signs = blk[74 + 8 * p + 4 * h + l];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            const float b = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
            w[j]     = iq_signed<SIGN_XOR>(a, signs, j);
            w[j + 4] = iq_signed<SIGN_XOR>(b, signs, j + 4);
        }
    } else if constexpr (WType == GGML_IQ3_XXS) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int ib32 = gq >> 2, l = gq & 3;
        const uint32_t aux = iq_rd_u32(blk + 66 + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t* q8 = blk + 2 + 8 * ib32;
        const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
        const uint32_t g1 = iq3xxs_grid[q8[2 * l]];
        const uint32_t g2 = iq3xxs_grid[q8[2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            const float b = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
            w[j]     = iq_signed<SIGN_XOR>(a, signs, j);
            w[j + 4] = iq_signed<SIGN_XOR>(b, signs, j + 4);
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int ib32 = gq >> 2, l = gq & 3;
        const uint32_t a0 = iq_rd_u32(blk + 2 + 8 * ib32);
        const uint32_t a1 = iq_rd_u32(blk + 2 + 8 * ib32 + 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint64_t grid = iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
        const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = db * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            w[j] = iq_signed<SIGN_XOR>(g, signs, j);
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int ib32 = gq >> 2, l = gq & 3;
        const uint8_t sc = blk[66 + ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const uint16_t q = rd_u16(blk + 2 + 2 * (4 * ib32 + l));
        const uint64_t grid = iq2xs_grid[q & 511u];
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = db * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            w[j] = iq_signed<SIGN_XOR>(g, signs, j);
        }
    } else if constexpr (WType == GGML_IQ2_S) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int ib32 = gq >> 2, l = gq & 3;
        const uint8_t sc = blk[74 + ib32];
        const uint8_t qh = blk[66 + ib32];
        const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const int idx = static_cast<int>(blk[2 + 4 * ib32 + l]) | ((qh << (8 - 2 * l)) & 0x300);
        const uint64_t grid = iq2s_grid[idx];
        const uint8_t signs = blk[34 + 4 * ib32 + l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = db * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            w[j] = iq_signed<SIGN_XOR>(g, signs, j);
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        const float d = f16_bits_to_f32(rd_u16(blk));
        const int ib = gq >> 2, l = gq & 3;
        const uint16_t qh = rd_u16(blk + 34 + 2 * ib);
        const float dl = d * (2.0f * static_cast<float>((qh >> 12) & 7) + 1.0f);
        const float delta = (qh & 0x8000) ? -kIq1sDelta : kIq1sDelta;
        const int idx = static_cast<int>(blk[2 + 4 * ib + l]) | (static_cast<int>((qh >> (3 * l)) & 7) << 8);
        const uint64_t grid = iq1s_grid[idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xFFu);
            w[j] = dl * (static_cast<float>(g) + delta);
        }
    } else if constexpr (WType == GGML_IQ1_M) {
        const uint16_t sc0 = rd_u16(blk + 48), sc1 = rd_u16(blk + 50);
        const uint16_t sc2 = rd_u16(blk + 52), sc3 = rd_u16(blk + 54);
        const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) |
                                                        ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
        const float d = f16_bits_to_f32(scale_u16);
        const int ib = gq >> 2, l = gq & 3;
        const uint16_t s = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const int sh = 6 * (ib % 2);
        const float dl = ((l < 2)
                          ? d * (2.0f * static_cast<float>((s >> (sh + 0)) & 7) + 1.0f)
                          : d * (2.0f * static_cast<float>((s >> (sh + 3)) & 7) + 1.0f));
        const uint8_t* qs = blk + 4 * ib;
        const uint8_t* qhp = blk + 32 + 2 * ib;
        const int idx = static_cast<int>(qs[l]) |
                        (((l & 1) ? ((qhp[l >> 1] << 4) & 0x700)
                                  : ((qhp[l >> 1] << 8) & 0x700)));
        const uint8_t hbit = (l == 0) ? (qhp[0] & 0x08) : (l == 1) ? (qhp[0] & 0x80)
                          : (l == 2) ? (qhp[1] & 0x08) : (qhp[1] & 0x80);
        const float delta = hbit ? -kIq1sDelta : kIq1sDelta;
        const uint64_t grid = iq1s_grid[idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xFFu);
            w[j] = dl * (static_cast<float>(g) + delta);
        }
    } else {
        static_assert(WType == GGML_IQ3_S, "iq_decode_group: unsupported IQ type");
    }
}

template <uint32_t WType, bool SIGN_XOR = false>
inline float iq_dot_group(const uint8_t* blk, int gq, const float* xg) {
    float w[8];
    iq_decode_group<WType, SIGN_XOR>(blk, gq, w);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = mac(acc, w[j], xg[j]);
    return acc;
}

inline bool is_iq_type(uint32_t t) {
    return t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS ||
           t == GGML_IQ3_S || t == GGML_IQ1_S || t == GGML_IQ1_M;
}

// Compile-time predicate for the fast 8-value-group IQ kernels.
template <uint32_t WType>
constexpr bool is_iq_g8_type() {
    return WType == GGML_IQ2_XXS || WType == GGML_IQ2_XS || WType == GGML_IQ2_S ||
           WType == GGML_IQ3_XXS || WType == GGML_IQ3_S || WType == GGML_IQ1_S || WType == GGML_IQ1_M;
}

// constexpr block byte size for device code (ggml_block_bytes throws on unknown).
constexpr size_t iq_block_bytes(uint32_t t) {
    return t == GGML_IQ2_XXS ? 66 : t == GGML_IQ2_XS ? 74 : t == GGML_IQ2_S ? 82 :
           t == GGML_IQ3_XXS ? 98 : t == GGML_IQ3_S ? 110 : t == GGML_IQ1_S ? 50 :
           t == GGML_IQ1_M ? 56 : 0;
}

// Row dot over a 16-lane (or wider) subgroup: group g = block*32 + gq, so
// x offset is g*8 and every lane is busy while g < 32*nb.
template <uint32_t WType, int SG, bool SIGN_XOR = false>
inline float iq_dot_row_sg(int lane, const uint8_t* wrow, const float* x, int K) {
    const int ngroups = (K / 256) * 32;
    const size_t bb = iq_block_bytes(WType);
    float acc = 0.0f;
    for (int g = lane; g < ngroups; g += SG) {
        acc += iq_dot_group<WType, SIGN_XOR>(wrow + static_cast<size_t>(g >> 5) * bb, g & 31, x + static_cast<size_t>(g) * 8);
    }
    return acc;
}

// Host/device row dequantizers for lazy-mmap PLE lookup (IQ4_NL primary, plus generic fallback)

inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        const float d = f16_bits_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<size_t>(b) * 32;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = qs[i];
            out[i]      = d * iq4nl_val(byte & 0x0F);
            out[i + 16] = d * iq4nl_val(byte >> 4);
        }
    }
}

inline void dequant_row(uint32_t wtype, const uint8_t* src, float* dst, int n, const float* lm4_lut = nullptr) {
    if (wtype == GGML_PLE_LM4_BF16) {
        if (!lm4_lut) throw std::runtime_error("dequant_row: GGML_PLE_LM4_BF16 needs a 16-entry codebook LUT");
        const int nb = n / 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 64u;
            float* out = dst + static_cast<size_t>(b) * 128;
            for (int i = 0; i < 64; ++i) {
                const uint8_t byte = blk[i];
                out[2 * i]     = lm4_lut[byte & 0x0Fu];
                out[2 * i + 1] = lm4_lut[byte >> 4];
            }
        }
        return;
    }
    if (wtype == GGML_PLE_INT8_BF16) {
        const int nb = n / 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 130u;
            const float sc = bf16_bits_to_f32(rd_u16(blk + 128));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk);
            float* out = dst + static_cast<size_t>(b) * 128;
            for (int i = 0; i < 128; ++i) out[i] = static_cast<float>(qs[i]) * sc;
        }
        return;
    }
    if (wtype == GGML_IQ4_NL) {
        dequant_iq4_nl_row(src, dst, n);
        return;
    }
    if (wtype == GGML_F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (wtype == GGML_F16) {
        for (int i = 0; i < n; ++i) dst[i] = f16_bits_to_f32(rd_u16(src + static_cast<size_t>(i) * 2));
        return;
    }
    if (wtype == GGML_BF16 || wtype == GGML_PLE_BF16_SHARDED) {
        for (int i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(rd_u16(src + static_cast<size_t>(i) * 2));
        return;
    }
    if (wtype == GGML_Q8_0) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 34;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            float* out = dst + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
        }
        return;
    }
    if (wtype == GGML_Q4_0) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = qs[i];
                out[i]      = d * static_cast<float>((byte & 0x0F) - 8);
                out[i + 16] = d * static_cast<float>((byte >> 4) - 8);
            }
        }
        return;
    }
    if (wtype == GGML_Q4_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 144;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const float dmin = f16_bits_to_f32(rd_u16(blk + 2));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(grp * 2 + 0, blk + 4, sc0, mn0);
                get_scale_min_k4(grp * 2 + 1, blk + 4, sc1, mn1);
                const float d0 = d * sc0, m0 = dmin * mn0;
                const float d1 = d * sc1, m1 = dmin * mn1;
                const uint8_t* q = blk + 16 + grp * 32;
                for (int l = 0; l < 32; ++l) {
                    out[grp * 64 + l]      = d0 * static_cast<float>(q[l] & 0x0F) - m0;
                    out[grp * 64 + 32 + l] = d1 * static_cast<float>(q[l] >> 4)   - m1;
                }
            }
        }
        return;
    }
    if (wtype == GGML_Q5_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 176;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const float dmin = f16_bits_to_f32(rd_u16(blk + 2));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(grp * 2 + 0, blk + 4, sc0, mn0);
                get_scale_min_k4(grp * 2 + 1, blk + 4, sc1, mn1);
                const float d0 = d * sc0, m0 = dmin * mn0;
                const float d1 = d * sc1, m1 = dmin * mn1;
                const uint8_t* q = blk + 48 + grp * 32;
                const uint8_t* hb = blk + 16;
                const uint8_t bit0 = static_cast<uint8_t>(1u << (grp * 2));
                const uint8_t bit1 = static_cast<uint8_t>(1u << (grp * 2 + 1));
                for (int l = 0; l < 32; ++l) {
                    int q0 = (q[l] & 0x0F) + ((hb[l] & bit0) ? 16 : 0);
                    int q1 = (q[l] >> 4)   + ((hb[l] & bit1) ? 16 : 0);
                    out[grp * 64 + l]      = d0 * static_cast<float>(q0) - m0;
                    out[grp * 64 + 32 + l] = d1 * static_cast<float>(q1) - m1;
                }
            }
        }
        return;
    }
    if (wtype == GGML_Q6_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 210;
            const float d = f16_bits_to_f32(rd_u16(blk + 208));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* ql = blk + half_idx * 64;
                const uint8_t* qh = blk + 128 + half_idx * 32;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192) + half_idx * 8;
                float* ho = out + half_idx * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = ((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    ho[l +  0] = d * sc[is + 0] * q1;
                    ho[l + 32] = d * sc[is + 2] * q2;
                    ho[l + 64] = d * sc[is + 4] * q3;
                    ho[l + 96] = d * sc[is + 6] * q4;
                }
            }
        }
        return;
    }
    if (is_iq_type(wtype)) {
        const int nb = n / 256;
        const size_t bb = ggml_block_bytes(wtype);
        for (int b = 0; b < nb; ++b) {
            iq_dequant_block(wtype, src + static_cast<size_t>(b) * bb, dst + static_cast<size_t>(b) * 256);
        }
        return;
    }
    if (wtype == GGML_IQ4_XS) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 136;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint16_t scales_h = rd_u16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = blk + 8 + ib * 16;
                for (int j = 0; j < 16; ++j) {
                    out[ib * 32 + j]      = dl * iq4nl_val(qs[j] & 0x0F);
                    out[ib * 32 + j + 16] = dl * iq4nl_val(qs[j] >> 4);
                }
            }
        }
        return;
    }
    throw std::runtime_error("dequant_row unsupported GGML type: " + std::to_string(wtype));
}

// -----------------------------------------------------------------------------
// GGUF Tensor & Unified ModelConfig
// -----------------------------------------------------------------------------

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    const MappedFile* file_ptr = nullptr;
};

// Split MoE experts (ffn_gate_exps.weight / ffn_up_exps.weight) are read by kernels that take one
// type for both tensors. Fail closed instead of misreading an up tensor with the gate type.
inline void require_matching_split_moe_gate_up(const TensorInfo& gate, const TensorInfo& up) {
    const bool same_shape = gate.n_dims == up.n_dims && gate.ne[0] == up.ne[0] &&
                            gate.ne[1] == up.ne[1] && gate.ne[2] == up.ne[2] && gate.ne[3] == up.ne[3];
    if (!same_shape)
        throw std::runtime_error("Mismatched split MoE gate/up tensor shape: " + gate.name + " vs " + up.name);
    if (gate.type != up.type)
        throw std::runtime_error("Unsupported mixed split MoE gate/up tensor types: " + gate.name + " (" +
                                 ggml_type_name(gate.type) + ") vs " + up.name + " (" +
                                 ggml_type_name(up.type) + "); both must use the same GGML type");
}

enum class RopeSectionOrderStatus { Ok, WarnDefaultZyxt, Conflict, InvalidString };

struct RopeSectionOrderCheck {
    RopeSectionOrderStatus status = RopeSectionOrderStatus::Ok;
    std::string message;
};

// M-RoPE `<arch>.rope.section_order` policy (llama.cpp#35686). Only checked for qwen4exp, the graph
// that consumes `rope.dimension_sections` (vision M-RoPE); missing values default to "zyxt".
inline bool is_mrope_section_order_arch(std::string_view arch) noexcept {
    return arch == "qwen4exp";
}

inline bool is_valid_rope_section_order_ident(std::string_view s) noexcept {
    if (s.empty() || s.size() > 64) return false;
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline RopeSectionOrderCheck check_mrope_section_order(
    std::string_view arch, const std::vector<int>& rope_sections,
    const std::unordered_map<std::string, std::string>& meta_s) {
    if (rope_sections.empty() || !is_mrope_section_order_arch(arch)) return {};
    const std::string key = std::string(arch) + ".rope.section_order";
    const auto it = meta_s.find(key);
    if (it == meta_s.end())
        return {RopeSectionOrderStatus::WarnDefaultZyxt,
                key + " missing with rope.dimension_sections present; defaulting to zyxt"};
    if (!is_valid_rope_section_order_ident(it->second))
        return {RopeSectionOrderStatus::InvalidString,
                key + " has invalid section_order string (len=" + std::to_string(it->second.size()) + ")"};
    if (it->second == "zyxt") return {};
    return {RopeSectionOrderStatus::Conflict,
            key + " expected zyxt with rope.dimension_sections, got '" + it->second + "'"};
}

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layers = 0;
    int nextn_predict_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int vocab_size = 0;
    int max_ctx_train = 4096;
    int orig_ctx_len = 4096;

    int n_trunk_layers() const { return n_layers - nextn_predict_layers; }

    // MoE extensions (Gemma-4-26B-A4B, Qwen3.6-35B-A3B / qwen35moe, qwen3moe, qwen4exp)
    int expert_count = 0;
    int expert_used_count = 0;
    int expert_ff_len = 0;
    int expert_shared_ff_len = 0;
    float expert_weights_scale = 1.0f;

    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float rope_attn_factor = 1.0f;
    bool rope_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    int eot_id = -1;
    std::vector<int32_t> control_token_ids;

    // Gemma 4 extensions
    int swa_window = 0;
    int head_dim_swa = 0;
    int rope_dim_swa = 0;
    float rope_theta_swa = 10000.0f;
    float final_logit_softcap = 0.0f;
    int shared_kv_layers = 0;
    int n_embd_per_layer = 0;
    std::vector<int> layer_kv_heads;
    std::vector<bool> layer_is_swa;

    // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet extensions
    int full_attn_interval = 4;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 0;
    std::vector<bool> layer_is_recurrent;

    // Qwen 4 (qwen4exp) Hyper-Connections, QSA MQA Indexer, & PLE n-gram hash extensions
    int hc_mult = 0;
    int hc_low_rank = 0;
    int indexer_n_head = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;
    int indexer_kpool = 0;
    std::vector<int> compress_ratios;
    std::vector<int> rope_sections;

    std::vector<bool> layer_is_ple;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    int ple_image_token_id = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;
    int ple_bin_format = 1;                  // 1 = INT8_ROW128 (130 B/row), 3 = LM4_GLOBAL_ROW128 (64 B/row)
    std::vector<float> ple_lm4_centroids;    // format 3 only: 16 FP32 Lloyd-Max codebook entries

    // HuggingFace Safetensors checkpoint metadata (BF16 and XeBit4)
    bool is_bf16_hf = false;
    bool is_xebit4_hf = false;
    bool hf_gdn_grouped = false; // HF interleaved GDN V-head ordering: h_k = (hv_offset + h_v) / (H_v / H_k)
    int had_seed = 101;
    int had_block = 128;
};

class GGUFFile {
public:
    MappedFile file;
    std::vector<std::unique_ptr<MappedFile>> extra_files;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    std::unordered_map<std::string, std::vector<int64_t>> meta_ia;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;

    struct SingleFileOnly {};
    GGUFFile(const std::string& path, SingleFileOnly) : file(path) {
        parse_file(file, true);
    }

    explicit GGUFFile(const std::string& path, const std::string& extra_ple_path = "")
        : file(path) {
        parse_file(file, true);
        discover_and_load_splits(path, extra_ple_path);
        finalize_config();
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const TensorInfo& require(const std::string& name) const {
        const TensorInfo* t = find(name);
        if (!t) throw std::runtime_error("Missing required GGUF tensor: " + name);
        return *t;
    }

    // --mtp-head: keep the validated donor mapping alive alongside the target view.
    std::shared_ptr<const GGUFFile> mtp_head_donor() const { return mtp_head_donor_; }

    // Validate a head-only donor GGUF fail-closed against this target's MTP layer
    // (tensors under `blk.<n_trunk>.`) and, only after every check passes, point
    // those names at the donor mapping in memory. The target file is never
    // modified; all donor tensors must match the target MTP set exactly in name,
    // shape and GGML type.
    bool merge_mtp_head_donor(const std::string& donor_path, int n_trunk, std::string& err) {
        err.clear();
        if (n_trunk < 0) {
            err = "invalid target trunk layer count " + std::to_string(n_trunk);
            return false;
        }
        const std::string prefix = "blk." + std::to_string(n_trunk) + ".";
        std::map<std::string, const TensorInfo*> expected;
        for (const auto& kv : tensors) {
            if (kv.first.rfind(prefix, 0) == 0) expected.emplace(kv.first, &kv.second);
        }
        if (expected.empty()) {
            err = "target has no MTP layer tensors under " + prefix + "*";
            return false;
        }
        std::shared_ptr<GGUFFile> donor;
        try {
            donor = std::make_shared<GGUFFile>(donor_path);
        } catch (const std::exception& e) {
            err = donor_path + ": cannot read donor GGUF: " + e.what();
            return false;
        }
        if (donor->meta_s.count("general.architecture") &&
            donor->cfg.arch != cfg.arch) {
            err = donor_path + ": donor architecture '" + donor->cfg.arch +
                  "' does not match target architecture '" + cfg.arch + "'";
            return false;
        }
        std::map<std::string, const TensorInfo*> got;
        for (const auto& kv : donor->tensors) {
            if (kv.first.rfind(prefix, 0) != 0) {
                err = donor_path + ": unexpected extra tensor " + kv.first +
                      " (donor must contain only " + prefix + "* MTP tensors)";
                return false;
            }
            got.emplace(kv.first, &kv.second);
        }
        if (got.empty()) {
            err = donor_path + ": no MTP tensors under " + prefix + "*";
            return false;
        }
        for (const auto& kv : expected) {
            if (!got.count(kv.first)) {
                err = donor_path + ": missing MTP tensor " + kv.first;
                return false;
            }
        }
        for (const auto& kv : got) {
            if (!expected.count(kv.first)) {
                err = donor_path + ": unexpected extra MTP tensor " + kv.first;
                return false;
            }
        }
        for (const auto& kv : expected) {
            const TensorInfo& want = *kv.second;
            const TensorInfo& have = *got.at(kv.first);
            if (want.type != have.type) {
                err = donor_path + ": " + kv.first + " type mismatch: target " +
                      ggml_type_name(want.type) + " (" + std::to_string(want.type) +
                      "), donor " + ggml_type_name(have.type) + " (" +
                      std::to_string(have.type) + ")";
                return false;
            }
            bool shape_ok = (want.n_dims == have.n_dims);
            for (uint32_t d = 0; shape_ok && d < 4; ++d) shape_ok = (want.ne[d] == have.ne[d]);
            if (!shape_ok) {
                auto shape_str = [](const TensorInfo& t) {
                    std::string s = "[";
                    for (uint32_t d = 0; d < t.n_dims; ++d) {
                        if (d) s += ",";
                        s += std::to_string(t.ne[d]);
                    }
                    return s + "]";
                };
                err = donor_path + ": " + kv.first + " shape mismatch: target " +
                      shape_str(want) + ", donor " + shape_str(have);
                return false;
            }
        }
        for (const auto& kv : expected) {
            tensors[kv.first] = *got.at(kv.first);
        }
        mtp_head_donor_ = donor;
        return true;
    }

private:
    std::shared_ptr<GGUFFile> mtp_head_donor_;
    const MappedFile* cur_file_ = nullptr;
    size_t pos_ = 0;
    std::vector<int32_t> control_token_ids_;

    template <typename T>
    T read_pod() {
        if (sizeof(T) > cur_file_->size - pos_) throw std::runtime_error("GGUF truncated");
        T v{};
        std::memcpy(&v, cur_file_->data + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        if (len > static_cast<uint64_t>(cur_file_->size - pos_)) throw std::runtime_error("GGUF string truncated");
        std::string s(reinterpret_cast<const char*>(cur_file_->data + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("Unknown GGUF scalar type: " + std::to_string(t));
        }
    }

    int64_t read_int_scalar(uint32_t t) {
        switch (t) {
            case 0:  return read_pod<uint8_t>();
            case 1:  return read_pod<int8_t>();
            case 2:  return read_pod<uint16_t>();
            case 3:  return read_pod<int16_t>();
            case 4:  return read_pod<uint32_t>();
            case 5:  return read_pod<int32_t>();
            case 7:  return read_pod<uint8_t>();
            case 10: return static_cast<int64_t>(read_pod<uint64_t>());
            case 11: return read_pod<int64_t>();
            default: throw std::runtime_error("Not an integer GGUF scalar type");
        }
    }

    void read_or_skip_array(const std::string& k, bool store_meta) {
        uint32_t at = read_pod<uint32_t>();
        uint64_t cnt = read_pod<uint64_t>();
        if (at == 8) {
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t len = read_pod<uint64_t>();
                if (len > static_cast<uint64_t>(cur_file_->size - pos_)) {
                    throw std::runtime_error("GGUF string array truncated");
                }
                pos_ += static_cast<size_t>(len);
            }
        } else if (store_meta && k == "tokenizer.ggml.token_type" && (at == 4 || at == 5)) {
            size_t elem_sz = scalar_size(at);
            if (cnt > static_cast<uint64_t>((cur_file_->size - pos_) / elem_sz)) {
                throw std::runtime_error("GGUF token_type array truncated");
            }
            control_token_ids_.clear();
            for (uint64_t i = 0; i < cnt; ++i) {
                int64_t v = read_int_scalar(at);
                // LLAMA_TOKEN_TYPE_CONTROL == 3 (e.g. <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>)
                if (v == 3 && control_token_ids_.size() < 1024u) {
                    control_token_ids_.push_back(static_cast<int32_t>(i));
                }
            }
        } else if (store_meta && cnt <= 512 &&
                   (at == 0 || at == 1 || at == 2 || at == 3 || at == 4 || at == 5 || at == 7 || at == 10 || at == 11)) {
            std::vector<int64_t> arr;
            arr.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) arr.push_back(read_int_scalar(at));
            meta_ia[k] = std::move(arr);
        } else {
            size_t elem_sz = scalar_size(at);
            if (cnt > static_cast<uint64_t>((cur_file_->size - pos_) / elem_sz)) {
                throw std::runtime_error("GGUF scalar array truncated");
            }
            pos_ += elem_sz * static_cast<size_t>(cnt);
        }
    }

    void parse_file(const MappedFile& mf, bool is_primary) {
        cur_file_ = &mf;
        if (mf.size < 24 || std::memcmp(mf.data, "GGUF", 4) != 0)
            throw std::runtime_error("Not a valid GGUF file");
        pos_ = 4;
        uint32_t ver = read_pod<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        uint64_t n_tensors = read_pod<uint64_t>();
        uint64_t n_kv = read_pod<uint64_t>();

        uint64_t file_align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t t = read_pod<uint32_t>();
            switch (t) {
                case 0: case 1: case 2: case 3: case 4: case 5: case 7: case 10: case 11: {
                    int64_t v = read_int_scalar(t);
                    if (k == "general.alignment") file_align = static_cast<uint64_t>(v);
                    if (is_primary || !meta_i.count(k)) meta_i[k] = v;
                    break;
                }
                case 6: {
                    float v = read_pod<float>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 12: {
                    double v = read_pod<double>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 8: {
                    std::string s = read_str();
                    if (s.size() <= 4096 && (is_primary || !meta_s.count(k))) meta_s[k] = std::move(s);
                    break;
                }
                case 9:
                    read_or_skip_array(k, is_primary || !meta_ia.count(k));
                    break;
                default:
                    throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(t));
            }
        }

        if (file_align == 0 || (file_align & (file_align - 1)) != 0) {
            throw std::runtime_error("Invalid GGUF alignment (must be non-zero power of two)");
        }
        if (is_primary) alignment = file_align;

        if (n_tensors > static_cast<uint64_t>(mf.size / 16)) {
            throw std::runtime_error("GGUF n_tensors exceeds file capacity");
        }
        std::vector<TensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_pod<uint32_t>();
            if (ti.n_dims == 0 || ti.n_dims > 4) {
                throw std::runtime_error("Invalid tensor n_dims=" + std::to_string(ti.n_dims) + " for " + ti.name);
            }
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t dim = read_pod<uint64_t>();
                if (dim == 0) {
                    throw std::runtime_error("Zero tensor dimension for " + ti.name);
                }
                ti.ne[d] = dim;
            }
            ti.type = read_pod<uint32_t>();
            ti.offset = read_pod<uint64_t>();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < 4; ++d) {
                if (ti.ne[d] > std::numeric_limits<uint64_t>::max() / rows) {
                    throw std::runtime_error("Tensor dimension overflow: " + ti.name);
                }
                rows *= ti.ne[d];
            }
            size_t rb = 0;
            try {
                rb = ggml_row_bytes(ti.type, ti.ne[0]);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string(e.what()) + " (tensor " + ti.name +
                                         " type=" + std::to_string(ti.type) + " in " + mf.path + ")");
            }
            if (rb > 0 && rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / rb)) {
                throw std::runtime_error("Tensor byte size overflow: " + ti.name);
            }
            ti.nbytes = rb * static_cast<size_t>(rows);
            list.push_back(std::move(ti));
        }

        if (static_cast<uint64_t>(pos_) > std::numeric_limits<uint64_t>::max() - (file_align - 1)) {
            throw std::runtime_error("GGUF data offset overflow");
        }
        uint64_t d_off = (static_cast<uint64_t>(pos_) + file_align - 1) & ~(file_align - 1);
        if (is_primary) data_offset = d_off;

        for (auto& ti : list) {
            if (d_off > mf.size || ti.offset > mf.size - d_off || ti.nbytes > mf.size - d_off - ti.offset)
                throw std::runtime_error("Tensor out of bounds: " + ti.name);
            if (tensors.count(ti.name))
                throw std::runtime_error("Duplicate GGUF tensor name: " + ti.name);
            ti.host_ptr = mf.data + d_off + ti.offset;
            ti.file_ptr = &mf;
            if (ti.name == "per_layer_token_embd.weight") {
                mf.advise_random(ti.host_ptr, ti.nbytes);
            }
            tensors.emplace(ti.name, std::move(ti));
        }
    }

    void discover_and_load_splits(const std::string& primary_path, const std::string& extra_ple_path) {
        std::vector<std::string> loaded_paths;
        loaded_paths.push_back(primary_path);

        // Auto-discover sibling GGUF shards matching "*-NNNNN-of-MMMMM.gguf"
        // (e.g. Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -> -00002-of-00002.gguf)
        const std::string suffix = ".gguf";
        if (primary_path.size() > 20 &&
            primary_path.compare(primary_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            // Pattern length: "-00001-of-00002.gguf" = 20 chars
            const size_t pat_pos = primary_path.size() - 20;
            if (primary_path[pat_pos] == '-' &&
                primary_path.compare(pat_pos + 6, 4, "-of-") == 0) {
                auto parse5 = [&](size_t p) -> int {
                    int val = 0;
                    for (int i = 0; i < 5; ++i) {
                        char c = primary_path[p + i];
                        if (c < '0' || c > '9') return -1;
                        val = val * 10 + (c - '0');
                    }
                    return val;
                };
                int cur_idx = parse5(pat_pos + 1);
                int total_n = parse5(pat_pos + 10);
                if (cur_idx >= 1 && total_n >= 2 && total_n <= 99999) {
                    std::string prefix = primary_path.substr(0, pat_pos);
                    for (int s = 1; s <= total_n; ++s) {
                        if (s == cur_idx) continue;
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total_n);
                        std::string sib = prefix + buf;
                        if (std::filesystem::exists(sib)) {
                            // Shard 2+ may hold lazy mmap PLE table; use random access advice on extra shards
                            auto mf = std::make_unique<MappedFile>(sib, true);
                            parse_file(*mf, false);
                            extra_files.push_back(std::move(mf));
                            loaded_paths.push_back(sib);
                        }
                    }
                }
            }
        }

        if (!extra_ple_path.empty()) {
            bool already = false;
            std::error_code ec;
            auto canon_extra = std::filesystem::weakly_canonical(extra_ple_path, ec);
            for (const auto& lp : loaded_paths) {
                if (lp == extra_ple_path || (!ec && std::filesystem::weakly_canonical(lp, ec) == canon_extra)) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                auto mf = std::make_unique<MappedFile>(extra_ple_path, true);
                parse_file(*mf, false);
                extra_files.push_back(std::move(mf));
            }
        }
    }

    void validate_split_moe_gate_up() const {
        static constexpr std::string_view kGateSuffix = "ffn_gate_exps.weight";
        for (const auto& kv : tensors) {
            const std::string& name = kv.first;
            if (name.size() < kGateSuffix.size() ||
                name.compare(name.size() - kGateSuffix.size(), kGateSuffix.size(), kGateSuffix) != 0)
                continue;
            const std::string up_name = name.substr(0, name.size() - kGateSuffix.size()) + "ffn_up_exps.weight";
            if (const TensorInfo* up = find(up_name)) require_matching_split_moe_gate_up(kv.second, *up);
        }
    }

    void finalize_config() {
        cfg.arch = meta_s.count("general.architecture") ? meta_s["general.architecture"] : "llama";
        cfg.name = meta_s.count("general.name") ? meta_s["general.name"] : cfg.arch;
        const std::string p = cfg.arch + ".";

        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            return it == meta_i.end() ? def : static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };

        cfg.n_layers = gi("block_count", 0);
        cfg.nextn_predict_layers = gi("nextn_predict_layers", 0);
        cfg.n_embd = gi("embedding_length", 0);
        cfg.n_ff = gi("feed_forward_length", 0);
        cfg.n_heads = gi("attention.head_count", 0);
        cfg.n_kv_heads = gi("attention.head_count_kv", cfg.n_heads);
        cfg.head_dim = gi("attention.key_length", cfg.n_heads > 0 ? cfg.n_embd / cfg.n_heads : 0);
        cfg.rope_dim = gi("rope.dimension_count", cfg.head_dim);
        cfg.max_ctx_train = gi("context_length", 4096);
        cfg.orig_ctx_len = gi("rope.scaling.original_context_length", cfg.max_ctx_train);

        cfg.expert_count = gi("expert_count", 0);
        cfg.expert_used_count = gi("expert_used_count", 0);
        cfg.expert_ff_len = gi("expert_feed_forward_length", cfg.n_ff);
        if (cfg.expert_ff_len == 0) {
            if (auto it = meta_ia.find(p + "expert_feed_forward_length"); it != meta_ia.end() && !it->second.empty()) {
                cfg.expert_ff_len = static_cast<int>(it->second[0]);
            }
        }
        cfg.expert_shared_ff_len = gi("expert_shared_feed_forward_length", cfg.expert_ff_len);
        cfg.expert_weights_scale = gf("expert_weights_scale", 1.0f);

        cfg.rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        cfg.rope_neox = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "qwen3moe" ||
                         cfg.arch == "phi3" || cfg.arch == "gemma4" ||
                         cfg.arch == "qwen35" || cfg.arch == "qwen35moe" ||
                         cfg.arch == "qwen4exp");

        // Gemma 4 per-layer arrays & parameters
        cfg.swa_window = gi("attention.sliding_window", 0);
        cfg.head_dim_swa = gi("attention.key_length_swa", cfg.head_dim);
        cfg.rope_dim_swa = gi("rope.dimension_count_swa", cfg.head_dim_swa);
        cfg.rope_theta_swa = gf("rope.freq_base_swa", 10000.0f);
        cfg.final_logit_softcap = gf("final_logit_softcapping", 0.0f);
        cfg.shared_kv_layers = gi("attention.shared_kv_layers", 0);
        cfg.n_embd_per_layer = gi("embedding_length_per_layer_input", 0);

        cfg.layer_kv_heads.assign(cfg.n_layers, cfg.n_kv_heads);
        if (auto it = meta_ia.find(p + "attention.head_count_kv"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_kv_heads[l] = static_cast<int>(it->second[l]);
            if (!cfg.layer_kv_heads.empty()) cfg.n_kv_heads = cfg.layer_kv_heads[0];
        }
        cfg.layer_is_swa.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "attention.sliding_window_pattern"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_is_swa[l] = (it->second[l] != 0);
        }

        // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet parameters
        cfg.full_attn_interval = gi("full_attention_interval", 4);
        cfg.ssm_conv_kernel = gi("ssm.conv_kernel", 4);
        cfg.ssm_state_size = gi("ssm.state_size", 128);
        cfg.ssm_group_count = gi("ssm.group_count", 16);
        cfg.ssm_time_step_rank = gi("ssm.time_step_rank", 32);
        cfg.ssm_inner_size = gi("ssm.inner_size", 0);
        cfg.layer_is_recurrent.assign(cfg.n_layers, false);
        if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe" || cfg.arch == "qwen4exp") {
            const int n_trunk = cfg.n_trunk_layers();
            if (auto it = meta_ia.find(p + "attention.recurrent_layers"); it != meta_ia.end()) {
                for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                    cfg.layer_is_recurrent[l] = (it->second[l] != 0);
            } else {
                for (int l = 0; l < cfg.n_layers; ++l)
                    cfg.layer_is_recurrent[l] = (l < n_trunk) && ((l + 1) % cfg.full_attn_interval != 0);
            }
        }

        // Qwen 4 (qwen4exp) Hyper-Connections, QSA Indexer, & PLE n-gram hash parameters
        cfg.hc_mult = gi("hyper_connection.count", 0);
        cfg.hc_low_rank = gi("hyper_connection.low_rank", 0);
        cfg.indexer_n_head = gi("attention.indexer.head_count", 0);
        cfg.indexer_head_dim = gi("attention.indexer.key_length", 0);
        cfg.indexer_top_k = gi("attention.indexer.top_k", 0);

        cfg.compress_ratios.assign(cfg.n_layers, 0);
        if (auto it = meta_ia.find(p + "attention.compress_ratios"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l) {
                cfg.compress_ratios[l] = static_cast<int>(it->second[l]);
                if (cfg.compress_ratios[l] > 0 && cfg.indexer_kpool == 0)
                    cfg.indexer_kpool = cfg.compress_ratios[l];
            }
        } else if (int r_scalar = gi("attention.compress_ratios", 0); r_scalar > 0) {
            cfg.compress_ratios.assign(cfg.n_layers, r_scalar);
            cfg.indexer_kpool = r_scalar;
        }
        if (auto it = meta_ia.find(p + "rope.dimension_sections"); it != meta_ia.end()) {
            cfg.rope_sections.reserve(it->second.size());
            for (int64_t v : it->second) cfg.rope_sections.push_back(static_cast<int>(v));
        }

        cfg.layer_is_ple.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "ple.layers"); it != meta_ia.end() && !it->second.empty()) {
            for (int64_t il : it->second) {
                if (il >= 0 && il < cfg.n_layers) cfg.layer_is_ple[static_cast<size_t>(il)] = true;
            }
            cfg.ple_ngram_size = gi("ple.ngram_size", 0);
            cfg.ple_heads_per_ngram = gi("ple.heads_per_ngram", 0);
            cfg.ple_n_heads = (cfg.ple_ngram_size > 1) ? (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram : 0;
            cfg.ple_conv_kernel = gi("ple.conv_kernel", 0);
            cfg.ple_eos_token_id = gi("ple.eos_token_id", -1);
            cfg.ple_image_token_id = gi("ple.image_token_id", 0);

            if (auto mit = meta_ia.find(p + "ple.layer_multipliers"); mit != meta_ia.end()) {
                cfg.ple_layer_multipliers.reserve(mit->second.size());
                for (int64_t v : mit->second) cfg.ple_layer_multipliers.push_back(static_cast<uint64_t>(v));
            }
            if (auto oit = meta_ia.find(p + "ple.head_offsets"); oit != meta_ia.end()) {
                cfg.ple_head_offsets.reserve(oit->second.size());
                for (int64_t v : oit->second) {
                    if (v < 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_offsets value out of uint32 range");
                    }
                    cfg.ple_head_offsets.push_back(static_cast<uint32_t>(v));
                }
            }
            if (auto vit = meta_ia.find(p + "ple.head_vocab_sizes"); vit != meta_ia.end()) {
                cfg.ple_head_vocab_sizes.reserve(vit->second.size());
                for (int64_t v : vit->second) {
                    if (v <= 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_vocab_sizes value out of valid positive uint32 range");
                    }
                    cfg.ple_head_vocab_sizes.push_back(static_cast<uint32_t>(v));
                }
            }
        }

        if (const TensorInfo* emb = find("token_embd.weight")) {
            cfg.vocab_size = static_cast<int>(emb->ne[1]);
        }

        if (meta_i.count("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int>(meta_i["tokenizer.ggml.bos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int>(meta_i["tokenizer.ggml.eos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eot_token_id")) cfg.eot_id = static_cast<int>(meta_i["tokenizer.ggml.eot_token_id"]);
        cfg.control_token_ids = control_token_ids_;
        validate_split_moe_gate_up();
    }
};

// Lossless F32 -> BF16 certification: returns true iff every FP32 element has zero lower 16 bits
// ((u32 & 0xFFFF) == 0), guaranteeing 0-ULP bit-identical IEEE-754 round-trip via hi16 packing.
inline bool certify_f32_exact_bf16(const uint8_t* src, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        if ((bits & 0xFFFFu) != 0u) return false;
    }
    return true;
}

inline void pack_f32_to_bf16_exact(const uint8_t* src, uint16_t* dst, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

// Build strictly ascending deduplicated MTP draft shortlist of exact size min(target_size, vocab_size).
// Includes all valid special/control token IDs in [0, vocab_size) plus lowest-ID (highest-frequency BPE) tokens.
inline std::vector<int32_t> build_mtp_shortlist_ids(
    int vocab_size, int target_size, const std::vector<int32_t>& special_ids
) {
    if (vocab_size <= 0 || target_size <= 0) return {};
    const int S = std::min(target_size, vocab_size);
    std::vector<int32_t> specials;
    specials.reserve(special_ids.size());
    for (int32_t id : special_ids) {
        if (id >= 0 && id < vocab_size) specials.push_back(id);
    }
    std::sort(specials.begin(), specials.end());
    specials.erase(std::unique(specials.begin(), specials.end()), specials.end());
    if (static_cast<int>(specials.size()) > S) {
        specials.resize(static_cast<size_t>(S));
    }

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(S));
    const int need_low = S - static_cast<int>(specials.size());
    int low_added = 0;
    size_t sp_idx = 0;
    for (int32_t id = 0; id < vocab_size && low_added < need_low; ++id) {
        while (sp_idx < specials.size() && specials[sp_idx] < id) ++sp_idx;
        if (sp_idx < specials.size() && specials[sp_idx] == id) continue;
        out.push_back(id);
        ++low_added;
    }
    for (int32_t id : specials) out.push_back(id);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace b70
