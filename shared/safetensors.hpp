#pragma once
// shared/safetensors.hpp — Clean-Room Multi-Shard Safetensors Reader, Config/JSON Parser,
// FIPS 180-4 SHA-256 Verifier, XeBit4 HadAutoNoPerm Sign/FWHT/Dequant Math, and
// ngram_int8_row128.bin (XE4NGR1) PLE Table Header Parser.
//
// Host-only safe under -DB70_SHARED_HOST_ONLY (pure C++20 STL + shared/gguf.hpp).

#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace b70 {

// -----------------------------------------------------------------------------
// 1. Minimal Strict JSON Parser (RFC 8259, UTF-8 escapes & surrogate pairs)
// -----------------------------------------------------------------------------
struct JsonVal {
    enum Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_null()   const { return kind == Null; }
    bool is_bool()   const { return kind == Bool; }
    bool is_int()    const { return kind == Int; }
    bool is_num()    const { return kind == Int || kind == Double; }
    bool is_str()    const { return kind == String; }
    bool is_arr()    const { return kind == Array; }
    bool is_obj()    const { return kind == Object; }

    int64_t as_int(int64_t def = 0) const {
        if (kind == Int) return i;
        if (kind == Double) return static_cast<int64_t>(d);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (kind == Double) return d;
        if (kind == Int) return static_cast<double>(i);
        return def;
    }
    bool as_bool(bool def = false) const {
        return (kind == Bool) ? b : def;
    }
    const std::string& as_str() const {
        static const std::string kEmpty;
        return (kind == String) ? s : kEmpty;
    }
    const JsonVal* find(const std::string& k) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    const JsonVal& require(const std::string& k) const {
        const JsonVal* v = find(k);
        if (!v) throw std::runtime_error("JSON missing required key: " + k);
        return *v;
    }
};

namespace detail {

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static uint32_t parse_hex4(const char* q) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = q[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("JSON invalid \\uXXXX hex escape");
            v = (v << 4) | d;
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') throw std::runtime_error("JSON expected '\"'");
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= end) throw std::runtime_error("JSON truncated string escape");
            char e = *p++;
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end - p < 4) throw std::runtime_error("JSON truncated \\u escape");
                    uint32_t cp = parse_hex4(p);
                    p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo = parse_hex4(p + 2);
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            p += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    throw std::runtime_error("JSON unknown escape char");
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonVal parse_value() {
        skip_ws();
        if (p >= end) throw std::runtime_error("JSON unexpected EOF");
        char c = *p;
        if (c == '"') {
            JsonVal v;
            v.kind = JsonVal::String;
            v.s = parse_string();
            return v;
        }
        if (c == '{') {
            ++p;
            JsonVal v;
            v.kind = JsonVal::Object;
            skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            for (;;) {
                std::string k = parse_string();
                skip_ws();
                if (p >= end || *p != ':') throw std::runtime_error("JSON expected ':'");
                ++p;
                if (!v.obj.emplace(k, parse_value()).second) throw std::runtime_error("Duplicate JSON key: " + k);
                skip_ws();
                if (p >= end) throw std::runtime_error("JSON unterminated object");
                if (*p == '}') { ++p; return v; }
                if (*p != ',') throw std::runtime_error("JSON expected ',' or '}'");
                ++p;
            }
        }
        if (c == '[') {
            ++p;
            JsonVal v;
            v.kind = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (p >= end) throw std::runtime_error("JSON unterminated array");
                if (*p == ']') { ++p; return v; }
                if (*p != ',') throw std::runtime_error("JSON expected ',' or ']'");
                ++p;
            }
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            JsonVal v; v.kind = JsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            JsonVal v; v.kind = JsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return JsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            bool is_fp = false;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                is_fp = true;
                ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_fp = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num_s(start, static_cast<size_t>(p - start));
            JsonVal v;
            if (is_fp) {
                v.kind = JsonVal::Double;
                v.d = std::strtod(num_s.c_str(), nullptr);
            } else {
                v.kind = JsonVal::Int;
                const auto res = std::from_chars(start, p, v.i);
                if (res.ec != std::errc{} || res.ptr != p) throw std::runtime_error("Invalid JSON integer");
                v.d = static_cast<double>(v.i);
            }
            return v;
        }
        throw std::runtime_error(std::string("JSON unexpected token: ") + c);
    }
};

} // namespace detail

inline JsonVal parse_json(std::string_view text) {
    detail::JsonCursor cur{text.data(), text.data() + text.size()};
    JsonVal value = cur.parse_value();
    cur.skip_ws();
    if (cur.p != cur.end) throw std::runtime_error("Trailing data after JSON value");
    return value;
}

inline JsonVal parse_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open JSON file: " + path);
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_json(buf);
}

// -----------------------------------------------------------------------------
// 2. Pure C++20 SHA-256 (FIPS 180-4) for Fail-Closed Hadamard Sign Verification
// -----------------------------------------------------------------------------
inline std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24)
                 | (static_cast<uint32_t>(blk[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(blk[4 * i + 2]) << 8)
                 |  static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64u <= len) {
        compress(p + off);
        off += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    for (size_t b = 0; b < pad_blocks; ++b) compress(tail + b * 64u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3. XeBit4 HadAutoNoPerm Sign Vector Generator, CPU FWHT & Dequant Reference
// -----------------------------------------------------------------------------
inline std::vector<int8_t> xebit4_generate_signs(int K, int had_seed = 101) {
    if (K <= 0 || (K % 64) != 0) {
        throw std::runtime_error("xebit4_generate_signs: K must be positive multiple of 64, got " + std::to_string(K));
    }
    const uint32_t seed = static_cast<uint32_t>(static_cast<uint64_t>(had_seed) * 100003ull + static_cast<uint64_t>(K));
    std::mt19937 gen(seed);
    std::vector<int8_t> out(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        out[static_cast<size_t>(i)] = (gen() & 1u) ? int8_t(1) : int8_t(-1);
    }
    return out;
}

inline std::string xebit4_sign_sha256(int K, int had_seed = 101) {
    auto signs = xebit4_generate_signs(K, had_seed);
    return sha256_hex(signs.data(), signs.size());
}

inline void xebit4_fwht_cpu(const float* in, float* out, int K, const int8_t* signs, int block = 128) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    for (int base = 0; base < K; base += block) {
        for (int i = 0; i < block; ++i) {
            out[base + i] = signs ? (in[base + i] * static_cast<float>(signs[base + i])) : in[base + i];
        }
        for (int step = 1; step < block; step <<= 1) {
            for (int i = 0; i < block; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const float a = out[base + i + j];
                    const float b = out[base + i + j + step];
                    out[base + i + j]        = a + b;
                    out[base + i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) out[base + i] *= scale;
    }
}

// Reference CPU dequantization of column-major XeBit4 (q_pack[K/8, N], u_pack[K/64, N], d_row[N])
// into row-major rotated FP32 weights W_rot[N, K].
inline void xebit4_dequant_rot_cpu(
    const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
    float* out_w_rot, int N, int K
) {
    const int n_qrows = K / 8;
    const int n_urows = K / 64;
    for (int n = 0; n < N; ++n) {
        const float dr = d_row[n];
        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * N + n];
            for (int g = 0; g < 4; ++g) {
                const float ug = static_cast<float>(((uw >> (4 * g)) & 0xFu) + 1u);
                const float sc = dr * ug;
                for (int sub = 0; sub < 2; ++sub) {
                    const int r = ur * 8 + g * 2 + sub;
                    if (r >= n_qrows) break;
                    const uint32_t qw = q_pack[static_cast<size_t>(r) * N + n];
                    const int k0 = r * 8;
                    for (int b = 0; b < 4; ++b) {
                        const int q_lo = static_cast<int>((qw >> (8 * b))     & 0xFu) - 8;
                        const int q_hi = static_cast<int>((qw >> (8 * b + 4)) & 0xFu) - 8;
                        out_w_rot[static_cast<size_t>(n) * K + k0 + b]     = sc * static_cast<float>(q_lo);
                        out_w_rot[static_cast<size_t>(n) * K + k0 + 4 + b] = sc * static_cast<float>(q_hi);
                    }
                }
            }
        }
    }
}

// Reference CPU dequantization of column-major XeBit3 (xebit3_g16_v1: q_pack[3K/32, N], u_pack[K/64, N], d_row[N])
// into row-major rotated FP32 weights W_rot[N, K]. Layout (xe-serve pack_xebit3_batch / xebit3_kernels.cl):
//   32 values per block, 3 u32 rows per block: row 3j = 2 low bits of values 0..15, row 3j+1 = low bits of
//   values 16..31, row 3j+2 = bit 2 of all 32 values (bit t). value = (low | bit2 << 2) - 4 in [-4, 3].
// Scale is unchanged from XeBit4: d_row[n] * ((u_pack[K/64][n] nibble g) + 1) per group of 16.
inline void xebit3_dequant_rot_cpu(
    const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
    float* out_w_rot, int N, int K
) {
    if (K <= 0 || (K % 32) != 0) throw std::runtime_error("xebit3_dequant_rot_cpu: K must be a multiple of 32");
    const int nb = K / 32;
    for (int n = 0; n < N; ++n) {
        const float dr = d_row[n];
        for (int j = 0; j < nb; ++j) {
            const uint32_t w0 = q_pack[static_cast<size_t>(3 * j) * N + n];
            const uint32_t w1 = q_pack[static_cast<size_t>(3 * j + 1) * N + n];
            const uint32_t w2 = q_pack[static_cast<size_t>(3 * j + 2) * N + n];
            for (int t = 0; t < 32; ++t) {
                const uint32_t lo = (t < 16) ? ((w0 >> (2 * t)) & 0x3u)
                                             : ((w1 >> (2 * (t - 16))) & 0x3u);
                const int code = static_cast<int>(lo | (((w2 >> t) & 0x1u) << 2));
                const int v = 32 * j + t;
                const int gi = v / 16;               // group of 16 inside K
                const uint32_t u = (u_pack[static_cast<size_t>(gi / 4) * N + n] >> (4 * (gi % 4))) & 0xFu;
                out_w_rot[static_cast<size_t>(n) * K + v] = dr * static_cast<float>(u + 1u) * static_cast<float>(code - 4);
            }
        }
    }
}

// Expand one 4-bit XeBit4 output row (8 values = one u32, split-half nibbles) from a 3-bit XeBit3 block.
// Row r covers K values [8r, 8r+8); block j = r/4, sub = r%4 (xe-serve pack_xebit3_batch / xebit3_kernels.cl).
// `q_expert` points at one expert's q_pack (3K/32 rows x N u32). Values stay exact: nibble = code + 4, so the
// existing 4-bit kernels' (nibble - 8) yields the true 3-bit value (code - 4).
inline void xebit3_row_to_xebit4(
    const uint8_t* q_expert, int N_full, int j, int sub, int n0, int n_cnt, uint32_t* dst
) {
    const uint32_t* base = reinterpret_cast<const uint32_t*>(q_expert);
    const uint32_t* lo_row = base + static_cast<size_t>(3 * j + (sub < 2 ? 0 : 1)) * static_cast<size_t>(N_full);
    const uint32_t* hi_row = base + static_cast<size_t>(3 * j + 2) * static_cast<size_t>(N_full);
    const int lo_shift = (sub % 2) * 16;
    const int hi_shift = sub * 8; // w2 stores bit 2 of all 32 block values at bit t (t = 8*sub + [0..7])
    for (int n = 0; n < n_cnt; ++n) {
        const uint32_t lo = lo_row[static_cast<size_t>(n0 + n)];
        const uint32_t hi = hi_row[static_cast<size_t>(n0 + n)];
        uint32_t w = 0;
        for (int b = 0; b < 4; ++b) {
            const uint32_t c_lo = ((lo >> (lo_shift + 2 * b)) & 0x3u) |
                                  (((hi >> (hi_shift + b)) & 0x1u) << 2);
            const uint32_t c_hi = ((lo >> (lo_shift + 2 * (b + 4))) & 0x3u) |
                                  (((hi >> (hi_shift + b + 4)) & 0x1u) << 2);
            w |= (c_lo + 4u) << (8 * b);
            w |= (c_hi + 4u) << (8 * b + 4);
        }
        dst[n] = w;
    }
}

// Infers the XeBit tier of a packed 2D/3D weight from its q/u geometry (3 or 4 bits).
inline int xebit_tensor_bits(int64_t q_rows, int64_t u_rows) {
    if (q_rows <= 0 || u_rows <= 0) return 0;
    const int64_t K = u_rows * 64;
    if ((q_rows * 32) % K != 0) return 0;
    const int64_t bits = (q_rows * 32) / K;
    return (bits == 3 || bits == 4) ? static_cast<int>(bits) : 0;
}

// -----------------------------------------------------------------------------
// 3b. Host-only XeBit Qwen4 format inventory and fail-closed compatibility audit
//
// Contract reference (public xe-serve format): xebit_qwen4/1 checkpoints carry either
//   - legacy packed XeBit weights: <module>.q_pack I32 + .u_pack U16 + .d_row F32
//     (2D dense/shared or 3D routed experts), or
//   - W8A16 INT8 weights: <module>.i8_weight I8 + .i8_scale F32, tier declared in
//     quantization_config.int8 (default) or quantization_config.quantized_modules[module].
//     int8_had128: scale [N] (dense/shared), weights FWHT-128 rotated;
//     int8_g128:   scale [N, K/128] (dense/shared) or [E, N, K/128] (routed experts).
// This audit inspects metadata only (no host_ptr / GPU access). It returns blockers for
// valid formats the current engine cannot execute yet, and errors for malformed or
// contradictory metadata/config (fail-closed).
// -----------------------------------------------------------------------------
struct XebitTensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t nbytes = 0;
};

struct XebitFormatAudit {
    bool valid = true;
    bool compatible = false;
    bool requires_xebit3_flag = false;
    bool needs_dense_int8_had128 = false;
    bool needs_dense_int8_g128 = false;
    bool needs_moe_int8_g128 = false;
    bool needs_moe_mixed_tiers = false;
    std::map<std::string, int> qpack_bits; // module prefix -> packed 3/4 bit tier
    std::vector<std::string> blockers;
    std::vector<std::string> errors;

    std::string describe() const {
        std::string out;
        auto append = [&](const char* tag, const std::vector<std::string>& v) {
            if (v.empty()) return;
            if (!out.empty()) out += "; ";
            out += tag;
            out += ": ";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) out += "; ";
                out += v[i];
            }
        };
        append("errors", errors);
        append("unsupported", blockers);
        if (out.empty()) out = compatible ? "compatible" : "incompatible";
        return out;
    }
};

inline XebitFormatAudit audit_xebit_qwen4_format(const JsonVal& qc,
                                                 const std::vector<XebitTensorMeta>& tensors) {
    XebitFormatAudit audit;
    auto add_error = [&](const std::string& msg) {
        if (std::find(audit.errors.begin(), audit.errors.end(), msg) == audit.errors.end())
            audit.errors.push_back(msg);
    };
    auto add_blocker = [&](const std::string& msg) {
        if (std::find(audit.blockers.begin(), audit.blockers.end(), msg) == audit.blockers.end())
            audit.blockers.push_back(msg);
    };
    auto numel = [](const std::vector<int64_t>& shape) -> int64_t {
        int64_t n = 1;
        for (int64_t d : shape) {
            if (d < 0 || d > std::numeric_limits<int>::max()) return -1;
            if (d && n > std::numeric_limits<int64_t>::max() / d) return -1;
            n *= d;
        }
        return n;
    };
    auto bytes_ok = [&](const XebitTensorMeta& t, int64_t elem_bytes) -> bool {
        const int64_t n = numel(t.shape);
        if (n < 0) return false;
        if (n > std::numeric_limits<int64_t>::max() / elem_bytes) return false;
        return t.nbytes == 0 || t.nbytes == static_cast<size_t>(n * elem_bytes);
    };
    auto shape_eq = [](const std::vector<int64_t>& a, std::initializer_list<int64_t> b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    };

    if (!qc.is_obj()) {
        add_error("quantization_config is not an object");
        audit.valid = false;
        return audit;
    }
    const JsonVal* fmt = qc.find("format_version");
    if (!fmt || fmt->as_str() != "xebit_qwen4/1") {
        add_error("quantization_config.format_version must be xebit_qwen4/1 (got '" +
                  (fmt ? fmt->as_str() : std::string()) + "')");
    }
    const JsonVal* sha_map = qc.find("hadamard_sign_sha256");
    if (!sha_map || !sha_map->is_obj() || sha_map->obj.empty())
        add_error("quantization_config.hadamard_sign_sha256 is missing or empty");

    struct I8Decl { int group_size = -1; int had_block = -1; };
    I8Decl default_decl;
    bool has_default = false;
    std::map<std::string, I8Decl> module_decls;
    std::map<std::string, int64_t> other_bits;

    auto parse_i8_meta = [&](const JsonVal& o, const std::string& where, I8Decl& out) -> bool {
        if (!o.is_obj()) {
            add_error(where + " must be an object");
            return false;
        }
        const JsonVal* gs = o.find("group_size");
        const JsonVal* hb = o.find("had_block");
        if (!gs || !gs->is_int() || !hb || !hb->is_int()) {
            add_error(where + " needs integer group_size and had_block");
            return false;
        }
        const int64_t g = gs->as_int(), h = hb->as_int();
        if (g < 0 || g > 4096 || h < 0 || h > 4096) {
            add_error(where + " has out-of-range INT8 tier fields");
            return false;
        }
        if (!((g == 128 && h == 0) || (g == 0 && h == 128))) {
            add_error(where + " declares unsupported INT8 tier (group_size=" + std::to_string(g) +
                      ", had_block=" + std::to_string(h) +
                      "); expected int8_g128 (128/0) or int8_had128 (0/128)");
            return false;
        }
        out.group_size = static_cast<int>(g);
        out.had_block = static_cast<int>(h);
        return true;
    };

    if (const JsonVal* i8 = qc.find("int8")) {
        if (parse_i8_meta(*i8, "quantization_config.int8", default_decl)) has_default = true;
    }
    if (const JsonVal* qm = qc.find("quantized_modules")) {
        if (!qm->is_obj()) {
            add_error("quantization_config.quantized_modules must be an object");
        } else {
            for (const auto& [mod, val] : qm->obj) {
                const std::string where = "quantization_config.quantized_modules[\"" + mod + "\"]";
                if (!val.is_obj()) {
                    add_error(where + " must be an object");
                    continue;
                }
                const JsonVal* bits = val.find("bits");
                if (!bits) continue; // non-INT8 module entries are allowed
                if (!bits->is_int()) {
                    add_error(where + ".bits must be an integer");
                    continue;
                }
                if (bits->as_int() == 8) {
                    I8Decl d;
                    if (parse_i8_meta(val, where, d)) module_decls[mod] = d;
                } else {
                    other_bits[mod] = bits->as_int();
                }
            }
        }
    }

    auto resolve_i8 = [&](const std::string& mod, I8Decl& out) -> bool {
        auto it = module_decls.find(mod);
        if (it != module_decls.end()) { out = it->second; return true; }
        auto ob = other_bits.find(mod);
        if (ob != other_bits.end()) {
            add_error("Fail-closed: " + mod + " carries .i8_weight but quantization_config declares bits=" +
                      std::to_string(ob->second));
            return false;
        }
        if (has_default) { out = default_decl; return true; }
        add_error("Fail-closed: " + mod + " carries .i8_weight but quantization_config does not declare its "
                  "INT8 tier (set quantization_config.int8 or quantized_modules[\"" + mod + "\"])");
        return false;
    };

    // Group tensor metadata by module prefix.
    std::map<std::string, std::map<std::string, const XebitTensorMeta*>> mods;
    const std::array<const char*, 7> leaves = {
        ".i8_weight", ".i8_scale", ".q_pack", ".u_pack", ".d_row", ".bias_corr", ".weight"};
    for (const auto& t : tensors) {
        for (const char* leaf : leaves) {
            const std::string_view sv(leaf);
            if (t.name.size() > sv.size() &&
                std::string_view(t.name).substr(t.name.size() - sv.size()) == sv) {
                const std::string prefix = t.name.substr(0, t.name.size() - sv.size());
                mods[prefix][std::string(sv.substr(1))] = &t;
                break;
            }
        }
    }

    auto is_moe_experts = [](const std::string& p) { return p.find(".mlp.experts.") != std::string::npos; };

    struct LayerTier { int gate_up = -1; int down = -1; };
    std::map<std::string, LayerTier> layers;
    auto register_expert = [&](const std::string& prefix, int bits) {
        const std::string marker = ".mlp.experts.";
        const size_t pos = prefix.find(marker);
        if (pos == std::string::npos) return;
        const std::string layer = prefix.substr(0, pos);
        const std::string tail = prefix.substr(pos + marker.size());
        if (tail == "gate_up_proj") layers[layer].gate_up = bits;
        else if (tail == "down_proj") layers[layer].down = bits;
        else add_error("Unexpected routed-expert quantized module: " + prefix);
    };

    for (const auto& [prefix, fields] : mods) {
        auto has = [&](const char* leaf) { return fields.find(leaf) != fields.end(); };
        auto get = [&](const char* leaf) -> const XebitTensorMeta& { return *fields.at(leaf); };
        const bool has_q = has("q_pack");
        const bool has_u = has("u_pack");
        const bool has_d = has("d_row");
        const bool has_i8w = has("i8_weight");
        const bool has_i8s = has("i8_scale");

        if (has_i8w || has_i8s) {
            if (!has_i8w || !has_i8s) {
                add_error(prefix + " must ship both .i8_weight and .i8_scale");
                continue;
            }
            for (const char* side : {"weight", "q_pack", "u_pack", "d_row", "bias_corr"}) {
                if (has(side)) {
                    add_error(prefix + ".i8_weight conflicts with " + prefix + "." + side +
                              " (an INT8 module ships .i8_weight + .i8_scale only)");
                }
            }
            I8Decl decl;
            if (!resolve_i8(prefix, decl)) continue;
            const XebitTensorMeta& w = get("i8_weight");
            const XebitTensorMeta& s = get("i8_scale");
            if (w.dtype != "I8") add_error(prefix + ".i8_weight dtype must be I8 (got " + w.dtype + ")");
            if (s.dtype != "F32") add_error(prefix + ".i8_scale dtype must be F32 (got " + s.dtype + ")");
            const bool g128 = decl.group_size == 128 && decl.had_block == 0;
            const bool had128 = decl.group_size == 0 && decl.had_block == 128;
            const bool moe = is_moe_experts(prefix);
            bool ok = w.dtype == "I8" && s.dtype == "F32";
            if (moe) {
                if (!g128) {
                    add_error(prefix + ": routed experts support int8_g128 only (declared int8_had128)");
                    ok = false;
                }
                if (w.shape.size() != 3 || s.shape.size() != 3) {
                    add_error(prefix + ": routed-expert INT8 weight/scale must be 3D");
                    ok = false;
                } else {
                    const int64_t E = w.shape[0], N = w.shape[1], K = w.shape[2];
                    if (E <= 0 || N <= 0 || K <= 0 || K % 128 != 0 || N % 16 != 0) {
                        add_error(prefix + ": invalid INT8 routed-expert geometry [E,N,K]");
                        ok = false;
                    }
                    if (s.shape[0] != E || s.shape[1] != N || s.shape[2] != K / 128) {
                        add_error(prefix + ": int8_scale shape must be [E, N, K/128] for int8_g128");
                        ok = false;
                    }
                }
                if (ok) {
                    if (!bytes_ok(w, 1) || !bytes_ok(s, 4)) {
                        add_error(prefix + ": INT8 tensor byte count does not match shape");
                        ok = false;
                    }
                }
                if (ok) {
                    audit.needs_moe_int8_g128 = true;
                    add_blocker("int8_g128 routed-expert weights (load-time dequant or int8 DPAS MoE kernels not implemented)");
                    register_expert(prefix, 8);
                }
            } else {
                if (w.shape.size() != 2) {
                    add_error(prefix + ": dense INT8 weight must be 2D [N, K]");
                    ok = false;
                } else {
                    const int64_t N = w.shape[0], K = w.shape[1];
                    if (N <= 0 || K <= 0 || K % 128 != 0 || N % 16 != 0) {
                        add_error(prefix + ": invalid INT8 dense geometry [N,K]");
                        ok = false;
                    }
                    if (had128) {
                        if (!shape_eq(s.shape, {N})) {
                            add_error(prefix + ": int8_scale shape must be [N] for int8_had128");
                            ok = false;
                        }
                    } else if (g128) {
                        if (s.shape.size() != 2 || s.shape[0] != N || s.shape[1] != K / 128) {
                            add_error(prefix + ": int8_scale shape must be [N, K/128] for int8_g128");
                            ok = false;
                        }
                    }
                }
                if (ok && (!bytes_ok(w, 1) || !bytes_ok(s, 4))) {
                    add_error(prefix + ": INT8 tensor byte count does not match shape");
                    ok = false;
                }
                if (ok) {
                    if (had128) {
                        audit.needs_dense_int8_had128 = true;
                        add_blocker("int8_had128 dense/shared weights (W8A16/W8A8 loader and GEMM not implemented)");
                    } else {
                        audit.needs_dense_int8_g128 = true;
                        add_blocker("int8_g128 dense/shared weights (W8A16/W8A8 loader and GEMM not implemented)");
                    }
                }
            }
            continue;
        }

        if (has_q || has_u || has_d) {
            if (!has_q || !has_u || !has_d) {
                add_error(prefix + " must ship all of .q_pack, .u_pack and .d_row");
                continue;
            }
            const XebitTensorMeta& q = get("q_pack");
            const XebitTensorMeta& u = get("u_pack");
            const XebitTensorMeta& d = get("d_row");
            const size_t rank = q.shape.size();
            if ((rank != 2 && rank != 3) || q.dtype != "I32" || u.dtype != "U16" || d.dtype != "F32") {
                add_error(prefix + ": invalid XeBit component rank or dtype");
                continue;
            }
            if (u.shape.size() != rank || d.shape.size() + 1 != rank) {
                add_error(prefix + ": invalid XeBit component rank");
                continue;
            }
            const int64_t q_rows = q.shape[rank - 2];
            const int64_t u_rows = u.shape[rank - 2];
            if (q_rows <= 0 || u_rows <= 0 || u_rows > std::numeric_limits<int64_t>::max() / 64) {
                add_error(prefix + ": invalid XeBit dimensions");
                continue;
            }
            if (q.shape.back() <= 0 || (rank == 3 && q.shape.front() <= 0)) {
                add_error(prefix + ": invalid XeBit dimensions");
                continue;
            }
            const int64_t K = u_rows * 64;
            if (K > std::numeric_limits<int>::max()) {
                add_error(prefix + ": XeBit K out of range");
                continue;
            }
            if ((q_rows * 32) % K != 0) {
                add_error(prefix + ": XeBit q_pack rows are not a whole 3/4-bit packing");
                continue;
            }
            const int64_t bits64 = (q_rows * 32) / K;
            if (bits64 != 3 && bits64 != 4) {
                add_error(prefix + ": unsupported XeBit packing (" + std::to_string(bits64) + "-bit)");
                continue;
            }
            const int bits = static_cast<int>(bits64);
            if (bits == 3 && !is_moe_experts(prefix)) {
                add_error("XeBit3 packing is only supported for MoE expert weights: " + prefix);
                continue;
            }
            auto expected_u = q.shape;
            expected_u[rank - 2] = u_rows;
            auto expected_d = expected_u;
            expected_d.erase(expected_d.end() - 2);
            if (u.shape != expected_u) {
                add_error(prefix + ": XeBit U shape mismatch");
                continue;
            }
            if (d.shape != expected_d) {
                add_error(prefix + ": XeBit D shape mismatch");
                continue;
            }
            if (!bytes_ok(q, 4) || !bytes_ok(u, 2) || !bytes_ok(d, 4)) {
                add_error(prefix + ": XeBit tensor byte count does not match shape");
                continue;
            }
            if (!sha_map || !sha_map->is_obj() || !sha_map->find(std::to_string(K))) {
                add_error("Missing hadamard_sign_sha256 for K=" + std::to_string(K) + " on " + prefix);
            }
            audit.qpack_bits[prefix] = bits;
            if (bits == 3) audit.requires_xebit3_flag = true;
            if (is_moe_experts(prefix)) register_expert(prefix, bits);
        }
    }

    // Routed-expert tier checks: per-tensor dispatch supports legacy XeBit 3/4 pairs,
    // including mixed gate_up/down (3/4 or 4/3). MTP remains fail-closed because the
    // checkpoint format declares a single scalar mtp_moe_bits.
    std::map<std::string, std::string> mixed_seen;
    for (const auto& [layer, tier] : layers) {
        if (tier.gate_up < 0 || tier.down < 0) {
            add_error(layer + ": incomplete routed-expert tier (need both gate_up_proj and down_proj)");
            continue;
        }
        if (tier.gate_up != tier.down) {
            audit.needs_moe_mixed_tiers = true;
            if (layer.rfind("mtp.", 0) == 0) {
                add_error(layer + ": mixed MTP routed-expert tiers gate_up/down=" +
                          std::to_string(tier.gate_up) + "/" + std::to_string(tier.down) +
                          " are unsupported (mtp_moe_bits is a single tier)");
                continue;
            }
            const auto pol = xebit_moe_tier_policy(tier.gate_up, tier.down);
            if (!pol.supported) {
                const std::string pair = std::to_string(tier.gate_up) + "/" + std::to_string(tier.down);
                mixed_seen.emplace(pair, layer);
            }
        }
    }
    for (const auto& [pair, layer] : mixed_seen) {
        add_blocker("mixed routed-expert tiers gate_up/down=" + pair + " (e.g. " + layer +
                    "; only XeBit 3/4 pairs have per-tensor dispatch)");
    }

    auto parse_bit_decl = [&](const JsonVal& v, const std::string& where, int& out) -> bool {
        if (!v.is_int()) {
            add_error(where + " must be an integer");
            return false;
        }
        const int64_t b = v.as_int();
        if (b != 3 && b != 4 && b != 8) {
            add_error(where + " has unsupported bits=" + std::to_string(b));
            return false;
        }
        out = static_cast<int>(b);
        return true;
    };

    if (const JsonVal* mb = qc.find("moe_bits")) {
        if (!mb->is_obj()) {
            add_error("quantization_config.moe_bits must be an object {gate_up, down}");
        } else {
            int dg = -1, dd = -1;
            const bool ok_g = mb->find("gate_up") && parse_bit_decl(*mb->find("gate_up"), "moe_bits.gate_up", dg);
            const bool ok_d = mb->find("down") && parse_bit_decl(*mb->find("down"), "moe_bits.down", dd);
            if (!mb->find("gate_up")) add_error("moe_bits.gate_up is missing");
            if (!mb->find("down")) add_error("moe_bits.down is missing");
            if (ok_g && ok_d) {
                for (const auto& [layer, tier] : layers) {
                    if (layer.rfind("mtp.", 0) == 0) continue;
                    if (tier.gate_up != dg || tier.down != dd) {
                        add_error("moe_bits declares gate_up=" + std::to_string(dg) + ", down=" + std::to_string(dd) +
                                  " but " + layer + " stores " + std::to_string(tier.gate_up) + "/" +
                                  std::to_string(tier.down));
                        break;
                    }
                }
            }
        }
    }
    if (const JsonVal* mtp = qc.find("mtp_moe_bits")) {
        int b = -1;
        if (parse_bit_decl(*mtp, "mtp_moe_bits", b)) {
            for (const auto& [layer, tier] : layers) {
                if (layer.rfind("mtp.", 0) != 0) continue;
                if (tier.gate_up != b || tier.down != b) {
                    add_error("mtp_moe_bits declares " + std::to_string(b) + " but " + layer + " stores " +
                              std::to_string(tier.gate_up) + "/" + std::to_string(tier.down));
                    break;
                }
            }
        }
    }

    audit.valid = audit.errors.empty();
    audit.compatible = audit.valid && audit.blockers.empty();
    return audit;
}

// -----------------------------------------------------------------------------
// 4. PLE ngram_int8_row128.bin / ngram_lm4_row128.bin (XE4NGR1) Header Parser
// -----------------------------------------------------------------------------
struct PleNgramBinHeader {
    uint32_t version = 0;
    uint32_t format = 0;
    uint64_t num_rows = 0;
    uint32_t row_dim = 0;
    uint32_t row_stride = 0;
    uint64_t bos_token_id = 0;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> vocab_sizes;
    std::vector<uint32_t> head_offsets;
    std::vector<float> lm4_centroids; // format 3 (LM4_GLOBAL_ROW128) only: 16 FP32 codebook entries
    uint64_t data_offset = 4096;
};

inline PleNgramBinHeader parse_ple_ngram_bin_header(const uint8_t* data, size_t file_size) {
    if (file_size < 4096u) {
        throw std::runtime_error("PLE ngram bin file too small (<4096 B)");
    }
    if (std::memcmp(data, "XE4NGR1\0", 8) != 0) {
        throw std::runtime_error("PLE ngram bin bad magic (expected XE4NGR1\\0)");
    }
    auto rd_u32_le = [&](size_t off) -> uint32_t {
        uint32_t v = 0; std::memcpy(&v, data + off, 4); return v;
    };
    auto rd_u64_le = [&](size_t off) -> uint64_t {
        uint64_t v = 0; std::memcpy(&v, data + off, 8); return v;
    };
    PleNgramBinHeader h;
    h.version      = rd_u32_le(8);
    h.format       = rd_u32_le(12);
    h.num_rows     = rd_u64_le(16);
    h.row_dim      = rd_u32_le(24);
    h.row_stride   = rd_u32_le(28);
    h.bos_token_id = rd_u64_le(32);
    // Version 1 carries both formats: format 1 = INT8_ROW128 (row_dim int8 + 2B BF16 scale),
    // format 3 = LM4_GLOBAL_ROW128 (row_dim nibble codebook indices, 16 FP32 centroids in reserved[8] @ 320).
    const bool fmt1 = (h.format == 1u && h.row_dim == 128u && h.row_stride == 130u);
    const bool fmt3 = (h.format == 3u && h.row_dim == 128u && h.row_stride == 64u);
    if (h.version != 1u || (!fmt1 && !fmt3)) {
        throw std::runtime_error("Unsupported XE4NGR1 header: ver=" + std::to_string(h.version) +
                                 " fmt=" + std::to_string(h.format) +
                                 " dim=" + std::to_string(h.row_dim) +
                                 " stride=" + std::to_string(h.row_stride));
    }
    if (fmt3) {
        h.lm4_centroids.resize(16);
        for (int i = 0; i < 16; ++i) {
            float c = 0.0f;
            std::memcpy(&c, data + 320u + static_cast<size_t>(i) * 4u, 4);
            if (!std::isfinite(c)) throw std::runtime_error("XE4NGR1 LM4 codebook has a non-finite centroid");
            h.lm4_centroids[static_cast<size_t>(i)] = c;
        }
    }
    if (h.num_rows == 0 || h.num_rows > (file_size - 4096u) / h.row_stride ||
        h.bos_token_id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("XE4NGR1 invalid table extent or BOS token ID");
    }
    h.multipliers.resize(3);
    for (int i = 0; i < 3; ++i) h.multipliers[static_cast<size_t>(i)] = rd_u64_le(40u + static_cast<size_t>(i) * 8u);
    h.vocab_sizes.resize(16);
    h.head_offsets.resize(16);
    for (int i = 0; i < 16; ++i) {
        const uint64_t vocab = rd_u64_le(64u + static_cast<size_t>(i) * 8u);
        const uint64_t offset = rd_u64_le(192u + static_cast<size_t>(i) * 8u);
        if (vocab == 0 || offset >= h.num_rows || vocab > h.num_rows - offset ||
            offset + vocab - 1 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("XE4NGR1 invalid head extent");
        }
        h.vocab_sizes[static_cast<size_t>(i)] = static_cast<uint32_t>(vocab);
        h.head_offsets[static_cast<size_t>(i)] = static_cast<uint32_t>(offset);
    }
    h.data_offset = 4096u;
    return h;
}

// -----------------------------------------------------------------------------
// 5. Sharded BF16 PLE Table Descriptor & Multi-Shard Safetensors Directory Reader
// -----------------------------------------------------------------------------
inline bool is_safetensors_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path d(path);
    return fs::is_regular_file(d / "config.json", ec) &&
           (fs::is_regular_file(d / "model.safetensors.index.json", ec) ||
            fs::is_regular_file(d / "model.safetensors", ec));
}

struct PleShardSpan {
    int file_idx = 0;           // index into PleShardedTable::file_paths
    uint64_t file_offset = 0;   // absolute byte offset of shard[0][0] in file
    int64_t row_start = 0;      // global starting row ID
    int64_t n_rows = 0;         // number of rows in this shard
};

struct PleShardedTable {
    std::vector<std::string> file_paths;
    std::vector<PleShardSpan> shards;
    int64_t total_rows = 0;
    int64_t uniform_rows_per_shard = 0; // >0 if every shard has identical n_rows (O(1) lookup)
    int row_dim = 0;                    // e.g. 128
    size_t row_bytes = 0;               // e.g. 256 (128 x BF16)

    bool empty() const noexcept { return shards.empty() || total_rows <= 0; }

    // Maps global row_id in [0, total_rows) to (file_idx, absolute file byte offset).
    bool resolve_row(int64_t row_id, int& out_file_idx, uint64_t& out_file_off) const noexcept {
        if (row_id < 0 || row_id >= total_rows || shards.empty()) return false;
        size_t sid = 0;
        if (uniform_rows_per_shard > 0) {
            sid = static_cast<size_t>(row_id / uniform_rows_per_shard);
            if (sid >= shards.size()) return false;
        } else {
            // Binary search upper bound on row_start
            size_t lo = 0, hi = shards.size();
            while (lo + 1 < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (shards[mid].row_start <= row_id) lo = mid;
                else hi = mid;
            }
            sid = lo;
        }
        const PleShardSpan& sp = shards[sid];
        const int64_t local_row = row_id - sp.row_start;
        if (local_row < 0 || local_row >= sp.n_rows) return false;
        out_file_idx = sp.file_idx;
        out_file_off = sp.file_offset + static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_bytes);
        return true;
    }
};

struct SFTensorInfo {
    std::string name;
    std::string dtype; // "BF16", "F32", "F16", "I32", "U16", "I16", "I64", "U8"
    uint32_t ggml_type = GGML_BF16;
    int xebit_bits = 0; // 3 or 4 for XeBit q_pack tensors (0 = not an XeBit weight)
    std::vector<int64_t> shape;
    const uint8_t* host_ptr = nullptr;
    size_t nbytes = 0;
    uint64_t file_offset = 0; // absolute byte offset inside file_ptr->path
    const MappedFile* file_ptr = nullptr;

    void expect(const char* type, std::initializer_list<int64_t> dims) const {
        if (dtype != type || !std::equal(shape.begin(), shape.end(), dims.begin(), dims.end()))
            throw std::runtime_error("Unexpected tensor shape or dtype: " + name);
    }

    void check_span(size_t offset, size_t count) const {
        if (offset > nbytes || count > nbytes - offset)
            throw std::out_of_range("Invalid tensor byte range for " + name);
    }

    void release_pages(size_t offset, size_t count) const {
        check_span(offset, count);
        if (file_ptr) file_ptr->release_pages(file_ptr->data + file_offset + offset, count);
    }
};

// Tag for SafetensorsSet(dir, RawTensorsOnly{}): map shards + parse tensor headers only.
struct RawTensorsOnly {};

class SafetensorsSet {
public:
    std::string dir_path;
    // XeBit4 external INT8+BF16 PLE n-gram binary (ngram_int8_row128.bin)
    std::string ple_bin_path;
    PleNgramBinHeader ple_header;
    bool has_ple_bin = false;
    // BF16 direct 128-shard PLE table inside safetensors shards
    PleShardedTable ple_sharded;
    bool has_ple_sharded = false;

    ModelConfig cfg;
    std::vector<std::unique_ptr<MappedFile>> shards;
    std::unordered_map<std::string, SFTensorInfo> tensors;

    explicit SafetensorsSet(const std::string& model_dir, const std::string& ple_override = "")
        : dir_path(model_dir) {
        namespace fs = std::filesystem;
        const fs::path root(model_dir);
        if (!fs::is_directory(root)) {
            throw std::runtime_error("SafetensorsSet: not a directory: " + model_dir);
        }

        // 1. Parse config.json and detect XeBit4 vs unquantized BF16 checkpoint
        const JsonVal root_cfg = parse_json_file((root / "config.json").string());
        const JsonVal& tc = root_cfg.find("text_config") ? *root_cfg.find("text_config") : root_cfg;
        bool is_xebit4 = false;
        int had_blk = 128;
        int had_sd = 101;
        const JsonVal* qc_ptr = nullptr;
        if (const JsonVal* qc = root_cfg.find("quantization_config"); qc && qc->is_obj()) {
            const std::string fmt_ver = qc->find("format_version") ? qc->find("format_version")->as_str() : "";
            if (fmt_ver != "xebit_qwen4/1") {
                throw std::runtime_error("SafetensorsSet: unsupported format_version '" + fmt_ver +
                                         "' (expected 'xebit_qwen4/1' or unquantized BF16)");
            }
            const int gsize = static_cast<int>(qc->find("group_size") ? qc->find("group_size")->as_int(0) : 0);
            if (gsize != 16) {
                throw std::runtime_error("SafetensorsSet: unsupported group_size=" + std::to_string(gsize) + " (expected 16)");
            }
            had_blk = static_cast<int>(qc->find("had_block") ? qc->find("had_block")->as_int(128) : 128);
            had_sd  = static_cast<int>(qc->find("had_seed")  ? qc->find("had_seed")->as_int(101)  : 101);
            if (had_blk != 128 && had_blk != 64) {
                throw std::runtime_error("SafetensorsSet: unsupported had_block=" + std::to_string(had_blk));
            }
            // Fail-closed verify EVERY hadamard_sign_sha256 entry!
            const JsonVal* sha_map = qc->find("hadamard_sign_sha256");
            if (!sha_map || !sha_map->is_obj() || sha_map->obj.empty()) {
                throw std::runtime_error("SafetensorsSet: missing hadamard_sign_sha256 in quantization_config");
            }
            for (const auto& [k_str, exp_v] : sha_map->obj) {
                int k_dim = 0;
                const auto res = std::from_chars(k_str.data(), k_str.data() + k_str.size(), k_dim);
                if (res.ec != std::errc{} || res.ptr != k_str.data() + k_str.size())
                    throw std::runtime_error("Invalid hadamard_sign_sha256 dimension: " + k_str);
                const std::string got = xebit4_sign_sha256(k_dim, had_sd);
                if (got != exp_v.as_str()) {
                    throw std::runtime_error("SafetensorsSet: hadamard_sign_sha256 MISMATCH for K=" + k_str +
                                             " (expected " + exp_v.as_str() + ", got " + got + ")");
                }
            }
            qc_ptr = qc;
            is_xebit4 = true;
        }

        // 2. Discover and mmap safetensors shards (mark PLE-containing shards MADV_RANDOM to avoid 41GB page-cache thrash)
        map_shards(root);
        if (is_xebit4) {
            // Inventory + fail-closed compatibility audit before any weight upload. Also derives the packed
            // XeBit bit-width from q/u geometry (never from config) and rejects formats that need the new
            // int8_had128/int8_g128/mixed-tier loaders and kernels instead of failing later with a missing tensor.
            std::vector<XebitTensorMeta> metas;
            metas.reserve(tensors.size());
            for (const auto& [name, ti] : tensors)
                metas.push_back(XebitTensorMeta{name, ti.dtype, ti.shape, ti.nbytes});
            const XebitFormatAudit audit = audit_xebit_qwen4_format(*qc_ptr, metas);
            if (!audit.errors.empty())
                throw std::runtime_error("SafetensorsSet: invalid xebit_qwen4/1 format: " + audit.describe());
            if (!audit.compatible)
                throw std::runtime_error("SafetensorsSet: unsupported xebit_qwen4/1 format: " + audit.describe());
            for (auto& [name, q] : tensors) {
                if (!name.ends_with(".q_pack")) continue;
                const std::string prefix = name.substr(0, name.size() - 7);
                auto it = audit.qpack_bits.find(prefix);
                if (it == audit.qpack_bits.end())
                    throw std::runtime_error("SafetensorsSet: missing audited XeBit tier for " + prefix);
                q.xebit_bits = it->second;
            }
        }

        // 3. Populate ModelConfig
        cfg.arch = "qwen4exp";
        cfg.name = fs::path(model_dir).filename().string();
        if (cfg.name.empty()) cfg.name = is_xebit4 ? "Qwen4-XeBit4" : "Qwen4-BF16";
        cfg.is_xebit4_hf = is_xebit4;
        cfg.is_bf16_hf   = !is_xebit4;
        cfg.hf_gdn_grouped = true;
        cfg.had_seed = had_sd;
        cfg.had_block = had_blk;

        const int n_trunk = static_cast<int>(tc.require("num_hidden_layers").as_int());
        const int cfg_mtp = static_cast<int>(tc.find("mtp_num_hidden_layers") ? tc.find("mtp_num_hidden_layers")->as_int(0) : 0);
        const bool has_mtp_weights =
            (find("mtp.fc_embedding.weight") != nullptr || has_xebit4("mtp.fc_embedding")) &&
            (find("mtp.fc_hidden.weight") != nullptr || has_xebit4("mtp.fc_hidden")) &&
            (find("mtp.layers.0.self_attn.q_proj.weight") != nullptr || has_xebit4("mtp.layers.0.self_attn.q_proj"));
        const int n_mtp = (cfg_mtp > 0 && has_mtp_weights) ? 1 : 0;
        cfg.nextn_predict_layers = n_mtp;
        cfg.n_layers = n_trunk + n_mtp;
        cfg.n_embd   = static_cast<int>(tc.require("hidden_size").as_int());
        cfg.n_heads  = static_cast<int>(tc.require("num_attention_heads").as_int());
        cfg.n_kv_heads = static_cast<int>(tc.require("num_key_value_heads").as_int());
        cfg.head_dim = static_cast<int>(tc.require("head_dim").as_int());
        cfg.vocab_size = static_cast<int>(tc.require("vocab_size").as_int());
        cfg.max_ctx_train = static_cast<int>(tc.find("max_position_embeddings") ? tc.find("max_position_embeddings")->as_int(1048576) : 1048576);
        cfg.rms_eps = static_cast<float>(tc.find("rms_norm_eps") ? tc.find("rms_norm_eps")->as_double(1e-6) : 1e-6);

        double prf = tc.find("partial_rotary_factor") ? tc.find("partial_rotary_factor")->as_double(0.25) : 0.25;
        double rtheta = 10000000.0;
        if (const JsonVal* rp = tc.find("rope_parameters")) {
            if (const JsonVal* v = rp->find("rope_theta")) rtheta = v->as_double(rtheta);
            if (const JsonVal* v = rp->find("partial_rotary_factor")) prf = v->as_double(prf);
        }
        cfg.rope_theta = static_cast<float>(rtheta);
        cfg.rope_dim = static_cast<int>(std::lround(static_cast<double>(cfg.head_dim) * prf));
        cfg.rope_neox = true;

        cfg.expert_count = static_cast<int>(tc.find("num_experts") ? tc.find("num_experts")->as_int(0) : 0);
        cfg.expert_used_count = static_cast<int>(tc.find("num_experts_per_tok") ? tc.find("num_experts_per_tok")->as_int(0) : 0);
        cfg.expert_ff_len = static_cast<int>(tc.find("moe_intermediate_size") ? tc.find("moe_intermediate_size")->as_int(0) : 0);
        cfg.expert_shared_ff_len = static_cast<int>(tc.find("shared_expert_intermediate_size") ? tc.find("shared_expert_intermediate_size")->as_int(0) : 0);
        cfg.n_ff = cfg.expert_ff_len;
        cfg.expert_weights_scale = 1.0f;

        cfg.hc_mult = static_cast<int>(tc.find("hc_count") ? tc.find("hc_count")->as_int(4) : 4);
        cfg.hc_low_rank = static_cast<int>(tc.find("hc_lowrank") ? tc.find("hc_lowrank")->as_int(256) : 256);

        cfg.full_attn_interval = static_cast<int>(tc.find("full_attention_interval") ? tc.find("full_attention_interval")->as_int(4) : 4);
        cfg.ssm_conv_kernel = static_cast<int>(tc.find("linear_conv_kernel_dim") ? tc.find("linear_conv_kernel_dim")->as_int(4) : 4);
        cfg.ssm_state_size = static_cast<int>(tc.find("linear_key_head_dim") ? tc.find("linear_key_head_dim")->as_int(128) : 128);
        cfg.ssm_group_count = static_cast<int>(tc.find("linear_num_key_heads") ? tc.find("linear_num_key_heads")->as_int(16) : 16);
        cfg.ssm_time_step_rank = static_cast<int>(tc.find("linear_num_value_heads") ? tc.find("linear_num_value_heads")->as_int(32) : 32);
        cfg.ssm_inner_size = cfg.ssm_time_step_rank * static_cast<int>(tc.find("linear_value_head_dim") ? tc.find("linear_value_head_dim")->as_int(128) : 128);

        cfg.indexer_n_head = static_cast<int>(tc.find("indexer_n_heads") ? tc.find("indexer_n_heads")->as_int(4) : 4);
        cfg.indexer_head_dim = static_cast<int>(tc.find("indexer_head_dim") ? tc.find("indexer_head_dim")->as_int(128) : 128);
        cfg.indexer_kpool = static_cast<int>(tc.find("indexer_compress_ratio") ? tc.find("indexer_compress_ratio")->as_int(4) : 4);
        cfg.indexer_top_k = static_cast<int>(tc.find("indexer_budget") ? tc.find("indexer_budget")->as_int(2048) : 2048);

        // Layer types & PLE detection (authoritative from safetensors tensor presence!)
        cfg.layer_is_recurrent.assign(static_cast<size_t>(cfg.n_layers), false);
        cfg.layer_is_ple.assign(static_cast<size_t>(cfg.n_layers), false);
        cfg.compress_ratios.assign(static_cast<size_t>(cfg.n_layers), 0);
        int ple_layer_idx = -1;
        const JsonVal* lt = tc.find("layer_types");
        for (int l = 0; l < n_trunk; ++l) {
            bool is_rec = ((l + 1) % cfg.full_attn_interval != 0);
            if (lt && lt->is_arr() && l < static_cast<int>(lt->arr.size())) {
                is_rec = (lt->arr[static_cast<size_t>(l)].as_str() == "linear_attention");
            }
            cfg.layer_is_recurrent[static_cast<size_t>(l)] = is_rec;
            if (!is_rec) cfg.compress_ratios[static_cast<size_t>(l)] = cfg.indexer_kpool;
            const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            if (find(pfx + "ple.key_proj.weight") != nullptr) {
                cfg.layer_is_ple[static_cast<size_t>(l)] = true;
                ple_layer_idx = l;
            }
        }
        for (int l = n_trunk; l < cfg.n_layers; ++l) {
            cfg.layer_is_recurrent[static_cast<size_t>(l)] = false;
            cfg.compress_ratios[static_cast<size_t>(l)] = cfg.indexer_kpool;
        }

        // Token IDs (BOS / EOS / EOT / image)
        cfg.bos_id = static_cast<int32_t>(tc.find("bos_token_id") ? tc.find("bos_token_id")->as_int(248044) : 248044);
        cfg.eos_id = static_cast<int32_t>(tc.find("eos_token_id") ? tc.find("eos_token_id")->as_int(248044) : 248044);
        cfg.eot_id = cfg.eos_id;
        cfg.ple_eos_token_id = cfg.bos_id;
        cfg.ple_image_token_id = static_cast<int>(root_cfg.find("image_token_id") ? root_cfg.find("image_token_id")->as_int(248056) : 248056);

        const fs::path gen_cfg_p = root / "generation_config.json";
        if (fs::is_regular_file(gen_cfg_p)) {
            const JsonVal gc = parse_json_file(gen_cfg_p.string());
            if (const JsonVal* ev = gc.find("eos_token_id")) {
                if (ev->is_arr() && !ev->arr.empty()) {
                    cfg.eos_id = static_cast<int32_t>(ev->arr[0].as_int(cfg.eos_id));
                    if (ev->arr.size() >= 2) cfg.eot_id = static_cast<int32_t>(ev->arr[1].as_int(cfg.eot_id));
                } else if (ev->is_int()) {
                    cfg.eos_id = static_cast<int32_t>(ev->as_int(cfg.eos_id));
                }
            }
        }
        const fs::path tok_cfg_p = root / "tokenizer_config.json";
        if (fs::is_regular_file(tok_cfg_p)) {
            const JsonVal tcj = parse_json_file(tok_cfg_p.string());
            if (const JsonVal* atd = tcj.find("added_tokens_decoder"); atd && atd->is_obj()) {
                for (const auto& [id_str, info] : atd->obj) {
                    const int32_t tid = static_cast<int32_t>(std::stoi(id_str));
                    if (tid >= 0 && tid < cfg.vocab_size) {
                        cfg.control_token_ids.push_back(tid);
                    }
                    if (info.is_obj()) {
                        const JsonVal* c = info.find("content");
                        if (c && c->as_str() == "<|im_end|>") cfg.eos_id = tid;
                        if (c && c->as_str() == "<|endoftext|>") cfg.eot_id = tid;
                    }
                }
            }
        }

        // 4. PLE Table Discovery: external INT8+BF16 binary (XeBit4 / --ple) OR direct 128-shard BF16 PLE
        if (ple_layer_idx >= 0) {
            cfg.ple_ngram_size = static_cast<int>(tc.find("ngram_size") ? tc.find("ngram_size")->as_int(3) : 3);
            cfg.ple_heads_per_ngram = static_cast<int>(tc.find("heads_per_ngram") ? tc.find("heads_per_ngram")->as_int(8) : 8);
            cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram; // 16
            cfg.ple_conv_kernel = static_cast<int>(tc.find("ple_conv_kernel_size") ? tc.find("ple_conv_kernel_size")->as_int(4) : 4);
            const int split_parts = static_cast<int>(tc.find("split_ngram_parts") ? tc.find("split_ngram_parts")->as_int(128) : 128);

            std::string ng_path = ple_override;
            if (ng_path.empty()) {
                for (const char* cand_name : {"ngram_int8_row128.bin", "ngram_lm4_row128.bin"}) {
                    fs::path cand = root / cand_name;
                    if (fs::is_regular_file(cand)) { ng_path = cand.string(); break; }
                }
            }

            if (!ng_path.empty() || is_xebit4) {
                if (ng_path.empty()) {
                    throw std::runtime_error("SafetensorsSet: missing ngram_{int8,lm4}_row128.bin (place in model dir or pass --ple <path>)");
                }
                cfg.n_embd_per_layer = split_parts;
                ple_bin_path = ng_path;
                MappedFile ng_hdr_mf(ple_bin_path, /*random_access=*/true);
                ple_header = parse_ple_ngram_bin_header(ng_hdr_mf.data, ng_hdr_mf.size);
                has_ple_bin = true;
                cfg.ple_bin_format = static_cast<int>(ple_header.format);
                cfg.ple_lm4_centroids = ple_header.lm4_centroids;
                cfg.ple_eos_token_id = static_cast<int>(ple_header.bos_token_id);
                cfg.ple_layer_multipliers = ple_header.multipliers;
                cfg.ple_head_offsets = ple_header.head_offsets;
                cfg.ple_head_vocab_sizes = ple_header.vocab_sizes;
            } else {
                const std::string ple_pfx = "model.language_model.layers." + std::to_string(ple_layer_idx) + ".ple.ple_embedding.";
                auto read_i64_vec = [&](const std::string& tname) -> std::vector<int64_t> {
                    const SFTensorInfo& ti = require(tname);
                    if (ti.ggml_type != GGML_I64 || (ti.nbytes % 8u) != 0u) {
                        throw std::runtime_error("SafetensorsSet: expected I64 tensor for " + tname);
                    }
                    const size_t cnt = ti.nbytes / 8u;
                    std::vector<int64_t> out(cnt);
                    std::memcpy(out.data(), ti.host_ptr, ti.nbytes);
                    return out;
                };
                const auto mults = read_i64_vec(ple_pfx + "layer_multipliers");
                const auto offs  = read_i64_vec(ple_pfx + "ngram_heads_offsets");
                const auto vszs  = read_i64_vec(ple_pfx + "ngram_heads_vocab_sizes");
                cfg.ple_layer_multipliers.assign(mults.begin(), mults.end());
                cfg.ple_head_offsets.resize(offs.size());
                cfg.ple_head_vocab_sizes.resize(vszs.size());
                auto ple_u32 = [](int64_t v) {
                    if (v < 0 || v > std::numeric_limits<uint32_t>::max())
                        throw std::runtime_error("Invalid sharded PLE head metadata");
                    return static_cast<uint32_t>(v);
                };
                std::transform(offs.begin(), offs.end(), cfg.ple_head_offsets.begin(), ple_u32);
                std::transform(vszs.begin(), vszs.end(), cfg.ple_head_vocab_sizes.begin(), ple_u32);

                std::unordered_map<std::string, int> path_to_idx;
                ple_sharded.shards.reserve(static_cast<size_t>(split_parts));
                int64_t running_row = 0;
                bool all_uniform = true;
                int64_t first_n_rows = -1;
                for (int s = 0; s < split_parts; ++s) {
                    const std::string sname = ple_pfx + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    const SFTensorInfo& st = require(sname);
                    if (st.ggml_type != GGML_BF16 || st.shape.size() != 2) {
                        throw std::runtime_error("SafetensorsSet: expected 2D BF16 PLE shard for " + sname);
                    }
                    const int64_t nr = st.shape[0];
                    if (nr <= 0 || st.shape[1] <= 0 || nr > std::numeric_limits<int64_t>::max() - running_row)
                        throw std::runtime_error("Invalid PLE shard extent: " + sname);
                    const int dim = static_cast<int>(st.shape[1]);
                    if (s == 0) {
                        ple_sharded.row_dim = dim;
                        ple_sharded.row_bytes = static_cast<size_t>(dim) * 2u;
                        first_n_rows = nr;
                    } else {
                        if (dim != ple_sharded.row_dim) {
                            throw std::runtime_error("SafetensorsSet: PLE shard dim mismatch in " + sname);
                        }
                        if (nr != first_n_rows) all_uniform = false;
                    }
                    const std::string& fpath = st.file_ptr->path;
                    auto it = path_to_idx.find(fpath);
                    int fidx = 0;
                    if (it == path_to_idx.end()) {
                        fidx = static_cast<int>(ple_sharded.file_paths.size());
                        ple_sharded.file_paths.push_back(fpath);
                        path_to_idx.emplace(fpath, fidx);
                    } else {
                        fidx = it->second;
                    }
                    ple_sharded.shards.push_back(PleShardSpan{fidx, st.file_offset, running_row, nr});
                    running_row += nr;
                }
                ple_sharded.total_rows = running_row;
                ple_sharded.uniform_rows_per_shard = all_uniform ? first_n_rows : 0;
                cfg.n_embd_per_layer = ple_sharded.row_dim;
                has_ple_sharded = !ple_sharded.empty();
            }
        }
    }

    // Raw tensor table only (Wave-8B): mmap the shards and parse every tensor header, but do not interpret
    // config.json as a Qwen4 target (no ModelConfig, no XeBit4/PLE discovery). Used for side models such as
    // the DFlash-2 drafter; the caller validates the config and tensor set itself (validate_dflash2_set).
    SafetensorsSet(const std::string& model_dir, RawTensorsOnly)
        : dir_path(model_dir) {
        namespace fs = std::filesystem;
        const fs::path root(model_dir);
        if (!fs::is_directory(root)) {
            throw std::runtime_error("SafetensorsSet: not a directory: " + model_dir);
        }
        map_shards(root);
        cfg.name = root.filename().string();
    }

    const SFTensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    const SFTensorInfo& require(const std::string& name) const {
        const SFTensorInfo* t = find(name);
        if (!t) throw std::runtime_error("Missing required safetensors tensor: " + name);
        return *t;
    }

    bool has_xebit4(const std::string& prefix) const {
        return find(prefix + ".q_pack") != nullptr &&
               find(prefix + ".u_pack") != nullptr &&
               find(prefix + ".d_row")  != nullptr;
    }

private:
    void map_shards(const std::filesystem::path& root) {
        namespace fs = std::filesystem;
        std::vector<std::string> shard_names;
        std::unordered_map<std::string, std::string> weight_map;
        const fs::path idx_path = root / "model.safetensors.index.json";
        if (fs::is_regular_file(idx_path)) {
            const JsonVal idx = parse_json_file(idx_path.string());
            const JsonVal& wm = idx.require("weight_map");
            if (!wm.is_obj() || wm.obj.empty()) throw std::runtime_error("Safetensors invalid weight_map");
            std::map<std::string, bool> seen;
            for (const auto& [tname, sfv] : wm.obj) {
                const std::string& sfn = sfv.as_str();
                if (sfn.empty())
                    throw std::runtime_error("Safetensors invalid shard path for " + tname);
                seen[sfn] = true;
                weight_map.emplace(tname, sfn);
            }
            for (const auto& [sfn, _] : seen) shard_names.push_back(sfn);
        } else {
            shard_names.push_back("model.safetensors");
        }

        shards.reserve(shard_names.size());
        for (const auto& sfn : shard_names) {
            // Keep sequential read-ahead during weight load; runtime PLE reader opens its own MADV_RANDOM mmap!
            auto mf = std::make_unique<MappedFile>((root / sfn).string(), /*random_access=*/false);
            parse_safetensors_shard(*mf, sfn, weight_map);
            shards.push_back(std::move(mf));
        }

        if (!weight_map.empty() && tensors.size() != weight_map.size())
            throw std::runtime_error("Safetensors index references missing tensors");
    }

    static uint32_t sf_dtype_to_ggml(const std::string& dt) {
        if (dt == "BF16") return GGML_BF16;
        if (dt == "F32")  return GGML_F32;
        if (dt == "F16")  return GGML_F16;
        if (dt == "I32")  return GGML_I32;
        if (dt == "I64")  return GGML_I64;
        if (dt == "U16" || dt == "I16") return GGML_I16;
        if (dt == "I8" || dt == "U8") return GGML_I8;
        throw std::runtime_error("Unsupported safetensors dtype: " + dt);
    }

    void parse_safetensors_shard(const MappedFile& mf, const std::string& shard,
                                const std::unordered_map<std::string, std::string>& weight_map) {
        if (mf.size < 8u) throw std::runtime_error("Safetensors file too small: " + mf.path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, mf.data, 8);
        if (hlen > mf.size - 8u || hlen > (256ull << 20)) {
            throw std::runtime_error("Safetensors invalid header length in: " + mf.path);
        }
        const size_t data_base = 8u + static_cast<size_t>(hlen);
        const JsonVal hdr = parse_json(std::string_view(reinterpret_cast<const char*>(mf.data + 8u), static_cast<size_t>(hlen)));
        if (!hdr.is_obj()) throw std::runtime_error("Safetensors header is not a JSON object");
        for (const auto& [name, val] : hdr.obj) {
            if (name == "__metadata__") continue;
            if (!weight_map.empty()) {
                auto it = weight_map.find(name);
                if (it == weight_map.end() || it->second != shard)
                    throw std::runtime_error("Safetensors incorrect index assignment: " + name + " in " + shard);
            }
            SFTensorInfo ti;
            ti.name = name;
            ti.dtype = val.require("dtype").as_str();
            ti.ggml_type = sf_dtype_to_ggml(ti.dtype);
            const JsonVal& sh = val.require("shape");
            if (!sh.is_arr()) throw std::runtime_error("Invalid safetensors shape: " + name);
            size_t bytes = (ti.ggml_type == GGML_I64) ? 8u : (ti.ggml_type == GGML_I8) ? 1u :
                           (ti.ggml_type == GGML_I16) ? 2u : ggml_block_bytes(ti.ggml_type);
            for (const auto& d : sh.arr) {
                if (!d.is_int() || d.i < 0 || d.i > std::numeric_limits<int>::max())
                    throw std::runtime_error("Unsupported safetensors dimension: " + name);
                const size_t dim = static_cast<size_t>(d.i);
                if (dim && bytes > std::numeric_limits<size_t>::max() / dim)
                    throw std::runtime_error("Safetensors byte count overflow: " + name);
                bytes *= dim;
                ti.shape.push_back(d.i);
            }
            const JsonVal& offs = val.require("data_offsets");
            if (!offs.is_arr() || offs.arr.size() != 2 || !offs.arr[0].is_int() || offs.arr[0].i < 0 ||
                !offs.arr[1].is_int() || offs.arr[1].i < 0) {
                throw std::runtime_error("Safetensors invalid data_offsets for: " + name);
            }
            const uint64_t s0 = static_cast<uint64_t>(offs.arr[0].as_int());
            const uint64_t s1 = static_cast<uint64_t>(offs.arr[1].as_int());
            if (s1 < s0 || s1 > mf.size - data_base || bytes != s1 - s0) {
                throw std::runtime_error("Safetensors data_offsets out of bounds for: " + name);
            }
            ti.file_offset = static_cast<uint64_t>(data_base) + s0;
            ti.host_ptr = mf.data + data_base + static_cast<size_t>(s0);
            ti.nbytes   = static_cast<size_t>(s1 - s0);
            ti.file_ptr = &mf;
            if (!tensors.emplace(name, std::move(ti)).second) throw std::runtime_error("Duplicate tensor: " + name);
        }
    }
};

// -----------------------------------------------------------------------------
// 6. Wave-8B: Qwen4 DFlash-2 drafter detection + fail-closed config/tensor validation
//    (Qwen4-35B-A3B-Dflash2: 81 BF16 tensors, 395,158,784 parameters, architectures[0] = DFlash2DraftModel).
//    Every field the native drafter hard-codes is checked; anything unexpected throws.
// -----------------------------------------------------------------------------
inline bool is_dflash2_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path cfg_p = fs::path(path) / "config.json";
    if (!fs::is_regular_file(cfg_p, ec)) return false;
    try {
        const JsonVal c = parse_json_file(cfg_p.string());
        const JsonVal* a = c.find("architectures");
        if (!a || !a->is_arr() || a->arr.empty()) return false;
        return a->arr[0].as_str() == "DFlash2DraftModel";
    } catch (const std::exception&) {
        return false;
    }
}

struct DFlash2Config {
    int hidden = 0;
    int intermediate = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab = 0;
    int block_size = 0;
    int mask_token_id = -1;
    int sliding_window = 0;
    int conv_k = 0;
    int conv_g = 0;
    int sel_rank = 0;
    int sel_topk = 0;
    float rms_eps = 0.0f;
    double rope_theta = 0.0;
    std::vector<int> target_layer_ids;
    size_t n_tensors = 0;
    uint64_t n_params = 0;
};

// Expected values for the Qwen4 native drafter (b70::qdf2). Kept here so the CPU test and the runtime
// share one definition.
struct DFlash2Expect {
    int hidden = 2048;
    int intermediate = 6144;
    int n_layers = 5;
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 128;
    int vocab = 248320;
    int block_size = 8;
    int mask_token_id = 248077;
    int sliding_window = 2048;
    int conv_k = 2;
    int conv_g = 16;
    int sel_rank = 256;
    int sel_topk = 16;
    double rms_eps = 1e-6;
    double rope_theta = 1e7;
    size_t n_tensors = 81;
    uint64_t n_params = 395158784ull;
};

inline DFlash2Config validate_dflash2_set(const SafetensorsSet& st, const DFlash2Expect& want = DFlash2Expect{}) {
    namespace fs = std::filesystem;
    auto fail = [](const std::string& why) -> std::runtime_error {
        return std::runtime_error("DFlash-2 drafter validation failed: " + why);
    };
    const JsonVal c = parse_json_file((fs::path(st.dir_path) / "config.json").string());
    if (!c.is_obj()) throw fail("config.json is not an object");

    auto req = [&](const JsonVal& o, const char* key) -> const JsonVal& {
        const JsonVal* v = o.find(key);
        if (!v) throw fail(std::string("missing config key '") + key + "'");
        return *v;
    };
    auto req_int = [&](const JsonVal& o, const char* key, int64_t expect) -> int {
        const JsonVal& v = req(o, key);
        if (!v.is_int() || v.as_int() != expect)
            throw fail(std::string("config '") + key + "' must be " + std::to_string(expect));
        return static_cast<int>(v.as_int());
    };
    auto req_num = [&](const JsonVal& o, const char* key, double expect) -> double {
        const JsonVal& v = req(o, key);
        const double d = v.as_double(std::numeric_limits<double>::quiet_NaN());
        if (!v.is_num() || !(std::fabs(d - expect) <= 1e-12 * std::max(1.0, std::fabs(expect))))
            throw fail(std::string("config '") + key + "' has an unexpected value");
        return d;
    };
    auto req_bool = [&](const JsonVal& o, const char* key, bool expect) {
        const JsonVal& v = req(o, key);
        if (!v.is_bool() || v.as_bool() != expect)
            throw fail(std::string("config '") + key + "' must be " + (expect ? "true" : "false"));
    };
    auto req_str = [&](const JsonVal& o, const char* key, const char* expect) {
        const JsonVal& v = req(o, key);
        if (!v.is_str() || v.as_str() != expect)
            throw fail(std::string("config '") + key + "' must be '" + expect + "'");
    };
    auto opt_bool = [&](const JsonVal& o, const char* key, bool expect) {
        if (const JsonVal* v = o.find(key)) {
            if (!v->is_bool() || v->as_bool() != expect)
                throw fail(std::string("config '") + key + "' must be " + (expect ? "true" : "false"));
        }
    };
    auto opt_num = [&](const JsonVal& o, const char* key, double expect) {
        if (const JsonVal* v = o.find(key)) {
            const double d = v->as_double(std::numeric_limits<double>::quiet_NaN());
            if (!v->is_num() || !(std::fabs(d - expect) <= 1e-12 * std::max(1.0, std::fabs(expect))))
                throw fail(std::string("config '") + key + "' has an unexpected value");
        }
    };
    auto req_null = [&](const JsonVal& o, const char* key) {
        if (const JsonVal* v = o.find(key); v && !v->is_null())
            throw fail(std::string("config '") + key + "' must be null or absent");
    };

    DFlash2Config out;
    {
        const JsonVal& a = req(c, "architectures");
        if (!a.is_arr() || a.arr.size() != 1 || a.arr[0].as_str() != "DFlash2DraftModel")
            throw fail("architectures must be [\"DFlash2DraftModel\"]");
    }
    out.hidden       = req_int(c, "hidden_size", want.hidden);
    out.intermediate = req_int(c, "intermediate_size", want.intermediate);
    out.n_layers     = req_int(c, "num_hidden_layers", want.n_layers);
    out.n_heads      = req_int(c, "num_attention_heads", want.n_heads);
    out.n_kv_heads   = req_int(c, "num_key_value_heads", want.n_kv_heads);
    out.head_dim     = req_int(c, "head_dim", want.head_dim);
    out.vocab        = req_int(c, "vocab_size", want.vocab);
    if (const JsonVal* dv = c.find("draft_vocab_size"); dv && (!dv->is_int() || dv->as_int() != want.vocab))
        throw fail("draft_vocab_size must equal vocab_size");
    out.rms_eps = static_cast<float>(req_num(c, "rms_norm_eps", want.rms_eps));
    req_str(c, "hidden_act", "silu");
    req_bool(c, "is_causal", true);
    req_bool(c, "use_gemma_norm", false);
    req_bool(c, "attention_bias", false);
    opt_bool(c, "attention_sink_bias", false);
    opt_bool(c, "is_neox_style", true);
    opt_bool(c, "rope_is_neox_style", true);
    if (!c.find("is_neox_style") && !c.find("rope_is_neox_style")) throw fail("missing is_neox_style");
    out.sliding_window = req_int(c, "sliding_window", want.sliding_window);
    {
        const JsonVal& lt = req(c, "layer_types");
        if (!lt.is_arr() || static_cast<int>(lt.arr.size()) != want.n_layers) throw fail("layer_types length");
        for (const auto& v : lt.arr)
            if (v.as_str() != "sliding_attention") throw fail("every layer must be sliding_attention");
    }
    // RoPE: theta 1e7, full rotary, default type, no FoPE; checked wherever the config states it.
    bool theta_seen = false;
    if (c.find("rope_theta")) { out.rope_theta = req_num(c, "rope_theta", want.rope_theta); theta_seen = true; }
    opt_num(c, "partial_rotary_factor", 1.0);
    for (const char* sub : {"rope_scaling", "rope_parameters"}) {
        const JsonVal* rs = c.find(sub);
        if (!rs || rs->is_null()) continue;
        if (!rs->is_obj()) throw fail(std::string(sub) + " must be an object");
        if (rs->find("rope_theta")) { out.rope_theta = req_num(*rs, "rope_theta", want.rope_theta); theta_seen = true; }
        opt_num(*rs, "partial_rotary_factor", 1.0);
        opt_bool(*rs, "use_fope", false);
        if (const JsonVal* rt = rs->find("rope_type"); rt && rt->as_str() != "default")
            throw fail(std::string(sub) + ".rope_type must be 'default'");
    }
    if (!theta_seen) throw fail("missing rope_theta");

    const JsonVal& dc = req(c, "dflash_config");
    if (!dc.is_obj()) throw fail("dflash_config must be an object");
    out.block_size = req_int(dc, "block_size", want.block_size);
    if (const JsonVal* bs = c.find("block_size"); bs && (!bs->is_int() || bs->as_int() != want.block_size))
        throw fail("top-level block_size mismatch");
    out.mask_token_id = req_int(dc, "mask_token_id", want.mask_token_id);
    req_str(dc, "attention_mode", "gqa");
    out.conv_k   = req_int(dc, "conv_kernel_size", want.conv_k);
    out.conv_g   = req_int(dc, "conv_group_size", want.conv_g);
    out.sel_rank = req_int(dc, "selector_rank", want.sel_rank);
    out.sel_topk = req_int(dc, "selector_top_k", want.sel_topk);
    req_num(dc, "output_multiplier", 1.0);
    req_null(dc, "final_logit_softcapping");
    req_null(dc, "projector_type");
    req_null(dc, "attention_value_scale");
    opt_bool(dc, "attention_sink_bias", false);
    {
        const JsonVal& tl = req(dc, "target_layer_ids");
        if (!tl.is_arr() || tl.arr.size() != 5u) throw fail("target_layer_ids must list 5 layers");
        int prev = -1;
        for (const auto& v : tl.arr) {
            if (!v.is_int() || v.as_int() <= prev || v.as_int() > 1024) throw fail("target_layer_ids must be ascending");
            prev = static_cast<int>(v.as_int());
            out.target_layer_ids.push_back(prev);
        }
    }

    // Tensor set: exact names, BF16, exact shapes, exact parameter total.
    std::vector<std::pair<std::string, std::vector<int64_t>>> spec;
    const int64_t E = want.hidden, F = want.intermediate, HD = want.head_dim;
    const int64_t QD = static_cast<int64_t>(want.n_heads) * HD, KVD = static_cast<int64_t>(want.n_kv_heads) * HD;
    const int64_t NG = E / want.conv_g;
    const int64_t CPROJ = 2 * static_cast<int64_t>(want.conv_k) * NG;
    spec.push_back({"fc.weight", {E, 5 * E}});
    spec.push_back({"hidden_norm.weight", {E}});
    spec.push_back({"norm.weight", {E}});
    for (int l = 0; l < want.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        spec.push_back({p + "input_layernorm.weight", {E}});
        spec.push_back({p + "post_attention_layernorm.weight", {E}});
        spec.push_back({p + "attention_conv.base_kernel", {2, want.conv_k, E}});
        spec.push_back({p + "attention_conv.kernel_projection.weight", {CPROJ, E}});
        spec.push_back({p + "mlp_conv.base_kernel", {2, want.conv_k, E}});
        spec.push_back({p + "mlp_conv.kernel_projection.weight", {CPROJ, E}});
        spec.push_back({p + "self_attn.q_proj.weight", {QD, E}});
        spec.push_back({p + "self_attn.k_proj.weight", {KVD, E}});
        spec.push_back({p + "self_attn.v_proj.weight", {KVD, E}});
        spec.push_back({p + "self_attn.o_proj.weight", {E, QD}});
        spec.push_back({p + "self_attn.q_norm.weight", {HD}});
        spec.push_back({p + "self_attn.k_norm.weight", {HD}});
        spec.push_back({p + "mlp.gate_proj.weight", {F, E}});
        spec.push_back({p + "mlp.up_proj.weight", {F, E}});
        spec.push_back({p + "mlp.down_proj.weight", {E, F}});
    }
    spec.push_back({"candidate_selector.hidden_projection.weight", {want.sel_rank, E}});
    spec.push_back({"candidate_selector.predecessor_codebook", {want.vocab, want.sel_rank}});
    spec.push_back({"candidate_selector.successor_codebook", {want.vocab, want.sel_rank}});

    if (st.tensors.size() != spec.size() || spec.size() != want.n_tensors)
        throw fail("expected " + std::to_string(want.n_tensors) + " tensors, found " + std::to_string(st.tensors.size()));
    uint64_t params = 0;
    for (const auto& [name, shape] : spec) {
        const SFTensorInfo* ti = st.find(name);
        if (!ti) throw fail("missing tensor " + name);
        if (ti->dtype != "BF16" || ti->ggml_type != GGML_BF16) throw fail("tensor " + name + " is not BF16");
        if (ti->shape != shape) throw fail("tensor " + name + " has an unexpected shape");
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        if (ti->nbytes != n * 2u) throw fail("tensor " + name + " byte size mismatch");
        params += n;
    }
    if (params != want.n_params)
        throw fail("parameter total " + std::to_string(params) + " != " + std::to_string(want.n_params));
    out.n_tensors = spec.size();
    out.n_params = params;
    return out;
}

// -----------------------------------------------------------------------------
// 6b. XeDraft v2 / Glimpse v1 drafter detection + fail-closed config/tensor validation
//     (Qwen4-35B-A3B Glimpse: 116 tensors, 397,869,712 parameters, architectures[0] = XeDraftModel,
//      format_version = 2, AR32 gru_attn_v1, compact 65K vocab map, causal_open + slot_pos + inj_gate).
//     Mirrors the xe-serve contract (src/xedraft_contract.hpp, src/xedraft_runtime.hpp) fail-closed.
// -----------------------------------------------------------------------------
inline bool is_xedraft_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path cfg_p = fs::path(path) / "config.json";
    if (!fs::is_regular_file(cfg_p, ec)) return false;
    try {
        const JsonVal c = parse_json_file(cfg_p.string());
        const JsonVal* xc = c.find("xedraft_config");
        if (!xc || !xc->is_obj()) return false;
        const JsonVal* mt = c.find("model_type");
        if (mt && (!mt->is_str() || mt->as_str() != "xedraft")) return false;
        const JsonVal* a = c.find("architectures");
        if (!a || !a->is_arr() || a->arr.empty()) return false;
        return a->arr[0].as_str() == "XeDraftModel";
    } catch (const std::exception&) {
        return false;
    }
}

struct XeDraftConfig {
    int format_version = 0;
    // top-level geometry
    int hidden = 0;
    int intermediate = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab = 0;
    float rms_eps = 0.0f;
    double rope_theta = 0.0;
    // xedraft_config
    int block_size = 0;
    int conv_group_size = 0;
    int compact_vocab_size = 0;
    int target_vocab_size = 0;
    int num_target_layers = 0;
    std::vector<int> target_layer_ids;
    int hint_max_len = 0;
    bool in_place_lm_head = false;
    bool other_bucket = true;
    int context_window = 0;
    int selector_top_k = 16;
    int selector_n_prev = 1;
    float proposal_top_p = 1.0f;
    int min_hint_match = 0;
    int copy_inject_min_len = 0;
    int ar_dim = 256;
    int ar_ffn_dim = 384;
    int ar_heads = 4;
    int ar_cal_hidden = 64;
    int suffix_ring_cap = 4096;
    std::string injection_transfer;
    std::string confidence_temperature;
    std::string block_attention;
    std::string ar_decoder;
    std::string default_proj;
    std::string vocab_map_file;
    std::string vocab_map_sha256;
    std::vector<float> selector_unary_scale;
    std::vector<float> selector_edge_scale;
    std::vector<float> copy_bonus;
    size_t n_tensors = 0;
    uint64_t n_params = 0;
};

// Expected Qwen4 Glimpse v1 (XeDraft format_version = 2, AR32) geometry. The CPU test overrides these
// for a small synthetic fixture; the default is the published checkpoint contract.
struct XeDraftExpect {
    int hidden = 2048;
    int intermediate = 6144;
    int n_layers = 5;
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 128;
    int vocab = 248320;
    int block_size = 8;
    int conv_group_size = 16;
    int hint_max_len = 8;
    int compact_vocab_size = 65536;
    int target_vocab_size = 248320;
    int num_target_layers = 40;
    int context_window = 2048;
    int selector_top_k = 64;
    int selector_n_prev = 1;
    float proposal_top_p = 0.95f;
    int min_hint_match = 3;
    int copy_inject_min_len = 3;
    int ar_dim = 256;
    int ar_ffn_dim = 384;
    int ar_heads = 4;
    int ar_cal_hidden = 64;
    int suffix_ring_cap = 16384;
    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
    double rms_eps = 1e-6;
    double rope_theta = 1e7;
    size_t n_tensors = 116;
    uint64_t n_params = 397869712ull;
};

inline XeDraftConfig validate_xedraft_set(const SafetensorsSet& st, const XeDraftExpect& want = XeDraftExpect{}) {
    namespace fs = std::filesystem;
    auto fail = [](const std::string& why) -> std::runtime_error {
        return std::runtime_error("XeDraft drafter validation failed: " + why);
    };
    const JsonVal c = parse_json_file((fs::path(st.dir_path) / "config.json").string());
    if (!c.is_obj()) throw fail("config.json is not an object");

    auto req = [&](const JsonVal& o, const char* key) -> const JsonVal& {
        const JsonVal* v = o.find(key);
        if (!v) throw fail(std::string("missing config key '") + key + "'");
        return *v;
    };
    auto req_int = [&](const JsonVal& o, const char* key, int64_t expect) -> int {
        const JsonVal& v = req(o, key);
        if (!v.is_int() || v.as_int() != expect)
            throw fail(std::string("config '") + key + "' must be " + std::to_string(expect));
        return static_cast<int>(v.as_int());
    };
    auto int_in = [&](const JsonVal& o, const char* key, int64_t lo, int64_t hi) -> int {
        const JsonVal& v = req(o, key);
        if (!v.is_int()) throw fail(std::string("xedraft_config '") + key + "' must be an integer");
        if (v.as_int() < lo || v.as_int() > hi)
            throw fail(std::string("xedraft_config '") + key + "' out of range");
        return static_cast<int>(v.as_int());
    };
    auto req_num = [&](const JsonVal& o, const char* key, double expect) -> double {
        const JsonVal& v = req(o, key);
        const double d = v.as_double(std::numeric_limits<double>::quiet_NaN());
        if (!v.is_num() || !(std::fabs(d - expect) <= 1e-12 * std::max(1.0, std::fabs(expect))))
            throw fail(std::string("config '") + key + "' has an unexpected value");
        return d;
    };
    auto req_str = [&](const JsonVal& o, const char* key, const char* expect) {
        const JsonVal& v = req(o, key);
        if (!v.is_str() || v.as_str() != expect)
            throw fail(std::string("config '") + key + "' must be '" + expect + "'");
    };
    auto opt_null_or_str = [&](const JsonVal& o, const char* key, const char* expect) {
        const JsonVal* v = o.find(key);
        if (!v || v->is_null()) return;
        if (!v->is_str() || v->as_str() != expect)
            throw fail(std::string("config '") + key + "' must be null or '" + expect + "'");
    };
    auto req_null = [&](const JsonVal& o, const char* key) {
        if (const JsonVal* v = o.find(key); v && !v->is_null())
            throw fail(std::string("config '") + key + "' must be null or absent");
    };

    XeDraftConfig out;
    {
        const JsonVal& a = req(c, "architectures");
        if (!a.is_arr() || a.arr.size() != 1 || a.arr[0].as_str() != "XeDraftModel")
            throw fail("architectures must be [\"XeDraftModel\"]");
    }
    req_str(c, "model_type", "xedraft");
    opt_null_or_str(c, "torch_dtype", "bfloat16");
    req_null(c, "quantization_config");
    out.hidden       = req_int(c, "hidden_size", want.hidden);
    out.intermediate = req_int(c, "intermediate_size", want.intermediate);
    out.n_layers     = req_int(c, "num_hidden_layers", want.n_layers);
    out.n_heads      = req_int(c, "num_attention_heads", want.n_heads);
    out.n_kv_heads   = req_int(c, "num_key_value_heads", want.n_kv_heads);
    out.head_dim     = req_int(c, "head_dim", want.head_dim);
    out.vocab        = req_int(c, "vocab_size", want.vocab);
    out.rms_eps      = static_cast<float>(req_num(c, "rms_norm_eps", want.rms_eps));
    out.rope_theta   = req_num(c, "rope_theta", want.rope_theta);
    if (out.hidden % 128 != 0 || out.intermediate % 128 != 0) throw fail("hidden/intermediate must be multiples of 128");
    if (out.head_dim != 128) throw fail("only head_dim=128 is supported");
    if (out.n_heads <= 0 || out.n_kv_heads <= 0 || out.n_heads % out.n_kv_heads != 0 ||
        out.n_heads / out.n_kv_heads > 16)
        throw fail("need num_attention_heads % num_key_value_heads == 0 and GQA group <= 16");

    const JsonVal& xc = req(c, "xedraft_config");
    if (!xc.is_obj()) throw fail("xedraft_config must be an object");
    static constexpr const char* kReqKeysV2[] = {"format_version",   "block_size",         "conv_group_size",
                                                 "injection_transfer", "compact_vocab_size", "hint_max_len",
                                                 "in_place_lm_head", "target_layer_ids"};
    static constexpr const char* kOptKeysV2[] = {"target_vocab_size",   "num_target_layers",    "other_bucket",
                                                 "context_window",      "confidence_temperature", "block_attention",
                                                 "vocab_map_file",      "vocab_map_sha256",     "selector_n_prev",
                                                 "proposal_top_p",      "min_hint_match",       "copy_inject_min_len",
                                                 "selector_unary_scale","selector_edge_scale",  "copy_bonus",
                                                 "selector_top_k",      "ar_decoder",           "ar_dim",
                                                 "ar_ffn_dim",          "ar_heads",             "ar_cal_hidden",
                                                 "suffix_ring_cap",     "default_proj"};
    for (const auto& kv : xc.obj) {
        bool known = false;
        for (const char* k : kReqKeysV2) known = known || kv.first == k;
        for (const char* k : kOptKeysV2) known = known || kv.first == k;
        if (!known) throw fail("xedraft_config key '" + kv.first + "' is not supported");
    }
    for (const char* k : kReqKeysV2) {
        if (!xc.find(k)) throw fail(std::string("xedraft_config needs ") + k);
    }
    out.format_version = req_int(xc, "format_version", 2);
    out.block_size     = req_int(xc, "block_size", want.block_size);
    if (out.block_size < 2 || out.block_size > 16) throw fail("block_size outside [2, 16]");
    out.conv_group_size = int_in(xc, "conv_group_size", 1, INT32_MAX);
    if (out.conv_group_size != want.conv_group_size || out.hidden % out.conv_group_size != 0)
        throw fail("conv_group_size must equal expected and divide hidden_size");
    req_str(xc, "injection_transfer", "elementwise_gate");
    out.injection_transfer = "elementwise_gate";
    out.compact_vocab_size = req_int(xc, "compact_vocab_size", want.compact_vocab_size);
    if (out.compact_vocab_size > out.vocab) throw fail("compact_vocab_size > vocab_size");
    out.hint_max_len = req_int(xc, "hint_max_len", want.hint_max_len);
    if (out.hint_max_len < 1 || out.hint_max_len > 16) throw fail("hint_max_len outside [1, 16]");
    {
        const JsonVal& ip = req(xc, "in_place_lm_head");
        if (!ip.is_bool() || !ip.as_bool()) throw fail("xedraft_config 'in_place_lm_head' must be true");
        out.in_place_lm_head = true;
    }
    {
        const JsonVal& ids = req(xc, "target_layer_ids");
        if (!ids.is_arr() || ids.arr.size() != want.target_layer_ids.size())
            throw fail("target_layer_ids must list " + std::to_string(want.target_layer_ids.size()) + " layers");
        for (size_t i = 0; i < ids.arr.size(); ++i) {
            const JsonVal& v = ids.arr[i];
            if (!v.is_int() || v.as_int() != want.target_layer_ids[i])
                throw fail("target_layer_ids has an unexpected value");
            out.target_layer_ids.push_back(static_cast<int>(v.as_int()));
        }
    }
    for (int L : out.target_layer_ids)
        if (L < 0 || L + 1 >= want.num_target_layers) throw fail("target layer " + std::to_string(L) + " has no layer L+1 to tap");
    if (const JsonVal* v = xc.find("target_vocab_size")) {
        if (!v->is_int() || v->as_int() != want.target_vocab_size) throw fail("target_vocab_size mismatch");
        out.target_vocab_size = static_cast<int>(v->as_int());
    }
    if (const JsonVal* v = xc.find("num_target_layers")) {
        if (!v->is_int() || v->as_int() != want.num_target_layers) throw fail("num_target_layers mismatch");
        out.num_target_layers = static_cast<int>(v->as_int());
    }
    if (const JsonVal* v = xc.find("other_bucket")) {
        if (!v->is_bool() || !v->as_bool()) throw fail("other_bucket must be true");
        out.other_bucket = true;
    }
    if (const JsonVal* v = xc.find("context_window")) {
        if (!v->is_int() || v->as_int() != want.context_window) throw fail("context_window mismatch");
        out.context_window = static_cast<int>(v->as_int());
    } else {
        out.context_window = 2048;
    }
    {
        const JsonVal& v = req(xc, "confidence_temperature");
        if (!v.is_str() || v.as_str() != "per_depth") throw fail("confidence_temperature must be 'per_depth'");
        out.confidence_temperature = v.as_str();
    }
    {
        const JsonVal& v = req(xc, "block_attention");
        if (!v.is_str() || v.as_str() != "causal_open") throw fail("block_attention must be 'causal_open'");
        out.block_attention = v.as_str();
    }
    if (const JsonVal* v = xc.find("vocab_map_file")) {
        if (!v->is_str() || v->as_str().empty()) throw fail("vocab_map_file must be a non-empty string");
        if (v->as_str().find('/') != std::string::npos || v->as_str().find('\\') != std::string::npos ||
            v->as_str().find("..") != std::string::npos)
            throw fail("vocab_map_file must be a plain filename");
        out.vocab_map_file = v->as_str();
    } else {
        out.vocab_map_file = "dflash_vocab_map.i32";
    }
    {
        const JsonVal* v = xc.find("vocab_map_sha256");
        if (!v) throw fail("missing vocab_map_sha256");
        if (!v->is_str() || v->as_str().size() != 64) throw fail("vocab_map_sha256 must be a 64-hex SHA-256 string");
        for (char ch : v->as_str()) {
            if (!std::isxdigit(static_cast<unsigned char>(ch))) throw fail("vocab_map_sha256 has non-hex characters");
        }
        out.vocab_map_sha256 = v->as_str();
    }
    auto float_vec = [&](const char* key, size_t expect_n, float lo, float hi) -> std::vector<float> {
        const JsonVal& v = req(xc, key);
        if (!v.is_arr() || v.arr.size() != expect_n)
            throw fail(std::string("xedraft_config '") + key + "' has an unexpected length");
        std::vector<float> vals(expect_n);
        for (size_t i = 0; i < expect_n; ++i) {
            const JsonVal& e = v.arr[i];
            if (!e.is_num()) throw fail(std::string("xedraft_config '") + key + "' must hold numbers");
            const float x = static_cast<float>(e.as_double());
            if (!std::isfinite(x) || x < lo || x > hi)
                throw fail(std::string("xedraft_config '") + key + "' value out of range");
            vals[i] = x;
        }
        return vals;
    };
    if (const JsonVal* v = xc.find("selector_n_prev")) {
        if (!v->is_int() || v->as_int() != want.selector_n_prev) throw fail("selector_n_prev mismatch");
        out.selector_n_prev = static_cast<int>(v->as_int());
    }
    if (const JsonVal* v = xc.find("proposal_top_p")) {
        if (!v->is_num()) throw fail("proposal_top_p must be numeric");
        const float p = static_cast<float>(v->as_double());
        if (!std::isfinite(p) || std::fabs(p - want.proposal_top_p) > 1e-6f) throw fail("proposal_top_p mismatch");
        out.proposal_top_p = p;
    }
    if (const JsonVal* v = xc.find("min_hint_match")) {
        if (!v->is_int() || v->as_int() != want.min_hint_match) throw fail("min_hint_match mismatch");
        out.min_hint_match = static_cast<int>(v->as_int());
    }
    if (const JsonVal* v = xc.find("copy_inject_min_len")) {
        if (!v->is_int() || v->as_int() != want.copy_inject_min_len) throw fail("copy_inject_min_len mismatch");
        out.copy_inject_min_len = static_cast<int>(v->as_int());
    }
    if (xc.find("selector_unary_scale")) out.selector_unary_scale = float_vec("selector_unary_scale", want.block_size - 1, 0.0f, 16.0f);
    if (xc.find("selector_edge_scale")) out.selector_edge_scale = float_vec("selector_edge_scale", want.block_size - 1, 0.0f, 16.0f);
    if (xc.find("copy_bonus")) out.copy_bonus = float_vec("copy_bonus", static_cast<size_t>(want.hint_max_len) * (want.block_size - 1), -16.0f, 32.0f);
    {
        const JsonVal* v = xc.find("selector_top_k");
        const int k = v ? int_in(xc, "selector_top_k", 16, 64) : 16;
        if (k != want.selector_top_k) throw fail("selector_top_k mismatch");
        out.selector_top_k = k;
    }
    {
        const JsonVal& v = req(xc, "ar_decoder");
        if (!v.is_str() || v.as_str() != "gru_attn_v1") throw fail("ar_decoder must be 'gru_attn_v1'");
        out.ar_decoder = v.as_str();
    }
    out.ar_dim = req_int(xc, "ar_dim", want.ar_dim);
    if (out.ar_dim < 64 || out.ar_dim > 512 || out.ar_dim % 32 != 0) throw fail("ar_dim out of range");
    out.ar_ffn_dim = req_int(xc, "ar_ffn_dim", want.ar_ffn_dim);
    if (out.ar_ffn_dim < 64 || out.ar_ffn_dim > 1024 || out.ar_ffn_dim % 32 != 0) throw fail("ar_ffn_dim out of range");
    out.ar_heads = req_int(xc, "ar_heads", want.ar_heads);
    if (out.ar_heads < 1 || out.ar_heads > 16 || out.ar_dim % out.ar_heads != 0) throw fail("ar_heads out of range");
    out.ar_cal_hidden = req_int(xc, "ar_cal_hidden", want.ar_cal_hidden);
    if (out.ar_cal_hidden < 16 || out.ar_cal_hidden > 256) throw fail("ar_cal_hidden out of range");
    if (xc.find("suffix_ring_cap")) {
        const int cap = int_in(xc, "suffix_ring_cap", 64, 65536);
        if ((cap & (cap - 1)) != 0) throw fail("suffix_ring_cap must be a power of 2");
        if (cap != want.suffix_ring_cap) throw fail("suffix_ring_cap mismatch");
        out.suffix_ring_cap = cap;
    } else {
        out.suffix_ring_cap = 4096;
    }
    if (const JsonVal* v = xc.find("default_proj")) {
        if (!v->is_str() || (v->as_str() != "int8" && v->as_str() != "w4a16"))
            throw fail("default_proj must be 'int8' or 'w4a16'");
        out.default_proj = v->as_str();
    } else {
        out.default_proj = "int8";
    }

    // Exact tensor manifest: BF16 backbone + BF16 folded AR32 tables, F32 small AR32 tensors.
    struct Spec { std::string name; const char* dtype; std::vector<int64_t> shape; };
    std::vector<Spec> spec;
    const int64_t E = want.hidden, I = want.intermediate, HD = want.head_dim;
    const int64_t QD = static_cast<int64_t>(want.n_heads) * HD;
    const int64_t KVD = static_cast<int64_t>(want.n_kv_heads) * HD;
    const int64_t n_taps = static_cast<int64_t>(want.target_layer_ids.size());
    const int64_t conv_n = 4 * (E / want.conv_group_size);
    spec.push_back({"fc.weight", "BF16", {E, n_taps * E}});
    spec.push_back({"hidden_norm.weight", "BF16", {E}});
    spec.push_back({"norm.weight", "BF16", {E}});
    spec.push_back({"slot_embed.hint_gate", "BF16", {E}});
    spec.push_back({"slot_embed.hint_len_embed", "BF16", {want.hint_max_len, E}});
    spec.push_back({"slot_embed.mask_embed", "BF16", {E}});
    spec.push_back({"slot_embed.slot_pos_embed", "BF16", {want.block_size, E}});
    spec.push_back({"other_head.weight", "BF16", {1, E}});
    spec.push_back({"confidence.temperature", "F32", {want.block_size}});
    for (int l = 0; l < want.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        spec.push_back({p + "input_layernorm.weight", "BF16", {E}});
        spec.push_back({p + "post_attention_layernorm.weight", "BF16", {E}});
        spec.push_back({p + "attention_conv.base_kernel", "BF16", {2, 2, E}});
        spec.push_back({p + "attention_conv.kernel_projection.weight", "BF16", {conv_n, E}});
        spec.push_back({p + "mlp_conv.base_kernel", "BF16", {2, 2, E}});
        spec.push_back({p + "mlp_conv.kernel_projection.weight", "BF16", {conv_n, E}});
        spec.push_back({p + "self_attn.q_proj.weight", "BF16", {QD, E}});
        spec.push_back({p + "self_attn.k_proj.weight", "BF16", {KVD, E}});
        spec.push_back({p + "self_attn.v_proj.weight", "BF16", {KVD, E}});
        spec.push_back({p + "self_attn.o_proj.weight", "BF16", {E, QD}});
        spec.push_back({p + "self_attn.q_norm.weight", "BF16", {HD}});
        spec.push_back({p + "self_attn.k_norm.weight", "BF16", {HD}});
        spec.push_back({p + "mlp.gate_proj.weight", "BF16", {I, E}});
        spec.push_back({p + "mlp.up_proj.weight", "BF16", {I, E}});
        spec.push_back({p + "mlp.down_proj.weight", "BF16", {E, I}});
        spec.push_back({p + "inj_gate", "BF16", {E}});
    }
    const int64_t D = want.ar_dim, F = want.ar_ffn_dim, HA = want.ar_heads, C = want.ar_cal_hidden;
    const int64_t max_k = want.block_size - 1;
    spec.push_back({"ar_decoder.hidden_proj.weight", "BF16", {3 * D, E}});
    spec.push_back({"ar_decoder.v_in", "BF16", {want.vocab, D}});
    spec.push_back({"ar_decoder.v_out", "BF16", {want.vocab, D}});
    spec.push_back({"ar_decoder.b_out", "F32", {want.vocab}});
    spec.push_back({"ar_decoder.w_hist", "F32", {D, 2 * D}});
    spec.push_back({"ar_decoder.rms_hist", "F32", {D}});
    spec.push_back({"ar_decoder.e_depth", "F32", {max_k, D}});
    spec.push_back({"ar_decoder.rms_in", "F32", {D}});
    spec.push_back({"ar_decoder.w_rg", "F32", {2 * D, 2 * D}});
    spec.push_back({"ar_decoder.b_rg", "F32", {2 * D}});
    spec.push_back({"ar_decoder.w_h", "F32", {D, 2 * D}});
    spec.push_back({"ar_decoder.b_h", "F32", {D}});
    spec.push_back({"ar_decoder.w_q", "F32", {D, D}});
    spec.push_back({"ar_decoder.w_k", "F32", {D, D}});
    spec.push_back({"ar_decoder.w_v", "F32", {D, D}});
    spec.push_back({"ar_decoder.w_o", "F32", {D, D}});
    spec.push_back({"ar_decoder.w_gate", "F32", {F, 2 * D}});
    spec.push_back({"ar_decoder.w_up", "F32", {F, 2 * D}});
    spec.push_back({"ar_decoder.w_down", "F32", {D, F}});
    spec.push_back({"ar_decoder.rms_out", "F32", {D}});
    spec.push_back({"ar_decoder.w_sel", "F32", {D, D}});
    spec.push_back({"ar_decoder.w_gamma", "F32", {HA, D}});
    spec.push_back({"ar_decoder.b_gamma", "F32", {HA}});
    spec.push_back({"ar_decoder.w_cal1", "F32", {C, D + 5}});
    spec.push_back({"ar_decoder.b_cal1", "F32", {C}});
    spec.push_back({"ar_decoder.w_cal2", "F32", {4, C}});
    spec.push_back({"ar_decoder.b_cal2", "F32", {4}});

    if (want.n_tensors != 0 && spec.size() != want.n_tensors)
        throw fail("manifest self-check: expected " + std::to_string(want.n_tensors) + " tensors, built " +
                   std::to_string(spec.size()));
    if (st.tensors.size() != spec.size())
        throw fail("expected " + std::to_string(spec.size()) + " tensors, found " + std::to_string(st.tensors.size()));
    uint64_t params = 0;
    for (const auto& s : spec) {
        const SFTensorInfo* ti = st.find(s.name);
        if (!ti) throw fail("missing tensor " + s.name);
        const bool is_bf16 = std::string(s.dtype) == "BF16";
        if (ti->dtype != s.dtype || ti->ggml_type != (is_bf16 ? GGML_BF16 : GGML_F32))
            throw fail("tensor " + s.name + " has dtype " + ti->dtype + ", expected " + s.dtype);
        if (ti->shape != s.shape) throw fail("tensor " + s.name + " has an unexpected shape");
        uint64_t n = 1;
        for (int64_t d : s.shape) n *= static_cast<uint64_t>(d);
        if (ti->nbytes != n * (is_bf16 ? 2u : 4u)) throw fail("tensor " + s.name + " byte size mismatch");
        params += n;
    }
    if (want.n_params != 0 && params != want.n_params)
        throw fail("parameter total " + std::to_string(params) + " != " + std::to_string(want.n_params));
    out.n_tensors = spec.size();
    out.n_params = params;
    return out;
}

// Raw little-endian int32 vocab map: exact length, SHA-256 (when declared), bounds, uniqueness.
inline std::vector<int32_t> load_xedraft_vocab_map(const std::string& path, const XeDraftConfig& cfg, int target_vocab) {
    auto fail = [](const std::string& why) -> std::runtime_error {
        return std::runtime_error("XeDraft vocab map validation failed: " + why);
    };
    if (target_vocab <= 0) throw fail("target_vocab must be positive");
    if (path.empty()) throw fail("empty vocab map path");
    std::ifstream f(path, std::ios::binary);
    if (!f) throw fail("cannot open " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) throw fail("invalid byte length in " + path);
    f.seekg(0);
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes))) throw fail("cannot read " + path);
    if (!cfg.vocab_map_sha256.empty()) {
        const std::string got = sha256_hex(raw.data(), raw.size());
        std::string want = cfg.vocab_map_sha256;
        for (char& ch : want) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (got != want) throw fail("SHA-256 mismatch on " + path + " (got " + got + ", expected " + want + ")");
    }
    const int n = static_cast<int>(bytes / 4);
    if (n != cfg.compact_vocab_size)
        throw fail("map holds " + std::to_string(n) + " ids, expected " + std::to_string(cfg.compact_vocab_size));
    std::vector<int32_t> ids(static_cast<size_t>(n));
    std::vector<uint8_t> seen(static_cast<size_t>(target_vocab), 0u);
    for (int i = 0; i < n; ++i) {
        const uint8_t* p = raw.data() + static_cast<size_t>(i) * 4;
        const uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        const int32_t id = static_cast<int32_t>(u);
        if (id < 0 || id >= target_vocab) throw fail("id " + std::to_string(id) + " outside [0, target_vocab)");
        if (seen[static_cast<size_t>(id)]++) throw fail("duplicate id " + std::to_string(id) + " at index " + std::to_string(i));
        ids[static_cast<size_t>(i)] = id;
    }
    return ids;
}

} // namespace b70
