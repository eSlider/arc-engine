#pragma once
// shared/base_snapshot.hpp — host-side pinned system-prefix snapshots for `b70_engine --serve` (#760).
//
// A running-state checkpoint (#582) only copies the non-rewindable GDN/PLE/QSA-tail/MTP state; the
// positional KV cells stay in the single sequence and are overwritten by the next prompt. A base
// snapshot additionally copies the KV cells and the pooled QSA indexer blocks of the leading system
// prefix into host RAM, so a different system prompt can be restored without a full prefill. The
// server owns the key, pinning and budget; this header owns the payload metadata, integrity check
// and the host-memory store.
//
// Phase 2 (#761) adds an opt-in NVMe/SSD container (AEB1): a 512-byte header with magic, version,
// SHA-256 base key and fingerprint, embedded snapshot header, payload CRC32C and header CRC32C,
// followed by the canonical history/running/KV/indexer payload. Writes are atomic (tmp + fsync +
// rename + parent fsync); reads prefer O_DIRECT with a buffered fallback. The server owns the
// directory, quota, TTL and LRU; the engine only reads/writes the path it is given.

#include "host_buffer.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define B70_CRC32C_SSE42 1
#endif

namespace b70 {

namespace base_detail {
// Castagnoli polynomial 0x1EDC6F41 reflected -> 0x82F63B78. The software fallback is slicing-by-16;
// on x86_64 with SSE4.2 the CRC32Q/CRC32B instructions process the payload (~13 GB/s on the host vs
// ~3 GB/s for slicing-by-8), selected at runtime. Both paths produce the same CRC bit for bit.
struct Crc32cTables {
    uint32_t t[16][256];
    Crc32cTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b)
                c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
            t[0][i] = c;
        }
        for (int k = 1; k < 16; ++k) {
            for (uint32_t i = 0; i < 256; ++i) {
                const uint32_t prev = t[k - 1][i];
                t[k][i] = (prev >> 8) ^ t[0][prev & 0xffu];
            }
        }
    }
};

inline const Crc32cTables& crc32c_tables() {
    static const Crc32cTables tables;
    return tables;
}

inline uint32_t crc32c_update_software(uint32_t crc, const void* data, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    const auto& t = crc32c_tables().t;
    uint32_t c = ~crc;
    while (n >= 16) {
        uint32_t lo = 0, hi = 0, lo2 = 0, hi2 = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        std::memcpy(&lo2, p + 8, 4);
        std::memcpy(&hi2, p + 12, 4);
        lo ^= c;
        c = t[15][lo & 0xffu] ^ t[14][(lo >> 8) & 0xffu] ^
            t[13][(lo >> 16) & 0xffu] ^ t[12][lo >> 24] ^
            t[11][hi & 0xffu] ^ t[10][(hi >> 8) & 0xffu] ^
            t[9][(hi >> 16) & 0xffu] ^ t[8][hi >> 24] ^
            t[7][lo2 & 0xffu] ^ t[6][(lo2 >> 8) & 0xffu] ^
            t[5][(lo2 >> 16) & 0xffu] ^ t[4][lo2 >> 24] ^
            t[3][hi2 & 0xffu] ^ t[2][(hi2 >> 8) & 0xffu] ^
            t[1][(hi2 >> 16) & 0xffu] ^ t[0][hi2 >> 24];
        p += 16;
        n -= 16;
    }
    while (n >= 8) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= c;
        c = t[7][lo & 0xffu] ^ t[6][(lo >> 8) & 0xffu] ^
            t[5][(lo >> 16) & 0xffu] ^ t[4][lo >> 24] ^
            t[3][hi & 0xffu] ^ t[2][(hi >> 8) & 0xffu] ^
            t[1][(hi >> 16) & 0xffu] ^ t[0][hi >> 24];
        p += 8;
        n -= 8;
    }
    while (n--) c = t[0][(c ^ *p++) & 0xffu] ^ (c >> 8);
    return ~c;
}

#if defined(B70_CRC32C_SSE42)
inline bool crc32c_sse42_available() {
    static const bool available = __builtin_cpu_supports("sse4.2") != 0;
    return available;
}

__attribute__((target("sse4.2")))
inline uint32_t crc32c_update_sse42(uint32_t crc, const void* data, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    while (n >= 8) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        c = static_cast<uint32_t>(_mm_crc32_u64(c, v));
        p += 8;
        n -= 8;
    }
    while (n--) c = static_cast<uint32_t>(_mm_crc32_u8(c, *p++));
    return ~c;
}
#endif

inline uint32_t crc32c_update(uint32_t crc, const void* data, std::size_t n) {
    if (n == 0) return crc;
#if defined(B70_CRC32C_SSE42)
    if (crc32c_sse42_available()) return crc32c_update_sse42(crc, data, n);
#endif
    return crc32c_update_software(crc, data, n);
}

inline uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec != 0) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

inline void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) square[n] = gf2_matrix_times(mat, mat[n]);
}

// Combines two finalized CRC32C values: crc32c_combine(crc(A), crc(B), len(B)) == crc(A || B).
// Standard GF(2) matrix exponentiation (zlib crc32_combine) with the Castagnoli polynomial.
inline uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, std::size_t len2) {
    if (len2 == 0) return crc1;
    uint32_t odd[32];
    uint32_t even[32];
    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    for (;;) {
        gf2_matrix_square(even, odd);
        if (len2 & 1u) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1u) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
    }
    return crc1 ^ crc2;
}
inline void put_u32(uint8_t* d, uint32_t v) {
    d[0] = static_cast<uint8_t>(v);
    d[1] = static_cast<uint8_t>(v >> 8);
    d[2] = static_cast<uint8_t>(v >> 16);
    d[3] = static_cast<uint8_t>(v >> 24);
}
inline uint32_t get_u32(const uint8_t* d) {
    return static_cast<uint32_t>(d[0]) | (static_cast<uint32_t>(d[1]) << 8) |
           (static_cast<uint32_t>(d[2]) << 16) | (static_cast<uint32_t>(d[3]) << 24);
}
inline void put_u64(uint8_t* d, uint64_t v) {
    put_u32(d, static_cast<uint32_t>(v));
    put_u32(d + 4, static_cast<uint32_t>(v >> 32));
}
inline uint64_t get_u64(const uint8_t* d) {
    return static_cast<uint64_t>(get_u32(d)) | (static_cast<uint64_t>(get_u32(d + 4)) << 32);
}
} // namespace base_detail

struct BaseSnapshotHeader {
    static constexpr uint32_t kMagic = 0x42534E31u;   // "BSN1"
    static constexpr uint32_t kVersion = 1;
    static constexpr std::size_t kEncodedBytes = 80;

    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    int32_t pos = 0;
    int32_t max_ctx = 0;
    int32_t tp = 1;
    int32_t kv_q8 = 0;
    int32_t kv_layers = 0;
    int32_t idx_layers = 0;
    int32_t idx_pool_fp8 = 0;
    int32_t kpool = 0;
    uint64_t running_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t pooled_bytes = 0;
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
};

// Exact KV layout tag stored in BaseSnapshotHeader::kv_q8 (legacy field kept for header ABI).
// 0 = f16, 1 = q8_0, 3 = q4v revision 1 (V FWHT-256 rotation + BF16 sinks). Old q4v snapshots
// wrote 1 and are rejected fail-closed by the new q4v geometry/tag check; q8_0/f16 snapshots remain
// byte-compatible with tag 1/0 (a legacy q4v payload also fails q8_0 kv_bytes geometry).
inline int b70_base_snapshot_kv_tag(int kv_mode) {
    return (kv_mode == 0) ? 0 : (kv_mode == 1) ? 1 : 3;
}

// Indexer pool codec tag stored in BaseSnapshotHeader::idx_pool_fp8 (legacy field name kept for
// header ABI). 0 = F16 (256 B/group), 1 = E4M3 + FP16 scale (130 B/group), 2 = C-RHT-2b
// (32 B 2-bit Lloyd-Max codes + 2 B FP16 RMS = 34 B/group). Existing F16/E4M3 snapshots keep
// their byte layout; any other tag is rejected fail-closed and geometry checks compare the tag.
inline bool base_idx_pool_tag_valid(int32_t tag) {
    return tag == 0 || tag == 1 || tag == 2;
}

inline std::size_t base_idx_pool_bytes_per_block(int32_t tag, int idx_dim) {
    switch (tag) {
        case 0: return static_cast<std::size_t>(idx_dim) * sizeof(uint16_t);
        case 1: return static_cast<std::size_t>(idx_dim) + sizeof(uint16_t);
        case 2: return 34u;
        default: return 0u;
    }
}

inline std::array<uint8_t, BaseSnapshotHeader::kEncodedBytes> encode_base_snapshot_header(
        const BaseSnapshotHeader& h) {
    std::array<uint8_t, BaseSnapshotHeader::kEncodedBytes> out{};
    auto* d = out.data();
    base_detail::put_u32(d + 0, h.magic);
    base_detail::put_u32(d + 4, h.version);
    base_detail::put_u32(d + 8, static_cast<uint32_t>(h.pos));
    base_detail::put_u32(d + 12, static_cast<uint32_t>(h.max_ctx));
    base_detail::put_u32(d + 16, static_cast<uint32_t>(h.tp));
    base_detail::put_u32(d + 20, static_cast<uint32_t>(h.kv_q8));
    base_detail::put_u32(d + 24, static_cast<uint32_t>(h.kv_layers));
    base_detail::put_u32(d + 28, static_cast<uint32_t>(h.idx_layers));
    base_detail::put_u32(d + 32, static_cast<uint32_t>(h.idx_pool_fp8));
    base_detail::put_u32(d + 36, static_cast<uint32_t>(h.kpool));
    base_detail::put_u64(d + 40, h.running_bytes);
    base_detail::put_u64(d + 48, h.kv_bytes);
    base_detail::put_u64(d + 56, h.pooled_bytes);
    base_detail::put_u32(d + 64, h.payload_crc32c);
    base_detail::put_u32(d + 68, 0);   // reserved
    base_detail::put_u64(d + 72, 0);   // reserved
    const uint32_t hc = base_detail::crc32c_update(0, d, BaseSnapshotHeader::kEncodedBytes - 4);
    base_detail::put_u32(d + BaseSnapshotHeader::kEncodedBytes - 4, hc);
    return out;
}

inline bool decode_base_snapshot_header(const uint8_t* data, std::size_t n,
                                        BaseSnapshotHeader* out, std::string* why = nullptr) {
    if (n != BaseSnapshotHeader::kEncodedBytes) {
        if (why) *why = "bad header size";
        return false;
    }
    const uint32_t want_crc = base_detail::get_u32(data + BaseSnapshotHeader::kEncodedBytes - 4);
    uint8_t copy[BaseSnapshotHeader::kEncodedBytes];
    std::memcpy(copy, data, BaseSnapshotHeader::kEncodedBytes);
    base_detail::put_u32(copy + BaseSnapshotHeader::kEncodedBytes - 4, 0);
    const uint32_t got_crc = base_detail::crc32c_update(0, copy, BaseSnapshotHeader::kEncodedBytes - 4);
    if (want_crc != got_crc) {
        if (why) *why = "header crc mismatch";
        return false;
    }
    BaseSnapshotHeader h;
    h.magic = base_detail::get_u32(data + 0);
    h.version = base_detail::get_u32(data + 4);
    h.pos = static_cast<int32_t>(base_detail::get_u32(data + 8));
    h.max_ctx = static_cast<int32_t>(base_detail::get_u32(data + 12));
    h.tp = static_cast<int32_t>(base_detail::get_u32(data + 16));
    h.kv_q8 = static_cast<int32_t>(base_detail::get_u32(data + 20));
    h.kv_layers = static_cast<int32_t>(base_detail::get_u32(data + 24));
    h.idx_layers = static_cast<int32_t>(base_detail::get_u32(data + 28));
    h.idx_pool_fp8 = static_cast<int32_t>(base_detail::get_u32(data + 32));
    h.kpool = static_cast<int32_t>(base_detail::get_u32(data + 36));
    h.running_bytes = base_detail::get_u64(data + 40);
    h.kv_bytes = base_detail::get_u64(data + 48);
    h.pooled_bytes = base_detail::get_u64(data + 56);
    h.payload_crc32c = base_detail::get_u32(data + 64);
    h.header_crc32c = want_crc;
    if (h.magic != BaseSnapshotHeader::kMagic || h.version != BaseSnapshotHeader::kVersion) {
        if (why) *why = "bad magic/version";
        return false;
    }
    if (!base_idx_pool_tag_valid(h.idx_pool_fp8)) {
        if (why) *why = "bad indexer pool tag";
        return false;
    }
    if (out) *out = h;
    return true;
}

// BaseSnapshot is one host-RAM snapshot: encoded header, the token ids the snapshot was captured
// at (server matches on them), the running state, the positional KV rows and the pooled indexer.
struct BaseSnapshot {
    std::vector<uint8_t> header;
    std::vector<int32_t> history;
    HostBytes running;
    HostBytes kv;
    HostBytes pooled;

    std::size_t ram_bytes() const {
        return header.size() + history.size() * sizeof(int32_t) + running.size() + kv.size() + pooled.size();
    }
};

inline uint32_t base_snapshot_payload_crc(const BaseSnapshot& s) {
    uint32_t crc = 0;
    crc = base_detail::crc32c_update(crc, s.history.data(), s.history.size() * sizeof(int32_t));
    crc = base_detail::crc32c_update(crc, s.running.data(), s.running.size());
    crc = base_detail::crc32c_update(crc, s.kv.data(), s.kv.size());
    crc = base_detail::crc32c_update(crc, s.pooled.data(), s.pooled.size());
    return crc;
}

// Cheap snapshot structure check: encoded header CRC, geometry and declared payload sizes. The
// payload CRC32C is checked by validate_base_snapshot (or concurrently by the opt-in coalesced
// restore), so a corrupt snapshot is still rejected whole and the caller falls back to cold prefill.
inline bool validate_base_snapshot_structure(const BaseSnapshot& s, BaseSnapshotHeader* hdr_out = nullptr,
                                             std::string* why = nullptr) {
    BaseSnapshotHeader h;
    if (!decode_base_snapshot_header(s.header.data(), s.header.size(), &h, why)) return false;
    if (h.pos <= 0 || h.pos > h.max_ctx || h.max_ctx <= 0 || h.tp <= 0) {
        if (why) *why = "bad geometry";
        return false;
    }
    if (s.history.size() != static_cast<std::size_t>(h.pos)) {
        if (why) *why = "history size mismatch";
        return false;
    }
    if (s.running.size() != h.running_bytes || s.kv.size() != h.kv_bytes ||
        s.pooled.size() != h.pooled_bytes) {
        if (why) *why = "payload size mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
}

// validate_base_snapshot checks the snapshot structure and the payload CRC32C. A corrupt snapshot
// is rejected whole; the caller falls back to a cold prefill.
inline bool validate_base_snapshot(const BaseSnapshot& s, BaseSnapshotHeader* hdr_out = nullptr,
                                   std::string* why = nullptr, const uint32_t* payload_crc = nullptr) {
    BaseSnapshotHeader h;
    if (!validate_base_snapshot_structure(s, &h, why)) return false;
    const uint32_t got_crc = payload_crc ? *payload_crc : base_snapshot_payload_crc(s);
    if (got_crc != h.payload_crc32c) {
        if (why) *why = "payload crc mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
}

// Delta-edge snapshots (#813). An edge stores only the state added after its parent position:
// delta token ids [from_pos, to_pos), the running state at to_pos, KV rows/scales for
// [from_pos, to_pos) and the QSA pooled indexer blocks completed in that range. The parent is a
// full base snapshot or another delta edge; restore is allowed only on top of the exact restored
// parent (matching identity and position).
struct DeltaSnapshotHeader {
    static constexpr uint32_t kMagic = 0x314E5344u;   // "DSN1"
    static constexpr uint32_t kVersion = 1;
    static constexpr std::size_t kEncodedBytes = 80;

    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    int32_t from_pos = 0;
    int32_t to_pos = 0;
    int32_t max_ctx = 0;
    int32_t tp = 1;
    int32_t kv_q8 = 0;
    int32_t kv_layers = 0;
    int32_t idx_layers = 0;
    int32_t idx_pool_fp8 = 0;
    int32_t kpool = 0;
    uint64_t running_bytes = 0;
    uint64_t kv_bytes = 0;       // delta KV rows/scales (+ q4v sinks) only
    uint64_t pooled_bytes = 0;   // delta QSA pooled blocks only
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
};

inline std::array<uint8_t, DeltaSnapshotHeader::kEncodedBytes> encode_delta_snapshot_header(
        const DeltaSnapshotHeader& h) {
    std::array<uint8_t, DeltaSnapshotHeader::kEncodedBytes> out{};
    auto* d = out.data();
    base_detail::put_u32(d + 0, h.magic);
    base_detail::put_u32(d + 4, h.version);
    base_detail::put_u32(d + 8, static_cast<uint32_t>(h.from_pos));
    base_detail::put_u32(d + 12, static_cast<uint32_t>(h.to_pos));
    base_detail::put_u32(d + 16, static_cast<uint32_t>(h.max_ctx));
    base_detail::put_u32(d + 20, static_cast<uint32_t>(h.tp));
    base_detail::put_u32(d + 24, static_cast<uint32_t>(h.kv_q8));
    base_detail::put_u32(d + 28, static_cast<uint32_t>(h.kv_layers));
    base_detail::put_u32(d + 32, static_cast<uint32_t>(h.idx_layers));
    base_detail::put_u32(d + 36, static_cast<uint32_t>(h.idx_pool_fp8));
    base_detail::put_u32(d + 40, static_cast<uint32_t>(h.kpool));
    base_detail::put_u32(d + 44, 0);   // reserved
    base_detail::put_u64(d + 48, h.running_bytes);
    base_detail::put_u64(d + 56, h.kv_bytes);
    base_detail::put_u64(d + 64, h.pooled_bytes);
    base_detail::put_u32(d + 72, h.payload_crc32c);
    base_detail::put_u32(d + 76, 0);
    const uint32_t hc =
        base_detail::crc32c_update(0, d, DeltaSnapshotHeader::kEncodedBytes - 4);
    base_detail::put_u32(d + 76, hc);
    return out;
}

inline bool decode_delta_snapshot_header(const uint8_t* data, std::size_t n,
                                         DeltaSnapshotHeader* out, std::string* why = nullptr) {
    if (n != DeltaSnapshotHeader::kEncodedBytes) {
        if (why) *why = "bad delta header size";
        return false;
    }
    const uint32_t want_crc = base_detail::get_u32(data + DeltaSnapshotHeader::kEncodedBytes - 4);
    std::array<uint8_t, DeltaSnapshotHeader::kEncodedBytes> copy{};
    std::memcpy(copy.data(), data, DeltaSnapshotHeader::kEncodedBytes);
    base_detail::put_u32(copy.data() + DeltaSnapshotHeader::kEncodedBytes - 4, 0);
    const uint32_t got_crc =
        base_detail::crc32c_update(0, copy.data(), DeltaSnapshotHeader::kEncodedBytes - 4);
    if (want_crc != got_crc) {
        if (why) *why = "delta header crc mismatch";
        return false;
    }
    DeltaSnapshotHeader h;
    h.magic = base_detail::get_u32(data + 0);
    h.version = base_detail::get_u32(data + 4);
    h.from_pos = static_cast<int32_t>(base_detail::get_u32(data + 8));
    h.to_pos = static_cast<int32_t>(base_detail::get_u32(data + 12));
    h.max_ctx = static_cast<int32_t>(base_detail::get_u32(data + 16));
    h.tp = static_cast<int32_t>(base_detail::get_u32(data + 20));
    h.kv_q8 = static_cast<int32_t>(base_detail::get_u32(data + 24));
    h.kv_layers = static_cast<int32_t>(base_detail::get_u32(data + 28));
    h.idx_layers = static_cast<int32_t>(base_detail::get_u32(data + 32));
    h.idx_pool_fp8 = static_cast<int32_t>(base_detail::get_u32(data + 36));
    h.kpool = static_cast<int32_t>(base_detail::get_u32(data + 40));
    h.running_bytes = base_detail::get_u64(data + 48);
    h.kv_bytes = base_detail::get_u64(data + 56);
    h.pooled_bytes = base_detail::get_u64(data + 64);
    h.payload_crc32c = base_detail::get_u32(data + 72);
    h.header_crc32c = want_crc;
    if (h.magic != DeltaSnapshotHeader::kMagic || h.version != DeltaSnapshotHeader::kVersion) {
        if (why) *why = "bad delta magic/version";
        return false;
    }
    if (!base_idx_pool_tag_valid(h.idx_pool_fp8)) {
        if (why) *why = "bad delta indexer pool tag";
        return false;
    }
    if (h.from_pos < 0 || h.to_pos <= h.from_pos || h.max_ctx <= 0 || h.to_pos > h.max_ctx ||
        h.tp <= 0 || h.kpool <= 0) {
        if (why) *why = "bad delta geometry";
        return false;
    }
    if (h.running_bytes > (1ull << 34) || h.kv_bytes > (1ull << 34) ||
        h.pooled_bytes > (1ull << 34)) {
        if (why) *why = "delta payload too large";
        return false;
    }
    if (out) *out = h;
    return true;
}

struct DeltaSnapshot {
    std::vector<uint8_t> header;     // encoded DeltaSnapshotHeader (80 bytes)
    std::array<uint8_t, 32> parent_key{};   // identity digest of the exact parent state
    std::vector<int32_t> tokens;     // delta token ids [from_pos, to_pos)
    HostBytes running;               // full running state at to_pos
    HostBytes kv;                    // delta KV rows/scales (+ q4v sinks)
    HostBytes pooled;                // delta pooled indexer blocks

    std::size_t ram_bytes() const {
        return header.size() + tokens.size() * sizeof(int32_t) + running.size() + kv.size() +
               pooled.size();
    }
};

inline uint32_t delta_snapshot_payload_crc(const DeltaSnapshot& s) {
    uint32_t crc = 0;
    crc = base_detail::crc32c_update(crc, s.tokens.data(), s.tokens.size() * sizeof(int32_t));
    crc = base_detail::crc32c_update(crc, s.running.data(), s.running.size());
    crc = base_detail::crc32c_update(crc, s.kv.data(), s.kv.size());
    crc = base_detail::crc32c_update(crc, s.pooled.data(), s.pooled.size());
    return crc;
}

struct Crc32cSlice {
    const uint8_t* data = nullptr;
    std::size_t len = 0;
};

// Deterministic CRC32C over a concatenation of memory slices. With parallel=true the slices are
// split into bounded contiguous tasks (at least 16 MiB each, at most 4 threads) whose CRCs are
// computed concurrently and combined in the original slice order via crc32c_combine. The result
// is bit-identical to the sequential pass; no slice bytes are copied.
inline uint32_t crc32c_slices(const std::vector<Crc32cSlice>& slices, bool parallel = false,
                              int max_threads = 4) {
    std::vector<Crc32cSlice> tasks;
    std::size_t total = 0;
    for (const auto& s : slices) {
        if (s.data == nullptr || s.len == 0) continue;
        total += s.len;
    }
    if (total == 0) return 0;
    constexpr std::size_t kMinChunk = 16u * 1024u * 1024u;
    const int threads = std::max(1, std::min(max_threads, 4));
    if (!parallel || total < 2u * kMinChunk || threads <= 1) {
        uint32_t crc = 0;
        for (const auto& s : slices)
            if (s.data != nullptr && s.len != 0)
                crc = base_detail::crc32c_update(crc, s.data, s.len);
        return crc;
    }
    const std::size_t target_chunk =
        std::max(kMinChunk, (total + static_cast<std::size_t>(threads) - 1) /
                                static_cast<std::size_t>(threads));
    for (const auto& s : slices) {
        if (s.data == nullptr || s.len == 0) continue;
        std::size_t off = 0;
        while (off < s.len) {
            const std::size_t take = std::min(s.len - off, target_chunk);
            tasks.push_back(Crc32cSlice{s.data + off, take});
            off += take;
        }
    }
    if (tasks.size() <= 1) {
        uint32_t crc = 0;
        for (const auto& t : tasks) crc = base_detail::crc32c_update(crc, t.data, t.len);
        return crc;
    }
    std::vector<uint32_t> task_crc(tasks.size(), 0);
    const int nthreads =
        static_cast<int>(std::min<std::size_t>(tasks.size(), static_cast<std::size_t>(threads)));
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&]() {
            for (;;) {
                const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                task_crc[i] = base_detail::crc32c_update(0, tasks[i].data, tasks[i].len);
            }
        });
    }
    for (auto& w : workers) w.join();
    uint32_t crc = 0;
    for (std::size_t i = 0; i < tasks.size(); ++i)
        crc = base_detail::crc32c_combine(crc, task_crc[i], tasks[i].len);
    return crc;
}

// Parallel form of delta_snapshot_payload_crc (same slice order/combine as the fast save path).
// Bit-identical to the sequential pass; used by the opt-in delta restore fast path before any
// device write.
inline uint32_t delta_snapshot_payload_crc_fast(const DeltaSnapshot& s) {
    const std::vector<Crc32cSlice> slices{
        {reinterpret_cast<const uint8_t*>(s.tokens.data()), s.tokens.size() * sizeof(int32_t)},
        {s.running.data(), s.running.size()},
        {s.kv.data(), s.kv.size()},
        {s.pooled.data(), s.pooled.size()},
    };
    return crc32c_slices(slices, true, 4);
}

inline bool validate_delta_snapshot_structure(const DeltaSnapshot& s,
                                              DeltaSnapshotHeader* hdr_out = nullptr,
                                              std::string* why = nullptr) {
    DeltaSnapshotHeader h;
    if (!decode_delta_snapshot_header(s.header.data(), s.header.size(), &h, why)) return false;
    if (s.tokens.size() != static_cast<std::size_t>(h.to_pos - h.from_pos)) {
        if (why) *why = "delta token count mismatch";
        return false;
    }
    if (s.running.size() != h.running_bytes || s.kv.size() != h.kv_bytes ||
        s.pooled.size() != h.pooled_bytes) {
        if (why) *why = "delta payload size mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
}

inline bool validate_delta_snapshot(const DeltaSnapshot& s, DeltaSnapshotHeader* hdr_out = nullptr,
                                    std::string* why = nullptr,
                                    const uint32_t* payload_crc = nullptr) {
    DeltaSnapshotHeader h;
    if (!validate_delta_snapshot_structure(s, &h, why)) return false;
    const uint32_t got_crc = payload_crc ? *payload_crc : delta_snapshot_payload_crc(s);
    if (got_crc != h.payload_crc32c) {
        if (why) *why = "delta payload crc mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
}

// Per-layer delta byte geometry, shared by engine save/restore and host tests.
// q4v keeps B70_KV_SINK_POS (=4) exact sink positions; they are part of every q4v delta.
inline std::size_t delta_kv_layer_bytes(int kv_mode, int kv_dim, int from_pos, int to_pos,
                                        bool include_sinks = true) {
    if (to_pos <= from_pos || kv_dim <= 0) return 0;
    constexpr std::size_t kSinkPos = 4;
    const std::size_t rows = static_cast<std::size_t>(to_pos - from_pos);
    const std::size_t row_k = static_cast<std::size_t>(kv_dim) *
                              (kv_mode == 0 ? sizeof(uint16_t) : sizeof(uint8_t));
    const std::size_t row_v = (kv_mode == 0) ? static_cast<std::size_t>(kv_dim) * sizeof(uint16_t)
                             : (kv_mode == 1) ? static_cast<std::size_t>(kv_dim) * sizeof(uint8_t)
                                              : static_cast<std::size_t>(kv_dim / 2);
    const std::size_t scales = kv_mode != 0
        ? 2u * rows * static_cast<std::size_t>(kv_dim / 32) * sizeof(uint16_t)
        : 0u;
    const std::size_t sinks =
        (kv_mode == 2 && include_sinks)
            ? 2u * kSinkPos * static_cast<std::size_t>(kv_dim) * sizeof(uint16_t)
            : 0u;
    return rows * (row_k + row_v) + scales + sinks;
}

inline std::size_t delta_pooled_layer_bytes(int32_t pool_tag, int idx_dim, int kpool,
                                            int from_pos, int to_pos) {
    if (to_pos <= from_pos || kpool <= 0) return 0;
    const int nb_from = from_pos / kpool;
    const int nb_to = to_pos / kpool;
    if (nb_to <= nb_from) return 0;
    return static_cast<std::size_t>(nb_to - nb_from) *
           base_idx_pool_bytes_per_block(pool_tag, idx_dim);
}

inline std::string base_detail_hex32(const std::array<uint8_t, 32>& v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[2 * i] = kHex[v[i] >> 4];
        out[2 * i + 1] = kHex[v[i] & 0x0fu];
    }
    return out;
}

inline bool base_detail_parse_hex32(const std::string& s, std::array<uint8_t, 32>* out) {
    if (s.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::array<uint8_t, 32> v{};
    for (std::size_t i = 0; i < v.size(); ++i) {
        const int hi = nib(s[2 * i]);
        const int lo = nib(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        v[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    if (out) *out = v;
    return true;
}

inline std::string delta_snapshot_key_hex(const std::array<uint8_t, 32>& parent_key,
                                          const DeltaSnapshotHeader& h,
                                          const std::vector<int32_t>& delta_tokens) {
    std::vector<uint8_t> buf;
    static constexpr char kDomain[] = "b70-delta-edge-key-v1";
    buf.insert(buf.end(), kDomain, kDomain + sizeof(kDomain) - 1);
    buf.insert(buf.end(), parent_key.begin(), parent_key.end());
    auto put32 = [&](uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v));
        buf.push_back(static_cast<uint8_t>(v >> 8));
        buf.push_back(static_cast<uint8_t>(v >> 16));
        buf.push_back(static_cast<uint8_t>(v >> 24));
    };
    put32(DeltaSnapshotHeader::kVersion);
    put32(static_cast<uint32_t>(h.from_pos));
    put32(static_cast<uint32_t>(h.to_pos));
    put32(static_cast<uint32_t>(h.max_ctx));
    put32(static_cast<uint32_t>(h.tp));
    put32(static_cast<uint32_t>(h.kv_q8));
    put32(static_cast<uint32_t>(h.kv_layers));
    put32(static_cast<uint32_t>(h.idx_layers));
    put32(static_cast<uint32_t>(h.idx_pool_fp8));
    put32(static_cast<uint32_t>(h.kpool));
    put32(static_cast<uint32_t>(delta_tokens.size()));
    buf.resize(buf.size() + delta_tokens.size() * sizeof(int32_t));
    if (!delta_tokens.empty())
        std::memcpy(buf.data() + buf.size() - delta_tokens.size() * sizeof(int32_t),
                    delta_tokens.data(), delta_tokens.size() * sizeof(int32_t));
    return sha256_hex(buf.data(), buf.size());
}

// Active restored snapshot lineage used by fail-closed delta restore. An edge may be applied
// only when the engine's active parent state has the exact parent key and position.
struct DeltaParentState {
    bool valid = false;
    std::array<uint8_t, 32> key{};
    int32_t pos = 0;
};

inline bool delta_restore_parent_ok(const DeltaParentState& parent,
                                    const DeltaSnapshotHeader& h,
                                    const std::array<uint8_t, 32>& expected_parent_key) {
    return parent.valid && parent.pos == h.from_pos && parent.key == expected_parent_key;
}

// AEB1 file container (#761). Layout (little-endian, little-endian token ids in history):
//   0   u32 magic 0x31424541 ("AEB1")     16  [32] sha256 base/edge key
//   4   u32 version (1 full, 2 delta)     48  [32] sha256 engine fingerprint string
//   8   u32 header_bytes (512)            80  u32 token_count (= inner pos; delta = to_pos)
//   12  u32 flags (0)                     84  u32 kind (v1=0 full, v2=1 delta)
//                                         88  u64 created_unix
//                                         96  u64 payload_bytes
//                                         104 u32 payload_crc32c
//                                         108 u32 header_crc32c (over header with this field zero)
//                                         112 u32 inner_header_bytes (80)
//                                         116 u32 reserved
//                                         120 u64 reserved
//                                         128 [80] embedded BaseSnapshotHeader (v1) or DeltaSnapshotHeader (v2)
//   v2 delta:                            208 [32] parent identity hash
//                                         240 u32 from_pos
//                                         244 u32 to_pos
//                                         248..511 zero padding
// v1 full files remain byte-identical and are still read by read_base_snapshot_aeb1.
struct Aeb1Header {
    static constexpr uint32_t kMagic = 0x31424541u;   // "AEB1"
    static constexpr uint32_t kVersion = 1;
    static constexpr uint32_t kVersionDelta = 2;
    static constexpr uint32_t kKindFull = 0;
    static constexpr uint32_t kKindDelta = 1;
    static constexpr std::size_t kBytes = 512;
    static constexpr std::size_t kPayloadOff = 512;

    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    uint32_t header_bytes = static_cast<uint32_t>(kBytes);
    uint32_t flags = 0;
    std::array<uint8_t, 32> base_key{};
    std::array<uint8_t, 32> fingerprint{};
    uint32_t token_count = 0;
    uint32_t kind = kKindFull;
    uint64_t created_unix = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
    uint32_t inner_header_bytes = static_cast<uint32_t>(BaseSnapshotHeader::kEncodedBytes);
    std::array<uint8_t, BaseSnapshotHeader::kEncodedBytes> inner{};
    std::array<uint8_t, 32> parent_key{};
    uint32_t from_pos = 0;
    uint32_t to_pos = 0;
};

inline std::array<uint8_t, Aeb1Header::kBytes> encode_aeb1_header(const Aeb1Header& h) {
    std::array<uint8_t, Aeb1Header::kBytes> out{};
    auto* d = out.data();
    base_detail::put_u32(d + 0, h.magic);
    base_detail::put_u32(d + 4, h.version);
    base_detail::put_u32(d + 8, h.header_bytes);
    base_detail::put_u32(d + 12, h.flags);
    std::memcpy(d + 16, h.base_key.data(), h.base_key.size());
    std::memcpy(d + 48, h.fingerprint.data(), h.fingerprint.size());
    base_detail::put_u32(d + 80, h.token_count);
    base_detail::put_u32(d + 84, h.version == Aeb1Header::kVersion ? 0u : h.kind);
    base_detail::put_u64(d + 88, h.created_unix);
    base_detail::put_u64(d + 96, h.payload_bytes);
    base_detail::put_u32(d + 104, h.payload_crc32c);
    base_detail::put_u32(d + 108, 0);
    base_detail::put_u32(d + 112, h.inner_header_bytes);
    base_detail::put_u32(d + 116, 0);
    base_detail::put_u64(d + 120, 0);
    std::memcpy(d + 128, h.inner.data(), h.inner.size());
    if (h.version == Aeb1Header::kVersionDelta) {
        std::memcpy(d + 208, h.parent_key.data(), h.parent_key.size());
        base_detail::put_u32(d + 240, h.from_pos);
        base_detail::put_u32(d + 244, h.to_pos);
    }
    const uint32_t hc = base_detail::crc32c_update(0, d, Aeb1Header::kBytes);
    base_detail::put_u32(d + 108, hc);
    return out;
}

inline bool decode_aeb1_header(const uint8_t* data, std::size_t n, Aeb1Header* out,
                               std::string* why = nullptr) {
    if (n != Aeb1Header::kBytes) {
        if (why) *why = "bad aeb1 header size";
        return false;
    }
    const uint32_t want_crc = base_detail::get_u32(data + 108);
    std::array<uint8_t, Aeb1Header::kBytes> copy{};
    std::memcpy(copy.data(), data, Aeb1Header::kBytes);
    base_detail::put_u32(copy.data() + 108, 0);
    const uint32_t got_crc = base_detail::crc32c_update(0, copy.data(), Aeb1Header::kBytes);
    if (want_crc != got_crc) {
        if (why) *why = "aeb1 header crc mismatch";
        return false;
    }
    Aeb1Header h;
    h.magic = base_detail::get_u32(data + 0);
    h.version = base_detail::get_u32(data + 4);
    h.header_bytes = base_detail::get_u32(data + 8);
    h.flags = base_detail::get_u32(data + 12);
    std::memcpy(h.base_key.data(), data + 16, h.base_key.size());
    std::memcpy(h.fingerprint.data(), data + 48, h.fingerprint.size());
    h.token_count = base_detail::get_u32(data + 80);
    h.kind = base_detail::get_u32(data + 84);
    h.created_unix = base_detail::get_u64(data + 88);
    h.payload_bytes = base_detail::get_u64(data + 96);
    h.payload_crc32c = base_detail::get_u32(data + 104);
    h.header_crc32c = want_crc;
    h.inner_header_bytes = base_detail::get_u32(data + 112);
    std::memcpy(h.inner.data(), data + 128, h.inner.size());
    if (h.magic != Aeb1Header::kMagic || h.header_bytes != Aeb1Header::kBytes ||
        h.inner_header_bytes != BaseSnapshotHeader::kEncodedBytes) {
        if (why) *why = "bad aeb1 magic/version/header";
        return false;
    }
    if (h.version == Aeb1Header::kVersion) {
        if (h.kind != Aeb1Header::kKindFull) {
            if (why) *why = "bad aeb1 v1 kind";
            return false;
        }
        h.parent_key = {};
        h.from_pos = 0;
        h.to_pos = 0;
    } else if (h.version == Aeb1Header::kVersionDelta) {
        if (h.kind != Aeb1Header::kKindDelta) {
            if (why) *why = "bad aeb1 v2 kind";
            return false;
        }
        std::memcpy(h.parent_key.data(), data + 208, h.parent_key.size());
        h.from_pos = base_detail::get_u32(data + 240);
        h.to_pos = base_detail::get_u32(data + 244);
    } else {
        if (why) *why = "bad aeb1 magic/version/header";
        return false;
    }
    if (out) *out = h;
    return true;
}

namespace base_detail {
inline bool validate_aeb1_header_fields(const Aeb1Header& ah, uint64_t file_size,
                                        BaseSnapshotHeader* ih_out, std::string* why = nullptr) {
    if (ah.version != Aeb1Header::kVersion || ah.kind != Aeb1Header::kKindFull) {
        if (why) *why = "not a full AEB1 file";
        return false;
    }
    BaseSnapshotHeader ih;
    if (!decode_base_snapshot_header(ah.inner.data(), ah.inner.size(), &ih, why)) return false;
    if (ih.pos <= 0 || ih.max_ctx <= 0 || ih.tp <= 0) {
        if (why) *why = "bad geometry";
        return false;
    }
    const uint64_t hist_bytes = static_cast<uint64_t>(ih.pos) * sizeof(int32_t);
    const uint64_t payload = hist_bytes + ih.running_bytes + ih.kv_bytes + ih.pooled_bytes;
    if (ah.token_count != static_cast<uint32_t>(ih.pos) || ah.payload_bytes != payload ||
        ah.payload_crc32c != ih.payload_crc32c || file_size != Aeb1Header::kBytes + payload) {
        if (why) *why = "size/crc header mismatch";
        return false;
    }
    if (ih.running_bytes > (1ull << 34) || ih.kv_bytes > (1ull << 34) || ih.pooled_bytes > (1ull << 34) ||
        ih.pos > (1 << 26)) {
        if (why) *why = "payload too large";
        return false;
    }
    if (ih_out) *ih_out = ih;
    return true;
}

inline bool write_all_fd(int fd, const void* data, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

inline void fsync_parent_dir(const std::string& path) {
    const auto pos = path.find_last_of('/');
    const std::string dir = pos == std::string::npos ? std::string(".")
                            : pos == 0 ? std::string("/") : path.substr(0, pos);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

inline bool read_aeb1_file_header(const std::string& path, uint64_t* file_size,
                                  std::array<uint8_t, Aeb1Header::kBytes>* raw,
                                  std::string* why = nullptr) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        if (why) *why = "open failed";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < static_cast<off_t>(Aeb1Header::kBytes)) {
        ::close(fd);
        if (why) *why = "bad file";
        return false;
    }
    *file_size = static_cast<uint64_t>(st.st_size);
    raw->fill(0);
    std::size_t got = 0;
    while (got < raw->size()) {
        const ssize_t r = ::read(fd, raw->data() + got, raw->size() - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            if (why) *why = "header read failed";
            return false;
        }
        if (r == 0) break;
        got += static_cast<std::size_t>(r);
    }
    ::close(fd);
    if (got != raw->size()) {
        if (why) *why = "short header";
        return false;
    }
    return true;
}

inline bool read_aeb1_header_file(const std::string& path, Aeb1Header* ah_out, uint64_t* file_size_out,
                                  BaseSnapshotHeader* ih_out, std::string* why = nullptr) {
    uint64_t file_size = 0;
    std::array<uint8_t, Aeb1Header::kBytes> raw{};
    if (!read_aeb1_file_header(path, &file_size, &raw, why)) return false;
    Aeb1Header ah;
    if (!decode_aeb1_header(raw.data(), raw.size(), &ah, why)) return false;
    if (!validate_aeb1_header_fields(ah, file_size, ih_out, why)) return false;
    if (ah_out) *ah_out = ah;
    if (file_size_out) *file_size_out = file_size;
    return true;
}
} // namespace base_detail

// Validates one in-memory base snapshot and reserves the payload/header metadata for an AEB1 write.
inline bool prepare_base_snapshot_aeb1(const std::string& path, const BaseSnapshot& s,
                                       BaseSnapshotHeader* ih_out, uint64_t* payload_out,
                                       std::string* why = nullptr) {
    BaseSnapshotHeader ih;
    if (!validate_base_snapshot(s, &ih, why)) return false;
    if (path.empty() || path.find('\n') != std::string::npos || path.find('\r') != std::string::npos) {
        if (why) *why = "bad path";
        return false;
    }
    const uint64_t payload_bytes = static_cast<uint64_t>(s.history.size()) * sizeof(int32_t) +
                                   s.running.size() + s.kv.size() + s.pooled.size();
    if (payload_bytes != ih.running_bytes + ih.kv_bytes + ih.pooled_bytes +
                              static_cast<uint64_t>(ih.pos) * sizeof(int32_t)) {
        if (why) *why = "payload size mismatch";
        return false;
    }
    if (ih_out) *ih_out = ih;
    if (payload_out) *payload_out = payload_bytes;
    return true;
}

namespace base_detail {
inline bool write_base_snapshot_aeb1_prepared(const std::string& path, const BaseSnapshot& s,
                                              const std::array<uint8_t, 32>& base_key,
                                              const std::array<uint8_t, 32>& fingerprint,
                                              const BaseSnapshotHeader& ih, uint64_t payload_bytes,
                                              std::string* why = nullptr) {
    Aeb1Header h;
    h.base_key = base_key;
    h.fingerprint = fingerprint;
    h.token_count = static_cast<uint32_t>(ih.pos);
    h.created_unix = static_cast<uint64_t>(::time(nullptr));
    h.payload_bytes = payload_bytes;
    h.payload_crc32c = ih.payload_crc32c;
    h.inner = encode_base_snapshot_header(ih);
    const auto header = encode_aeb1_header(h);

    static std::atomic<uint64_t> seq{0};
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (why) *why = "open temp failed";
        return false;
    }
    (void)::fchmod(fd, 0600);
    bool ok = write_all_fd(fd, header.data(), header.size()) &&
              write_all_fd(fd, s.history.data(), s.history.size() * sizeof(int32_t)) &&
              write_all_fd(fd, s.running.data(), s.running.size()) &&
              write_all_fd(fd, s.kv.data(), s.kv.size()) &&
              write_all_fd(fd, s.pooled.data(), s.pooled.size()) &&
              ::fsync(fd) == 0;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp.c_str());
        if (why) *why = "write failed";
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        if (why) *why = "rename failed";
        return false;
    }
    fsync_parent_dir(path);
    return true;
}

inline bool aeb1_header_matches_expected(const Aeb1Header& disk, const BaseSnapshotHeader& ih,
                                         uint64_t payload_bytes,
                                         const std::array<uint8_t, 32>& base_key,
                                         const std::array<uint8_t, 32>& fingerprint,
                                         std::string* why = nullptr) {
    const auto expected_inner = encode_base_snapshot_header(ih);
    if (disk.magic != Aeb1Header::kMagic || disk.version != Aeb1Header::kVersion ||
        disk.kind != Aeb1Header::kKindFull || disk.header_bytes != Aeb1Header::kBytes ||
        disk.flags != 0 || disk.base_key != base_key || disk.fingerprint != fingerprint ||
        disk.token_count != static_cast<uint32_t>(ih.pos) || disk.payload_bytes != payload_bytes ||
        disk.payload_crc32c != ih.payload_crc32c ||
        disk.inner_header_bytes != BaseSnapshotHeader::kEncodedBytes ||
        disk.inner != expected_inner) {
        if (why) *why = "header identity differs";
        return false;
    }
    return true;
}
} // namespace base_detail

// Atomically writes one base snapshot as AEB1: temp file 0600 in the destination directory, fsync,
// rename and parent-directory fsync. `base_key` and `fingerprint` are the 32-byte digests the server
// computed; no prompt text is added to the header.
inline bool write_base_snapshot_aeb1(const std::string& path, const BaseSnapshot& s,
                                     const std::array<uint8_t, 32>& base_key,
                                     const std::array<uint8_t, 32>& fingerprint,
                                     std::string* why = nullptr) {
    BaseSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_base_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    return base_detail::write_base_snapshot_aeb1_prepared(path, s, base_key, fingerprint, ih,
                                                         payload_bytes, why);
}

namespace base_detail {
struct PayloadSegments {
    uint8_t* ptr[4];
    std::size_t len[4];
    int count = 0;
    void add(uint8_t* p, std::size_t n) {
        if (n == 0) return;
        ptr[count] = p;
        len[count] = n;
        ++count;
    }
    // Copies bytes starting at payload offset `off` into the segment stream. The caller feeds
    // contiguous offsets in increasing order, but a buffered fallback restarts at 0 and overwrites.
    void copy_from(uint64_t off, const uint8_t* src, std::size_t n) const {
        while (n > 0) {
            uint64_t base = 0;
            int seg = -1;
            for (int i = 0; i < count; ++i) {
                if (off < base + len[i]) {
                    seg = i;
                    break;
                }
                base += len[i];
            }
            if (seg < 0) return;
            const uint64_t within = off - base;
            const std::size_t take = static_cast<std::size_t>(
                std::min<uint64_t>(n, static_cast<uint64_t>(len[seg]) - within));
            std::memcpy(ptr[seg] + within, src, take);
            off += take;
            src += take;
            n -= take;
        }
    }
};

inline bool read_payload_file(const std::string& path, uint64_t file_size, const PayloadSegments& segs,
                              uint32_t* payload_crc_out, std::string* why) {
    const uint64_t payload_off = Aeb1Header::kPayloadOff;
    auto feed = [&](uint64_t file_off, const uint8_t* buf, std::size_t n, uint32_t* crc) {
        if (file_off + n <= payload_off) return;
        const uint64_t from = std::max<uint64_t>(file_off, payload_off);
        const uint64_t to = std::min<uint64_t>(file_off + n, file_size);
        if (to > from) {
            const auto part = static_cast<std::size_t>(to - from);
            const uint8_t* src = buf + (from - file_off);
            // CRC is computed on the fly over the payload copy, saving a second 300 MiB pass.
            *crc = crc32c_update(*crc, src, part);
            segs.copy_from(from - payload_off, src, part);
        }
    };

    // Prefer O_DIRECT with a 1 MiB aligned bounce buffer; fall back to buffered on any direct I/O
    // refusal (filesystems that do not support it, unaligned odd sizes, etc.).
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
        constexpr std::size_t kChunk = 1u << 20;
        void* bounce_raw = nullptr;
        bool ok = ::posix_memalign(&bounce_raw, 4096, kChunk) == 0;
        auto* bounce = static_cast<uint8_t*>(bounce_raw);
        uint32_t crc = 0;
        if (ok) {
            uint64_t off = 0;
            while (off < file_size) {
                const ssize_t r = ::pread(fd, bounce, kChunk, static_cast<off_t>(off));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (r == 0) {
                    ok = false;
                    break;
                }
                feed(off, bounce, static_cast<std::size_t>(r), &crc);
                off += static_cast<uint64_t>(r);
            }
            if (off != file_size) ok = false;
        }
        ::free(bounce_raw);
        ::close(fd);
        if (ok) {
            if (payload_crc_out) *payload_crc_out = crc;
            return true;
        }
    }

    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (why) *why = "open failed";
        return false;
    }
    std::vector<uint8_t> buf(1u << 20);
    uint64_t off = 0;
    uint32_t crc = 0;
    bool ok = true;
    while (off < file_size) {
        const ssize_t r = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (r == 0) break;
        feed(off, buf.data(), static_cast<std::size_t>(r), &crc);
        off += static_cast<uint64_t>(r);
    }
    ::close(fd);
    if (!ok || off != file_size) {
        if (why) *why = "short read";
        return false;
    }
    if (payload_crc_out) *payload_crc_out = crc;
    return true;
}
} // namespace base_detail

// Reads and validates one AEB1 file: header CRC, embedded snapshot header/geometry, payload size,
// payload CRC32C and exact file length. Corrupt/truncated/incompatible files are rejected whole.
inline bool read_base_snapshot_aeb1(const std::string& path, BaseSnapshot* out,
                                    Aeb1Header* header_out = nullptr,
                                    std::string* why = nullptr) {
    if (!out) return false;
    Aeb1Header ah;
    BaseSnapshotHeader ih;
    uint64_t file_size = 0;
    if (!base_detail::read_aeb1_header_file(path, &ah, &file_size, &ih, why)) return false;
    BaseSnapshot s;
    s.header.assign(ah.inner.begin(), ah.inner.end());
    s.history.resize(static_cast<std::size_t>(ih.pos));
    s.running.resize(static_cast<std::size_t>(ih.running_bytes));
    s.kv.resize(static_cast<std::size_t>(ih.kv_bytes));
    s.pooled.resize(static_cast<std::size_t>(ih.pooled_bytes), 0);
    base_detail::PayloadSegments segs;
    segs.add(reinterpret_cast<uint8_t*>(s.history.data()), s.history.size() * sizeof(int32_t));
    segs.add(s.running.data(), s.running.size());
    segs.add(s.kv.data(), s.kv.size());
    segs.add(s.pooled.data(), s.pooled.size());
    uint32_t payload_crc = 0;
    if (!base_detail::read_payload_file(path, file_size, segs, &payload_crc, why)) return false;
    if (!validate_base_snapshot(s, &ih, why, &payload_crc)) return false;
    if (header_out) *header_out = ah;
    *out = std::move(s);
    return true;
}

// Optional policy for AEB1 unchanged-write detection (default-off; strict header identity).
// Default (`verify_payload_crc=false`) mirrors xe-serve #688 unchanged-disk-entry identity: a
// regular non-symlink file with the exact expected 512-byte header identity, exact file size and
// matching payload CRC field is treated as unchanged without re-reading the payload; corrupt
// payload bytes remain rejected whole by read_base_snapshot_aeb1/BR (fail-closed).
// With `verify_payload_crc=true` the helper also streams the existing payload and verifies its
// CRC32C before skipping, repairing corrupt files at the cost of a full read (measured slower than
// a rewrite for large snapshots on NVMe, see docs/benches.md).
// Applies to the AEB1 v1 full base container and the AEB1 v2 delta-edge container.
struct Aeb1SkipPolicy {
    bool verify_payload_crc = false;
};

// True when `path` is a regular non-symlink AEB1 full-base file whose validated header identity
// (key, fingerprint, embedded header, payload bytes/CRC32C) and exact size already match `s`.
// `created_unix` is provenance and not part of the identity. `policy.verify_payload_crc` adds a
// full payload CRC32C check.
inline bool base_snapshot_aeb1_matches(const std::string& path, const BaseSnapshot& s,
                                       const std::array<uint8_t, 32>& base_key,
                                       const std::array<uint8_t, 32>& fingerprint,
                                       std::string* why = nullptr, Aeb1SkipPolicy policy = {}) {
    BaseSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_base_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    Aeb1Header ah;
    uint64_t file_size = 0;
    if (!base_detail::read_aeb1_header_file(path, &ah, &file_size, nullptr, why)) return false;
    if (!base_detail::aeb1_header_matches_expected(ah, ih, payload_bytes, base_key, fingerprint, why))
        return false;
    if (policy.verify_payload_crc) {
        base_detail::PayloadSegments empty;
        uint32_t payload_crc = 0;
        if (!base_detail::read_payload_file(path, file_size, empty, &payload_crc, why)) return false;
        if (payload_crc != ih.payload_crc32c) {
            if (why) *why = "payload crc mismatch";
            return false;
        }
    }
    return true;
}

// Writes `s` as AEB1 only when an unchanged file is not already present at `path`. On a match the
// existing file is left untouched (no temp file, rename, fsync or rewrite) and `*skipped` is set
// true. On mismatch/corruption/symlink/missing file it falls back to the normal atomic write.
// Returns false (and leaves the path untouched) when the snapshot itself is invalid.
inline bool write_base_snapshot_aeb1_if_changed(const std::string& path, const BaseSnapshot& s,
                                                const std::array<uint8_t, 32>& base_key,
                                                const std::array<uint8_t, 32>& fingerprint,
                                                bool* skipped = nullptr, std::string* why = nullptr,
                                                Aeb1SkipPolicy policy = {}) {
    if (skipped) *skipped = false;
    BaseSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_base_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    Aeb1Header ah;
    uint64_t file_size = 0;
    if (base_detail::read_aeb1_header_file(path, &ah, &file_size, nullptr, nullptr) &&
        base_detail::aeb1_header_matches_expected(ah, ih, payload_bytes, base_key, fingerprint, nullptr)) {
        if (!policy.verify_payload_crc) {
            if (skipped) *skipped = true;
            return true;
        }
        base_detail::PayloadSegments empty;
        uint32_t payload_crc = 0;
        if (base_detail::read_payload_file(path, file_size, empty, &payload_crc, nullptr) &&
            payload_crc == ih.payload_crc32c) {
            if (skipped) *skipped = true;
            return true;
        }
    }
    return base_detail::write_base_snapshot_aeb1_prepared(path, s, base_key, fingerprint, ih,
                                                         payload_bytes, why);
}

// Validates one in-memory delta snapshot and reserves the payload/header metadata for an AEB1 v2
// write. Shared by the atomic writer and the unchanged-write skip helper.
inline bool prepare_delta_snapshot_aeb1(const std::string& path, const DeltaSnapshot& s,
                                        DeltaSnapshotHeader* ih_out, uint64_t* payload_out,
                                        std::string* why = nullptr) {
    DeltaSnapshotHeader ih;
    if (!validate_delta_snapshot(s, &ih, why)) return false;
    if (path.empty() || path.find('\n') != std::string::npos ||
        path.find('\r') != std::string::npos) {
        if (why) *why = "bad path";
        return false;
    }
    const uint64_t payload_bytes = static_cast<uint64_t>(s.tokens.size()) * sizeof(int32_t) +
                                   s.running.size() + s.kv.size() + s.pooled.size();
    if (payload_bytes != static_cast<uint64_t>(ih.to_pos - ih.from_pos) * sizeof(int32_t) +
                              ih.running_bytes + ih.kv_bytes + ih.pooled_bytes) {
        if (why) *why = "delta payload size mismatch";
        return false;
    }
    if (ih_out) *ih_out = ih;
    if (payload_out) *payload_out = payload_bytes;
    return true;
}

namespace base_detail {
inline bool aeb1_delta_header_matches_expected(const Aeb1Header& disk,
                                               const DeltaSnapshotHeader& ih,
                                               uint64_t payload_bytes,
                                               const std::array<uint8_t, 32>& key,
                                               const std::array<uint8_t, 32>& fingerprint,
                                               const std::array<uint8_t, 32>& parent_key,
                                               std::string* why = nullptr) {
    const auto expected_inner = encode_delta_snapshot_header(ih);
    if (disk.magic != Aeb1Header::kMagic || disk.version != Aeb1Header::kVersionDelta ||
        disk.kind != Aeb1Header::kKindDelta || disk.header_bytes != Aeb1Header::kBytes ||
        disk.flags != 0 || disk.base_key != key || disk.fingerprint != fingerprint ||
        disk.token_count != static_cast<uint32_t>(ih.to_pos) ||
        disk.payload_bytes != payload_bytes || disk.payload_crc32c != ih.payload_crc32c ||
        disk.inner_header_bytes != DeltaSnapshotHeader::kEncodedBytes ||
        disk.inner != expected_inner || disk.parent_key != parent_key ||
        static_cast<int32_t>(disk.from_pos) != ih.from_pos ||
        static_cast<int32_t>(disk.to_pos) != ih.to_pos) {
        if (why) *why = "delta header identity differs";
        return false;
    }
    return true;
}

inline bool write_delta_snapshot_aeb1_prepared(const std::string& path, const DeltaSnapshot& s,
                                              const std::array<uint8_t, 32>& key,
                                              const std::array<uint8_t, 32>& fingerprint,
                                              const DeltaSnapshotHeader& ih,
                                              uint64_t payload_bytes,
                                              std::string* why = nullptr) {
    Aeb1Header h;
    h.version = Aeb1Header::kVersionDelta;
    h.kind = Aeb1Header::kKindDelta;
    h.base_key = key;
    h.fingerprint = fingerprint;
    h.token_count = static_cast<uint32_t>(ih.to_pos);
    h.created_unix = static_cast<uint64_t>(::time(nullptr));
    h.payload_bytes = payload_bytes;
    h.payload_crc32c = ih.payload_crc32c;
    h.inner = encode_delta_snapshot_header(ih);
    h.parent_key = s.parent_key;
    h.from_pos = static_cast<uint32_t>(ih.from_pos);
    h.to_pos = static_cast<uint32_t>(ih.to_pos);
    const auto header = encode_aeb1_header(h);

    static std::atomic<uint64_t> seq{0};
    const std::string tmp = path + ".tmp." +
                            std::to_string(static_cast<long long>(::getpid())) + "." +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (why) *why = "open temp failed";
        return false;
    }
    (void)::fchmod(fd, 0600);
    bool ok = write_all_fd(fd, header.data(), header.size()) &&
              write_all_fd(fd, s.tokens.data(), s.tokens.size() * sizeof(int32_t)) &&
              write_all_fd(fd, s.running.data(), s.running.size()) &&
              write_all_fd(fd, s.kv.data(), s.kv.size()) &&
              write_all_fd(fd, s.pooled.data(), s.pooled.size()) &&
              ::fsync(fd) == 0;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp.c_str());
        if (why) *why = "write failed";
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        if (why) *why = "rename failed";
        return false;
    }
    fsync_parent_dir(path);
    return true;
}
} // namespace base_detail

// Writes one delta edge as AEB1 v2 (kind=delta, parent key, from/to positions, embedded DSN1
// header). Same atomic tmp+fsync+rename+fsync(dir), 0600, no prompt text in header/logs.
inline bool write_delta_snapshot_aeb1(const std::string& path, const DeltaSnapshot& s,
                                      const std::array<uint8_t, 32>& key,
                                      const std::array<uint8_t, 32>& fingerprint,
                                      std::string* why = nullptr) {
    DeltaSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_delta_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    return base_detail::write_delta_snapshot_aeb1_prepared(path, s, key, fingerprint, ih,
                                                           payload_bytes, why);
}

// True when `path` is a regular non-symlink AEB1 v2 delta-edge file whose validated header
// identity (key, fingerprint, embedded DSN1 header, parent key, from/to positions, payload
// bytes/CRC32C) and exact size already match `s`. `created_unix` is provenance and not identity.
// `policy.verify_payload_crc` adds a full payload CRC32C check.
inline bool delta_snapshot_aeb1_matches(const std::string& path, const DeltaSnapshot& s,
                                        const std::array<uint8_t, 32>& key,
                                        const std::array<uint8_t, 32>& fingerprint,
                                        std::string* why = nullptr, Aeb1SkipPolicy policy = {}) {
    DeltaSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_delta_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    uint64_t file_size = 0;
    std::array<uint8_t, Aeb1Header::kBytes> raw{};
    if (!base_detail::read_aeb1_file_header(path, &file_size, &raw, why)) return false;
    Aeb1Header ah;
    if (!decode_aeb1_header(raw.data(), raw.size(), &ah, why)) return false;
    if (file_size < Aeb1Header::kBytes || file_size - Aeb1Header::kBytes != payload_bytes) {
        if (why) *why = "delta file size differs";
        return false;
    }
    if (!base_detail::aeb1_delta_header_matches_expected(ah, ih, payload_bytes, key, fingerprint,
                                                         s.parent_key, why))
        return false;
    if (policy.verify_payload_crc) {
        base_detail::PayloadSegments empty;
        uint32_t payload_crc = 0;
        if (!base_detail::read_payload_file(path, file_size, empty, &payload_crc, why)) return false;
        if (payload_crc != ih.payload_crc32c) {
            if (why) *why = "delta payload crc mismatch";
            return false;
        }
    }
    return true;
}

// Writes `s` as an AEB1 v2 delta file only when an unchanged file is not already present at
// `path`. On a match the existing file is left untouched (no temp file, rename, fsync or rewrite)
// and `*skipped` is set true. On mismatch/corruption/symlink/missing file it falls back to the
// normal atomic write. Returns false (and leaves the path untouched) when the snapshot is invalid.
inline bool write_delta_snapshot_aeb1_if_changed(const std::string& path, const DeltaSnapshot& s,
                                                 const std::array<uint8_t, 32>& key,
                                                 const std::array<uint8_t, 32>& fingerprint,
                                                 bool* skipped = nullptr,
                                                 std::string* why = nullptr,
                                                 Aeb1SkipPolicy policy = {}) {
    if (skipped) *skipped = false;
    DeltaSnapshotHeader ih;
    uint64_t payload_bytes = 0;
    if (!prepare_delta_snapshot_aeb1(path, s, &ih, &payload_bytes, why)) return false;
    uint64_t file_size = 0;
    std::array<uint8_t, Aeb1Header::kBytes> raw{};
    if (base_detail::read_aeb1_file_header(path, &file_size, &raw, nullptr) &&
        file_size >= Aeb1Header::kBytes && file_size - Aeb1Header::kBytes == payload_bytes) {
        Aeb1Header ah;
        if (decode_aeb1_header(raw.data(), raw.size(), &ah, nullptr) &&
            base_detail::aeb1_delta_header_matches_expected(ah, ih, payload_bytes, key, fingerprint,
                                                            s.parent_key, nullptr)) {
            if (!policy.verify_payload_crc) {
                if (skipped) *skipped = true;
                return true;
            }
            base_detail::PayloadSegments empty;
            uint32_t payload_crc = 0;
            if (base_detail::read_payload_file(path, file_size, empty, &payload_crc, nullptr) &&
                payload_crc == ih.payload_crc32c) {
                if (skipped) *skipped = true;
                return true;
            }
        }
    }
    return base_detail::write_delta_snapshot_aeb1_prepared(path, s, key, fingerprint, ih,
                                                           payload_bytes, why);
}

// Reads and validates one delta AEB1 v2 file: header CRC, version/kind, embedded DSN1 header,
// header/embedded/payload consistency, exact file length and payload CRC32C. Old v1 full AEB1
// files are rejected here (read_base_snapshot_aeb1 remains the full-file reader).
inline bool read_delta_snapshot_aeb1(const std::string& path, DeltaSnapshot* out,
                                     Aeb1Header* header_out = nullptr,
                                     std::string* why = nullptr,
                                     bool lazy_alloc = false) {
    if (!out) return false;
    uint64_t file_size = 0;
    std::array<uint8_t, Aeb1Header::kBytes> raw{};
    if (!base_detail::read_aeb1_file_header(path, &file_size, &raw, why)) return false;
    Aeb1Header ah;
    if (!decode_aeb1_header(raw.data(), raw.size(), &ah, why)) return false;
    if (ah.version != Aeb1Header::kVersionDelta || ah.kind != Aeb1Header::kKindDelta) {
        if (why) *why = "not a delta AEB1 file";
        return false;
    }
    DeltaSnapshotHeader dh;
    if (!decode_delta_snapshot_header(ah.inner.data(), ah.inner.size(), &dh, why)) return false;
    if (static_cast<int32_t>(ah.from_pos) != dh.from_pos ||
        static_cast<int32_t>(ah.to_pos) != dh.to_pos ||
        ah.token_count != static_cast<uint32_t>(dh.to_pos)) {
        if (why) *why = "delta header positions mismatch";
        return false;
    }
    const uint64_t tokens_bytes =
        static_cast<uint64_t>(dh.to_pos - dh.from_pos) * sizeof(int32_t);
    const uint64_t payload = tokens_bytes + dh.running_bytes + dh.kv_bytes + dh.pooled_bytes;
    if (ah.payload_bytes != payload || ah.payload_crc32c != dh.payload_crc32c ||
        file_size != Aeb1Header::kBytes + payload) {
        if (why) *why = "delta size/crc header mismatch";
        return false;
    }
    if (dh.to_pos > (1 << 26)) {
        if (why) *why = "delta payload too large";
        return false;
    }
    DeltaSnapshot s;
    s.header.assign(ah.inner.begin(), ah.inner.end());
    s.parent_key = ah.parent_key;
    s.tokens.resize(static_cast<std::size_t>(dh.to_pos - dh.from_pos));
    if (lazy_alloc) {
        // Opt-in fast restore: read_payload_file overwrites every payload byte before the CRC is
        // validated, so skip the redundant zero pass and allow lazy/THP-backed mmap storage.
        s.running.resize_uninitialized(static_cast<std::size_t>(dh.running_bytes), true);
        s.kv.resize_uninitialized(static_cast<std::size_t>(dh.kv_bytes), true);
        s.pooled.resize_uninitialized(static_cast<std::size_t>(dh.pooled_bytes), true);
    } else {
        s.running.resize(static_cast<std::size_t>(dh.running_bytes));
        s.kv.resize(static_cast<std::size_t>(dh.kv_bytes));
        s.pooled.resize(static_cast<std::size_t>(dh.pooled_bytes), 0);
    }
    base_detail::PayloadSegments segs;
    segs.add(reinterpret_cast<uint8_t*>(s.tokens.data()), s.tokens.size() * sizeof(int32_t));
    segs.add(s.running.data(), s.running.size());
    segs.add(s.kv.data(), s.kv.size());
    segs.add(s.pooled.data(), s.pooled.size());
    uint32_t payload_crc = 0;
    if (!base_detail::read_payload_file(path, file_size, segs, &payload_crc, why)) return false;
    if (!validate_delta_snapshot(s, &dh, why, &payload_crc)) return false;
    if (header_out) *header_out = ah;
    *out = std::move(s);
    return true;
}

// BaseSnapshotStore mirrors CheckpointStore's LRU and byte-budget rules for the larger base
// snapshots. Unlike checkpoints there is no pinned root: every base rotates, the server owns the
// pin count and asks for drops explicitly; evicted ids are reported back so both sides agree.
namespace base_detail {
struct BaseSnapshotFileIdentity {
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    uint64_t mtime_ns = 0;
    bool operator==(const BaseSnapshotFileIdentity& o) const = default;
};

inline uint64_t stat_mtime_ns(const struct stat& st) {
    const uint64_t sec = static_cast<uint64_t>(st.st_mtim.tv_sec);
    const uint64_t nsec = static_cast<uint64_t>(st.st_mtim.tv_nsec);
    return sec * 1000000000ull + nsec;
}

inline bool stat_regular_file(const std::string& path, BaseSnapshotFileIdentity* out,
                              std::string* why = nullptr) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) {
        if (why) *why = "stat failed";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (why) *why = "not a regular file";
        return false;
    }
    if (out) {
        out->dev = static_cast<uint64_t>(st.st_dev);
        out->ino = static_cast<uint64_t>(st.st_ino);
        out->size = static_cast<uint64_t>(st.st_size);
        out->mtime_ns = stat_mtime_ns(st);
    }
    return true;
}

inline void put_u32_le(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
    b.push_back(static_cast<uint8_t>(v >> 16));
    b.push_back(static_cast<uint8_t>(v >> 24));
}
} // namespace base_detail

// System-base map key: SHA-256 over a canonical domain tag, the snapshot geometry
// (ctx/TP/KV tag/layer counts/indexer flags/kpool/pos) and the exact token ids. It is
// used only as a hash index; every lookup re-checks the full geometry and token bytes
// (see BaseSnapshotStore::lookup_by_history), so a hash collision can never hit a
// different snapshot.
inline bool base_snapshot_same_geometry(const BaseSnapshotHeader& a, const BaseSnapshotHeader& b) {
    return a.pos == b.pos && a.max_ctx == b.max_ctx && a.tp == b.tp &&
           a.kv_q8 == b.kv_q8 && a.kv_layers == b.kv_layers &&
           a.idx_layers == b.idx_layers && a.idx_pool_fp8 == b.idx_pool_fp8 &&
           a.kpool == b.kpool;
}

inline std::string base_snapshot_key_hex(const BaseSnapshotHeader& h,
                                         const std::vector<int32_t>& history) {
    std::vector<uint8_t> buf;
    static constexpr char kDomain[] = "b70-base-system-key-v1";
    buf.insert(buf.end(), kDomain, kDomain + sizeof(kDomain) - 1);
    base_detail::put_u32_le(buf, BaseSnapshotHeader::kVersion);
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.pos));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.max_ctx));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.tp));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.kv_q8));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.kv_layers));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.idx_layers));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.idx_pool_fp8));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(h.kpool));
    base_detail::put_u32_le(buf, static_cast<uint32_t>(history.size()));
    buf.resize(buf.size() + history.size() * sizeof(int32_t));
    if (!history.empty()) std::memcpy(buf.data() + buf.size() - history.size() * sizeof(int32_t),
                                      history.data(), history.size() * sizeof(int32_t));
    return sha256_hex(buf.data(), buf.size());
}

// Verifies that an AEB1 file still has the exact identity and 512-byte header that was
// preloaded at startup. Cheap (stat + 512-byte read) and fail-closed: any replacement,
// truncation, header edit or path swap causes a miss and the caller reloads from disk.
inline bool verify_aeb1_header_file(const std::string& path,
                                    const base_detail::BaseSnapshotFileIdentity& ident,
                                    const Aeb1Header& expected, std::string* why = nullptr) {
    base_detail::BaseSnapshotFileIdentity now;
    if (!base_detail::stat_regular_file(path, &now, why)) return false;
    if (!(now == ident)) {
        if (why) *why = "file identity changed";
        return false;
    }
    if (now.size < Aeb1Header::kBytes) {
        if (why) *why = "file too small";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (why) *why = "open failed";
        return false;
    }
    std::array<uint8_t, Aeb1Header::kBytes> raw{};
    std::size_t got = 0;
    while (got < raw.size()) {
        const ssize_t r = ::read(fd, raw.data() + got, raw.size() - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            if (why) *why = "header read failed";
            return false;
        }
        if (r == 0) break;
        got += static_cast<std::size_t>(r);
    }
    ::close(fd);
    if (got != raw.size()) {
        if (why) *why = "short header";
        return false;
    }
    const auto want = encode_aeb1_header(expected);
    if (raw != want) {
        if (why) *why = "header changed";
        return false;
    }
    return true;
}

// Opt-in retention policy for BaseSnapshotStore. Default off preserves the original LRU /
// pin behavior exactly. When second_chance is enabled, a caller marks an entry after a
// successful restore (mark_restored); the one-bit flag lets that entry survive one eviction
// sweep at the LRU front (the bit is cleared and the entry moved to the newest position)
// before ordinary LRU eviction applies again. Pinned entries and slot/byte budgets are
// unchanged, and when every eligible unpinned entry is protected ordinary LRU wins.
struct BaseSnapshotRetentionPolicy {
    bool second_chance = false;
};

// Bounded system-prefix base snapshot store with optional pinned system-base map and
// preloaded AEB1 entries. Existing callers use slots/budget only (pin_slots == 0 keeps
// the #760 LRU-only behavior byte-for-byte). With pin_slots > 0, up to N bases are pinned
// against LRU eviction; pinned entries still count toward the slot and byte budgets, and
// a new pinned base beyond N releases the oldest pinned entry (which stays resident until
// LRU picks it). Preloaded disk entries are addressed by a private negative id until the
// serve protocol promotes one by path to a caller id. The optional default-off
// BaseSnapshotRetentionPolicy adds second-chance retention without changing formats,
// validation, budgets or the default path.
class BaseSnapshotStore {
public:
    BaseSnapshotStore(int slots, std::size_t budget_bytes, int pin_slots = 0,
                      BaseSnapshotRetentionPolicy retention = {})
        : slots_(std::max(0, slots)), budget_(budget_bytes),
          pin_slots_(std::max(0, std::min(pin_slots, std::max(0, slots)))),
          retention_(retention) {}

    int slots() const { return slots_; }
    int pin_slots() const { return pin_slots_; }
    int pinned_count() const { return pinned_count_; }
    const BaseSnapshotRetentionPolicy& retention_policy() const { return retention_; }
    bool second_chance_enabled() const { return retention_.second_chance; }
    int second_chance_count() const {
        int n = 0;
        for (const Entry& e : entries_) if (e.second_chance) ++n;
        return n;
    }
    int preloaded_count() const {
        int n = 0;
        for (const Entry& e : entries_) if (e.preloaded) ++n;
        return n;
    }
    std::size_t budget_bytes() const { return budget_; }
    int size() const { return static_cast<int>(entries_.size()); }
    std::size_t bytes() const {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.reserved;
        return n;
    }

    // put reserves (or replaces) id with `need` bytes. Unpinned LRU entries are evicted first;
    // only when no unpinned entry is left may the oldest pinned entry be evicted. Evicted
    // caller ids (>= 0) are appended to *evicted; private preload ids are not reported.
    BaseSnapshot* put(int id, std::size_t need, std::vector<int>* evicted = nullptr) {
        Entry* e = reserve_entry(id, need, evicted, false);
        return e ? &e->snap : nullptr;
    }

    // Shared slot/byte budget with base snapshots: a delta edge occupies one entry/id in the same
    // BaseSnapshotStore, counts its bytes against the same budget and follows the same LRU/pin rules.
    DeltaSnapshot* put_delta(int id, std::size_t need, std::vector<int>* evicted = nullptr) {
        Entry* e = reserve_entry(id, need, evicted, true);
        if (!e) return nullptr;
        e->delta = std::make_shared<DeltaSnapshot>();
        return e->delta.get();
    }

    // Registers the hash-map index for a saved/loaded base snapshot and optionally pins it.
    // Called after the snapshot buffers and encoded header are complete.
    bool bind_key(int id, bool pin = false) {
        Entry* e = find_entry(id);
        if (!e || e->is_delta) return false;
        remove_key_locked(id, e->key_hex);
        e->key_hex.clear();
        BaseSnapshotHeader h;
        if (!decode_base_snapshot_header(e->snap.header.data(), e->snap.header.size(), &h)) return false;
        if (h.pos != static_cast<int32_t>(e->snap.history.size())) return false;
        const std::string key = base_snapshot_key_hex(h, e->snap.history);
        e->key_hex = key;
        key_ids_[key].push_back(id);
        if (pin) pin_entry(*e);
        return true;
    }

    // Registers one stored delta edge: identity key, parent key and the reconstructed full history
    // used for prefix checks by child edges. Edges share the id/byte budget but are not pinned.
    bool bind_delta_key(int id, const std::array<uint8_t, 32>& parent_key,
                        const std::string& key_hex,
                        const std::vector<int32_t>& full_history, bool pin = false) {
        Entry* e = find_entry(id);
        if (!e || !e->is_delta || key_hex.size() != 64) return false;
        remove_key_locked(id, e->key_hex);
        e->key_hex = key_hex;
        e->parent_key = parent_key;
        e->full_history = full_history;
        if (!e->delta) return false;
        e->delta->parent_key = parent_key;
        if (pin) pin_entry(*e);
        return true;
    }

    // Hash lookup with full collision verification: geometry and every token id must match.
    int lookup_by_history(const BaseSnapshotHeader& query, const std::vector<int32_t>& history) const {
        if (static_cast<int32_t>(history.size()) != query.pos) return -1;
        const std::string key = base_snapshot_key_hex(query, history);
        auto it = key_ids_.find(key);
        if (it == key_ids_.end()) return -1;
        for (int id : it->second) {
            const Entry* e = find_entry_const(id);
            if (!e) continue;
            BaseSnapshotHeader h;
            if (!decode_base_snapshot_header(e->snap.header.data(), e->snap.header.size(), &h)) continue;
            if (!base_snapshot_same_geometry(h, query)) continue;
            if (e->snap.history.size() != history.size()) continue;
            if (!history.empty() &&
                std::memcmp(e->snap.history.data(), history.data(), history.size() * sizeof(int32_t)) != 0)
                continue;
            return id;
        }
        return -1;
    }

    BaseSnapshot* find(int id) {
        for (Entry& e : entries_) {
            if (e.id != id) continue;
            e.used = ++clock_;
            return e.is_delta ? nullptr : &e.snap;
        }
        return nullptr;
    }

    DeltaSnapshot* find_delta(int id) {
        for (Entry& e : entries_) {
            if (e.id != id) continue;
            e.used = ++clock_;
            return (e.is_delta && e.delta) ? e.delta.get() : nullptr;
        }
        return nullptr;
    }

    // Shared ownership for background persistence: the returned payload stays immutable and alive
    // even if the slot is later dropped, evicted or replaced while the writer is still reading it.
    std::shared_ptr<const DeltaSnapshot> acquire_delta(int id) const {
        const Entry* e = find_entry_const(id);
        if (!e || !e->is_delta || !e->delta) return nullptr;
        return e->delta;
    }

    // Read-only slot introspection used by the delta-edge protocol and host tests.
    bool entry_exists(int id) const { return find_entry_const(id) != nullptr; }
    bool entry_is_delta(int id) const {
        const Entry* e = find_entry_const(id);
        return e && e->is_delta;
    }
    bool entry_terminal_pos(int id, int* pos) const {
        const Entry* e = find_entry_const(id);
        if (!e || !pos) return false;
        if (e->is_delta) {
            if (!e->delta) return false;
            DeltaSnapshotHeader h;
            if (!decode_delta_snapshot_header(e->delta->header.data(), e->delta->header.size(), &h))
                return false;
            *pos = h.to_pos;
            return true;
        }
        BaseSnapshotHeader h;
        if (!decode_base_snapshot_header(e->snap.header.data(), e->snap.header.size(), &h)) return false;
        *pos = h.pos;
        return true;
    }
    bool entry_key_hex(int id, std::string* out) const {
        const Entry* e = find_entry_const(id);
        if (!e || !out) return false;
        *out = e->key_hex;
        return !e->key_hex.empty();
    }
    bool entry_full_history(int id, std::vector<int32_t>* out) const {
        const Entry* e = find_entry_const(id);
        if (!e || !out) return false;
        *out = e->is_delta ? e->full_history : e->snap.history;
        return true;
    }
    // Finds a stored base/edge entry by its identity key and terminal position.
    int find_id_by_key(const std::string& key_hex, int pos) const {
        if (key_hex.size() != 64) return -1;
        for (const Entry& e : entries_) {
            if (e.key_hex != key_hex) continue;
            int p = 0;
            if (!entry_terminal_pos(e.id, &p) || p != pos) continue;
            return e.id;
        }
        return -1;
    }

    // Marks a stored entry as restored (one-bit second chance). Inert unless the store was
    // constructed with BaseSnapshotRetentionPolicy{second_chance=true}. Call after validation
    // and copy succeeded; unknown ids or the policy-off path return false without changes.
    bool mark_restored(int id) {
        if (!retention_.second_chance) return false;
        Entry* e = find_entry(id);
        if (!e) return false;
        e->second_chance = true;
        return true;
    }

    bool is_restored(int id) const {
        const Entry* e = find_entry_const(id);
        return e && e->second_chance;
    }

    const BaseSnapshot* peek(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return e.is_delta ? nullptr : &e.snap;
        }
        return nullptr;
    }

    const DeltaSnapshot* peek_delta(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return (e.is_delta && e.delta) ? e.delta.get() : nullptr;
        }
        return nullptr;
    }

    bool drop(int id) {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id != id) continue;
            drop_entry_at(i, nullptr, true);
            return true;
        }
        return false;
    }

    void clear() {
        entries_.clear();
        key_ids_.clear();
        pinned_count_ = 0;
        next_preload_id_ = -1;
    }

    // ---- Preloaded AEB1 entries (startup restore / background disk-load overlap) ----
    bool add_preloaded(const std::string& path, const base_detail::BaseSnapshotFileIdentity& ident,
                       const Aeb1Header& ah, BaseSnapshot&& snap,
                       std::vector<int>* evicted = nullptr) {
        if (slots_ <= 0 || path.empty()) return false;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].preloaded && entries_[i].path == path) {
                drop_entry_at(i, nullptr, false);
                break;
            }
        }
        const std::size_t need = snap.ram_bytes();
        if (budget_ > 0 && need > budget_) return false;
        BaseSnapshotHeader h;
        if (!decode_base_snapshot_header(snap.header.data(), snap.header.size(), &h)) return false;
        if (h.pos != static_cast<int32_t>(snap.history.size())) return false;
        const std::string key = base_snapshot_key_hex(h, snap.history);
        while (static_cast<int>(entries_.size()) >= slots_ ||
               (budget_ > 0 && bytes() + need > budget_)) {
            const int victim = pick_victim(std::numeric_limits<int>::max());
            if (victim < 0) return false;
            drop_entry_at(static_cast<std::size_t>(victim), evicted, true);
        }
        Entry e;
        e.id = next_preload_id_--;
        e.used = ++clock_;
        e.reserved = need;
        e.second_chance = false;
        e.preloaded = true;
        e.path = path;
        e.ident = ident;
        e.header = ah;
        e.key_hex = key;
        e.snap = std::move(snap);
        entries_.push_back(std::move(e));
        Entry& stored = entries_.back();
        key_ids_[stored.key_hex].push_back(stored.id);
        if (pin_slots_ > 0) pin_entry(stored);
        return true;
    }

    bool has_preloaded_path(const std::string& path) const {
        return find_preloaded_index(path) >= 0;
    }

    const BaseSnapshot* peek_preloaded(const std::string& path, BaseSnapshotHeader* hdr = nullptr) const {
        const int idx = find_preloaded_index(path);
        if (idx < 0) return nullptr;
        if (hdr) {
            if (!decode_base_snapshot_header(entries_[static_cast<std::size_t>(idx)].snap.header.data(),
                                             entries_[static_cast<std::size_t>(idx)].snap.header.size(), hdr))
                return nullptr;
        }
        return &entries_[static_cast<std::size_t>(idx)].snap;
    }

    bool drop_preloaded(const std::string& path) {
        const int idx = find_preloaded_index(path);
        if (idx < 0) return false;
        drop_entry_at(static_cast<std::size_t>(idx), nullptr, false);
        return true;
    }

    // Promotes a preloaded entry to a caller id without copying snapshot bytes, after taking
    // ownership of (not re-reading) the payload. The path is re-stated and its 512-byte header
    // is re-verified against the preload metadata; a changed file drops the stale entry and
    // returns false so the caller reloads from disk fail-closed.
    bool promote_preloaded(int id, const std::string& path, std::vector<int>* evicted,
                           BaseSnapshot** out = nullptr, std::string* why = nullptr) {
        if (id < 0) return false;
        const int idx = find_preloaded_index(path);
        if (idx < 0) {
            if (why) *why = "no preloaded entry";
            return false;
        }
        {
            const Entry& pe = entries_[static_cast<std::size_t>(idx)];
            if (!verify_aeb1_header_file(path, pe.ident, pe.header, why)) {
                drop_entry_at(static_cast<std::size_t>(idx), nullptr, false);
                return false;
            }
        }
        // An existing caller entry under the same id is replaced; this is not an eviction.
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i].preloaded && entries_[i].id == id) {
                drop_entry_at(i, nullptr, false);
                break;
            }
        }
        const int now_idx = find_preloaded_index(path);
        if (now_idx < 0) return false;
        Entry& pe = entries_[static_cast<std::size_t>(now_idx)];
        remove_key_locked(pe.id, pe.key_hex);
        pe.id = id;
        pe.preloaded = false;
        pe.path.clear();
        pe.second_chance = false;
        pe.used = ++clock_;
        key_ids_[pe.key_hex].push_back(id);
        if (pin_slots_ > 0) pin_entry(pe);
        if (out) *out = &pe.snap;
        (void)evicted;
        return true;
    }

private:
    struct Entry {
        int id = -1;
        uint64_t used = 0;
        uint64_t pin_tick = 0;
        std::size_t reserved = 0;
        bool pinned = false;
        bool preloaded = false;
        bool second_chance = false;
        bool is_delta = false;
        std::string path;
        std::string key_hex;
        base_detail::BaseSnapshotFileIdentity ident;
        Aeb1Header header;
        BaseSnapshot snap;
        std::shared_ptr<DeltaSnapshot> delta;
        std::vector<int32_t> full_history;
        std::array<uint8_t, 32> parent_key{};
    };

    void reset_entry_payload(Entry& e, bool delta) {
        remove_key_locked(e.id, e.key_hex);
        e.key_hex.clear();
        e.second_chance = false;
        e.preloaded = false;
        e.path.clear();
        e.ident = {};
        e.header = Aeb1Header{};
        e.snap = BaseSnapshot{};
        e.delta.reset();
        e.full_history.clear();
        e.parent_key = {};
        e.is_delta = delta;
    }

    Entry* reserve_entry(int id, std::size_t need, std::vector<int>* evicted, bool delta) {
        if (slots_ <= 0 || id < 0) return nullptr;
        if (budget_ > 0 && need > budget_) return nullptr;
        Entry* existing = find_entry(id);
        if (existing) {
            const std::size_t old = existing->reserved;
            reset_entry_payload(*existing, delta);
            if (budget_ == 0 || bytes() - old + need <= budget_) {
                existing->reserved = need;
                existing->used = ++clock_;
                return existing;
            }
            existing->used = ++clock_;
            existing->reserved = 0;
            while (budget_ > 0 && bytes() + need > budget_) {
                const int victim = pick_victim(id);
                if (victim < 0) break;
                drop_entry_at(static_cast<std::size_t>(victim), evicted, true);
            }
            if (budget_ > 0 && bytes() + need > budget_) {
                drop(id);
                return nullptr;
            }
            existing = find_entry(id);
            if (!existing) return nullptr;
            existing->reserved = need;
            return existing;
        }
        while (static_cast<int>(entries_.size()) >= slots_ ||
               (budget_ > 0 && bytes() + need > budget_)) {
            const int victim = pick_victim(id);
            if (victim < 0) return nullptr;
            drop_entry_at(static_cast<std::size_t>(victim), evicted, true);
        }
        entries_.push_back(Entry{});
        Entry& e = entries_.back();
        e.id = id;
        e.reserved = need;
        e.used = ++clock_;
        e.is_delta = delta;
        return &e;
    }

    Entry* find_entry(int id) {
        for (Entry& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    const Entry* find_entry_const(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    int find_preloaded_index(const std::string& path) const {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].preloaded && entries_[i].path == path)
                return static_cast<int>(i);
        }
        return -1;
    }

    void remove_key_locked(int id, const std::string& key) {
        if (key.empty()) return;
        auto it = key_ids_.find(key);
        if (it == key_ids_.end()) return;
        auto& list = it->second;
        list.erase(std::remove(list.begin(), list.end(), id), list.end());
        if (list.empty()) key_ids_.erase(it);
    }

    void drop_entry_at(std::size_t idx, std::vector<int>* evicted, bool report_server_id) {
        Entry& e = entries_[idx];
        if (e.pinned && pinned_count_ > 0) --pinned_count_;
        remove_key_locked(e.id, e.key_hex);
        if (report_server_id && e.id >= 0 && evicted) evicted->push_back(e.id);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(idx));
    }

    void unpin_entry(Entry& e) {
        if (!e.pinned) return;
        e.pinned = false;
        e.pin_tick = 0;
        if (pinned_count_ > 0) --pinned_count_;
    }

    void pin_entry(Entry& target) {
        if (pin_slots_ <= 0) return;
        if (target.pinned) {
            target.pin_tick = ++pin_clock_;
            return;
        }
        while (pinned_count_ >= pin_slots_) {
            Entry* oldest = nullptr;
            for (Entry& e : entries_) {
                if (&e == &target || !e.pinned) continue;
                if (!oldest || e.pin_tick < oldest->pin_tick) oldest = &e;
            }
            if (!oldest) {
                pinned_count_ = 0;
                break;
            }
            unpin_entry(*oldest);
        }
        target.pinned = true;
        target.pin_tick = ++pin_clock_;
        ++pinned_count_;
    }

    // Unpinned LRU first; if every remaining entry is pinned, the oldest pinned entry.
    int lru_victim(int keep) const {
        int best = -1;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == keep) continue;
            if (entries_[i].pinned) continue;
            if (entries_[i].used < oldest) {
                oldest = entries_[i].used;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) return best;
        uint64_t oldest_pin = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == keep) continue;
            if (!entries_[i].pinned) continue;
            if (entries_[i].pin_tick < oldest_pin) {
                oldest_pin = entries_[i].pin_tick;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    int oldest_unpinned(int keep) const {
        int best = -1;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == keep) continue;
            if (entries_[i].pinned) continue;
            if (entries_[i].used < oldest) {
                oldest = entries_[i].used;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    // Victim selection. With second_chance off this is exactly the original LRU / pin path.
    // With second_chance on, protected restored entries that reach the eviction front spend
    // their bit once (cleared and moved to newest); an unprotected oldest entry is evicted.
    // When every eligible unpinned entry is protected, ordinary LRU picks the oldest one.
    int pick_victim(int keep) {
        if (!retention_.second_chance) return lru_victim(keep);
        int eligible = 0, unprotected = 0;
        for (const Entry& e : entries_) {
            if (e.id == keep || e.pinned) continue;
            ++eligible;
            if (!e.second_chance) ++unprotected;
        }
        if (eligible == 0) return lru_victim(keep);
        if (unprotected == 0) return oldest_unpinned(keep);
        for (;;) {
            const int idx = oldest_unpinned(keep);
            if (idx < 0) return lru_victim(keep);
            Entry& e = entries_[static_cast<std::size_t>(idx)];
            if (!e.second_chance) return idx;
            e.second_chance = false;
            e.used = ++clock_;
        }
    }

    int slots_ = 0;
    std::size_t budget_ = 0;
    int pin_slots_ = 0;
    int pinned_count_ = 0;
    uint64_t clock_ = 0;
    uint64_t pin_clock_ = 0;
    int next_preload_id_ = -1;
    BaseSnapshotRetentionPolicy retention_{};
    std::vector<Entry> entries_;
    std::unordered_map<std::string, std::vector<int>> key_ids_;
};

// Startup AEB1 preloader: scans a directory, selects the newest files that fit the
// slot/byte cap, and reads/validates them on background threads. It is started before
// the model is constructed so disk I/O + CRC32C overlap engine weight loading; the
// graph adopts the validated snapshots after construct (fail-closed: corrupt, foreign
// or geometry-incompatible files are rejected and never offered to restore).
struct PreloadedBaseFile {
    std::string path;
    Aeb1Header header;
    base_detail::BaseSnapshotFileIdentity ident;
    BaseSnapshot snap;
};

class BaseSnapshotPreloader {
public:
    BaseSnapshotPreloader() = default;
    BaseSnapshotPreloader(const BaseSnapshotPreloader&) = delete;
    BaseSnapshotPreloader& operator=(const BaseSnapshotPreloader&) = delete;
    ~BaseSnapshotPreloader() { wait(); }

    static std::unique_ptr<BaseSnapshotPreloader> start(const std::string& dir, int max_files,
                                                        std::size_t max_bytes, int worker_threads,
                                                        std::string* why = nullptr) {
        auto out = std::make_unique<BaseSnapshotPreloader>();
        if (dir.empty()) {
            if (why) *why = "empty dir";
            return nullptr;
        }
        struct stat st{};
        if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
            if (why) *why = "base dir is not a directory";
            return nullptr;
        }
        DIR* d = ::opendir(dir.c_str());
        if (!d) {
            if (why) *why = "cannot open base dir";
            return nullptr;
        }
        struct Cand {
            std::string path;
            base_detail::BaseSnapshotFileIdentity ident;
        };
        std::vector<Cand> cands;
        errno = 0;
        while (struct dirent* de = ::readdir(d)) {
            const std::string name = de->d_name;
            if (name == "." || name == "..") continue;
            if (name.size() < 5 || name.compare(name.size() - 5, 5, ".aeb1") != 0) continue;
            std::string path = dir;
            if (!path.empty() && path.back() != '/') path += '/';
            path += name;
            base_detail::BaseSnapshotFileIdentity ident;
            if (!base_detail::stat_regular_file(path, &ident, nullptr)) continue;
            if (ident.size < Aeb1Header::kBytes) continue;
            cands.push_back(Cand{std::move(path), ident});
        }
        ::closedir(d);
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.ident.mtime_ns != b.ident.mtime_ns) return a.ident.mtime_ns > b.ident.mtime_ns;
            return a.path < b.path;
        });
        auto state = std::make_shared<State>();
        std::size_t used_bytes = 0;
        for (const Cand& c : cands) {
            if (static_cast<int>(state->files.size()) >= std::max(0, max_files)) {
                ++state->skipped;
                continue;
            }
            if (max_bytes > 0 && c.ident.size > max_bytes - std::min(max_bytes, used_bytes)) {
                ++state->skipped;
                continue;
            }
            state->files.push_back({c.path, c.ident});
            used_bytes += static_cast<std::size_t>(c.ident.size);
        }
        out->state_ = state;
        const int threads = std::max(1, std::min(worker_threads, 4));
        for (int t = 0; t < threads; ++t) {
            out->workers_.emplace_back([state]() {
                for (;;) {
                    const std::size_t i = state->next.fetch_add(1);
                    if (i >= state->files.size()) break;
                    const auto& item = state->files[i];
                    state->scanned.fetch_add(1);
                    base_detail::BaseSnapshotFileIdentity before;
                    if (!base_detail::stat_regular_file(item.first, &before, nullptr) ||
                        !(before == item.second)) {
                        state->rejected.fetch_add(1);
                        continue;
                    }
                    BaseSnapshot snap;
                    Aeb1Header ah;
                    std::string reason;
                    bool ok = false;
                    try {
                        ok = read_base_snapshot_aeb1(item.first, &snap, &ah, &reason);
                    } catch (...) {
                        ok = false;
                    }
                    base_detail::BaseSnapshotFileIdentity after;
                    if (!ok || !base_detail::stat_regular_file(item.first, &after, nullptr) ||
                        !(after == before)) {
                        state->rejected.fetch_add(1);
                        continue;
                    }
                    PreloadedBaseFile f;
                    f.path = item.first;
                    f.header = ah;
                    f.ident = after;
                    f.snap = std::move(snap);
                    std::lock_guard<std::mutex> lk(state->mu);
                    state->loaded.push_back(std::move(f));
                }
            });
        }
        return out;
    }

    bool valid() const { return state_ != nullptr; }
    void wait() {
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }
    std::vector<PreloadedBaseFile> take_loaded() {
        wait();
        std::vector<PreloadedBaseFile> out;
        if (!state_) return out;
        std::lock_guard<std::mutex> lk(state_->mu);
        out = std::move(state_->loaded);
        return out;
    }
    std::size_t planned() const { return state_ ? state_->files.size() : 0; }
    std::size_t scanned() const { return state_ ? state_->scanned.load() : 0; }
    std::size_t rejected() const { return state_ ? state_->rejected.load() : 0; }
    std::size_t skipped() const { return state_ ? state_->skipped.load() : 0; }

private:
    struct State {
        std::mutex mu;
        std::vector<PreloadedBaseFile> loaded;
        std::vector<std::pair<std::string, base_detail::BaseSnapshotFileIdentity>> files;
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> scanned{0};
        std::atomic<std::size_t> rejected{0};
        std::atomic<std::size_t> skipped{0};
    };
    std::shared_ptr<State> state_;
    std::vector<std::thread> workers_;
};

} // namespace b70
