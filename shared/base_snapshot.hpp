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

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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
    if (out) *out = h;
    return true;
}

// BaseSnapshot is one host-RAM snapshot: encoded header, the token ids the snapshot was captured
// at (server matches on them), the running state, the positional KV rows and the pooled indexer.
struct BaseSnapshot {
    std::vector<uint8_t> header;
    std::vector<int32_t> history;
    std::vector<uint8_t> running;
    std::vector<uint8_t> kv;
    std::vector<uint8_t> pooled;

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

// validate_base_snapshot checks the encoded header CRC, the declared buffer sizes and the payload
// CRC. A corrupt snapshot is rejected whole; the caller falls back to a cold prefill.
inline bool validate_base_snapshot(const BaseSnapshot& s, BaseSnapshotHeader* hdr_out = nullptr,
                                   std::string* why = nullptr, const uint32_t* payload_crc = nullptr) {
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
    const uint32_t got_crc = payload_crc ? *payload_crc : base_snapshot_payload_crc(s);
    if (got_crc != h.payload_crc32c) {
        if (why) *why = "payload crc mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
}

// AEB1 file container (#761). Layout (little-endian, little-endian token ids in history):
//   0   u32 magic 0x31424541 ("AEB1")     16  [32] sha256 base key (tokens+len+fingerprint)
//   4   u32 version (1)                   48  [32] sha256 engine fingerprint string
//   8   u32 header_bytes (512)            80  u32 token_count (= inner pos)
//   12  u32 flags (0)                     84  u32 reserved
//                                         88  u64 created_unix
//                                         96  u64 payload_bytes
//                                         104 u32 payload_crc32c
//                                         108 u32 header_crc32c (over header with this field zero)
//                                         112 u32 inner_header_bytes (80)
//                                         116 u32 reserved
//                                         120 u64 reserved
//                                         128 [80] embedded BaseSnapshotHeader
//                                         208..511 zero padding
struct Aeb1Header {
    static constexpr uint32_t kMagic = 0x31424541u;   // "AEB1"
    static constexpr uint32_t kVersion = 1;
    static constexpr std::size_t kBytes = 512;
    static constexpr std::size_t kPayloadOff = 512;

    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    uint32_t header_bytes = static_cast<uint32_t>(kBytes);
    uint32_t flags = 0;
    std::array<uint8_t, 32> base_key{};
    std::array<uint8_t, 32> fingerprint{};
    uint32_t token_count = 0;
    uint64_t created_unix = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
    uint32_t inner_header_bytes = static_cast<uint32_t>(BaseSnapshotHeader::kEncodedBytes);
    std::array<uint8_t, BaseSnapshotHeader::kEncodedBytes> inner{};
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
    base_detail::put_u32(d + 84, 0);
    base_detail::put_u64(d + 88, h.created_unix);
    base_detail::put_u64(d + 96, h.payload_bytes);
    base_detail::put_u32(d + 104, h.payload_crc32c);
    base_detail::put_u32(d + 108, 0);
    base_detail::put_u32(d + 112, h.inner_header_bytes);
    base_detail::put_u32(d + 116, 0);
    base_detail::put_u64(d + 120, 0);
    std::memcpy(d + 128, h.inner.data(), h.inner.size());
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
    h.created_unix = base_detail::get_u64(data + 88);
    h.payload_bytes = base_detail::get_u64(data + 96);
    h.payload_crc32c = base_detail::get_u32(data + 104);
    h.header_crc32c = want_crc;
    h.inner_header_bytes = base_detail::get_u32(data + 112);
    std::memcpy(h.inner.data(), data + 128, h.inner.size());
    if (h.magic != Aeb1Header::kMagic || h.version != Aeb1Header::kVersion ||
        h.header_bytes != Aeb1Header::kBytes ||
        h.inner_header_bytes != BaseSnapshotHeader::kEncodedBytes) {
        if (why) *why = "bad aeb1 magic/version/header";
        return false;
    }
    if (out) *out = h;
    return true;
}

namespace base_detail {
inline bool validate_aeb1_header_fields(const Aeb1Header& ah, uint64_t file_size,
                                        BaseSnapshotHeader* ih_out, std::string* why = nullptr) {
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

inline bool read_aeb1_header_file(const std::string& path, Aeb1Header* ah_out, uint64_t* file_size_out,
                                  BaseSnapshotHeader* ih_out, std::string* why = nullptr) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (why) *why = "open failed";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(Aeb1Header::kBytes)) {
        ::close(fd);
        if (why) *why = "bad file";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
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
    Aeb1Header ah;
    if (!decode_aeb1_header(raw.data(), raw.size(), &ah, why)) return false;
    if (!validate_aeb1_header_fields(ah, file_size, ih_out, why)) return false;
    if (ah_out) *ah_out = ah;
    if (file_size_out) *file_size_out = file_size;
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
} // namespace base_detail

// Validates one in-memory snapshot and reserves the payload/header metadata for an AEB1 write.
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
        disk.header_bytes != Aeb1Header::kBytes || disk.flags != 0 ||
        disk.base_key != base_key || disk.fingerprint != fingerprint ||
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
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (why) *why = "open failed";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(Aeb1Header::kBytes)) {
        ::close(fd);
        if (why) *why = "bad file";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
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
    Aeb1Header ah;
    if (!decode_aeb1_header(raw.data(), raw.size(), &ah, why)) return false;
    BaseSnapshotHeader ih;
    if (!base_detail::validate_aeb1_header_fields(ah, file_size, &ih, why)) return false;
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
struct Aeb1SkipPolicy {
    bool verify_payload_crc = false;
};

// True when `path` is a regular non-symlink AEB1 file whose validated header identity (key,
// fingerprint, embedded header, payload bytes/CRC32C) and exact size already match `s`.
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

// BaseSnapshotStore mirrors CheckpointStore's LRU and byte-budget rules for the larger base
// snapshots. Unlike checkpoints there is no pinned root: every base rotates, the server owns the
// pin count and asks for drops explicitly; evicted ids are reported back so both sides agree.
class BaseSnapshotStore {
public:
    BaseSnapshotStore(int slots, std::size_t budget_bytes)
        : slots_(std::max(0, slots)), budget_(budget_bytes) {}

    int slots() const { return slots_; }
    std::size_t budget_bytes() const { return budget_; }
    int size() const { return static_cast<int>(entries_.size()); }
    std::size_t bytes() const {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.reserved;
        return n;
    }

    // put reserves (or replaces) id with `need` bytes. When the slot count or byte budget would be
    // exceeded, the least recently used entries are evicted first and their ids appended to
    // *evicted. A snapshot that cannot fit even in an empty store is refused.
    BaseSnapshot* put(int id, std::size_t need, std::vector<int>* evicted = nullptr) {
        if (slots_ <= 0 || id < 0) return nullptr;
        if (budget_ > 0 && need > budget_) return nullptr;
        Entry* existing = find_entry(id);
        if (existing) {
            const std::size_t old = existing->reserved;
            if (budget_ == 0 || bytes() - old + need <= budget_) {
                existing->reserved = need;
                existing->snap = BaseSnapshot{};
                existing->used = ++clock_;
                return &existing->snap;
            }
            // Replacing an entry must not keep its old size in the accounting while looking for room.
            existing->used = ++clock_;
            existing->reserved = 0;
            existing->snap = BaseSnapshot{};
            while (budget_ > 0 && bytes() + need > budget_) {
                int victim = lru_victim(id);
                if (victim < 0) break;
                if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
                entries_.erase(entries_.begin() + victim);
            }
            if (budget_ > 0 && bytes() + need > budget_) {
                // Only this entry remains and it still does not fit: drop it.
                drop(id);
                return nullptr;
            }
            existing = find_entry(id);
            if (!existing) return nullptr;
            existing->reserved = need;
            return &existing->snap;
        }
        while (static_cast<int>(entries_.size()) >= slots_ || (budget_ > 0 && bytes() + need > budget_)) {
            int victim = lru_victim(id);
            if (victim < 0) return nullptr;
            if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
            entries_.erase(entries_.begin() + victim);
        }
        entries_.push_back(Entry{});
        Entry& e = entries_.back();
        e.id = id;
        e.reserved = need;
        e.used = ++clock_;
        return &e.snap;
    }

    BaseSnapshot* find(int id) {
        for (Entry& e : entries_) {
            if (e.id != id) continue;
            e.used = ++clock_;
            return &e.snap;
        }
        return nullptr;
    }

    const BaseSnapshot* peek(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return &e.snap;
        }
        return nullptr;
    }

    bool drop(int id) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->id != id) continue;
            entries_.erase(it);
            return true;
        }
        return false;
    }

    void clear() { entries_.clear(); }

private:
    struct Entry {
        int id = -1;
        uint64_t used = 0;
        std::size_t reserved = 0;
        BaseSnapshot snap;
    };

    Entry* find_entry(int id) {
        for (Entry& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    int lru_victim(int keep = -1) const {
        int best = -1;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == keep) continue;
            if (entries_[i].used < oldest) {
                oldest = entries_[i].used;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    int slots_ = 0;
    std::size_t budget_ = 0;
    uint64_t clock_ = 0;
    std::vector<Entry> entries_;
};

} // namespace b70
