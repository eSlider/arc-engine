#pragma once
// shared/session_snapshot_cache.hpp — host-only opt-in incremental session snapshot cache (#141).
//
// The existing AEB1 system-base container (#761) is a full, self-contained rewrite: every save
// re-validates and re-writes the full history, running state, positional KV rows and pooled
// indexer blocks. This header is a separate, opt-in format (AES1) for long-lived session
// snapshots that grow by appending new payload chunks/rows and a small per-commit manifest while
// updating two alternating metadata superblocks (metadata committed last). AEB1, BaseSnapshot and
// all default serve behavior are untouched.
//
// Layout (little-endian):
//   0..511     superblock slot 0
//   512..1023  superblock slot 1
//   1024..     append-only payload: [history delta][running state][KV chunk][pooled chunk][manifest]
//              for each committed generation, in order.
//
// A commit writes its data chunks and a 256-byte manifest, fsyncs, then writes the next
// superblock slot (alternating 0/1) and fsyncs again. The superblock stores the manifest SHA-256,
// header CRC32C, geometry, KV/indexer codec tags, model fingerprint, session key, cumulative
// history SHA-256 and exact committed end offset. Each manifest carries chunk offsets/lengths,
// per-chunk CRC32C, cumulative history SHA-256, the previous manifest offset and SHA-256, and its
// own CRC32C. Loading validates the newest compatible superblock and its full manifest/chunk
// chain before exposing bytes; if the newest commit is corrupt or truncated, the previous
// superblock slot is tried as a previous-copy fallback. Cross-model/geometry/tag mismatches fail
// closed without fallback. Uncommitted trailing bytes (crash before the superblock write) are
// ignored on load and truncated before the next append.
//
// Ownership boundary: this helper owns the AES1 bytes/layout, validation, append/load and (in
// SessionSnapshotDiskCache) a reference bounded directory/LRU policy. The caller/server owns the
// session key/fingerprint policy, the directory path, selecting the resumable history candidate
// against the incoming prompt, enabling the cache (default off) and driving GPU restore. No
// prompt text, secrets or PII are stored beyond numeric token ids already present in the history.

#include "base_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace b70 {

struct SessionSnapshotGeometry {
    int32_t max_ctx = 0;
    int32_t tp = 1;
    int32_t kv_tag = 1;
    int32_t kv_layers = 0;
    int32_t idx_layers = 0;
    int32_t idx_pool_tag = 0;
    int32_t kpool = 4;
    uint64_t running_bytes = 0;
};

inline bool session_snapshot_geometry_equal(const SessionSnapshotGeometry& a,
                                            const SessionSnapshotGeometry& b) {
    return a.max_ctx == b.max_ctx && a.tp == b.tp && a.kv_tag == b.kv_tag &&
           a.kv_layers == b.kv_layers && a.idx_layers == b.idx_layers &&
           a.idx_pool_tag == b.idx_pool_tag && a.kpool == b.kpool &&
           a.running_bytes == b.running_bytes;
}

inline bool session_snapshot_geometry_valid(const SessionSnapshotGeometry& g,
                                            std::string* why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (g.max_ctx <= 0 || g.max_ctx > (1 << 26)) return fail("bad max_ctx geometry");
    if (g.tp <= 0 || g.tp > 64) return fail("bad tp geometry");
    if (!(g.kv_tag == 0 || g.kv_tag == 1 || g.kv_tag == 3)) return fail("bad kv tag");
    if (g.kv_layers < 0 || g.kv_layers > 4096) return fail("bad kv layer count");
    if (g.idx_layers < 0 || g.idx_layers > 4096) return fail("bad indexer layer count");
    if (!base_idx_pool_tag_valid(g.idx_pool_tag)) return fail("bad indexer pool tag");
    if (g.kpool <= 0 || g.kpool > (1 << 20)) return fail("bad kpool geometry");
    if (g.running_bytes == 0 || g.running_bytes > (1ull << 34)) return fail("bad running state size");
    return true;
}

struct SessionSnapshot {
    int32_t pos = 0;
    uint64_t generation = 0;
    std::vector<int32_t> history;
    std::vector<uint8_t> running;
    std::vector<uint8_t> kv;
    std::vector<uint8_t> pooled;
};

// One incremental commit. On the first commit history_append is the full history and running is
// the full running state. On later commits history_append contains only new tokens and running
// may be empty to reuse the previous running state; kv_append/pooled_append append new rows/blocks
// to the corresponding streams (for a caller-owned token-row/chunk layout).
struct SessionSnapshotDelta {
    int32_t pos = 0;
    std::vector<int32_t> history_append;
    std::vector<uint8_t> running;
    std::vector<uint8_t> kv_append;
    std::vector<uint8_t> pooled_append;
};

struct SessionSnapshotInfo {
    uint64_t generation = 0;
    int32_t pos = 0;
    uint64_t file_bytes = 0;
    uint64_t committed_end = 0;
    uint64_t history_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t pooled_bytes = 0;
    uint64_t running_bytes = 0;
    uint64_t manifest_count = 0;
    bool fallback_used = false;
    int slot = -1;
};

namespace session_detail {

constexpr uint32_t kSuperMagic = 0x31534541u;   // "AES1"
constexpr uint32_t kSuperVersion = 1;
constexpr std::size_t kSuperBytes = 512;
constexpr uint32_t kManifestMagic = 0x314D4541u;   // "AEM1"
constexpr uint32_t kManifestVersion = 1;
constexpr std::size_t kManifestBytes = 256;
constexpr std::size_t kPayloadOff = 1024;
constexpr uint64_t kMaxPayloadBytes = 1ull << 34;

inline std::array<uint8_t, 32> sha256_32(const void* data, std::size_t len) {
    const std::string hex = sha256_hex(data, len);
    std::array<uint8_t, 32> out{};
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return 0;
    };
    for (std::size_t i = 0; i < out.size() && 2 * i + 1 < hex.size(); ++i) {
        out[i] = static_cast<uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
    }
    return out;
}

inline std::string hex32(const std::array<uint8_t, 32>& v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (std::size_t i = 0; i < v.size(); ++i) {
        s[2 * i] = kHex[v[i] >> 4];
        s[2 * i + 1] = kHex[v[i] & 0x0fu];
    }
    return s;
}

inline bool parse_hex32(const std::string& s, std::array<uint8_t, 32>* out) {
    if (s.size() != 64) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::array<uint8_t, 32> v{};
    for (std::size_t i = 0; i < v.size(); ++i) {
        const int hi = nibble(s[2 * i]);
        const int lo = nibble(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        v[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    if (out) *out = v;
    return true;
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

struct SessionSuperblock {
    uint32_t magic = kSuperMagic;
    uint32_t version = kSuperVersion;
    uint32_t header_bytes = static_cast<uint32_t>(kSuperBytes);
    uint32_t flags = 0;
    uint64_t generation = 0;
    uint64_t committed_end = 0;
    uint64_t manifest_off = 0;
    uint32_t manifest_bytes = static_cast<uint32_t>(kManifestBytes);
    SessionSnapshotGeometry geometry;
    int32_t pos = 0;
    uint64_t history_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t pooled_bytes = 0;
    std::array<uint8_t, 32> session_key{};
    std::array<uint8_t, 32> fingerprint{};
    std::array<uint8_t, 32> manifest_sha{};
    std::array<uint8_t, 32> history_sha{};
    uint32_t header_crc = 0;
};

inline std::array<uint8_t, kSuperBytes> encode_superblock(const SessionSuperblock& sb) {
    std::array<uint8_t, kSuperBytes> out{};
    auto* d = out.data();
    put_u32(d + 0, sb.magic);
    put_u32(d + 4, sb.version);
    put_u32(d + 8, sb.header_bytes);
    put_u32(d + 12, sb.flags);
    put_u64(d + 16, sb.generation);
    put_u64(d + 24, sb.committed_end);
    put_u64(d + 32, sb.manifest_off);
    put_u32(d + 40, sb.manifest_bytes);
    put_u32(d + 44, 0);
    put_u32(d + 48, static_cast<uint32_t>(sb.pos));
    put_u32(d + 52, static_cast<uint32_t>(sb.geometry.max_ctx));
    put_u32(d + 56, static_cast<uint32_t>(sb.geometry.tp));
    put_u32(d + 60, static_cast<uint32_t>(sb.geometry.kv_tag));
    put_u32(d + 64, static_cast<uint32_t>(sb.geometry.kv_layers));
    put_u32(d + 68, static_cast<uint32_t>(sb.geometry.idx_layers));
    put_u32(d + 72, static_cast<uint32_t>(sb.geometry.idx_pool_tag));
    put_u32(d + 76, static_cast<uint32_t>(sb.geometry.kpool));
    put_u64(d + 80, sb.geometry.running_bytes);
    put_u64(d + 88, sb.history_bytes);
    put_u64(d + 96, sb.kv_bytes);
    put_u64(d + 104, sb.pooled_bytes);
    std::memcpy(d + 112, sb.session_key.data(), 32);
    std::memcpy(d + 144, sb.fingerprint.data(), 32);
    std::memcpy(d + 176, sb.manifest_sha.data(), 32);
    std::memcpy(d + 208, sb.history_sha.data(), 32);
    const uint32_t crc = base_detail::crc32c_update(0, d, kSuperBytes);
    put_u32(d + kSuperBytes - 4, crc);
    return out;
}

inline bool decode_superblock(const uint8_t* data, std::size_t n, SessionSuperblock* out,
                              std::string* why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (n != kSuperBytes) return fail("bad session header size");
    const uint32_t want_crc = get_u32(data + kSuperBytes - 4);
    std::array<uint8_t, kSuperBytes> copy{};
    std::memcpy(copy.data(), data, kSuperBytes);
    put_u32(copy.data() + kSuperBytes - 4, 0);
    const uint32_t got_crc = base_detail::crc32c_update(0, copy.data(), kSuperBytes);
    if (want_crc != got_crc) return fail("session header crc mismatch");
    SessionSuperblock sb;
    sb.magic = get_u32(data + 0);
    sb.version = get_u32(data + 4);
    sb.header_bytes = get_u32(data + 8);
    sb.flags = get_u32(data + 12);
    sb.generation = get_u64(data + 16);
    sb.committed_end = get_u64(data + 24);
    sb.manifest_off = get_u64(data + 32);
    sb.manifest_bytes = get_u32(data + 40);
    sb.pos = static_cast<int32_t>(get_u32(data + 48));
    sb.geometry.max_ctx = static_cast<int32_t>(get_u32(data + 52));
    sb.geometry.tp = static_cast<int32_t>(get_u32(data + 56));
    sb.geometry.kv_tag = static_cast<int32_t>(get_u32(data + 60));
    sb.geometry.kv_layers = static_cast<int32_t>(get_u32(data + 64));
    sb.geometry.idx_layers = static_cast<int32_t>(get_u32(data + 68));
    sb.geometry.idx_pool_tag = static_cast<int32_t>(get_u32(data + 72));
    sb.geometry.kpool = static_cast<int32_t>(get_u32(data + 76));
    sb.geometry.running_bytes = get_u64(data + 80);
    sb.history_bytes = get_u64(data + 88);
    sb.kv_bytes = get_u64(data + 96);
    sb.pooled_bytes = get_u64(data + 104);
    std::memcpy(sb.session_key.data(), data + 112, 32);
    std::memcpy(sb.fingerprint.data(), data + 144, 32);
    std::memcpy(sb.manifest_sha.data(), data + 176, 32);
    std::memcpy(sb.history_sha.data(), data + 208, 32);
    sb.header_crc = want_crc;
    if (sb.magic != kSuperMagic || sb.version != kSuperVersion ||
        sb.header_bytes != kSuperBytes || sb.manifest_bytes != kManifestBytes) {
        return fail("bad session magic/version/header");
    }
    if (!session_snapshot_geometry_valid(sb.geometry, why)) return false;
    if (sb.generation == 0) return fail("bad session generation");
    if (sb.flags != 0) return fail("bad session flags");
    if (sb.pos <= 0 || sb.pos > sb.geometry.max_ctx) return fail("bad session position");
    if (sb.history_bytes != static_cast<uint64_t>(sb.pos) * sizeof(int32_t))
        return fail("session history size mismatch");
    if (sb.kv_bytes > kMaxPayloadBytes || sb.pooled_bytes > kMaxPayloadBytes)
        return fail("session payload too large");
    if (sb.committed_end < kPayloadOff + kManifestBytes || sb.manifest_off < kPayloadOff ||
        sb.manifest_off + kManifestBytes != sb.committed_end)
        return fail("bad session offsets");
    if (out) *out = sb;
    return true;
}

struct SessionManifest {
    uint32_t magic = kManifestMagic;
    uint32_t version = kManifestVersion;
    uint32_t header_bytes = static_cast<uint32_t>(kManifestBytes);
    uint32_t flags = 0;
    uint64_t generation = 0;
    uint64_t prev_manifest_off = 0;
    int32_t pos = 0;
    uint32_t history_append_tokens = 0;
    uint64_t history_off = 0, history_len = 0;
    uint64_t running_off = 0, running_len = 0;
    uint64_t kv_off = 0, kv_len = 0;
    uint64_t pooled_off = 0, pooled_len = 0;
    uint32_t history_crc = 0, running_crc = 0, kv_crc = 0, pooled_crc = 0;
    std::array<uint8_t, 32> prev_manifest_sha{};
    std::array<uint8_t, 32> history_sha{};
    uint32_t manifest_crc = 0;
};

inline std::array<uint8_t, kManifestBytes> encode_manifest(const SessionManifest& m) {
    std::array<uint8_t, kManifestBytes> out{};
    auto* d = out.data();
    put_u32(d + 0, m.magic);
    put_u32(d + 4, m.version);
    put_u32(d + 8, m.header_bytes);
    put_u32(d + 12, m.flags);
    put_u64(d + 16, m.generation);
    put_u64(d + 24, m.prev_manifest_off);
    put_u32(d + 32, static_cast<uint32_t>(m.pos));
    put_u32(d + 36, m.history_append_tokens);
    put_u64(d + 40, m.history_off);
    put_u64(d + 48, m.history_len);
    put_u64(d + 56, m.running_off);
    put_u64(d + 64, m.running_len);
    put_u64(d + 72, m.kv_off);
    put_u64(d + 80, m.kv_len);
    put_u64(d + 88, m.pooled_off);
    put_u64(d + 96, m.pooled_len);
    put_u32(d + 104, m.history_crc);
    put_u32(d + 108, m.running_crc);
    put_u32(d + 112, m.kv_crc);
    put_u32(d + 116, m.pooled_crc);
    put_u32(d + 120, 0);
    put_u32(d + 124, 0);
    std::memcpy(d + 128, m.prev_manifest_sha.data(), 32);
    std::memcpy(d + 160, m.history_sha.data(), 32);
    const uint32_t crc = base_detail::crc32c_update(0, d, kManifestBytes);
    put_u32(d + kManifestBytes - 4, crc);
    return out;
}

inline bool decode_manifest(const uint8_t* data, std::size_t n, SessionManifest* out,
                            std::string* why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (n != kManifestBytes) return fail("bad session manifest size");
    const uint32_t want_crc = get_u32(data + kManifestBytes - 4);
    std::array<uint8_t, kManifestBytes> copy{};
    std::memcpy(copy.data(), data, kManifestBytes);
    put_u32(copy.data() + kManifestBytes - 4, 0);
    if (base_detail::crc32c_update(0, copy.data(), kManifestBytes) != want_crc)
        return fail("session manifest crc mismatch");
    SessionManifest m;
    m.magic = get_u32(data + 0);
    m.version = get_u32(data + 4);
    m.header_bytes = get_u32(data + 8);
    m.flags = get_u32(data + 12);
    m.generation = get_u64(data + 16);
    m.prev_manifest_off = get_u64(data + 24);
    m.pos = static_cast<int32_t>(get_u32(data + 32));
    m.history_append_tokens = get_u32(data + 36);
    m.history_off = get_u64(data + 40);
    m.history_len = get_u64(data + 48);
    m.running_off = get_u64(data + 56);
    m.running_len = get_u64(data + 64);
    m.kv_off = get_u64(data + 72);
    m.kv_len = get_u64(data + 80);
    m.pooled_off = get_u64(data + 88);
    m.pooled_len = get_u64(data + 96);
    m.history_crc = get_u32(data + 104);
    m.running_crc = get_u32(data + 108);
    m.kv_crc = get_u32(data + 112);
    m.pooled_crc = get_u32(data + 116);
    std::memcpy(m.prev_manifest_sha.data(), data + 128, 32);
    std::memcpy(m.history_sha.data(), data + 160, 32);
    m.manifest_crc = want_crc;
    if (m.magic != kManifestMagic || m.version != kManifestVersion ||
        m.header_bytes != kManifestBytes || m.flags != 0) {
        return fail("bad session manifest magic/version");
    }
    if (out) *out = m;
    return true;
}

inline bool read_exact_at(int fd, uint64_t off, void* dst, std::size_t n) {
    auto* p = static_cast<uint8_t*>(dst);
    std::size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<std::size_t>(r);
    }
    return true;
}

inline bool write_exact_at(int fd, uint64_t off, const void* src, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    std::size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<std::size_t>(w);
    }
    return true;
}

inline bool stat_regular_fd(int fd, uint64_t* size_out, std::string* why = nullptr) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (why) *why = "bad session file";
        return false;
    }
    if (size_out) *size_out = static_cast<uint64_t>(st.st_size);
    return true;
}

struct ChainState {
    std::vector<SessionManifest> manifests;   // oldest first
    std::vector<std::array<uint8_t, 32>> raw_sha;   // matching raw manifest SHA-256
};

// Validates the full manifest chain of one superblock without touching chunk payloads. The chain
// must start at generation 1, reference generation 1..N in order, place every chunk contiguously
// in its commit region, and match every declared cumulative size/position/history hash.
inline bool validate_manifest_chain(int fd, uint64_t file_size, const SessionSuperblock& sb,
                                    ChainState* out = nullptr, std::string* why = nullptr) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (sb.committed_end > file_size) return fail("session file truncated");
    if (sb.manifest_off < kPayloadOff || sb.manifest_off + kManifestBytes != sb.committed_end)
        return fail("bad session manifest offset");
    if (sb.generation > (file_size - kPayloadOff) / kManifestBytes)
        return fail("session generation out of range");
    ChainState chain;
    std::vector<uint64_t> offsets_rev;
    uint64_t expect_off = sb.manifest_off;
    std::array<uint8_t, 32> expect_sha = sb.manifest_sha;
    uint64_t expect_gen = sb.generation;
    while (true) {
        if (expect_off < kPayloadOff || expect_off + kManifestBytes > sb.committed_end)
            return fail("session manifest offset out of range");
        std::array<uint8_t, kManifestBytes> raw{};
        if (!read_exact_at(fd, expect_off, raw.data(), raw.size()))
            return fail("session manifest read failed");
        const auto actual_sha = sha256_32(raw.data(), raw.size());
        if (actual_sha != expect_sha) return fail("session manifest sha mismatch");
        SessionManifest m;
        if (!decode_manifest(raw.data(), raw.size(), &m, why)) return false;
        if (m.generation != expect_gen) return fail("session generation mismatch");
        if (chain.manifests.empty()) {
            if (m.pos != sb.pos) return fail("session position mismatch");
            if (m.history_sha != sb.history_sha) return fail("session history sha mismatch");
        }
        chain.manifests.push_back(m);
        chain.raw_sha.push_back(actual_sha);
        offsets_rev.push_back(expect_off);
        if (m.generation == 1) {
            if (m.prev_manifest_off != 0) return fail("bad first session manifest prev offset");
            for (uint8_t b : m.prev_manifest_sha)
                if (b != 0) return fail("bad first session manifest prev sha");
            break;
        }
        if (m.prev_manifest_off < kPayloadOff || m.prev_manifest_off >= expect_off)
            return fail("bad session prev manifest offset");
        expect_off = m.prev_manifest_off;
        expect_sha = m.prev_manifest_sha;
        expect_gen = m.generation - 1;
    }
    std::reverse(chain.manifests.begin(), chain.manifests.end());
    std::reverse(chain.raw_sha.begin(), chain.raw_sha.end());
    std::reverse(offsets_rev.begin(), offsets_rev.end());
    const std::vector<uint64_t>& offsets = offsets_rev;
    if (offsets.back() != sb.manifest_off) return fail("session final manifest offset mismatch");

    uint64_t cursor = kPayloadOff;
    int32_t prev_pos = 0;
    uint64_t total_hist = 0, total_kv = 0, total_pooled = 0;
    bool have_running = false;
    for (std::size_t i = 0; i < chain.manifests.size(); ++i) {
        const SessionManifest& m = chain.manifests[i];
        if (m.generation != static_cast<uint64_t>(i + 1))
            return fail("session chain generation mismatch");
        if (i == 0) {
            if (m.prev_manifest_off != 0) return fail("bad first session manifest prev offset");
        } else {
            if (m.prev_manifest_off != offsets[i - 1])
                return fail("session prev manifest offset mismatch");
            if (m.prev_manifest_sha != chain.raw_sha[i - 1])
                return fail("session manifest chain sha mismatch");
        }
        if (m.pos < prev_pos || m.pos > sb.geometry.max_ctx)
            return fail("session position invalid");
        const uint64_t delta_tokens = static_cast<uint64_t>(m.pos - prev_pos);
        if (m.history_append_tokens != delta_tokens)
            return fail("session history token delta mismatch");
        if (m.history_len != delta_tokens * sizeof(int32_t))
            return fail("session history byte delta mismatch");
        if (m.running_len != 0 && m.running_len != sb.geometry.running_bytes)
            return fail("session running state size mismatch");
        if (i == 0 && m.running_len == 0) return fail("session missing initial running state");
        if (m.running_len == 0 && !have_running) return fail("session missing running state");
        if (m.running_len != 0) have_running = true;
        auto check_chunk = [&](uint64_t off, uint64_t len, uint32_t crc, const char* what) {
            if (len == 0) {
                if (off != 0 || crc != 0) {
                    if (why) *why = what;
                    return false;
                }
                return true;
            }
            if (len > kMaxPayloadBytes || off != cursor || off > offsets[i] ||
                len > offsets[i] - off) {
                if (why) *why = what;
                return false;
            }
            cursor += len;
            return true;
        };
        if (!check_chunk(m.history_off, m.history_len, m.history_crc, "bad session history chunk") ||
            !check_chunk(m.running_off, m.running_len, m.running_crc, "bad session running chunk") ||
            !check_chunk(m.kv_off, m.kv_len, m.kv_crc, "bad session kv chunk") ||
            !check_chunk(m.pooled_off, m.pooled_len, m.pooled_crc, "bad session pooled chunk"))
            return false;
        if (cursor != offsets[i]) return fail("session manifest not committed last");
        cursor += kManifestBytes;
        total_hist += m.history_len;
        total_kv += m.kv_len;
        total_pooled += m.pooled_len;
        prev_pos = m.pos;
    }
    if (cursor != sb.committed_end) return fail("session committed end mismatch");
    if (total_hist != sb.history_bytes || total_kv != sb.kv_bytes ||
        total_pooled != sb.pooled_bytes)
        return fail("session stream size mismatch");
    if (prev_pos != sb.pos) return fail("session final position mismatch");
    if (chain.manifests.back().history_sha != sb.history_sha)
        return fail("session final history sha mismatch");
    if (out) *out = std::move(chain);
    return true;
}

} // namespace session_detail

class SessionSnapshotFile {
public:
    static bool create(const std::string& path, const SessionSnapshotGeometry& geometry,
                       const std::array<uint8_t, 32>& fingerprint,
                       const std::array<uint8_t, 32>& session_key,
                       const SessionSnapshotDelta& first, SessionSnapshotInfo* info = nullptr,
                       std::string* why = nullptr) {
        using namespace session_detail;
        auto fail = [&](const char* msg) {
            if (why) *why = msg;
            return false;
        };
        if (!session_snapshot_geometry_valid(geometry, why)) return false;
        if (path.empty() || path.find('\n') != std::string::npos ||
            path.find('\r') != std::string::npos)
            return fail("bad session path");
        if (first.pos <= 0 || first.pos > geometry.max_ctx) return fail("bad first session position");
        if (first.history_append.size() != static_cast<std::size_t>(first.pos))
            return fail("first session history size mismatch");
        for (int32_t t : first.history_append) {
            if (t < 0) return fail("negative session history token");
        }
        if (first.running.size() != geometry.running_bytes)
            return fail("first session running state size mismatch");
        if (first.kv_append.size() > kMaxPayloadBytes || first.pooled_append.size() > kMaxPayloadBytes)
            return fail("session payload too large");
        const uint64_t hist_len = static_cast<uint64_t>(first.history_append.size()) * sizeof(int32_t);
        const uint64_t data_bytes = hist_len + first.running.size() + first.kv_append.size() +
                                    first.pooled_append.size();
        if (data_bytes > kMaxPayloadBytes) return fail("session payload too large");
        const uint64_t manifest_off = kPayloadOff + data_bytes;
        const uint64_t committed_end = manifest_off + kManifestBytes;

        SessionManifest m;
        m.generation = 1;
        m.pos = first.pos;
        m.history_append_tokens = static_cast<uint32_t>(first.pos);
        uint64_t cursor = kPayloadOff;
        auto place = [&](uint64_t* off, uint64_t* len, uint32_t* crc, const void* data,
                         std::size_t n) {
            if (n == 0) {
                *off = 0;
                *len = 0;
                *crc = 0;
                return;
            }
            *off = cursor;
            *len = n;
            *crc = base_detail::crc32c_update(0, data, n);
            cursor += n;
        };
        place(&m.history_off, &m.history_len, &m.history_crc, first.history_append.data(), hist_len);
        place(&m.running_off, &m.running_len, &m.running_crc, first.running.data(),
              first.running.size());
        place(&m.kv_off, &m.kv_len, &m.kv_crc, first.kv_append.data(), first.kv_append.size());
        place(&m.pooled_off, &m.pooled_len, &m.pooled_crc, first.pooled_append.data(),
              first.pooled_append.size());
        if (cursor != manifest_off) return fail("session layout mismatch");
        m.history_sha = sha256_32(first.history_append.data(), hist_len);
        const auto manifest_raw = encode_manifest(m);
        const auto manifest_sha = sha256_32(manifest_raw.data(), manifest_raw.size());

        SessionSuperblock sb;
        sb.generation = 1;
        sb.committed_end = committed_end;
        sb.manifest_off = manifest_off;
        sb.geometry = geometry;
        sb.pos = first.pos;
        sb.history_bytes = hist_len;
        sb.kv_bytes = first.kv_append.size();
        sb.pooled_bytes = first.pooled_append.size();
        sb.session_key = session_key;
        sb.fingerprint = fingerprint;
        sb.manifest_sha = manifest_sha;
        sb.history_sha = m.history_sha;
        const auto sb_raw = encode_superblock(sb);

        static std::atomic<uint64_t> seq{0};
        const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
                                "." + std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) return fail("session open temp failed");
        (void)::fchmod(fd, 0600);
        std::array<uint8_t, kSuperBytes> zero_slot{};
        bool ok = write_exact_at(fd, 0, sb_raw.data(), sb_raw.size()) &&
                  write_exact_at(fd, kSuperBytes, zero_slot.data(), zero_slot.size());
        auto write_chunk = [&](uint64_t off, const void* data, std::size_t n) {
            return n == 0 || write_exact_at(fd, off, data, n);
        };
        ok = ok && write_chunk(m.history_off, first.history_append.data(), hist_len) &&
             write_chunk(m.running_off, first.running.data(), first.running.size()) &&
             write_chunk(m.kv_off, first.kv_append.data(), first.kv_append.size()) &&
             write_chunk(m.pooled_off, first.pooled_append.data(), first.pooled_append.size()) &&
             write_exact_at(fd, manifest_off, manifest_raw.data(), manifest_raw.size()) &&
             ::fsync(fd) == 0;
        if (::close(fd) != 0) ok = false;
        if (!ok) {
            ::unlink(tmp.c_str());
            return fail("session write failed");
        }
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return fail("session rename failed");
        }
        base_detail::fsync_parent_dir(path);
        if (info) {
            info->generation = 1;
            info->pos = first.pos;
            info->file_bytes = committed_end;
            info->committed_end = committed_end;
            info->history_bytes = hist_len;
            info->kv_bytes = first.kv_append.size();
            info->pooled_bytes = first.pooled_append.size();
            info->running_bytes = geometry.running_bytes;
            info->manifest_count = 1;
            info->fallback_used = false;
            info->slot = 0;
        }
        return true;
    }

    static bool probe(const std::string& path, SessionSnapshotGeometry* geometry_out,
                      std::array<uint8_t, 32>* fingerprint_out = nullptr,
                      std::array<uint8_t, 32>* session_key_out = nullptr,
                      SessionSnapshotInfo* info_out = nullptr, std::string* why = nullptr) {
        using namespace session_detail;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (why) *why = "session open failed";
            return false;
        }
        uint64_t file_size = 0;
        if (!stat_regular_fd(fd, &file_size, why)) {
            ::close(fd);
            return false;
        }
        if (file_size < kPayloadOff) {
            ::close(fd);
            if (why) *why = "session file too small";
            return false;
        }
        std::array<uint8_t, kPayloadOff> raw{};
        if (!read_exact_at(fd, 0, raw.data(), raw.size())) {
            ::close(fd);
            if (why) *why = "session header read failed";
            return false;
        }
        SessionSuperblock valid[2];
        bool ok_slot[2] = {false, false};
        for (int s = 0; s < 2; ++s)
            ok_slot[s] = decode_superblock(raw.data() + s * kSuperBytes, kSuperBytes, &valid[s],
                                           nullptr);
        int order[2] = {0, 1};
        if (ok_slot[1] && (!ok_slot[0] || valid[1].generation > valid[0].generation)) {
            order[0] = 1;
            order[1] = 0;
        }
        SessionSuperblock best;
        ChainState chain;
        int best_slot = -1;
        bool have = false;
        std::string last_why = "no valid session header";
        for (int k = 0; k < 2; ++k) {
            const int s = order[k];
            if (!ok_slot[s]) continue;
            ChainState c;
            std::string cwhy;
            if (!validate_manifest_chain(fd, file_size, valid[s], &c, &cwhy)) {
                last_why = cwhy;
                continue;
            }
            best = valid[s];
            best_slot = s;
            chain = std::move(c);
            have = true;
            break;
        }
        if (!have) {
            ::close(fd);
            if (why) *why = last_why.c_str();
            return false;
        }
        ::close(fd);
        if (geometry_out) *geometry_out = best.geometry;
        if (fingerprint_out) *fingerprint_out = best.fingerprint;
        if (session_key_out) *session_key_out = best.session_key;
        if (info_out) {
            info_out->generation = best.generation;
            info_out->pos = best.pos;
            info_out->file_bytes = file_size;
            info_out->committed_end = best.committed_end;
            info_out->history_bytes = best.history_bytes;
            info_out->kv_bytes = best.kv_bytes;
            info_out->pooled_bytes = best.pooled_bytes;
            info_out->running_bytes = best.geometry.running_bytes;
            info_out->manifest_count = chain.manifests.size();
            info_out->fallback_used = false;
            info_out->slot = best_slot;
        }
        return true;
    }

    static bool append(const std::string& path, const SessionSnapshotDelta& delta,
                       SessionSnapshotInfo* info_out = nullptr, std::string* why = nullptr) {
        using namespace session_detail;
        auto fail = [&](const char* msg) {
            if (why) *why = msg;
            return false;
        };
        if (path.empty()) return fail("bad session path");
        const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) return fail("session open failed");
        uint64_t file_size = 0;
        if (!stat_regular_fd(fd, &file_size, why)) {
            ::close(fd);
            return false;
        }
        if (file_size < kPayloadOff) {
            ::close(fd);
            return fail("session file too small");
        }
        std::array<uint8_t, kPayloadOff> raw{};
        if (!read_exact_at(fd, 0, raw.data(), raw.size())) {
            ::close(fd);
            return fail("session header read failed");
        }
        SessionSuperblock candidates[2];
        bool valid[2] = {false, false};
        for (int s = 0; s < 2; ++s)
            valid[s] = decode_superblock(raw.data() + s * kSuperBytes, kSuperBytes, &candidates[s],
                                         nullptr);
        int order[2] = {0, 1};
        if (valid[1] && (!valid[0] || candidates[1].generation > candidates[0].generation)) {
            order[0] = 1;
            order[1] = 0;
        }
        bool have = false;
        SessionSuperblock sb;
        ChainState chain;
        std::string chain_why;
        for (int k = 0; k < 2; ++k) {
            const int s = order[k];
            if (!valid[s]) continue;
            ChainState c;
            if (!validate_manifest_chain(fd, file_size, candidates[s], &c, &chain_why)) continue;
            sb = candidates[s];
            chain = std::move(c);
            have = true;
            break;
        }
        if (!have) {
            ::close(fd);
            return fail(chain_why.empty() ? "no valid session header" : chain_why.c_str());
        }
        const SessionSnapshotGeometry& geom = sb.geometry;
        if (delta.pos < sb.pos || delta.pos <= 0 || delta.pos > geom.max_ctx) {
            ::close(fd);
            return fail("bad session append position");
        }
        const uint64_t delta_tokens = static_cast<uint64_t>(delta.pos - sb.pos);
        if (delta.history_append.size() != delta_tokens) {
            ::close(fd);
            return fail("session append history size mismatch");
        }
        for (int32_t t : delta.history_append) {
            if (t < 0) {
                ::close(fd);
                return fail("negative session history token");
            }
        }
        if (!delta.running.empty() && delta.running.size() != geom.running_bytes) {
            ::close(fd);
            return fail("session append running size mismatch");
        }
        if (delta.history_append.empty() && delta.running.empty() && delta.kv_append.empty() &&
            delta.pooled_append.empty()) {
            ::close(fd);
            return fail("empty session append");
        }
        if (delta.kv_append.size() > kMaxPayloadBytes ||
            delta.pooled_append.size() > kMaxPayloadBytes) {
            ::close(fd);
            return fail("session append payload too large");
        }
        // Reconstruct cumulative history (small relative to KV) to update the cumulative SHA-256.
        std::vector<uint8_t> hist_bytes(static_cast<std::size_t>(delta_tokens * sizeof(int32_t)));
        // First capture previous cumulative history from the chain (already validated metadata).
        std::vector<uint8_t> prev_hist(static_cast<std::size_t>(sb.history_bytes));
        {
            uint64_t hcursor = 0;
            for (const SessionManifest& m : chain.manifests) {
                if (m.history_len == 0) continue;
                if (m.history_off > sb.committed_end || m.history_len > sb.committed_end - m.history_off ||
                    hcursor + m.history_len > prev_hist.size()) {
                    ::close(fd);
                    return fail("session history region out of range");
                }
                if (!read_exact_at(fd, m.history_off, prev_hist.data() + hcursor, m.history_len)) {
                    ::close(fd);
                    return fail("session history read failed");
                }
                if (base_detail::crc32c_update(0, prev_hist.data() + hcursor, m.history_len) !=
                    m.history_crc) {
                    ::close(fd);
                    return fail("session history chunk crc mismatch");
                }
                hcursor += m.history_len;
            }
            if (hcursor != prev_hist.size()) {
                ::close(fd);
                return fail("session history size mismatch");
            }
            if (sha256_32(prev_hist.data(), prev_hist.size()) != sb.history_sha) {
                ::close(fd);
                return fail("session history sha mismatch");
            }
        }
        if (!delta.history_append.empty()) {
            std::memcpy(hist_bytes.data(),
                        reinterpret_cast<const uint8_t*>(delta.history_append.data()),
                        delta_tokens * sizeof(int32_t));
        }
        const uint64_t hist_len = delta_tokens * sizeof(int32_t);
        const uint64_t new_hist_total = sb.history_bytes + hist_len;
        const uint64_t new_kv_total = sb.kv_bytes + delta.kv_append.size();
        const uint64_t new_pooled_total = sb.pooled_bytes + delta.pooled_append.size();
        if (new_hist_total + new_kv_total + new_pooled_total + geom.running_bytes > kMaxPayloadBytes) {
            ::close(fd);
            return fail("session payload too large");
        }
        std::vector<uint8_t> new_hist_all;
        try {
            new_hist_all.reserve(static_cast<std::size_t>(new_hist_total));
            new_hist_all.insert(new_hist_all.end(), prev_hist.begin(), prev_hist.end());
            new_hist_all.insert(new_hist_all.end(), hist_bytes.begin(), hist_bytes.end());
        } catch (const std::exception&) {
            ::close(fd);
            return fail("session history allocation failed");
        }

        const uint64_t base_cursor = sb.committed_end;
        if (file_size > base_cursor) {
            if (::ftruncate(fd, static_cast<off_t>(base_cursor)) != 0) {
                ::close(fd);
                return fail("session trailing truncate failed");
            }
        }
        SessionManifest m;
        m.generation = sb.generation + 1;
        m.prev_manifest_off = sb.manifest_off;
        m.prev_manifest_sha = sb.manifest_sha;
        m.pos = delta.pos;
        m.history_append_tokens = static_cast<uint32_t>(delta_tokens);
        uint64_t cursor = base_cursor;
        auto place = [&](uint64_t* off, uint64_t* len, uint32_t* crc, const void* data,
                         std::size_t n) {
            if (n == 0) {
                *off = 0;
                *len = 0;
                *crc = 0;
                return;
            }
            *off = cursor;
            *len = n;
            *crc = base_detail::crc32c_update(0, data, n);
            cursor += n;
        };
        place(&m.history_off, &m.history_len, &m.history_crc, hist_bytes.data(), hist_len);
        place(&m.running_off, &m.running_len, &m.running_crc, delta.running.data(),
              delta.running.size());
        place(&m.kv_off, &m.kv_len, &m.kv_crc, delta.kv_append.data(), delta.kv_append.size());
        place(&m.pooled_off, &m.pooled_len, &m.pooled_crc, delta.pooled_append.data(),
              delta.pooled_append.size());
        m.history_sha = sha256_32(new_hist_all.data(), new_hist_all.size());
        const auto manifest_raw = encode_manifest(m);
        const uint64_t manifest_off = cursor;
        const uint64_t committed_end = manifest_off + kManifestBytes;
        if (cursor < base_cursor || committed_end < manifest_off ||
            committed_end > kPayloadOff + kMaxPayloadBytes + 64ull * 1024 * 1024) {
            ::close(fd);
            return fail("session append size overflow");
        }
        bool ok = true;
        auto write_chunk = [&](uint64_t off, const void* data, std::size_t n) {
            return n == 0 || write_exact_at(fd, off, data, n);
        };
        ok = ok && write_chunk(m.history_off, hist_bytes.data(), hist_len) &&
             write_chunk(m.running_off, delta.running.data(), delta.running.size()) &&
             write_chunk(m.kv_off, delta.kv_append.data(), delta.kv_append.size()) &&
             write_chunk(m.pooled_off, delta.pooled_append.data(), delta.pooled_append.size()) &&
             write_exact_at(fd, manifest_off, manifest_raw.data(), manifest_raw.size()) &&
             ::fsync(fd) == 0;
        if (!ok) {
            ::close(fd);
            return fail("session append write failed");
        }
        SessionSuperblock next;
        next.generation = m.generation;
        next.committed_end = committed_end;
        next.manifest_off = manifest_off;
        next.geometry = geom;
        next.pos = delta.pos;
        next.history_bytes = new_hist_total;
        next.kv_bytes = new_kv_total;
        next.pooled_bytes = new_pooled_total;
        next.session_key = sb.session_key;
        next.fingerprint = sb.fingerprint;
        next.manifest_sha = sha256_32(manifest_raw.data(), manifest_raw.size());
        next.history_sha = m.history_sha;
        const auto next_raw = encode_superblock(next);
        const int next_slot = (static_cast<int>(m.generation - 1)) & 1;
        if (!write_exact_at(fd, static_cast<uint64_t>(next_slot) * kSuperBytes, next_raw.data(),
                            next_raw.size()) ||
            ::fsync(fd) != 0) {
            ::close(fd);
            return fail("session metadata commit failed");
        }
        ::close(fd);
        if (info_out) {
            info_out->generation = next.generation;
            info_out->pos = next.pos;
            info_out->file_bytes = committed_end;
            info_out->committed_end = committed_end;
            info_out->history_bytes = new_hist_total;
            info_out->kv_bytes = new_kv_total;
            info_out->pooled_bytes = new_pooled_total;
            info_out->running_bytes = geom.running_bytes;
            info_out->manifest_count = chain.manifests.size() + 1;
            info_out->fallback_used = false;
            info_out->slot = next_slot;
        }
        return true;
    }

    static bool load(const std::string& path, const SessionSnapshotGeometry& expected_geometry,
                     const std::array<uint8_t, 32>& expected_fingerprint, SessionSnapshot* out,
                     SessionSnapshotInfo* info_out = nullptr,
                     const std::array<uint8_t, 32>* expected_session_key = nullptr,
                     bool allow_previous = true, std::string* why = nullptr) {
        using namespace session_detail;
        auto fail = [&](const char* msg) {
            if (why) *why = msg;
            return false;
        };
        if (!session_snapshot_geometry_valid(expected_geometry, why)) return false;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return fail("session open failed");
        uint64_t file_size = 0;
        if (!stat_regular_fd(fd, &file_size, why)) {
            ::close(fd);
            return false;
        }
        if (file_size < kPayloadOff) {
            ::close(fd);
            return fail("session file too small");
        }
        std::array<uint8_t, kPayloadOff> raw{};
        if (!read_exact_at(fd, 0, raw.data(), raw.size())) {
            ::close(fd);
            return fail("session header read failed");
        }
        struct Candidate {
            SessionSuperblock sb;
            int slot = 0;
        };
        std::vector<Candidate> valid;
        bool other_nonzero_invalid = false;
        for (int s = 0; s < 2; ++s) {
            const uint8_t* slotp = raw.data() + s * kSuperBytes;
            bool any_nonzero = false;
            for (std::size_t i = 0; i < kSuperBytes; ++i)
                if (slotp[i] != 0) {
                    any_nonzero = true;
                    break;
                }
            SessionSuperblock sb;
            if (decode_superblock(slotp, kSuperBytes, &sb, nullptr)) {
                valid.push_back({sb, s});
            } else if (any_nonzero) {
                other_nonzero_invalid = true;
            }
        }
        if (valid.empty()) {
            ::close(fd);
            return fail("no valid session header");
        }
        std::sort(valid.begin(), valid.end(), [](const Candidate& a, const Candidate& b) {
            if (a.sb.generation != b.sb.generation) return a.sb.generation > b.sb.generation;
            return a.slot < b.slot;
        });
        auto compatible = [&](const SessionSuperblock& sb) {
            if (!session_snapshot_geometry_equal(sb.geometry, expected_geometry)) return false;
            if (sb.fingerprint != expected_fingerprint) return false;
            if (expected_session_key && sb.session_key != *expected_session_key) return false;
            return true;
        };
        // A valid, highest-generation header that names another model/geometry/tag set is a
        // hard cross-model rejection; never silently fall back to a different identity.
        if (!compatible(valid.front().sb)) {
            ::close(fd);
            return fail("session geometry/model mismatch");
        }
        std::vector<Candidate> candidates;
        for (const auto& c : valid) {
            if (compatible(c.sb)) candidates.push_back(c);
        }
        std::string last_why = "session validation failed";
        for (std::size_t ci = 0; ci < candidates.size(); ++ci) {
            if (ci > 0 && !allow_previous) break;
            const Candidate& cand = candidates[ci];
            const SessionSuperblock& sb = cand.sb;
            if (sb.committed_end > file_size) {
                last_why = "session file truncated";
                continue;
            }
            ChainState chain;
            std::string chain_why;
            if (!validate_manifest_chain(fd, file_size, sb, &chain, &chain_why)) {
                last_why = chain_why;
                continue;
            }
            const std::size_t hist_bytes = static_cast<std::size_t>(sb.history_bytes);
            const std::size_t kv_bytes = static_cast<std::size_t>(sb.kv_bytes);
            const std::size_t pooled_bytes = static_cast<std::size_t>(sb.pooled_bytes);
            SessionSnapshot snap;
            try {
                snap.pos = sb.pos;
                snap.generation = sb.generation;
                snap.history.resize(static_cast<std::size_t>(sb.pos));
                snap.kv.resize(kv_bytes);
                snap.pooled.resize(pooled_bytes);
            } catch (const std::exception&) {
                last_why = "session allocation failed";
                continue;
            }
            bool ok = true;
            std::size_t hcur = 0, kcur = 0, pcur = 0;
            auto read_crc = [&](uint64_t off, uint64_t len, void* dst, uint32_t want_crc) -> bool {
                if (len == 0) return want_crc == 0;
                if (off > sb.committed_end || len > sb.committed_end - off) return false;
                if (!read_exact_at(fd, off, dst, static_cast<std::size_t>(len))) return false;
                return base_detail::crc32c_update(0, dst, static_cast<std::size_t>(len)) == want_crc;
            };
            for (const SessionManifest& m : chain.manifests) {
                if (!ok) break;
                if (m.history_len > 0) {
                    if (hcur + m.history_len > hist_bytes) {
                        ok = false;
                        break;
                    }
                    if (!read_crc(m.history_off, m.history_len,
                                  reinterpret_cast<uint8_t*>(snap.history.data()) + hcur,
                                  m.history_crc)) {
                        ok = false;
                        break;
                    }
                    hcur += static_cast<std::size_t>(m.history_len);
                }
                if (m.running_len > 0) {
                    if (m.running_len != sb.geometry.running_bytes) {
                        ok = false;
                        break;
                    }
                    try {
                        snap.running.resize(static_cast<std::size_t>(m.running_len));
                    } catch (const std::exception&) {
                        ok = false;
                        break;
                    }
                    if (!read_crc(m.running_off, m.running_len, snap.running.data(),
                                  m.running_crc)) {
                        ok = false;
                        break;
                    }
                }
                if (m.kv_len > 0) {
                    if (kcur + m.kv_len > kv_bytes) {
                        ok = false;
                        break;
                    }
                    if (!read_crc(m.kv_off, m.kv_len, snap.kv.data() + kcur, m.kv_crc)) {
                        ok = false;
                        break;
                    }
                    kcur += static_cast<std::size_t>(m.kv_len);
                }
                if (m.pooled_len > 0) {
                    if (pcur + m.pooled_len > pooled_bytes) {
                        ok = false;
                        break;
                    }
                    if (!read_crc(m.pooled_off, m.pooled_len, snap.pooled.data() + pcur,
                                  m.pooled_crc)) {
                        ok = false;
                        break;
                    }
                    pcur += static_cast<std::size_t>(m.pooled_len);
                }
            }
            if (!ok || hcur != hist_bytes || kcur != kv_bytes || pcur != pooled_bytes ||
                snap.running.size() != sb.geometry.running_bytes) {
                last_why = "session chunk validation failed";
                continue;
            }
            for (int32_t t : snap.history) {
                if (t < 0) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                last_why = "negative session history token";
                continue;
            }
            if (sha256_32(snap.history.data(), hist_bytes) != sb.history_sha ||
                chain.manifests.back().history_sha != sb.history_sha) {
                last_why = "session history sha mismatch";
                continue;
            }
            if (out) *out = std::move(snap);
            if (info_out) {
                info_out->generation = sb.generation;
                info_out->pos = sb.pos;
                info_out->file_bytes = file_size;
                info_out->committed_end = sb.committed_end;
                info_out->history_bytes = sb.history_bytes;
                info_out->kv_bytes = sb.kv_bytes;
                info_out->pooled_bytes = sb.pooled_bytes;
                info_out->running_bytes = sb.geometry.running_bytes;
                info_out->manifest_count = chain.manifests.size();
                info_out->fallback_used = ci > 0 || other_nonzero_invalid;
                info_out->slot = cand.slot;
            }
            ::close(fd);
            return true;
        }
        ::close(fd);
        return fail(last_why.c_str());
    }
};

// Bridge from an existing full BaseSnapshot (#760/#761) into an AES1 session file. The loaded
// session snapshot reproduces the exact canonical history/running/KV/pooled buffers; subsequent
// appends use the chunk/row delta API.
inline SessionSnapshotGeometry session_geometry_from_base_header(const BaseSnapshotHeader& h) {
    SessionSnapshotGeometry g;
    g.max_ctx = h.max_ctx;
    g.tp = h.tp;
    g.kv_tag = h.kv_q8;
    g.kv_layers = h.kv_layers;
    g.idx_layers = h.idx_layers;
    g.idx_pool_tag = h.idx_pool_fp8;
    g.kpool = h.kpool;
    g.running_bytes = h.running_bytes;
    return g;
}

inline bool write_session_snapshot_from_base(const std::string& path, const BaseSnapshot& snap,
                                             const std::array<uint8_t, 32>& fingerprint,
                                             const std::array<uint8_t, 32>& session_key,
                                             SessionSnapshotInfo* info = nullptr,
                                             std::string* why = nullptr) {
    BaseSnapshotHeader h;
    if (!validate_base_snapshot(snap, &h, why)) return false;
    if (snap.history.size() != static_cast<std::size_t>(h.pos)) {
        if (why) *why = "base history size mismatch";
        return false;
    }
    SessionSnapshotDelta first;
    first.pos = h.pos;
    first.history_append = snap.history;
    first.running.assign(snap.running.begin(), snap.running.end());
    first.kv_append.assign(snap.kv.begin(), snap.kv.end());
    first.pooled_append.assign(snap.pooled.begin(), snap.pooled.end());
    const SessionSnapshotGeometry geom = session_geometry_from_base_header(h);
    return SessionSnapshotFile::create(path, geom, fingerprint, session_key, first, info, why);
}

inline bool load_session_snapshot_as_base(const SessionSnapshot& s,
                                          const SessionSnapshotGeometry& geom,
                                          BaseSnapshot* out, std::string* why = nullptr) {
    if (!out) return false;
    if (s.pos <= 0 || s.pos > geom.max_ctx || s.history.size() != static_cast<std::size_t>(s.pos) ||
        s.running.size() != geom.running_bytes) {
        if (why) *why = "session snapshot shape mismatch";
        return false;
    }
    if (s.kv.size() > session_detail::kMaxPayloadBytes ||
        s.pooled.size() > session_detail::kMaxPayloadBytes) {
        if (why) *why = "session snapshot payload too large";
        return false;
    }
    BaseSnapshot b;
    b.history = s.history;
    b.running.assign(s.running.begin(), s.running.end());
    b.kv.assign(s.kv.begin(), s.kv.end());
    b.pooled.assign(s.pooled.begin(), s.pooled.end());
    BaseSnapshotHeader h;
    h.pos = s.pos;
    h.max_ctx = geom.max_ctx;
    h.tp = geom.tp;
    h.kv_q8 = geom.kv_tag;
    h.kv_layers = geom.kv_layers;
    h.idx_layers = geom.idx_layers;
    h.idx_pool_fp8 = geom.idx_pool_tag;
    h.kpool = geom.kpool;
    h.running_bytes = geom.running_bytes;
    h.kv_bytes = b.kv.size();
    h.pooled_bytes = b.pooled.size();
    h.payload_crc32c = base_snapshot_payload_crc(b);
    const auto enc = encode_base_snapshot_header(h);
    b.header.assign(enc.begin(), enc.end());
    if (!validate_base_snapshot(b, nullptr, why)) return false;
    *out = std::move(b);
    return true;
}

// Reference bounded directory/LRU policy for AES1 files. The caller owns the directory path,
// budget, key/fingerprint policy and whether the cache is enabled (default off). Only
// `<key-hex>.aes1` regular files are managed; foreign files (including `.aeb1`) are ignored.
class SessionSnapshotDiskCache {
public:
    SessionSnapshotDiskCache(std::string dir, uint64_t max_bytes, std::size_t max_entries)
        : dir_(std::move(dir)), max_bytes_(max_bytes), max_entries_(max_entries) {}

    bool init(std::string* why = nullptr) {
        entries_.clear();
        evicted_.clear();
        tick_ = 0;
        total_bytes_ = 0;
        if (dir_.empty()) {
            if (why) *why = "empty cache directory";
            return false;
        }
        if (::mkdir(dir_.c_str(), 0700) != 0 && errno != EEXIST) {
            if (why) *why = "cache mkdir failed";
            return false;
        }
        struct stat st{};
        if (::lstat(dir_.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) ||
            S_ISLNK(st.st_mode)) {
            if (why) *why = "cache path is not a directory";
            return false;
        }
        DIR* d = ::opendir(dir_.c_str());
        if (!d) {
            if (why) *why = "cache opendir failed";
            return false;
        }
        struct Scan {
            std::string name;
            uint64_t bytes;
            uint64_t mtime_ns;
        };
        std::vector<Scan> scans;
        while (struct dirent* e = ::readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() != 69 || name.compare(64, 5, ".aes1") != 0) continue;
            std::array<uint8_t, 32> key{};
            if (!session_detail::parse_hex32(name.substr(0, 64), &key)) continue;
            const std::string path = dir_ + "/" + name;
            struct stat fst{};
            if (::lstat(path.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode) ||
                S_ISLNK(fst.st_mode))
                continue;
            const uint64_t mtime_ns =
                static_cast<uint64_t>(fst.st_mtim.tv_sec) * 1000000000ull +
                static_cast<uint64_t>(fst.st_mtim.tv_nsec);
            scans.push_back({name.substr(0, 64), static_cast<uint64_t>(fst.st_size), mtime_ns});
        }
        ::closedir(d);
        std::sort(scans.begin(), scans.end(), [](const Scan& a, const Scan& b) {
            if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
            return a.name < b.name;
        });
        for (const auto& s : scans) {
            Entry e;
            e.path = dir_ + "/" + s.name + ".aes1";
            e.bytes = s.bytes;
            e.last_used = ++tick_;
            total_bytes_ += s.bytes;
            entries_[s.name] = std::move(e);
        }
        return true;
    }

    std::size_t entry_count() const { return entries_.size(); }
    uint64_t total_bytes() const { return total_bytes_; }
    std::vector<std::string> take_evicted() {
        auto v = std::move(evicted_);
        evicted_.clear();
        return v;
    }
    bool has(const std::array<uint8_t, 32>& key) const {
        return entries_.find(session_detail::hex32(key)) != entries_.end();
    }
    std::string path_for(const std::array<uint8_t, 32>& key) const {
        return dir_ + "/" + session_detail::hex32(key) + ".aes1";
    }

    bool put(const std::array<uint8_t, 32>& key, const SessionSnapshotGeometry& geometry,
             const std::array<uint8_t, 32>& fingerprint, const SessionSnapshotDelta& first,
             SessionSnapshotInfo* info = nullptr, std::string* why = nullptr) {
        using namespace session_detail;
        if (!session_snapshot_geometry_valid(geometry, why)) return false;
        if (max_entries_ == 0 || max_bytes_ == 0) {
            if (why) *why = "cache capacity is zero";
            return false;
        }
        if (first.pos <= 0 || first.history_append.size() != static_cast<std::size_t>(first.pos) ||
            first.running.size() != geometry.running_bytes) {
            if (why) *why = "bad first session delta";
            return false;
        }
        const uint64_t hist_len = static_cast<uint64_t>(first.history_append.size()) * 4u;
        if (hist_len + first.running.size() + first.kv_append.size() + first.pooled_append.size() >
            kMaxPayloadBytes) {
            if (why) *why = "session payload too large";
            return false;
        }
        const uint64_t new_bytes = kPayloadOff + hist_len + first.running.size() +
                                   first.kv_append.size() + first.pooled_append.size() +
                                   kManifestBytes;
        if (new_bytes > max_bytes_) {
            if (why) *why = "session exceeds cache byte budget";
            return false;
        }
        const std::string hex = hex32(key);
        auto it = entries_.find(hex);
        const uint64_t replacing = it == entries_.end() ? 0 : it->second.bytes;
        if (!make_room(new_bytes, replacing, hex, true, why)) return false;
        const std::string path = path_for(key);
        if (!SessionSnapshotFile::create(path, geometry, fingerprint, key, first, info, why))
            return false;
        uint64_t actual = new_bytes;
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0 && st.st_size >= 0)
            actual = static_cast<uint64_t>(st.st_size);
        if (it != entries_.end()) {
            total_bytes_ -= it->second.bytes;
            it->second.bytes = actual;
            it->second.last_used = ++tick_;
            total_bytes_ += actual;
        } else {
            Entry e;
            e.path = path;
            e.bytes = actual;
            e.last_used = ++tick_;
            entries_[hex] = std::move(e);
            total_bytes_ += actual;
        }
        return true;
    }

    bool append(const std::array<uint8_t, 32>& key, const SessionSnapshotDelta& delta,
                SessionSnapshotInfo* info = nullptr, std::string* why = nullptr) {
        using namespace session_detail;
        const std::string hex = hex32(key);
        auto it = entries_.find(hex);
        if (it == entries_.end()) {
            if (why) *why = "session key not in cache";
            return false;
        }
        if (delta.history_append.size() > (1u << 26) || delta.running.size() > kMaxPayloadBytes ||
            delta.kv_append.size() > kMaxPayloadBytes ||
            delta.pooled_append.size() > kMaxPayloadBytes) {
            if (why) *why = "session append payload too large";
            return false;
        }
        SessionSnapshotInfo probe_info;
        if (!SessionSnapshotFile::probe(it->second.path, nullptr, nullptr, nullptr, &probe_info,
                                        why))
            return false;
        const uint64_t add = static_cast<uint64_t>(delta.history_append.size()) * 4u +
                             delta.running.size() + delta.kv_append.size() +
                             delta.pooled_append.size() + kManifestBytes;
        const uint64_t new_bytes = probe_info.committed_end + add;
        if (new_bytes > max_bytes_) {
            if (why) *why = "session exceeds cache byte budget";
            return false;
        }
        if (!make_room(new_bytes, it->second.bytes, hex, false, why)) return false;
        it = entries_.find(hex);
        if (it == entries_.end()) {
            if (why) *why = "session key evicted";
            return false;
        }
        if (!SessionSnapshotFile::append(it->second.path, delta, info, why)) return false;
        uint64_t actual = new_bytes;
        struct stat st{};
        if (::stat(it->second.path.c_str(), &st) == 0 && st.st_size >= 0)
            actual = static_cast<uint64_t>(st.st_size);
        if (actual > max_bytes_) {
            // Restore accounting safety: remove the oversized file rather than leave the cache
            // over budget.
            ::unlink(it->second.path.c_str());
            total_bytes_ -= it->second.bytes;
            entries_.erase(it);
            if (why) *why = "session cache budget invariant failed";
            return false;
        }
        total_bytes_ -= it->second.bytes;
        it->second.bytes = actual;
        it->second.last_used = ++tick_;
        total_bytes_ += actual;
        return true;
    }

    bool load(const std::array<uint8_t, 32>& key, const SessionSnapshotGeometry& geometry,
              const std::array<uint8_t, 32>& fingerprint, SessionSnapshot* out = nullptr,
              SessionSnapshotInfo* info = nullptr, std::string* why = nullptr) {
        const std::string hex = session_detail::hex32(key);
        auto it = entries_.find(hex);
        if (it == entries_.end()) {
            if (why) *why = "session key not in cache";
            return false;
        }
        const std::array<uint8_t, 32>* expected_key = &key;
        if (!SessionSnapshotFile::load(it->second.path, geometry, fingerprint, out, info,
                                       expected_key, true, why))
            return false;
        it->second.last_used = ++tick_;
        (void)::utimensat(AT_FDCWD, it->second.path.c_str(), nullptr, 0);
        return true;
    }

    bool remove(const std::array<uint8_t, 32>& key) {
        const std::string hex = session_detail::hex32(key);
        auto it = entries_.find(hex);
        if (it == entries_.end()) return false;
        ::unlink(it->second.path.c_str());
        total_bytes_ -= it->second.bytes;
        entries_.erase(it);
        return true;
    }

private:
    struct Entry {
        std::string path;
        uint64_t bytes = 0;
        uint64_t last_used = 0;
    };

    bool make_room(uint64_t new_bytes, uint64_t replacing_bytes, const std::string& keep_hex,
                   bool adding_entry, std::string* why) {
        if (new_bytes > max_bytes_) {
            if (why) *why = "session exceeds cache byte budget";
            return false;
        }
        auto over = [&]() {
            const uint64_t projected = total_bytes_ - replacing_bytes + new_bytes;
            const std::size_t count =
                entries_.size() + (adding_entry && entries_.find(keep_hex) == entries_.end() ? 1 : 0);
            return projected > max_bytes_ || count > max_entries_;
        };
        while (over()) {
            auto victim = entries_.end();
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->first == keep_hex) continue;
                if (victim == entries_.end() || it->second.last_used < victim->second.last_used)
                    victim = it;
            }
            if (victim == entries_.end()) {
                if (why) *why = "session cache capacity cannot fit entry";
                return false;
            }
            ::unlink(victim->second.path.c_str());
            evicted_.push_back(victim->first);
            total_bytes_ -= victim->second.bytes;
            entries_.erase(victim);
        }
        return true;
    }

    std::string dir_;
    uint64_t max_bytes_ = 0;
    std::size_t max_entries_ = 0;
    std::map<std::string, Entry> entries_;
    std::vector<std::string> evicted_;
    uint64_t tick_ = 0;
    uint64_t total_bytes_ = 0;
};

} // namespace b70
