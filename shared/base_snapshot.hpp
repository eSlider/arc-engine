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
// The snapshot is RAM-only by design (no disk path, no prompt text, no token ids outside the
// server's own token sequence check).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace b70 {

namespace base_detail {
// Castagnoli polynomial 0x1EDC6F41 reflected -> 0x82F63B78. Slicing-by-8 keeps the payload CRC on a
// 300 MiB base snapshot in the low milliseconds (the bitwise form took ~0.85 s and dominated restore).
struct Crc32cTables {
    uint32_t t[8][256];
    Crc32cTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b)
                c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
            t[0][i] = c;
        }
        for (int k = 1; k < 8; ++k) {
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

inline uint32_t crc32c_update(uint32_t crc, const void* data, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    const auto& t = crc32c_tables().t;
    uint32_t c = ~crc;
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
    if (base_snapshot_payload_crc(s) != h.payload_crc32c) {
        if (why) *why = "payload crc mismatch";
        return false;
    }
    if (hdr_out) *hdr_out = h;
    return true;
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
