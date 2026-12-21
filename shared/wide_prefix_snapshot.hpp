#pragma once
// shared/wide_prefix_snapshot.hpp — host-testable, fail-closed per-slot prefix snapshots
// for dense wide Qwen4 (#129).
//
// A wide slot owns a disjoint slice of the positional KV slabs and the per-slot GDN/PLE
// running state. This header defines the portable snapshot payload/header contract and
// a bounded ordinary-host-RAM store. It changes no engine behavior and is also included
// by the GPU graph, which copies the payload to/from device only after full validation.
//
// Payload layout (little-endian token ids):
//   history  int32[prefix_pos]
//   running  per rank r: GDN conv slab, GDN SSM slab, PLE conv slabs
//   kv       per rank r: per full-attention layer (K data, V data, K scales, V scales,
//            and for q4v the per-slot K/V BF16 sink blocks)
// Ordinary std::vector storage only: no pinned or USG-host memory.

#include "base_snapshot.hpp"
#include "qsa_wide_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace b70 {
namespace wide_prefix {

enum class Guard : int {
    ok = 0,
    bad_header_size,
    bad_magic_version,
    corrupt_header,
    bad_geometry,
    bad_kv_tag,
    bad_slot,
    bad_pos,
    cross_slot,
    geometry_mismatch,
    state_size_mismatch,
    payload_size_mismatch,
    corrupt_payload,
    history_fingerprint_mismatch,
    bad_history,
    budget_exceeded,
};

inline const char* guard_name(Guard g) noexcept {
    switch (g) {
        case Guard::ok: return "ok";
        case Guard::bad_header_size: return "bad_header_size";
        case Guard::bad_magic_version: return "bad_magic_version";
        case Guard::corrupt_header: return "corrupt_header";
        case Guard::bad_geometry: return "bad_geometry";
        case Guard::bad_kv_tag: return "bad_kv_tag";
        case Guard::bad_slot: return "bad_slot";
        case Guard::bad_pos: return "bad_pos";
        case Guard::cross_slot: return "cross_slot";
        case Guard::geometry_mismatch: return "geometry_mismatch";
        case Guard::state_size_mismatch: return "state_size_mismatch";
        case Guard::payload_size_mismatch: return "payload_size_mismatch";
        case Guard::corrupt_payload: return "corrupt_payload";
        case Guard::history_fingerprint_mismatch: return "history_fingerprint_mismatch";
        case Guard::bad_history: return "bad_history";
        case Guard::budget_exceeded: return "budget_exceeded";
    }
    return "unknown";
}

inline constexpr uint32_t kHeaderMagic = 0x31535057u;  // "WPS1"
inline constexpr uint32_t kHeaderVersion = 1u;
inline constexpr std::size_t kHeaderBytes = 256;
inline constexpr std::size_t kHistoryShaHexBytes = 64;

struct WidePrefixHeader {
    uint32_t magic = kHeaderMagic;
    uint32_t version = kHeaderVersion;
    int32_t slot = -1;
    int32_t pos = 0;
    int32_t wide_slots = 0;
    int32_t slot_ctx = 0;
    int32_t dense_pos_limit = 0;
    int32_t kpool = 0;
    int32_t kv_tag = 0;        // 0 f16, 1 q8_0, 3 q4v revision 1
    int32_t kv_layers = 0;
    int32_t kv_heads = 0;      // local heads per rank
    int32_t head_dim = 0;
    int32_t tp = 0;
    int32_t rec_layers = 0;
    int32_t ple_layers = 0;
    uint64_t conv_bytes = 0;   // per rank, one slot's GDN conv slab
    uint64_t ssm_bytes = 0;    // per rank, one slot's GDN SSM slab
    uint64_t ple_bytes = 0;    // per rank, one slot's PLE conv slabs
    uint64_t kv_bytes = 0;     // per rank, one slot's positional KV rows
    uint64_t history_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
    std::array<char, kHistoryShaHexBytes> history_sha256{};
};

struct WidePrefixGeometry {
    int wide_slots = 0;
    int slot_ctx = 0;
    int dense_pos_limit = 0;
    int kpool = 0;
    int kv_tag = 0;
    int kv_layers = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int tp = 0;
    int rec_layers = 0;
    int ple_layers = 0;
    uint64_t conv_bytes = 0;
    uint64_t ssm_bytes = 0;
    uint64_t ple_bytes = 0;
};

struct WidePrefixSnapshot {
    std::vector<uint8_t> header;
    std::vector<int32_t> history;
    std::vector<uint8_t> running;
    std::vector<uint8_t> kv;

    std::size_t ram_bytes() const {
        return header.size() + history.size() * sizeof(int32_t) + running.size() + kv.size();
    }
};

struct WidePrefixKvLayerLayout {
    std::size_t k_data = 0;
    std::size_t v_data = 0;
    std::size_t k_sc = 0;
    std::size_t v_sc = 0;
    std::size_t k_sink = 0;
    std::size_t v_sink = 0;
    std::size_t total() const noexcept { return k_data + v_data + k_sc + v_sc + k_sink + v_sink; }
};

struct WidePrefixOffsets {
    std::size_t history_bytes = 0;
    std::size_t state_rank_bytes = 0;
    std::size_t running_bytes = 0;
    std::size_t kv_total_bytes = 0;
    std::size_t conv_bytes = 0;
    std::size_t ssm_bytes = 0;
    std::size_t ple_bytes = 0;
    std::size_t kv_bytes = 0;
    int tp = 0;

    std::size_t running_off() const noexcept { return history_bytes; }
    std::size_t conv_off(int r) const noexcept {
        return running_off() + static_cast<std::size_t>(r) * state_rank_bytes;
    }
    std::size_t ssm_off(int r) const noexcept { return conv_off(r) + conv_bytes; }
    std::size_t ple_off(int r) const noexcept { return ssm_off(r) + ssm_bytes; }
    std::size_t kv_rank_off(int r) const noexcept {
        return static_cast<std::size_t>(r) * kv_bytes;
    }
    std::size_t payload_bytes() const noexcept {
        return history_bytes + running_bytes + static_cast<std::size_t>(tp) * kv_bytes;
    }
};

inline bool wide_prefix_kv_layer_layout(int kv_tag, int kv_heads, int head_dim, int pos,
                                        WidePrefixKvLayerLayout* out,
                                        std::string* why = nullptr) {
    if (!out) return false;
    if (kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 || pos <= 0) {
        if (why) *why = "bad kv layer geometry";
        return false;
    }
    const std::size_t kv_dim = static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
    const std::size_t rows = static_cast<std::size_t>(pos);
    const std::size_t blks = kv_dim / 32u;
    WidePrefixKvLayerLayout l;
    if (kv_tag == 0) {
        l.k_data = rows * kv_dim * sizeof(uint16_t);
        l.v_data = l.k_data;
    } else if (kv_tag == 1) {
        l.k_data = rows * kv_dim;
        l.v_data = rows * kv_dim;
        l.k_sc = rows * blks * sizeof(uint16_t);
        l.v_sc = l.k_sc;
    } else if (kv_tag == 3) {
        if (head_dim != B70_KV_SINK_HD) {
            if (why) *why = "q4v requires head_dim 256 for sinks";
            return false;
        }
        l.k_data = rows * kv_dim;
        l.v_data = rows * (kv_dim / 2u);
        l.k_sc = rows * blks * sizeof(uint16_t);
        l.v_sc = l.k_sc;
        l.k_sink = static_cast<std::size_t>(B70_KV_SINK_POS) * kv_dim * sizeof(uint16_t);
        l.v_sink = l.k_sink;
    } else {
        if (why) *why = "bad kv tag";
        return false;
    }
    *out = l;
    return true;
}

inline Guard wide_prefix_check_geometry(const WidePrefixGeometry& g, std::string* why = nullptr) {
    auto fail = [&](Guard code, const char* msg) {
        if (why) *why = msg;
        return code;
    };
    if (g.wide_slots <= 1 || g.wide_slots > qsa_wide::kMaxWideSlots)
        return fail(Guard::bad_geometry, "wide_slots must be 2..64");
    if (g.slot_ctx <= 0 || g.dense_pos_limit <= 0 || g.dense_pos_limit > g.slot_ctx || g.kpool <= 0)
        return fail(Guard::bad_geometry, "bad slot/context geometry");
    const bool kv_tag_ok = (g.kv_tag == 0 || g.kv_tag == 1 || g.kv_tag == 3);
    if (!kv_tag_ok) return fail(Guard::bad_kv_tag, "bad kv tag");
    if (g.kv_layers < 0 || g.kv_heads <= 0 || g.head_dim <= 0 || (g.head_dim % 32) != 0 || g.tp <= 0 ||
        g.rec_layers < 0 || g.ple_layers < 0)
        return fail(Guard::bad_geometry, "bad layer/head/rank geometry");
    if (g.kv_tag == 3 && g.head_dim != B70_KV_SINK_HD)
        return fail(Guard::bad_geometry, "q4v requires head_dim 256");
    if ((g.rec_layers == 0 && (g.conv_bytes != 0 || g.ssm_bytes != 0)) ||
        (g.rec_layers > 0 && (g.conv_bytes == 0 || g.ssm_bytes == 0)))
        return fail(Guard::bad_geometry, "recurrent state size mismatch");
    if ((g.ple_layers == 0 && g.ple_bytes != 0) ||
        (g.ple_layers > 0 && (g.ple_bytes == 0 ||
         (g.ple_bytes % (static_cast<uint64_t>(g.ple_layers) * 9u * sizeof(float))) != 0)))
        return fail(Guard::bad_geometry, "PLE state size mismatch");
    return Guard::ok;
}

inline WidePrefixGeometry geometry_from_header(const WidePrefixHeader& h) {
    WidePrefixGeometry g;
    g.wide_slots = h.wide_slots;
    g.slot_ctx = h.slot_ctx;
    g.dense_pos_limit = h.dense_pos_limit;
    g.kpool = h.kpool;
    g.kv_tag = h.kv_tag;
    g.kv_layers = h.kv_layers;
    g.kv_heads = h.kv_heads;
    g.head_dim = h.head_dim;
    g.tp = h.tp;
    g.rec_layers = h.rec_layers;
    g.ple_layers = h.ple_layers;
    g.conv_bytes = h.conv_bytes;
    g.ssm_bytes = h.ssm_bytes;
    g.ple_bytes = h.ple_bytes;
    return g;
}

inline WidePrefixOffsets offsets_for_header(const WidePrefixHeader& h) {
    WidePrefixOffsets o;
    o.history_bytes = static_cast<std::size_t>(h.history_bytes);
    o.conv_bytes = static_cast<std::size_t>(h.conv_bytes);
    o.ssm_bytes = static_cast<std::size_t>(h.ssm_bytes);
    o.ple_bytes = static_cast<std::size_t>(h.ple_bytes);
    o.kv_bytes = static_cast<std::size_t>(h.kv_bytes);
    o.state_rank_bytes = o.conv_bytes + o.ssm_bytes + o.ple_bytes;
    o.tp = h.tp;
    o.running_bytes = o.state_rank_bytes * static_cast<std::size_t>(h.tp);
    o.kv_total_bytes = o.kv_bytes * static_cast<std::size_t>(h.tp);
    return o;
}

inline std::array<uint8_t, kHeaderBytes> encode_wide_prefix_header(const WidePrefixHeader& h) {
    std::array<uint8_t, kHeaderBytes> out{};
    auto* d = out.data();
    base_detail::put_u32(d + 0, h.magic);
    base_detail::put_u32(d + 4, h.version);
    base_detail::put_u32(d + 8, static_cast<uint32_t>(h.slot));
    base_detail::put_u32(d + 12, static_cast<uint32_t>(h.pos));
    base_detail::put_u32(d + 16, static_cast<uint32_t>(h.wide_slots));
    base_detail::put_u32(d + 20, static_cast<uint32_t>(h.slot_ctx));
    base_detail::put_u32(d + 24, static_cast<uint32_t>(h.dense_pos_limit));
    base_detail::put_u32(d + 28, static_cast<uint32_t>(h.kpool));
    base_detail::put_u32(d + 32, static_cast<uint32_t>(h.kv_tag));
    base_detail::put_u32(d + 36, static_cast<uint32_t>(h.kv_layers));
    base_detail::put_u32(d + 40, static_cast<uint32_t>(h.kv_heads));
    base_detail::put_u32(d + 44, static_cast<uint32_t>(h.head_dim));
    base_detail::put_u32(d + 48, static_cast<uint32_t>(h.tp));
    base_detail::put_u32(d + 52, static_cast<uint32_t>(h.rec_layers));
    base_detail::put_u32(d + 56, static_cast<uint32_t>(h.ple_layers));
    base_detail::put_u32(d + 60, 0);
    base_detail::put_u64(d + 64, h.conv_bytes);
    base_detail::put_u64(d + 72, h.ssm_bytes);
    base_detail::put_u64(d + 80, h.ple_bytes);
    base_detail::put_u64(d + 88, h.kv_bytes);
    base_detail::put_u64(d + 96, h.history_bytes);
    base_detail::put_u64(d + 104, h.payload_bytes);
    base_detail::put_u32(d + 112, h.payload_crc32c);
    base_detail::put_u32(d + 116, 0);
    std::memcpy(d + 120, h.history_sha256.data(), h.history_sha256.size());
    const uint32_t hc = base_detail::crc32c_update(0, d, kHeaderBytes);
    base_detail::put_u32(d + 116, hc);
    return out;
}

inline Guard decode_wide_prefix_header(const uint8_t* data, std::size_t n,
                                       WidePrefixHeader* out = nullptr,
                                       std::string* why = nullptr) {
    if (!data || n != kHeaderBytes) {
        if (why) *why = "bad header size";
        return Guard::bad_header_size;
    }
    const uint32_t want_crc = base_detail::get_u32(data + 116);
    std::array<uint8_t, kHeaderBytes> copy{};
    std::memcpy(copy.data(), data, kHeaderBytes);
    base_detail::put_u32(copy.data() + 116, 0);
    const uint32_t got_crc = base_detail::crc32c_update(0, copy.data(), kHeaderBytes);
    if (want_crc != got_crc) {
        if (why) *why = "header crc mismatch";
        return Guard::corrupt_header;
    }
    WidePrefixHeader h;
    h.magic = base_detail::get_u32(data + 0);
    h.version = base_detail::get_u32(data + 4);
    if (h.magic != kHeaderMagic || h.version != kHeaderVersion) {
        if (why) *why = "bad magic/version";
        return Guard::bad_magic_version;
    }
    h.slot = static_cast<int32_t>(base_detail::get_u32(data + 8));
    h.pos = static_cast<int32_t>(base_detail::get_u32(data + 12));
    h.wide_slots = static_cast<int32_t>(base_detail::get_u32(data + 16));
    h.slot_ctx = static_cast<int32_t>(base_detail::get_u32(data + 20));
    h.dense_pos_limit = static_cast<int32_t>(base_detail::get_u32(data + 24));
    h.kpool = static_cast<int32_t>(base_detail::get_u32(data + 28));
    h.kv_tag = static_cast<int32_t>(base_detail::get_u32(data + 32));
    h.kv_layers = static_cast<int32_t>(base_detail::get_u32(data + 36));
    h.kv_heads = static_cast<int32_t>(base_detail::get_u32(data + 40));
    h.head_dim = static_cast<int32_t>(base_detail::get_u32(data + 44));
    h.tp = static_cast<int32_t>(base_detail::get_u32(data + 48));
    h.rec_layers = static_cast<int32_t>(base_detail::get_u32(data + 52));
    h.ple_layers = static_cast<int32_t>(base_detail::get_u32(data + 56));
    h.conv_bytes = base_detail::get_u64(data + 64);
    h.ssm_bytes = base_detail::get_u64(data + 72);
    h.ple_bytes = base_detail::get_u64(data + 80);
    h.kv_bytes = base_detail::get_u64(data + 88);
    h.history_bytes = base_detail::get_u64(data + 96);
    h.payload_bytes = base_detail::get_u64(data + 104);
    h.payload_crc32c = base_detail::get_u32(data + 112);
    h.header_crc32c = want_crc;
    std::memcpy(h.history_sha256.data(), data + 120, h.history_sha256.size());
    if (out) *out = h;
    return Guard::ok;
}

inline uint32_t wide_prefix_payload_crc(const WidePrefixSnapshot& s) {
    uint32_t crc = 0;
    crc = base_detail::crc32c_update(crc, s.history.data(), s.history.size() * sizeof(int32_t));
    crc = base_detail::crc32c_update(crc, s.running.data(), s.running.size());
    crc = base_detail::crc32c_update(crc, s.kv.data(), s.kv.size());
    return crc;
}

inline Guard wide_prefix_fill_header(const WidePrefixGeometry& live, int slot, int pos,
                                     const std::vector<int32_t>& history,
                                     WidePrefixHeader* out,
                                     std::string* why = nullptr) {
    Guard g = wide_prefix_check_geometry(live, why);
    if (g != Guard::ok) return g;
    if (slot < 0 || slot >= live.wide_slots) {
        if (why) *why = "slot out of range";
        return Guard::bad_slot;
    }
    if (pos <= 0 || pos >= live.dense_pos_limit || pos > live.slot_ctx) {
        if (why) *why = "prefix position out of range";
        return Guard::bad_pos;
    }
    if (static_cast<int>(history.size()) != pos) {
        if (why) *why = "history length != pos";
        return Guard::bad_history;
    }
    for (int32_t t : history) {
        if (t < 0) {
            if (why) *why = "negative token id";
            return Guard::bad_history;
        }
    }
    WidePrefixKvLayerLayout lay;
    if (!wide_prefix_kv_layer_layout(live.kv_tag, live.kv_heads, live.head_dim, pos, &lay, why)) {
        if (live.kv_tag != 0 && live.kv_tag != 1 && live.kv_tag != 3) return Guard::bad_kv_tag;
        return Guard::bad_geometry;
    }
    WidePrefixHeader h;
    h.slot = slot;
    h.pos = pos;
    h.wide_slots = live.wide_slots;
    h.slot_ctx = live.slot_ctx;
    h.dense_pos_limit = live.dense_pos_limit;
    h.kpool = live.kpool;
    h.kv_tag = live.kv_tag;
    h.kv_layers = live.kv_layers;
    h.kv_heads = live.kv_heads;
    h.head_dim = live.head_dim;
    h.tp = live.tp;
    h.rec_layers = live.rec_layers;
    h.ple_layers = live.ple_layers;
    h.conv_bytes = live.conv_bytes;
    h.ssm_bytes = live.ssm_bytes;
    h.ple_bytes = live.ple_bytes;
    h.kv_bytes = static_cast<uint64_t>(live.kv_layers) * lay.total();
    h.history_bytes = static_cast<uint64_t>(pos) * sizeof(int32_t);
    const uint64_t state_rank = live.conv_bytes + live.ssm_bytes + live.ple_bytes;
    h.payload_bytes = h.history_bytes + static_cast<uint64_t>(live.tp) * (state_rank + h.kv_bytes);
    const std::string sha = sha256_hex(history.data(), history.size() * sizeof(int32_t));
    std::memcpy(h.history_sha256.data(), sha.data(), kHistoryShaHexBytes);
    if (out) *out = h;
    return Guard::ok;
}

inline Guard wide_prefix_validate_structure(const WidePrefixSnapshot& s,
                                            WidePrefixHeader* hdr_out = nullptr,
                                            std::string* why = nullptr) {
    WidePrefixHeader h;
    Guard g = decode_wide_prefix_header(s.header.data(), s.header.size(), &h, why);
    if (g != Guard::ok) return g;
    const WidePrefixGeometry geom = geometry_from_header(h);
    g = wide_prefix_check_geometry(geom, why);
    if (g != Guard::ok) return g;
    if (h.slot < 0 || h.slot >= h.wide_slots) {
        if (why) *why = "slot out of range";
        return Guard::bad_slot;
    }
    if (h.pos <= 0 || h.pos >= h.dense_pos_limit || h.pos > h.slot_ctx) {
        if (why) *why = "pos out of range";
        return Guard::bad_pos;
    }
    WidePrefixKvLayerLayout lay;
    if (!wide_prefix_kv_layer_layout(h.kv_tag, h.kv_heads, h.head_dim, h.pos, &lay, why)) {
        if (h.kv_tag != 0 && h.kv_tag != 1 && h.kv_tag != 3) return Guard::bad_kv_tag;
        return Guard::bad_geometry;
    }
    const uint64_t expect_kv = static_cast<uint64_t>(h.kv_layers) * lay.total();
    if (h.kv_bytes != expect_kv) {
        if (why) *why = "kv_bytes does not match geometry";
        return Guard::state_size_mismatch;
    }
    if (h.history_bytes != static_cast<uint64_t>(h.pos) * sizeof(int32_t)) {
        if (why) *why = "history_bytes does not match pos";
        return Guard::state_size_mismatch;
    }
    const uint64_t state_rank = h.conv_bytes + h.ssm_bytes + h.ple_bytes;
    const uint64_t expect_payload = h.history_bytes + static_cast<uint64_t>(h.tp) * (state_rank + h.kv_bytes);
    if (h.payload_bytes != expect_payload) {
        if (why) *why = "payload_bytes does not match geometry";
        return Guard::state_size_mismatch;
    }
    const WidePrefixOffsets off = offsets_for_header(h);
    if (s.history.size() != static_cast<std::size_t>(h.pos)) {
        if (why) *why = "history buffer size mismatch";
        return Guard::payload_size_mismatch;
    }
    if (s.running.size() != off.running_bytes || s.kv.size() != off.kv_total_bytes) {
        if (why) *why = "payload buffer size mismatch";
        return Guard::payload_size_mismatch;
    }
    for (int32_t t : s.history) {
        if (t < 0) {
            if (why) *why = "negative token id";
            return Guard::bad_history;
        }
    }
    if (hdr_out) *hdr_out = h;
    return Guard::ok;
}

inline Guard wide_prefix_geometry_ok(const WidePrefixHeader& h,
                                     const WidePrefixGeometry& live,
                                     int target_slot,
                                     std::string* why = nullptr) {
    Guard g = wide_prefix_check_geometry(live, why);
    if (g != Guard::ok) return g;
    if (target_slot < 0 || target_slot >= live.wide_slots) {
        if (why) *why = "target slot out of range";
        return Guard::bad_slot;
    }
    if (h.slot != target_slot) {
        if (why) *why = "snapshot originates from another slot";
        return Guard::cross_slot;
    }
    const bool same =
        h.wide_slots == live.wide_slots && h.slot_ctx == live.slot_ctx &&
        h.dense_pos_limit == live.dense_pos_limit && h.kpool == live.kpool &&
        h.kv_tag == live.kv_tag && h.kv_layers == live.kv_layers &&
        h.kv_heads == live.kv_heads && h.head_dim == live.head_dim &&
        h.tp == live.tp && h.rec_layers == live.rec_layers &&
        h.ple_layers == live.ple_layers && h.conv_bytes == live.conv_bytes &&
        h.ssm_bytes == live.ssm_bytes && h.ple_bytes == live.ple_bytes;
    if (!same) {
        if (why) *why = "snapshot geometry does not match the live graph";
        return Guard::geometry_mismatch;
    }
    return Guard::ok;
}

inline Guard wide_prefix_validate(const WidePrefixSnapshot& s,
                                  const WidePrefixGeometry& live,
                                  int target_slot,
                                  WidePrefixHeader* hdr_out = nullptr,
                                  std::string* why = nullptr) {
    WidePrefixHeader h;
    Guard g = wide_prefix_validate_structure(s, &h, why);
    if (g != Guard::ok) return g;
    g = wide_prefix_geometry_ok(h, live, target_slot, why);
    if (g != Guard::ok) return g;
    if (wide_prefix_payload_crc(s) != h.payload_crc32c) {
        if (why) *why = "payload crc mismatch";
        return Guard::corrupt_payload;
    }
    const std::string sha = sha256_hex(s.history.data(), s.history.size() * sizeof(int32_t));
    if (sha.size() != kHistoryShaHexBytes ||
        std::memcmp(sha.data(), h.history_sha256.data(), kHistoryShaHexBytes) != 0) {
        if (why) *why = "history fingerprint mismatch";
        return Guard::history_fingerprint_mismatch;
    }
    if (hdr_out) *hdr_out = h;
    return Guard::ok;
}

// Bounded ordinary-host-RAM per-slot snapshot store. Mirrors the checkpoint/base LRU
// rules (id-keyed, optional byte cap, deterministic oldest-first eviction).
class WidePrefixSnapshotStore {
public:
    WidePrefixSnapshotStore(int max_entries, std::size_t budget_bytes)
        : max_entries_(std::max(0, max_entries)), budget_(budget_bytes) {}

    int max_entries() const noexcept { return max_entries_; }
    std::size_t budget_bytes() const noexcept { return budget_; }
    int size() const noexcept { return static_cast<int>(entries_.size()); }
    std::size_t bytes() const noexcept {
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.reserved;
        return n;
    }

    WidePrefixSnapshot* put(int id, std::size_t need, std::vector<int>* evicted = nullptr) {
        if (max_entries_ <= 0 || id < 0) return nullptr;
        if (budget_ > 0 && need > budget_) return nullptr;
        Entry* existing = find_entry(id);
        if (existing) {
            if (budget_ == 0 || bytes() - existing->reserved + need <= budget_) {
                existing->reserved = need;
                existing->snap = WidePrefixSnapshot{};
                existing->used = ++clock_;
                return &existing->snap;
            }
            existing->reserved = 0;
            existing->snap = WidePrefixSnapshot{};
            while (budget_ > 0 && bytes() + need > budget_) {
                const int victim = lru_victim(id);
                if (victim < 0) break;
                if (evicted) evicted->push_back(entries_[static_cast<std::size_t>(victim)].id);
                entries_.erase(entries_.begin() + victim);
            }
            existing = find_entry(id);
            if (!existing || (budget_ > 0 && bytes() + need > budget_)) {
                if (existing) entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(
                    existing - entries_.data()));
                return nullptr;
            }
            existing->reserved = need;
            existing->used = ++clock_;
            return &existing->snap;
        }
        while (static_cast<int>(entries_.size()) >= max_entries_ ||
               (budget_ > 0 && bytes() + need > budget_)) {
            const int victim = lru_victim(id);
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

    WidePrefixSnapshot* find(int id) {
        Entry* e = find_entry(id);
        if (!e) return nullptr;
        e->used = ++clock_;
        return &e->snap;
    }

    const WidePrefixSnapshot* peek(int id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return &e.snap;
        }
        return nullptr;
    }

    bool drop(int id) {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id != id) continue;
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            return true;
        }
        return false;
    }

    void clear() { entries_.clear(); }

private:
    struct Entry {
        int id = -1;
        std::size_t reserved = 0;
        uint64_t used = 0;
        WidePrefixSnapshot snap;
    };

    Entry* find_entry(int id) {
        for (Entry& e : entries_) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    int lru_victim(int keep) const {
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

    int max_entries_ = 0;
    std::size_t budget_ = 0;
    uint64_t clock_ = 0;
    std::vector<Entry> entries_;
};

} // namespace wide_prefix
} // namespace b70
