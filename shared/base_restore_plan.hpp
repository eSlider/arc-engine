#pragma once
// shared/base_restore_plan.hpp — host-side coalescing plan for base snapshot restore (#121).
//
// The snapshot payload is a small set of contiguous host vectors, but the restore destinations are
// many separate device allocations (KV rows, scales, sinks, pooled indexer blocks and running
// state). Instead of issuing one pageable H2D copy per destination, the restore plans bounded
// contiguous host batches (at most `stage_bytes` each) that are uploaded to a reusable device
// staging buffer and scattered to the exact destinations by one small GPU kernel. This header is
// the pure host planning half: deterministic, bounded and testable without a GPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace b70 {

struct BaseRestoreSegment {
    const uint8_t* src = nullptr;
    void* dst = nullptr;
    std::size_t bytes = 0;
};

struct BaseRestorePlacement {
    std::size_t src_off = 0;   // offset inside the batch's host range
    void* dst = nullptr;
    std::size_t bytes = 0;
};

struct BaseRestoreBatch {
    const uint8_t* host = nullptr;
    std::size_t bytes = 0;
    std::vector<BaseRestorePlacement> placements;
};

inline std::vector<BaseRestoreBatch> plan_base_restore_batches(
        const std::vector<BaseRestoreSegment>& segments, std::size_t stage_bytes) {
    std::vector<BaseRestoreBatch> batches;
    if (stage_bytes == 0 || segments.empty()) return batches;

    // Split any destination longer than the staging bound into bounded pieces; the placement is
    // preserved byte-for-byte by advancing the destination pointer alongside the source.
    std::vector<BaseRestoreSegment> pieces;
    pieces.reserve(segments.size());
    for (const auto& s : segments) {
        if (!s.src || !s.dst || s.bytes == 0) continue;
        const uint8_t* src = s.src;
        uint8_t* dst = static_cast<uint8_t*>(s.dst);
        std::size_t left = s.bytes;
        while (left > 0) {
            const std::size_t take = std::min(left, stage_bytes);
            pieces.push_back(BaseRestoreSegment{src, dst, take});
            src += take;
            dst += take;
            left -= take;
        }
    }
    std::sort(pieces.begin(), pieces.end(), [](const BaseRestoreSegment& a, const BaseRestoreSegment& b) {
        const auto as = reinterpret_cast<std::uintptr_t>(a.src);
        const auto bs = reinterpret_cast<std::uintptr_t>(b.src);
        if (as != bs) return as < bs;
        return reinterpret_cast<std::uintptr_t>(a.dst) < reinterpret_cast<std::uintptr_t>(b.dst);
    });

    // Merge only exact byte-adjacent pieces into one bounded contiguous upload. Separate host
    // allocations are never bridged by a gap upload.
    for (const auto& p : pieces) {
        const auto p_addr = reinterpret_cast<std::uintptr_t>(p.src);
        if (!batches.empty()) {
            BaseRestoreBatch& b = batches.back();
            const auto b_addr = reinterpret_cast<std::uintptr_t>(b.host);
            if (p_addr == b_addr + b.bytes && b.bytes + p.bytes <= stage_bytes) {
                b.placements.push_back(BaseRestorePlacement{b.bytes, p.dst, p.bytes});
                b.bytes += p.bytes;
                continue;
            }
        }
        BaseRestoreBatch b;
        b.host = p.src;
        b.bytes = p.bytes;
        b.placements.push_back(BaseRestorePlacement{0, p.dst, p.bytes});
        batches.push_back(std::move(b));
    }
    return batches;
}

} // namespace b70
