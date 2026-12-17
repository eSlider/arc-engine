#pragma once
// b70-engine/src/models/qwen4_picture_cache_host.hpp — host-only picture registry/cache policy for the
// Qwen4 vision `I <key> <w> <h> <rgb file>` path. No SYCL: key lookup/refresh decision, LRU host-cap
// eviction, device-slab row planning, row-range publication/rollback and byte accounting. Shared by
// Qwen4Graph::add_picture and the CPU test suite (shared/test_shared_cpu.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace b70 {

template <class Grid>
class PictureCache {
public:
    static constexpr int32_t id0 = int32_t(1) << 30;
    static constexpr uint32_t key_span = (uint32_t(1) << 30) - 1;

    struct Pic {
        std::vector<float> rows;   // pageable fallback or lazy TP shadow
        float* d_rows = nullptr;   // owned by rank zero's slab
        int32_t first_id = 0;
        int count = 0;
        int grid_h = 0, grid_w = 0;   // merged rows per column / per row (count = grid_h * grid_w)
        std::string raw_content;
        uint64_t projector_id = 0;
        uint64_t used = 0;
    };

    struct Row {
        const float* data;
        int32_t end_id;
        Grid pic;
        uint32_t key = 0;
    };

    enum class LookupKind { Miss, Cached, Refresh };
    struct LookupResult {
        LookupKind kind = LookupKind::Miss;
        Pic* pic = nullptr;
    };

    int n_embd = 0;
    int tp = 1;
    bool external = false;
    float* slab = nullptr;
    size_t slab_count = 0;
    size_t host_cap = size_t(256) << 20;

    std::unordered_map<uint32_t, Pic> pics;
    std::unordered_map<int32_t, Row> rows;
    int32_t next_id = id0;
    size_t host_bytes = 0;
    uint64_t clock = 0;

    void configure(int n_embd_, int tp_, bool external_, float* slab_, size_t slab_count_, size_t host_cap_) noexcept {
        n_embd = n_embd_;
        tp = tp_;
        external = external_;
        slab = slab_;
        slab_count = slab_count_;
        host_cap = host_cap_;
    }

    uint64_t next_used() noexcept { return ++clock; }

    // Same key + same content + same projector is a cache hit (LRU is advanced here); same content
    // with another projector asks for a refresh; different content under a live key is a collision
    // that leaves the cached picture untouched.
    LookupResult lookup(uint32_t key, const std::string& raw_content, uint64_t projector_id, int key_value) {
        auto it = pics.find(key);
        if (it == pics.end()) return {};
        Pic& pic = it->second;
        if (pic.raw_content != raw_content)
            throw std::invalid_argument("image-id-collision: key " + std::to_string(key_value) +
                                        " holds another picture");
        if (pic.projector_id == projector_id) {
            pic.used = next_used();
            return {LookupKind::Cached, &pic};
        }
        return {LookupKind::Refresh, &pic};
    }

    void validate_host_cap(size_t bytes) const {
        if (bytes > host_cap)
            throw std::invalid_argument("picture rows exceed B70_QWEN4_VISION_HOST_MB");
    }

    void validate_id_space(bool refresh, int count) const {
        if (refresh) return;
        if (int64_t(next_id) + int64_t(count) > int64_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("Qwen4Graph: picture ID space exhausted");
    }

    bool has_row(int32_t id) const noexcept { return rows.count(id) != 0; }
    const Row* find_row(int32_t id) const noexcept {
        const auto it = rows.find(id);
        return it == rows.end() ? nullptr : &it->second;
    }
    Row& row_at(int32_t id) { return rows.at(id); }
    const Row& row_at(int32_t id) const { return rows.at(id); }
    Pic* find_pic(uint32_t key) noexcept {
        const auto it = pics.find(key);
        return it == pics.end() ? nullptr : &it->second;
    }
    const Pic* find_pic(uint32_t key) const noexcept {
        const auto it = pics.find(key);
        return it == pics.end() ? nullptr : &it->second;
    }
    Pic& pic_at(uint32_t key) { return pics.at(key); }
    const Pic& pic_at(uint32_t key) const { return pics.at(key); }

    Pic& emplace_new(uint32_t key, Pic&& pic) {
        return pics.emplace(key, std::move(pic)).first->second;
    }

    // Publish ids [first_id, first_id + count). External-vision rows always point to host memory:
    // the main graph's queues cannot consume the vision card's separate SYCL context.
    void insert_rows(const Pic& pic, uint32_t key, const Grid& grid) {
        const float* base = (!external && pic.d_rows) ? pic.d_rows : pic.rows.data();
        const int32_t end_id = pic.first_id + pic.count;
        for (int32_t id = pic.first_id; id < end_id; ++id) {
            const size_t offset = size_t(id - pic.first_id) * size_t(n_embd);
            rows.emplace(id, Row{base + offset, end_id, grid, key});
        }
    }

    void erase_rows(const Pic& pic) {
        for (int i = 0; i < pic.count; ++i) rows.erase(pic.first_id + i);
    }

    void retarget_rows(const Pic& pic) {
        for (int i = 0; i < pic.count; ++i)
            row_at(pic.first_id + i).data = pic.rows.data() + size_t(i) * size_t(n_embd);
    }

    void erase_pic(uint32_t key) { pics.erase(key); }
    void add_host_bytes(size_t bytes) noexcept { host_bytes += bytes; }

    size_t bytes_for_rows(int count) const noexcept {
        return size_t(count) * size_t(n_embd) * sizeof(float);
    }

    // Commit a newly published picture: advance the monotonic id space, account host bytes and trim
    // the host cache. External rows are always host-resident; TP shadows are budgeted up front even
    // when materialized lazily.
    void finish_new(Pic& pic, size_t bytes) {
        pic.used = next_used();
        next_id = pic.first_id + pic.count;
        if (external || !pic.d_rows || tp > 1) host_bytes += bytes;
        trim_host_cache();
    }

    // Pick a contiguous slab range for `elements` floats, in LRU order evicting resident pictures
    // into `victims` when no gap fits. Returns nullptr when the picture is larger than the slab.
    float* plan_slab(size_t elements, std::vector<Pic*>& victims) {
        if (elements > slab_count) return nullptr;
        std::vector<Pic*> residents;
        for (auto& entry : pics)
            if (entry.second.d_rows) residents.push_back(&entry.second);
        std::sort(residents.begin(), residents.end(), [](const Pic* a, const Pic* b) { return a->d_rows < b->d_rows; });
        for (;;) {
            size_t offset = 0;
            for (const Pic* pic : residents) {
                const size_t start = size_t(pic->d_rows - slab);
                if (start - offset >= elements) return slab + offset;
                offset = start + size_t(pic->count) * size_t(n_embd);
            }
            if (slab_count - offset >= elements) return slab + offset;
            const auto oldest = std::min_element(residents.begin(), residents.end(),
                                                 [](const Pic* a, const Pic* b) { return a->used < b->used; });
            victims.push_back(*oldest);
            residents.erase(oldest);
        }
    }

private:
    void trim_host_cache() {
        while (host_bytes > host_cap) {
            auto oldest = pics.end();
            for (auto it = pics.begin(); it != pics.end(); ++it) {
                if (!external && it->second.d_rows && tp == 1) continue;
                if (oldest == pics.end() || it->second.used < oldest->second.used) oldest = it;
            }
            const Pic& old = oldest->second;
            for (int i = 0; i < old.count; ++i) rows.erase(old.first_id + i);
            host_bytes -= bytes_for_rows(old.count);
            pics.erase(oldest);
        }
    }
};

}  // namespace b70
