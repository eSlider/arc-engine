#pragma once
// shared/vmm_kv.hpp — Level Zero virtual-memory KV backing: reserve VA once per rank,
// create 2 MiB physical pages and map them as positions grow.
//
// Why: today the KV of every full-attention layer is allocated at `max_ctx` up front
// (`qwen4_graph.hpp`, the `lw.k_q8` / `lw.k_f16` block), so a 262K profile pays
// ~1.6 GiB per rank even for a 4K prompt. A VMM pool reserves the address range but
// commits physical pages only for the rows actually written.
//
// Constraints, all enforced below:
//   * the queue must be in-order — ensure_committed() moves the mapping underneath
//     kernel launches that are already queued;
//   * the reservation is not USM: kernels address it as a plain global pointer
//     (kernels are the only writers); host<->device copies must bounce through a
//     regular sycl::malloc_device buffer, see vmm_copy_host_dev() in checkpoint paths;
//   * physical creation is charged against free VRAM with a reserve, so the engine
//     can never page itself into the spill path.
//
// Page size on B580 (NEO): granularity 2 MiB, so one page covers 3640 q8 rows of a
// 576 B row. Physical pages are recycled through a shared per-rank free list.

#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>
#if defined(__linux__) && __has_include(<level_zero/ze_api.h>)
#include <dlfcn.h>
#include <level_zero/ze_api.h>
#define B70_HAS_VMM_KV 1
#endif

#include "vmm_page_math.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {
#if defined(B70_HAS_VMM_KV)
namespace vmm_detail {

inline constexpr size_t min_page = 2ULL << 20;

// Host-only Level Zero lookup: no link-time driver dependency and no zeInit.
struct Api {
    void* handle = nullptr;
#define B70_VMM_SYMBOL(name) decltype(&name) name##_fn = nullptr
    B70_VMM_SYMBOL(zeVirtualMemQueryPageSize);
    B70_VMM_SYMBOL(zeVirtualMemReserve);
    B70_VMM_SYMBOL(zeVirtualMemFree);
    B70_VMM_SYMBOL(zePhysicalMemCreate);
    B70_VMM_SYMBOL(zePhysicalMemDestroy);
    B70_VMM_SYMBOL(zeVirtualMemMap);
    B70_VMM_SYMBOL(zeVirtualMemUnmap);
    B70_VMM_SYMBOL(zeVirtualMemSetAccessAttribute);
#undef B70_VMM_SYMBOL

    Api() {
        handle = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
        if (handle) {
#define B70_VMM_LOAD(name) name##_fn = reinterpret_cast<decltype(name##_fn)>(dlsym(handle, #name))
            B70_VMM_LOAD(zeVirtualMemQueryPageSize);
            B70_VMM_LOAD(zeVirtualMemReserve);
            B70_VMM_LOAD(zeVirtualMemFree);
            B70_VMM_LOAD(zePhysicalMemCreate);
            B70_VMM_LOAD(zePhysicalMemDestroy);
            B70_VMM_LOAD(zeVirtualMemMap);
            B70_VMM_LOAD(zeVirtualMemUnmap);
            B70_VMM_LOAD(zeVirtualMemSetAccessAttribute);
#undef B70_VMM_LOAD
        }
    }
    Api(const Api&) = delete;
    Api& operator=(const Api&) = delete;

    bool available() const noexcept {
        return zeVirtualMemQueryPageSize_fn && zeVirtualMemReserve_fn && zeVirtualMemFree_fn &&
               zePhysicalMemCreate_fn && zePhysicalMemDestroy_fn && zeVirtualMemMap_fn &&
               zeVirtualMemUnmap_fn && zeVirtualMemSetAccessAttribute_fn;
    }
};

inline void check(ze_result_t result, const char* op) {
    if (result != ZE_RESULT_SUCCESS)
        throw std::runtime_error(std::string(op) + " failed (Level Zero " +
                                 std::to_string(static_cast<uint32_t>(result)) + ")");
}

inline size_t round_up(size_t n, size_t alignment) {
    return vmm_page_math::round_up(n, alignment);
}

struct Native {
    ze_context_handle_t ctx;
    ze_device_handle_t dev;
    size_t granularity = 0;
    size_t page;

    Native(const sycl::queue& q, const Api& api) {
        constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
        if (q.get_backend() != backend || !api.available())
            throw std::runtime_error("Level Zero virtual memory unavailable");
        ctx = sycl::get_native<backend>(q.get_context());
        dev = sycl::get_native<backend>(q.get_device());
        check(api.zeVirtualMemQueryPageSize_fn(ctx, dev, min_page, &granularity),
              "zeVirtualMemQueryPageSize");
        if (!granularity) throw std::runtime_error("Level Zero returned zero page size");
        page = round_up(min_page, granularity);
    }
};

// Zeroing runs as a compute kernel on purpose: a copy/fill backend may classify a
// VMM reservation differently from a USM allocation. Every byte of every page,
// including a recycled one, is cleared before the page joins the committed prefix.
struct Clear {
    uint8_t* ptr;
    size_t bytes;
    void operator()(sycl::nd_item<1> it) const {
        const size_t block = it.get_global_linear_id();
        if (block < bytes / 16)
            sycl::vec<uint8_t, 16>(0).store(block, ptr);
        else if (block == bytes / 16)
            for (size_t i = 0; i < bytes % 16; ++i) ptr[block * 16 + i] = 0;
    }
};

} // namespace vmm_detail

// One pool owns a single VA reservation on one card and belongs to one in-order
// queue. Slots never move, so kernel pointers stay valid for the pool's lifetime.
class VmmKvPool {
    using Handle = ze_physical_mem_handle_t;
    struct State {
        sycl::queue queue;  // keeps the SYCL context/device behind the native handles alive
        vmm_detail::Api api;
        vmm_detail::Native native;
        size_t stride, va_bytes, cap_pages, reserve;
        void* base = nullptr;
        std::vector<std::vector<Handle>> slots;
        std::vector<Handle> free;
        size_t physical = 0, creates = 0;
        mutable std::mutex mutex;
        bool rollback_failed = false;

        void require_available() const {
            if (rollback_failed) throw std::logic_error("VMM unavailable after failed rollback");
        }
        auto lock() const {
            std::unique_lock guard(mutex);
            require_available();
            return guard;
        }

        State(sycl::queue& q, int count, size_t slot_bytes, size_t cap, size_t guard)
            : queue(q), native(q, api), stride(vmm_detail::round_up(slot_bytes, native.page)),
              cap_pages(cap / native.page), reserve(guard) {
            if (!q.is_in_order() || count <= 0 || !stride || !cap_pages)
                throw std::invalid_argument("VMM requires an in-order queue, slots, VA and a physical page");
            if (static_cast<size_t>(count) > std::numeric_limits<size_t>::max() / stride)
                throw std::overflow_error("VMM slot reservation overflow");
            slots.resize(static_cast<size_t>(count));
            va_bytes = stride * static_cast<size_t>(count);
            vmm_detail::check(api.zeVirtualMemReserve_fn(native.ctx, nullptr, va_bytes, &base),
                              "zeVirtualMemReserve");
        }

        void* addr(size_t slot, size_t index = 0) const noexcept {
            return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base) + slot * stride + index * native.page);
        }

        void create_pages(size_t n) {
            if (!n) return;
            const auto dev = queue.get_device();
            if (!dev.has(sycl::aspect::ext_intel_free_memory))
                throw std::runtime_error("VMM free VRAM unavailable (enable ZES_ENABLE_SYSMAN=1)");
            ze_physical_mem_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
            desc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
            desc.size = native.page;
            for (size_t left = n; left; --left) {
                const auto avail = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                if (avail < reserve || (avail - reserve) / native.page < left)
                    throw std::length_error("VMM device VRAM reserve exceeded");
                Handle h = nullptr;
                vmm_detail::check(api.zePhysicalMemCreate_fn(native.ctx, native.dev, &desc, &h),
                                  "zePhysicalMemCreate");
                free.push_back(h);  // capacity is reserved before the first driver call
                ++physical;
                ++creates;
            }
        }

        void unmap_to(size_t slot, size_t pages) {
            auto& mapped = slots[slot];
            while (mapped.size() > pages) {
                vmm_detail::check(api.zeVirtualMemUnmap_fn(native.ctx, addr(slot, mapped.size() - 1), native.page),
                                  "zeVirtualMemUnmap");
                free.push_back(mapped.back());
                mapped.pop_back();
            }
        }

        size_t trim(size_t target) {
            const size_t before = free.size();
            while (free.size() > target) {
                vmm_detail::check(api.zePhysicalMemDestroy_fn(native.ctx, free.back()), "zePhysicalMemDestroy");
                free.pop_back();
                --physical;
            }
            return (before - free.size()) * native.page;
        }

        State* pending_next = nullptr;

        // Exclusive teardown can restart at the first failed operation even after a
        // mapping rollback failed; a possibly mapped page is never destroyed.
        void close() {
            rollback_failed = true;
            queue.wait_and_throw();
            for (size_t s = 0; s < slots.size(); ++s) unmap_to(s, 0);
            if (base) {
                vmm_detail::check(api.zeVirtualMemFree_fn(native.ctx, base, va_bytes), "zeVirtualMemFree");
                base = nullptr;
            }
            trim(0);
        }
    };

    // No allocation in a destructor, even under host memory pressure: a failed close
    // is parked and retried by retry_pending_closes().
    inline static std::atomic<State*> pending_{nullptr};
    struct Retire {
        void operator()(State* p) const noexcept {
            try {
                if (p->base || p->physical) p->close();
                delete p;
            } catch (...) {
                std::fputs("VMM close failed; retaining context for retry_pending_closes()\n", stderr);
                p->pending_next = pending_.load();
                while (!pending_.compare_exchange_weak(p->pending_next, p)) {}
            }
        }
    };
    std::unique_ptr<State, Retire> state_;

    State& state() const {
        if (!state_) throw std::logic_error("VMM pool has been moved");
        return *state_;
    }

public:
    VmmKvPool(sycl::queue& q, int num_slots, size_t slot_va_bytes, size_t max_physical_bytes,
              size_t vram_reserve_bytes = 512ULL << 20)
        : state_(new State(q, num_slots, slot_va_bytes, max_physical_bytes, vram_reserve_bytes)) {}
    VmmKvPool(const VmmKvPool&) = delete;
    VmmKvPool& operator=(const VmmKvPool&) = delete;
    VmmKvPool(VmmKvPool&&) noexcept = default;
    VmmKvPool& operator=(VmmKvPool&&) noexcept = default;
    ~VmmKvPool() = default;

    // Checked, idempotent. After a failure only close() may be retried.
    void close() {
        if (!state_) return;
        state_->close();
        state_.reset();
    }

    static bool retry_pending_closes() noexcept {
        State* p = pending_.exchange(nullptr);
        while (p) {
            State* next = p->pending_next;
            Retire{}(p);
            p = next;
        }
        return pending_.load() == nullptr;
    }

    size_t page_size() const { return state().native.page; }
    size_t queried_page_size() const { return state().native.granularity; }
    size_t slot_va_size() const { return state().stride; }
    size_t committed_bytes(int slot) const {
        const auto& s = state();
        auto guard = s.lock();
        return s.slots.at(slot).size() * s.native.page;
    }
    size_t total_physical_allocated_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.physical * s.native.page;
    }
    size_t free_pool_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.free.size() * s.native.page;
    }
    size_t total_committed_bytes() const {
        const auto& s = state();
        auto guard = s.lock();
        return (s.physical - s.free.size()) * s.native.page;
    }
    size_t physical_create_count() const {
        const auto& s = state();
        auto guard = s.lock();
        return s.creates;
    }

    void* slot_ptr(int slot) const {
        const auto& s = state();
        auto guard = s.lock();
        (void)s.slots.at(slot);
        return s.addr(slot);
    }

    // Grows the committed prefix of `slot` to `needed_bytes`; returns the resulting
    // prefix. On failure the original prefix, free list and physical count are restored.
    size_t ensure_committed(int slot, size_t needed_bytes, bool zero_new = true) {
        auto& s = state();
        auto guard = s.lock();
        auto& mapped = s.slots.at(slot);
        if (needed_bytes > s.stride) throw std::length_error("VMM request exceeds slot VA");
        const size_t page = page_size();
        const size_t pages = vmm_page_math::pages_for_bytes(needed_bytes, page);
        const size_t before = mapped.size();
        if (pages <= before) return before * page;
        const size_t original_free = s.free.size();
        const size_t extra = pages - before;
        const size_t fresh = extra - std::min(extra, original_free);
        if (fresh > s.cap_pages - s.physical) throw std::length_error("VMM physical cap exceeded");
        mapped.reserve(pages);
        s.free.reserve(s.physical + fresh);  // release and rollback never allocate host memory
        bool clear_started = false;
        try {
            s.create_pages(fresh);
            while (mapped.size() < pages) {
                void* at = s.addr(slot, mapped.size());
                Handle h = s.free.back();
                auto rc = s.api.zeVirtualMemMap_fn(s.native.ctx, at, page, h, 0,
                                                   ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
                // NEO may register the mapping before makeResident fails: track the
                // handle even then so the rollback unmaps the VA.
                if (rc != ZE_RESULT_SUCCESS) {
                    auto undo = s.api.zeVirtualMemUnmap_fn(s.native.ctx, at, page);
                    if (undo != ZE_RESULT_SUCCESS && undo != ZE_RESULT_ERROR_INVALID_ARGUMENT) {
                        mapped.push_back(h);
                        s.free.pop_back();
                    }
                    vmm_detail::check(rc, "zeVirtualMemMap");
                }
                mapped.push_back(h);
                s.free.pop_back();
                vmm_detail::check(s.api.zeVirtualMemSetAccessAttribute_fn(
                                      s.native.ctx, at, page, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE),
                                  "zeVirtualMemSetAccessAttribute");
            }
            if (zero_new) {
                auto* first = static_cast<uint8_t*>(s.addr(slot, before));
                const size_t bytes = extra * page;
                const size_t blocks = bytes / 16 + (bytes % 16 != 0);
                clear_started = true;
                s.queue.parallel_for(sycl::nd_range<1>{vmm_detail::round_up(blocks, 64), 64},
                                     vmm_detail::Clear{first, bytes});
                s.queue.wait_and_throw();
            }
        } catch (...) {
            s.rollback_failed = true;
            if (clear_started) s.queue.wait();
            s.unmap_to(slot, before);
            s.trim(original_free);
            s.rollback_failed = false;
            throw;
        }
        return pages * page;
    }

    // Unmaps the tail of one slot: used when a slot's context shrinks. Handles stay
    // in the free list for reuse until shrink_free_pool() destroys them.
    size_t release_slot(int slot, size_t keep_bytes = 0) {
        auto& s = state();
        auto guard = s.lock();
        const size_t before = s.slots.at(slot).size() * s.native.page;
        if (keep_bytes >= before) return 0;
        const size_t keep = vmm_detail::round_up(keep_bytes, page_size());
        s.queue.wait_and_throw();
        s.unmap_to(slot, keep / page_size());
        return before - keep;
    }

    void release_all_slots() {
        auto& s = state();
        std::unique_lock guard(s.mutex);
        s.queue.wait_and_throw();
        s.require_available();
        for (size_t slot = 0; slot < s.slots.size(); ++slot) s.unmap_to(slot, 0);
    }

    size_t shrink_free_pool(size_t target_free_pages = 0) {
        auto& s = state();
        auto guard = s.lock();
        return s.trim(target_free_pages);
    }
};

inline bool vmm_supported(const sycl::queue& q) noexcept {
    try {
        auto queue = q;
        VmmKvPool probe(queue, 1, vmm_detail::min_page, std::numeric_limits<size_t>::max());
        probe.close();
        return true;
    } catch (...) {
        return false;
    }
}
#else
// Non-Level-Zero builds compile the same API as a fail-closed shell so call
// sites need no #if and an accidental call throws instead of failing to build.
class VmmKvPool {
    [[noreturn]] static void unavailable() {
        throw std::runtime_error("VMM paged KV requires Level Zero headers (level_zero/ze_api.h)");
    }

public:
    VmmKvPool(sycl::queue&, int, size_t, size_t, size_t = 512ULL << 20) { unavailable(); }
    VmmKvPool(const VmmKvPool&) = delete;
    VmmKvPool& operator=(const VmmKvPool&) = delete;
    VmmKvPool(VmmKvPool&&) noexcept = default;
    VmmKvPool& operator=(VmmKvPool&&) noexcept = default;
    ~VmmKvPool() = default;

    void close() { unavailable(); }
    static bool retry_pending_closes() noexcept { return true; }
    size_t page_size() const { unavailable(); }
    size_t queried_page_size() const { unavailable(); }
    size_t slot_va_size() const { unavailable(); }
    size_t committed_bytes(int) const { unavailable(); }
    size_t total_physical_allocated_bytes() const { unavailable(); }
    size_t free_pool_bytes() const { unavailable(); }
    size_t total_committed_bytes() const { unavailable(); }
    size_t physical_create_count() const { unavailable(); }
    void* slot_ptr(int) const { unavailable(); }
    size_t ensure_committed(int, size_t, bool = true) { unavailable(); }
    size_t release_slot(int, size_t = 0) { unavailable(); }
    void release_all_slots() { unavailable(); }
    size_t shrink_free_pool(size_t = 0) { unavailable(); }
};
inline bool vmm_supported(const sycl::queue&) noexcept { return false; }
#endif

// Host<->VMM transfers cannot use q.memcpy (the reservation is not USM): bounce
// through a regular device buffer with a copy kernel (same shape as upstream's
// vmm_copy_host_dev, used by the checkpoint writer).
struct VmmCopyWordsK {
    const uint32_t* src;
    uint32_t* dst;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) dst[i] = src[i];
    }
};

struct VmmCopyBytesK {
    const uint8_t* src;
    uint8_t* dst;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) dst[i] = src[i];
    }
};

inline void vmm_copy_host_dev(sycl::queue& q, bool to_dev, void* vmm_ptr, void* host_ptr, size_t bytes,
                              uint8_t* scratch_dev, size_t scratch_bytes) {
    if (bytes == 0) return;
    if (!scratch_dev || scratch_bytes == 0)
        throw std::logic_error("VMM host transfer needs a device scratch buffer");
    constexpr size_t kWg = 256u;
    for (size_t off = 0; off < bytes; off += scratch_bytes) {
        const size_t chunk = std::min(scratch_bytes, bytes - off);
        auto* vmm_c = static_cast<uint8_t*>(vmm_ptr) + off;
        auto* host_c = static_cast<uint8_t*>(host_ptr) + off;
        const bool word_ok =
            (((reinterpret_cast<uintptr_t>(vmm_c) | reinterpret_cast<uintptr_t>(scratch_dev) | chunk) & 3u) == 0u);
        auto launch = [&](const uint8_t* s, uint8_t* d) {
            const size_t glob = ((chunk + kWg - 1u) / kWg) * kWg;
            if (word_ok)
                q.parallel_for(sycl::nd_range<1>{glob, kWg},
                               VmmCopyWordsK{reinterpret_cast<const uint32_t*>(s),
                                             reinterpret_cast<uint32_t*>(d), chunk / 4u});
            else
                q.parallel_for(sycl::nd_range<1>{glob, kWg}, VmmCopyBytesK{s, d, chunk});
        };
        if (to_dev) {
            q.memcpy(scratch_dev, host_c, chunk);
            launch(scratch_dev, vmm_c);
        } else {
            launch(vmm_c, scratch_dev);
            q.memcpy(host_c, scratch_dev, chunk);
        }
    }
}
} // namespace b70
