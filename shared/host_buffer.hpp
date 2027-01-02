#pragma once
// shared/host_buffer.hpp — opt-in transparent-huge-page byte buffer for large host snapshot payloads (#143).
//
// Default off (`B70_SNAP_HUGEPAGE=1` enables): ordinary pageable heap storage. When enabled and the
// request is at least 2 MiB, the buffer allocates a 2 MiB-aligned anonymous private mapping and asks
// the kernel for transparent huge pages with madvise(MADV_HUGEPAGE). No MAP_HUGETLB, no MAP_LOCKED,
// no mlock and no USM/pinned memory. Any mmap/madvise failure falls back cleanly to ordinary storage.
// The byte interface is vector-like (size/data/resize/assign/begin/end/copy/move/equality) so callers
// keep exact payload bytes, headers, CRCs and restore behavior unchanged.

#include "platform.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70 {

namespace host_buffer_detail {

inline constexpr std::size_t kHostPageBytes = 4096u;
inline constexpr std::size_t kHugePageBytes = 2u * 1024u * 1024u;

// Test-only fault injection and accounting. Production allocations only touch atomics on the
// allocation/release path; fail_mode is 0 (normal), 1 (force mmap failure), 2 (force madvise failure).
struct TestState {
    std::atomic<int> fail_mode{0};
    std::atomic<uint64_t> mapped_allocs{0};
    std::atomic<uint64_t> mapped_releases{0};
    std::atomic<uint64_t> mapped_live{0};
    std::atomic<uint64_t> mmap_failures{0};
    std::atomic<uint64_t> madvise_failures{0};
    std::atomic<uint64_t> fallbacks{0};
};

inline TestState& test_state() {
    static TestState state;
    return state;
}

inline void reset_test_state() {
    TestState& s = test_state();
    s.fail_mode.store(0, std::memory_order_relaxed);
    s.mapped_allocs.store(0, std::memory_order_relaxed);
    s.mapped_releases.store(0, std::memory_order_relaxed);
    s.mapped_live.store(0, std::memory_order_relaxed);
    s.mmap_failures.store(0, std::memory_order_relaxed);
    s.madvise_failures.store(0, std::memory_order_relaxed);
    s.fallbacks.store(0, std::memory_order_relaxed);
}

inline bool hugepage_requested() {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    return env_flag("B70_SNAP_HUGEPAGE", false);
#else
    return false;
#endif
}

inline std::size_t round_up_page(std::size_t n) {
    const std::size_t p = kHostPageBytes;
    if (n > std::numeric_limits<std::size_t>::max() - (p - 1u)) return 0;
    return ((n + p - 1u) / p) * p;
}

// Returns true and fills the mapping fields when the aligned anonymous mapping and
// madvise(MADV_HUGEPAGE) succeed. The over-mapped alignment prefix/suffix is unmapped before the
// mapping is handed out, so the retained VMA is exactly [data, data + round_up(n, page)), starts
// at a 2 MiB boundary (required for THP) and is released with one munmap(data, span). The
// temporary over-map is bounded by kHugePageBytes of address space and is never touched.
inline bool try_allocate_mapped(std::size_t n, void** base_out, std::size_t* span_out,
                                uint8_t** data_out, std::size_t* cap_out,
                                bool advise_hugepage = true) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (n == 0 || n < kHugePageBytes) return false;
    TestState& st = test_state();
    if (st.fail_mode.load(std::memory_order_relaxed) == 1) {
        st.mmap_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::size_t need = round_up_page(n);
    if (need == 0 || need > std::numeric_limits<std::size_t>::max() - kHugePageBytes) {
        st.mmap_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::size_t raw_len = need + kHugePageBytes;
    void* raw = ::mmap(nullptr, raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED || raw == nullptr) {
        st.mmap_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned =
        (raw_addr + (kHugePageBytes - 1u)) & ~(static_cast<uintptr_t>(kHugePageBytes) - 1u);
    const std::size_t slack = static_cast<std::size_t>(aligned - raw_addr);
    if (slack > raw_len || need > raw_len - slack) {
        ::munmap(raw, raw_len);
        st.mmap_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    void* data = reinterpret_cast<void*>(aligned);
    const std::size_t suffix = raw_len - slack - need;
    bool trim_ok = true;
    if (slack > 0 && ::munmap(raw, slack) != 0) trim_ok = false;
    if (trim_ok && suffix > 0 && ::munmap(static_cast<uint8_t*>(data) + need, suffix) != 0)
        trim_ok = false;
    if (!trim_ok) {
        ::munmap(raw, raw_len);
        st.mmap_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (advise_hugepage) {
        bool advised = st.fail_mode.load(std::memory_order_relaxed) != 2;
        if (advised && ::madvise(data, need, MADV_HUGEPAGE) != 0) advised = false;
        if (!advised) {
            st.madvise_failures.fetch_add(1, std::memory_order_relaxed);
            ::munmap(data, need);
            return false;
        }
    }
    st.mapped_allocs.fetch_add(1, std::memory_order_relaxed);
    st.mapped_live.fetch_add(1, std::memory_order_relaxed);
    *base_out = data;
    *span_out = need;
    *data_out = static_cast<uint8_t*>(data);
    *cap_out = need;
    return true;
#else
    (void)n;
    (void)base_out;
    (void)span_out;
    (void)data_out;
    (void)cap_out;
    return false;
#endif
}

inline void release_mapped(void* base, std::size_t span) {
#if defined(__linux__)
    if (base != nullptr && span != 0) {
        ::munmap(base, span);
        TestState& st = test_state();
        st.mapped_releases.fetch_add(1, std::memory_order_relaxed);
        st.mapped_live.fetch_sub(1, std::memory_order_relaxed);
    }
#else
    (void)base;
    (void)span;
#endif
}

} // namespace host_buffer_detail

class HostBytes {
private:
    void release_storage();
    void take_from(HostBytes& other) noexcept;
    void assign_copy(const uint8_t* src, std::size_t n);
    void resize_impl(std::size_t n, bool fill, uint8_t value);
    void reallocate(std::size_t n, std::size_t copy_bytes, bool fill, uint8_t value);

public:
    using value_type = uint8_t;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = uint8_t&;
    using const_reference = const uint8_t&;
    using iterator = uint8_t*;
    using const_iterator = const uint8_t*;

    HostBytes() = default;
    ~HostBytes() { release_storage(); }

    HostBytes(const HostBytes& other) { assign_copy(other.data(), other.size()); }

    HostBytes(HostBytes&& other) noexcept { take_from(other); }

    HostBytes& operator=(const HostBytes& other) {
        if (this != &other) assign_copy(other.data(), other.size());
        return *this;
    }

    HostBytes& operator=(HostBytes&& other) noexcept {
        if (this != &other) {
            release_storage();
            take_from(other);
        }
        return *this;
    }

    HostBytes(const std::vector<uint8_t>& other) { assign_copy(other.data(), other.size()); }
    HostBytes& operator=(const std::vector<uint8_t>& other) {
        assign_copy(other.data(), other.size());
        return *this;
    }

    uint8_t* data() { return mapped_ ? map_data_ : heap_.data(); }
    const uint8_t* data() const { return mapped_ ? map_data_ : heap_.data(); }
    std::size_t size() const { return mapped_ ? map_size_ : heap_.size(); }
    bool empty() const { return size() == 0; }
    std::size_t capacity() const { return mapped_ ? map_cap_ : heap_.capacity(); }
    bool hugepage_backed() const { return mapped_ && map_huge_; }
    bool mapped_backed() const { return mapped_; }
    std::size_t mapped_span_bytes() const { return mapped_ ? map_span_ : 0; }

    iterator begin() { return data(); }
    iterator end() { return data() + size(); }
    const_iterator begin() const { return data(); }
    const_iterator end() const { return data() + size(); }
    const_iterator cbegin() const { return data(); }
    const_iterator cend() const { return data() + size(); }

    uint8_t& operator[](std::size_t i) { return data()[i]; }
    const uint8_t& operator[](std::size_t i) const { return data()[i]; }
    uint8_t& back() { return data()[size() - 1]; }
    const uint8_t& back() const { return data()[size() - 1]; }

    void clear() {
        if (mapped_) map_size_ = 0;
        else heap_.clear();
    }

    void resize(std::size_t n) { resize_impl(n, false, 0); }
    void resize(std::size_t n, uint8_t value) { resize_impl(n, true, value); }
    // Like resize(n), but newly exposed bytes are left unspecified instead of zero-filled.
    // Large buffers use the lazy mmap path (optionally with MADV_HUGEPAGE when prefer_hugepage
    // is set) so callers that overwrite the whole buffer avoid a redundant zeroing pass.
    // Falls back to the ordinary zero-initialized allocation on mmap/madvise failure.
    void resize_uninitialized(std::size_t n, bool prefer_hugepage = false) {
        if (n <= capacity()) {
            if (mapped_) map_size_ = n;
            else heap_.resize(n);
            return;
        }
        const bool advise = host_buffer_detail::hugepage_requested() || prefer_hugepage;
        if (n >= host_buffer_detail::kHugePageBytes) {
            void* base = nullptr;
            std::size_t span = 0;
            uint8_t* ptr = nullptr;
            std::size_t cap = 0;
            if (host_buffer_detail::try_allocate_mapped(n, &base, &span, &ptr, &cap, advise)) {
                const std::size_t old_size = size();
                if (old_size > 0 && old_size <= n) std::memcpy(ptr, data(), old_size);
                release_storage();
                mapped_ = true;
                map_huge_ = advise;
                map_base_ = base;
                map_span_ = span;
                map_data_ = ptr;
                map_cap_ = cap;
                map_size_ = n;
                return;
            }
            host_buffer_detail::test_state().fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
        resize_impl(n, false, 0);
    }

    void assign(std::size_t n, uint8_t value) {
        if (n == 0) {
            clear();
            return;
        }
        if (n <= capacity()) {
            if (mapped_) {
                std::memset(map_data_, value, n);
                map_size_ = n;
            } else {
                heap_.assign(n, value);
            }
            return;
        }
        reallocate(n, 0, true, value);
    }

    template <typename It>
        requires (!std::is_integral_v<It>)
    void assign(It first, It last) {
        const std::size_t n = static_cast<std::size_t>(std::distance(first, last));
        if (n == 0) {
            clear();
            return;
        }
        resize(n);
        std::copy(first, last, data());
    }

    void push_back(uint8_t value) { resize(size() + 1, value); }

    void pop_back() {
        if (size() == 0) return;
        if (mapped_) --map_size_;
        else heap_.pop_back();
    }

    void reserve(std::size_t n) {
        if (n <= capacity()) return;
        reallocate(n, size(), false, 0);
    }

    bool operator==(const HostBytes& other) const {
        const std::size_t n = size();
        if (n != other.size()) return false;
        return n == 0 || std::memcmp(data(), other.data(), n) == 0;
    }

    bool operator==(const std::vector<uint8_t>& other) const {
        const std::size_t n = size();
        if (n != other.size()) return false;
        return n == 0 || std::memcmp(data(), other.data(), n) == 0;
    }

    friend bool operator==(const std::vector<uint8_t>& a, const HostBytes& b) { return b == a; }

private:
    bool mapped_ = false;
    bool map_huge_ = false;
    void* map_base_ = nullptr;
    std::size_t map_span_ = 0;
    uint8_t* map_data_ = nullptr;
    std::size_t map_cap_ = 0;
    std::size_t map_size_ = 0;
    std::vector<uint8_t> heap_;
};

inline void HostBytes::release_storage() {
    if (mapped_) {
        host_buffer_detail::release_mapped(map_base_, map_span_);
        mapped_ = false;
        map_huge_ = false;
        map_base_ = nullptr;
        map_span_ = 0;
        map_data_ = nullptr;
        map_cap_ = 0;
        map_size_ = 0;
    } else {
        heap_.clear();
    }
}

inline void HostBytes::take_from(HostBytes& other) noexcept {
    mapped_ = other.mapped_;
    map_huge_ = other.map_huge_;
    map_base_ = other.map_base_;
    map_span_ = other.map_span_;
    map_data_ = other.map_data_;
    map_cap_ = other.map_cap_;
    map_size_ = other.map_size_;
    heap_ = std::move(other.heap_);
    other.mapped_ = false;
    other.map_huge_ = false;
    other.map_base_ = nullptr;
    other.map_span_ = 0;
    other.map_data_ = nullptr;
    other.map_cap_ = 0;
    other.map_size_ = 0;
    other.heap_.clear();
}

inline void HostBytes::resize_impl(std::size_t n, bool fill, uint8_t value) {
    if (n <= capacity()) {
        const std::size_t old = size();
        if (mapped_) {
            if (n > old) std::memset(map_data_ + old, fill ? value : 0, n - old);
            map_size_ = n;
        } else if (n > old) {
            heap_.resize(n, fill ? value : static_cast<uint8_t>(0));
        } else {
            heap_.resize(n);
        }
        return;
    }
    reallocate(n, size(), fill, value);
}

// Allocates room for n bytes and copies src once (no intermediate zero pass). The old storage is
// released only after the new storage is ready; heap allocation failure leaves the old buffer intact.
inline void HostBytes::assign_copy(const uint8_t* src, std::size_t n) {
    if (n == 0) {
        clear();
        return;
    }
    if (n >= host_buffer_detail::kHugePageBytes && host_buffer_detail::hugepage_requested()) {
        void* base = nullptr;
        std::size_t span = 0;
        uint8_t* ptr = nullptr;
        std::size_t cap = 0;
        if (host_buffer_detail::try_allocate_mapped(n, &base, &span, &ptr, &cap)) {
            if (src != nullptr) std::memcpy(ptr, src, n);
            release_storage();
            mapped_ = true;
            map_huge_ = true;
            map_base_ = base;
            map_span_ = span;
            map_data_ = ptr;
            map_cap_ = cap;
            map_size_ = n;
            return;
        }
        host_buffer_detail::test_state().fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<uint8_t> next(src, src + n);
    release_storage();
    heap_.swap(next);
    mapped_ = false;
    map_huge_ = false;
}

// Allocates room for n bytes, preserving the first copy_bytes bytes and filling the rest
// (with value when fill is set, zero otherwise). The old storage is released only after the
// new storage is ready; heap allocation failure leaves the old buffer untouched.
inline void HostBytes::reallocate(std::size_t n, std::size_t copy_bytes, bool fill, uint8_t value) {
    const uint8_t* old_data = size() ? data() : nullptr;
    const std::size_t old_size = size();
    if (copy_bytes > old_size) copy_bytes = old_size;
    if (copy_bytes > n) copy_bytes = n;

    void* base = nullptr;
    std::size_t span = 0;
    uint8_t* ptr = nullptr;
    std::size_t cap = 0;
    if (host_buffer_detail::hugepage_requested() && n >= host_buffer_detail::kHugePageBytes) {
        if (host_buffer_detail::try_allocate_mapped(n, &base, &span, &ptr, &cap)) {
            if (copy_bytes > 0 && old_data != nullptr) std::memcpy(ptr, old_data, copy_bytes);
            if (fill && n > copy_bytes) std::memset(ptr + copy_bytes, value, n - copy_bytes);
            release_storage();
            mapped_ = true;
            map_huge_ = true;
            map_base_ = base;
            map_span_ = span;
            map_data_ = ptr;
            map_cap_ = cap;
            map_size_ = n;
            return;
        }
        host_buffer_detail::test_state().fallbacks.fetch_add(1, std::memory_order_relaxed);
    }

    std::vector<uint8_t> next(n, fill ? value : static_cast<uint8_t>(0));
    if (copy_bytes > 0 && old_data != nullptr) std::memcpy(next.data(), old_data, copy_bytes);
    if (fill && n > copy_bytes) std::memset(next.data() + copy_bytes, value, n - copy_bytes);
    release_storage();
    heap_.swap(next);
    mapped_ = false;
    map_huge_ = false;
}

} // namespace b70
