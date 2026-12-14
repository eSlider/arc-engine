#pragma once
// shared/vmm_page_math.hpp — page arithmetic for the paged KV, with no SYCL or
// Level Zero dependency so it can be tested on the CPU.
//
// One owner for "which 2 MiB page holds row N" and "how many rows a committed
// prefix covers". VmmKvPool uses these, and the CPU test pins the boundaries:
// a row is only addressable once the page that contains its first byte is
// mapped, so the check is `page_of_row(pos) < committed_pages`.

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace b70 {
namespace vmm_page_math {

inline size_t round_up(size_t n, size_t alignment) {
    const size_t rem = n % alignment;
    if (!rem) return n;
    if (n > std::numeric_limits<size_t>::max() - (alignment - rem))
        throw std::overflow_error("VMM page rounding overflow");
    return n + (alignment - rem);
}

// Pages needed to cover `bytes` (0 bytes -> 0 pages).
inline size_t pages_for_bytes(size_t bytes, size_t page) {
    return round_up(bytes, page) / page;
}

// Whole rows a committed prefix of `pages` covers.
inline size_t rows_covered(size_t pages, size_t page, size_t row_bytes) {
    return row_bytes ? (pages * page) / row_bytes : 0;
}

// Page index (0-based) holding the first byte of `row`.
inline size_t page_of_row(size_t row, size_t row_bytes, size_t page) {
    return (row * row_bytes) / page;
}

} // namespace vmm_page_math
} // namespace b70
