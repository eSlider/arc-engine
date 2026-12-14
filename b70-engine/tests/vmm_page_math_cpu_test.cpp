// vmm_page_math_cpu_test.cpp — page-boundary check for the paged KV, CPU only.
//
//   g++ -std=c++20 -O2 -Wall -Wextra b70-engine/tests/vmm_page_math_cpu_test.cpp -o /tmp/vmm_page_math_test
//   /tmp/vmm_page_math_test
//
// Pins the invariant the GPU pool relies on: a row is addressable iff the page
// holding its first byte is committed. Catches off-by-one at page edges, which
// would show up as a DEVICE_LOST mid-generation, not as a wrong number.

#include "../../shared/vmm_page_math.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using b70::vmm_page_math::page_of_row;
using b70::vmm_page_math::pages_for_bytes;
using b70::vmm_page_math::rows_covered;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throw(Fn fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL %s (no throw)\n", what);
        ++failures;
    } catch (const std::overflow_error&) {
    } catch (...) {
        std::fprintf(stderr, "FAIL %s (wrong exception)\n", what);
        ++failures;
    }
}

// A q8 KV row is 256 B of data (1 kv head x 256) plus 16 B of scales; the pool
// pages the data rows only, so the boundary cases below use 256 B and the
// layer-local 576 B row seen with two kv heads.
void boundary_case(size_t row, size_t page, const char* label) {
    // Zero rows need nothing.
    check(pages_for_bytes(0, page) == 0, "zero rows -> zero pages");

    // Every row count N: N rows fit in pages_for_bytes(N*row) and the last row
    // starts inside the committed prefix.
    for (size_t n : {size_t(1), size_t(2), size_t(3640), size_t(3641), size_t(8192), size_t(8193),
                     size_t(60'000), size_t(190'000), size_t(262'144)}) {
        const size_t pages = pages_for_bytes(n * row, page);
        check(pages >= 1, "positive rows -> at least one page");
        check(rows_covered(pages, page, row) >= n, "committed prefix covers every written row");
        check(page_of_row(n - 1, row, page) < pages, "page of the last row is committed");
        check(page_of_row(n - 1, row, page) < pages_for_bytes(n * row, page) + 1, "page index bound");
        // Monotone: one more row never needs fewer pages.
        check(pages_for_bytes((n + 1) * row, page) >= pages, "pages monotone in rows");
    }

    // Exact page fill: floor(page/row) rows end inside page 0; the first row
    // whose first byte lies in page 1 is ceil(page/row) — equal to per_page+1
    // only when the row divides the page exactly.
    const size_t per_page = page / row;
    const size_t first_in_page1 = (page + row - 1) / row;
    if (per_page > 0) {
        check(pages_for_bytes(per_page * row, page) == 1, "exact page fill uses one page");
        check(pages_for_bytes(first_in_page1 * row + (row - 1), page) == 2,
              "first row starting in page 1 needs two pages");
        check(pages_for_bytes(first_in_page1 * row + (row - 1), page) == 2,
              "a row straddling the boundary needs the second page");
        check(page_of_row(first_in_page1, row, page) == 1, "first row starting in page 1 has index 1");
        check(page_of_row(first_in_page1 - 1, row, page) == 0, "row before it starts in page 0");
        check(rows_covered(1, page, row) == per_page, "one page covers floor(page/row) whole rows");
    }
    std::printf("case %s row=%zu page=%zu rows_per_page=%zu first_in_page1=%zu ok\n", label, row, page,
                per_page, first_in_page1);
}

} // namespace

int main() {
    constexpr size_t MiB2 = 2u << 20;
    boundary_case(256, MiB2, "q8 1kv");
    boundary_case(512, MiB2, "q8 2kv / f16 1kv");
    boundary_case(576, MiB2, "q8 data 2kv");
    boundary_case(2048, MiB2, "f16 4kv wide");

    // Scale rows (16 B per 256 B of data) are static, but the same math applies
    // if they are ever paged.
    boundary_case(16, MiB2, "q8 scales");

    // Overflow guard: rounding must not wrap.
    expect_throw([] { (void)b70::vmm_page_math::round_up(SIZE_MAX - 1, MiB2); }, "round_up overflow");
    check(b70::vmm_page_math::round_up(MiB2, MiB2) == MiB2, "round_up exact multiple");

    if (failures) {
        std::fprintf(stderr, "vmm_page_math: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("vmm_page_math: PASS\n");
    return 0;
}
