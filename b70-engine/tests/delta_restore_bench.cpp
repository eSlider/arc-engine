// Host-only benchmark for the opt-in delta-edge restore/load helpers (B70_DELTA_RESTORE_FAST).
// Build: g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Ishared \
//          b70-engine/tests/delta_restore_bench.cpp -o /tmp/delta_restore_bench
// Usage: /tmp/delta_restore_bench <scratch-dir> [iterations]
// Writes one production-sized (~415 MiB) AEB1 v2 delta edge and reports medians for the current
// DR load path (zeroed host allocation + duplicate full payload CRC validation) versus the fast
// path (lazy/THP-backed host allocation + reuse of the CRC computed during the disk read), plus
// sequential vs parallel payload CRC32C. No GPU, no model, no default/prod config is touched.

#include "base_snapshot.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

b70::DeltaSnapshot make_delta_snapshot(int from, int to, std::size_t target_ram_bytes) {
    b70::DeltaSnapshot d;
    d.tokens.resize(static_cast<std::size_t>(to - from));
    for (int i = from; i < to; ++i) d.tokens[static_cast<std::size_t>(i - from)] = 2000 + i;
    const std::size_t running = 66552832;
    const std::size_t fixed = b70::DeltaSnapshotHeader::kEncodedBytes +
                              d.tokens.size() * sizeof(int32_t) + running;
    if (target_ram_bytes <= fixed) target_ram_bytes = fixed + 4096;
    d.running.assign(running, 0x33);
    d.kv.assign(target_ram_bytes - fixed, 0x77);
    for (int i = 0; i < 32; ++i)
        d.parent_key[static_cast<std::size_t>(i)] = static_cast<uint8_t>(0x60 + i);
    b70::DeltaSnapshotHeader h;
    h.from_pos = from;
    h.to_pos = to;
    h.max_ctx = 262144;
    h.tp = 2;
    h.kv_q8 = 1;
    h.kv_layers = 11;
    h.idx_layers = 11;
    h.idx_pool_fp8 = 0;
    h.kpool = 4;
    h.running_bytes = d.running.size();
    h.kv_bytes = d.kv.size();
    h.pooled_bytes = 0;
    h.payload_crc32c = b70::delta_snapshot_payload_crc(d);
    const auto enc = b70::encode_delta_snapshot_header(h);
    d.header.assign(enc.begin(), enc.end());
    return d;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <scratch-dir> [iterations]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const int iterations = argc > 2 ? std::max(1, std::atoi(argv[2])) : 5;
    std::array<uint8_t, 32> key{}, fp{};
    for (std::size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0xA0 + i);
        fp[i] = static_cast<uint8_t>(0x10 + i);
    }
    auto snap = make_delta_snapshot(8499, 32555, 414595552u);
    const std::string path = dir + "/delta_restore_bench.aeb1";
    ::unlink(path.c_str());
    std::string why;
    if (!b70::write_delta_snapshot_aeb1(path, snap, key, fp, &why)) {
        std::fprintf(stderr, "delta write failed: %s\n", why.c_str());
        return 1;
    }
    std::vector<double> base_read, base_total, fast_read, fast_total, seq_crc, par_crc;
    for (int rep = 0; rep < iterations; ++rep) {
        {
            b70::DeltaSnapshot loaded;
            auto t = std::chrono::steady_clock::now();
            if (!b70::read_delta_snapshot_aeb1(path, &loaded, nullptr, &why)) {
                std::fprintf(stderr, "baseline read failed: %s\n", why.c_str());
                return 1;
            }
            base_read.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            b70::DeltaSnapshotHeader h;
            if (!b70::validate_delta_snapshot(loaded, &h, &why)) {
                std::fprintf(stderr, "baseline validate failed: %s\n", why.c_str());
                return 1;
            }
            base_total.push_back(base_read.back() + elapsed_ms(t));
        }
        {
            b70::DeltaSnapshot loaded;
            b70::Aeb1Header ah;
            auto t = std::chrono::steady_clock::now();
            if (!b70::read_delta_snapshot_aeb1(path, &loaded, &ah, &why, /*lazy_alloc=*/true)) {
                std::fprintf(stderr, "fast read failed: %s\n", why.c_str());
                return 1;
            }
            fast_read.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            b70::DeltaSnapshotHeader h;
            if (!b70::validate_delta_snapshot(loaded, &h, &why, &ah.payload_crc32c)) {
                std::fprintf(stderr, "fast validate failed: %s\n", why.c_str());
                return 1;
            }
            fast_total.push_back(fast_read.back() + elapsed_ms(t));
            if (rep == 0) {
                auto c = std::chrono::steady_clock::now();
                const uint32_t a = b70::delta_snapshot_payload_crc(loaded);
                seq_crc.push_back(elapsed_ms(c));
                c = std::chrono::steady_clock::now();
                const uint32_t b = b70::delta_snapshot_payload_crc_fast(loaded);
                par_crc.push_back(elapsed_ms(c));
                if (a != b || a != h.payload_crc32c) {
                    std::fprintf(stderr, "CRC mismatch seq=%08x par=%08x hdr=%08x\n", a, b,
                                 h.payload_crc32c);
                    return 1;
                }
                if (loaded.tokens != snap.tokens || loaded.running != snap.running ||
                    loaded.kv != snap.kv || loaded.pooled != snap.pooled) {
                    std::fprintf(stderr, "fast load byte mismatch\n");
                    return 1;
                }
            }
        }
    }
    const double dup = median(base_total) - median(base_read);
    std::printf(
        "delta_edge 8499..32555 ram=%.1f MiB iterations=%d\n"
        "  baseline DR load: read=%.2f ms total=%.2f ms (zeroed alloc + read/CRC + duplicate CRC "
        "validate=%.2f ms)\n"
        "  fast     DR load: read=%.2f ms total=%.2f ms (lazy/THP alloc + read/CRC, CRC reused)\n"
        "  payload CRC alone: sequential=%.2f ms parallel=%.2f ms\n",
        snap.ram_bytes() / 1048576.0, iterations, median(base_read), median(base_total), dup,
        median(fast_read), median(fast_total), median(seq_crc), median(par_crc));
    ::unlink(path.c_str());
    return 0;
}
