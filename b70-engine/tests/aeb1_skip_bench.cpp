// Host-only benchmark for the AEB1 unchanged-write skip helper (#688 transfer).
// Build: g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Ishared \
//          b70-engine/tests/aeb1_skip_bench.cpp -o /tmp/aeb1_skip_bench
// Usage: /tmp/aeb1_skip_bench <scratch-dir> [iterations]
// Writes synthetic base snapshots matching representative 4K/60K q8_0 payload sizes (120.0 and
// 891.3 MiB) and a representative 415 MiB delta edge, and reports medians for atomic write,
// header-identity skip, deep payload-CRC skip and full read+CRC. No GPU, no model, no default/prod
// config is touched.

#include "base_snapshot.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

b70::BaseSnapshot make_snapshot(int pos, std::size_t target_payload) {
    b70::BaseSnapshot s;
    s.history.resize(static_cast<std::size_t>(pos));
    for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = i + 1;
    const std::size_t running = 66552832;
    const std::size_t pooled = (static_cast<std::size_t>(pos) / 4) * 256;
    const std::size_t hist = static_cast<std::size_t>(pos) * 4;
    if (target_payload <= hist + running + pooled) target_payload = hist + running + pooled + 4096;
    s.running.assign(running, 0x33);
    s.pooled.assign(pooled, 0x55);
    s.kv.assign(target_payload - hist - running - pooled, 0x77);
    b70::BaseSnapshotHeader h;
    h.pos = pos;
    h.max_ctx = 262144;
    h.tp = 2;
    h.kv_q8 = 1;
    h.kv_layers = 11;
    h.idx_layers = 11;
    h.idx_pool_fp8 = 0;
    h.kpool = 4;
    h.running_bytes = s.running.size();
    h.kv_bytes = s.kv.size();
    h.pooled_bytes = s.pooled.size();
    h.payload_crc32c = b70::base_snapshot_payload_crc(s);
    const auto enc = b70::encode_base_snapshot_header(h);
    s.header.assign(enc.begin(), enc.end());
    return s;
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
    for (int i = 0; i < 32; ++i) d.parent_key[static_cast<std::size_t>(i)] = static_cast<uint8_t>(0x60 + i);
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
    for (int pos : {4096, 60000}) {
        const std::size_t target = pos == 4096 ? 125813760u : 934632640u;
        auto snap = make_snapshot(pos, target);
        const std::string path = dir + "/aeb1_skip_bench_" + std::to_string(pos) + ".aeb1";
        ::unlink(path.c_str());
        std::vector<double> write_ms, skip_ms, match_ms, deep_ms, read_ms;
        std::string why;
        for (int rep = 0; rep < iterations; ++rep) {
            ::unlink(path.c_str());
            auto t = std::chrono::steady_clock::now();
            if (!b70::write_base_snapshot_aeb1(path, snap, key, fp, &why)) {
                std::fprintf(stderr, "write failed: %s\n", why.c_str());
                return 1;
            }
            write_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            bool skipped = false;
            if (!b70::write_base_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why) ||
                !skipped) {
                std::fprintf(stderr, "skip failed: %s\n", why.c_str());
                return 1;
            }
            skip_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            if (!b70::base_snapshot_aeb1_matches(path, snap, key, fp, &why)) {
                std::fprintf(stderr, "match failed: %s\n", why.c_str());
                return 1;
            }
            match_ms.push_back(elapsed_ms(t));
            const b70::Aeb1SkipPolicy deep{true};
            t = std::chrono::steady_clock::now();
            skipped = false;
            if (!b70::write_base_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why, deep) ||
                !skipped) {
                std::fprintf(stderr, "deep skip failed: %s\n", why.c_str());
                return 1;
            }
            deep_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            b70::BaseSnapshot loaded;
            if (!b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why)) {
                std::fprintf(stderr, "read failed: %s\n", why.c_str());
                return 1;
            }
            read_ms.push_back(elapsed_ms(t));
        }
        std::printf(
            "pos=%d payload=%.1f MiB write=%.2f ms skip_header=%.2f ms match_header=%.2f ms "
            "skip_deep_crc=%.2f ms read=%.2f ms\n",
            pos, snap.ram_bytes() / 1048576.0, median(write_ms), median(skip_ms), median(match_ms),
            median(deep_ms), median(read_ms));
        ::unlink(path.c_str());
    }
    {
        // Representative production session-tree edge: 24,056 delta tokens (base 8,499 -> 32,555),
        // full running state and ~348 MiB of KV delta, 414,595,552 B RAM payload (~415 MiB).
        auto snap = make_delta_snapshot(8499, 32555, 414595552u);
        const std::string path = dir + "/aeb1_delta_skip_bench.aeb1";
        ::unlink(path.c_str());
        std::vector<double> write_ms, skip_ms, match_ms, deep_ms, read_ms;
        std::string why;
        for (int rep = 0; rep < iterations; ++rep) {
            ::unlink(path.c_str());
            auto t = std::chrono::steady_clock::now();
            if (!b70::write_delta_snapshot_aeb1(path, snap, key, fp, &why)) {
                std::fprintf(stderr, "delta write failed: %s\n", why.c_str());
                return 1;
            }
            write_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            bool skipped = false;
            if (!b70::write_delta_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why) ||
                !skipped) {
                std::fprintf(stderr, "delta skip failed: %s\n", why.c_str());
                return 1;
            }
            skip_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            if (!b70::delta_snapshot_aeb1_matches(path, snap, key, fp, &why)) {
                std::fprintf(stderr, "delta match failed: %s\n", why.c_str());
                return 1;
            }
            match_ms.push_back(elapsed_ms(t));
            const b70::Aeb1SkipPolicy deep{true};
            t = std::chrono::steady_clock::now();
            skipped = false;
            if (!b70::write_delta_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why,
                                                           deep) ||
                !skipped) {
                std::fprintf(stderr, "delta deep skip failed: %s\n", why.c_str());
                return 1;
            }
            deep_ms.push_back(elapsed_ms(t));
            t = std::chrono::steady_clock::now();
            b70::DeltaSnapshot loaded;
            if (!b70::read_delta_snapshot_aeb1(path, &loaded, nullptr, &why)) {
                std::fprintf(stderr, "delta read failed: %s\n", why.c_str());
                return 1;
            }
            read_ms.push_back(elapsed_ms(t));
        }
        std::printf(
            "delta_edge 8499..32555 ram=%.1f MiB write=%.2f ms skip_header=%.2f ms "
            "match_header=%.2f ms skip_deep_crc=%.2f ms read=%.2f ms\n",
            snap.ram_bytes() / 1048576.0, median(write_ms), median(skip_ms), median(match_ms),
            median(deep_ms), median(read_ms));
        ::unlink(path.c_str());
    }
    return 0;
}
