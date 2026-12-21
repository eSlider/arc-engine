// b70-engine/tests/snapshot_thp_bench.cpp — host-only measurement for #143.
//
// Measures opt-in transparent-huge-page snapshot/checkpoint payload buffers
// (B70_SNAP_HUGEPAGE=1) against ordinary allocation at the public 4K/60K/190K base-snapshot
// shapes (#90/#121/#141): alloc+touch, payload CRC32C, full snapshot copy, AEB1 write and
// AEB1 read+validate. Faults/RSS come from getrusage(RUSAGE_SELF) (ru_minflt / ru_maxrss).
// No GPU/SYCL, no model weights, no production configuration.
//
// Usage: snapshot_thp_bench [--smoke] [--dir DIR] [--reps N] [--only 4K,60K,190K]

#include "base_snapshot.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct OpResult {
    double ms = 0.0;
    long minflt = 0;
    long maxrss_kb = 0;
};

template <typename F>
OpResult measure_op(int reps, F&& fn) {
    std::vector<std::pair<double, long>> samples;
    samples.reserve(static_cast<std::size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        struct rusage before {};
        struct rusage after {};
        getrusage(RUSAGE_SELF, &before);
        const auto t0 = Clock::now();
        fn(i);
        const auto t1 = Clock::now();
        getrusage(RUSAGE_SELF, &after);
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.emplace_back(ms, after.ru_minflt - before.ru_minflt);
    }
    std::sort(samples.begin(), samples.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const auto& med = samples[samples.size() / 2];
    struct rusage now {};
    getrusage(RUSAGE_SELF, &now);
    return OpResult{med.first, med.second, now.ru_maxrss};
}

struct Scenario {
    const char* name;
    int pos;
    int kv_tag;
    uint64_t running;
    uint64_t kv;
    uint64_t pooled;
};

b70::BaseSnapshot make_base(const Scenario& sc, uint8_t seed) {
    b70::BaseSnapshot snap;
    snap.history.resize(static_cast<std::size_t>(sc.pos));
    for (int i = 0; i < sc.pos; ++i) snap.history[static_cast<std::size_t>(i)] = 1000 + i;
    snap.running.assign(static_cast<std::size_t>(sc.running), seed);
    snap.kv.assign(static_cast<std::size_t>(sc.kv), static_cast<uint8_t>(seed + 1));
    snap.pooled.assign(static_cast<std::size_t>(sc.pooled), static_cast<uint8_t>(seed + 2));
    b70::BaseSnapshotHeader h;
    h.pos = sc.pos;
    h.max_ctx = 262144;
    h.tp = 2;
    h.kv_q8 = sc.kv_tag;
    h.kv_layers = 11;
    h.idx_layers = 11;
    h.idx_pool_fp8 = 0;
    h.kpool = 4;
    h.running_bytes = snap.running.size();
    h.kv_bytes = snap.kv.size();
    h.pooled_bytes = snap.pooled.size();
    h.payload_crc32c = b70::base_snapshot_payload_crc(snap);
    const auto enc = b70::encode_base_snapshot_header(h);
    snap.header.assign(enc.begin(), enc.end());
    return snap;
}

void run_scenario(const Scenario& sc, const std::string& dir, int reps, bool hugepage_flag) {
    const std::string path = dir + "/thp_" + sc.name + ".aeb1";
    ::unlink(path.c_str());
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0x30 + i);
        fp[i] = static_cast<uint8_t>(0x60 + i);
    }
    b70::BaseSnapshot snap = make_base(sc, 0x21);
    const uint64_t payload_bytes = snap.history.size() * 4u + snap.running.size() +
                                   snap.kv.size() + snap.pooled.size();
    const bool mapped = snap.running.hugepage_backed() || snap.kv.hugepage_backed() ||
                        snap.pooled.hugepage_backed();
    volatile uint64_t sink = 0;

    const OpResult alloc = measure_op(reps, [&](int) {
        b70::BaseSnapshot fresh;
        fresh.running.assign(static_cast<std::size_t>(sc.running), 0x31);
        fresh.kv.assign(static_cast<std::size_t>(sc.kv), 0x32);
        fresh.pooled.assign(static_cast<std::size_t>(sc.pooled), 0x33);
        sink ^= fresh.running[0] ^ fresh.kv.back() ^ fresh.pooled.back();
    });
    const OpResult crc = measure_op(reps, [&](int) {
        sink ^= b70::base_snapshot_payload_crc(snap);
    });
    const OpResult copy = measure_op(reps, [&](int) {
        b70::BaseSnapshot dst = snap;
        sink ^= dst.running[0] ^ dst.kv.back() ^ dst.pooled.back();
    });
    std::string why;
    bool write_ok = true;
    const OpResult write = measure_op(reps, [&](int) {
        if (!b70::write_base_snapshot_aeb1(path, snap, key, fp, &why)) {
            write_ok = false;
            std::fprintf(stderr, "write failed: %s\n", why.c_str());
        }
    });
    const OpResult read = measure_op(reps, [&](int) {
        if (!write_ok) return;
        b70::BaseSnapshot loaded;
        if (!b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why)) {
            std::fprintf(stderr, "read failed: %s\n", why.c_str());
            return;
        }
        if (!loaded.running.empty() && !loaded.kv.empty() && !loaded.pooled.empty())
            sink ^= loaded.running[0] ^ loaded.kv.back() ^ loaded.pooled.back();
    });
    const unsigned long long saved = sink;
    (void)saved;
    std::printf("BENCH scenario=%s pos=%d tag=%d payload_bytes=%llu arm=%s hugepage_flag=%d "
                "mapped=%d alloc_ms=%.2f alloc_minflt=%ld crc_ms=%.2f crc_minflt=%ld "
                "copy_ms=%.2f copy_minflt=%ld write_ms=%.2f write_minflt=%ld "
                "read_ms=%.2f read_minflt=%ld peak_rss_kb=%ld\n",
                sc.name, sc.pos, sc.kv_tag, static_cast<unsigned long long>(payload_bytes),
                mapped ? "hugepage" : "ordinary", hugepage_flag ? 1 : 0, mapped ? 1 : 0,
                alloc.ms, alloc.minflt, crc.ms, crc.minflt, copy.ms, copy.minflt,
                write.ms, write.minflt, read.ms, read.minflt, read.maxrss_kb);
    std::fflush(stdout);
    ::unlink(path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    int reps = 1;
    std::string dir = "/tmp/b70_snapshot_thp_bench";
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") smoke = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
    }
    if (reps < 1) reps = 1;
    ::mkdir(dir.c_str(), 0700);
    const bool flag = b70::env_flag("B70_SNAP_HUGEPAGE", false);
    if (smoke) {
        const Scenario s{"smoke_small", 256, 1, 4096, 256ull * 512ull, 64ull * 64ull};
        run_scenario(s, dir, 1, flag);
        ::rmdir(dir.c_str());
        return 0;
    }
    const Scenario scenarios[] = {
        {"4K_q8_0", 4096, 1, 66552832ull, 4096ull * 13760ull, (4096ull / 4ull) * 2816ull},
        {"60K_q8_0", 60000, 1, 66552832ull, 60000ull * 13760ull, (60000ull / 4ull) * 2816ull},
        {"190K_q4v", 190000, 3, 66552832ull, 1570553312ull, (190000ull / 4ull) * 2816ull},
    };
    for (const auto& sc : scenarios) {
        if (!only.empty() && only.find(sc.name) == std::string::npos) continue;
        run_scenario(sc, dir, reps, flag);
    }
    ::rmdir(dir.c_str());
    return 0;
}
