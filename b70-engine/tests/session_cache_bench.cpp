// b70-engine/tests/session_cache_bench.cpp — host-only measurement for #141.
//
// Compares the existing full-rewrite AEB1 base-snapshot disk path with the opt-in incremental
// AES1 session-snapshot helper on representative 20K/60K/190K-token snapshot-sized payloads.
// No GPU/SYCL, no model weights, no production configuration. Synthetic buffers are shaped from
// the public #90/#121 measurements (running state 66,552,832 B at TP=2; q8_0 KV 13,760 B/token;
// F16 pooled indexer 2,816 B per 4 tokens; q4v 190K matches the published 1,771,626,656 B file).
//
// Usage: session_cache_bench [--smoke] [--dir DIR] [--reps N]

#include "base_snapshot.hpp"
#include "session_snapshot_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

template <typename F>
double median_ms(int reps, F&& fn) {
    std::vector<double> samples;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = Clock::now();
        fn();
        samples.push_back(ms_since(t0));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

uint64_t file_size_of(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && st.st_size >= 0 ? static_cast<uint64_t>(st.st_size) : 0;
}

void drop_file_cache(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

struct Scenario {
    const char* name;
    int pos;
    int kv_tag;
    uint64_t running;
    uint64_t kv;
    uint64_t pooled;
    uint64_t history;
};

b70::BaseSnapshot make_base(const Scenario& s, int pos, uint8_t seed) {
    const uint64_t hist = static_cast<uint64_t>(pos) * 4u;
    const uint64_t kv = (s.pos > 0) ? (s.kv * static_cast<uint64_t>(pos)) / static_cast<uint64_t>(s.pos) : 0;
    const uint64_t pooled = (s.pos > 0) ? (s.pooled * static_cast<uint64_t>(pos)) / static_cast<uint64_t>(s.pos) : 0;
    b70::BaseSnapshot snap;
    snap.history.assign(static_cast<std::size_t>(pos), 0);
    for (int i = 0; i < pos; ++i) snap.history[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
    snap.running.assign(static_cast<std::size_t>(s.running), seed);
    snap.kv.assign(static_cast<std::size_t>(kv), static_cast<uint8_t>(seed + 1));
    snap.pooled.assign(static_cast<std::size_t>(pooled), static_cast<uint8_t>(seed + 2));
    b70::BaseSnapshotHeader h;
    h.pos = pos;
    h.max_ctx = 262144;
    h.tp = 2;
    h.kv_q8 = s.kv_tag;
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
    (void)hist;
    return snap;
}

b70::SessionSnapshotGeometry geom_for(const Scenario& s) {
    b70::SessionSnapshotGeometry g;
    g.max_ctx = 262144;
    g.tp = 2;
    g.kv_tag = s.kv_tag;
    g.kv_layers = 11;
    g.idx_layers = 11;
    g.idx_pool_tag = 0;
    g.kpool = 4;
    g.running_bytes = s.running;
    return g;
}

void run_scenario(const Scenario& s, const std::string& dir, int reps) {
    const std::string aeb1_path = dir + "/" + s.name + ".aeb1";
    const std::string ses_path = dir + "/" + s.name + ".aes1";
    ::unlink(aeb1_path.c_str());
    ::unlink(ses_path.c_str());
    std::array<uint8_t, 32> fp{}, key{};
    for (size_t i = 0; i < 32; ++i) {
        fp[i] = static_cast<uint8_t>(0x40 + i);
        key[i] = static_cast<uint8_t>(0x80 + i);
    }
    std::string why;
    auto snap = make_base(s, s.pos, 0x21);
    const uint64_t payload_bytes = snap.history.size() * 4u + snap.running.size() +
                                   snap.kv.size() + snap.pooled.size();
    const double crc_ms = median_ms(reps, [&]() { (void)b70::base_snapshot_payload_crc(snap); });
    const double write_ms = median_ms(reps, [&]() {
        if (!b70::write_base_snapshot_aeb1(aeb1_path, snap, key, fp, &why))
            std::fprintf(stderr, "AEB1 write failed: %s\n", why.c_str());
    });
    const uint64_t aeb1_bytes = file_size_of(aeb1_path);
    const double read_ms = median_ms(reps, [&]() {
        b70::BaseSnapshot loaded;
        if (!b70::read_base_snapshot_aeb1(aeb1_path, &loaded, nullptr, &why))
            std::fprintf(stderr, "AEB1 read failed: %s\n", why.c_str());
    });

    const b70::SessionSnapshotGeometry geom = geom_for(s);
    b70::SessionSnapshotDelta first;
    first.pos = s.pos;
    first.history_append = std::move(snap.history);
    first.running.assign(snap.running.begin(), snap.running.end());
    first.kv_append.assign(snap.kv.begin(), snap.kv.end());
    first.pooled_append.assign(snap.pooled.begin(), snap.pooled.end());
    b70::SessionSnapshotInfo info;
    const double s_create_ms = median_ms(reps, [&]() {
        if (!b70::SessionSnapshotFile::create(ses_path, geom, fp, key, first, &info, &why))
            std::fprintf(stderr, "AES1 create failed: %s\n", why.c_str());
    });
    const uint64_t s_bytes = file_size_of(ses_path);
    std::vector<double> sloads;
    for (int r = 0; r < reps; ++r) {
        drop_file_cache(ses_path);
        const auto t0 = Clock::now();
        b70::SessionSnapshot loaded;
        if (!b70::SessionSnapshotFile::load(ses_path, geom, fp, &loaded, nullptr, &key, true, &why))
            std::fprintf(stderr, "AES1 load failed: %s\n", why.c_str());
        sloads.push_back(ms_since(t0));
    }
    std::sort(sloads.begin(), sloads.end());
    const double s_load_ms = sloads[sloads.size() / 2];

    const int delta_tokens = (s.pos >= 16384) ? 8192 : std::max(1, s.pos / 2);
    b70::SessionSnapshotDelta delta;
    for (int i = 0; i < delta_tokens; ++i) delta.history_append.push_back(100000 + i);
    delta.running.assign(static_cast<std::size_t>(s.running), 0x55);
    delta.kv_append.assign(static_cast<std::size_t>((s.kv * delta_tokens) / static_cast<uint64_t>(s.pos)), 0x66);
    delta.pooled_append.assign(static_cast<std::size_t>((s.pooled * delta_tokens) / static_cast<uint64_t>(s.pos)), 0x77);
    std::vector<double> appends_ms;
    std::vector<uint64_t> appends_bytes;
    int cur_pos = s.pos;
    for (int r = 0; r < reps; ++r) {
        delta.pos = cur_pos + delta_tokens;
        const auto t0 = Clock::now();
        b70::SessionSnapshotInfo ai;
        if (!b70::SessionSnapshotFile::append(ses_path, delta, &ai, &why))
            std::fprintf(stderr, "AES1 append failed: %s\n", why.c_str());
        appends_ms.push_back(ms_since(t0));
        appends_bytes.push_back(ai.committed_end - info.committed_end);
        info = ai;
        cur_pos = delta.pos;
    }
    std::sort(appends_ms.begin(), appends_ms.end());
    std::sort(appends_bytes.begin(), appends_bytes.end());
    const double append_ms = appends_ms[appends_ms.size() / 2];
    const uint64_t append_bytes = appends_bytes[appends_bytes.size() / 2];
    const double save_pct = aeb1_bytes ? 100.0 * (1.0 - static_cast<double>(append_bytes) / static_cast<double>(aeb1_bytes)) : 0.0;
    std::printf("BENCH scenario=%s pos=%d tag=%d payload_bytes=%llu aeb1_bytes=%llu crc_ms=%.2f "
                "aeb1_write_ms=%.2f aeb1_read_ms=%.2f restart_load_ms=%.2f aes1_full_bytes=%llu "
                "aes1_create_ms=%.2f aes1_load_ms=%.2f append_tokens=%d append_bytes=%llu "
                "append_ms=%.2f append_vs_full_bytes_saved_pct=%.1f\n",
                s.name, s.pos, s.kv_tag, (unsigned long long)payload_bytes,
                (unsigned long long)aeb1_bytes, crc_ms, write_ms, read_ms, read_ms,
                (unsigned long long)s_bytes, s_create_ms, s_load_ms, delta_tokens,
                (unsigned long long)append_bytes, append_ms, save_pct);
    ::unlink(aeb1_path.c_str());
    ::unlink(ses_path.c_str());
}

void run_trajectory(const std::string& dir) {
    // q8_0 session growing 20K -> 60K in 8K-token saves: 6 full rewrites vs 1 create + 5 appends.
    Scenario q8{"q8_traj", 20000, 1, 66552832ull, 20000ull * 13760ull, (20000ull / 4u) * 2816ull, 0};
    const int positions[] = {20000, 28000, 36000, 44000, 52000, 60000};
    std::array<uint8_t, 32> fp{}, key{};
    for (size_t i = 0; i < 32; ++i) {
        fp[i] = static_cast<uint8_t>(0x10 + i);
        key[i] = static_cast<uint8_t>(0x20 + i);
    }
    std::string why;
    double full_ms_sum = 0.0;
    uint64_t full_bytes_sum = 0;
    for (int pos : positions) {
        Scenario sc = q8;
        sc.pos = pos;
        sc.kv = static_cast<uint64_t>(pos) * 13760ull;
        sc.pooled = (static_cast<uint64_t>(pos) / 4u) * 2816ull;
        sc.history = static_cast<uint64_t>(pos) * 4ull;
        auto snap = make_base(sc, pos, 0x31);
        const std::string path = dir + "/traj_full_" + std::to_string(pos) + ".aeb1";
        ::unlink(path.c_str());
        const auto t0 = Clock::now();
        if (!b70::write_base_snapshot_aeb1(path, snap, key, fp, &why))
            std::fprintf(stderr, "traj AEB1 write failed: %s\n", why.c_str());
        const double step_ms = ms_since(t0);
        const uint64_t step_bytes = file_size_of(path);
        full_ms_sum += step_ms;
        full_bytes_sum += step_bytes;
        std::printf("TRAJ_STEP pos=%d bytes=%llu ms=%.2f\n", pos,
                    (unsigned long long)step_bytes, step_ms);
        ::unlink(path.c_str());
    }
    Scenario base = q8;
    base.pos = positions[0];
    auto snap0 = make_base(base, positions[0], 0x31);
    b70::SessionSnapshotGeometry geom = geom_for(base);
    b70::SessionSnapshotDelta delta;
    delta.pos = positions[0];
    delta.history_append = std::move(snap0.history);
    delta.running.assign(snap0.running.begin(), snap0.running.end());
    delta.kv_append.assign(snap0.kv.begin(), snap0.kv.end());
    delta.pooled_append.assign(snap0.pooled.begin(), snap0.pooled.end());
    const std::string spath = dir + "/traj.aes1";
    ::unlink(spath.c_str());
    const auto t0 = Clock::now();
    b70::SessionSnapshotInfo info;
    if (!b70::SessionSnapshotFile::create(spath, geom, fp, key, delta, &info, &why))
        std::fprintf(stderr, "traj AES1 create failed: %s\n", why.c_str());
    double inc_ms_sum = ms_since(t0);
    for (size_t i = 1; i < sizeof(positions) / sizeof(positions[0]); ++i) {
        const int step = positions[i] - positions[i - 1];
        b70::SessionSnapshotDelta d;
        d.pos = positions[i];
        for (int t = 0; t < step; ++t) d.history_append.push_back(100000 + t);
        d.running.assign(static_cast<std::size_t>(base.running), static_cast<uint8_t>(0x50 + i));
        d.kv_append.assign(static_cast<std::size_t>(step) * 13760u, 0x61);
        d.pooled_append.assign(static_cast<std::size_t>(step / 4) * 2816u, 0x71);
        const auto a0 = Clock::now();
        b70::SessionSnapshotInfo ai;
        if (!b70::SessionSnapshotFile::append(spath, d, &ai, &why))
            std::fprintf(stderr, "traj AES1 append failed: %s\n", why.c_str());
        inc_ms_sum += ms_since(a0);
        info = ai;
    }
    const uint64_t inc_bytes = file_size_of(spath);
    const double byte_saving = full_bytes_sum
                                   ? 100.0 * (1.0 - static_cast<double>(inc_bytes) / static_cast<double>(full_bytes_sum))
                                   : 0.0;
    const double time_saving = full_ms_sum ? 100.0 * (1.0 - inc_ms_sum / full_ms_sum) : 0.0;
    std::printf("TRAJ scenario=q8_0_20K_to_60K saves=6 full_rewrite_bytes=%llu full_rewrite_ms=%.2f "
                "incremental_bytes=%llu incremental_ms=%.2f bytes_saved_pct=%.1f time_saved_pct=%.1f\n",
                (unsigned long long)full_bytes_sum, full_ms_sum, (unsigned long long)inc_bytes,
                inc_ms_sum, byte_saving, time_saving);
    ::unlink(spath.c_str());
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string dir = "/tmp/b70_session_cache_bench";
    int reps = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") smoke = true;
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    if (reps < 1) reps = 1;
    ::mkdir(dir.c_str(), 0700);
    if (smoke) {
        Scenario a{"smoke_small", 256, 1, 4096, 256ull * 512ull, 64ull * 64ull, 1024};
        run_scenario(a, dir, 1);
        ::rmdir(dir.c_str());
        return 0;
    }
    const Scenario scenarios[] = {
        {"20K_q8_0", 20000, 1, 66552832ull, 20000ull * 13760ull, (20000ull / 4u) * 2816ull, 80000},
        {"60K_q8_0", 60000, 1, 66552832ull, 60000ull * 13760ull, (60000ull / 4u) * 2816ull, 240000},
        {"190K_q4v", 190000, 3, 66552832ull, 1570553312ull, (190000ull / 4u) * 2816ull, 760000},
    };
    for (const auto& s : scenarios) run_scenario(s, dir, reps);
    run_trajectory(dir);
    ::rmdir(dir.c_str());
    return 0;
}
