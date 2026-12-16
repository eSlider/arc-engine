// gate0_h2d_bench.cpp — Gate 0 PCIe/H2D/D2H microbenchmark for #784.
// Uses per-device SYCL context, device USM (malloc_device) and pinned host USM
// (malloc_host) to measure streaming bandwidth, small-copy latency at QD=1 and
// QD=8 (separate in-order queues), and a QSA cold-KV scatter burst (512 blocks x
// 2176 B/layer/rank). Build (JIT):
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -fsycl b70-engine/tests/gate0_h2d_bench.cpp -o /tmp/opencode/gate0_h2d_bench
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

struct Card {
    sycl::device dev;
    sycl::context ctx;
    sycl::queue q0;
    std::vector<sycl::queue> q8;
};

void bench_card(const sycl::device& dev, size_t idx) {
    const size_t total = dev.get_info<sycl::info::device::global_mem_size>();
    const std::string name = dev.get_info<sycl::info::device::name>();
    std::printf("\n=== card %zu: %s global_mem=%.2f GiB ===\n", idx, name.c_str(),
                static_cast<double>(total) / 1073741824.0);
    std::fflush(stdout);

    sycl::context ctx(dev);
    sycl::property_list ino{sycl::property::queue::in_order{}};
    sycl::queue q0(ctx, dev, ino);
    std::vector<sycl::queue> q8;
    for (int i = 0; i < 8; ++i) q8.emplace_back(ctx, dev, ino);

    constexpr size_t kBuf = 64ULL << 20;
    uint8_t* dbuf = sycl::malloc_device<uint8_t>(kBuf, dev, ctx);
    uint8_t* hbuf = sycl::malloc_host<uint8_t>(kBuf, ctx);
    if (!dbuf || !hbuf) {
        std::printf("  alloc failed dev=%p host=%p\n", (void*)dbuf, (void*)hbuf);
        return;
    }
    for (size_t i = 0; i < kBuf; ++i) hbuf[i] = static_cast<uint8_t>(i * 131u + 7u);
    // Data-integrity check: device memset -> pinned H2D -> pinned D2H -> compare.
    q0.memset(dbuf, 0, 4096);
    q0.memcpy(dbuf, hbuf, 4096);
    q0.memcpy(hbuf + 4096, dbuf, 4096);
    q0.wait();
    if (std::memcmp(hbuf, hbuf + 4096, 4096) != 0) {
        std::printf("  WARN: 4K copy data-integrity check FAILED\n");
    } else {
        std::printf("  copy data-integrity check: OK (4K H2D+D2H round-trip)\n");
    }
    // Warm up the copy engine.
    q0.memset(dbuf, 1, kBuf);
    q0.memcpy(dbuf, hbuf, 1u << 20);
    q0.wait();

    // 1. Streaming 64 MiB pinned H2D/D2H, QD=1.
    for (int dir = 0; dir < 2; ++dir) {
        const char* label = dir == 0 ? "H2D" : "D2H";
        constexpr int reps = 4;
        auto t0 = clk::now();
        for (int r = 0; r < reps; ++r) {
            if (dir == 0) q0.memcpy(dbuf, hbuf, kBuf);
            else q0.memcpy(hbuf, dbuf, kBuf);
            q0.wait();
        }
        const double ms = ms_since(t0);
        const double bytes = static_cast<double>(reps) * kBuf;
        std::printf("  stream64MiB %s QD1: %.2f ms total, %.1f MB/s (%.2f GB/s)\n",
                    label, ms, bytes / 1e6 / (ms / 1e3),
                    bytes / 1e9 / (ms / 1e3));
        std::fflush(stdout);
    }

    // 2. Size/queue sweep: pinned H2D/D2H at QD=1 and QD=8.
    const size_t sizes[] = {2048, 4096, 65536, 2ULL << 20};
    for (int dir = 0; dir < 2; ++dir) {
        const char* label = dir == 0 ? "H2D" : "D2H";
        for (size_t sz : sizes) {
            for (int qd : {1, 8}) {
                const size_t target = 32ULL << 20;
                size_t batches = target / (sz * static_cast<size_t>(qd));
                batches = std::clamp<size_t>(batches, 256, 20000);
                const size_t per_copy_batches = batches;
                // Warmup one batch.
                for (int i = 0; i < qd; ++i) {
                    uint8_t* dst = dbuf + static_cast<size_t>(i) * sz;
                    if (dir == 0) q8[static_cast<size_t>(i % 8)].memcpy(dst, hbuf + i * 64, sz);
                    else q8[static_cast<size_t>(i % 8)].memcpy(hbuf + i * 64, dst, sz);
                }
                for (int i = 0; i < qd; ++i) q8[static_cast<size_t>(i % 8)].wait();
                auto t0 = clk::now();
                for (size_t b = 0; b < per_copy_batches; ++b) {
                    for (int i = 0; i < qd; ++i) {
                        uint8_t* dst = dbuf + (static_cast<size_t>((i + (b & 7)) % 8) * sz);
                        sycl::queue& q = qd == 1 ? q0 : q8[static_cast<size_t>(i)];
                        if (dir == 0) q.memcpy(dst, hbuf + i * 64, sz);
                        else q.memcpy(hbuf + i * 64, dst, sz);
                    }
                    if (qd == 8) {
                        for (int i = 0; i < 8; ++i) q8[static_cast<size_t>(i)].wait();
                    } else {
                        q0.wait();
                    }
                }
                const double ms = ms_since(t0);
                const double bytes = static_cast<double>(per_copy_batches) * qd * sz;
                const double mbps = bytes / 1e6 / (ms / 1e3);
                const double lat_us = qd == 1 ? (ms * 1000.0 / (per_copy_batches * qd))
                                              : (ms * 1000.0 / per_copy_batches);
                std::printf("  size=%-7zu %s QD=%d: copies=%zu %.2f ms  %.1f MB/s  latency=%.2f us/op\n",
                            sz, label, qd, per_copy_batches * qd, ms, mbps, lat_us);
                std::fflush(stdout);
            }
        }
    }

    // 3. QSA cold-KV scatter burst: N blocks x 2176 B (4 tokens, q8_0 K+V+scales, 1 rank, 1 layer).
    //    Random device offsets inside 64 MiB, H2D from pinned host table.
    {
        constexpr size_t kBlock = 2176;
        constexpr size_t kSlab = kBuf / kBlock;
        std::mt19937 rng(784);
        std::vector<uint32_t> offs(kSlab);
        std::iota(offs.begin(), offs.end(), 0u);
        std::shuffle(offs.begin(), offs.end(), rng);
        for (int nblk : {128, 256, 512, 2048, 4096}) {
            const int reps = nblk >= 4096 ? 4 : (nblk >= 2048 ? 8 : 32);
            for (int qd : {1, 8}) {
                for (int r = 0; r < 4; ++r) {  // warmup
                    for (int i = 0; i < nblk; ++i) {
                        const size_t off = static_cast<size_t>(offs[static_cast<size_t>(i)]) * kBlock;
                        sycl::queue& q = qd == 1 ? q0 : q8[static_cast<size_t>(i % 8)];
                        q.memcpy(dbuf + off, hbuf + (static_cast<size_t>(i) * kBlock) % (kBuf - kBlock), kBlock);
                    }
                    if (qd == 8) { for (auto& q : q8) q.wait(); } else q0.wait();
                }
                auto t0 = clk::now();
                for (int r = 0; r < reps; ++r) {
                    for (int i = 0; i < nblk; ++i) {
                        const size_t off = static_cast<size_t>(offs[static_cast<size_t>(i)]) * kBlock;
                        sycl::queue& q = qd == 1 ? q0 : q8[static_cast<size_t>(i % 8)];
                        q.memcpy(dbuf + off, hbuf + (static_cast<size_t>(i) * kBlock) % (kBuf - kBlock), kBlock);
                    }
                    if (qd == 8) { for (auto& q : q8) q.wait(); } else q0.wait();
                }
                const double ms = ms_since(t0) / reps;
                const double bytes = static_cast<double>(nblk) * kBlock;
                std::printf("  coldKV %3d blk x2176B QD=%d: %.3f ms/layer/rank  %.1f MB/s  %.2f us/blk\n",
                            nblk, qd, ms, bytes / 1e6 / (ms / 1e3), ms * 1000.0 / nblk);
                std::fflush(stdout);
            }
        }
        // Gathered alternative: host-side gather of N blocks into contiguous buffer + one H2D.
        for (int kBlocks : {128, 512, 4096}) {
            const size_t kGather = static_cast<size_t>(kBlocks) * kBlock;
            uint8_t* gbuf = sycl::malloc_host<uint8_t>(kGather, ctx);
            if (!gbuf) continue;
            const int reps2 = kBlocks >= 4096 ? 16 : 64;
            double host_ms_total = 0.0;
            double dev_ms_total = 0.0;
            for (int r = 0; r < reps2; ++r) {
                auto t0 = clk::now();
                for (int i = 0; i < kBlocks; ++i) {
                    const size_t src = (static_cast<size_t>(offs[static_cast<size_t>(i % kSlab)]) * kBlock) % (kBuf - kBlock);
                    std::memcpy(gbuf + static_cast<size_t>(i) * kBlock, hbuf + src, kBlock);
                }
                host_ms_total += ms_since(t0);
                auto t1 = clk::now();
                q0.memcpy(dbuf, gbuf, kGather);
                q0.wait();
                dev_ms_total += ms_since(t1);
            }
            std::printf("  gather%4d host %.3f ms + contig %.2f MiB H2D %.3f ms (total %.3f ms/layer/rank)\n",
                        kBlocks, host_ms_total / reps2, static_cast<double>(kGather) / 1048576.0,
                        dev_ms_total / reps2, (host_ms_total + dev_ms_total) / reps2);
            std::fflush(stdout);
            sycl::free(gbuf, ctx);
        }
    }

    q0.wait();
    sycl::free(dbuf, ctx);
    sycl::free(hbuf, ctx);
}

}  // namespace

int main(int argc, char** argv) {
    int want = -1;
    if (argc > 1) want = std::atoi(argv[1]);
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    size_t idx = 0;
    for (const auto& d : devs) {
        const auto vid = d.get_info<sycl::info::device::vendor_id>();
        if (vid != 0x8086) continue;
        const size_t this_idx = idx++;
        if (want >= 0 && static_cast<int>(this_idx) != want) continue;
        try {
            bench_card(d, this_idx);
        } catch (const std::exception& e) {
            std::printf("card %zu exception: %s\n", this_idx, e.what());
        }
    }
    if (idx == 0) std::printf("no Intel GPU devices found\n");
    return 0;
}
