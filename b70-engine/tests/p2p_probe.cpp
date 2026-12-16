// p2p_probe.cpp — probe Level Zero peer access and cross-device copy for #784.
// Usage: p2p_probe <idx0> <idx1>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <dlfcn.h>
#include <level_zero/ze_api.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int main(int argc, char** argv) {
    int a = argc > 1 ? std::atoi(argv[1]) : 0;
    int b = argc > 2 ? std::atoi(argv[2]) : 2;
    auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> gpus;
    for (auto& d : all) {
        if (d.get_info<sycl::info::device::vendor_id>() != 0x8086) continue;
        if (d.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        gpus.push_back(d);
    }
    if (a < 0 || b < 0 || a >= (int)gpus.size() || b >= (int)gpus.size() || a == b) {
        std::printf("bad pair %d %d (intel gpus=%zu)\n", a, b, gpus.size());
        return 2;
    }
    auto za = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(gpus[a]);
    auto zb = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(gpus[b]);
    using Fn = ze_result_t (*)(ze_device_handle_t, ze_device_handle_t, ze_bool_t*);
    void* h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
    Fn can = h ? reinterpret_cast<Fn>(dlsym(h, "zeDeviceCanAccessPeer")) : nullptr;
    ze_bool_t ab = 0, ba = 0;
    ze_result_t rab = ZE_RESULT_ERROR_UNKNOWN, rba = ZE_RESULT_ERROR_UNKNOWN;
    if (can) {
        rab = can(za, zb, &ab);
        rba = can(zb, za, &ba);
    }
    std::printf("pair %d->%d can_access_peer a->b: rc=%d can=%d; b->a: rc=%d can=%d\n",
                a, b, (int)rab, (int)ab, (int)rba, (int)ba);
    if (!can || !ab || !ba) return 1;

    try {
        sycl::context ctx({gpus[a], gpus[b]});
        sycl::property_list ino{sycl::property::queue::in_order{}};
        sycl::queue qa(ctx, gpus[a], ino);
        sycl::queue qb(ctx, gpus[b], ino);
        constexpr size_t kBuf = 64ULL << 20;
        uint8_t* ba_ptr = sycl::malloc_device<uint8_t>(kBuf, gpus[a], ctx);
        uint8_t* bb_ptr = sycl::malloc_device<uint8_t>(kBuf, gpus[b], ctx);
        if (!ba_ptr || !bb_ptr) { std::printf("alloc failed %p %p\n", (void*)ba_ptr, (void*)bb_ptr); return 1; }
        qb.memset(bb_ptr, 0x5A, kBuf);
        qb.wait();
        // Data integrity + bandwidth for b->a and a->b cross-device copies.
        uint8_t* host = sycl::malloc_host<uint8_t>(4096, ctx);
        qa.memcpy(ba_ptr, bb_ptr, 4096);
        qa.memcpy(host, ba_ptr, 4096);
        qa.wait();
        bool ok = true;
        for (int i = 0; i < 4096; ++i) if (host[i] != 0x5A) { ok = false; break; }
        std::printf("p2p copy integrity b->a 4K: %s\n", ok ? "OK" : "FAIL");
        for (int dir = 0; dir < 2; ++dir) {
            const int reps = 4;
            auto t0 = clk::now();
            for (int r = 0; r < reps; ++r) {
                if (dir == 0) qa.memcpy(ba_ptr, bb_ptr, kBuf);
                else qb.memcpy(bb_ptr, ba_ptr, kBuf);
                if (dir == 0) qa.wait(); else qb.wait();
            }
            double m = ms(t0);
            double bytes = double(reps) * kBuf;
            std::printf("p2p stream64MiB %s->%s: %.2f ms total, %.1f MB/s\n",
                        dir == 0 ? "b" : "a", dir == 0 ? "a" : "b", m, bytes / 1e6 / (m / 1e3));
        }
        sycl::free(host, ctx);
        sycl::free(ba_ptr, ctx);
        sycl::free(bb_ptr, ctx);
    } catch (const std::exception& e) {
        std::printf("p2p copy exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
