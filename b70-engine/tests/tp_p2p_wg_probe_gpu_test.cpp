// tp_p2p_wg_probe_gpu_test.cpp — isolated TP=2 P2P BF16 all-reduce workgroup/fence probe.
//
// Exercises the production TpP2PArBf16Kernel at 64/128/256 work-items (plus an
// exploratory 512 point and release/acquire / barrier-scope variants) on 2x Arc B580,
// with the production posted=0/1 completion paths. Every configuration is checked
// bit-exact against tp_p2p_bf16_wire_ref, including NaN/Inf/-0/subnormal edges, before
// the interleaved queue-ahead benchmark.
//
// Build (JIT):
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -fp-model=precise -ffp-contract=off \
//     b70-engine/tests/tp_p2p_wg_probe_gpu_test.cpp -o tp_p2p_wg_probe_gpu_test
#include "../../shared/device.hpp"
#include "../../shared/tp_allreduce.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

static bool submit_base(b70::TPAllReduce& ar, int wg, int r, sycl::queue& q, float* buf, size_t count) {
    if (!ar.p2p_ready || (r != 0 && r != 1) || !buf || count == 0 ||
        count > ar.p2p_cap_elems || (count & 7u) != 0u || ar.p2p_recv[r] == nullptr)
        return false;
    const uint32_t ep = ++ar.p2p_epoch[static_cast<size_t>(r)];
    const int peer = 1 - r;
    b70::TpP2PArBf16Kernel k{
        buf, ar.p2p_recv[r], ar.p2p_recv[peer], ar.p2p_flags[r], ar.p2p_flags[peer],
        ar.p2p_err[r], r, static_cast<int>(count), static_cast<int>(ar.p2p_slot_stride), ep,
        ar.p2p_posted ? 1 : 0};
    q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(wg, wg), k); });
    return true;
}

struct VariantCfg {
    const char* name;
    int wg;
    bool relaxed_spin;
    int b2_scope;  // 0=system, 1=device, 2=work_group
    bool base;     // use production TpP2PArBf16Kernel
};

static bool wait_epoch_variant(uint32_t* my_flag_slot, uint32_t ep, bool relaxed) {
    if (!relaxed) return b70::tp_p2p_wait_epoch(my_flag_slot, ep);
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space> mf(*my_flag_slot);
    uint32_t spins = 0;
    while ((int32_t)(mf.load(sycl::memory_order::relaxed) - ep) < 0) {
        if (++spins > b70::TP_P2P_SPIN_LIMIT) return false;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return true;
}

struct VarKernel {
    using V4 = sycl::vec<uint32_t, 4>;
    float* buf;
    uint16_t* my_recv;
    uint16_t* peer_recv;
    uint32_t* my_flags;
    uint32_t* peer_flags;
    uint32_t* err;
    int rank;
    int n_elems;
    int slot_stride;
    uint32_t ep;
    int posted;
    int relaxed;
    int b2_scope;

    static inline uint32_t bf16_rne_bits(uint32_t u) {
        return ((u & 0x7FFFFFFFu) > 0x7F800000u)
            ? 0x7FC0u
            : ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    static inline uint32_t pack2(uint32_t ua, uint32_t ub) {
        return bf16_rne_bits(ua) | (bf16_rne_bits(ub) << 16);
    }
    static inline float bf16_bits_to_f32(uint32_t b) { return sycl::bit_cast<float>(b << 16); }
    static inline uint32_t f32_bits_to_bf16(float f) {
        return bf16_rne_bits(sycl::bit_cast<uint32_t>(f));
    }
    static inline uint32_t sum_word(uint32_t ws, uint32_t wp, int rank) {
        const uint32_t w0 = (rank == 0) ? ws : wp;
        const uint32_t w1 = (rank == 0) ? wp : ws;
        const float s0 = bf16_bits_to_f32(w0 & 0xFFFFu) + bf16_bits_to_f32(w1 & 0xFFFFu);
        const float s1 = bf16_bits_to_f32((w0 >> 16) & 0xFFFFu) + bf16_bits_to_f32((w1 >> 16) & 0xFFFFu);
        return f32_bits_to_bf16(s0) | (f32_bits_to_bf16(s1) << 16);
    }

    void operator()(sycl::nd_item<1> it) const {
        auto g = it.get_group();
        const int lid = (int)it.get_local_linear_id();
        const int nthreads = (int)it.get_local_range(0);
        const int n_vec = n_elems >> 3;
        const uint32_t slot = ep & 1u;
        const size_t base = ((size_t)slot * 2u + (size_t)rank) * (size_t)slot_stride;
        V4* pdst = reinterpret_cast<V4*>(peer_recv + base);
        const V4* src4 = reinterpret_cast<const V4*>(buf);
        for (int v = lid; v < n_vec; v += nthreads) {
            const V4 a = src4[2 * v];
            const V4 b = src4[2 * v + 1];
            pdst[v] = V4(pack2(a[0], a[1]), pack2(a[2], a[3]),
                         pack2(b[0], b[1]), pack2(b[2], b[3]));
        }
        sycl::group_barrier(g, sycl::memory_scope::system);
        if (lid == 0) {
            b70::tp_p2p_publish_epoch(peer_flags + rank, ep, posted);
            const int peer = 1 - rank;
            if (!wait_epoch_variant(my_flags + peer, ep, relaxed != 0)) *err = 1u;
        }
        if (b2_scope == 0) sycl::group_barrier(g, sycl::memory_scope::system);
        else if (b2_scope == 1) sycl::group_barrier(g, sycl::memory_scope::device);
        else sycl::group_barrier(g, sycl::memory_scope::work_group);
        if (*err != 0u) return;
        const size_t peer_base = ((size_t)slot * 2u + (size_t)(1 - rank)) * (size_t)slot_stride;
        const V4* pv = reinterpret_cast<const V4*>(my_recv + peer_base);
        V4* dst4 = reinterpret_cast<V4*>(buf);
        for (int v = lid; v < n_vec; v += nthreads) {
            const V4 a = src4[2 * v];
            const V4 b = src4[2 * v + 1];
            const uint32_t ow[4] = {
                pack2(a[0], a[1]), pack2(a[2], a[3]),
                pack2(b[0], b[1]), pack2(b[2], b[3])
            };
            const V4 pw = pv[v];
            const uint32_t r0 = sum_word(ow[0], pw[0], rank);
            const uint32_t r1 = sum_word(ow[1], pw[1], rank);
            const uint32_t r2 = sum_word(ow[2], pw[2], rank);
            const uint32_t r3 = sum_word(ow[3], pw[3], rank);
            dst4[2 * v]     = V4((r0 & 0xFFFFu) << 16, r0 & 0xFFFF0000u,
                                 (r1 & 0xFFFFu) << 16, r1 & 0xFFFF0000u);
            dst4[2 * v + 1] = V4((r2 & 0xFFFFu) << 16, r2 & 0xFFFF0000u,
                                 (r3 & 0xFFFFu) << 16, r3 & 0xFFFF0000u);
        }
    }
};

static bool submit_cfg(b70::TPAllReduce& ar, const VariantCfg& cfg, int r, sycl::queue& q,
                       float* buf, size_t count) {
    if (cfg.base) return submit_base(ar, cfg.wg, r, q, buf, count);
    if (!ar.p2p_ready || (r != 0 && r != 1) || !buf || count == 0 ||
        count > ar.p2p_cap_elems || (count & 7u) != 0u || ar.p2p_recv[r] == nullptr)
        return false;
    const uint32_t ep = ++ar.p2p_epoch[static_cast<size_t>(r)];
    const int peer = 1 - r;
    VarKernel k{buf, ar.p2p_recv[r], ar.p2p_recv[peer], ar.p2p_flags[r], ar.p2p_flags[peer],
                ar.p2p_err[r], r, static_cast<int>(count), static_cast<int>(ar.p2p_slot_stride), ep,
                ar.p2p_posted ? 1 : 0, cfg.relaxed_spin ? 1 : 0, cfg.b2_scope};
    q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(cfg.wg, cfg.wg), k); });
    return true;
}

int main() {
    setenv("B70_TP_P2P", "1", 1);
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.size() < 2) {
        std::printf("[SKIP] need 2 GPUs (got %zu)\n", gpus.size());
        return 0;
    }
    std::vector<sycl::device> sel = {gpus[0], gpus[1]};
    if (!b70::l0_devices_can_access_peer(sel)) {
        std::printf("[SKIP] cards lack Level Zero peer access\n");
        return 0;
    }
    sycl::context ctx(sel);
    std::vector<b70::DeviceContext> devs;
    devs.reserve(2);
    devs.emplace_back(gpus[0], 0, false, &ctx);
    devs.emplace_back(gpus[1], 1, false, &ctx);

    std::vector<VariantCfg> cfgs = {
        {"base64", 64, false, 0, true},
        {"base128", 128, false, 0, true},
        {"base256", 256, false, 0, true},
        {"base512", 512, false, 0, true},
        {"b2_wg_256", 256, false, 2, false},
        {"b2_dev_256", 256, false, 1, false},
        {"relaxed_256", 256, true, 0, false},
    };
    const std::vector<size_t> counts = {2048, 3840, 4096, 6144, 8192, 10240, 16384};
    const size_t maxN = 16384;
    float* buf[2] = {devs[0].alloc_dev<float>(maxN), devs[1].alloc_dev<float>(maxN)};
    const int K = 512;
    const int reps = 15;

    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-40f, -1e-40f, 3.4028235e38f, -3.4028235e38f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
        1.0e-30f, 16777216.0f, 16777215.0f, -0.0001234567f};

    for (int posted = 0; posted <= 1; ++posted) {
        setenv("B70_TP_P2P_POSTED", posted ? "1" : "0", 1);
        b70::TPAllReduce ar;
        ar.init(2, 65536, 16384);
        (void)ar.init_l0(devs);
        if (!ar.init_p2p(devs, 16384)) {
            std::printf("FAIL init_p2p posted=%d\n", posted);
            return 1;
        }
        std::mt19937 rng(12345 + posted);
        std::uniform_real_distribution<float> dist(-300.0f, 300.0f);
        std::vector<float> p0(maxN), p1(maxN), o0(maxN), o1(maxN), expect(maxN);
        for (size_t i = 0; i < maxN; ++i) {
            p0[i] = dist(rng);
            p1[i] = dist(rng);
        }
        // Gate: every config x count x 3 epochs bit-exact vs host BF16 wire reference.
        for (const auto& cfg : cfgs) {
            for (size_t N : counts) {
                for (int it = 0; it < 3; ++it) {
                    if (it == 0) {
                        for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
                            p0[i] = specials[i];
                            p1[i] = specials[(i + 5u) % (sizeof(specials) / sizeof(specials[0]))];
                        }
                    }
                    devs[0].q.memcpy(buf[0], p0.data(), N * sizeof(float));
                    devs[1].q.memcpy(buf[1], p1.data(), N * sizeof(float));
                    devs[0].q.wait();
                    devs[1].q.wait();
                    if (!submit_cfg(ar, cfg, 0, devs[0].q, buf[0], N) ||
                        !submit_cfg(ar, cfg, 1, devs[1].q, buf[1], N)) {
                        std::printf("FAIL submit posted=%d cfg=%s N=%zu\n", posted, cfg.name, N);
                        return 1;
                    }
                    devs[0].q.wait();
                    devs[1].q.wait();
                    devs[0].q.memcpy(o0.data(), buf[0], N * sizeof(float));
                    devs[1].q.memcpy(o1.data(), buf[1], N * sizeof(float));
                    devs[0].q.wait();
                    devs[1].q.wait();
                    b70::tp_p2p_bf16_wire_ref(expect.data(), p0.data(), p1.data(), N);
                    for (size_t i = 0; i < N; ++i) {
                        const uint32_t eb = std::bit_cast<uint32_t>(expect[i]);
                        if (std::bit_cast<uint32_t>(o0[i]) != eb || std::bit_cast<uint32_t>(o1[i]) != eb) {
                            std::printf("FAIL parity posted=%d cfg=%s N=%zu it=%d i=%zu got0=%08x got1=%08x expect=%08x\n",
                                        posted, cfg.name, N, it, i, std::bit_cast<uint32_t>(o0[i]),
                                        std::bit_cast<uint32_t>(o1[i]), eb);
                            return 1;
                        }
                    }
                    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
                        p0[i] = dist(rng);
                        p1[i] = dist(rng);
                    }
                }
            }
            std::printf("[PASS] parity posted=%d cfg=%-12s counts=7x3 epochs bit-exact\n",
                        posted, cfg.name);
        }
        // Interleaved rotated benchmark: K back-to-back collectives per arm and rep.
        for (size_t N : counts) {
            std::vector<std::vector<double>> samples(cfgs.size());
            for (int rep = 0; rep < reps; ++rep) {
                const size_t rot = static_cast<size_t>(rep) % cfgs.size();
                for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                    const size_t idx = (ci + rot) % cfgs.size();
                    const auto& cfg = cfgs[idx];
                    devs[0].q.memcpy(buf[0], p0.data(), N * sizeof(float));
                    devs[1].q.memcpy(buf[1], p1.data(), N * sizeof(float));
                    devs[0].q.wait();
                    devs[1].q.wait();
                    auto st0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < K; ++k) {
                        if (!submit_cfg(ar, cfg, 0, devs[0].q, buf[0], N) ||
                            !submit_cfg(ar, cfg, 1, devs[1].q, buf[1], N)) {
                            std::printf("FAIL bench posted=%d cfg=%s N=%zu\n", posted, cfg.name, N);
                            return 1;
                        }
                    }
                    devs[0].q.wait();
                    devs[1].q.wait();
                    auto st1 = std::chrono::steady_clock::now();
                    const double us = std::chrono::duration<double, std::micro>(st1 - st0).count() /
                                      static_cast<double>(K);
                    samples[idx].push_back(us);
                }
            }
            std::printf("POSTED=%d N=%zu\n", posted, N);
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                auto v = samples[ci];
                std::sort(v.begin(), v.end());
                std::printf("  %-12s median=%.3f min=%.3f max=%.3f\n",
                            cfgs[ci].name, v[v.size() / 2], v.front(), v.back());
            }
        }
    }
    devs[0].q.wait();
    devs[1].q.wait();
    std::printf("[DONE] TP P2P workgroup/fence probe\n");
    return 0;
}
