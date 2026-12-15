// tp_p2p_gpu_test.cpp — GPU parity test for the B70_TP_P2P TP=2 BF16 decode allreduce
// (TpP2PArBf16Kernel / TPAllReduce::init_p2p + p2p_bf16_rank). Runs real P2P exchanges
// between two peer-capable cards and checks every output bit against the existing host
// BF16 wire reduction (tp_reduce_bf16_slice + unpack), including NaN/Inf/-0/subnormal edges.
// Build (JIT):
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -fp-model=precise -ffp-contract=off b70-engine/tests/tp_p2p_gpu_test.cpp -o /tmp/tp_p2p_gpu_test
// (No -lze_loader: Level Zero peer symbols are resolved with dlopen(RTLD_NOLOAD) like the engine.)
#include "../../shared/device.hpp"
#include "../../shared/tp_allreduce.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main() {
    setenv("B70_TP_P2P", "1", 1);
    setenv("B70_TP_P2P_POSTED", "0", 1);
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.size() < 2) {
        std::printf("[SKIP] TP P2P GPU test: need 2 GPUs (got %zu)\n", gpus.size());
        return 0;
    }
    std::vector<sycl::device> sel = {gpus[0], gpus[1]};
    if (!b70::l0_devices_can_access_peer(sel)) {
        std::printf("[SKIP] TP P2P GPU test: cards lack Level Zero peer access\n");
        return 0;
    }
    sycl::context ctx(sel);
    std::vector<b70::DeviceContext> devs;
    devs.reserve(2);
    devs.emplace_back(gpus[0], 0, false, &ctx);
    devs.emplace_back(gpus[1], 1, false, &ctx);

    b70::TPAllReduce ar;
    ar.init(2, 65536, 16384);
    (void)ar.init_l0(devs);
    if (!ar.init_p2p(devs, 16384)) {
        std::printf("FAIL: init_p2p did not enable P2P\n");
        return 1;
    }
    constexpr int H = 2048;
    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-40f, -1e-40f, 3.4028235e38f, -3.4028235e38f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
        1.0e-30f, 16777216.0f, 16777215.0f, -0.0001234567f
    };
    constexpr size_t kMaxN = 8 * H;
    float* buf[2] = {devs[0].alloc_dev<float>(kMaxN), devs[1].alloc_dev<float>(kMaxN)};
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-300.0f, 300.0f);
    std::vector<float> p0(kMaxN), p1(kMaxN), o0(kMaxN), o1(kMaxN), expect(kMaxN);
    std::vector<uint16_t> b0(kMaxN), b1(kMaxN), bs(kMaxN);
    uint32_t epochs = 0;
    for (int M : {1, 2, 3, 5, 8}) {
        const size_t N = static_cast<size_t>(M) * H;
        for (int it = 0; it < 3; ++it) {
            for (size_t i = 0; i < N; ++i) {
                if (it == 0 && i < sizeof(specials) / sizeof(specials[0])) {
                    p0[i] = specials[i];
                    p1[i] = specials[(i + 5u) % (sizeof(specials) / sizeof(specials[0]))];
                } else {
                    p0[i] = dist(rng);
                    p1[i] = dist(rng);
                }
            }
            devs[0].q.memcpy(buf[0], p0.data(), N * sizeof(float));
            devs[1].q.memcpy(buf[1], p1.data(), N * sizeof(float));
            devs[0].q.wait();
            devs[1].q.wait();
            if (!ar.p2p_bf16_rank(0, devs[0].q, buf[0], N, nullptr) ||
                !ar.p2p_bf16_rank(1, devs[1].q, buf[1], N, nullptr)) {
                std::printf("FAIL: p2p_bf16_rank rejected M=%d N=%zu\n", M, N);
                return 1;
            }
            ++epochs;
            devs[0].q.wait();
            devs[1].q.wait();
            devs[0].q.memcpy(o0.data(), buf[0], N * sizeof(float));
            devs[1].q.memcpy(o1.data(), buf[1], N * sizeof(float));
            devs[0].q.wait();
            devs[1].q.wait();
            for (size_t i = 0; i < N; ++i) {
                b0[i] = b70::tp_f32_to_bf16_rne(p0[i]);
                b1[i] = b70::tp_f32_to_bf16_rne(p1[i]);
            }
            const uint16_t* srcs[2] = {b0.data(), b1.data()};
            b70::tp_reduce_bf16_slice(bs.data(), srcs, 2, 0, N);
            for (size_t i = 0; i < N; ++i) {
                expect[i] = b70::tp_bf16_to_f32(bs[i]);
                const uint32_t eb = std::bit_cast<uint32_t>(expect[i]);
                if (std::bit_cast<uint32_t>(o0[i]) != eb || std::bit_cast<uint32_t>(o1[i]) != eb) {
                    std::printf("FAIL: M=%d it=%d i=%zu got0=%08x got1=%08x expect=%08x\n",
                                M, it, i, std::bit_cast<uint32_t>(o0[i]),
                                std::bit_cast<uint32_t>(o1[i]), eb);
                    return 1;
                }
            }
        }
    }
    std::printf("[PASS] TP P2P BF16 decode allreduce GPU parity: M=1,2,3,5,8 x 3 epochs (%u collectives), "
                "bit-exact vs host BF16 wire incl. NaN/Inf/-0 edges\n", epochs);

    // Queue-ahead stress: one decode run is ~54 steps x 80 collectives. Queue thousands of independent
    // collectives back-to-back on both in-order queues (no host waits) and verify every output slice.
    {
        const size_t K = 4320, N = H;
        float* sbuf[2] = {devs[0].alloc_dev<float>(K * N), devs[1].alloc_dev<float>(K * N)};
        std::vector<float> sp0(K * N), sp1(K * N), so0(K * N), so1(K * N);
        for (size_t i = 0; i < K * N; ++i) {
            sp0[i] = dist(rng);
            sp1[i] = dist(rng);
        }
        devs[0].q.memcpy(sbuf[0], sp0.data(), K * N * sizeof(float));
        devs[1].q.memcpy(sbuf[1], sp1.data(), K * N * sizeof(float));
        devs[0].q.wait();
        devs[1].q.wait();
        auto st0 = std::chrono::steady_clock::now();
        for (size_t k = 0; k < K; ++k) {
            if (!ar.p2p_bf16_rank(0, devs[0].q, sbuf[0] + k * N, N, nullptr) ||
                !ar.p2p_bf16_rank(1, devs[1].q, sbuf[1] + k * N, N, nullptr)) {
                std::printf("FAIL: stress p2p_bf16_rank rejected k=%zu\n", k);
                return 1;
            }
        }
        devs[0].q.wait();
        devs[1].q.wait();
        auto st1 = std::chrono::steady_clock::now();
        devs[0].q.memcpy(so0.data(), sbuf[0], K * N * sizeof(float));
        devs[1].q.memcpy(so1.data(), sbuf[1], K * N * sizeof(float));
        devs[0].q.wait();
        devs[1].q.wait();
        int bad = 0;
        std::vector<uint16_t> rb0(N), rb1(N), rbs(N);
        for (size_t k = 0; k < K; ++k) {
            const float* a = sp0.data() + k * N;
            const float* b = sp1.data() + k * N;
            for (size_t i = 0; i < N; ++i) {
                rb0[i] = b70::tp_f32_to_bf16_rne(a[i]);
                rb1[i] = b70::tp_f32_to_bf16_rne(b[i]);
            }
            const uint16_t* rsrc[2] = {rb0.data(), rb1.data()};
            b70::tp_reduce_bf16_slice(rbs.data(), rsrc, 2, 0, N);
            for (size_t i = 0; i < N; ++i) {
                const uint32_t eb = std::bit_cast<uint32_t>(b70::tp_bf16_to_f32(rbs[i]));
                const float* c0 = so0.data() + k * N;
                const float* c1 = so1.data() + k * N;
                if (std::bit_cast<uint32_t>(c0[i]) != eb || std::bit_cast<uint32_t>(c1[i]) != eb) {
                    ++bad;
                    if (bad <= 5) {
                        std::printf("FAIL stress k=%zu i=%zu got0=%08x got1=%08x expect=%08x\n",
                                    k, i, std::bit_cast<uint32_t>(c0[i]),
                                    std::bit_cast<uint32_t>(c1[i]), eb);
                    }
                }
            }
        }
        const double us = std::chrono::duration<double, std::micro>(st1 - st0).count() / static_cast<double>(K);
        std::printf("%s TP P2P stress: %zu back-to-back collectives, %.2f us/collective, mismatches=%d\n",
                    bad == 0 ? "[PASS]" : "[FAIL]", K, us, bad);
        if (bad != 0) return 1;
    }
    return 0;
}
