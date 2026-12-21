// tp_p2p_gpu_test.cpp — GPU parity test for the B70_TP_P2P TP=2 BF16 decode allreduce
// (TpP2PArBf16Kernel / TPAllReduce::init_p2p + p2p_bf16_rank) and the exact QSA
// index-split exchange (TpP2PQsaIdxExchangeKernel / p2p_qsa_idx_exchange_rank). Runs real
// P2P exchanges between two peer-capable cards for both completion-flag paths
// (B70_TP_P2P_POSTED=0 and =1) and checks every output bit against the existing host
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

    for (int posted = 0; posted <= 1; ++posted) {
    setenv("B70_TP_P2P_POSTED", posted ? "1" : "0", 1);
    std::printf("=== TP P2P completion flag path: posted=%d ===\n", posted);
    b70::TPAllReduce ar;
    ar.init(2, 65536, 16384);
    (void)ar.init_l0(devs);
    if (!ar.init_p2p(devs, 16384)) {
        std::printf("FAIL: init_p2p did not enable P2P (posted=%d)\n", posted);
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
    std::printf("[PASS] TP P2P BF16 decode allreduce GPU parity (posted=%d): M=1,2,3,5,8 x 3 epochs "
                "(%u collectives), bit-exact vs host BF16 wire incl. NaN/Inf/-0 edges\n", posted, epochs);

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
        std::printf("%s TP P2P stress (posted=%d): %zu back-to-back collectives, %.2f us/collective, mismatches=%d\n",
                    bad == 0 ? "[PASS]" : "[FAIL]", posted, K, us, bad);
        if (bad != 0) return 1;
    }
    // #92: exact QSA index-split P2P exchange (float scores + int32 block ids), byte-exact vs host staging.
    if (!ar.init_p2p_qsa(devs, 3, 512)) {
        std::printf("FAIL: init_p2p_qsa did not enable P2P QSA exchange\n");
        return 1;
    }
    {
        constexpr int cap = 65536, nv = 160000, n_top = 512, n_chunks = 3;
        constexpr size_t cand_n = 2048;
        float* cs[2] = {devs[0].alloc_dev<float>(cand_n), devs[1].alloc_dev<float>(cand_n)};
        int32_t* cb[2] = {devs[0].alloc_dev<int32_t>(cand_n), devs[1].alloc_dev<int32_t>(cand_n)};
        std::vector<float> host_s[2];
        std::vector<int32_t> host_b[2];
        for (int r = 0; r < 2; ++r) {
            host_s[r].assign(cand_n, -12345.0f);
            host_b[r].assign(cand_n, -777);
        }
        for (int round = 0; round < 8; ++round) {
            std::vector<float> full_s(cand_n, -999.0f);
            std::vector<int32_t> full_b(cand_n, -999);
            for (int r = 0; r < 2; ++r) {
                std::fill(host_s[r].begin(), host_s[r].end(), -12345.0f - round);
                std::fill(host_b[r].begin(), host_b[r].end(), -777 - round);
            }
            for (int c = 0; c < n_chunks; ++c) {
                const int lo = c * cap;
                const int hi = (lo + cap) < nv ? (lo + cap) : nv;
                const int cnt = (hi - lo) < n_top ? (hi - lo) : n_top;
                int coff = 0;
                for (int j = 0; j < c; ++j) {
                    const int jlo = j * cap;
                    const int jhi = (jlo + cap) < nv ? (jlo + cap) : nv;
                    const int jw = jhi - jlo;
                    coff += jw < n_top ? jw : n_top;
                }
                const int owner = c % 2;
                for (int i = 0; i < cnt; ++i) {
                    const float s = static_cast<float>(round * 100000 + c * 1000 + i) * 0.125f;
                    const int32_t b = round * 100000 + c * 1000 + i;
                    host_s[owner][coff + i] = s;
                    host_b[owner][coff + i] = b;
                    full_s[coff + i] = s;
                    full_b[coff + i] = b;
                }
            }
            for (int r = 0; r < 2; ++r) {
                devs[r].q.memcpy(cs[r], host_s[r].data(), cand_n * sizeof(float));
                devs[r].q.memcpy(cb[r], host_b[r].data(), cand_n * sizeof(int32_t));
            }
            devs[0].q.wait();
            devs[1].q.wait();
            if (!ar.p2p_qsa_idx_exchange_rank(0, devs[0].q, cs[0], cb[0], n_chunks, nv, cap, n_top, nullptr) ||
                !ar.p2p_qsa_idx_exchange_rank(1, devs[1].q, cs[1], cb[1], n_chunks, nv, cap, n_top, nullptr)) {
                std::printf("FAIL: p2p_qsa_idx_exchange_rank rejected round=%d\n", round);
                return 1;
            }
            devs[0].q.wait();
            devs[1].q.wait();
            for (int r = 0; r < 2; ++r) {
                std::vector<float> got_s(cand_n);
                std::vector<int32_t> got_b(cand_n);
                devs[r].q.memcpy(got_s.data(), cs[r], cand_n * sizeof(float));
                devs[r].q.memcpy(got_b.data(), cb[r], cand_n * sizeof(int32_t));
                devs[r].q.wait();
                for (int i = 0; i < 1536; ++i) {
                    if (std::bit_cast<uint32_t>(got_s[i]) != std::bit_cast<uint32_t>(full_s[i]) ||
                        got_b[i] != full_b[i]) {
                        std::printf("FAIL: QSA exchange round=%d rank=%d i=%d got=(%08x,%d) want=(%08x,%d)\n",
                                    round, r, i, std::bit_cast<uint32_t>(got_s[i]), got_b[i],
                                    std::bit_cast<uint32_t>(full_s[i]), full_b[i]);
                        return 1;
                    }
                }
            }
        }
        // Queue-ahead stress: many exchanges back-to-back on both in-order queues (ping-pong flags).
        std::vector<float> qs(cand_n);
        std::vector<int32_t> qb(cand_n);
        for (int i = 0; i < 1536; ++i) {
            qs[i] = static_cast<float>(i) * 0.25f;
            qb[i] = i;
        }
        devs[0].q.memcpy(cs[0], qs.data(), cand_n * sizeof(float));
        devs[0].q.memcpy(cb[0], qb.data(), cand_n * sizeof(int32_t));
        devs[1].q.memcpy(cs[1], qs.data(), cand_n * sizeof(float));
        devs[1].q.memcpy(cb[1], qb.data(), cand_n * sizeof(int32_t));
        devs[0].q.wait();
        devs[1].q.wait();
        constexpr int kStress = 128;
        for (int s = 0; s < kStress; ++s) {
            if (!ar.p2p_qsa_idx_exchange_rank(0, devs[0].q, cs[0], cb[0], n_chunks, nv, cap, n_top, nullptr) ||
                !ar.p2p_qsa_idx_exchange_rank(1, devs[1].q, cs[1], cb[1], n_chunks, nv, cap, n_top, nullptr)) {
                std::printf("FAIL: QSA exchange stress rejected s=%d\n", s);
                return 1;
            }
        }
        devs[0].q.wait();
        devs[1].q.wait();
        int bad = 0;
        for (int r = 0; r < 2; ++r) {
            std::vector<float> got_s(cand_n);
            std::vector<int32_t> got_b(cand_n);
            devs[r].q.memcpy(got_s.data(), cs[r], cand_n * sizeof(float));
            devs[r].q.memcpy(got_b.data(), cb[r], cand_n * sizeof(int32_t));
            devs[r].q.wait();
            for (int i = 0; i < 1536; ++i) {
                if (std::bit_cast<uint32_t>(got_s[i]) != std::bit_cast<uint32_t>(qs[i]) || got_b[i] != qb[i]) ++bad;
            }
        }
        std::printf("%s TP P2P QSA index-split exchange (posted=%d): 8 rounds + %d queue-ahead, mismatches=%d\n",
                    bad == 0 ? "[PASS]" : "[FAIL]", posted, kStress, bad);
        if (bad != 0) return 1;
    }
    }
    return 0;
}
