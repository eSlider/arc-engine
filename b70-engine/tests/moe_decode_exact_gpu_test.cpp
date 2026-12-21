// moe_decode_exact_gpu_test.cpp — GPU bitwise parity test for B70_MOE_DECODE_EXACT.
//
// Runs the native XeBit3 per-pair gate_up and down launchers with mode 0 (legacy) and mode 1
// (exact: load each 3-row 32-K block once, reuse the hi row for sub=0/1; down keeps the legacy
// t=15 separately rounded product+add) on the same synthetic expert bank and requires bit-identical
// outputs for M = 1..5, including duplicate expert ids across rows at every M >= 2.
//
// Build (AOT; use the engine's precise FP flags or FMA contraction can differ by body):
//   eval "$(OCLOC_DIR=../arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/moe_decode_exact_gpu_test.cpp -o /tmp/moe_decode_exact_gpu_test
// JIT: replace -fsycl-targets with spir64.
#include "device.hpp"
#include "xe2_xebit4.hpp"
#include "xe2_gemv.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

namespace {
constexpr int FFB = 512;   // TP=2 per-rank expert_ff_len
constexpr int HID = 2048;  // hidden size
constexpr int NEXP = 16;
constexpr int TOPK = 8;

struct Guard {
    sycl::queue& q;
    std::vector<void*> ptrs;
    void* alloc(size_t bytes, const void* src = nullptr) {
        void* p = sycl::malloc_device(bytes, q);
        if (!p) throw std::runtime_error("malloc_device failed");
        if (src) q.memcpy(p, src, bytes);
        ptrs.push_back(p);
        return p;
    }
    ~Guard() { for (void* p : ptrs) sycl::free(p, q); }
};

void fill_bank(std::vector<uint8_t>& bank, int n_exp, int N, int K, uint32_t seed) {
    const size_t eb = b70::xebit_expert_bytes(N, K, 3);
    bank.resize(eb * static_cast<size_t>(n_exp));
    const size_t u_off = b70::xebit_u_offset(N, K, 3);
    const size_t d_off = b70::xebit_d_offset(N, K, 3);
    const size_t q_bytes = (static_cast<size_t>(K) * 3u / 32u) * static_cast<size_t>(N) * 4u;
    const size_t u_bytes = (static_cast<size_t>(K) / 64u) * static_cast<size_t>(N) * 2u;
    const size_t d_bytes = static_cast<size_t>(N) * 4u;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> df(-0.05f, 0.05f);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t* base = bank.data() + static_cast<size_t>(e) * eb;
        for (size_t i = 0; i < q_bytes; ++i) base[i] = static_cast<uint8_t>(rng());
        uint16_t* up = reinterpret_cast<uint16_t*>(base + u_off);
        for (size_t i = 0; i < u_bytes / 2; ++i) up[i] = static_cast<uint16_t>(rng() & 0x7u);
        float* dr = reinterpret_cast<float*>(base + d_off);
        for (size_t i = 0; i < d_bytes / 4; ++i) dr[i] = df(rng);
    }
}
} // namespace

int main() {
    try {
        sycl::device dev = b70::enumerate_intel_gpus().at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        b70::xebit4_set_multi_gpu(true);
        std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

        const int N_gu = 2 * FFB;
        std::vector<uint8_t> gu_host, dn_host;
        fill_bank(gu_host, NEXP, N_gu, HID, 12345u);
        fill_bank(dn_host, NEXP, HID, FFB, 67890u);
        Guard g{q};
        const uint8_t* d_gu = static_cast<const uint8_t*>(g.alloc(gu_host.size(), gu_host.data()));
        const uint8_t* d_dn = static_cast<const uint8_t*>(g.alloc(dn_host.size(), dn_host.data()));

        for (int M = 1; M <= 5; ++M) {
            const int P = M * TOPK;
            std::mt19937 rng(700 + M);
            std::vector<int32_t> ids(P);
            for (int i = 0; i < P; ++i) ids[i] = static_cast<int32_t>(rng() % 16);
            if (M >= 2) ids[TOPK] = ids[0];             // duplicate expert across rows
            if (M >= 3) ids[2 * TOPK] = ids[0];
            if (M >= 4) ids[3 * TOPK] = ids[0];
            if (M >= 5) {
                ids[4 * TOPK] = ids[0]; ids[4 * TOPK + 1] = ids[0]; // 5-way across rows + within-row duplicate
                ids[20] = ids[3];
            }
            std::vector<float> wts(P), x(static_cast<size_t>(M) * HID), act_rot(static_cast<size_t>(P) * FFB);
            for (int i = 0; i < P; ++i) wts[i] = 1.0f / (1.0f + static_cast<float>(i % 5));
            std::mt19937 rng2(1000 + M);
            std::uniform_real_distribution<float> dv(-1.0f, 1.0f);
            for (auto& v : x) v = dv(rng2);
            for (auto& v : act_rot) v = dv(rng2);

            int32_t* d_ids = static_cast<int32_t*>(g.alloc(ids.size() * 4, ids.data()));
            float* d_wts = static_cast<float*>(g.alloc(wts.size() * 4, wts.data()));
            float* d_x = static_cast<float*>(g.alloc(x.size() * 4, x.data()));
            float* d_ar = static_cast<float*>(g.alloc(act_rot.size() * 4, act_rot.data()));
            float* y0 = static_cast<float*>(g.alloc(static_cast<size_t>(P) * FFB * 4));
            float* y1 = static_cast<float*>(g.alloc(static_cast<size_t>(P) * FFB * 4));
            float* o0 = static_cast<float*>(g.alloc(static_cast<size_t>(M) * HID * 4));
            float* o1 = static_cast<float*>(g.alloc(static_cast<size_t>(M) * HID * 4));

            b70::launch_xebit4_moe_gate_up_act_esimd(q, d_gu, d_x, d_ids, y0, M, TOPK, FFB, HID, 0, NEXP,
                                                     false, 3, 0);
            b70::launch_xebit4_moe_gate_up_act_esimd(q, d_gu, d_x, d_ids, y1, M, TOPK, FFB, HID, 0, NEXP,
                                                     false, 3, 1);
            q.wait();
            std::vector<float> h0(static_cast<size_t>(P) * FFB), h1(h0.size());
            q.memcpy(h0.data(), y0, h0.size() * 4).wait();
            q.memcpy(h1.data(), y1, h1.size() * 4).wait();
            check(std::memcmp(h0.data(), h1.data(), h0.size() * 4) == 0,
                  "gate_up M=" + std::to_string(M) + " legacy == exact (bitwise)");

            b70::launch_xebit4_moe_down_reduce_esimd(q, d_dn, d_ar, d_ids, d_wts, o0, M, TOPK, HID, FFB, false,
                                                     0, NEXP, true, 3, 0);
            b70::launch_xebit4_moe_down_reduce_esimd(q, d_dn, d_ar, d_ids, d_wts, o1, M, TOPK, HID, FFB, false,
                                                     0, NEXP, true, 3, 1);
            q.wait();
            std::vector<float> d0(static_cast<size_t>(M) * HID), d1(d0.size());
            q.memcpy(d0.data(), o0, d0.size() * 4).wait();
            q.memcpy(d1.data(), o1, d1.size() * 4).wait();
            check(std::memcmp(d0.data(), d1.data(), d0.size() * 4) == 0,
                  "down M=" + std::to_string(M) + " legacy == exact (bitwise)");
        }
        std::printf("%s\n", failures == 0 ? "MOE DECODE EXACT GPU TEST PASSED"
                                          : "MOE DECODE EXACT GPU TEST FAILED");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FATAL: %s\n", e.what());
        return 2;
    }
}
