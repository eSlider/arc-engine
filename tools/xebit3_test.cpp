// tools/xebit3_test.cpp — GPU unit test for the native XeBit3 (xebit3_g16_v1) MoE kernels.
//
// Reads ONE real expert of the live XeBit3 checkpoint, uploads it twice — native 3-bit (GGML_XEBIT3
// layout, q_pack[3K/32, N]) and the load-time 4-bit nibble expansion the M2 tier used — then runs the
// 3-bit and 4-bit kernels on the same activations and compares:
//   (a) decode  M = 1  gate_up  (MoeGateUpSwigluFwhtXeBit4EsimdKernel / <32,16> family),
//   (b) decode  M = 1  down     (MoeDownReduceXeBit4EsimdKernel),
//   (c) prefill M = 32 gate_up+down (MoeGroupedXmxXeBit4Kernel FP16 DPAS),
// plus a host FP32 dot-product reference for a few gate_up output rows.
//
// Build (JIT, like tools/xmx_test.cpp):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -I shared tools/xebit3_test.cpp -o /tmp/xebit3_test

#include "safetensors.hpp"
#include "xe2_xebit4.hpp"
#include "xe2_gemv.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

const char* kModelDir = "/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3";
const char* kPlePath  = "/mnt/2TB/xe-serve/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin";

// Threshold for 3-bit vs 4-bit parity. Both paths produce the same real-valued dot product; only the
// accumulation order of the unpacked values differs, so the gap is pure FP32 rounding noise.
bool close_enough(float a, float b) {
    return std::fabs(a - b) <= 2e-4f * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}

struct Blob {
    std::vector<uint32_t> q;
    std::vector<uint16_t> u;
    std::vector<float> d;
    int N = 0, K = 0;
};

// Fetch one expert of a 3-bit MoE tensor, plus its 4-bit nibble expansion (q_expanded[K/8, N]).
Blob load_expert(const b70::SafetensorsSet& sf, const std::string& prefix, int eid,
                 std::vector<uint32_t>& q4) {
    const auto& q = sf.require(prefix + ".q_pack");
    const auto& u = sf.require(prefix + ".u_pack");
    const auto& d = sf.require(prefix + ".d_row");
    Blob b;
    b.K = static_cast<int>(u.shape[1]) * 64;
    b.N = static_cast<int>(q.shape[2]);
    const int q_rows = b.K * 3 / 32;
    const int u_rows = b.K / 64;
    b.q.resize(static_cast<size_t>(q_rows) * b.N);
    b.u.resize(static_cast<size_t>(u_rows) * b.N);
    b.d.resize(static_cast<size_t>(b.N));
    const size_t q_expert_b = static_cast<size_t>(q_rows) * b.N * 4u;
    const size_t u_expert_b = static_cast<size_t>(u_rows) * b.N * 2u;
    std::memcpy(b.q.data(), q.host_ptr + static_cast<size_t>(eid) * q_expert_b, q_expert_b);
    std::memcpy(b.u.data(), u.host_ptr + static_cast<size_t>(eid) * u_expert_b, u_expert_b);
    std::memcpy(b.d.data(), d.host_ptr + static_cast<size_t>(eid) * b.N * 4u, static_cast<size_t>(b.N) * 4u);

    q4.assign(static_cast<size_t>(b.K / 8) * b.N, 0u);
    for (int r = 0; r < b.K / 8; ++r) {
        b70::xebit3_row_to_xebit4(reinterpret_cast<const uint8_t*>(b.q.data()), b.N, r / 4, r % 4, 0, b.N,
                                  q4.data() + static_cast<size_t>(r) * b.N);
    }
    return b;
}

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        b70::SafetensorsSet sf(kModelDir, std::filesystem::is_regular_file(kPlePath) ? kPlePath : std::string());
        const std::string gu = "model.language_model.layers.0.mlp.experts.gate_up_proj";
        const std::string dn = "model.language_model.layers.0.mlp.experts.down_proj";

        std::vector<uint32_t> gu4, dn4;
        const Blob gu3 = load_expert(sf, gu, 0, gu4);
        const Blob dn3 = load_expert(sf, dn, 0, dn4);
        const int E = gu3.K;          // 2048 = model width
        const int FF = gu3.N / 2;     // 1024 / 2 = 512
        std::printf("gate_up: K=%d N=%d | down: K=%d N=%d\n", gu3.K, gu3.N, dn3.K, dn3.N);
        check(gu3.K == E && gu3.N == 2 * FF && dn3.K == FF && dn3.N == E, "checkpoint geometry");

        sycl::device dev = b70::enumerate_intel_gpus().at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

        // --- device weight banks: native 3-bit and the 4-bit expansion of the same expert ------------
        const size_t gu_b3 = b70::xebit_expert_bytes(gu3.N, gu3.K, 3);
        const size_t gu_b4 = b70::xebit_expert_bytes(gu3.N, gu3.K, 4);
        const size_t dn_b3 = b70::xebit_expert_bytes(dn3.N, dn3.K, 3);
        const size_t dn_b4 = b70::xebit_expert_bytes(dn3.N, dn3.K, 4);
        std::vector<uint8_t> gu_h3(gu_b3, 0), gu_h4(gu_b4, 0), dn_h3(dn_b3, 0), dn_h4(dn_b4, 0);
        auto pack = [](std::vector<uint8_t>& dst, int N, int K, int bits, const std::vector<uint32_t>& q,
                       const std::vector<uint16_t>& u, const std::vector<float>& d) {
            std::memcpy(dst.data(), q.data(), q.size() * 4u);
            const size_t uo = b70::xebit_u_offset(N, K, bits);
            const size_t doff = b70::xebit_d_offset(N, K, bits);
            std::memcpy(dst.data() + uo, u.data(), u.size() * 2u);
            std::memcpy(dst.data() + doff, d.data(), d.size() * 4u);
            std::memcpy(dst.data() + doff + d.size() * 4u, "X3T1", 4);  // tail guard, must survive
        };
        pack(gu_h3, gu3.N, gu3.K, 3, gu3.q, gu3.u, gu3.d);
        pack(gu_h4, gu3.N, gu3.K, 4, gu4, gu3.u, gu3.d);
        pack(dn_h3, dn3.N, dn3.K, 3, dn3.q, dn3.u, dn3.d);
        pack(dn_h4, dn3.N, dn3.K, 4, dn4, dn3.u, dn3.d);

        auto up = [&](const std::vector<uint8_t>& h) {
            uint8_t* p = sycl::malloc_device<uint8_t>(h.size(), q);
            q.memcpy(p, h.data(), h.size()).wait();
            return p;
        };
        const uint8_t* d_gu3 = up(gu_h3);
        const uint8_t* d_gu4 = up(gu_h4);
        const uint8_t* d_dn3 = up(dn_h3);
        const uint8_t* d_dn4 = up(dn_h4);
        b70::XeBit4MetaRegistry::instance().set(const_cast<uint8_t*>(d_gu3),
                                                b70::XeBit4PtrMeta{sf.cfg.had_seed, gu3.K, 0, sf.cfg.had_block}, gu3.K);
        b70::XeBit4MetaRegistry::instance().set(const_cast<uint8_t*>(d_gu4),
                                                b70::XeBit4PtrMeta{sf.cfg.had_seed, gu3.K, 0, sf.cfg.had_block}, gu3.K);
        b70::XeBit4MetaRegistry::instance().set(const_cast<uint8_t*>(d_dn3),
                                                b70::XeBit4PtrMeta{sf.cfg.had_seed, dn3.K, 0, sf.cfg.had_block}, dn3.K);
        b70::XeBit4MetaRegistry::instance().set(const_cast<uint8_t*>(d_dn4),
                                                b70::XeBit4PtrMeta{sf.cfg.had_seed, dn3.K, 0, sf.cfg.had_block}, dn3.K);

        // --- (a) decode M = 1 gate_up ---------------------------------------------------------------
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        float* hx = new float[gu3.K];
        for (int k = 0; k < gu3.K; ++k) hx[k] = dist(rng);
        float* d_x = sycl::malloc_device<float>(gu3.K, q);
        q.memcpy(d_x, hx, static_cast<size_t>(gu3.K) * 4u).wait();
        int32_t* d_ids = sycl::malloc_device<int32_t>(1, q);
        int32_t id0 = 0;
        q.memcpy(d_ids, &id0, sizeof(int32_t)).wait();
        float* d_y3 = sycl::malloc_device<float>(FF, q);
        float* d_y4 = sycl::malloc_device<float>(FF, q);
        b70::launch_xebit4_moe_gate_up_act_esimd(q, d_gu3, d_x, d_ids, d_y3, 1, 1, FF, gu3.K, 0, 1,
                                                 /*reuse_rot=*/false, 3);
        q.wait();
        // The launcher rotates X into the shared scratch buffer; read it back so the host reference
        // consumes exactly the activations the kernels saw.
        std::vector<float> x_rot(static_cast<size_t>(gu3.K));
        {
            const float* d_rot = b70::xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(gu3.K));
            q.memcpy(x_rot.data(), d_rot, x_rot.size() * 4u).wait();
        }
        b70::launch_xebit4_moe_gate_up_act_esimd(q, d_gu4, d_x, d_ids, d_y4, 1, 1, FF, gu3.K, 0, 1,
                                                 /*reuse_rot=*/false, 4);
        q.wait();
        std::vector<float> y3(FF), y4(FF);
        q.memcpy(y3.data(), d_y3, static_cast<size_t>(FF) * 4u).wait();
        q.memcpy(y4.data(), d_y4, static_cast<size_t>(FF) * 4u).wait();
        {
            double worst = 0.0;
            int bad = 0;
            float mx3 = 0.0f, mx4 = 0.0f;
            for (int n = 0; n < FF; ++n) {
                if (!close_enough(y3[n], y4[n])) ++bad;
                worst = std::max<double>(worst, std::fabs(y3[n] - y4[n]));
                mx3 = std::max(mx3, std::fabs(y3[n]));
                mx4 = std::max(mx4, std::fabs(y4[n]));
            }
            std::printf("  M=1 gate_up 3-bit vs 4-bit: max|d|=%.3e, %d/%d outside 2e-4 (max|y3|=%.4g max|y4|=%.4g)\n",
                        worst, bad, FF, mx3, mx4);
            check(bad == 0 && mx3 > 0.0f, "decode gate_up parity (native 3-bit == expanded 4-bit)");
        }
        // Host FP32 reference for a few output rows: SwiGLU of the exact 3-bit dequantized weights.
        {
            std::vector<float> w_rot(static_cast<size_t>(gu3.N) * gu3.K);
            b70::xebit3_dequant_rot_cpu(gu3.q.data(), gu3.u.data(), gu3.d.data(), w_rot.data(), gu3.N, gu3.K);
            double worst = 0.0;
            for (int n : {0, 1, 17, 37, FF / 2, FF - 2, FF - 1}) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < gu3.K; ++k) {
                    g += static_cast<double>(w_rot[static_cast<size_t>(n) * gu3.K + k]) * x_rot[k];
                    u += static_cast<double>(w_rot[static_cast<size_t>(FF + n) * gu3.K + k]) * x_rot[k];
                }
                const double ref = (g / (1.0 + std::exp(-g))) * u;
                const double rel = std::fabs(ref - y3[n]) / std::max(1e-3, std::fabs(ref));
                std::printf("    n=%4d ref=%.6g gpu=%.6g rel=%.2e\n", n, ref, y3[n], rel);
                worst = std::max(worst, rel);
            }
            std::printf("  M=1 gate_up vs host FP64 reference: max rel=%.3e\n", worst);
            check(worst < 5e-3, "decode gate_up matches the host dequantized reference");
        }

        // --- (b) decode M = 1 down -----------------------------------------------------------------
        float* d_act = sycl::malloc_device<float>(FF, q);
        for (int k = 0; k < FF; ++k) hx[k] = dist(rng);
        q.memcpy(d_act, hx, static_cast<size_t>(FF) * 4u).wait();
        float* d_wts = sycl::malloc_device<float>(1, q);
        float w1 = 1.0f;
        q.memcpy(d_wts, &w1, sizeof(float)).wait();
        float* d_o3 = sycl::malloc_device<float>(E, q);
        float* d_o4 = sycl::malloc_device<float>(E, q);
        q.memset(d_o3, 0, static_cast<size_t>(E) * 4u);
        q.memset(d_o4, 0, static_cast<size_t>(E) * 4u);
        q.wait();
        b70::launch_xebit4_moe_down_reduce_esimd(q, d_dn3, d_act, d_ids, d_wts, d_o3, 1, 1, E, dn3.K,
                                                 /*add_to_out=*/false, 0, 1, /*act_already_rot=*/false, 3);
        q.wait();
        b70::launch_xebit4_moe_down_reduce_esimd(q, d_dn4, d_act, d_ids, d_wts, d_o4, 1, 1, E, dn3.K,
                                                 /*add_to_out=*/false, 0, 1, /*act_already_rot=*/false, 4);
        q.wait();
        std::vector<float> o3(E), o4(E);
        q.memcpy(o3.data(), d_o3, static_cast<size_t>(E) * 4u).wait();
        q.memcpy(o4.data(), d_o4, static_cast<size_t>(E) * 4u).wait();
        {
            double worst = 0.0;
            int bad = 0;
            float m3 = 0.0f, m4 = 0.0f;
            for (int n = 0; n < E; ++n) {
                if (!close_enough(o3[n], o4[n])) ++bad;
                worst = std::max<double>(worst, std::fabs(o3[n] - o4[n]));
                m3 = std::max(m3, std::fabs(o3[n]));
                m4 = std::max(m4, std::fabs(o4[n]));
            }
            std::printf("  M=1 down 3-bit vs 4-bit: max|d|=%.3e, %d/%d outside 2e-4 (max|o3|=%.4g max|o4|=%.4g)\n",
                        worst, bad, E, m3, m4);
            check(bad == 0 && m3 > 0.0f, "decode down parity (native 3-bit == expanded 4-bit)");
        }

        // --- (c) prefill M = 32 grouped XMX (FP16 DPAS) --------------------------------------------
        {
            constexpr int M = 32;
            std::vector<float> hx32(static_cast<size_t>(M) * E);
            for (auto& v : hx32) v = dist(rng);
            float* d_x32 = sycl::malloc_device<float>(hx32.size(), q);
            q.memcpy(d_x32, hx32.data(), hx32.size() * 4u).wait();
            int32_t* d_ids32 = sycl::malloc_device<int32_t>(M, q);
            float* d_wts32 = sycl::malloc_device<float>(M, q);
            std::vector<int32_t> ids(M, 0);
            std::vector<float> wts(M, 1.0f);
            q.memcpy(d_ids32, ids.data(), M * 4u).wait();
            q.memcpy(d_wts32, wts.data(), M * 4u).wait();
            float* d_y32_3 = sycl::malloc_device<float>(static_cast<size_t>(M) * E, q);
            float* d_y32_4 = sycl::malloc_device<float>(static_cast<size_t>(M) * E, q);
            q.memset(d_y32_3, 0, static_cast<size_t>(M) * E * 4u);
            q.memset(d_y32_4, 0, static_cast<size_t>(M) * E * 4u);
            q.wait();
            b70::launch_moe_ffn_xebit4_xmx(q, d_gu3, d_dn3, d_x32, d_ids32, d_wts32, d_y32_3,
                                           M, 1, FF, E, false, 0, 1, 0, false, 3);
            q.wait();
            b70::launch_moe_ffn_xebit4_xmx(q, d_gu4, d_dn4, d_x32, d_ids32, d_wts32, d_y32_4,
                                           M, 1, FF, E, false, 0, 1, 0, false, 4);
            q.wait();
            std::vector<float> y32_3(static_cast<size_t>(M) * E), y32_4(static_cast<size_t>(M) * E);
            q.memcpy(y32_3.data(), d_y32_3, y32_3.size() * 4u).wait();
            q.memcpy(y32_4.data(), d_y32_4, y32_4.size() * 4u).wait();
            double worst = 0.0;
            int bad = 0;
            float mx3 = 0.0f, mx4 = 0.0f;
            for (size_t i = 0; i < y32_3.size(); ++i) {
                if (!close_enough(y32_3[i], y32_4[i])) ++bad;
                worst = std::max<double>(worst, std::fabs(y32_3[i] - y32_4[i]));
                mx3 = std::max(mx3, std::fabs(y32_3[i]));
                mx4 = std::max(mx4, std::fabs(y32_4[i]));
            }
            std::printf("  M=32 XMX 3-bit vs 4-bit: max|d|=%.3e, %d/%zu outside 2e-4 (max|y3|=%.4g max|y4|=%.4g)\n",
                        worst, bad, y32_3.size(), mx3, mx4);
            check(bad == 0 && mx3 > 0.0f, "prefill XMX DPAS parity (native 3-bit == expanded 4-bit)");
        }

        std::printf("%s\n", failures == 0 ? "XEBIT3 GPU TEST PASSED" : "XEBIT3 GPU TEST FAILED");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FATAL: %s\n", e.what());
        return 2;
    }
}
