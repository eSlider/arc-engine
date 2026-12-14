// gdn_wy_xmx_gpu_test.cpp — GPU parity test for the Qwen4 GDN WY XMX prefill path
// (B70_GDN_WY_XMX / launch_gdn_wy_prep_xmx_128 + launch_gdn_wy_recur_xmx_128).
// Runs prep and recurrence on random model-scale data (partial chunks, HF grouped
// head mapping) and compares each against the host WY mirror and the exact
// sequential FP32 recurrence.
// Build (AOT):
//   eval "$(OCLOC_DIR=/root/projects/arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/gdn_wy_xmx_gpu_test.cpp -o /tmp/gdn_wy_gpu_test
// JIT: replace -fsycl-targets with spir64.
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / (den + 1e-20));
}
static double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = b70::gdn_wy_bf16_bits_to_f32(a[i]);
        const double vb = b70::gdn_wy_bf16_bits_to_f32(b[i]);
        const double d = va - vb;
        num += d * d;
        den += vb * vb;
    }
    return std::sqrt(num / (den + 1e-20));
}

static void run_case(sycl::queue& q, const char* tag, int M, int H_k, int H_v,
                     int hv_offset, int hf_v_per_k, uint32_t seed) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    const int n_chunks = (M + 63) / 64;
    const size_t mat_n = static_cast<size_t>(H_v) * n_chunks * 64 * 128;
    const size_t kd_n  = static_cast<size_t>(H_v) * n_chunks * 128 * 64;
    const size_t qk_n  = static_cast<size_t>(H_v) * n_chunks * 64 * 64;
    const size_t state_n = static_cast<size_t>(H_v) * 128 * 128;
    const size_t out_n = static_cast<size_t>(M) * H_v * 128;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<float> Q(static_cast<size_t>(M) * H_k * 128);
    std::vector<float> K(static_cast<size_t>(M) * H_k * 128);
    std::vector<float> V(static_cast<size_t>(M) * H_v * 128);
    std::vector<float> g(static_cast<size_t>(M) * H_v);
    std::vector<float> beta(static_cast<size_t>(M) * H_v);
    std::vector<float> S0(state_n);
    auto sym = [&]() { return 2.0f * u01(rng) - 1.0f; };
    for (auto& x : Q) x = sym();
    for (auto& x : K) x = sym();
    for (auto& x : V) x = 0.15f * sym();
    for (auto& x : g) x = -0.001f - 0.01f * std::fabs(sym());
    for (auto& x : beta) x = 0.05f + 0.9f * (0.5f * sym() + 0.5f);
    for (auto& x : S0) x = 0.05f * sym();
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H_k; ++h) {
            float* qr = Q.data() + (static_cast<size_t>(m) * H_k + h) * 128;
            float* kr = K.data() + (static_cast<size_t>(m) * H_k + h) * 128;
            float qn = 0.0f, kn = 0.0f;
            for (int d = 0; d < 128; ++d) { qn += qr[d] * qr[d]; kn += kr[d] * kr[d]; }
            const float qi = 1.0f / std::sqrt(qn + 1e-12f);
            const float ki = 1.0f / std::sqrt(kn + 1e-12f);
            for (int d = 0; d < 128; ++d) { qr[d] *= qi; kr[d] *= ki; }
        }
    }

    // Host WY (prep + recur) mirror and sequential FP32 reference.
    std::vector<uint16_t> wy_w(mat_n), wy_u(mat_n), wy_qd(mat_n), wy_kd(kd_n), wy_qk(qk_n);
    std::vector<float> g_end(static_cast<size_t>(H_v) * n_chunks);
    b70::gdn_wy_prep_cpu_ref(Q.data(), K.data(), V.data(), g.data(), beta.data(),
                             M, H_k, H_v, hv_offset, hf_v_per_k,
                             wy_w.data(), wy_u.data(), wy_kd.data(), wy_qd.data(), wy_qk.data(),
                             g_end.data());
    std::vector<float> S_host = S0, out_host(out_n);
    b70::gdn_wy_recur_cpu_ref(wy_w.data(), wy_u.data(), wy_kd.data(), wy_qd.data(), wy_qk.data(),
                              g_end.data(), S_host.data(), out_host.data(), M, H_v);
    std::vector<float> S_seq = S0, out_seq(out_n);
    b70::gdn_wy_seq_step_cpu_ref(Q.data(), K.data(), V.data(), g.data(), beta.data(),
                                 S_seq.data(), out_seq.data(), M, H_k, H_v, hv_offset, hf_v_per_k);

    // Device buffers.
    float* dQ = sycl::malloc_device<float>(Q.size(), q);
    float* dK = sycl::malloc_device<float>(K.size(), q);
    float* dV = sycl::malloc_device<float>(V.size(), q);
    float* dG = sycl::malloc_device<float>(g.size(), q);
    float* dB = sycl::malloc_device<float>(beta.size(), q);
    float* dS = sycl::malloc_device<float>(state_n, q);
    float* dO = sycl::malloc_device<float>(out_n, q);
    bf16* dW = sycl::malloc_device<bf16>(mat_n, q);
    bf16* dU = sycl::malloc_device<bf16>(mat_n, q);
    bf16* dQd = sycl::malloc_device<bf16>(mat_n, q);
    bf16* dKd = sycl::malloc_device<bf16>(kd_n, q);
    bf16* dQk = sycl::malloc_device<bf16>(qk_n, q);
    float* dGe = sycl::malloc_device<float>(static_cast<size_t>(H_v) * n_chunks, q);
    q.memcpy(dQ, Q.data(), Q.size() * sizeof(float));
    q.memcpy(dK, K.data(), K.size() * sizeof(float));
    q.memcpy(dV, V.data(), V.size() * sizeof(float));
    q.memcpy(dG, g.data(), g.size() * sizeof(float));
    q.memcpy(dB, beta.data(), beta.size() * sizeof(float));
    q.memcpy(dS, S0.data(), S0.size() * sizeof(float));
    q.memset(dO, 0, out_n * sizeof(float));
    q.wait();

    std::printf("[case %s] launching prep...\n", tag); std::fflush(stdout);
    b70::launch_gdn_wy_prep_xmx_128(q, dQ, dK, dV, dG, dB, dW, dU, dKd, dQd, dQk, dGe,
                                    M, H_k, H_v, hv_offset, hf_v_per_k);
    q.wait();
    std::vector<uint16_t> gW(mat_n), gU(mat_n), gQd(mat_n), gKd(kd_n), gQk(qk_n);
    std::vector<float> gGe(static_cast<size_t>(H_v) * n_chunks), S_dev(state_n), out_dev(out_n);
    q.memcpy(gW.data(), dW, mat_n * sizeof(uint16_t));
    q.memcpy(gU.data(), dU, mat_n * sizeof(uint16_t));
    q.memcpy(gQd.data(), dQd, mat_n * sizeof(uint16_t));
    q.memcpy(gKd.data(), dKd, kd_n * sizeof(uint16_t));
    q.memcpy(gQk.data(), dQk, qk_n * sizeof(uint16_t));
    q.memcpy(gGe.data(), dGe, gGe.size() * sizeof(float));
    q.wait();
    const double prep_w = rel_l2_bf16(gW, wy_w);
    const double prep_u = rel_l2_bf16(gU, wy_u);
    const double prep_qd = rel_l2_bf16(gQd, wy_qd);
    const double prep_kd = rel_l2_bf16(gKd, wy_kd);
    const double prep_qk = rel_l2_bf16(gQk, wy_qk);
    double prep_ge = 0.0, den_ge = 0.0;
    for (size_t i = 0; i < gGe.size(); ++i) {
        const double d = gGe[i] - g_end[i];
        prep_ge += d * d; den_ge += g_end[i] * g_end[i];
    }
    prep_ge = std::sqrt(prep_ge / (den_ge + 1e-20));
    std::printf("[case %s] prep rel w=%.3e u=%.3e qd=%.3e kd=%.3e qk=%.3e ge=%.3e\n",
                tag, prep_w, prep_u, prep_qd, prep_kd, prep_qk, prep_ge);
    std::fflush(stdout);
    if (!(prep_w < 2e-3 && prep_u < 2e-3 && prep_qd < 2e-3 && prep_kd < 2e-3 && prep_qk < 2e-3 && prep_ge < 1e-5)) {
        std::fprintf(stderr, "FAIL: GPU WY prep mismatch (%s)\n", tag);
        std::exit(1);
    }
    b70::launch_gdn_wy_recur_xmx_128(q, dW, dU, dKd, dQd, dQk, dGe, dS, dO, M, H_v);
    q.wait();
    q.memcpy(S_dev.data(), dS, state_n * sizeof(float));
    q.memcpy(out_dev.data(), dO, out_n * sizeof(float));
    q.wait();
    const double out_rel = rel_l2(out_dev, out_host);
    const double state_rel = rel_l2(S_dev, S_host);
    const double host_vs_seq_out = rel_l2(out_host, out_seq);
    const double host_vs_seq_state = rel_l2(S_host, S_seq);
    std::printf("[case %s] recur dev-vs-host out=%.3e state=%.3e | host-vs-seq out=%.3e state=%.3e\n",
                tag, out_rel, state_rel, host_vs_seq_out, host_vs_seq_state);
    std::fflush(stdout);
    if (!(out_rel < 2e-3 && state_rel < 2e-3)) {
        std::fprintf(stderr, "FAIL: GPU WY recur mismatch (%s)\n", tag);
        std::exit(1);
    }
    if (!(host_vs_seq_out < 0.005 && host_vs_seq_state < 0.005)) {
        std::fprintf(stderr, "FAIL: host WY math mismatch vs sequential recurrence (%s)\n", tag);
        std::exit(1);
    }
    sycl::free(dQ, q); sycl::free(dK, q); sycl::free(dV, q);
    sycl::free(dG, q); sycl::free(dB, q); sycl::free(dS, q); sycl::free(dO, q);
    sycl::free(dW, q); sycl::free(dU, q); sycl::free(dQd, q); sycl::free(dKd, q);
    sycl::free(dQk, q); sycl::free(dGe, q);
}

static void run_ba_fusion_case(sycl::queue& q, const char* tag, int M, int hv_local, int K, int ks, uint32_t seed) {
    const int N = 2 * hv_local;
    const int n_blocks = K / 32;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (auto& x : X) x = 2.0f * u01(rng) - 1.0f;
    const size_t qs_bytes = static_cast<size_t>(N) * K;
    const size_t sc_bytes = static_cast<size_t>(N) * n_blocks * 2;
    std::vector<uint8_t> W(qs_bytes + sc_bytes, 0);
    for (size_t i = 0; i < qs_bytes; ++i) W[i] = static_cast<uint8_t>(rng() & 0xFFu);
    const uint16_t sc_bits = 0x2400;  // fp16 0.015625
    for (size_t i = 0; i < static_cast<size_t>(N) * n_blocks; ++i) {
        std::memcpy(W.data() + qs_bytes + i * 2, &sc_bits, 2);
    }
    std::vector<float> dt(hv_local), sa(hv_local);
    for (int h = 0; h < hv_local; ++h) { dt[h] = 0.2f * (2.0f * u01(rng) - 1.0f); sa[h] = -0.1f - 0.4f * u01(rng); }
    uint8_t* dW = sycl::malloc_device<uint8_t>(W.size(), q);
    float* dX = sycl::malloc_device<float>(X.size(), q);
    float* dDT = sycl::malloc_device<float>(dt.size(), q);
    float* dSA = sycl::malloc_device<float>(sa.size(), q);
    float* dRaw = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* dB0 = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    float* dG0 = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    float* dB1 = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    float* dG1 = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    q.memcpy(dW, W.data(), W.size());
    q.memcpy(dX, X.data(), X.size() * sizeof(float));
    q.memcpy(dDT, dt.data(), dt.size() * sizeof(float));
    q.memcpy(dSA, sa.data(), sa.size() * sizeof(float));
    q.wait();

    setenv("B70_GDN_FUSION", "0", 1);
    if (!b70::try_launch_gdn_beta_alpha_xmx_esimd(q, b70::GGML_Q8_0_P, dW, dX, dRaw, N, K, M)) {
        std::fprintf(stderr, "FAIL: baseline beta_alpha launch returned false (%s)\n", tag);
        std::exit(1);
    }
    b70::launch_gdn_beta_g_merged(q, dRaw, dDT, dSA, dB0, dG0, M, hv_local);
    q.wait();
    setenv("B70_GDN_FUSION", "1", 1);
    setenv("B70_GDN_BA_KSPLIT", std::to_string(ks).c_str(), 1);
    if (!b70::try_launch_gdn_beta_alpha_fused_prefill(q, b70::GGML_Q8_0_P, dW, dX, dDT, dSA, dB1, dG1,
                                                       hv_local, K, M)) {
        std::fprintf(stderr, "FAIL: fused beta_alpha launch returned false (%s)\n", tag);
        std::exit(1);
    }
    q.wait();
    unsetenv("B70_GDN_FUSION");
    unsetenv("B70_GDN_BA_KSPLIT");
    auto load = [&](float* d, size_t n) {
        std::vector<float> v(n);
        q.memcpy(v.data(), d, n * sizeof(float)).wait();
        return v;
    };
    auto b0 = load(dB0, static_cast<size_t>(M) * hv_local);
    auto g0 = load(dG0, static_cast<size_t>(M) * hv_local);
    auto b1 = load(dB1, static_cast<size_t>(M) * hv_local);
    auto g1 = load(dG1, static_cast<size_t>(M) * hv_local);
    auto rel_max = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d; den += static_cast<double>(a[i]) * a[i];
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return std::pair<double, float>(std::sqrt(num / (den + 1e-30)), md);
    };
    const auto rb = rel_max(b0, b1);
    const auto rg = rel_max(g0, g1);
    std::printf("[ba-fuse %s ks=%d] beta rel=%.3e max=%.3e | g rel=%.3e max=%.3e\n",
                tag, ks, rb.first, rb.second, rg.first, rg.second);
    std::fflush(stdout);
    if (!(rb.first < 1e-5 && rg.first < 1e-5 && rb.second < 1e-4f && rg.second < 1e-4f)) {
        std::fprintf(stderr, "FAIL: fused beta_alpha mismatch (%s)\n", tag);
        std::exit(1);
    }
    sycl::free(dW, q); sycl::free(dX, q); sycl::free(dDT, q); sycl::free(dSA, q);
    sycl::free(dRaw, q); sycl::free(dB0, q); sycl::free(dG0, q); sycl::free(dB1, q); sycl::free(dG1, q);
}

static void bench_ba(sycl::queue& q, int ks) {
    const int M = 512, hv_local = 16, N = 32, K = 2048, n_blocks = K / 32;
    std::vector<float> X(static_cast<size_t>(M) * K, 0.5f);
    const size_t qs_bytes = static_cast<size_t>(N) * K;
    std::vector<uint8_t> W(qs_bytes + static_cast<size_t>(N) * n_blocks * 2, 0);
    for (size_t i = 0; i < qs_bytes; ++i) W[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
    const uint16_t sc_bits = 0x2400;
    for (size_t i = 0; i < static_cast<size_t>(N) * n_blocks; ++i)
        std::memcpy(W.data() + qs_bytes + i * 2, &sc_bits, 2);
    std::vector<float> dt(hv_local, 0.0f), sa(hv_local, -0.2f);
    uint8_t* dW = sycl::malloc_device<uint8_t>(W.size(), q);
    float* dX = sycl::malloc_device<float>(X.size(), q);
    float* dDT = sycl::malloc_device<float>(dt.size(), q);
    float* dSA = sycl::malloc_device<float>(sa.size(), q);
    float* dRaw = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* dB = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    float* dG = sycl::malloc_device<float>(static_cast<size_t>(M) * hv_local, q);
    q.memcpy(dW, W.data(), W.size());
    q.memcpy(dX, X.data(), X.size() * sizeof(float));
    q.memcpy(dDT, dt.data(), dt.size() * sizeof(float));
    q.memcpy(dSA, sa.data(), sa.size() * sizeof(float));
    q.wait();
    auto run_old = [&]() {
        b70::try_launch_gdn_beta_alpha_xmx_esimd(q, b70::GGML_Q8_0_P, dW, dX, dRaw, N, K, M);
        b70::launch_gdn_beta_g_merged(q, dRaw, dDT, dSA, dB, dG, M, hv_local);
    };
    auto run_new = [&]() {
        b70::try_launch_gdn_beta_alpha_fused_prefill(q, b70::GGML_Q8_0_P, dW, dX, dDT, dSA, dB, dG,
                                                     hv_local, K, M);
    };
    using clk = std::chrono::steady_clock;
    const int iters = 100;
    setenv("B70_GDN_FUSION", "0", 1);
    for (int i = 0; i < 5; ++i) run_old();
    q.wait();
    auto t0 = clk::now();
    for (int i = 0; i < iters; ++i) run_old();
    q.wait();
    auto t1 = clk::now();
    setenv("B70_GDN_FUSION", "1", 1);
    setenv("B70_GDN_BA_KSPLIT", std::to_string(ks).c_str(), 1);
    for (int i = 0; i < 5; ++i) run_new();
    q.wait();
    auto t2 = clk::now();
    for (int i = 0; i < iters; ++i) run_new();
    q.wait();
    auto t3 = clk::now();
    unsetenv("B70_GDN_FUSION");
    unsetenv("B70_GDN_BA_KSPLIT");
    const double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double new_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
    std::printf("[ba-bench ks=%d] old=%.3f ms new=%.3f ms (%.2fx)\n", ks, old_ms, new_ms, old_ms / new_ms);
    std::fflush(stdout);
    sycl::free(dW, q); sycl::free(dX, q); sycl::free(dDT, q); sycl::free(dSA, q);
    sycl::free(dRaw, q); sycl::free(dB, q); sycl::free(dG, q);
}

int main() {
    try {
        sycl::device dev = b70::enumerate_intel_gpus().at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::printf("dev=%s\n", dev.get_info<sycl::info::device::name>().c_str());
        run_case(q, "partial-hf", 80, 2, 4, 1, 2, 0x51A7u);
        run_case(q, "single-chunk", 16, 2, 2, 0, 0, 0x91B3u);
        run_ba_fusion_case(q, "hv16-m80", 80, 16, 2048, 8, 0x91A7u);
        run_ba_fusion_case(q, "hv16-m513", 513, 16, 2048, 8, 0xA1A7u);
        run_ba_fusion_case(q, "hv16-m80-ks4", 80, 16, 2048, 4, 0xB1A7u);
        run_ba_fusion_case(q, "hv16-m512-ks8", 512, 16, 2048, 8, 0xC1A7u);
        bench_ba(q, 4);
        bench_ba(q, 8);
        bench_ba(q, 2);
        std::printf("[PASS] GDN WY XMX prep+recur + beta_alpha fusion GPU parity\n");
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL error: %s\n", e.what());
        return 2;
    }
}
