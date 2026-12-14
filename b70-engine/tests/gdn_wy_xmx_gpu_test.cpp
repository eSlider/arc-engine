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
#include "xe2_ops.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

int main() {
    try {
        sycl::device dev = b70::enumerate_intel_gpus().at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::printf("dev=%s\n", dev.get_info<sycl::info::device::name>().c_str());
        run_case(q, "partial-hf", 80, 2, 4, 1, 2, 0x51A7u);
        run_case(q, "single-chunk", 16, 2, 2, 0, 0, 0x91B3u);
        std::printf("[PASS] GDN WY XMX prep+recur GPU parity\n");
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL error: %s\n", e.what());
        return 2;
    }
}
