// xebit4_dense_int8_probe_gpu_test.cpp — isolated one-B580 probe for a dense
// XeBit4 W8A8 (int8 activation x exact int8 weight unpack) prefill GEMM
// (issue #182, epic #101).
//
// Production TP=2 rank-local GDN QKV+gate shape: N=6144, K=2048, M=64/128/512.
// Baseline: launch_xebit4_gemm (exact FP16 XMX; EsimdXeBit4XmxV2Kernel for
// M=128/512, joint_matrix MT4 x NSG8 for M=64), consuming the already
// FWHT-128-rotated FP16 P_rot plane emitted by the production HC-up prefill
// kernel (reuse_rot=true). Candidate (shared/xe2_xebit4_dense_int8.hpp):
// per-row int8 quant of P_rot + int8 DPAS kernel with exact (q-8)*(u+1)
// int8 VNNI weight unpack.
//
// Build (AOT G21, host-only compile; no GPU needed until run):
//   source /opt/intel/oneapi/setvars.sh
//   eval "$(OCLOC_DIR=.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/xebit4_dense_int8_probe_gpu_test.cpp -o /tmp/xebit4_dense_int8_probe
// Run with ZE_AFFINITY_MASK=<card>:
//   ./xebit4_dense_int8_probe [N] [K] [reps] [batch] [outlier]
#include "device.hpp"
#include "xe2_ops.hpp"
#include "xe2_gemv.hpp"
#include "xe2_xebit4_dense_int8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace b70;

namespace {

struct Stats {
    double max_abs = 0.0, mean_abs = 0.0, rel_l2 = 0.0, max_rel = 0.0, max_ref = 0.0, worst_row_rel = 0.0;
    size_t nan_n = 0;
};

Stats compare_out(const std::vector<float>& ref, const std::vector<float>& got, int N) {
    Stats st;
    double num = 0.0, den = 0.0, sum_abs = 0.0;
    const size_t n = ref.size();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++st.nan_n; continue; }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double a = std::fabs(static_cast<double>(ref[i]));
        st.max_abs = std::max(st.max_abs, d);
        sum_abs += d;
        st.max_ref = std::max(st.max_ref, a);
        st.max_rel = std::max(st.max_rel, d / std::max(1e-3, a));
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.mean_abs = sum_abs / static_cast<double>(std::max<size_t>(1, n));
    st.rel_l2 = std::sqrt(num / (den + 1e-30));
    if (N > 0) {
        const size_t rows = n / static_cast<size_t>(N);
        for (size_t r = 0; r < rows; ++r) {
            double rn = 0.0, rd = 0.0;
            for (int c = 0; c < N; ++c) {
                const size_t i = r * static_cast<size_t>(N) + static_cast<size_t>(c);
                if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) continue;
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                rn += d * d;
                rd += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            st.worst_row_rel = std::max(st.worst_row_rel, std::sqrt(rn / (rd + 1e-30)));
        }
    }
    return st;
}

double median_inplace(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void fill_weights(std::vector<uint8_t>& W, int N, int K, uint32_t seed) {
    W.assign(xebit4_expert_bytes(N, K), 0);
    std::mt19937 rng(seed);
    uint32_t* qp = reinterpret_cast<uint32_t*>(W.data());
    const size_t q_words = xebit4_q_bytes(N, K) / 4u;
    for (size_t i = 0; i < q_words; ++i) qp[i] = rng();
    uint16_t* up = reinterpret_cast<uint16_t*>(W.data() + xebit4_u_offset(N, K));
    const size_t u_words = static_cast<size_t>(K / 64) * static_cast<size_t>(N);
    for (size_t i = 0; i < u_words; ++i) up[i] = static_cast<uint16_t>(rng());
    float* dr = reinterpret_cast<float*>(W.data() + xebit4_d_offset(N, K));
    std::uniform_real_distribution<float> dd(3.0e-4f, 1.2e-3f);
    for (int n = 0; n < N; ++n) dr[n] = dd(rng);
}

std::vector<float> fill_x(int M, int K, uint32_t seed, bool outlier) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(K));
    for (auto& v : x) v = nd(rng);
    if (outlier && M > 0 && K > 17) {
        for (int m = 0; m < M; ++m) {
            const size_t row = static_cast<size_t>(m) * static_cast<size_t>(K);
            x[row + 17] *= (m % 2 == 0) ? 12.0f : 4.0f;
        }
    }
    return x;
}

} // namespace

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 6144;
    const int K = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int batch = argc > 4 ? std::atoi(argv[4]) : 16;
    const bool outlier = argc > 5 && std::atoi(argv[5]) != 0;
    const int Ms[] = {64, 128, 512};
    constexpr int N_COPIES = 8;
    try {
        auto gpus = enumerate_intel_gpus();
        if (gpus.empty()) { std::printf("no Intel GPU\n"); return 2; }
        sycl::device dev = gpus.at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        xebit4_set_multi_gpu(true);   // production 2x B580 TP=2 (FWHT WG, dispatch)
        std::printf("dev=%s N=%d K=%d reps=%d batch=%d outlier=%d copies=%d\n",
                    dev.get_info<sycl::info::device::name>().c_str(), N, K, reps, batch,
                    outlier ? 1 : 0, N_COPIES);

        std::vector<uint8_t> W_h;
        fill_weights(W_h, N, K, 0x182u);
        const size_t w_bytes = W_h.size();
        uint8_t* d_w_all = sycl::malloc_device<uint8_t>(w_bytes * N_COPIES, q);
        if (!d_w_all) throw std::runtime_error("weight alloc failed");
        for (int c = 0; c < N_COPIES; ++c)
            q.memcpy(d_w_all + static_cast<size_t>(c) * w_bytes, W_h.data(), w_bytes);
        q.wait_and_throw();
        auto d_w = [&](int c) { return d_w_all + static_cast<size_t>(c) * w_bytes; };

        const int8_t* signs = xebit4_scratch_pool().get_signs(q, 101, K);
        (void)signs;

        bool all_gate_pass = true;
        for (int M : Ms) {
            const int Mpad = xebit4_xmx_mpad(M);
            const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
            const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
            float* d_x = sycl::malloc_device<float>(static_cast<size_t>(M) * K, q);
            float* d_y_ref = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            float* d_y_i8 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            float* d_y_i8_b = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            float* d_y_tmp = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            int8_t* d_xi8 = sycl::malloc_device<int8_t>(static_cast<size_t>(Mpad) * K, q);
            float* d_sx = sycl::malloc_device<float>(static_cast<size_t>(Mpad), q);
            if (!d_x || !d_y_ref || !d_y_i8 || !d_y_i8_b || !d_y_tmp || !d_xi8 || !d_sx)
                throw std::runtime_error("buffer alloc failed");
            auto hx = fill_x(M, K, 0x6400u + static_cast<uint32_t>(M), outlier);
            q.memcpy(d_x, hx.data(), x_bytes);
            q.wait_and_throw();

            // Exact reference: production FWHT f16 + exact FP16 XMX GEMM.
            launch_xebit4_gemm(q, d_w(0), d_x, d_y_ref, N, K, M, nullptr, false, /*reuse_rot=*/false);
            q.wait_and_throw();
            sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(
                q, static_cast<size_t>(Mpad) * static_cast<size_t>(K));
            if (!P_rot) throw std::runtime_error("P_rot alloc failed");

            // Candidate parity path: quantize the exact P_rot, int8 DPAS GEMM.
            xebit4_dense_int8::launch_rot_f16_quant(q, P_rot, d_xi8, d_sx, M, Mpad, K);
            xebit4_dense_int8::launch_xebit4_dense_int8_gemm(q, d_w(0), d_xi8, d_sx, d_y_i8, N, K, M, Mpad);
            q.wait_and_throw();
            std::vector<float> ref(y_bytes / sizeof(float)), got(y_bytes / sizeof(float));
            q.memcpy(ref.data(), d_y_ref, y_bytes);
            q.memcpy(got.data(), d_y_i8, y_bytes);
            q.wait_and_throw();
            const Stats st = compare_out(ref, got, N);

            // Repeat determinism (same inputs, same bits).
            xebit4_dense_int8::launch_rot_f16_quant(q, P_rot, d_xi8, d_sx, M, Mpad, K);
            xebit4_dense_int8::launch_xebit4_dense_int8_gemm(q, d_w(0), d_xi8, d_sx, d_y_i8_b, N, K, M, Mpad);
            q.wait_and_throw();
            std::vector<float> got_b(y_bytes / sizeof(float));
            q.memcpy(got_b.data(), d_y_i8_b, y_bytes);
            q.wait_and_throw();
            const bool det = std::memcmp(got.data(), got_b.data(), y_bytes) == 0;
            const bool finite = st.nan_n == 0;

            // Rebuild a clean Xi8/Sx for isolated int8 GEMM timing.
            xebit4_dense_int8::launch_rot_f16_quant(q, P_rot, d_xi8, d_sx, M, Mpad, K);
            q.wait_and_throw();

            // Warmup + alternating batch timing on 8 weight copies (cold-ish L2).
            auto run_exact_gemm = [&](int j) {
                launch_xebit4_gemm(q, d_w(j % N_COPIES), d_x, d_y_tmp, N, K, M, nullptr, false, /*reuse_rot=*/true);
            };
            auto run_int8_gemm = [&](int j) {
                xebit4_dense_int8::launch_xebit4_dense_int8_gemm(q, d_w(j % N_COPIES), d_xi8, d_sx, d_y_tmp, N, K, M, Mpad);
            };
            auto run_quant = [&](int) {
                xebit4_dense_int8::launch_rot_f16_quant(q, P_rot, d_xi8, d_sx, M, Mpad, K);
            };
            auto run_cand = [&](int j) {
                xebit4_dense_int8::launch_rot_f16_quant(q, P_rot, d_xi8, d_sx, M, Mpad, K);
                xebit4_dense_int8::launch_xebit4_dense_int8_gemm(q, d_w(j % N_COPIES), d_xi8, d_sx, d_y_tmp, N, K, M, Mpad);
            };
            for (int w = 0; w < 2; ++w) {
                for (int j = 0; j < batch; ++j) { run_exact_gemm(j); run_int8_gemm(j); run_cand(j); }
                q.wait_and_throw();
            }
            std::vector<double> t_exact, t_i8gemm, t_quant, t_cand;
            for (int r = 0; r < reps; ++r) {
                auto time_one = [&](auto&& fn, std::vector<double>& out) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int j = 0; j < batch; ++j) fn(j);
                    q.wait();
                    auto t1 = std::chrono::steady_clock::now();
                    out.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / batch);
                };
                if ((r & 1) == 0) {
                    time_one(run_exact_gemm, t_exact);
                    time_one(run_int8_gemm, t_i8gemm);
                    time_one(run_quant, t_quant);
                    time_one(run_cand, t_cand);
                } else {
                    time_one(run_cand, t_cand);
                    time_one(run_quant, t_quant);
                    time_one(run_int8_gemm, t_i8gemm);
                    time_one(run_exact_gemm, t_exact);
                }
            }
            const double ex_ms = median_inplace(t_exact);
            const double ig_ms = median_inplace(t_i8gemm);
            const double q_ms = median_inplace(t_quant);
            const double ca_ms = median_inplace(t_cand);
            const double gain_gemm = (ex_ms - ig_ms) / ex_ms * 100.0;
            const double gain_prod = (ex_ms - ca_ms) / ex_ms * 100.0;
            const bool gate = finite && det && gain_prod >= 10.0;
            all_gate_pass = all_gate_pass && gate;
            std::printf("M=%d N=%d K=%d exact_gemm=%.4f ms int8_gemm=%.4f ms quant=%.4f ms cand_total=%.4f ms "
                        "gain_gemm=%.2f%% gain_prod=%.2f%%\n",
                        M, N, K, ex_ms, ig_ms, q_ms, ca_ms, gain_gemm, gain_prod);
            std::printf("  parity vs exact XMX: rel_l2=%.5f%% worst_row=%.5f%% max_rel=%.5f%% max_abs=%.5f mean_abs=%.6f "
                        "max_ref=%.4f nan=%zu finite=%d det=%d\n",
                        100.0 * st.rel_l2, 100.0 * st.worst_row_rel, 100.0 * st.max_rel, st.max_abs,
                        st.mean_abs, st.max_ref, st.nan_n, finite ? 1 : 0, det ? 1 : 0);
            std::printf("  gate(M=%d): %s (finite=%d det=%d gain_prod=%.2f%% >=10%%)\n",
                        M, gate ? "PASS" : "FAIL", finite ? 1 : 0, det ? 1 : 0, gain_prod);

            sycl::free(d_x, q);
            sycl::free(d_y_ref, q);
            sycl::free(d_y_i8, q);
            sycl::free(d_y_i8_b, q);
            sycl::free(d_y_tmp, q);
            sycl::free(d_xi8, q);
            sycl::free(d_sx, q);
        }
        sycl::free(d_w_all, q);
        q.wait();
        std::printf("PROBE RESULT: %s\n", all_gate_pass ? "GATE PASS" : "GATE FAIL");
        return all_gate_pass ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
