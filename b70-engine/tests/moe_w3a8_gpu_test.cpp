// moe_w3a8_gpu_test.cpp — GPU correctness test for the W3A8 XeBit3 prefill MoE path.
// Loads experts 0/1 of layer 0 from the live XeBit3 checkpoint, builds TP=2 local
// gate_up (gate[:256] + up[:256]) and down (first 256 K) slices, runs
// launch_moe_ffn_w3a8_prefill (M=80, top_k=2, both expert experts) and compares
// against a host reference that mirrors the A8 FWHT/quant + BF16 rounding math.
// Optional argv[1] == "128" selects the 32-row tile geometry (default 64-row).
// Build (AOT):
//   eval "$(OCLOC_DIR=/root/projects/arc-engine/.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O2 -std=c++20 -w -I shared \
//        b70-engine/tests/moe_w3a8_gpu_test.cpp -o /tmp/w3a8_gpu_test
// JIT: replace -fsycl-targets with spir64.
#include "safetensors.hpp"
#include "xe2_xebit4.hpp"
#include "xe2_gemv.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(uint32_t bits) {
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16u);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
static float f32_round_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    return bf16_to_f32(f32_to_bf16(u));
}
static void fwht128_cpu(float* v, const int8_t* signs) {
    for (int i = 0; i < 128; ++i) v[i] *= static_cast<float>(signs[i]);
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}
static void quant_row(const std::vector<float>& x, const int8_t* signs, int K,
                      std::vector<int8_t>& q, float& sx) {
    const int nblk = K / 128;
    std::vector<float> rot(K);
    float amax = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = x[b * 128 + i];
        fwht128_cpu(v, signs + b * 128);
        for (int i = 0; i < 128; ++i) {
            rot[b * 128 + i] = v[i];
            amax = std::max(amax, std::fabs(v[i]));
        }
    }
    if (!(amax > 1e-12f)) amax = 1e-12f;
    sx = amax / 127.0f;
    const float inv = 127.0f / amax;
    q.resize(K);
    for (int i = 0; i < K; ++i) {
        float y = std::max(-127.0f, std::min(127.0f, rot[i] * inv));
        q[i] = static_cast<int8_t>(std::nearbyintf(y));
    }
}
struct ExpertLocal {
    std::vector<uint8_t> gu, dn;
    int N_gu, K_gu, N_dn, K_dn;
};
static ExpertLocal load_local(const b70::SafetensorsSet& sf, const std::string& pfx, int eid) {
    const int K_gu_full = 2048, K_dn_full = 512, N_gu_full = 1024, N_dn = 2048;
    const int FF_full = 512, FF_loc = 256, K_gu = 2048, K_dn = 256;
    const auto& gq = sf.require(pfx + "gate_up_proj.q_pack");
    const auto& gu = sf.require(pfx + "gate_up_proj.u_pack");
    const auto& gd = sf.require(pfx + "gate_up_proj.d_row");
    const auto& dq = sf.require(pfx + "down_proj.q_pack");
    const auto& du = sf.require(pfx + "down_proj.u_pack");
    const auto& dd = sf.require(pfx + "down_proj.d_row");
    ExpertLocal out;
    out.N_gu = 2 * FF_loc; out.K_gu = K_gu; out.N_dn = N_dn; out.K_dn = K_dn;
    out.gu.assign(b70::xebit_expert_bytes(out.N_gu, out.K_gu, 3), 0);
    out.dn.assign(b70::xebit_expert_bytes(out.N_dn, out.K_dn, 3), 0);
    const int q_rows_full = K_gu_full * 3 / 32;
    const int ur_full = K_gu_full / 64;
    const size_t q_exp_b = size_t(q_rows_full) * N_gu_full * 4u;
    const size_t u_exp_b = size_t(ur_full) * N_gu_full * 2u;
    const uint8_t* qsrc = gq.host_ptr + size_t(eid) * q_exp_b;
    const uint8_t* usrc = gu.host_ptr + size_t(eid) * u_exp_b;
    const uint8_t* dsrc = gd.host_ptr + size_t(eid) * size_t(N_gu_full) * 4u;
    const size_t u_off = b70::xebit_u_offset(out.N_gu, out.K_gu, 3);
    const size_t d_off = b70::xebit_d_offset(out.N_gu, out.K_gu, 3);
    const size_t q_row_b = size_t(N_gu_full) * 4u;
    const size_t half_q_b = size_t(FF_loc) * 4u;
    for (int r = 0; r < q_rows_full; ++r) {
        uint8_t* dr = out.gu.data() + size_t(r) * (2u * half_q_b);
        const uint8_t* sr = qsrc + size_t(r) * q_row_b;
        std::memcpy(dr, sr, half_q_b);
        std::memcpy(dr + half_q_b, sr + size_t(FF_full) * 4u, half_q_b);
    }
    const size_t half_u_b = size_t(FF_loc) * 2u;
    for (int r = 0; r < ur_full; ++r) {
        uint8_t* dr = out.gu.data() + u_off + size_t(r) * (2u * half_u_b);
        const uint8_t* sr = usrc + size_t(r) * size_t(N_gu_full) * 2u;
        std::memcpy(dr, sr, half_u_b);
        std::memcpy(dr + half_u_b, sr + size_t(FF_full) * 2u, half_u_b);
    }
    std::memcpy(out.gu.data() + d_off, dsrc, half_q_b);
    std::memcpy(out.gu.data() + d_off + half_q_b, dsrc + size_t(FF_full) * 4u, half_q_b);

    const int dq_rows_full = K_dn_full * 3 / 32;
    const size_t dq_exp_b = size_t(dq_rows_full) * N_dn * 4u;
    const size_t du_exp_b = size_t(K_dn_full / 64) * N_dn * 2u;
    const uint8_t* dqsrc = dq.host_ptr + size_t(eid) * dq_exp_b;
    const uint8_t* dusrc = du.host_ptr + size_t(eid) * du_exp_b;
    const uint8_t* ddsrc = dd.host_ptr + size_t(eid) * size_t(N_dn) * 4u;
    const size_t du_off = b70::xebit_u_offset(out.N_dn, out.K_dn, 3);
    const size_t dd_off = b70::xebit_d_offset(out.N_dn, out.K_dn, 3);
    const int dq_rows_loc = K_dn * 3 / 32;
    const size_t dq_row_b = size_t(N_dn) * 4u;
    std::memcpy(out.dn.data(), dqsrc, size_t(dq_rows_loc) * dq_row_b);
    std::memcpy(out.dn.data() + du_off, dusrc, size_t(K_dn / 64) * size_t(N_dn) * 2u);
    std::memcpy(out.dn.data() + dd_off, ddsrc, size_t(N_dn) * 4u);
    return out;
}
int main(int argc, char** argv) {
    const bool grf128 = (argc > 1 && std::string(argv[1]) == "128");
    if (grf128) setenv("B70_MOE_W3A8_GRF128", "1", 1);
    try {
        b70::SafetensorsSet sf("/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3", "/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit4/ngram_int8_row128.bin");
        sycl::device dev = b70::enumerate_intel_gpus().at(0);
        sycl::queue q(dev, sycl::property::queue::in_order{});
        std::printf("dev=%s grf128=%d\n", dev.get_info<sycl::info::device::name>().c_str(), (int)grf128);
        const std::string pfx = "model.language_model.layers.0.mlp.experts.";
        const int E_exp = 2;
        ExpertLocal ex[2] = {load_local(sf, pfx, 0), load_local(sf, pfx, 1)};
        const int N_gu = ex[0].N_gu, K_gu = ex[0].K_gu, N_dn = ex[0].N_dn, K_dn = ex[0].K_dn;
        const size_t eb_gu = ex[0].gu.size(), eb_dn = ex[0].dn.size();
        uint8_t* d_gu = sycl::malloc_device<uint8_t>(eb_gu * E_exp, q);
        uint8_t* d_dn = sycl::malloc_device<uint8_t>(eb_dn * E_exp, q);
        std::vector<uint8_t> gu_cat(eb_gu * E_exp), dn_cat(eb_dn * E_exp);
        for (int e = 0; e < E_exp; ++e) {
            std::memcpy(gu_cat.data() + e * eb_gu, ex[e].gu.data(), eb_gu);
            std::memcpy(dn_cat.data() + e * eb_dn, ex[e].dn.data(), eb_dn);
        }
        q.memcpy(d_gu, gu_cat.data(), gu_cat.size());
        q.memcpy(d_dn, dn_cat.data(), dn_cat.size());
        b70::XeBit4MetaRegistry::instance().set(d_gu, b70::XeBit4PtrMeta{101, 2048, 0, 128}, K_gu);
        b70::XeBit4MetaRegistry::instance().set(d_dn, b70::XeBit4PtrMeta{101, 512, 0, 128}, K_dn);
        q.wait();

        const int M = 80, top_k = 2, P = M * top_k;
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> hx(size_t(M) * K_gu);
        for (auto& v : hx) v = dist(rng) * 0.5f;
        std::vector<int32_t> hids(P);
        std::vector<float> hwts(P);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                hids[m * top_k + k] = (m + k) % E_exp;
                hwts[m * top_k + k] = (k == 0) ? 0.7f : 0.3f;
            }
        }
        float* d_x = sycl::malloc_device<float>(size_t(M) * K_gu, q);
        int32_t* d_ids = sycl::malloc_device<int32_t>(P, q);
        float* d_wts = sycl::malloc_device<float>(P, q);
        float* d_out = sycl::malloc_device<float>(size_t(M) * N_dn, q);
        q.memcpy(d_x, hx.data(), hx.size() * 4);
        q.memcpy(d_ids, hids.data(), hids.size() * 4);
        q.memcpy(d_wts, hwts.data(), hwts.size() * 4);
        q.memset(d_out, 0, size_t(M) * N_dn * 4);
        q.wait();
        b70::launch_moe_ffn_w3a8_prefill(q, d_gu, d_dn, d_x, d_ids, d_wts, d_out,
                                         M, top_k, K_dn, K_gu, false, 0, E_exp, E_exp);
        q.wait();
        std::vector<float> gout(size_t(M) * N_dn);
        q.memcpy(gout.data(), d_out, gout.size() * 4);
        q.wait();

        // CPU reference
        const auto s_gu = b70::xebit4_generate_signs(2048, 101);
        const auto s_dn_all = b70::xebit4_generate_signs(512, 101);
        std::vector<int8_t> s_dn(s_dn_all.begin(), s_dn_all.begin() + K_dn);
        std::vector<float> w_gu[2], w_dn[2];
        for (int e = 0; e < E_exp; ++e) {
            const size_t uo_gu = b70::xebit_u_offset(N_gu, K_gu, 3);
            const size_t do_gu = b70::xebit_d_offset(N_gu, K_gu, 3);
            const size_t uo_dn = b70::xebit_u_offset(N_dn, K_dn, 3);
            const size_t do_dn = b70::xebit_d_offset(N_dn, K_dn, 3);
            w_gu[e].resize(size_t(N_gu) * K_gu);
            w_dn[e].resize(size_t(N_dn) * K_dn);
            b70::xebit3_dequant_rot_cpu(reinterpret_cast<const uint32_t*>(ex[e].gu.data()),
                reinterpret_cast<const uint16_t*>(ex[e].gu.data() + uo_gu),
                reinterpret_cast<const float*>(ex[e].gu.data() + do_gu),
                w_gu[e].data(), N_gu, K_gu);
            b70::xebit3_dequant_rot_cpu(reinterpret_cast<const uint32_t*>(ex[e].dn.data()),
                reinterpret_cast<const uint16_t*>(ex[e].dn.data() + uo_dn),
                reinterpret_cast<const float*>(ex[e].dn.data() + do_dn),
                w_dn[e].data(), N_dn, K_dn);
        }
        std::vector<float> ref(size_t(M) * N_dn, 0.0f);
        std::vector<int8_t> q1, q2;
        for (int m = 0; m < M; ++m) {
            std::vector<float> xrow(hx.begin() + size_t(m) * K_gu, hx.begin() + size_t(m + 1) * K_gu);
            float sx1 = 0.0f;
            quant_row(xrow, s_gu.data(), K_gu, q1, sx1);
            for (int ki = 0; ki < top_k; ++ki) {
                const int e = hids[m * top_k + ki];
                const int FF = K_dn;
                std::vector<float> act(2 * FF, 0.0f);
                for (int c = 0; c < FF; ++c) {
                    double g = 0.0, u = 0.0;
                    const float* wg = w_gu[e].data() + size_t(c) * K_gu;
                    const float* wu = w_gu[e].data() + size_t(FF + c) * K_gu;
                    for (int k = 0; k < K_gu; ++k) {
                        const float a = q1[k];
                        g += double(wg[k]) * a;
                        u += double(wu[k]) * a;
                    }
                    const float gv = f32_round_bf16(float(g) * sx1);
                    const float uv = f32_round_bf16(float(u) * sx1);
                    const float av = (gv / (1.0f + std::exp(-gv))) * uv;
                    act[c] = f32_round_bf16(av);
                }
                float sx2 = 0.0f;
                quant_row(act, s_dn.data(), FF, q2, sx2);
                for (int n = 0; n < N_dn; ++n) {
                    const float* wd = w_dn[e].data() + size_t(n) * FF;
                    double s = 0.0;
                    for (int k = 0; k < FF; ++k) s += double(wd[k]) * q2[k];
                    const float y = f32_round_bf16(float(s) * sx2);
                    ref[size_t(m) * N_dn + n] += hwts[m * top_k + ki] * y;
                }
            }
        }
        double max_abs = 0.0, max_rel = 0.0, sum_abs = 0.0;
        double ref_max = 0.0;
        int bad1 = 0, bad5 = 0;
        for (size_t i = 0; i < gout.size(); ++i) {
            const double d = std::fabs(double(gout[i]) - double(ref[i]));
            const double a = std::fabs(double(ref[i]));
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / std::max(1e-3, a));
            sum_abs += d;
            ref_max = std::max(ref_max, a);
            if (d > 0.01 * std::max(1.0, a)) ++bad1;
            if (d > 0.05 * std::max(1.0, a)) ++bad5;
        }
        const double mean_abs = sum_abs / gout.size();
        std::printf("out[0..3]=%.5f %.5f %.5f %.5f ref=%.5f %.5f %.5f %.5f\n",
                    gout[0], gout[1], gout[2], gout[3], ref[0], ref[1], ref[2], ref[3]);
        std::printf("max_abs=%.6g mean_abs=%.6g max_rel=%.6g ref_max=%.6g bad1=%d bad5=%d\n",
                    max_abs, mean_abs, max_rel, ref_max, bad1, bad5);
        const bool ok = (max_rel < 2e-2 || max_abs < 2e-2) && bad5 == 0 && ref_max > 0.01;
        std::printf("%s\n", ok ? "W3A8 GPU TEST PASSED" : "W3A8 GPU TEST FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
