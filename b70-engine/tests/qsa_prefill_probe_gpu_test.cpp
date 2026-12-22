// qsa_prefill_probe_gpu_test.cpp — isolated one-B580 profile/probe of the production QSA sparse
// prefill attention kernels (issue #157, epic #101).
//
// Production path: QsaSparseAttn256XmxQ8Kernel<256> (V1) and QsaSparseAttn256XmxQ8V2Kernel<256>
// (V2, B70_QSA_ATTN_XMX_V2=1), M=2048 prefill rows, TP=2 rank-local H=8/KV=1, kpool=4,
// n_top_pool=512, positions 60K/190K/412K, shared/random top-k, q8_0 and q4v.
//
// QsaPrefillProbeKernel is a test-only copy of V2 used for the staging/barrier ablation
// controls and the bounded reduced-SLM / two-barrier double-buffered-V prototype. PROBE bits:
//   1  skip K/V global loads (keep dequant + SLM store)
//   2  skip next-K staging
//   4  skip next-V staging
//   8  remove the three in-loop WG barriers
//   64 reduced-SLM partner-half score exchange + double-buffered V + two barriers
//   128 full-SLM double-buffered V + two barriers (occupancy control)
// Probe outputs are bit-compared with production V2 in gate mode; the production kernels
// themselves are unchanged.
//
// Build (JIT, one card):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -w -I shared -lze_loader \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/qsa_prefill_probe_gpu_test.cpp -o qsa_prefill_probe_gpu_test
// Run with ZE_AFFINITY_MASK=<card>:
//   ./qsa_prefill_probe_gpu_test [gate | bench [iters]]
#include "device.hpp"
#include "xe2_ops.hpp"

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace b70;

namespace b70 {
template <int GRF, int KVV = B70_KV_Q8, int PROBE = 0>
struct QsaPrefillProbeKernel {
    static_assert(GRF == 128 || GRF == 256, "QSA XMX kernel GRF must be 128 or 256");
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int GQA = 8;
    static constexpr int BQ = 8;
    static constexpr int BK = 32;
    static constexpr int SUB = 16;
    static constexpr int HD = 256;
    static constexpr int D_SLICE = 128;
    static constexpr int KV_STRIDE = 264;

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t* union_g;
    const uint8_t* union_mask;
    const int32_t* union_cnt;
    float* out;
    int M, pos0, n_heads, n_kv_heads, union_cap;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    sycl::local_accessor<sycl::half, 1> k_slm;    // BK * KV_STRIDE (also Q staging)
    sycl::local_accessor<sycl::half, 1> v_slm;    // BK * KV_STRIDE
    sycl::local_accessor<float, 1> s_slm;         // NSG * BQ * BK floats
    sycl::local_accessor<sycl::half, 1> p_slm;    // 2 * GQA * BQ * SUB halfs
    sycl::local_accessor<float, 1> alpha_slm;     // 2 * GQA * BQ floats
    sycl::local_accessor<float, 1> inv_slm;       // GQA * BQ floats

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using i8x8 = sycl::vec<int8_t, 8>;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, BQ, 16, jm::layout::row_major>;
        using MatBCol = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatBRow = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, BQ, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const int gqa_h = sg_id >> 1;
        const int dh = sg_id & 1;
        const int d_half = dh * D_SLICE;

        const int wg_id = static_cast<int>(it.get_group(0));
        const int q_tile = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh = kvh * GQA + gqa_h;
        const int m0 = q_tile * BQ;
        const int q_cnt = (m0 + BQ <= M) ? BQ : (M - m0);
        if (q_cnt <= 0) return;

        const int kv_dim = n_kv_heads * HD;
        const bool have_sink = (KVV == B70_KV_Q4) && k_sink && v_sink;
        const int kv_blks = kv_dim >> 5;
        const int n_union = union_cnt[q_tile];
        const int n_main = (n_union + 7) >> 3;
        const int pos_last = pos0 + m0 + q_cnt - 1;
        const int tail_min = ((pos0 + m0 + 1) >> 2) << 2;
        const int tail_span_raw = pos_last - tail_min + 1;
        const int tail_span = tail_span_raw > 32 ? 32 : (tail_span_raw > 0 ? tail_span_raw : 0);
        const int n_tiles = n_main + (tail_span > 0 ? 1 : 0);
        const size_t union_base = static_cast<size_t>(q_tile) * static_cast<size_t>(union_cap);

        auto k_mp = k_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto v_mp = v_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>()
                     + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>();
        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);

        MatA qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
        #define QSA_V2_LOAD_QA(J, QA) do { \
            hf* qbuf = &k_slm[0] + static_cast<size_t>(sg_id) * (BQ * 16); \
            _Pragma("unroll") \
            for (int r = 0; r < BQ; ++r) { \
                const int mr = m0 + r; \
                const float val = (mr < M) \
                    ? Q[(static_cast<size_t>(mr) * n_heads + qh) * HD + d_half + (J) * 16 + lane] \
                    : 0.0f; \
                qbuf[r * 16 + lane] = static_cast<hf>(sycl::clamp(val, -65504.0f, 65504.0f)); \
            } \
            sycl::group_barrier(sg); \
            jm::joint_matrix_load(sg, QA, \
                k_mp + static_cast<size_t>(sg_id) * (BQ * 16), 16); \
            sycl::group_barrier(sg); \
        } while (0)
        QSA_V2_LOAD_QA(0, qa0); QSA_V2_LOAD_QA(1, qa1);
        QSA_V2_LOAD_QA(2, qa2); QSA_V2_LOAD_QA(3, qa3);
        QSA_V2_LOAD_QA(4, qa4); QSA_V2_LOAD_QA(5, qa5);
        QSA_V2_LOAD_QA(6, qa6); QSA_V2_LOAD_QA(7, qa7);
        #undef QSA_V2_LOAD_QA

        MatC o0, o1, o2, o3, o4, o5, o6, o7;
        jm::joint_matrix_fill(sg, o0, 0.0f); jm::joint_matrix_fill(sg, o1, 0.0f);
        jm::joint_matrix_fill(sg, o2, 0.0f); jm::joint_matrix_fill(sg, o3, 0.0f);
        jm::joint_matrix_fill(sg, o4, 0.0f); jm::joint_matrix_fill(sg, o5, 0.0f);
        jm::joint_matrix_fill(sg, o6, 0.0f); jm::joint_matrix_fill(sg, o7, 0.0f);

        const int row_base = dh * (BQ / 2);
        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;

        const int key0 = tid >> 5;
        const int d8 = (tid & 31) * 8;
        const int blk = d8 >> 5;

        #define QSA_V2_TOK(TILE, KEY, TOKV) do { \
            if ((TILE) < n_main) { \
                const int _entry = (TILE) * 8 + ((KEY) >> 2); \
                (TOKV) = (_entry < n_union) \
                    ? (union_g[union_base + _entry] * 4 + ((KEY) & 3)) : 0; \
            } else { \
                (TOKV) = ((KEY) < tail_span) ? (tail_min + (KEY)) : 0; \
            } \
        } while (0)
        #define QSA_V2_LD_K(TOKV, QKV, KSV) do { \
            if constexpr ((PROBE & 1) != 0) { (QKV) = i8x8(0); (KSV) = 1.0f; } else { \
            const size_t _row = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_dim) \
                              + static_cast<size_t>(kvh) * HD + d8; \
            (QKV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                  sycl::access::decorated::no>(k_q8 + _row)); \
            const size_t _soff = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_blks) \
                               + static_cast<size_t>(kvh) * (HD >> 5) + blk; \
            (KSV) = static_cast<float>(k_sc[_soff]); \
            } \
        } while (0)
        #define QSA_V2_ST_K(KEY, TOKV, QKV, KSV) do { \
            const float _ks = (KSV); \
            hf hk0, hk1, hk2, hk3, hk4, hk5, hk6, hk7; \
            if constexpr (KVV == B70_KV_Q4) { \
                if (have_sink && (TOKV) >= 0 && (TOKV) < B70_KV_SINK_POS) { \
                    const size_t _sb = b70_kv_sink_index(0, (TOKV), kvh, n_kv_heads, d8); \
                    hk0 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 0])); \
                    hk1 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 1])); \
                    hk2 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 2])); \
                    hk3 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 3])); \
                    hk4 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 4])); \
                    hk5 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 5])); \
                    hk6 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 6])); \
                    hk7 = static_cast<hf>(b70_kv_bf16_to_f32(k_sink[_sb + 7])); \
                } else { \
                    hk0 = static_cast<hf>(static_cast<float>((QKV).s0()) * _ks); \
                    hk1 = static_cast<hf>(static_cast<float>((QKV).s1()) * _ks); \
                    hk2 = static_cast<hf>(static_cast<float>((QKV).s2()) * _ks); \
                    hk3 = static_cast<hf>(static_cast<float>((QKV).s3()) * _ks); \
                    hk4 = static_cast<hf>(static_cast<float>((QKV).s4()) * _ks); \
                    hk5 = static_cast<hf>(static_cast<float>((QKV).s5()) * _ks); \
                    hk6 = static_cast<hf>(static_cast<float>((QKV).s6()) * _ks); \
                    hk7 = static_cast<hf>(static_cast<float>((QKV).s7()) * _ks); \
                } \
            } else { \
                hk0 = static_cast<hf>(static_cast<float>((QKV).s0()) * _ks); \
                hk1 = static_cast<hf>(static_cast<float>((QKV).s1()) * _ks); \
                hk2 = static_cast<hf>(static_cast<float>((QKV).s2()) * _ks); \
                hk3 = static_cast<hf>(static_cast<float>((QKV).s3()) * _ks); \
                hk4 = static_cast<hf>(static_cast<float>((QKV).s4()) * _ks); \
                hk5 = static_cast<hf>(static_cast<float>((QKV).s5()) * _ks); \
                hk6 = static_cast<hf>(static_cast<float>((QKV).s6()) * _ks); \
                hk7 = static_cast<hf>(static_cast<float>((QKV).s7()) * _ks); \
            } \
            hf* kd = &k_slm[0] + static_cast<size_t>(KEY) * KV_STRIDE + d8; \
            const auto kd_lp = sycl::address_space_cast<sycl::access::address_space::local_space, \
                                                         sycl::access::decorated::no>(kd); \
            sycl::half4(hk0, hk1, hk2, hk3).store(0, kd_lp); \
            sycl::half4(hk4, hk5, hk6, hk7).store(1, kd_lp); \
        } while (0)
        #define QSA_V2_LD_V(TOKV, QVV, VSV) do { \
            if constexpr ((PROBE & 1) != 0) { (QVV) = i8x8(0); (VSV) = 1.0f; } else { \
            const size_t _vrow_base = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_dim) \
                                    + static_cast<size_t>(kvh) * HD; \
            const size_t _vrow = _vrow_base + d8; \
            if constexpr (KVV == B70_KV_Q8) { \
                (QVV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                      sycl::access::decorated::no>(v_q8 + _vrow)); \
            } else { \
                static_assert(KVV == B70_KV_Q4, "QSA V2 XMX kernel V codec must be Q8 or Q4"); \
                const size_t _boff = ((_vrow_base + d8) >> 5) * 16u + static_cast<size_t>(d8 & 15); \
                (QVV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                      sycl::access::decorated::no>( \
                    reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(v_q8) + _boff))); \
            } \
            const size_t _soff = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_blks) \
                               + static_cast<size_t>(kvh) * (HD >> 5) + blk; \
            (VSV) = static_cast<float>(v_sc[_soff]); \
            } \
        } while (0)
        #define QSA_V2_ST_V(KEY, TOKV, QVV, VSV, VOFS) do { \
            const float _vs = (VSV); \
            hf hv0, hv1, hv2, hv3, hv4, hv5, hv6, hv7; \
            if constexpr (KVV == B70_KV_Q4) { \
                if (have_sink && (TOKV) >= 0 && (TOKV) < B70_KV_SINK_POS) { \
                    const size_t _sb = b70_kv_sink_index(0, (TOKV), kvh, n_kv_heads, d8); \
                    hv0 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 0])); \
                    hv1 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 1])); \
                    hv2 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 2])); \
                    hv3 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 3])); \
                    hv4 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 4])); \
                    hv5 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 5])); \
                    hv6 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 6])); \
                    hv7 = static_cast<hf>(b70_kv_bf16_to_f32(v_sink[_sb + 7])); \
                } else { \
                    const int _sh = (d8 & 16) ? 4 : 0; \
                    hv0 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s0()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv1 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s1()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv2 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s2()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv3 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s3()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv4 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s4()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv5 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s5()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv6 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s6()) >> _sh) & 0x0Fu) - 8) * _vs); \
                    hv7 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s7()) >> _sh) & 0x0Fu) - 8) * _vs); \
                } \
            } else if constexpr (KVV == B70_KV_Q8) { \
                hv0 = static_cast<hf>(static_cast<float>((QVV).s0()) * _vs); \
                hv1 = static_cast<hf>(static_cast<float>((QVV).s1()) * _vs); \
                hv2 = static_cast<hf>(static_cast<float>((QVV).s2()) * _vs); \
                hv3 = static_cast<hf>(static_cast<float>((QVV).s3()) * _vs); \
                hv4 = static_cast<hf>(static_cast<float>((QVV).s4()) * _vs); \
                hv5 = static_cast<hf>(static_cast<float>((QVV).s5()) * _vs); \
                hv6 = static_cast<hf>(static_cast<float>((QVV).s6()) * _vs); \
                hv7 = static_cast<hf>(static_cast<float>((QVV).s7()) * _vs); \
            } else { \
                const int _sh = (d8 & 16) ? 4 : 0; \
                hv0 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s0()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv1 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s1()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv2 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s2()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv3 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s3()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv4 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s4()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv5 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s5()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv6 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s6()) >> _sh) & 0x0Fu) - 8) * _vs); \
                hv7 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s7()) >> _sh) & 0x0Fu) - 8) * _vs); \
            } \
            hf* vd = &v_slm[0] + (VOFS) + static_cast<size_t>(KEY) * KV_STRIDE + d8; \
            const auto vd_lp = sycl::address_space_cast<sycl::access::address_space::local_space, \
                                                         sycl::access::decorated::no>(vd); \
            sycl::half4(hv0, hv1, hv2, hv3).store(0, vd_lp); \
            sycl::half4(hv4, hv5, hv6, hv7).store(1, vd_lp); \
        } while (0)

        #define QSA_V2_STAGE_K(TILE) do { \
            int tk0, tk1, tk2, tk3; \
            i8x8 qk0, qk1, qk2, qk3; \
            float ks0, ks1, ks2, ks3; \
            QSA_V2_TOK(TILE, key0, tk0); \
            QSA_V2_TOK(TILE, key0 + 8, tk1); \
            QSA_V2_TOK(TILE, key0 + 16, tk2); \
            QSA_V2_TOK(TILE, key0 + 24, tk3); \
            QSA_V2_LD_K(tk0, qk0, ks0); QSA_V2_LD_K(tk1, qk1, ks1); \
            QSA_V2_LD_K(tk2, qk2, ks2); QSA_V2_LD_K(tk3, qk3, ks3); \
            QSA_V2_ST_K(key0, tk0, qk0, ks0); QSA_V2_ST_K(key0 + 8, tk1, qk1, ks1); \
            QSA_V2_ST_K(key0 + 16, tk2, qk2, ks2); QSA_V2_ST_K(key0 + 24, tk3, qk3, ks3); \
        } while (0)
        #define QSA_V2_STAGE_V(TILE, VOFS) do { \
            int tk0, tk1, tk2, tk3; \
            i8x8 qv0, qv1, qv2, qv3; \
            float vs0, vs1, vs2, vs3; \
            QSA_V2_TOK(TILE, key0, tk0); \
            QSA_V2_TOK(TILE, key0 + 8, tk1); \
            QSA_V2_TOK(TILE, key0 + 16, tk2); \
            QSA_V2_TOK(TILE, key0 + 24, tk3); \
            QSA_V2_LD_V(tk0, qv0, vs0); QSA_V2_LD_V(tk1, qv1, vs1); \
            QSA_V2_LD_V(tk2, qv2, vs2); QSA_V2_LD_V(tk3, qv3, vs3); \
            QSA_V2_ST_V(key0, tk0, qv0, vs0, (VOFS)); QSA_V2_ST_V(key0 + 8, tk1, qv1, vs1, (VOFS)); \
            QSA_V2_ST_V(key0 + 16, tk2, qv2, vs2, (VOFS)); QSA_V2_ST_V(key0 + 24, tk3, qv3, vs3, (VOFS)); \
        } while (0)

        constexpr bool PIPE2 = (PROBE & 64) != 0;
        constexpr bool DBLV = (PROBE & (64 | 128)) != 0;
        it.barrier(sycl::access::fence_space::local_space);
        if (n_tiles > 0) {
            QSA_V2_STAGE_K(0);
            QSA_V2_STAGE_V(0, 0);
            it.barrier(sycl::access::fence_space::local_space);
        }

        for (int tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            float own0_0 = 0.0f, own0_1 = 0.0f, own0_2 = 0.0f, own0_3 = 0.0f;
            float own1_0 = 0.0f, own1_1 = 0.0f, own1_2 = 0.0f, own1_3 = 0.0f;
            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            {
                MatBCol kb0, kb1;
                #pragma unroll 1
                for (int j = 0; j < D_SLICE / 16; ++j) {
                    jm::joint_matrix_load(sg, kb0, k_mp + d_half + j * 16, KV_STRIDE);
                    jm::joint_matrix_load(sg, kb1, k_mp + 16 * KV_STRIDE + d_half + j * 16, KV_STRIDE);
                    switch (j) {
                        case 0: jm::joint_matrix_mad(sg, sc0, qa0, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa0, kb1, sc1); break;
                        case 1: jm::joint_matrix_mad(sg, sc0, qa1, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa1, kb1, sc1); break;
                        case 2: jm::joint_matrix_mad(sg, sc0, qa2, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa2, kb1, sc1); break;
                        case 3: jm::joint_matrix_mad(sg, sc0, qa3, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa3, kb1, sc1); break;
                        case 4: jm::joint_matrix_mad(sg, sc0, qa4, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa4, kb1, sc1); break;
                        case 5: jm::joint_matrix_mad(sg, sc0, qa5, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa5, kb1, sc1); break;
                        case 6: jm::joint_matrix_mad(sg, sc0, qa6, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa6, kb1, sc1); break;
                        default: jm::joint_matrix_mad(sg, sc0, qa7, kb0, sc0); jm::joint_matrix_mad(sg, sc1, qa7, kb1, sc1); break;
                    }
                }
            }
            if constexpr (PIPE2) {
                float* ex_me = &s_slm[0] + static_cast<size_t>(sg_id) * (2 * (BQ / 2) * SUB);
                const int partner_base = row_base ^ (BQ / 2);
                {
                    int e = 0;
                    jm::joint_matrix_apply(sg, sc0, [&](float& x) {
                        const int r = e++;
                        const int rr = r - row_base;
                        if (rr == 0) own0_0 = x;
                        else if (rr == 1) own0_1 = x;
                        else if (rr == 2) own0_2 = x;
                        else if (rr == 3) own0_3 = x;
                        else {
                            const int pr = r - partner_base;
                            if (pr >= 0 && pr < (BQ / 2))
                                ex_me[(0 * (BQ / 2) + pr) * SUB + lane] = x;
                        }
                    });
                    int e1 = 0;
                    jm::joint_matrix_apply(sg, sc1, [&](float& x) {
                        const int r = e1++;
                        const int rr = r - row_base;
                        if (rr == 0) own1_0 = x;
                        else if (rr == 1) own1_1 = x;
                        else if (rr == 2) own1_2 = x;
                        else if (rr == 3) own1_3 = x;
                        else {
                            const int pr = r - partner_base;
                            if (pr >= 0 && pr < (BQ / 2))
                                ex_me[(1 * (BQ / 2) + pr) * SUB + lane] = x;
                        }
                    });
                }
            } else {
                jm::joint_matrix_store(sg, sc0, s_sg_mp, BK, jm::layout::row_major);
                jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            }
            if constexpr ((PROBE & 8) == 0) it.barrier(sycl::access::fence_space::local_space);

            if constexpr ((PROBE & 2) == 0) {
            if (tile_idx + 1 < n_tiles) {
                QSA_V2_STAGE_K(tile_idx + 1);
            }
            }
            if constexpr (DBLV) {
                if constexpr ((PROBE & 4) == 0) {
                    if (tile_idx + 1 < n_tiles) {
                        QSA_V2_STAGE_V(tile_idx + 1,
                                       static_cast<size_t>((tile_idx + 1) & 1) * BK * KV_STRIDE);
                    }
                }
            }

            #define QSA_V2_LOAD_KMASK(S, KM) do { \
                if (tile_idx < n_main) { \
                    const int entry = tile_idx * 8 + (S) * 4 + (lane >> 2); \
                    (KM) = (entry < n_union) \
                        ? static_cast<uint32_t>(union_mask[union_base + entry]) : 0u; \
                } else { \
                    const int slot = (S) * SUB + lane; \
                    const int tok = (slot < tail_span) ? (tail_min + slot) : -1; \
                    (KM) = 0u; \
                    if (tok >= 0) { \
                        _Pragma("unroll") \
                        for (int r = 0; r < BQ; ++r) { \
                            if (r < q_cnt) { \
                                const int p = pos0 + m0 + r; \
                                const int ts = ((p + 1) >> 2) << 2; \
                                if (tok >= ts && tok <= p) (KM) |= 1u << r; \
                            } \
                        } \
                    } \
                } \
            } while (0)
            #define QSA_V2_SM_PREP(KM, S, R, X) do { \
                const bool _v = (((KM) >> (R)) & 1u) != 0u; \
                if constexpr (PIPE2) { \
                    const int _rr = (R) - row_base; \
                    const float* ex_pt = &s_slm[0] + static_cast<size_t>(sg_id ^ 1) * (2 * (BQ / 2) * SUB); \
                    const float _own = ((S) == 0) \
                        ? ((_rr == 0) ? own0_0 : (_rr == 1) ? own0_1 : (_rr == 2) ? own0_2 : own0_3) \
                        : ((_rr == 0) ? own1_0 : (_rr == 1) ? own1_1 : (_rr == 2) ? own1_2 : own1_3); \
                    const float _pt = ex_pt[((S) * (BQ / 2) + _rr) * SUB + lane]; \
                    (X) = _v ? ((_own + _pt) * scale) : -1e38f; \
                } else { \
                    const int _i = (R) * BK + (S) * SUB + lane; \
                    (X) = _v ? ((sp0[_i] + sp1[_i]) * scale) : -1e38f; \
                } \
            } while (0)
            #define QSA_V2_SM_UPD(R, X, MS, SE, AH) do { \
                const float tmax_ = sycl::reduce_over_group(sg, (X), sycl::maximum<float>()); \
                const float nm_ = (tmax_ > (MS)) ? tmax_ : (MS); \
                const float a_ = (tmax_ > (MS)) ? sycl::exp2(((MS) - tmax_) * 1.4426950408889634f) : 1.0f; \
                (MS) = nm_; \
                (SE) *= a_; \
                if (lane == 0) (AH)[(R)] = a_; \
            } while (0)
            #define QSA_V2_SM_EXP(KM, R, X, MS, SE, PH) do { \
                const bool _v = (((KM) >> (R)) & 1u) != 0u; \
                const float e_ = _v ? sycl::exp2(((X) - (MS)) * 1.4426950408889634f) : 0.0f; \
                const float tsum_ = sycl::reduce_over_group(sg, e_, sycl::plus<float>()); \
                (SE) += tsum_; \
                (PH)[(R) * SUB + lane] = static_cast<hf>(e_); \
            } while (0)
            #define QSA_V2_SM_SUB(S, KM, X0, X1, X2, X3) do { \
                hf* p_h = &p_slm[0] + static_cast<size_t>(S) * (GQA * BQ * SUB) \
                                       + static_cast<size_t>(gqa_h) * (BQ * SUB); \
                float* a_h = &alpha_slm[0] + static_cast<size_t>(S) * (GQA * BQ) \
                                           + static_cast<size_t>(gqa_h) * BQ; \
                if (any_inc != 0) { \
                    QSA_V2_SM_UPD(row_base + 0, X0, ms0, se0, a_h); \
                    QSA_V2_SM_UPD(row_base + 1, X1, ms1, se1, a_h); \
                    QSA_V2_SM_UPD(row_base + 2, X2, ms2, se2, a_h); \
                    QSA_V2_SM_UPD(row_base + 3, X3, ms3, se3, a_h); \
                } else if (lane == 0) { \
                    a_h[row_base + 0] = 1.0f; a_h[row_base + 1] = 1.0f; \
                    a_h[row_base + 2] = 1.0f; a_h[row_base + 3] = 1.0f; \
                } \
                QSA_V2_SM_EXP(KM, row_base + 0, X0, ms0, se0, p_h); \
                QSA_V2_SM_EXP(KM, row_base + 1, X1, ms1, se1, p_h); \
                QSA_V2_SM_EXP(KM, row_base + 2, X2, ms2, se2, p_h); \
                QSA_V2_SM_EXP(KM, row_base + 3, X3, ms3, se3, p_h); \
            } while (0)
            {
                const float* sp0 = s_sg;
                const float* sp1 = &s_slm[0] + static_cast<size_t>(sg_id ^ 1) * (BQ * BK);
                uint32_t km0, km1;
                QSA_V2_LOAD_KMASK(0, km0);
                QSA_V2_LOAD_KMASK(1, km1);
                float x00, x01, x02, x03, x10, x11, x12, x13;
                QSA_V2_SM_PREP(km0, 0, row_base + 0, x00);
                QSA_V2_SM_PREP(km0, 0, row_base + 1, x01);
                QSA_V2_SM_PREP(km0, 0, row_base + 2, x02);
                QSA_V2_SM_PREP(km0, 0, row_base + 3, x03);
                QSA_V2_SM_PREP(km1, 1, row_base + 0, x10);
                QSA_V2_SM_PREP(km1, 1, row_base + 1, x11);
                QSA_V2_SM_PREP(km1, 1, row_base + 2, x12);
                QSA_V2_SM_PREP(km1, 1, row_base + 3, x13);
                const bool inc = (x00 > ms0) || (x01 > ms1) || (x02 > ms2) || (x03 > ms3)
                              || (x10 > ms0) || (x11 > ms1) || (x12 > ms2) || (x13 > ms3);
                const int any_inc = sycl::reduce_over_group(sg, inc ? 1 : 0, sycl::maximum<int>());
                QSA_V2_SM_SUB(0, km0, x00, x01, x02, x03);
                QSA_V2_SM_SUB(1, km1, x10, x11, x12, x13);
            }
            #undef QSA_V2_SM_SUB
            #undef QSA_V2_SM_EXP
            #undef QSA_V2_SM_UPD
            #undef QSA_V2_SM_PREP
            #undef QSA_V2_LOAD_KMASK
            if constexpr ((PROBE & 8) == 0) it.barrier(sycl::access::fence_space::local_space);

            const size_t vbase_halfs = DBLV
                ? static_cast<size_t>(tile_idx & 1) * BK * KV_STRIDE : 0;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const float* a_h = &alpha_slm[0] + static_cast<size_t>(sub) * (GQA * BQ)
                                                 + static_cast<size_t>(gqa_h) * BQ;
                bool need_scale = false;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) need_scale = need_scale || (a_h[r] != 1.0f);
                if (need_scale) {
                    #define QSA_V2_SCALE(O) do { \
                        int e = 0; \
                        jm::joint_matrix_apply(sg, O, [&](float& x) { x *= a_h[e++]; }); \
                    } while (0)
                    QSA_V2_SCALE(o0); QSA_V2_SCALE(o1); QSA_V2_SCALE(o2); QSA_V2_SCALE(o3);
                    QSA_V2_SCALE(o4); QSA_V2_SCALE(o5); QSA_V2_SCALE(o6); QSA_V2_SCALE(o7);
                    #undef QSA_V2_SCALE
                }
                MatA pa;
                jm::joint_matrix_load(sg, pa,
                    p_mp + static_cast<size_t>(sub) * (GQA * BQ * SUB)
                         + static_cast<size_t>(gqa_h) * (BQ * SUB), SUB);
                #pragma unroll 1
                for (int j = 0; j < D_SLICE / 16; ++j) {
                    MatBRow vb;
                    jm::joint_matrix_load(sg, vb,
                        v_mp + vbase_halfs + static_cast<size_t>(sub * SUB) * KV_STRIDE
                            + d_half + j * 16, KV_STRIDE);
                    switch (j) {
                        case 0: jm::joint_matrix_mad(sg, o0, pa, vb, o0); break;
                        case 1: jm::joint_matrix_mad(sg, o1, pa, vb, o1); break;
                        case 2: jm::joint_matrix_mad(sg, o2, pa, vb, o2); break;
                        case 3: jm::joint_matrix_mad(sg, o3, pa, vb, o3); break;
                        case 4: jm::joint_matrix_mad(sg, o4, pa, vb, o4); break;
                        case 5: jm::joint_matrix_mad(sg, o5, pa, vb, o5); break;
                        case 6: jm::joint_matrix_mad(sg, o6, pa, vb, o6); break;
                        default: jm::joint_matrix_mad(sg, o7, pa, vb, o7); break;
                    }
                }
            }
            if constexpr (!DBLV) {
            if constexpr ((PROBE & 8) == 0) it.barrier(sycl::access::fence_space::local_space);
            if constexpr ((PROBE & 4) == 0) {
            if (tile_idx + 1 < n_tiles) {
                QSA_V2_STAGE_V(tile_idx + 1, 0);
            }
            }
            }
        }
        #undef QSA_V2_STAGE_K
        #undef QSA_V2_STAGE_V
        #undef QSA_V2_ST_K
        #undef QSA_V2_ST_V
        #undef QSA_V2_LD_K
        #undef QSA_V2_LD_V
        #undef QSA_V2_TOK

        if (lane == 0) {
            float* inv = &inv_slm[0] + static_cast<size_t>(gqa_h) * BQ + row_base;
            inv[0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv[1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv[2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv[3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[0] + static_cast<size_t>(gqa_h) * BQ;
        #define QSA_V2_STORE(J, O) do { \
            int e = 0; \
            jm::joint_matrix_apply(sg, O, [&](float& x) { x *= inv_h[e++]; }); \
            const int dglob = d_half + (J) * 16; \
            if (m0 + BQ <= M) { \
                jm::joint_matrix_store( \
                    sg, O, \
                    sycl::address_space_cast<sycl::access::address_space::global_space, \
                                             sycl::access::decorated::no>( \
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + dglob), \
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major); \
            } else { \
                jm::joint_matrix_store(sg, O, s_sg_mp, BK, jm::layout::row_major); \
                sycl::group_barrier(sg); \
                for (int r = 0; r < BQ; ++r) { \
                    if (m0 + r < M) { \
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + dglob + lane] = \
                            s_sg[r * BK + lane]; \
                    } \
                } \
                sycl::group_barrier(sg); \
            } \
        } while (0)
        QSA_V2_STORE(0, o0); QSA_V2_STORE(1, o1); QSA_V2_STORE(2, o2); QSA_V2_STORE(3, o3);
        QSA_V2_STORE(4, o4); QSA_V2_STORE(5, o5); QSA_V2_STORE(6, o6); QSA_V2_STORE(7, o7);
        #undef QSA_V2_STORE
    }
};
}

namespace {

constexpr int kHD = 256;
constexpr int kPool = 4;
constexpr int kTopPool = 512;
constexpr int kH = 8;
constexpr int kKV = 1;
constexpr int kUnionCap = qsa_tile8_union_cap(kTopPool);

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
};

template <class T>
struct Dev {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    Dev(sycl::queue& qq, size_t nn) : q(&qq), n(nn) {
        p = sycl::malloc_device<T>(nn ? nn : 1, qq);
        if (!p) throw std::runtime_error("malloc_device failed");
    }
    ~Dev() { if (p) sycl::free(p, *q); }
    Dev(Dev&& o) noexcept : q(o.q), p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) sycl::free(p, *q);
            q = o.q; p = o.p; n = o.n; o.p = nullptr; o.n = 0;
        }
        return *this;
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) {
        q->memcpy(p, h.data(), h.size() * sizeof(T));
        q->wait_and_throw();
    }
    std::vector<T> down(size_t cnt) const {
        std::vector<T> h(cnt);
        q->memcpy(h.data(), p, cnt * sizeof(T));
        q->wait_and_throw();
        return h;
    }
};

struct Bufs {
    Dev<int8_t> kq8, vq8;
    Dev<sycl::half> ksc, vsc;
    Dev<uint8_t> v4;
    Dev<uint16_t> ksink, vsink;
    Dev<float> Q, out;
    Dev<int32_t> tb, ug, uc;
    Dev<uint8_t> um;
    int M;
    Bufs(sycl::queue& q, int M_, int max_seq) : M(M_) {
        const size_t n = static_cast<size_t>(max_seq) * kKV * kHD;
        const size_t nsc = static_cast<size_t>(max_seq) * kKV * (kHD / 32);
        kq8 = Dev<int8_t>(q, n);
        vq8 = Dev<int8_t>(q, n);
        ksc = Dev<sycl::half>(q, nsc);
        vsc = Dev<sycl::half>(q, nsc);
        v4 = Dev<uint8_t>(q, n / 2);
        ksink = Dev<uint16_t>(q, b70_kv_sink_elems(1, kKV));
        vsink = Dev<uint16_t>(q, b70_kv_sink_elems(1, kKV));
        Q = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        out = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        tb = Dev<int32_t>(q, static_cast<size_t>(M) * kTopPool);
        ug = Dev<int32_t>(q, static_cast<size_t>((M + 7) / 8) * kUnionCap);
        um = Dev<uint8_t>(q, static_cast<size_t>((M + 7) / 8) * kUnionCap);
        uc = Dev<int32_t>(q, static_cast<size_t>((M + 7) / 8));
    }
};

void fill_static(sycl::queue& q, Bufs& b, int max_seq) {
    const size_t n = static_cast<size_t>(max_seq) * kKV * kHD;
    const size_t nsc = static_cast<size_t>(max_seq) * kKV * (kHD / 32);
    Rng rng(0x15720261222ULL);
    std::vector<int8_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<int8_t>(rng.u32() & 0xFF);
    q.memcpy(b.kq8.p, h.data(), n);
    q.memcpy(b.vq8.p, h.data(), n);
    std::vector<uint8_t> h4(n / 2);
    for (size_t i = 0; i < n / 2; ++i) h4[i] = static_cast<uint8_t>(rng.u32() & 0xFF);
    q.memcpy(b.v4.p, h4.data(), n / 2);
    std::vector<sycl::half> hs(nsc);
    for (size_t i = 0; i < nsc; ++i)
        hs[i] = static_cast<sycl::half>(0.02f + 0.04f * ((rng.u32() & 0xFFFF) / 65535.0f));
    q.memcpy(b.ksc.p, hs.data(), nsc * sizeof(sycl::half));
    for (size_t i = 0; i < nsc; ++i)
        hs[i] = static_cast<sycl::half>(0.02f + 0.04f * ((rng.u32() & 0xFFFF) / 65535.0f));
    q.memcpy(b.vsc.p, hs.data(), nsc * sizeof(sycl::half));
    std::vector<float> hq(static_cast<size_t>(b.M) * kH * kHD);
    for (auto& x : hq) x = ((rng.u32() & 0xFFFF) / 32767.5f) - 1.0f;
    q.memcpy(b.Q.p, hq.data(), hq.size() * sizeof(float));
    const size_t ns = b70_kv_sink_elems(1, kKV);
    std::vector<uint16_t> hsink(ns);
    for (auto& x : hsink) x = b70_kv_f32_to_bf16(0.25f * (((rng.u32() & 0xFFFF) / 32767.5f) - 1.0f));
    q.memcpy(b.ksink.p, hsink.data(), ns * sizeof(uint16_t));
    for (auto& x : hsink) x = b70_kv_f32_to_bf16(0.25f * (((rng.u32() & 0xFFFF) / 32767.5f) - 1.0f));
    q.memcpy(b.vsink.p, hsink.data(), ns * sizeof(uint16_t));
    q.wait_and_throw();
}

void fill_top_blocks(sycl::queue& q, Bufs& b, int pos0, bool shared, uint64_t seed) {
    Rng rng(seed);
    std::vector<int32_t> htb(static_cast<size_t>(b.M) * kTopPool);
    auto pick = [&](int nv) {
        std::vector<int32_t> table;
        table.reserve(kTopPool * 2);
        std::vector<int32_t> out;
        out.reserve(kTopPool);
        const int mask = 2047;
        table.assign(2048, -1);
        while (static_cast<int>(out.size()) < kTopPool) {
            int g = static_cast<int>(rng.u32() % static_cast<uint32_t>(nv));
            int h = g & mask;
            bool dup = false;
            while (table[h] != -1) {
                if (table[h] == g) { dup = true; break; }
                h = (h + 1) & mask;
            }
            if (dup) continue;
            table[h] = g;
            out.push_back(g);
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    std::vector<int32_t> common;
    for (int m = 0; m < b.M; ++m) {
        const int nv = (pos0 + m + 1) / kPool;
        if (shared && m == 0) common = pick(nv);
        const auto sel = shared ? common : pick(nv);
        std::copy(sel.begin(), sel.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
        if (shared) {
            // Keep rows valid: all selected blocks are < nv at m=0, and nv grows with m.
        }
    }
    q.memcpy(b.tb.p, htb.data(), htb.size() * sizeof(int32_t));
    q.wait_and_throw();
}

template <int KVV>
const int8_t* vptr(const Bufs& b) {
    if constexpr (KVV == B70_KV_Q4) return reinterpret_cast<const int8_t*>(b.v4.p);
    else return b.vq8.p;
}

template <int KVV>
const uint16_t* ksink_ptr(const Bufs& b) {
    return KVV == B70_KV_Q4 ? b.ksink.p : nullptr;
}
template <int KVV>
const uint16_t* vsink_ptr(const Bufs& b) {
    return KVV == B70_KV_Q4 ? b.vsink.p : nullptr;
}

template <int KVV>
sycl::event submit_v1(sycl::queue& q, const Bufs& b, int pos0, float scale) {
    using KType = QsaSparseAttn256XmxQ8Kernel<256, false, KVV>;
    const int n_qt = (b.M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_qt) * kKV;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> q_stage(KType::NSG * KType::BQ * 16, h);
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(sycl::nd_range<1>(total_wg * 256u, 256u),
                       KType{b.Q.p, b.kq8.p, b.ksc.p, vptr<KVV>(b), b.vsc.p,
                             b.ug.p, b.um.p, b.uc.p, b.out.p,
                             b.M, pos0, kH, kKV, kUnionCap, scale,
                             ksink_ptr<KVV>(b), vsink_ptr<KVV>(b),
                             nullptr, nullptr, 1,
                             q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

template <int KVV>
sycl::event submit_v2_prod(sycl::queue& q, const Bufs& b, int pos0, float scale) {
    using KType = QsaSparseAttn256XmxQ8V2Kernel<256, KVV>;
    const int n_qt = (b.M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_qt) * kKV;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(2 * KType::GQA * KType::BQ * KType::SUB, h);
        sycl::local_accessor<float, 1> alpha_slm(2 * KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(sycl::nd_range<1>(total_wg * 256u, 256u),
                       KType{b.Q.p, b.kq8.p, b.ksc.p, vptr<KVV>(b), b.vsc.p,
                             b.ug.p, b.um.p, b.uc.p, b.out.p,
                             b.M, pos0, kH, kKV, kUnionCap, scale,
                             ksink_ptr<KVV>(b), vsink_ptr<KVV>(b),
                             k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

template <int KVV, int PROBE = 0>
sycl::event submit_probe(sycl::queue& q, const Bufs& b, int pos0, float scale) {
    using KType = QsaPrefillProbeKernel<256, KVV, PROBE>;
    constexpr bool PIPE2 = (PROBE & 64) != 0;
    constexpr bool DBLV = (PROBE & (64 | 128)) != 0;
    const int n_qt = (b.M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_qt) * kKV;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm((DBLV ? 2 : 1) * KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(PIPE2 ? KType::NSG * 2 * (KType::BQ / 2) * KType::SUB
                                                    : KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(2 * KType::GQA * KType::BQ * KType::SUB, h);
        sycl::local_accessor<float, 1> alpha_slm(2 * KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(sycl::nd_range<1>(total_wg * 256u, 256u),
                       KType{b.Q.p, b.kq8.p, b.ksc.p, vptr<KVV>(b), b.vsc.p,
                             b.ug.p, b.um.p, b.uc.p, b.out.p,
                             b.M, pos0, kH, kKV, kUnionCap, scale,
                             ksink_ptr<KVV>(b), vsink_ptr<KVV>(b),
                             k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

double ev_us(const sycl::event& e) {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(b - a) * 1e-3;
}

template <class F>
double bench_us(sycl::queue& qp, F&& fn, int iters, int warm = 3) {
    for (int i = 0; i < warm; ++i) fn(qp);
    qp.wait_and_throw();
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        sycl::event e = fn(qp);
        e.wait();
        total += ev_us(e);
    }
    return total / iters;
}

template <class F>
double wall_us(sycl::queue& q, F&& fn, int iters, int warm = 3) {
    for (int i = 0; i < warm; ++i) fn();
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

template <class K>
void print_kernel_props(sycl::queue& q, const char* label) {
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context());
        auto id = sycl::get_kernel_id<K>();
        if (!kb.has_kernel(id)) {
            std::printf("kernel-prop %-26s not in kernel bundle\n", label);
            return;
        }
        sycl::kernel k = kb.get_kernel(id);
        auto kh = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
        ze_kernel_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(reinterpret_cast<ze_kernel_handle_t>(kh), &p) != ZE_RESULT_SUCCESS) {
            std::printf("kernel-prop %-26s zeKernelGetProperties failed\n", label);
            return;
        }
        std::printf("kernel-prop %-26s local_mem=%u B private=%u B spill=%u B\n", label,
                    p.localMemSize, p.privateMemSize, p.spillMemSize);
    } catch (const std::exception& e) {
        std::printf("kernel-prop %-26s unavailable (%s)\n", label, e.what());
    }
}

void device_props(sycl::queue& q) {
    auto dev = q.get_device();
    std::printf("device %s | compute_units=%zu local_mem=%zu WGmax=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                static_cast<size_t>(dev.get_info<sycl::info::device::max_compute_units>()),
                static_cast<size_t>(dev.get_info<sycl::info::device::local_mem_size>()),
                static_cast<size_t>(dev.get_info<sycl::info::device::max_work_group_size>()));
    try {
        auto dh = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        ze_device_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (zeDeviceGetProperties(reinterpret_cast<ze_device_handle_t>(dh), &p) == ZE_RESULT_SUCCESS)
            std::printf("device-props core_clock=%u MHz eu_simd=%u threads_per_EU=%u EUs/subslice=%u subslices/slice=%u slices=%u\n",
                        p.coreClockRate, p.physicalEUSimdWidth, p.numThreadsPerEU,
                        p.numEUsPerSubslice, p.numSubslicesPerSlice, p.numSlices);
    } catch (...) {}
    std::printf("slm-source V1=%d B V2=%d B\n",
                4096 + 8448 + 8448 + 8192 + 2048 + 256 + 256,
                16896 + 16896 + 16384 + 4096 + 512 + 256);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& c) {
    return a.size() == c.size() && std::memcmp(a.data(), c.data(), a.size() * sizeof(float)) == 0;
}

bool gate(sycl::queue& q) {
    constexpr int M = 2048;
    constexpr int pos0 = 60000;
    const int max_seq = pos0 + M + 8;
    Bufs b(q, M, max_seq);
    fill_static(q, b, max_seq);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    int fail = 0;
    for (bool q4v : {false, true}) {
        for (bool shared : {true, false}) {
            fill_top_blocks(q, b, pos0, shared, 0x1570000ULL + (q4v ? 2 : 0) + (shared ? 1 : 0));
            launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            q.wait_and_throw();
            std::vector<float> o1, o2, o3, o4, o5, o6;
            auto run = [&](auto fn) {
                fn();
                q.wait_and_throw();
                std::vector<float> h(static_cast<size_t>(M) * kH * kHD);
                q.memcpy(h.data(), b.out.p, h.size() * sizeof(float));
                q.wait_and_throw();
                return h;
            };
            if (q4v) {
                o1 = run([&] { submit_v1<B70_KV_Q4>(q, b, pos0, scale); });
                o2 = run([&] { submit_v2_prod<B70_KV_Q4>(q, b, pos0, scale); });
                o3 = run([&] { submit_v2_prod<B70_KV_Q4>(q, b, pos0, scale); });
                o4 = run([&] { submit_probe<B70_KV_Q4, 0>(q, b, pos0, scale); });
                o5 = run([&] { submit_probe<B70_KV_Q4, 64>(q, b, pos0, scale); });
                o6 = run([&] { submit_probe<B70_KV_Q4, 128>(q, b, pos0, scale); });
            } else {
                o1 = run([&] { submit_v1<B70_KV_Q8>(q, b, pos0, scale); });
                o2 = run([&] { submit_v2_prod<B70_KV_Q8>(q, b, pos0, scale); });
                o3 = run([&] { submit_v2_prod<B70_KV_Q8>(q, b, pos0, scale); });
                o4 = run([&] { submit_probe<B70_KV_Q8, 0>(q, b, pos0, scale); });
                o5 = run([&] { submit_probe<B70_KV_Q8, 64>(q, b, pos0, scale); });
                o6 = run([&] { submit_probe<B70_KV_Q8, 128>(q, b, pos0, scale); });
            }
            bool finite = true, nonzero = false;
            for (float x : o2) {
                if (!std::isfinite(x)) finite = false;
                if (x != 0.0f) nonzero = true;
            }
            const bool eq12 = same_bits(o1, o2);
            const bool det = same_bits(o2, o3);
            const bool eqprobe = same_bits(o2, o4);
            const bool eqpipe = same_bits(o2, o5);
            const bool eqdblv = same_bits(o2, o6);
            std::printf("GATE %-4s %-6s M=%d pos0=%d V1==V2=%d V2==probe=%d V2==pipe=%d V2==dblv=%d det=%d finite=%d nonzero=%d => %s\n",
                        q4v ? "q4v" : "q8_0", shared ? "shared" : "random", M, pos0,
                        eq12, eqprobe, eqpipe, eqdblv, det, finite, nonzero,
                        (eq12 && eqprobe && eqpipe && eqdblv && det && finite && nonzero) ? "PASS" : "FAIL");
            if (!eq12 || !eqprobe || !eqpipe || !eqdblv || !det || !finite || !nonzero) ++fail;
            if (!eq12) {
                double max_abs = 0.0;
                size_t ndiff = 0;
                for (size_t i = 0; i < o1.size(); ++i) {
                    if (std::memcmp(&o1[i], &o2[i], 4) != 0) ++ndiff;
                    max_abs = std::max(max_abs, std::fabs(double(o1[i]) - double(o2[i])));
                }
                std::printf("  parity diff ndiff=%zu max_abs=%.3e\n", ndiff, max_abs);
            }
        }
    }
    return fail == 0;
}

bool bench(sycl::queue& q, int iters) {
    sycl::queue qp(q.get_context(), q.get_device(),
                   sycl::property_list{sycl::property::queue::in_order{},
                                       sycl::property::queue::enable_profiling{}});
    device_props(q);
    print_kernel_props<QsaSparseAttn256XmxQ8Kernel<256, false, B70_KV_Q8>>(q, "V1 q8_0");
    print_kernel_props<QsaSparseAttn256XmxQ8V2Kernel<256, B70_KV_Q8>>(q, "V2 q8_0");
    print_kernel_props<QsaSparseAttn256XmxQ8V2Kernel<256, B70_KV_Q4>>(q, "V2 q4v");
    print_kernel_props<QsaPrefillProbeKernel<256, B70_KV_Q8, 1>>(q, "probe q8_0 no-gload");
    print_kernel_props<QsaPrefillProbeKernel<256, B70_KV_Q8, 8>>(q, "probe q8_0 no-bar");
    print_kernel_props<QsaPrefillProbeKernel<256, B70_KV_Q8, 64>>(q, "probe q8_0 pipe2");
    print_kernel_props<QsaPrefillProbeKernel<256, B70_KV_Q8, 128>>(q, "probe q8_0 dblv");

    constexpr int M = 2048;
    const int max_pos = 412000;
    Bufs b(q, M, max_pos + M + 8);
    fill_static(q, b, max_pos + M + 8);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));

    std::printf("bench V1/V2 q8_0 M=%d n_top_pool=%d kpool=%d iters=%d (event-profiled kernel us; full=unprofiled union+kernel us)\n",
                M, kTopPool, kPool, iters);
    std::printf("%-7s %-6s %6s %7s %8s %8s %7s %8s %8s %8s %8s %8s %7s %8s %7s %8s %8s %7s\n",
                "pos0", "topk", "union", "u_us", "V1_k", "V2_k", "V2/V1", "noLD", "noStage",
                "noV", "noBar", "pipe2", "P2/V2", "dblv", "D/V2", "fullV1", "fullV2", "fullD%");
    for (int pos0 : {60000, 190000, 412000}) {
        for (bool shared : {true, false}) {
            fill_top_blocks(q, b, pos0, shared, 0x7000ULL + pos0 + (shared ? 1 : 0));
            launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            q.wait_and_throw();
            const auto ucnt = b.uc.down(1);
            const double u_us = wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            }, iters, 1);
            const int ni = std::max(3, iters / 2);
            const double v1 = bench_us(qp, [&](sycl::queue& qq) { return submit_v1<B70_KV_Q8>(qq, b, pos0, scale); }, ni);
            const double v2 = bench_us(qp, [&](sycl::queue& qq) { return submit_v2_prod<B70_KV_Q8>(qq, b, pos0, scale); }, ni);
            const double nold = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 1>(qq, b, pos0, scale); }, ni);
            const double nostage = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 2 | 4>(qq, b, pos0, scale); }, ni);
            const double nov = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 4>(qq, b, pos0, scale); }, ni);
            const double nobar = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 8>(qq, b, pos0, scale); }, ni);
            const double pipe2 = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 64>(qq, b, pos0, scale); }, ni);
            const double dblv = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q8, 128>(qq, b, pos0, scale); }, ni);
            const double full_v1 = wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                (void)submit_v1<B70_KV_Q8>(q, b, pos0, scale);
            }, ni, 1);
            const double full_v2 = wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                (void)submit_v2_prod<B70_KV_Q8>(q, b, pos0, scale);
            }, ni, 1);
            std::printf("%-7d %-6s %6d %7.1f %8.1f %8.1f %7.3f %8.1f %8.1f %8.1f %8.1f %8.1f %7.3f %8.1f %7.3f %8.1f %8.1f %+6.2f%%\n",
                        pos0, shared ? "shared" : "random", ucnt[0], u_us, v1, v2, v2 / v1,
                        nold, nostage, nov, nobar, pipe2, pipe2 / v2, dblv, dblv / v2,
                        full_v1, full_v2, 100.0 * (full_v2 - full_v1) / full_v1);
            std::fflush(stdout);
        }
    }

    std::printf("bench V1/V2 q4v M=%d iters=%d\n", M, iters);
    std::printf("%-7s %-6s %6s %8s %8s %7s %8s %7s %8s %7s %8s %8s %7s\n",
                "pos0", "topk", "union", "V1_k", "V2_k", "V2/V1", "pipe2", "P2/V2", "dblv", "D/V2",
                "fullV1", "fullV2", "fullD%");
    for (int pos0 : {60000, 412000}) {
        for (bool shared : {true, false}) {
            fill_top_blocks(q, b, pos0, shared, 0x9000ULL + pos0 + (shared ? 1 : 0));
            launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            q.wait_and_throw();
            const auto ucnt = b.uc.down(1);
            const int ni = std::max(3, iters / 2);
            const double v1 = bench_us(qp, [&](sycl::queue& qq) { return submit_v1<B70_KV_Q4>(qq, b, pos0, scale); }, ni);
            const double v2 = bench_us(qp, [&](sycl::queue& qq) { return submit_v2_prod<B70_KV_Q4>(qq, b, pos0, scale); }, ni);
            const double p2 = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q4, 64>(qq, b, pos0, scale); }, ni);
            const double d2 = bench_us(qp, [&](sycl::queue& qq) { return submit_probe<B70_KV_Q4, 128>(qq, b, pos0, scale); }, ni);
            const double full_v1 = wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                (void)submit_v1<B70_KV_Q4>(q, b, pos0, scale);
            }, ni, 1);
            const double full_v2 = wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                (void)submit_v2_prod<B70_KV_Q4>(q, b, pos0, scale);
            }, ni, 1);
            std::printf("%-7d %-6s %6d %8.1f %8.1f %7.3f %8.1f %7.3f %8.1f %7.3f %8.1f %8.1f %+6.2f%%\n",
                        pos0, shared ? "shared" : "random", ucnt[0], v1, v2, v2 / v1,
                        p2, p2 / v2, d2, d2 / v2, full_v1, full_v2,
                        100.0 * (full_v2 - full_v1) / full_v1);
            std::fflush(stdout);
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "bench";
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    sycl::queue q(gpus[0], sycl::property_list{sycl::property::queue::in_order{}});
    if (what == "gate") {
        const bool ok = gate(q);
        std::printf("GATE %s => %s\n", ok ? "ALL" : "SOME", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 6;
    return bench(q, iters > 0 ? iters : 6) ? 0 : 2;
}
