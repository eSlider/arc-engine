#pragma once
// shared/xe2_qsa_v2_kernels.hpp — QSA sparse attention prefill V2 (B70_QSA_ATTN_XMX_V2).
//
// Precision-preserving BK=32 kernel: fused score pass for both 16-key halves in
// one K-load sweep, two sequential V1-order online-softmax / PV sub-tiles (per-16-key
// max, FP32 score handoff, identical FP16 P quantization and PV accumulation order),
// single K/V SLM buffers, 3 WG barriers per 32 keys, and skip-max on tiles that do
// not raise the running max. Outputs are bit-identical to
// QsaSparseAttn256XmxQ8Kernel (max_abs_vs_V1 = 0).
// Tested on Q8_0 KV, M >= 32 prefill, 256 GRF (0 spill / 0 private / 0 scratch).
// Disabled by default; B70_QSA_ATTN_XMX_V2=1 enables this path.

namespace b70 {

// ---------------------------------------------------------------------------
// V2: BK=32 fused score pass (both 16-key halves in one K-load sweep) with
// two sequential V1-order online-softmax / PV sub-tiles (per-16-key max and
// FP16 P quantization identical to V1), single K/V SLM buffers, 3 WG
// barriers per 32 keys. Skip-max avoids the max reductions on tiles that do
// not raise the running max. Keeps V1's per-tile sum reduction, so the
// output is bit-identical to V1.
// ---------------------------------------------------------------------------
template <int GRF, int KVV = B70_KV_Q8>
struct QsaSparseAttn256XmxQ8V2Kernel {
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
            const size_t _row = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_dim) \
                              + static_cast<size_t>(kvh) * HD + d8; \
            (QKV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                  sycl::access::decorated::no>(k_q8 + _row)); \
            const size_t _soff = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_blks) \
                               + static_cast<size_t>(kvh) * (HD >> 5) + blk; \
            (KSV) = static_cast<float>(k_sc[_soff]); \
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
        } while (0)
        #define QSA_V2_ST_V(KEY, TOKV, QVV, VSV) do { \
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
            hf* vd = &v_slm[0] + static_cast<size_t>(KEY) * KV_STRIDE + d8; \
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
        #define QSA_V2_STAGE_V(TILE) do { \
            int tk0, tk1, tk2, tk3; \
            i8x8 qv0, qv1, qv2, qv3; \
            float vs0, vs1, vs2, vs3; \
            QSA_V2_TOK(TILE, key0, tk0); \
            QSA_V2_TOK(TILE, key0 + 8, tk1); \
            QSA_V2_TOK(TILE, key0 + 16, tk2); \
            QSA_V2_TOK(TILE, key0 + 24, tk3); \
            QSA_V2_LD_V(tk0, qv0, vs0); QSA_V2_LD_V(tk1, qv1, vs1); \
            QSA_V2_LD_V(tk2, qv2, vs2); QSA_V2_LD_V(tk3, qv3, vs3); \
            QSA_V2_ST_V(key0, tk0, qv0, vs0); QSA_V2_ST_V(key0 + 8, tk1, qv1, vs1); \
            QSA_V2_ST_V(key0 + 16, tk2, qv2, vs2); QSA_V2_ST_V(key0 + 24, tk3, qv3, vs3); \
        } while (0)

        it.barrier(sycl::access::fence_space::local_space);
        if (n_tiles > 0) {
            QSA_V2_STAGE_K(0);
            QSA_V2_STAGE_V(0);
            it.barrier(sycl::access::fence_space::local_space);
        }

        for (int tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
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
            jm::joint_matrix_store(sg, sc0, s_sg_mp, BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            if (tile_idx + 1 < n_tiles) {
                QSA_V2_STAGE_K(tile_idx + 1);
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
                const int _i = (R) * BK + (S) * SUB + lane; \
                const bool _v = (((KM) >> (R)) & 1u) != 0u; \
                (X) = _v ? ((sp0[_i] + sp1[_i]) * scale) : -1e38f; \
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
            it.barrier(sycl::access::fence_space::local_space);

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
                        v_mp + static_cast<size_t>(sub * SUB) * KV_STRIDE + d_half + j * 16, KV_STRIDE);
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
            it.barrier(sycl::access::fence_space::local_space);
            if (tile_idx + 1 < n_tiles) {
                QSA_V2_STAGE_V(tile_idx + 1);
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

// ---------------------------------------------------------------------------
// Decode/verify split-K K/V staging pipeline (B70_QSA_ATTN_DECODE_PIPE, 256 GRF).
//
// Same BK=16 tile grid, split boundaries and online-softmax arithmetic as
// QsaSparseAttn256XmxQ8Kernel<256, true>, so the partial (O, max, sum) and
// reduced output are bit-identical to the V1 decode XMX kernel. Staging is
// pipelined like llama.cpp #34832: the next tile's K and V are prefetched into
// registers before the QK DPAS and committed after the score barrier (K over
// the finished current tile, V into the alternate double buffer); current PV
// reads the current V buffer, so the trailing PV barrier is gone. Two WG
// barriers per tile instead of four; SLM 39.75 KiB/WG, 0 B spill, 256 GRF.
// Disabled by default; B70_QSA_ATTN_DECODE_PIPE=1 enables this path.
// ---------------------------------------------------------------------------
template <int GRF, int KVV = B70_KV_Q8>
struct QsaSparseAttn256XmxQ8DecodePipeKernel {
    static_assert(GRF == 256, "QSA decode pipeline kernel requires 256 GRF");
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int GQA = 8;
    static constexpr int BQ = 8;
    static constexpr int BK = 16;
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
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, union_cap, n_splits;
    float scale;
    const uint16_t* k_sink;
    const uint16_t* v_sink;
    sycl::local_accessor<sycl::half, 1> q_stage;   // NSG * BQ * 16 halfs (4 KiB)
    sycl::local_accessor<sycl::half, 1> k_slm;     // BK * KV_STRIDE halfs (8.25 KiB)
    sycl::local_accessor<sycl::half, 1> v_slm;     // 2 * BK * KV_STRIDE halfs (double buffer)
    sycl::local_accessor<float, 1> s_slm;          // NSG * BQ * BK floats (8 KiB)
    sycl::local_accessor<sycl::half, 1> p_slm;     // GQA * BQ * BK halfs (2 KiB)
    sycl::local_accessor<float, 1> alpha_slm;      // GQA * BQ floats
    sycl::local_accessor<float, 1> inv_slm;        // GQA * BQ floats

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
        const int split = wg_id % n_splits;
        const int wg_hi = wg_id / n_splits;
        const int q_tile = wg_hi / n_kv_heads;
        const int kvh = wg_hi % n_kv_heads;
        const int qh = kvh * GQA + gqa_h;
        const int m0 = q_tile * BQ;
        const int q_cnt = (m0 + BQ <= M) ? BQ : (M - m0);
        if (q_cnt <= 0) return;

        const int kv_dim = n_kv_heads * HD;
        const bool have_sink = (KVV == B70_KV_Q4) && k_sink && v_sink;
        const int kv_blks = kv_dim >> 5;
        const int n_union = union_cnt[q_tile];
        const int n_main = (n_union + 3) >> 2;
        const int pos_last = pos0 + m0 + q_cnt - 1;
        const int tail_min = ((pos0 + m0 + 1) >> 2) << 2;
        const int tail_span_raw = pos_last - tail_min + 1;
        const int tail_span = tail_span_raw > 16 ? 16 : (tail_span_raw > 0 ? tail_span_raw : 0);
        const int n_tiles = n_main + (tail_span > 0 ? 1 : 0);
        const size_t union_base = static_cast<size_t>(q_tile) * static_cast<size_t>(union_cap);
        const int tile_begin = (split * n_tiles) / n_splits;
        const int tile_end = ((split + 1) * n_tiles) / n_splits;

        auto q_stage_mp = q_stage.template get_multi_ptr<sycl::access::decorated::no>();
        auto k_mp = k_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto v_mp = v_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>()
                     + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>()
                    + static_cast<size_t>(gqa_h) * (BQ * BK);
        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);

        MatA qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
        #define QSA_PIPE_LOAD_QA(J, QA) do { \
            hf* qbuf = &q_stage[0] + static_cast<size_t>(sg_id) * (BQ * 16); \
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
                q_stage_mp + static_cast<size_t>(sg_id) * (BQ * 16), 16); \
            sycl::group_barrier(sg); \
        } while (0)
        QSA_PIPE_LOAD_QA(0, qa0); QSA_PIPE_LOAD_QA(1, qa1);
        QSA_PIPE_LOAD_QA(2, qa2); QSA_PIPE_LOAD_QA(3, qa3);
        QSA_PIPE_LOAD_QA(4, qa4); QSA_PIPE_LOAD_QA(5, qa5);
        QSA_PIPE_LOAD_QA(6, qa6); QSA_PIPE_LOAD_QA(7, qa7);
        #undef QSA_PIPE_LOAD_QA

        MatC o0, o1, o2, o3, o4, o5, o6, o7;
        jm::joint_matrix_fill(sg, o0, 0.0f); jm::joint_matrix_fill(sg, o1, 0.0f);
        jm::joint_matrix_fill(sg, o2, 0.0f); jm::joint_matrix_fill(sg, o3, 0.0f);
        jm::joint_matrix_fill(sg, o4, 0.0f); jm::joint_matrix_fill(sg, o5, 0.0f);
        jm::joint_matrix_fill(sg, o6, 0.0f); jm::joint_matrix_fill(sg, o7, 0.0f);

        const int row_base = dh * (BQ / 2);
        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;

        const int key0 = tid >> 5;          // 0..7
        const int d8 = (tid & 31) * 8;      // 0..248, step 8
        const int blk = d8 >> 5;

        #define QSA_PIPE_TOK(TILE, KEY, TOKV) do { \
            if ((TILE) >= tile_end) { \
                (TOKV) = 0; \
            } else if ((TILE) < n_main) { \
                const int _e = (TILE) * 4 + ((KEY) >> 2); \
                (TOKV) = (_e < n_union) \
                    ? (union_g[union_base + _e] * 4 + ((KEY) & 3)) : 0; \
            } else { \
                (TOKV) = ((KEY) < tail_span) ? (tail_min + (KEY)) : 0; \
            } \
        } while (0)
        #define QSA_PIPE_LD_K(TOKV, QKV, KSV) do { \
            const size_t _row = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_dim) \
                              + static_cast<size_t>(kvh) * HD + d8; \
            (QKV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                  sycl::access::decorated::no>(k_q8 + _row)); \
            const size_t _soff = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_blks) \
                               + static_cast<size_t>(kvh) * (HD >> 5) + blk; \
            (KSV) = static_cast<float>(k_sc[_soff]); \
        } while (0)
        #define QSA_PIPE_LD_V(TOKV, QVV, VSV) do { \
            const size_t _vrow_base = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_dim) \
                                    + static_cast<size_t>(kvh) * HD; \
            const size_t _vrow = _vrow_base + d8; \
            if constexpr (KVV == B70_KV_Q8) { \
                (QVV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                      sycl::access::decorated::no>(v_q8 + _vrow)); \
            } else { \
                static_assert(KVV == B70_KV_Q4, "QSA pipe XMX kernel V codec must be Q8 or Q4"); \
                const size_t _boff = ((_vrow_base + d8) >> 5) * 16u + static_cast<size_t>(d8 & 15); \
                (QVV).load(0, sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                      sycl::access::decorated::no>( \
                    reinterpret_cast<const int8_t*>(reinterpret_cast<const uint8_t*>(v_q8) + _boff))); \
            } \
            const size_t _soff = static_cast<size_t>(TOKV) * static_cast<size_t>(kv_blks) \
                               + static_cast<size_t>(kvh) * (HD >> 5) + blk; \
            (VSV) = static_cast<float>(v_sc[_soff]); \
        } while (0)
        #define QSA_PIPE_ST_K(ROW, TOKV, QKV, KSV) do { \
            const float ks_ = (KSV); \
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
                    hk0 = static_cast<hf>(static_cast<float>((QKV).s0()) * ks_); \
                    hk1 = static_cast<hf>(static_cast<float>((QKV).s1()) * ks_); \
                    hk2 = static_cast<hf>(static_cast<float>((QKV).s2()) * ks_); \
                    hk3 = static_cast<hf>(static_cast<float>((QKV).s3()) * ks_); \
                    hk4 = static_cast<hf>(static_cast<float>((QKV).s4()) * ks_); \
                    hk5 = static_cast<hf>(static_cast<float>((QKV).s5()) * ks_); \
                    hk6 = static_cast<hf>(static_cast<float>((QKV).s6()) * ks_); \
                    hk7 = static_cast<hf>(static_cast<float>((QKV).s7()) * ks_); \
                } \
            } else { \
                hk0 = static_cast<hf>(static_cast<float>((QKV).s0()) * ks_); \
                hk1 = static_cast<hf>(static_cast<float>((QKV).s1()) * ks_); \
                hk2 = static_cast<hf>(static_cast<float>((QKV).s2()) * ks_); \
                hk3 = static_cast<hf>(static_cast<float>((QKV).s3()) * ks_); \
                hk4 = static_cast<hf>(static_cast<float>((QKV).s4()) * ks_); \
                hk5 = static_cast<hf>(static_cast<float>((QKV).s5()) * ks_); \
                hk6 = static_cast<hf>(static_cast<float>((QKV).s6()) * ks_); \
                hk7 = static_cast<hf>(static_cast<float>((QKV).s7()) * ks_); \
            } \
            hf* kd = &k_slm[0] + static_cast<size_t>(ROW) * KV_STRIDE + d8; \
            const auto kd_lp = sycl::address_space_cast<sycl::access::address_space::local_space, \
                                                         sycl::access::decorated::no>(kd); \
            sycl::half4(hk0, hk1, hk2, hk3).store(0, kd_lp); \
            sycl::half4(hk4, hk5, hk6, hk7).store(1, kd_lp); \
        } while (0)
        #define QSA_PIPE_ST_V(ROW, TOKV, QVV, VSV) do { \
            const float vs_ = (VSV); \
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
                    const int sh_ = (d8 & 16) ? 4 : 0; \
                    hv0 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s0()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv1 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s1()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv2 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s2()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv3 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s3()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv4 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s4()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv5 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s5()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv6 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s6()) >> sh_) & 0x0Fu) - 8) * vs_); \
                    hv7 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s7()) >> sh_) & 0x0Fu) - 8) * vs_); \
                } \
            } else if constexpr (KVV == B70_KV_Q8) { \
                hv0 = static_cast<hf>(static_cast<float>((QVV).s0()) * vs_); \
                hv1 = static_cast<hf>(static_cast<float>((QVV).s1()) * vs_); \
                hv2 = static_cast<hf>(static_cast<float>((QVV).s2()) * vs_); \
                hv3 = static_cast<hf>(static_cast<float>((QVV).s3()) * vs_); \
                hv4 = static_cast<hf>(static_cast<float>((QVV).s4()) * vs_); \
                hv5 = static_cast<hf>(static_cast<float>((QVV).s5()) * vs_); \
                hv6 = static_cast<hf>(static_cast<float>((QVV).s6()) * vs_); \
                hv7 = static_cast<hf>(static_cast<float>((QVV).s7()) * vs_); \
            } else { \
                const int sh_ = (d8 & 16) ? 4 : 0; \
                hv0 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s0()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv1 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s1()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv2 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s2()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv3 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s3()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv4 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s4()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv5 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s5()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv6 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s6()) >> sh_) & 0x0Fu) - 8) * vs_); \
                hv7 = static_cast<hf>(static_cast<float>(static_cast<int>((static_cast<uint8_t>((QVV).s7()) >> sh_) & 0x0Fu) - 8) * vs_); \
            } \
            hf* vd = &v_slm[0] + static_cast<size_t>(ROW) * KV_STRIDE + d8; \
            const auto vd_lp = sycl::address_space_cast<sycl::access::address_space::local_space, \
                                                         sycl::access::decorated::no>(vd); \
            sycl::half4(hv0, hv1, hv2, hv3).store(0, vd_lp); \
            sycl::half4(hv4, hv5, hv6, hv7).store(1, vd_lp); \
        } while (0)
        #define QSA_PIPE_STAGE_BOTH(TILE) do { \
            int _t0, _t1; \
            QSA_PIPE_TOK(TILE, key0, _t0); \
            QSA_PIPE_TOK(TILE, key0 + 8, _t1); \
            i8x8 _qk0, _qk1, _qv0, _qv1; \
            float _ks0, _ks1, _vs0, _vs1; \
            QSA_PIPE_LD_K(_t0, _qk0, _ks0); \
            QSA_PIPE_LD_K(_t1, _qk1, _ks1); \
            QSA_PIPE_LD_V(_t0, _qv0, _vs0); \
            QSA_PIPE_LD_V(_t1, _qv1, _vs1); \
            QSA_PIPE_ST_K(key0, _t0, _qk0, _ks0); \
            QSA_PIPE_ST_K(key0 + 8, _t1, _qk1, _ks1); \
            QSA_PIPE_ST_V(key0, _t0, _qv0, _vs0); \
            QSA_PIPE_ST_V(key0 + 8, _t1, _qv1, _vs1); \
        } while (0)

        if (tile_begin < tile_end) {
            QSA_PIPE_STAGE_BOTH(tile_begin);
            it.barrier(sycl::access::fence_space::local_space);
            int parity = 0;

            for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
                const bool has_next = (tile_idx + 1 < tile_end);

                // Prefetch the next tile's K and V into registers before QK;
                // both are committed after the score barrier.
                i8x8 qk0, qk1, qv0, qv1;
                float ks0 = 0.0f, ks1 = 0.0f, vs0 = 0.0f, vs1 = 0.0f;
                int tn0 = 0, tn1 = 0;
                if (has_next) {
                    QSA_PIPE_TOK(tile_idx + 1, key0, tn0);
                    QSA_PIPE_TOK(tile_idx + 1, key0 + 8, tn1);
                    QSA_PIPE_LD_K(tn0, qk0, ks0);
                    QSA_PIPE_LD_K(tn1, qk1, ks1);
                    QSA_PIPE_LD_V(tn0, qv0, vs0);
                    QSA_PIPE_LD_V(tn1, qv1, vs1);
                }

                MatC sc;
                jm::joint_matrix_fill(sg, sc, 0.0f);
                {
                    MatBCol kb;
                    #pragma unroll 1
                    for (int j = 0; j < D_SLICE / 16; ++j) {
                        jm::joint_matrix_load(sg, kb, k_mp + d_half + j * 16, KV_STRIDE);
                        switch (j) {
                            case 0: jm::joint_matrix_mad(sg, sc, qa0, kb, sc); break;
                            case 1: jm::joint_matrix_mad(sg, sc, qa1, kb, sc); break;
                            case 2: jm::joint_matrix_mad(sg, sc, qa2, kb, sc); break;
                            case 3: jm::joint_matrix_mad(sg, sc, qa3, kb, sc); break;
                            case 4: jm::joint_matrix_mad(sg, sc, qa4, kb, sc); break;
                            case 5: jm::joint_matrix_mad(sg, sc, qa5, kb, sc); break;
                            case 6: jm::joint_matrix_mad(sg, sc, qa6, kb, sc); break;
                            default: jm::joint_matrix_mad(sg, sc, qa7, kb, sc); break;
                        }
                    }
                }
                jm::joint_matrix_store(sg, sc, s_sg_mp, BK, jm::layout::row_major);
                it.barrier(sycl::access::fence_space::local_space);

                // Commit next K over the finished current K tile and next V
                // into the alternate V buffer; current PV still reads parity.
                if (has_next) {
                    QSA_PIPE_ST_K(key0, tn0, qk0, ks0);
                    QSA_PIPE_ST_K(key0 + 8, tn1, qk1, ks1);
                    QSA_PIPE_ST_V((parity ^ 1) * BK + key0, tn0, qv0, vs0);
                    QSA_PIPE_ST_V((parity ^ 1) * BK + key0 + 8, tn1, qv1, vs1);
                }

                {
                    uint32_t kmask;
                    if (tile_idx < n_main) {
                        const int entry = tile_idx * 4 + (lane >> 2);
                        kmask = (entry < n_union)
                            ? static_cast<uint32_t>(union_mask[union_base + entry]) : 0u;
                    } else {
                        const int tok = (lane < tail_span) ? (tail_min + lane) : -1;
                        kmask = 0u;
                        if (tok >= 0) {
                            #pragma unroll
                            for (int r = 0; r < BQ; ++r) {
                                if (r < q_cnt) {
                                    const int p = pos0 + m0 + r;
                                    const int ts = ((p + 1) >> 2) << 2;
                                    if (tok >= ts && tok <= p) kmask |= 1u << r;
                                }
                            }
                        }
                    }
                    const float* sp0 = s_sg;
                    const float* sp1 = &s_slm[0] + static_cast<size_t>(sg_id ^ 1) * (BQ * BK);
                    hf* p_h = &p_slm[0] + static_cast<size_t>(gqa_h) * (BQ * BK);
                    float* a_h = &alpha_slm[0] + static_cast<size_t>(gqa_h) * BQ;
                    #define QSA_PIPE_SM_ROW(LR, R, MS, SE) do { \
                        const int i = (R) * BK + lane; \
                        if ((R) >= q_cnt) { \
                            if (lane == 0) a_h[(R)] = 1.0f; \
                            p_h[i] = static_cast<hf>(0.0f); \
                            break; \
                        } \
                        const bool v = ((kmask >> (R)) & 1u) != 0u; \
                        const float x = v ? ((sp0[i] + sp1[i]) * scale) : -1e38f; \
                        const float tmax = sycl::reduce_over_group(sg, x, sycl::maximum<float>()); \
                        if (tmax > -1e30f) { \
                            float a = 1.0f; \
                            if (tmax > (MS)) { \
                                a = sycl::exp2(((MS) - tmax) * 1.4426950408889634f); \
                                (MS) = tmax; \
                            } \
                            const float e = v ? sycl::exp2((x - (MS)) * 1.4426950408889634f) : 0.0f; \
                            const float tsum = sycl::reduce_over_group(sg, e, sycl::plus<float>()); \
                            (SE) = (SE) * a + tsum; \
                            if (lane == 0) a_h[(R)] = a; \
                            p_h[i] = static_cast<hf>(e); \
                        } else { \
                            if (lane == 0) a_h[(R)] = 1.0f; \
                            p_h[i] = static_cast<hf>(0.0f); \
                        } \
                    } while (0)
                    QSA_PIPE_SM_ROW(0, row_base + 0, ms0, se0);
                    QSA_PIPE_SM_ROW(1, row_base + 1, ms1, se1);
                    QSA_PIPE_SM_ROW(2, row_base + 2, ms2, se2);
                    QSA_PIPE_SM_ROW(3, row_base + 3, ms3, se3);
                    #undef QSA_PIPE_SM_ROW
                }
                it.barrier(sycl::access::fence_space::local_space);

                const float* a_h = &alpha_slm[0] + static_cast<size_t>(gqa_h) * BQ;
                bool need_scale = false;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) need_scale = need_scale || (a_h[r] != 1.0f);
                if (need_scale) {
                    #define QSA_PIPE_SCALE(O) do { \
                        int e = 0; \
                        jm::joint_matrix_apply(sg, O, [&](float& x) { x *= a_h[e++]; }); \
                    } while (0)
                    QSA_PIPE_SCALE(o0); QSA_PIPE_SCALE(o1); QSA_PIPE_SCALE(o2); QSA_PIPE_SCALE(o3);
                    QSA_PIPE_SCALE(o4); QSA_PIPE_SCALE(o5); QSA_PIPE_SCALE(o6); QSA_PIPE_SCALE(o7);
                    #undef QSA_PIPE_SCALE
                }

                MatA pa;
                jm::joint_matrix_load(sg, pa, p_h_mp, BK);
                auto vbase = v_mp + static_cast<size_t>(parity * BK) * KV_STRIDE;
                #pragma unroll 1
                for (int j = 0; j < D_SLICE / 16; ++j) {
                    MatBRow vb;
                    jm::joint_matrix_load(sg, vb, vbase + d_half + j * 16, KV_STRIDE);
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
                parity ^= 1;
            }
        }
        #undef QSA_PIPE_STAGE_BOTH
        #undef QSA_PIPE_ST_V
        #undef QSA_PIPE_ST_K
        #undef QSA_PIPE_LD_V
        #undef QSA_PIPE_LD_K
        #undef QSA_PIPE_TOK

        if (lane == 0) {
            #define QSA_PIPE_PART_MS(I, MS, SE) do { \
                const int mr = m0 + row_base + (I); \
                if (mr < M) { \
                    const size_t idx = \
                        ((static_cast<size_t>(mr) * n_heads + qh) * n_splits + split) * 2; \
                    part_ms[idx + 0] = (MS); \
                    part_ms[idx + 1] = (SE); \
                } \
            } while (0)
            QSA_PIPE_PART_MS(0, ms0, se0);
            QSA_PIPE_PART_MS(1, ms1, se1);
            QSA_PIPE_PART_MS(2, ms2, se2);
            QSA_PIPE_PART_MS(3, ms3, se3);
            #undef QSA_PIPE_PART_MS
        }
        if (tile_begin < tile_end) {
            #define QSA_PIPE_STORE_PART(J, O) do { \
                const int dglob = d_half + (J) * 16; \
                const size_t head_base = static_cast<size_t>(m0) * n_heads + qh; \
                if (m0 + BQ <= M) { \
                    float* dst = part_o + \
                        ((head_base * n_splits + split) * HD + dglob); \
                    jm::joint_matrix_store( \
                        sg, O, \
                        sycl::address_space_cast<sycl::access::address_space::global_space, \
                                                 sycl::access::decorated::no>(dst), \
                        static_cast<size_t>(n_heads) * n_splits * HD, jm::layout::row_major); \
                } else { \
                    jm::joint_matrix_store(sg, O, s_sg_mp, BK, jm::layout::row_major); \
                    sycl::group_barrier(sg); \
                    for (int r = 0; r < BQ; ++r) { \
                        if (m0 + r < M) { \
                            const size_t hi = static_cast<size_t>(m0 + r) * n_heads + qh; \
                            part_o[((hi * n_splits + split) * HD + dglob + lane)] = \
                                s_sg[r * BK + lane]; \
                        } \
                    } \
                    sycl::group_barrier(sg); \
                } \
            } while (0)
            QSA_PIPE_STORE_PART(0, o0); QSA_PIPE_STORE_PART(1, o1);
            QSA_PIPE_STORE_PART(2, o2); QSA_PIPE_STORE_PART(3, o3);
            QSA_PIPE_STORE_PART(4, o4); QSA_PIPE_STORE_PART(5, o5);
            QSA_PIPE_STORE_PART(6, o6); QSA_PIPE_STORE_PART(7, o7);
            #undef QSA_PIPE_STORE_PART
        }
    }
};

template <int GRF, int KVV = B70_KV_Q8>
inline void launch_qsa_sparse_attn_256_xmx_q8_decode_pipe_grf(
    sycl::queue& q,
    const float* Q,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    int32_t* union_g, uint8_t* union_mask, int32_t* union_cnt, int union_cap,
    float* part_o, float* part_ms,
    int M, int pos0,
    int n_heads, int n_kv_heads, float scale, int n_splits,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    using KType = QsaSparseAttn256XmxQ8DecodePipeKernel<GRF, KVV>;
    const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_q_tiles) * static_cast<size_t>(n_kv_heads)
                          * static_cast<size_t>(n_splits);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> q_stage(KType::NSG * KType::BQ * 16, h);
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(2 * KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(
            sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
            KType{Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt,
                  part_o, part_ms,
                  M, pos0, n_heads, n_kv_heads, union_cap, n_splits, scale,
                  k_sink, v_sink,
                  q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm}
        );
    }));
}

template <int GRF, int KVV = B70_KV_Q8>
inline void launch_qsa_sparse_attn_256_xmx_q8_v2_grf(
    sycl::queue& q,
    const float* Q,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    int32_t* union_g, uint8_t* union_mask, int32_t* union_cnt, int union_cap,
    float* out,
    int M, int pos0,
    int n_heads, int n_kv_heads, float scale,
    const uint16_t* k_sink = nullptr, const uint16_t* v_sink = nullptr
) {
    using KType = QsaSparseAttn256XmxQ8V2Kernel<GRF, KVV>;
    const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_q_tiles) * static_cast<size_t>(n_kv_heads);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(2 * KType::GQA * KType::BQ * KType::SUB, h);
        sycl::local_accessor<float, 1> alpha_slm(2 * KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(
            sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
            KType{Q, k_q8, k_sc, v_q8, v_sc, union_g, union_mask, union_cnt, out,
                  M, pos0, n_heads, n_kv_heads, union_cap, scale,
                  k_sink, v_sink,
                  k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm}
        );
    }));
}

} // namespace b70
