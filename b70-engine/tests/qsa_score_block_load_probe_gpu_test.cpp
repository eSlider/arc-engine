// qsa_score_block_load_probe_gpu_test.cpp — isolated one-B580 probe of the QSA indexer
// score kernels' 128-wide F16/E4M3 pooled-key row loads (issue #178, epic #101).
//
// Production M<=8 decode/verify score (B70_QSA_IDX_DECODE_SCALAR=1, M=1 decode_m1 and M=2..8
// decode_scalar) reads each 128-element row with 8 scalar loads per lane; each FP32 Q row is
// read with 8 scalar loads per head per row. The probe replaces those loads with one 16-byte
// per-lane subgroup block read for the 256-byte F16 row (two for the 512-byte FP32 Q row),
// preserving the legacy lane layout p[lane + 16 e] element for element, and sweeps the
// work-group row count (8/16/32 sub-groups = 128/256/512 threads).
//
// Build (JIT, one card):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -w -I shared -lze_loader \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/qsa_score_block_load_probe_gpu_test.cpp -o qsa_score_block_load_probe_gpu_test
// Run with ZE_AFFINITY_MASK=<card>:
//   ./qsa_score_block_load_probe_gpu_test [gate | bench [iters]]
#include "device.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace b70;

namespace {

typedef uint32_t blk_u4 __attribute__((ext_vector_type(4)));
typedef unsigned short blk_us8 __attribute__((ext_vector_type(8)));
typedef unsigned char blk_uc8 __attribute__((ext_vector_type(8)));

template <class V, class E>
inline V probe_gblk(const E* p, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<V>(mp.get_decorated());
#else
    V r{};
    for (int e = 0; e < static_cast<int>(sizeof(V) / sizeof(E)); ++e) r[e] = p[lane + 16 * e];
    return r;
#endif
}

inline float probe_half_bits_to_f32(uint16_t b) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(b));
}

inline float probe_f32_bits(uint32_t b) {
    return sycl::bit_cast<float>(b);
}

// Block-load twin of launch_qsa_score_128_decode_m1: same grid-stride loop, Q preload,
// lane/head accumulation and reduce order; only the K/Q row loads change.
template <bool FP8, int WG_SG>
inline sycl::event launch_m1_block(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, const uint8_t* k_pooled_q,
    const sycl::half* k_pooled_sc, float* scores, int pos0, int kpool, int n_top_pool,
    int scan_w, int b_lo
) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG;
    const int nv = (pos0 + 1) / kpool;
    const int num_sgs = scan_w < 4096 ? scan_w : 4096;
    const int num_wgs = (num_sgs + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    return q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, static_cast<size_t>(WG_SG) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int total_sgs = num_wgs * WG_SG;
            const int g0 = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            float qv[4][N_P];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint32_t* qw = reinterpret_cast<const uint32_t*>(q_idx + static_cast<size_t>(h) * D);
                const blk_u4 qa = probe_gblk<blk_u4>(qw, lane);
                const blk_u4 qb = probe_gblk<blk_u4>(qw + 64, lane);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qv[h][p] = probe_f32_bits(qa[p]);
                    qv[h][4 + p] = probe_f32_bits(qb[p]);
                }
            }
            for (int g = g0; g < scan_w; g += total_sgs) {
                const int b = b_lo + g;
                if (b >= nv) continue;
                float kv[N_P];
                if constexpr (FP8) {
                    const uint8_t* kq = k_pooled_q + static_cast<size_t>(b) * D;
                    const float ksc = static_cast<float>(k_pooled_sc[b]);
                    const blk_uc8 kb = probe_gblk<blk_uc8>(kq, lane);
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) kv[p] = e4m3_to_f32(kb[p]) * ksc;
                } else {
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_pooled + static_cast<size_t>(b) * D);
                    const blk_us8 kb = probe_gblk<blk_us8>(kp, lane);
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) kv[p] = probe_half_bits_to_f32(kb[p]);
                }
                float total_s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) dot += qv[h][p] * kv[p];
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (dot > 0.0f) total_s += dot;
                }
                if (lane == 0) scores[static_cast<size_t>(g)] = total_s * scale;
            }
        });
}

// Block-load twin of launch_qsa_score_128_decode_scalar (M <= 8): same one-SG-per-block
// mapping, row masking, Q/K values and dot/reduce order.
template <bool FP8, int WG_SG>
inline sycl::event launch_scalar_block(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, const uint8_t* k_pooled_q,
    const sycl::half* k_pooled_sc, float* scores, int M, int pos0, int kpool, int n_top_pool,
    int scan_w, int stride, int b_lo, int idx_n_head
) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG;
    const int num_wgs = (scan_w + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    return q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, static_cast<size_t>(WG_SG) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int g = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (g >= scan_w) return;
            const int b = b_lo + g;
            float kv[N_P];
            if constexpr (FP8) {
                const uint8_t* kq = k_pooled_q + static_cast<size_t>(b) * D;
                const float ksc = static_cast<float>(k_pooled_sc[b]);
                const blk_uc8 kb = probe_gblk<blk_uc8>(kq, lane);
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = e4m3_to_f32(kb[p]) * ksc;
            } else {
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_pooled + static_cast<size_t>(b) * D);
                const blk_us8 kb = probe_gblk<blk_us8>(kp, lane);
                #pragma unroll
                for (int p = 0; p < N_P; ++p) kv[p] = probe_half_bits_to_f32(kb[p]);
            }
            for (int m = 0; m < M; ++m) {
                const int nv = (pos0 + m + 1) / kpool;
                if (nv <= n_top_pool || b >= nv) continue;
                float total_s = 0.0f;
                for (int h = 0; h < idx_n_head; ++h) {
                    const uint32_t* qw = reinterpret_cast<const uint32_t*>(
                        q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D);
                    const blk_u4 qa = probe_gblk<blk_u4>(qw, lane);
                    const blk_u4 qb = probe_gblk<blk_u4>(qw + 64, lane);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) dot += probe_f32_bits(qa[p]) * kv[p];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) dot += probe_f32_bits(qb[p]) * kv[4 + p];
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (dot > 0.0f) total_s += dot;
                }
                if (lane == 0) {
                    scores[static_cast<size_t>(m) * stride + static_cast<size_t>(g)] = total_s * scale;
                }
            }
        });
}

struct Bufs {
    uint32_t* q = nullptr;
    float* qf = nullptr;
    sycl::half* k16 = nullptr;
    uint8_t* k8 = nullptr;
    sycl::half* ksc = nullptr;
    float* out_ref = nullptr;
    float* out_blk = nullptr;
    size_t qn = 0, kn = 0, ksn = 0, sn = 0, flushn = 0;
    uint32_t* flush = nullptr;

    void alloc(sycl::queue& qq, size_t q_elems, size_t k_rows, size_t score_elems) {
        qn = q_elems; kn = k_rows * 128; ksn = k_rows; sn = score_elems;
        q = sycl::malloc_device<uint32_t>(qn, qq);
        qf = sycl::malloc_device<float>(qn, qq);
        k16 = sycl::malloc_device<sycl::half>(kn, qq);
        k8 = sycl::malloc_device<uint8_t>(kn, qq);
        ksc = sycl::malloc_device<sycl::half>(ksn, qq);
        out_ref = sycl::malloc_device<float>(sn, qq);
        out_blk = sycl::malloc_device<float>(sn, qq);
        flushn = static_cast<size_t>(48) << 20;   // 192 MiB > L2
        flush = sycl::malloc_device<uint32_t>(flushn, qq);
    }
    ~Bufs() = default;
};

void fill_bufs(sycl::queue& q, Bufs& b, int max_rows, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qd(-1.25f, 1.25f);
    std::uniform_real_distribution<float> kd(-1.0f, 1.0f);
    std::vector<float> qh(static_cast<size_t>(M) * 4 * 128);
    for (auto& v : qh) v = qd(rng);
    std::vector<uint32_t> qw(qh.size());
    std::memcpy(qw.data(), qh.data(), qh.size() * sizeof(float));
    q.memcpy(b.q, qw.data(), qw.size() * sizeof(uint32_t));
    q.memcpy(b.qf, qh.data(), qh.size() * sizeof(float));

    std::vector<sycl::half> kh(static_cast<size_t>(max_rows) * 128);
    std::vector<uint8_t> k8h(static_cast<size_t>(max_rows) * 128);
    std::vector<sycl::half> ksch(static_cast<size_t>(max_rows));
    std::vector<float> kref(static_cast<size_t>(max_rows) * 128);
    for (int r = 0; r < max_rows; ++r) {
        float amax = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float v = kd(rng);
            kh[static_cast<size_t>(r) * 128 + d] = static_cast<sycl::half>(v);
            kref[static_cast<size_t>(r) * 128 + d] = static_cast<float>(kh[static_cast<size_t>(r) * 128 + d]);
            amax = std::max(amax, std::fabs(kref[static_cast<size_t>(r) * 128 + d]));
        }
        const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
        ksch[static_cast<size_t>(r)] = static_cast<sycl::half>(sc);
        const float inv = 1.0f / sc;
        for (int d = 0; d < 128; ++d) {
            k8h[static_cast<size_t>(r) * 128 + d] = e4m3_encode(kref[static_cast<size_t>(r) * 128 + d] * inv);
        }
    }
    q.memcpy(b.k16, kh.data(), kh.size() * sizeof(sycl::half));
    q.memcpy(b.k8, k8h.data(), k8h.size());
    q.memcpy(b.ksc, ksch.data(), ksch.size() * sizeof(sycl::half));
    q.wait_and_throw();
}

void launch_ref(sycl::queue& q, Bufs& b, bool fp8, int M, int pos0, int scan_w, int stride, int b_lo) {
    launch_qsa_score_128_chunk(
        q, b.qf, fp8 ? nullptr : b.k16, b.out_ref, M, pos0, 4, 512, scan_w, stride, b_lo, 4,
        fp8 ? b.k8 : nullptr, fp8 ? b.ksc : nullptr, nullptr, nullptr);
}

void launch_blk(sycl::queue& q, Bufs& b, bool fp8, int M, int pos0, int scan_w, int stride, int b_lo,
                int wg_sg) {
    if (M == 1) {
        if (fp8) {
            if (wg_sg == 8) launch_m1_block<true, 8>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else if (wg_sg == 32) launch_m1_block<true, 32>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else launch_m1_block<true, 16>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
        } else {
            if (wg_sg == 8) launch_m1_block<false, 8>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else if (wg_sg == 32) launch_m1_block<false, 32>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else launch_m1_block<false, 16>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
        }
    } else {
        if (fp8) {
            if (wg_sg == 8) launch_scalar_block<true, 8>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else if (wg_sg == 32) launch_scalar_block<true, 32>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else launch_scalar_block<true, 16>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
        } else {
            if (wg_sg == 8) launch_scalar_block<false, 8>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else if (wg_sg == 32) launch_scalar_block<false, 32>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else launch_scalar_block<false, 16>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
        }
    }
}

bool gate_case(sycl::queue& q, Bufs& b, bool fp8, int M, int pos0, int scan_w, int stride, int b_lo) {
    // Sentinel + exact bit compare over the whole score buffer.
    const size_t sent = sizeof(float) * b.sn;
    std::vector<uint8_t> sentinel(b.sn * sizeof(float));
    std::memset(sentinel.data(), 0xA5, sent);
    q.memset(b.out_ref, 0xA5, sent);
    q.memset(b.out_blk, 0xA5, sent);
    q.wait_and_throw();
    launch_ref(q, b, fp8, M, pos0, scan_w, stride, b_lo);
    launch_blk(q, b, fp8, M, pos0, scan_w, stride, b_lo, 16);
    q.wait_and_throw();
    std::vector<float> ref(b.sn), blk(b.sn);
    q.memcpy(ref.data(), b.out_ref, sent);
    q.memcpy(blk.data(), b.out_blk, sent);
    q.wait_and_throw();
    const bool same_bits = std::memcmp(ref.data(), blk.data(), sent) == 0;
    const bool untouched_sentinel = std::memcmp(blk.data(), sentinel.data(), sent) == 0;
    if (!same_bits || untouched_sentinel) {
        int diffs = 0;
        for (size_t i = 0; i < b.sn; ++i) {
            uint32_t a = 0, c = 0;
            std::memcpy(&a, &ref[i], 4);
            std::memcpy(&c, &blk[i], 4);
            if (a != c && diffs++ < 8) {
                std::printf("  DIFF idx=%zu ref=%.9g (%08x) blk=%.9g (%08x)\n", i, ref[i], a, blk[i], c);
            }
        }
        std::printf("GATE FAIL fp8=%d M=%d pos0=%d scan_w=%d stride=%d b_lo=%d same=%d diffs=%d\n",
                    fp8 ? 1 : 0, M, pos0, scan_w, stride, b_lo, same_bits ? 1 : 0, diffs);
        return false;
    }
    return true;
}

// Time one kernel launch with event profiling, optionally flushing L2 first on the same queue.
double measure_us(sycl::queue& q, Bufs& b, bool ref, bool fp8, int M, int pos0, int scan_w, int stride,
                  int b_lo, int wg_sg, bool cold) {
    if (cold) {
        q.memset(b.flush, 0, b.flushn * sizeof(uint32_t));
    }
    sycl::event ev;
    if (ref) {
        // Production launchers discard their event; capture through the profiler sink with a
        // profiling queue (no B70_PROF env: ProfAccum on, event recorded by prof_emit).
        ProfAccum acc("probe", true);
        {
            ScopedProfSink sink(&acc, "score", 0.0);
            launch_ref(q, b, fp8, M, pos0, scan_w, stride, b_lo);
        }
        q.wait_and_throw();
        if (acc.pending.empty()) return -1.0;
        ev = acc.pending.back().ev;
    } else if (M == 1) {
        if (fp8) {
            if (wg_sg == 8) ev = launch_m1_block<true, 8>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else if (wg_sg == 32) ev = launch_m1_block<true, 32>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else ev = launch_m1_block<true, 16>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, pos0, 4, 512, scan_w, b_lo);
        } else {
            if (wg_sg == 8) ev = launch_m1_block<false, 8>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else if (wg_sg == 32) ev = launch_m1_block<false, 32>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
            else ev = launch_m1_block<false, 16>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, pos0, 4, 512, scan_w, b_lo);
        }
        q.wait_and_throw();
    } else {
        if (fp8) {
            if (wg_sg == 8) ev = launch_scalar_block<true, 8>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else if (wg_sg == 32) ev = launch_scalar_block<true, 32>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else ev = launch_scalar_block<true, 16>(q, b.qf, nullptr, b.k8, b.ksc, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
        } else {
            if (wg_sg == 8) ev = launch_scalar_block<false, 8>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else if (wg_sg == 32) ev = launch_scalar_block<false, 32>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
            else ev = launch_scalar_block<false, 16>(q, b.qf, b.k16, nullptr, nullptr, b.out_blk, M, pos0, 4, 512, scan_w, stride, b_lo, 4);
        }
        q.wait_and_throw();
    }
    const auto st = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto en = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(en - st) * 1e-3;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "gate";
    // Force the production M<=8 decode scalar path on the reference side.
    setenv("B70_QSA_IDX_DECODE_SCALAR", "1", 1);
    setenv("B70_QSA_IDX_XMX", "0", 1);
    setenv("B70_PROF", "0", 1);
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{
        sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    std::printf("device: %s local_mem %zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                static_cast<size_t>(q.get_device().get_info<sycl::info::device::local_mem_size>()));

    const int max_rows = 65536 + 512 + 64;
    Bufs b;
    b.alloc(q, static_cast<size_t>(8) * 4 * 128, static_cast<size_t>(max_rows),
            static_cast<size_t>(8) * static_cast<size_t>(max_rows));
    fill_bufs(q, b, max_rows, 8, 0x178c0deu);

    if (what == "gate") {
        bool ok = true;
        int cases = 0;
        for (int fp8 = 0; fp8 <= 1; ++fp8) {
            for (int M = 1; M <= 8; ++M) {
                for (int scan_w : {128, 512, 2048, 15360}) {
                    const int pos0 = (512 + scan_w) * 4 - 1;   // sparse: nv > n_top_pool
                    ok = gate_case(q, b, fp8 != 0, M, pos0, scan_w, scan_w, 0) && ok;
                    ++cases;
                }
                // Explicit chunk offset + masking boundary near n_top_pool.
                ok = gate_case(q, b, fp8 != 0, M, 2051, 512, 640, 0) && ok;
                ok = gate_case(q, b, fp8 != 0, M, 60000, 512, 512, 1024) && ok;
                ok = gate_case(q, b, fp8 != 0, M, 2051, 64, 64, 0) && ok;
                ++cases; ++cases; ++cases;
            }
        }
        // 262K context point (65536 blocks) for both M=1 and verify M=5 on F16 and E4M3.
        for (int fp8 = 0; fp8 <= 1; ++fp8) {
            ok = gate_case(q, b, fp8 != 0, 1, 262143, 65536, 65536, 0) && ok;
            ok = gate_case(q, b, fp8 != 0, 5, 262143, 65536, 65536, 0) && ok;
            cases += 2;
        }
        std::printf("GATE cases=%d failed=%d => %s\n", cases, ok ? 0 : 1, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (what == "bench") {
        const int iters = argc > 2 ? std::atoi(argv[2]) : 11;
        std::printf("%-4s %5s %7s %7s %5s %10s %10s %10s %7s %10s %10s %7s\n",
                    "pool", "M", "scan_w", "pos0", "shape", "ref_warm", "blk_warm", "warm_x",
                    "cold_ref", "cold_blk", "cold_x");
        for (int fp8 = 0; fp8 <= 1; ++fp8) {
            for (int scan_w : {15360, 65536}) {
                const int pos0 = scan_w * 4 - 1;
                for (int M : {1, 2, 5, 8}) {
                    const int stride = scan_w;
                    for (int wg_sg : {16, 32}) {
                        std::vector<double> rw, bw, rc, bc;
                        bool cold = (wg_sg == 16);
                        for (int it = 0; it < iters; ++it) {
                            if (it % 2 == 0) {
                                rw.push_back(measure_us(q, b, true, fp8 != 0, M, pos0, scan_w, stride, 0, 16, false));
                                bw.push_back(measure_us(q, b, false, fp8 != 0, M, pos0, scan_w, stride, 0, wg_sg, false));
                                if (cold) {
                                    rc.push_back(measure_us(q, b, true, fp8 != 0, M, pos0, scan_w, stride, 0, 16, true));
                                    bc.push_back(measure_us(q, b, false, fp8 != 0, M, pos0, scan_w, stride, 0, wg_sg, true));
                                }
                            } else {
                                bw.push_back(measure_us(q, b, false, fp8 != 0, M, pos0, scan_w, stride, 0, wg_sg, false));
                                rw.push_back(measure_us(q, b, true, fp8 != 0, M, pos0, scan_w, stride, 0, 16, false));
                                if (cold) {
                                    bc.push_back(measure_us(q, b, false, fp8 != 0, M, pos0, scan_w, stride, 0, wg_sg, true));
                                    rc.push_back(measure_us(q, b, true, fp8 != 0, M, pos0, scan_w, stride, 0, 16, true));
                                }
                            }
                        }
                        const double rwm = median(rw), bwm = median(bw);
                        const double rcm = cold ? median(rc) : 0.0, bcm = cold ? median(bc) : 0.0;
                        std::printf("%-4s %5d %7d %7d %2dx16 %9.2f %10.2f %9.2fx %9.2f %10.2f %9.2fx\n",
                                    fp8 ? "fp8" : "f16", M, scan_w, pos0, wg_sg, rwm, bwm,
                                    bwm > 0 ? rwm / bwm : 0.0, rcm, bcm,
                                    bcm > 0 ? rcm / bcm : 0.0);
                        std::fflush(stdout);
                    }
                }
            }
        }
        return 0;
    }
    std::fprintf(stderr, "usage: %s [gate | bench [iters]]\n", argv[0]);
    return 2;
}
