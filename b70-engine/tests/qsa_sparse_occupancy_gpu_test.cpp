// b70-engine/tests/qsa_sparse_occupancy_gpu_test.cpp — isolated occupancy/SLM/microbench probe
// for the production sparse q8_0 decode XMX kernels (issue #151, epic #101).
//
// Compares QsaSparseAttn256XmxQ8Kernel<256, true, KVV> (V1, default production decode/verify
// kernel), QsaSparseAttn256XmxQ8DecodePipeKernel<256, KVV> (opt-in B70_QSA_ATTN_DECODE_PIPE), and
// the bounded lower-SLM V1 variant that reuses k_slm for Q staging (SHARE_QS=true, 4 KiB less SLM)
// at the TP=2 rank-local geometry (H=8, KV=1), n_top_pool=512, kpool=4, 32 splits, M=1 and MTP
// verify M=5, positions 60K and 262K.
//
// Build (JIT, one card):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -w -I shared -lze_loader \
//        b70-engine/tests/qsa_sparse_occupancy_gpu_test.cpp -o qsa_sparse_occupancy_gpu_test
// Run with ZE_AFFINITY_MASK=<card>:
//   ./qsa_sparse_occupancy_gpu_test [gate | bench [iters]]
// gate checks 0-ULP parity V1 == PIPE == LOW-SLM on q8_0 and q4v for M=1/2/5/8, positions
// 60000/262000, deterministic repeats and finite non-zero output.
// bench prints kernel-level and full-path timings plus device/kernel occupancy metadata.
#include "device.hpp"
#include "xe2_ops.hpp"

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace b70;

namespace {

constexpr int kHD = 256;
constexpr int kPool = 4;
constexpr int kTopPool = 512;
constexpr int kH = 8;       // TP=2 rank-local query heads
constexpr int kKV = 1;      // TP=2 rank-local KV heads
constexpr int kSplits = 32;
constexpr int kUnionCap = qsa_tile8_union_cap(kTopPool);

int g_fail = 0;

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
            q = o.q; p = o.p; n = o.n;
            o.p = nullptr; o.n = 0;
        }
        return *this;
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) {
        if (h.size() > n) throw std::runtime_error("upload past end");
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
    Dev<float> part_o, part_ms;
    Dev<int32_t> tb, ug, uc;
    Dev<uint8_t> um;
    int max_seq = 0;

    Bufs(sycl::queue& q, int max_seq_) : max_seq(max_seq_) {
        const size_t rows = static_cast<size_t>(max_seq) * kKV;
        const size_t row = static_cast<size_t>(kKV) * kHD;
        const size_t n = rows * kHD;
        const size_t nsc = rows * (kHD / 32);
        kq8 = Dev<int8_t>(q, n);
        vq8 = Dev<int8_t>(q, n);
        ksc = Dev<sycl::half>(q, nsc);
        vsc = Dev<sycl::half>(q, nsc);
        v4 = Dev<uint8_t>(q, n / 2);
        ksink = Dev<uint16_t>(q, b70_kv_sink_elems(1, kKV));
        vsink = Dev<uint16_t>(q, b70_kv_sink_elems(1, kKV));
        Q = Dev<float>(q, static_cast<size_t>(8) * kH * kHD);
        out = Dev<float>(q, static_cast<size_t>(8) * kH * kHD);
        part_o = Dev<float>(q, static_cast<size_t>(8) * kH * kSplits * kHD);
        part_ms = Dev<float>(q, static_cast<size_t>(8) * kH * kSplits * 2);
        tb = Dev<int32_t>(q, static_cast<size_t>(8) * kTopPool);
        ug = Dev<int32_t>(q, kUnionCap);
        um = Dev<uint8_t>(q, kUnionCap);
        uc = Dev<int32_t>(q, 1);
        (void)row;
    }
};

std::vector<int32_t> pick_blocks(std::mt19937& rng, int nv) {
    std::vector<int32_t> all(static_cast<size_t>(nv));
    for (int i = 0; i < nv; ++i) all[static_cast<size_t>(i)] = i;
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(kTopPool);
    std::sort(all.begin(), all.end());
    return all;
}

void fill_inputs(Bufs& b, std::mt19937& rng, int M, int pos0, bool shared, bool q4v, bool with_sink) {
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::uniform_int_distribution<int> I8(-64, 63);
    std::uniform_real_distribution<float> SC(0.02f, 0.06f);
    const size_t n = static_cast<size_t>(b.max_seq) * kKV * kHD;
    std::vector<float> hq(static_cast<size_t>(M) * kH * kHD);
    for (auto& x : hq) x = U(rng);
    b.Q.up(hq);
    std::vector<int8_t> k(n), v(n);
    for (auto& x : k) x = static_cast<int8_t>(I8(rng));
    for (auto& x : v) x = static_cast<int8_t>(I8(rng));
    b.kq8.up(k);
    if (!q4v) {
        b.vq8.up(v);
    } else {
        std::uniform_int_distribution<int> UB(0, 255);
        std::vector<uint8_t> v4(n / 2);
        for (auto& x : v4) x = static_cast<uint8_t>(UB(rng));
        b.v4.up(v4);
    }
    std::vector<sycl::half> ks(static_cast<size_t>(b.max_seq) * kKV * (kHD / 32));
    std::vector<sycl::half> vs(ks.size());
    for (auto& x : ks) x = static_cast<sycl::half>(SC(rng));
    for (auto& x : vs) x = static_cast<sycl::half>(SC(rng));
    b.ksc.up(ks);
    b.vsc.up(vs);
    if (with_sink) {
        const size_t ns = b70_kv_sink_elems(1, kKV);
        std::vector<uint16_t> hs(ns);
        for (auto& x : hs) x = b70_kv_f32_to_bf16(0.25f * U(rng));
        b.ksink.up(hs);
        for (auto& x : hs) x = b70_kv_f32_to_bf16(0.25f * U(rng));
        b.vsink.up(hs);
    }
    std::vector<int32_t> htb(static_cast<size_t>(M) * kTopPool, 0);
    std::vector<int32_t> common;
    for (int m = 0; m < M; ++m) {
        const int nv = (pos0 + m + 1) / kPool;
        if (shared && m == 0) common = pick_blocks(rng, nv);
        const auto pick = shared ? common : pick_blocks(rng, nv);
        std::copy(pick.begin(), pick.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
    }
    b.tb.up(htb);
}

template <int KVV>
const int8_t* q4v_ptr(const Bufs& b) {
    if constexpr (KVV == B70_KV_Q4) return reinterpret_cast<const int8_t*>(b.v4.p);
    else return b.vq8.p;
}

template <int KVV, bool SHARE_QS>
sycl::event submit_v1(sycl::queue& q, const Bufs& b, int M, int pos0, float scale,
                      const uint16_t* ks, const uint16_t* vs) {
    using KType = QsaSparseAttn256XmxQ8Kernel<256, true, KVV, SHARE_QS>;
    const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
    const size_t tgs = static_cast<size_t>(n_q_tiles) * kKV * kSplits;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> q_stage(SHARE_QS ? 1u : static_cast<size_t>(KType::NSG * KType::BQ * 16), h);
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        const int8_t* kp = b.kq8.p;
        const int8_t* vp = q4v_ptr<KVV>(b);
        h.parallel_for(sycl::nd_range<1>(tgs * KType::NSG * KType::SG, KType::NSG * KType::SG),
                       KType{b.Q.p, kp, b.ksc.p, vp, b.vsc.p, b.ug.p, b.um.p, b.uc.p, b.out.p,
                             M, pos0, kH, kKV, kUnionCap, scale, ks, vs,
                             b.part_o.p, b.part_ms.p, kSplits,
                             q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

template <int KVV>
sycl::event submit_pipe(sycl::queue& q, const Bufs& b, int M, int pos0, float scale,
                        const uint16_t* ks, const uint16_t* vs) {
    using KType = QsaSparseAttn256XmxQ8DecodePipeKernel<256, KVV>;
    const int n_q_tiles = (M + KType::BQ - 1) / KType::BQ;
    const size_t tgs = static_cast<size_t>(n_q_tiles) * kKV * kSplits;
    const int8_t* vp = q4v_ptr<KVV>(b);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> q_stage(KType::NSG * KType::BQ * 16, h);
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(2 * KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1> alpha_slm(KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(sycl::nd_range<1>(tgs * KType::NSG * KType::SG, KType::NSG * KType::SG),
                       KType{b.Q.p, b.kq8.p, b.ksc.p, vp, b.vsc.p, b.ug.p, b.um.p, b.uc.p,
                             b.part_o.p, b.part_ms.p, M, pos0, kH, kKV, kUnionCap, kSplits, scale,
                             ks, vs, q_stage, k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

template <int KVV, bool SHARE_QS>
sycl::event submit_full(sycl::queue& q, const Bufs& b, int M, int pos0, float scale,
                        const uint16_t* ks, const uint16_t* vs) {
    launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
    sycl::event ev = submit_v1<KVV, SHARE_QS>(q, b, M, pos0, scale, ks, vs);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kH * 16u, 16u),
                   GqaFlashDecode256ReduceKernel<false>{b.part_o.p, b.part_ms.p, b.out.p, kSplits});
    return ev;
}

template <class K>
void print_kernel_props(sycl::queue& q, const char* label) {
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context());
        auto id = sycl::get_kernel_id<K>();
        if (!kb.has_kernel(id)) {
            std::printf("kernel-prop %-28s not in kernel bundle\n", label);
            return;
        }
        sycl::kernel k = kb.get_kernel(id);
        auto kh = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
        ze_kernel_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        const ze_result_t r = zeKernelGetProperties(reinterpret_cast<ze_kernel_handle_t>(kh), &p);
        if (r != ZE_RESULT_SUCCESS) {
            std::printf("kernel-prop %-28s zeKernelGetProperties rc=0x%x\n", label, static_cast<unsigned>(r));
            return;
        }
        std::printf("kernel-prop %-28s local_mem=%u B private=%u B spill=%u B\n", label,
                    p.localMemSize, p.privateMemSize, p.spillMemSize);
    } catch (const std::exception& e) {
        std::printf("kernel-prop %-28s unavailable (%s)\n", label, e.what());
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
        if (zeDeviceGetProperties(reinterpret_cast<ze_device_handle_t>(dh), &p) == ZE_RESULT_SUCCESS) {
            std::printf("device-props core_clock=%u MHz eu_simd=%u threads_per_EU=%u "
                        "EUs/subslice=%u subslices/slice=%u slices=%u\n",
                        p.coreClockRate, p.physicalEUSimdWidth, p.numThreadsPerEU,
                        p.numEUsPerSubslice, p.numSubslicesPerSlice, p.numSlices);
        }
    } catch (const std::exception& e) {
        std::printf("device-props unavailable (%s)\n", e.what());
    }
    std::printf("slm-source V1=%d B PIPE=%d B LOW-SLM=%d B (q_stage 4096 B removed; 16 SGs x 256-thread WG)\n",
                4096 + 8448 + 8448 + 8192 + 2048 + 256 + 256,
                4096 + 8448 + 16896 + 8192 + 2048 + 256 + 256,
                2 + 8448 + 8448 + 8192 + 2048 + 256 + 256);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool finite_nonzero(const std::vector<float>& a) {
    bool nz = false;
    for (float x : a) {
        if (!std::isfinite(x)) return false;
        if (x != 0.0f) nz = true;
    }
    return nz;
}

bool gate(sycl::queue& q) {
    std::mt19937 rng(20261221);
    const int max_pos = 262000;
    Bufs b(q, max_pos + 8);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    const int Ms[] = {1, 2, 5, 8};
    const int poss[] = {60000, 262000};
    for (bool q4v : {false, true}) {
        for (int pos0 : poss) {
            for (int M : Ms) {
                fill_inputs(b, rng, M, pos0, M > 1, q4v, q4v);
                const int8_t* vp = q4v ? reinterpret_cast<const int8_t*>(b.v4.p) : b.vq8.p;
                (void)vp;
                const uint16_t* ks = q4v ? b.ksink.p : nullptr;
                const uint16_t* vs = q4v ? b.vsink.p : nullptr;
                struct Res {
                    std::vector<float> out, po, pms;
                };
                auto run = [&](auto fn) {
                    launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                    fn();
                    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kH * 16u, 16u),
                                   GqaFlashDecode256ReduceKernel<false>{b.part_o.p, b.part_ms.p, b.out.p, kSplits});
                    q.wait_and_throw();
                    return Res{b.out.down(static_cast<size_t>(M) * kH * kHD),
                               b.part_o.down(static_cast<size_t>(M) * kH * kSplits * kHD),
                               b.part_ms.down(static_cast<size_t>(M) * kH * kSplits * 2)};
                };
                Res v1, pipe, low, low2;
                if (q4v) {
                    v1 = run([&] { submit_v1<B70_KV_Q4, false>(q, b, M, pos0, scale, ks, vs); });
                    pipe = run([&] { submit_pipe<B70_KV_Q4>(q, b, M, pos0, scale, ks, vs); });
                    low = run([&] { submit_v1<B70_KV_Q4, true>(q, b, M, pos0, scale, ks, vs); });
                    low2 = run([&] { submit_v1<B70_KV_Q4, true>(q, b, M, pos0, scale, ks, vs); });
                } else {
                    v1 = run([&] { submit_v1<B70_KV_Q8, false>(q, b, M, pos0, scale, ks, vs); });
                    pipe = run([&] { submit_pipe<B70_KV_Q8>(q, b, M, pos0, scale, ks, vs); });
                    low = run([&] { submit_v1<B70_KV_Q8, true>(q, b, M, pos0, scale, ks, vs); });
                    low2 = run([&] { submit_v1<B70_KV_Q8, true>(q, b, M, pos0, scale, ks, vs); });
                }
                auto same = [&](const Res& a, const Res& c) {
                    return same_bits(a.out, c.out) && same_bits(a.po, c.po) && same_bits(a.pms, c.pms);
                };
                const bool ok_vp = same(v1, pipe);
                const bool ok_vl = same(v1, low);
                const bool ok_det = same(low, low2);
                const bool ok_fin = finite_nonzero(v1.out);
                const bool ok = ok_vp && ok_vl && ok_det && ok_fin;
                std::printf("GATE %s M=%d pos0=%d v1==pipe=%d v1==low_slm=%d det=%d finite=%d => %s\n",
                            q4v ? "q4v" : "q8_0", M, pos0, ok_vp, ok_vl, ok_det, ok_fin, ok ? "PASS" : "FAIL");
                if (!ok) ++g_fail;
            }
        }
    }
    return g_fail == 0;
}

double ev_us(const sycl::event& e) {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(b - a) * 1e-3;
}

template <class F>
double bench_kernel_us(sycl::queue& qp, F&& fn, int iters) {
    for (int i = 0; i < 10; ++i) fn(qp);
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
double bench_wall_us(sycl::queue& q, F&& fn, int iters) {
    for (int i = 0; i < 10; ++i) fn();
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

bool bench(sycl::queue& q, int iters) {
    sycl::queue qp(q.get_context(), q.get_device(),
                   sycl::property_list{sycl::property::queue::in_order{},
                                       sycl::property::queue::enable_profiling{}});
    device_props(q);
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context());
        print_kernel_props<QsaSparseAttn256XmxQ8Kernel<256, true, B70_KV_Q8, false>>(q, "V1 q8_0");
        print_kernel_props<QsaSparseAttn256XmxQ8DecodePipeKernel<256, B70_KV_Q8>>(q, "PIPE q8_0");
        print_kernel_props<QsaSparseAttn256XmxQ8Kernel<256, true, B70_KV_Q8, true>>(q, "LOW-SLM q8_0");
        (void)kb;
    } catch (const std::exception& e) {
        std::printf("kernel-prop enumeration failed: %s\n", e.what());
    }

    std::mt19937 rng(20261221);
    const int max_pos = 262000;
    Bufs b(q, max_pos + 8);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    std::printf("bench %-4s %6s %-6s %8s %8s %8s %8s %8s %8s %8s %8s\n",
                "M", "pos0", "topk", "union", "V1_k", "PIPE_k", "LOW_k", "V1_us", "PIPE_us", "LOW_us", "dLOW%");
    for (int M : {1, 5}) {
        for (int pos0 : {60000, 262000}) {
            for (bool shared : {true, false}) {
                fill_inputs(b, rng, M, pos0, shared, false, false);
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                q.wait_and_throw();
                const auto ucnt = b.uc.down(1);
                // Union builder event time.
                int u_iters = iters;
                for (int i = 0; i < 5; ++i) launch_qsa_tile8_union(qp, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                qp.wait_and_throw();
                double u_us = 0.0;
                for (int i = 0; i < u_iters; ++i) {
                    ProfAccum acc("u", true);
                    { ScopedProfSink sink(&acc, "u", 0.0);
                      launch_qsa_tile8_union(qp, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap); }
                    qp.wait_and_throw();
                    for (auto& rec : acc.pending) u_us += ev_us(rec.ev);
                }
                u_us /= u_iters;

                auto kern_v1 = [&]() {
                    return bench_kernel_us(qp, [&](sycl::queue& qq) {
                        return submit_v1<B70_KV_Q8, false>(qq, b, M, pos0, scale, nullptr, nullptr);
                    }, iters);
                };
                auto kern_pipe = [&]() {
                    return bench_kernel_us(qp, [&](sycl::queue& qq) {
                        return submit_pipe<B70_KV_Q8>(qq, b, M, pos0, scale, nullptr, nullptr);
                    }, iters);
                };
                auto kern_low = [&]() {
                    return bench_kernel_us(qp, [&](sycl::queue& qq) {
                        return submit_v1<B70_KV_Q8, true>(qq, b, M, pos0, scale, nullptr, nullptr);
                    }, iters);
                };
                auto wall_v1 = [&]() {
                    return bench_wall_us(q, [&] { submit_full<B70_KV_Q8, false>(q, b, M, pos0, scale, nullptr, nullptr); }, iters);
                };
                auto wall_pipe = [&]() {
                    return bench_wall_us(q, [&] {
                        b70::launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                        b70::launch_qsa_sparse_attn_256_xmx_q8_decode_pipe_grf<256, B70_KV_Q8>(
                            q, b.Q.p, b.kq8.p, b.ksc.p, b.vq8.p, b.vsc.p, b.ug.p, b.um.p, b.uc.p, kUnionCap,
                            b.part_o.p, b.part_ms.p, M, pos0, kH, kKV, scale, kSplits);
                        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kH * 16u, 16u),
                                       GqaFlashDecode256ReduceKernel<false>{b.part_o.p, b.part_ms.p, b.out.p, kSplits});
                    }, iters);
                };
                auto wall_low = [&]() {
                    return bench_wall_us(q, [&] { submit_full<B70_KV_Q8, true>(q, b, M, pos0, scale, nullptr, nullptr); }, iters);
                };
                // ABBA: two opposite-order passes, average each arm.
                const double v1k_a = kern_v1(), pk_a = kern_pipe(), lk_a = kern_low();
                const double lk_b = kern_low(), pk_b = kern_pipe(), v1k_b = kern_v1();
                const double v1w_a = wall_v1(), pw_a = wall_pipe(), lw_a = wall_low();
                const double lw_b = wall_low(), pw_b = wall_pipe(), v1w_b = wall_v1();
                const double v1k = 0.5 * (v1k_a + v1k_b);
                const double pk = 0.5 * (pk_a + pk_b);
                const double lk = 0.5 * (lk_a + lk_b);
                const double v1w = 0.5 * (v1w_a + v1w_b);
                const double pw = 0.5 * (pw_a + pw_b);
                const double lw = 0.5 * (lw_a + lw_b);
                const double dlow = 100.0 * (v1w - lw) / v1w;
                std::printf("bench %-4d %6d %-6s n_union=%4d u=%7.2f v1k=%7.2f pk=%7.2f lk=%7.2f v1=%7.2f pipe=%7.2f low=%7.2f %+6.2f%%\n",
                            M, pos0, shared ? "shared" : "random", ucnt[0], u_us, v1k, pk, lk, v1w, pw, lw, dlow);
                std::fflush(stdout);
            }
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "gate";
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    sycl::queue q(gpus[0], sycl::property_list{sycl::property::queue::in_order{}});
    if (what == "gate") {
        const bool ok = gate(q);
        std::printf("GATE %s failures=%d => %s\n", ok ? "ALL" : "SOME", g_fail, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (what == "bench") {
        const int iters = argc > 2 ? std::atoi(argv[2]) : 50;
        return bench(q, iters > 0 ? iters : 50) ? 0 : 2;
    }
    std::fprintf(stderr, "usage: %s [gate | bench [iters]]\n", argv[0]);
    return 2;
}
