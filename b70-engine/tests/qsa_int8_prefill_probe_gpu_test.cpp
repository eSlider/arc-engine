// qsa_int8_prefill_probe_gpu_test.cpp — isolated one-B580 gate/bench probe for INT8 XMX
// QSA sparse prefill attention (issue #183, epic #101).
//
// Production baseline: QsaSparseAttn256XmxQ8V2Kernel<256> (B70_QSA_ATTN_XMX_V2=1), M=2048
// prefill rows, TP=2 rank-local H=8/KV=1, kpool=4, n_top_pool=512, 4K/60K/262K, shared/random
// top-k, q8_0 KV. Candidate: b70::qsa_int8_prefill::Kernel (128 GRF, 4 threads/WG, 4 KiB SLM)
// reading raw int8 K/V and q8_0 block scales directly from per-row top_blocks.
//
// Build (JIT, one card):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -w -I shared -lze_loader \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//        b70-engine/tests/qsa_int8_prefill_probe_gpu_test.cpp -o qsa_int8_prefill_probe_gpu_test
// Run with ZE_AFFINITY_MASK=<card>:
//   ./qsa_int8_prefill_probe_gpu_test [gate | bench [iters]]
#include "device.hpp"
#include "xe2_ops.hpp"
#include "xe2_qsa_int8_prefill.hpp"

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace b70;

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
            q = o.q; p = o.p; n = o.n;
            o.p = nullptr; o.n = 0;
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
    Dev<float> Q, out_v2, out_int8, out_int8_b;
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
        Q = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        out_v2 = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        out_int8 = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        out_int8_b = Dev<float>(q, static_cast<size_t>(M) * kH * kHD);
        tb = Dev<int32_t>(q, static_cast<size_t>(M) * kTopPool);
        ug = Dev<int32_t>(q, static_cast<size_t>((M + 7) / 8) * kUnionCap);
        um = Dev<uint8_t>(q, static_cast<size_t>((M + 7) / 8) * kUnionCap);
        uc = Dev<int32_t>(q, static_cast<size_t>((M + 7) / 8));
    }
};

struct Stats {
    double max_abs = 0.0, mean_abs = 0.0, rel_l2 = 0.0, max_ref = 0.0;
    int bad = 0, nan_n = 0;
    size_t n = 0;
};

Stats compare_out(const std::vector<float>& ref, const std::vector<float>& got, double bad_frac) {
    Stats st;
    st.n = ref.size();
    double sum_d2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ++st.nan_n; continue; }
        const double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        st.max_abs = std::max(st.max_abs, diff);
        st.mean_abs += diff;
        st.max_ref = std::max(st.max_ref, std::fabs(static_cast<double>(ref[i])));
        sum_d2 += diff * diff;
        sum_r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.mean_abs /= static_cast<double>(std::max<size_t>(1, ref.size()));
    st.rel_l2 = std::sqrt(sum_d2 / (sum_r2 + 1e-12));
    const double bad_thr = bad_frac * std::max(1.0, st.max_ref);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) continue;
        if (std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])) > bad_thr) ++st.bad;
    }
    return st;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void fill_static(sycl::queue& q, Bufs& b, int max_seq, int mode, uint64_t seed) {
    // mode 0: normal; 1: negative v_sc; 2: 40x outlier scales; 3: mixed signs
    const size_t n = static_cast<size_t>(max_seq) * kKV * kHD;
    const size_t nsc = static_cast<size_t>(max_seq) * kKV * (kHD / 32);
    Rng rng(seed);
    std::vector<int8_t> hk(n), hv(n);
    for (size_t i = 0; i < n; ++i) hk[i] = static_cast<int8_t>(static_cast<int>(rng.u32() & 0x7F) - 64);
    for (size_t i = 0; i < n; ++i) hv[i] = static_cast<int8_t>(static_cast<int>(rng.u32() & 0x7F) - 64);
    b.kq8.up(hk);
    b.vq8.up(hv);
    std::vector<sycl::half> hks(nsc), hvs(nsc);
    for (size_t i = 0; i < nsc; ++i) {
        float s = 0.02f + 0.04f * ((rng.u32() & 0xFFFF) / 65535.0f);
        if (mode == 2 && (rng.u32() % 23) == 0) s *= 40.0f;
        hks[i] = static_cast<sycl::half>(s);
        float vs = 0.02f + 0.04f * ((rng.u32() & 0xFFFF) / 65535.0f);
        if (mode == 1) vs = -vs;
        else if (mode == 3 && (rng.u32() & 1)) vs = -vs;
        if (mode == 2 && (rng.u32() % 29) == 0) vs *= 40.0f;
        hvs[i] = static_cast<sycl::half>(vs);
    }
    b.ksc.up(hks);
    b.vsc.up(hvs);
    std::vector<float> hq(static_cast<size_t>(b.M) * kH * kHD);
    for (auto& x : hq) x = ((rng.u32() & 0xFFFF) / 32767.5f) - 1.0f;
    b.Q.up(hq);
    q.wait_and_throw();
}

void fill_top_blocks(sycl::queue& q, Bufs& b, int pos0, bool shared, uint64_t seed) {
    Rng rng(seed);
    std::vector<int32_t> htb(static_cast<size_t>(b.M) * kTopPool);
    auto pick = [&](int nv) {
        std::vector<int32_t> table(2048, -1);
        std::vector<int32_t> out;
        out.reserve(kTopPool);
        while (static_cast<int>(out.size()) < kTopPool) {
            int g = static_cast<int>(rng.u32() % static_cast<uint32_t>(nv));
            int h = g & 2047;
            bool dup = false;
            while (table[h] != -1) {
                if (table[h] == g) { dup = true; break; }
                h = (h + 1) & 2047;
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
        if (nv <= kTopPool) continue;  // dense row: top_blocks is unused
        if (shared && common.empty()) common = pick(nv);
        const auto sel = shared ? common : pick(nv);
        std::copy(sel.begin(), sel.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
    }
    b.tb.up(htb);
    q.wait_and_throw();
}

qsa_int8_prefill::Args int8_args(const Bufs& b, int pos0, float scale) {
    return qsa_int8_prefill::Args{
        b.Q.p, b.kq8.p, b.ksc.p, b.vq8.p, b.vsc.p, b.tb.p, b.out_int8.p,
        b.M, pos0, kTopPool, kH, kKV, scale};
}

sycl::event submit_int8(sycl::queue& q, const Bufs& b, int pos0, float scale, float* out) {
    qsa_int8_prefill::Args a = int8_args(b, pos0, scale);
    a.out = out;
    const size_t threads = static_cast<size_t>(a.M) * static_cast<size_t>(a.n_kv_heads) *
                           static_cast<size_t>(qsa_int8_prefill::Kernel::kThreads);
    return q.parallel_for(
        sycl::nd_range<1>(threads, qsa_int8_prefill::Kernel::kThreads),
        qsa_int8_prefill::Kernel{a});
}

sycl::event submit_v2(sycl::queue& q, const Bufs& b, int pos0, float scale, float* out) {
    using KType = QsaSparseAttn256XmxQ8V2Kernel<256, B70_KV_Q8>;
    const int n_qt = (b.M + KType::BQ - 1) / KType::BQ;
    const size_t total_wg = static_cast<size_t>(n_qt) * kKV;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(2 * KType::GQA * KType::BQ * KType::SUB, h);
        sycl::local_accessor<float, 1> alpha_slm(2 * KType::GQA * KType::BQ, h);
        sycl::local_accessor<float, 1> inv_slm(KType::GQA * KType::BQ, h);
        h.parallel_for(
            sycl::nd_range<1>(total_wg * 256u, 256u),
            KType{b.Q.p, b.kq8.p, b.ksc.p, b.vq8.p, b.vsc.p,
                  b.ug.p, b.um.p, b.uc.p, out,
                  b.M, pos0, kH, kKV, kUnionCap, scale,
                  nullptr, nullptr,
                  k_slm, v_slm, s_slm, p_slm, alpha_slm, inv_slm});
    });
}

double ev_us(const sycl::event& e) {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(b - a) * 1e-3;
}

template <class F>
double bench_event_us(sycl::queue& qp, F&& fn, int iters, int warm = 4) {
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
double bench_wall_us(sycl::queue& q, F&& fn, int iters, int warm = 2) {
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
            std::printf("kernel-prop %-22s not in kernel bundle\n", label);
            return;
        }
        sycl::kernel k = kb.get_kernel(id);
        auto kh = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
        ze_kernel_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(reinterpret_cast<ze_kernel_handle_t>(kh), &p) != ZE_RESULT_SUCCESS) {
            std::printf("kernel-prop %-22s zeKernelGetProperties failed\n", label);
            return;
        }
        std::printf("kernel-prop %-22s local_mem=%u B private=%u B spill=%u B\n", label,
                    p.localMemSize, p.privateMemSize, p.spillMemSize);
    } catch (const std::exception& e) {
        std::printf("kernel-prop %-22s unavailable (%s)\n", label, e.what());
    }
}

void device_props(sycl::queue& q) {
    auto dev = q.get_device();
    std::printf("device %s | compute_units=%zu local_mem=%zu WGmax=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                static_cast<size_t>(dev.get_info<sycl::info::device::max_compute_units>()),
                static_cast<size_t>(dev.get_info<sycl::info::device::local_mem_size>()),
                static_cast<size_t>(dev.get_info<sycl::info::device::max_work_group_size>()));
    std::printf("slm-source V2=%d B INT8=%u B\n",
                16896 + 16896 + 16384 + 4096 + 512 + 256,
                static_cast<unsigned>(qsa_int8_prefill::Kernel::kSlm));
}

bool gate_cell(sycl::queue& q, Bufs& b, int pos0, bool shared, const char* tag, double rel_gate,
               double bad_frac, bool expect_zero_bad_heads = false, uint64_t seed = 0x1830001ULL) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    fill_top_blocks(q, b, pos0, shared, seed + (shared ? 1 : 0));
    launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, b.M, pos0, kPool, kTopPool, kUnionCap);
    q.wait_and_throw();
    submit_v2(q, b, pos0, scale, b.out_v2.p);
    q.wait_and_throw();
    submit_int8(q, b, pos0, scale, b.out_int8.p);
    q.wait_and_throw();
    submit_int8(q, b, pos0, scale, b.out_int8_b.p);
    q.wait_and_throw();
    const size_t n = static_cast<size_t>(b.M) * kH * kHD;
    auto ref = b.out_v2.down(n);
    auto got = b.out_int8.down(n);
    auto got2 = b.out_int8_b.down(n);
    const bool det = same_bits(got, got2);
    Stats st = compare_out(ref, got, bad_frac);
    bool all_finite = true;
    for (float x : got) if (!std::isfinite(x)) all_finite = false;
    (void)expect_zero_bad_heads;
    const bool ok = det && all_finite && st.nan_n == 0 && st.bad == 0 && st.rel_l2 <= rel_gate;
    std::printf("GATE %-8s %-6s M=%d pos0=%d max_abs=%.3e mean_abs=%.3e rel_l2=%.3e max_ref=%.3f bad=%d nan=%d det=%d finite=%d => %s\n",
                tag, shared ? "shared" : "random", b.M, pos0, st.max_abs, st.mean_abs, st.rel_l2,
                st.max_ref, st.bad, st.nan_n, det, all_finite, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

bool gate(sycl::queue& q) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    int fail = 0;
    // Main production geometry M=2048 at 60K, shared/random.
    {
        Bufs b(q, 2048, 60000 + 2048 + 8);
        fill_static(q, b, 60000 + 2048 + 8, 0, 0x1830000ULL);
        fail += !gate_cell(q, b, 60000, true, "normal", 2e-2, 2e-2);
        fail += !gate_cell(q, b, 60000, false, "normal", 2e-2, 2e-2, false, 0x1830100ULL);
    }
    // Negative v_sc and mixed sign scales.
    {
        Bufs b(q, 256, 60000 + 256 + 8);
        fill_static(q, b, 60000 + 256 + 8, 1, 0x1831000ULL);
        fail += !gate_cell(q, b, 60000, true, "negvsc", 2e-2, 2e-2, false, 0x1831100ULL);
        fill_static(q, b, 60000 + 256 + 8, 3, 0x1832000ULL);
        fail += !gate_cell(q, b, 60000, false, "mixsign", 2e-2, 2e-2, false, 0x1832100ULL);
    }
    // 40x outlier scales.
    {
        Bufs b(q, 256, 60000 + 256 + 8);
        fill_static(q, b, 60000 + 256 + 8, 2, 0x1833000ULL);
        fail += !gate_cell(q, b, 60000, true, "outlier", 5e-2, 5e-2, false, 0x1833100ULL);
        fail += !gate_cell(q, b, 60000, false, "outlier", 5e-2, 5e-2, false, 0x1833200ULL);
    }
    // Dense/sparse boundary with partial tails (M=17, pos0=2040; seq 2041..2057).
    {
        Bufs b(q, 17, 2040 + 17 + 8);
        fill_static(q, b, 2040 + 17 + 8, 0, 0x1834000ULL);
        fail += !gate_cell(q, b, 2040, true, "boundary", 2e-2, 2e-2, false, 0x1834100ULL);
        fail += !gate_cell(q, b, 2040, false, "boundary", 2e-2, 2e-2, false, 0x1834200ULL);
    }
    // Inf/NaN queries: bad heads must emit clean zero and all outputs finite.
    {
        constexpr int M = 32;
        Bufs b(q, M, 60000 + M + 8);
        fill_static(q, b, 60000 + M + 8, 0, 0x1835000ULL);
        std::vector<float> hq(static_cast<size_t>(M) * kH * kHD);
        // Read Q from device, poison selected heads, upload back.
        q.memcpy(hq.data(), b.Q.p, hq.size() * sizeof(float));
        q.wait_and_throw();
        hq[(0 * kH + 0) * kHD + 17] = std::numeric_limits<float>::quiet_NaN();
        hq[(1 * kH + 3) * kHD + 5] = std::numeric_limits<float>::infinity();
        hq[(2 * kH + 7) * kHD + 255] = -std::numeric_limits<float>::infinity();
        b.Q.up(hq);
        fill_top_blocks(q, b, 60000, true, 0x1835100ULL);
        submit_int8(q, b, 60000, scale, b.out_int8.p);
        submit_int8(q, b, 60000, scale, b.out_int8_b.p);
        q.wait_and_throw();
        const size_t n = static_cast<size_t>(M) * kH * kHD;
        auto got = b.out_int8.down(n);
        auto got2 = b.out_int8_b.down(n);
        bool finite = true, zero_bad = true;
        for (float x : got) if (!std::isfinite(x)) finite = false;
        auto check_zero = [&](int m, int h) {
            for (int d = 0; d < kHD; ++d) {
                if (got[(static_cast<size_t>(m) * kH + h) * kHD + d] != 0.0f) zero_bad = false;
                if (!std::isfinite(got[(static_cast<size_t>(m) * kH + h) * kHD + d])) zero_bad = false;
            }
        };
        check_zero(0, 0); check_zero(1, 3); check_zero(2, 7);
        const bool det = same_bits(got, got2);
        const bool ok = finite && zero_bad && det;
        std::printf("GATE %-8s %-6s M=%d pos0=%d finite=%d zero_bad_heads=%d det=%d => %s\n",
                    "nonfinite", "shared", M, 60000, finite, zero_bad, det, ok ? "PASS" : "FAIL");
        fail += !ok;
    }
    // Exact lossless f16 control is untouched: the candidate is q8_0-only and not wired;
    // verify a deterministic existing f16 sparse-launch control on the same shape.
    {
        constexpr int M = 32;
        Bufs b(q, M, 60000 + M + 8);
        fill_static(q, b, 60000 + M + 8, 0, 0x1836000ULL);
        fill_top_blocks(q, b, 60000, true, 0x1836100ULL);
        // Build F16 K/V cache from q8 codes on host.
        const size_t max_seq = 60000 + M + 8;
        const size_t n = max_seq * kHD;
        auto hk = b.kq8.down(n);
        auto hv = b.vq8.down(n);
        auto hks = b.ksc.down(max_seq * (kHD / 32));
        auto hvs = b.vsc.down(max_seq * (kHD / 32));
        std::vector<sycl::half> k16(n), v16(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t tok = i / kHD;
            const size_t d = i % kHD;
            const size_t so = tok * (kHD / 32) + d / 32;
            k16[i] = static_cast<sycl::half>(static_cast<float>(hk[i]) * static_cast<float>(hks[so]));
            v16[i] = static_cast<sycl::half>(static_cast<float>(hv[i]) * static_cast<float>(hvs[so]));
        }
        Dev<sycl::half> dk16(q, n), dv16(q, n);
        dk16.up(k16); dv16.up(v16);
        Dev<float> o1(q, static_cast<size_t>(M) * kH * kHD), o2(q, static_cast<size_t>(M) * kH * kHD);
        auto launch_f16 = [&](float* dst) {
            launch_qsa_sparse_attn_256<B70_KV_F16, B70_KV_F16>(
                q, b.Q.p, dk16.p, dv16.p, nullptr, nullptr, nullptr, nullptr,
                b.tb.p, dst, M, 60000, kPool, kTopPool, kH, kKV, scale);
        };
        launch_f16(o1.p); q.wait_and_throw();
        launch_f16(o2.p); q.wait_and_throw();
        auto h1 = o1.down(static_cast<size_t>(M) * kH * kHD);
        auto h2 = o2.down(static_cast<size_t>(M) * kH * kHD);
        bool fin = true;
        for (float x : h1) if (!std::isfinite(x)) fin = false;
        const bool exact = same_bits(h1, h2) && fin;
        std::printf("GATE %-8s %-6s M=%d pos0=%d exact_repeat=%d finite=%d => %s\n",
                    "f16ctl", "shared", M, 60000, same_bits(h1, h2), fin, exact ? "PASS" : "FAIL");
        fail += !exact;
    }
    return fail == 0;
}

bool bench(sycl::queue& q, int iters) {
    sycl::queue qp(q.get_context(), q.get_device(),
                   sycl::property_list{sycl::property::queue::in_order{},
                                       sycl::property::queue::enable_profiling{}});
    device_props(q);
    print_kernel_props<QsaSparseAttn256XmxQ8V2Kernel<256, B70_KV_Q8>>(q, "V2 q8_0");
    print_kernel_props<qsa_int8_prefill::Kernel>(q, "INT8 q8_0");

    constexpr int M = 2048;
    const int max_pos = 262000;
    Bufs b(q, M, max_pos + M + 8);
    fill_static(q, b, max_pos + M + 8, 0, 0x1837000ULL);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));

    std::printf("bench M=%d H=%d KV=%d kpool=%d n_top_pool=%d iters=%d\n",
                M, kH, kKV, kPool, kTopPool, iters);
    std::printf("%-7s %-6s %6s %7s %9s %9s %7s %9s %9s %7s %9s %9s %7s\n",
                "pos0", "topk", "union", "u_us", "V2_k", "INT8_k", "k_x", "V2_full", "INT8_full",
                "full_x", "k_gain%", "full_gain%", "det");
    for (int pos0 : {4096, 60000, 262000}) {
        for (bool shared : {true, false}) {
            fill_top_blocks(q, b, pos0, shared, 0x1838000ULL + pos0 + (shared ? 1 : 0));
            launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            q.wait_and_throw();
            const auto ucnt = b.uc.down(1);
            const double u_us = bench_wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
            }, iters, 1);
            const int ni = std::max(4, iters);
            const double v2k = bench_event_us(qp, [&](sycl::queue& qq) {
                return submit_v2(qq, b, pos0, scale, b.out_v2.p);
            }, ni);
            const double i8k = bench_event_us(qp, [&](sycl::queue& qq) {
                return submit_int8(qq, b, pos0, scale, b.out_int8.p);
            }, ni);
            const double v2full = bench_wall_us(q, [&] {
                launch_qsa_tile8_union(q, b.tb.p, b.ug.p, b.um.p, b.uc.p, M, pos0, kPool, kTopPool, kUnionCap);
                submit_v2(q, b, pos0, scale, b.out_v2.p);
            }, ni, 1);
            const double i8full = bench_wall_us(q, [&] {
                submit_int8(q, b, pos0, scale, b.out_int8.p);
            }, ni, 1);
            // Determinism check of the two arms.
            auto ref = b.out_v2.down(static_cast<size_t>(M) * kH * kHD);
            auto got = b.out_int8.down(static_cast<size_t>(M) * kH * kHD);
            submit_int8(q, b, pos0, scale, b.out_int8_b.p);
            q.wait_and_throw();
            auto got2 = b.out_int8_b.down(static_cast<size_t>(M) * kH * kHD);
            const bool det = same_bits(got, got2);
            Stats st = compare_out(ref, got, 2e-2);
            std::printf("%-7d %-6s %6d %7.1f %9.1f %9.1f %7.3f %9.1f %9.1f %7.3f %+8.2f%% %+8.2f%% %7d "
                        "(rel_l2=%.2e max_abs=%.2e)\n",
                        pos0, shared ? "shared" : "random", ucnt[0], u_us, v2k, i8k, v2k / i8k,
                        v2full, i8full, v2full / i8full,
                        100.0 * (v2k - i8k) / v2k, 100.0 * (v2full - i8full) / v2full,
                        det, st.rel_l2, st.max_abs);
            std::fflush(stdout);
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    auto gpus = b70::enumerate_intel_gpus();
    if (gpus.empty()) {
        std::printf("need one Intel GPU, found none\n");
        return 2;
    }
    b70::DeviceContext d(gpus[0], 0);
    const char* mode = argc > 1 ? argv[1] : "gate";
    if (std::strcmp(mode, "bench") == 0) {
        const int iters = argc > 2 ? std::max(1, std::atoi(argv[2])) : 8;
        if (!bench(d.q, iters)) return 1;
        std::printf("INT8 QSA PREFILL PROBE BENCH DONE\n");
        return 0;
    }
    const bool ok = gate(d.q);
    std::printf(ok ? "ALL INT8 QSA PREFILL PROBE GATES PASSED\n"
                   : "INT8 QSA PREFILL PROBE GATE FAILED\n");
    return ok ? 0 : 1;
}
