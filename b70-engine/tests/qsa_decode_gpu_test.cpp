// shared/test_qsa_decode_gpu.cpp — Wave-8Y device gate for b70::qsa_decode (shared/xe2_qsa_decode.hpp).
//
// The tiled QSA decode / verify attention against the shared/xe2_ops.hpp kernels it replaces, bit for bit (0 ULP):
//   dense rows  : launch_gqa_attn_impl (flash-decode split + reduce) / launch_gqa_flash_decode_256_tree;
//   sparse rows : launch_qsa_sparse_attn_256<KVK, KVV, TREE> (16-stream generic kernel), top n_top_pool + tail.
// The reference of every row is the legacy kernel a serial M = 1 decode at that row's position runs, so a row is
// compared against the dense kernel when it does not reach the sparse threshold and against the sparse kernel when
// it does. Covered: M = 1..15 rows (decode, MTP / DFlash-2 verify, prompt tails), DDTree verify blocks (n = 5 / 8,
// branching, chain, star), positions 0..16384 around the dense / sparse switch, the 131072-token fast cap
// (positions 131071/131072/131073 and the pooled-block cap at 32768/32769 blocks), layers without top-k selection,
// FP16 and Q8_0 KV, TP = 1 / 2 / 4 head counts (16/2, 8/1, 4/1), normal and spiky scores.
// Also checked per case: row invariance (row m of an M-row launch == an M = 1 launch at that position), a second run
// gives the same bits, outputs are finite, and the comparator sees a 1-bit flip. Rows where the legacy engine's
// per-launch dense/sparse choice disagreed with M = 1 (verify blocks straddling the switch) are counted separately.
//
// Build (JIT, same precise FP flags as the engine):
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20 -I shared -fp-model=precise -ffp-contract=off \
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//        b70-engine/tests/qsa_decode_gpu_test.cpp -o /tmp/qsa_decode_test
// Run on ONE card:  ZE_AFFINITY_MASK=<card> /tmp/qsa_decode_test [gate | bench [iters] | topk | topkbench [iters] | agg | aggbench [iters]]
// gate forces B70_QSA_FAST=1 and disables the XMX sparse-attn flags so the legacy reference is the exact FP32 path.
// gate exits 0 only when every case has 0 mismatches (prints "GATE ... => PASS").
#include "xe2_qsa_decode.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace b70;
namespace qd = b70::qsa_decode;

namespace {

constexpr int kHD = 256;
constexpr int kPool = 4;
constexpr int kTopPool = 512;          // top_k 2048 / kpool 4
constexpr int kMaxCtx = 524320;        // long sparse rows up to the 524288-token cap
constexpr int kMaxKv = 2;
constexpr int kMaxM = 15;
constexpr int kMaxH = 16;

template <class T>
struct Dev {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& qq, size_t nn) : q(&qq), n(nn) {
        p = sycl::malloc_device<T>(nn ? nn : 1, qq);
        if (!p) throw std::runtime_error("malloc_device failed");
    }
    ~Dev() { if (p) sycl::free(p, *q); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) {
        if (h.size() > n) throw std::runtime_error("upload past the end of a device buffer");
        q->memcpy(p, h.data(), h.size() * sizeof(T));
        q->wait_and_throw();
    }
    std::vector<T> down(size_t cnt) const {
        std::vector<T> h(cnt);
        q->memcpy(h.data(), p, cnt * sizeof(T));
        q->wait_and_throw();
        return h;
    }
    void fill_bytes(int v) {
        q->memset(p, v, n * sizeof(T));
        q->wait_and_throw();
    }
};

int64_t ordered(uint32_t x) {
    return (x & 0x80000000u) ? -static_cast<int64_t>(x & 0x7FFFFFFFu) : static_cast<int64_t>(x);
}
// Bitwise mismatches of b[off .. off+cnt) against a[off .. off+cnt); max ULP distance into *mu.
long long mismatches(const std::vector<float>& a, const std::vector<float>& b, size_t off, size_t cnt, uint32_t* mu) {
    long long bad = 0;
    for (size_t i = off; i < off + cnt; ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x == y) continue;
        ++bad;
        const int64_t d = ordered(x) - ordered(y);
        const uint64_t u = static_cast<uint64_t>(d < 0 ? -d : d);
        const uint32_t uc = u > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(u);
        if (mu && uc > *mu) *mu = uc;
    }
    return bad;
}

struct Tally {
    int cases = 0;
    int failed_cases = 0;
    long long rows = 0;
    long long bad = 0;          // mismatching floats vs the per-row legacy reference
    long long inv_bad = 0;      // mismatching floats vs the M = 1 launch (row invariance)
    long long det_bad = 0;      // second run differs
    long long nonfinite = 0;
    uint32_t max_ulp = 0;
    long long straddle_rows = 0;        // rows the legacy launch sent through the sparse kernel's dense mode
    long long straddle_rows_diff = 0;   // ... whose legacy-launch output differs from the M = 1 reference
    long long sparse_rows = 0, dense_rows = 0, tree_rows = 0;
    long long tree_serial_rows = 0;     // tree rows checked against the gathered-ancestor M = 1 serial oracle
    int refused = 0;                    // boundary cases where the fast path correctly declined (>131072 tokens)
};
Tally g_t;

struct Geo { int H, KV; const char* name; };
const Geo kGeos[] = {{16, 2, "tp1"}, {8, 1, "tp2"}, {4, 1, "tp4"}};

struct TreeShape { int n; int8_t parent[8]; const char* name; };
const TreeShape kTrees[] = {
    {5, {-1, 0, 1, 0, 3, 0, 0, 0}, "br5"},
    {8, {-1, 0, 1, 2, 1, 4, 0, 6}, "br8"},
    {8, {-1, 0, 1, 2, 3, 4, 5, 6}, "chain8"},
    {6, {-1, 0, 0, 0, 0, 0, 0, 0}, "star6"},
};

DdTreePlan make_tree(const TreeShape& s) {
    int8_t depth[8]{}, save[8], restore[8];
    uint8_t anc[8]{};
    for (int r = 0; r < s.n; ++r) {
        save[r] = -1;
        restore[r] = -1;
        if (r == 0) { depth[r] = 0; anc[r] = 1u; continue; }
        const int p = s.parent[r];
        depth[r] = static_cast<int8_t>(depth[p] + 1);
        anc[r] = static_cast<uint8_t>(anc[p] | (1u << r));
    }
    return ddtree_pack(s.parent, depth, anc, save, restore, s.n, s.n - 1);
}

struct World {
    sycl::queue& q;
    std::mt19937 rng{20261208};
    Dev<sycl::half> k16, v16, ksc, vsc;
    Dev<int8_t> k8, v8;
    Dev<uint8_t> v4;
    Dev<uint16_t> ks, vs;
    // DDTree serial oracle: one node's ancestor KV gathered into a contiguous history (same layout as above).
    Dev<sycl::half> gk16, gv16, gksc, gvsc;
    Dev<int8_t> gk8, gv8;
    Dev<uint8_t> gv4;
    Dev<uint16_t> gks, gvs;
    Dev<float> Q, out_d, out_s, out_n, out_n2, out_1, scr_old, scr_new;
    Dev<int32_t> tb, tb1;
    explicit World(sycl::queue& qq)
        : q(qq),
          k16(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD), v16(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD),
          ksc(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 32), vsc(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 32),
          k8(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD), v8(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD),
          v4(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 2),
          ks(qq, b70_kv_sink_elems(1, kMaxKv)), vs(qq, b70_kv_sink_elems(1, kMaxKv)),
          gk16(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD), gv16(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD),
          gksc(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 32), gvsc(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 32),
          gk8(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD), gv8(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD),
          gv4(qq, static_cast<size_t>(kMaxCtx) * kMaxKv * kHD / 2),
          gks(qq, b70_kv_sink_elems(1, kMaxKv)), gvs(qq, b70_kv_sink_elems(1, kMaxKv)),
          Q(qq, static_cast<size_t>(kMaxM) * kMaxH * kHD), out_d(qq, static_cast<size_t>(kMaxM) * kMaxH * kHD),
          out_s(qq, static_cast<size_t>(kMaxM) * kMaxH * kHD), out_n(qq, static_cast<size_t>(kMaxM) * kMaxH * kHD),
          out_n2(qq, static_cast<size_t>(kMaxM) * kMaxH * kHD), out_1(qq, static_cast<size_t>(kMaxH) * kHD),
          scr_old(qq, qd::scratch_floats_needed(kMaxM, kMaxH)), scr_new(qq, qd::scratch_floats_needed(kMaxM, kMaxH)),
          tb(qq, static_cast<size_t>(kMaxM) * kTopPool), tb1(qq, kTopPool) {
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        const size_t n = static_cast<size_t>(kMaxCtx) * kMaxKv * kHD;
        std::vector<sycl::half> h(n);
        for (auto& x : h) x = sycl::half(U(rng));
        k16.up(h);
        for (auto& x : h) x = sycl::half(U(rng));
        v16.up(h);
        std::vector<int8_t> b(n);
        for (auto& x : b) x = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
        k8.up(b);
        for (auto& x : b) x = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
        v8.up(b);
        std::vector<uint8_t> q4(n / 2);
        for (auto& x : q4) x = static_cast<uint8_t>(rng() & 0xFFu);
        v4.up(q4);
        const size_t nsink = b70_kv_sink_elems(1, kMaxKv);
        std::vector<uint16_t> hsink(nsink);
        for (auto& x : hsink) x = b70_kv_f32_to_bf16(0.25f * U(rng));
        ks.up(hsink);
        for (auto& x : hsink) x = b70_kv_f32_to_bf16(0.25f * U(rng));
        vs.up(hsink);
        std::vector<sycl::half> s(n / 32);
        for (auto& x : s) x = sycl::half(0.004f + 0.006f * (1.f + U(rng)));
        ksc.up(s);
        for (auto& x : s) x = sycl::half(0.004f + 0.006f * (1.f + U(rng)));
        vsc.up(s);
    }
};

// Sorted, distinct selection of kTopPool blocks out of [0, nv) (the legacy top-k output format).
std::vector<int32_t> random_selection(std::mt19937& rng, int nv) {
    std::vector<int32_t> all(static_cast<size_t>(nv));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(kTopPool);
    std::sort(all.begin(), all.end());
    return all;
}

struct Case {
    const Geo* geo;
    bool q8;
    int pos0;
    int M;
    const TreeShape* tree;   // nullptr = chain rows
    bool indexer;            // layer computes top blocks (when the launch's last row needs sparse)
    float qscale;
};

template <int KVK, int KVV, bool TREE>
void run_legacy(World& w, const Case& c, const DdTreePlan& tp, bool do_sparse, float scale) {
    constexpr bool Q8 = (KVK != b70::B70_KV_F16);
    const int H = c.geo->H, KV = c.geo->KV;
    const size_t scr_n = w.scr_old.n;
    if constexpr (TREE) {
        launch_gqa_flash_decode_256_tree<KVK, KVV>(w.q, w.Q.p, Q8 ? nullptr : w.k16.p, Q8 ? nullptr : w.v16.p,
                                             Q8 ? w.k8.p : nullptr, Q8 ? w.ksc.p : nullptr,
                                             Q8 ? w.v8.p : nullptr, Q8 ? w.vsc.p : nullptr,
                                             w.out_d.p, w.scr_old.p, scr_n, c.pos0, H, KV, scale, tp);
        if (do_sparse)
            launch_qsa_sparse_attn_256<KVK, KVV, true>(w.q, w.Q.p, Q8 ? nullptr : w.k16.p, Q8 ? nullptr : w.v16.p,
                                                 Q8 ? w.k8.p : nullptr, Q8 ? w.ksc.p : nullptr,
                                                 Q8 ? w.v8.p : nullptr, Q8 ? w.vsc.p : nullptr,
                                                 w.tb.p, w.out_s.p, c.M, c.pos0, kPool, kTopPool, H, KV, scale, tp);
    } else {
        (void)tp;
        launch_gqa_attn_impl<Q8 ? 1 : 0>(w.q, w.Q.p, Q8 ? nullptr : w.k16.p, Q8 ? nullptr : w.v16.p,
                                 Q8 ? w.k8.p : nullptr, Q8 ? w.ksc.p : nullptr,
                                 Q8 ? w.v8.p : nullptr, Q8 ? w.vsc.p : nullptr,
                                 w.out_d.p, c.M, c.pos0, H, KV, kHD, scale, 0, w.scr_old.p, scr_n);
        if (do_sparse)
            launch_qsa_sparse_attn_256<KVK, KVV>(w.q, w.Q.p, Q8 ? nullptr : w.k16.p, Q8 ? nullptr : w.v16.p,
                                           Q8 ? w.k8.p : nullptr, Q8 ? w.ksc.p : nullptr,
                                           Q8 ? w.v8.p : nullptr, Q8 ? w.vsc.p : nullptr,
                                           w.tb.p, w.out_s.p, c.M, c.pos0, kPool, kTopPool, H, KV, scale);
    }
}

bool new_attn(World& w, const Case& c, const float* Qp, const int32_t* tbp, float* outp, int M, int pos0,
              const DdTreePlan* tp, float scale) {
    const int H = c.geo->H, KV = c.geo->KV;
    if (c.q8)
        return qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q8>(w.q, Qp, nullptr, nullptr, w.k8.p, w.ksc.p, w.v8.p, w.vsc.p, tbp, outp,
                                                w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool, H, KV, scale, tp);
    return qd::launch_qsa_decode_attn<b70::B70_KV_F16, b70::B70_KV_F16>(w.q, Qp, w.k16.p, w.v16.p, nullptr, nullptr, nullptr, nullptr, tbp, outp,
                                             w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool, H, KV, scale, tp);
}

// M = 1 launch on the gathered history (w.g*): the serial oracle for one DDTree node.
bool new_attn_gathered(World& w, const Case& c, const float* Qp, const int32_t* tbp, float* outp, int pos, float scale) {
    const int H = c.geo->H, KV = c.geo->KV;
    if (c.q8)
        return qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q8>(w.q, Qp, nullptr, nullptr, w.gk8.p, w.gksc.p, w.gv8.p, w.gvsc.p, tbp, outp,
                                                w.scr_new.p, w.scr_new.n, 1, pos, kPool, kTopPool, H, KV, scale, nullptr);
    return qd::launch_qsa_decode_attn<b70::B70_KV_F16, b70::B70_KV_F16>(w.q, Qp, w.gk16.p, w.gv16.p, nullptr, nullptr, nullptr, nullptr, tbp, outp,
                                             w.scr_new.p, w.scr_new.n, 1, pos, kPool, kTopPool, H, KV, scale, nullptr);
}

// Gather node m's KV history: logical positions < pos0 from the cache as is, logical pos0 + d from the physical slot of
// m's ancestor at depth d (ddt_key_slot), into w.g* (contiguous, logical order). In-order queue.
void gather_tree_history(World& w, const Case& c, const DdTreePlan& tp, int m) {
    const size_t KV = static_cast<size_t>(c.geo->KV);
    const size_t row = KV * kHD, srow = KV * kHD / 32;
    const int d_max = ddt_depth(tp, m);
    auto cp = [&](auto& dst, const auto& src, size_t stride, size_t dst_pos, size_t src_pos, size_t cnt) {
        using T = std::remove_pointer_t<decltype(dst.p)>;
        w.q.memcpy(dst.p + dst_pos * stride, src.p + src_pos * stride, cnt * stride * sizeof(T));
    };
    auto all = [&](size_t dst_pos, size_t src_pos, size_t cnt) {
        if (c.q8) {
            cp(w.gk8, w.k8, row, dst_pos, src_pos, cnt);
            cp(w.gv8, w.v8, row, dst_pos, src_pos, cnt);
            cp(w.gksc, w.ksc, srow, dst_pos, src_pos, cnt);
            cp(w.gvsc, w.vsc, srow, dst_pos, src_pos, cnt);
        } else {
            cp(w.gk16, w.k16, row, dst_pos, src_pos, cnt);
            cp(w.gv16, w.v16, row, dst_pos, src_pos, cnt);
        }
    };
    if (c.pos0 > 0) all(0, 0, static_cast<size_t>(c.pos0));
    for (int d = 0; d <= d_max; ++d) {
        const int lt = c.pos0 + d;
        all(static_cast<size_t>(lt), static_cast<size_t>(ddt_key_slot(tp, m, c.pos0, lt)), 1);
    }
    w.q.wait_and_throw();
}

bool run_case(World& w, const Case& c) {
    const int H = c.geo->H, M = c.M;
    const float scale = 1.0f / 16.0f;
    DdTreePlan tp{};
    if (c.tree) tp = make_tree(*c.tree);
    auto row_off = [&](int m) { return c.tree ? ddt_depth(tp, m) : m; };
    // Engine semantics (Qwen4Graph::run_qsa_block_rank): the indexer runs and the launch is "sparse" when the plan
    // of the launch's last position (pos0 + M - 1) needs sparse attention.
    const QsaKpoolPlan pl = qsa_kpool_plan_chunk(c.pos0, M, kPool, 2048);
    const bool do_sparse = c.indexer && pl.needs_sparse;

    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<float> hq(static_cast<size_t>(M) * H * kHD);
    for (auto& x : hq) x = c.qscale * U(w.rng);
    w.Q.up(hq);
    std::vector<int32_t> htb(static_cast<size_t>(M) * kTopPool, 0);
    std::vector<bool> row_sparse(static_cast<size_t>(M), false);
    for (int m = 0; m < M; ++m) {
        const int seq = c.pos0 + row_off(m) + 1;
        const int nv = seq / kPool;
        if (do_sparse && nv > kTopPool) {
            row_sparse[static_cast<size_t>(m)] = true;
            const auto sel = random_selection(w.rng, nv);
            std::copy(sel.begin(), sel.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
        }
    }
    w.tb.up(htb);
    w.out_d.fill_bytes(0x7f);
    w.out_s.fill_bytes(0x7f);
    w.out_n.fill_bytes(0x7f);
    w.out_n2.fill_bytes(0x7f);

    if (c.q8) {
        if (c.tree) run_legacy<b70::B70_KV_Q8, b70::B70_KV_Q8, true>(w, c, tp, do_sparse, scale);
        else run_legacy<b70::B70_KV_Q8, b70::B70_KV_Q8, false>(w, c, tp, do_sparse, scale);
    } else {
        if (c.tree) run_legacy<b70::B70_KV_F16, b70::B70_KV_F16, true>(w, c, tp, do_sparse, scale);
        else run_legacy<b70::B70_KV_F16, b70::B70_KV_F16, false>(w, c, tp, do_sparse, scale);
    }
    const int32_t* tbp = do_sparse ? w.tb.p : nullptr;
    const DdTreePlan* tpp = c.tree ? &tp : nullptr;
    const bool eligible = qd::fast_attn_eligible_plan(M, c.pos0, kPool, kTopPool, do_sparse, tpp, false);
    if (!new_attn(w, c, w.Q.p, tbp, w.out_n.p, M, c.pos0, tpp, scale)) {
        if (!eligible) {
            // Boundary fallback: the launcher refuses without launching; out stays at the sentinel.
            const auto on0 = w.out_n.down(1);
            uint32_t bits = 0;
            std::memcpy(&bits, &on0[0], 4);
            const bool untouched = (bits == 0x7f7f7f7fu);
            ++g_t.cases;
            ++g_t.refused;
            if (!untouched) {
                std::printf("FAIL fallback wrote output %s %s pos0=%d M=%d\n", c.geo->name, c.q8 ? "q8" : "f16", c.pos0, M);
                ++g_t.failed_cases;
                return false;
            }
            return true;
        }
        std::printf("FAIL launcher refused eligible %s %s pos0=%d M=%d\n", c.geo->name, c.q8 ? "q8" : "f16", c.pos0, M);
        ++g_t.cases;
        ++g_t.failed_cases;
        return false;
    }
    if (!eligible) {
        std::printf("FAIL launcher accepted past cap %s %s pos0=%d M=%d\n", c.geo->name, c.q8 ? "q8" : "f16", c.pos0, M);
        ++g_t.cases;
        ++g_t.failed_cases;
        return false;
    }
    new_attn(w, c, w.Q.p, tbp, w.out_n2.p, M, c.pos0, tpp, scale);
    w.q.wait_and_throw();
    const size_t n_out = static_cast<size_t>(M) * H * kHD;
    const auto od = w.out_d.down(n_out), os = w.out_s.down(n_out), on = w.out_n.down(n_out), on2 = w.out_n2.down(n_out);

    long long bad = 0, inv_bad = 0, nonfin = 0;
    uint32_t mu = 0;
    const size_t row_n = static_cast<size_t>(H) * kHD;
    for (int m = 0; m < M; ++m) {
        const size_t off = static_cast<size_t>(m) * row_n;
        const bool sp = row_sparse[static_cast<size_t>(m)];
        bad += mismatches(sp ? os : od, on, off, row_n, &mu);
        for (size_t i = off; i < off + row_n; ++i) if (!std::isfinite(on[i])) ++nonfin;
        ++g_t.rows;
        (sp ? g_t.sparse_rows : g_t.dense_rows)++;
        if (c.tree) ++g_t.tree_rows;
        // Legacy engine launch: a sparse launch sent non-sparse rows through the sparse kernel's dense mode.
        if (do_sparse && !sp) {
            ++g_t.straddle_rows;
            uint32_t mu2 = 0;
            if (mismatches(od, os, off, row_n, &mu2) != 0) ++g_t.straddle_rows_diff;
        }
    }
    const long long det = mismatches(on, on2, 0, n_out, nullptr);
    // Row invariance: row m of this launch == the M = 1 launch at the row's position. Chain rows read the cache as is;
    // a tree row's keys >= pos0 come from its ancestors, so its serial oracle runs the M = 1 launch on that node's
    // ancestor KV gathered into a contiguous history (gather_tree_history).
    if (c.tree) {
        for (int m = 0; m < M; ++m) {
            const int p = c.pos0 + ddt_depth(tp, m);
            gather_tree_history(w, c, tp, m);
            const int32_t* tb1 = nullptr;
            const QsaKpoolPlan pl1 = qsa_kpool_plan_chunk(p, 1, kPool, 2048);
            if (c.indexer && pl1.needs_sparse) {
                std::vector<int32_t> h1(htb.begin() + static_cast<size_t>(m) * kTopPool,
                                        htb.begin() + static_cast<size_t>(m + 1) * kTopPool);
                w.tb1.up(h1);
                tb1 = w.tb1.p;
            }
            if (!new_attn_gathered(w, c, w.Q.p + static_cast<size_t>(m) * row_n, tb1, w.out_1.p, p, scale)) {
                std::printf("FAIL tree serial oracle refused %s %s pos0=%d row=%d\n", c.geo->name, c.q8 ? "q8" : "f16",
                            c.pos0, m);
                inv_bad += static_cast<long long>(row_n);
                continue;
            }
            const auto o1 = w.out_1.down(row_n);
            ++g_t.tree_serial_rows;
            for (size_t i = 0; i < row_n; ++i) {
                uint32_t x, y;
                std::memcpy(&x, &o1[i], 4);
                std::memcpy(&y, &on[static_cast<size_t>(m) * row_n + i], 4);
                if (x != y) ++inv_bad;
            }
        }
    } else if (M > 1) {
        for (int m = 0; m < M; ++m) {
            const int32_t* tb1 = nullptr;
            const int p = c.pos0 + m;
            const QsaKpoolPlan pl1 = qsa_kpool_plan_chunk(p, 1, kPool, 2048);
            if (c.indexer && pl1.needs_sparse) {
                std::vector<int32_t> h1(htb.begin() + static_cast<size_t>(m) * kTopPool,
                                        htb.begin() + static_cast<size_t>(m + 1) * kTopPool);
                w.tb1.up(h1);
                tb1 = w.tb1.p;
            }
            new_attn(w, c, w.Q.p + static_cast<size_t>(m) * row_n, tb1, w.out_1.p, 1, p, nullptr, scale);
            const auto o1 = w.out_1.down(row_n);
            for (size_t i = 0; i < row_n; ++i) {
                uint32_t x, y;
                std::memcpy(&x, &o1[i], 4);
                std::memcpy(&y, &on[static_cast<size_t>(m) * row_n + i], 4);
                if (x != y) ++inv_bad;
            }
        }
    }
    ++g_t.cases;
    g_t.bad += bad;
    g_t.inv_bad += inv_bad;
    g_t.det_bad += det;
    g_t.nonfinite += nonfin;
    if (mu > g_t.max_ulp) g_t.max_ulp = mu;
    const bool ok = bad == 0 && inv_bad == 0 && det == 0 && nonfin == 0;
    if (!ok) {
        ++g_t.failed_cases;
        std::printf("FAIL %s %s pos0=%d M=%d tree=%s indexer=%d qs=%.1f: bad=%lld max_ulp=%u inv=%lld det=%lld nonfinite=%lld\n",
                    c.geo->name, c.q8 ? "q8" : "f16", c.pos0, M, c.tree ? c.tree->name : "-", c.indexer ? 1 : 0,
                    c.qscale, bad, mu, inv_bad, det, nonfin);
        std::fflush(stdout);
    }
    return ok;
}

bool self_check() {
    std::vector<float> a{1.0f, 2.0f}, b{1.0f, 2.0f};
    uint32_t x;
    std::memcpy(&x, &b[1], 4);
    x ^= 1u;
    std::memcpy(&b[1], &x, 4);
    uint32_t mu = 0;
    const bool ok = mismatches(a, b, 0, 2, &mu) == 1 && mu == 1;
    std::printf("self-check: comparator sees a 1-bit flip: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// ------------------------------------------------------------------------------------------------ bench
struct Flush {
    Dev<float> buf;
    explicit Flush(sycl::queue& q) : buf(q, static_cast<size_t>(48) << 20) {}   // 192 MiB: larger than L2
    void run(sycl::queue& q) {
        float* p = buf.p;
        const size_t n = buf.n;
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = p[i] * 0.5f + 1.0f; });
    }
};

// Parses QSA_BENCH_POS ("a,b,..."): every entry must be a full decimal integer in [0, kMaxCtx - kBenchMaxM]
// (the World KV buffers hold kMaxCtx positions and the bench launches up to kBenchMaxM rows). Fails closed.
constexpr int kBenchMaxM = 8;
bool parse_bench_pos(const char* e, std::vector<int>& out) {
    out.clear();
    const char* c = e;
    while (true) {
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(c, &end, 10);
        if (end == c || errno != 0 || (*end != ',' && *end != '\0') || v < 0 || v > kMaxCtx - kBenchMaxM) {
            std::fprintf(stderr, "QSA_BENCH_POS: bad entry at \"%s\" (need integers in [0, %d], the KV buffer holds %d "
                                 "positions)\n", c, kMaxCtx - kBenchMaxM, kMaxCtx);
            return false;
        }
        out.push_back(static_cast<int>(v));
        if (*end == '\0') break;
        c = end + 1;
    }
    return !out.empty();
}

bool bench(World& w, int iters) {
    if (iters < 1) {
        std::fprintf(stderr, "bench: iters must be >= 1\n");
        return false;
    }
    sycl::queue qp(w.q.get_context(), w.q.get_device(),
                   sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    Flush fl(qp);
    const float scale = 1.0f / 16.0f;
    std::printf("%-4s %-4s %6s %2s %10s %10s %7s %9s %9s %9s %7s %10s %10s %7s %9s\n", "geo", "kv", "pos0", "M",
                "warm_old", "warm_new", "x", "gpu_old", "gpu_new", "new_last", "x", "cold_old", "cold_new", "x", "GB/s_new");
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    // QSA_BENCH_POS=a,b,... limits the positions (default 256,1024,2040,2100,4096,8192,16384).
    std::vector<int> bpos{256, 1024, 2040, 2100, 4096, 8192, 16384};
    if (const char* e = std::getenv("QSA_BENCH_POS")) {
        if (!parse_bench_pos(e, bpos)) return false;
    }
    for (const Geo& g : kGeos) {
        for (int q8 = 0; q8 <= 1; ++q8) {
            for (int pos0 : bpos) {
                for (int M : {1, 2, 4, 8}) {
                    static_assert(8 <= kBenchMaxM, "bench M list vs kBenchMaxM");
                    if (pos0 < 0 || pos0 > kMaxCtx - M) {   // never read past the KV allocation
                        std::printf("SKIPPED %s %s pos0=%d M=%d: outside the %d-position KV buffer\n", g.name,
                                    q8 ? "q8" : "f16", pos0, M, kMaxCtx);
                        continue;
                    }
                    const QsaKpoolPlan pl = qsa_kpool_plan_chunk(pos0, M, kPool, 2048);
                    const bool do_sparse = pl.needs_sparse;
                    std::vector<float> hq(static_cast<size_t>(M) * g.H * kHD);
                    for (auto& x : hq) x = U(w.rng);
                    w.Q.up(hq);
                    std::vector<int32_t> htb(static_cast<size_t>(M) * kTopPool, 0);
                    for (int m = 0; m < M; ++m) {
                        const int nv = (pos0 + m + 1) / kPool;
                        if (do_sparse && nv > kTopPool) {
                            const auto sel = random_selection(w.rng, nv);
                            std::copy(sel.begin(), sel.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
                        }
                    }
                    w.tb.up(htb);
                    auto old_fn = [&](sycl::queue& qq) {
                        if (do_sparse) {
                            if (q8) launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q8>(qq, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, w.v8.p, w.vsc.p,
                                                                     w.tb.p, w.out_s.p, M, pos0, kPool, kTopPool, g.H, g.KV, scale);
                            else launch_qsa_sparse_attn_256<b70::B70_KV_F16, b70::B70_KV_F16>(qq, w.Q.p, w.k16.p, w.v16.p, nullptr, nullptr, nullptr, nullptr,
                                                                   w.tb.p, w.out_s.p, M, pos0, kPool, kTopPool, g.H, g.KV, scale);
                        } else {
                            if (q8) launch_gqa_attn_impl<1>(qq, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, w.v8.p, w.vsc.p,
                                                               w.out_d.p, M, pos0, g.H, g.KV, kHD, scale, 0, w.scr_old.p, w.scr_old.n);
                            else launch_gqa_attn_impl<0>(qq, w.Q.p, w.k16.p, w.v16.p, nullptr, nullptr, nullptr, nullptr,
                                                             w.out_d.p, M, pos0, g.H, g.KV, kHD, scale, 0, w.scr_old.p, w.scr_old.n);
                        }
                    };
                    bool new_refused = false;   // any fast launch that declined (nothing submitted)
                    auto new_fn = [&](sycl::queue& qq) {
                        const int32_t* tbp = do_sparse ? w.tb.p : nullptr;
                        bool fired;
                        if (q8) fired = qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q8>(qq, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, w.v8.p, w.vsc.p, tbp,
                                                                 w.out_n.p, w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool,
                                                                 g.H, g.KV, scale);
                        else fired = qd::launch_qsa_decode_attn<b70::B70_KV_F16, b70::B70_KV_F16>(qq, w.Q.p, w.k16.p, w.v16.p, nullptr, nullptr, nullptr, nullptr, tbp,
                                                               w.out_n.p, w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool,
                                                               g.H, g.KV, scale);
                        if (!fired) new_refused = true;
                    };
                    new_fn(w.q);   // probe: a refused fast path has nothing to time
                    w.q.wait_and_throw();
                    if (new_refused) {
                        std::printf("SKIPPED %s %s pos0=%d M=%d: fast path declined (no ratio)\n", g.name, q8 ? "q8" : "f16",
                                    pos0, M);
                        std::fflush(stdout);
                        continue;
                    }
                    auto warm = [&](auto&& fn) {
                        for (int i = 0; i < 5; ++i) fn(w.q);
                        w.q.wait_and_throw();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < iters; ++i) fn(w.q);
                        w.q.wait_and_throw();
                        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                    };
                    // Cold: L2 flushed before each launch; GPU time of the attention kernels only (event profiling).
                    auto cold = [&](auto&& fn, long& n_ev) {
                        double tot = 0.0;
                        n_ev = 0;
                        const int n = std::max(5, iters / 10);
                        for (int i = 0; i < n; ++i) {
                            fl.run(qp);
                            ProfAccum acc("bench", true);
                            {
                                ScopedProfSink sink(&acc, "attn", 0.0);
                                fn(qp);
                            }
                            qp.wait_and_throw();
                            n_ev += static_cast<long>(acc.pending.size());
                            for (auto& rec : acc.pending) {
                                const auto st = rec.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                                const auto en = rec.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                                tot += static_cast<double>(en - st) * 1e-6;   // ms
                            }
                        }
                        return tot * 1e3 / n;
                    };
                    // Warm GPU time (event profiling, no flush): total, and the launch's last kernel alone (the merge when
                    // the new path needs one), so launch overhead and the merge are visible separately.
                    auto gpu = [&](auto&& fn, double& last_us, long& n_ev) {
                        double tot = 0.0, last = 0.0;
                        n_ev = 0;
                        for (int i = 0; i < 5; ++i) fn(qp);
                        qp.wait_and_throw();
                        for (int i = 0; i < iters; ++i) {
                            ProfAccum acc("bench", true);
                            {
                                ScopedProfSink sink(&acc, "attn", 0.0);
                                fn(qp);
                            }
                            qp.wait_and_throw();
                            n_ev += static_cast<long>(acc.pending.size());
                            for (size_t r = 0; r < acc.pending.size(); ++r) {
                                const auto& ev = acc.pending[r].ev;
                                const auto st = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                                const auto en = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                                const double us = static_cast<double>(en - st) * 1e-3;
                                tot += us;
                                if (r + 1 == acc.pending.size() && r > 0) last += us;
                            }
                        }
                        last_us = last / iters;
                        return tot / iters;
                    };
                    const double wo = warm(old_fn), wn = warm(new_fn), wo2 = warm(old_fn), wn2 = warm(new_fn);
                    double lo_unused = 0.0, ln = 0.0;
                    long ev_go = 0, ev_gn = 0, ev_co = 0, ev_cn = 0;
                    const double go = gpu(old_fn, lo_unused, ev_go), gn = gpu(new_fn, ln, ev_gn);
                    const double co = cold(old_fn, ev_co), cn = cold(new_fn, ev_cn);
                    if (new_refused || ev_go < 1 || ev_gn < 1 || ev_co < 1 || ev_cn < 1 || !(wn > 0.0 && wn2 > 0.0)) {
                        std::printf("SKIPPED %s %s pos0=%d M=%d: no timed submission (refused=%d events old/new %ld/%ld, "
                                    "cold %ld/%ld); no ratio\n", g.name, q8 ? "q8" : "f16", pos0, M, new_refused ? 1 : 0,
                                    ev_go, ev_gn, ev_co, ev_cn);
                        std::fflush(stdout);
                        continue;
                    }
                    const double WO = 0.5 * (wo + wo2), WN = 0.5 * (wn + wn2);
                    const double avg_ctx = do_sparse ? 2048.0 + 2.0 : pos0 + 0.5 * (M + 1);
                    const double bytes = 2.0 * avg_ctx * g.KV * kHD * (q8 ? 1.0625 : 2.0);
                    std::printf("%-4s %-4s %6d %2d %10.2f %10.2f %6.2fx %9.2f %9.2f %9.2f %6.2fx %10.2f %10.2f %6.2fx %9.1f\n",
                                g.name, q8 ? "q8" : "f16", pos0, M, WO, WN, WO / WN, go, gn, ln, go / gn, co, cn, co / cn,
                                bytes / cn * 1e-3);
                    std::fflush(stdout);
                }
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ top-k selection
// qd::launch_qsa_topk_fast against launch_qsa_topk_blocks / launch_qsa_topk_blocks_tree, byte for byte over the whole
// top_blocks buffer (rows the kernel must not write keep their sentinel in both). Score shapes: uniform, heavy ties
// (a handful of distinct values), mostly zero / negative (fewer positives than n_top_pool), all equal, NaN and inf
// sprinkled, and engine-like (positive, close exponents).
struct TopkTally { int cases = 0, failed = 0, refused = 0; long long rows = 0, bad = 0; };
TopkTally g_k;

void fill_scores(std::mt19937& rng, std::vector<float>& h, int kind) {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    for (auto& x : h) {
        switch (kind) {
            case 0: x = 4.0f * U(rng) - 1.0f; break;                                   // uniform, some <= 0
            case 1: x = static_cast<float>(rng() % 7u) * 0.25f; break;                 // heavy ties incl. 0
            case 2: x = (rng() % 8u == 0u) ? U(rng) : -U(rng); break;                  // ~1/8 positive
            case 3: x = 0.375f; break;                                                 // all equal
            case 4: {
                const uint32_t r = rng() % 64u;
                x = r == 0 ? std::numeric_limits<float>::quiet_NaN() : r == 1 ? std::numeric_limits<float>::infinity()
                  : r == 2 ? -std::numeric_limits<float>::infinity() : U(rng);
                break;
            }
            default: x = 1.0f + 0.01f * U(rng); break;                                 // engine-like
        }
    }
}

bool topk_case(sycl::queue& q, Dev<float>& sc, Dev<int32_t>& tb_old, Dev<int32_t>& tb_new, std::mt19937& rng,
               int pos0, int rows, const TreeShape* ts, int kind) {
    DdTreePlan tp{};
    if (ts) tp = make_tree(*ts);
    const QsaKpoolPlan pl = qsa_kpool_plan_chunk(pos0, rows, kPool, 2048);
    const int stride = pl.nv_blocks;
    const size_t n_sc = static_cast<size_t>(rows) * static_cast<size_t>(stride);
    if (n_sc > sc.n || static_cast<size_t>(rows) * kTopPool > tb_old.n) throw std::runtime_error("topk buffers");
    std::vector<float> h(n_sc);
    fill_scores(rng, h, kind);
    sc.up(h);
    tb_old.fill_bytes(0x5a);
    tb_new.fill_bytes(0x5a);
    if (ts) launch_qsa_topk_blocks_tree(q, sc.p, tb_old.p, pos0, kPool, kTopPool, stride, tp);
    else launch_qsa_topk_blocks(q, sc.p, tb_old.p, rows, pos0, kPool, kTopPool, stride);
    const bool want_fast = qd::fast_topk_eligible(rows, pos0, kPool, stride, ts ? &tp : nullptr);
    const bool launched = qd::launch_qsa_topk_fast(q, sc.p, tb_new.p, rows, pos0, kPool, kTopPool, stride, ts ? &tp : nullptr);
    q.wait_and_throw();
    ++g_k.cases;
    g_k.rows += rows;
    if (!want_fast) {
        if (launched) {
            ++g_k.failed;
            std::printf("FAIL topk launcher accepted past 32768-block cap pos0=%d rows=%d\n", pos0, rows);
            return false;
        }
        const auto b = tb_new.down(static_cast<size_t>(rows) * kTopPool);
        long long touched = 0;
        for (int32_t v : b) touched += (v != static_cast<int32_t>(0x5a5a5a5au));
        ++g_k.refused;
        if (touched) {
            ++g_k.failed;
            std::printf("FAIL refused topk wrote %lld entries pos0=%d rows=%d\n", touched, pos0, rows);
            return false;
        }
        return true;
    }
    if (!launched) {
        ++g_k.failed;
        std::printf("FAIL topk launcher refused eligible pos0=%d rows=%d\n", pos0, rows);
        return false;
    }
    const auto a = tb_old.down(static_cast<size_t>(rows) * kTopPool), b = tb_new.down(static_cast<size_t>(rows) * kTopPool);
    long long bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += (a[i] != b[i]);
    g_k.bad += bad;
    if (bad) {
        ++g_k.failed;
        std::printf("FAIL topk pos0=%d rows=%d tree=%s kind=%d mismatching entries=%lld\n", pos0, rows, ts ? ts->name : "-",
                    kind, bad);
        std::fflush(stdout);
    }
    return bad == 0;
}

bool topk_gate(sycl::queue& q) {
    std::mt19937 rng(77);
    const int kMaxRowsT = 64;
    const int kMaxNv = 131200 / kPool + 64;
    Dev<float> sc(q, static_cast<size_t>(kMaxRowsT) * kMaxNv);
    Dev<int32_t> tb_old(q, static_cast<size_t>(kMaxRowsT) * kTopPool), tb_new(q, static_cast<size_t>(kMaxRowsT) * kTopPool);
    bool ok = true;
    const int positions[] = {2044, 2047, 2048, 2051, 2052, 2100, 3000, 4095, 4096, 4097, 5000, 8191, 8192, 8195, 12345,
                             16384, 20000, 32700, 32767, 32768, 40000, 65535, 65536, 100000, 131000,
                             131067, 131068, 131071, 131072, 131073, 131074, 131075};
    for (int pos0 : positions) {
        for (int rows : {1, 2, 3, 4, 8, 15, 64}) {
            if (rows == 64 && pos0 > 33000) continue;
            for (int kind = 0; kind < 6; ++kind) ok = topk_case(q, sc, tb_old, tb_new, rng, pos0, rows, nullptr, kind) && ok;
        }
        for (const TreeShape& ts : kTrees)
            for (int kind : {0, 1, 5}) ok = topk_case(q, sc, tb_old, tb_new, rng, pos0, ts.n, &ts, kind) && ok;
    }
    std::printf("TOPK cases=%d failed=%d refused_over_cap=%d rows=%lld mismatching_entries=%lld => %s\n", g_k.cases,
                g_k.failed, g_k.refused, g_k.rows, g_k.bad, (ok && g_k.failed == 0 && g_k.bad == 0) ? "PASS" : "FAIL");
    return ok && g_k.failed == 0 && g_k.bad == 0;
}

// ------------------------------------------------------------------------------------------------ agg top-k
// Subgroup-aggregated histogram atomics (B70_QSA_TOPK_AGG=1) parity gate: byte-identical outputs vs
// the default-off legacy kernels and the host references over uniform, tie-heavy, all-zero, NaN/inf
// and engine-like QSA score rows for M=1..64, single-shot/chunk/merge/DDTree, and both bit widths.
struct AggTally { int cases = 0, failed = 0; long long rows = 0, mismatches = 0; };
AggTally g_a;

// Deterministic engine-like score row: four 128-dim Gaussian query/key heads, per-head ReLU, sum,
// 1/sqrt(128) scale (same fixture as b70-engine/tests/qsa_topk_census.cpp).
void fill_engine_like_row(std::vector<float>& row, int n, uint32_t seed) {
    constexpr int D = 128, kHeads = 4;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float q[kHeads][D];
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < D; ++d) q[h][d] = nd(rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    row.resize(static_cast<size_t>(n));
    float k[D];
    for (int b = 0; b < n; ++b) {
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            k[d] = nd(rng);
            ss += k[d] * k[d];
        }
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        float total = 0.0f;
        for (int h = 0; h < kHeads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q[h][d] * k[d] * inv;
            if (dot > 0.0f) total += dot;
        }
        row[static_cast<size_t>(b)] = total * scale;
    }
}

// kind: 0 uniform (-1..1), 1 tie-heavy, 2 all-zero, 3 NaN/inf, 4 engine-like, 5 uniform positive.
void fill_agg_matrix(std::vector<float>& h, int rows, int n, int kind, uint32_t seed) {
    h.resize(static_cast<size_t>(rows) * n);
    if (kind == 4) {
        std::vector<float> scan;
        for (int r = 0; r < rows; ++r) {
            if (rows > 8) {
                if (r == 0) fill_engine_like_row(scan, n, seed);
                std::copy(scan.begin(), scan.end(), h.begin() + static_cast<size_t>(r) * n);
            } else {
                fill_engine_like_row(scan, n, seed + static_cast<uint32_t>(r) * 977u);
                std::copy(scan.begin(), scan.end(), h.begin() + static_cast<size_t>(r) * n);
            }
        }
        return;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    for (size_t i = 0; i < h.size(); ++i) {
        switch (kind) {
            case 0: h[i] = 4.0f * U(rng) - 1.0f; break;
            case 1: h[i] = static_cast<float>(rng() % 7u) * 0.25f; break;
            case 2: h[i] = 0.0f; break;
            case 3: {
                const uint32_t r = rng() % 64u;
                h[i] = r == 0 ? std::numeric_limits<float>::quiet_NaN() : r == 1 ? std::numeric_limits<float>::infinity()
                     : r == 2 ? -std::numeric_limits<float>::infinity() : 0.25f + 0.5f * U(rng);
                break;
            }
            default: h[i] = U(rng); break;
        }
    }
}

bool agg_compare(const char* what, const std::vector<int32_t>& legacy, const std::vector<int32_t>& agg,
                 int rows, const std::vector<int32_t>* host = nullptr) {
    long long bad = 0, hbad = 0;
    for (size_t i = 0; i < legacy.size(); ++i) bad += legacy[i] != agg[i];
    if (host) for (size_t i = 0; i < legacy.size() && i < host->size(); ++i) hbad += (*host)[i] != legacy[i];
    g_a.cases++;
    g_a.rows += rows;
    g_a.mismatches += bad + hbad;
    if (bad || hbad) {
        g_a.failed++;
        std::printf("FAIL agg %s: legacy-vs-agg=%lld host-vs-legacy=%lld\n", what, bad, hbad);
        return false;
    }
    return true;
}

bool agg_set(bool on) {
    setenv("B70_QSA_TOPK_AGG", on ? "1" : "0", 1);
    return true;
}

bool agg_gate(sycl::queue& q) {
    setenv("B70_QSA_TOPK_FAST", "1", 1);
    setenv("B70_QSA_IDX_DECODE_SCALAR", "0", 1);
    setenv("B70_QSA_FAST", "1", 1);
    (void)agg_set(false);
    const int kMaxM = 64;
    Dev<float> sc(q, static_cast<size_t>(kMaxM) * 65536);
    Dev<int32_t> out0(q, static_cast<size_t>(kMaxM) * kTopPool);
    Dev<int32_t> out1(q, static_cast<size_t>(kMaxM) * kTopPool);
    Dev<int32_t> cb0(q, static_cast<size_t>(kMaxM) * 4096);
    Dev<int32_t> cb1(q, static_cast<size_t>(kMaxM) * 4096);
    Dev<float> cs0(q, static_cast<size_t>(kMaxM) * 4096);
    Dev<float> cs1(q, static_cast<size_t>(kMaxM) * 4096);
    bool ok = true;
    char tag[160];

    // 1. Direct per-SG decode/verify single-shot (B70_QSA_IDX_DECODE_SCALAR path).
    for (int M : {1, 4}) {
        for (int pos0 : {2044, 16383, 131000, 261999}) {
            for (int kind = 0; kind < 6; ++kind) {
                const int nv_max = (pos0 + M) / kPool;
                const int stride = std::max(1, nv_max) + 4;
                std::vector<float> h;
                fill_agg_matrix(h, M, stride, kind, 1000u + kind * 17u + pos0);
                sc.up(h);
                out0.fill_bytes(0x5a);
                out1.fill_bytes(0x5a);
                (void)agg_set(false);
                launch_qsa_topk_blocks_decode_persg(q, sc.p, out0.p, M, pos0, kPool, kTopPool, stride);
                (void)agg_set(true);
                launch_qsa_topk_blocks_decode_persg(q, sc.p, out1.p, M, pos0, kPool, kTopPool, stride);
                q.wait_and_throw();
                const auto a = out0.down(static_cast<size_t>(M) * kTopPool);
                const auto b = out1.down(static_cast<size_t>(M) * kTopPool);
                std::vector<int32_t> host(a.size(), static_cast<int32_t>(0x5a5a5a5a));
                for (int m = 0; m < M; ++m) {
                    const int nv = (pos0 + m + 1) / kPool;
                    b70::qsa_topk_global_ref(h.data() + static_cast<size_t>(m) * stride, nv, kTopPool,
                                             host.data() + static_cast<size_t>(m) * kTopPool);
                }
                std::snprintf(tag, sizeof tag, "blocks_persg M=%d pos0=%d kind=%d", M, pos0, kind);
                ok = agg_compare(tag, a, b, M, &host) && ok;
            }
        }
    }

    // 2. Direct chunk-persg + merge pipeline (chunk order, candidate layout, merge radix).
    struct ChunkShape { int M, pos0, cap; };
    const ChunkShape shapes[] = {{1, 16383, 2048}, {1, 412484, 65536}, {5, 261999, 32768}, {64, 412000, 65536}};
    for (const ChunkShape& s : shapes) {
        const int nv_max = (s.pos0 + s.M) / kPool;
        const int n_chunks = (nv_max + s.cap - 1) / s.cap;
        int cand_w = 0;
        for (int c = 0; c < n_chunks; ++c) cand_w += b70::qsa_chunk_cand_count(nv_max, s.cap, c, kTopPool);
        if (cand_w <= 0 || static_cast<size_t>(s.M) * cand_w > cb0.n) {
            std::printf("FAIL agg chunk shape cand_w=%d M=%d exceeds buffers\n", cand_w, s.M);
            return false;
        }
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<float> full;
            fill_agg_matrix(full, s.M, nv_max, kind, 2000u + kind * 31u + s.pos0);
            std::vector<int32_t> ref(static_cast<size_t>(s.M) * kTopPool, static_cast<int32_t>(0x5a5a5a5a));
            for (int m = 0; m < s.M; ++m) {
                const int nv = (s.pos0 + m + 1) / kPool;
                b70::qsa_topk_chunked_ref(full.data() + static_cast<size_t>(m) * nv_max, nv, kTopPool,
                                          s.cap, n_chunks, ref.data() + static_cast<size_t>(m) * kTopPool);
            }
            std::vector<int32_t> outs[2];
            for (int arm = 0; arm < 2; ++arm) {
                (void)agg_set(arm != 0);
                cs0.fill_bytes(0x7f);
                cb0.fill_bytes(0x5a);
                for (int c = 0; c < n_chunks; ++c) {
                    std::vector<float> chunk(static_cast<size_t>(s.M) * s.cap, 0.0f);
                    const int lo = c * s.cap;
                    const int hi = std::min(nv_max, lo + s.cap);
                    for (int m = 0; m < s.M; ++m) {
                        const int nvi = (s.pos0 + m + 1) / kPool;
                        const int hi_m = std::min(nvi, lo + s.cap);
                        for (int b = lo; b < hi_m; ++b)
                            chunk[static_cast<size_t>(m) * s.cap + (b - lo)] =
                                full[static_cast<size_t>(m) * nv_max + b];
                    }
                    (void)hi;
                    sc.up(chunk);
                    launch_qsa_topk_chunk_decode_persg(q, sc.p, cs0.p, cb0.p, s.M, s.pos0, kPool, kTopPool,
                                                       s.cap, cand_w, lo);
                }
                out0.fill_bytes(0x5a);
                launch_qsa_merge(q, cs0.p, cb0.p, out0.p, s.M, s.pos0, kPool, kTopPool, s.cap, cand_w, n_chunks);
                q.wait_and_throw();
                outs[arm] = out0.down(static_cast<size_t>(s.M) * kTopPool);
            }
            std::snprintf(tag, sizeof tag, "chunk_persg M=%d pos0=%d cap=%d kind=%d", s.M, s.pos0, s.cap, kind);
            ok = agg_compare(tag, outs[0], outs[1], s.M, &ref) && ok;
        }
    }

    // 3. Legacy single-shot qsa_radix_select_wg<8> (WG=256 shared histogram, BITS=8).
    for (int M : {1, 8, 64}) {
        for (int pos0 : {16383, 131000}) {
            for (int kind = 0; kind < 6; ++kind) {
                const int nv_max = (pos0 + M) / kPool;
                const int stride = nv_max + 4;
                if (static_cast<size_t>(M) * stride > sc.n) continue;
                std::vector<float> h;
                fill_agg_matrix(h, M, stride, kind, 3000u + kind * 13u + pos0);
                sc.up(h);
                out0.fill_bytes(0x5a);
                out1.fill_bytes(0x5a);
                (void)agg_set(false);
                launch_qsa_topk_blocks(q, sc.p, out0.p, M, pos0, kPool, kTopPool, stride);
                (void)agg_set(true);
                launch_qsa_topk_blocks(q, sc.p, out1.p, M, pos0, kPool, kTopPool, stride);
                q.wait_and_throw();
                const auto a = out0.down(static_cast<size_t>(M) * kTopPool);
                const auto b = out1.down(static_cast<size_t>(M) * kTopPool);
                std::vector<int32_t> host(a.size(), static_cast<int32_t>(0x5a5a5a5a));
                for (int m = 0; m < M; ++m) {
                    const int nv = (pos0 + m + 1) / kPool;
                    b70::qsa_topk_global_ref(h.data() + static_cast<size_t>(m) * stride, nv, kTopPool,
                                             host.data() + static_cast<size_t>(m) * kTopPool);
                }
                std::snprintf(tag, sizeof tag, "blocks_legacy M=%d pos0=%d kind=%d", M, pos0, kind);
                ok = agg_compare(tag, a, b, M, &host) && ok;
            }
        }
    }

    // 4. Legacy chunk qsa_radix_select_wg<4> + merge for M <= 8 (B70_QSA_TOPK_FAST=1 routes only
    // M > 8 to the per-SG chunk kernel).
    for (int M : {1, 8}) {
        for (int pos0 : {16383, 131000}) {
            const int cap = 2048;
            const int nv_max = (pos0 + M) / kPool;
            const int n_chunks = (nv_max + cap - 1) / cap;
            int cand_w = 0;
            for (int c = 0; c < n_chunks; ++c) cand_w += b70::qsa_chunk_cand_count(nv_max, cap, c, kTopPool);
            if (static_cast<size_t>(M) * cand_w > cb0.n) continue;
            for (int kind : {0, 1, 3, 4}) {
                std::vector<float> full;
                fill_agg_matrix(full, M, nv_max, kind, 4000u + kind * 19u + pos0);
                std::vector<int32_t> ref(static_cast<size_t>(M) * kTopPool, static_cast<int32_t>(0x5a5a5a5a));
                for (int m = 0; m < M; ++m) {
                    const int nv = (pos0 + m + 1) / kPool;
                    b70::qsa_topk_chunked_ref(full.data() + static_cast<size_t>(m) * nv_max, nv, kTopPool,
                                              cap, n_chunks, ref.data() + static_cast<size_t>(m) * kTopPool);
                }
                std::vector<int32_t> outs[2];
                for (int arm = 0; arm < 2; ++arm) {
                    (void)agg_set(arm != 0);
                    cs0.fill_bytes(0x7f);
                    cb0.fill_bytes(0x5a);
                    for (int c = 0; c < n_chunks; ++c) {
                        std::vector<float> chunk(static_cast<size_t>(M) * cap, 0.0f);
                        const int lo = c * cap;
                        for (int m = 0; m < M; ++m) {
                            const int nvi = (pos0 + m + 1) / kPool;
                            const int hi_m = std::min(nvi, lo + cap);
                            for (int b = lo; b < hi_m; ++b)
                                chunk[static_cast<size_t>(m) * cap + (b - lo)] =
                                    full[static_cast<size_t>(m) * nv_max + b];
                        }
                        sc.up(chunk);
                        launch_qsa_topk_chunk(q, sc.p, cs0.p, cb0.p, M, pos0, kPool, kTopPool, cap, cand_w, lo);
                    }
                    out0.fill_bytes(0x5a);
                    launch_qsa_merge(q, cs0.p, cb0.p, out0.p, M, pos0, kPool, kTopPool, cap, cand_w, n_chunks);
                    q.wait_and_throw();
                    outs[arm] = out0.down(static_cast<size_t>(M) * kTopPool);
                }
                std::snprintf(tag, sizeof tag, "chunk_legacy M=%d pos0=%d kind=%d", M, pos0, kind);
                ok = agg_compare(tag, outs[0], outs[1], M, &ref) && ok;
            }
        }
    }

    // 5. DDTree single-shot + chunk tree path (M = tree.n).
    {
        const TreeShape& ts = kTrees[0];
        const DdTreePlan tp = make_tree(ts);
        for (int pos0 : {16383, 131000}) {
            int depth_max = 0;
            for (int m = 0; m < ts.n; ++m) depth_max = std::max(depth_max, static_cast<int>(ddt_depth(tp, m)));
            const int nv_max = (pos0 + depth_max + 1) / kPool;
            const int stride = nv_max + 4;
            for (int kind : {0, 1, 4}) {
                std::vector<float> h;
                fill_agg_matrix(h, ts.n, stride, kind, 5000u + kind * 23u + pos0);
                sc.up(h);
                out0.fill_bytes(0x5a);
                out1.fill_bytes(0x5a);
                (void)agg_set(false);
                launch_qsa_topk_blocks_tree(q, sc.p, out0.p, pos0, kPool, kTopPool, stride, tp);
                (void)agg_set(true);
                launch_qsa_topk_blocks_tree(q, sc.p, out1.p, pos0, kPool, kTopPool, stride, tp);
                q.wait_and_throw();
                const auto a = out0.down(static_cast<size_t>(ts.n) * kTopPool);
                const auto b = out1.down(static_cast<size_t>(ts.n) * kTopPool);
                std::vector<int32_t> host(a.size(), static_cast<int32_t>(0x5a5a5a5a));
                for (int m = 0; m < ts.n; ++m) {
                    const int nv = (pos0 + ddt_depth(tp, m) + 1) / kPool;
                    b70::qsa_topk_global_ref(h.data() + static_cast<size_t>(m) * stride, nv, kTopPool,
                                             host.data() + static_cast<size_t>(m) * kTopPool);
                }
                std::snprintf(tag, sizeof tag, "blocks_tree pos0=%d kind=%d", pos0, kind);
                ok = agg_compare(tag, a, b, ts.n, &host) && ok;

                // Tree chunk (legacy WG=256 BITS=4 for M=tree.n <= 8) + merge tree.
                const int cap = 2048;
                const int n_chunks = (nv_max + cap - 1) / cap;
                int cand_w = 0;
                for (int c = 0; c < n_chunks; ++c) cand_w += b70::qsa_chunk_cand_count(nv_max, cap, c, kTopPool);
                if (static_cast<size_t>(ts.n) * cand_w > cb0.n) continue;
                std::vector<int32_t> ref(static_cast<size_t>(ts.n) * kTopPool, static_cast<int32_t>(0x5a5a5a5a));
                for (int m = 0; m < ts.n; ++m) {
                    const int nv = (pos0 + ddt_depth(tp, m) + 1) / kPool;
                    b70::qsa_topk_chunked_ref(h.data() + static_cast<size_t>(m) * stride, nv, kTopPool, cap,
                                              n_chunks, ref.data() + static_cast<size_t>(m) * kTopPool);
                }
                std::vector<int32_t> outs[2];
                for (int arm = 0; arm < 2; ++arm) {
                    (void)agg_set(arm != 0);
                    cs0.fill_bytes(0x7f);
                    cb0.fill_bytes(0x5a);
                    for (int c = 0; c < n_chunks; ++c) {
                        std::vector<float> chunk(static_cast<size_t>(ts.n) * cap, 0.0f);
                        const int lo = c * cap;
                        for (int m = 0; m < ts.n; ++m) {
                            const int nvi = (pos0 + ddt_depth(tp, m) + 1) / kPool;
                            const int hi_m = std::min(nvi, lo + cap);
                            for (int b = lo; b < hi_m; ++b)
                                chunk[static_cast<size_t>(m) * cap + (b - lo)] =
                                    h[static_cast<size_t>(m) * stride + b];
                        }
                        sc.up(chunk);
                        launch_qsa_topk_chunk_tree(q, sc.p, cs0.p, cb0.p, pos0, kPool, kTopPool, cap, cand_w, lo, tp);
                    }
                    out0.fill_bytes(0x5a);
                    launch_qsa_merge_tree(q, cs0.p, cb0.p, out0.p, pos0, kPool, kTopPool, cap, cand_w, n_chunks, tp);
                    q.wait_and_throw();
                    outs[arm] = out0.down(static_cast<size_t>(ts.n) * kTopPool);
                }
                std::snprintf(tag, sizeof tag, "chunk_tree pos0=%d kind=%d", pos0, kind);
                ok = agg_compare(tag, outs[0], outs[1], ts.n, &ref) && ok;
            }
        }
    }
    (void)agg_set(false);
    const bool pass = ok && g_a.failed == 0 && g_a.mismatches == 0;
    std::printf("TOPKAGG cases=%d failed=%d rows=%lld mismatching_entries=%lld => %s\n", g_a.cases, g_a.failed,
                g_a.rows, g_a.mismatches, pass ? "PASS" : "FAIL");
    return pass;
}

// Microbench exact chunk-persg and qsa_radix_select_wg<8> (legacy single-shot) at M=1 and M=256.
void agg_bench(sycl::queue& q0, int iters) {
    if (iters < 1) {
        std::fprintf(stderr, "aggbench: iters must be >= 1\n");
        return;
    }
    setenv("B70_QSA_TOPK_FAST", "1", 1);
    setenv("B70_QSA_IDX_DECODE_SCALAR", "0", 1);
    setenv("B70_QSA_FAST", "1", 1);
    sycl::queue q(q0.get_context(), q0.get_device(),
                  sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    constexpr int kMaxM = 256;
    Dev<float> score(q, static_cast<size_t>(kMaxM) * 65536);
    Dev<int32_t> top(q, static_cast<size_t>(kMaxM) * kTopPool);
    Dev<float> cs(q, static_cast<size_t>(kMaxM) * 1024);
    Dev<int32_t> cb(q, static_cast<size_t>(kMaxM) * 1024);
    auto gpu_us = [&](auto&& fn, long& n_ev) {
        for (int i = 0; i < 3; ++i) fn();
        q.wait_and_throw();
        double tot = 0.0;
        n_ev = 0;
        for (int i = 0; i < iters; ++i) {
            ProfAccum acc("bench", true);
            {
                ScopedProfSink sink(&acc, "topkagg", 0.0);
                fn();
            }
            q.wait_and_throw();
            n_ev += static_cast<long>(acc.pending.size());
            for (auto& rec : acc.pending) {
                const auto st = rec.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto en = rec.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                tot += static_cast<double>(en - st) * 1e-3;
            }
        }
        return tot / iters;
    };
    std::printf("%-14s %4s %12s %10s %10s %7s\n", "kernel", "M", "shape", "legacy_us", "agg_us", "x");
    const char* kind_names[] = {"uniform", "tie-heavy", "engine-like"};
    const int kinds[] = {0, 1, 4};
    // chunk-persg at 262K decode (chunk 0, n_loc=65500..65536), cap=65536.
    for (int M : {1, 256}) {
        for (int ki = 0; ki < 3; ++ki) {
            const int kind = kinds[ki];
            const int pos0 = 261999;
            const int cap = 65536;
            const int cand_w = 1024;
            std::vector<float> row, h;
            fill_agg_matrix(row, 1, cap, kind, 6000u + kind);
            h.resize(static_cast<size_t>(M) * cap);
            for (int m = 0; m < M; ++m)
                std::copy(row.begin(), row.end(), h.begin() + static_cast<size_t>(m) * cap);
            score.up(h);
            long ev0 = 0, ev1 = 0;
            (void)agg_set(false);
            const double lo = gpu_us([&] {
                launch_qsa_topk_chunk_decode_persg(q, score.p, cs.p, cb.p, M, pos0, kPool, kTopPool, cap,
                                                   cand_w, 0);
            }, ev0);
            (void)agg_set(true);
            const double la = gpu_us([&] {
                launch_qsa_topk_chunk_decode_persg(q, score.p, cs.p, cb.p, M, pos0, kPool, kTopPool, cap,
                                                   cand_w, 0);
            }, ev1);
            char shape[64];
            std::snprintf(shape, sizeof shape, "n=65500 %s", kind_names[ki]);
            if (ev0 < 1 || ev1 < 1) {
                std::printf("%-14s %4d %12s SKIPPED events %ld/%ld\n", "chunk_persg", M, shape, ev0, ev1);
            } else {
                std::printf("%-14s %4d %12s %10.2f %10.2f %6.2fx\n", "chunk_persg", M, shape, lo, la, lo / la);
            }
            std::fflush(stdout);
        }
    }
    // qsa_radix_select_wg<8> via legacy single-shot blocks at ~131K tokens (32750 blocks).
    for (int M : {1, 256}) {
        for (int ki = 0; ki < 3; ++ki) {
            const int kind = kinds[ki];
            const int pos0 = 131000;
            const int nv_max = (pos0 + M) / kPool;
            const int stride = nv_max + 4;
            std::vector<float> row, h;
            fill_agg_matrix(row, 1, stride, kind, 7000u + kind);
            h.resize(static_cast<size_t>(M) * stride);
            for (int m = 0; m < M; ++m)
                std::copy(row.begin(), row.end(), h.begin() + static_cast<size_t>(m) * stride);
            score.up(h);
            long ev0 = 0, ev1 = 0;
            (void)agg_set(false);
            const double lo = gpu_us([&] {
                launch_qsa_topk_blocks(q, score.p, top.p, M, pos0, kPool, kTopPool, stride);
            }, ev0);
            (void)agg_set(true);
            const double la = gpu_us([&] {
                launch_qsa_topk_blocks(q, score.p, top.p, M, pos0, kPool, kTopPool, stride);
            }, ev1);
            char shape[64];
            std::snprintf(shape, sizeof shape, "n=%d %s", nv_max, kind_names[ki]);
            if (ev0 < 1 || ev1 < 1) {
                std::printf("%-14s %4d %12s SKIPPED events %ld/%ld\n", "radix8_wg256", M, shape, ev0, ev1);
            } else {
                std::printf("%-14s %4d %12s %10.2f %10.2f %6.2fx\n", "radix8_wg256", M, shape, lo, la, lo / la);
            }
            std::fflush(stdout);
        }
    }
    (void)agg_set(false);
}

// q4v rev1 sparse fast path: K q8_0 + V 4-bit + exact BF16 sinks, parity vs the legacy generic sparse
// kernel (which fuses unrotation) after the graph's external unrotation pass.
std::vector<int32_t> selection_with_zero(std::mt19937& rng, int nv, bool include0) {
    std::vector<int32_t> all(static_cast<size_t>(nv));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    all.resize(kTopPool);
    std::sort(all.begin(), all.end());
    if (include0) {
        if (all[0] != 0) {
            all[0] = 0;
            std::sort(all.begin(), all.end());
        }
    } else if (all[0] == 0) {
        int32_t cand = 1;
        while (std::find(all.begin(), all.end(), cand) != all.end()) ++cand;
        all[0] = cand;
        std::sort(all.begin(), all.end());
    }
    return all;
}

bool q4v_gate(World& w) {
    const float scale = 1.0f / 16.0f;
    int cases = 0, failed = 0, refused_ok = 0;
    long long rows = 0, bad_total = 0, inv_bad = 0, det_bad = 0, nonfin = 0;
    uint32_t max_ulp = 0;
    const int positions[] = {2051, 4096, 131072, 200000, 412484, 524287};
    for (const Geo& g : kGeos) {
        for (int pos0 : positions) {
            for (int M : {1, 4, 8}) {
                if (static_cast<int64_t>(pos0) + M + 1 > qd::kMaxFastSparseTokens) continue;
                for (int include0 = 0; include0 <= 1; ++include0) {
                    const int H = g.H, KV = g.KV;
                    const size_t row_n = static_cast<size_t>(H) * kHD;
                    std::uniform_real_distribution<float> U(-1.f, 1.f);
                    std::vector<float> hq(static_cast<size_t>(M) * row_n);
                    for (auto& x : hq) x = U(w.rng);
                    w.Q.up(hq);
                    std::vector<int32_t> htb(static_cast<size_t>(M) * kTopPool, 0);
                    for (int m = 0; m < M; ++m) {
                        const int nv = (pos0 + m + 1) / kPool;
                        const auto sel = selection_with_zero(w.rng, nv, include0 != 0);
                        std::copy(sel.begin(), sel.end(), htb.begin() + static_cast<size_t>(m) * kTopPool);
                    }
                    w.tb.up(htb);
                    w.out_s.fill_bytes(0x7f);
                    w.out_n.fill_bytes(0x7f);
                    w.out_n2.fill_bytes(0x7f);
                    launch_qsa_sparse_attn_256<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                        w.q, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, reinterpret_cast<int8_t*>(w.v4.p), w.vsc.p,
                        w.tb.p, w.out_s.p, M, pos0, kPool, kTopPool, H, KV, scale,
                        DdTreePlan{}, nullptr, nullptr, nullptr, 0, nullptr, 0, w.ks.p, w.vs.p);
                    const bool fired = qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                        w.q, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, reinterpret_cast<int8_t*>(w.v4.p), w.vsc.p,
                        w.tb.p, w.out_n.p, w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool, H, KV, scale,
                        nullptr, w.ks.p, w.vs.p);
                    ++cases;
                    if (!fired) {
                        ++failed;
                        std::printf("FAIL q4v launcher refused sparse %s pos0=%d M=%d include0=%d\n", g.name, pos0, M, include0);
                        continue;
                    }
                    b70::launch_kv_q4v_unrotate_out(w.q, w.out_n.p, M, H);
                    qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                        w.q, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, reinterpret_cast<int8_t*>(w.v4.p), w.vsc.p,
                        w.tb.p, w.out_n2.p, w.scr_new.p, w.scr_new.n, M, pos0, kPool, kTopPool, H, KV, scale,
                        nullptr, w.ks.p, w.vs.p);
                    b70::launch_kv_q4v_unrotate_out(w.q, w.out_n2.p, M, H);
                    w.q.wait_and_throw();
                    const size_t n_out = static_cast<size_t>(M) * row_n;
                    const auto os = w.out_s.down(n_out), on = w.out_n.down(n_out), on2 = w.out_n2.down(n_out);
                    uint32_t mu = 0;
                    const long long bad = mismatches(os, on, 0, n_out, &mu);
                    const long long det = mismatches(on, on2, 0, n_out, nullptr);
                    long long nf = 0;
                    for (size_t i = 0; i < n_out; ++i) if (!std::isfinite(on[i])) ++nf;
                    rows += M;
                    bad_total += bad;
                    det_bad += det;
                    nonfin += nf;
                    if (mu > max_ulp) max_ulp = mu;
                    if (bad || det || nf) {
                        ++failed;
                        std::printf("FAIL q4v %s pos0=%d M=%d include0=%d bad=%lld ulp=%u det=%lld nonfinite=%lld\n",
                                    g.name, pos0, M, include0, bad, mu, det, nf);
                    }
                }
            }
        }
        // Fallback boundaries: dense row (2048 len 2049 / 2050 len 2051 -> nv 512) and >524288 token cap.
        for (int pos0 : {2049, 524288}) {
            w.out_n.fill_bytes(0x7f);
            const bool fired = qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                w.q, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, reinterpret_cast<int8_t*>(w.v4.p), w.vsc.p,
                w.tb.p, w.out_n.p, w.scr_new.p, w.scr_new.n, 1, pos0, kPool, kTopPool, g.H, g.KV, scale,
                nullptr, w.ks.p, w.vs.p);
            w.q.wait_and_throw();
            const auto on = w.out_n.down(1);
            uint32_t bits = 0;
            std::memcpy(&bits, &on[0], 4);
            if (fired || bits != 0x7f7f7f7fu) {
                ++failed;
                std::printf("FAIL q4v boundary %s pos0=%d fired=%d bits=%08x\n", g.name, pos0, fired ? 1 : 0, bits);
            } else {
                ++refused_ok;
            }
        }
        // Dense q4v with top_blocks=nullptr, and tree rows, must refuse the fast path.
        for (int tree_case = 0; tree_case < 2; ++tree_case) {
            const TreeShape& ts = kTrees[0];
            DdTreePlan tp = make_tree(ts);
            const bool fired = qd::launch_qsa_decode_attn<b70::B70_KV_Q8, b70::B70_KV_Q4>(
                w.q, w.Q.p, nullptr, nullptr, w.k8.p, w.ksc.p, reinterpret_cast<int8_t*>(w.v4.p), w.vsc.p,
                tree_case ? w.tb.p : nullptr, w.out_n.p, w.scr_new.p, w.scr_new.n,
                tree_case ? ts.n : 1, tree_case ? 4096 : 4096, kPool, kTopPool, g.H, g.KV, scale,
                tree_case ? &tp : nullptr, w.ks.p, w.vs.p);
            if (fired) {
                ++failed;
                std::printf("FAIL q4v refused-case fired %s case=%d\n", g.name, tree_case);
            } else {
                ++refused_ok;
            }
        }
    }
    const bool ok = failed == 0 && bad_total == 0 && det_bad == 0 && nonfin == 0;
    std::printf("Q4V cases=%d failed=%d refused=%d rows=%lld mismatch=%lld max_ulp=%u inv=%lld det=%lld nonfinite=%lld => %s\n",
                cases, failed, refused_ok, rows, bad_total, max_ulp, inv_bad, det_bad, nonfin, ok ? "PASS" : "FAIL");
    return ok;
}

void topk_bench(sycl::queue& q0, int iters) {
    if (iters < 1) {
        std::fprintf(stderr, "topkbench: iters must be >= 1\n");
        return;
    }
    sycl::queue q(q0.get_context(), q0.get_device(),
                  sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    std::mt19937 rng(5);
    const int kMaxNv = 131072 / kPool + 64;
    Dev<float> sc(q, static_cast<size_t>(256) * 2100);
    Dev<float> sc1(q, static_cast<size_t>(8) * kMaxNv);
    Dev<int32_t> tb(q, static_cast<size_t>(256) * kTopPool);
    std::printf("%6s %4s %10s %10s %7s\n", "pos0", "rows", "old_us", "new_us", "x");
    auto gpu_us = [&](auto&& fn, long& n_ev) {
        for (int i = 0; i < 5; ++i) fn();
        q.wait_and_throw();
        double tot = 0.0;
        n_ev = 0;
        for (int i = 0; i < iters; ++i) {
            ProfAccum acc("bench", true);
            {
                ScopedProfSink sink(&acc, "topk", 0.0);
                fn();
            }
            q.wait_and_throw();
            n_ev += static_cast<long>(acc.pending.size());
            for (auto& rec : acc.pending) {
                const auto st = rec.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto en = rec.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                tot += static_cast<double>(en - st) * 1e-3;
            }
        }
        return tot / iters;
    };
    struct BC { int pos0, rows; };
    const BC cases[] = {{2100, 1}, {4096, 1}, {8192, 1}, {16384, 1}, {32700, 1}, {65000, 1}, {131000, 1},
                        {2100, 4}, {8192, 4}, {16384, 4}, {2100, 8}, {8192, 8}, {16384, 8}, {32700, 8},
                        {6144, 256}};
    for (const BC& c : cases) {
        const QsaKpoolPlan pl = qsa_kpool_plan_chunk(c.pos0, c.rows, kPool, 2048);
        const int stride = pl.nv_blocks;
        Dev<float>& S = (static_cast<size_t>(c.rows) * stride <= sc1.n) ? sc1 : sc;
        std::vector<float> h(static_cast<size_t>(c.rows) * stride);
        fill_scores(rng, h, 5);
        S.up(h);
        long ev_o = 0, ev_n = 0;
        bool fast_refused = false;
        const double o = gpu_us([&] { launch_qsa_topk_blocks(q, S.p, tb.p, c.rows, c.pos0, kPool, kTopPool, stride); }, ev_o);
        const double n = gpu_us([&] {
            if (!qd::launch_qsa_topk_fast(q, S.p, tb.p, c.rows, c.pos0, kPool, kTopPool, stride)) fast_refused = true;
        }, ev_n);
        if (fast_refused || ev_o < 1 || ev_n < 1) {
            std::printf("SKIPPED %6d %4d: fast top-k %s (events old/new %ld/%ld); no ratio\n", c.pos0, c.rows,
                        fast_refused ? "declined" : "timed nothing", ev_o, ev_n);
            std::fflush(stdout);
            continue;
        }
        std::printf("%6d %4d %10.2f %10.2f %6.2fx\n", c.pos0, c.rows, o, n, o / n);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "gate";
    if (what == "gate" || what == "topk" || what == "topkbench") {
        // Gate the exact fast path against the FP32 legacy kernels (flags forced regardless of the window env).
        setenv("B70_QSA_FAST", "1", 1);
        setenv("B70_QSA_TOPK_FAST", "1", 1);
        setenv("B70_FLASH_DECODE", "1", 1);
        setenv("B70_QSA_ATTN_XMX", "0", 1);
        setenv("B70_QSA_ATTN_XMX_V2", "0", 1);
        setenv("B70_QSA_ATTN_DECODE_XMX", "0", 1);
        setenv("B70_QSA_ATTN_DECODE_PIPE", "0", 1);
        setenv("B70_QSA_IDX_DECODE_SCALAR", "0", 1);
        setenv("B70_QSA_TILED", "0", 1);
    }
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    std::printf("device: %s local_mem %zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                static_cast<size_t>(q.get_device().get_info<sycl::info::device::local_mem_size>()));
    std::unique_ptr<World> w_holder;
    auto get_world = [&]() -> World& {
        if (!w_holder) w_holder = std::make_unique<World>(q);
        return *w_holder;
    };
    if (what == "gate") {
        World& w = get_world();
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = self_check();
        const int positions[] = {0, 1, 7, 15, 16, 100, 127, 128, 129, 255, 256, 511, 512, 777, 1024, 2040, 2044, 2045,
                                 2046, 2047, 2048, 2049, 2050, 2051, 2052, 2100, 3000, 4095, 4096, 5000, 8192, 12345, 16384,
                                 131067, 131070, 131071, 131072, 131073, 200000, 412485, 524287, 524288};
        for (const Geo& g : kGeos) {
            for (int q8 = 0; q8 <= 1; ++q8) {
                for (int pos0 : positions) {
                    for (int M = 1; M <= 8; ++M) {
                        if (pos0 + M + 8 > kMaxCtx) continue;
                        ok = run_case(w, Case{&g, q8 != 0, pos0, M, nullptr, true, (M % 4 == 3) ? 6.0f : 1.0f}) && ok;
                    }
                }
                for (int pos0 : {5, 300, 2030, 2040, 2045, 2050, 6000, 16384}) {
                    for (int M : {9, 12, 15}) ok = run_case(w, Case{&g, q8 != 0, pos0, M, nullptr, true, 1.0f}) && ok;
                }
                for (int pos0 : {2100, 4096, 8192, 16384})   // a layer without top-k selection: dense at any length
                    for (int M : {1, 4, 8}) ok = run_case(w, Case{&g, q8 != 0, pos0, M, nullptr, false, 1.0f}) && ok;
                for (const TreeShape& ts : kTrees) {
                    for (int pos0 : {3, 100, 1000, 2040, 2043, 2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2100, 4096, 16384}) {
                        ok = run_case(w, Case{&g, q8 != 0, pos0, ts.n, &ts, true, 1.0f}) && ok;
                    }
                    ok = run_case(w, Case{&g, q8 != 0, 9000, ts.n, &ts, true, 6.0f}) && ok;
                }
                // DDTree boundaries: sparse rows at 131K are now eligible; upper sparse cap 524288 / 524289.
                ok = run_case(w, Case{&g, q8 != 0, 131069, kTrees[0].n, &kTrees[0], true, 1.0f}) && ok;
                ok = run_case(w, Case{&g, q8 != 0, 131070, kTrees[0].n, &kTrees[0], true, 1.0f}) && ok;
                ok = run_case(w, Case{&g, q8 != 0, 524285, kTrees[0].n, &kTrees[0], true, 1.0f}) && ok;
                ok = run_case(w, Case{&g, q8 != 0, 524286, kTrees[0].n, &kTrees[0], true, 1.0f}) && ok;
                // Dense rows keep the <=131072-token cap (indexer off -> dense path).
                ok = run_case(w, Case{&g, q8 != 0, 131071, 1, nullptr, false, 1.0f}) && ok;
                ok = run_case(w, Case{&g, q8 != 0, 131072, 1, nullptr, false, 1.0f}) && ok;
            }
        }
        const bool topk_ok = topk_gate(q);
        const bool q4v_ok = q4v_gate(w);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool pass = topk_ok && q4v_ok && ok && g_t.bad == 0 && g_t.inv_bad == 0 && g_t.det_bad == 0 && g_t.nonfinite == 0 &&
                          g_t.failed_cases == 0 && g_t.tree_serial_rows == g_t.tree_rows;
        std::printf("rows=%lld (dense %lld, sparse %lld, tree %lld, tree vs serial ancestor-KV oracle %lld) | straddle rows (legacy launch used the sparse kernel's "
                    "dense mode) %lld, of which differ from the M=1 reference %lld | boundary_refused=%d\n",
                    g_t.rows, g_t.dense_rows, g_t.sparse_rows, g_t.tree_rows, g_t.tree_serial_rows, g_t.straddle_rows, g_t.straddle_rows_diff,
                    g_t.refused);
        std::printf("GATE cases=%d failed_cases=%d total_mismatch=%lld max_ulp=%u row_invariance_mismatch=%lld "
                    "determinism_mismatch=%lld nonfinite=%lld secs=%.1f => %s\n",
                    g_t.cases, g_t.failed_cases, g_t.bad, g_t.max_ulp, g_t.inv_bad, g_t.det_bad, g_t.nonfinite, secs,
                    pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    if (what == "bench") {
        World& w = get_world();
        return bench(w, argc > 2 ? std::atoi(argv[2]) : 100) ? 0 : 2;
    }
    if (what == "topk") return topk_gate(q) ? 0 : 1;
    if (what == "agg") return agg_gate(q) ? 0 : 1;
    if (what == "topkbench") {
        topk_bench(q, argc > 2 ? std::atoi(argv[2]) : 100);
        return 0;
    }
    if (what == "aggbench") {
        agg_bench(q, argc > 2 ? std::atoi(argv[2]) : 50);
        return 0;
    }
    std::fprintf(stderr, "usage: %s [gate | bench [iters] | topk | topkbench [iters] | agg | aggbench [iters]]\n",
                 argv[0]);
    return 2;
}
