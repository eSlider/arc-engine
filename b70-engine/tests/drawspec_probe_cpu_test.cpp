// drawspec_probe_cpu_test.cpp — host-only audit/probe for issue #227
// (draw-informed speculative candidate ranking, Stage 1, sampled DDTree/DFlash).
//
// No GPU, SYCL, model weights, or engine path changes are used. The probe
// pins the sampler/tree contract and measures synthetic tokens per verify call
// at the engine-reachable verify budgets M <= 8 (MTP4-like M=5, DFlash2 M=8):
//   1. Our TokenSampler is a counter-based splitmix64 inverse-CDF sampler,
//      not a per-token Gumbel-max sampler. Upstream b70-optimization-lab's
//      oracle reuses its Philox4x32-10 Gumbel-max law keyed on
//      (seed, abs_pos, vocab_id), so its 1,024/1,024 parity is against that
//      law, not against ours.
//   2. Draft candidate ranking cannot change emitted tokens: acceptance is
//      exact target-sample matching (spec_accept_sampled / tree_sample_accept).
//   3. A per-node-prefix autoregressive tree with full-vocabulary candidates
//      can benefit from a common-random-number (CRN-u) draw-informed ranking,
//      but on our fixed top-16 DFlash2 DDTree lattice at M <= 8 the adapted
//      score boost is neutral.
//
// Build (no GPU, no SYCL):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I shared
//       b70-engine/tests/drawspec_probe_cpu_test.cpp -o drawspec_probe_cpu_test
#include "../src/sampler.hpp"
#include "../src/models/qwen4_dflash2_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

using b70::SamplingParams;
using b70::TokenSampler;
namespace q = b70::qdf2;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t hash_prefix(const std::vector<int32_t>& prefix, uint64_t salt) {
    uint64_t h = 0xCBF29CE484222325ULL ^ salt;
    for (int32_t tok : prefix) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ULL;
        h *= 0x100000001B3ULL;
        h ^= h >> 33;
    }
    h ^= static_cast<uint64_t>(prefix.size()) * 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h;
}

double u01_hash(uint64_t h, uint64_t idx) {
    const uint64_t x = h ^ b70::sampler_splitmix64(idx + 0x517CC1B727220A95ULL);
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

// Synthetic target: fixed Zipf-like ranking with prefix-dependent smooth logit noise.
std::vector<float> target_logits(const std::vector<int32_t>& prefix, int V, float spread) {
    const uint64_t h = hash_prefix(prefix, 0x777000ULL);
    std::vector<float> out(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
        const float base = -spread * std::log(1.0f + static_cast<float>(v));
        const float u = static_cast<float>(
            u01_hash(h, static_cast<uint64_t>(prefix.size()) * 131u + static_cast<uint64_t>(v)));
        out[static_cast<size_t>(v)] = base + 1.2f * (u - 0.5f);
    }
    return out;
}

// Synthetic noisy drafter: target logits plus prefix-keyed Gaussian noise.
std::vector<float> draft_logits(const std::vector<int32_t>& prefix, int V, float spread, float sigma) {
    const auto t = target_logits(prefix, V, spread);
    const uint64_t h = hash_prefix(prefix, 0x888000ULL);
    std::vector<float> d(static_cast<size_t>(V));
    for (int v = 0; v < V; ++v) {
        const double u1 = std::max(1e-9, u01_hash(h, static_cast<uint64_t>(V) + static_cast<uint64_t>(v)));
        const double u2 = u01_hash(h, 2ULL * static_cast<uint64_t>(V) + static_cast<uint64_t>(v));
        const double z = std::sqrt(-2.0 * std::log(u1)) *
                         std::cos(2.0 * 3.14159265358979323846 * u2);
        d[static_cast<size_t>(v)] = t[static_cast<size_t>(v)] + sigma * static_cast<float>(z);
    }
    return d;
}

std::vector<int32_t> decode_serial(const std::vector<int32_t>& prompt, int steps, int V, float spread,
                                   const SamplingParams& sp, uint64_t base_pos, TokenSampler& ts) {
    std::vector<int32_t> seq = prompt;
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(steps));
    for (int i = 0; i < steps; ++i) {
        const auto logits = target_logits(seq, V, spread);
        const int32_t tok = ts.sample(logits, sp, base_pos + static_cast<uint64_t>(i) + 1u);
        out.push_back(tok);
        seq.push_back(tok);
    }
    return out;
}

// ---- Part 1: per-node-prefix autoregressive tree screen (upstream-style model) ----
enum class RankMode { Raw, CrnDraw, SplitmixNoise };

struct PNode {
    int parent = -1;
    int depth = 0;
    int32_t tok = 0;
    double prio = 0.0;
};

struct PTree {
    std::vector<PNode> nodes;
};

PTree build_prefix_tree(const std::vector<int32_t>& root, int V, float spread, float sigma,
                        const SamplingParams& dp, uint64_t base_pos, int budget, int max_depth,
                        int max_branch, RankMode mode, TokenSampler& ts) {
    PTree tr;
    tr.nodes.push_back(PNode{-1, 0, 0, 0.0});
    struct Item {
        double prio;
        int parent;
        int depth;
        int32_t tok;
    };
    auto cmp = [](const Item& a, const Item& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        if (a.depth != b.depth) return a.depth > b.depth;
        if (a.parent != b.parent) return a.parent > b.parent;
        return a.tok > b.tok;
    };
    std::priority_queue<Item, std::vector<Item>, decltype(cmp)> pq(cmp);

    auto prefix_of = [&](int idx) {
        std::vector<int32_t> path;
        for (int c = idx; c > 0; c = tr.nodes[static_cast<size_t>(c)].parent)
            path.push_back(tr.nodes[static_cast<size_t>(c)].tok);
        std::vector<int32_t> out = root;
        out.insert(out.end(), path.rbegin(), path.rend());
        return out;
    };

    auto expand = [&](int idx) {
        const int d = tr.nodes[static_cast<size_t>(idx)].depth;
        if (d >= max_depth) return;
        const auto pref = prefix_of(idx);
        const auto dl = draft_logits(pref, V, spread, sigma);
        const uint64_t counter = base_pos + static_cast<uint64_t>(d) + 1u;
        float mx = -std::numeric_limits<float>::infinity();
        for (float v : dl) if (v > mx) mx = v;
        std::vector<std::pair<double, int32_t>> all;
        all.reserve(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v)
            all.push_back({(static_cast<double>(dl[static_cast<size_t>(v)]) - mx) / dp.temperature, v});
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        std::vector<std::pair<double, int32_t>> cands;
        if (mode == RankMode::Raw) {
            for (int k = 0; k < max_branch && k < static_cast<int>(all.size()); ++k)
                cands.push_back(all[static_cast<size_t>(k)]);
        } else if (mode == RankMode::SplitmixNoise) {
            // Independent per-token noise: not coupled to our single-uniform inverse-CDF target law.
            for (const auto& c : all) {
                const double u = u01_hash(b70::sampler_rand_u64(
                    dp.seed, counter * 1315423911ULL + static_cast<uint64_t>(c.second) + 1ULL), 0);
                const double g = -std::log(-std::log(std::clamp(u, 1e-12, 1.0 - 1e-12)));
                cands.push_back({c.first + 0.7 * g, c.second});
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            if (static_cast<int>(cands.size()) > max_branch) cands.resize(static_cast<size_t>(max_branch));
        } else {
            // CRN-u adaptation: draft inverse-CDF sample at the same counter shares our target sampler's u.
            const int32_t draw = ts.sample(dl, dp, counter);
            cands.push_back({all[0].first, draw});
            for (const auto& c : all) {
                if (c.second == draw) continue;
                if (static_cast<int>(cands.size()) >= max_branch) break;
                cands.push_back(c);
            }
        }
        const double best = cands[0].first;
        for (const auto& c : cands) {
            const double step = (c.first - best) - 0.05;
            pq.push(Item{tr.nodes[static_cast<size_t>(idx)].prio + step, idx, d + 1, c.second});
        }
    };

    expand(0);
    while (static_cast<int>(tr.nodes.size()) < budget && !pq.empty()) {
        const Item it = pq.top();
        pq.pop();
        const int idx = static_cast<int>(tr.nodes.size());
        tr.nodes.push_back(PNode{it.parent, it.depth, it.tok, it.prio});
        if (static_cast<int>(tr.nodes.size()) < budget && it.depth < max_depth) expand(idx);
    }
    return tr;
}

// Convert a construction-order tree to DFS pre-order and run the engine's tree_sample_accept.
int accept_prefix_tree(const PTree& tr, const std::vector<int32_t>& root, int V, float spread,
                       const SamplingParams& sp, uint64_t base_pos, int max_new,
                       TokenSampler& ts, std::vector<int32_t>& emitted) {
    const int n = static_cast<int>(tr.nodes.size());
    std::vector<std::vector<int>> children(static_cast<size_t>(n));
    for (int i = 1; i < n; ++i) children[static_cast<size_t>(tr.nodes[static_cast<size_t>(i)].parent)].push_back(i);
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n));
    std::vector<int> stack = {0};
    while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        order.push_back(u);
        for (auto it = children[static_cast<size_t>(u)].rbegin();
             it != children[static_cast<size_t>(u)].rend(); ++it)
            stack.push_back(*it);
    }
    std::vector<int> new_of(static_cast<size_t>(n), -1);
    for (int i = 0; i < n; ++i) new_of[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;

    q::DdTreeMeta meta{};
    int32_t ver[q::B]{};
    int32_t sampled[q::B]{};
    for (int i = 0; i < n; ++i) {
        const int old = order[static_cast<size_t>(i)];
        const PNode& nd = tr.nodes[static_cast<size_t>(old)];
        meta.parent[i] = (old == 0) ? -1 : static_cast<int8_t>(new_of[static_cast<size_t>(nd.parent)]);
        ver[i] = nd.tok;
        std::vector<int32_t> path;
        for (int c = old; c > 0; c = tr.nodes[static_cast<size_t>(c)].parent)
            path.push_back(tr.nodes[static_cast<size_t>(c)].tok);
        std::vector<int32_t> pref = root;
        pref.insert(pref.end(), path.rbegin(), path.rend());
        const auto tl = target_logits(pref, V, spread);
        sampled[i] = ts.sample(tl, sp, base_pos + static_cast<uint64_t>(nd.depth) + 1u);
    }
    q::finalize_ddtree_meta(meta, n);
    int32_t emit_buf[q::B]{};
    int32_t path_buf[q::B]{};
    const auto no_stop = [](int32_t) { return false; };
    const int k = q::tree_sample_accept(ver, sampled, meta, n, max_new, no_stop, emit_buf, path_buf);
    emitted.assign(emit_buf, emit_buf + k);
    return k;
}

struct PrefixStats {
    long long calls = 0;
    long long rows = 0;
    long long emitted = 0;
    long long parity = 0;
    long long total = 0;
};

PrefixStats run_prefix_screen(int V, float spread, float sigma, SamplingParams sp, SamplingParams dp,
                              int budget, int max_depth, int max_branch, RankMode mode, bool chain_only,
                              int trials, int steps) {
    PrefixStats out;
    TokenSampler ts;
    for (int s = 0; s < trials; ++s) {
        const std::vector<int32_t> prompt = {
            static_cast<int32_t>((s * 7 + 1) % V),
            static_cast<int32_t>((s * 13 + 3) % V),
            static_cast<int32_t>((s * 19 + 5) % V),
        };
        const uint64_t base_pos = 1000ULL + static_cast<uint64_t>(s) * static_cast<uint64_t>(steps + 8);
        const auto serial = decode_serial(prompt, steps, V, spread, sp, base_pos, ts);
        std::vector<int32_t> seq = prompt;
        int generated = 0;
        while (generated < steps) {
            const int eff_budget = chain_only ? std::min(budget, max_depth + 1) : budget;
            const int eff_branch = chain_only ? 1 : max_branch;
            const int remaining = steps - generated;
            PTree tr = build_prefix_tree(seq, V, spread, sigma, dp,
                                         base_pos + static_cast<uint64_t>(generated), eff_budget, max_depth,
                                         eff_branch, mode, ts);
            if (static_cast<int>(tr.nodes.size()) > budget) {
                std::fprintf(stderr, "budget violation\n");
                std::exit(1);
            }
            std::vector<int32_t> em;
            accept_prefix_tree(tr, seq, V, spread, sp, base_pos + static_cast<uint64_t>(generated),
                               remaining, ts, em);
            for (int32_t tok : em) {
                seq.push_back(tok);
                ++generated;
            }
            ++out.calls;
            out.rows += static_cast<long long>(tr.nodes.size());
            out.emitted += static_cast<long long>(em.size());
        }
        bool match = generated == steps && seq.size() == prompt.size() + static_cast<size_t>(steps);
        for (size_t i = 0; match && i < serial.size(); ++i)
            match = seq[prompt.size() + i] == serial[i];
        out.parity += match ? 1 : 0;
        ++out.total;
    }
    return out;
}

// ---- Part 2: fixed top-16 DFlash2 DDTree lattice screen (engine walk_lattice contract) ----
struct Lattice {
    std::vector<int32_t> ids;
    std::vector<float> scores;
};

Lattice make_lattice(const std::vector<int32_t>& root, int V, float spread, float sigma, int nreq,
                     const SamplingParams& dp, uint64_t pos0, bool draw_informed) {
    Lattice L;
    L.ids.assign(static_cast<size_t>(nreq) * q::TOPK, 0);
    L.scores.assign(static_cast<size_t>(nreq) * q::TOPK * q::TOPK, 0.0f);
    auto at = [&](int s, int pk, int k) -> float& {
        return L.scores[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(pk)) * q::TOPK +
                        static_cast<size_t>(k)];
    };
    for (int s = 0; s < nreq; ++s) {
        std::vector<int32_t> pref = root;
        pref.push_back(10000 + s);
        const auto dl = draft_logits(pref, V, spread, sigma);
        std::vector<int> ord(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) ord[static_cast<size_t>(v)] = v;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return dl[static_cast<size_t>(a)] > dl[static_cast<size_t>(b)] ||
                   (dl[static_cast<size_t>(a)] == dl[static_cast<size_t>(b)] && a < b);
        });
        for (int k = 0; k < q::TOPK; ++k)
            L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)] = ord[static_cast<size_t>(k)];
    }
    for (int s = 0; s < nreq; ++s) {
        for (int pk = 0; pk < q::TOPK; ++pk) {
            std::vector<int32_t> pref = root;
            if (s == 0) pref.push_back(10000);
            else pref.push_back(L.ids[static_cast<size_t>(s - 1) * q::TOPK + static_cast<size_t>(pk)]);
            pref.push_back(10000 + s);
            const auto dl = draft_logits(pref, V, spread, sigma);
            float mx = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < q::TOPK; ++k)
                mx = std::max(mx, dl[L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)]]);
            double sum = 0.0;
            for (int k = 0; k < q::TOPK; ++k)
                sum += std::exp(static_cast<double>(
                                    dl[L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)]]) - mx);
            for (int k = 0; k < q::TOPK; ++k) {
                at(s, pk, k) = static_cast<float>(std::log(
                    std::exp(static_cast<double>(
                                 dl[L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)]]) - mx) /
                    sum));
            }
            if (draw_informed) {
                std::vector<int> ord(q::TOPK);
                for (int k = 0; k < q::TOPK; ++k) ord[static_cast<size_t>(k)] = k;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                    const float sa = at(s, pk, a), sb = at(s, pk, b);
                    return sa > sb || (sa == sb && a < b);
                });
                std::vector<double> w(q::TOPK);
                double total = 0.0;
                for (int i = 0; i < q::TOPK; ++i) {
                    w[static_cast<size_t>(i)] = std::exp(static_cast<double>(
                        at(s, pk, ord[static_cast<size_t>(i)])));
                    total += w[static_cast<size_t>(i)];
                }
                size_t keep = q::TOPK;
                double kept_total = total;
                if (dp.top_p < 1.0f) {
                    const double target = static_cast<double>(dp.top_p) * total;
                    double acc = 0.0;
                    keep = 0;
                    for (size_t i = 0; i < static_cast<size_t>(q::TOPK); ++i) {
                        acc += w[i];
                        ++keep;
                        if (acc >= target) break;
                    }
                    if (keep == 0) keep = 1;
                    kept_total = 0.0;
                    for (size_t i = 0; i < keep; ++i) kept_total += w[i];
                }
                const uint64_t counter = pos0 + static_cast<uint64_t>(s) + 1u;
                const double u = b70::sampler_uniform01(dp.seed, counter);
                const double r = u * kept_total;
                double acc = 0.0;
                size_t draw_i = keep - 1;
                for (size_t i = 0; i < keep; ++i) {
                    acc += w[i];
                    if (r < acc) {
                        draw_i = i;
                        break;
                    }
                }
                const int draw_k = ord[draw_i];
                at(s, pk, draw_k) = at(s, pk, ord[0]) + 1e-4f;
            }
        }
    }
    return L;
}

struct LatticeStats {
    long long calls = 0;
    long long rows = 0;
    long long emitted = 0;
    long long parity = 0;
    long long total = 0;
};

LatticeStats run_lattice_screen(int V, float spread, float sigma, SamplingParams sp, SamplingParams dp,
                                int budget, bool draw_informed, int trials, int steps) {
    LatticeStats out;
    const int nreq = std::min(budget - 1, q::MAX_DRAFT);
    for (int s = 0; s < trials; ++s) {
        const std::vector<int32_t> root = {
            static_cast<int32_t>((s * 7 + 1) % V),
            static_cast<int32_t>((s * 13 + 3) % V),
            static_cast<int32_t>((s * 19 + 5) % V),
        };
        const uint64_t base_pos = 1000ULL + static_cast<uint64_t>(s) * static_cast<uint64_t>(steps + 8);
        std::vector<int32_t> seq = root;
        TokenSampler ts;
        const auto serial = decode_serial(root, steps, V, spread, sp, base_pos, ts);
        int generated = 0;
        while (generated < steps) {
            const Lattice L = make_lattice(seq, V, spread, sigma, nreq, dp,
                                           base_pos + static_cast<uint64_t>(generated), draw_informed);
            q::WalkParams wp{nreq, 0, 0.0f, 1.0f, V};
            wp.use_tree = true;
            wp.tree_nodes = nreq;
            const q::WalkResult wr = q::walk_lattice(L.ids.data(), L.scores.data(), wp);
            const int n = 1 + wr.n_out;
            if (n > budget || n > q::B) {
                std::fprintf(stderr, "lattice budget violation\n");
                std::exit(1);
            }
            int32_t ver[q::B]{};
            ver[0] = seq.back();
            for (int i = 1; i < n; ++i) ver[i] = wr.draft[i - 1];
            int32_t sampled[q::B]{};
            for (int i = 0; i < n; ++i) {
                std::vector<int32_t> pref = seq;
                if (i > 0) {
                    std::vector<int32_t> path;
                    for (int c = i; c > 0; c = wr.parent[c]) path.push_back(wr.draft[c - 1]);
                    pref.insert(pref.end(), path.rbegin(), path.rend());
                }
                const auto tl = target_logits(pref, V, spread);
                sampled[i] = ts.sample(tl, sp, base_pos + static_cast<uint64_t>(generated) +
                                                  static_cast<uint64_t>(wr.depth[i]) + 1u);
            }
            int32_t emit[q::B]{};
            int32_t path[q::B]{};
            const auto no_stop = [](int32_t) { return false; };
            const int k = q::tree_sample_accept(ver, sampled, wr, n, steps - generated, no_stop, emit, path);
            for (int j = 0; j < k; ++j) {
                seq.push_back(emit[j]);
                ++generated;
            }
            ++out.calls;
            out.rows += n;
            out.emitted += k;
        }
        bool match = generated == steps && seq.size() == root.size() + static_cast<size_t>(steps);
        for (size_t i = 0; match && i < serial.size(); ++i)
            match = seq[root.size() + i] == serial[i];
        out.parity += match ? 1 : 0;
        ++out.total;
    }
    return out;
}

void test_contract_and_fail_closed() {
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.seed = 0x20260586ULL;
    TokenSampler ts;
    const std::vector<float> row = {1.0f, 2.0f, 0.5f, -1.0f};
    const int32_t a = ts.sample(row, sp, 11u);
    const int32_t b = ts.sample(row, sp, 11u);
    check(a == b, "TokenSampler: same seed/counter is deterministic");
    bool varied = false;
    for (uint64_t c = 0; c < 32u; ++c)
        varied |= ts.sample(row, sp, c + 100u) != a;
    check(varied, "TokenSampler: counter changes the sample");

    // Fail closed on malformed rows.
    bool threw = false;
    try {
        const std::vector<float> bad(8, std::numeric_limits<float>::quiet_NaN());
        (void)ts.sample(bad, sp, 1u);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "TokenSampler: all-NaN logits fail closed");
    threw = false;
    try {
        const std::vector<float> bad(8, -std::numeric_limits<float>::infinity());
        (void)ts.sample(bad, sp, 1u);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "TokenSampler: all -inf logits fail closed");
    std::vector<float> one(8, std::numeric_limits<float>::quiet_NaN());
    one[5] = 0.0f;
    check(ts.sample(one, sp, 1u) == 5, "TokenSampler: finite subset with NaN peers samples the finite token");

    // Chain sampled acceptance equals tree sampled acceptance on a chain, including stop and max_new.
    q::DdTreeMeta chain{};
    q::set_chain_meta(chain, 4);
    const int32_t ver[4] = {10, 20, 30, 40};
    const int32_t sampled[4] = {20, 30, 99, 0};
    const auto stop99 = [](int32_t id) { return id == 99; };
    int32_t emit_chain[4]{};
    int32_t emit_tree[4]{};
    int32_t path[4]{};
    const int kc = b70::spec_accept_sampled(ver, sampled, 3, 8, stop99, emit_chain);
    const int kt = q::tree_sample_accept(ver, sampled, chain, 4, 8, stop99, emit_tree, path);
    check(kc == kt && kc == 3, "sampled chain parity: stop token at row 2 ends emission");
    for (int i = 0; i < kc; ++i) check(emit_chain[i] == emit_tree[i], "sampled chain parity: emitted tokens match");
    const int k_root_stop = q::tree_sample_accept(
        ver, (const int32_t[4]){99, 0, 0, 0}, chain, 4, 8, stop99, emit_tree, path);
    check(k_root_stop == 1 && emit_tree[0] == 99, "sampled tree stop at root emits only the stop");
    const int k_cap = q::tree_sample_accept(ver, sampled, chain, 4, 2, stop99, emit_tree, path);
    check(k_cap == 2 && emit_tree[0] == 20 && emit_tree[1] == 30, "sampled tree max_new bound");
}

void test_prefix_screen() {
    constexpr int V = 64;
    constexpr int trials = 32;
    constexpr int steps = 24;
    TokenSampler ts;
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.seed = 0x20260586ULL;
    SamplingParams dp = sp;
    std::printf("=== #227 prefix-dependent tree screen (V=%d, trials=%d, steps=%d) ===\n", V, trials, steps);
    for (float sigma : {0.15f, 0.45f}) {
        for (float T : {0.6f, 0.8f, 1.0f}) {
            sp.temperature = dp.temperature = T;
            for (int B : {5, 8}) {
                const auto chain = run_prefix_screen(V, 0.90f, sigma, sp, dp, B, 7, 4, RankMode::Raw, true, trials, steps);
                const auto raw = run_prefix_screen(V, 0.90f, sigma, sp, dp, B, 7, 4, RankMode::Raw, false, trials, steps);
                const auto crn = run_prefix_screen(V, 0.90f, sigma, sp, dp, B, 7, 4, RankMode::CrnDraw, false, trials, steps);
                const auto noise = run_prefix_screen(V, 0.90f, sigma, sp, dp, B, 7, 4, RankMode::SplitmixNoise, false, trials, steps);
                auto tpc = [](const PrefixStats& r) {
                    return static_cast<double>(r.emitted) / static_cast<double>(std::max(1LL, r.calls));
                };
                const double tr = tpc(raw), tc = tpc(crn), tn = tpc(noise), tch = tpc(chain);
                std::printf("  T=%.1f sigma=%.2f B=%d | chain=%.3f raw=%.3f crn=%.3f (%.3fx raw, %.3fx chain) "
                            "noise=%.3f | parity=%lld/%lld\n",
                            T, sigma, B, tch, tr, tc, tc / tr, tc / tch, tn,
                            static_cast<long long>(crn.parity), static_cast<long long>(crn.total));
                check(crn.parity == crn.total && raw.parity == raw.total && chain.parity == chain.total &&
                          noise.parity == noise.total,
                      "prefix screen: exact serial token parity for every ranking policy");
                check(raw.rows <= static_cast<long long>(B) * raw.calls &&
                          crn.rows <= static_cast<long long>(B) * crn.calls,
                      "prefix screen: verify rows stay within budget B");
                check(tc > tr, "prefix screen: per-node CRN-u ranking beats raw tree");
            }
        }
    }
}

void test_lattice_screen() {
    constexpr int V = 64;
    constexpr int trials = 32;
    constexpr int steps = 24;
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.seed = 0x20260586ULL;
    SamplingParams dp = sp;
    std::printf("=== #227 fixed top-16 DDTree lattice screen (V=%d, trials=%d, steps=%d) ===\n", V, trials, steps);
    double max_lift = 0.0, min_lift = 10.0;
    for (float sigma : {0.15f, 0.45f}) {
        for (float T : {0.6f, 0.8f, 1.0f}) {
            sp.temperature = dp.temperature = T;
            for (int B : {5, 8}) {
                const auto raw = run_lattice_screen(V, 0.90f, sigma, sp, dp, B, false, trials, steps);
                const auto draw = run_lattice_screen(V, 0.90f, sigma, sp, dp, B, true, trials, steps);
                auto tpc = [](const LatticeStats& r) {
                    return static_cast<double>(r.emitted) / static_cast<double>(std::max(1LL, r.calls));
                };
                const double tr = tpc(raw), td = tpc(draw);
                const double lift = td / tr;
                max_lift = std::max(max_lift, lift);
                min_lift = std::min(min_lift, lift);
                std::printf("  T=%.1f sigma=%.2f B=%d | raw=%.3f (%lld rows/call) draw=%.3f (%.3fx) | parity=%lld/%lld\n",
                            T, sigma, B, tr, raw.rows / raw.calls, td, lift,
                            static_cast<long long>(draw.parity), static_cast<long long>(draw.total));
                check(raw.parity == raw.total && draw.parity == draw.total,
                      "lattice screen: exact serial token parity for raw and draw-informed ranking");
                check(raw.rows <= static_cast<long long>(B) * raw.calls &&
                          draw.rows <= static_cast<long long>(B) * draw.calls,
                      "lattice screen: verify rows stay within budget B");
            }
        }
    }
    std::printf("  lattice draw/raw lift range = %.3fx .. %.3fx\n", min_lift, max_lift);
    check(max_lift < 1.05, "lattice screen: no >=5% lift at M <= 8");
}

} // namespace

int main() {
    test_contract_and_fail_closed();
    test_prefix_screen();
    test_lattice_screen();
    if (g_failures == 0) {
        std::printf("CPU_DRAWSPEC_PROBE_227 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_DRAWSPEC_PROBE_227 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
