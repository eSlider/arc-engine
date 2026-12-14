// prefill_backend_cpu_test.cpp — host-only check for the prefill facade.
//
//   g++ -std=c++20 -O2 -Wall -Wextra b70-engine/tests/prefill_backend_cpu_test.cpp -o /tmp/prefill_backend_cpu_test
//   /tmp/prefill_backend_cpu_test

#include "../src/models/prefill_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

template <class Fn>
void expect_throw(Fn fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL %s (no throw)\n", what);
        ++failures;
    } catch (const std::runtime_error&) {
    } catch (...) {
        std::fprintf(stderr, "FAIL %s (wrong exception)\n", what);
        ++failures;
    }
}

struct Call {
    std::vector<int32_t> tokens;
    int M = 0;
    bool compute_logits = false;
};

class FakeGraph final : public b70::ModelGraph {
public:
    int pos = 0;
    int chunk_cap = 4;
    int notify_total = -1;
    int notify_calls = 0;
    std::vector<int32_t> fed;
    std::vector<Call> calls;

    void reset() override {
        pos = 0;
        fed.clear();
        calls.clear();
    }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        Call c;
        c.tokens.assign(tokens, tokens + M);
        c.M = M;
        c.compute_logits = compute_logits;
        calls.push_back(c);
        fed.insert(fed.end(), tokens, tokens + M);
        pos += M;
        return 1000 + M;
    }
    int current_pos() const override { return pos; }
    size_t total_vram_bytes() const override { return 0; }
    int max_prefill_chunk() const override { return chunk_cap; }
    void notify_prefill_total(int total) override {
        notify_total = total;
        ++notify_calls;
    }
};

struct Adapter {
    FakeGraph& g;
    static int32_t forward(void* self, const int32_t* tokens, int M, bool compute_logits) {
        return static_cast<Adapter*>(self)->g.forward_chunk(tokens, M, compute_logits);
    }
};

void chunk_case() {
    FakeGraph g;
    g.chunk_cap = 4;
    Adapter ad{g};
    b70::PrefillContext ctx;
    ctx.graph = &g;
    ctx.cur_pos = 3;
    ctx.prefill_total_hint = -1;
    ctx.forward_chunk = &Adapter::forward;
    ctx.self = &ad;
    std::vector<int32_t> toks(10);
    for (int i = 0; i < 10; ++i) toks[static_cast<size_t>(i)] = 100 + i;

    b70::ChunkedPrefill backend;
    int32_t next = backend.run(toks, ctx);
    check(next == 1002, "chunked: last chunk (2 tokens) next token");
    check(g.notify_calls == 1 && g.notify_total == 13, "chunked: notify_prefill_total(cur_pos + size)");
    check(g.calls.size() == 3, "chunked: 3 chunks for 10 tokens with cap 4");
    check(g.calls[0].M == 4 && g.calls[0].compute_logits == false, "chunked: chunk 0 = 4, no logits");
    check(g.calls[1].M == 4 && g.calls[1].compute_logits == false, "chunked: chunk 1 = 4, no logits");
    check(g.calls[2].M == 2 && g.calls[2].compute_logits == true, "chunked: chunk 2 = 2, logits");
    check(g.calls[0].tokens[0] == 100 && g.calls[2].tokens[1] == 109, "chunked: token slices");
    check(g.fed == toks, "chunked: feeds every token once in order");
}

void hint_and_env_chunk_case() {
    FakeGraph g;
    g.chunk_cap = 8;
    Adapter ad{g};
    b70::PrefillContext ctx;
    ctx.graph = &g;
    ctx.cur_pos = 2;
    ctx.prefill_total_hint = 99;
    ctx.forward_chunk = &Adapter::forward;
    ctx.self = &ad;
    setenv("B70_PREFILL_CHUNK", "2", 1);
    std::vector<int32_t> toks(5, 7);
    b70::ChunkedPrefill backend;
    int32_t next = backend.run(toks, ctx);
    unsetenv("B70_PREFILL_CHUNK");
    check(next == 1001, "chunked env: last chunk of 1 token");
    check(g.notify_total == 99, "chunked env: explicit prefill_total_hint wins");
    check(g.calls.size() == 3 && g.calls[0].M == 2 && g.calls[1].M == 2 && g.calls[2].M == 1,
          "chunked env: B70_PREFILL_CHUNK overrides chunk cap");
    check(g.calls[2].compute_logits && !g.calls[1].compute_logits, "chunked env: logits only last");
}

void empty_case() {
    FakeGraph g;
    Adapter ad{g};
    b70::PrefillContext ctx;
    ctx.graph = &g;
    ctx.forward_chunk = &Adapter::forward;
    ctx.self = &ad;
    b70::ChunkedPrefill backend;
    check(backend.run({}, ctx) == -1, "empty prompt returns -1");
    check(g.calls.empty() && g.notify_calls == 0, "empty prompt makes no calls");
}

void mode_parse_case() {
    b70::PrefillMode m = b70::PrefillMode::Merged;
    check(b70::parse_prefill_mode(nullptr, m) && m == b70::PrefillMode::Chunked, "parse null -> chunked");
    check(b70::parse_prefill_mode("", m) && m == b70::PrefillMode::Chunked, "parse empty -> chunked");
    check(b70::parse_prefill_mode("chunked", m) && m == b70::PrefillMode::Chunked, "parse chunked");
    check(b70::parse_prefill_mode("layer_major", m) && m == b70::PrefillMode::LayerMajor, "parse layer_major");
    check(b70::parse_prefill_mode("merged", m) && m == b70::PrefillMode::Merged, "parse merged");
    check(!b70::parse_prefill_mode("bogus", m), "parse rejects unknown");

    unsetenv("B70_PREFILL_MODE");
    check(b70::prefill_mode_from_env() == b70::PrefillMode::Chunked, "env unset -> chunked");
    setenv("B70_PREFILL_MODE", "chunked", 1);
    check(b70::prefill_mode_from_env() == b70::PrefillMode::Chunked, "env chunked");
    setenv("B70_PREFILL_MODE", "bogus", 1);
    expect_throw([] { (void)b70::prefill_mode_from_env(); }, "env unknown throws fail-closed");
    unsetenv("B70_PREFILL_MODE");

    check(b70::make_prefill_backend(b70::PrefillMode::Chunked)->mode() == b70::PrefillMode::Chunked,
          "factory chunked");
    auto lm = b70::make_prefill_backend(b70::PrefillMode::LayerMajor);
    auto mg = b70::make_prefill_backend(b70::PrefillMode::Merged);
    FakeGraph g;
    b70::PrefillContext ctx;
    std::vector<int32_t> toks{1};
    expect_throw([&] { (void)lm->run(toks, ctx); }, "layer_major stub throws");
    expect_throw([&] { (void)mg->run(toks, ctx); }, "merged stub throws");
    (void)g;
}

} // namespace

int main() {
    chunk_case();
    hint_and_env_chunk_case();
    empty_case();
    mode_parse_case();
    if (failures != 0) {
        std::fprintf(stderr, "prefill_backend_cpu_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill_backend_cpu_test: OK\n");
    return 0;
}
