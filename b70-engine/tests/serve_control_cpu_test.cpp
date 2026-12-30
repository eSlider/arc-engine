// serve_control_cpu_test.cpp — host-only tests for #103 serve cancellation/progress.
// No GPU / no SYCL.
//
// Build/run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror b70-engine/tests/serve_control_cpu_test.cpp -o /tmp/serve_control_cpu_test
//   /tmp/serve_control_cpu_test

#include "../src/serve_control.hpp"
#include "../src/models/prefill_backend.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

void test_capabilities() {
    const auto legacy = b70::serve::parse_cap_line(
        "@@CAP g2=1 sampling=1 penalties=1 host_cache=0 vision=0 wide_mask=0 slot_chunk=0 "
        "lookup=0 video=0 json_schema=1 ckpt=4");
    check(!legacy.cancel && !legacy.progress, "legacy CAP has no cancel/progress");
    const auto ext = b70::serve::parse_cap_line(
        "@@CAP g2=1 sampling=1 penalties=1 host_cache=0 vision=0 wide_mask=0 slot_chunk=0 "
        "lookup=0 video=0 json_schema=1 ckpt=4 cancel=1 progress=1 base_edges=1 "
        "edge_persist_async=1");
    check(ext.cancel && ext.progress && ext.base_edges && ext.edge_persist_async,
          "extended CAP advertises cancel=1 progress=1 base_edges=1 edge_persist_async=1");
    const auto no_edges = b70::serve::parse_cap_line("@@CAP cancel=1 progress=1");
    check(!no_edges.base_edges && !no_edges.edge_persist_async,
          "legacy CAP has no base_edges/edge_persist_async");
    const auto disabled = b70::serve::parse_cap_line("@@CAP cancel=0 progress=1");
    check(!disabled.cancel && disabled.progress, "CAP flags are parsed independently");
    const auto not_cap = b70::serve::parse_cap_line("@@READY cancel=1 progress=1");
    check(!not_cap.cancel && !not_cap.progress, "non-CAP lines do not parse as capabilities");
}

void test_x_command() {
    bool on = false;
    int ms = 0;
    check(b70::serve::parse_x_command("X 1", on, ms) && on && ms == 250, "X 1 default interval");
    check(b70::serve::parse_x_command("X 1 100", on, ms) && on && ms == 100, "X 1 100 interval");
    check(b70::serve::parse_x_command("X 1 50", on, ms) && on && ms == 50, "X 1 min interval");
    check(b70::serve::parse_x_command("X 0", on, ms) && !on, "X 0 disables");
    check(!b70::serve::parse_x_command("X 2", on, ms), "X 2 rejected");
    check(!b70::serve::parse_x_command("X", on, ms), "bare X rejected");
    check(!b70::serve::parse_x_command("X 1 49", on, ms), "interval below min rejected");
    check(!b70::serve::parse_x_command("X 1 60001", on, ms), "interval above max rejected");
    check(!b70::serve::parse_x_command("X 1 abc", on, ms), "non-numeric interval rejected");
    check(!b70::serve::parse_x_command("X 1 100 extra", on, ms), "extra argument rejected");
    check(!b70::serve::parse_x_command("X 0 100", on, ms), "X 0 with interval rejected");
    check(!b70::serve::parse_x_command("Y 1", on, ms), "non-X command rejected");

    check(b70::serve::is_cancel_line("A"), "A is cancel line");
    check(b70::serve::is_cancel_line(" A\r"), "trimmed A is cancel line");
    check(b70::serve::is_cancel_line("\tA\t"), "tab-trimmed A is cancel line");
    check(!b70::serve::is_cancel_line("A 1"), "A with args is not cancel line");
    check(!b70::serve::is_cancel_line("AB"), "AB is not cancel line");
    check(!b70::serve::is_cancel_line(""), "empty is not cancel line");

    b70::serve::ServeControl ctrl;
    check(!ctrl.opt_in && ctrl.progress_ms == 250 && !ctrl.abort_requested, "control default legacy");
    ctrl.set_opt_in(true, 100);
    ctrl.abort_requested = true;
    check(ctrl.opt_in && ctrl.progress_ms == 100, "set_opt_in enables and stores interval");
    ctrl.set_opt_in(false, 100);
    check(!ctrl.opt_in && ctrl.progress_ms == 250 && !ctrl.abort_requested, "set_opt_in(false) clears abort");
}

void test_progress_throttle() {
    b70::serve::ProgressThrottle t;
    t.reset(250);
    check(!t.should_emit(0.0), "first event at 0 withheld");
    check(!t.should_emit(249.9), "event before interval withheld");
    check(t.should_emit(250.0) && t.emitted == 1, "event at interval emitted");
    check(!t.should_emit(499.9), "event inside next interval withheld");
    check(t.should_emit(500.0) && t.emitted == 2, "second interval emitted");
    check(!t.should_emit(500.1), "event just after interval withheld");
    check(t.should_emit(750.0) && t.emitted == 3, "third interval emitted");
    t.reset(50);
    check(t.emitted == 0 && !t.should_emit(49.0) && t.should_emit(50.0), "reset applies new interval");
}

#if defined(__linux__) || defined(__APPLE__)
void test_line_reader() {
    int fds[2];
    check(::pipe(fds) == 0, "pipe created");
    b70::serve::LineReader r(fds[0]);
    const char* first = "F 1 2\nA\nB 3\n";
    check(::write(fds[1], first, std::strlen(first)) == static_cast<ssize_t>(std::strlen(first)), "write batch");
    std::string line;
    check(r.read_line(line) && line == "F 1 2", "read_line keeps pipelined lines buffered");
    bool cancel = false;
    check(r.poll_for_cancel(cancel) && cancel, "pipelined A detected by non-blocking poll");
    check(r.read_line(line) && line == "B 3", "non-cancel pipelined line survives poll");
    cancel = true;
    check(!r.poll_for_cancel(cancel) && !cancel, "poll with no readable data returns immediately");

    const char* partial = "A";
    check(::write(fds[1], partial, 1) == 1, "write partial cancel");
    check(!r.poll_for_cancel(cancel) && !cancel, "partial A without newline does not cancel");
    check(::write(fds[1], "\n", 1) == 1, "finish cancel line");
    check(r.poll_for_cancel(cancel) && cancel, "completed pipelined A cancels");

    const char* tail = "tail";
    check(::write(fds[1], tail, 4) == 4, "write tail without newline");
    ::close(fds[1]);
    check(!r.poll_for_cancel(cancel) && !cancel, "EOF with partial line is not cancel");
    check(r.read_line(line) && line == "tail", "EOF yields unterminated leftover line");
    check(!r.read_line(line), "EOF yields no more lines");
    ::close(fds[0]);
}
#endif

struct Call {
    std::vector<int32_t> tokens;
    int M = 0;
    bool compute_logits = false;
};

class FakeGraph final : public b70::ModelGraph {
public:
    int pos = 0;
    int chunk_cap = 4;
    std::vector<Call> calls;

    void reset() override {
        pos = 0;
        calls.clear();
    }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        Call c;
        c.tokens.assign(tokens, tokens + M);
        c.M = M;
        c.compute_logits = compute_logits;
        calls.push_back(c);
        pos += M;
        return 1000 + M;
    }
    int current_pos() const override { return pos; }
    size_t total_vram_bytes() const override { return 0; }
    int max_prefill_chunk() const override { return chunk_cap; }
};

struct Run {
    FakeGraph& g;
    int checks = 0;
    int cancel_at_check = -1;
    bool cancel_after_last = false;
    bool saw_last = false;
    int progress_calls = 0;
    int last_committed = -1;
    int last_total = -1;
    double last_elapsed = -1.0;
    bool elapsed_monotonic = true;

    static int32_t forward(void* self, const int32_t* tokens, int M, bool compute_logits) {
        auto* r = static_cast<Run*>(self);
        r->saw_last = compute_logits;
        return r->g.forward_chunk(tokens, M, compute_logits);
    }
    static bool cancel_cb(void* self) {
        auto* r = static_cast<Run*>(self);
        ++r->checks;
        if (r->cancel_at_check >= 0 && r->checks >= r->cancel_at_check) return true;
        if (r->cancel_after_last && r->saw_last) return true;
        return false;
    }
    static void progress_cb(void* self, int committed, int total, double elapsed_ms) {
        auto* r = static_cast<Run*>(self);
        if (r->progress_calls > 0 && elapsed_ms < r->last_elapsed) r->elapsed_monotonic = false;
        ++r->progress_calls;
        r->last_committed = committed;
        r->last_total = total;
        r->last_elapsed = elapsed_ms;
    }
};

void run_prefill(Run& r, const std::vector<int32_t>& toks, bool cancelled) {
    b70::PrefillContext ctx;
    ctx.graph = &r.g;
    ctx.cur_pos = 0;
    ctx.forward_chunk = &Run::forward;
    ctx.self = &r;
    ctx.cancel_requested = &Run::cancel_cb;
    ctx.progress = &Run::progress_cb;
    ctx.control = &r;
    b70::ChunkedPrefill backend;
    bool threw = false;
    try {
        (void)backend.run(toks, ctx);
    } catch (const b70::RequestCancelled&) {
        threw = true;
    }
    check(threw == cancelled, cancelled ? "cancel throws RequestCancelled" : "normal prefill does not throw");
}

void test_prefill_abort_boundaries() {
    std::vector<int32_t> toks(10);
    for (int i = 0; i < 10; ++i) toks[static_cast<size_t>(i)] = 100 + i;

    {
        FakeGraph g;
        Run r{g};
        r.cancel_at_check = 2;   // first check before chunk 0, second before chunk 1
        run_prefill(r, toks, true);
        check(g.calls.size() == 1 && g.calls[0].M == 4, "cancel at chunk boundary after 1 chunk");
        check(r.progress_calls == 1 && r.last_committed == 4 && r.last_total == 10,
              "cancel progress reports committed chunk count");
        check(r.checks == 2, "cancel checked before each chunk");
    }
    {
        FakeGraph g;
        Run r{g};
        r.cancel_at_check = 1;
        run_prefill(r, toks, true);
        check(g.calls.empty() && r.progress_calls == 0 && r.last_committed == -1,
              "cancel before first chunk makes no forward call");
    }
    {
        FakeGraph g;
        Run r{g};
        r.cancel_after_last = true;
        run_prefill(r, toks, true);
        check(g.calls.size() == 3 && r.progress_calls == 3 &&
              r.last_committed == 10 && r.last_total == 10,
              "cancel during final chunk detected after chunk");
    }
    {
        FakeGraph g;
        Run r{g};
        run_prefill(r, toks, false);
        check(g.calls.size() == 3, "normal prefill runs all chunks");
        check(g.calls[0].M == 4 && g.calls[1].M == 4 && g.calls[2].M == 2,
              "normal prefill chunk sizes unchanged");
        check(!g.calls[0].compute_logits && !g.calls[1].compute_logits && g.calls[2].compute_logits,
              "normal prefill logits only on last chunk");
        check(r.progress_calls == 3 && r.last_committed == 10 && r.last_total == 10 &&
              r.elapsed_monotonic, "progress called per chunk with monotonic elapsed");
    }
    {
        FakeGraph g;
        Run r{g};
        run_prefill(r, {}, false);
        check(g.calls.empty() && r.progress_calls == 0, "empty prompt unchanged");
    }
}

struct FakeJsonGraph {
    bool json_reset_called = false;
    void json_reset() { json_reset_called = true; }
};
struct FakeEngine {
    FakeJsonGraph graph_obj;
    FakeJsonGraph* graph = &graph_obj;
    int reset_calls = 0;
    void reset() { ++reset_calls; }
};

void test_locked_line_writer() {
    FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile for locked line writer");
    if (!f) return;
    const int per_thread = 500;
    auto writer = [&](int tid) {
        for (int i = 0; i < per_thread; ++i) {
            const std::string line =
                "@@EV" + std::to_string(tid) + " " + std::to_string(i) + " payload";
            b70::serve::write_line_locked(f, line);
        }
    };
    std::thread a(writer, 0);
    std::thread b(writer, 1);
    a.join();
    b.join();
    std::rewind(f);
    int got[2] = {0, 0};
    bool bad = false;
    char buf[256];
    while (std::fgets(buf, sizeof(buf), f)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        int tid = -1;
        if (line.rfind("@@EV0 ", 0) == 0) tid = 0;
        else if (line.rfind("@@EV1 ", 0) == 0) tid = 1;
        if (tid < 0) {
            bad = true;
            continue;
        }
        const std::string rest = line.substr(6);
        const std::string want = std::to_string(got[tid]) + " payload";
        if (rest != want) bad = true;
        ++got[tid];
    }
    check(!bad && got[0] == per_thread && got[1] == per_thread,
          "locked line writer keeps whole lines atomic under concurrent emitters");
    std::fclose(f);
}

void test_reset_after_abort() {
    FakeEngine eng;
    int32_t pending = 12345;
    b70::serve::reset_request_state(eng, pending);
    check(eng.reset_calls == 1 && eng.graph_obj.json_reset_called && pending == -1,
          "abort reset clears engine, structured-output cursor and pending token");
}

} // namespace

int main() {
    test_capabilities();
    test_x_command();
    test_progress_throttle();
#if defined(__linux__) || defined(__APPLE__)
    test_line_reader();
#endif
    test_prefill_abort_boundaries();
    test_locked_line_writer();
    test_reset_after_abort();
    if (failures != 0) {
        std::fprintf(stderr, "serve_control_cpu_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("serve_control_cpu_test: OK\n");
    return 0;
}
