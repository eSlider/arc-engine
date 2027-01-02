package prefillwarmupcontract

import (
	"os"
	"strings"
	"testing"
)

func readRepoFile(t *testing.T, rel string) string {
	t.Helper()
	b, err := os.ReadFile(rel)
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	return string(b)
}

func mustContain(t *testing.T, src, sub, label string) {
	t.Helper()
	if !strings.Contains(src, sub) {
		t.Errorf("%s: missing %q", label, sub)
	}
}

func testQwen4(t *testing.T) string {
	t.Helper()
	q4 := readRepoFile(t, "../../b70-engine/src/models/qwen4_graph.hpp")
	model := readRepoFile(t, "../../b70-engine/src/models/model_graph.hpp")
	engine := readRepoFile(t, "../../b70-engine/src/engine.hpp")
	header := readRepoFile(t, "../../shared/prefill_warmup.hpp")

	// Host-safe gating logic and its header.
	for _, sub := range []string{
		"enum class PrefillWarmupGate",
		"inline PrefillWarmupGate prefill_warmup_gate(",
		"inline bool prefill_rewarm_needed(",
		"inline bool prefill_rewarm_attempt(",
		"enum class PrefillProfBucket",
		"inline PrefillProfBucket forward_chunk_prof_bucket(",
	} {
		mustContain(t, header, sub, "prefill_warmup.hpp")
	}

	// Profiler split: first M > 1 chunk after reset has its own bucket.
	for _, sub := range []string{
		`ProfAccum prof_prefill_first{"prefill_first", prof_on};`,
		"bool prof_prefill_first_done = false;",
		"prof_prefill_first.report(stderr);",
		"prof_prefill_first.reset_all();",
		"prof_prefill_first_done = false;",
		"forward_chunk_prof_bucket(M, prof_prefill_first_done)",
		"saved_host_rows = next_prof->host_rows;",
		"active_prof = next_prof;",
		"struct ActiveProfGuard {",
		"slot->host_rows = std::move(saved_host);",
		"} active_prof_guard{active_prof, own_prof, saved_host_rows};",
	} {
		mustContain(t, q4, sub, "qwen4_graph profiler split")
	}
	if got := strings.Count(q4, "if (active_prof == &prof_prefill_first) prof_prefill_first_done = true;"); got < 2 {
		t.Errorf("profiler split: want done-flag updates at both forward_chunk collect sites, got %d", got)
	}
	if strings.Index(q4, "saved_host_rows = next_prof->host_rows;") > strings.Index(q4, "active_prof = next_prof;") {
		t.Errorf("profiler split: host_rows snapshot must precede assigning active_prof")
	}

	// Warmup/rewarm gating and wiring.
	for _, sub := range []string{
		`env_flag("B70_PREWARM", true)`,
		`env_flag("B70_PREFILL_WARMUP", false)`,
		"prefill_warmup_gate(",
		"prefill_rewarm_needed(",
		"prefill_rewarm_attempt(",
		"void warmup_prefill_kernels()",
		"void rewarm_prefill_kernels()",
		"void finalize_load() override { rewarm_prefill_kernels(); }",
		"void sync_and_release_bcs_pipe(bool interrupted = false) noexcept",
		"std::_Exit(1);",
		"WARN: prefill warmup failed",
		"prefill warmup SKIPPED: --slots",
	} {
		mustContain(t, q4, sub, "qwen4_graph warmup")
	}
	mustContain(t, model, "virtual void finalize_load() {}", "model_graph finalize_load")
	mustContain(t, engine, "graph->finalize_load();", "engine finalize_load hook")

	// Warmup function safety/order: barrier before recoverable try, drain on failure,
	// BCS sync/fail-closed and reset after the catch.
	start := strings.Index(q4, "    void warmup_prefill_kernels()")
	if start < 0 {
		t.Fatalf("warmup_prefill_kernels not found")
	}
	end := strings.Index(q4[start:], "public:\n    ~Qwen4Graph()")
	if end < 0 {
		t.Fatalf("warmup_prefill_kernels end marker not found")
	}
	fn := q4[start : start+end]
	barrierPos := strings.Index(fn, "for (auto& d : devs) d.q.wait_and_throw();")
	tryPos := strings.Index(fn, "try {")
	catchPos := strings.Index(fn, "} catch (...)")
	resetPos := strings.Index(fn, "        reset();")
	if barrierPos < 0 || tryPos < 0 || catchPos < 0 || resetPos < 0 {
		t.Fatalf("warmup function shape incomplete: barrier=%d try=%d catch=%d reset=%d", barrierPos, tryPos, catchPos, resetPos)
	}
	if !(barrierPos < tryPos) {
		t.Errorf("warmup: throwing queue barrier must precede the recoverable try block")
	}
	if !(catchPos < resetPos) {
		t.Errorf("warmup: reset() must run after the warmup catch block")
	}
	mustContain(t, fn, "ple_pool.wait_async();", "warmup pre-try PLE drain")
	mustContain(t, fn, "ple_uring.drain_discard();", "warmup pre-try uring drain")
	mustContain(t, fn, "for (auto& qc : q_copy) { try { qc.wait_and_throw(); } catch (...) {} }", "warmup failure q_copy drain")
	mustContain(t, fn, "for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }", "warmup failure devs drain")
	mustContain(t, fn, "sync_and_release_bcs_pipe(true);", "warmup failure BCS sync/release")
	mustContain(t, fn, "if (had_bcs && warmup_err) std::rethrow_exception(warmup_err);", "warmup failure BCS fail-closed")
	if strings.Contains(fn, "bcs_pipe.release();") {
		t.Errorf("warmup must not call bcs_pipe.release() directly")
	}
	if got := strings.Count(fn, "try { qc.wait_and_throw(); } catch (...) {}"); got < 1 ||
		!strings.Contains(fn, "try { d.q.wait_and_throw(); } catch (...) {}") {
		t.Errorf("warmup failure path must drain every queue")
	}

	// Destructor and constructor failure path use the hardened sync/release helper.
	if got := strings.Count(q4, "sync_and_release_bcs_pipe(false);"); got < 2 {
		t.Errorf("expected sync_and_release_bcs_pipe(false) in constructor catch and destructor, got %d", got)
	}
	if strings.Contains(q4, "#if defined(B70_HAS_L0_BCS_INTEROP)\n        bcs_pipe.release();") {
		t.Errorf("destructor still releases BCS pipe without sync")
	}
	return q4
}

func TestQwen4PrefillWarmupContract(t *testing.T) {
	testQwen4(t)
}
