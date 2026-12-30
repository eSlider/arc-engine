package main

import (
	"reflect"
	"strings"
	"testing"
)

func TestParseReady(t *testing.T) {
	line := "@@READY arch=qwen4exp ctx=4096 kv=f16 vocab=248320 eos=248044 tp=2 slots=2 mtp=4 mtp_adaptive=1 tok=1 spec=mtp json_schema=1 ckpt=4 ckpt_bytes=123 base=2 mode=lossless prefill=fp32"
	info, err := parseReady(line)
	if err != nil {
		t.Fatal(err)
	}
	if info["arch"] != "qwen4exp" || info.int("slots") != 2 || info.int("mtp") != 4 ||
		info.int("mtp_adaptive") != 1 || info.int("ckpt") != 4 || info.int("base") != 2 {
		t.Fatalf("ready = %v", info)
	}
	if _, err := parseReady("@@READY arch=qwen4exp"); err == nil {
		t.Fatal("expected missing keys to fail")
	}
	if _, err := parseReady("@@CAP g2=1"); err == nil {
		t.Fatal("expected non-READY line to fail")
	}
}

func TestEngineArgsAndEnv(t *testing.T) {
	s := spec{
		model: "/m/x", ple: "/m/ple", cards: "0,1", ctx: 4096, mode: "lossless",
		kv: "f16", mtp: 4, mtpAdapt: true, slots: 2, ckptSlots: 4, baseSlots: 2,
		basePin: 1, baseDir: "/tmp/base-dir",
	}
	got := strings.Join(engineArgs(s), " ")
	for _, want := range []string{
		"--model /m/x --ple /m/ple", "--cards 0,1 --ctx 4096",
		"--mode lossless --kv f16", "--mtp 4 --mtp-adaptive", "--slots 2",
		"--ckpt-slots 4", "--base-slots 2", "--base-pin 1", "--base-dir /tmp/base-dir", "--serve",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("args %q missing %q", got, want)
		}
	}
	env := sanitizedEnv([]string{"PATH=/usr/bin", "B70_XEBIT3=1"}, map[string]string{"B70_SPILL_GATE": "report"})
	joined := strings.Join(env, "\n")
	if strings.Contains(joined, "B70_XEBIT3") || !strings.Contains(joined, "PATH=/usr/bin") ||
		!strings.Contains(joined, "B70_SPILL_GATE=report") {
		t.Fatalf("env = %v", env)
	}
	parsed, err := parseKVEnv([]string{"A=1,B=2", "C=x=y"})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(parsed, map[string]string{"A": "1", "B": "2", "C": "x=y"}) {
		t.Fatalf("parseKVEnv = %v", parsed)
	}
	if _, err := parseKVEnv([]string{"BROKEN"}); err == nil {
		t.Fatal("expected malformed env to fail")
	}
}

func TestCompareTokens(t *testing.T) {
	same := compareTokens("repeat", []int{1, 2, 3}, []int{1, 2, 3})
	if !same.Same || same.Detail != "" {
		t.Fatalf("identical streams reported as diff: %+v", same)
	}
	diff := compareTokens("aba", []int{1, 2, 3, 4}, []int{1, 9, 3, 4})
	if diff.Same || diff.LeftN != 4 || !strings.Contains(diff.Detail, "at 1 (2 vs 9)") {
		t.Fatalf("wrong diff: %+v", diff)
	}
	short := compareTokens("restore", []int{1, 2}, []int{1, 2, 3})
	if short.Same || !strings.Contains(short.Detail, "count 2 vs 3") {
		t.Fatalf("wrong length diff: %+v", short)
	}
}

func TestSplitPrefixKeepsBothSidesNonEmpty(t *testing.T) {
	for _, n := range []int{2, 3, 12, 13} {
		toks := make([]int, n)
		for i := range toks {
			toks[i] = i + 1
		}
		prefix, tail := splitPrefix(toks)
		if len(prefix) == 0 || len(tail) == 0 || len(prefix)+len(tail) != n {
			t.Fatalf("split(%d) = %d + %d", n, len(prefix), len(tail))
		}
		if !reflect.DeepEqual(append(append([]int{}, prefix...), tail...), toks) {
			t.Fatalf("split(%d) changed tokens", n)
		}
	}
}

func TestParseEvictedAndDeltaCapability(t *testing.T) {
	if got := parseEvicted([]string{"evicted=-"}); len(got) != 0 {
		t.Fatalf("evicted=- parsed as %v", got)
	}
	if got := parseEvicted([]string{"evicted=3,7"}); !reflect.DeepEqual(got, []int{3, 7}) {
		t.Fatalf("evicted=3,7 parsed as %v", got)
	}
	caps := parseCap("@@CAP ckpt=4 cancel=1 progress=1 base_edges=1 edge_persist_async=1")
	if caps["base_edges"] != "1" || caps["edge_persist_async"] != "1" {
		t.Fatalf("delta capabilities missing: %v", caps)
	}
}

func TestParseAsyncPersistEvents(t *testing.T) {
	written, err := parseAsyncEvent("@@DWRITTEN 7 66525704 26.98")
	if err != nil {
		t.Fatal(err)
	}
	if written.Kind != "@@DWRITTEN" || written.ID != 7 || written.Bytes != 66525704 || written.MS != 26.98 {
		t.Fatalf("written = %+v", written)
	}
	writeErr, err := parseAsyncEvent("@@DWRITEERR 8 edge_write_failed 0.12")
	if err != nil {
		t.Fatal(err)
	}
	if writeErr.Kind != "@@DWRITEERR" || writeErr.ID != 8 || writeErr.Code != "edge_write_failed" ||
		writeErr.MS != 0.12 {
		t.Fatalf("writeErr = %+v", writeErr)
	}
	for _, bad := range []string{
		"@@DWRITTEN 7",
		"@@DWRITTEN x 1 2.0",
		"@@DWRITEERR 8",
		"@@DWRITEERR 8 code nope",
		"@@OK",
	} {
		if _, err := parseAsyncEvent(bad); err == nil {
			t.Fatalf("parseAsyncEvent(%q) succeeded", bad)
		}
	}
	if !isAsyncEventLine("@@DWRITTEN 1 2 3.0") || !isAsyncEventLine("@@DWRITEERR 1 code 3.0") ||
		isAsyncEventLine("@@DQUEUED 1") {
		t.Fatal("async event line classifier mismatch")
	}
}

func TestParseCapAndControlLines(t *testing.T) {
	caps := parseCap("@@CAP g2=1 sampling=1 penalties=1 host_cache=0 vision=0 wide_mask=0 slot_chunk=0 lookup=0 video=0 json_schema=1 ckpt=4 cancel=1 progress=1")
	if caps["cancel"] != "1" || caps["progress"] != "1" || caps["ckpt"] != "4" {
		t.Fatalf("caps = %v", caps)
	}
	legacy := parseCap("@@READY arch=qwen4exp cancel=1 progress=1")
	if len(legacy) != 0 {
		t.Fatalf("non-CAP line parsed: %v", legacy)
	}
	ev, err := parseProgress("@@PROG prefill committed=4096 total=60000 elapsed_ms=512.3")
	if err != nil || ev.committed != 4096 || ev.total != 60000 || ev.elapsedMs != 512.3 {
		t.Fatalf("parseProgress = %+v, %v", ev, err)
	}
	if _, err := parseProgress("@@PROG prefill committed=x total=2 elapsed_ms=1"); err == nil {
		t.Fatal("expected bad committed to fail")
	}
	phase, fields, err := parseAborted("@@ABORTED prefill committed=2048 total=4080 elapsed_ms=100.5")
	if err != nil || phase != "prefill" || fields["committed"] != "2048" || fields["total"] != "4080" {
		t.Fatalf("parseAborted = %q %v %v", phase, fields, err)
	}
	phase, fields, err = parseAborted("@@ABORTED decode emitted=7 elapsed_ms=21.4")
	if err != nil || phase != "decode" || fields["emitted"] != "7" {
		t.Fatalf("parseAborted decode = %q %v %v", phase, fields, err)
	}
	if _, _, err := parseAborted("@@PROG prefill committed=1 total=2 elapsed_ms=3"); err == nil {
		t.Fatal("expected non-ABORTED to fail")
	}
}

func TestSummarizeFailsOnlyInStrictMode(t *testing.T) {
	results := []cmpResult{
		{Name: "ok", Same: true, LeftN: 3},
		{Name: "diff", Same: false, Detail: "tokens differ at 0 (1 vs 2)", LeftN: 3},
	}
	if n := summarize(results, true); n != 1 {
		t.Fatalf("strict failures = %d, want 1", n)
	}
	if n := summarize(results, false); n != 0 {
		t.Fatalf("reported failures = %d, want 0", n)
	}
}
