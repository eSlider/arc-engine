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
