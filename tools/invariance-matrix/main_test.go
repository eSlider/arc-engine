package main

import (
	"reflect"
	"strings"
	"testing"
)

func TestParseEngineOutput(t *testing.T) {
	out := "PREFILL 12 tok\nDECODE 4 tok\nTOKENS 10,20,30\nTEXT hi\n"
	got, err := parseEngineOutput(out, false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{10, 20, 30}; !reflect.DeepEqual(got, want) {
		t.Fatalf("tokens = %v, want %v", got, want)
	}
	wide := "WIDE_DECODE B=4\nSLOT0_TOKENS 7,8,9\n"
	got, err = parseEngineOutput(wide, true)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{7, 8, 9}; !reflect.DeepEqual(got, want) {
		t.Fatalf("wide tokens = %v, want %v", got, want)
	}
	if _, err := parseEngineOutput("no stream here\n", false); err == nil {
		t.Fatal("expected missing TOKENS to fail")
	}
}

func TestParseWideParity(t *testing.T) {
	out := "WIDE_DECODE B=4\nWIDE_PARITY  slots=0..3 steps=64/64 | tokens=260/260 (100.00%) | exact_slots=4/4 [EXACT PASS]\n"
	ok, diff := parseWideParity(out)
	if ok == nil || !*ok || diff != "" {
		t.Fatalf("parseWideParity pass = %v %q", ok, diff)
	}
	bad := "WIDE_PARITY  slots=0..3 steps=64/64 | tokens=253/260 (97.31%) | exact_slots=3/4 [DIFF]\n" +
		"WIDE_PARITY_FIRST_DIFF slot=3 step=58 wide=98418 ref=112412\n"
	ok, diff = parseWideParity(bad)
	if ok == nil || *ok || !strings.Contains(diff, "slot=3") {
		t.Fatalf("parseWideParity diff = %v %q", ok, diff)
	}
}

func TestCompareTokens(t *testing.T) {
	c := Case{Name: "slots4", Prompt: "short", GuaranteedLossless: true, GuaranteedQ8: true}
	same := compareTokens("t", "lossless-f16", c, []int{1, 2, 3}, []int{1, 2, 3})
	if !same.Same || same.DiffAt != 0 {
		t.Fatalf("identical streams reported as diff: %+v", same)
	}
	diff := compareTokens("t", "q8_0", c, []int{1, 2, 3, 4}, []int{1, 9, 3, 4})
	if diff.Same || diff.DiffAt != 1 || diff.Left != 2 || diff.Right != 9 {
		t.Fatalf("wrong diff: %+v", diff)
	}
	short := compareTokens("t", "q8_0", c, []int{1, 2}, []int{1, 2, 3})
	if short.Same || short.DiffAt != 2 || short.LeftN != 2 || short.RightN != 3 {
		t.Fatalf("wrong length diff: %+v", short)
	}
}

func TestCompareWideUsesCommonPrefix(t *testing.T) {
	c := Case{Name: "wide-b4", Prompt: "short", Compare: "wide"}
	// Wide prints gen+1 rows; baseline prints gen rows.
	got := compareWide("t", "q8_0", c, []int{1, 2, 3}, []int{1, 2, 3, 4})
	if !got.Same || got.LeftN != 3 || got.RightN != 4 {
		t.Fatalf("wide comparison = %+v", got)
	}
	bad := compareWide("t", "q8_0", c, []int{1, 2, 3}, []int{1, 9, 3, 4})
	if bad.Same || bad.DiffAt != 1 {
		t.Fatalf("wide diff = %+v", bad)
	}
}

func TestSanitizedEnvStripsInheritedB70AndAppliesOverrides(t *testing.T) {
	base := []string{
		"PATH=/usr/bin",
		"B70_PREFILL_CHUNK=999",
		"B70_XEBIT3=1",
		"LD_LIBRARY_PATH=/opt/lib",
	}
	got := sanitizedEnv(base, map[string]string{"B70_PREFILL_CHUNK": "64", "B70_PROBE": "1"})
	joined := strings.Join(got, "\n")
	for _, bad := range []string{"B70_XEBIT3", "B70_PREFILL_CHUNK=999"} {
		if strings.Contains(joined, bad) {
			t.Fatalf("sanitized env leaked %q: %v", bad, got)
		}
	}
	for _, want := range []string{"PATH=/usr/bin", "LD_LIBRARY_PATH=/opt/lib", "B70_PREFILL_CHUNK=64", "B70_PROBE=1"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("sanitized env missing %q: %v", want, got)
		}
	}
}

func TestParseKVEnv(t *testing.T) {
	env, err := parseKVEnv([]string{"B70_XEBIT3=1", "A=b=c"})
	if err != nil {
		t.Fatal(err)
	}
	if env["B70_XEBIT3"] != "1" || env["A"] != "b=c" {
		t.Fatalf("env = %v", env)
	}
	if _, err := parseKVEnv([]string{"BROKEN"}); err == nil {
		t.Fatal("expected malformed env to fail")
	}
}

func TestDefaultCasesAreUniqueAndWellFormed(t *testing.T) {
	seen := map[string]bool{}
	prompts := map[string]bool{"short": true, "nat": true}
	for _, c := range defaultCases() {
		key := c.Prompt + "/" + c.Name
		if seen[key] {
			t.Fatalf("duplicate case %s", key)
		}
		seen[key] = true
		if !prompts[c.Prompt] {
			t.Fatalf("case %s uses unknown prompt %q", c.Name, c.Prompt)
		}
		if c.Compare == "" {
			t.Fatalf("case %s has no compare mode", c.Name)
		}
		if c.Name == "wide-b4" && c.GuaranteedQ8 {
			t.Fatalf("q8_0 wide B=4 is documented as reported-only, not guaranteed")
		}
		if c.Name == "slots4" && c.Prompt == "nat" && (c.GuaranteedLossless || c.GuaranteedQ8) {
			t.Fatalf("multi-chunk slot4 is reported-only on nat")
		}
		if c.Name != "repeat" && c.GuaranteedFor("q8_0") {
			t.Fatalf("q8_0 case %s/%s must be reported-only (only determinism is guaranteed)", c.Prompt, c.Name)
		}
		if c.Prompt == "nat" && c.Name != "repeat" && c.GuaranteedFor("lossless-f16") {
			t.Fatalf("multi-chunk nat case %s must be reported-only", c.Name)
		}
	}
}
