// Command invariance-matrix runs the deterministic arithmetic-invariance matrix
// for b70_engine and compares greedy token streams across the axes the public
// contract in docs/quality-modes.md describes:
//
//   - repeat:      the same configuration run twice (determinism)
//   - slots:       --slots 1 vs --slots 4 for one request
//   - chunk:       different prefill chunk boundaries (B70_PREFILL_CHUNK, flat path)
//   - wide:        single-slot prefill/decode vs wide-bench B=1 and B=4 slot 0
//   - verify:      --mtp 0 vs --mtp 2 (single-row vs batched verify rows)
//
// Every case runs in both quality profiles: lossless-f16 (--mode lossless --kv
// f16) and q8_0 (--mode balanced --kv q8_0). A guaranteed case exits nonzero
// on any token difference; a reported case records the diff and first differing
// token in the table. -strict treats reported diffs as failures too, which is
// the gate for an opt-in consistency change.
//
// Usage (run from the tools module):
//
//	go run ./invariance-matrix -bin ../build/b70_engine \
//	    -model /path/Qwen4-35B-A3B.gguf -out ../build/invariance-matrix
//
// The engine process receives a sanitized environment: inherited B70_* variables
// are removed, then -env entries and the case's own overrides are applied.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Profile is one arithmetic quality profile from docs/quality-modes.md.
type Profile struct {
	Name string
	Args []string
}

var profiles = []Profile{
	{Name: "lossless-f16", Args: []string{"--mode", "lossless", "--kv", "f16"}},
	{Name: "q8_0", Args: []string{"--mode", "balanced", "--kv", "q8_0"}},
}

// Case is one comparison against the baseline run of the same profile/prompt.
type Case struct {
	Name               string
	Prompt             string // fixture name: short, nat
	GuaranteedLossless bool
	GuaranteedQ8       bool
	Variant            Variant
	Compare            string // tokens (default) or wide
}

func (c Case) GuaranteedFor(profile string) bool {
	if profile == "lossless-f16" {
		return c.GuaranteedLossless
	}
	return c.GuaranteedQ8
}

// Variant describes how one engine invocation differs from the baseline.
type Variant struct {
	Args []string
	Env  map[string]string
}

// baseline returns the common variant for a profile: greedy single request,
// --mtp 0, explicit --slots 1.
func baseline(p Profile) Variant {
	args := append([]string{}, p.Args...)
	args = append(args, "--mtp", "0", "--slots", "1")
	return Variant{Args: args}
}

type matrixSpec struct {
	model   string
	ple     string
	cards   string
	ctx     int
	gen     int
	timeout time.Duration
	env     []string
	strict  bool
	out     string
	bin     string
	only    []string
}

type runResult struct {
	Tokens       []int
	WideParityOK *bool
	WideDiff     string
	Log          string
}

// parseWideParity reads the engine's own all-slot parity line printed by
// --wide-bench. The matrix's SLOT0_TOKENS line only covers slot 0; the engine
// line covers every slot in the batch against single-slot forward_chunk.
func parseWideParity(out string) (*bool, string) {
	var ok *bool
	diff := ""
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "WIDE_PARITY ") {
			v := strings.Contains(line, "[EXACT PASS]")
			ok = &v
		} else if strings.HasPrefix(line, "WIDE_PARITY_FIRST_DIFF ") {
			diff = strings.TrimSpace(line)
		}
	}
	return ok, diff
}

type cmpResult struct {
	Case    Case
	Profile string
	Same    bool
	Reason  string
	DiffAt  int
	Left    int
	Right   int
	LeftN   int
	RightN  int
}

func parseTokenLine(out, prefix string) ([]int, error) {
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, prefix) {
			raw := strings.TrimSpace(strings.TrimPrefix(line, prefix))
			if raw == "" {
				return []int{}, nil
			}
			parts := strings.Split(raw, ",")
			toks := make([]int, 0, len(parts))
			for _, p := range parts {
				v, err := strconv.Atoi(strings.TrimSpace(p))
				if err != nil {
					return nil, fmt.Errorf("parse %q token %q: %w", prefix, p, err)
				}
				toks = append(toks, v)
			}
			return toks, nil
		}
	}
	return nil, fmt.Errorf("missing %q line", strings.TrimSpace(prefix))
}

func parseEngineOutput(out string, wide bool) ([]int, error) {
	if wide {
		return parseTokenLine(out, "SLOT0_TOKENS ")
	}
	return parseTokenLine(out, "TOKENS ")
}

func compareTokens(name, profile string, c Case, left, right []int) cmpResult {
	r := cmpResult{Case: c, Profile: profile, Same: true, LeftN: len(left), RightN: len(right)}
	n := len(left)
	if len(right) < n {
		n = len(right)
	}
	for i := 0; i < n; i++ {
		if left[i] != right[i] {
			r.Same = false
			r.DiffAt = i
			r.Left = left[i]
			r.Right = right[i]
			r.Reason = fmt.Sprintf("tokens differ at %d (%d vs %d)", i, left[i], right[i])
			return r
		}
	}
	if len(left) != len(right) {
		r.Same = false
		r.DiffAt = n
		if len(left) > n {
			r.Left = left[n]
		}
		if len(right) > n {
			r.Right = right[n]
		}
		r.Reason = fmt.Sprintf("token count %d vs %d (first extra at %d)", len(left), len(right), n)
	}
	return r
}

func compareWide(name, profile string, c Case, base, wide []int) cmpResult {
	// --wide-bench prints the prefill next token plus gen_n decoded tokens
	// (gen_n+1 rows); the baseline --gen N stream has N tokens. Compare the
	// common prefix of the generated stream and report the full row counts.
	n := len(base)
	if n > len(wide) {
		n = len(wide)
	}
	r := compareTokens(name, profile, c, base[:n], wide[:n])
	r.LeftN = len(base)
	r.RightN = len(wide)
	return r
}

func sanitizedEnv(base []string, extra map[string]string) []string {
	out := make([]string, 0, len(base)+len(extra)+4)
	for _, kv := range base {
		if strings.HasPrefix(kv, "B70_") {
			continue
		}
		out = append(out, kv)
	}
	keys := make([]string, 0, len(extra))
	for k := range extra {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		out = append(out, k+"="+extra[k])
	}
	return out
}

func parseKVEnv(raw []string) (map[string]string, error) {
	out := map[string]string{}
	for _, item := range raw {
		if item == "" {
			continue
		}
		k, v, ok := strings.Cut(item, "=")
		if !ok || k == "" {
			return nil, fmt.Errorf("env entry %q: expected KEY=VALUE", item)
		}
		out[k] = v
	}
	return out, nil
}

type runner struct {
	spec     matrixSpec
	prompts  map[string]string
	baseEnv  []string
	extraEnv map[string]string
	logSeq   map[string]int
}

func (r *runner) run(ctx context.Context, profile Profile, promptName string, variant Variant, tag string) (runResult, error) {
	promptText, ok := r.prompts[promptName]
	if !ok {
		return runResult{}, fmt.Errorf("unknown prompt fixture %q", promptName)
	}
	args := []string{}
	args = append(args, "--model", r.spec.model)
	if r.spec.ple != "" {
		args = append(args, "--ple", r.spec.ple)
	}
	args = append(args, "--cards", r.spec.cards, "--ctx", strconv.Itoa(r.spec.ctx))
	args = append(args, variant.Args...)
	if !hasFlag(variant.Args, "--gen") {
		args = append(args, "--gen", strconv.Itoa(r.spec.gen))
	}
	args = append(args, "--prompt", promptText)

	env := map[string]string{}
	for k, v := range r.extraEnv {
		env[k] = v
	}
	for k, v := range variant.Env {
		env[k] = v
	}

	runCtx, cancel := context.WithTimeout(ctx, r.spec.timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, r.spec.bin, args...)
	cmd.Env = sanitizedEnv(append([]string{}, r.baseEnv...), env)
	outBytes, err := cmd.CombinedOutput()
	output := string(outBytes)
	logPath := ""
	if r.spec.out != "" {
		key := profile.Name + "-" + promptName + "-" + tag
		if n := r.logSeq[key]; n > 0 {
			key += "-" + strconv.Itoa(n+1)
		}
		r.logSeq[key]++
		logPath = filepath.Join(r.spec.out, key+".log")
		_ = os.WriteFile(logPath, outBytes, 0o600)
	}
	if err != nil {
		if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
			return runResult{Log: logPath}, fmt.Errorf("engine timed out after %s: %w", r.spec.timeout, err)
		}
		return runResult{Log: logPath}, fmt.Errorf("engine failed: %w (log %s)", err, logPath)
	}
	wide := strings.HasPrefix(strings.Join(variant.Args, " "), "--slots 4 --wide-bench") ||
		hasFlag(variant.Args, "--wide-bench")
	toks, err := parseEngineOutput(output, wide)
	if err != nil {
		return runResult{Log: logPath}, fmt.Errorf("%w (log %s)", err, logPath)
	}
	res := runResult{Tokens: toks, Log: logPath}
	if wide {
		res.WideParityOK, res.WideDiff = parseWideParity(output)
	}
	return res, nil
}

func hasFlag(args []string, name string) bool {
	for _, a := range args {
		if a == name || strings.HasPrefix(a, name+"=") {
			return true
		}
	}
	return false
}

func defaultCases() []Case {
	cases := []Case{
		// Determinism: identical configuration must reproduce the same stream.
		{Name: "repeat", Prompt: "short", GuaranteedLossless: true, GuaranteedQ8: true, Compare: "tokens"},
		{Name: "repeat", Prompt: "nat", GuaranteedLossless: true, GuaranteedQ8: true, Compare: "tokens"},

		// Slot count for one non-wide request. One chunk stays invariant; a
		// multi-chunk prompt changes the prefill schedule (wide slots disable the
		// TP pipeline), so only the observed result is reported.
		{Name: "slots4", Prompt: "short", GuaranteedLossless: true, Compare: "tokens",
			Variant: Variant{Args: []string{"--slots", "4"}}},
		{Name: "slots4", Prompt: "nat", Compare: "tokens",
			Variant: Variant{Args: []string{"--slots", "4"}}},

		// Wide path: single-row B=1 and batched B=4/B=8 (slot 0 compared to
		// baseline; --wide-bench also checks every slot in-process). B >= 8 is
		// the XMX wide projection family.
		{Name: "wide-b1", Prompt: "short", GuaranteedLossless: true, Compare: "wide",
			Variant: Variant{Args: []string{"--slots", "4", "--wide-bench", "1"}}},
		{Name: "wide-b4", Prompt: "short", GuaranteedLossless: true, Compare: "wide",
			Variant: Variant{Args: []string{"--slots", "4", "--wide-bench", "4"}}},
		{Name: "wide-b8", Prompt: "short", GuaranteedLossless: true, Compare: "wide",
			Variant: Variant{Args: []string{"--slots", "8", "--wide-bench", "8"}}},

		// Verify batch: single-row decode vs MTP verify rows. Lossless must be
		// exact; q8_0 cross-depth parity is documented as prompt-sensitive.
		{Name: "mtp2", Prompt: "short", GuaranteedLossless: true, Compare: "tokens",
			Variant: Variant{Args: []string{"--mtp", "2"}}},

		// Single-row vs batched prefill rows on a short prompt: chunk 1 / 4 / 16
		// splits the same tokens across the legacy (M < 16), chunkwise (M >= 16)
		// and WY (M >= 32 when enabled) GDN paths.
		{Name: "chunk1", Prompt: "short", GuaranteedLossless: true, Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_PREFILL_CHUNK": "1"}}},
		{Name: "chunk4", Prompt: "short", GuaranteedLossless: true, Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_PREFILL_CHUNK": "4"}}},
		{Name: "chunk16", Prompt: "short", GuaranteedLossless: true, Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_PREFILL_CHUNK": "16"}}},

		// Chunk boundaries on a prompt longer than the smallest chunk.
		{Name: "chunk64", Prompt: "nat", Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_PREFILL_CHUNK": "64"}}},
		{Name: "chunk128", Prompt: "nat", Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_PREFILL_CHUNK": "128"}}},
		{Name: "flat256", Prompt: "nat", Compare: "tokens",
			Variant: Variant{Env: map[string]string{"B70_TP_PIPELINED_PREFILL": "0"}}},
	}
	return cases
}

func loadPrompts(dir string) (map[string]string, error) {
	out := map[string]string{}
	for _, name := range []string{"short", "nat"} {
		b, err := os.ReadFile(filepath.Join(dir, name+".txt"))
		if err != nil {
			return nil, err
		}
		out[name] = string(b)
	}
	return out, nil
}

func runMatrix(ctx context.Context, spec matrixSpec, prompts map[string]string, cases []Case) ([]cmpResult, error) {
	if spec.out != "" {
		if err := os.MkdirAll(spec.out, 0o755); err != nil {
			return nil, err
		}
	}
	extra, err := parseKVEnv(spec.env)
	if err != nil {
		return nil, err
	}
	r := &runner{
		spec:     spec,
		prompts:  prompts,
		baseEnv:  os.Environ(),
		extraEnv: extra,
		logSeq:   map[string]int{},
	}

	type key struct{ profile, prompt string }
	baseCache := map[key]runResult{}
	baseFor := func(p Profile, prompt string) (runResult, error) {
		k := key{p.Name, prompt}
		if r, ok := baseCache[k]; ok {
			return r, nil
		}
		tag := "base"
		res, err := r.run(ctx, p, prompt, baseline(p), tag)
		if err != nil {
			return res, err
		}
		baseCache[k] = res
		return res, nil
	}

	selected := func(profile, prompt, name string) bool {
		if len(spec.only) == 0 {
			return true
		}
		tag := profile + "/" + prompt + "/" + name
		for _, want := range spec.only {
			if want == name || strings.Contains(tag, want) {
				return true
			}
		}
		return false
	}
	var results []cmpResult
	for _, c := range cases {
		for _, p := range profiles {
			if !selected(p.Name, c.Prompt, c.Name) {
				continue
			}
			base, err := baseFor(p, c.Prompt)
			if err != nil {
				return results, fmt.Errorf("%s/%s/%s baseline: %w", p.Name, c.Prompt, c.Name, err)
			}
			var variant Variant
			variant = baseline(p)
			if c.Name != "repeat" {
				variant.Args = append(append([]string{}, variant.Args...), c.Variant.Args...)
				variant.Env = c.Variant.Env
			}
			res, err := r.run(ctx, p, c.Prompt, variant, c.Name)
			if err != nil {
				return results, fmt.Errorf("%s/%s/%s: %w", p.Name, c.Prompt, c.Name, err)
			}
			tag := p.Name + "/" + c.Prompt + "/" + c.Name
			var cmp cmpResult
			if c.Compare == "wide" {
				cmp = compareWide(tag, p.Name, c, base.Tokens, res.Tokens)
				if res.WideParityOK != nil && !*res.WideParityOK {
					if cmp.Same {
						cmp.Same = false
						cmp.Reason = res.WideDiff
					} else if res.WideDiff != "" {
						cmp.Reason += "; " + res.WideDiff
					}
				}
			} else {
				cmp = compareTokens(tag, p.Name, c, base.Tokens, res.Tokens)
			}
			results = append(results, cmp)
		}
	}
	return results, nil
}

func summarize(results []cmpResult, strict bool) (failed int) {
	fmt.Printf("%-44s %-10s %-12s %s\n", "case", "contract", "result", "detail")
	for _, r := range results {
		contract := "reported"
		guaranteed := r.Case.GuaranteedFor(r.Profile)
		if guaranteed {
			contract = "guaranteed"
		}
		status := "OK"
		if !r.Same {
			status = "DIFF"
			if guaranteed || strict {
				status = "FAIL"
				failed++
			}
		}
		detail := fmt.Sprintf("tokens=%d", r.LeftN)
		if !r.Same {
			detail = r.Reason
		}
		tag := r.Profile + "/" + r.Case.Prompt + "/" + r.Case.Name
		fmt.Printf("%-44s %-10s %-12s %s\n", tag, contract, status, detail)
	}
	return failed
}

func run(ctx context.Context) error {
	var spec matrixSpec
	var promptDir string
	var envFlags multiFlag
	var onlyFlags multiFlag
	fs := flag.NewFlagSet("invariance-matrix", flag.ContinueOnError)
	fs.StringVar(&spec.bin, "bin", "../build/b70_engine", "b70_engine binary")
	fs.StringVar(&spec.model, "model", os.Getenv("B70_MODEL"), "model GGUF or XeBit directory")
	fs.StringVar(&spec.ple, "ple", os.Getenv("B70_PLE"), "optional PLE shuffle file")
	fs.StringVar(&spec.cards, "cards", "0,1", "visible cards")
	fs.IntVar(&spec.ctx, "ctx", 4096, "context size")
	fs.IntVar(&spec.gen, "gen", 64, "generated tokens")
	fs.DurationVar(&spec.timeout, "timeout", 10*time.Minute, "per-run timeout")
	fs.StringVar(&promptDir, "prompts", "../b70-engine/scripts/parity", "fixture prompt directory")
	fs.StringVar(&spec.out, "out", "../build/invariance-matrix", "log output directory (empty disables logs)")
	fs.Var(&envFlags, "env", "extra engine env KEY=VALUE (repeatable or comma-separated)")
	fs.Var(&onlyFlags, "only", "run only cases matching profile/prompt/name substring (repeatable or comma-separated)")
	fs.BoolVar(&spec.strict, "strict", false, "fail on diffs in reported cases as well")
	if err := fs.Parse(os.Args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	if spec.model == "" {
		return errors.New("-model or B70_MODEL is required")
	}
	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	if !setFlags["bin"] {
		if _, err := os.Stat(spec.bin); err != nil {
			if _, err2 := os.Stat("build/b70_engine"); err2 == nil {
				spec.bin = "build/b70_engine"
			}
		}
	}
	if !setFlags["prompts"] {
		if _, err := os.Stat(promptDir); err != nil {
			if _, err2 := os.Stat("b70-engine/scripts/parity"); err2 == nil {
				promptDir = "b70-engine/scripts/parity"
			}
		}
	}
	if _, err := os.Stat(spec.bin); err != nil {
		return fmt.Errorf("-bin %s: %w", spec.bin, err)
	}
	if _, err := os.Stat(promptDir); err != nil {
		return fmt.Errorf("-prompts %s: %w", promptDir, err)
	}
	prompts, err := loadPrompts(promptDir)
	if err != nil {
		return err
	}
	spec.env = envFlags
	spec.only = onlyFlags
	results, err := runMatrix(ctx, spec, prompts, defaultCases())
	if err != nil {
		return err
	}
	failed := summarize(results, spec.strict)
	if failed > 0 {
		return fmt.Errorf("%d case(s) failed", failed)
	}
	return nil
}

type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error {
	if v == "" {
		return nil
	}
	for _, part := range strings.Split(v, ",") {
		if strings.TrimSpace(part) != "" {
			*m = append(*m, strings.TrimSpace(part))
		}
	}
	return nil
}

func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintf(os.Stderr, "invariance-matrix: %v\n", err)
		os.Exit(1)
	}
}
