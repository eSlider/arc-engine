// Command json-schema-gate is the GPU gate for E32 structured JSON output.
// It drives a live `b70_engine --serve` process over stdin/stdout:
//
//  1. J schema_hex (JSON-envelope tool call) -> valid JSON by schema, parsed
//     as a tool call, with json_complete=1.
//  2. Ordinary (no J) path: md5 of generated token ids on 3 fixed prompts,
//     optionally compared against a baseline engine (-baseline-engine).
//  3. Constrained decode speed per token vs unmasked (-max-slowdown).
//
// CPU-only tests live in protocol_test.go and never touch the GPU.
package main

import (
	"bufio"
	"crypto/md5"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type readyInfo struct {
	raw        string
	fields     map[string]string
	jsonSchema bool
}

type doneInfo struct {
	tokens       int
	ms           float64
	jsonComplete int // -1 when not present
}

type genResult struct {
	tokenIDs []int32
	text     string
	done     doneInfo
	eos      bool
}

type engineProc struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	lines   chan string
	stderr  strings.Builder
	ready   readyInfo
	timeout time.Duration
	closed  bool
}

func startEngine(bin string, args []string, timeout time.Duration) (*engineProc, error) {
	cmd := exec.Command(bin, args...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	p := &engineProc{cmd: cmd, stdin: stdin, lines: make(chan string, 4096), timeout: timeout}
	go func() {
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
		for sc.Scan() {
			p.lines <- sc.Text()
		}
		close(p.lines)
	}()
	go func() {
		sc := bufio.NewScanner(stderr)
		sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for sc.Scan() {
			fmt.Fprintf(&p.stderr, "%s\n", sc.Text())
		}
	}()
	line, err := p.readline(timeout)
	if err != nil {
		p.kill()
		return nil, fmt.Errorf("wait @@READY: %w (%s)", err, p.stderr.String())
	}
	for !strings.HasPrefix(line, "@@READY ") {
		line, err = p.readline(timeout)
		if err != nil {
			p.kill()
			return nil, fmt.Errorf("wait @@READY: %w (%s)", err, p.stderr.String())
		}
	}
	p.ready = parseReady(line)
	return p, nil
}

func parseReady(line string) readyInfo {
	r := readyInfo{raw: line, fields: map[string]string{}}
	for _, f := range strings.Fields(line) {
		if f == "@@READY" {
			continue
		}
		if k, v, ok := strings.Cut(f, "="); ok {
			r.fields[k] = v
		}
	}
	r.jsonSchema = r.fields["json_schema"] == "1"
	return r
}

func (p *engineProc) readline(timeout time.Duration) (string, error) {
	if timeout <= 0 {
		timeout = p.timeout
	}
	select {
	case line, ok := <-p.lines:
		if !ok {
			return "", fmt.Errorf("engine stdout closed")
		}
		return line, nil
	case <-time.After(timeout):
		return "", fmt.Errorf("timeout waiting for engine line")
	}
}

func (p *engineProc) send(line string) error {
	_, err := io.WriteString(p.stdin, line+"\n")
	return err
}

func (p *engineProc) expectPrefix(prefix string) (string, error) {
	deadline := time.Now().Add(p.timeout)
	for {
		rem := time.Until(deadline)
		if rem <= 0 {
			return "", fmt.Errorf("timeout waiting for %s", prefix)
		}
		line, err := p.readline(rem)
		if err != nil {
			return "", err
		}
		if strings.HasPrefix(line, prefix) {
			return line, nil
		}
		if strings.HasPrefix(line, "@@ERR") {
			return "", fmt.Errorf("engine error: %s", line)
		}
	}
}

func (p *engineProc) kill() {
	if p == nil || p.cmd == nil || p.cmd.Process == nil {
		return
	}
	_ = p.stdin.Close()
	_ = p.cmd.Process.Kill()
	_, _ = p.cmd.Process.Wait()
}

func (p *engineProc) close() {
	if p == nil || p.closed {
		return
	}
	p.closed = true
	_ = p.send("Q")
	_ = p.stdin.Close()
	done := make(chan struct{})
	go func() { _, _ = p.cmd.Process.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		_ = p.cmd.Process.Kill()
	}
}

func engineArgs(o *options) []string {
	args := []string{"--model", o.model}
	if o.ple != "" {
		args = append(args, "--ple", o.ple)
	}
	args = append(args, "--ctx", strconv.Itoa(o.ctx), "--kv", o.kv,
		"--mode", o.mode, "--mtp", strconv.Itoa(o.mtp))
	if strings.Contains(o.cards, ",") {
		args = append(args, "--cards", o.cards)
	} else {
		args = append(args, "--card", o.cards)
	}
	return append(args, "--serve")
}

func (p *engineProc) encode(text string) ([]int32, error) {
	if err := p.send("E0 " + hex.EncodeToString([]byte(text))); err != nil {
		return nil, err
	}
	line, err := p.expectPrefix("@@IDS")
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(line)
	ids := make([]int32, 0, len(fields)-1)
	for _, f := range fields[1:] {
		id, err := strconv.ParseInt(f, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("bad @@IDS %q: %w", line, err)
		}
		ids = append(ids, int32(id))
	}
	return ids, nil
}

func (p *engineProc) decode(ids []int32) (string, error) {
	if len(ids) == 0 {
		return "", nil
	}
	var b strings.Builder
	b.WriteString("D")
	for _, id := range ids {
		fmt.Fprintf(&b, " %d", id)
	}
	if err := p.send(b.String()); err != nil {
		return "", err
	}
	line, err := p.expectPrefix("@@HEX")
	if err != nil {
		return "", err
	}
	raw, err := hex.DecodeString(strings.TrimSpace(strings.TrimPrefix(line, "@@HEX")))
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func parseDone(line string) doneInfo {
	d := doneInfo{jsonComplete: -1}
	fields := strings.Fields(line)
	if len(fields) >= 3 {
		d.tokens, _ = strconv.Atoi(fields[1])
		d.ms, _ = strconv.ParseFloat(fields[2], 64)
	}
	for _, f := range fields[3:] {
		if k, v, ok := strings.Cut(f, "="); ok && k == "json_complete" {
			d.jsonComplete, _ = strconv.Atoi(v)
		}
	}
	return d
}

func (p *engineProc) generate(prompt string, schemaJSON *string, maxTokens int) (genResult, error) {
	var out genResult
	// Reset sequence first, then clear any retained J schema before a new request.
	if err := p.send("R"); err != nil {
		return out, err
	}
	if _, err := p.expectPrefix("@@OK"); err != nil {
		return out, err
	}
	if schemaJSON != nil || p.ready.jsonSchema {
		if err := p.send("J reset"); err != nil {
			return out, err
		}
		if _, err := p.expectPrefix("@@OK"); err != nil {
			return out, err
		}
	}
	if schemaJSON != nil {
		if !p.ready.jsonSchema {
			return out, fmt.Errorf("engine lacks json_schema support")
		}
		if err := p.send("J schema_hex " + hex.EncodeToString([]byte(*schemaJSON))); err != nil {
			return out, err
		}
		if _, err := p.expectPrefix("@@OK"); err != nil {
			return out, err
		}
	}
	ids, err := p.encode(prompt)
	if err != nil {
		return out, err
	}
	if len(ids) == 0 {
		return out, fmt.Errorf("empty encoded prompt")
	}
	var f strings.Builder
	fmt.Fprintf(&f, "F")
	for _, id := range ids {
		fmt.Fprintf(&f, " %d", id)
	}
	if err := p.send(f.String()); err != nil {
		return out, err
	}
	if _, err := p.expectPrefix("@@FED"); err != nil {
		return out, err
	}
	if err := p.send(fmt.Sprintf("G %d", maxTokens)); err != nil {
		return out, err
	}
	for {
		line, err := p.readline(p.timeout)
		if err != nil {
			return out, err
		}
		switch {
		case strings.HasPrefix(line, "@@TOK "):
			id, err := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK")), 10, 32)
			if err != nil {
				return out, fmt.Errorf("bad @@TOK %q: %w", line, err)
			}
			out.tokenIDs = append(out.tokenIDs, int32(id))
		case strings.HasPrefix(line, "@@EOS "):
			out.eos = true
		case strings.HasPrefix(line, "@@DONE "):
			out.done = parseDone(line)
			out.text, err = p.decode(out.tokenIDs)
			return out, err
		case strings.HasPrefix(line, "@@ERR "):
			return out, fmt.Errorf("generation error: %s", line)
		}
	}
}

type options struct {
	engine         string
	baselineEngine string
	model          string
	ple            string
	cards          string
	ctx            int
	kv             string
	mode           string
	mtp            int
	maxTokens      int
	maxSlowdown    float64
	timeout        time.Duration
}

type toolSpec struct {
	name   string
	schema map[string]any
	prompt string
}

func gateTools() []toolSpec {
	return []toolSpec{
		{
			name: "grep",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []any{"pattern"},
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string"},
					"path":    map[string]any{"type": "string"},
					"include": map[string]any{"type": "string"},
				},
			},
			prompt: "Call the grep tool for the Levenshtein function under /root/projects. Reply with one JSON object only: " +
				`{"name":"grep","arguments":{"pattern":"...","path":"...","include":"..."}}.`,
		},
		{
			name: "read",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []any{"filePath"},
				"properties": map[string]any{
					"filePath": map[string]any{"type": "string"},
					"offset":   map[string]any{"type": "integer"},
					"limit":    map[string]any{"type": "integer"},
				},
			},
			prompt: "Call the read tool for /tmp/a.go. Reply with one JSON object only: " +
				`{"name":"read","arguments":{"filePath":"...","offset":1,"limit":100}}.`,
		},
		{
			name: "run_shell",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []any{"command"},
				"properties": map[string]any{
					"command":     map[string]any{"type": "string"},
					"workdir":     map[string]any{"type": "string"},
					"timeout":     map[string]any{"type": "integer"},
					"description": map[string]any{"type": "string"},
				},
			},
			prompt: "Call the run_shell tool to run go test ./... in /tmp. Reply with one JSON object only: " +
				`{"name":"run_shell","arguments":{"command":"...","workdir":"...","timeout":30,"description":"..."}}.`,
		},
	}
}

func combinedEnvelopeSchema(t toolSpec) map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []any{"name", "arguments"},
		"properties": map[string]any{
			"name":      map[string]any{"const": t.name},
			"arguments": t.schema,
		},
	}
}

func fixedUnmaskedPrompts() []string {
	return []string{
		"Count from one to ten in words.",
		"What is the capital of France? Answer in one short sentence.",
		"Write a two-line Go function named Add that returns a + b.",
	}
}

func md5Tokens(ids []int32) string {
	h := md5.New()
	for _, id := range ids {
		fmt.Fprintf(h, "%d,", id)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// checkInvalidJ verifies a malformed J schema returns @@ERR bad_request J
// without killing the worker; a following R succeeds.
func checkInvalidJ(p *engineProc) error {
	if err := p.send("R"); err != nil {
		return err
	}
	if _, err := p.expectPrefix("@@OK"); err != nil {
		return err
	}
	if err := p.send("J reset"); err != nil {
		return err
	}
	if _, err := p.expectPrefix("@@OK"); err != nil {
		return err
	}
	if err := p.send("J schema_hex 7b626164"); err != nil { // "{bad"
		return err
	}
	line, err := p.expectAnyErrOrOK()
	if err != nil {
		return err
	}
	if !strings.HasPrefix(line, "@@ERR bad_request J:") {
		return fmt.Errorf("unexpected reply to invalid J: %q", line)
	}
	if err := p.send("R"); err != nil {
		return err
	}
	if _, err := p.expectPrefix("@@OK"); err != nil {
		return fmt.Errorf("engine not graceful after invalid J: %w", err)
	}
	if err := p.send("J reset"); err != nil {
		return err
	}
	if _, err := p.expectPrefix("@@OK"); err != nil {
		return err
	}
	return nil
}

func (p *engineProc) expectAnyErrOrOK() (string, error) {
	deadline := time.Now().Add(p.timeout)
	for {
		rem := time.Until(deadline)
		if rem <= 0 {
			return "", fmt.Errorf("timeout waiting for J reply")
		}
		line, err := p.readline(rem)
		if err != nil {
			return "", err
		}
		if strings.HasPrefix(line, "@@ERR") || strings.HasPrefix(line, "@@OK") {
			return line, nil
		}
	}
}

func runConstrained(p *engineProc, t toolSpec, maxTokens int) (time.Duration, genResult, error) {
	combined := combinedEnvelopeSchema(t)
	raw, err := json.Marshal(combined)
	if err != nil {
		return 0, genResult{}, err
	}
	schema := string(raw)
	start := time.Now()
	res, err := p.generate(t.prompt, &schema, maxTokens)
	elapsed := time.Since(start)
	if err != nil {
		return elapsed, res, err
	}
	val, err := decodeJSONValue([]byte(res.text))
	if err != nil {
		return elapsed, res, fmt.Errorf("output is not valid JSON: %w (text=%q)", err, res.text)
	}
	if err := validateSchema(combined, val); err != nil {
		return elapsed, res, fmt.Errorf("output violates combined schema: %w (text=%q)", err, res.text)
	}
	obj, ok := val.(map[string]any)
	if !ok {
		return elapsed, res, fmt.Errorf("output is not a JSON object: %q", res.text)
	}
	name, _ := obj["name"].(string)
	args, ok := obj["arguments"].(map[string]any)
	if name != t.name || !ok {
		return elapsed, res, fmt.Errorf("tool-call envelope mismatch: %q", res.text)
	}
	if err := validateSchema(t.schema, args); err != nil {
		return elapsed, res, fmt.Errorf("arguments violate tool schema: %w", err)
	}
	if res.done.jsonComplete != 1 {
		return elapsed, res, fmt.Errorf("json_complete=%d, want 1 (text=%q)", res.done.jsonComplete, res.text)
	}
	return elapsed, res, nil
}

func main() {
	o := options{}
	flag.StringVar(&o.engine, "engine", "", "path to b70_engine")
	flag.StringVar(&o.baselineEngine, "baseline-engine", "", "optional baseline b70_engine for unmasked md5 comparison")
	flag.StringVar(&o.model, "model", "", "path to GGUF model or safetensors directory")
	flag.StringVar(&o.ple, "ple", "", "optional PLE/n-gram file (--ple)")
	flag.StringVar(&o.cards, "cards", "0,1", "Arc card index or csv")
	flag.IntVar(&o.ctx, "ctx", 8192, "context size")
	flag.StringVar(&o.kv, "kv", "q8_0", "KV cache type")
	flag.StringVar(&o.mode, "mode", "balanced", "quality mode")
	flag.IntVar(&o.mtp, "mtp", 0, "MTP draft depth (0 recommended for this gate)")
	flag.IntVar(&o.maxTokens, "max-tokens", 256, "generation cap")
	flag.Float64Var(&o.maxSlowdown, "max-slowdown", 1.25, "max constrained/unmasked ms-per-token ratio (<=0 disables)")
	flag.DurationVar(&o.timeout, "timeout", 300*time.Second, "per-command timeout")
	flag.Parse()
	if o.engine == "" || o.model == "" {
		fmt.Fprintln(os.Stderr, "usage: json-schema-gate -engine PATH -model PATH [flags]")
		os.Exit(2)
	}
	var err error
	eng, err := startEngine(o.engine, engineArgs(&o), o.timeout)
	if err != nil {
		fmt.Fprintln(os.Stderr, "gate: start engine:", err)
		os.Exit(1)
	}
	defer eng.close()
	fmt.Printf("READY %s\n", eng.ready.raw)
	if !eng.ready.jsonSchema {
		fmt.Fprintln(os.Stderr, "gate: engine did not advertise json_schema=1")
		eng.close()
		os.Exit(1)
	}
	if err := checkInvalidJ(eng); err != nil {
		fmt.Fprintf(os.Stderr, "gate: invalid J check FAILED: %v\n", err)
		eng.close()
		os.Exit(1)
	}
	fmt.Printf("INVALID_J graceful ok\n")

	// 1) Constrained JSON-envelope tool calls for each tool schema.
	for _, t := range gateTools() {
		elapsed, res, err := runConstrained(eng, t, o.maxTokens)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gate: tool %s FAILED: %v\n", t.name, err)
			eng.close()
			os.Exit(1)
		}
		msPerTok := res.done.ms / float64(max(1, len(res.tokenIDs)))
		fmt.Printf("TOOL %s ok tokens=%d complete=%d done_ms=%.2f ms/tok=%.2f wall=%s text=%s\n",
			t.name, len(res.tokenIDs), res.done.jsonComplete, res.done.ms, msPerTok, elapsed.Round(time.Millisecond), res.text)
	}

	// 2) Constrained decode speed vs unmasked on the same prompt.
	t := gateTools()[0]
	combined, _ := json.Marshal(combinedEnvelopeSchema(t))
	schema := string(combined)
	unmasked, err := eng.generate(t.prompt, nil, 64)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gate: speed unmasked failed: %v\n", err)
		eng.close()
		os.Exit(1)
	}
	constrained, err := eng.generate(t.prompt, &schema, 64)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gate: speed constrained failed: %v\n", err)
		eng.close()
		os.Exit(1)
	}
	unmaskedMS := unmasked.done.ms / float64(max(1, len(unmasked.tokenIDs)))
	constrainedMS := constrained.done.ms / float64(max(1, len(constrained.tokenIDs)))
	ratio := 0.0
	if unmaskedMS > 0 {
		ratio = constrainedMS / unmaskedMS
	}
	fmt.Printf("SPEED unmasked_tok=%d ms/tok=%.3f constrained_tok=%d ms/tok=%.3f ratio=%.2fx\n",
		len(unmasked.tokenIDs), unmaskedMS, len(constrained.tokenIDs), constrainedMS, ratio)
	if o.maxSlowdown > 0 && ratio > o.maxSlowdown {
		fmt.Fprintf(os.Stderr, "gate: constrained slowdown %.2fx exceeds %.2fx\n", ratio, o.maxSlowdown)
		eng.close()
		os.Exit(1)
	}

	// 3) Ordinary path md5 on 3 fixed prompts; current engine runs first, then
	// it is closed so the optional baseline engine gets the GPUs alone.
	prompts := fixedUnmaskedPrompts()
	currentMD5 := make([]string, len(prompts))
	for i, prompt := range prompts {
		res, err := eng.generate(prompt, nil, 32)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gate: unmasked prompt %d failed: %v\n", i, err)
			eng.close()
			os.Exit(1)
		}
		currentMD5[i] = md5Tokens(res.tokenIDs)
		fmt.Printf("UNMASKED prompt=%d tokens=%d md5=%s\n", i, len(res.tokenIDs), currentMD5[i])
	}
	eng.close()
	if o.baselineEngine != "" {
		baseline, err := startEngine(o.baselineEngine, engineArgs(&o), o.timeout)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gate: start baseline engine: %v\n", err)
			os.Exit(1)
		}
		defer baseline.close()
		if !baseline.ready.jsonSchema {
			fmt.Fprintln(os.Stderr, "gate: note: baseline engine does not advertise json_schema (allowed for unmasked md5)")
		}
		for i, prompt := range prompts {
			baseRes, err := baseline.generate(prompt, nil, 32)
			if err != nil {
				fmt.Fprintf(os.Stderr, "gate: baseline prompt %d failed: %v\n", i, err)
				baseline.close()
				os.Exit(1)
			}
			baseMD5 := md5Tokens(baseRes.tokenIDs)
			if currentMD5[i] != baseMD5 {
				fmt.Fprintf(os.Stderr, "gate: unmasked md5 mismatch prompt %d: current=%s baseline=%s\n", i, currentMD5[i], baseMD5)
				baseline.close()
				os.Exit(1)
			}
			fmt.Printf("UNMASKED prompt=%d baseline-md5=%s match=1\n", i, baseMD5)
		}
		baseline.close()
	}
	fmt.Println("gate: PASS")
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
