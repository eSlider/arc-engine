// Command serve-determinism drives b70_engine --serve through its text protocol
// and compares greedy token streams across cold and warm request states:
// repeated identical requests, A->B->A reset parity, checkpoint and prefix-base
// restore boundaries, wide-slot reuse, and adaptive MTP vs non-speculative
// decoding. Every case is a guaranteed equality in the lossless path; any diff
// fails the gate. See docs/warm-state-determinism.md for the contract.
//
// Usage (from the tools module):
//
//	go run ./serve-determinism -bin ../build/b70_engine \
//	    -model /path/model.gguf -ple /path/ple.bin -cards 0,1 \
//	    -ctx 4096 --mode lossless --kv f16 --mtp 4 --mtp-adaptive
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type spec struct {
	bin       string
	model     string
	ple       string
	cards     string
	ctx       int
	mode      string
	kv        string
	mtp       int
	mtpAdapt  bool
	slots     int
	ckptSlots int
	baseSlots int
	basePin   int
	baseDir   string
	gen       int
	timeout   time.Duration
	promptA   string
	promptB   string
	env       []string
	out       string
	strict    bool
}

type readyInfo map[string]string

func parseReady(line string) (readyInfo, error) {
	if !strings.HasPrefix(line, "@@READY ") {
		return nil, fmt.Errorf("not a @@READY line: %q", line)
	}
	info := readyInfo{}
	for _, field := range strings.Fields(strings.TrimPrefix(line, "@@READY ")) {
		k, v, ok := strings.Cut(field, "=")
		if !ok {
			continue
		}
		info[k] = v
	}
	for _, key := range []string{"ctx", "vocab", "eos", "slots", "mtp", "mtp_adaptive", "tok", "ckpt", "base"} {
		if _, ok := info[key]; !ok {
			return nil, fmt.Errorf("@@READY missing %s: %q", key, line)
		}
	}
	return info, nil
}

func (r readyInfo) int(key string) int {
	v, _ := strconv.Atoi(r[key])
	return v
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
	env := map[string]string{}
	for _, item := range raw {
		for _, part := range strings.Split(item, ",") {
			if part == "" {
				continue
			}
			k, v, ok := strings.Cut(part, "=")
			if !ok || k == "" {
				return nil, fmt.Errorf("env entry %q: expected KEY=VALUE", part)
			}
			env[k] = v
		}
	}
	return env, nil
}

func engineArgs(s spec) []string {
	args := []string{"--model", s.model}
	if s.ple != "" {
		args = append(args, "--ple", s.ple)
	}
	args = append(args, "--cards", s.cards, "--ctx", strconv.Itoa(s.ctx))
	if s.mode != "" {
		args = append(args, "--mode", s.mode)
	}
	if s.kv != "" {
		args = append(args, "--kv", s.kv)
	}
	if s.mtp >= 0 {
		args = append(args, "--mtp", strconv.Itoa(s.mtp))
	}
	if s.mtpAdapt {
		args = append(args, "--mtp-adaptive")
	}
	args = append(args, "--slots", strconv.Itoa(s.slots))
	if s.ckptSlots > 0 {
		args = append(args, "--ckpt-slots", strconv.Itoa(s.ckptSlots))
	}
	if s.baseSlots > 0 {
		args = append(args, "--base-slots", strconv.Itoa(s.baseSlots))
	}
	if s.basePin > 0 {
		args = append(args, "--base-pin", strconv.Itoa(s.basePin))
	}
	if s.baseDir != "" {
		args = append(args, "--base-dir", s.baseDir)
	}
	args = append(args, "--serve")
	return args
}

type client struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	log    bytes.Buffer
	ready  readyInfo
}

func startEngine(ctx context.Context, s spec, extra map[string]string, outDir string) (*client, error) {
	cmd := exec.CommandContext(ctx, s.bin, engineArgs(s)...)
	cmd.Env = sanitizedEnv(os.Environ(), extra)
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
		return nil, fmt.Errorf("start engine: %w", err)
	}
	c := &client{cmd: cmd, stdin: stdin, stdout: bufio.NewReaderSize(stdout, 1<<20)}
	go func() {
		_, _ = io.Copy(&c.log, stderr)
	}()
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			line, rerr := c.stdout.ReadString('\n')
			if rerr != nil {
				return
			}
			line = strings.TrimRight(line, "\r\n")
			if strings.HasPrefix(line, "@@READY ") {
				if info, perr := parseReady(line); perr == nil {
					c.ready = info
					return
				}
			}
		}
	}()
	select {
	case <-done:
		if c.ready != nil {
			return c, nil
		}
		waitErr := cmd.Wait()
		if outDir != "" {
			_ = os.MkdirAll(outDir, 0o755)
			_ = os.WriteFile(filepath.Join(outDir, "engine.log"), c.log.Bytes(), 0o600)
		}
		return nil, fmt.Errorf("engine exited before @@READY: %v (stderr tail: %s)", waitErr, tail(c.log.String(), 400))
	case <-time.After(s.timeout):
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		return nil, fmt.Errorf("timed out waiting for @@READY after %s", s.timeout)
	case <-ctx.Done():
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		return nil, ctx.Err()
	}
}

func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[len(s)-n:]
}

func (c *client) close() {
	_, _ = io.WriteString(c.stdin, "Q\n")
	_ = c.stdin.Close()
	_ = c.cmd.Wait()
}

func (c *client) writeLine(line string) error {
	if _, err := io.WriteString(c.stdin, line+"\n"); err != nil {
		return err
	}
	return nil
}

// readUntil reads lines until a @@ line matching one of prefixes (or any @@ERR).
func (c *client) readUntil(prefixes ...string) (string, error) {
	for {
		line, err := c.stdout.ReadString('\n')
		if err != nil {
			return "", fmt.Errorf("read reply: %w (stderr: %s)", err, tail(c.log.String(), 300))
		}
		line = strings.TrimRight(line, "\r\n")
		if !strings.HasPrefix(line, "@@") {
			continue
		}
		if strings.HasPrefix(line, "@@ERR") {
			return line, fmt.Errorf("engine error: %s", line)
		}
		for _, p := range prefixes {
			if strings.HasPrefix(line, p) {
				return line, nil
			}
		}
	}
}

func (c *client) reset() error {
	if err := c.writeLine("R"); err != nil {
		return err
	}
	_, err := c.readUntil("@@OK")
	return err
}

func (c *client) tokenize(text string) ([]int, error) {
	if err := c.writeLine("E " + hex.EncodeToString([]byte(text))); err != nil {
		return nil, err
	}
	line, err := c.readUntil("@@IDS")
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(strings.TrimPrefix(line, "@@IDS"))
	out := make([]int, 0, len(fields))
	for _, f := range fields {
		v, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("parse @@IDS %q: %w", f, err)
		}
		out = append(out, v)
	}
	return out, nil
}

func formatTokens(cmd string, toks []int) string {
	var b strings.Builder
	b.WriteString(cmd)
	for _, t := range toks {
		fmt.Fprintf(&b, " %d", t)
	}
	return b.String()
}

func (c *client) feed(toks []int) (int, error) {
	if err := c.writeLine(formatTokens("F", toks)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@FED")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 3 {
		return 0, fmt.Errorf("bad @@FED: %q", line)
	}
	return strconv.Atoi(fields[2])
}

func (c *client) generate(maxNew int) ([]int, error) {
	if err := c.writeLine("G " + strconv.Itoa(maxNew)); err != nil {
		return nil, err
	}
	out := []int{}
	for {
		line, err := c.stdout.ReadString('\n')
		if err != nil {
			return nil, fmt.Errorf("read G reply: %w (stderr: %s)", err, tail(c.log.String(), 300))
		}
		line = strings.TrimRight(line, "\r\n")
		if !strings.HasPrefix(line, "@@") {
			continue
		}
		switch {
		case strings.HasPrefix(line, "@@TOK "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK ")))
			if err != nil {
				return nil, fmt.Errorf("bad @@TOK %q: %w", line, err)
			}
			out = append(out, v)
		case strings.HasPrefix(line, "@@EOS "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@EOS ")))
			if err != nil {
				return nil, fmt.Errorf("bad @@EOS %q: %w", line, err)
			}
			out = append(out, v)
		case strings.HasPrefix(line, "@@DONE "):
			return out, nil
		case strings.HasPrefix(line, "@@ERR"):
			return nil, fmt.Errorf("engine error: %s", line)
		}
	}
}

func (c *client) request(toks []int, maxNew int) ([]int, error) {
	if err := c.reset(); err != nil {
		return nil, err
	}
	if _, err := c.feed(toks); err != nil {
		return nil, err
	}
	return c.generate(maxNew)
}

func (c *client) saveCheckpoint(id int) (int, error) {
	if err := c.writeLine("S " + strconv.Itoa(id)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@SAVED")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 3 {
		return 0, fmt.Errorf("bad @@SAVED: %q", line)
	}
	return strconv.Atoi(fields[2])
}

func (c *client) loadCheckpoint(id int) (int, error) {
	if err := c.writeLine("L " + strconv.Itoa(id)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@LOADED")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 3 {
		return 0, fmt.Errorf("bad @@LOADED: %q", line)
	}
	return strconv.Atoi(fields[2])
}

func (c *client) saveBase(id int) (int, error) {
	if err := c.writeLine("BS " + strconv.Itoa(id)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@BSAVED")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 3 {
		return 0, fmt.Errorf("bad @@BSAVED: %q", line)
	}
	return strconv.Atoi(fields[2])
}

func (c *client) loadBase(id int) (int, error) {
	if err := c.writeLine("BL " + strconv.Itoa(id)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@BLOADED")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 3 {
		return 0, fmt.Errorf("bad @@BLOADED: %q", line)
	}
	return strconv.Atoi(fields[2])
}

func (c *client) option(key string, val int) error {
	if err := c.writeLine(fmt.Sprintf("O %s %d", key, val)); err != nil {
		return err
	}
	_, err := c.readUntil("@@OK")
	return err
}

func (c *client) wideStep(slot, pos, tok int) (int, error) {
	if err := c.writeLine(fmt.Sprintf("W 1 %d:%d:%d", slot, pos, tok)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@WTOK")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(strings.TrimPrefix(line, "@@WTOK"))
	if len(fields) < 1 {
		return 0, fmt.Errorf("bad @@WTOK: %q", line)
	}
	return strconv.Atoi(fields[0])
}

func (c *client) wideGenerate(slot int, prompt []int, maxNew int) ([]int, error) {
	pos := 0
	last := 0
	for _, tok := range prompt {
		next, err := c.wideStep(slot, pos, tok)
		if err != nil {
			return nil, err
		}
		last = next
		pos++
	}
	out := make([]int, 0, maxNew)
	if maxNew <= 0 {
		return out, nil
	}
	cur := last
	out = append(out, cur)
	for len(out) < maxNew {
		next, err := c.wideStep(slot, pos, cur)
		if err != nil {
			return nil, err
		}
		pos++
		cur = next
		out = append(out, cur)
	}
	return out, nil
}

type cmpResult struct {
	Name   string
	Same   bool
	Detail string
	LeftN  int
	RightN int
}

func compareTokens(name string, left, right []int) cmpResult {
	r := cmpResult{Name: name, Same: true, LeftN: len(left), RightN: len(right)}
	n := len(left)
	if len(right) < n {
		n = len(right)
	}
	for i := 0; i < n; i++ {
		if left[i] != right[i] {
			r.Same = false
			r.Detail = fmt.Sprintf("tokens differ at %d (%d vs %d)", i, left[i], right[i])
			return r
		}
	}
	if len(left) != len(right) {
		r.Same = false
		r.Detail = fmt.Sprintf("token count %d vs %d (first extra at %d)", len(left), len(right), n)
	}
	return r
}

func splitPrefix(tokens []int) ([]int, []int) {
	n := len(tokens) / 2
	if n < 1 {
		n = 1
	}
	if n >= len(tokens) {
		n = len(tokens) - 1
	}
	if n < 0 {
		n = 0
	}
	return tokens[:n], tokens[n:]
}

func runGate(ctx context.Context, s spec, extra map[string]string) ([]cmpResult, readyInfo, error) {
	c, err := startEngine(ctx, s, extra, s.out)
	if err != nil {
		return nil, nil, err
	}
	defer c.close()
	ready := c.ready
	tokA, err := c.tokenize(s.promptA)
	if err != nil {
		return nil, ready, fmt.Errorf("tokenize prompt A: %w", err)
	}
	tokB, err := c.tokenize(s.promptB)
	if err != nil {
		return nil, ready, fmt.Errorf("tokenize prompt B: %w", err)
	}
	if len(tokA) < 2 || len(tokB) < 1 {
		return nil, ready, errors.New("prompts are too short")
	}
	var results []cmpResult
	add := func(name string, want, got []int) {
		results = append(results, compareTokens(name, want, got))
	}

	coldA, err := c.request(tokA, s.gen)
	if err != nil {
		return results, ready, fmt.Errorf("cold A: %w", err)
	}
	repeatA, err := c.request(tokA, s.gen)
	if err != nil {
		return results, ready, fmt.Errorf("repeat A: %w", err)
	}
	add("repeat A", coldA, repeatA)

	coldB, err := c.request(tokB, s.gen)
	if err != nil {
		return results, ready, fmt.Errorf("cold B: %w", err)
	}
	afterB, err := c.request(tokA, s.gen)
	if err != nil {
		return results, ready, fmt.Errorf("A after B: %w", err)
	}
	add("A->B->A", coldA, afterB)
	afterA, err := c.request(tokB, s.gen)
	if err != nil {
		return results, ready, fmt.Errorf("B after A: %w", err)
	}
	add("B->A->B", coldB, afterA)

	prefix, tail := splitPrefix(tokA)
	if ready.int("ckpt") > 0 {
		fullA, err := c.request(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("checkpoint cold full: %w", err)
		}
		if err := c.reset(); err != nil {
			return results, ready, err
		}
		if _, err := c.feed(prefix); err != nil {
			return results, ready, err
		}
		pos, err := c.saveCheckpoint(7)
		if err != nil {
			return results, ready, fmt.Errorf("checkpoint save: %w", err)
		}
		if pos != len(prefix) {
			return results, ready, fmt.Errorf("checkpoint saved pos %d, want prefix length %d", pos, len(prefix))
		}
		// A checkpoint stores only non-positional running state; positional KV
		// cells below P must still hold the checkpoint's tokens. The distractor
		// therefore keeps the saved prefix (a valid server-held checkpoint) and
		// only changes the tail after P.
		distractor := append(append([]int{}, prefix...), tokB...)
		if _, err := c.request(distractor, s.gen); err != nil {
			return results, ready, fmt.Errorf("checkpoint distractor B: %w", err)
		}
		if _, err := c.loadCheckpoint(7); err != nil {
			return results, ready, fmt.Errorf("checkpoint load: %w", err)
		}
		if _, err := c.feed(tail); err != nil {
			return results, ready, fmt.Errorf("checkpoint tail: %w", err)
		}
		cont, err := c.generate(s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("checkpoint continue: %w", err)
		}
		add("checkpoint prefix restore", fullA, cont)
	}
	if ready.int("base") > 0 {
		fullA, err := c.request(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("base cold full: %w", err)
		}
		if err := c.reset(); err != nil {
			return results, ready, err
		}
		if _, err := c.feed(prefix); err != nil {
			return results, ready, err
		}
		pos, err := c.saveBase(3)
		if err != nil {
			return results, ready, fmt.Errorf("base save: %w", err)
		}
		if pos != len(prefix) {
			return results, ready, fmt.Errorf("base saved pos %d, want prefix length %d", pos, len(prefix))
		}
		if _, err := c.request(tokB, s.gen); err != nil {
			return results, ready, fmt.Errorf("base distractor B: %w", err)
		}
		if _, err := c.loadBase(3); err != nil {
			return results, ready, fmt.Errorf("base load: %w", err)
		}
		if _, err := c.feed(tail); err != nil {
			return results, ready, fmt.Errorf("base tail: %w", err)
		}
		cont, err := c.generate(s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("base continue: %w", err)
		}
		add("base prefix restore", fullA, cont)
	}
	if ready.int("slots") >= 2 {
		first, err := c.wideGenerate(1, tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("wide A slot 1: %w", err)
		}
		add("wide slot cold vs first", coldA, first)
		if _, err := c.wideGenerate(1, tokB, s.gen); err != nil {
			return results, ready, fmt.Errorf("wide B slot 1: %w", err)
		}
		third, err := c.wideGenerate(1, tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("wide A reuse slot 1: %w", err)
		}
		add("wide slot reuse A->B->A", first, third)
	}
	if ready.int("mtp") > 0 {
		mtp := ready.int("mtp")
		if err := c.option("mtp", 0); err != nil {
			return results, ready, fmt.Errorf("O mtp 0: %w", err)
		}
		noMtp, err := c.request(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("mtp0 A: %w", err)
		}
		add("adaptive MTP vs mtp 0", coldA, noMtp)
		if err := c.option("mtp", mtp); err != nil {
			return results, ready, fmt.Errorf("restore O mtp %d: %w", mtp, err)
		}
		back, err := c.request(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("restored MTP A: %w", err)
		}
		add("MTP option restore", coldA, back)
	}
	return results, ready, nil
}

func summarize(results []cmpResult, strict bool) int {
	fmt.Printf("%-30s %-6s %s\n", "case", "result", "detail")
	failed := 0
	for _, r := range results {
		status := "OK"
		detail := fmt.Sprintf("tokens=%d", r.LeftN)
		if !r.Same {
			detail = r.Detail
			if strict {
				status = "FAIL"
				failed++
			} else {
				status = "DIFF"
			}
		}
		fmt.Printf("%-30s %-6s %s\n", r.Name, status, detail)
	}
	return failed
}

func run(ctx context.Context) error {
	var s spec
	var envFlags multiFlag
	fs := flag.NewFlagSet("serve-determinism", flag.ContinueOnError)
	fs.StringVar(&s.bin, "bin", "../build/b70_engine", "b70_engine binary")
	fs.StringVar(&s.model, "model", os.Getenv("B70_MODEL"), "model GGUF or XeBit directory")
	fs.StringVar(&s.ple, "ple", os.Getenv("B70_PLE"), "optional PLE shuffle file")
	fs.StringVar(&s.cards, "cards", "0,1", "visible cards")
	fs.IntVar(&s.ctx, "ctx", 4096, "context size")
	fs.StringVar(&s.mode, "mode", "lossless", "quality mode")
	fs.StringVar(&s.kv, "kv", "f16", "KV format")
	fs.IntVar(&s.mtp, "mtp", 4, "MTP draft depth (0 disables); -1 uses the engine default")
	fs.BoolVar(&s.mtpAdapt, "mtp-adaptive", true, "enable adaptive MTP confidence gating")
	fs.IntVar(&s.slots, "slots", 2, "wide slots")
	fs.IntVar(&s.ckptSlots, "ckpt-slots", 4, "serve checkpoint slots (0 disables)")
	fs.IntVar(&s.baseSlots, "base-slots", 2, "serve base snapshot slots (0 disables)")
	fs.IntVar(&s.basePin, "base-pin", 0, "serve pinned system bases (0 = LRU only)")
	fs.StringVar(&s.baseDir, "base-dir", "", "serve AEB1 preload directory (optional)")
	fs.IntVar(&s.gen, "gen", 24, "generated tokens per request")
	fs.DurationVar(&s.timeout, "timeout", 10*time.Minute, "engine start/read timeout")
	fs.StringVar(&s.promptA, "prompt-a", "The quick brown fox jumps over the lazy dog.", "first greedy prompt")
	fs.StringVar(&s.promptB, "prompt-b", "A tall ship sailed past the harbour at dawn.", "second greedy prompt")
	fs.StringVar(&s.out, "out", "", "optional engine log output directory")
	fs.BoolVar(&s.strict, "strict", true, "fail on any greedy token difference")
	fs.Var(&envFlags, "env", "extra engine env KEY=VALUE (repeatable or comma-separated)")
	if err := fs.Parse(os.Args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	if s.model == "" {
		return errors.New("-model or B70_MODEL is required")
	}
	extra, err := parseKVEnv(envFlags)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, s.timeout+2*time.Minute)
	defer cancel()
	var results []cmpResult
	// Qwen4 enables MTP, checkpoints and base snapshots only when wide_slots == 1;
	// with --slots > 1, run the single-sequence gate first and wide-slot reuse on
	// a second short-lived serve process.
	sessions := []spec{s}
	if s.slots > 1 {
		primary := s
		primary.slots = 1
		wide := s
		wide.ckptSlots = 0
		wide.baseSlots = 0
		wide.basePin = 0
		wide.baseDir = ""
		wide.mtp = 0
		wide.mtpAdapt = false
		sessions = []spec{primary, wide}
	}
	for _, sess := range sessions {
		res, ready, err := runGate(ctx, sess, extra)
		if ready != nil {
			fmt.Printf("engine: arch=%s kv=%s slots=%d mtp=%d adaptive=%s ckpt=%s base=%s\n",
				ready["arch"], ready["kv"], ready.int("slots"), ready.int("mtp"),
				ready["mtp_adaptive"], ready["ckpt"], ready["base"])
		}
		results = append(results, res...)
		if err != nil {
			return err
		}
	}
	failed := summarize(results, s.strict)
	if failed > 0 {
		return fmt.Errorf("%d warm-state determinism case(s) failed", failed)
	}
	return nil
}

type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error {
	*m = append(*m, v)
	return nil
}

func main() {
	if err := run(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, "serve-determinism:", err)
		os.Exit(1)
	}
}
