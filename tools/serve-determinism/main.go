// Command serve-determinism drives arc-engine --serve through its text protocol
// and compares greedy token streams across cold and warm request states:
// repeated identical requests, A->B->A reset parity, checkpoint and prefix-base
// restore boundaries, wide-slot reuse, and adaptive MTP vs non-speculative
// decoding. Every case is a guaranteed equality in the lossless path; any diff
// fails the gate. See docs/warm-state-determinism.md for the contract.
//
// Usage (from the tools module):
//
//	go run ./serve-determinism -bin ../build/arc-engine \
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
	longToks  int
	timeout   time.Duration
	promptA   string
	promptB   string
	env       []string
	out       string
	strict    bool
	deltaGate bool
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

func parseCap(line string) map[string]string {
	caps := map[string]string{}
	if !strings.HasPrefix(line, "@@CAP ") {
		return caps
	}
	for _, field := range strings.Fields(strings.TrimPrefix(line, "@@CAP ")) {
		if k, v, ok := strings.Cut(field, "="); ok {
			caps[k] = v
		}
	}
	return caps
}

type asyncEvent struct {
	Kind  string
	ID    int
	Bytes int64
	Code  string
	MS    float64
	Raw   string
}

type client struct {
	cmd         *exec.Cmd
	stdin       io.WriteCloser
	stdout      *bufio.Reader
	log         bytes.Buffer
	ready       readyInfo
	caps        map[string]string
	asyncEvents []asyncEvent
}

func isAsyncEventLine(line string) bool {
	return strings.HasPrefix(line, "@@DWRITTEN ") || strings.HasPrefix(line, "@@DWRITEERR ")
}

func parseAsyncEvent(line string) (asyncEvent, error) {
	ev := asyncEvent{Raw: line}
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return ev, fmt.Errorf("empty async event")
	}
	ev.Kind = fields[0]
	if ev.Kind != "@@DWRITTEN" && ev.Kind != "@@DWRITEERR" {
		return ev, fmt.Errorf("not an async persist event: %q", line)
	}
	if len(fields) != 4 {
		return ev, fmt.Errorf("bad %s: %q", ev.Kind, line)
	}
	id, err := strconv.Atoi(fields[1])
	if err != nil {
		return ev, fmt.Errorf("bad %s id: %q", ev.Kind, line)
	}
	ev.ID = id
	if ev.Kind == "@@DWRITTEN" {
		publicBytes, err := strconv.ParseInt(fields[2], 10, 64)
		if err != nil {
			return ev, fmt.Errorf("bad @@DWRITTEN bytes: %q", line)
		}
		ev.Bytes = publicBytes
	} else {
		ev.Code = fields[2]
	}
	ms, err := parseFloat(fields[3])
	if err != nil {
		return ev, fmt.Errorf("bad %s ms: %q", ev.Kind, line)
	}
	ev.MS = ms
	return ev, nil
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
			if strings.HasPrefix(line, "@@CAP ") {
				c.caps = parseCap(line)
				continue
			}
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

// readRawLine returns the next complete stdout line without interpreting async events.
func (c *client) readRawLine() (string, error) {
	line, err := c.stdout.ReadString('\n')
	if err != nil {
		return "", fmt.Errorf("read reply: %w (stderr: %s)", err, tail(c.log.String(), 300))
	}
	return strings.TrimRight(line, "\r\n"), nil
}

// readNext returns the next command reply line, recording asynchronous DPA completion
// events in any order. A facade parser must drain them at any point between replies.
func (c *client) readNext() (string, error) {
	for {
		line, err := c.readRawLine()
		if err != nil {
			return "", err
		}
		if isAsyncEventLine(line) {
			ev, err := parseAsyncEvent(line)
			if err != nil {
				return "", err
			}
			c.asyncEvents = append(c.asyncEvents, ev)
			continue
		}
		return line, nil
	}
}

// readUntil reads lines until a @@ line matching one of prefixes (or any @@ERR).
// A matching prefix wins over the async-event capture so a synchronous DP reply
// (@@DWRITTEN) is returned to its caller, while an in-flight DPA event arriving
// before another command's reply is recorded and drained later.
func (c *client) readUntil(prefixes ...string) (string, error) {
	for {
		line, err := c.readRawLine()
		if err != nil {
			return "", err
		}
		for _, p := range prefixes {
			if strings.HasPrefix(line, p) {
				return line, nil
			}
		}
		if isAsyncEventLine(line) {
			ev, err := parseAsyncEvent(line)
			if err != nil {
				return "", err
			}
			c.asyncEvents = append(c.asyncEvents, ev)
			continue
		}
		if !strings.HasPrefix(line, "@@") {
			continue
		}
		if strings.HasPrefix(line, "@@ERR") {
			return line, fmt.Errorf("engine error: %s", line)
		}
	}
}

func (c *client) waitAsyncID(id int) (asyncEvent, error) {
	for {
		for i, ev := range c.asyncEvents {
			if ev.ID == id {
				c.asyncEvents = append(c.asyncEvents[:i], c.asyncEvents[i+1:]...)
				return ev, nil
			}
		}
		line, err := c.readRawLine()
		if err != nil {
			return asyncEvent{}, err
		}
		if isAsyncEventLine(line) {
			ev, err := parseAsyncEvent(line)
			if err != nil {
				return asyncEvent{}, err
			}
			c.asyncEvents = append(c.asyncEvents, ev)
			continue
		}
		if strings.HasPrefix(line, "@@ERR") {
			return asyncEvent{}, fmt.Errorf("engine error while waiting for async id %d: %s", id, line)
		}
		if strings.HasPrefix(line, "@@") {
			return asyncEvent{}, fmt.Errorf("unexpected line while waiting for async id %d: %q", id, line)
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
	next, _, err := c.feedTimed(toks)
	return next, err
}

func (c *client) feedTimed(toks []int) (int, float64, error) {
	if err := c.writeLine(formatTokens("F", toks)); err != nil {
		return 0, 0, err
	}
	line, err := c.readUntil("@@FED")
	if err != nil {
		return 0, 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 4 {
		return 0, 0, fmt.Errorf("bad @@FED: %q", line)
	}
	next, err := strconv.Atoi(fields[2])
	if err != nil {
		return 0, 0, err
	}
	ms, err := parseFloat(fields[3])
	if err != nil {
		return 0, 0, err
	}
	return next, ms, nil
}

func (c *client) generate(maxNew int) ([]int, error) {
	out, _, err := c.generateTimedFrom(time.Time{}, maxNew)
	return out, err
}

// generateTimedFrom reports the wall time from start (or from the G command when start is
// zero) to the first generated token/EOS line.
func (c *client) generateTimedFrom(start time.Time, maxNew int) ([]int, float64, error) {
	if start.IsZero() {
		start = time.Now()
	}
	if err := c.writeLine("G " + strconv.Itoa(maxNew)); err != nil {
		return nil, 0, err
	}
	out := []int{}
	firstMS := -1.0
	for {
		line, err := c.readNext()
		if err != nil {
			return nil, 0, fmt.Errorf("read G reply: %w (stderr: %s)", err, tail(c.log.String(), 300))
		}
		if !strings.HasPrefix(line, "@@") {
			continue
		}
		switch {
		case strings.HasPrefix(line, "@@TOK "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK ")))
			if err != nil {
				return nil, 0, fmt.Errorf("bad @@TOK %q: %w", line, err)
			}
			if firstMS < 0 {
				firstMS = elapsedMS(start)
			}
			out = append(out, v)
		case strings.HasPrefix(line, "@@EOS "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@EOS ")))
			if err != nil {
				return nil, 0, fmt.Errorf("bad @@EOS %q: %w", line, err)
			}
			if firstMS < 0 {
				firstMS = elapsedMS(start)
			}
			out = append(out, v)
		case strings.HasPrefix(line, "@@DONE "):
			return out, firstMS, nil
		case strings.HasPrefix(line, "@@ERR"):
			return nil, 0, fmt.Errorf("engine error: %s", line)
		}
	}
}

func elapsedMS(start time.Time) float64 {
	return float64(time.Since(start).Microseconds()) / 1000.0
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

func (c *client) control(intervalMs int) error {
	line := "X 1"
	if intervalMs > 0 {
		line += " " + strconv.Itoa(intervalMs)
	}
	if err := c.writeLine(line); err != nil {
		return err
	}
	_, err := c.readUntil("@@OK")
	return err
}

func (c *client) requestNoReset(toks []int, maxNew int) ([]int, error) {
	if _, err := c.feed(toks); err != nil {
		return nil, err
	}
	return c.generate(maxNew)
}

func parseKV(line string) map[string]string {
	out := map[string]string{}
	for _, f := range strings.Fields(line) {
		if k, v, ok := strings.Cut(f, "="); ok {
			out[k] = v
		}
	}
	return out
}

func parseFloat(s string) (float64, error) {
	return strconv.ParseFloat(s, 64)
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

type saveReply struct {
	ID      int
	Pos     int
	Bytes   int64
	MS      float64
	Evicted []int
}

func parseEvicted(fields []string) []int {
	for _, f := range fields {
		if !strings.HasPrefix(f, "evicted=") {
			continue
		}
		raw := strings.TrimPrefix(f, "evicted=")
		if raw == "-" || raw == "" {
			return nil
		}
		var out []int
		for _, part := range strings.Split(raw, ",") {
			if v, err := strconv.Atoi(part); err == nil {
				out = append(out, v)
			}
		}
		return out
	}
	return nil
}

func (c *client) saveBaseStats(id int) (saveReply, error) {
	var r saveReply
	if err := c.writeLine("BS " + strconv.Itoa(id)); err != nil {
		return r, err
	}
	line, err := c.readUntil("@@BSAVED")
	if err != nil {
		return r, err
	}
	fields := strings.Fields(line)
	if len(fields) < 6 {
		return r, fmt.Errorf("bad @@BSAVED: %q", line)
	}
	r.ID, err = strconv.Atoi(fields[1])
	if err != nil {
		return r, err
	}
	r.Pos, err = strconv.Atoi(fields[2])
	if err != nil {
		return r, err
	}
	r.Bytes, err = strconv.ParseInt(fields[3], 10, 64)
	if err != nil {
		return r, err
	}
	r.MS, err = parseFloat(fields[4])
	if err != nil {
		return r, err
	}
	r.Evicted = parseEvicted(fields[5:])
	return r, nil
}

func (c *client) saveBase(id int) (int, error) {
	r, err := c.saveBaseStats(id)
	return r.Pos, err
}

type loadReply struct {
	ID      int
	Pos     int
	From    int
	To      int
	Bytes   int64
	MS      float64
	Evicted []int
}

func (c *client) loadBaseStats(id int) (loadReply, error) {
	var r loadReply
	if err := c.writeLine("BL " + strconv.Itoa(id)); err != nil {
		return r, err
	}
	line, err := c.readUntil("@@BLOADED")
	if err != nil {
		return r, err
	}
	fields := strings.Fields(line)
	if len(fields) < 5 {
		return r, fmt.Errorf("bad @@BLOADED: %q", line)
	}
	r.ID, _ = strconv.Atoi(fields[1])
	r.Pos, _ = strconv.Atoi(fields[2])
	r.Bytes, _ = strconv.ParseInt(fields[3], 10, 64)
	r.MS, err = parseFloat(fields[4])
	if err != nil {
		return r, err
	}
	return r, nil
}

func (c *client) loadBase(id int) (int, error) {
	r, err := c.loadBaseStats(id)
	return r.Pos, err
}

func (c *client) saveEdge(id, parent int) (loadReply, error) {
	var r loadReply
	if err := c.writeLine(fmt.Sprintf("DS %d %d", id, parent)); err != nil {
		return r, err
	}
	line, err := c.readUntil("@@ESAVED")
	if err != nil {
		return r, err
	}
	fields := strings.Fields(line)
	if len(fields) < 8 {
		return r, fmt.Errorf("bad @@ESAVED: %q", line)
	}
	r.ID, _ = strconv.Atoi(fields[1])
	r.From, _ = strconv.Atoi(fields[3])
	r.To, _ = strconv.Atoi(fields[4])
	r.Pos = r.To
	r.Bytes, err = strconv.ParseInt(fields[5], 10, 64)
	if err != nil {
		return r, err
	}
	r.MS, err = parseFloat(fields[6])
	if err != nil {
		return r, err
	}
	r.Evicted = parseEvicted(fields[7:])
	return r, nil
}

func (c *client) loadEdge(id int) (loadReply, error) {
	var r loadReply
	if err := c.writeLine("DL " + strconv.Itoa(id)); err != nil {
		return r, err
	}
	line, err := c.readUntil("@@DLOADED")
	if err != nil {
		return r, err
	}
	fields := strings.Fields(line)
	if len(fields) < 6 {
		return r, fmt.Errorf("bad @@DLOADED: %q", line)
	}
	r.ID, _ = strconv.Atoi(fields[1])
	r.From, _ = strconv.Atoi(fields[2])
	r.To, _ = strconv.Atoi(fields[3])
	r.Pos = r.To
	r.Bytes, err = strconv.ParseInt(fields[4], 10, 64)
	if err != nil {
		return r, err
	}
	r.MS, err = parseFloat(fields[5])
	if err != nil {
		return r, err
	}
	return r, nil
}

func (c *client) writeEdgeFile(id int, keyHex, fpHex, path string) (int64, float64, error) {
	if err := c.writeLine(fmt.Sprintf("DP %d %s %s %s", id, keyHex, fpHex, path)); err != nil {
		return 0, 0, err
	}
	line, err := c.readUntil("@@DWRITTEN")
	if err != nil {
		return 0, 0, err
	}
	fields := strings.Fields(line)
	if len(fields) < 4 {
		return 0, 0, fmt.Errorf("bad @@DWRITTEN: %q", line)
	}
	bytes, err := strconv.ParseInt(fields[2], 10, 64)
	if err != nil {
		return 0, 0, err
	}
	ms, err := parseFloat(fields[3])
	return bytes, ms, err
}

func (c *client) queueEdgeFile(id int, keyHex, fpHex, path string) (float64, error) {
	start := time.Now()
	if err := c.writeLine(fmt.Sprintf("DPA %d %s %s %s", id, keyHex, fpHex, path)); err != nil {
		return 0, err
	}
	line, err := c.readUntil("@@DQUEUED")
	if err != nil {
		return 0, err
	}
	replyMS := elapsedMS(start)
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return 0, fmt.Errorf("bad @@DQUEUED: %q", line)
	}
	got, err := strconv.Atoi(fields[1])
	if err != nil {
		return 0, fmt.Errorf("bad @@DQUEUED id: %q", line)
	}
	if got != id {
		return 0, fmt.Errorf("@@DQUEUED id=%d, want %d", got, id)
	}
	return replyMS, nil
}

func (c *client) loadEdgeFile(id int, path string) (loadReply, error) {
	var r loadReply
	if err := c.writeLine(fmt.Sprintf("DR %d %s", id, path)); err != nil {
		return r, err
	}
	line, err := c.readUntil("@@DRLOADED")
	if err != nil {
		return r, err
	}
	fields := strings.Fields(line)
	if len(fields) < 7 {
		return r, fmt.Errorf("bad @@DRLOADED: %q", line)
	}
	r.ID, _ = strconv.Atoi(fields[1])
	r.From, _ = strconv.Atoi(fields[2])
	r.To, _ = strconv.Atoi(fields[3])
	r.Pos = r.To
	r.Bytes, err = strconv.ParseInt(fields[4], 10, 64)
	if err != nil {
		return r, err
	}
	r.MS, err = parseFloat(fields[5])
	if err != nil {
		return r, err
	}
	r.Evicted = parseEvicted(fields[6:])
	return r, nil
}

func (c *client) expectErr(line, wantPrefix string) error {
	if err := c.writeLine(line); err != nil {
		return err
	}
	reply, err := c.readNext()
	if err != nil {
		return fmt.Errorf("command %q read reply: %w", line, err)
	}
	if !strings.HasPrefix(reply, "@@ERR ") {
		return fmt.Errorf("command %q reply %q, want @@ERR %s", line, reply, wantPrefix)
	}
	got := strings.TrimPrefix(reply, "@@ERR ")
	if !strings.HasPrefix(got, wantPrefix) {
		return fmt.Errorf("command %q error %q, want prefix %q", line, got, wantPrefix)
	}
	return nil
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

type progressEvent struct {
	committed int
	total     int
	elapsedMs float64
}

func parseProgress(line string) (progressEvent, error) {
	kv := parseKV(strings.TrimPrefix(line, "@@PROG prefill "))
	var ev progressEvent
	if kv["phase"] != "" || !strings.Contains(line, "@@PROG prefill") {
		return ev, fmt.Errorf("bad @@PROG: %q", line)
	}
	var err error
	if ev.committed, err = strconv.Atoi(kv["committed"]); err != nil {
		return ev, fmt.Errorf("bad @@PROG committed: %q", line)
	}
	if ev.total, err = strconv.Atoi(kv["total"]); err != nil {
		return ev, fmt.Errorf("bad @@PROG total: %q", line)
	}
	if ev.elapsedMs, err = parseFloat(kv["elapsed_ms"]); err != nil {
		return ev, fmt.Errorf("bad @@PROG elapsed_ms: %q", line)
	}
	return ev, nil
}

func parseAborted(line string) (phase string, fields map[string]string, err error) {
	if !strings.HasPrefix(line, "@@ABORTED ") {
		return "", nil, fmt.Errorf("not @@ABORTED: %q", line)
	}
	rest := strings.TrimPrefix(line, "@@ABORTED ")
	phase, kvText, _ := strings.Cut(rest, " ")
	fields = parseKV(kvText)
	if phase == "" || fields == nil {
		return "", nil, fmt.Errorf("bad @@ABORTED: %q", line)
	}
	return phase, fields, nil
}

func (c *client) collectProgressFeed(toks []int, intervalMs int) ([]progressEvent, error) {
	if err := c.control(intervalMs); err != nil {
		return nil, fmt.Errorf("enable control: %w", err)
	}
	if err := c.writeLine(formatTokens("F", toks)); err != nil {
		return nil, err
	}
	var events []progressEvent
	for {
		line, err := c.readNext()
		if err != nil {
			return nil, err
		}
		switch {
		case strings.HasPrefix(line, "@@PROG "):
			ev, err := parseProgress(line)
			if err != nil {
				return nil, err
			}
			events = append(events, ev)
		case strings.HasPrefix(line, "@@FED "):
			return events, nil
		case strings.HasPrefix(line, "@@ERR"):
			return nil, fmt.Errorf("engine error: %s", line)
		}
	}
}

func (c *client) cancelPrefill(toks []int) (map[string]string, float64, error) {
	if err := c.writeLine(formatTokens("F", toks)); err != nil {
		return nil, 0, err
	}
	sent := false
	var cancelAt time.Time
	for {
		line, err := c.readNext()
		if err != nil {
			return nil, 0, err
		}
		switch {
		case strings.HasPrefix(line, "@@PROG "):
			if !sent {
				if err := c.writeLine("A"); err != nil {
					return nil, 0, err
				}
				cancelAt = time.Now()
				sent = true
			}
		case strings.HasPrefix(line, "@@ABORTED "):
			phase, fields, err := parseAborted(line)
			if err != nil {
				return nil, 0, err
			}
			if phase != "prefill" {
				return nil, 0, fmt.Errorf("aborted phase %q, want prefill", phase)
			}
			wall := 0.0
			if sent {
				wall = float64(time.Since(cancelAt).Microseconds()) / 1000.0
			}
			return fields, wall, nil
		case strings.HasPrefix(line, "@@FED "):
			return nil, 0, errors.New("prefill completed before cancel was observed")
		case strings.HasPrefix(line, "@@ERR"):
			return nil, 0, fmt.Errorf("engine error: %s", line)
		}
	}
}

func (c *client) cancelDecode(toks []int, maxNew int) ([]int, map[string]string, float64, error) {
	if err := c.reset(); err != nil {
		return nil, nil, 0, err
	}
	if _, err := c.feed(toks); err != nil {
		return nil, nil, 0, err
	}
	if err := c.writeLine("G " + strconv.Itoa(maxNew)); err != nil {
		return nil, nil, 0, err
	}
	sent := false
	var cancelAt time.Time
	var out []int
	for {
		line, err := c.readNext()
		if err != nil {
			return nil, nil, 0, err
		}
		switch {
		case strings.HasPrefix(line, "@@TOK "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK ")))
			if err != nil {
				return nil, nil, 0, fmt.Errorf("bad @@TOK %q: %w", line, err)
			}
			out = append(out, v)
			if !sent {
				if err := c.writeLine("A"); err != nil {
					return nil, nil, 0, err
				}
				cancelAt = time.Now()
				sent = true
			}
		case strings.HasPrefix(line, "@@EOS "):
			return nil, nil, 0, fmt.Errorf("unexpected stop before decode cancel: %s", line)
		case strings.HasPrefix(line, "@@ABORTED "):
			phase, fields, err := parseAborted(line)
			if err != nil {
				return nil, nil, 0, err
			}
			if phase != "decode" {
				return nil, nil, 0, fmt.Errorf("aborted phase %q, want decode", phase)
			}
			wall := 0.0
			if sent {
				wall = float64(time.Since(cancelAt).Microseconds()) / 1000.0
			}
			return out, fields, wall, nil
		case strings.HasPrefix(line, "@@DONE "):
			return nil, nil, 0, errors.New("decode completed before cancel was observed")
		case strings.HasPrefix(line, "@@ERR"):
			return nil, nil, 0, fmt.Errorf("engine error: %s", line)
		}
	}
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

func copyAndCorruptLastByte(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	info, err := out.Stat()
	if err != nil {
		out.Close()
		return err
	}
	if info.Size() == 0 {
		out.Close()
		return errors.New("empty file")
	}
	var b [1]byte
	if _, err := out.ReadAt(b[:], info.Size()-1); err != nil {
		out.Close()
		return err
	}
	b[0] ^= 0x5a
	if _, err := out.WriteAt(b[:], info.Size()-1); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// #813 delta-edge gate: base + edge1 + edge2 chain, fork from edge1, two branches,
// broken/mismatched edge fail-closed with cold fallback, disk AEB1 v2 roundtrip,
// shared-slot eviction and save/restore measurements.
func runDeltaGate(c *client, tokA, tokB []int, gen int, add func(string, []int, []int)) error {
	if len(tokA) < 4 || len(tokB) < 2 {
		return fmt.Errorf("delta gate: prompts too short (A=%d B=%d)", len(tokA), len(tokB))
	}
	n := len(tokA)
	bEnd := n / 4
	mEnd := 2 * n / 4
	pEnd := 3 * n / 4
	if bEnd < 1 || mEnd <= bEnd || pEnd <= mEnd || pEnd >= n {
		return fmt.Errorf("delta gate: cannot split prompt A (%d tokens)", n)
	}
	base := tokA[:bEnd]
	mid := tokA[bEnd:mEnd]
	tail2A := tokA[mEnd:pEnd]
	finalA := tokA[pEnd:]
	pB := len(tokB) / 2
	if pB < 1 || pB >= len(tokB) {
		pB = 1
	}
	tail2B := tokB[:pB]
	finalB := tokB[pB:]
	if len(base) == 0 || len(mid) == 0 || len(tail2A) == 0 || len(finalA) == 0 ||
		len(tail2B) == 0 || len(finalB) == 0 {
		return errors.New("delta gate: empty segment")
	}
	coldSeg := func(tail2, final []int) ([]int, float64, error) {
		if err := c.reset(); err != nil {
			return nil, 0, err
		}
		var ms float64
		for _, seg := range [][]int{base, mid, tail2, final} {
			if _, t, err := c.feedTimed(seg); err != nil {
				return nil, 0, err
			} else {
				ms += t
			}
		}
		out, err := c.generate(gen)
		return out, ms, err
	}
	coldA, prefillA, err := coldSeg(tail2A, finalA)
	if err != nil {
		return fmt.Errorf("delta cold A: %w", err)
	}
	coldB, prefillB, err := coldSeg(tail2B, finalB)
	if err != nil {
		return fmt.Errorf("delta cold B: %w", err)
	}

	if err := c.reset(); err != nil {
		return err
	}
	if _, tBase, err := c.feedTimed(base); err != nil {
		return fmt.Errorf("delta feed base: %w", err)
	} else {
		fmt.Printf("delta prefill: base_tokens=%d ms=%.2f\n", len(base), tBase)
	}
	baseSave, err := c.saveBaseStats(0)
	if err != nil {
		return fmt.Errorf("delta base save: %w", err)
	}
	if baseSave.Pos != len(base) {
		return fmt.Errorf("delta base pos %d, want %d", baseSave.Pos, len(base))
	}
	if _, tMid, err := c.feedTimed(mid); err != nil {
		return fmt.Errorf("delta feed mid: %w", err)
	} else {
		fmt.Printf("delta prefill: mid_tokens=%d ms=%.2f\n", len(mid), tMid)
	}
	e1, err := c.saveEdge(1, 0)
	if err != nil {
		return fmt.Errorf("delta save edge1: %w", err)
	}
	if e1.From != len(base) || e1.To != len(base)+len(mid) {
		return fmt.Errorf("delta edge1 range %d..%d, want %d..%d", e1.From, e1.To, len(base), len(base)+len(mid))
	}
	if _, tTailA, err := c.feedTimed(tail2A); err != nil {
		return fmt.Errorf("delta feed tail2A: %w", err)
	} else {
		fmt.Printf("delta prefill: tail2A_tokens=%d ms=%.2f\n", len(tail2A), tTailA)
	}
	e2, err := c.saveEdge(2, 1)
	if err != nil {
		return fmt.Errorf("delta save edge2: %w", err)
	}
	if e2.From != e1.To || e2.To != e1.To+len(tail2A) {
		return fmt.Errorf("delta edge2 range %d..%d, want %d..%d", e2.From, e2.To, e1.To, e1.To+len(tail2A))
	}
	// Fork from middle node edge1: restore base -> edge1, prefill B branch prefix, save edge3.
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta fork BL 0: %w", err)
	}
	if _, err := c.loadEdge(1); err != nil {
		return fmt.Errorf("delta fork DL 1: %w", err)
	}
	if _, tTailB, err := c.feedTimed(tail2B); err != nil {
		return fmt.Errorf("delta feed tail2B: %w", err)
	} else {
		fmt.Printf("delta prefill: tail2B_tokens=%d ms=%.2f\n", len(tail2B), tTailB)
	}
	e3, err := c.saveEdge(3, 1)
	if err != nil {
		return fmt.Errorf("delta save edge3 fork: %w", err)
	}
	if e3.From != e1.To || e3.To != e1.To+len(tail2B) {
		return fmt.Errorf("delta edge3 range %d..%d, want %d..%d", e3.From, e3.To, e1.To, e1.To+len(tail2B))
	}

	// Fail-closed: edge2 cannot be applied over base (parent is edge1), without corrupting base.
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta mismatch BL 0: %w", err)
	}
	if err := c.expectErr("DL 2", "edge_parent_mismatch"); err != nil {
		return fmt.Errorf("delta parent mismatch gate: %w", err)
	}
	ramSwitchStart := time.Now()
	if baseLoad, err := c.loadBaseStats(0); err != nil {
		return fmt.Errorf("delta chain A BL 0: %w", err)
	} else {
		fmt.Printf("delta base: id=0 pos=%d bytes=%d (%.1f MiB) save_ms=%.2f load_ms=%.2f\n",
			baseSave.Pos, baseSave.Bytes, float64(baseSave.Bytes)/1048576.0, baseSave.MS, baseLoad.MS)
	}
	e1Load, err := c.loadEdge(1)
	if err != nil {
		return fmt.Errorf("delta chain A DL 1: %w", err)
	}
	e2Load, err := c.loadEdge(2)
	if err != nil {
		return fmt.Errorf("delta chain A DL 2: %w", err)
	}
	fmt.Printf("delta edge: id=1 parent=0 from=%d to=%d bytes=%d (%.1f MiB) save_ms=%.2f load_ms=%.2f\n",
		e1.From, e1.To, e1.Bytes, float64(e1.Bytes)/1048576.0, e1.MS, e1Load.MS)
	fmt.Printf("delta edge: id=2 parent=1 from=%d to=%d bytes=%d (%.1f MiB) save_ms=%.2f load_ms=%.2f\n",
		e2.From, e2.To, e2.Bytes, float64(e2.Bytes)/1048576.0, e2.MS, e2Load.MS)
	finalAMs := 0.0
	if _, t, err := c.feedTimed(finalA); err != nil {
		return fmt.Errorf("delta chain A final prefill: %w", err)
	} else {
		finalAMs = t
	}
	gotA, ttftRAM, err := c.generateTimedFrom(ramSwitchStart, gen)
	if err != nil {
		return fmt.Errorf("delta chain A generate: %w", err)
	}
	add("delta chain A", coldA, gotA)

	// Second branch B restored from base -> edge1 -> edge3.
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta chain B BL 0: %w", err)
	}
	if _, err := c.loadEdge(1); err != nil {
		return fmt.Errorf("delta chain B DL 1: %w", err)
	}
	e3Load, err := c.loadEdge(3)
	if err != nil {
		return fmt.Errorf("delta chain B DL 3: %w", err)
	}
	fmt.Printf("delta edge: id=3 parent=1 fork from=%d to=%d bytes=%d (%.1f MiB) save_ms=%.2f load_ms=%.2f\n",
		e3.From, e3.To, e3.Bytes, float64(e3.Bytes)/1048576.0, e3.MS, e3Load.MS)
	if _, _, err := c.feedTimed(finalB); err != nil {
		return fmt.Errorf("delta chain B final prefill: %w", err)
	}
	gotB, err := c.generate(gen)
	if err != nil {
		return fmt.Errorf("delta chain B generate: %w", err)
	}
	add("delta fork B", coldB, gotB)

	// Branch A still restores identically after branch B (trees do not clobber each other).
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta A2 BL 0: %w", err)
	}
	if _, err := c.loadEdge(1); err != nil {
		return fmt.Errorf("delta A2 DL 1: %w", err)
	}
	if _, err := c.loadEdge(2); err != nil {
		return fmt.Errorf("delta A2 DL 2: %w", err)
	}
	if _, _, err := c.feedTimed(finalA); err != nil {
		return fmt.Errorf("delta A2 final prefill: %w", err)
	}
	gotA2, err := c.generate(gen)
	if err != nil {
		return fmt.Errorf("delta A2 generate: %w", err)
	}
	add("delta branch A after B", coldA, gotA2)

	// Persistence: AEB1 v2 delta write/read (0600), corrupt file fail-closed, cold fallback.
	dir, err := os.MkdirTemp("", "arc-delta-gate-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "edge2.aeb1")
	keyHex := strings.Repeat("ab", 32)
	fpHex := strings.Repeat("cd", 32)
	wBytes, wMS, err := c.writeEdgeFile(2, keyHex, fpHex, path)
	if err != nil {
		return fmt.Errorf("delta DP 2: %w", err)
	}
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if info.Mode().Perm() != 0o600 {
		return fmt.Errorf("delta file mode %o, want 600", info.Mode().Perm())
	}
	diskLoad, err := c.loadEdgeFile(4, path)
	if err != nil {
		return fmt.Errorf("delta DR 4: %w", err)
	}
	if diskLoad.From != e2.From || diskLoad.To != e2.To {
		return fmt.Errorf("delta DR range %d..%d, want %d..%d", diskLoad.From, diskLoad.To, e2.From, e2.To)
	}
	fmt.Printf("delta disk: write_bytes=%d (%.1f MiB) file_bytes=%d write_ms=%.2f load_ms=%.2f\n",
		wBytes, float64(wBytes)/1048576.0, info.Size(), wMS, diskLoad.MS)
	badPath := filepath.Join(dir, "edge2.corrupt.aeb1")
	if err := copyAndCorruptLastByte(path, badPath); err != nil {
		return fmt.Errorf("delta corrupt copy: %w", err)
	}
	if err := c.expectErr("DR 9 "+badPath, "edge_bad_file"); err != nil {
		return fmt.Errorf("delta corrupt file gate: %w", err)
	}
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta disk chain BL 0: %w", err)
	}
	if _, err := c.loadEdge(1); err != nil {
		return fmt.Errorf("delta disk chain DL 1: %w", err)
	}
	if _, err := c.loadEdge(4); err != nil {
		return fmt.Errorf("delta disk chain DL 4: %w", err)
	}
	if _, _, err := c.feedTimed(finalA); err != nil {
		return fmt.Errorf("delta disk chain final prefill: %w", err)
	}
	gotDisk, err := c.generate(gen)
	if err != nil {
		return fmt.Errorf("delta disk chain generate: %w", err)
	}
	add("delta disk chain A", coldA, gotDisk)
	fallbackA, fallbackPrefill, err := coldSeg(tail2A, finalA)
	if err != nil {
		return fmt.Errorf("delta fallback cold: %w", err)
	}
	add("delta fallback cold", coldA, fallbackA)
	fmt.Printf("delta timing: cold_prefill_ms=%.2f (A) %.2f (B) %.2f (fallback) | edge_save_ms=%.2f+%.2f restore_ms=%.2f+%.2f final_prefill_ms=%.2f ram_switch_ttft_ms=%.2f\n",
		prefillA, prefillB, fallbackPrefill, e1.MS, e2.MS, e1Load.MS, e2Load.MS, finalAMs, ttftRAM)

	// #822 async persistence: DPA returns immediately, background writes AEB1 v2 and emits
	// @@DWRITTEN; DR from that file stays bit-exact, shared payload survives DU during the
	// write, multiple DPA are accepted and the facade drains events between any replies.
	if c.caps["edge_persist_async"] == "1" {
		for _, tc := range []struct{ line, want string }{
			{"DPA 0 " + keyHex + " " + fpHex + " " + filepath.Join(dir, "base_id.aeb1"), "edge_unknown"},
			{"DPA 2 xyz " + fpHex + " " + filepath.Join(dir, "badkey.aeb1"), "bad_edge_key"},
			{"DPA 2 " + keyHex + " " + fpHex, "bad_edge_request"},
			{"DPA 99 " + keyHex + " " + fpHex + " " + filepath.Join(dir, "missing.aeb1"), "edge_unknown"},
		} {
			if err := c.expectErr(tc.line, tc.want); err != nil {
				return fmt.Errorf("delta DPA validation: %w", err)
			}
		}
		asyncPath := filepath.Join(dir, "edge2_async.aeb1")
		dpaReplyMS, err := c.queueEdgeFile(2, keyHex, fpHex, asyncPath)
		if err != nil {
			return fmt.Errorf("delta DPA 2: %w", err)
		}
		ev, err := c.waitAsyncID(2)
		if err != nil {
			return fmt.Errorf("delta DPA 2 event: %w", err)
		}
		if ev.Kind != "@@DWRITTEN" || ev.ID != 2 || ev.Bytes != wBytes {
			return fmt.Errorf("delta DPA 2 event = %+v, want DWRITTEN id=2 bytes=%d", ev, wBytes)
		}
		infoAsync, err := os.Stat(asyncPath)
		if err != nil {
			return err
		}
		if infoAsync.Mode().Perm() != 0o600 || infoAsync.Size() != info.Size() {
			return fmt.Errorf("delta async file mode=%o size=%d, want 600/%d",
				infoAsync.Mode().Perm(), infoAsync.Size(), info.Size())
		}
		if dpaReplyMS >= ev.MS {
			return fmt.Errorf("delta DPA reply %.2f ms did not return before background write %.2f ms",
				dpaReplyMS, ev.MS)
		}
		fmt.Printf("delta async: dpa_reply_ms=%.2f write_event_ms=%.2f sync_dp_ms=%.2f bytes=%d\n",
			dpaReplyMS, ev.MS, wMS, ev.Bytes)
		diskLoadAsync, err := c.loadEdgeFile(5, asyncPath)
		if err != nil {
			return fmt.Errorf("delta async DR 5: %w", err)
		}
		if diskLoadAsync.From != e2.From || diskLoadAsync.To != e2.To {
			return fmt.Errorf("delta async DR range %d..%d, want %d..%d",
				diskLoadAsync.From, diskLoadAsync.To, e2.From, e2.To)
		}
		asyncSwitchStart := time.Now()
		if _, err := c.loadBase(0); err != nil {
			return fmt.Errorf("delta async chain BL 0: %w", err)
		}
		if _, err := c.loadEdge(1); err != nil {
			return fmt.Errorf("delta async chain DL 1: %w", err)
		}
		if _, err := c.loadEdge(5); err != nil {
			return fmt.Errorf("delta async chain DL 5: %w", err)
		}
		if _, _, err := c.feedTimed(finalA); err != nil {
			return fmt.Errorf("delta async chain final prefill: %w", err)
		}
		gotAsync, ttftAsync, err := c.generateTimedFrom(asyncSwitchStart, gen)
		if err != nil {
			return fmt.Errorf("delta async chain generate: %w", err)
		}
		add("delta async disk chain A", coldA, gotAsync)
		fmt.Printf("delta async switch: disk_chain_ttft_ms=%.2f ram_switch_ttft_ms=%.2f\n",
			ttftAsync, ttftRAM)
		if err := c.writeLine("DU 5"); err != nil {
			return err
		}
		if _, err := c.readUntil("@@OK"); err != nil {
			return fmt.Errorf("delta async cleanup DU 5: %w", err)
		}

		// Multiple back-to-back DPA tasks on the same edge: both queued and both complete.
		multiA := filepath.Join(dir, "edge4_multi_a.aeb1")
		multiB := filepath.Join(dir, "edge4_multi_b.aeb1")
		if _, err := c.queueEdgeFile(4, keyHex, fpHex, multiA); err != nil {
			return fmt.Errorf("delta DPA multi A: %w", err)
		}
		if _, err := c.queueEdgeFile(4, keyHex, fpHex, multiB); err != nil {
			return fmt.Errorf("delta DPA multi B: %w", err)
		}
		for i := 0; i < 2; i++ {
			evMulti, err := c.waitAsyncID(4)
			if err != nil {
				return fmt.Errorf("delta DPA multi event %d: %w", i, err)
			}
			if evMulti.Kind != "@@DWRITTEN" || evMulti.Bytes != wBytes {
				return fmt.Errorf("delta DPA multi event %d = %+v", i, evMulti)
			}
		}
		for _, p := range []string{multiA, multiB} {
			st, err := os.Stat(p)
			if err != nil {
				return err
			}
			if st.Mode().Perm() != 0o600 || st.Size() != info.Size() {
				return fmt.Errorf("delta DPA multi file %s mode=%o size=%d", p, st.Mode().Perm(), st.Size())
			}
		}
		fmt.Printf("delta async multi: tasks=2 events=2 bytes=%d\n", wBytes)
		if err := c.writeLine("DU 4"); err != nil {
			return err
		}
		if _, err := c.readUntil("@@OK"); err != nil {
			return fmt.Errorf("delta async cleanup DU 4: %w", err)
		}

		// Drop the source slot while its background write is still in flight.
		evictPath := filepath.Join(dir, "edge3_evict.aeb1")
		dpaEvictReply, err := c.queueEdgeFile(3, keyHex, fpHex, evictPath)
		if err != nil {
			return fmt.Errorf("delta DPA evict 3: %w", err)
		}
		duStart := time.Now()
		if err := c.writeLine("DU 3"); err != nil {
			return err
		}
		if _, err := c.readUntil("@@OK"); err != nil {
			return fmt.Errorf("delta DPA evict DU 3: %w", err)
		}
		duReplyMS := elapsedMS(duStart)
		evEvict, err := c.waitAsyncID(3)
		if err != nil {
			return fmt.Errorf("delta DPA evict 3 event: %w", err)
		}
		if evEvict.Kind != "@@DWRITTEN" || evEvict.ID != 3 || evEvict.Bytes <= 0 {
			return fmt.Errorf("delta DPA evict event = %+v", evEvict)
		}
		if dpaEvictReply+duReplyMS >= evEvict.MS {
			return fmt.Errorf("delta DPA evict: DU %.2f ms after DPA(+%.2f ms) did not overlap write %.2f ms",
				duReplyMS, dpaEvictReply, evEvict.MS)
		}
		stEvict, err := os.Stat(evictPath)
		if err != nil {
			return err
		}
		if stEvict.Mode().Perm() != 0o600 || stEvict.Size() != int64(432)+evEvict.Bytes {
			return fmt.Errorf("delta DPA evict file mode=%o size=%d, want 600/%d",
				stEvict.Mode().Perm(), stEvict.Size(), int64(432)+evEvict.Bytes)
		}
		fmt.Printf("delta async evict: dpa_reply_ms=%.2f du_reply_ms=%.2f write_event_ms=%.2f bytes=%d\n",
			dpaEvictReply, duReplyMS, evEvict.MS, evEvict.Bytes)
		if err := c.expectErr("DL 3", "edge_unknown"); err != nil {
			return fmt.Errorf("delta async evict dropped slot: %w", err)
		}
		if _, err := c.loadBase(0); err != nil {
			return fmt.Errorf("delta async evict chain BL 0: %w", err)
		}
		if _, err := c.loadEdge(1); err != nil {
			return fmt.Errorf("delta async evict chain DL 1: %w", err)
		}
		evictLoad, err := c.loadEdgeFile(7, evictPath)
		if err != nil {
			return fmt.Errorf("delta async evict DR 7: %w", err)
		}
		if evictLoad.From != e3.From || evictLoad.To != e3.To {
			return fmt.Errorf("delta async evict DR range %d..%d, want %d..%d",
				evictLoad.From, evictLoad.To, e3.From, e3.To)
		}
		if _, err := c.loadEdge(7); err != nil {
			return fmt.Errorf("delta async evict DL 7: %w", err)
		}
		if _, _, err := c.feedTimed(finalB); err != nil {
			return fmt.Errorf("delta async evict final prefill: %w", err)
		}
		gotEvict, err := c.generate(gen)
		if err != nil {
			return fmt.Errorf("delta async evict generate: %w", err)
		}
		add("delta async evict during write", coldB, gotEvict)
		if err := c.writeLine("DU 7"); err != nil {
			return err
		}
		if _, err := c.readUntil("@@OK"); err != nil {
			return fmt.Errorf("delta async cleanup DU 7: %w", err)
		}
	}

	// Shared slot eviction: fill slots until an eviction is reported, then verify it is gone.
	if _, err := c.loadBase(0); err != nil {
		return fmt.Errorf("delta evict BL 0: %w", err)
	}
	if _, err := c.loadEdge(1); err != nil {
		return fmt.Errorf("delta evict DL 1: %w", err)
	}
	if _, err := c.loadEdge(2); err != nil {
		return fmt.Errorf("delta evict DL 2: %w", err)
	}
	var evictedID int = -1
	for i := 0; i < 64; i++ {
		r, err := c.saveBaseStats(90 + i)
		if err != nil {
			return fmt.Errorf("delta eviction save %d: %w", 90+i, err)
		}
		if len(r.Evicted) > 0 {
			evictedID = r.Evicted[0]
			fmt.Printf("delta eviction: save id=%d evicted=%v bytes=%d\n", 90+i, r.Evicted, r.Bytes)
			break
		}
	}
	if evictedID < 0 {
		return errors.New("delta eviction: no evicted id reported after filling shared slots")
	}
	if err := c.expectErr(fmt.Sprintf("DL %d", evictedID), "edge_unknown"); err != nil {
		return fmt.Errorf("delta eviction id %d DL: %w", evictedID, err)
	}
	if err := c.expectErr(fmt.Sprintf("BL %d", evictedID), "base_unknown"); err != nil {
		return fmt.Errorf("delta eviction id %d BL: %w", evictedID, err)
	}
	return nil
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
		if s.deltaGate && c.caps["base_edges"] == "1" && ready.int("base") >= 6 {
			if err := runDeltaGate(c, tokA, tokB, s.gen, add); err != nil {
				return results, ready, err
			}
		}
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
	if c.caps["cancel"] == "1" && c.caps["progress"] == "1" {
		ctxLen := ready.int("ctx")
		longN := ctxLen - 16
		if longN > s.longToks {
			longN = s.longToks
		}
		if longN < 2 {
			longN = 2
		}
		longToks := make([]int, longN)
		for i := range longToks {
			longToks[i] = tokA[i%len(tokA)]
		}
		// Rate-limited committed-prefill progress on a normal request.
		const progressMs = 100
		events, err := c.collectProgressFeed(longToks, progressMs)
		if err != nil {
			return results, ready, fmt.Errorf("progress feed: %w", err)
		}
		if len(events) == 0 {
			return results, ready, errors.New("progress feed: no @@PROG events")
		}
		fmt.Printf("progress: tokens=%d events=%d first_ms=%.1f last_ms=%.1f interval_ms=%d\n",
			len(longToks), len(events), events[0].elapsedMs, events[len(events)-1].elapsedMs, progressMs)
		lastCommitted := 0
		lastElapsed := -1.0
		for i, ev := range events {
			if ev.total != len(longToks) || ev.committed < lastCommitted ||
				ev.committed > ev.total || ev.committed <= 0 {
				return results, ready, fmt.Errorf("progress event %d invalid: %+v", i, ev)
			}
			if i > 0 && ev.elapsedMs-lastElapsed < float64(progressMs)-0.5 {
				return results, ready, fmt.Errorf("progress cadence violated: %.1f -> %.1f ms (interval %d)",
					lastElapsed, ev.elapsedMs, progressMs)
			}
			lastCommitted = ev.committed
			lastElapsed = ev.elapsedMs
		}
		if err := c.reset(); err != nil {
			return results, ready, err
		}
		// Cancel mid-prefill, then the very next request must match a fresh engine
		// without relying on R (the abort itself resets partial state).
		prefillAbort, prefillWall, err := c.cancelPrefill(longToks)
		if err != nil {
			return results, ready, fmt.Errorf("cancel prefill: %w", err)
		}
		if prefillAbort["total"] != strconv.Itoa(len(longToks)) {
			return results, ready, fmt.Errorf("cancel prefill total=%s, want %d", prefillAbort["total"], len(longToks))
		}
		fmt.Printf("cancel prefill: wall_abort_ms=%.1f committed=%s total=%s elapsed_ms=%s\n",
			prefillWall, prefillAbort["committed"], prefillAbort["total"], prefillAbort["elapsed_ms"])
		afterPrefillAbort, err := c.requestNoReset(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("fresh A after prefill cancel: %w", err)
		}
		add("cancel prefill -> fresh A", coldA, afterPrefillAbort)
		if err := c.reset(); err != nil {
			return results, ready, err
		}
		// Cancel mid-decode, then the next request must match a fresh engine.
		decTokens, decodeAbort, decodeWall, err := c.cancelDecode(tokA, 128)
		if err != nil {
			return results, ready, fmt.Errorf("cancel decode: %w", err)
		}
		emitted, err := strconv.Atoi(decodeAbort["emitted"])
		if err != nil || emitted != len(decTokens) || emitted == 0 || emitted >= 128 {
			return results, ready, fmt.Errorf("cancel decode emitted=%s tokens=%d", decodeAbort["emitted"], len(decTokens))
		}
		fmt.Printf("cancel decode: wall_abort_ms=%.1f emitted=%s elapsed_ms=%s\n",
			decodeWall, decodeAbort["emitted"], decodeAbort["elapsed_ms"])
		for i := range decTokens {
			if i < len(coldA) && decTokens[i] != coldA[i] {
				return results, ready, fmt.Errorf("cancel decode token %d=%d, want %d", i, decTokens[i], coldA[i])
			}
		}
		afterDecodeAbort, err := c.requestNoReset(tokA, s.gen)
		if err != nil {
			return results, ready, fmt.Errorf("fresh A after decode cancel: %w", err)
		}
		add("cancel decode -> fresh A", coldA, afterDecodeAbort)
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
	fs.StringVar(&s.bin, "bin", "../build/arc-engine", "arc-engine binary")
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
	fs.IntVar(&s.longToks, "cancel-long-tokens", 2048, "long prompt size for progress/cancel cases (clamped to ctx-16)")
	fs.DurationVar(&s.timeout, "timeout", 10*time.Minute, "engine start/read timeout")
	fs.StringVar(&s.promptA, "prompt-a", "The quick brown fox jumps over the lazy dog.", "first greedy prompt")
	fs.StringVar(&s.promptB, "prompt-b", "A tall ship sailed past the harbour at dawn.", "second greedy prompt")
	fs.StringVar(&s.out, "out", "", "optional engine log output directory")
	fs.BoolVar(&s.strict, "strict", true, "fail on any greedy token difference")
	fs.BoolVar(&s.deltaGate, "delta-gate", true, "run delta-edge/async-persist gate when base_edges=1 and base slots >= 6")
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
