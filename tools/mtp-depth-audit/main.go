// Command mtp-depth-audit measures adaptive MTP draft-depth behaviour against
// fixed draft depths on the same engine process and prompts, using the
// arc-engine --serve protocol plus the opt-in B70_MTP_STATS diagnostics.
//
// It is public-safe and dependency-free (Go stdlib only, no Python). Prompts are
// deterministic synthetic code/tool-call, prose, and long-context agent-history
// tasks generated locally; no private text or paths are embedded.
//
// Usage (from the tools module):
//
//	go run ./mtp-depth-audit -bin ../build/arc-engine \
//	  -model /path/model --ple /path/ngram.bin -cards 0,1 \
//	  -ctx 262144 -kv q8_0 -mode balanced \
//	  -mtp 4 -mtp-adaptive -mtp-tau 0.9 -mtp-tau-cum 0.10 -mtp-depth-decay 0.95 \
//	  -policies adaptive4,fixed1,fixed2,fixed3,fixed4 \
//	  -classes code,prose,agent -sizes 4k,60k -gen 128 -reps 2 -long-reps 1 \
//	  -out /tmp/mtp-depth-audit
package main

import (
	"bufio"
	"crypto/md5"
	"encoding/hex"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type policy struct {
	Name     string
	Depth    int
	Adaptive bool
	Cost     bool
}

type sizePlan struct {
	target int
	reps   int
}

func planForSize(size string, shortTarget, midTarget, longTarget, xlongTarget, reps, longReps, xlongReps int) (sizePlan, bool) {
	switch size {
	case "4k":
		return sizePlan{target: shortTarget, reps: reps}, true
	case "40k":
		return sizePlan{target: midTarget, reps: reps}, true
	case "60k":
		return sizePlan{target: longTarget, reps: longReps}, true
	case "180k", "184k":
		return sizePlan{target: xlongTarget, reps: xlongReps}, true
	default:
		return sizePlan{}, false
	}
}

func parsePolicies(raw string) ([]policy, error) {
	var out []policy
	for _, item := range strings.Split(raw, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		var p policy
		switch {
		case item == "mtp0":
			p = policy{Name: item, Depth: 0, Adaptive: false}
		case strings.HasPrefix(item, "adaptive"):
			n, err := strconv.Atoi(strings.TrimPrefix(item, "adaptive"))
			if err != nil || n < 1 || n > 7 {
				return nil, fmt.Errorf("bad policy %q (want adaptive1..adaptive7)", item)
			}
			p = policy{Name: item, Depth: n, Adaptive: true}
		case strings.HasPrefix(item, "cost"):
			n, err := strconv.Atoi(strings.TrimPrefix(item, "cost"))
			if err != nil || n < 1 || n > 7 {
				return nil, fmt.Errorf("bad policy %q (want cost1..cost7)", item)
			}
			p = policy{Name: item, Depth: n, Adaptive: true, Cost: true}
		case strings.HasPrefix(item, "fixed"):
			n, err := strconv.Atoi(strings.TrimPrefix(item, "fixed"))
			if err != nil || n < 1 || n > 7 {
				return nil, fmt.Errorf("bad policy %q (want fixed1..fixed7)", item)
			}
			p = policy{Name: item, Depth: n, Adaptive: false}
		default:
			return nil, fmt.Errorf("bad policy %q (want adaptiveN, costN or fixedN)", item)
		}
		out = append(out, p)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no policies selected")
	}
	return out, nil
}

type client struct {
	cmd     *exec.Cmd
	stdin   *bufio.Writer
	lines   chan string
	readErr error
	closed  bool
}

func startClient(args []string, env []string, stderrPath string) (*client, error) {
	cmd := exec.Command(args[0], args[1:]...)
	cmd.Env = env
	stderrFile, err := os.Create(stderrPath)
	if err != nil {
		return nil, err
	}
	cmd.Stderr = stderrFile
	stdin, err := cmd.StdinPipe()
	if err != nil {
		stderrFile.Close()
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stderrFile.Close()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		stderrFile.Close()
		return nil, err
	}
	c := &client{cmd: cmd, stdin: bufio.NewWriterSize(stdin, 1<<20), lines: make(chan string, 128)}
	go func() {
		rd := bufio.NewReaderSize(stdout, 1<<20)
		for {
			line, err := rd.ReadString('\n')
			if len(line) > 0 {
				c.lines <- strings.TrimRight(line, "\r\n")
			}
			if err != nil {
				if err != io.EOF {
					c.readErr = err
				}
				close(c.lines)
				return
			}
		}
	}()
	return c, nil
}

func (c *client) writeLine(line string) error {
	if _, err := c.stdin.WriteString(line); err != nil {
		return err
	}
	if err := c.stdin.WriteByte('\n'); err != nil {
		return err
	}
	return c.stdin.Flush()
}

func (c *client) nextLine(timeout time.Duration) (string, error) {
	select {
	case line, ok := <-c.lines:
		if !ok {
			if c.readErr != nil {
				return "", fmt.Errorf("engine stdout closed: %v", c.readErr)
			}
			return "", fmt.Errorf("engine stdout closed")
		}
		return line, nil
	case <-time.After(timeout):
		return "", fmt.Errorf("timed out after %s waiting for engine output", timeout)
	}
}

func (c *client) readUntilPrefix(prefix string, timeout time.Duration) (string, error) {
	deadline := time.Now().Add(timeout)
	for {
		rem := time.Until(deadline)
		if rem <= 0 {
			return "", fmt.Errorf("timed out waiting for %s", prefix)
		}
		line, err := c.nextLine(rem)
		if err != nil {
			return "", err
		}
		if strings.HasPrefix(line, "@@ERR") {
			return line, fmt.Errorf("engine error: %s", line)
		}
		if strings.HasPrefix(line, prefix) {
			return line, nil
		}
	}
}

func (c *client) waitReady(timeout time.Duration) (map[string]string, error) {
	line, err := c.readUntilPrefix("@@READY ", timeout)
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	for _, f := range strings.Fields(strings.TrimPrefix(line, "@@READY ")) {
		if k, v, ok := strings.Cut(f, "="); ok {
			out[k] = v
		}
	}
	return out, nil
}

func (c *client) expectOK(timeout time.Duration) error {
	_, err := c.readUntilPrefix("@@OK", timeout)
	return err
}

func (c *client) commandOK(line string, timeout time.Duration) error {
	if err := c.writeLine(line); err != nil {
		return err
	}
	return c.expectOK(timeout)
}

func (c *client) tokenize(text string) ([]int, error) {
	hx := hex.EncodeToString([]byte(text))
	if err := c.writeLine("E " + hx); err != nil {
		return nil, err
	}
	line, err := c.readUntilPrefix("@@IDS", 120*time.Second)
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(strings.TrimPrefix(line, "@@IDS"))
	ids := make([]int, 0, len(fields))
	for _, f := range fields {
		v, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("bad @@IDS token %q: %w", f, err)
		}
		ids = append(ids, v)
	}
	return ids, nil
}

func (c *client) feed(ids []int) (promptTokens int, pendingTok int, err error) {
	var b strings.Builder
	b.Grow(len(ids)*7 + 16)
	b.WriteString("F")
	for _, id := range ids {
		b.WriteByte(' ')
		b.WriteString(strconv.Itoa(id))
	}
	if err := c.writeLine(b.String()); err != nil {
		return 0, 0, err
	}
	line, err := c.readUntilPrefix("@@FED", 600*time.Second)
	if err != nil {
		return 0, 0, err
	}
	fields := strings.Fields(strings.TrimPrefix(line, "@@FED"))
	if len(fields) < 3 {
		return 0, 0, fmt.Errorf("bad @@FED: %q", line)
	}
	promptTokens, _ = strconv.Atoi(fields[0])
	pendingTok, _ = strconv.Atoi(fields[1])
	return promptTokens, pendingTok, nil
}

type genResult struct {
	Tokens     []int
	GenTokens  int
	DecodeMS   float64
	DecodeLine string
	Stats      map[string]string
	StatsRaw   string
	Trace      []traceStep
	RawLines   []string
}

func (c *client) generate(maxNew int) (genResult, error) {
	var out genResult
	out.Stats = map[string]string{}
	if err := c.writeLine("G " + strconv.Itoa(maxNew)); err != nil {
		return out, err
	}
	deadline := time.Now().Add(600 * time.Second)
	for {
		rem := time.Until(deadline)
		if rem <= 0 {
			return out, fmt.Errorf("timed out waiting for @@DONE")
		}
		line, err := c.nextLine(rem)
		if err != nil {
			return out, err
		}
		if !strings.HasPrefix(line, "@@TOK ") && !strings.HasPrefix(line, "@@EOS ") &&
			!strings.HasPrefix(line, "MTP_TRACE ") && !strings.HasPrefix(line, "MTP_TRACE\t") {
			out.RawLines = append(out.RawLines, line)
		}
		switch {
		case strings.HasPrefix(line, "MTP_TRACE "):
			ts, err := parseTraceLine(line)
			if err != nil {
				return out, err
			}
			out.Trace = append(out.Trace, ts)
		case strings.HasPrefix(line, "@@ERR"):
			return out, fmt.Errorf("engine error: %s", line)
		case strings.HasPrefix(line, "@@TOK "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@TOK ")))
			if err != nil {
				return out, fmt.Errorf("bad @@TOK %q: %w", line, err)
			}
			out.Tokens = append(out.Tokens, v)
		case strings.HasPrefix(line, "@@EOS "):
			v, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "@@EOS ")))
			if err != nil {
				return out, fmt.Errorf("bad @@EOS %q: %w", line, err)
			}
			out.Tokens = append(out.Tokens, v)
		case strings.HasPrefix(line, "DECODE "):
			out.DecodeLine = line
		case strings.HasPrefix(line, "MTP_STATS "):
			out.StatsRaw = strings.TrimSpace(strings.TrimPrefix(line, "MTP_STATS "))
			for _, f := range strings.Fields(out.StatsRaw) {
				if k, v, ok := strings.Cut(f, "="); ok {
					out.Stats[k] = v
				}
			}
		case strings.HasPrefix(line, "@@DONE "):
			fields := strings.Fields(strings.TrimPrefix(line, "@@DONE "))
			if len(fields) < 2 {
				return out, fmt.Errorf("bad @@DONE: %q", line)
			}
			out.GenTokens, _ = strconv.Atoi(fields[0])
			out.DecodeMS, err = strconv.ParseFloat(fields[1], 64)
			if err != nil {
				return out, fmt.Errorf("bad @@DONE ms: %w", err)
			}
			return out, nil
		}
	}
}

func (c *client) close() {
	if c.closed {
		return
	}
	c.closed = true
	_ = c.writeLine("Q")
	// Drain until the engine exits so its destructor diagnostics (e.g. B70_PROF)
	// reach the stderr log; kill only if it does not exit promptly.
	deadline := time.After(10 * time.Second)
	for {
		select {
		case _, ok := <-c.lines:
			if !ok {
				_ = c.cmd.Wait()
				return
			}
		case <-deadline:
			_ = c.cmd.Process.Kill()
			_ = c.cmd.Wait()
			return
		}
	}
}

type runRow struct {
	Policy         string
	Class          string
	Size           string
	Rep            int
	Order          int
	PromptTokens   int
	GenTokens      int
	Steps          int
	Drafted        int
	Accepted       int
	AcceptPct      float64
	AvgND          float64
	TokPerStep     float64
	DecodeMS       float64
	DecodeTokS     float64
	ITLms          float64
	DepthHist      string
	PosAccept      string
	PmaxBins       string
	CostPolicy     int
	DepthSwitches  int
	TauEff         string
	TauSwitches    int
	LookupSteps    int
	LookupDrafted  int
	LookupAccepted int
	LookupAccept   float64
	LookupYield    float64
	MTPYield       float64
	VerbatimMatch  float64
	TokenMD5       string
}

func parseStats(stats map[string]string, r *runRow) {
	r.Steps, _ = strconv.Atoi(stats["steps"])
	r.Drafted, _ = strconv.Atoi(stats["drafted"])
	r.Accepted, _ = strconv.Atoi(stats["accepted"])
	r.DepthHist = stats["nd_hist"]
	r.PosAccept = stats["pos_accept"]
	r.PmaxBins = stats["pmax_bins"]
	r.CostPolicy, _ = strconv.Atoi(stats["cost_policy"])
	r.DepthSwitches, _ = strconv.Atoi(stats["depth_switches"])
	r.TauSwitches, _ = strconv.Atoi(stats["tau_switches"])
	r.TauEff = fmt.Sprintf("%s/%s/%s/%s/%s", stats["tau"], stats["tau_cum"], stats["decay"], stats["tau_skip"], stats["drop_tail"])
	r.LookupSteps, _ = strconv.Atoi(stats["lookup_steps"])
	r.LookupDrafted, _ = strconv.Atoi(stats["lookup_drafted"])
	r.LookupAccepted, _ = strconv.Atoi(stats["lookup_accepted"])
	r.LookupAccept, _ = strconv.ParseFloat(stats["lookup_accept"], 64)
	r.LookupYield, _ = strconv.ParseFloat(stats["lookup_yield"], 64)
	r.MTPYield, _ = strconv.ParseFloat(stats["mtp_yield"], 64)
	if r.Steps > 0 {
		r.AvgND = float64(r.Drafted) / float64(r.Steps)
		r.TokPerStep = float64(r.Steps+r.Accepted) / float64(r.Steps)
	}
	if r.Drafted > 0 {
		r.AcceptPct = 100.0 * float64(r.Accepted) / float64(r.Drafted)
	}
}

func md5Tokens(tokens []int) string {
	h := md5.New()
	var buf [4]byte
	for _, t := range tokens {
		v := uint32(t)
		buf[0] = byte(v)
		buf[1] = byte(v >> 8)
		buf[2] = byte(v >> 16)
		buf[3] = byte(v >> 24)
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))[:10]
}

// maxCommonTokenRun returns the longest contiguous run of token ids shared by a and b.
func maxCommonTokenRun(a, b []int) int {
	best := 0
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for _, x := range a {
		for j, y := range b {
			if x == y {
				cur[j+1] = prev[j] + 1
				if cur[j+1] > best {
					best = cur[j+1]
				}
			} else {
				cur[j+1] = 0
			}
		}
		prev, cur = cur, prev
	}
	return best
}

func median(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64{}, vals...)
	sort.Float64s(cp)
	n := len(cp)
	if n%2 == 1 {
		return cp[n/2]
	}
	return (cp[n/2-1] + cp[n/2]) / 2
}

func minMax(vals []float64) (float64, float64) {
	if len(vals) == 0 {
		return 0, 0
	}
	lo, hi := vals[0], vals[0]
	for _, v := range vals[1:] {
		lo = math.Min(lo, v)
		hi = math.Max(hi, v)
	}
	return lo, hi
}

func loadEnvFile(path string) (map[string]string, error) {
	out := map[string]string{}
	if path == "" {
		return out, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if k, v, ok := strings.Cut(line, "="); ok {
			out[strings.TrimSpace(k)] = strings.TrimSpace(v)
		}
	}
	return out, sc.Err()
}

func makeEnv(base []string, overrides map[string]string) []string {
	merged := map[string]string{}
	for _, kv := range base {
		if k, v, ok := strings.Cut(kv, "="); ok {
			merged[k] = v
		}
	}
	for k, v := range overrides {
		merged[k] = v
	}
	keys := make([]string, 0, len(merged))
	for k := range merged {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+merged[k])
	}
	return out
}

func main() {
	bin := flag.String("bin", "../build/arc-engine", "arc-engine binary")
	model := flag.String("model", "", "model path/dir")
	ple := flag.String("ple", "", "PLE file")
	cards := flag.String("cards", "0,1", "visible cards")
	ctx := flag.Int("ctx", 262144, "context size")
	kv := flag.String("kv", "q8_0", "KV type")
	mode := flag.String("mode", "balanced", "quality mode")
	mtpCap := flag.Int("mtp", 4, "max MTP draft cap for the process")
	mtpAdaptive := flag.Bool("mtp-adaptive", true, "launch with adaptive MTP policy")
	mtpTau := flag.Float64("mtp-tau", 0.90, "adaptive tau_step")
	mtpTauCum := flag.Float64("mtp-tau-cum", 0.10, "adaptive tau_cum")
	mtpDecay := flag.Float64("mtp-depth-decay", 0.95, "adaptive depth decay")
	policiesRaw := flag.String("policies", "adaptive4,fixed1,fixed2,fixed3,fixed4", "comma-separated adaptiveN/fixedN policies")
	classesRaw := flag.String("classes", "code,prose,agent", "comma-separated prompt classes")
	sizesRaw := flag.String("sizes", "4k,60k", "comma-separated sizes (4k,40k,60k,180k,184k)")
	gen := flag.Int("gen", 128, "generated tokens per request")
	reps := flag.Int("reps", 2, "repeats per policy for 4k/40k prompts")
	longReps := flag.Int("long-reps", 1, "repeats per policy for 60k prompts")
	shortTarget := flag.Int("short-tokens", 4000, "4k prompt token target")
	midTarget := flag.Int("mid-tokens", 40000, "40k prompt token target")
	longTarget := flag.Int("long-tokens", 60000, "60k prompt token target")
	veryLongTarget := flag.Int("xlong-tokens", 184000, "180k/184k prompt token target")
	xlongReps := flag.Int("xlong-reps", 1, "repeats per policy for 180k/184k prompts")
	temp := flag.Float64("temperature", 0, "sampling temperature (0 = greedy)")
	topP := flag.Float64("top-p", 1.0, "sampling top-p")
	topK := flag.Int("top-k", 0, "sampling top-k")
	seed := flag.Int("seed", 0, "sampling seed")
	cvec := flag.String("cvec", "", "optional control-vector GGUF path[:coef] (production profile)")
	cvecLayers := flag.String("cvec-layers", "", "optional control-vector layer range, e.g. \"1 39\"")
	envFile := flag.String("env-file", "", "optional KEY=VALUE env file (e.g. production B70_* flags)")
	trace := flag.Bool("trace", false, "capture per-step MTP_TRACE lines (sets B70_MTP_TRACE=1) and write traces.tsv")
	fitPath := flag.String("fit", "", "offline mode: fit acceptance curve and verify-row cost from traces.tsv and exit")
	fitPolicy := flag.String("fit-policy", "", "optional comma-separated policy filter for -fit")
	outDir := flag.String("out", "/tmp/mtp-depth-audit", "output directory")
	timeout := flag.Duration("timeout", 240*time.Second, "engine load timeout")
	flag.Parse()

	if *fitPath != "" {
		if err := runFit(*fitPath, *fitPolicy); err != nil {
			fmt.Fprintln(os.Stderr, "mtp-depth-audit fit:", err)
			os.Exit(1)
		}
		return
	}
	if *model == "" {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit: -model is required")
		os.Exit(2)
	}
	policies, err := parsePolicies(*policiesRaw)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(2)
	}
	var classes []string
	for _, c := range strings.Split(*classesRaw, ",") {
		c = strings.TrimSpace(c)
		if c != "" {
			classes = append(classes, c)
		}
	}
	var sizes []string
	for _, s := range strings.Split(*sizesRaw, ",") {
		s = strings.TrimSpace(s)
		if s != "" {
			sizes = append(sizes, s)
		}
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(1)
	}

	envMap, err := loadEnvFile(*envFile)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(1)
	}
	overrides := map[string]string{"B70_MTP_STATS": "1"}
	for k, v := range envMap {
		overrides[k] = v
	}
	overrides["B70_MTP_STATS"] = "1"
	if *trace {
		overrides["B70_MTP_TRACE"] = "1"
	}
	env := makeEnv(os.Environ(), overrides)

	args := []string{*bin, "--model", *model}
	if *ple != "" {
		args = append(args, "--ple", *ple)
	}
	args = append(args, "--cards", *cards, "--ctx", strconv.Itoa(*ctx), "--kv", *kv, "--mode", *mode,
		"--slots", "1", "--mtp", strconv.Itoa(*mtpCap))
	if *mtpAdaptive {
		args = append(args, "--mtp-adaptive")
	}
	args = append(args, "--mtp-tau", strconv.FormatFloat(*mtpTau, 'f', 3, 64),
		"--mtp-tau-cum", strconv.FormatFloat(*mtpTauCum, 'f', 3, 64),
		"--mtp-depth-decay", strconv.FormatFloat(*mtpDecay, 'f', 3, 64))
	if *cvec != "" {
		args = append(args, "--cvec", *cvec)
	}
	if *cvecLayers != "" {
		fields := strings.Fields(*cvecLayers)
		if len(fields) != 2 {
			fmt.Fprintln(os.Stderr, "mtp-depth-audit: -cvec-layers expects two layer indices")
			os.Exit(2)
		}
		args = append(args, "--cvec-layers", fields[0], fields[1])
	}
	args = append(args, "--serve")

	stderrPath := filepath.Join(*outDir, "engine.stderr.log")
	fmt.Fprintf(os.Stderr, "mtp-depth-audit: starting engine (%s)\n", strings.Join(args, " "))
	cli, err := startClient(args, env, stderrPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(1)
	}
	defer cli.close()
	ready, err := cli.waitReady(*timeout)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit: ready failed:", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "mtp-depth-audit: ready mtp=%s mtp_adaptive=%s mode=%s kv=%s\n",
		ready["mtp"], ready["mtp_adaptive"], ready["mode"], ready["kv"])

	promptCache := map[string][]int{}
	qualityRefTokens := map[string][]int{}
	getQualityRef := func(class string) ([]int, error) {
		if toks, ok := qualityRefTokens[class]; ok {
			return toks, nil
		}
		var text string
		switch class {
		case "verbatim":
			text = verbatimReferenceBlock()
		case "needle":
			text = needleAccessCode()
		default:
			return nil, nil
		}
		toks, err := cli.tokenize(text)
		if err != nil {
			return nil, err
		}
		qualityRefTokens[class] = toks
		return toks, nil
	}
	getPrompt := func(class string, target int) ([]int, error) {
		key := fmt.Sprintf("%s/%d", class, target)
		if toks, ok := promptCache[key]; ok {
			return toks, nil
		}
		effective := target
		var toks []int
		for attempt := 0; attempt < 4; attempt++ {
			text := buildPrompt(class, effective)
			var err error
			toks, err = cli.tokenize(text)
			if err != nil {
				return nil, err
			}
			if len(toks) >= target*92/100 && len(toks) <= target*108/100 {
				break
			}
			if len(toks) == 0 {
				break
			}
			effective = int(float64(effective) * float64(target) / float64(len(toks)))
			if effective < target/2 {
				effective = target / 2
			}
			if effective > target*3 {
				effective = target * 3
			}
		}
		promptCache[key] = toks
		return toks, nil
	}

	anyCost := false
	for _, p := range policies {
		if p.Cost {
			anyCost = true
		}
	}
	rows := make([]runRow, 0)
	traceRows := make([]traceRow, 0)
	cellIndex := 0
	globalRun := 0
	for _, size := range sizes {
		plan, ok := planForSize(size, *shortTarget, *midTarget, *longTarget, *veryLongTarget, *reps, *longReps, *xlongReps)
		if !ok {
			fmt.Fprintf(os.Stderr, "mtp-depth-audit: unknown size %q\n", size)
			os.Exit(2)
		}
		target := plan.target
		repCount := plan.reps
		for _, class := range classes {
			toks, err := getPrompt(class, target)
			if err != nil {
				fmt.Fprintln(os.Stderr, "mtp-depth-audit: tokenize failed:", err)
				os.Exit(1)
			}
			fmt.Fprintf(os.Stderr, "mtp-depth-audit: prompt class=%s size=%s tokens=%d\n", class, size, len(toks))
			for rep := 1; rep <= repCount; rep++ {
				orderOffset := cellIndex % len(policies)
				for oi := 0; oi < len(policies); oi++ {
					p := policies[(orderOffset+oi)%len(policies)]
					globalRun++
					if err := cli.commandOK(fmt.Sprintf("R"), 60*time.Second); err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: reset failed:", err)
						os.Exit(1)
					}
					adaptVal := 0
					if p.Adaptive {
						adaptVal = 1
					}
					// Set the cap before the adaptive flag so a prior mtp0 arm can be re-enabled.
					if err := cli.commandOK(fmt.Sprintf("O mtp %d", p.Depth), 30*time.Second); err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: set mtp failed:", err)
						os.Exit(1)
					}
					if err := cli.commandOK(fmt.Sprintf("O mtp_adaptive %d", adaptVal), 30*time.Second); err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: set adaptive failed:", err)
						os.Exit(1)
					}
					if anyCost {
						costVal := 0
						if p.Cost {
							costVal = 1
						}
						if err := cli.commandOK(fmt.Sprintf("O mtp_cost_policy %d", costVal), 30*time.Second); err != nil {
							fmt.Fprintln(os.Stderr, "mtp-depth-audit: set cost policy failed:", err)
							os.Exit(1)
						}
					}
					if err := cli.commandOK(fmt.Sprintf("K %.3f %.3f %d %d", *temp, *topP, *topK, *seed), 30*time.Second); err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: set sampling failed:", err)
						os.Exit(1)
					}
					promptN, _, err := cli.feed(toks)
					if err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: feed failed:", err)
						os.Exit(1)
					}
					res, err := cli.generate(*gen)
					if err != nil {
						fmt.Fprintln(os.Stderr, "mtp-depth-audit: generate failed:", err)
						os.Exit(1)
					}
					row := runRow{
						Policy: p.Name, Class: class, Size: size, Rep: rep, Order: oi,
						PromptTokens: promptN, GenTokens: res.GenTokens,
						DecodeMS: res.DecodeMS, TokenMD5: md5Tokens(res.Tokens),
					}
					if res.DecodeMS > 0 {
						row.DecodeTokS = float64(res.GenTokens) * 1000.0 / res.DecodeMS
						row.ITLms = res.DecodeMS / float64(maxInt(res.GenTokens, 1))
					}
					if class == "verbatim" || class == "needle" {
						refToks, err := getQualityRef(class)
						if err != nil {
							fmt.Fprintln(os.Stderr, "mtp-depth-audit: quality reference tokenize failed:", err)
							os.Exit(1)
						}
						if len(refToks) > 0 {
							row.VerbatimMatch = 100.0 * float64(maxCommonTokenRun(res.Tokens, refToks)) / float64(len(refToks))
						}
					}
					if len(res.Stats) == 0 {
						if p.Depth != 0 {
							fmt.Fprintf(os.Stderr, "mtp-depth-audit: missing MTP_STATS for %s %s %s rep=%d gen=%d tokens=%d raw=%q\n",
								p.Name, class, size, rep, res.GenTokens, len(res.Tokens), res.RawLines)
							os.Exit(1)
						}
					} else {
						parseStats(res.Stats, &row)
					}
					rows = append(rows, row)
					for si, ts := range res.Trace {
						traceRows = append(traceRows, traceRow{
							Policy: p.Name, Class: class, Size: size, Rep: rep, Step: si,
							traceStep: ts,
						})
					}
					fmt.Fprintf(os.Stderr, "run=%d order=%d %-9s %-5s %-3s rep=%d prompt=%d gen=%d steps=%d tok/s=%.1f itl=%.2fms acc=%.1f%% avg_nd=%.2f tok/step=%.2f switches=%d\n",
						globalRun, oi, p.Name, class, size, rep, row.PromptTokens, row.GenTokens, row.Steps,
						row.DecodeTokS, row.ITLms, row.AcceptPct, row.AvgND, row.TokPerStep, row.DepthSwitches)
				}
				cellIndex++
			}
		}
	}

	runsPath := filepath.Join(*outDir, "runs.tsv")
	f, err := os.Create(runsPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(1)
	}
	fmt.Fprintln(f, "policy\tclass\tsize\trep\torder\tprompt_tokens\tgen_tokens\tsteps\tdrafted\taccepted\taccept_pct\tavg_nd\ttok_per_step\tdecode_ms\tdecode_tok_s\titl_ms\tnd_hist\tpos_accept\tpmax_bins\tcost_policy\tdepth_switches\ttau_eff\ttau_switches\tlookup_steps\tlookup_drafted\tlookup_accepted\tlookup_accept\tlookup_yield\tmtp_yield\tquality_match_pct\ttok_md5")
	for _, r := range rows {
		fmt.Fprintf(f, "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.2f\t%.3f\t%.3f\t%.2f\t%.2f\t%.3f\t%s\t%s\t%s\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%.4f\t%.2f\t%.2f\t%.1f\t%s\n",
			r.Policy, r.Class, r.Size, r.Rep, r.Order, r.PromptTokens, r.GenTokens, r.Steps,
			r.Drafted, r.Accepted, r.AcceptPct, r.AvgND, r.TokPerStep, r.DecodeMS,
			r.DecodeTokS, r.ITLms, r.DepthHist, r.PosAccept, r.PmaxBins, r.CostPolicy,
			r.DepthSwitches, r.TauEff, r.TauSwitches, r.LookupSteps, r.LookupDrafted,
			r.LookupAccepted, r.LookupAccept, r.LookupYield, r.MTPYield, r.VerbatimMatch, r.TokenMD5)
	}
	f.Close()

	// Summary medians per (policy, class, size).
	type key struct{ policy, class, size string }
	order := []key{}
	group := map[key][]runRow{}
	for _, r := range rows {
		k := key{r.Policy, r.Class, r.Size}
		if _, ok := group[k]; !ok {
			order = append(order, k)
		}
		group[k] = append(group[k], r)
	}
	sumPath := filepath.Join(*outDir, "summary.tsv")
	sf, err := os.Create(sumPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
		os.Exit(1)
	}
	defer sf.Close()
	fmt.Fprintln(sf, "policy\tclass\tsize\tn\ttok_s_median\ttok_s_min\ttok_s_max\titl_ms_median\taccept_pct_median\tavg_nd_median\ttok_step_median\tsteps_median\tlookup_steps_median\tlookup_drafted_median\tlookup_accepted_median\tlookup_accept_median\tlookup_yield_median\tmtp_yield_median")
	fmt.Fprintln(os.Stderr, "\npolicy    class  size n  tok/s(med) [min..max]   ITLms  accept%  avg_nd  tok/step")
	for _, k := range order {
		rr := group[k]
		var tps, itl, acc, nd, tpsS []float64
		var steps, lkSteps, lkDrafted, lkAccepted, lkAccept, lkYield, mtpYield []float64
		for _, r := range rr {
			tps = append(tps, r.DecodeTokS)
			itl = append(itl, r.ITLms)
			acc = append(acc, r.AcceptPct)
			nd = append(nd, r.AvgND)
			tpsS = append(tpsS, r.TokPerStep)
			steps = append(steps, float64(r.Steps))
			lkSteps = append(lkSteps, float64(r.LookupSteps))
			lkDrafted = append(lkDrafted, float64(r.LookupDrafted))
			lkAccepted = append(lkAccepted, float64(r.LookupAccepted))
			lkAccept = append(lkAccept, r.LookupAccept)
			lkYield = append(lkYield, r.LookupYield)
			mtpYield = append(mtpYield, r.MTPYield)
		}
		lo, hi := minMax(tps)
		fmt.Fprintf(sf, "%s\t%s\t%s\t%d\t%.2f\t%.2f\t%.2f\t%.3f\t%.2f\t%.3f\t%.3f\t%.1f\t%.1f\t%.1f\t%.1f\t%.3f\t%.2f\t%.2f\n",
			k.policy, k.class, k.size, len(rr), median(tps), lo, hi, median(itl),
			median(acc), median(nd), median(tpsS), median(steps),
			median(lkSteps), median(lkDrafted), median(lkAccepted), median(lkAccept),
			median(lkYield), median(mtpYield))
		fmt.Fprintf(os.Stderr, "%-9s %-5s %-3s %d %8.2f [%6.2f..%6.2f] %6.2f %7.1f %7.2f %8.2f\n",
			k.policy, k.class, k.size, len(rr), median(tps), lo, hi, median(itl),
			median(acc), median(nd), median(tpsS))
	}
	tracePath := filepath.Join(*outDir, "traces.tsv")
	if len(traceRows) > 0 {
		tf, err := os.Create(tracePath)
		if err != nil {
			fmt.Fprintln(os.Stderr, "mtp-depth-audit:", err)
			os.Exit(1)
		}
		fmt.Fprintln(tf, "policy\tclass\tsize\trep\tstep\tpos\tnd\taccepted\tverify_m\tstep_ms\tdraft_ms\tverify_ms\tpmax")
		for _, r := range traceRows {
			var pm strings.Builder
			for i, p := range r.Pmax {
				if i > 0 {
					pm.WriteByte(',')
				}
				fmt.Fprintf(&pm, "%.5f", p)
			}
			fmt.Fprintf(tf, "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%s\n",
				r.Policy, r.Class, r.Size, r.Rep, r.Step, r.Pos, r.ND, r.Accepted,
				r.VerifyM, r.StepMS, r.DraftMS, r.VerifyMS, pm.String())
		}
		tf.Close()
		fmt.Fprintf(os.Stderr, "mtp-depth-audit: wrote %s (%d steps)\n", tracePath, len(traceRows))
	}
	fmt.Fprintf(os.Stderr, "\nmtp-depth-audit: wrote %s and %s\n", runsPath, sumPath)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
