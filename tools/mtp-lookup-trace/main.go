// Command mtp-lookup-trace benchmarks the current exact n-gram PromptLookup
// against an edit-aware suffix + MTF/recent-priority proposal source on
// deterministic, public-safe token streams (4K/60K history shapes; code, agent,
// natural prose, and repeated random-edit streams).
//
// It is host-only, Go stdlib only, no GPU and no engine build required.
//
// Usage (from the tools module):
//
//	go run ./mtp-lookup-trace -classes code,agent,natural,random-edit -sizes 4k,60k -gen 512
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

type traceResult struct {
	Class      string
	Size       string
	Kind       string
	History    int
	Gen        int
	Steps      int
	Hit        int
	Usable     int
	Drafted    int
	Accepted   int
	SyncMS     float64
	StepUS     []float64
	Entries    int
	Indexed    int
	AvgProp    float64
	HitPct     float64
	UsablePct  float64
	AccYield   float64
	AccDraft   float64
	StepUSMean float64
	StepUSMed  float64
}

func runTrace(histPrompt, target []int32, idx lookupIndex, n, maxOut int) traceResult {
	res := traceResult{Kind: idx.Name(), History: len(histPrompt), Gen: len(target)}
	idx.Configure(n)
	hist := append([]int32(nil), histPrompt...)
	if len(target) == 0 {
		return res
	}
	ti := 0
	cur := target[0]
	first := true
	for ti+1 < len(target) {
		maxNew := len(target) - 1 - ti
		ndCap := maxOut
		if maxNew-1 < ndCap {
			ndCap = maxNew - 1
		}
		t0 := time.Now()
		prop, nd := idx.Propose(hist, cur, ndCap)
		us := float64(time.Since(t0).Nanoseconds()) / 1000.0
		if first {
			res.SyncMS = us / 1000.0
			first = false
		} else {
			res.StepUS = append(res.StepUS, us)
		}
		a := 0
		for a < nd {
			want := ti + 1 + a
			if want >= len(target) || prop[a] != target[want] {
				break
			}
			a++
		}
		idx.NoteAccepted(a)
		res.Steps++
		res.Drafted += nd
		res.Accepted += a
		if nd > 0 {
			res.Hit++
		}
		if nd >= 2 {
			res.Usable++
		}
		// Commit cur plus accepted drafts into history; next cur is the target token after them.
		hist = append(hist, target[ti:ti+1+a]...)
		ti += 1 + a
		if ti >= len(target) {
			break
		}
		cur = target[ti]
	}
	res.Entries = idx.Entries()
	res.Indexed = idx.Indexed()
	if res.Steps > 0 {
		res.AvgProp = float64(res.Drafted) / float64(res.Steps)
		res.HitPct = 100.0 * float64(res.Hit) / float64(res.Steps)
		res.UsablePct = 100.0 * float64(res.Usable) / float64(res.Steps)
		res.AccYield = float64(res.Accepted) / float64(res.Steps)
	}
	if res.Drafted > 0 {
		res.AccDraft = float64(res.Accepted) / float64(res.Drafted)
	}
	if len(res.StepUS) > 0 {
		sum := 0.0
		for _, v := range res.StepUS {
			sum += v
		}
		res.StepUSMean = sum / float64(len(res.StepUS))
		cp := append([]float64(nil), res.StepUS...)
		sort.Float64s(cp)
		if len(cp)%2 == 1 {
			res.StepUSMed = cp[len(cp)/2]
		} else {
			res.StepUSMed = (cp[len(cp)/2-1] + cp[len(cp)/2]) / 2
		}
	}
	return res
}

func parseSizes(raw string) ([]struct {
	name string
	tok  int
}, error) {
	var out []struct {
		name string
		tok  int
	}
	for _, item := range strings.Split(raw, ",") {
		item = strings.TrimSpace(strings.ToLower(item))
		if item == "" {
			continue
		}
		var n int
		switch item {
		case "4k":
			n = 4096
		case "60k":
			n = 60000
		default:
			v, err := strconv.Atoi(item)
			if err != nil || v < 64 {
				return nil, fmt.Errorf("bad size %q (want 4k, 60k or a token count >= 64)", item)
			}
			n = v
		}
		out = append(out, struct {
			name string
			tok  int
		}{item, n})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no sizes selected")
	}
	return out, nil
}

func main() {
	classesRaw := flag.String("classes", "code,agent,natural,random-edit", "comma-separated stream classes")
	sizesRaw := flag.String("sizes", "4k,60k", "comma-separated history shapes (4k,60k or token counts)")
	gen := flag.Int("gen", 512, "generated continuation tokens per stream")
	ngram := flag.Int("n", 4, "n-gram length (current PromptLookup default 4)")
	maxOut := flag.Int("max-out", 4, "maximum draft proposal length (MTP4 cap)")
	tsv := flag.Bool("tsv", false, "also print machine-readable TSV to stderr")
	flag.Parse()

	var classes []string
	for _, c := range strings.Split(*classesRaw, ",") {
		c = strings.TrimSpace(c)
		if c != "" {
			classes = append(classes, c)
		}
	}
	sizes, err := parseSizes(*sizesRaw)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mtp-lookup-trace:", err)
		os.Exit(2)
	}
	if *gen < 2 || *ngram < 2 || *maxOut < 1 {
		fmt.Fprintln(os.Stderr, "mtp-lookup-trace: gen>=2, n>=2, max-out>=1 required")
		os.Exit(2)
	}
	var rows []traceResult
	for _, sz := range sizes {
		for _, cls := range classes {
			prompt := buildHistory(cls, sz.tok)
			target := buildTarget(cls, prompt, *gen)
			for _, mk := range []func() lookupIndex{func() lookupIndex { return newExactLookup() }, func() lookupIndex { return newEditLookup() }} {
				r := runTrace(prompt, target, mk(), *ngram, *maxOut)
				r.Class, r.Size = cls, sz.name
				rows = append(rows, r)
			}
		}
	}
	fmt.Printf("| class | history | index | steps | avg prop | hit%% | useful(>=2)%% | acc/step | acc/draft | sync ms | host us/step (med/mean) | entries |\n")
	fmt.Printf("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range rows {
		fmt.Printf("| %s | %s (%d) | %s | %d | %.2f | %.1f | %.1f | %.2f | %.3f | %.2f | %.2f / %.2f | %d |\n",
			r.Class, r.Size, r.History, r.Kind, r.Steps, r.AvgProp, r.HitPct, r.UsablePct,
			r.AccYield, r.AccDraft, r.SyncMS, r.StepUSMed, r.StepUSMean, r.Entries)
	}
	if *tsv {
		fmt.Fprintln(os.Stderr, "class\tsize\thistory\tindex\tsteps\tavg_prop\thit_pct\tusable_pct\tacc_per_step\tacc_per_draft\tsync_ms\tus_step_med\tus_step_mean\tentries\tindexed")
		for _, r := range rows {
			fmt.Fprintf(os.Stderr, "%s\t%s\t%d\t%s\t%d\t%.3f\t%.1f\t%.1f\t%.3f\t%.4f\t%.3f\t%.3f\t%.3f\t%d\t%d\n",
				r.Class, r.Size, r.History, r.Kind, r.Steps, r.AvgProp, r.HitPct, r.UsablePct,
				r.AccYield, r.AccDraft, r.SyncMS, r.StepUSMed, r.StepUSMean, r.Entries, r.Indexed)
		}
	}
}
