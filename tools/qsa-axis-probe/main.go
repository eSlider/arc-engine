// Command qsa-axis-probe is a host-only CPU simulator for Axis16-style
// coordinate screening adapted to the Qwen4 QSA block indexer geometry
// (4 query heads x 128 dims, ReLU-sum score, kpool=4 pooled keys, top-512
// blocks). It uses deterministic public-safe synthetic keys/queries only:
// no GPU, no model weights, no engine path changes.
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
)

func parseList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func parseInts(s string) []int {
	var out []int
	for _, p := range parseList(s) {
		var v int
		if _, err := fmt.Sscanf(p, "%d", &v); err == nil {
			out = append(out, v)
		}
	}
	return out
}

func main() {
	scenarios := flag.String("scenarios", "gaussian,anisotropic,clustered,needle", "comma-separated scenarios")
	contexts := flag.String("contexts", "60000,262144", "prompt lengths in tokens")
	queries := flag.Int("queries", 4, "queries per dataset (adjacent rows at the prompt end)")
	coords := flag.String("coords", "16,32,64,128", "coordinate screen widths (16 is the Axis16-style primary)")
	shortlists := flag.String("shortlist", "512,1024,2048,4096,8192", "shortlist budgets in pooled blocks")
	modes := flag.String("modes", "linear,relu", "screen score modes: linear (mean query dot) and relu (4-head ReLU sum on the selected coordinates)")
	seed := flag.Uint64("seed", 1, "synthetic dataset seed")
	gateCoords := flag.Int("gate-coords", 16, "coordinate width checked by the built-in gate (Axis16-style primary = 16)")
	flag.Parse()

	scenList := parseList(*scenarios)
	ctxList := parseInts(*contexts)
	coordList := parseInts(*coords)
	budList := parseInts(*shortlists)
	modeList := parseList(*modes)
	if len(scenList) == 0 || len(ctxList) == 0 || len(coordList) == 0 || len(budList) == 0 || len(modeList) == 0 {
		fmt.Fprintln(os.Stderr, "empty scenario/context/coords/shortlist/mode list")
		os.Exit(2)
	}
	if *queries <= 0 {
		fmt.Fprintln(os.Stderr, "queries must be positive")
		os.Exit(2)
	}
	for _, c := range coordList {
		if c <= 0 || c > DefaultDim {
			fmt.Fprintf(os.Stderr, "coords %d must be in [1,%d]\n", c, DefaultDim)
			os.Exit(2)
		}
	}
	for _, m := range modeList {
		if m != ModeLinear && m != ModeRelu {
			fmt.Fprintf(os.Stderr, "unknown mode %q\n", m)
			os.Exit(2)
		}
	}
	for _, sc := range scenList {
		switch Scenario(sc) {
		case ScenarioGaussian, ScenarioAnisotropic, ScenarioClustered, ScenarioNeedle:
		default:
			fmt.Fprintf(os.Stderr, "unknown scenario %q\n", sc)
			os.Exit(2)
		}
	}

	fmt.Printf("geometry: heads=%d dim=%d kpool=%d top_k_tokens=%d top_k_blocks=%d queries=%d seed=%d\n",
		DefaultHeads, DefaultDim, DefaultKpool, DefaultTopKToks, DefaultTopK, *queries, *seed)
	fmt.Printf("screen: coords=%v shortlist=%v modes=%v\n\n", coordList, budList, modeList)

	agg := make(map[string]*Aggregate)
	var keys []string
	addToAgg := func(key string, r EvalResult, d QueriesResult) *Aggregate {
		a, ok := agg[key]
		if !ok {
			a = &Aggregate{Key: key, Scenario: d.Scenario, Tokens: d.Tokens, Coords: r.Coords, Mode: r.Mode, Shortlist: r.Shortlist}
			agg[key] = a
			keys = append(keys, key)
		}
		a.Queries += 1
		a.SetRecall += r.SetRecall
		a.MassRecall += r.MassRecall
		a.NeedleRetained += r.NeedleRetained
		a.NeedleTotal += r.NeedleTotal
		a.WorkRatio += r.WorkRatio
		a.RerankFrac += r.RerankFrac
		a.VisibleBlocks += float64(r.VisibleBlocks)
		return a
	}

	for _, scen := range scenList {
		for _, tokens := range ctxList {
			spec := DatasetSpec{
				Scenario: Scenario(scen),
				Tokens:   tokens,
				Kpool:    DefaultKpool,
				Dim:      DefaultDim,
				Heads:    DefaultHeads,
				Queries:  *queries,
				Seed:     *seed,
			}
			ds, err := NewDataset(spec)
			if err != nil {
				fmt.Fprintf(os.Stderr, "dataset %s %d: %v\n", scen, tokens, err)
				os.Exit(1)
			}
			res, err := Evaluate(ds, coordList, budList, modeList)
			if err != nil {
				fmt.Fprintf(os.Stderr, "evaluate %s %d: %v\n", scen, tokens, err)
				os.Exit(1)
			}
			for _, qr := range res {
				for _, r := range qr.Configs {
					key := fmt.Sprintf("%s|%d|%d|%s|%d", scen, tokens, r.Coords, r.Mode, r.Shortlist)
					addToAgg(key, r, qr)
				}
			}
		}
	}

	fmt.Printf("%-12s %8s %7s %5s %-6s %5s %7s %7s %7s %7s %8s %7s\n",
		"scenario", "tokens", "blocks", "C", "mode", "B", "set%", "mass%", "needle", "rerank%", "macX", "save%")
	gateFail := 0
	gateChecked := 0
	gateReasons := make(map[string]int)
	for _, key := range keys {
		a := agg[key]
		n := float64(a.Queries)
		if n == 0 {
			continue
		}
		set := a.SetRecall / n
		mass := a.MassRecall / n
		work := a.WorkRatio / n
		rerank := a.RerankFrac / n
		needlePct := 100.0
		if a.NeedleTotal > 0 {
			needlePct = 100.0 * float64(a.NeedleRetained) / float64(a.NeedleTotal)
		}
		fmt.Printf("%-12s %8d %7d %5d %-6s %5d %7.2f %7.2f %6.1f%% %7.2f %8.3f %7.2f\n",
			a.Scenario, a.Tokens, dsBlocks(a.Tokens), a.Coords, a.Mode, a.Shortlist,
			set*100, mass*100, needlePct, rerank*100, work, (1-work)*100)

		if a.Coords == *gateCoords {
			for _, mode := range modeList {
				if a.Mode != mode {
					continue
				}
				gateChecked++
				ok := true
				if set < 0.99 {
					gateReasons["set_recall<99%"]++
					ok = false
				}
				if a.NeedleTotal > 0 && a.NeedleRetained < a.NeedleTotal {
					gateReasons["needle<100%"]++
					ok = false
				}
				if a.Tokens == 262144 && work > 0.70 {
					gateReasons["macX>0.70@262K"]++
					ok = false
				}
				if !ok {
					gateFail++
				}
			}
		}
	}
	fmt.Printf("\ngate: primary C=%d, require top-512 set recall >= 99.0%%, needle retention 100%%, macX <= 0.70 at 262K\n", *gateCoords)
	if gateChecked == 0 {
		fmt.Printf("GATE => SKIP (no C=%d rows; pass -gate-coords matching a swept width)\n", *gateCoords)
	} else if gateFail == 0 {
		fmt.Printf("GATE => PASS (%d config rows checked; real Qwen4 trace fixture still OPEN)\n", gateChecked)
	} else {
		var parts []string
		for _, k := range []string{"set_recall<99%", "needle<100%", "macX>0.70@262K"} {
			if v := gateReasons[k]; v > 0 {
				parts = append(parts, fmt.Sprintf("%s=%d", k, v))
			}
		}
		fmt.Printf("GATE => FAIL (%d/%d primary rows fail: %s; real Qwen4 trace fixture still OPEN)\n",
			gateFail, gateChecked, strings.Join(parts, ", "))
	}
}

func dsBlocks(tokens int) int { return tokens / DefaultKpool }
