// Command dchord-probe is a host-only CPU simulator for a schema-aware
// speculative-decoding audit (DChord, arXiv:2612.49951). It compares
// token-level drafting, training-free schema-key overwrite, compressed
// pair-level drafting, and a paper-calibrated trained-drafter variant on
// public-safe synthetic JSON token streams. No GPU, model weights or engine
// path changes are used.
//
// The acceptance model is synthetic and calibrated to the paper's reported
// aggregate numbers; it is not a Qwen4 measurement. Outputs cover acceptance
// length (tau = tokens/step), steps, target verify rows per token, prediction
// cost per token, key-position first-rejection rate, and the marginal
// verify-row cost break-even vs autoregressive decoding.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

func main() {
	width := flag.Int("width", 16, "verification width W (target queries per round incl. bonus/correction)")
	predictions := flag.Int("predictions", 15, "learned draft prediction positions per round")
	seed := flag.Int64("seed", 20261231, "deterministic RNG seed")
	valueMatch := flag.Float64("value-match", 0.805, "token-level value draft match probability")
	keyMatch := flag.Float64("key-match", 0.9376, "token-level schema-key draft match probability")
	endMatch := flag.Float64("end-match", 0.9805, "pair END VALUE boundary accuracy")
	trainedValue := flag.Float64("trained-value", 0.915, "pair-trained value match (paper-calibrated upper bound)")
	trials := flag.Int("trials", 200, "independent deterministic workload trials averaged per cell")
	jsonOut := flag.Bool("json", false, "emit JSON results")
	engineMatrix := flag.Bool("engine-matrix", false, "also run engine-reachable widths W=5 (MTP4) and W=8 (DFlash2)")
	flag.Parse()

	prof := DrafterProfile{
		KeyMatch:     *keyMatch,
		ValueMatch:   *valueMatch,
		TrainedValue: *trainedValue,
		EndMatch:     *endMatch,
		Predictions:  *predictions,
		Trials:       *trials,
		Seed:         *seed,
	}
	if *width < 2 {
		fmt.Fprintln(os.Stderr, "width must be >= 2")
		os.Exit(2)
	}
	workloads := makeWorkloads()
	results, err := matrix(workloads, *width, prof)
	if err != nil {
		fmt.Fprintf(os.Stderr, "dchord-probe: %v\n", err)
		os.Exit(1)
	}
	widths := []int{*width}
	if *engineMatrix {
		for _, w := range []int{5, 8} {
			if w != *width {
				widths = append(widths, w)
			}
		}
	}
	var all []Result
	for _, w := range widths {
		rs, err := matrix(workloads, w, prof)
		if err != nil {
			fmt.Fprintf(os.Stderr, "dchord-probe: %v\n", err)
			os.Exit(1)
		}
		all = append(all, rs...)
	}
	results = all

	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(results); err != nil {
			fmt.Fprintf(os.Stderr, "dchord-probe: %v\n", err)
			os.Exit(1)
		}
		return
	}
	fmt.Printf("profile: predictions=%d trials=%d keyMatch=%.4f valueMatch=%.4f endMatch=%.4f trainedValue=%.4f seed=%d\n",
		prof.Predictions, prof.Trials, prof.KeyMatch, prof.ValueMatch, prof.EndMatch, prof.TrainedValue, prof.Seed)
	for _, w := range workloads {
		keys, injectable := 0, 0
		for _, t := range w.Tokens {
			if t.Kind != Value {
				keys++
			}
			if t.Kind == KeyInjectable {
				injectable++
			}
		}
		fmt.Printf("workload %-16s tokens=%d structure=%.1f%% injectableKeys=%.1f%% fixedOrder=%v: %s\n",
			w.Name, len(w.Tokens), 100*float64(keys)/float64(len(w.Tokens)),
			100*float64(injectable)/float64(len(w.Tokens)), w.FixedOrder, w.Description)
	}
	fmt.Println()
	// Print all widths grouped.
	for _, w := range widths {
		fmt.Printf("=== W=%d ===\n", w)
		var group []Result
		for _, r := range results {
			if r.Width == w {
				group = append(group, r)
			}
		}
		fmt.Print(formatTable(group))
		fmt.Println()
	}
	// Sanity check finite values; avoids silently emitting NaN if parameters are bad.
	for _, r := range results {
		if r.Applicable && (math.IsNaN(r.Tau) || math.IsInf(r.Tau, 0)) {
			fmt.Fprintln(os.Stderr, "dchord-probe: non-finite metric")
			os.Exit(1)
		}
	}
}
