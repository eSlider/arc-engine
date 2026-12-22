// Command qsa-dosa-probe is a host-only feasibility simulator for DoSA++-style
// query folding, global/local predictors, four-query candidate sharing and
// native-scorer reranking on the Qwen4 QSA indexer geometry (4 heads x 128 dims,
// ReLU gates, unit head weights, kpool=4 block selection, K=2048 blocks).
//
// It uses deterministic public-safe synthetic dot-product matrices (Gaussian,
// clustered four-segment and needle-injected), never touches a GPU and changes
// no engine/kernel/config path.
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
	scenarios := flag.String("scenarios", "gaussian,clustered,needle", "comma-separated scenarios")
	contexts := flag.String("contexts", "60000,262144,524288", "prompt lengths in tokens")
	budgets := flag.String("budgets", "512,1024,1536,3072,6144", "proposal budgets per query (blocks; 3-6x K=512 matches the paper's 3-6x budget)")
	queries := flag.Int("queries", 4, "queries per dataset (multiple of group size)")
	dim := flag.Int("dim", DefaultDim, "indexer head dim")
	heads := flag.Int("heads", DefaultHeads, "indexer heads")
	kpool := flag.Int("kpool", DefaultKpool, "block pooling factor")
	seed := flag.Uint64("seed", 1, "synthetic dataset seed")
	groupSize := flag.Int("group-size", 4, "queries per sharing group")
	globalRows := flag.Int("global-rows", 2, "global predictor rows per group (rest local)")
	localSegments := flag.Int("local-segments", 4, "local predictor segments")
	seeds := flag.Int("seeds", 3072, "common seed blocks (0 = none); 12288 tokens / kpool 4")
	capProposals := flag.Int("cap-proposals", 16384, "per-query proposal cap Cmax in blocks (0 = off)")
	globalProbes := flag.Int("global-probes", 512, "global probe count")
	localProbes := flag.Int("local-probes-per-seg", 512, "local probes per segment")
	topFrac := flag.Float64("top-fraction", 0.02, "upper-tail probe fraction for head activation")
	cutoffSamples := flag.Int("cutoff-samples", 4096, "predicted-score samples for cutoff calibration")
	uniformFold := flag.Bool("uniform-fold", false, "weaker baseline: linear p_h=1 predictor without probes")
	ablation := flag.Bool("ablation", false, "also print global/local and sharing ablations")
	ablationBudget := flag.Int("ablation-budget", 3072, "proposal budget for the ablation table")
	ablationTokens := flag.Int("ablation-tokens", 262144, "prompt length for the ablation table")
	flag.Parse()

	scenList := parseList(*scenarios)
	ctxList := parseInts(*contexts)
	budList := parseInts(*budgets)
	if len(scenList) == 0 || len(ctxList) == 0 || len(budList) == 0 {
		fmt.Fprintln(os.Stderr, "no scenarios/contexts/budgets")
		os.Exit(2)
	}
	if *queries <= 0 || *queries%*groupSize != 0 {
		fmt.Fprintf(os.Stderr, "queries %d must be a positive multiple of group size %d\n", *queries, *groupSize)
		os.Exit(2)
	}

	baseCfg := DefaultFoldConfig()
	baseCfg.GroupSize = *groupSize
	baseCfg.GlobalRows = *globalRows
	baseCfg.LocalSegments = *localSegments
	baseCfg.Seeds = *seeds
	baseCfg.CapProposals = *capProposals
	baseCfg.GlobalProbes = *globalProbes
	baseCfg.LocalProbesPerSeg = *localProbes
	baseCfg.TopFraction = *topFrac
	baseCfg.CutoffSamples = *cutoffSamples
	baseCfg.UniformFold = *uniformFold

	fmt.Printf("geometry: heads=%d dim=%d kpool=%d top_k_tokens=%d top_k_blocks=%d queries=%d group=%d global_rows=%d local_segments=%d\n",
		*heads, *dim, *kpool, DefaultTopKToks, DefaultTopK, *queries, *groupSize, *globalRows, *localSegments)
	fmt.Printf("calibration: global_probes=%d local_probes_per_seg=%d top_fraction=%.3f cutoff_samples=%d seeds=%d cap=%d\n",
		*globalProbes, *localProbes, *topFrac, *cutoffSamples, *seeds, *capProposals)
	fmt.Println()
	fmt.Printf("%-10s %8s %7s %6s %7s %7s %7s %7s %7s %6s %7s %7s %7s %7s\n",
		"scenario", "tokens", "blocks", "B", "set%", "mass%", "needle", "cand/q", "gather%", "work", "save%", "probe%", "rerank%", "score%")
	for _, scen := range scenList {
		for _, tokens := range ctxList {
			spec := DatasetSpec{
				Scenario: Scenario(scen),
				Tokens:   tokens,
				Kpool:    *kpool,
				Dim:      *dim,
				Heads:    *heads,
				Queries:  *queries,
				Seed:     *seed,
			}
			ds, err := NewDataset(spec)
			if err != nil {
				fmt.Fprintf(os.Stderr, "dataset %s/%d: %v\n", scen, tokens, err)
				os.Exit(1)
			}
			for _, budget := range budList {
				cfg := baseCfg
				cfg.TargetProposals = budget
				res, err := Evaluate(ds, cfg)
				if err != nil {
					fmt.Fprintf(os.Stderr, "eval: %v\n", err)
					os.Exit(1)
				}
				needle := "-"
				if res.NeedleNative > 0 {
					needle = fmt.Sprintf("%.0f%%", 100*float64(res.NeedleRetained)/float64(res.NeedleNative))
				}
				fmt.Printf("%-10s %8d %7d %6d %7.2f %7.2f %7s %7.0f %7.1f %6.3f %7.1f %7.1f %7.1f %7.1f\n",
					scen, tokens, ds.Blocks, budget,
					100*res.SetRecall, 100*res.MassRecall, needle,
					res.AvgCandidates, 100*res.GatherSavings,
					res.WorkRatio, 100*(1-res.WorkRatio),
					100*res.ProbeBlockFrac, 100*res.RerankBlockFrac, 100*res.ScoredBlockFrac)
			}
		}
	}

	if *ablation {
		fmt.Println()
		fmt.Printf("ablation at %d tokens, budget %d (set%%/work savings/cand per query):\n", *ablationTokens, *ablationBudget)
		fmt.Printf("%-10s %-14s %7s %8s %7s %7s %7s\n", "scenario", "mode", "set%", "mass%", "save%", "cand/q", "gather%")
		for _, scen := range scenList {
			spec := DatasetSpec{Scenario: Scenario(scen), Tokens: *ablationTokens, Kpool: *kpool, Dim: *dim, Heads: *heads, Queries: *queries, Seed: *seed}
			ds, err := NewDataset(spec)
			if err != nil {
				fmt.Fprintf(os.Stderr, "dataset: %v\n", err)
				os.Exit(1)
			}
			modes := []struct {
				name string
				mod  func(*FoldConfig)
			}{
				{"2global+2local", func(c *FoldConfig) {}},
				{"4global", func(c *FoldConfig) { c.GlobalRows = *groupSize }},
				{"4local", func(c *FoldConfig) { c.GlobalRows = 0 }},
				{"2g2l-noshare", func(c *FoldConfig) { c.NoShare = true }},
			}
			for _, mode := range modes {
				cfg := baseCfg
				cfg.TargetProposals = *ablationBudget
				mode.mod(&cfg)
				res, err := Evaluate(ds, cfg)
				if err != nil {
					fmt.Fprintf(os.Stderr, "eval: %v\n", err)
					os.Exit(1)
				}
				fmt.Printf("%-10s %-14s %7.2f %8.2f %7.1f %7.0f %7.1f\n",
					scen, mode.name, 100*res.SetRecall, 100*res.MassRecall,
					100*(1-res.WorkRatio), res.AvgCandidates, 100*res.GatherSavings)
			}
		}
	}
}
