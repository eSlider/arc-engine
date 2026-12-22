package main

import (
	"math"
	"reflect"
	"testing"
)

func TestScoreFormulaAndFold(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{
		Scenario: ScenarioGaussian,
		Tokens:   4 * 512,
		Kpool:    4,
		Dim:      16,
		Heads:    4,
		Queries:  4,
		Seed:     7,
	})
	if err != nil {
		t.Fatal(err)
	}
	for m := 0; m < 2; m++ {
		for b := 0; b < 16; b++ {
			var want float32
			for h := 0; h < 4; h++ {
				if v := ds.Dots[m][h][b]; v > 0 {
					want += v
				}
			}
			want *= ds.KeyScale[b] * ds.InvSqrtD
			if math.Abs(float64(ds.Native[m][b]-want)) > 1e-6 {
				t.Fatalf("native mismatch m=%d b=%d got=%g want=%g", m, b, ds.Native[m][b], want)
			}
		}
	}
	// Fold coefficients are empirical activation frequencies on the probe tail,
	// including ties, with all head weights equal to +1 for Qwen4 QSA.
	m := 0
	probes := []int{0, 3, 5, 7, 9, 11, 13, 15}
	coeff := ds.fitProbes(m, probes, 0.25)
	if coeff[0] < 0 || coeff[0] > 1 {
		t.Fatalf("coeff out of range: %v", coeff)
	}
	rf := regionFold{segments: 1, coeff: [][4]float32{coeff}, nv: 16}
	for b := 0; b < 16; b++ {
		var want float32
		for h := 0; h < 4; h++ {
			want += coeff[h] * ds.Dots[m][h][b]
		}
		want *= ds.KeyScale[b] * ds.InvSqrtD
		if got := ds.proxyScore(m, b, &rf); math.Abs(float64(got-want)) > 1e-6 {
			t.Fatalf("proxy mismatch b=%d got=%g want=%g", b, got, want)
		}
	}
}

func TestScoreBitsAndTieOrder(t *testing.T) {
	scores := []float32{0, -1, 2, 2, -3, 1}
	// Positive scores descending, ties by lower block index, then non-positive
	// values as 0u with lower index first (matches qsa_topk_global_ref).
	order := []int{2, 3, 5, 0, 1, 4}
	for i := 0; i < len(order); i++ {
		for j := i + 1; j < len(order); j++ {
			if !scoreBefore(scores, order[i], order[j]) {
				t.Fatalf("expected %d before %d (scores %v %v)", order[i], order[j], scores[order[i]], scores[order[j]])
			}
		}
	}
	var nan float32 = float32(math.NaN())
	if scoreBits(nan) != 0 || scoreBits(float32(math.Inf(1))) == 0 {
		t.Fatal("NaN/inf handling does not match kernel score bits")
	}
}

func TestCapProposalList(t *testing.T) {
	props := make([]int, 100)
	for i := range props {
		props[i] = i
	}
	got := capProposalList(props, 16)
	if len(got) != 16 {
		t.Fatalf("cap count=%d want 16", len(got))
	}
	for i := 1; i < len(got); i++ {
		if got[i] <= got[i-1] {
			t.Fatalf("cap output not ascending: %v", got)
		}
	}
	if got[0] != 6 || got[15] != 99 {
		t.Fatalf("unexpected regular-interval picks: first=%d last=%d", got[0], got[15])
	}
	if !reflect.DeepEqual(capProposalList(props[:8], 16), props[:8]) {
		t.Fatal("cap modified a list under the limit")
	}
}

func TestSharedCandidatesEquation6(t *testing.T) {
	// Row 0 owns {1,5,7} and sees blocks [0,9); row 1 owns {2,5,8,9} and
	// sees [0,10). In the common prefix [0,9), row 0 receives 2,5,8; block 9 is
	// private to row 1 and must not be shared.
	own0 := make([]bool, 9)
	own0[1], own0[5], own0[7] = true, true, true
	own1 := make([]bool, 10)
	own1[2], own1[5], own1[8], own1[9] = true, true, true, true
	common := make([]uint8, 9)
	for b := range own0 {
		if own0[b] {
			common[b]++
		}
	}
	for b := 0; b < 9; b++ {
		if own1[b] {
			common[b]++
		}
	}
	got0 := sharedCandidates(own0, common, 9, 9, true)
	want0 := []int32{1, 2, 5, 7, 8}
	if !reflect.DeepEqual(got0, want0) {
		t.Fatalf("row0 shared=%v want %v", got0, want0)
	}
	got1 := sharedCandidates(own1, common, 10, 9, true)
	want1 := []int32{1, 2, 5, 7, 8, 9}
	if !reflect.DeepEqual(got1, want1) {
		t.Fatalf("row1 shared=%v want %v", got1, want1)
	}
	nos := sharedCandidates(own0, common, 9, 9, false)
	if !reflect.DeepEqual(nos, []int32{1, 5, 7}) {
		t.Fatalf("no-share candidates=%v", nos)
	}
}

func TestEvaluateDeterministicAndAccounting(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{
		Scenario: ScenarioClustered,
		Tokens:   4 * 4096,
		Kpool:    4,
		Dim:      16,
		Heads:    4,
		Queries:  4,
		Seed:     11,
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg := DefaultFoldConfig()
	cfg.GlobalProbes = 128
	cfg.LocalProbesPerSeg = 128
	cfg.CutoffSamples = 512
	cfg.TargetProposals = 1024
	cfg.CapProposals = 4096
	cfg.Seeds = 2048
	res1, err := Evaluate(ds, cfg)
	if err != nil {
		t.Fatal(err)
	}
	res2, err := Evaluate(ds, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(res1, res2) {
		t.Fatal("Evaluate is not deterministic")
	}
	if res1.SetRecall < 0 || res1.SetRecall > 1 || res1.MassRecall < 0 || res1.MassRecall > 1 {
		t.Fatalf("recall out of range: %+v", res1)
	}
	ops := res1.ScanOps + res1.ProbeOps + res1.CutoffOps + res1.SeedOps + res1.RerankOps
	if math.Abs(ops-res1.DoSAOps) > 1e-6 {
		t.Fatalf("DoSAOps mismatch: %g vs %g", ops, res1.DoSAOps)
	}
	if math.Abs(res1.DoSAOps/res1.NativeOps-res1.WorkRatio) > 1e-12 {
		t.Fatal("WorkRatio mismatch")
	}
	if res1.GatherSavings <= 0 || res1.GatherSavings >= 1 {
		t.Fatalf("expected partial gather savings with sharing, got %g", res1.GatherSavings)
	}
	cfg.NoShare = true
	cfg.Seeds = 2048
	resNo, err := Evaluate(ds, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if resNo.GatherSavings != 0 {
		t.Fatalf("no-share gather savings=%g", resNo.GatherSavings)
	}
	if resNo.RerankOps >= res1.RerankOps {
		t.Fatalf("expected sharing to add multi-head rerank work: share=%g noshare=%g", res1.RerankOps, resNo.RerankOps)
	}
}

func TestNeedleScenarioInjectsNativeTopK(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{
		Scenario: ScenarioNeedle,
		Tokens:   4 * 4096,
		Kpool:    4,
		Dim:      16,
		Heads:    4,
		Queries:  4,
		Seed:     3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(ds.Needles) != 4 {
		t.Fatalf("needles=%d want 4", len(ds.Needles))
	}
	for _, nd := range ds.Needles {
		if nd.Rank < 0 {
			t.Fatalf("needle block %d not in native top-K", nd.Block)
		}
	}
	cfg := DefaultFoldConfig()
	cfg.GlobalProbes = 128
	cfg.LocalProbesPerSeg = 128
	cfg.CutoffSamples = 512
	cfg.TargetProposals = 2048
	cfg.CapProposals = 4096
	cfg.Seeds = 2048
	res, err := Evaluate(ds, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.NeedleNative != 4 {
		t.Fatalf("needle native=%d want 4", res.NeedleNative)
	}
	if res.NeedleRetained != res.NeedleNative {
		t.Fatalf("needle retained=%d/%d", res.NeedleRetained, res.NeedleNative)
	}
}

func TestLocalFoldHasSegmentDirections(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{
		Scenario: ScenarioClustered,
		Tokens:   4 * 2048,
		Kpool:    4,
		Dim:      16,
		Heads:    4,
		Queries:  4,
		Seed:     5,
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg := DefaultFoldConfig()
	cfg.GlobalProbes = 64
	cfg.LocalProbesPerSeg = 64
	cfg.CutoffSamples = 256
	// Row 2 is the first local row with 2 global / 2 local.
	rf := ds.foldRegion(2, cfg)
	if rf.segments != 4 {
		t.Fatalf("local segments=%d want 4", rf.segments)
	}
	if len(rf.coeff) != 4 {
		t.Fatalf("local coeff len=%d", len(rf.coeff))
	}
	if rf.bounds[0] != 0 || rf.bounds[4] != ds.NV[2] {
		t.Fatalf("bad segment bounds: %v nv=%d", rf.bounds, ds.NV[2])
	}
	// Coefficients are non-negative activation frequencies <= 1.
	for s, c := range rf.coeff {
		for h, v := range c {
			if v < 0 || v > 1 || math.IsNaN(float64(v)) {
				t.Fatalf("bad coeff seg=%d head=%d: %g", s, h, v)
			}
		}
	}
	rg := ds.foldRegion(0, cfg)
	if rg.segments != 1 || len(rg.coeff) != 1 {
		t.Fatalf("global fold should have one region: %+v", rg)
	}
}
