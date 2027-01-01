package main

import (
	"math"
	"testing"
)

func TestFixtureDeterministic(t *testing.T) {
	a, err := NewDataset(DatasetSpec{Scenario: ScenarioGaussian, Tokens: 1024, Queries: 4, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewDataset(DatasetSpec{Scenario: ScenarioGaussian, Tokens: 1024, Queries: 4, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	if a.Blocks != b.Blocks || len(a.NativeTop[0]) != len(b.NativeTop[0]) {
		t.Fatal("geometry mismatch")
	}
	for m := range a.NativeTop {
		for i := range a.NativeTop[m] {
			if a.NativeTop[m][i] != b.NativeTop[m][i] {
				t.Fatalf("query %d rank %d differs", m, i)
			}
		}
	}
}

func TestExactCoordinateControl(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{Scenario: ScenarioGaussian, Tokens: 2048, Queries: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	// With all 128 coordinates and a shortlist covering every visible block the
	// ReLU screen is exact, so reranking recovers the native top-K set exactly.
	res, err := Evaluate(ds, []int{128}, []int{DefaultTopK}, []string{ModeRelu})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 1 {
		t.Fatalf("got %d results", len(res))
	}
	c := res[0].Configs[0]
	if math.Abs(c.SetRecall-1) > 1e-9 || math.Abs(c.MassRecall-1) > 1e-5 {
		t.Fatalf("exact control: set=%v mass=%v", c.SetRecall, c.MassRecall)
	}
	// Linear with all coordinates is not the ReLU score, but rerank over all
	// visible blocks still recovers the native top-K set.
	resL, err := Evaluate(ds, []int{128}, []int{DefaultTopK}, []string{ModeLinear})
	if err != nil {
		t.Fatal(err)
	}
	if got := resL[0].Configs[0].SetRecall; math.Abs(got-1) > 1e-9 {
		t.Fatalf("linear all-block rerank set=%v", got)
	}
}

func TestVisibilityAndTieBreak(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{Scenario: ScenarioGaussian, Tokens: 1024, Queries: 4, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	for m, nv := range ds.NV {
		if nv <= 0 || nv > ds.Blocks {
			t.Fatalf("query %d bad nv=%d", m, nv)
		}
		for _, b := range ds.NativeTop[m] {
			if int(b) < 0 || int(b) >= nv {
				t.Fatalf("query %d top block %d outside visibility %d", m, b, nv)
			}
		}
	}
	scores := []float32{1, 2, 2, 0}
	// Equal scores with lower block id first.
	if !scoreBefore(scores, 1, 2) || scoreBefore(scores, 2, 1) {
		t.Fatal("tie rule not stable")
	}
	if !scoreBefore(scores, 1, 3) {
		t.Fatal("positive score must beat zero")
	}
}

func TestNeedleScenario(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{Scenario: ScenarioNeedle, Tokens: 4096, Queries: 2, Seed: 11})
	if err != nil {
		t.Fatal(err)
	}
	if len(ds.Needles) != 4 {
		t.Fatalf("needles=%d", len(ds.Needles))
	}
	ranked := 0
	for _, nd := range ds.Needles {
		if nd.Rank >= 0 {
			ranked++
		}
	}
	if ranked < 3 {
		t.Fatalf("only %d/4 needles landed in native top-%d", ranked, DefaultTopK)
	}
}

func TestWorkRatio(t *testing.T) {
	ds, err := NewDataset(DatasetSpec{Scenario: ScenarioGaussian, Tokens: 1024, Queries: 2, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	res, err := Evaluate(ds, []int{16}, []int{1024}, []string{ModeLinear, ModeRelu})
	if err != nil {
		t.Fatal(err)
	}
	byMode := map[string]EvalResult{}
	for _, qr := range res {
		for _, r := range qr.Configs {
			byMode[r.Mode] = r
		}
	}
	lin, rel := byMode[ModeLinear], byMode[ModeRelu]
	// Shortlist covers all visible blocks here (nv < 1024), so rerank is one
	// full native pass; linear screening adds only 16/512 of a native score
	// pass and must cost less than the 4-head ReLU screen.
	if !(lin.WorkRatio < rel.WorkRatio) {
		t.Fatalf("linear work %v >= relu work %v", lin.WorkRatio, rel.WorkRatio)
	}
	if rel.WorkRatio <= 1 {
		t.Fatalf("relu full-shortlist work %v should exceed 1", rel.WorkRatio)
	}
}
