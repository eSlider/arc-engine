package main

import (
	"strings"
	"testing"
)

func TestParsePolicies(t *testing.T) {
	got, err := parsePolicies("adaptive4,fixed1,fixed2,fixed3,fixed4")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 5 || got[0].Name != "adaptive4" || !got[0].Adaptive || got[0].Depth != 4 {
		t.Fatalf("unexpected adaptive policy: %+v", got)
	}
	if got[1].Name != "fixed1" || got[1].Adaptive || got[1].Depth != 1 {
		t.Fatalf("unexpected fixed policy: %+v", got[1])
	}
	base, err := parsePolicies("mtp0")
	if err != nil {
		t.Fatal(err)
	}
	if len(base) != 1 || base[0].Adaptive || base[0].Cost || base[0].Depth != 0 {
		t.Fatalf("unexpected mtp0 policy: %+v", base)
	}
	cost, err := parsePolicies("cost4")
	if err != nil {
		t.Fatal(err)
	}
	if len(cost) != 1 || !cost[0].Adaptive || !cost[0].Cost || cost[0].Depth != 4 {
		t.Fatalf("unexpected cost policy: %+v", cost)
	}
	for _, bad := range []string{"", "adaptive0", "fixed8", "cost0", "cost8", "mtp4", "adaptive4,bad"} {
		if _, err := parsePolicies(bad); err == nil {
			t.Errorf("parsePolicies(%q) should fail", bad)
		}
	}
}

func TestPlanForSize(t *testing.T) {
	cases := []struct {
		size   string
		target int
		reps   int
		wantOK bool
	}{
		{"4k", 4000, 2, true},
		{"40k", 40000, 2, true},
		{"60k", 60000, 1, true},
		{"180k", 184000, 1, true},
		{"184k", 184000, 1, true},
		{"30k", 0, 0, false},
	}
	for _, tc := range cases {
		plan, ok := planForSize(tc.size, 4000, 40000, 60000, 184000, 2, 1, 1)
		if ok != tc.wantOK {
			t.Errorf("planForSize(%q) ok=%v want %v", tc.size, ok, tc.wantOK)
			continue
		}
		if !ok {
			continue
		}
		if plan.target != tc.target || plan.reps != tc.reps {
			t.Errorf("planForSize(%q) = %+v, want target=%d reps=%d", tc.size, plan, tc.target, tc.reps)
		}
	}
	plan, _ := planForSize("180k", 4000, 40000, 60000, 180000, 2, 1, 1)
	if plan.target != 180000 {
		t.Fatalf("180k target override not honored: %+v", plan)
	}
}

func TestBuildPromptClasses(t *testing.T) {
	for _, class := range []string{"code", "prose", "agent", "verbatim", "needle"} {
		text := buildPrompt(class, 4000)
		if len(text) < 10000 {
			t.Errorf("%s prompt too short: %d bytes", class, len(text))
		}
		if !strings.Contains(strings.ToLower(text), "task:") && !strings.Contains(text, "What is the next concrete step") {
			t.Errorf("%s prompt missing task tail", class)
		}
	}
}

func TestParseStatsAndMetrics(t *testing.T) {
	stats := map[string]string{
		"steps": "4", "drafted": "8", "accepted": "3",
		"nd_hist":        "0:1,1:0,2:2,3:0,4:1",
		"pos_accept":     "0:2/3,1:1/3,2:0/1,3:0/1",
		"depth_switches": "2", "tau_switches": "0",
		"tau": "0.900", "tau_cum": "0.100", "decay": "0.950", "tau_skip": "0.000", "drop_tail": "1",
		"pmax_bins": "0:0/0,7:2/3", "cost_policy": "1",
		"lookup_steps": "2", "lookup_drafted": "5", "lookup_accepted": "3",
		"lookup_accept": "0.600", "lookup_yield": "1.75", "mtp_yield": "1.20",
	}
	var row runRow
	parseStats(stats, &row)
	if row.Steps != 4 || row.Drafted != 8 || row.Accepted != 3 {
		t.Fatalf("bad counters: %+v", row)
	}
	if row.AvgND != 2 || row.TokPerStep != 1.75 || row.AcceptPct != 37.5 {
		t.Fatalf("bad derived metrics: %+v", row)
	}
	if row.DepthHist != stats["nd_hist"] || row.PosAccept != stats["pos_accept"] {
		t.Fatalf("diagnostic strings not preserved: %+v", row)
	}
	if row.PmaxBins != stats["pmax_bins"] || row.CostPolicy != 1 {
		t.Fatalf("calibration fields not preserved: %+v", row)
	}
	if row.TauEff != "0.900/0.100/0.950/0.000/1" {
		t.Fatalf("bad tau descriptor: %q", row.TauEff)
	}
	if row.LookupSteps != 2 || row.LookupDrafted != 5 || row.LookupAccepted != 3 ||
		row.LookupAccept != 0.600 || row.LookupYield != 1.75 || row.MTPYield != 1.20 {
		t.Fatalf("lookup accounting not preserved: %+v", row)
	}
}

func TestParseTraceLineAndFit(t *testing.T) {
	ts, err := parseTraceLine("MTP_TRACE pos=12 nd=2 accepted=1 verify_m=3 step_ms=5.500 draft_ms=1.200 verify_ms=3.100 pmax=0.95000,0.40000")
	if err != nil {
		t.Fatal(err)
	}
	if ts.Pos != 12 || ts.ND != 2 || ts.Accepted != 1 || ts.VerifyM != 3 ||
		ts.StepMS != 5.5 || ts.DraftMS != 1.2 || ts.VerifyMS != 3.1 ||
		len(ts.Pmax) != 2 || ts.Pmax[0] != 0.95 || ts.Pmax[1] != 0.4 {
		t.Fatalf("unexpected trace step: %+v", ts)
	}
	if _, err := parseTraceLine("not a trace"); err == nil {
		t.Fatal("parseTraceLine accepted garbage")
	}

	var rows []traceRow
	for i := 0; i < 40; i++ {
		nd := 1 + i%3
		acc := nd
		if i%4 == 0 {
			acc = 0
		}
		p := make([]float64, nd)
		for d := range p {
			p[d] = 0.1 + 0.2*float64((i+d)%5)
		}
		rows = append(rows, traceRow{
			Policy: "adaptive4", Class: "code", Size: "4k", Rep: 1, Step: i,
			traceStep: traceStep{
				Pos: i, ND: nd, Accepted: acc, VerifyM: nd + 1,
				StepMS:  2.0 + 0.5*float64(nd+1) + 0.8*float64(nd),
				DraftMS: 0.8 * float64(nd), VerifyMS: 2.0 + 0.5*float64(nd+1),
				Pmax: p,
			},
		})
	}
	rep := fitTraceRows(rows)
	if rep.Steps != 40 || rep.Drafted == 0 || rep.Accepted == 0 {
		t.Fatalf("bad fit counters: %+v", rep)
	}
	if diff := rep.VerifyRowMS - 0.5; diff > 1e-6 || diff < -1e-6 {
		t.Fatalf("verify row slope = %v, want 0.5", rep.VerifyRowMS)
	}
	if diff := rep.DraftPassMS - 0.8; diff > 1e-6 || diff < -1e-6 {
		t.Fatalf("draft pass slope = %v, want 0.8", rep.DraftPassMS)
	}
	if rep.PosFactor[0] != 1.0 || len(rep.Widths) != 3 {
		t.Fatalf("unexpected fit shape: %+v", rep)
	}
}

func TestVerbatimReferenceAndMatch(t *testing.T) {
	ref := verbatimReferenceBlock()
	if !strings.Contains(ref, "STATE line 1:") || !strings.Contains(ref, "STATE line 6:") {
		t.Fatalf("bad verbatim reference: %q", ref)
	}
	if !strings.Contains(needleAccessCode(), "NEPTUNE") {
		t.Fatalf("bad needle code: %q", needleAccessCode())
	}
	needlePrompt := buildPrompt("needle", 4000)
	if !strings.Contains(needlePrompt, needleAccessCode()) {
		t.Fatalf("needle prompt missing access code")
	}
	if got := maxCommonTokenRun([]int{9, 1, 2, 3, 9}, []int{1, 2, 3, 4}); got != 3 {
		t.Fatalf("maxCommonTokenRun = %d, want 3", got)
	}
	if got := maxCommonTokenRun(nil, []int{1, 2}); got != 0 {
		t.Fatalf("empty maxCommonTokenRun = %d", got)
	}
}

func TestMedianAndMD5(t *testing.T) {
	if got := median([]float64{3, 1, 2}); got != 2 {
		t.Fatalf("median odd = %v", got)
	}
	if got := median([]float64{4, 1, 3, 2}); got != 2.5 {
		t.Fatalf("median even = %v", got)
	}
	if md5Tokens([]int{1, 2, 3}) != md5Tokens([]int{1, 2, 3}) {
		t.Fatal("md5Tokens not deterministic")
	}
	if md5Tokens([]int{1, 2, 3}) == md5Tokens([]int{1, 2, 4}) {
		t.Fatal("md5Tokens collision on different tokens")
	}
}
