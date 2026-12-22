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

func TestBuildPromptClasses(t *testing.T) {
	for _, class := range []string{"code", "prose", "agent", "verbatim"} {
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
