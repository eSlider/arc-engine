package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

// traceStep mirrors one opt-in engine MTP_TRACE line (B70_MTP_TRACE=1).
type traceStep struct {
	Pos      int
	ND       int
	Accepted int
	VerifyM  int
	StepMS   float64
	DraftMS  float64
	VerifyMS float64
	Pmax     []float64
}

// traceRow tags a traceStep with the audit arm and request that produced it.
type traceRow struct {
	Policy string
	Class  string
	Size   string
	Rep    int
	Step   int
	traceStep
}

func parseTraceLine(line string) (traceStep, error) {
	ts := traceStep{}
	line = strings.TrimSpace(line)
	if strings.HasPrefix(line, "MTP_TRACE ") {
		line = strings.TrimSpace(strings.TrimPrefix(line, "MTP_TRACE "))
	}
	seen := false
	for _, field := range strings.Fields(line) {
		k, v, ok := strings.Cut(field, "=")
		if !ok {
			continue
		}
		switch k {
		case "pos":
			ts.Pos, _ = strconv.Atoi(v)
			seen = true
		case "nd":
			ts.ND, _ = strconv.Atoi(v)
			seen = true
		case "accepted":
			ts.Accepted, _ = strconv.Atoi(v)
		case "verify_m":
			ts.VerifyM, _ = strconv.Atoi(v)
		case "step_ms":
			ts.StepMS, _ = strconv.ParseFloat(v, 64)
		case "draft_ms":
			ts.DraftMS, _ = strconv.ParseFloat(v, 64)
		case "verify_ms":
			ts.VerifyMS, _ = strconv.ParseFloat(v, 64)
		case "pmax":
			if v != "" {
				for _, item := range strings.Split(v, ",") {
					p, err := strconv.ParseFloat(item, 64)
					if err == nil {
						ts.Pmax = append(ts.Pmax, p)
					}
				}
			}
		}
	}
	if !seen {
		return ts, fmt.Errorf("not an MTP_TRACE line: %q", line)
	}
	if ts.VerifyM == 0 {
		ts.VerifyM = ts.ND + 1
	}
	return ts, nil
}

type widthStat struct {
	Width    int
	N        int
	Drafted  int
	Accepted int
	StepMS   float64
	DraftMS  float64
	VerifyMS float64
}

type binStat struct {
	Bin      int
	Drafted  int
	Accepted int
	Q        float64
}

type posStat struct {
	Pos      int
	Drafted  int
	Accepted int
	Accept   float64
	Cond     float64
}

type fitReport struct {
	Steps           int
	Drafted         int
	Accepted        int
	AcceptPct       float64
	MeanITLms       float64
	Widths          []widthStat
	VerifyRowMS     float64
	VerifyBaseMS    float64
	VerifyR2        float64
	VerifyMarginals []widthStat
	VerifyDecay     float64
	DraftPassMS     float64
	DraftBaseMS     float64
	DraftR2         float64
	Bins            []binStat
	Slot0Bins       []binStat
	Pos             []posStat
	CalAll          [5]float64
	CalSlot0        [5]float64
	PosFactor       [4]float64
}

func linearFit(xs, ys []float64) (slope, intercept, r2 float64) {
	n := float64(len(xs))
	if len(xs) < 2 || n < 2 {
		return 0, 0, 0
	}
	var sx, sy, sxx, sxy, syy float64
	for i := range xs {
		sx += xs[i]
		sy += ys[i]
		sxx += xs[i] * xs[i]
		sxy += xs[i] * ys[i]
		syy += ys[i] * ys[i]
	}
	den := n*sxx - sx*sx
	if math.Abs(den) < 1e-12 {
		return 0, sy / n, 0
	}
	slope = (n*sxy - sx*sy) / den
	intercept = (sy - slope*sx) / n
	var ssRes, ssTot float64
	meanY := sy / n
	for i := range xs {
		pred := intercept + slope*xs[i]
		ssRes += (ys[i] - pred) * (ys[i] - pred)
		ssTot += (ys[i] - meanY) * (ys[i] - meanY)
	}
	if ssTot > 1e-12 {
		r2 = 1.0 - ssRes/ssTot
	}
	return slope, intercept, r2
}

func knotsFromBins(bins []binStat) [5]float64 {
	var out [5]float64
	var centers, qs []float64
	for _, b := range bins {
		if b.Drafted <= 0 {
			continue
		}
		centers = append(centers, (float64(b.Bin)+0.5)/8.0)
		qs = append(qs, b.Q)
	}
	if len(centers) == 0 {
		return out
	}
	targets := [5]float64{0.0, 0.25, 0.50, 0.75, 1.0}
	for ti, t := range targets {
		var q float64
		switch {
		case t <= centers[0]:
			q = qs[0]
		case t >= centers[len(centers)-1]:
			q = qs[len(qs)-1]
		default:
			for i := 0; i+1 < len(centers); i++ {
				if t <= centers[i+1] {
					frac := (t - centers[i]) / (centers[i+1] - centers[i])
					q = qs[i] + frac*(qs[i+1]-qs[i])
					break
				}
			}
		}
		if q < 0 {
			q = 0
		}
		if q > 1 {
			q = 1
		}
		out[ti] = q
	}
	// Enforce a non-decreasing calibration curve over the knots.
	for i := 1; i < len(out); i++ {
		if out[i] < out[i-1] {
			out[i] = out[i-1]
		}
	}
	return out
}

func fitTraceRows(rows []traceRow) fitReport {
	rep := fitReport{Widths: make([]widthStat, 0, 8)}
	widthIdx := map[int]int{}
	bins := make([]binStat, 8)
	slot0 := make([]binStat, 8)
	for b := 0; b < 8; b++ {
		bins[b].Bin = b
		slot0[b].Bin = b
	}
	posDrafted := [4]int{}
	posAccepted := [4]int{}
	var xsV, ysV, xsD, ysD []float64
	var totalTokens int
	for _, row := range rows {
		ts := row.traceStep
		rep.Steps++
		rep.Drafted += ts.ND
		rep.Accepted += ts.Accepted
		totalTokens += 1 + ts.Accepted
		wi, ok := widthIdx[ts.VerifyM]
		if !ok {
			wi = len(rep.Widths)
			widthIdx[ts.VerifyM] = wi
			rep.Widths = append(rep.Widths, widthStat{Width: ts.VerifyM})
		}
		w := &rep.Widths[wi]
		w.N++
		w.Drafted += ts.ND
		w.Accepted += ts.Accepted
		w.StepMS += ts.StepMS
		w.DraftMS += ts.DraftMS
		w.VerifyMS += ts.VerifyMS
		xsV = append(xsV, float64(ts.VerifyM))
		ysV = append(ysV, ts.VerifyMS)
		xsD = append(xsD, float64(ts.ND))
		ysD = append(ysD, ts.DraftMS)
		for d := 0; d < ts.ND; d++ {
			if d < 4 {
				posDrafted[d]++
				if d < ts.Accepted {
					posAccepted[d]++
				}
			}
			if d >= len(ts.Pmax) || ts.Pmax[d] < 0 {
				continue
			}
			p := ts.Pmax[d]
			if p < 0 {
				p = 0
			}
			if p > 1 {
				p = 1
			}
			b := int(p * 8.0)
			if b < 0 {
				b = 0
			}
			if b > 7 {
				b = 7
			}
			bins[b].Drafted++
			if d < ts.Accepted {
				bins[b].Accepted++
			}
			if d == 0 {
				slot0[b].Drafted++
				if d < ts.Accepted {
					slot0[b].Accepted++
				}
			}
		}
	}
	if rep.Drafted > 0 {
		rep.AcceptPct = 100.0 * float64(rep.Accepted) / float64(rep.Drafted)
	}
	if totalTokens > 0 {
		var totalStep float64
		for _, row := range rows {
			totalStep += row.StepMS
		}
		rep.MeanITLms = totalStep / float64(totalTokens)
	}
	for i := range rep.Widths {
		w := &rep.Widths[i]
		if w.N > 0 {
			w.StepMS /= float64(w.N)
			w.DraftMS /= float64(w.N)
			w.VerifyMS /= float64(w.N)
		}
	}
	sort.Slice(rep.Widths, func(i, j int) bool { return rep.Widths[i].Width < rep.Widths[j].Width })
	// Empirical marginal verify-row cost between adjacent measured verify widths.
	var ratios []float64
	for i := 1; i < len(rep.Widths); i++ {
		prev, cur := rep.Widths[i-1], rep.Widths[i]
		if cur.Width != prev.Width+1 {
			continue
		}
		marg := cur.VerifyMS - prev.VerifyMS
		rep.VerifyMarginals = append(rep.VerifyMarginals, widthStat{
			Width: cur.Width, VerifyMS: marg,
		})
		if len(rep.VerifyMarginals) >= 2 {
			before := rep.VerifyMarginals[len(rep.VerifyMarginals)-2]
			if before.VerifyMS > 1e-6 && marg > 1e-6 {
				ratio := marg / before.VerifyMS
				if ratio <= 1.0 {
					ratios = append(ratios, ratio)
				}
			}
		}
	}
	if len(ratios) > 0 {
		sort.Float64s(ratios)
		rep.VerifyDecay = ratios[len(ratios)/2]
	}
	for i := range bins {
		if bins[i].Drafted > 0 {
			bins[i].Q = float64(bins[i].Accepted) / float64(bins[i].Drafted)
		}
		if slot0[i].Drafted > 0 {
			slot0[i].Q = float64(slot0[i].Accepted) / float64(slot0[i].Drafted)
		}
	}
	rep.Bins = bins
	rep.Slot0Bins = slot0
	rep.CalAll = knotsFromBins(bins)
	rep.CalSlot0 = knotsFromBins(slot0)
	for d := 0; d < 4; d++ {
		ps := posStat{Pos: d, Drafted: posDrafted[d], Accepted: posAccepted[d]}
		if ps.Drafted > 0 {
			ps.Accept = float64(ps.Accepted) / float64(ps.Drafted)
		}
		if d > 0 && posAccepted[d-1] > 0 {
			ps.Cond = float64(ps.Accepted) / float64(posAccepted[d-1])
			if ps.Cond > 1 {
				ps.Cond = 1
			}
		}
		rep.Pos = append(rep.Pos, ps)
	}
	rep.PosFactor[0] = 1.0
	for d := 1; d < 4; d++ {
		if rep.Pos[d-1].Accept > 0 {
			rep.PosFactor[d] = rep.Pos[d].Accept / rep.Pos[d-1].Accept
			if rep.PosFactor[d] > 1 {
				rep.PosFactor[d] = 1
			}
		}
	}
	rep.VerifyRowMS, rep.VerifyBaseMS, rep.VerifyR2 = linearFit(xsV, ysV)
	rep.DraftPassMS, rep.DraftBaseMS, rep.DraftR2 = linearFit(xsD, ysD)
	return rep
}

func loadTraceTSV(path string) ([]traceRow, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []traceRow
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	header := true
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if header {
			header = false
			if strings.HasPrefix(line, "policy\t") {
				continue
			}
		}
		cols := strings.Split(line, "\t")
		if len(cols) < 12 {
			return nil, fmt.Errorf("bad trace row: %q", line)
		}
		row := traceRow{Policy: cols[0], Class: cols[1], Size: cols[2]}
		row.Rep, _ = strconv.Atoi(cols[3])
		row.Step, _ = strconv.Atoi(cols[4])
		row.Pos, _ = strconv.Atoi(cols[5])
		row.ND, _ = strconv.Atoi(cols[6])
		row.Accepted, _ = strconv.Atoi(cols[7])
		row.VerifyM, _ = strconv.Atoi(cols[8])
		row.StepMS, _ = strconv.ParseFloat(cols[9], 64)
		row.DraftMS, _ = strconv.ParseFloat(cols[10], 64)
		row.VerifyMS, _ = strconv.ParseFloat(cols[11], 64)
		if len(cols) >= 13 && cols[12] != "" {
			for _, item := range strings.Split(cols[12], ",") {
				p, err := strconv.ParseFloat(item, 64)
				if err != nil {
					return nil, fmt.Errorf("bad trace pmax %q: %w", item, err)
				}
				row.Pmax = append(row.Pmax, p)
			}
		}
		if row.VerifyM == 0 {
			row.VerifyM = row.ND + 1
		}
		rows = append(rows, row)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

func printFitReport(rep fitReport) {
	fmt.Printf("MTP_TRACE_FIT steps=%d drafted=%d accepted=%d accept=%.2f%% itl_ms=%.3f\n",
		rep.Steps, rep.Drafted, rep.Accepted, rep.AcceptPct, rep.MeanITLms)
	fmt.Printf("marginal_verify_row_ms=%.3f verify_base_ms=%.3f r2=%.3f\n",
		rep.VerifyRowMS, rep.VerifyBaseMS, rep.VerifyR2)
	fmt.Printf("verify_marginals:")
	for _, m := range rep.VerifyMarginals {
		fmt.Printf(" m=%d:%.3f", m.Width, m.VerifyMS)
	}
	fmt.Printf(" decay=%.3f\n", rep.VerifyDecay)
	fmt.Printf("draft_pass_ms=%.3f draft_base_ms=%.3f r2=%.3f\n",
		rep.DraftPassMS, rep.DraftBaseMS, rep.DraftR2)
	fmt.Printf("widths:")
	for _, w := range rep.Widths {
		fmt.Printf(" m=%d:n=%d,step=%.3f,draft=%.3f,verify=%.3f,accept=%.1f%%",
			w.Width, w.N, w.StepMS, w.DraftMS, w.VerifyMS,
			100.0*safeRatio(w.Accepted, w.Drafted))
	}
	fmt.Printf("\n")
	fmt.Printf("pmax_bins_all:")
	for _, b := range rep.Bins {
		fmt.Printf(" %d:%d/%d(%.3f)", b.Bin, b.Accepted, b.Drafted, b.Q)
	}
	fmt.Printf("\n")
	fmt.Printf("pmax_bins_slot0:")
	for _, b := range rep.Slot0Bins {
		fmt.Printf(" %d:%d/%d(%.3f)", b.Bin, b.Accepted, b.Drafted, b.Q)
	}
	fmt.Printf("\n")
	fmt.Printf("cal_knots_all=%.3f,%.3f,%.3f,%.3f,%.3f\n",
		rep.CalAll[0], rep.CalAll[1], rep.CalAll[2], rep.CalAll[3], rep.CalAll[4])
	fmt.Printf("cal_knots_slot0=%.3f,%.3f,%.3f,%.3f,%.3f\n",
		rep.CalSlot0[0], rep.CalSlot0[1], rep.CalSlot0[2], rep.CalSlot0[3], rep.CalSlot0[4])
	fmt.Printf("pos_accept:")
	for _, p := range rep.Pos {
		fmt.Printf(" %d:%d/%d(%.3f,cond=%.3f)", p.Pos, p.Accepted, p.Drafted, p.Accept, p.Cond)
	}
	fmt.Printf("\n")
	fmt.Printf("pos_factor=%.3f,%.3f,%.3f,%.3f\n",
		rep.PosFactor[0], rep.PosFactor[1], rep.PosFactor[2], rep.PosFactor[3])
}

func safeRatio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}

func runFit(path string, policyFilter string) error {
	rows, err := loadTraceTSV(path)
	if err != nil {
		return err
	}
	if policyFilter != "" {
		keep := map[string]bool{}
		for _, p := range strings.Split(policyFilter, ",") {
			if p = strings.TrimSpace(p); p != "" {
				keep[p] = true
			}
		}
		filtered := rows[:0]
		for _, row := range rows {
			if keep[row.Policy] {
				filtered = append(filtered, row)
			}
		}
		rows = filtered
	}
	if len(rows) == 0 {
		return fmt.Errorf("trace file %s has no matching rows", path)
	}
	printFitReport(fitTraceRows(rows))
	return nil
}
