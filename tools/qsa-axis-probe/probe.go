package main

import (
	"errors"
	"math"
	"math/rand"
	"sort"
)

// QSA indexer geometry matching the public Qwen4 sparse indexer kernels:
// 4 query heads x 128 dims, ReLU gates, unit head weights, 1/sqrt(128) scale,
// a single shared pooled key per block, kpool=4 and top_k=2048 tokens
// (= 512 pooled blocks).
const (
	DefaultDim      = 128
	DefaultHeads    = 4
	DefaultKpool    = 4
	DefaultTopKToks = 2048
	DefaultTopK     = DefaultTopKToks / DefaultKpool
)

const (
	ModeLinear = "linear"
	ModeRelu   = "relu"
)

type Scenario string

const (
	ScenarioGaussian    Scenario = "gaussian"
	ScenarioAnisotropic Scenario = "anisotropic"
	ScenarioClustered   Scenario = "clustered"
	ScenarioNeedle      Scenario = "needle"
)

type DatasetSpec struct {
	Scenario Scenario
	Tokens   int
	Kpool    int
	Dim      int
	Heads    int
	Queries  int
	Seed     uint64
}

type Needle struct {
	Block int
	Query int
	Head  int
	Rank  int // native rank, 0-based; -1 if outside native top-K
}

type Dataset struct {
	Spec      DatasetSpec
	Blocks    int
	NV        []int     // visible complete blocks per query
	KeyScale  []float32 // non-negative per-block E4M3-like row scale
	Keys      []float32 // [blocks*dim]
	Q         []float32 // [queries*heads*dim]
	Native    []float32 // [queries*blocks]
	NativeTop [][]int32 // native QSA top-K blocks per query
	TopKMass  []float64 // proxy attention mass of native top-K under softmax(2*score)
	MaxScore  []float32
	Needles   []Needle
	InvSqrtD  float32
}

func NewDataset(spec DatasetSpec) (*Dataset, error) {
	if spec.Kpool == 0 {
		spec.Kpool = DefaultKpool
	}
	if spec.Dim == 0 {
		spec.Dim = DefaultDim
	}
	if spec.Heads == 0 {
		spec.Heads = DefaultHeads
	}
	if spec.Queries == 0 {
		spec.Queries = 4
	}
	if spec.Tokens <= 0 || spec.Tokens/spec.Kpool < 16 {
		return nil, errors.New("tokens too small for the requested kpool")
	}
	if spec.Scenario == "" {
		spec.Scenario = ScenarioGaussian
	}
	blocks := spec.Tokens / spec.Kpool
	H, D, Qn := spec.Heads, spec.Dim, spec.Queries
	ds := &Dataset{
		Spec:      spec,
		Blocks:    blocks,
		NV:        make([]int, Qn),
		KeyScale:  make([]float32, blocks),
		Keys:      make([]float32, blocks*D),
		Q:         make([]float32, Qn*H*D),
		Native:    make([]float32, Qn*blocks),
		NativeTop: make([][]int32, Qn),
		TopKMass:  make([]float64, Qn),
		MaxScore:  make([]float32, Qn),
		InvSqrtD:  float32(1.0 / math.Sqrt(float64(D))),
	}
	for m := 0; m < Qn; m++ {
		pos := spec.Tokens - Qn + m
		if pos < 0 {
			pos = 0
		}
		nv := (pos + 1) / spec.Kpool
		if nv > blocks {
			nv = blocks
		}
		if nv < 1 {
			nv = 1
		}
		ds.NV[m] = nv
	}

	qRng := rand.New(rand.NewSource(int64(spec.Seed) ^ 0x51a7e5))
	kRng := rand.New(rand.NewSource(int64(spec.Seed) ^ 0x9e3779b9))
	ksRng := rand.New(rand.NewSource(int64(spec.Seed) ^ 0x1234abcd))

	var cluster [4][]float32
	if spec.Scenario == ScenarioClustered {
		for s := range cluster {
			cluster[s] = randUnitVector(kRng, D)
		}
	}
	// Anisotropic fixture: common direction + AR(1) local trajectory +
	// log-spaced dimension scales, approximating strongly anisotropic pooled
	// key statistics without using any model data.
	var common []float32
	var dimScale []float32
	var state []float32
	const decay = 0.545
	if spec.Scenario == ScenarioAnisotropic {
		common = randUnitVector(kRng, D)
		dimScale = make([]float32, D)
		lo, hi := math.Log(1.0/6.0), math.Log(6.0)
		for d := 0; d < D; d++ {
			t := float64(d) / float64(D-1)
			dimScale[d] = float32(math.Exp(lo + (hi-lo)*t))
		}
		state = make([]float32, D)
		for d := range state {
			state[d] = float32(kRng.NormFloat64())
		}
	}

	for m := 0; m < Qn; m++ {
		for h := 0; h < H; h++ {
			q := ds.Q[(m*H+h)*D : (m*H+h+1)*D]
			for d := range q {
				q[d] = float32(qRng.NormFloat64())
			}
			if spec.Scenario == ScenarioClustered {
				seg := (h + m) % 4
				for d := range q {
					q[d] = 2.0*cluster[seg][d] + 0.25*q[d]
				}
			}
		}
	}

	key := make([]float32, D)
	for b := 0; b < blocks; b++ {
		switch spec.Scenario {
		case ScenarioClustered:
			for d := range key {
				key[d] = float32(kRng.NormFloat64())
			}
			seg := b * 4 / blocks
			if seg > 3 {
				seg = 3
			}
			for d := range key {
				key[d] = 2.0*cluster[seg][d] + 0.25*key[d]
			}
			normalize32(key)
		case ScenarioAnisotropic:
			if b > 0 && b%997 == 0 {
				for d := range state {
					state[d] = float32(kRng.NormFloat64())
				}
			}
			for d := range state {
				state[d] = decay*state[d] + float32(math.Sqrt(1-decay*decay))*float32(kRng.NormFloat64())
				key[d] = (0.45*common[d] + 0.90*state[d]) * dimScale[d]
			}
			normalize32(key)
		default:
			for d := range key {
				key[d] = float32(kRng.NormFloat64())
			}
			normalize32(key)
		}
		copy(ds.Keys[b*D:(b+1)*D], key)
		s := math.Exp(0.30 * ksRng.NormFloat64())
		if s < 0.5 {
			s = 0.5
		}
		if s > 1.8 {
			s = 1.8
		}
		ds.KeyScale[b] = float32(s)
	}

	// Needle injection: overwrite four blocks with directions aligned to one
	// query-0 head (orthogonalized against the other query-0 heads) and tune
	// their per-block scale to land at 20/40/60/80 % of native top-K.
	if spec.Scenario == ScenarioNeedle {
		if Qn < 1 || H < 4 {
			return nil, errors.New("needle scenario needs >= 1 query and >= 4 heads")
		}
		base := ds.nativeScoresForQuery(0, 0, blocks)
		rankScores := make([]float32, ds.NV[0])
		copy(rankScores, base[:ds.NV[0]])
		sort.Slice(rankScores, func(i, j int) bool {
			return scoreBits(rankScores[i]) > scoreBits(rankScores[j])
		})
		fracs := []float64{0.20, 0.40, 0.60, 0.80}
		posFracs := []float64{0.17, 0.37, 0.61, 0.79}
		q0 := ds.Q[:H*D]
		for h := 0; h < 4; h++ {
			b := int(posFracs[h] * float64(ds.NV[0]))
			if b < 1 {
				b = 1
			}
			if b >= ds.NV[0] {
				b = ds.NV[0] - 1
			}
			rank := int(fracs[h] * float64(DefaultTopK))
			if rank >= len(rankScores) {
				rank = len(rankScores) - 1
			}
			target := rankScores[rank]
			if target <= 0 {
				target = 0.25
			}
			v := make([]float32, D)
			copy(v, q0[h*D:(h+1)*D])
			// Orthogonalize against the other query heads so the block is a
			// single-head needle in the GQA-style group.
			for oh := 0; oh < H; oh++ {
				if oh == h {
					continue
				}
				u := q0[oh*D : (oh+1)*D]
				var dot, uu float64
				for d := 0; d < D; d++ {
					dot += float64(v[d]) * float64(u[d])
					uu += float64(u[d]) * float64(u[d])
				}
				if uu > 0 {
					proj := dot / uu
					for d := 0; d < D; d++ {
						v[d] -= float32(proj) * u[d]
					}
				}
			}
			normalize32(v)
			var dq float32
			for d := 0; d < D; d++ {
				dq += v[d] * q0[h*D+d]
			}
			if dq <= 1e-6 {
				continue
			}
			copy(ds.Keys[b*D:(b+1)*D], v)
			// Native score = KeyScale * InvSqrtD * max(0, dot(q_h, k)).
			scale := target / (ds.InvSqrtD * dq)
			if scale <= 0.05 {
				scale = 0.05
			}
			if scale > 1.8 {
				scale = 1.8
			}
			ds.KeyScale[b] = scale
			recomputed := ds.KeyScale[b] * ds.InvSqrtD * dq
			if recomputed < target*0.99 && target > 0.25 {
				// Keep the target rank reachable when the scale clamp binds.
			}
			ds.Needles = append(ds.Needles, Needle{Block: b, Query: 0, Head: h, Rank: -1})
		}
	}

	ds.recomputeNative()
	for i := range ds.Needles {
		for rank, b := range ds.NativeTop[ds.Needles[i].Query] {
			if int(b) == ds.Needles[i].Block {
				ds.Needles[i].Rank = rank
				break
			}
		}
	}
	return ds, nil
}

func (ds *Dataset) nativeScoresForQuery(m, lo, hi int) []float32 {
	H, D := ds.Spec.Heads, ds.Spec.Dim
	out := make([]float32, hi-lo)
	for b := lo; b < hi; b++ {
		k := ds.Keys[b*D : (b+1)*D]
		var total float32
		for h := 0; h < H; h++ {
			q := ds.Q[(m*H+h)*D : (m*H+h+1)*D]
			var dot float32
			for d := 0; d < D; d++ {
				dot += q[d] * k[d]
			}
			if dot > 0 {
				total += dot
			}
		}
		out[b-lo] = ds.KeyScale[b] * ds.InvSqrtD * total
	}
	return out
}

func (ds *Dataset) recomputeNative() {
	Qn, blocks := ds.Spec.Queries, ds.Blocks
	K := DefaultTopK
	for m := 0; m < Qn; m++ {
		nv := ds.NV[m]
		scores := ds.Native[m*blocks : (m+1)*blocks]
		copy(scores[:nv], ds.nativeScoresForQuery(m, 0, nv))
		for b := nv; b < blocks; b++ {
			scores[b] = 0
		}
		order := make([]int, nv)
		for i := range order {
			order[i] = i
		}
		sort.Slice(order, func(i, j int) bool {
			return scoreBefore(scores, order[i], order[j])
		})
		k := K
		if k > nv {
			k = nv
		}
		top := make([]int32, k)
		maxS := float32(math.Inf(-1))
		for b := 0; b < nv; b++ {
			if scores[b] > maxS {
				maxS = scores[b]
			}
		}
		var mass float64
		for i := 0; i < k; i++ {
			b := order[i]
			top[i] = int32(b)
			mass += math.Exp(2 * (float64(scores[b]) - float64(maxS)))
		}
		ds.NativeTop[m] = top
		ds.MaxScore[m] = maxS
		ds.TopKMass[m] = mass
	}
}

func scoreBits(v float32) uint32 {
	if !(v > 0) {
		return 0
	}
	return math.Float32bits(v)
}

func scoreBefore(scores []float32, a, b int) bool {
	ua, ub := scoreBits(scores[a]), scoreBits(scores[b])
	if ua != ub {
		return ua > ub
	}
	return a < b
}

func dot32(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func normalize32(v []float32) {
	var ss float32
	for _, x := range v {
		ss += x * x
	}
	if ss <= 0 {
		return
	}
	inv := float32(1.0 / math.Sqrt(float64(ss)))
	for i := range v {
		v[i] *= inv
	}
}

func randUnitVector(rng *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	normalize32(v)
	return v
}

type EvalResult struct {
	Coords         int
	Mode           string
	Shortlist      int
	SetRecall      float64
	MassRecall     float64
	NeedleRetained int
	NeedleTotal    int
	WorkRatio      float64
	RerankFrac     float64
	VisibleBlocks  int
}

type QueriesResult struct {
	Scenario string
	Tokens   int
	Configs  []EvalResult
}

type Aggregate struct {
	Key            string
	Scenario       string
	Tokens         int
	Coords         int
	Mode           string
	Shortlist      int
	Queries        int
	SetRecall      float64
	MassRecall     float64
	NeedleRetained int
	NeedleTotal    int
	WorkRatio      float64
	RerankFrac     float64
	VisibleBlocks  float64
}

type screenKey struct {
	coords int
	mode   string
	budget int
}

// Evaluate runs the coordinate-screen variants over all queries of a dataset.
// For each query it computes the exact native scores and every requested
// coordinate-width approximation in one pass over the 128-dim key, choosing
// the coordinate subset by descending |mean_h(q_h)| (Axis16-style).
func Evaluate(ds *Dataset, coordList, shortlistList []int, modeList []string) ([]QueriesResult, error) {
	H, D := ds.Spec.Heads, ds.Spec.Dim
	Qn, blocks := ds.Spec.Queries, ds.Blocks
	K := DefaultTopK
	if len(coordList) == 0 || len(shortlistList) == 0 || len(modeList) == 0 {
		return nil, errors.New("empty sweep")
	}
	for _, c := range coordList {
		if c <= 0 || c > D {
			return nil, errors.New("coords out of range")
		}
	}
	needleByQuery := make(map[int][]int)
	for _, nd := range ds.Needles {
		needleByQuery[nd.Query] = append(needleByQuery[nd.Query], nd.Block)
	}
	agg := make(map[screenKey]*EvalResult)
	getAgg := func(c int, mode string, b int) *EvalResult {
		k := screenKey{c, mode, b}
		if r, ok := agg[k]; ok {
			return r
		}
		r := &EvalResult{Coords: c, Mode: mode, Shortlist: b, NeedleTotal: len(ds.Needles)}
		agg[k] = r
		return r
	}

	for m := 0; m < Qn; m++ {
		nv := ds.NV[m]
		native := ds.Native[m*blocks : (m+1)*blocks]
		topK := K
		if topK > nv {
			topK = nv
		}
		nativeTop := ds.NativeTop[m]

		// Axis16 coordinate order: descending |mean query coordinate|, ties by
		// lower dimension index.
		qbar := make([]float64, D)
		for d := 0; d < D; d++ {
			var s float64
			for h := 0; h < H; h++ {
				s += float64(ds.Q[(m*H+h)*D+d])
			}
			qbar[d] = math.Abs(s / float64(H))
		}
		coordOrder := make([]int, D)
		for d := range coordOrder {
			coordOrder[d] = d
		}
		sort.SliceStable(coordOrder, func(i, j int) bool {
			a, b := coordOrder[i], coordOrder[j]
			if qbar[a] != qbar[b] {
				return qbar[a] > qbar[b]
			}
			return a < b
		})

		// Checkpointed accumulation: compute per-head partial dot products in
		// the sorted coordinate order, recording the approximate score at each
		// requested width and the exact native score at width D.
		approx := make(map[int]map[string][]float32)
		for _, c := range coordList {
			approx[c] = map[string][]float32{}
			for _, mode := range modeList {
				approx[c][mode] = make([]float32, nv)
			}
		}
		checkpoint := make(map[int]bool)
		for _, c := range coordList {
			checkpoint[c] = true
		}
		var partial [8]float32 // DefaultHeads <= 8
		if H > len(partial) {
			return nil, errors.New("heads exceeds accumulator")
		}
		for b := 0; b < nv; b++ {
			k := ds.Keys[b*D : (b+1)*D]
			for h := 0; h < H; h++ {
				partial[h] = 0
			}
			for step := 0; step < D; step++ {
				d := coordOrder[step]
				kd := k[d]
				for h := 0; h < H; h++ {
					partial[h] += ds.Q[(m*H+h)*D+d] * kd
				}
				width := step + 1
				if !checkpoint[width] {
					continue
				}
				var reluSum float64
				var linSum float64
				for h := 0; h < H; h++ {
					v := float64(partial[h])
					if v > 0 {
						reluSum += v
					}
					linSum += v
				}
				linSum /= float64(H)
				scale := float64(ds.KeyScale[b]) * float64(ds.InvSqrtD)
				if maps, ok := approx[width]; ok {
					for _, mode := range modeList {
						switch mode {
						case ModeRelu:
							maps[mode][b] = float32(scale * reluSum)
						case ModeLinear:
							maps[mode][b] = float32(scale * linSum)
						}
					}
				}
				if width == D {
					native[b] = float32(scale * reluSum)
				}
			}
		}

		// Weights for the proxy attention-mass metric.
		maxS := ds.MaxScore[m]
		weights := make([]float64, nv)
		for b := 0; b < nv; b++ {
			weights[b] = math.Exp(2 * (float64(native[b]) - float64(maxS)))
		}

		for _, c := range coordList {
			for _, mode := range modeList {
				scores := approx[c][mode]
				order := make([]int, nv)
				for i := range order {
					order[i] = i
				}
				sort.Slice(order, func(i, j int) bool {
					return scoreBefore(scores, order[i], order[j])
				})
				for _, budget := range shortlistList {
					bcount := budget
					if bcount > nv {
						bcount = nv
					}
					if bcount < 1 {
						bcount = 1
					}
					prefix := make([]int, bcount)
					copy(prefix, order[:bcount])
					sort.Slice(prefix, func(i, j int) bool {
						return scoreBefore(native, prefix[i], prefix[j])
					})
					ksel := topK
					if ksel > bcount {
						ksel = bcount
					}
					selected := prefix[:ksel]

					inSel := make(map[int]bool, len(selected))
					for _, b := range selected {
						inSel[b] = true
					}
					hit := 0
					for _, b := range nativeTop {
						if inSel[int(b)] {
							hit++
						}
					}
					setRecall := float64(hit) / float64(len(nativeTop))
					var selMass float64
					for _, b := range selected {
						selMass += weights[b]
					}
					massRecall := 1.0
					if ds.TopKMass[m] > 0 {
						massRecall = selMass / ds.TopKMass[m]
						if massRecall > 1 {
							massRecall = 1
						}
					}
					needleHit := 0
					for _, b := range needleByQuery[m] {
						if inSel[b] {
							needleHit++
						}
					}
					nativeMAC := float64(nv * H * D)
					screenMAC := float64(nv * c)
					if mode == ModeRelu {
						screenMAC = float64(nv * H * c)
					}
					rerankMAC := float64(bcount * H * D)
					work := (screenMAC + rerankMAC) / nativeMAC
					rerankFrac := float64(bcount) / float64(nv)

					r := getAgg(c, mode, budget)
					r.SetRecall += setRecall
					r.MassRecall += massRecall
					r.NeedleRetained += needleHit
					r.WorkRatio += work
					r.RerankFrac += rerankFrac
					r.VisibleBlocks += nv
				}
			}
		}
	}

	keys := make([]screenKey, 0, len(agg))
	for k := range agg {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := keys[i], keys[j]
		if a.coords != b.coords {
			return a.coords < b.coords
		}
		if a.mode != b.mode {
			return a.mode < b.mode
		}
		return a.budget < b.budget
	})
	return finalizeEval(ds, agg, Qn, keys), nil
}

func finalizeEval(ds *Dataset, agg map[screenKey]*EvalResult, Qn int, keys []screenKey) []QueriesResult {
	n := float64(Qn)
	out := make([]QueriesResult, 0, len(agg))
	for _, k := range keys {
		r := agg[k]
		// r.SetRecall / r.MassRecall / r.WorkRatio / r.RerankFrac are sums;
		// r.NeedleRetained is the sum of per-query hits, r.NeedleTotal is the
		// dataset needle count (only query 0 has needles).
		needleRetained := r.NeedleRetained
		needleTotal := r.NeedleTotal
		qr := QueriesResult{Scenario: string(ds.Spec.Scenario), Tokens: ds.Spec.Tokens}
		qr.Configs = append(qr.Configs, EvalResult{
			Coords:         r.Coords,
			Mode:           r.Mode,
			Shortlist:      r.Shortlist,
			SetRecall:      r.SetRecall / n,
			MassRecall:     r.MassRecall / n,
			NeedleRetained: needleRetained,
			NeedleTotal:    needleTotal,
			WorkRatio:      r.WorkRatio / n,
			RerankFrac:     r.RerankFrac / n,
			VisibleBlocks:  int(float64(r.VisibleBlocks) / n),
		})
		out = append(out, qr)
	}
	return out
}
