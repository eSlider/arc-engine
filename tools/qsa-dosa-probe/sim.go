package main

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// QSA indexer geometry matching the public Qwen4 sparse indexer kernels:
// 4 query heads x 128 dims, ReLU gates, unit head weights, 1/sqrt(128) scale,
// and a non-negative per-block pooled-key scale (E4M3 pool) or 1 (F16 pool).
// Public Qwen4 defaults are indexer_top_k=2048 tokens and kpool=4, so native
// selection picks n_top_pool = 2048 / 4 = 512 pooled blocks.
const (
	DefaultDim      = 128
	DefaultHeads    = 4
	DefaultKpool    = 4
	DefaultTopKToks = 2048
	DefaultTopK     = DefaultTopKToks / DefaultKpool // 512 blocks
)

type Scenario string

const (
	ScenarioGaussian  Scenario = "gaussian"
	ScenarioClustered Scenario = "clustered"
	ScenarioNeedle    Scenario = "needle"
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
	Rank  int // native rank, 0-based
}

type Dataset struct {
	Spec          DatasetSpec
	Blocks        int
	NV            []int // visible complete blocks per query
	KeyScale      []float32
	Q             [][][]float32 // [queries][heads][dim]
	Dots          [][][]float32 // [queries][heads][blocks]
	Native        [][]float32   // [queries][blocks]
	NativeTop     [][]int32     // native QSA top-K blocks per query
	TopKMass      []float64     // sum of proxy attention weights over NativeTop
	MaxScore      []float32
	Needles       []Needle
	InvSqrtD      float32
	ProxyMassBeta float64
}

type FoldConfig struct {
	GroupSize         int
	GlobalRows        int // rows per group using a global predictor; the rest use local
	LocalSegments     int
	GlobalProbes      int
	LocalProbesPerSeg int
	TopFraction       float64
	CutoffSamples     int
	TargetProposals   int
	CapProposals      int
	Seeds             int
	NoShare           bool
	UniformFold       bool // weaker baseline: linear p_h=1 predictor, no probes
}

func DefaultFoldConfig() FoldConfig {
	return FoldConfig{
		GroupSize:         4,
		GlobalRows:        2,
		LocalSegments:     4,
		GlobalProbes:      512,
		LocalProbesPerSeg: 512,
		TopFraction:       0.02,
		CutoffSamples:     4096,
		TargetProposals:   8192,
		CapProposals:      16384,
		Seeds:             3072,
	}
}

type EvalResult struct {
	SetRecall       float64
	MassRecall      float64
	NeedleRetained  int
	NeedleNative    int
	NativeOps       float64
	ScanOps         float64
	ProbeOps        float64
	CutoffOps       float64
	SeedOps         float64
	RerankOps       float64
	DoSAOps         float64
	WorkRatio       float64 // DoSAOps / NativeOps (score MACs)
	AvgCandidates   float64
	AvgProposals    float64
	GatherSavings   float64 // 1 - unique/sum candidate gathers over groups
	NativeBlocks    float64 // sum of visible blocks per query
	NativeScored    float64 // probes + seeds + candidates scored with all heads
	ScoredBlockFrac float64 // NativeScored / NativeBlocks
	ProbeBlockFrac  float64 // (probes+seeds) / NativeBlocks
	RerankBlockFrac float64 // candidates / NativeBlocks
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
	if spec.Queries <= 0 || spec.Heads <= 0 || spec.Dim <= 0 {
		return nil, errors.New("invalid geometry")
	}
	if spec.Scenario == "" {
		spec.Scenario = ScenarioGaussian
	}
	blocks := spec.Tokens / spec.Kpool
	ds := &Dataset{
		Spec:          spec,
		Blocks:        blocks,
		NV:            make([]int, spec.Queries),
		KeyScale:      make([]float32, blocks),
		Q:             make([][][]float32, spec.Queries),
		Dots:          make([][][]float32, spec.Queries),
		Native:        make([][]float32, spec.Queries),
		NativeTop:     make([][]int32, spec.Queries),
		MaxScore:      make([]float32, spec.Queries),
		TopKMass:      make([]float64, spec.Queries),
		InvSqrtD:      float32(1.0 / math.Sqrt(float64(spec.Dim))),
		ProxyMassBeta: 2.0,
	}
	// Adjacent queries sit at the end of the simulated prompt (causal visibility);
	// the last rows can miss up to kpool-1 tokens of the newest block.
	for m := 0; m < spec.Queries; m++ {
		pos := spec.Tokens - spec.Queries + m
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

	// Four segment directions for the clustered scenario.
	var cluster [4][]float32
	if spec.Scenario == ScenarioClustered {
		for s := range cluster {
			v := randUnitVector(kRng, spec.Dim)
			cluster[s] = v
		}
	}

	for m := 0; m < spec.Queries; m++ {
		ds.Q[m] = make([][]float32, spec.Heads)
		for h := 0; h < spec.Heads; h++ {
			q := make([]float32, spec.Dim)
			for d := range q {
				q[d] = float32(qRng.NormFloat64())
			}
			if spec.Scenario == ScenarioClustered {
				seg := (h + m) % 4
				for d := range q {
					q[d] = 2.0*cluster[seg][d] + 0.25*q[d]
				}
			}
			ds.Q[m][h] = q
		}
	}

	ksRng := rand.New(rand.NewSource(int64(spec.Seed) ^ 0x1234abcd))
	key := make([]float32, spec.Dim)
	for b := 0; b < blocks; b++ {
		for d := range key {
			key[d] = float32(kRng.NormFloat64())
		}
		normalize32(key)
		if spec.Scenario == ScenarioClustered {
			seg := b * 4 / blocks
			if seg > 3 {
				seg = 3
			}
			for d := range key {
				key[d] = 2.0*cluster[seg][d] + 0.25*key[d]
			}
			normalize32(key)
		}
		// E4M3-like non-negative per-block row scale.
		s := math.Exp(0.30 * ksRng.NormFloat64())
		if s < 0.5 {
			s = 0.5
		}
		if s > 1.8 {
			s = 1.8
		}
		ds.KeyScale[b] = float32(s)
		for m := 0; m < spec.Queries; m++ {
			if ds.Dots[m] == nil {
				ds.Dots[m] = make([][]float32, spec.Heads)
				for h := 0; h < spec.Heads; h++ {
					ds.Dots[m][h] = make([]float32, blocks)
				}
				ds.Native[m] = make([]float32, blocks)
			}
			for h := 0; h < spec.Heads; h++ {
				ds.Dots[m][h][b] = dot32(ds.Q[m][h], key)
			}
		}
	}

	// Native scores and proxy attention weights.
	for m := 0; m < spec.Queries; m++ {
		ds.recomputeNativeRow(m, 0, blocks)
	}

	if spec.Scenario == ScenarioNeedle {
		// Inject four needles for query 0, one per head, sized to land inside the
		// native top-K at 20/40/60/80 % of K. The base score distribution is
		// measured first so the needle strength is well-defined rather than tuned.
		if spec.Queries < 1 || spec.Heads < 4 {
			return nil, errors.New("needle scenario needs >= 1 query and >= 4 heads")
		}
		baseScores := append([]float32(nil), ds.Native[0][:ds.NV[0]]...)
		sort.Slice(baseScores, func(i, j int) bool {
			return scoreBits(baseScores[i]) > scoreBits(baseScores[j])
		})
		topK := DefaultTopK
		if topK > ds.NV[0]-8 {
			topK = ds.NV[0] - 8
		}
		if topK < 8 {
			topK = ds.NV[0] / 2
		}
		fracs := []float64{0.20, 0.40, 0.60, 0.80}
		posFracs := []float64{0.17, 0.37, 0.61, 0.79}
		for h := 0; h < 4; h++ {
			b := int(posFracs[h] * float64(ds.NV[0]))
			if b < 1 {
				b = 1
			}
			if b >= ds.NV[0] {
				b = ds.NV[0] - 1
			}
			rank := int(fracs[h] * float64(topK))
			if rank >= len(baseScores) {
				rank = len(baseScores) - 1
			}
			target := baseScores[rank]
			sumOther := float32(0)
			for oh := 0; oh < spec.Heads; oh++ {
				if oh == h {
					continue
				}
				if ds.Dots[0][oh][b] > 0 {
					sumOther += ds.Dots[0][oh][b]
				}
			}
			ks := ds.KeyScale[b]
			if ks <= 0 {
				ks = 1
			}
			needDot := target/(ks*ds.InvSqrtD) - sumOther
			if needDot < 0.05 {
				needDot = 0.05
			}
			ds.Dots[0][h][b] = needDot
			ds.Native[0][b] = ks * ds.InvSqrtD * (needDot + sumOther)
			ds.Needles = append(ds.Needles, Needle{Block: b, Query: 0, Head: h, Rank: -1})
		}
	}

	// Native top-K, max score and proxy top-K attention mass per query.
	for m := 0; m < spec.Queries; m++ {
		nv := ds.NV[m]
		order := make([]int32, nv)
		for i := range order {
			order[i] = int32(i)
		}
		sort.Slice(order, func(i, j int) bool {
			return scoreBefore(ds.Native[m], int(order[i]), int(order[j]))
		})
		k := DefaultTopK
		if k > nv {
			k = nv
		}
		ds.NativeTop[m] = order[:k]
		maxS := float32(math.Inf(-1))
		for b := 0; b < nv; b++ {
			if ds.Native[m][b] > maxS {
				maxS = ds.Native[m][b]
			}
		}
		ds.MaxScore[m] = maxS
		var mass float64
		for _, b := range ds.NativeTop[m] {
			mass += math.Exp(ds.ProxyMassBeta * (float64(ds.Native[m][b]) - float64(maxS)))
		}
		ds.TopKMass[m] = mass
	}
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

func (ds *Dataset) recomputeNativeRow(m, lo, hi int) {
	D := ds.Spec.Dim
	H := ds.Spec.Heads
	scale := float32(1.0 / math.Sqrt(float64(D)))
	_ = scale
	for b := lo; b < hi; b++ {
		var total float32
		for h := 0; h < H; h++ {
			if v := ds.Dots[m][h][b]; v > 0 {
				total += v
			}
		}
		ds.Native[m][b] = ds.KeyScale[b] * ds.InvSqrtD * total
	}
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

// scoreBits matches b70::qsa_score_bits: non-positive values rank as 0u.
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

type regionFold struct {
	segments int
	coeff    [][4]float32
	bounds   []int // len segments+1, relative to visible blocks [0,nv]
	nv       int
}

func (rf *regionFold) coeffAt(b int) [4]float32 {
	if rf.segments <= 1 {
		return rf.coeff[0]
	}
	seg := b * rf.segments / rf.nv
	if seg < 0 {
		seg = 0
	}
	if seg >= rf.segments {
		seg = rf.segments - 1
	}
	return rf.coeff[seg]
}

func (ds *Dataset) foldRegion(m int, cfg FoldConfig) regionFold {
	nv := ds.NV[m]
	H := ds.Spec.Heads
	if H != 4 {
		// Generalize only the first four slots; the QSA probe targets H=4.
		panic("foldRegion: only 4 heads supported")
	}
	rf := regionFold{nv: nv}
	if cfg.UniformFold {
		rf.segments = 1
		rf.bounds = []int{0, nv}
		rf.coeff = [][4]float32{{1, 1, 1, 1}}
		return rf
	}
	rowInGroup := m % cfg.GroupSize
	global := cfg.GroupSize <= 1 || rowInGroup < cfg.GlobalRows
	if global {
		rf.segments = 1
		rf.bounds = []int{0, nv}
		rf.coeff = make([][4]float32, 1)
		probes := evenlySpaced(nv, cfg.GlobalProbes)
		rf.coeff[0] = ds.fitProbes(m, probes, cfg.TopFraction)
		return rf
	}
	L := cfg.LocalSegments
	if L < 1 {
		L = 1
	}
	rf.segments = L
	rf.bounds = make([]int, L+1)
	for s := 0; s <= L; s++ {
		rf.bounds[s] = int(int64(s) * int64(nv) / int64(L))
	}
	rf.coeff = make([][4]float32, L)
	// Paper Appendix A: 4 segments x 512 strata, one key per stratum,
	// u_j from a uniform 32-bit stream with seed 2027.
	totalStrata := L * cfg.LocalProbesPerSeg
	if totalStrata <= 0 {
		totalStrata = 1
	}
	perSeg := cfg.LocalProbesPerSeg
	segProbes := make([][]int, L)
	var state uint32 = 2027
	for j := 0; j < totalStrata; j++ {
		state = state*1664525 + 1013904223
		u := state
		lj := int(int64(j) * int64(nv) / int64(totalStrata))
		lj1 := int(int64(j+1) * int64(nv) / int64(totalStrata))
		pos := lj
		if lj1 > lj {
			pos = lj + int(int64(u)*int64(lj1-lj)>>32)
		}
		if pos >= nv {
			pos = nv - 1
		}
		seg := j / perSeg
		if seg >= L {
			seg = L - 1
		}
		segProbes[seg] = append(segProbes[seg], pos)
	}
	for s := 0; s < L; s++ {
		if len(segProbes[s]) == 0 {
			for h := 0; h < 4; h++ {
				rf.coeff[s][h] = 1.0
			}
			continue
		}
		rf.coeff[s] = ds.fitProbes(m, segProbes[s], cfg.TopFraction)
	}
	return rf
}

func evenlySpaced(n, count int) []int {
	if n <= 0 || count <= 0 {
		return nil
	}
	if count >= n {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	if count == 1 {
		return []int{0}
	}
	out := make([]int, count)
	for j := 0; j < count; j++ {
		out[j] = int(int64(j) * int64(n-1) / int64(count-1))
	}
	return out
}

func (ds *Dataset) fitProbes(m int, probes []int, topFrac float64) [4]float32 {
	var out [4]float32
	if len(probes) == 0 {
		for h := range out {
			out[h] = 1.0
		}
		return out
	}
	type ps struct {
		block int
		score float32
	}
	arr := make([]ps, 0, len(probes))
	for _, b := range probes {
		if b < 0 || b >= ds.NV[m] {
			continue
		}
		arr = append(arr, ps{b, ds.Native[m][b]})
	}
	if len(arr) == 0 {
		for h := range out {
			out[h] = 1.0
		}
		return out
	}
	sort.Slice(arr, func(i, j int) bool {
		if scoreBits(arr[i].score) != scoreBits(arr[j].score) {
			return scoreBits(arr[i].score) > scoreBits(arr[j].score)
		}
		return arr[i].block < arr[j].block
	})
	cnt := int(math.Ceil(topFrac * float64(len(arr))))
	if cnt < 1 {
		cnt = 1
	}
	if cnt > len(arr) {
		cnt = len(arr)
	}
	thresh := arr[cnt-1].score
	selected := 0
	var active [4]int
	for _, p := range arr {
		include := false
		if selected < cnt {
			include = true
		} else if p.score == thresh {
			include = true // ties at the tail threshold
		}
		if !include {
			continue
		}
		selected++
		for h := 0; h < 4; h++ {
			if ds.Dots[m][h][p.block] > 0 {
				active[h]++
			}
		}
	}
	for h := 0; h < 4; h++ {
		out[h] = float32(active[h]) / float32(selected)
	}
	return out
}

func (ds *Dataset) proxyScore(m, b int, rf *regionFold) float32 {
	c := rf.coeffAt(b)
	return ds.KeyScale[b] * ds.InvSqrtD *
		(c[0]*ds.Dots[m][0][b] + c[1]*ds.Dots[m][1][b] +
			c[2]*ds.Dots[m][2][b] + c[3]*ds.Dots[m][3][b])
}

func (ds *Dataset) proposalCutoff(m int, rf *regionFold, target, samples int) float32 {
	nv := ds.NV[m]
	if nv <= 0 {
		return 0
	}
	idx := evenlySpaced(nv, samples)
	vals := make([]float32, len(idx))
	for i, b := range idx {
		vals[i] = ds.proxyScore(m, b, rf)
	}
	sort.Slice(vals, func(i, j int) bool {
		return scoreBits(vals[i]) > scoreBits(vals[j])
	})
	rank := float64(target) * float64(len(vals)) / float64(nv)
	ri := int(math.Ceil(rank)) - 1
	if ri < 0 {
		ri = 0
	}
	if ri >= len(vals) {
		ri = len(vals) - 1
	}
	return vals[ri]
}

func (ds *Dataset) proposals(m int, rf *regionFold, cfg FoldConfig, seedMask []bool) []int32 {
	nv := ds.NV[m]
	thresh := ds.proposalCutoff(m, rf, cfg.TargetProposals, cfg.CutoffSamples)
	props := make([]int, 0, cfg.TargetProposals+16)
	for b := 0; b < nv; b++ {
		if seedMask != nil && b < len(seedMask) && seedMask[b] {
			continue
		}
		if ds.proxyScore(m, b, rf) >= thresh {
			props = append(props, b)
		}
	}
	props = capProposalList(props, cfg.CapProposals)
	out := make([]int32, len(props))
	for i, b := range props {
		out[i] = int32(b)
	}
	return out
}

// capProposalList applies Algorithm 1's regular-interval cap (paper eq. 10):
// keep proposal j iff floor((j+1)C/P) > floor(jC/P).
func capProposalList(props []int, capN int) []int {
	if capN <= 0 || len(props) <= capN {
		return props
	}
	out := make([]int, 0, capN)
	P := len(props)
	for j, b := range props {
		if int64((j+1)*capN)/int64(P) > int64(j*capN)/int64(P) {
			out = append(out, b)
		}
	}
	return out
}

// sharedCandidates builds eq. (6) in ascending block order: own proposals plus
// neighbor proposals that lie in the common visible prefix V.
func sharedCandidates(own []bool, commonCount []uint8, nv, minNV int, share bool) []int32 {
	out := make([]int32, 0, nv)
	if !share || len(commonCount) == 0 {
		for b := 0; b < nv; b++ {
			if b < len(own) && own[b] {
				out = append(out, int32(b))
			}
		}
		return out
	}
	for b := 0; b < nv; b++ {
		if b < len(own) && own[b] {
			out = append(out, int32(b))
		} else if b < minNV && commonCount[b] > 0 {
			out = append(out, int32(b))
		}
	}
	return out
}

func (ds *Dataset) seedBlocks(minNV int, seeds int) []int32 {
	if seeds <= 0 || minNV <= 0 {
		return nil
	}
	if seeds > minNV {
		seeds = minNV
	}
	out := make([]int32, seeds)
	for j := 0; j < seeds; j++ {
		out[j] = int32(int64(j) * int64(minNV) / int64(seeds))
	}
	return out
}

func Evaluate(ds *Dataset, cfg FoldConfig) (EvalResult, error) {
	if cfg.GroupSize <= 0 {
		cfg.GroupSize = 4
	}
	if cfg.LocalSegments <= 0 {
		cfg.LocalSegments = 1
	}
	if cfg.TargetProposals <= 0 {
		return EvalResult{}, errors.New("target proposals must be positive")
	}
	M := ds.Spec.Queries
	H := ds.Spec.Heads
	D := ds.Spec.Dim
	res := EvalResult{}
	if M%cfg.GroupSize != 0 {
		return res, fmt.Errorf("queries %d not divisible by group size %d", M, cfg.GroupSize)
	}

	var sumRecall, sumMass float64
	var sumCandidates, sumProposals float64
	var uniqueCands, candEvals int64
	for _, n := range ds.NV {
		res.NativeBlocks += float64(n)
	}

	for g := 0; g < M; g += cfg.GroupSize {
		m0 := g
		m1 := g + cfg.GroupSize
		minNV := ds.NV[m0]
		for m := m0 + 1; m < m1; m++ {
			if ds.NV[m] < minNV {
				minNV = ds.NV[m]
			}
		}
		seeds := ds.seedBlocks(minNV, cfg.Seeds)
		var seedMask []bool
		if len(seeds) > 0 {
			seedMask = make([]bool, minNV)
			for _, b := range seeds {
				seedMask[b] = true
			}
		}
		// Common-prefix proposal counts for sharing (eq. 6).
		var commonCount []uint8
		if !cfg.NoShare && cfg.GroupSize > 1 {
			commonCount = make([]uint8, minNV)
		}
		folds := make([]regionFold, cfg.GroupSize)
		props := make([][]int32, cfg.GroupSize)
		for i := 0; i < cfg.GroupSize; i++ {
			m := m0 + i
			folds[i] = ds.foldRegion(m, cfg)
			props[i] = ds.proposals(m, &folds[i], cfg, seedMask)
			sumProposals += float64(len(props[i]))
			res.ScanOps += float64(ds.NV[m] * D)
			// Probe scoring with all heads.
			rowInGroup := m % cfg.GroupSize
			global := cfg.GroupSize <= 1 || rowInGroup < cfg.GlobalRows
			var probeCount int
			if cfg.UniformFold {
				probeCount = 0
			} else if global {
				probeCount = len(evenlySpaced(ds.NV[m], cfg.GlobalProbes))
			} else {
				probeCount = cfg.LocalSegments * cfg.LocalProbesPerSeg
				if probeCount > ds.NV[m] {
					probeCount = ds.NV[m]
				}
			}
			res.ProbeOps += float64(probeCount * H * D)
			samples := cfg.CutoffSamples
			if samples > ds.NV[m] {
				samples = ds.NV[m]
			}
			res.CutoffOps += float64(samples * D)
			res.SeedOps += float64(len(seeds) * H * D)
			if !cfg.NoShare && cfg.GroupSize > 1 {
				for _, b := range props[i] {
					if int(b) < minNV {
						commonCount[b]++
					}
				}
			}
		}
		// Rerank candidates per query; proposals can be shared only in the
		// common visible prefix V.
		var unionSet []bool
		if !cfg.NoShare && cfg.GroupSize > 1 {
			unionSet = make([]bool, ds.NV[m1-1])
		}
		for i := 0; i < cfg.GroupSize; i++ {
			m := m0 + i
			nv := ds.NV[m]
			own := make([]bool, nv)
			for _, b := range props[i] {
				own[b] = true
			}
			// Keep proposal scan order: own proposals plus neighbor proposals in V.
			cand := sharedCandidates(own, commonCount, nv, minNV, !cfg.NoShare && cfg.GroupSize > 1)
			// Does this candidate come from a neighbor only? For gather union we
			// count the union of C_r over the group.
			if unionSet != nil {
				for _, b := range cand {
					if int(b) < len(unionSet) {
						unionSet[b] = true
					}
				}
			}
			candEvals += int64(len(cand))
			sumCandidates += float64(len(cand))
			res.RerankOps += float64(len(cand) * H * D)
			res.NativeScored += float64(len(cand))
			// Probe + seed block counts are added once per row below.

			// Final top-K over seeds union candidates (eq. 7; write filtering by
			// tau does not change the selected set).
			total := len(seeds) + len(cand)
			pool := make([]int32, 0, total)
			pool = append(pool, seeds...)
			pool = append(pool, cand...)
			sort.Slice(pool, func(a, b int) bool {
				return scoreBefore(ds.Native[m], int(pool[a]), int(pool[b]))
			})
			k := DefaultTopK
			if k > len(pool) {
				k = len(pool)
			}
			selected := pool[:k]
			inSel := make([]bool, nv)
			for _, b := range selected {
				inSel[b] = true
			}
			// Set recall.
			var hits int
			want := ds.NativeTop[m]
			for _, b := range want {
				if inSel[b] {
					hits++
				}
			}
			if len(want) > 0 {
				sumRecall += float64(hits) / float64(len(want))
			}
			// Proxy mass recall: softmax(native score) over visible blocks.
			var mass float64
			for _, b := range selected {
				mass += math.Exp(ds.ProxyMassBeta * (float64(ds.Native[m][b]) - float64(ds.MaxScore[m])))
			}
			if ds.TopKMass[m] > 0 {
				sumMass += mass / ds.TopKMass[m]
			}
			// Needle retention for this query.
			for _, nd := range ds.Needles {
				if nd.Query != m {
					continue
				}
				if nd.Rank >= 0 && inSel[nd.Block] {
					res.NeedleRetained++
				}
			}
		}
		if unionSet != nil {
			var u int64
			for _, v := range unionSet {
				if v {
					u++
				}
			}
			uniqueCands += u
		} else {
			uniqueCands += candEvals
		}
		// Add probe+seed block counts to NativeScored for each row of the group.
		for i := 0; i < cfg.GroupSize; i++ {
			m := m0 + i
			rowInGroup := m % cfg.GroupSize
			global := cfg.GroupSize <= 1 || rowInGroup < cfg.GlobalRows
			var probeCount int
			if cfg.UniformFold {
				probeCount = 0
			} else if global {
				probeCount = len(evenlySpaced(ds.NV[m], cfg.GlobalProbes))
			} else {
				probeCount = cfg.LocalSegments * cfg.LocalProbesPerSeg
				if probeCount > ds.NV[m] {
					probeCount = ds.NV[m]
				}
			}
			res.NativeScored += float64(probeCount + len(seeds))
		}
	}

	for _, nd := range ds.Needles {
		if nd.Rank >= 0 {
			res.NeedleNative++
		}
	}
	res.SetRecall = sumRecall / float64(M)
	res.MassRecall = sumMass / float64(M)
	res.AvgCandidates = sumCandidates / float64(M)
	res.AvgProposals = sumProposals / float64(M)
	res.DoSAOps = res.ScanOps + res.ProbeOps + res.CutoffOps + res.SeedOps + res.RerankOps
	res.NativeOps = res.NativeBlocks * float64(H*D)
	if res.NativeOps > 0 {
		res.WorkRatio = res.DoSAOps / res.NativeOps
	}
	if candEvals > 0 {
		res.GatherSavings = 1.0 - float64(uniqueCands)/float64(candEvals)
	}
	if res.NativeBlocks > 0 {
		res.ScoredBlockFrac = res.NativeScored / res.NativeBlocks
		res.ProbeBlockFrac = (res.ProbeOps/(float64(H*D)) + res.SeedOps/float64(H*D)) / res.NativeBlocks
		res.RerankBlockFrac = (res.RerankOps / float64(H*D)) / res.NativeBlocks
	}
	return res, nil
}
