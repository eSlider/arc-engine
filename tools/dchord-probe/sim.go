package main

import (
	"crypto/md5"
	"encoding/hex"
	"fmt"
	"math/rand"
	"strings"
)

// TokenKind is the schema role of a serialized JSON token.
// KeyInjectable tokens are fixed by a fixed-order schema and can be
// inserted by a pair state machine (PSM) or overwritten in a token draft.
// KeyFree tokens are schema-valid keys whose position is chosen by the
// model (free key order / optional fields), so they are not injectable.
type TokenKind uint8

const (
	KeyInjectable TokenKind = iota
	KeyFree
	Value
)

type Token struct {
	Kind       TokenKind
	EndOfValue bool
}

type Workload struct {
	Name        string
	Description string
	FixedOrder  bool
	Tokens      []Token
}

// DrafterProfile is a deterministic, synthetic acceptance model. The default
// key/value match probabilities are calibrated to the public paper's DFlash
// numbers (tau=8.483 at W=16 and 51.75% of first rejections at schema-key
// positions for a 76.97% schema-key token mix). EndMatch is the paper's
// reported boundary accuracy (98.05%). This is a host model, not a Qwen4
// measurement.
type DrafterProfile struct {
	KeyMatch     float64
	ValueMatch   float64
	TrainedValue float64
	EndMatch     float64
	Predictions  int
	Trials       int
	Seed         int64
}

type Policy struct {
	Name string
	Mode string // token, keyfix, pair, pair-trained
}

type Result struct {
	Workload           string
	Policy             string
	Width              int
	Steps              int
	Tokens             int
	Tau                float64
	AcceptedDrafts     int
	DraftedTokens      int
	DraftAccept        float64
	VerifyRows         int
	VerifyRowsPerToken float64
	Predictions        int
	PredPerToken       float64
	FirstRejections    int
	KeyFirstRejections int
	KeyFirstShare      float64
	BreakevenRowCost   float64
	TokenMD5           string
	Applicable         bool
	Note               string
}

func clampProb(p float64) float64 {
	if p < 0 {
		return 0
	}
	if p > 1 {
		return 1
	}
	return p
}

func (p DrafterProfile) valueProb(mode string) float64 {
	switch mode {
	case "pair-trained":
		return clampProb(p.TrainedValue)
	default:
		return clampProb(p.ValueMatch)
	}
}

func defaultProfile() DrafterProfile {
	return DrafterProfile{
		KeyMatch:     0.9376,
		ValueMatch:   0.805,
		TrainedValue: 0.915,
		EndMatch:     0.9805,
		Predictions:  15,
		Trials:       200,
		Seed:         20261231,
	}
}

func makeWorkloads() []Workload {
	return []Workload{
		newShortFixed(),
		newAgentToolcall(true),
		newAgentToolcall(false),
	}
}

// short-fixed mirrors the paper's schema-determined tasks: a fixed field
// order with many short schema keys and 1-2 token values. Default structure
// fraction is ~77% (the paper's average non-value ratio is 76.97%).
func newShortFixed() Workload {
	var toks []Token
	const fields = 24
	for i := 0; i < fields; i++ {
		// {" + key name (2 tokens) + ":
		for j := 0; j < 4; j++ {
			toks = append(toks, Token{Kind: KeyInjectable})
		}
		valueLen := 1 + (i*7+2)%2 // 1 or 2 tokens, mean 1.5
		for j := 0; j < valueLen; j++ {
			toks = append(toks, Token{Kind: Value, EndOfValue: j == valueLen-1})
		}
		if i != fields-1 {
			toks = append(toks, Token{Kind: KeyInjectable}) // comma
		}
	}
	toks = append(toks, Token{Kind: KeyInjectable}) // closing brace
	return Workload{
		Name:        "short-fixed",
		Description: "24 fixed-order fields, 1-2 token values, all schema keys deterministic (~77% key tokens)",
		FixedOrder:  true,
		Tokens:      toks,
	}
}

// newAgentToolcall models an agent tool-call JSON response: fewer fields,
// long input-dependent string arguments, one nested object and one array.
// freeOrder marks field-name keys as KeyFree (arbitrary key order / optional
// fields), leaving only punctuation deterministic.
func newAgentToolcall(fixedOrder bool) Workload {
	var toks []Token
	keyKind := KeyInjectable
	name := "agent-toolcall"
	desc := "8-field tool-call JSON, long string args + nested object/array, fixed order, all keys injectable"
	if !fixedOrder {
		keyKind = KeyFree
		name = "agent-free"
		desc = "same tool-call JSON with free key order/optional fields, only punctuation deterministic; PSM pair draft N/A"
	}
	addKey := func(n int) {
		for i := 0; i < n; i++ {
			toks = append(toks, Token{Kind: keyKind})
		}
	}
	addPunct := func(n int) {
		for i := 0; i < n; i++ {
			toks = append(toks, Token{Kind: KeyInjectable})
		}
	}
	addValue := func(n int) {
		for i := 0; i < n; i++ {
			toks = append(toks, Token{Kind: Value, EndOfValue: i == n-1})
		}
	}
	field := func(keyToks, valueLen int) {
		addPunct(1) // opening quote / brace
		addKey(keyToks)
		addPunct(1) // closing quote + colon
		addValue(valueLen)
		addPunct(1) // comma / closing
	}
	// 8 fields with input-dependent value lengths (mean ~24 tokens).
	field(2, 1)  // enum
	field(3, 24) // command string
	field(2, 10) // path
	field(2, 8)  // pattern
	// nested object: 3 short fields
	addPunct(1)
	addKey(2)
	for i := 0; i < 3; i++ {
		field(2, 2+(i%3))
	}
	addPunct(1)
	// array of 4 strings, 6 tokens each
	addPunct(1)
	addKey(2)
	for i := 0; i < 4; i++ {
		addPunct(1)
		addValue(6)
		addPunct(1)
	}
	addPunct(1)
	field(3, 32) // long note
	field(2, 1)  // boolean
	toks = append(toks, Token{Kind: KeyInjectable})
	return Workload{
		Name:        name,
		Description: desc,
		FixedOrder:  fixedOrder,
		Tokens:      toks,
	}
}

func structureFraction(w Workload) float64 {
	keys := 0
	for _, t := range w.Tokens {
		if t.Kind != Value {
			keys++
		}
	}
	return float64(keys) / float64(len(w.Tokens))
}

type draftItem struct {
	Match    bool
	Kind     TokenKind
	Boundary bool
}

func canonicalMD5(w Workload) string {
	b := make([]byte, len(w.Tokens))
	for i, t := range w.Tokens {
		switch t.Kind {
		case Value:
			b[i] = 'V'
		case KeyInjectable:
			b[i] = 'K'
		default:
			b[i] = 'F'
		}
	}
	sum := md5.Sum(b)
	return hex.EncodeToString(sum[:])
}

func simulate(w Workload, pol Policy, width int, prof DrafterProfile, stepsLimit int) (Result, error) {
	res := Result{
		Workload:   w.Name,
		Policy:     pol.Name,
		Width:      width,
		Applicable: true,
	}
	if width < 2 {
		return res, fmt.Errorf("width must be >= 2")
	}
	if prof.Predictions < 1 {
		return res, fmt.Errorf("predictions must be >= 1")
	}
	trials := prof.Trials
	if trials < 1 {
		trials = 1
	}
	if (pol.Mode == "pair" || pol.Mode == "pair-trained") && !w.FixedOrder {
		res.Applicable = false
		res.Note = "pair draft needs a fixed canonical key order (PSM); free/optional keys are not injectable"
		return res, nil
	}
	if pol.Mode == "pair-trained" {
		res.Note = "value match calibrated to the paper's trained DSE drafter (not available for Qwen4)"
	}
	if pol.Mode == "keyfix" && !w.FixedOrder {
		res.Note = "training-free key overwrite applies only at deterministic punctuation positions"
	}

	res.TokenMD5 = canonicalMD5(w)
	for trial := 0; trial < trials; trial++ {
		rng := rand.New(rand.NewSource(prof.Seed + int64(trial)*1000003))
		pos := 0
		trialSteps := 0
		emittedIDs := make([]byte, 0, len(w.Tokens))
		for pos < len(w.Tokens) {
			if trialSteps >= stepsLimit {
				return res, fmt.Errorf("step limit exceeded (workload %s policy %s)", w.Name, pol.Name)
			}
			remaining := len(w.Tokens) - pos
			var draft []draftItem
			predictionsUsed := 0
			capWidth := width - 1
			switch pol.Mode {
			case "token", "keyfix":
				nd := prof.Predictions
				if nd > capWidth {
					nd = capWidth
				}
				if nd > remaining {
					nd = remaining
				}
				if nd < 0 {
					nd = 0
				}
				for i := 0; i < nd; i++ {
					tok := w.Tokens[pos+i]
					var p float64
					switch tok.Kind {
					case KeyInjectable:
						if pol.Mode == "keyfix" {
							p = 1.0
						} else {
							p = prof.KeyMatch
						}
					case KeyFree:
						p = prof.KeyMatch
					default:
						p = prof.ValueMatch
					}
					draft = append(draft, draftItem{Match: rng.Float64() < clampProb(p), Kind: tok.Kind})
				}
				predictionsUsed = nd
			case "pair", "pair-trained":
				c := pos
				learned := 0
				for learned < prof.Predictions && c < len(w.Tokens) && len(draft) < capWidth {
					tok := w.Tokens[c]
					if tok.Kind == KeyInjectable {
						draft = append(draft, draftItem{Match: true, Kind: tok.Kind})
						c++
						continue
					}
					if tok.Kind == KeyFree {
						return res, fmt.Errorf("pair draft requires injectable keys")
					}
					p := prof.valueProb(pol.Mode)
					match := rng.Float64() < clampProb(p)
					draft = append(draft, draftItem{Match: match, Kind: tok.Kind})
					c++
					learned++
					predictionsUsed++
					if !match {
						break
					}
					if tok.EndOfValue {
						// The END VALUE marker consumes a learned position.
						if learned >= prof.Predictions {
							// No boundary prediction slot left; the expanded draft stops
							// after the value and lets the target emit the closure.
							break
						}
						learned++
						predictionsUsed++
						endMatch := rng.Float64() < clampProb(prof.EndMatch)
						if !endMatch {
							// A wrong boundary injects the next key at the wrong serialized
							// position; verification fails at the next draft token. This
							// is a boundary error, not a schema-key prediction error.
							if len(draft) < capWidth && c < len(w.Tokens) {
								draft = append(draft, draftItem{Match: false, Kind: w.Tokens[c].Kind, Boundary: true})
							}
							break
						}
					}
				}
			default:
				return res, fmt.Errorf("unknown policy mode %q", pol.Mode)
			}

			wDraft := len(draft)
			firstReject := -1
			accepted := wDraft
			for i, d := range draft {
				if !d.Match {
					firstReject = i
					accepted = i
					break
				}
			}
			var emitted int
			if firstReject >= 0 {
				emitted = accepted + 1 // accepted drafts + target correction token
				res.FirstRejections++
				if !draft[firstReject].Boundary && draft[firstReject].Kind != Value {
					res.KeyFirstRejections++
				}
				res.AcceptedDrafts += accepted
			} else {
				emitted = wDraft + 1 // all verified drafts + target bonus token
				res.AcceptedDrafts += wDraft
			}
			if emitted > remaining {
				emitted = remaining
			}
			if emitted < 1 {
				emitted = 1
			}
			for i := 0; i < emitted; i++ {
				kind := w.Tokens[pos+i].Kind
				if kind == Value {
					emittedIDs = append(emittedIDs, 'V')
				} else if kind == KeyInjectable {
					emittedIDs = append(emittedIDs, 'K')
				} else {
					emittedIDs = append(emittedIDs, 'F')
				}
			}
			res.Steps++
			trialSteps++
			res.Tokens += emitted
			res.DraftedTokens += wDraft
			res.Predictions += predictionsUsed
			res.VerifyRows += 1 + wDraft
			pos += emitted
		}
		if pos != len(w.Tokens) {
			return res, fmt.Errorf("internal: emitted %d of %d tokens", pos, len(w.Tokens))
		}
		if string(emittedIDs) != canonicalKindString(w) {
			return res, fmt.Errorf("internal: parity mismatch in trial %d", trial)
		}
	}
	if res.Steps == 0 {
		return res, fmt.Errorf("empty workload")
	}
	res.Tau = float64(res.Tokens) / float64(res.Steps)
	if res.DraftedTokens > 0 {
		res.DraftAccept = float64(res.AcceptedDrafts) / float64(res.DraftedTokens)
	}
	res.VerifyRowsPerToken = float64(res.VerifyRows) / float64(res.Tokens)
	res.PredPerToken = float64(res.Predictions) / float64(res.Tokens)
	if res.FirstRejections > 0 {
		res.KeyFirstShare = float64(res.KeyFirstRejections) / float64(res.FirstRejections)
	}
	meanDrafts := float64(res.VerifyRows-res.Steps) / float64(res.Steps)
	if meanDrafts > 0 {
		// tau = tokens/step = 1 + expected accepted drafts. Speedup vs AR under a
		// linear verify-row cost model step_cost = 1 + c*mean_drafts is
		// speedup = tau / (1 + c*mean_drafts); speedup >= 1 iff c <= (tau-1)/mean_drafts.
		res.BreakevenRowCost = (res.Tau - 1.0) / meanDrafts
	}
	return res, nil
}

func canonicalKindString(w Workload) string {
	b := make([]byte, len(w.Tokens))
	for i, t := range w.Tokens {
		switch t.Kind {
		case Value:
			b[i] = 'V'
		case KeyInjectable:
			b[i] = 'K'
		default:
			b[i] = 'F'
		}
	}
	return string(b)
}

func matrix(workloads []Workload, width int, prof DrafterProfile) ([]Result, error) {
	policies := []Policy{
		{Name: "token", Mode: "token"},
		{Name: "keyfix", Mode: "keyfix"},
		{Name: "pair", Mode: "pair"},
		{Name: "pair-trained", Mode: "pair-trained"},
	}
	var out []Result
	for _, w := range workloads {
		for _, p := range policies {
			r, err := simulate(w, p, width, prof, 10*len(w.Tokens)+100)
			if err != nil {
				return nil, err
			}
			out = append(out, r)
		}
	}
	return out, nil
}

func formatTable(results []Result) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%-16s %-13s %6s %7s %6s %9s %8s %8s %8s %8s %8s\n",
		"workload", "policy", "W", "tau", "steps", "rows/tok", "draftAcc", "keyRej%", "pred/tok", "cBreak", "note")
	for _, r := range results {
		if !r.Applicable {
			fmt.Fprintf(&b, "%-16s %-13s %6d %7s %6s %9s %8s %8s %8s %8s %s\n",
				r.Workload, r.Policy, r.Width, "-", "-", "-", "-", "-", "-", "-", "N/A: "+r.Note)
			continue
		}
		fmt.Fprintf(&b, "%-16s %-13s %6d %7.2f %6d %9.3f %8.3f %7.1f%% %8.3f %8.3f %s\n",
			r.Workload, r.Policy, r.Width, r.Tau, r.Steps, r.VerifyRowsPerToken,
			r.DraftAccept, 100*r.KeyFirstShare, r.PredPerToken, r.BreakevenRowCost, r.Note)
	}
	return b.String()
}
