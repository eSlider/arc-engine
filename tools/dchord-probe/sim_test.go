package main

import (
	"math"
	"testing"
)

func TestWorkloadsShapeAndStructure(t *testing.T) {
	ws := makeWorkloads()
	if len(ws) != 3 {
		t.Fatalf("want 3 workloads, got %d", len(ws))
	}
	seen := map[string]bool{}
	for _, w := range ws {
		if len(w.Tokens) < 50 {
			t.Fatalf("%s too short: %d", w.Name, len(w.Tokens))
		}
		seen[w.Name] = true
		sf := structureFraction(w)
		if sf <= 0 || sf >= 1 {
			t.Fatalf("%s bad structure fraction %f", w.Name, sf)
		}
	}
	for _, name := range []string{"short-fixed", "agent-toolcall", "agent-free"} {
		if !seen[name] {
			t.Fatalf("missing workload %s", name)
		}
	}
	if sf := structureFraction(ws[0]); sf < 0.74 || sf > 0.80 {
		t.Fatalf("short-fixed structure %f outside paper-like 74-80%% band", sf)
	}
}

func TestDeterministicAndParity(t *testing.T) {
	ws := makeWorkloads()
	prof := defaultProfile()
	for _, w := range ws {
		var want string
		for _, mode := range []string{"token", "keyfix", "pair", "pair-trained"} {
			r1, err := simulate(w, Policy{Name: mode, Mode: mode}, 16, prof, 10*len(w.Tokens)+100)
			if err != nil {
				t.Fatalf("%s/%s: %v", w.Name, mode, err)
			}
			if !r1.Applicable {
				continue
			}
			r2, err := simulate(w, Policy{Name: mode, Mode: mode}, 16, prof, 10*len(w.Tokens)+100)
			if err != nil {
				t.Fatalf("%s/%s repeat: %v", w.Name, mode, err)
			}
			if r1.TokenMD5 != r2.TokenMD5 || r1.Tau != r2.Tau || r1.Steps != r2.Steps {
				t.Fatalf("%s/%s not deterministic: %+v vs %+v", w.Name, mode, r1, r2)
			}
			if want == "" {
				want = r1.TokenMD5
			} else if r1.TokenMD5 != want {
				t.Fatalf("%s/%s output parity mismatch: %s vs %s", w.Name, mode, r1.TokenMD5, want)
			}
		}
	}
}

func TestTrainingFreeKeyfixBeatsTokenAtSameWidth(t *testing.T) {
	prof := defaultProfile()
	ws := makeWorkloads()
	for _, w := range ws {
		token, err := simulate(w, Policy{Name: "token", Mode: "token"}, 8, prof, 10*len(w.Tokens)+100)
		if err != nil {
			t.Fatal(err)
		}
		keyfix, err := simulate(w, Policy{Name: "keyfix", Mode: "keyfix"}, 8, prof, 10*len(w.Tokens)+100)
		if err != nil {
			t.Fatal(err)
		}
		if w.FixedOrder {
			if keyfix.Tau <= token.Tau {
				t.Fatalf("%s: keyfix tau %.3f not > token tau %.3f", w.Name, keyfix.Tau, token.Tau)
			}
			if keyfix.KeyFirstRejections != 0 {
				t.Fatalf("%s: keyfix had %d first rejections at key positions", w.Name, keyfix.KeyFirstRejections)
			}
		} else if keyfix.KeyFirstShare > token.KeyFirstShare {
			t.Fatalf("%s: free-order keyfix key-rejection share %.3f > token %.3f",
				w.Name, keyfix.KeyFirstShare, token.KeyFirstShare)
		}
	}
}

func TestPaperLikeSanity(t *testing.T) {
	prof := defaultProfile()
	ws := makeWorkloads()
	short := ws[0]
	token, err := simulate(short, Policy{Name: "token", Mode: "token"}, 16, prof, 10*len(short.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	keyfix, err := simulate(short, Policy{Name: "keyfix", Mode: "keyfix"}, 16, prof, 10*len(short.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	pair, err := simulate(short, Policy{Name: "pair", Mode: "pair"}, 16, prof, 10*len(short.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	wide, err := simulate(short, Policy{Name: "pair", Mode: "pair"}, 32, prof, 10*len(short.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	// Calibration sanity: token-level tau is near the paper's DFlash W=16 8.48,
	// key-first rejection share is near 51.75%, and keyfix/pair ordering holds.
	if math.Abs(token.Tau-8.48) > 1.5 {
		t.Fatalf("token tau %.2f far from calibrated paper 8.48", token.Tau)
	}
	if token.KeyFirstShare < 0.40 || token.KeyFirstShare > 0.65 {
		t.Fatalf("token key-first rejection share %.3f far from paper 0.5175", token.KeyFirstShare)
	}
	if keyfix.Tau <= token.Tau {
		t.Fatalf("keyfix tau %.2f not > token %.2f", keyfix.Tau, token.Tau)
	}
	if wide.Tau <= pair.Tau {
		t.Fatalf("wide pair tau %.2f not > W16 pair %.2f (compressed draft needs wider verify width)", wide.Tau, pair.Tau)
	}
}

func TestFreeOrderPairNotApplicable(t *testing.T) {
	ws := makeWorkloads()
	free := ws[2]
	if free.Name != "agent-free" {
		t.Fatalf("unexpected workload name %s", free.Name)
	}
	r, err := simulate(free, Policy{Name: "pair", Mode: "pair"}, 16, defaultProfile(), 10*len(free.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	if r.Applicable {
		t.Fatalf("pair draft must be N/A for free-order schema")
	}
	keyfix, err := simulate(free, Policy{Name: "keyfix", Mode: "keyfix"}, 16, defaultProfile(), 10*len(free.Tokens)+100)
	if err != nil {
		t.Fatal(err)
	}
	if !keyfix.Applicable {
		t.Fatalf("keyfix should stay applicable on free-order schema")
	}
}
