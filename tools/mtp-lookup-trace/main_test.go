package main

import (
	"testing"
)

func TestEditLookupMultiCandidateAndSuffixFallback(t *testing.T) {
	lk := newEditLookup()
	lk.Configure(3)
	hist := []int32{1, 2, 3, 8, 9, 10, 1, 2, 3, 4, 1, 2}
	out, nd := lk.Propose(hist, 3, 4)
	if nd != 4 || out[0] != 8 || out[3] != 1 {
		t.Fatalf("older longer candidate not chosen: nd=%d out=%v", nd, out)
	}
	lk.NoteAccepted(nd)
	out, nd = lk.Propose(hist, 3, 2)
	if nd != 2 || out[0] != 8 || out[1] != 9 {
		t.Fatalf("MTF promotion did not break equal-length tie: nd=%d out=%v", nd, out)
	}

	lk2 := newEditLookup()
	lk2.Configure(4)
	h2 := []int32{50, 99, 1, 2, 3, 4, 50}
	out, nd = lk2.Propose(h2, 99, 4)
	if nd != 4 || out[0] != 1 || out[3] != 4 {
		t.Fatalf("suffix fallback failed: nd=%d out=%v", nd, out)
	}
}

func TestEditLookupBoundedAppendOnlyAndCollisionSafety(t *testing.T) {
	lk := newEditLookup()
	lk.Configure(4)
	hist := make([]int32, editMaxEntries+512)
	for i := range hist {
		hist[i] = int32(i + 1)
	}
	_, _ = lk.Propose(hist, 77, 4)
	if lk.Entries() > editMaxEntries*3 {
		t.Fatalf("entries %d exceeds bound %d", lk.Entries(), editMaxEntries*3)
	}
	before := lk.Entries()
	_, _ = lk.Propose(hist, 77, 4)
	if lk.Entries() != before {
		t.Fatalf("append-only sync grew entries on unchanged history: %d -> %d", before, lk.Entries())
	}

	bad := newEditLookup()
	bad.Configure(3)
	bad.insertRaw(3, hashNgram([]int32{7, 8, 42}), 4)
	if _, nd := bad.Propose([]int32{1, 2, 3, 4, 5, 6, 7, 8}, 42, 4); nd != 0 {
		t.Fatalf("forged collision produced %d drafts", nd)
	}
	bad.insertRaw(3, hashNgram([]int32{7, 8, 42}), 8)
	if _, nd := bad.Propose([]int32{1, 2, 3, 4, 5, 6, 7, 8}, 42, 4); nd != 0 {
		t.Fatalf("stale candidate produced %d drafts", nd)
	}
}

func TestExactLookupMatchesPromptLookupSemantics(t *testing.T) {
	lk := newExactLookup()
	lk.Configure(3)
	hist := []int32{1, 2, 3, 7, 1, 2, 3, 8, 1, 2}
	out, nd := lk.Propose(hist, 3, 7)
	if nd != 3 || out[0] != 8 || out[1] != 1 || out[2] != 2 {
		t.Fatalf("latest occurrence did not win: nd=%d out=%v", nd, out)
	}
	lk.Configure(3)
	hist = []int32{1, 2, 3, 7, 1, 2}
	out, nd = lk.Propose(hist, 3, 7)
	if nd != 3 || out[0] != 7 || out[2] != 2 {
		t.Fatalf("follower at tail mismatch: nd=%d out=%v", nd, out)
	}
}

func TestTraceDeterministicAndEditWinsOnEditedStream(t *testing.T) {
	for _, cls := range []string{"code", "agent", "natural", "random-edit"} {
		prompt := buildHistory(cls, 512)
		target := buildTarget(cls, prompt, 128)
		if len(prompt) != 512 || len(target) != 128 {
			t.Fatalf("bad shape %s: %d/%d", cls, len(prompt), len(target))
		}
		a := runTrace(prompt, target, newExactLookup(), 4, 4)
		b := runTrace(prompt, target, newExactLookup(), 4, 4)
		if a.Steps != b.Steps || a.Accepted != b.Accepted || a.Drafted != b.Drafted {
			t.Fatalf("non-deterministic trace for %s", cls)
		}
		if a.Steps <= 0 || a.Indexed < 512 {
			t.Fatalf("bad trace counts for %s: %+v", cls, a)
		}
	}
	// On the repeated local-edit stream the edit-aware index must keep a higher
	// accepted yield than the exact n-gram overwrite map at the same cap.
	prompt := buildHistory("random-edit", 4096)
	target := buildTarget("random-edit", prompt, 256)
	ex := runTrace(prompt, target, newExactLookup(), 4, 4)
	ed := runTrace(prompt, target, newEditLookup(), 4, 4)
	if ed.AccYield <= ex.AccYield {
		t.Fatalf("expected edit-aware accepted yield > exact on random-edit: edit=%.3f exact=%.3f", ed.AccYield, ex.AccYield)
	}
}
