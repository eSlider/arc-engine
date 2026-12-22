package main

import "fmt"

const (
	editMaxCandidates = 4
	editMaxEntries    = 16384
	editMinSuffix     = 2
)

// hashNgram mirrors the C++ PromptLookup hash so host traces exercise the same index key path.
func hashNgram(t []int32) uint64 {
	h := uint64(0xCBF29CE484222325) ^ uint64(len(t))
	for _, v := range t {
		z := (h ^ uint64(uint32(v))) + 0x9E3779B97F4A7C15
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		h = z ^ (z >> 31)
	}
	return h
}

type candidate struct {
	pos int
	n   int
}

// lookupIndex is the host trace contract shared by the current exact n-gram
// PromptLookup and the edit-aware suffix + MTF proposal source.
type lookupIndex interface {
	Name() string
	Configure(n int)
	Propose(hist []int32, cur int32, maxOut int) (tokens []int32, nd int)
	NoteAccepted(accepted int)
	Entries() int
	Indexed() int
}

// exactLookup mirrors the current public PromptLookup: fixed n-gram map, newer
// occurrences overwrite older ones, no suffix fallback, no MTF priority.
type exactLookup struct {
	n       int
	indexed int
	entries map[uint64]int32
	lastPos int
	lastN   int
	lastHit uint64
}

func newExactLookup() *exactLookup  { return &exactLookup{entries: map[uint64]int32{}} }
func (l *exactLookup) Name() string { return "exact-ngram" }
func (l *exactLookup) Configure(n int) {
	if n < 1 {
		n = 0
	}
	if n > 16 {
		n = 16
	}
	l.n = n
	l.entries = map[uint64]int32{}
	l.indexed = 0
}
func (l *exactLookup) Entries() int     { return len(l.entries) }
func (l *exactLookup) Indexed() int     { return l.indexed }
func (l *exactLookup) NoteAccepted(int) {}

func (l *exactLookup) sync(hist []int32) {
	if l.n <= 0 {
		return
	}
	ln := len(hist)
	if ln < l.indexed {
		l.entries = map[uint64]int32{}
		l.indexed = 0
	}
	start := l.indexed - 1
	if start < 0 {
		start = 0
	}
	if min := l.n - 1; start < min {
		start = min
	}
	for e := start; e+1 < ln; e++ {
		l.entries[hashNgram(hist[e-l.n+1:e+1])] = int32(e + 1)
	}
	if ln > l.indexed {
		l.indexed = ln
	}
}

func (l *exactLookup) Propose(hist []int32, cur int32, maxOut int) ([]int32, int) {
	l.lastPos, l.lastN = -1, 0
	if l.n <= 0 || maxOut <= 0 || len(hist) < l.n-1 {
		return nil, 0
	}
	l.sync(hist)
	q := make([]int32, l.n)
	copy(q, hist[len(hist)-(l.n-1):])
	q[l.n-1] = cur
	h := hashNgram(q)
	j, ok := l.entries[h]
	if !ok {
		return nil, 0
	}
	pos := int(j)
	if pos < l.n || pos >= len(hist) {
		return nil, 0
	}
	for i := 0; i < l.n; i++ {
		if hist[pos-l.n+i] != q[i] {
			return nil, 0
		}
	}
	cnt := maxOut
	if rem := len(hist) - pos; rem < cnt {
		cnt = rem
	}
	out := make([]int32, cnt)
	copy(out, hist[pos:pos+cnt])
	l.lastPos, l.lastN, l.lastHit = pos, l.n, h
	return out, cnt
}

type editEntry struct {
	pos []int
	seq uint64
}

type editTable struct {
	m    map[uint64]*editEntry
	fifo []struct {
		h   uint64
		seq uint64
	}
	nextSeq uint64
}

// editLookup mirrors the new C++ EditAwarePromptLookup: suffix tables for
// lengths 2..n, bounded per-table keys, up to four candidate occurrences in
// MTF/recent order, longest-continuation selection and acceptance promotion.
type editLookup struct {
	n       int
	indexed int
	tables  map[int]*editTable
	lastPos int
	lastN   int
	lastHit uint64
}

func newEditLookup() *editLookup   { return &editLookup{tables: map[int]*editTable{}} }
func (l *editLookup) Name() string { return "edit-suffix-mtf" }
func (l *editLookup) Configure(n int) {
	if n < editMinSuffix {
		n = 0
	}
	if n > 16 {
		n = 16
	}
	l.n = n
	l.indexed = 0
	l.tables = map[int]*editTable{}
	for ln := editMinSuffix; ln <= n; ln++ {
		l.tables[ln] = &editTable{m: map[uint64]*editEntry{}, nextSeq: 1}
	}
}
func (l *editLookup) Indexed() int { return l.indexed }
func (l *editLookup) Entries() int {
	total := 0
	for _, t := range l.tables {
		total += len(t.m)
	}
	return total
}

func (l *editLookup) insertPos(ln int, h uint64, pos int) {
	t := l.tables[ln]
	e, ok := t.m[h]
	if !ok && len(t.m) >= editMaxEntries {
		for len(t.fifo) > 0 {
			f := t.fifo[0]
			t.fifo = t.fifo[1:]
			old, ok := t.m[f.h]
			if ok && old.seq == f.seq {
				delete(t.m, f.h)
				break
			}
		}
	}
	if !ok {
		e = &editEntry{pos: make([]int, 0, editMaxCandidates)}
		t.m[h] = e
	}
	e.seq = t.nextSeq
	t.nextSeq++
	t.fifo = append(t.fifo, struct {
		h   uint64
		seq uint64
	}{h, e.seq})
	for i, p := range e.pos {
		if p == pos {
			copy(e.pos[1:i+1], e.pos[:i])
			e.pos[0] = pos
			return
		}
	}
	if len(e.pos) < editMaxCandidates {
		e.pos = append(e.pos, 0)
	}
	copy(e.pos[1:], e.pos[:len(e.pos)-1])
	e.pos[0] = pos
}

func (l *editLookup) insertRaw(ln int, h uint64, pos int) {
	if ln >= editMinSuffix && ln <= l.n {
		l.insertPos(ln, h, pos)
	}
}

func (l *editLookup) sync(hist []int32) {
	if l.n <= 0 {
		return
	}
	ln := len(hist)
	if ln < l.indexed {
		for _, t := range l.tables {
			t.m = map[uint64]*editEntry{}
			t.fifo = nil
			t.nextSeq = 1
		}
		l.indexed = 0
	}
	start := l.indexed - 1
	if start < 0 {
		start = 0
	}
	for e := start; e+1 < ln; e++ {
		maxL := e + 1
		if maxL > l.n {
			maxL = l.n
		}
		for s := editMinSuffix; s <= maxL; s++ {
			h := hashNgram(hist[e-s+1 : e+1])
			l.insertPos(s, h, e+1)
		}
	}
	if ln > l.indexed {
		l.indexed = ln
	}
}

func (l *editLookup) Propose(hist []int32, cur int32, maxOut int) ([]int32, int) {
	l.lastPos, l.lastN = -1, 0
	if l.n <= 0 || maxOut <= 0 || len(hist) < 1 {
		return nil, 0
	}
	l.sync(hist)
	bestCnt, bestL, bestJ := 0, 0, -1
	var bestH uint64
	q := make([]int32, l.n)
	for s := l.n; s >= editMinSuffix; s-- {
		if len(hist) < s-1 {
			continue
		}
		copy(q[:s-1], hist[len(hist)-(s-1):])
		q[s-1] = cur
		h := hashNgram(q[:s])
		t := l.tables[s]
		e, ok := t.m[h]
		if !ok {
			continue
		}
		for _, j := range e.pos {
			if j < s || j >= len(hist) {
				continue
			}
			eq := true
			for i := 0; i < s; i++ {
				if hist[j-s+i] != q[i] {
					eq = false
					break
				}
			}
			if !eq {
				continue
			}
			cnt := maxOut
			if rem := len(hist) - j; rem < cnt {
				cnt = rem
			}
			if cnt > bestCnt {
				bestCnt, bestL, bestJ, bestH = cnt, s, j, h
			}
		}
	}
	if bestJ < 0 || bestCnt <= 0 {
		return nil, 0
	}
	out := make([]int32, bestCnt)
	copy(out, hist[bestJ:bestJ+bestCnt])
	l.lastPos, l.lastN, l.lastHit = bestJ, bestL, bestH
	return out, bestCnt
}

func (l *editLookup) NoteAccepted(accepted int) {
	if accepted <= 0 || l.lastN < editMinSuffix || l.lastPos < 0 {
		return
	}
	t := l.tables[l.lastN]
	e, ok := t.m[l.lastHit]
	if !ok {
		return
	}
	idx := -1
	for i, p := range e.pos {
		if p == l.lastPos {
			idx = i
			break
		}
	}
	if idx <= 0 {
		return
	}
	p := e.pos[idx]
	copy(e.pos[1:idx+1], e.pos[:idx])
	e.pos[0] = p
}

func (l *editLookup) String() string {
	return fmt.Sprintf("%s entries=%d indexed=%d", l.Name(), l.Entries(), l.Indexed())
}
