package main

import (
	"fmt"
	"strings"
)

// Deterministic, public-safe synthetic token streams for the host trace
// benchmark. Four classes cover coding-agent repetition (code, agent), natural
// prose, and repeated local edits (random-edit). No private text or paths are
// embedded; history sizes are 4K/60K tokens.

var proseLines = []string{
	"Reliability work starts with a clear statement of the failure mode and the evidence that it occurs.",
	"When a cache entry is evicted the next lookup must rebuild the value without hiding the extra cost.",
	"A stable benchmark records the prompt sampling parameters warm-up state and exact engine flags.",
	"The scheduler should prefer predictable latency over occasional bursts that disturb interactive users.",
	"Operators need a simple health signal before they need a detailed dashboard with dozens of panels.",
	"Long context changes the cost balance because attention and cache traffic grow with the working set.",
	"Tool calls are useful only when their inputs and outputs are validated at the boundary.",
	"A retry loop without a deadline can turn a transient error into a much larger outage.",
	"Measurements taken while another workload shares the device belong in a separate labelled table.",
	"Small changes in draft acceptance can move throughput by several percent while remaining bit exact.",
	"Documentation should name the limitation next to the number so readers do not over-interpret one run.",
	"A rollback plan is part of the change not an afterthought added after an incident.",
	"Good logs identify the request phase duration and outcome without recording sensitive payloads.",
	"Backpressure is healthier than an unbounded queue that converts latency spikes into memory exhaustion.",
	"Tests should cover the quiet fallback path as carefully as the optimized fast path.",
	"Configuration defaults are part of the public interface and deserve the same review as code.",
}

func proseText(n int) string {
	var b strings.Builder
	for i := 0; b.Len() < n; i++ {
		fmt.Fprintf(&b, "## Section %d\n\n", i+1)
		for j := 0; j < 5 && b.Len() < n; j++ {
			for k := 0; k < 3 && b.Len() < n; k++ {
				fmt.Fprintf(&b, "%s (note %d.%d.%d) ", proseLines[(i*5+j*3+k)%len(proseLines)], i+1, j+1, k+1)
			}
			b.WriteString("\n\n")
		}
	}
	return b.String()
}

func codeText(n int) string {
	var b strings.Builder
	for file := 0; b.Len() < n; file++ {
		pkg := []string{"cache", "router", "queue", "ledger", "worker"}[file%5]
		fmt.Fprintf(&b, "// service/internal/%s/module_%d.go\npackage %s\n\n", pkg, file, pkg)
		fmt.Fprintf(&b, "type Item%d struct { ID string; Version int; Payload []byte }\n\n", file)
		fmt.Fprintf(&b, "func (s *Store%d) Lookup%d(key string) (Item%d, bool) {\n", file, file, file)
		fmt.Fprintf(&b, "\tif key == \"\" || s.prefix == \"\" { return Item%d{}, false }\n", file)
		fmt.Fprintf(&b, "\tentry, ok := s.entries[s.prefix+key]\n\tif !ok || entry.Version < %d { return Item%d{}, false }\n", file%17, file)
		fmt.Fprintf(&b, "\treturn entry, true\n}\n\n")
		fmt.Fprintf(&b, "func (s *Store%d) Put%d(key string, item Item%d) error {\n", file, file, file)
		fmt.Fprintf(&b, "\tif key == \"\" { return fmt.Errorf(\"empty key\") }\n")
		fmt.Fprintf(&b, "\titem.Version = %d\n\ts.entries[s.prefix+key] = item\n\treturn nil\n}\n\n", file+1)
		fmt.Fprintf(&b, "// Note: %s\n\n", proseLines[file%len(proseLines)])
	}
	return b.String()
}

func agentText(n int) string {
	var b strings.Builder
	tools := []string{"read_file", "grep", "run_tests", "list_dir", "apply_patch"}
	for step := 0; b.Len() < n; step++ {
		tool := tools[step%len(tools)]
		b.WriteString("assistant: I will inspect the repository before changing anything.\n")
		switch tool {
		case "read_file":
			fmt.Fprintf(&b, "tool_call: {\"name\":\"read_file\",\"arguments\":{\"path\":\"service/internal/router/handler_%d.go\"}}\n", step%37)
			fmt.Fprintf(&b, "tool_result: package router\n// handler %d validates the request body and returns a typed error on failure.\n// %s\n", step%37, proseLines[step%len(proseLines)])
		case "grep":
			fmt.Fprintf(&b, "tool_call: {\"name\":\"grep\",\"arguments\":{\"pattern\":\"Lookup%d\",\"path\":\"service/internal\"}}\n", step%9)
			fmt.Fprintf(&b, "tool_result: service/internal/cache/module_%d.go:14: func Lookup%d(key string) (Item, bool)\n", step%5, step%9)
		case "run_tests":
			fmt.Fprintf(&b, "tool_call: {\"name\":\"run_tests\",\"arguments\":{\"package\":\"./internal/%s\"}}\n", []string{"cache", "router", "queue"}[step%3])
			fmt.Fprintf(&b, "tool_result: ok package %s 0.%03ds; %d tests passed, 0 failed\n", []string{"cache", "router", "queue"}[step%3], step%997, 4+step%7)
		case "list_dir":
			fmt.Fprintf(&b, "tool_call: {\"name\":\"list_dir\",\"arguments\":{\"path\":\"service/internal/%s\"}}\n", []string{"cache", "router", "queue"}[step%3])
			fmt.Fprintf(&b, "tool_result: module_%d.go module_%d.go README.md\n", step%13, (step+1)%13)
		default:
			fmt.Fprintf(&b, "tool_call: {\"name\":\"apply_patch\",\"arguments\":{\"path\":\"service/internal/cache/module_%d.go\",\"summary\":\"guard empty key\"}}\n", step%5)
			fmt.Fprintf(&b, "tool_result: patch applied; compiles cleanly; note: %s\n", proseLines[(step+3)%len(proseLines)])
		}
		b.WriteString("\n")
	}
	return b.String()
}

// tokenizePseudo splits public text into deterministic pseudo-tokens: runs of
// identifier characters, single punctuation/symbol bytes, and whitespace groups
// are stable units. A sequential map assigns compact token IDs.
func tokenizePseudo(text string) []int32 {
	ids := map[string]int32{}
	next := int32(1000)
	get := func(s string) int32 {
		if v, ok := ids[s]; ok {
			return v
		}
		next++
		ids[s] = next
		return next
	}
	out := make([]int32, 0, len(text)/4+8)
	r := []rune(text)
	for i := 0; i < len(r); {
		c := r[i]
		if c == ' ' || c == '\n' || c == '\t' {
			j := i + 1
			for j < len(r) && (r[j] == ' ' || r[j] == '\n' || r[j] == '\t') {
				j++
			}
			out = append(out, get(string(r[i:j])))
			i = j
		} else if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' {
			j := i + 1
			for j < len(r) && ((r[j] >= 'a' && r[j] <= 'z') || (r[j] >= 'A' && r[j] <= 'Z') || (r[j] >= '0' && r[j] <= '9') || r[j] == '_') {
				j++
			}
			out = append(out, get(string(r[i:j])))
			i = j
		} else {
			out = append(out, get(string(c)))
			i++
		}
	}
	return out
}

func buildHistory(class string, tokens int) []int32 {
	bytes := tokens * 4
	var text string
	switch class {
	case "code":
		text = codeText(bytes)
	case "agent":
		text = agentText(bytes)
	default:
		text = proseText(bytes)
	}
	ids := tokenizePseudo(text)
	for len(ids) < tokens {
		ids = append(ids, tokenizePseudo(text)...)
	}
	return append([]int32(nil), ids[:tokens]...)
}

type rng struct{ s uint64 }

func (r *rng) next() uint64 {
	r.s ^= r.s << 13
	r.s ^= r.s >> 7
	r.s ^= r.s << 17
	return r.s
}
func (r *rng) intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(r.next() % uint64(n))
}

// buildTarget builds a public-safe generated continuation. code/agent copy
// prompt spans with occasional local edits and repeated tool schema/retry
// blocks; prose is mostly fresh text with few short phrase copies; random-edit
// emits edited copies of one repeating template.
func buildTarget(class string, prompt []int32, gen int) []int32 {
	r := &rng{s: 0x9E3779B97F4A7C15 ^ uint64(len(prompt))}
	out := make([]int32, 0, gen+8)
	appendEdited := func(span []int32, edits int) {
		cp := append([]int32(nil), span...)
		for e := 0; e < edits && len(cp) > 8; e++ {
			kind := r.intn(3)
			pos := 4 + r.intn(len(cp)-8)
			switch kind {
			case 0: // replace a 1-4 token edit
				n := 1 + r.intn(4)
				if pos+n > len(cp) {
					n = len(cp) - pos
				}
				for i := 0; i < n; i++ {
					cp[pos+i] = 100000 + int32(r.intn(900))
				}
			case 1: // delete 1-4 tokens
				n := 1 + r.intn(4)
				if pos+n > len(cp) {
					n = len(cp) - pos
				}
				cp = append(cp[:pos], cp[pos+n:]...)
			default: // insert 1-3 new tokens
				n := 1 + r.intn(3)
				ins := make([]int32, n)
				for i := range ins {
					ins[i] = 100000 + int32(r.intn(900))
				}
				cp = append(cp, 0, 0, 0)
				copy(cp[pos+n:], cp[pos:])
				copy(cp[pos:], ins)
			}
		}
		out = append(out, cp...)
	}
	spanLen := 48
	if class == "natural" {
		spanLen = 12
	}
	if class == "random-edit" {
		spanLen = 64
	}
	switch class {
	case "natural":
		fresh := buildHistory("natural", gen*2+64)
		for len(out) < gen {
			if r.intn(5) == 0 {
				start := r.intn(maxInt(1, len(prompt)-spanLen))
				appendEdited(prompt[start:start+spanLen], 1)
			} else {
				start := r.intn(len(fresh) - 32)
				out = append(out, fresh[start:start+16]...)
				// add fresh tokens from the tail to avoid copying the same exact 16-token block repeatedly
				out[len(out)-1] += int32(r.intn(7))
			}
		}
	case "random-edit":
		// one repeated template copied with 1-4 local edits; edits differ per copy
		base := prompt[len(prompt)/3+spanLen : len(prompt)/3+2*spanLen]
		for len(out) < gen {
			appendEdited(base, 1+r.intn(3))
		}
	case "agent":
		for len(out) < gen {
			switch r.intn(4) {
			case 0:
				start := (r.intn(len(prompt)/3) + len(prompt)/5) % maxInt(1, len(prompt)-spanLen)
				appendEdited(prompt[start:start+spanLen], 1+r.intn(2))
			case 1:
				appendEdited(prompt[len(prompt)-spanLen:], 1)
			case 2:
				// repeat an already emitted span with a small retry edit
				if len(out) > spanLen+8 {
					start := r.intn(len(out) - spanLen)
					appendEdited(out[start:start+spanLen], 1)
				}
			default:
				start := r.intn(maxInt(1, len(out)-16))
				if len(out) > 16 {
					out = append(out, out[start:start+16]...)
				} else {
					out = append(out, prompt[r.intn(len(prompt))])
				}
			}
		}
	default: // code
		for len(out) < gen {
			switch r.intn(4) {
			case 0:
				start := r.intn(maxInt(1, len(prompt)-spanLen))
				appendEdited(prompt[start:start+spanLen], 1+r.intn(2))
			case 1:
				start := len(prompt) - spanLen - r.intn(97)
				if start < 0 {
					start = 0
				}
				appendEdited(prompt[start:start+spanLen], 1)
			case 2:
				if len(out) > spanLen+8 {
					start := r.intn(len(out) - spanLen)
					appendEdited(out[start:start+spanLen], 1)
				}
			default:
				// fresh tool/schema-like block assembled from prompt tokens
				start := r.intn(maxInt(1, len(prompt)-16))
				out = append(out, prompt[start:start+16]...)
				out[len(out)-1] += int32(r.intn(13))
			}
		}
	}
	if len(out) > gen {
		out = out[:gen]
	}
	return out
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
