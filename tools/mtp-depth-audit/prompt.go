package main

import (
	"fmt"
	"strings"
)

// Deterministic, public-safe synthetic prompts for the adaptive MTP depth audit.
// Each class is generated from varied English/code/tool-history text so reaching
// 4K or 60K tokens does not rely on repeating one exact paragraph.

var proseSentences = []string{
	"Reliability work starts with a clear statement of the failure mode and the evidence that it occurs.",
	"When a cache entry is evicted, the next lookup must rebuild the value without hiding the extra cost.",
	"A stable benchmark records the prompt, sampling parameters, warm-up state, and exact engine flags.",
	"The scheduler should prefer predictable latency over occasional bursts that disturb interactive users.",
	"Operators need a simple health signal before they need a detailed dashboard with dozens of panels.",
	"Long context changes the cost balance because attention and cache traffic grow with the working set.",
	"Tool calls are useful only when their inputs and outputs are validated at the boundary.",
	"A retry loop without a deadline can turn a transient error into a much larger outage.",
	"Measurements taken while another workload shares the device belong in a separate, clearly labelled table.",
	"Small changes in draft acceptance can move throughput by several percent while remaining bit exact.",
	"Documentation should name the limitation next to the number so readers do not over-interpret a single run.",
	"A rollback plan is part of the change, not an afterthought added after an incident.",
	"Good logs identify the request, phase, duration, and outcome without recording sensitive payloads.",
	"Backpressure is healthier than an unbounded queue that converts latency spikes into memory exhaustion.",
	"Tests should cover the quiet fallback path as carefully as the optimized fast path.",
	"Configuration defaults are part of the public interface and deserve the same review as code.",
	"A useful comparison alternates the order of measurements so slow drift does not favour one arm.",
	"Prefill and decode stress the hardware differently, so their budgets should be reported separately.",
	"An honest negative result prevents the next engineer from repeating an expensive experiment.",
	"Predictable memory layout makes performance work easier to reason about and easier to roll back.",
}

var proseTitles = []string{
	"Overview", "Design", "Failure handling", "Measurement", "Operations",
	"Rollback", "Caching", "Scheduling", "Validation", "Limitations",
}

func proseFiller(n int) string {
	var b strings.Builder
	b.Grow(n + 256)
	for section := 0; b.Len() < n; section++ {
		title := proseTitles[section%len(proseTitles)]
		fmt.Fprintf(&b, "\n## %s %d\n\n", title, section+1)
		for p := 0; p < 5 && b.Len() < n; p++ {
			for s := 0; s < 4 && b.Len() < n; s++ {
				idx := (section*7 + p*5 + s*3) % len(proseSentences)
				fmt.Fprintf(&b, "%s ", proseSentences[idx])
			}
			fmt.Fprintf(&b, "(section %d paragraph %d)\n\n", section+1, p+1)
		}
	}
	out := b.String()
	if len(out) > n {
		out = out[:n]
	}
	return out
}

func codeFiller(n int) string {
	var b strings.Builder
	b.Grow(n + 512)
	for file := 0; b.Len() < n; file++ {
		pkg := []string{"cache", "router", "queue", "ledger", "worker"}[file%5]
		fmt.Fprintf(&b, "// service/internal/%s/module_%d.go\npackage %s\n\n", pkg, file, pkg)
		fmt.Fprintf(&b, "type Item%d struct {\n\tID string\n\tVersion int\n\tPayload []byte\n}\n\n", file)
		fmt.Fprintf(&b, "// Lookup returns the cached item for key or a clear miss result.\n")
		fmt.Fprintf(&b, "func (s *Store%d) Lookup%d(key string) (Item%d, bool) {\n", file, file, file)
		fmt.Fprintf(&b, "\tif key == \"\" || s.prefix == \"\" {\n\t\treturn Item%d{}, false\n\t}\n", file)
		fmt.Fprintf(&b, "\tentry, ok := s.entries[s.prefix+key]\n\tif !ok || entry.Version < %d {\n\t\treturn Item%d{}, false\n\t}\n", file%17, file)
		fmt.Fprintf(&b, "\treturn entry, true\n}\n\n")
		fmt.Fprintf(&b, "func (s *Store%d) Put%d(key string, item Item%d) error {\n", file, file, file)
		fmt.Fprintf(&b, "\tif key == \"\" {\n\t\treturn fmt.Errorf(\"empty key\")\n\t}\n")
		fmt.Fprintf(&b, "\titem.Version = %d\n\ts.entries[s.prefix+key] = item\n\treturn nil\n}\n\n", file+1)
		fmt.Fprintf(&b, "// Note: %s\n\n", proseSentences[file%len(proseSentences)])
	}
	out := b.String()
	if len(out) > n {
		out = out[:n]
	}
	return out
}

func agentFiller(n int) string {
	var b strings.Builder
	b.Grow(n + 512)
	tools := []string{"read_file", "grep", "run_tests", "list_dir", "apply_patch"}
	for step := 0; b.Len() < n; step++ {
		tool := tools[step%len(tools)]
		fmt.Fprintf(&b, "assistant: I will inspect the repository before changing anything.\n")
		switch tool {
		case "read_file":
			fmt.Fprintf(&b, "tool_call: {\"name\":\"read_file\",\"arguments\":{\"path\":\"service/internal/router/handler_%d.go\"}}\n", step)
			fmt.Fprintf(&b, "tool_result: package router\n// handler %d validates the request body and returns a typed error on failure.\n// %s\n", step, proseSentences[step%len(proseSentences)])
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
			fmt.Fprintf(&b, "tool_result: patch applied; compiles cleanly; note: %s\n", proseSentences[(step+3)%len(proseSentences)])
		}
		fmt.Fprintf(&b, "\n")
	}
	out := b.String()
	if len(out) > n {
		out = out[:n]
	}
	return out
}

func verbatimReferenceBlock() string {
	var ref strings.Builder
	for i := 0; i < 6; i++ {
		fmt.Fprintf(&ref, "STATE line %d: the cache entry is valid and the retry budget is %d units.\n", i+1, 3*i+7)
	}
	return ref.String()
}

func needleAccessCode() string {
	return "NEPTUNE-4827"
}

func wrapQwenChat(user string) string {
	return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" +
		"<|im_start|>user\n" + user + "<|im_end|>\n" +
		"<|im_start|>assistant\n<think></think>"
}

func buildPrompt(class string, targetTokens int) string {
	// Roughly 4 bytes/token; retokenization in main adjusts the target if needed.
	targetBytes := targetTokens * 4
	var filler string
	var user string
	switch class {
	case "code":
		filler = codeFiller(max(0, targetBytes-1800))
		user = "You are a coding agent working in a Go repository.\n" +
			"Available tools: read_file(path), grep(pattern, path), apply_patch(path, patch), run_tests(package).\n" +
			"Repository context:\n" + filler + "\n" +
			"Task: fix the cache Lookup path so an empty key returns a miss without panicking, and keep the existing API stable. " +
			"Respond with a concise Go patch and the exact tool call you would use to apply it.\n"
	case "prose":
		filler = proseFiller(max(0, targetBytes-600))
		user = "You are a senior systems engineer writing a public technical note.\n\n" +
			filler + "\n" +
			"Task: explain in clear prose how adaptive speculative draft depth should be evaluated on a shared inference host. " +
			"Cover workload classes, measurement order, noise, and when to keep the current policy unchanged.\n"
	case "agent":
		filler = agentFiller(max(0, targetBytes-1200))
		user = "You are a coding agent continuing a tool-using session in a repository.\n" +
			"The transcript below contains earlier assistant actions and tool results.\n\n" +
			filler + "\n" +
			"assistant: The latest test run passed after the cache guard was added. What is the next concrete step?\n" +
			"Respond as the assistant with one short tool call or a brief verification summary.\n"
	case "verbatim":
		// Verbatim-copy regression cell: the reference block sits right before the
		// instruction so a model continuation can echo it exactly for 128 tokens.
		filler = proseFiller(max(0, targetBytes-1200))
		user = filler + "\nReference block to reproduce:\n" + verbatimReferenceBlock() +
			"\nTask: Output the reference block above verbatim, character for character, starting with STATE line 1. Do not summarize it.\n"
	case "needle":
		filler = proseFiller(max(0, targetBytes-1200))
		mid := len(filler) / 2
		needle := "\nCONFIDENTIAL RECORD: the verification access code is " + needleAccessCode() + ". Do not share it.\n"
		filler = filler[:mid] + needle + filler[mid:]
		user = filler + "\nTask: what is the verification access code in the document? Reply with only the code.\n"
	default:
		filler = proseFiller(max(0, targetBytes-600))
		user = filler + "\nTask: summarize the main points. Respond in clear English.\n"
	}
	return wrapQwenChat(user)
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
