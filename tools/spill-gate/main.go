// Command spill-gate audits the .ze_info metadata of every AOT Zebin image in
// an engine binary (or an extracted directory) and reports per-kernel spill,
// private and scratch sizes. It is the CPU-only 0-spill gate for AOT builds:
// no GPU, no disassembly, just the embedded metadata.
//
// Usage:
//
//	spill-gate build/b70_engine
//	spill-gate -only-spills build/b70_engine
//	spill-gate -fail-on-spill build/b70_engine
//	spill-gate build/zebin
//
// Exit status is 1 with -fail-on-spill when any kernel has spill_size > 0.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"git.produktor.io/vado/arc-engine/tools/internal/zebin"
)

type entry struct {
	image  string
	kernel zebin.Kernel
}

func main() {
	onlySpills := flag.Bool("only-spills", false, "print only kernels with spill_size > 0")
	failOnSpill := flag.Bool("fail-on-spill", false, "exit nonzero if any kernel spills")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(),
			"usage: spill-gate [-only-spills] [-fail-on-spill] <host-binary|zebin-dir>\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}

	entries, nImages, err := load(flag.Arg(0))
	if err != nil {
		fatalf("%v", err)
	}
	if len(entries) == 0 {
		fatalf("%s: no .ze_info kernels found", flag.Arg(0))
	}

	sort.SliceStable(entries, func(i, j int) bool {
		a, b := entries[i].kernel, entries[j].kernel
		if a.Spill != b.Spill {
			return a.Spill > b.Spill
		}
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		return entries[i].image < entries[j].image
	})

	spilling := 0
	totalSpill := 0
	for _, e := range entries {
		if e.kernel.Spill > 0 {
			spilling++
			totalSpill += e.kernel.Spill
		}
	}

	fmt.Printf("%-80s %-8s %8s %9s %9s %4s %4s %6s %-5s\n",
		"kernel", "mode", "spill_B", "private_B", "scratch_B", "grf", "simd", "slm_B", "dpas")
	printed := 0
	for _, e := range entries {
		if *onlySpills && e.kernel.Spill == 0 {
			continue
		}
		k := e.kernel
		fmt.Printf("%-80s %-8s %8d %9d %9d %4d %4d %6d %-5v\n",
			k.Name, classifyMode(k.Name), k.Spill, k.Private, k.Scratch,
			k.GRF, k.SIMD, k.SLM, k.DPAS)
		printed++
	}
	fmt.Printf("spill-gate: %d images, %d kernels, %d spilling, total spill %d B\n",
		nImages, len(entries), spilling, totalSpill)
	if printed == 0 && *onlySpills {
		fmt.Println("spill-gate: 0 spilling kernels")
	}
	if *failOnSpill && spilling > 0 {
		fmt.Fprintf(os.Stderr, "spill-gate: FAIL: %d kernel(s) spill (total %d B)\n", spilling, totalSpill)
		os.Exit(1)
	}
}

// classifyMode labels a kernel prefill/decode/common from its mangled name.
// It is a report heuristic, not a dispatch table: helper kernels stay common.
func classifyMode(name string) string {
	lower := strings.ToLower(name)
	decodeMarkers := []string{
		"decode", "gemv", "launch_gqa_attn_kernel",
		"moegateupactscalar", "moedownreducescalar",
	}
	for _, m := range decodeMarkers {
		if strings.Contains(lower, m) {
			return "decode"
		}
	}
	prefillMarkers := []string{
		"prefill", "gemm", "fa2", "flashattn", "grouped", "xmx",
		"sparseattn", "sparse_attn",
	}
	for _, m := range prefillMarkers {
		if strings.Contains(lower, m) {
			return "prefill"
		}
	}
	return "common"
}

func load(path string) ([]entry, int, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, 0, err
	}
	var paths []string
	if st.IsDir() {
		dirents, err := os.ReadDir(path)
		if err != nil {
			return nil, 0, err
		}
		for _, d := range dirents {
			if d.IsDir() {
				continue
			}
			name := d.Name()
			if strings.HasSuffix(name, ".zebin") || strings.HasSuffix(name, ".bin") {
				paths = append(paths, filepath.Join(path, name))
			}
		}
		sort.Strings(paths)
		if len(paths) == 0 {
			return nil, 0, fmt.Errorf("%s: no .zebin/.bin files", path)
		}
	} else {
		paths = []string{path}
	}

	var entries []entry
	nImages := 0
	for _, p := range paths {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, 0, err
		}
		imgs := zebin.Scan(raw)
		if len(imgs) == 0 {
			if st.IsDir() {
				continue
			}
			return nil, 0, fmt.Errorf("%s: no Zebin images (is it an AOT build?)", p)
		}
		for i, img := range imgs {
			text, err := zebin.ZeInfoText(img.Data)
			if err != nil {
				if st.IsDir() {
					continue
				}
				return nil, 0, fmt.Errorf("%s image %d: %w", p, i, err)
			}
			nImages++
			label := fmt.Sprintf("%s#%d", filepath.Base(p), i)
			for _, k := range zebin.ParseZeInfo(text) {
				entries = append(entries, entry{image: label, kernel: k})
			}
		}
	}
	return entries, nImages, nil
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "spill-gate: "+format+"\n", args...)
	os.Exit(1)
}
