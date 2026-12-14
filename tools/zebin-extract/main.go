// Command zebin-extract pulls the device images (Zebin) out of an AOT engine
// binary so they can be fed to `ocloc disasm`.
//
// An AOT build (`-fsycl-targets=intel_gpu_bmg_g21`) embeds one ELF per
// translation unit as a plain byte blob in the host image; there is no section
// per device image, so `readelf`/`objcopy` cannot address them. Zebin uses
// e_machine = EM_INTELGT (205), which is what this scan keys on: it walks the
// host file for ELF magics, keeps the images whose machine is EM_INTELGT, sizes
// each one from its own section header table, and writes it out.
//
// Usage:
//
//	zebin-extract [-o dir] [-list] build/b70_engine
//	ocloc disasm -file dir/img-015-*.zebin -dump dir/asm-015
//
// Without -o the images go to <binary>.zebin/; a manifest.txt in that
// directory lists every image with its size and kernel symbols.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"git.produktor.io/vado/arc-engine/tools/internal/zebin"
)

func main() {
	out := flag.String("o", "", "output directory (default <binary>.zebin)")
	list := flag.Bool("list", false, "list images and kernels, write nothing")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(),
			"usage: zebin-extract [-o dir] [-list] <host-binary>\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}
	host := flag.Arg(0)

	raw, err := os.ReadFile(host)
	if err != nil {
		fatalf("%v", err)
	}
	imgs := zebin.Scan(raw)
	if len(imgs) == 0 {
		fatalf("%s: no Zebin images (is it an AOT build?)", host)
	}

	dir := *out
	if dir == "" {
		dir = host + ".zebin"
	}
	if !*list {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fatalf("%v", err)
		}
	}

	var manifest strings.Builder
	fmt.Fprintf(&manifest, "# %s\n", host)
	for i, img := range imgs {
		name := fmt.Sprintf("img-%03d-%x.zebin", i, img.Offset)
		fmt.Fprintf(&manifest, "%s\t%d\t%d kernels\n", name, len(img.Data), len(img.Kerns))
		for _, k := range img.Kerns {
			fmt.Fprintf(&manifest, "\t%s\n", k)
		}
		fmt.Printf("%-28s %8d B  %2d kernels  %s\n", name, len(img.Data), len(img.Kerns), preview(img.Kerns))
		if *list {
			continue
		}
		if err := os.WriteFile(filepath.Join(dir, name), img.Data, 0o644); err != nil {
			fatalf("%v", err)
		}
	}
	if !*list {
		if err := os.WriteFile(filepath.Join(dir, "manifest.txt"), []byte(manifest.String()), 0o644); err != nil {
			fatalf("%v", err)
		}
		fmt.Printf("wrote %d images to %s\n", len(imgs), dir)
	}
}

func preview(kerns []string) string {
	if len(kerns) == 0 {
		return "-"
	}
	s := kerns[0]
	if len(s) > 60 {
		s = s[:60] + "…"
	}
	if len(kerns) > 1 {
		s += fmt.Sprintf(" (+%d)", len(kerns)-1)
	}
	return s
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "zebin-extract: "+format+"\n", args...)
	os.Exit(1)
}
