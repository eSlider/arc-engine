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
	"bytes"
	"debug/elf"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const emIntelGT = 205 // Zebin e_machine

type image struct {
	offset int
	data   []byte
	kerns  []string
}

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
	imgs := scan(raw)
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
		name := fmt.Sprintf("img-%03d-%x.zebin", i, img.offset)
		fmt.Fprintf(&manifest, "%s\t%d\t%d kernels\n", name, len(img.data), len(img.kerns))
		for _, k := range img.kerns {
			fmt.Fprintf(&manifest, "\t%s\n", k)
		}
		fmt.Printf("%-28s %8d B  %2d kernels  %s\n", name, len(img.data), len(img.kerns), preview(img.kerns))
		if *list {
			continue
		}
		if err := os.WriteFile(filepath.Join(dir, name), img.data, 0o644); err != nil {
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

// scan returns every Zebin image embedded in raw, in file order.
func scan(raw []byte) []image {
	var imgs []image
	for off := 0; off+64 <= len(raw); {
		i := bytes.Index(raw[off:], []byte("\x7fELF"))
		if i < 0 {
			break
		}
		base := off + i
		if base+64 > len(raw) || raw[base+elf.EI_DATA] != byte(elf.ELFDATA2LSB) {
			off = base + 4
			continue
		}
		if binary.LittleEndian.Uint16(raw[base+18:]) != emIntelGT {
			off = base + 4
			continue
		}
		size, err := extent(raw[base:])
		if err != nil {
			fmt.Fprintf(os.Stderr, "zebin-extract: skip image at %d: %v\n", base, err)
			off = base + 4
			continue
		}
		data := raw[base : base+size]
		imgs = append(imgs, image{offset: base, data: data, kerns: kernels(data)})
		off = base + size
	}
	return imgs
}

// extent returns the byte length of the ELF image at the start of b: the
// furthest byte covered by the headers, the section table, or any section.
func extent(b []byte) (int, error) {
	if len(b) < 64 {
		return 0, fmt.Errorf("truncated ELF header")
	}
	shoff := int(binary.LittleEndian.Uint64(b[0x28:]))
	shentsize := int(binary.LittleEndian.Uint16(b[0x3a:]))
	shnum := int(binary.LittleEndian.Uint16(b[0x3c:]))
	if shoff <= 0 || shentsize <= 0 || shnum <= 0 {
		return 0, fmt.Errorf("no section table")
	}
	end := shoff + shnum*shentsize
	if end > len(b) {
		return 0, fmt.Errorf("section table ends past the buffer (%d > %d)", end, len(b))
	}
	for k := 0; k < shnum; k++ {
		s := b[shoff+k*shentsize:]
		if elf.SectionType(binary.LittleEndian.Uint32(s[4:])) == elf.SHT_NOBITS {
			continue
		}
		soff := int(binary.LittleEndian.Uint64(s[0x18:]))
		ssize := int(binary.LittleEndian.Uint64(s[0x20:]))
		if t := soff + ssize; t > end {
			end = t
		}
	}
	if end > len(b) {
		return 0, fmt.Errorf("sections end past the buffer (%d > %d)", end, len(b))
	}
	return end, nil
}

// kernels lists the symbol names (STT_FUNC) of one Zebin image, deduplicated
// and sorted. Names are demangled only up to the parameter list, which is
// enough to tell kernels apart in a manifest.
func kernels(data []byte) []string {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	defer f.Close()
	syms, err := f.Symbols()
	if err != nil {
		return nil
	}
	seen := make(map[string]bool, len(syms))
	out := make([]string, 0, len(syms))
	for _, s := range syms {
		if elf.SymType(s.Info) != elf.STT_FUNC || s.Name == "" {
			continue
		}
		if seen[s.Name] {
			continue
		}
		seen[s.Name] = true
		out = append(out, s.Name)
	}
	sort.Strings(out)
	return out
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
