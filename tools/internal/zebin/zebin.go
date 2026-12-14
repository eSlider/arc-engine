// Package zebin finds the AOT device images (Zebin ELF blobs, e_machine =
// EM_INTELGT) embedded in an engine binary and reads their .ze_info metadata.
package zebin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"sort"
)

const emIntelGT = 205 // Zebin e_machine

// Image is one embedded Zebin ELF image.
type Image struct {
	Offset int
	Data   []byte
	Kerns  []string
}

// Scan returns every Zebin image embedded in raw, in file order. An extracted
// single-image .zebin file is handled the same way (one image at offset 0).
func Scan(raw []byte) []Image {
	var imgs []Image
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
		size, err := Extent(raw[base:])
		if err != nil {
			off = base + 4
			continue
		}
		data := raw[base : base+size]
		imgs = append(imgs, Image{Offset: base, Data: data, Kerns: Kernels(data)})
		off = base + size
	}
	return imgs
}

// Extent returns the byte length of the ELF image at the start of b: the
// furthest byte covered by the headers, the section table, or any section.
func Extent(b []byte) (int, error) {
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
		if len(s) < 64 {
			return 0, fmt.Errorf("truncated section header")
		}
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

// Kernels lists the symbol names (STT_FUNC) of one Zebin image, deduplicated
// and sorted.
func Kernels(data []byte) []string {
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
