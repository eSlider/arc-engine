package zebin

import (
	"encoding/binary"
	"strings"
	"testing"
)

// ef writes one section header into b at off.
func ef(b []byte, off int, typ uint32, soff, ssize uint64) {
	binary.LittleEndian.PutUint32(b[off+0x04:], typ)
	binary.LittleEndian.PutUint64(b[off+0x18:], soff)
	binary.LittleEndian.PutUint64(b[off+0x20:], ssize)
}

// header writes an ELF64 header into b: machine, section table at shoff with
// shnum entries of shentsize bytes each.
func header(b []byte, machine uint16, shoff int, shentsize, shnum uint16) {
	copy(b[0:4], "\x7fELF")
	b[elfEI_DATA] = 1 // ELFDATA2LSB
	b[elfEI_CLASS] = 2
	binary.LittleEndian.PutUint16(b[18:], machine)
	binary.LittleEndian.PutUint64(b[0x28:], uint64(shoff))
	binary.LittleEndian.PutUint16(b[0x3a:], shentsize)
	binary.LittleEndian.PutUint16(b[0x3c:], shnum)
}

// synthetic builds an ELF64 image at the start of b with a null section and one
// PROGBITS section holding size bytes at dataOff, plus shnum sections total.
func synthetic(b []byte, machine uint16, shoff, shnum int, dataOff, size uint64) {
	header(b, machine, shoff, 64, uint16(shnum))
	for i := shoff; i < shoff+shnum*64; i++ { // null section is all zeros
		b[i] = 0
	}
	ef(b, shoff+64, 1 /*SHT_PROGBITS*/, dataOff, size)
}

const (
	elfEI_CLASS = 4
	elfEI_DATA  = 5
)

func TestExtent(t *testing.T) {
	b := make([]byte, 4096)
	const shoff, dataOff, size = 0x200, 0x400, 0x100
	synthetic(b, emIntelGT, shoff, 2, dataOff, size)
	got, err := Extent(b)
	if err != nil {
		t.Fatalf("extent: %v", err)
	}
	// end of section table is 0x200+2*64 = 0x280; PROGBITS ends at 0x500.
	if want := dataOff + size; got != want {
		t.Fatalf("extent = %d, want %d", got, want)
	}

	// A NOBITS section must not extend the image.
	b2 := make([]byte, 4096)
	synthetic(b2, emIntelGT, shoff, 2, dataOff, size)
	ef(b2, shoff+64, 8 /*SHT_NOBITS*/, 0x1000, 0x1000)
	got, err = Extent(b2)
	if err != nil {
		t.Fatalf("extent nobits: %v", err)
	}
	if want := shoff + 2*64; got != want {
		t.Fatalf("extent nobits = %d, want %d", got, want)
	}
}

func TestExtentRejectsTruncated(t *testing.T) {
	if _, err := Extent(make([]byte, 32)); err == nil {
		t.Fatal("expected error for truncated header")
	}
	b := make([]byte, 128)
	header(b, emIntelGT, 0x40, 64, 2)
	// section table (0x40+2*64=0xc0) is past the 128-byte buffer.
	if _, err := Extent(b); err == nil {
		t.Fatal("expected error for section table past buffer")
	}
}

func TestScanFindsImageAtNonZeroOffsetAndSkipsForeign(t *testing.T) {
	const imgOff = 0x100
	b := make([]byte, imgOff+1024)
	for i := range b {
		b[i] = 0xAA
	}
	// foreign machine first: must be ignored.
	synthetic(b[0x40:], 62 /*EM_X86_64*/, 0x80, 2, 0x90, 0x10)
	// the Zebin second, not at offset zero.
	synthetic(b[imgOff:], emIntelGT, 0x80, 2, 0x90, 0x40)

	imgs := Scan(b)
	if len(imgs) != 1 {
		t.Fatalf("scan found %d images, want 1", len(imgs))
	}
	if imgs[0].Offset != imgOff {
		t.Fatalf("offset = %d, want %d", imgs[0].Offset, imgOff)
	}
	// section table ends at 0x80+2*64 = 0x100, past the PROGBITS data end (0xd0).
	if want := 0x100; len(imgs[0].Data) != want {
		t.Fatalf("data length = %d, want %d", len(imgs[0].Data), want)
	}
}

const zeInfoFixture = `---
version:         '1.62'
kernels:
  - name:            _ZTSN3b7024GqaFlashAttn256Fa2KernelILb0EEE
    user_attributes:
      intel_reqd_sub_group_size: 16
    execution_env:
      barrier_count:   1
      grf_count:       256
      has_dpas:        true
      simd_size:       16
      spill_size:      35520
      subgroup_independent_forward_progress: true
      eu_thread_count: 4
    payload_arguments:
      - arg_type:        arg_bypointer
        offset:          0
        size:            8
    per_thread_payload_arguments:
      - arg_type:        local_id
        offset:          0
        size:            192
    per_thread_memory_buffers:
      - type:            scratch
        usage:           single_space
        size:            65536
  - name:            _ZTSZZN3b7022launch_gqa_attn_kernelILb0ELi8ELb1EEEv
    execution_env:
      grf_count:       128
      simd_size:       16
      slm_size:        2048
      private_size:    4608
      indirect_stateless_count: 2
      subgroup_independent_forward_progress: true
      eu_thread_count: 8
    per_thread_memory_buffers:
      - type:            global
        usage:           private_space
        size:            288
        is_simt_thread:  true
kernels_misc_info:
  - name:            _ZTSN3b7024GqaFlashAttn256Fa2KernelILb0EEE
    args_info:
      - index:           0
        type_name:       'int*;8'
`

func TestParseZeInfo(t *testing.T) {
	ks := ParseZeInfo(zeInfoFixture)
	if len(ks) != 2 {
		t.Fatalf("parsed %d kernels, want 2", len(ks))
	}
	spill := ks[0]
	if spill.Name != "_ZTSN3b7024GqaFlashAttn256Fa2KernelILb0EEE" {
		t.Fatalf("name = %q", spill.Name)
	}
	if spill.Spill != 35520 || spill.Private != 0 || spill.Scratch != 65536 {
		t.Fatalf("spill kernel = %+v", spill)
	}
	if spill.GRF != 256 || spill.SIMD != 16 || spill.EUThreads != 4 || !spill.DPAS {
		t.Fatalf("spill env = %+v", spill)
	}
	dec := ks[1]
	if dec.Spill != 0 || dec.Private != 4608 || dec.Scratch != 0 {
		t.Fatalf("decode kernel = %+v", dec)
	}
	if dec.GRF != 128 || dec.SIMD != 16 || dec.SLM != 2048 || dec.EUThreads != 8 || dec.IndirectStateless != 2 || dec.DPAS {
		t.Fatalf("decode env = %+v", dec)
	}
}

// buildZebinWithZeInfo builds a minimal ELF64 Zebin image carrying .ze_info.
func buildZebinWithZeInfo(text string) []byte {
	const shoff, zeOff, shstrOff = 0x100, 0x600, 0x500
	shstr := "\x00.shstrtab\x00.ze_info\x00"
	b := make([]byte, max(zeOff+len(text), shstrOff+len(shstr)))
	copy(b[shstrOff:], shstr)
	copy(b[zeOff:], text)
	header(b, emIntelGT, shoff, 64, 3)
	b[6] = 1                                   // EI_VERSION = EV_CURRENT
	binary.LittleEndian.PutUint32(b[20:], 1)   // e_version = EV_CURRENT
	binary.LittleEndian.PutUint16(b[0x3e:], 1) // e_shstrndx = .shstrtab
	// section 1: .shstrtab
	s := shoff + 64
	binary.LittleEndian.PutUint32(b[s+0x00:], 1)
	ef(b, s, 3 /*SHT_STRTAB*/, shstrOff, uint64(len(shstr)))
	// section 2: .ze_info
	s = shoff + 128
	binary.LittleEndian.PutUint32(b[s+0x00:], uint32(1+len(".shstrtab")+1))
	ef(b, s, 1 /*SHT_PROGBITS*/, zeOff, uint64(len(text)))
	return b[:len(text)+zeOff]
}

func TestZeInfoTextFromZebin(t *testing.T) {
	img := buildZebinWithZeInfo(zeInfoFixture)
	imgs := Scan(img)
	if len(imgs) != 1 {
		t.Fatalf("scan found %d images, want 1", len(imgs))
	}
	text, err := ZeInfoText(imgs[0].Data)
	if err != nil {
		t.Fatalf("ZeInfoText: %v", err)
	}
	if !strings.Contains(text, "spill_size:") {
		t.Fatalf("unexpected ze_info text: %.80q", text)
	}
	if ks := ParseZeInfo(text); len(ks) != 2 || ks[0].Spill != 35520 {
		t.Fatalf("kernels via Zebin = %+v", ks)
	}
}
