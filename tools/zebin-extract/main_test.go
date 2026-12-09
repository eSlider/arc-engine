package main

import (
	"encoding/binary"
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
	got, err := extent(b)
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
	got, err = extent(b2)
	if err != nil {
		t.Fatalf("extent nobits: %v", err)
	}
	if want := shoff + 2*64; got != want {
		t.Fatalf("extent nobits = %d, want %d", got, want)
	}
}

func TestExtentRejectsTruncated(t *testing.T) {
	if _, err := extent(make([]byte, 32)); err == nil {
		t.Fatal("expected error for truncated header")
	}
	b := make([]byte, 128)
	header(b, emIntelGT, 0x40, 64, 2)
	// section table (0x40+2*64=0xc0) is past the 128-byte buffer.
	if _, err := extent(b); err == nil {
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

	imgs := scan(b)
	if len(imgs) != 1 {
		t.Fatalf("scan found %d images, want 1", len(imgs))
	}
	if imgs[0].offset != imgOff {
		t.Fatalf("offset = %d, want %d", imgs[0].offset, imgOff)
	}
	// section table ends at 0x80+2*64 = 0x100, past the PROGBITS data end (0xd0).
	if want := 0x100; len(imgs[0].data) != want {
		t.Fatalf("data length = %d, want %d", len(imgs[0].data), want)
	}
}
