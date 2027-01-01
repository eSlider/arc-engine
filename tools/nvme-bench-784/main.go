// nvme_bench.go — random 4KiB read cost for cold-KV NVMe tier (#784). Go only.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"sync"
	"syscall"
	"time"
)

const (
	fadvDontNeed = 4
)

func fadviseDontNeed(fd int, off, length int64) {
	syscall.Syscall6(syscall.SYS_FADVISE64, uintptr(fd), uintptr(off), uintptr(length), fadvDontNeed, 0, 0)
}

func alignedBuf(size int) []byte {
	b, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		panic(err)
	}
	return b
}

func main() {
	path := flag.String("path", "nvme-bench-784.bin", "scratch file path (1 GiB, created and removed)")
	flag.Parse()
	const size = 1 << 30 // 1 GiB
	f, err := os.OpenFile(*path, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
	if err != nil {
		fmt.Println("create:", err)
		os.Exit(1)
	}
	buf := make([]byte, 1<<20)
	for i := 0; i < len(buf); i += 4 {
		binary.LittleEndian.PutUint32(buf[i:], uint32(i))
	}
	for off := int64(0); off < size; off += int64(len(buf)) {
		if _, err := f.WriteAt(buf, off); err != nil {
			fmt.Println("write:", err)
			os.Exit(1)
		}
	}
	syscall.Fsync(int(f.Fd()))
	f.Close()
	defer os.Remove(*path)

	const bs = 4096
	nblocks := size / bs
	rand.Seed(784)
	offs := make([]int64, 512)
	for i := range offs {
		offs[i] = int64(rand.Intn(nblocks)) * bs
	}

	// Buffered page-cache warm reads (mmap tier after pages resident).
	{
		f, _ := os.Open(*path)
		b := alignedBuf(bs)
		// warm all 512 blocks
		for _, o := range offs {
			syscall.Pread(int(f.Fd()), b, o)
		}
		const reps = 32
		t0 := time.Now()
		for r := 0; r < reps; r++ {
			for _, o := range offs {
				syscall.Pread(int(f.Fd()), b, o)
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / reps
		fmt.Printf("pagecache warm 512x4K pread: %.3f ms/layer  %.0f MB/s\n", ms, 512*bs/1e6/(ms/1000))
		f.Close()
	}

	// Cold O_DIRECT reads, QD=1.
	{
		fd, err := syscall.Open(*path, syscall.O_RDONLY|syscall.O_DIRECT, 0)
		if err != nil {
			fmt.Println("open O_DIRECT:", err)
			return
		}
		fadviseDontNeed(fd, 0, size)
		b := alignedBuf(bs)
		const reps = 16
		t0 := time.Now()
		for r := 0; r < reps; r++ {
			for _, o := range offs {
				n, err := syscall.Pread(fd, b, o)
				if err != nil || n != bs {
					fmt.Println("pread:", n, err)
					return
				}
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / reps
		fmt.Printf("NVMe O_DIRECT 512x4K QD=1: %.3f ms/layer  %.0f MB/s  %.1f us/read\n",
			ms, 512*bs/1e6/(ms/1000), ms*1000/512)
		syscall.Close(fd)
	}

	// Cold O_DIRECT reads, QD=8 (8 goroutines, separate fds).
	{
		const qd = 8
		fds := make([]int, qd)
		for i := range fds {
			fd, err := syscall.Open(*path, syscall.O_RDONLY|syscall.O_DIRECT, 0)
			if err != nil {
				fmt.Println("open O_DIRECT:", err)
				return
			}
			fadviseDontNeed(fd, 0, size)
			fds[i] = fd
		}
		const reps = 16
		var wg sync.WaitGroup
		t0 := time.Now()
		for r := 0; r < reps; r++ {
			// 512 reads split over qd workers, each worker does its share sequentially
			for g := 0; g < qd; g++ {
				wg.Add(1)
				go func(g int) {
					defer wg.Done()
					b := alignedBuf(bs)
					defer syscall.Munmap(b)
					for i := g; i < len(offs); i += qd {
						n, err := syscall.Pread(fds[g], b, offs[i])
						if err != nil || n != bs {
							fmt.Println("pread:", n, err)
							return
						}
					}
				}(g)
			}
			wg.Wait()
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / reps
		fmt.Printf("NVMe O_DIRECT 512x4K QD=8: %.3f ms/layer  %.0f MB/s  %.1f us/read\n",
			ms, 512*bs/1e6/(ms/1000), ms*1000/512)
		for _, fd := range fds {
			syscall.Close(fd)
		}
	}
}
