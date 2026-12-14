package zebin

import (
	"bytes"
	"debug/elf"
	"fmt"
	"strconv"
	"strings"
)

// Kernel is the subset of one .ze_info kernel record needed for the spill
// gate. Sizes are bytes as emitted by ocloc/IGC (metadata version 1.62).
type Kernel struct {
	Name              string
	GRF               int
	SIMD              int
	SLM               int
	Spill             int
	Private           int
	Scratch           int
	EUThreads         int
	IndirectStateless int
	DPAS              bool
}

// ZeInfoText returns the .ze_info section of one Zebin ELF image as text.
func ZeInfoText(data []byte) (string, error) {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("open Zebin: %w", err)
	}
	defer f.Close()
	sec := f.Section(".ze_info")
	if sec == nil {
		return "", fmt.Errorf(".ze_info section not found")
	}
	b, err := sec.Data()
	if err != nil {
		return "", fmt.Errorf("read .ze_info: %w", err)
	}
	return string(b), nil
}

// ParseZeInfo parses the kernels block of a .ze_info YAML section. The
// kernels_misc_info block repeats the kernel names with argument metadata and
// is ignored. Spill/private live in execution_env; scratch is the size of the
// per_thread_memory_buffers entry with type scratch.
func ParseZeInfo(text string) []Kernel {
	var out []Kernel
	var cur *Kernel
	section := ""
	bufType := ""
	inKernels := false
	flush := func() {
		if cur != nil {
			out = append(out, *cur)
			cur = nil
		}
	}
	for _, raw := range strings.Split(text, "\n") {
		line := strings.TrimRight(raw, "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || trimmed == "---" {
			continue
		}
		if !strings.HasPrefix(line, " ") {
			if trimmed == "kernels:" {
				inKernels = true
				continue
			}
			inKernels = false
			flush()
			section = ""
			continue
		}
		if !inKernels {
			continue
		}
		if strings.HasPrefix(line, "  - name:") {
			flush()
			cur = &Kernel{Name: fieldValue(trimmed, "- name:")}
			section = ""
			continue
		}
		if cur == nil {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " "))
		if indent == 4 && strings.HasSuffix(trimmed, ":") {
			section = strings.TrimSuffix(trimmed, ":")
			bufType = ""
			continue
		}
		switch section {
		case "execution_env":
			if indent != 6 {
				continue
			}
			key, val, ok := splitField(trimmed)
			if !ok {
				continue
			}
			switch key {
			case "grf_count":
				cur.GRF = atoi(val)
			case "simd_size":
				cur.SIMD = atoi(val)
			case "slm_size":
				cur.SLM = atoi(val)
			case "spill_size":
				cur.Spill = atoi(val)
			case "private_size":
				cur.Private = atoi(val)
			case "eu_thread_count":
				cur.EUThreads = atoi(val)
			case "indirect_stateless_count":
				cur.IndirectStateless = atoi(val)
			case "has_dpas":
				cur.DPAS = val == "true"
			}
		case "per_thread_memory_buffers":
			if indent < 6 {
				continue
			}
			switch {
			case strings.HasPrefix(trimmed, "- type:"):
				bufType = fieldValue(trimmed, "- type:")
			case strings.HasPrefix(trimmed, "type:"):
				bufType = fieldValue(trimmed, "type:")
			case strings.HasPrefix(trimmed, "size:"):
				if bufType == "scratch" {
					cur.Scratch += atoi(fieldValue(trimmed, "size:"))
				}
			}
		}
	}
	flush()
	return out
}

func fieldValue(line, key string) string {
	i := strings.Index(line, key)
	if i < 0 {
		return ""
	}
	return strings.TrimSpace(line[i+len(key):])
}

func splitField(s string) (string, string, bool) {
	i := strings.IndexByte(s, ':')
	if i < 0 {
		return "", "", false
	}
	return strings.TrimSpace(s[:i]), strings.TrimSpace(s[i+1:]), true
}

func atoi(s string) int {
	v, _ := strconv.Atoi(strings.TrimSpace(s))
	return v
}
