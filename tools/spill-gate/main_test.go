package main

import "testing"

func TestClassifyMode(t *testing.T) {
	cases := []struct {
		name string
		want string
	}{
		{"_ZTSN3b7024GqaFlashAttn256Fa2KernelILb0EEE", "prefill"},
		{"_ZTSN3b7019GemmXeBit4XmxKernelILi4ELi8ELb1ELi256EEE", "prefill"},
		{"_ZTSZZN3b7022launch_gqa_attn_kernelILb0ELi8ELb1EEEv", "decode"},
		{"_ZTSN3b7024GemvXeBit4EsimdKernelILi1ELi32ELi4ELi4EEE", "decode"},
		{"_ZTSN3b7026MoeDownReduceScalarKernelIL13ELi128EEE", "decode"},
		{"_ZTSN3b7026MoeGroupedXmxGemmKernelILj8ELi4ELi8EEE", "prefill"},
		{"_ZTSN3b7012RmsNormKernelIfEEvPfi", "common"},
	}
	for _, tc := range cases {
		if got := classifyMode(tc.name); got != tc.want {
			t.Errorf("classifyMode(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}
}
