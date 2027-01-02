# GGUF fail-closed guards (mixed MoE gate/up, M-RoPE section_order)

Small host-side load-time guards that prevent silently misreading a GGUF whose
metadata/tensor layout does not match what the kernels assume. No GPU kernels or
runtime defaults change; XeBit3 safetensors checkpoints are untouched.

## Split MoE `ffn_gate_exps` / `ffn_up_exps` type and shape

`shared/gguf.hpp` parses all GGUF shards and then validates every layer that has
both `ffn_gate_exps.weight` and `ffn_up_exps.weight` (rather than a fused
`ffn_gate_up_exps.weight`):

- both tensors must have identical `n_dims`/`ne[0..3]` shape;
- both tensors must have the same GGML type.

A mismatch rejects the model at load with an error naming both tensors and both
types. The MoE kernels (`launch_moe_ffn`, `launch_moe_gate_up_act`,
IQ/XeBit paths) take a single gate/up type, so mixed quant pairs would otherwise
be read with the gate type. This is the fail-closed slice of upstream
`steveseguin/b70-optimization-lab` commits `b64a87099` / `8ee2efeea` (full
per-tensor mixed gate/up kernels are P3 and are not ported here).

## M-RoPE `rope.section_order`

`GGUFFile::finalize_config()` parses `<arch>.rope.dimension_sections` into
`ModelConfig::rope_sections`; `qwen4exp` vision M-RoPE consumes those sections
in `Qwen4Graph::attach_vision()` with the fixed `t/h/w/e` (`zyxt`) order.
`check_mrope_section_order()` in `shared/gguf.hpp` is called after GGUF load in
`b70-engine/src/engine.hpp`:

- `qwen4exp` with non-empty `rope.dimension_sections`:
  - missing `<arch>.rope.section_order` -> startup warning, default `zyxt`;
  - `zyxt` -> accepted;
  - bounded printable identifier other than `zyxt` -> rejected (`Conflict`);
  - non-identifier (empty, >64 chars, control/whitespace/non-ASCII/punctuation)
    -> rejected (`InvalidString`, message reports only the length).
- other architectures (including `qwen35`/`qwen35moe`, which do not consume
  `rope_sections` in this tree) -> not applicable (`Ok`).

Mirrors upstream `6c027b53e` / `6db478aa6` for the M-RoPE consumer present in
this fork.

## Tests

`b70-engine/tests/gguf_fail_closed_guards_cpu_test.cpp` (host-only, no GPU/SYCL)
covers the helper directly and through synthetic GGUF files: same-type/same-shape
split pairs accepted, mixed types and shape mismatches rejected, `section_order`
warn/accept/conflict/invalid cases, and GGUF metadata parsing. CI runs it in the
static host-only suite.
