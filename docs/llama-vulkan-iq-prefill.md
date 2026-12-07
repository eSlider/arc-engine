# Prefill on DG2: why llama.cpp Vulkan is slow with IQ quants, and what to try

Companion to [llama-sycl-dg2.md](llama-sycl-dg2.md). Decode on the A770M is fine;
prefill is the gap.

## Measurements

Same card (A770M). IQ2_S row matches the serve-default band in
`llama-sycl-dg2.md` (`-ub`/`-b` 2048). OpenVINO row is a dense 8B int4 IR path
— not the same model — shown only as an upper bound on what this GPU can do
when tensor cores are used.

| Model / quant | Engine | Prefill | Decode |
|---|---|---|---|
| Qwen4-35B-A3B `IQ2_S` | llama.cpp Vulkan | **400–435 tok/s** (9K, ub 2048) | **26–31 tok/s** |
| Qwen3-8B `Q4_K_M` | llama.cpp Vulkan | 547 tok/s (2K) | 49 tok/s |
| Qwen3-8B int4 IR | OpenVINO GenAI | **4852 tok/s** (2K) | 45 tok/s |

Decode is memory-bound. Prefill differs by ~9× between Vulkan Q4_K_M and
OpenVINO on the 8B. The cause is not a missing driver extension: the A770M
reports both paths llama.cpp needs.

```
VK_KHR_cooperative_matrix                     : extension revision 2
VK_NV_cooperative_matrix2                     : extension revision 2
VK_KHR_shader_integer_dot_product             : extension revision 1
```

## Where llama.cpp uses (and does not use) the tensor cores

- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp:642` only builds
  the integer-dot matmul (`mul_mmq.comp`) for
  `is_legacy_quant || is_k_quant || mxfp4 || iq3_s || iq4_nl || iq4_xs`.
- Everything else with a codebook (`iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`,
  `iq2_s`) goes through `is_lut_quant` → `mul_mm.comp` with
  `DATA_A_*` LUT decode and **fp16 math** (`_f16` variants). No DPAS, no int8.
- Pipeline registration mirrors that list: `sg_create_mmq(...)` entries exist
  for `iq3_s` and `iq4_xs` only (`ggml-vulkan.cpp:3268-3355`), and
  `std430_size`/`lut_size` switches (`:1847-1935`) only cover those.

Our GSQ-RCO `IQ2_S` build is IQ1/IQ2 for every routed expert (the bulk of the
weights) plus IQ4_XS/Q4_K/Q5_K/Q6_K for dense tensors. So during prefill almost
all flops run in fp16 SIMT instead of XMX — the same class of miss that leaves
Vulkan far behind OpenVINO's int4 IR path on the dense 8B.

## Experiment A (cheap, no shader work): quantize to an MMQ-eligible type

`llama-quantize --allow-requantize IQ2_S → Q2_K` produces a file whose expert
tensors are Q2_K, which *is* in the MMQ list, so prefill should jump if the
hypothesis is right.

```bash
llama-quantize --allow-requantize \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-Q2K-Q2_K.gguf Q2_K 8
```

Caveats: requantizing from an already-quantized file degrades quality twice
(`IQ2_S` → `Q2_K` is not the same as BF16 → `Q2_K`), and it changes what the
model answers. Use it to measure prefill only; if it pays, rebuild `Q2_K` from
the BF16 checkpoint properly.

**Status: not measured yet** on this box (needs a free A770M + server restart).

## Experiment B (the real fix): LUT quants on the int/dot path

Add `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s` to the MMQ/coopmat path:

1. `vulkan-shaders-gen.cpp`: extend the MMQ condition at line ~642.
2. `mul_mmq.comp`: add a LUT binding + grid lookup so the codebook decode
   writes int8 tiles (the shader currently has no LUT buffer at all), and map
   `QUANT_R_MMQ` for the 8-value IQ groups.
3. `ggml-vulkan.cpp`: `std430_size`/`lut_size` cases for those block layouts
   (`iq2_s` 8 KB grid, `iq2_xs`/`iq2_xxs` 8 KB, `iq1_s`/`iq1_m` 512 B/2 KB),
   plus `sg_create_mmq` pipeline entries next to `iq3_s`/`iq4_xs`.
4. Verify bit-exactness against the fp16 path (`llama-bench` pp only) before
   trusting it; the dequant order matters for the int8 tile assembly.

Effort: several days for someone comfortable with the Vulkan backend, plus
regression runs on Xe2 (B580) so the server path does not regress there.
Expected gain if it works: **2–4×** prefill (the OpenVINO delta is 4–9×, and
some of it is also XMX on int4 rather than int8). **Not done.**

## Experiment C (not recommended)

Dequantize IQ weights to Q4_K/Q5_K at load: Q4_K of this model is ~21 GiB, does
not fit the 16 GiB card, and would turn a bandwidth problem into an OOM.

## A/B commands (need a server restart)

Override the model with `ARC_MODEL` (do not hard-code lab paths in scripts):

```bash
# baseline (current IQ2_S)
scripts/llama-serve.sh
python3 scripts/bench-serve.py --sweep 2048,8192

# Experiment A (after llama-quantize)
ARC_MODEL=/path/to/Qwen4-35B-A3B-Q2K-Q2_K.gguf scripts/llama-serve.sh
python3 scripts/bench-serve.py --sweep 2048,8192
```

Leave a running agent server alone; schedule these when the A770M can be freed.
