---
type: explanation
status: current
subject: engine
---

# Muse Glimmer 1.5 30B — architecture / feasibility audit for 2× Arc B580 (#207)

Status: **benchmark-gated conditional GO; no native port in this slice.** This document is a
public-source audit of Meta's Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`,
Apache-2.0, December 2026) against public `main` `55e72ee`. No engine code, kernels, defaults,
formats, snapshots or configs change. No model weights were downloaded and no GPU window was
used. Part of epic #101.

Vendor quality numbers are strong (model card: AA Intelligence Index 34 vs 25 for
Qwen4-35B-A3B; DeepSWE 74.1 vs 63.0; Terminal-Bench 34.9 vs 21.2 — vendor-reported, not
independently verified), but dense 30B is far heavier per token than Qwen4 A3B. The
recommendation is a measured llama.cpp benchmark on 2× B580 before committing to the
28–40 dev-day port.

## 1. Facts (`FACT-MG-*`)

| ID | Fact | Source |
|---|---|---|
| FACT-MG-1 | LLM is a 52-layer dense causal transformer, hidden 6656, FFN 19968 (SwiGLU), 32 Q / 2 KV heads (GQA 16:1), head_dim 128, no attention bias, vocab 202048, max positions 1,048,576, untied embed/lm_head. Layer pattern `[Local, Local, Local, Global]`; 39 SWA-2048 local layers and 13 global layers at indices `3, 7, ..., 51`. | `config.json`, model card |
| FACT-MG-2 | Attention is output-gated: `sigmoid(gate_proj(x_norm)) * attn_out` before `o_proj`; Q and K pass a **weightless** RMSNorm (head_dim, eps 1e-5); Q is then multiplied by `qk_scale_factor = 3.87` (effective score scale `3.87/sqrt(128) = 0.34206`). Block norms are **centered** RMSNorm (`1 + weight`); input/pre-FFN norms use eps 1e-5, post-attention/post-FFN norms use eps 1e-8 and wrap sublayer outputs before residual add. Final logits are pre-scaled by `output_multiplier = 0.19611613513818404` then softcapped `20 * tanh(logits * mult / 20)`. | Transformers `modeling_muse_glimmer.py` |
| FACT-MG-3 | Global layers are NoPE (`layer_rope_theta` is `0` on layers 3, 7, ..., 51); local layers use RoPE θ=500000 (default NeoX-half rotation). | `config.json`, `modeling_muse_glimmer.py` |
| FACT-MG-4 | QAT INT4 scheme: asymmetric fractional 4-bit weights, group size 256, FP16 scale + FP16 fractional offset; dynamic per-token symmetric INT8 activations (`[-127,127]`, FP16 scale); global-layer KV asymmetric INT4 group 32, local-layer KV BF16/FP16. Packed safetensors layout: `weight_packed [N,K/2]`, `weight_scale` and `weight_offset [N,K/256]`, low-nibble-even-column packing, q/k rows in half-split order. Norms and `vision_projection` are unquantized. Official GGUF Q4_K preserves the exact trained 4-bit codes by replicating each group-256 scale/offset across sub-blocks. | `qat_quantization_spec.json`, `packed_quant_config.json`, `GETTING_STARTED.md` |
| FACT-MG-5 | Parameters: LLM 27,854,780,928; vision+adapter+projection 1,921,845,760; total 29,776,626,688. Artifact sizes: official GGUF LLM Q4_K 15.686 GB (14.61 GiB), drafter Q4_K 1.884 GB (1.75 GiB), vision mmproj 1.664 GB (1.55 GiB), total 19.235 GB (17.91 GiB). Packed INT4 safetensors: LM 14.365 GB + vision/adapters 1.655 GB = 16.020 GB (14.92 GiB), drafter 1.750 GB (1.63 GiB). UD-Q4_K_XL LLM 15.686 GB; UD-IQ4_XS LLM 15.679 GB (requantized from BF16, not the exact QAT grid). | HF config/API tree, safetensors headers |
| FACT-MG-6 | DFlash2 drafter (`DFlash2DraftModel`): ~2.77B params, E=6656, F=19968, 5 sliding-window-2048 layers, 32 Q / 8 KV heads, HD=128, block_size **16** (anchor + 15 mask slots), mask token 201818, target taps layers `[1, 13, 25, 37, 49]`, selector rank 256 / top-16, conv kernel 2 / group 16, `fc [6656, 33280]`, predecessor/successor codebooks `[202048, 256]`; QAT W4A16 group 256 on 36 matrices, BF16 activations and KV, output multiplier 1.0, no softcap. | `-assistant/config.json`, `-INT4-assistant/packed_quant_config.json`, model card, tensor headers |
| FACT-MG-7 | Vision encoder: ViT-G/14, 50 layers, width 1536, 16 heads (HD 96), FF 8960, patch 14, temporal patch 2 (input 1176), 37 window-attention + 13 full-attention layers (full indices 3, 7, ..., 47, 49), axial 2D RoPE (θ=10000), learned 32×32 position table with zero-padded bilinear interpolation, LayerNorm with bias (eps 1e-5), GELU. 2×2 pixel shuffle 6144 → adapter fc1 4096 → GELU → fc2 4096 → GELU → projection 6656 → weightless RMSNorm. Mixed PTQ: INT4 affine group 32 (q, k, o, fc1) + INT8 symmetric group 32 (v, fc2), `Q4_1` / `Q8_0` in GGUF; max 4096 visual tokens/image; video supported (temporal patch 2, compression ratio 4). | `config.json`, `processor_config.json`, `modeling_muse_glimmer.py`, `packed_quant_config.json` |
| FACT-MG-8 | Existing engine reuse: Q4_K/IQ4_XS dense GEMV + XMX prefill (`shared/xe2_gemv.hpp`; all hidden/FFN dims are multiples of 256); weightless head RMSNorm (`launch_head_rmsnorm(nullptr)`); GQA attention with arbitrary scale and `swa_window` (`launch_gqa_attn_impl`); `launch_mul_sigmoid_gate`; `launch_swiglu`; `launch_logit_softcap`; TP=2/4 patterns in `dense_graph.hpp`/`qwen35_graph.hpp`; GGUF reader; DFlash2 host contract/kernels (`qwen4_dflash2*.hpp`); ViT ops (`shared/xe2_vit_ops.hpp`), vision card selector and `--vision` plumbing; AEB1 snapshot container and host LRU (`shared/base_snapshot.hpp`, `shared/checkpoint.hpp`). | Source audit of public `55e72ee` |
| FACT-MG-9 | Engine gaps: no `muse_glimmer` arch/graph; no centered RMSNorm (pre-bake `1+w` possible) or mixed 1e-5/1e-8 norm eps; no logit `output_multiplier`; no per-layer NoPE (global layers still get RoPE in `gemma4_graph`); no SWA ring (Gemma4 allocates full context per layer); no global asymmetric INT4 gs32 KV on main (only f16/q8_0; `GGML_Q4_1` is declared but not implemented in `xe2_gemv`); ViT GEMM accepts only F32/F16/BF16; DFlash2 constants are Qwen4-specific and verify paths assume ≤8 rows; snapshot payload/header is Qwen4-specific; Qwen4 drafter is replicated per rank; Gemma4 is single-card only. | Source audit of public `55e72ee` |
| FACT-MG-10 | KV/memory arithmetic: global INT4 gs32 = 4.0625 KiB/token (Q8_0 6.906, F16 13); local SWA ring = 78 MiB fixed for window 2048 (full-context local would be 39 KiB/token = 4.88 GiB @128K, 39 GiB @1M). Total weights+KV with INT4 global KV: LLM only 15.19/15.70/18.75 GiB at 128K/262K/1M; +drafter 16.95/17.46/20.50; +drafter+vision 18.50/19.01/22.05; with Q8_0 global and all components 19.22/19.72/24.90 GiB. Scratch/workspace and driver memory are extra. | Derived from FACT-MG-1..7 |
| FACT-MG-11 | Measured baselines on 2× B580 (Qwen4-35B-A3B): 87.1 tok/s plain decode (`UD-IQ4_XS`, 4K), 147.3 tok/s MTP1, 110.3 tok/s DFlash2; prefill 867–1093 tok/s; 262K fits at 20–22 GiB. Dense 27B Q4_K on 2× B70: ~23.6 tok/s. Theoretical dense 30B Q4_K decode ceiling on 2× B580 at ~0.9 TB/s aggregate is ~58 tok/s (17 ms/token). | `docs/benches.md`, `README.md`, `b70-engine/README.md` |
| FACT-MG-12 | Upstream llama.cpp status on 2027-01-02: vision/video PR #35153 merged 2026-12-18; hybrid SWA KV cache PR #35154 open; fractional Q4 type PR #35521 open; alternative SWA cache flags PR #35442 open; mtmd position-interpolation fix PR #36532 open; several drafter CUDA/Metal issues open (not B580-specific). | GitHub PR/issue API |

## 2. Open questions (`OPEN-MG-*`)

- **OPEN-MG-1:** Actual llama.cpp performance on 2× B580 for official Q4_K / UD-Q4_K_XL / UD-IQ4_XS: decode, prefill, 128K/262K/1M capacity and drafter acceptance. No GPU run in this slice.
- **OPEN-MG-2:** Official GGUF Q4_K metadata/tensor layout loaded by `arc-engine` (arch keys, per-layer NoPE/RoPE, tokenizer 202048, QK scale, logit multiplier). Not downloaded/loaded.
- **OPEN-MG-3:** Official `mmproj` tensor types and exact tile layout (Q4_1/Q8_0) versus the ViT path; quantized ViT GEMM or loader strategy.
- **OPEN-MG-4:** 1M capacity with LLM + drafter + vision: requires host-RAM/transient vision, sharded/offloaded drafter, or smaller quant. Per-card budget with drafter replication and vision on card 0 is the binding constraint.
- **OPEN-MG-5:** Independent quality/acceptance on coding/agent prompts versus vendor claims; quality of GGUF Q4_K vs INT4 reference and of requantized third-party IQ4_XS.
- **OPEN-MG-6:** Exact `docs`/serve chat template and tool-call format integration (`<atem:function_calls>`, `<|start|>`, `<|message|>`, `<|eot|>`, `<|eom|>`) effort.
- **OPEN-MG-7:** Snapshot schema for hybrid KV: SWA ring position + global int4 KV + drafter ring; AEB1 header versioning/generic segments.
- **OPEN-MG-8:** Vocab-202048 head/TP2 shard alignment and XMX tile constraints in the dense LM head.

## 3. Reuse vs new work

| Area | Reuse | New / gap | Estimate |
|---|---|---|---|
| Dense text graph | `shared/xe2_gemv.hpp` Q4_K/IQ4_XS decode + XMX prefill; `shared/gguf.hpp`; TP2/4 patterns from `dense_graph`/`qwen35_graph` | `muse_glimmer` config fields + arch dispatch; new dense graph (hidden 6656, 52 layers, TP=2); centered norms via pre-baked `1+w`, mixed eps, logit multiplier, per-layer NoPE, output-gate projection, scale 3.87, vocab-202048 head/TP2 handling | 6–8 d |
| Hybrid KV | `launch_gqa_attn_impl` (arbitrary scale + `swa_window`), f16/q8_0 KV paths, paged/ring ideas in Qwen4/VMM | 39-layer SWA-2048 ring; 13-layer global asymmetric INT4 group-32 KV (codes + f16 scale/offset) write/dequant/read; ring-aware attention (single + chunk prefill); optional q8_0 global fallback | 5–7 d |
| DFlash2 B=16 | `qwen4_dflash2_host.hpp` candidate order/top-16 merge/selector walk; `qwen4_dflash2.hpp` kernel patterns and validation; safetensors/GGUF readers | Parameterize/new geometry for E=6656, F=19968, HQ=32, HKV=8, B=16, vocab 202048, mask 201818, taps `[1,13,25,37,49]`, `fc` 33280→6656; tap capture in target graph; verify M=16 (existing paths assume ≤8 rows); drafter sharding/offload (1.75 GiB replicated per rank is expensive) | 5–7 d |
| Vision | `shared/xe2_vit_ops.hpp` (GEMM/GELU/attention), `qwen35_vision.hpp` patterns, `shared/vision_card.hpp`, `--vision` plumbing | New 50-layer ViT geometry (C1536/HD96/FF8960/PS14/temporal2), window-attention permutation, axial 2D RoPE, 32×32 position interpolation, adapter/projection + weightless norm, video path; quantized (Q4_1/Q8_0) ViT weight path | 8–12 d |
| Snapshots / serve | `shared/base_snapshot.hpp` AEB1 container (magic/version/CRC32C/atomic/O_DIRECT), `shared/checkpoint.hpp` LRU, base/ckpt serve plumbing | Versioned payload/header for SWA ring + global int4 KV + position + drafter ring; remove `qwen4exp`-only gates; serve/chat template integration | 4–6 d |
| Optional QAT/XeBit | `shared/safetensors.hpp`, XeBit loader patterns | Direct fractional_q4 gs256 loader or dense XeBit repack (saves ~1.36 GiB vs Q4_K); unnecessary if GGUF Q4_K path works | 3–5 d |

Engineering estimates (not measured): text + hybrid KV + drafter + snapshots ≈ 20–28 dev-days; adding vision ≈ 28–40 dev-days; optional QAT/XeBit +3–5 dev-days.

## 4. Memory budget

Weights: official GGUF Q4_K total **17.91 GiB** (14.61 LLM + 1.75 drafter + 1.55 vision); packed INT4 safetensors total 16.55 GiB (14.92 LM+vision + 1.63 drafter). B580 nominal 24 GB total (2×12 GB); practical usable is lower after driver/workspace.

KV (BF16 local ring + global at stated format, total across both cards):

| Context | Global INT4 gs32 + SWA ring | Global Q8_0 + SWA ring | Global F16 + SWA ring |
|---:|---:|---:|---:|
| 128K | 0.584 GiB | 0.939 GiB | 1.701 GiB |
| 262K | 1.092 GiB | 1.803 GiB | 3.326 GiB |
| 1M | 4.139 GiB | 6.982 GiB | 13.076 GiB |

Total weights + KV (GiB, excluding scratch/workspace):

| Stack | 128K | 262K | 1M |
|---|---:|---:|---:|
| LLM only + INT4 global KV | 15.19 | 15.70 | 18.75 |
| LLM + drafter + INT4 global KV | 16.95 | 17.46 | 20.50 |
| LLM + drafter + vision + INT4 global KV | 18.50 | 19.01 | 22.05 |
| LLM + drafter + vision + Q8_0 global KV | 19.22 | 19.72 | 24.90 |

Notes:

- TP=2 is mandatory: LLM Q4_K alone is 14.61 GiB > one 12 GB card.
- 1M with all three components does not fit 24 GB with INT4 KV plus scratch; 262K is tight. Q8_0 global KV at 1M with all components is 24.90 GiB before scratch — no fit.
- Per-card matters: Qwen4's DFlash2 trunk is replicated per rank (1.75 GiB/card for Muse), and vision on card 0 adds 1.55 GiB. At 262K with all three, card 0 ≈ 11.2 GiB + scratch, bordering 12 GB; 1M exceeds it. Mitigations: host-RAM/transient vision, sharded/offloaded drafter, smaller quant (UD-IQ3_M 13.35 GB), or run text-only at 1M.

## 5. Expected speed and benchmark-first plan

Measured Qwen4 A3B baseline (2× B580): 87.1 tok/s plain / 147.3 MTP1 / 110.3 DFlash2, prefill 867–1093 tok/s (FACT-MG-11). Muse dense 30B estimate (not measured): 15.7 GB weights per decode token, theoretical ceiling ~58 tok/s at ~0.9 TB/s aggregate; realistic **15–35 tok/s plain**, **25–50 tok/s with DFlash2** (B=16 verify is compute-heavy; acceptance-dependent), prefill **~100–250 tok/s** — roughly 4–8× slower than Qwen4 A3B. Use only as prioritization input; OPEN-MG-1 must measure it.

Benchmark plan (GPU window, not run here):

1. Pin a llama.cpp build; track upstream PRs #35153 (merged), #35154 (open hybrid SWA KV), #35521 (open Q4_F), #35442 (open SWA cache flags).
2. Text-only official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` at 4K/32K/128K/262K; A/B `UD-Q4_K_XL` and `UD-IQ4_XS`; record decode/prefill tok/s, VRAM, and a small coding/agent quality set.
3. Full stack with model-card flags: `--mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 -ngl 999 -fa on`; if a #35154 build is used, add `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`.
4. Staged port only after gates: (1) text-only graph + TP2 + GGUF parity; (2) SWA ring + global INT4 KV; (3) DFlash2 B=16; (4) vision; (5) AEB1 snapshots/serve; optional QAT/XeBit.

## 6. Go / no-go criteria

**GO for the port after benchmark** if all hold:

- official GGUF Q4_K text-only on 2× B580 reaches ≥15 tok/s plain decode (or ≥25 tok/s with DFlash2) on natural text and ≥100 tok/s prefill;
- 262K fits in 24 GB with the intended hybrid KV (INT4 global + SWA ring); 1M is at least reachable text-only;
- DFlash2 B=16 acceptance ≥2.5–3 tokens/block on natural text;
- quality on a small agent/coding prompt set is consistent with the vendor claims.

**NO-GO / defer** if dense decode is <10–12 tok/s, 262K cannot fit without dropping drafter or vision, quality regresses, or 28–40 dev-days is not justified against improving Qwen4 A3B.

## 7. Audit card

- **Claim:** Muse Glimmer 1.5 30B is technically feasible on 2× B580 as a new native dense graph with hybrid SWA/INT4 KV, optional DFlash2 B=16 and ViT, but full port work should start only after a llama.cpp benchmark clears the speed/memory gates; 1M with LLM+drafter+vision does not fit 24 GB without offload.
- **Premises:** FACT-MG-1..12.
- **Inference:** deduction from public config/Transformers source and byte arithmetic; analogy for dense throughput from measured dense 27B Q4_K and Qwen4 A3B baselines.
- **Gaps:** OPEN-MG-1..8.
- **Counter:** lower-than-estimated llama.cpp dense decode (<10 tok/s) or a quant/format quality regression would flip this to NO-GO; high DFlash2 acceptance would reduce the speed penalty.
- **Verdict:** accept as conditional GO (benchmark-first); no native port in this slice.

## 8. Public references

- Model card / `config.json` / `GETTING_STARTED.md`:
  `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B`
- INT4 spec/layout:
  `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4` (`qat_quantization_spec.json`, `packed_quant_config.json`)
- GGUF release: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`
- Drafter: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant`,
  `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`
- HF Transformers Muse modeling:
  `https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py`
- llama.cpp: PRs #35153, #35154, #35521, #35442, #36532
- Local baselines: `docs/benches.md`, `README.md`, `b70-engine/README.md`

## 9. Validation

Docs-only audit; no engine/kernel/config/snapshot changes, no GPU run, no model download. `git diff --check` clean. CI carries the standard static + AOT build gates.
