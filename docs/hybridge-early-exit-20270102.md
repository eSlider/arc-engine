---
type: explanation
status: current
subject: engine
---

# HyBridge early-exit prefill for hybrid linear-attention LLMs — audit (NO-GO)

Status: **clean negative / no-go for the current serving-only scope**. No engine,
kernel, checkpoint, config or production-default change is proposed. No GPU
window was used and no model weights were downloaded. Part of epic `#101`; does
not reopen the closed prefill/kernel slices `#182`/`#183`/`#189`/`#193` or the
open epics `#73`/`#101`.

Paper: **"Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid
Linear-Attention LLMs"**, Yunjia Xi, Di Yin, Qiang Lin (Tencent Youtu Lab),
**arXiv:2612.50393v1** (cs.CL, submitted 2026-12-31).
Code link in the paper: `https://github.com/Tencent/TencentHyBridge`.

## 1. What the paper proposes

HyBridge is an **end-to-end pretraining architecture**, not an inference-time
optimization of a frozen checkpoint. It splits a hybrid linear-attention model
at depth `s = L/2` (default) and changes how every cache above `s` is written:

- **Share the Cache (full-attention layers `l >= s`).** Every upper full-attention
  layer skips its own K/V projections and reads the KV cache of layer `m`, the
  last full-attention layer below `s`. Each upper layer keeps its own `W_Q`/`W_O`
  and residual stream.
- **Rewrite the State (linear-attention layers `l >= s`).** Every upper linear
  layer replaces its write input `H_l` with the split-point hidden state `H_s`:
  it applies a per-layer RMSNorm (`Norm_l(H_s)`), its own write projections and
  K-tap causal short convolutions (K/V branch), and recurses its own
  layer-specific Gated DeltaNet/KDA state. Queries and readout still use the
  layer's own residual input.
- **Remove query-side short convolutions in the upper half.** A query-side causal
  convolution would couple the final token's upper-layer query to earlier
  tokens' upper-layer outputs and block single-token early exit, so the upper
  half uses `q_t = W_Q x_t` without the query convolution. K/V short convolutions
  remain.
- **Three-stage prefill.** Stage 1: lower half processes all `T` prompt tokens
  and produces `H_s`. Stage 2: upper linear layers batch-write their final
  recurrent states from `H_s` (shared upper full-attention layers need no
  writes), with fused cross-layer short convolutions and recurrences. Stage 3:
  only the final prompt token runs the full upper half (equivalent to one decode
  step). Requests needing non-final prompt log-probabilities fall back to full
  prefill.

For a **HyBridge-trained** model this prefill is mathematically equivalent to its
full forward pass (bf16 kernel-path rounding only), and it halves full-attention
KV memory at the default `s = L/2`. Single-request prefill wall time drops to
roughly half of vanilla at long context, and decode FLOPs are unchanged.

### Training requirement (decisive)

HyBridge is **trained from scratch** with paired vanilla/HyBridge runs. The
paper explicitly states:

- "HyBridge is an end-to-end pretraining architecture rather than an
  inference-time approximation."
- Shared KV gradients flow back into layer `m`, and write gradients from all
  upper linear layers flow directly into `H_s`. Blocking either gradient path
  removes the gain; detaching the state path falls below vanilla.
- **Post-hoc conversion is tested and fails even with continued training:**
  converting a vanilla checkpoint to HyBridge mid-training at step 5,000 and
  continuing to step 9,536 degrades held-out text loss to `+0.0114` relative to
  vanilla.
- State-sharing ablation (1B, `s = 8`): shared linear state gives held-out
  `+0.0062` / WikiText PPL `16.60` (vanilla 16.54); rewritten state gives
  `-0.0138` / PPL `16.23`.
- Retaining the upper query short convolution both blocks single-token early
  exit and worsens loss (`-0.0115` vs `-0.0138` for HyBridge).
- Off-center split `s = 4` hurts quality (`+0.0097`); `s = 12` reduces both
  speedup and gain (`-0.0037`).

### Reported results (for reference, all on from-scratch trained models)

- 1B–9B, 3:1 linear:full layers, KDA + NoPE MLA backbone, MoE with 1 shared
  expert, 4-layer repeating pattern; 1B GDN variant also trained from scratch.
- Theoretical prefill FLOPs bound `1.72×` at 4K to `1.99×` at 1M for `s = L/2`
  (9B: `1.74×` to `1.99×`). Measured SGLang single-GPU prefill speedup on 9B:
  `1.67×` at 16K, `1.93×` at 256K, `1.95×` at 1M.
- Equal-KV online serving throughput `1.83×` (0.51 -> 0.94 req/s, 9B, 64K
  input); median TTFT at 1.0 req/s drops from 17.9 s to 1.4 s.
- Compute efficiency `1.065×–1.083×` across 1B–9B; 9B downstream average
  `34.81` vs `34.17` vanilla; RULER long-context continued pretraining average
  `71.1` vs `68.8` (64K +7.8, 128K +10.4).
- 32B-A4B (48 layers, gated residual + Engram): downstream average `47.86` vs
  `47.22` vanilla, compute efficiency `1.071×`, training step ~2.2% faster.

## 2. Compatibility audit vs Qwen4-35B-A3B (public engine)

Public model/engine facts (`b70-engine/src/models/qwen4_graph.hpp`,
`shared/xe2_ops.hpp`, `shared/checkpoint.hpp`):

- **Layer pattern:** 40 trunk layers at 3:1, i.e. 30 GDN linear-attention layers
  and 10 QSA full-attention layers, plus a separate QSA MTP layer at block 40.
  Layer indices with `(l + 1) % 4 == 0` (3, 7, ..., 39) are QSA. With the
  paper's midpoint split `s = 20`, the upper half is 15 GDN + 5 QSA layers; the
  last pre-split QSA layer is layer 19.
- **GDN query-side short convolution is part of the trained model.** Qwen4 GDN
  applies `ssm_conv1d` (kernel 4) to Q, K and V (`launch_conv1d_silu_split_strided`
  / `_wide`). HyBridge requires removing the upper query-side convolution, which
  changes the pretrained function and needs retraining; simply dropping it at
  inference is out-of-distribution.
- **QSA is sparse attention with a learned per-layer indexer, not MLA.**
  Each QSA layer owns `idx_q_proj` (4 heads x 128), `idx_k_proj`, a pooled
  `kpool = 4` key cache with RMSNorm + partial NEOX/M-RoPE at block boundaries,
  and exact radix top-2048-token (`512` pooled block) selection feeding direct
  sparse attention. The paper's shared-cache rule is validated on NoPE MLA with
  its own learned low-rank projections; sharing layer 19's KV cache across
  upper QSA layers would also have to define how each upper layer's learned
  indexer scores a shared key pool (different key projection, RoPE anchors and
  training distribution) and revisit `top_blocks` / `tile8` / TP exchange
  contracts. That is a new architecture + retraining problem, not a cache flag.
- **RoPE / vision / MTP.** Qwen4 QSA uses M-RoPE (rope_dim 64, 3D positions for
  vision tokens, Qwen35 vision path). The paper uses NoPE MLA and does not test
  RoPE/M-RoPE, image-token positions, or shared K/V across layers under
  multimodal positions. Layer 40 MTP and DDTree verify reuse exact per-layer
  trunk caches; upper-half state/KV sharing changes the speculative rollback and
  draft reuse contract.
- **Session/checkpoint layout.** `shared/checkpoint.hpp` stores per-layer
  running state (~151 MiB per checkpoint at TP=2 for Qwen4-35B-A3B): every QSA
  layer's KV pages, every GDN layer's conv + SSM state, unfinished QSA block raw
  keys and the MTP pending hidden state. HyBridge removes half of the QSA KV
  layers and ties upper GDN states to `H_s`, which changes the checkpoint /
  prefix-cache / session-tree byte layout and invalidation rules. Chunked
  prefill (~2K-token steps) also has to run the three-stage pipeline per chunk
  and keep prefix-cache hits consistent.
- **Our prefill bottleneck is different from the paper's FLOPs argument.**
  Production QSA is already sparse above 2,051 tokens (top-2048 + tail), not
  quadratic full attention. Public profiles: `qsa_attn` is ~14–16% of prefill
  wall and `qsa_idx*` ~3.3% at 60K / ~5.1% at 133K
  (`docs/qsa-fused-topk-778.md`); the GDN bucket is ~64 ms/step of ~486 ms
  `gpu_busy` at 60K MTP0 (`docs/gdn-fusion.md`). The paper's near-2× bound grows
  because lower-half quadratic attention dominates at long context; that term
  is much smaller in our sparse-QSA design, so even a retrained HyBridge-like
  Qwen4 would need a fresh FLOPs/wall-time accounting (OPEN).

### Can it be applied training-free to the frozen Qwen4 checkpoint?

No. For a frozen vanilla model, upper GDN states at the final token depend on
sequentially propagated upper-layer hidden states for every prompt position;
skipping them changes the recurrent state and therefore every decoded token.
Cross-layer KV sharing is exact only when upper keys/values are linear
transforms of layer `m`'s cache and the query/output projections absorb the
difference (Proposition 1); pretrained upper QSA projections were not trained
that way, and the paper's own ablation shows state sharing degrades quality and
post-hoc conversion even with continued training degrades loss. There is no
distillation/conversion procedure in the paper and no training infrastructure
for Qwen4 in this repository. The only training-free early-exit families
(CALM/LayerSkip-style dynamic decode skipping) are a different problem, alter
the output distribution, and do not target exact prefill/TTFT.

## 3. Host-only probe decision

No CPU probe was added. A synthetic GDN simulation could only reproduce the
paper's known Proposition 2 / state-sharing ablation; it cannot establish
quality of an untrained conversion on frozen Qwen4 weights, which is the only
deployment-relevant path available here. Building a probe would create an
artifact with no actionable go/no-go signal. No changes to tools, C++, kernels,
compose/configs, checkpoints or production defaults.

## 4. Audit card

- **Claim:** HyBridge (arXiv:2612.50393v1) is a promising from-scratch hybrid
  architecture but is not a training-free/opt-in serving improvement for the
  frozen public Qwen4-35B-A3B checkpoint; clean negative for this slice.
- **Premises:** arXiv:2612.50393v1 abstract/§3/§4.4/§4.5/Appendices A,F;
  `b70-engine/src/models/qwen4_graph.hpp` (40-layer 3:1 GDN/QSA layout, QSA
  indexer/top-k/RoPE, layer-40 MTP); `shared/xe2_ops.hpp` (kpool/QSA plan,
  GDN conv split); `shared/checkpoint.hpp` (per-layer state layout);
  `docs/gdn-fusion.md` and `docs/qsa-fused-topk-778.md` (public prefill
  profiles).
- **Inference:** deduction from the paper's mandatory from-scratch training and
  post-hoc conversion ablation, plus architecture/format mismatch for QSA/GDN
  and existing cache contracts.
- **Gaps:** no Qwen4-family retraining or conversion experiment exists; the
  actual Qwen4 wall-time benefit of a hypothetical retrained HyBridge variant
  is unmeasured because production QSA is sparse rather than quadratic; future
  Qwen4 successor checkpoints with HyBridge-style training are not checked.
- **Counter:** if a future Qwen4-family checkpoint were released already trained
  with shared KV / rewritten states (or a training budget for a small proxy
  model existed), the engine-side work would become relevant and could be
  re-evaluated as an opt-in multi-slice project.
- **Verdict:** reject for current scope (watch-only / clean negative).

## 5. Recommendation

Close this slice as a clean negative in epic `#101`. Revisit only if (a) an
open/frontier hybrid linear-attention checkpoint trained with cross-layer cache
sharing becomes a serving target with available weights, or (b) a training
pipeline for a Qwen4-architecture proxy is explicitly authorized. Neither is in
scope for the current engine/TTFT loop.
