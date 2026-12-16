# XeDraft v2 / Glimpse v1 drafter contract (Qwen4-35B-A3B)

Research slice for `vad/e2b-tiler#754` (H1 from `#747`/`#619`). Source checkpoint:
`SergiioB/Glimpse-Qwen4-35B-A3B` (HF, 2026-12-14, commit `8b259dd6`), inspected
locally under `/tmp/opencode/xedraft-754/model` (not committed to the repo).

## Checkpoint facts

| item | value |
|---|---|
| files | `model.safetensors` 798,977,512 B; `config.json`; `dflash_vocab_map.i32` 262,144 B |
| SHA-256 | model `08b9d6fe…92fb`, vocab map `6fb59a10…6538` |
| config | `architectures: ["XeDraftModel"]`, `model_type: "xedraft"`, `torch_dtype: bfloat16` |
| geometry | 5 layers, H=2048, I=6144, 16/2 heads, head_dim 128, RoPE theta 1e7, eps 1e-6, vocab 248,320 |
| `xedraft_config` | `format_version: 2`, `block_size: 8`, `conv_group_size: 16`, `injection_transfer: elementwise_gate`, `compact_vocab_size: 65536`, `target_vocab_size: 248320`, `num_target_layers: 40`, `target_layer_ids: [19,23,27,31,35]`, `hint_max_len: 8`, `in_place_lm_head: true`, `other_bucket: true`, `context_window: 2048`, `confidence_temperature: per_depth`, `block_attention: causal_open`, `selector_top_k: 64`, `ar_decoder: gru_attn_v1`, `ar_dim: 256`, `ar_ffn_dim: 384`, `ar_heads: 4`, `ar_cal_hidden: 64`, `suffix_ring_cap: 16384`, `proposal_top_p: 0.95`, `min_hint_match: 3`, `copy_inject_min_len: 3`, `default_proj: w4a16` |
| tensors | **116** (91 BF16 + 25 F32), **397,869,712** parameters |

Tensor census:

- **9 global**: `fc.weight [2048,10240]`, `hidden_norm.weight`, `norm.weight`,
  `slot_embed.{hint_gate, hint_len_embed[8,2048], mask_embed, slot_pos_embed[8,2048]}`,
  `other_head.weight [1,2048]`, `confidence.temperature [8]` (F32).
- **16 per layer × 5**: norms; `attention_conv` / `mlp_conv` base kernels
  `[2,2,2048]` + kernel projections `[512,2048]`; `self_attn.{q,k,v,o,q_norm,k_norm}`;
  `mlp.{gate,up,down}`; **`inj_gate [2048]`**.
- **27 AR32** (vs DFlash-2's 3 `candidate_selector.*` tensors): `ar_decoder.hidden_proj.weight
  [768,2048]` BF16, `ar_decoder.v_in` / `v_out [248320,256]` BF16 (~242.5 MiB together),
  `ar_decoder.b_out [248320]` F32, plus 23 small FP32 GRU/attention/SiLU-FFN/scorer/calibration
  matrices (`w_hist, w_rg, w_h, w_q/k/v/o, w_gate/up/down, w_sel, w_gamma, w_cal1/2`, norms, biases).

Compared with the current DFlash-2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 81 BF16 tensors,
395,158,784 params): the 5-layer trunk geometry and the 5 target taps `[19,23,27,31,35]` are the
same; `candidate_selector.predecessor/successor_codebook` are gone (the two 248320×256 BF16
codebooks are replaced by the equally sized `v_in/v_out` **host-RAM** AR32 tables). New in
Glimpse: `inj_gate`, `slot_embed.slot_pos_embed` (added to mask/hint slots only), `causal_open`
block attention, compact 65K vocab map (`65,536` unique ids, first `0`, last `248079`), per-depth
confidence, and the AR32 `gru_attn_v1` sequential candidate decoder (top-64 candidates + 16K
hash suffix ring). File size is therefore essentially identical (799 MB), but the GPU weight
footprint is smaller because the selector codebooks are not uploaded.

## VRAM / host-RAM budget (2× B580, ctx 262144 q8_0, vision on card3)

The existing DFlash-2 loader accounting (`qwen4_dflash2.hpp`, q4 default) is reused as the
baseline; `xedraft::memory_budget()` in `b70-engine/src/models/qwen4_xedraft_host.hpp` computes:

| mode (TP=2) | VRAM weights/rank | KV rings/rank (5×2×4096×256 fp16) | total VRAM | AR32 host RAM |
|---|---:|---:|---:|---:|
| **Q4** (q4_0_p big + q8_0_p small, default analogue) | 153.1 MiB | 20.0 MiB | **0.34 GiB** | BF16 tables 248.7 MiB; i8-packed 190.7 MiB |
| Q8 | — | 20.0 MiB | 0.57 GiB | 190.7–248.7 MiB |
| BF16 | — | 20.0 MiB | 1.04 GiB | 190.7–248.7 MiB |

Tap staging (`tap_rows × (10240+2048+512) × 4 B/rank`) is allocated on the first forward like
DFlash-2; e.g. 512 rows adds 25 MiB/rank (50 MiB both). DFlash-2 measured 0.49 GiB over 2 ranks
including its rank-0 Q8 codebooks; Glimpse drops the codebooks to host RAM and replaces them with
`v_in/v_out` host tables, so the VRAM delta vs DFlash-2 is small and negative (~−0.1 GiB),
while host RAM grows by the AR32 tables (~191–249 MiB total, one copy per process, not per rank).
At the XeBit3 262K prod profile (~21.99 GiB current with MTP4) a DFlash-2-class drafter measured
~20.5 GiB with MTP head replaced, so the Glimpse drafter should fit in the same envelope; exact
prod VRAM needs a GPU window once the runtime path exists.

## Implemented in this slice (CPU-tested, no runtime switch yet)

- `shared/safetensors.hpp`:
  - `b70::is_xedraft_dir()` (fail-closed `XeDraftModel` + `xedraft_config` detection);
  - `b70::XeDraftConfig` / `b70::XeDraftExpect` and `b70::validate_xedraft_set()`: strict
    top-level + `xedraft_config` key sets (unknown keys fail), exact geometry/behavior values,
    exact 116-tensor manifest with dtype/shape/byte-size/parameter-total checks;
  - `b70::load_xedraft_vocab_map()`: exact length, SHA-256 match, bounds and uniqueness.
- `b70-engine/src/models/qwen4_xedraft_host.hpp` (`b70::xedraft`):
  slot planning (`build_slots`), `open_key_mask`, v2 BF16 slot embeddings (known rows never get
  `slot_pos_embed`), suffix-copy ring (`SuffixHistory`), and `memory_budget()` for Q4/Q8/BF16.
- `shared/test_shared_cpu.cpp`: synthetic tiny fixture always runs (valid + 23 config mutations +
  missing/extra/dtype/shape tensor mutations + vocab-map negatives + slot/open-key/suffix + budget);
  live Glimpse directory validates when present (`B70_XEDRAFT_LIVE_DIR`, default
  `/tmp/opencode/xedraft-754/model`).

Default MTP4/DFlash-2 paths are untouched: no new CLI flag is wired to a runtime that does not
exist yet.

## Session 2: host AR32 + compact-head CPU path

Added `b70-engine/src/models/qwen4_xedraft_ar32.hpp` (`b70::xedraft`):

- `XeDraftHashSuffixRing` (16K O(1) trigram hash ring, brute-force parity checked over
  ring wraparound), `XeDraftAR32Weights` / `XeDraftAR32Workspace` / `xedraft_ar32_warm_start` /
  `xedraft_ar32_step` (AVX2/FMA runtime dispatch + scalar fallback, INT8 per-row packing
  `prepare_i8`, `v_out` BF16→i8, `top_prob_t1`), `xedraft_propose_chain` (K-step sequential
  proposal over per-step top-k candidates with suffix-copy injection and confidence).
- `load_xedraft_ar32_weights(const SafetensorsSet&, const XeDraftConfig&, XeDraftAR32Weights&, bool pack_i8)`
  — fail-closed shape/dtype mapping of all 27 `ar_decoder.*` tensors into host vectors; live Glimpse
  load validates 248,320×256 `v_in/v_out` and packs `v_out_i8` (61.6 MiB including scales).
- `InPlaceHeadGatherPlan` / `plan_in_place_head()` — compact 65K vocab map → target `lm_head` TP shard
  rows, exact remap check, 16-row block read-amplification gate. On the live Glimpse map at TP=2
  (`[0,124160)` / `[124160,248320)`): owned compact indices **56,336 / 9,200** (sum 65,536),
  read amplification **1.00x / 1.00x** (16-row aligned map; zero copy in place).
- CPU tests (`shared/test_shared_cpu.cpp`): live AR32 loader + one step + full K=7 proposal chain +
  compact-head plan (TP2); synthetic FP32 vs INT8 7-step max drift `0.01223` (<0.15), copy-token
  injection, confidence bounds, hash-ring parity and head-plan fail-closed negatives.
  `ALL SHARED CPU UNIT TESTS PASSED!` (live model required; ~1.5 s).

Still no CLI flag: the GPU producer path (W4/Q4 trunk, `causal_open`/hints attention, `slot_pos_embed`,
`inj_gate`, compact LM head gather under TP=2) and `Qwen4Graph` commit integration are the remaining
runtime work; default MTP4/DFlash-2 untouched.

## Session 3: opt-in `--xedraft` GPU runtime + A/B (gate not passed)

Implemented the opt-in runtime path (default MTP4/DFlash-2 untouched):

- **CLI:** `--xedraft <Glimpse dir> [--spec 1..7]`; fail-closed against `--dflash`, `--mtp > 0`,
  `--slots > 1`, `--wide-bench`; `@@READY` reports `spec=xedraft`.
- **Loader/producer** (`Qwen4DFlash2`, selected by `is_xedraft_dir`): validates the 116-tensor v2
  checkpoint; loads the Q4/Q8/BF16 trunk (+ `layers.*.inj_gate` F32), precomputes
  `mask_embed + slot_pos_embed` rows on the host (known anchor row copied from target
  `embed_tokens`), loads `ar_decoder.hidden_proj.weight` BF16 on rank 0 and all 27 AR32 tensors to
  host RAM (i8-packed `v_out`, 190.7 MiB). The trunk forward adds `XeInjAddK` (`inj_gate *
  h_in[p-1]`) after both residual conv adds; `causal_open` with the anchor-only slot layout equals
  the existing causal block attention (suffix hints are disabled; AR32 host suffix-copy injection
  is still active). `hidden_proj` rows feed `xedraft_propose_chain` on rank 0; the result is a
  chain-shaped `WalkResult`, so the existing verify/commit/inject path is reused. The suffix ring
  is synced from the graph's committed `slot_token_history` (reset on `reset()`/checkpoint restore).
- **Prototype scope / known gaps:** candidate pool is the existing `qdf2::TOPK = 16` top-16 (model
  config is 64), draft/verify uses the full target `lm_head` slices (TP=2, 124,160 rows/rank) rather
  than the compact 65K map (whose gather plan is CPU-tested only), and `other_head` /
  `confidence.temperature` are validated/loaded but not used by the AR32 path (same as the
  reference). Lookup and DDTree are disabled for `--xedraft`.
- **AOT G21:** `scripts/build.sh` → rc=0, `verify-aot` OK (`intel_gpu_bmg_g21`); spill-gate
  `18 images, 1874 kernels, 3 spilling, total 63488 B` — same 3 pre-existing spills, **0 new**
  (2 new kernels: `CopyFloatK`, `XeInjAddK`; 1874 vs 1872).
- **Tests:** `ALL SHARED CPU UNIT TESTS PASSED!` (1.6 s, live model).

### GPU A/B (XeBit3, ctx 262144, q8_0, balanced, cvec, TP=2; one `arc-window.sh` window)

Sampled (`T=1.0/top_p=0.95/top_k=20`, seeds 1..3, gen 512, medians over nat+prose, repeat excluded):

| arm | nat tok/s | prose tok/s | all tok/s | Δ vs base | accept med |
|---|---:|---:|---:|---:|---:|
| base no-spec (`B70_SPEC_SAMPLING=0`) | 109.95 | 113.10 | 110.45 | — | — |
| **MTP4 adaptive (default)** | 143.61 | 146.32 | **144.97** | **+31.3%** | 56.1% |
| DFlash-2 `--spec 7` | 134.44 | 117.16 | 119.61 | +8.3% | 33.7% |
| **XeDraft/Glimpse `--xedraft --spec 7`** | 132.50 | 113.34 | **116.13** | +5.1% | 33.9% |

- **Gate:** FAIL — xedraft is **−19.9 % vs MTP4** and **−2.9 % vs DFlash-2** (gate requires ≥5 %
  over MTP4/DFlash-2). Default stays MTP4; `--xedraft` remains opt-in research only.
- **Parity:** lossless f16 greedy `TOKENS` = base/MTP **4/4 ndiff=0**; lossless f16 sampled
  (`jobs_diag`, seed 1/repeat/seed 2) bit-exact `TOKENS` vs base **3/3**; same-seed repeat
  deterministic in all four sampled arms. q8_0 greedy matches base on 3/4 fixtures (`g_nat` differs
  from prefix 27, the known pre-existing q8_0 M-batch behavior also seen with DFlash-2 in #749).
- **VRAM** (same XeBit3 ctx 262144 q8_0 cvec, no vision): xedraft **18.26 GiB** (drafter 0.37 GiB
  over 2 ranks) vs DFlash-2 18.48 GiB vs MTP4 18.99 GiB; no overflow. AR32 host RAM 127.1 MB
  `v_in` + 64.6 MB i8 `v_out` (+scales/b_out) per process.
- External claim +8.7 % vs DFlash-2 was not reproduced under this prototype (top-16 pool/full head).
  A faithful top-64 + compact-head/hint pass is the remaining research option; the current numbers
  do not justify changing the default.

## Next phases (runtime + A/B, 3–5 sessions total)

1. **Loader/upload (opt-in)**: `Qwen4XeDraft` modelled on `Qwen4DFlash2` for the shared trunk in
   q4_0_p/q8_0_p/BF16, host AR32 weight load (`v_in/v_out` BF16 or i8-packed, `prepare_i8`),
   `hidden_proj`, slot tables, `inj_gate`; expose `--xedraft <dir>` only when complete, fail closed
   against `--dflash`/wide slots like DFlash-2. No change to default MTP4/DFlash-2.
2. **Host AR32 + compact head**: port `xedraft_ar32.hpp` (`XeDraftHashSuffixRing`,
   `xedraft_ar32_warm_start/step`, AVX2 path + scalar fallback) and in-place 65K lm_head gather
   under TP=2, with CPU bit-exact tests against the reference and the live config/map.
3. **Graph path**: causal/open-key block attention for the B-tier (slot 0 anchor-only is identical
   to existing causal), `slot_pos_embed`, `inj_gate` residual, `causal_open` masking for hints,
   AR32 sequential proposal replacing the selector walk; integrate `decode_step_dflash` commit.
4. **Gate**: AOT G21 build + `verify-aot` + spill-gate 0 new, CPU tests, then GPU A/B via
   `bin/arc-window.sh` (XeBit3 262K q8_0, greedy + sampled seed, 3-run medians) vs prod MTP4
   adaptive (143.49 tok/s sampled, #749) and DFlash-2 (124.49): require ≥5 % gain with
   TOKENS/ndiff=0 parity and no VRAM overflow; otherwise record numbers and keep default.
