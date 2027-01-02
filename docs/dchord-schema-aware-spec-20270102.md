---
type: explanation
status: current
subject: engine
---

# DChord schema-aware speculative decoding — audit (NO-GO / watch-only)

Status: **clean negative / watch-only for the current serving scope**. Full
DChord is not training-free and does not fit the current structured-output
path, verify-width cap, or general agent JSON schemas. No engine, kernel,
checkpoint, config, default, snapshot, or production-profile change is
proposed. A host-only Go probe was added for the quantitative audit; no GPU
window, model weights, or production flags were used. Part of epic `#101`; does
not reopen closed spec slices `#41`, `#43`, `#117`, `#153`, `#155`, `#159`,
`#164`, `#167` or the QSA negatives `#200`, `#204`, `#205`, `#209`, `#214`.

Paper: **"DChord: Schema-Aware Speculative Decoding for Structured
Generation"**, Yushan Huang, Yixiao Teng, Yun Li, Lejing Zhang, Tianyu Liu,
Lin Xu (Huawei Technologies, Tsinghua University, USTC), **arXiv:2612.49951v1**
(cs.AI, submitted 2026-12-31; ICLR 2027). Audited against public `main`
`48edb4d`.

## 1. What DChord actually is

DChord has two components; the first is the main throughput gain and the
second is a concurrency-time verification-budget policy.

- **PairDraft — compressed schema-value drafting (requires a trained drafter).**
  - A **Pair State Machine (PSM)** stores a per-workload fixed schema: canonical
    field order, tokenizer-resolved schema-key tokens, and value types. For each
    request it tracks a cursor: current pair index, anchor position type
    (schema-key or schema-value), and committed token offset inside the current
    value. Keys are injected at predicted value boundaries; rejected draft
    suffixes do not advance the cursor.
  - A **Decoding State Encoder (DSE)** maps `(pair index, value token offset,
    anchor type)` through deterministic state features and a **trainable linear
    projection** `W_state` into a state vector added to the drafter mask
    embeddings.
  - A **block-diffusion drafter** (same backbone family as DFlash) is retrained
    to predict only a compressed sequence of **schema-values plus an added
    `<END VALUE>` class**; schema-key tokens are excluded from the loss by a
    supervision mask. Training uses **self-distillation from the frozen target**:
    the target generates complete teacher outputs with schema keys injected,
    and the drafter/DSE/end-marker parameters are jointly optimized (initialized
    from an open-source DFlash checkpoint). Qwen3.5-4B config: 5,900 examples
    per task × 4 tasks, 3 epochs, 15 draft positions, lr `1e-5`, AdamW, BF16;
    unseen-schema fine-tuning uses ~4,000 examples (~45 min on two GPUs).
  - At inference the PSM injects schema keys at predicted end markers to expand
    the compact predictions into a full serialized draft for target
    verification. The target still checks every boundary-closing value token;
    on rejection the correction token is committed and the rest of the draft is
    discarded. Distribution preservation follows the standard rejection-sampling
    / greedy argmax rules with committed-prefix state updates.
- **PairCut — pair-aware verification width (concurrent serving).**
  - Starts from confidence-based draft-width pruning under a total query budget
    `W` (max target verification queries per round including one position for a
    target-generated correction/bonus token).
  - Injected schema-key positions receive unit confidence for selection while
    learned value predictions keep drafter confidence; a profiled hardware cost
    step curve defines the extra query budget. Extensions prefer fixed schema
    bridges and value tails with the best reach per extra query.
  - This is a scheduling policy over fixed-width verify rows, not a way to skip
    target computation for injected tokens.

### Reported results (for reference, not reproduced on our model)

- Target models: Qwen3.5-4B, **Qwen3.6-35B-A3B**, Gemma4-12B; four fixed-schema
  tasks: CelebA (40 bool attributes), KAGL (7 attributes), CUB (28 attributes),
  ASAP (18 sentiment labels). Short field values: mean 1.0–2.15 tokens, range
  1–9; schema-determined non-value tokens average 76.97% of output.
- Concurrency 16, T=0 average speedup over AR and acceptance length `τ`:
  - Qwen3.5-4B: MTP(8) 2.12×/5.771, DFlash(16) 2.04×/8.647, DChord
    2.69×/13.907.
  - Qwen3.6-35B-A3B: MTP(8) 1.53×/6.162, DFlash(16) 1.48×/9.152, DChord
    2.07×/13.755.
  - Gemma4-12B: DChord 2.54×/14.076.
- Qwen3.5-4B single-request greedy ablation (`τ`, all 15 prediction positions):

  | Method (verify width) | τ |
  |---|---:|
  | DFlash (16) | 8.483 |
  | DFlash-SFT (16) | 11.623 |
  | Pair-Schema-Aware DFlash (16) | 6.469 |
  | Schema-Aware DFlash (16) | 10.734 |
  | Schema-Aware DFlash-SFT (16) | 12.396 |
  | DChord (16) | 13.856 |
  | DChord (wider verification) | 21.533 |

- First rejection at schema-key positions: DFlash 51.75%, DFlash-SFT 28.84%,
  DChord 0.00%. Boundary predictor accuracy 98.05% (Acc@2 94.15%, Acc@4
  84.16%). Schema-aware token-level key overwrite alone raises τ from 8.483 to
  10.734 (+26.5%) without task SFT.
- Generalization limits: variable field order / field subsets work only after
  re-registering the order/reduced schema in the PSM without retraining (same
  drafter weights/task); longer values (HotpotQA) reduce the gain (DChord-SFT
  commits +2.089 tokens/round over DFlash-SFT on the full set, +1.641 on the
  long-value subset); **unseen schema without fine-tuning is worse than DFlash**
  (4.281 vs 5.911 τ) and needs ~4,000 examples of fine-tuning to win.
- PairCut ablation: at C=32 it improves throughput over confidence-based pruning
  by 9.82%, and 10.40% at C=64; throughput plateaus beyond C=32.

## 2. Compatibility audit vs public arc-engine

Public facts and code references:

- **Production profile:** Qwen4-35B-A3B XeBit3, TP=2 Arc B580, ctx 262144,
  `q8_0`, `balanced`, MTP4 adaptive default, DFlash2 off. Structured output is
  supported by `b70-engine/src/json_schema_mask.hpp` (RFC 8259 JSON Schema mask,
  stop overlay, transactional `Engine::step` rejection, checkpoint/restore) and
  `b70-engine/src/json_engine.hpp` (transactional `J` schema command).
- **No speculative decoding under structured output today.**
  `Qwen4Graph::decode_step_mtp_impl` returns single-token masked decode
  immediately when `json_active()`; `b70-engine/tools/b70_engine.cpp` also gates
  the speculative loop on `!constrained`, rejects the wide-batch `W` command
  under JSON, and the graph rejects wide JSON slots (`Qwen4 JSON output
  requires a single sequence`). `JsonVerifyPlan` (`model_graph.hpp`) can build
  per-row chain/tree masks and is unit-tested on host, but it is not wired into
  MTP/DFlash decode. So DChord's prerequisite (speculative verification under a
  JSON mask) does not exist in the current engine.
- **Verify-width cap.** `MAX_MTP_DRAFT = 7`, `MV_MAX = 8` (anchor + 7 drafts),
  DFlash2 block `B = 8` / `MAX_DRAFT = 7`; production MTP4 reaches only `M=5`.
  DChord's main table uses `W=16` and wider verification (`M > 16`), beyond the
  current verify row / DC-GDN replay / argmax / logit-batch geometry (`M<=8`).
  A faithful port would need a new verify-width kernel/layout, TP exchange,
  spill-gate audit, and verify-cost/lossless gates.
- **Drafter mismatch.** Our MTP drafter is a token-level autoregressive head
  (layer 40), not a block-diffusion PairDraft drafter. The opt-in DFlash2
  prototype (5-layer block drafter, B=8, `--spec 1..7`) and XeDraft/Glimpse
  prototype exist, but their sampled decode A/B did not beat MTP4 (DFlash2
  ~119.6 tok/s, XeDraft ~116.1 tok/s vs MTP4 ~145.0 tok/s in
  `docs/xedraft-glimpse.md`). No Qwen4-compatible DChord checkpoint or DSE /
  END-VALUE training pipeline exists; the paper's models are Qwen3.6-35B-A3B /
  Qwen3.5-4B / Gemma4-12B and its drafter is trained per task on teacher data.
  A public GitHub search found no DChord code/weights release; the paper lists
  only the DFlash baselines. This is an open dependency, not a training-free
  conversion.
- **Schema assumption mismatch for agent tool calls.** The paper's tasks are
  recurring fixed schemas with fixed field order, short field values and 77%
  schema-key tokens. General tool-call JSON Schema (our grep/read/run_shell
  envelope and agent responses) allows arbitrary property order, optional
  fields, nested arrays/objects and unbounded string values (paths, commands,
  patches, notes). `json_schema_mask.hpp` masks validity, not a single canonical
  key order. A PSM that requires fixed field order cannot inject non-forced
  keys; only deterministic punctuation/forced tokens are predictable. Long
  values also reduce the fraction of positions where schema injection can help.
- **Checkpoint/rollback/parity contracts.** Existing speculative acceptance,
  tree acceptance, recurrent/QSA rollback and base snapshots are audited in
  `docs/spec-boundaries.md`; structured-output cursor state is reset on warm
  state/restart. A DChord PSM cursor (pair index, value offset, anchor type,
  injected-key state) would need to be part of request state, rollback and base
  snapshots, and every tree branch/mask plan must follow committed tokens only.
  Quality gates would include `tools/json-schema-gate` (schema validity,
  `json_complete`, unmasked md5, constrained slowdown ≤1.25), lossless f16
  greedy/sample parity, and PPL/KL checks. Note that balanced `q8_0` verify rows
  are not batch-invariant across different verification widths (prior audit
  `docs/mtp-depth-audit.md` noted cross-policy token differences), so changing
  verify width requires explicit lossless/quality evidence.
- **Concurrency / PairCut.** PairCut targets continuous serving at C=16–32 and
  relies on a hardware latency-vs-query-count step curve. Structured output in
  our engine is single-sequence and rejects wide/multi-slot batching; the
  `--slots 2` production facade does not give JSON a multi-request batched
  verify path. PairCut is therefore not directly applicable and its standalone
  reported gain over confidence pruning is modest (9.8–10.4% at C=32–64).

## 3. Host-only synthetic probe

New public-safe Go stdlib tool: `tools/dchord-probe` (CPU only, no model/GPU).
It models exact greedy canonical token emission with schema-key/value token
streams and deterministic synthetic drafter hazard probabilities. Defaults are
calibrated to the paper's reported aggregate DFlash numbers on the short fixed
schema: key match 0.9376, value match 0.8050, boundary accuracy 0.9805; the
resulting token-level DFlash-like `τ` is 8.36 with 51.5% of first rejections at
schema-key positions (paper: 8.483 and 51.75%). The `pair-trained` row uses a
calibrated value match 0.915 as an optimistic stand-in for the paper's trained
DSE drafter; it is **not** available for Qwen4. All policies commit the same
canonical output sequence (md5 parity check in code/tests).

Workloads (deterministic, 200 trials averaged):
- `short-fixed`: 24 fixed-order fields, 1–2 token values, 76.9% schema-key
  tokens (paper-like).
- `agent-toolcall`: 8-field tool-call JSON with long string arguments, nested
  object and array, 37.0% schema-key tokens, fixed order (optimistic for DChord).
- `agent-free`: same token shape with free key order/optional fields; only
  punctuation is deterministic (23.1% injectable tokens), PSM pair draft N/A.

Run:
```sh
cd tools
go run ./dchord-probe -width 16 -predictions 15 -engine-matrix
```

Metrics: `tau` = committed tokens per target step; `rows/tok` = target verify
rows per emitted token; `keyRej%` = share of first rejections at schema-key
positions; `cBreak = (tau-1)/mean_drafts` = maximum marginal verify-row cost
(relative to a single-row step) at which a linear-cost step model breaks even
with autoregressive decoding (`step_cost = 1 + c*drafts`). `cBreak` is a
sensitivity metric; no B580 latency curve was measured.

### W=16, 15 prediction positions (paper-like)

| workload | policy | tau | rows/tok | keyRej% | cBreak |
|---|---|---:|---:|---:|---:|
| short-fixed | token | 8.36 | 1.834 | 51.5 | 0.513 |
| short-fixed | keyfix (training-free) | 11.30 | 1.349 | 0.0 | 0.723 |
| short-fixed | pair (same value accuracy) | 11.15 | 1.052 | 0.0 | 0.946 |
| short-fixed | pair-trained (paper-calibrated) | 13.02 | 1.028 | 0.0 | 0.971 |
| agent-toolcall | token | 6.20 | 2.506 | 15.6 | 0.358 |
| agent-toolcall | keyfix | 6.94 | 2.254 | 0.0 | 0.406 |
| agent-toolcall | pair | 6.84 | 1.127 | 0.0 | 0.870 |
| agent-toolcall | pair-trained | 10.41 | 1.058 | 0.0 | 0.939 |
| agent-free | token | 6.20 | 2.506 | 15.6 | 0.358 |
| agent-free | keyfix | 6.62 | 2.357 | 6.1 | 0.385 |
| agent-free | pair / pair-trained | N/A | — | — | — |

### Engine-reachable widths (15 prediction positions for reference)

| workload | policy | W=5 (MTP4-like) tau | W=8 (DFlash2-like) tau | W=32 tau |
|---|---|---:|---:|---:|
| short-fixed | token | 4.08 | 5.72 | 8.36 |
| short-fixed | keyfix | 4.45 | 6.78 | 11.30 |
| short-fixed | pair | 4.42 | 6.75 | 15.65 |
| short-fixed | pair-trained | 4.70 | 7.25 | 20.95 |
| agent-toolcall | token | 3.69 | 4.84 | 6.20 |
| agent-toolcall | keyfix | 3.82 | 5.13 | 6.94 |
| agent-toolcall | pair | 3.81 | 5.07 | 7.47 |
| agent-toolcall | pair-trained | 4.39 | 6.45 | 12.59 |
| agent-free | token | 3.69 | 4.84 | 6.20 |
| agent-free | keyfix | 3.76 | 5.02 | 6.62 |

Key observations:
- Training-free schema-key overwrite (`keyfix`) eliminates key-position
  rejections and gives the useful feasible gain at current widths: short-fixed
  `τ` +18.5% at W=8 (5.72→6.78) and +35.2% at W=16 (8.36→11.30); agent-toolcall
  only +6.0% at W=8 (4.84→5.13) and +11.9% at W=16; free-order agent schema only
  +3.7%/+6.8% because most keys are not injectable.
- Compressed pair drafting does **not** beat keyfix at engine-reachable W=8
  (6.75 vs 6.78; agent 5.07 vs 5.13) and is only slightly lower at W=16 when
  value accuracy is held constant; its large `τ` gain (15.65 conservative,
  20.95 paper-calibrated at W=32) requires wider verification beyond
  `MV_MAX=8` plus a trained drafter with DSE/end markers. At W=16 the
  paper-calibrated trained row matches the paper's DChord ordering
  (13.02 vs reported 13.856), but is unavailable without training.
- The free-order/array agent schema makes PSM pair drafting inapplicable and
  leaves only a small deterministic punctuation fraction.

## 4. Verdict and reopen criteria

**Verdict: reject / watch-only (no-go for engine work in this slice).**

1. Full DChord is not training-free: it requires a DFlash-initialized drafter
   fine-tuned with value-only/end-marker supervision, trainable DSE parameters,
   per-task (or unseen-schema SFT) data, and a Qwen4-compatible checkpoint —
   none exists; our DFlash2/XeDraft prototypes already trail MTP4.
2. Its prerequisite does not exist in our engine: structured JSON output forces
   single-token masked decode and rejects speculative/wide/multi-slot paths;
   wiring mask-aware speculative verification, pair state rollback/checkpoint and
   concurrency is a multi-slice project on its own.
3. Verify width is capped at `MV_MAX=8`; PairDraft's main gain needs wider
   verification (`W=16–32`) and new kernels/spill-gate work.
4. Agent tool-call schemas are not the paper's fixed-order short-value schemas;
   free key order/optional fields/long values reduce the injectable structure
   fraction and make PSM assumptions inapplicable.

**Reopen criteria (future opt-in slice, all required):**
- A served Qwen4-35B-A3B-compatible trained drafter (pair/DSE or equivalent)
  exists or has a reproducible public-safe training path, and a GPU A/B under
  the production profile shows ≥5% decode throughput over adaptive MTP4 on
  representative agent tool-call prompts (not only synthetic field schemas).
- Or, only if structured speculative decoding under JSON masks is separately
  prioritized: a mask-aware verify + rollback/PSM-cursor slice with lossless f16
  greedy/sampled parity, JSON-schema gate (`json-schema-gate`), PPL/KL and
  `q8_0` balanced width-invariance evidence, then an opt-in training-free
  schema-key overwrite experiment with ≥5% end-to-end gain and zero AOT G21
  spill regression. PairDraft/PairCut additionally require verify width >8,
  JSON concurrency, and a hardware verify-cost curve.
- If a public DChord code/checkpoint compatible with Qwen4 appears, re-audit
  the W/QSA/lossless contracts before any engine work.

## 5. Host probe verification

- `cd tools && go test -race ./dchord-probe && go vet ./dchord-probe` — PASS
  (determinism, output md5 parity across policies, free-order N/A, paper-like
  calibration sanity).
- `g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp ...` —
  `ALL SHARED CPU UNIT TESTS PASSED!`
- No C++/engine files changed, so no AOT/verify/spill-gate run was required
  locally; PR CI runs the G21 AOT build. No GPU window used.

## 6. Facts and audit card

| id | claim | source |
|---|---|---|
| FACT-DC1 | Paper arXiv:2612.49951v1 (ICLR 2027) proposes PairDraft (PSM + DSE + compressed diffusion drafting of schema-values + END markers) and PairCut (pair-aware verification width). | audited paper §1–4 |
| FACT-DC2 | Full DChord is trained (DFlash init + frozen-target self-distillation + joint DSE/end-marker optimization; per-task / unseen-schema SFT); unseen schema without SFT loses to DFlash. | paper §4.1, §5.2, App. A.1/A.5 |
| FACT-DC3 | Reported gains use fixed-order short-value schemas (~77% schema keys) with W=16+ and concurrent serving; long values reduce gains; PSM needs fixed canonical order; PairCut gain over confidence pruning is 9.8–10.4% at C=32–64. | paper §3–5, Table 1/3/6, Fig. 4/6 |
| FACT-DC4 | Current engine JSON path forces single-token masked decode; speculative/wide/multi-slot JSON paths are disabled; `JsonVerifyPlan` exists but is not wired into decode. | `b70-engine/src/models/qwen4_graph.hpp`, `b70-engine/tools/b70_engine.cpp`, `b70-engine/src/models/model_graph.hpp` |
| FACT-DC5 | Verify rows cap at `MV_MAX=8`; MTP max drafts 4 in production/7 cap, DFlash2 B=8 max 7; opt-in DFlash2/XeDraft A/B trails MTP4; no Qwen4 DChord checkpoint/training pipeline is present. | `qwen4_graph.hpp`, `qwen4_dflash2_host.hpp`, `docs/xedraft-glimpse.md` |
| FACT-DC6 | Host probe: training-free key overwrite raises short-fixed tau 8.36→11.30 at W=16 and 5.72→6.78 at W=8; agent-toolcall only 4.84→5.13 at W=8; free-order only +3.7%; compressed pair needs W=32/trained drafter to pay off; all policies preserve canonical output md5. | `tools/dchord-probe` deterministic run |
| OPEN-DC1 | No public DChord code/weights found; no Qwen4-compatible trained pair drafter. | GitHub search + paper §5 implementation/Table 5 |
| OPEN-DC2 | Real Qwen4 agent tool-call schema token/structure statistics and Qwen4 boundary/value acceptance probabilities are unmeasured; probe is synthetic. | — |
| OPEN-DC3 | B580 TP=2 verify-row latency curve for M>8 (and cost of mask-aware verify) is not profiled. | — |
| OPEN-DC4 | GPU quality/parity for schema-aware repair under XeBit3/q8_0 balanced KV (including batch-width logit drift) is unmeasured. | prior `docs/mtp-depth-audit.md` caveat |

```text
Claim: DChord is not applicable as an opt-in training-free optimization for
  current arc-engine structured output, and its training-free schema-key
  overwrite component is not justified before JSON speculative decoding and a
  wider verify path exist.
Premises: FACT-DC1, FACT-DC2, FACT-DC3, FACT-DC4, FACT-DC5, FACT-DC6.
Inference: deduction from the paper's trained-drafter requirement and engine
  compatibility contracts; induction from the deterministic synthetic probe.
Gaps: OPEN-DC1, OPEN-DC2, OPEN-DC3, OPEN-DC4.
Counter: if a Qwen4-compatible public trained pair drafter or a prioritized
  JSON-mask speculative-verify slice appears, schema-key overwrite could be
  revisited under the stated GPU/quality/AOT gates.
Verdict: reject / watch-only (clean negative for this slice).
```
