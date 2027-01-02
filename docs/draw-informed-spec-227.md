---
type: explanation
status: current
subject: engine
---

# Draw-informed speculative candidate ranking (Stage 1) — audit / watch-only

Status: **clean negative / watch-only for the current engine scope**. Upstream
`steveseguin/b70-optimization-lab` Stage 1 validates draw-informed candidate
ranking against **its own** per-token Philox Gumbel-max sampler. Our sampled
speculative path uses a different sampler law (counter-based splitmix64
inverse-CDF), the only applicable tree path is opt-in sampled DFlash2 at
`M <= MV_MAX = 8` with a fixed top-16 lattice, and the default production MTP4
drafter is greedy argmax on a chain. The host-only probe shows no reliable
`>= 5%` isolated gain on the fixed lattice at `M <= 8`. No engine code,
default, flag, config, checkpoint, snapshot, or production-profile change is
proposed. Part of epic `#101`; does not reopen closed spec slices `#41`,
`#43`, `#117`, `#153`, `#155`, `#159`, `#164`, `#167` or the QSA negatives
`#200`, `#204`, `#205`, `#209`, `#214`.

## 1. Upstream evidence (public)

Commits `f50e05513`, `cbffad213`, `3e3593a57` (2026-12-30) add a default-OFF
CPU oracle `arcane/include/runtime/draw_informed_spec_ranker.hpp` and screen
`results/spec-586-draw-informed-ranking-screen.md`.

- The oracle directly reuses upstream `xe2_sampler.hpp`:
  `Philox4x32-10` keyed on `(seed, abs_pos, vocab_id)`, a 23-bit strictly-open
  uniform, deterministic FP32 `det_logf`/`det_expf`, Gumbel-max target sampling
  and `spec_accept_gumbel_tree`.
- Upstream reports `1,024/1,024` positions, `54/54` multi-step sequences +
  EOS/rollback, `1,080/1,080` screen sequences and `100,000`-draw marginal
  parity **against that sampler law**.
- Fixed-budget synthetic screen uses verifier row budgets `B = 16/32/64`,
  `max_depth = 8`, `max_branch = 4`, per-node prefix-dependent draft and target
  logits, and reports `1.22–1.64x` tokens/call vs a `K=1` Gumbel chain and
  `1.61–3.67x` vs a raw-probability fixed-`B` tree, with 0 extra VRAM.
- Upstream explicitly notes these are synthetic `tok/call`, not GPU wall-clock;
  the env gate is not wired into its engine and Stage 2 is pending.

## 2. Our sampler / speculative tree contract

| path | implementation | draft source | acceptance |
|---|---|---|---|
| default production | adaptive MTP4, chain, `M <= 5` | greedy argmax draft token from layer-40 MTP, confidence-gated | `spec_accept` (greedy/relaxed) or `spec_accept_sampled` under `B70_SPEC_SAMPLING` |
| opt-in DFlash2 | chain or DDTree, `M <= 8` | block drafter top-16 lattice + selector, or host prompt lookup | `spec_accept` / `spec_accept_sampled` / `tree_accept` / `tree_sample_accept` |
| XeDraft/Glimpse | opt-in chain | AR32 chain proposer | sampled/greedy chain; DDTree disabled |

Public code facts:

- `b70-engine/src/sampler.hpp`: `TokenSampler` uses
  `sampler_rand_u64(seed, counter)` (splitmix64) to draw **one 53-bit uniform
  per `(seed, absolute counter)`**, then selects from sorted filtered logits
  by inverse CDF after temperature, top-k, top-p and optional penalties. There
  is no per-token Gumbel field.
- `spec_accept_sampled` accepts draft `j` iff target `sampled[j]` equals the
  drafted token (and is not a stop token); otherwise it emits the target sample
  as correction. `qdf2::tree_sample_accept` does the same on a DDTree. Output
  tokens are therefore bit-identical to serial target sampling for any draft
  candidate-ranking policy.
- `b70-engine/src/models/qwen4_dflash2_host.hpp`: `build_ddtree` builds a
  best-first tree over a **fixed top-16 lattice**
  (`cand_ids[depth][slot]`, `scores[depth][predecessor][successor]`) with a
  node budget up to `MAX_DRAFT = 7`, depth `<= 7`, `tree_temp` and `tree_cut`.
  It does not query a fresh per-node draft logits row for each expanded node.
- `b70-engine/src/models/qwen4_graph.hpp`: `MAX_MTP_DRAFT = 7`,
  `MV_MAX = 8`, `MV_MAX == qdf2::B`, `verify_chunk = 8` (`shared/dispatch_m.hpp`).
  - `B70_SPEC_VERIFY_FAST=1` lazy sampled verify is used only for chain
    (`spec_verify_fast_ && !is_tree`); sampled DDTree uses full per-row
    sampling with `depths[row]`.
  - Active penalties disable the branching DDTree walk (`tree_walk` requires
    `!penalty_active()`).
  - JSON-schema masked decode forces single-token masked decode
    (`json_active()` returns before speculative drafting); structured output
    has no speculative path today.
  - Adaptive DFlash2 depth (`df2_adapt_depth`) reduces the drafted-node budget
    before `build_ddtree`; production default remains MTP4 adaptive.

## 3. Sampler-law parity result

Upstream's exact parity does **not** transfer to our sampler:

- Upstream keys Gumbel draws on `(seed, abs_pos, vocab_id)` and verifies with
  the same Gumbel-max law, so ranking draft candidates by the same per-token
  Gumbels is tightly coupled to the target draw.
- Our target sampler consumes one scalar `u(seed, absolute counter)` and maps
  it through the filtered sorted-CDF of the logits. A draft token can share
  that `u` only via a common-random-number (CRN) inverse-CDF draw; there is no
  per-token Gumbel score to reuse.
- The output-parity contract itself is independent of candidate ranking:
  `spec_accept_sampled`/`tree_sample_accept` always emit the exact serial
  target sample for the same seed and counter. The host probe confirms this on
  every tested tree/ranking policy (`32/32` sequences per config), and the
  existing `shared/test_shared_cpu.cpp` goldens lock stop/EOS/rollback and
  base-snapshot boundaries (`docs/spec-boundaries.md`).

## 4. Host-only probe results

New host-only probe: `b70-engine/tests/drawspec_probe_cpu_test.cpp` (C++20,
zero GPU/SYCL; uses the actual `TokenSampler`, `spec_accept_sampled`,
`qdf2::walk_lattice`, `qdf2::tree_sample_accept`, `DdTreeMeta`). It models two
synthetic fixtures with `V = 64`, `top_p = 0.95`, `top_k = 20`, `trials = 32`,
`steps = 24`, `M = 5` (MTP4-like budget) and `M = 8` (DFlash2/`MV_MAX`).
All policies emit exact serial tokens (`32/32` parity per config) and stay
within the row budget.

### 4.1 Per-node-prefix autoregressive model (upstream-style)

This model gives every tree node its own prefix-dependent draft logits row and
allows candidates from the full vocabulary (`max_branch = 4`). A CRN-u
adaptation ranks the draft inverse-CDF sample taken at the same counter (same
`u`) above raw-probability siblings; independent per-token splitmix noise is
shown as a negative control.

| `T` | `sigma` | `B` | chain `tok/call` | raw tree | CRN-u tree | CRN-u / raw | CRN-u / chain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 0.15 | 5 | 1.662 | 1.692 | 2.048 | 1.211x | 1.232x |
| 0.6 | 0.15 | 8 | 1.688 | 1.770 | 2.306 | 1.303x | 1.366x |
| 0.8 | 0.15 | 5 | 1.396 | 1.425 | 1.794 | 1.259x | 1.285x |
| 0.8 | 0.15 | 8 | 1.399 | 1.466 | 1.954 | 1.333x | 1.397x |
| 1.0 | 0.15 | 5 | 1.272 | 1.302 | 1.670 | 1.283x | 1.313x |
| 1.0 | 0.15 | 8 | 1.274 | 1.331 | 1.820 | 1.367x | 1.429x |
| 0.6 | 0.45 | 5 | 1.536 | 1.571 | 1.703 | 1.084x | 1.109x |
| 0.6 | 0.45 | 8 | 1.555 | 1.627 | 1.790 | 1.100x | 1.152x |
| 0.8 | 0.45 | 5 | 1.350 | 1.371 | 1.483 | 1.081x | 1.098x |
| 0.8 | 0.45 | 8 | 1.350 | 1.396 | 1.552 | 1.111x | 1.149x |
| 1.0 | 0.45 | 5 | 1.237 | 1.261 | 1.399 | 1.109x | 1.131x |
| 1.0 | 0.45 | 8 | 1.237 | 1.286 | 1.446 | 1.124x | 1.169x |

The per-node model is a synthetic upper bound: it assumes the drafter can
produce a fresh logits row for every tree node and candidate set from the full
vocabulary. Independent per-token noise was consistently below raw tree
(`1.15–1.54` vs `1.26–1.77` `tok/call`), confirming that the lift comes from
sharing our actual target draw `u`, not from generic random exploration.

### 4.2 Fixed top-16 DFlash2 DDTree lattice (actual engine contract)

Our DFlash2 DDTree exposes only the fixed top-16 lattice per draft row and
selector scores indexed by predecessor slot. The probe adapts draw-informed
ranking by selecting the CRN-u candidate under the top-p truncated candidate
distribution and boosting it to the row's best raw score, then calls the
engine's actual `qdf2::walk_lattice` and `qdf2::tree_sample_accept` at
`M = 5` and `M = 8`.

| `T` | `sigma` | `B=5` raw | `B=5` draw | `B=8` raw | `B=8` draw |
|---:|---:|---:|---:|---:|---:|
| 0.6 | 0.15 | 1.770 | 1.761 (0.995x) | 1.925 | 1.901 (0.988x) |
| 0.8 | 0.15 | 1.561 | 1.571 (1.006x) | 1.774 | 1.774 (1.000x) |
| 1.0 | 0.15 | 1.457 | 1.477 (1.013x) | 1.603 | 1.607 (1.002x) |
| 0.6 | 0.45 | 1.738 | 1.745 (1.005x) | 1.910 | 1.878 (0.983x) |
| 0.8 | 0.45 | 1.533 | 1.530 (0.998x) | 1.699 | 1.662 (0.978x) |
| 1.0 | 0.45 | 1.407 | 1.414 (1.006x) | 1.552 | 1.524 (0.982x) |

Overall lattice draw/raw lift range: **`0.978x .. 1.013x`** at `M <= 8`.
The tree uses the same full `M` verify rows per call (mean rows/call 5 and 8),
so there is no hidden verify-row saving; with no `>= 5%` isolated `tok/call`
lift at this budget, no GPU A/B is justified.

## 5. Applicability / risk summary

- **MTP (production default):** not applicable. MTP drafts are greedy top-1
  tokens on a chain; there is no sampled tree candidate set or branching verify
  path, and greedy acceptance must stay untouched.
- **DFlash2 DDTree (opt-in):** the only compatible path. Fixed top-16 lattice
  and `M <= 8` cap the gain; draw-informed ranking would need a host lattice
  adapter, yet the host screen is neutral. Default `B70_DDTREE` remains
  unchanged; no engine flag is added.
- **Adaptive depth:** the node budget is `df2_adapt_depth()` before the walk;
  tree ranking does not add verify rows. Any future gain would only matter on
  sampled DFlash2 steps that currently stay below MTP4 on natural/prose.
- **Verify fast (`B70_SPEC_VERIFY_FAST`):** lazy sampled verify is chain-only;
  sampled DDTree already does full per-row sampling and depth-indexed counters.
  No extra compatibility is available.
- **JSON-schema masked decode:** `json_active()` disables speculative decode;
  no interaction is reachable today.
- **Penalties / rollback / snapshots:** penalties already disable branching
  DDTree; serial parity and stop/rollback contracts are unchanged by any draft
  ranking policy.

## 6. Verdict and reopen criteria

**Verdict: clean negative / watch-only for engine wiring in this slice.**

1. Upstream's exact parity is tied to its Philox per-token Gumbel-max sampler;
   our `TokenSampler` is a single-uniform inverse-CDF law. Porting upstream's
   `draw_informed_spec_ranker.hpp` would either require a new sampler law or a
   new CRN-u ranker that upstream does not ship.
2. Our production path is greedy adaptive MTP4 chain; sampled trees are
   opt-in DFlash2, and JSON/penalty paths disable them.
3. At the engine-reachable `M <= 8` and on the fixed top-16 DDTree lattice, the
   host screen shows `0.978x–1.013x` draw/raw `tok/call`; there is no isolated
   `>= 5%` lift to carry into a GPU wall-clock gate.

**Reopen criteria (all required for a future opt-in slice):**

- A per-node-prefix sampled tree verifier or a DFlash2/drafter change that
  produces full per-node draft logits (not the fixed top-16 lattice) is
  available, **and** a host-probe on public-safe Qwen4-like traces shows at
  least `1.05x` tokens/call at `M <= 8`; or
- an opt-in per-token Gumbel-max sampler law is added with exact serial parity
  for the same seed/position, making upstream's draw-informed score portable;
  **and**
- a B580 2x off-peak A/B under the production profile shows `>= 5%` decode/ITL
  gain over sampled DFlash2/DDTree (or `>= 2%` over the then-default sampled
  path), identical token output under lossless parity, and 0 new spill/VRAM.

No engine, kernel, checkpoint, default, or production-profile change is made by
this audit.

## 7. Host verification

Run (no GPU, no SYCL):

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -I shared \
  b70-engine/tests/drawspec_probe_cpu_test.cpp -o /tmp/drawspec_probe_cpu_test
/tmp/drawspec_probe_cpu_test
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu
cd tools && go test -race ./... && go vet ./...
```

Observed locally: `CPU_DRAWSPEC_PROBE_227 PASS checks=72 failures=0`,
`ALL SHARED CPU UNIT TESTS PASSED!`, and Go race/vet green. The probe is wired
into the static CI job; no C++/engine production files changed, so the AOT
build job remains an unchanged compile gate.

## 8. Facts and audit card

| id | claim | source |
|---|---|---|
| FACT-DS1 | Upstream `draw_informed_spec_ranker.hpp` reuses `xe2_sampler.hpp` Philox4x32-10 Gumbel-max keyed on `(seed, abs_pos, vocab_id)`; its parity and screen numbers are against that law. | upstream commits `f50e05513`/`cbffad213`/`3e3593a57`, `results/spec-586-draw-informed-ranking-screen.md` |
| FACT-DS2 | Our `TokenSampler` is a counter-based splitmix64 sampler with one 53-bit uniform per `(seed, counter)` and sorted inverse-CDF selection; it has no per-token Gumbel-max score. | `b70-engine/src/sampler.hpp` |
| FACT-DS3 | Our sampled chain/tree acceptance (`spec_accept_sampled`, `tree_sample_accept`) is exact target-sample matching and preserves serial token parity independent of draft candidate ranking. | `b70-engine/src/sampler.hpp`, `b70-engine/src/models/qwen4_dflash2_host.hpp`, `shared/test_shared_cpu.cpp` |
| FACT-DS4 | `MV_MAX = 8`, DFlash2 block `B = 8` / `MAX_DRAFT = 7`; DDTree builds over a fixed top-16 lattice; adaptive depth caps drafted nodes; sampled verify-fast is chain-only; JSON mask disables speculative decode; penalties disable branching tree. | `b70-engine/src/models/qwen4_graph.hpp`, `b70-engine/src/models/qwen4_dflash2_host.hpp` |
| FACT-DS5 | Host probe: exact serial parity `32/32` per config; per-node synthetic CRN-u tree beats raw/chain at `M = 5/8` (`1.081x–1.367x` raw, `1.098x–1.429x` chain), but fixed top-16 lattice draw/raw is `0.978x–1.013x` with same `M` rows/call. | `b70-engine/tests/drawspec_probe_cpu_test.cpp` deterministic run |
| FACT-DS6 | Production default is adaptive MTP4 greedy chain; DFlash2 tree is opt-in (`B70_DDTREE`/`--dflash`); MTP has no sampled top-k tree candidate set. | `b70-engine/src/models/qwen4_graph.hpp`, `docs/benches.md`, `docs/xedraft-glimpse.md` |
| OPEN-DS1 | No real Qwen4 DFlash2 per-node draft logits/lattice trace or B580 wall-clock measurement for draw-informed ranking exists. | — |
| OPEN-DS2 | No engine opt-in per-token Gumbel-max sampler law with serial parity is present. | — |

```text
Claim: Upstream's draw-informed Stage 1 ranking is not directly portable to
  arc-engine's current sampler/tree contract, and at M <= 8 on the fixed
  top-16 DDTree lattice it shows no reliable isolated tokens/call gain.
Premises: FACT-DS1, FACT-DS2, FACT-DS3, FACT-DS4, FACT-DS5, FACT-DS6.
Inference: deduction from the sampler-law and tree-budget contracts; induction
  from the deterministic host-only synthetic screens.
Gaps: OPEN-DS1, OPEN-DS2.
Counter: a per-node-prefix sampled tree or an opt-in per-token Gumbel-max
  sampler law could reopen a bounded Stage 2 GPU A/B if the host trace plus
  wall-clock gates in section 6 are met.
Verdict: reject / watch-only (clean negative for engine wiring; no default or
  checkpoints changed).
```
