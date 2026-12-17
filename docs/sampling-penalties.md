---
type: reference
status: current
subject: engine
---

# Opt-in sampling penalties

`b70_engine` can penalize recently used tokens during sampling to reduce
repetition and drift in long sampled outputs. The feature is **off by
default**: neutral defaults leave greedy decoding and the existing
temperature/top-k/top-p sampler bit-identical.

## CLI flags

| flag | default | range | meaning |
|---|---:|---:|---|
| `--repetition-penalty R` | `1.0` | `>= 1` | Multiplicative penalty applied once per distinct token in the window. `1.0` disables it. |
| `--frequency-penalty F` | `0.0` | finite | Added penalty multiplied by the token's occurrence count in the window. `0.0` disables it. |
| `--presence-penalty P` | `0.0` | finite | Added penalty applied once per distinct token in the window. `0.0` disables it. |
| `--penalty-last-n N` | `64` | `0..4096` | Size of the bounded recent-token window. `0` disables the window and is rejected when any penalty is non-neutral. |

Examples:

```sh
# Multiplicative repetition penalty over the last 64 committed tokens
b70_engine --model model.gguf --temperature 0.8 --top-p 0.95 --top-k 20 \
  --seed 42 --repetition-penalty 1.08 --penalty-last-n 64 --prompt "..."

# OpenAI-style additive penalties
b70_engine --model model.gguf --temperature 0.8 --seed 42 \
  --frequency-penalty 0.15 --presence-penalty 0.10 --penalty-last-n 64 --gen 512
```

## Serve protocol

`K` keeps its existing four-argument form and adds an optional four-argument
penalty extension:

```text
K <temperature> <top_p> <top_k> <seed>
K <temperature> <top_p> <top_k> <seed> <repetition_penalty> <frequency_penalty> <presence_penalty> <penalty_last_n>
```

A four-argument `K` selects neutral penalties and therefore behaves exactly as
before. Invalid values or partial extensions answer
`@@ERR bad_sampling K ...`. The capability banner advertises
`@@CAP ... sampling=1 penalties=1`.

## Window and semantics

- The window is the last `N` **committed** tokens of the active sequence
  (prompt plus accepted/generated tokens), in chronological order, capped at
  `N`. It is bounded: tokens older than the last `N` never affect logits.
- A fresh sequence, `R` reset, or a restored checkpoint/base snapshot uses the
  restored committed token history. Prefix reuse continues the resident token
  history; no extra protocol state is needed.
- Penalties are applied to finite logits of token ids present in the window, in
  this order:
  1. `repetition_penalty`: for each distinct token once, `logit /= R` when
     `logit > 0`, `logit *= R` when `logit < 0`, zero unchanged.
  2. `-frequency_penalty * count` where `count` is the number of occurrences in
     the window.
  3. `-presence_penalty` once for each distinct token in the window.
- Non-finite logits (masked `-inf` or `NaN`) are left untouched.
- With penalties disabled, no history is read and the existing sampling code
  runs on the original logits pointer without extra passes.

## Greedy and determinism

- `temperature <= 0` with neutral penalties remains the original GPU argmax
  path, byte-identical.
- `temperature <= 0` with active penalties copies the full logits row, applies
  the penalties and picks the host argmax (lower token id on ties).
- With `temperature > 0` the counter-based RNG remains keyed by `(seed,
  absolute sample position)`, unchanged. Same prompt, history, parameters and
  seed reproduce the same token stream.
- Speculative sampling keeps its serial-equivalence contract: verify row `r`
  uses position counter `pos0 + r + 1` and the window over committed history
  plus the chain tokens through row `r`. Full-row verify, lazy verify
  (`B70_SPEC_VERIFY_FAST=1`) and non-speculative sampling emit bit-identical
  tokens for the same seed. Active penalties disable the branching DDTree walk
  so verification stays chain-ordered; they never change greedy/sampled tokens
  outside the penalty itself.

## GPU smoke (Qwen4-35B-A3B XeBit3, TP=2, balanced q8_0, MTP4 adaptive)

Single sequence (`ctx=8192`), `temperature=0.9`, `top_p=0.95`, `top_k=20`,
`seed=42`, `max_tokens=512`, chat prompt, one run per arm (penalty arm repeated
to check seeded determinism). `repeat4` is the fraction of repeated 4-grams in
the generated token stream.

| workload | arm | tokens | stopped / budget | distinct | repeat4 | max run | decode tok/s |
|---|---|---:|---|---:|---:|---:|---:|
| coding | baseline (no penalty) | 512 | 0 / 512 | 0.369 | 0.257 | 7 | 182.6 |
| coding | repetition 1.10, last_n 64 | 512 | 0 / 512 | 0.566 | 0.002 | 1 | 171.3 / 178.2 |
| coding | frequency 0.20, last_n 64 | 512 | 0 / 512 | 0.545 | 0.010 | 1 | 169.4 |
| natural | baseline (no penalty) | 512 | 0 / 512 | 0.584 | 0.006 | 2 | 167.4 |
| natural | repetition 1.10, last_n 64 | 512 | 0 / 512 | 0.650 | 0.002 | 1 | 163.3 |
| natural | frequency 0.20, last_n 64 | 512 | 0 / 512 | 0.604 | 0.002 | 2 | 164.5 |

- Seeded determinism: the two repetition runs produced identical token IDs
  (`sha256` equal), including across `R` resets in the serve process.
- Greedy off-state parity: `K 0 1 0 0` and `K 0 1 0 0 1.0 0.0 0.0 64`
  produced identical 128-token outputs.
- Speculative vs non-speculative with penalties: exact token equality in
  lossless f16 (baseline and penalised arms both equal, 160 tokens). In
  balanced q8_0 the baseline arm also diverges at the verify batch, matching
  the documented q8_0 verify-batch non-invariance; the penalty path does not
  change that contract.
- All workloads reached the 512-token budget; penalty runs stayed coherent and
  did not shorten output. Decode speed stayed within run-to-run/acceptance
  variation (host penalty cost is not visible in tok/s on this smoke).

## CPU coverage

The host-only suite `shared/test_shared_cpu.cpp` covers:

- off-state parity against pre-penalty fixed vectors, including a supplied
  history and neutral `penalty_last_n`;
- penalty formula (multiplicative repetition, frequency count, presence once,
  sign handling, non-finite passthrough);
- window boundaries (`N = 0/1/exact/oversized`), window construction, and
  reset/rebuild semantics;
- invalid parameters failing closed;
- seeded determinism and bounded-window isolation;
- serial versus speculative verify bit-exactness (chain, full rows, lazy rows,
  mismatch handling, penalized greedy).
