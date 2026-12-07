# arc-engine — Intel Arc B580 GGUF inference

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Native GGUF inference for Intel Arc B580** (Battlemage / Xe2, `intel_gpu_bmg_g21`).
One C++/SYCL binary for Xe2 — no OpenCL/Vulkan shim on B580. DG2 (Arc A770M)
does not run these kernels; use the separate llama.cpp Vulkan path in
[docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md).

Vendored, AOT-tuned fork of Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this repo defaults to **B580 / G21**).
Release packages from **v0.3.3+** are **AOT G21** (no SPIR-V/JIT fallback).
Latest: **v0.9.0** — opt-in `--cvec` (E19 #601), adaptive DFlash-2 depth (E16 #594),
JIT `B70_ARCH=dg2` profile + DPAS test image, DG2/A770M llama.cpp path,
`--serve` checkpoints (#582), E14 IQ MoE prefill (~2× on `GSQ IQ3_S`).

### Headline (2× Arc B580, measured)

Natural / agent text only. Repeat-prompt peaks (~2× higher acceptance) are
**not** used as performance claims — see [methodology](#measured-on-2-arc-b580-2026-12-06--12-07).

| Setup | Result |
|-------|--------|
| `UD-IQ4_XS`, `--mtp 1`, natural English @ 4K | **147.3 tok/s** decode (best default; +69% vs `--mtp 0` 87.1) |
| `UD-IQ4_XS`, DFlash2 `--spec 7`, same prompt | **110.3 tok/s** (bit-exact vs `--mtp 0`; slower than MTP1 here) |
| `GSQ IQ3_S`, DFlash2, Go code / long prose @ 4K | **84.5 / 101.9 tok/s** decode (accept 51% / 68%) |
| `GSQ IQ3_S`, DFlash2, free-form agent (~18K ctx) | **50–75 tok/s** decode (accept 35–45%; 700+ gen) |
| `GSQ IQ3_S` prefill (q8_0, E14; medians) | **765.1 / 744.8 / 633.1 tok/s** @ 11 501 / 29 835 / 185 480 (was 370.8 / 365.3 / 336.6) |
| DFlash2 adaptive depth (E16, prose @ 32K) | Default EWMA; window-8 opt-in **+3.2%** @ 256 tok (**89.93** vs 87.13), **−3.3%** @ 768 — keep EWMA |
| Long context on 2×12 GB | Capacity: 64K `UD-IQ4_XS` (`q8_0`); 128K–262K `GSQ IQ3_S`. Fixed 900-tok DFlash2 decode stays ~70–74 tok/s from ctx 4K–262K; filled long-prompt natural decode beyond the agent case above is **not measured** |

1× B580 still runs smaller GGUFs (Qwen / Gemma / Llama / Phi) or Qwen4
`IQ2_XXS`; natural-text speed on one card is **not measured** here.

## Why this exists

Most LLM stacks treat Arc as a second-class OpenCL/Vulkan backend.
`arc-engine` compiles kernels **ahead-of-time for `intel_gpu_bmg_g21`**,
loads standard GGUF (including IQ1/IQ2/IQ3), and speaks Level Zero / SYCL /
ESIMD / XMX directly.

**Purpose:** a practical local Qwen4-35B box on a pair of Arc B580s — fast
`--mtp 1` on natural text, optional DFlash2 when it helps, and dense IQ weights
for long context — without waiting for llama.cpp’s Arc path to catch up.

## Measured on 2× Arc B580 (2026-12-06 / 12-07)

Unless noted: Qwen4-35B-A3B, TP=2, AOT binary **55.3 MiB** (`ghcr.io/eslider/arc-engine:v0.9.0`
embeds `intel_gpu_bmg_g21`, marker count 17).

**Methodology:** an earlier round used a repeating 766-token prompt.
Repeat-text DFlash2 acceptance (~96%) overstates real throughput by ~2×, so
those numbers are not reported as performance. Everything below is
natural/agent text unless stated; unmeasured cells say `not measured`.

### Decode — natural English (`UD-IQ4_XS`, 2 cards, ctx 4096, f16)

Prompt: 1 695 tokens of natural English; greedy, `--gen 128`; medians of 2–3 runs.

| Mode | Decode | Notes |
|------|-------:|-------|
| `--mtp 0` | 87.1 tok/s | base |
| `--mtp 1` | **147.3 tok/s** | best for this text (+69% vs base) |
| `--mtp 2` | 99.8 tok/s | |
| `--mtp 3` | 84.0 tok/s | |
| DFlash2 `--spec 7` | 110.3 tok/s | +27% vs base; slower than MTP1 here |

### Decode — code / prose with DFlash2 (`GSQ IQ3_S`, 2 cards, ctx 4096, `q8_0`)

Balanced mode, DFlash2 `--spec 7`, gen 512–900:

| Prompt | Decode | Acceptance |
|--------|-------:|-----------:|
| Go code | 84.5 tok/s | 51.3% |
| long prose | 101.9 tok/s | 67.5% |
| Go code on `UD-IQ4_XS` | 93.5 tok/s | 50.6% |

### Decode — agent text & allocated context (`GSQ IQ3_S`, DFlash2 `--spec 7`, `q8_0`)

Free-form agent answers are slower than the 4K code/prose table above (lower
acceptance, longer generation):

| Prompt | Decode | Acceptance | Notes |
|--------|-------:|-----------:|-------|
| long free-form agent answer | **50–75 tok/s** | 35–45% | range across runs; 700+ gen; ~18K ctx |
| same request via `arc-engine-serve` | 63 tok/s | — | chat template; 761 gen |

Allocated context size does not slow decode for a fixed prompt. The same
900-token prompt at ctx 4 096 / 32 768 / 65 536 / 131 072 / 262 144 measured
**69.5 / 73.8 / 73.2 / 73.2 / 73.9 tok/s** at a constant **42.2%** acceptance
(2 cards, DFlash2). That is throughput vs KV reservation, not decode of a
filled 262K natural prompt — the latter is `not measured`.

DFlash2 wins on highly repetitive text (acceptance ~96%). On the
natural-English benchmark above, `--mtp 1` is both faster and the practical
default (147.3 vs 110.3). **MTP1 on code is `not measured`.** Other
combinations (MTP on `IQ3_S`, other `--spec`, MTP on `IQ2`) are `not measured`.

Prefill: ~867–869 tok/s (`UD-IQ4_XS`, unchanged). `GSQ IQ3_S` (2 cards, q8_0,
exclusive GPU, medians): **765.1 tok/s** @ 11 501 tok (was 370.8), **744.8** @
29 835 (was 365.3), **633.1** @ 185 480 (was 336.6; 551 s → 293 s). Goal ≥700
tok/s at 11.5K/30K is met; at 185K the leftover is attention, not MoE.

### Adaptive draft depth (E16)

`--spec 7` is a cap; the per-step depth is chosen on the host from the accepted
drafts of recent steps. The default is the Wave-8C EWMA of accepted drafts per
step. `B70_DF2_DEPTH_WINDOW=N` switches to the mean of the last N steps with a
hysteresis band (`B70_DF2_DEPTH_HYST`, default 0.35 accepted tokens);
`window 0` keeps the EWMA path byte-identical, so an unflagged rollout changes
nothing. Lossless by construction: the depth only changes how many drafts a step
proposes, and in f16 every policy and depth stays bit-identical to `--mtp 0`.

Measured (`GSQ IQ3_S`, 2 cards, balanced, `q8_0`, ctx 32 768, prose prompt,
medians of 3×256 / 2×768 generated). These 32K figures are **not** the 4K
DFlash2 Go/prose table above.

| policy | 256 tok | accept | nd | 768 tok | accept | nd |
|--------|--------:|-------:|---:|--------:|-------:|---:|
| legacy EWMA (default) | 87.13 tok/s | 47.6% | 5.67 | **82.29 tok/s** | 47.7% | 4.95 |
| window 8 | **89.93 tok/s** | 52.3% | 4.50 | 79.60 tok/s | 47.5% | 4.23 |
| window 16 | 88.10 tok/s | 51.9% | 4.37 | 75.81 tok/s | 45.6% | 3.90 |

On repetitive 11.5K text the three policies are 137.28 / 137.58 / 137.97 tok/s
(77.9 / 78.5 / 78.5% acceptance): no effect. Window-8 is at most **+3.2%** at
256 tokens and loses up to **~8%** at 768, so the default stays EWMA
(`B70_DF2_DEPTH_WINDOW=0`). Per-slot acceptance (0.84, 0.62, 0.52, 0.52, 0.44,
0.32, 0.27): a shallower verify is ~12% cheaper per step at nd 4.5 vs 5.7, but
slots 5–7 return only 0.44 / 0.32 / 0.27, so the table still errs deep on
natural text (fixed `--spec 3` is +5.8% there). Next lever: depth from marginal
slot acceptance, not a wider window.

### Parity (greedy)

- **DFlash2** is bit-exact vs `--mtp 0` on natural, short, and 64K `--kv q8_0`
  prompts (`b70-engine/scripts/parity-df2.sh`), at `--spec 7` and at a capped
  `--spec 3` (E16 added the second depth). On a degenerate repeating prompt the
  first argmax can flip when the drafter is attached (prefill numerics); the
  verify step itself stays exact.
- **Under `q8_0` KV the verify is not batch-invariant either**, so a different
  M trajectory can move a near-tie: E16's prose prompt (256 tokens) put
  `plain`+adaptive on one md5 and fixed-depth-7+window on another, diverging at
  generated token 63. In `--mode lossless` (f16 KV) the same four runs were
  bit-identical. A cross-depth or cross-policy `TOKENS` comparison is only
  meaningful in lossless mode.
- **MTP vs `--mtp 0`** is prompt-sensitive with quantized KV. On `GSQ IQ3_S`
  (2 cards, ctx 4096, `q8_0`, 256 tokens) the **repeating** 766-token prompt
  keeps MTP0/1/2 on one md5 after the `VerifyScope` revert, while a **natural
  Go** prompt can put MTP1/2/3 on one md5 and MTP0 on another (q8_0 KV is not
  batch-invariant). With `--mode lossless` (f16 KV) MTP0/1/2/3 and DFlash2
  agreed on all three E14 prompts. Do not treat any single md5 as a guarantee.

### Long context — capacity, not throughput

| Model / quant | ctx / KV | VRAM (mode) | Fits 2×12 GB |
|---------------|----------|-------------|--------------|
| `UD-IQ4_XS` | 32K / f16 | 21.40 GiB (DFlash2) | yes |
| `UD-IQ4_XS` | 64K / q8_0 | 21.51 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 128K / q8_0 | 17.68 GiB (MTP0), 18.40 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 262K / q8_0 | 20.01 GiB (DFlash2) | yes |

`UD-IQ4_XS` on 2×12 GB tops out around **~8K** at f16 KV and **~64K** with
`--kv q8_0`. 128K / 262K need denser `GSQ IQ3_S` (E12 load **15.2 s** for
17.68 GiB).

One long-prompt run (not a median): `GSQ IQ3_S`, ctx 262144, `q8_0`, DFlash2
`--spec 7`, 16.8K-token prompt → **157.6 tok/s** decode at **100%** acceptance on
that prompt — treat as prompt-specific upper bound (its prefill figure predates
the E14 grouped MoE prefill). Free-form agent decode is measured around ~18K
(50–75 tok/s above); systematic natural/agent decode with a filled 64K/128K/262K
prompt is still **not measured**.

### Agent / OpenCode expectations

Decode tok/s ≠ end-to-end agent tok/s. A ~17.6K-token system prompt costs
about **~23 s** cold prefill on `GSQ IQ3_S` (≈17.6K / 765 tok/s) or **~20 s** on
`UD-IQ4_XS` (~870 tok/s), before any decode. `--serve`
currently has one engine slot, so requests serialize; tool turns add round
trips.

**Running-state checkpoints** (`--ckpt-slots`, default 4; `0` = off) are on
`main` for Qwen4 `--serve` / `--slots 1`. KV stays positional (not copied);
each save holds GDN/PLE/indexer/MTP running state — about **151 MiB/ckpt** at
TP=2. Host RAM is also capped by `--ckpt-budget-mb` (default **1536**; `0` =
slot-count only); the pinned root (id 0) is never dropped for budget. Protocol:
`S`/`L`/`U` plus `T` for absolute prefill end; `@@SAVED` may list multiple
`evicted=` ids; `@@READY` reports `ckpt=`.

One measured serve path (companion client, greedy match): cold session
228 083 tokens → compaction to 23 959 — restore **8 ms** vs **64.98 s** cold
prefill (~10×) and vs **689.28 s** for the full uncompacted session. Checkpoints
are in-process only (restart clears them). Do not treat that 8 ms as a general
warm-prefix number for every client.

### Low-bit IQ — support / VRAM

Native `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ1_S` / `IQ1_M`
(fused group GEMV + pinned staging, plus a weight-once grouped MoE prefill that
decodes one 8-value group per expert row and reuses it across the tokens routed
to that expert). IQ4_XS/IQ4_NL unchanged.

| Checkpoint | Cards | ctx / KV | VRAM | Natural-text decode |
|------------|------:|----------|-----:|---------------------|
| GSQ-RCO `IQ3_S` | 2 | 4K / q8_0 | 16.12 GiB | DFlash2 Go / prose **84.5 / 101.9** (above) |
| GSQ-RCO `IQ3_S` | 2 | ~18K / q8_0 | — | DFlash2 free-form agent **50–75** (above) |
| GSQ-RCO `IQ3_S` | 2 | 32K / q8_0 | 16.47 GiB | filled-prompt natural: `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 128K / q8_0 | 17.68 GiB | filled-prompt natural: `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 262K / q8_0 | 20.01 GiB | filled-prompt natural: `not measured` |
| Unsloth `UD-IQ2_XXS` | 1 | 1K / q8_0 | 11.1 GiB | `not measured` |

Also: see the E14 prefill medians above. The grouped MoE path keeps the scalar
per-(token, row) fp32 order (GPU test: 0/30720 act diffs and 0/20480 out diffs
vs scalar across all 7 IQ types), so greedy TOKENS match the previous binary
(MTP0–3 and DFlash-2 equal on three lossless prompts). llama.cpp greedy parity
32/32 on two of three prompts; `UD-IQ2_XXS` needs `B70_MEM_RESERVE_MB=128`,
ctx ≤ 1K; `--kv` only `f16` / `q8_0` (unknown → `rc=2`).

## How it works

- **Native Xe2 path** — SYCL + ESIMD + XMX DPAS, AOT for Battlemage G21.
- **Standard GGUF** — BPE tokenizer in-process; FP16 or Q8_0 KV; IQ1–IQ4 family.
- **Tensor parallel** — `--cards 0,1` (or 4) with Level Zero BCS∥CCS pipelining.
- **Speculative decode** — `--mtp 0..7` (+ adaptive gate) and DFlash2 (`--dflash`).
- **Optional serve** — native C++ `--serve` / `--slots`; Qwen4 running-state
  checkpoints via `--ckpt-slots` / `--ckpt-budget-mb` (see Agent section).
- **Optional control vector** — `--cvec` / `--cvec-layers` project-mode residual
  steering for `qwen4exp` (default off; see [docs/control-vector.md](docs/control-vector.md)).

```mermaid
graph LR
    GGUF["GGUF weights<br/>IQ1–4 · Qwen · Gemma · …"] --> ENG["b70_engine<br/>C++20 / SYCL / ESIMD / XMX"]
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Intel Arc B580<br/>Xe2 Battlemage"]
    ENG --> TP["TP=1 / 2 / 4<br/>Level Zero"]
    ENG --> SPEC["MTP · DFlash2<br/>speculative decode"]
```

## Run

Needs an Arc GPU on the host (`/dev/dri` + Level Zero). No oneAPI required
just to *run* a release binary or the GHCR image (glibc ≥ 2.43 / Ubuntu 26.04
base).

### Docker

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:v0.9.0
```

`:latest` tracks the newest release tag.

No `.gguf` under `/models`? The entrypoint downloads a small default
(Qwen2.5-3B Q4_K_M). Override with `-e ARC_ENGINE_MODEL=/models/your.gguf`.

```bash
docker compose up
```

### Curl install

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Installs under `~/.local/share/arc-engine`, fetches a GGUF if missing, runs
`--serve`. Env: `ARC_ENGINE_MODEL`, `ARC_ENGINE_CARDS`, `ARC_ENGINE_CTX`,
`ARC_ENGINE_KV`, `ARC_ENGINE_SKIP_RUN=1`.

### Release binary / local build

```bash
# Best default on natural text (UD-IQ4_XS table above)
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."

# DFlash2 (wins on repetitive text; not the natural-text default)
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash /path/qwen4-dflash2 \
  --cards 0,1 --ctx 4096 --spec 7 \
  --prompt "Explain what a GPU is in one paragraph."

# 128K capacity on denser IQ3 — natural decode at 128K not measured
b70_engine \
  --model /path/Qwen4-*-IQ3_S.gguf \
  --cards 0,1 --ctx 131072 --kv q8_0 --mtp 0 \
  --prompt "Hello"
```

`b70_engine --help` lists flags (`--serve`, `--slots`, `--kv`, `--dflash`,
`--spec`, `--draft`, `--vision`, TP, …).

## Requirements

> **DG2 / Arc A770M users:** this engine's kernels are Xe2-shaped
> (`joint_matrix` bf16 16×16, 256-GRF, 2D block loads) and do not run on
> Xe-HPG. Use the llama.cpp path instead — see
> [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md). Measured on A770M,
> Qwen4-35B-A3B `IQ2_S`, ctx 128K, `q8_0` KV: Vulkan decode **26–31 tok/s**,
> prefill **400–435 tok/s** at serve default `-ub 2048` (lower `-ub` band
> 287–330 / 26–28; SYCL decode stays ~3–4 tok/s). Why IQ prefill stays far
> below OpenVINO on the same card:
> [docs/llama-vulkan-iq-prefill.md](docs/llama-vulkan-iq-prefill.md).

**Run (Docker / release):** Linux x86-64, **Intel Arc B580** (or other Xe2
`bmg_g21`), `/dev/dri` visible, glibc ≥ 2.43 (Ubuntu 26.04 image), a GGUF.

**Build from source:** Intel oneAPI **2026.2** DPC++ + pinned `ocloc`/`libigc2`
(Ubuntu 26.04 / glibc ≥ 2.43) — see **[CONTRIBUTING.md](CONTRIBUTING.md)**.
Releases are **AOT G21**; `--spirv` is **dev-only** (JIT stall on first token
unless `SYCL_CACHE_PERSISTENT=1`).

## Models

Standard GGUF only (`*.gguf` is gitignored):

- **Qwen4-35B-A3B** — merged GGUF + PLE ngram (`--ple`).
  `UD-IQ4_XS` (~20.5 GB) → TP=2; GSQ `IQ3_S` for 64K–262K; `IQ2_XXS` can fit one card.
- Optional MTP draft GGUF or DFlash2 drafter directory for speculative decode.
- Smaller models (Qwen3.6-14B `Q4_K_M`, Gemma 4, Qwen2/3, Llama, Phi-3) fit one B580.

## Config (Docker / install-run)

| Env | Default | Meaning |
|-----|---------|---------|
| `ARC_ENGINE_MODEL` | auto-download | path to `.gguf` |
| `ARC_ENGINE_MODEL_URL` | Qwen2.5-3B Q4_K_M | URL if model missing |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` |
| `ARC_ENGINE_CTX` | `4096` | context length |
| `ARC_ENGINE_KV` | `q8_0` | `f16` or `q8_0` |
| `ARC_ENGINE_EXTRA` | _(empty)_ | extra CLI args before `--serve` (e.g. `--ckpt-slots 4 --ckpt-budget-mb 1536`) |

## Develop

Build, layout, CI, semver releases, upstream patches:
**[CONTRIBUTING.md](CONTRIBUTING.md)** · **[UPSTREAM.md](UPSTREAM.md)**.

## Related

- Upstream lab: [steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab)
- Work mirror: [`vado/arc-engine`](https://git.produktor.io/vado/arc-engine)
- DG2 / A770M llama.cpp path: [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md)
- Why Vulkan IQ prefill is slow (MMQ gates): [docs/llama-vulkan-iq-prefill.md](docs/llama-vulkan-iq-prefill.md)
- Native DG2 engine port status (not usable yet): [docs/dg2-engine-port-notes.md](docs/dg2-engine-port-notes.md)
- Control vector (`--cvec`): [docs/control-vector.md](docs/control-vector.md)

## License

[MIT](LICENSE) — Copyright (c) 2026 Andriy Oblivantsev.

Upstream [`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
was released into the public domain (Unlicense); this fork is MIT-licensed.
IQ tables in `shared/iq_tables.hpp` keep MIT attribution from llama.cpp.
