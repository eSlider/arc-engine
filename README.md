# arc-engine — Intel Arc B580 GGUF inference

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-blue.svg)](UNLICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Native GGUF inference for Intel Arc B580** (Battlemage / Xe2, `intel_gpu_bmg_g21`).
One C++/SYCL binary — **no llama.cpp**, no OpenCL/Vulkan shim.

Vendored, AOT-tuned fork of Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this repo defaults to **B580 / G21**).

| 1× B580 (12 GB) | 2× B580 · natural text (4K) | 2× B580 · agent/code (4K) | 2× B580 · long context |
|-----------------|------------------------------|----------------------------|-------------------------|
| Qwen / Gemma / Llama / Phi, or Qwen4 `IQ2_XXS`; natural-text speed **not measured here** | **~147 tok/s** (`--mtp 1`, `UD-IQ4_XS`); DFlash2 110 | `GSQ IQ3_S`: 84.5 Go / 101.9 prose (DFlash2); `UD-IQ4_XS` Go: 93.5 (DFlash2); MTP1 on code: **not measured** | 64K `q8_0` on `UD-IQ4_XS`; 128K / 262K on `GSQ IQ3_S` — capacity, not a throughput claim |

## Why this exists

Most LLM stacks treat Arc as a second-class OpenCL/Vulkan backend.
`arc-engine` compiles kernels **ahead-of-time for `intel_gpu_bmg_g21`**,
loads standard GGUF (including IQ1/IQ2/IQ3), and speaks Level Zero / SYCL /
ESIMD / XMX directly.

**Purpose:** make a pair of Arc B580s a serious local Qwen4-35B box — fast
lossless decode, optional bit-exact speculative decoding, and 128K context on
denser IQ weights — without waiting for llama.cpp’s Arc path to catch up.

## Measured on 2× Arc B580 (2026-12-06 / 12-07)

Unless noted: Qwen4-35B-A3B, TP=2, AOT binary **~54 MiB**.

**Methodology:** an earlier benchmark round used a repeating 766-token prompt.
Repeat-text acceptance (~96%) overstates real throughput by ~2×, so repeat
numbers are intentionally not reported as performance. Everything below is
natural/agent text unless a condition says otherwise; cells we did not measure
say `not measured`.

### Decode on natural text (`UD-IQ4_XS`, 2 cards, ctx 4096, f16)

Prompt: 1 695 tokens of natural English; greedy, `--gen 128`; medians of 2–3 runs.

| Mode | Decode | Notes |
|------|-------:|-------|
| `--mtp 0` | 87.1 tok/s | base, lossless |
| `--mtp 1` | **147.3 tok/s** | best for text, lossless (+69% vs base) |
| `--mtp 2` | 99.8 tok/s | |
| `--mtp 3` | 84.0 tok/s | |
| DFlash2 `--spec 7` | 110.3 tok/s | +27% vs base, but slower than MTP1 |

`GSQ IQ3_S` — natural text, 2 cards, ctx 4096, `q8_0`, balanced, DFlash2
`--spec 7`, gen 512–900:

| Prompt | Decode | Acceptance |
|--------|-------:|-----------:|
| Go code | 84.5 tok/s | 51.3% |
| long prose | 101.9 tok/s | 67.5% |
| Go code on `UD-IQ4_XS` | 93.5 tok/s | 50.6% |

DFlash2 wins only on highly repetitive text (acceptance ~96%). On the
natural-English benchmark `--mtp 1` is both faster and lossless (147 vs 110
tok/s for DFlash2, 87 base). MTP1 on code is **not measured**; DFlash2 on code
gave 84.5 (`IQ3_S`) / 93.5 (`IQ4_XS`). Other combinations — MTP on `IQ3_S`,
DFlash2 at other depths, MTP on `IQ2` — are `not measured`.

DFlash2 is bit-exact vs `--mtp 0` on natural, short, and 64K `--kv q8_0`
prompts (see `b70-engine/scripts/parity-df2.sh`). On a degenerate repeating
prompt the first argmax can flip because attaching the drafter changes prefill
numerics; the verify step itself stays exact.

MTP parity vs `--mtp 0` is prompt-sensitive. On GSQ `IQ3_S` (2 cards, ctx 4096,
`--kv q8_0`, 256 greedy tokens) the **repeating** 766-token prompt keeps
MTP0/MTP1/MTP2 on one md5 after the `VerifyScope` revert (that wrap made
MTP1≠MTP2 at token 197 and did not help speed). On a **natural Go** prompt the
same setup can keep MTP1/MTP2/MTP3 agreeing with each other while differing
from MTP0 (near-tie flips); do not read the repeating-prompt md5 as a general
guarantee.

Prefill on the 1 695-token natural prompt: ~867–869 tok/s on `UD-IQ4_XS`;
~371–401 tok/s on `GSQ IQ3_S` (IQ MoE prefill is still scalar).

### Long context — capacity, not throughput

| Model / quant | ctx / KV | VRAM (mode) | Fits 2×12 GB |
|---------------|----------|-------------|--------------|
| `UD-IQ4_XS` | 32K / f16 | 21.40 GiB (DFlash2) | yes |
| `UD-IQ4_XS` | 64K / q8_0 | 21.51 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 128K / q8_0 | 17.68 GiB (MTP0), 18.40 GiB (DFlash2) | yes |
| `GSQ IQ3_S` | 262K / q8_0 | 20.01 GiB (DFlash2) | yes |

`UD-IQ4_XS` on 2×12 GB tops out around **~8K** at f16 KV and **~64K** with
`--kv q8_0`. 128K and 262K require the denser `GSQ IQ3_S`; its E12 load path
takes **15.2 s** for 17.68 GiB.

One long-prompt run exists: `GSQ IQ3_S`, ctx 262144, `q8_0`, DFlash2 `--spec 7`,
16.8K-token prompt → **157.6 tok/s decode / 371.5 tok/s prefill** (single run,
not a median; that prompt hit 100% acceptance, so treat it as a prompt-specific
upper bound). Natural/agent decode at 64K/128K is **not systematically
measured**.

### Agent / OpenCode expectations

Decode tok/s is **not** end-to-end agent tok/s. An agent client such as OpenCode
sends a ~17.6K-token system prompt; the cold prefill alone costs ~45–49 s on
`GSQ IQ3_S` (371–401 tok/s prefill) or ~20 s on `UD-IQ4_XS` (~870 tok/s).
`arc-engine-serve` has one engine slot, so requests serialize, and tool turns
add more round trips. Prefix caching (#580) reuses the unchanged prefix: a warm
turn measured **0.15 s** versus 49 s cold.

Practical planning: take the natural-text decode number above and add prefill
for the first turn. Do not compare wall-clock agent tok/s to these decode
figures.

### Low-bit IQ checkpoints

Native `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ1_S` / `IQ1_M`
with a fused group GEMV (full subgroup occupancy) and pinned host staging for
weight upload. IQ4_XS/IQ4_NL kernels are unchanged.

Support and capacity only — these rows were not measured on natural text:

| Checkpoint | Cards | ctx / KV | VRAM | Natural-text decode |
|------------|------:|----------|-----:|---------------------|
| GSQ-RCO `IQ3_S` | 2 | 4K / q8_0 | 16.12 GiB | `not measured` (84.5 on Go code with DFlash2, above) |
| GSQ-RCO `IQ3_S` | 2 | 32K / q8_0 | 16.47 GiB | `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 128K / q8_0 | 17.68 GiB | `not measured` |
| GSQ-RCO `IQ3_S` | 2 | 262K / q8_0 | 20.01 GiB | `not measured` |
| Unsloth `UD-IQ2_XXS` | 1 | 1K / q8_0 | 11.1 GiB | `not measured` |

Also:

- Long prefill (2427 tok) on `IQ3_S`: **383 tok/s** (was ~169 on the scalar path).
- Weight load for 17.68 GiB `IQ3_S` on two cards: **15.2 s** (E12
  pinned-staging path).
- llama.cpp greedy parity on `IQ3_S`: 32/32 tokens on two of three prompts;
  engine fast vs scalar path matches TOKENS on all three.
- `UD-IQ2_XXS` on one 12 GB card is tight: `B70_MEM_RESERVE_MB=128`, ctx ≤ 1K.
- `--kv` accepts only `f16` / `q8_0`; unknown values exit with `rc=2`
  (no silent f16 fallback).

## How it works

- **Native Xe2 path** — SYCL + ESIMD + XMX DPAS, AOT for Battlemage G21.
- **Standard GGUF** — BPE tokenizer in-process; FP16 or Q8_0 KV; IQ1–IQ4 family.
- **Tensor parallel** — `--cards 0,1` (or 4) with Level Zero BCS∥CCS pipelining.
- **Speculative decode** — `--mtp 0..7` (+ adaptive gate) and DFlash2 (`--dflash`).
- **Optional serve** — native C++ `--serve` / `--slots` continuous batching.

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
just to *run* a release binary or the GHCR image.

### Docker

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:latest
```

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
# Best default on natural text (UD-IQ4_XS medians above)
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."

# DFlash2 speculative decode (only wins on repeat text; not the agent default)
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash /path/qwen4-dflash2 \
  --cards 0,1 --ctx 4096 --spec 7 \
  --prompt "Explain what a GPU is in one paragraph."

# 128K on denser IQ3 (2×12 GB) — capacity; natural-text decode not measured
b70_engine \
  --model /path/Qwen4-*-IQ3_S.gguf \
  --cards 0,1 --ctx 131072 --kv q8_0 --mtp 0 \
  --prompt "Hello"
```

`b70_engine --help` lists flags (`--serve`, `--slots`, `--kv`, `--dflash`,
`--spec`, `--draft`, `--vision`, TP, …).

## Requirements

**Run (Docker / release):** Linux x86-64, **Intel Arc B580** (or other Xe2
`bmg_g21`), `/dev/dri` visible, a GGUF (or let the entrypoint download one).

**Build from source:** Intel oneAPI **2026.2** DPC++ + pinned `ocloc`/`libigc2`
(Ubuntu 26.04 / glibc ≥ 2.43) — see **[CONTRIBUTING.md](CONTRIBUTING.md)**.
Release binaries are **AOT G21** (`intel_gpu_bmg_g21`): kernels are
precompiled, so the first token does not pay a JIT cost.

> **Troubleshooting:** dev `scripts/build.sh --spirv` builds are JIT-only —
> every kernel is compiled on first use (a multi-second stall on the first
> token, repeated per process unless cached). Persist the SYCL cache with
> `SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=~/.cache/sycl`. Release binaries are
> AOT and need neither.

## Models

Standard GGUF only (`*.gguf` is gitignored):

- **Qwen4-35B-A3B** — merged GGUF + PLE ngram (`--ple`).
  `UD-IQ4_XS` (~20.5 GB) → TP=2; GSQ `IQ3_S` for 64K–128K; `IQ2_XXS` can fit one card.
- Optional MTP draft GGUF, or a DFlash2 drafter directory, for speculative decode.
- Smaller models (Qwen3.6-14B `Q4_K_M`, Gemma 4, Qwen2/3, Llama, Phi-3) fit one B580.

## Config (Docker / install-run)

| Env | Default | Meaning |
|-----|---------|---------|
| `ARC_ENGINE_MODEL` | auto-download | path to `.gguf` |
| `ARC_ENGINE_MODEL_URL` | Qwen2.5-3B Q4_K_M | URL if model missing |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` |
| `ARC_ENGINE_CTX` | `4096` | context length |
| `ARC_ENGINE_KV` | `q8_0` | `f16` or `q8_0` |
| `ARC_ENGINE_EXTRA` | _(empty)_ | extra CLI args before `--serve` |

## Develop

Build, layout, CI, semver releases, upstream patches:
**[CONTRIBUTING.md](CONTRIBUTING.md)** · **[UPSTREAM.md](UPSTREAM.md)**.

## Related

- Upstream lab: [steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab)
- Work mirror: [`vado/arc-engine`](https://git.produktor.io/vado/arc-engine)

## License

[Unlicense](UNLICENSE) (public domain). Upstream
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab);
IQ tables carry MIT attribution from llama.cpp.
