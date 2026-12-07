# arc-engine — Intel Arc B580 GGUF inference

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Native GGUF inference for Intel Arc B580** (Battlemage / Xe2,
`intel_gpu_bmg_g21`).

Most stacks treat Arc as a second-class OpenCL or Vulkan backend.
`arc-engine` is a single C++20 / SYCL binary with kernels compiled
**ahead-of-time for Battlemage G21**. It loads standard GGUF (including the
IQ1–IQ3 family), talks Level Zero / ESIMD / XMX directly, and does **not**
wrap llama.cpp on B580.

It is a vendored, AOT-tuned fork of Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this repo defaults to **B580 / G21**).
Latest release: **[v0.9.0](https://github.com/eSlider/arc-engine/releases/tag/v0.9.0)**
(AOT G21 binary **55.3 MiB**, 17 embedded device markers).

**Goal:** a practical local Qwen4-35B box on a pair of Arc B580s: fast
`--mtp 1` on natural text, optional DFlash2 when it helps, dense IQ weights
for long context, and a native `--serve` path with running-state checkpoints.

> **Arc A770M / DG2:** these Xe2 kernels do not run on Xe-HPG. Use the separate
> llama.cpp Vulkan path in [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md)
> (measured on A770M, Qwen4 `IQ2_S`, 128K, `q8_0`: **26–31 tok/s** decode,
> **400–435 tok/s** prefill at `-ub 2048`).

## What is inside

- **AOT Xe2 path** — SYCL + ESIMD + XMX DPAS, packaged for `intel_gpu_bmg_g21`
  (no SPIR-V/JIT in releases from v0.3.3+).
- **Standard GGUF** — in-process BPE tokenizer; KV `f16` or `q8_0`; IQ1–IQ4
  family with fused group GEMV and weight-once MoE prefill (E14).
- **Tensor parallel** — `--cards 0,1` (or 4) over Level Zero.
- **Speculative decode** — `--mtp 0..7` and DFlash2 (`--dflash` / `--spec`),
  with adaptive draft depth (E16; default EWMA).
- **Serve** — native C++ `--serve`; Qwen4 checkpoints via `--ckpt-slots` /
  `--ckpt-budget-mb` (~151 MiB/ckpt at TP=2).
- **Optional steering** — `--cvec` project-mode control vector for `qwen4exp`
  ([docs/control-vector.md](docs/control-vector.md)).

## Measured performance (2× Arc B580)

Unless noted: **Qwen4-35B-A3B**, TP=2, AOT binary above. Dates 2026-12-06 /
12-07. Figures are **natural / agent text**. An earlier repeating prompt pushed
DFlash2 acceptance ~96% and overstated throughput by ~2×; those peaks are not
used as claims. Full tables, parity notes, and adaptive-depth A/B:
[docs/benches.md](docs/benches.md).

### Decode (natural English, `UD-IQ4_XS`, ctx 4K, f16)

1.7K-token natural prompt; greedy; medians of 2–3 runs.

| Mode | Decode |
|------|-------:|
| `--mtp 0` | 87.1 tok/s |
| `--mtp 1` | **147.3 tok/s** (+69% vs base) |
| `--mtp 2` | 99.8 tok/s |
| `--mtp 3` | 84.0 tok/s |
| DFlash2 `--spec 7` | 110.3 tok/s (bit-exact vs MTP0; slower than MTP1 here) |

**Default on natural English: `--mtp 1`.** DFlash2 wins on highly repetitive
text. Prefill on this quant is ~870 tok/s.

### Decode (code / prose / agent, `GSQ IQ3_S`, DFlash2)

Balanced mode, `--spec 7`, `q8_0`.

| Prompt | Decode | Acceptance |
|--------|-------:|-----------:|
| Go code @ 4K | 84.5 tok/s | 51.3% |
| long prose @ 4K | 101.9 tok/s | 67.5% |
| free-form agent (~18K ctx, 700+ gen) | **50–75 tok/s** | 35–45% |
| same agent request via `--serve` | 63 tok/s | — |

Allocated context size does not slow a fixed 900-tok prompt: ~70–74 tok/s from
ctx 4K through 262K at 42.2% acceptance. That is KV reservation, not decode of
a filled 262K natural prompt (`not measured`).

### Prefill (`GSQ IQ3_S`, q8_0, E14 grouped MoE; medians)

| Prompt length | Prefill | Before E14 |
|---------------|--------:|-----------:|
| 11.5K | **765.1 tok/s** | 370.8 |
| 30K | **744.8 tok/s** | 365.3 |
| 185K | **633.1 tok/s** | 336.6 (551 s → 293 s) |

### Long context on 2×12 GB

| Quant | Fits | Notes |
|-------|------|-------|
| `UD-IQ4_XS` | ~64K with `--kv q8_0` (~8K at f16) | |
| `GSQ IQ3_S` | 128K–262K with `q8_0` | e.g. 128K MTP0 = 17.68 GiB |

Systematic natural/agent decode with a filled 64K/128K/262K prompt is still
`not measured`. One prompt-specific upper bound (16.8K prompt @ 262K, 100%
DFlash2 accept): 157.6 tok/s; treat as non-median.

### Serve checkpoints

`--ckpt-slots` (default 4) + `--ckpt-budget-mb` (default 1536). One measured
compaction path: restore **8 ms** vs **65 s** cold prefill (228K → 24K tokens).
In-process only; restart clears them.

## Run

**Host:** Linux x86-64, Arc B580 (or other Xe2 `bmg_g21`), `/dev/dri` + Level
Zero, glibc ≥ 2.43. No oneAPI required to *run* a release binary or the GHCR
image.

### Docker

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:v0.9.0
```

`:latest` tracks the newest release. Missing `/models/*.gguf` downloads a small
default (Qwen2.5-3B Q4_K_M). Override with `ARC_ENGINE_MODEL`.

```bash
docker compose up
```

### Install script

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Installs under `~/.local/share/arc-engine`, fetches a GGUF if needed, runs
`--serve`. Env: `ARC_ENGINE_MODEL`, `ARC_ENGINE_CARDS`, `ARC_ENGINE_CTX`,
`ARC_ENGINE_KV`, `ARC_ENGINE_SKIP_RUN=1`, `ARC_ENGINE_EXTRA`.

### Binary

```bash
# Best default on natural text
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."

# DFlash2 when the text is repetitive
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash /path/qwen4-dflash2 \
  --cards 0,1 --ctx 4096 --spec 7 \
  --prompt "Explain what a GPU is in one paragraph."
```

`b70_engine --help` lists flags (`--serve`, `--slots`, `--kv`, `--dflash`,
`--spec`, `--cvec`, TP, …).

**Build from source:** Intel oneAPI **2026.2** DPC++ + pinned `ocloc` /
`libigc2` (Ubuntu 26.04 / glibc ≥ 2.43). See [CONTRIBUTING.md](CONTRIBUTING.md).
`--spirv` is **dev-only** (JIT stall on first token).

## Models

Standard GGUF only (`*.gguf` is gitignored):

- **Qwen4-35B-A3B** + PLE ngram (`--ple`): `UD-IQ4_XS` (~20.5 GB) for TP=2;
  `GSQ IQ3_S` for 64K–262K; `IQ2_XXS` can fit one card.
- Optional MTP draft GGUF or DFlash2 drafter directory.
- Smaller models (Qwen3.6-14B, Gemma 4, Qwen2/3, Llama, Phi-3) fit one B580.

## Further reading

| Topic | Doc |
|-------|-----|
| Full benches, parity, adaptive depth A/B | [docs/benches.md](docs/benches.md) |
| DG2 / A770M via llama.cpp Vulkan | [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md) |
| Why Vulkan IQ prefill stays slow | [docs/llama-vulkan-iq-prefill.md](docs/llama-vulkan-iq-prefill.md) |
| Native DG2 engine port (not usable yet) | [docs/dg2-engine-port-notes.md](docs/dg2-engine-port-notes.md) |
| Control vectors | [docs/control-vector.md](docs/control-vector.md) |
| Build, CI, releases | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Upstream tracking | [UPSTREAM.md](UPSTREAM.md) |
| Work mirror | [vado/arc-engine](https://git.produktor.io/vado/arc-engine) |

## License

[MIT](LICENSE). Copyright (c) 2026 Andriy Oblivantsev.

Upstream `b70_engine` was released into the public domain (Unlicense). IQ tables
in `shared/iq_tables.hpp` keep MIT attribution from llama.cpp.
