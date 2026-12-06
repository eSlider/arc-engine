# arc-engine — Intel Arc B580 GGUF inference

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-blue.svg)](UNLICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![Target: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)
[![GitHub Stars](https://img.shields.io/github/stars/eSlider/arc-engine?style=social)](https://github.com/eSlider/arc-engine/stargazers)

**Run GGUF LLMs natively on Intel Arc B580** (Battlemage / Xe2, `intel_gpu_bmg_g21`).
One C++/SYCL binary — **no llama.cpp**, no OpenCL shim.

Vendored and AOT-tuned fork of Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this repo defaults to **B580 / G21**).

## What it solves

Most LLM stacks treat Arc as a second-class OpenCL/Vulkan backend.
`arc-engine` compiles kernels **ahead-of-time for `intel_gpu_bmg_g21`**,
loads standard GGUF weights, and speaks Level Zero / SYCL / ESIMD / XMX directly.

| You have | You get |
|----------|---------|
| 1× Arc B580 (12 GB) | Single-card GGUF decode for Qwen3.6-14B, Gemma 4, Llama, Phi-3, … |
| 2× Arc B580 | Qwen4-35B-A3B — **~147 tok/s** lossless (`--mtp 1`), **~208 tok/s** DFlash2 @ 64K |
| oneAPI 2026.2 on Linux | Reproducible AOT build via `scripts/build.sh` (pinned `ocloc` bootstrap) |

## Measured on 2× Arc B580 (2026-12-06)

Qwen4-35B-A3B `UD-IQ4_XS`, TP=2, AOT binary **53 MB**.
Decode columns are medians on a repeating prompt (766 tok) vs natural text (1695 tok).

### Speculative decode

| Mode | Prefill | Decode (repeat) | Decode (natural) |
|------|---------|-----------------|------------------|
| `--mtp 0` | 884–888 tok/s | 109.2 tok/s | 87.1 tok/s |
| `--mtp 1` | 884–888 tok/s | **168.5 tok/s** | **147.3 tok/s** |
| `--mtp 2` | 884–888 tok/s | 129.8 tok/s | 99.8 tok/s |
| `--mtp 3 --mtp-adaptive` | 878 tok/s | 119.8 tok/s | 84.0 tok/s |
| `--dflash <qwen4-dflash2> --spec 7` | 727 tok/s | **190.7 tok/s** | 110.3 tok/s |

**Default:** `--mtp 1` — best lossless speed on natural text.
DFlash2 is bit-exact vs `--mtp 0` on natural prompts (128/128, md5 match);
a degenerate repeating prompt can diverge at token 0 when the drafter is attached.

### Long context (DFlash2)

| Setup | Decode (repeat) |
|-------|-----------------|
| DFlash2 `--spec 7`, 32K, `--kv f16` | 184.7 tok/s |
| DFlash2 `--spec 7`, 64K, `--kv q8_0` | **208.4 tok/s** |

### 128K context

| Quant | KV | VRAM | Decode (MTP0) | Status |
|-------|----|------|---------------|--------|
| GSQ `IQ3_S` | `--kv q8_0` | 17.68 GiB | **70.75 tok/s** | verified, coherent output |

`UD-IQ4_XS` tops out around **~8K** at f16 KV and **~64K** with `--kv q8_0` + DFlash2
on 2×12 GB. The 128K run used the generic IQ path (load ~238 s); fast IQ kernels
are still WIP — see [PR #2](https://git.produktor.io/vado/arc-engine/pulls/2).

## How it works

- **Native Xe2 path** — SYCL + ESIMD + XMX DPAS, AOT for Battlemage G21.
- **Standard GGUF** — BPE tokenizer in-process; FP16 or Q8_0 KV cache.
- **Tensor parallel** — `--cards 0,1` (or 4) with Level Zero BCS∥CCS pipelining.
- **Speculative decode** — `--mtp 0..7` (+ adaptive gate) and DFlash2 (`--dflash`).
- **Optional serve** — native C++ `--serve` / `--slots` continuous batching.

```mermaid
graph LR
    GGUF["GGUF weights<br/>Qwen · Gemma · Llama · …"] --> ENG["b70_engine<br/>C++20 / SYCL / ESIMD / XMX"]
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Intel Arc B580<br/>Xe2 Battlemage"]
    ENG --> TP["TP=1 / 2 / 4<br/>Level Zero"]
    ENG --> SPEC["MTP · DFlash2<br/>speculative decode"]
```

## Quick start

```bash
git clone https://github.com/eSlider/arc-engine.git
cd arc-engine

# Needs Intel oneAPI 2026.2 (icpx). Bootstraps pinned ocloc into .ocloc/.
scripts/build.sh                 # AOT → build/b70_engine  (Arc B580 / G21)
# scripts/build.sh --spirv       # fast JIT SPIR-V fallback (no AOT)

# Two-card Qwen4 (weights not in this repo) — --mtp 1 is the sweet spot
build/b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."

# One-card model
build/b70_engine --model /path/Qwen3.6-14B-Q4_K_M.gguf --card 0 --ctx 4096 \
  --prompt "Hello"
```

`build/b70_engine --help` lists flags (`--serve`, `--slots`, `--kv q8_0`,
`--dflash`, `--spec`, `--draft`, `--vision`, TP, …).

## Requirements

- Linux x86-64
- **Intel Arc B580** (or another Xe2 `intel_gpu_bmg_g21` device)
- Intel oneAPI **2026.2** DPC++ (`/opt/intel/oneapi/setvars.sh`)
- `curl`, `sha256sum`, `dpkg-deb` (for the pinned ocloc bootstrap)
- ≥ 5 GiB free host RAM during the AOT link (`B70_MIN_FREE_GIB` to override)

oneAPI 2026.2 does **not** ship `ocloc`. `scripts/bootstrap-ocloc.sh`
downloads pinned `intel-ocloc 26.05.37020.3-1`, verifies SHA-256, and unpacks
into `.ocloc/` — nothing is installed system-wide.

## Models

Standard GGUF only (not committed; `*.gguf` is gitignored):

- **Qwen4-35B-A3B** — merged GGUF + separate PLE ngram GGUF (`--ple`).
  `UD-IQ4_XS` (~20.5 GB) → TP=2 on 12 GB cards; GSQ `IQ3_S` for 128K.
- Optional MTP / DFlash2 draft GGUF for speculative decode.
- Smaller models (Qwen3.6-14B `Q4_K_M`, Gemma 4, Qwen2/3, Llama, Phi-3) fit
  on one B580.
- **IQ1 / IQ2 / IQ3** loaders are landing in
  [PR #2](https://git.produktor.io/vado/arc-engine/pulls/2) (not on `main` yet).

## Layout

| Path | Role |
|------|------|
| `b70-engine/` | Vendored engine sources (upstream `experiments/own-xpu-runtime/b70-engine`) |
| `shared/` | Vendored Xe2 headers / host-only tests |
| `scripts/build.sh` | Repo entry point — G21 AOT default, `--spirv` fallback |
| `scripts/bootstrap-ocloc.sh` | Pinned ocloc fetch into `.ocloc/` |
| [UPSTREAM.md](UPSTREAM.md) | Upstream URL, SHA, local patches, re-vendor recipe |

Relative includes are preserved: `b70-engine/...` includes `../shared/...`.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) (mirrored under `.gitea/`):

- **static** — always: shell syntax, vendored-tree integrity, no tracked
  models/binaries, host-only CPU tests (`shared/test_shared_cpu.cpp`).
- **build** — full G21 AOT only when the runner has `icpx`; otherwise
  **skipped** (never reported as a green build).

## Related

- Upstream lab: [steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab)
  (Arc Pro B70 / G31 focus, full experiment tree)
- Work mirror: [`vado/arc-engine`](https://git.produktor.io/vado/arc-engine) on Gitea

## License

Upstream is released under the [Unlicense](UNLICENSE) (public domain).
Vendored sources keep that license; see [UPSTREAM.md](UPSTREAM.md).
