# arc-engine — Intel Arc B580 GGUF inference

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-blue.svg)](UNLICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Run GGUF LLMs natively on Intel Arc B580** (Battlemage / Xe2, `intel_gpu_bmg_g21`).
One C++/SYCL binary — **no llama.cpp**, no OpenCL shim.

Vendored and AOT-tuned fork of Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this repo defaults to **B580 / G21**).

## What it solves

Most LLM stacks treat Arc as a second-class OpenCL/Vulkan backend.
`arc-engine` compiles kernels **ahead-of-time for `intel_gpu_bmg_g21`**,
loads standard GGUF weights (including IQ1/IQ2/IQ3), and speaks Level Zero /
SYCL / ESIMD / XMX directly.

| You have | You get |
|----------|---------|
| 1× Arc B580 (12 GB) | Single-card GGUF — Qwen3.6-14B, Gemma 4, Llama, Phi-3, or Qwen4 `IQ2_XXS` |
| 2× Arc B580 | Qwen4-35B — **~147 tok/s** lossless (`--mtp 1`), **~212 tok/s** DFlash2 @ 64K, **~102 tok/s** @ 128K on `IQ3_S` |
| Docker / curl install | Prebuilt binary from GHCR or GitHub Releases — no oneAPI on the host to *run* |

## Measured on 2× Arc B580 (2026-12-06 / 12-07)

Unless noted: Qwen4-35B-A3B `UD-IQ4_XS`, TP=2, AOT binary **53 MB**.
Decode columns are medians on a repeating prompt (766 tok) vs natural text (1695 tok).

### Speculative decode (`UD-IQ4_XS`)

| Mode | Prefill | Decode (repeat) | Decode (natural) |
|------|---------|-----------------|------------------|
| `--mtp 0` | 884–888 tok/s | 109.2 tok/s | 87.1 tok/s |
| `--mtp 1` | 884–888 tok/s | **168.5 tok/s** | **147.3 tok/s** |
| `--mtp 2` | 884–888 tok/s | 129.8 tok/s | 99.8 tok/s |
| `--mtp 3 --mtp-adaptive` | 878 tok/s | 119.8 tok/s | 84.0 tok/s |
| `--dflash <qwen4-dflash2> --spec 7` | 869–885 tok/s | **211.8 tok/s** | 113.0 tok/s |

**Defaults:** `--mtp 1` for best lossless speed on natural text; DFlash2 when you
want peak throughput. DFlash2 now prefills on the same TP pipeline as plain
decode and is **bit-exact** vs `--mtp 0` (identical greedy TOKENS/TEXT on
repeating, natural, short, and 64K `--kv q8_0` prompts — see
`b70-engine/scripts/parity-df2.sh`).

### Long context — DFlash2 (`UD-IQ4_XS`)

| Setup | Decode (repeat) |
|-------|-----------------|
| `--spec 7`, 32K, `--kv f16` | 201.2 tok/s |
| `--spec 7`, 64K, `--kv q8_0` | **212.3 tok/s** |

`UD-IQ4_XS` on 2×12 GB tops out around **~8K** at f16 KV and **~64K** with
`--kv q8_0` + DFlash2.

### Low-bit IQ checkpoints

Native `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ1_S` / `IQ1_M`
with a fused group GEMV (full subgroup occupancy) and pinned host staging for
weight upload. Fast IQ4_XS/IQ4_NL kernels are unchanged.

Greedy, `--mtp 0`:

| Checkpoint | Cards | ctx / KV | VRAM | Decode |
|------------|------:|----------|-----:|-------:|
| GSQ-RCO `IQ3_S` | 2 | 4K / q8_0 | 16.12 GiB | **102–103 tok/s** |
| GSQ-RCO `IQ3_S` | 2 | 32K / q8_0 | 16.47 GiB | **102.6 tok/s** |
| GSQ-RCO `IQ3_S` | 2 | **128K** / q8_0 | **17.68 GiB** | **102.0 tok/s** |
| Unsloth `UD-IQ2_XXS` | 1 | 1K / q8_0 | 11.1 GiB | **65.5 tok/s** |

Also:

- Long prefill (2427 tok) on `IQ3_S`: **383 tok/s** (was ~169 on the scalar path).
- Weight load for 17.68 GiB `IQ3_S` on two cards: **~13.4 s** cold / warm via
  pinned staging (was minutes under the first contended load).
- llama.cpp greedy parity on `IQ3_S`: 32/32 tokens on two of three prompts;
  engine fast vs scalar path matches TOKENS on all three.
- `UD-IQ2_XXS` on one 12 GB card is tight: `B70_MEM_RESERVE_MB=128`, ctx ≤ 1K.
- `--kv` accepts only `f16` / `q8_0`; unknown values (e.g. `q4_0`) exit with
  `rc=2` instead of silently falling back to f16.

## How it works

- **Native Xe2 path** — SYCL + ESIMD + XMX DPAS, AOT for Battlemage G21.
- **Standard GGUF** — BPE tokenizer in-process; FP16 or Q8_0 KV cache;
  IQ1/IQ2/IQ3 + IQ4 family.
- **Tensor parallel** — `--cards 0,1` (or 4) with Level Zero BCS∥CCS pipelining.
- **Speculative decode** — `--mtp 0..7` (+ adaptive gate) and lossless DFlash2
  (`--dflash`).
- **Optional serve** — native C++ `--serve` / `--slots` continuous batching.

```mermaid
graph LR
    GGUF["GGUF weights<br/>IQ1–4 · Qwen · Gemma · …"] --> ENG["b70_engine<br/>C++20 / SYCL / ESIMD / XMX"]
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Intel Arc B580<br/>Xe2 Battlemage"]
    ENG --> TP["TP=1 / 2 / 4<br/>Level Zero"]
    ENG --> SPEC["MTP · DFlash2<br/>speculative decode"]
```

## Run (one command)

Needs an Arc GPU on the host (`/dev/dri` + Level Zero). Pick one:

### Docker (recommended)

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:latest
```

If `/models` has no `.gguf`, the entrypoint downloads a small default
(Qwen2.5-3B Q4_K_M). Point at your own weights with
`-e ARC_ENGINE_MODEL=/models/your.gguf`.

```bash
docker compose up
```

### Curl (bare metal)

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Installs under `~/.local/share/arc-engine`, fetches a GGUF if missing, runs
`--serve`. Useful env: `ARC_ENGINE_MODEL`, `ARC_ENGINE_CARDS`, `ARC_ENGINE_CTX`,
`ARC_ENGINE_KV`, `ARC_ENGINE_SKIP_RUN=1`.

### From a release tarball / local build

```bash
# Two-card Qwen4 — --mtp 1 is the sweet spot
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."

# Peak throughput (bit-exact vs --mtp 0)
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash /path/qwen4-dflash2.gguf \
  --cards 0,1 --ctx 4096 --spec 7 \
  --prompt "Explain what a GPU is in one paragraph."

# 128K on denser IQ3 (2×12 GB)
b70_engine \
  --model /path/Qwen4-*-IQ3_S.gguf \
  --cards 0,1 --ctx 131072 --kv q8_0 --mtp 0 \
  --prompt "Hello"
```

`b70_engine --help` lists flags (`--serve`, `--slots`, `--kv q8_0`,
`--dflash`, `--spec`, `--draft`, `--vision`, TP, …).

## Requirements

**To run (Docker / release binary):**

- Linux x86-64 + **Intel Arc B580** (or other Xe2 `bmg_g21`)
- `/dev/dri` visible (Docker: `--device /dev/dri`; often `video`/`render` groups)
- GGUF weights (auto-downloaded by the entrypoint, or mount your own)

**To build from source:** Intel oneAPI **2026.2** DPC++ + pinned `ocloc`
bootstrap — see **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Models

Standard GGUF only (not committed; `*.gguf` is gitignored):

- **Qwen4-35B-A3B** — merged GGUF + PLE ngram GGUF (`--ple`).
  `UD-IQ4_XS` (~20.5 GB) → TP=2; GSQ `IQ3_S` for 64K–128K; `IQ2_XXS` can fit one card.
- Optional MTP / DFlash2 draft GGUF for speculative decode.
- Smaller models (Qwen3.6-14B `Q4_K_M`, Gemma 4, Qwen2/3, Llama, Phi-3) fit
  on one B580.

## Config cheat sheet

| Env / flag | Default | Meaning |
|------------|---------|---------|
| `ARC_ENGINE_MODEL` | auto-download | path to `.gguf` |
| `ARC_ENGINE_MODEL_URL` | Qwen2.5-3B Q4_K_M | URL if model missing |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` |
| `ARC_ENGINE_CTX` | `4096` | context length |
| `ARC_ENGINE_KV` | `q8_0` | `f16` or `q8_0` |
| `ARC_ENGINE_EXTRA` | _(empty)_ | extra CLI args before `--serve` |

## Develop / contribute

Build from source, layout, CI, semver releases, upstream patches:
**[CONTRIBUTING.md](CONTRIBUTING.md)** · **[UPSTREAM.md](UPSTREAM.md)**.

## Related

- Upstream lab: [steveseguin/b70-optimization-lab](https://github.com/steveseguin/b70-optimization-lab)
  (Arc Pro B70 / G31 focus, full experiment tree)
- Work mirror: [`vado/arc-engine`](https://git.produktor.io/vado/arc-engine) on Gitea

## License

[Unlicense](UNLICENSE) (public domain). Upstream
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab);
IQ tables carry MIT attribution from llama.cpp.
