# arc-engine — Intel Arc B580 inference

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#quick-start)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

Native inference for Intel Arc B580. **Kernels are compiled ahead of time
for Battlemage (`intel_gpu_bmg_g21`), not handed to OpenCL or Vulkan.**

`arc-engine` is one C++20 / SYCL binary. It loads a normal GGUF, including the
IQ1–IQ3 family, **or a Hugging Face safetensors directory in the XeBit
(`xebit_qwen4/1`) layout, including the native 3-bit tier**, and runs it on Level
Zero with ESIMD and XMX. It does not wrap llama.cpp. On a pair of B580s it runs
Qwen4-35B-A3B with MTP4 adaptive decoding, 262,144-token context, TP=2 and
optional vision input, and resumes long sessions from host checkpoints without
prefilling the shared prefix again.

Latest release: **[v0.48.0](https://github.com/eSlider/arc-engine/releases/tag/v0.48.0)**
(AOT G21 · Linux x86-64).

## What's new in v0.45.26

Two opt-in prefill optimizations were added and validated on the 2× B580
production profile (`XeBit3 + int8 PLE`, `ctx 262144`, `q8_0` balanced KV,
`MTP4 adaptive`, TP=2, vision):

| Change | Flag (default off) | Isolated B580 | Production-profile prefill A/B |
|---|---|---|---|
| INT8 XMX sparse prefill attention (#183) | `B70_QSA_ATTN_XMX_INT8=1` | 1.92–1.97× shared, 5.5–13.3× random | +4.5–5.5% @4K, **+19.5–23.1% @60K/262K** |
| Single-launch BT=32 GDN prefill (#189) | `B70_GDN_PREFILL_BT32=1` | 2.74–3.10× `gdn_step` | **+4.5–5.1% @4K/60K/260K** on top of INT8 QSA |

Combined cold-prefill TTFT on the production profile (greedy agent):
**4K 0.85 → 0.76 s (−10.9%)**, **60K 14.3 → 10.9 s (−24.0%)**,
**260K 70.8 → 51.6 s (−27.2%)**.

Both paths keep exact lossless f16 controls unchanged, fixed-width `q8_0`
determinism, strict JSON/tool-call parity, needle recall, and the AOT spill gate
at 19 images / 2,020 kernels / 2 pre-existing Fa2 spills / 62,336 B (0 new).
Details and clean-negative probes are in
[docs/benches.md](docs/benches.md),
[docs/qsa-decode-pipeline.md](docs/qsa-decode-pipeline.md) and
[docs/gdn-fusion.md](docs/gdn-fusion.md).

## Model formats

| input | flag | notes |
|---|---|---|
| GGUF (IQ1–IQ3, Q4–Q6, Q8_0) | `--model file.gguf` | `UD-IQ4_XS` and `GSQ IQ3_S` are the reference Qwen4-35B checkpoints |
| safetensors, XeBit `xebit_qwen4/1` | `--model <dir>` | 4-bit tier works as-is; 3-bit tier via `B70_XEBIT3=1` (native DPAS kernels), `B70_XEBIT3_EXPAND=1` keeps the old 4-bit expansion |
| Qwen4 vision encoder | `--vision <mmproj.gguf>` | image input / image understanding (text output only; no image generation) |

XeBit3 on 2× B580 with `q8_0` KV, MTP4 adaptive, TP=2 and int8 PLE:
**262,144 context fits at 21.99 GiB**. Cold prefill is **0.76 s @4K,
10.9 s @60K, 51.6 s @260K**; prefill throughput stays ~5,000–5,500 tok/s
across that range. Decode speed does not depend on context length — a
controlled same-prompt sweep measured **180.5 / 180.3 / 180.7 / 180.3 tok/s**
at 4K / 32K / 128K / 262K (81% acceptance); natural, agent and code turns vary
with MTP acceptance (roughly 110–200+ tok/s).

Lossless f16 paths are bit-exact. Balanced `q8_0` is deterministic per
configuration but not batch-invariant across verify widths; see
[docs/quality-modes.md](docs/quality-modes.md).

## What you get

| You want | You get |
|---|---|
| Qwen4-35B-A3B on 2× B580, XeBit3 production profile | 262,144 ctx at 21.99 GiB; **0.76 / 10.9 / 51.6 s** cold prefill at 4K / 60K / 260K; context-independent decode (~180 tok/s at 81% acceptance) |
| Long context for agents | QSA sparse attention reads a fixed top-k, so decode speed stays flat; only cold prefill grows linearly with new tokens |
| Compaction without paying prefill again | checkpoint restore **8 ms** vs **65 s** cold in a measured session; `--serve` keeps running-state checkpoints in host RAM |
| GGUF Qwen4 on 2× B580, natural English | **147.3 tok/s** decode with `--mtp 1` (`UD-IQ4_XS`, 4K) |
| The same GGUF prompt with DFlash2 | 110.3 tok/s, bit-exact vs no speculation; wins on repetitive text |
| Code or prose on a smaller `IQ3_S` | 84.5 / 101.9 tok/s (DFlash2, accept 51% / 68%) |
| 128K–262K on 2×12 GB | fits `GSQ IQ3_S` / XeBit3 with `q8_0` KV; 64K fits `UD-IQ4_XS` |

All numbers are measured on 2× Intel Arc B580 with AOT G21 builds; repeat-prompt
peaks are called out in the tables, not used as headline claims. Full tables
and methods live in [docs/benches.md](docs/benches.md).

Arc A770M (DG2) is a different GPU. These Xe2 kernels do not run there. The
working path is llama.cpp Vulkan: **26–31 tok/s** decode, **400–435 tok/s**
prefill on Qwen4 `IQ2_S` at 128K. See
[docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md).

## How it works

- **AOT for G21.** Releases ship kernels already compiled for
  `intel_gpu_bmg_g21`. No oneAPI is required to run the binary or the container.
- **GGUF and XeBit.** Tokenizer in-process. KV is `f16` or `q8_0`. IQ1 through
  IQ4, with a grouped MoE prefill that reads each expert's weights once per
  batch, an `IQ4_XS` dense path on the same XMX GEMM family as `Q4_K`, and
  native XeBit3 DPAS kernels for Qwen4.
- **Two cards.** `--cards 0,1` splits the model with tensor-parallel collectives
  and P2P exchange. Four cards work the same way.
- **Speculation when it pays.** MTP adaptive (`--mtp`, `--mtp-adaptive`) picks
  draft depth from confidence and yield. DFlash2 (`--dflash`, `--spec`) is
  optional; it wins on repetitive text and stays bit-exact against no
  speculation in its gated cells.
- **Vision input.** Qwen4 image understanding through `--vision <mmproj.gguf>`;
  output is text. Opt-in `--vision-residency ram` (or
  `B70_QWEN4_VISION_RESIDENCY=ram`) keeps the ViT weights in host RAM and stages
  one group at a time through a small VRAM arena; see
  [docs/vision-residency.md](docs/vision-residency.md).
- **Serve with memory.** `--serve` keeps Qwen4 running state in host RAM
  (`--ckpt-slots`, `--ckpt-budget-mb`) and supports system-prefix base snapshots
  (`--base-slots`, `--base-budget-mb`, optional `--base-dir` preload). A session
  switch restores state instead of replaying the prompt. Bases persist as AEB1
  files (`BP`/`BR`), and delta-edge snapshots add AEB1 v2 session-tree edges
  with async persistence ([docs/serve-delta-snapshots.md](docs/serve-delta-snapshots.md)).
  Opt-in `B70_BASE_SKIP_UNCHANGED=1` (default off) skips rewriting an AEB1
  v1 full-base or v2 delta-edge file (sync `BP`/`DP` and async `DPA`) when its
  validated header identity, size and payload CRC metadata already match the
  snapshot; changed/missing/symlinked/corrupt headers fall back to the atomic
  write.

```mermaid
graph LR
    GGUF["GGUF<br/>Qwen4 · IQ1–4 · Gemma · Llama"] --> ENG["arc-engine<br/>C++20 / SYCL"]
    XEBIT["XeBit safetensors<br/>Qwen4 native 3-bit"] --> ENG
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Arc B580<br/>Xe2 · ESIMD · XMX"]
    ENG --> SPEC["MTP adaptive · DFlash2"]
    ENG --> SERVE["--serve<br/>checkpoints · base snapshots"]
    ENG --> VIS["--vision<br/>mmproj"]
```

Vendored from Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this tree defaults to B580 / G21).

## Quick start

Linux x86-64, an Arc B580 visible as `/dev/dri`, glibc ≥ 2.43.

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:v0.45.26
```

No model in `/models` downloads Qwen2.5-3B Q4_K_M. Point
`ARC_ENGINE_MODEL` at your own GGUF. `docker compose up` does the same thing.

Or install the release binary and serve:

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Two-card Qwen4, the measured default for natural text (GGUF):

```bash
arc-engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

Qwen4 production profile (XeBit3 + int8 PLE, 262K context, MTP4 adaptive,
TP=2, vision; opt-in INT8 QSA and BT=32 GDN prefill enabled):

```bash
B70_XEBIT3=1 \
B70_QSA_ATTN_XMX_INT8=1 \
B70_GDN_PREFILL_BT32=1 \
arc-engine \
  --model /path/Qwen4-35B-A3B-XeBit3 \
  --ple   /path/ngram_int8_row128.bin \
  --vision /path/mmproj-F16.gguf \
  --cards 0,1 --ctx 262144 --kv q8_0 --mode balanced \
  --mtp 4 --mtp-adaptive \
  --prompt "Summarize this long document."
```

| Env | Default | Meaning |
|---|---|---|
| `ARC_ENGINE_MODEL` | auto-download | path to `.gguf` |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` |
| `ARC_ENGINE_CTX` | `4096` | context |
| `ARC_ENGINE_KV` | `q8_0` | `f16` or `q8_0` |
| `ARC_ENGINE_EXTRA` | empty | extra args, e.g. `--ckpt-slots 4` |

Build from source needs oneAPI 2026.2 and the pinned `ocloc` / `libigc2`.
That is [CONTRIBUTING.md](CONTRIBUTING.md). `--spirv` is a dev JIT path and is
not what the releases ship.

## Models

GGUF or XeBit safetensors. `*.gguf` is gitignored.

- **Qwen4-35B-A3B** plus a PLE ngram (`--ple`). `UD-IQ4_XS` (~20.5 GB) wants
  two cards. `GSQ IQ3_S` is the long-context GGUF quant (64K–262K). XeBit3
  safetensors with int8 PLE is the native 262K production path. `IQ2_XXS` can
  sit on one card.
- Optional MTP draft or a DFlash2 drafter directory; optional vision projector
  (`--vision <mmproj.gguf>`).
- Smaller models (Qwen, Gemma, Llama, Phi) fit a single B580.

## What's inside

| Path | Role |
|---|---|
| `b70-engine/` | the engine, CLI, Qwen4 graph, DFlash2 |
| `shared/` | SYCL/ESIMD/XMX kernels, GGUF/XeBit, IQ, checkpoints, control vectors |
| `scripts/` | build, package, install, AOT check |
| `docker/` | GHCR image, compose, DG2 helper images |
| `docs/` | benches, QSA/GDN/HC pipelines, quality modes, ISA audit |

## Docs

[performance scorecard](docs/performance.md) ·
[benches](docs/benches.md) ·
[quality modes](docs/quality-modes.md) ·
[QSA decode pipeline](docs/qsa-decode-pipeline.md) ·
[GDN fusion](docs/gdn-fusion.md) ·
[HC chain](docs/hc-chain.md) ·
[context memory](docs/ctx-memory.md) ·
[launch overhead](docs/launch-overhead.md) ·
[device ISA audit](docs/device-isa-audit.md) ·
[DG2 / A770M](docs/llama-sycl-dg2.md) ·
[runtime image / deploy](docs/llama-runtime-image.md) ·
[xe-serve review](docs/xe-serve-review.md) ·
[QSA indexer papers](docs/qsa-indexer-papers-20261231.md) ·
[serve delta snapshots](docs/serve-delta-snapshots.md) ·
[vision](docs/vision.md) ·
[perf summary](docs/llama-perf-summary.md) ·
[control vectors](docs/control-vector.md) ·
[contributing](CONTRIBUTING.md) ·
[upstream](UPSTREAM.md)

## License

[MIT](LICENSE). Copyright (c) 2026 Andriy Oblivantsev.

Upstream `b70_engine` is public domain (Unlicense). IQ tables in
`shared/iq_tables.hpp` keep the llama.cpp MIT notice.
