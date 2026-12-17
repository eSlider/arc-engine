# arc-engine — Intel Arc B580 GGUF inference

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
Zero with ESIMD and XMX. It does not wrap llama.cpp. On a pair of B580s that is
enough for Qwen4-35B: fast speculative decode on natural text, dense IQ weights
when the context has to be long, and a native `--serve` that can resume a session
without prefilling it again.

Latest release: **[v0.9.0](https://github.com/eSlider/arc-engine/releases/tag/v0.9.0)**
(AOT G21, **55.3 MiB**).

## Model formats

| input | flag | notes |
|---|---|---|
| GGUF (IQ1–IQ3, Q4–Q6, Q8_0) | `--model file.gguf` | GSQ IQ3_S is the reference checkpoint |
| safetensors, XeBit `xebit_qwen4/1` | `--model <dir>` | 4-bit tier works as-is; 3-bit tier via `B70_XEBIT3=1` (native DPAS kernels), `B70_XEBIT3_EXPAND=1` keeps the old 4-bit expansion |

XeBit3 on 2× B580, lossless: **262144 fits at 21.99 GiB**, prefill **3476 tok/s**
@4K (GSQ IQ3_S path: ~1200), decode 78/106 tok/s at MTP7, 167/215 at MTP2,
127–130 at MTP0. Greedy output is byte-identical to the 4-bit expansion.
Details: [docs/device-isa-audit.md](docs/device-isa-audit.md).

## What you get

| You want | You get |
|----------|---------|
| Qwen4-35B on 2× B580, natural English | **147.3 tok/s** decode with `--mtp 1` (`UD-IQ4_XS`, 4K) |
| The same prompt, but DFlash2 | 110.3 tok/s, bit-exact vs no speculation. Slower here. DFlash2 wins on repetitive text |
| Code or prose on a smaller `IQ3_S` | 84.5 / 101.9 tok/s (DFlash2, accept 51% / 68%) |
| A long agent turn (~18K context) | 50–75 tok/s. Honest number, not the 4K peak |
| 128K–262K on 2×12 GB | fits on `IQ3_S` with `q8_0` KV. 64K fits `IQ4_XS` |
| Compaction without paying prefill again | checkpoint restore **8 ms** vs **65 s** cold, in one measured session |

All of those are measured on natural or agent text, 2026-12-06 / 12-07.
Repeat-prompt peaks are about 2× too optimistic and are not used as claims.
The full tables live in [docs/benches.md](docs/benches.md).

Arc A770M (DG2) is a different GPU. These Xe2 kernels do not run there. The
working path is llama.cpp Vulkan: **26–31 tok/s** decode, **400–435 tok/s**
prefill on Qwen4 `IQ2_S` at 128K. See
[docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md).

## How it works

- **AOT for G21.** Releases from v0.3.3 ship kernels already compiled for
  `intel_gpu_bmg_g21`. No oneAPI is required to run the binary or the container.
- **Standard GGUF.** Tokenizer in-process. KV is `f16` or `q8_0`. IQ1 through
  IQ4, with a grouped MoE prefill that reads each expert's weights once per
  batch and an `IQ4_XS` dense path on the same XMX GEMM family as `Q4_K`
  (E31: 1093 tok/s at 11.5K, 1050 at 30K, 848 at 185K;
exact medians in [docs/benches.md](docs/benches.md)).
- **Quality modes.** `--mode lossless` (default) uses `f16` KV and exact FP32
  TP allreduce on both decode and prefill (`B70_TP_PREFILL_Q16` forced `0`), with
  identical greedy output for base, MTP and DFlash-2. `balanced` switches to
  `q8_0` KV + Q16_64 prefill allreduce; `speed` adds MoE pruning, relaxed
  acceptance and Q12_64 prefill allreduce. Exact contract, scope and env
  precedence: [docs/quality-modes.md](docs/quality-modes.md).
- **Two cards.** `--cards 0,1` splits the model. Four cards work the same way.
- **Speculation when it pays.** `--mtp 1` is the default on natural English.
  DFlash2 (`--dflash`, `--spec`) is optional. Draft depth adapts; the default
  EWMA beat the windowed alternative on long answers, so it stays the default.
  Marginal per-slot depth (`B70_DF2_MARGINAL=1`, `B70_DF2_MARGINAL_MIN=0.50`)
  is opt-in: it cuts depth on prose (+7.5% lossless, +2% q8_0) but gains only
  ~4.5% on `nat`, below the 5% default gate.
- **Serve with memory.** `--serve` keeps Qwen4 running state in host RAM
  (`--ckpt-slots`, `--ckpt-budget-mb`). A session switch restores the state
  instead of replaying the prompt. Opt-in system-prefix bases
  (`--base-slots N --base-budget-mb M`, default 0/off; protocol `BS`/`BL`/`BU`,
  plus `BP`/`BR` for the opt-in AEB1 NVMe tier) snapshot
  KV+indexer+running state of the leading system block so A→B→A restores
  without a cold prefill and survives a restart from an AEB1 file
  (header/fingerprint CRC32C, atomic write, O_DIRECT/fallback read).
- **Optional sampling.** Greedy is the default and leaves the
  bit-identical argmax path untouched. `--temperature`, `--top-p`, `--top-k`,
  `--seed` (or the serve command `K <temperature> <top_p> <top_k> <seed>`,
  advertised as `@@CAP ... sampling=1`) sample from the full logits row with a
  deterministic position-keyed seed; same request + seed repeats the text.
  Sampled decode keeps MTP/DFlash speculative decoding: every verify row
  is sampled with the same position counter as serial sampling and a draft is
  accepted only when it equals the target sample, so seed/pos determinism and
  tokens match the serial sampled path (bit-exact in lossless). Set
  `B70_SPEC_SAMPLING=0` for the previous sampled single-step path.
  `B70_SPEC_VERIFY_FAST=1` (opt-in, default off) skips the unused GPU argmax on
  the sampled verify path and copies/samples verify rows lazily until the first
  rejection; tokens stay bit-identical, MTP4 sampled A/B median +10.6% (144.3 ->
  159.5 tok/s, XeBit3 q8_0 TP2).
  Opt-in recurrence control adds `--repetition-penalty`, `--frequency-penalty`,
  `--presence-penalty` and `--penalty-last-n` (default 64, bounded `0..4096`);
  the serve `K` command accepts the same four penalties as an optional suffix
  (`@@CAP ... penalties=1`). Neutral defaults keep greedy and existing sampling
  bit-identical, the window covers the last N committed prompt+generated
  tokens, and penalized speculative verify stays bit-identical to serial
  sampling. Semantics, formulas and defaults:
  [docs/sampling-penalties.md](docs/sampling-penalties.md).
- **Qwen4 vision.** `--vision <mmproj.gguf>` (`qwen3vl_merger` tower, e.g.
  `mmproj-F16.gguf`) attaches the native Qwen4 ViT on the first main card
  (~1 GiB VRAM + 256 MiB slab) and 3D M-RoPE for picture rows. `--vision-card`
  (engine index `0,1,2`, host DRM node `card3`/`renderD131`, or PCI BDF
  `0d:00.0`) moves the encoder, scratch, slab and ViT ops to another card while
  the Qwen4 graph stays on `--cards 0,1`; picture rows cross via host memory.
  Default (no flag) is the old card-0 behavior. In `--serve`, `I <key> <w> <h> <rgb file>` encodes
  an 8-bit RGB picture and answers `@@IMG <key> <rows> <first id> <seconds>`;
  the prompt uses the contiguous ids `first .. first + rows - 1` between
  `<|vision_start|>` and `<|vision_end|>`. Text-only prompts without `--vision`
  take the unchanged path. Picture chunks pool indexer keys with 3D M-RoPE in
  both F16 and E4M3 (`B70_IDX_POOL_FP8`) pool modes. Picture cache key reuse,
  refresh, eviction and cached-vs-cold invariants are documented in
  [docs/vision-picture-cache.md](docs/vision-picture-cache.md).

```mermaid
graph LR
    GGUF["GGUF<br/>Qwen4 · IQ1–4 · Gemma · Llama"] --> ENG["b70_engine<br/>C++20 / SYCL"]
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Arc B580<br/>Xe2"]
    ENG --> SPEC["MTP · DFlash2"]
    ENG --> SERVE["--serve<br/>checkpoints"]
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
  ghcr.io/eslider/arc-engine:v0.9.0
```

No model in `/models` downloads Qwen2.5-3B Q4_K_M. Point
`ARC_ENGINE_MODEL` at your own GGUF. `docker compose up` does the same thing.

Or install the release binary and serve:

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Two-card Qwen4, the measured default for natural text:

```bash
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

| Env | Default | Meaning |
|-----|---------|---------|
| `ARC_ENGINE_MODEL` | auto-download | path to `.gguf` |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` |
| `ARC_ENGINE_CTX` | `4096` | context |
| `ARC_ENGINE_KV` | `q8_0` | `f16` or `q8_0` |
| `ARC_ENGINE_EXTRA` | empty | extra args, e.g. `--ckpt-slots 4` |

Build from source needs oneAPI 2026.2 and the pinned `ocloc` / `libigc2`.
That is [CONTRIBUTING.md](CONTRIBUTING.md). `--spirv` is a dev JIT path and is
not what the releases ship.

## Models

GGUF only. `*.gguf` is gitignored.

- **Qwen4-35B-A3B** plus a PLE ngram (`--ple`). `UD-IQ4_XS` (~20.5 GB) wants
  two cards. `GSQ IQ3_S` is the long-context quant (64K–262K). `IQ2_XXS` can
  sit on one card.
- Optional MTP draft or a DFlash2 drafter directory.
- Smaller models (Qwen, Gemma, Llama, Phi) fit a single B580.

## What's inside

| Path | Role |
|------|------|
| `b70-engine/` | the engine, CLI, Qwen4 graph, DFlash2 |
| `shared/` | SYCL kernels, GGUF, IQ, checkpoints, control vectors |
| `scripts/` | build, package, install, AOT check |
| `docker/` | GHCR image, compose, DG2 helper images |
| `docs/` | benches, DG2, control vectors |

## Docs

[benches](docs/benches.md) ·
[quality modes](docs/quality-modes.md) ·
[serve warm-state determinism](docs/warm-state-determinism.md) ·
[launch overhead](docs/launch-overhead.md) ·
[DG2 / A770M](docs/llama-sycl-dg2.md) ·
[perf summary](docs/llama-perf-summary.md) ·
[IQ-MMQ patch](docs/llama-vulkan-iq-mmq-patch.md) ·
[coopmat patch](docs/llama-vulkan-coop-alchemist.md) ·
[xe-serve review](docs/xe-serve-review.md) ·
[control vectors](docs/control-vector.md) ·
[contributing](CONTRIBUTING.md) ·
[upstream](UPSTREAM.md)


## License

[MIT](LICENSE). Copyright (c) 2026 Andriy Oblivantsev.

Upstream `b70_engine` is public domain (Unlicense). IQ tables in
`shared/iq_tables.hpp` keep the llama.cpp MIT notice.
