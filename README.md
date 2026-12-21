# arc-engine — Intel Arc B580 inference (GGUF & XeBit)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#quick-start)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

Native inference for Intel Arc B580. **Kernels are compiled ahead of time
for Battlemage (`intel_gpu_bmg_g21`), not handed to OpenCL or Vulkan.**

`arc-engine` is one C++20 / SYCL binary. It loads a normal GGUF (IQ1–IQ3,
Q4–Q6, Q8_0) **or a Hugging Face safetensors directory in the XeBit
(`xebit_qwen4/1`) layout, including the native 3-bit tier**, and runs it on
Level Zero with ESIMD and XMX. It does not wrap llama.cpp. On a pair of B580s
that is enough for Qwen4-35B: fast speculative decode, long context with dense
IQ or XeBit weights, and a native `--serve` that resumes sessions from warm
state instead of prefilling them again.

Latest release: **[v0.45.2](https://github.com/eSlider/arc-engine/releases/tag/v0.45.2)**
(AOT G21).

## Best results (2× Arc B580)

Production profile: **Qwen4-35B-A3B XeBit3 · TP=2 · `262144` context · `q8_0`
KV · `balanced` · MTP4 adaptive · vision on card3**, with all shipped opt-in
accelerations enabled (see [`docker-compose.yml`](docker-compose.yml) and
[`docs/performance.md`](docs/performance.md)).

**Best verified:** **216.5 tok/s** peak decode on the current all-flags
configuration at 4K (median 213.3 over 5 runs), **4,622 / 4,115 tok/s** prefill
peaks at 4K / 60K, **228.2 tok/s** peak live-session decode, **14–19 ms** live
base-snapshot restore, and **262,144** context in **21.99 GiB**.

| Metric | Best verified result | Conditions |
|---|---:|---|
| Current-config decode, 4K (all flags) | **216.5 tok/s peak** (median 213.3) | live production HTTP, 2026-12-21: 4,229-token prompt, 192 generated, 5 greedy runs; prefill 0.918 s median (**4,607 tok/s**) |
| Current-config prefill, 4K / 60K / 184K | **4,622 / 4,115 / 3,312 tok/s peak** | 4,229 / 60,452 / 184,533-token docs-corpus prompts; medians 4,607 / 4,092 / 3,312 tok/s; live HTTP, greedy |
| Current-config decode, 60K / 184K | **168.6 / 128.8 tok/s peak** | 60K: 128-token median 166.0 (4 cold runs), 512-token run 177.4; 184K: 256-token 128.8 (64-token short interval 63.6) |
| Prior deployed A/B decode, 4K / 60K | **200.6 / 199.6 tok/s** | earlier production-profile A/B: 188.25 → 200.60 (+6.6%) / 189.56 → 199.60 (+5.3%), md5 parity; historical baseline |
| Peak live `--serve` decode | **228.2 tok/s** | 22K prompt; **194.1** @ 89K, **181.1** @ 163K, **154.5** @ 212K, **142.3** @ 227K cold |
| Peak ≥100K client-session decode | **190.2 tok/s** | 102,476-token prompt (136 generated); 165.5 tok/s @ 106,245 (3,537 generated) |
| Context / VRAM | **262,144 / 21.99 GiB** | production default; longer contexts are opt-in below |
| Warm prefix restore | **57.4 ms TTFT** | live current config: 4,224 / 4,241 tokens reused, 8 ms restore, 49 ms prefill (68 ms total); A→B→A switch **82.3 / 103.8 ms** @ 5.9K / 11.3K |
| Base snapshot restore | **14–19 ms live** (119 / 286 / 589 ms warm TTFT bench) | live 6,082 / 6,715-token bases with `B70_BASE_COALESCE=1`; 4K / 60K `q8_0` / 190K `q4v` snapshot bench vs 3.2 / 48.5 / 158.4 s cold |
| Checkpoint restore | **~8 ms** | live 68,213-token repeat: 65,536 tokens reused, 8 ms restore, 0.723 s suffix prefill; ~151 MiB/checkpoint |
| Live prefix-cache reuse | **75.8% of prompt tokens** | 2026-12-20 `--serve` traffic (14.70M / 19.40M); 64.3% over 2026-12-18..21 (407 requests) |

Full tables, enabled-flag list, methodology, live-session peaks and caveats:
**[docs/performance.md](docs/performance.md)**.

## Context capacity and VRAM (2× Arc B580 12 GB)

Qwen4-35B-A3B supports `max_position_embeddings = 1,048,576` natively, but
VRAM is the practical ceiling: the measured engine slope is **~14.0 KiB/token**
and the production profile fits in **21.99 GiB** at 262,144 tokens with
`B70_MEM_RESERVE_MB=64` (58 MiB/card free). The vision encoder runs on a third
card (`--vision-card 2` / host DRM node `card3`) and does not reduce the
main-graph budget.

| Context | KV + speculation | VRAM / fit on 2×12 GB | Status |
|---:|---|---|---|
| **262,144** | `q8_0`, MTP4 adaptive | **~21.99 GiB — 58 MiB/card free** | **production default** |
| **393,216** | `q8_0`, MTP0 | ~21.8 GiB; 296,923-token needle 3/3, prefill **3,621 tok/s**, decode **106.1 tok/s** with fast flags | supported opt-in (#80/#88) |
| **524,288** | `q4v` rev1, MTP0 | 21.76 GiB static / 18.01 GiB paged; 412,485-token needle 3/3, prefill **3,426 tok/s** (~118 s), decode **97.3 tok/s** with fast flags | opt-in experimental — lossy V, long-tier gate open |
| **1,048,576** | exact `q8_0` does not fit | — | stretch / not supported today |

`--kv` accepts `f16`, `q8_0`, and opt-in `q4v` (Qwen4 only); `q4` / `q4_0`
(4-bit K) are rejected. MTP4 max static context is 294,912 tokens (`q8_0`) /
401,408 (`q4v`) with only ~5 MiB/card free, so 262,144 remains the production
profile. Budget math, indexer pool/chunked-score options, 512K flags and quality
gates: **[docs/ctx-memory.md](docs/ctx-memory.md)**.

## Quick start

Linux x86-64, an Arc B580 visible as `/dev/dri`, glibc ≥ 2.43.

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" \
  -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:v0.45.2
```

No model in `/models` downloads Qwen2.5-3B Q4_K_M (GGUF). Point
`ARC_ENGINE_MODEL` at your own GGUF or XeBit safetensors directory.

### Docker Compose and automatic model download

`docker compose up` starts the **optimal 2× Arc B580 Qwen4 profile** from the
annotated [`docker-compose.yml`](docker-compose.yml): XeBit3, 262144 context,
`q8_0`, balanced, MTP4 adaptive, checkpoints/base snapshots and opt-in fast
runtime flags. On first run it downloads `SergiioB/Qwen4-35B-A3B-XeBit3`
(Apache-2.0; ~39 GB including `ngram_int8_row128.bin` PLE) into
`./models/Qwen4-35B-A3B-XeBit3` via the generic Hugging Face repo download path
(`ARC_ENGINE_HF_REPO`, atomic `.part` resume, existing files skipped). Needs
network access and ~40 GB free disk; set `ARC_ENGINE_HF_REPO=` to disable and
provide the model manually. Every key is annotated in `docker-compose.yml`.

The public image runs `b70_engine --serve` (the stdio engine protocol); an
OpenAI-compatible HTTP front such as `arc-engine-serve` is separate.

Or install the release binary and serve:

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Two-card Qwen4 on the production profile:

```bash
B70_XEBIT3=1 b70_engine \
  --model /path/Qwen4-35B-A3B-XeBit3 \
  --cards 0,1 --ctx 262144 --mode balanced --mtp 4 --mtp-adaptive \
  --prompt "Explain what a GPU is in one paragraph."
```

Two-card Qwen4 from GGUF (4K):

```bash
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

| Env | Default | Meaning |
|---|---|---|
| `ARC_ENGINE_MODEL` | auto-download GGUF | path to `.gguf` or XeBit safetensors directory |
| `ARC_ENGINE_MODEL_URL` | Qwen2.5-3B Q4_K_M | GGUF URL used only when a single-file model is missing |
| `ARC_ENGINE_HF_REPO` | empty | Hugging Face repo id auto-downloaded into `ARC_ENGINE_MODEL` when missing |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` (or `0,1,2,3`) |
| `ARC_ENGINE_CTX` | `4096` | context |
| `ARC_ENGINE_KV` | `q8_0` | `f16`, `q8_0`, or opt-in `q4v` (Qwen4 only) |
| `ARC_ENGINE_EXTRA` | empty | extra args, e.g. `--mtp 4 --mtp-adaptive --ckpt-slots 4` |
| `ARC_ENGINE_PLE` / `ARC_ENGINE_PLE_URL` | empty | optional PLE sidecar path and download URL |

Building from source needs oneAPI 2026.2 and the pinned `ocloc` / `libigc2`:
see [CONTRIBUTING.md](CONTRIBUTING.md). `--spirv` is a dev JIT path and not
what releases ship.

## Capabilities

- **AOT G21, two inputs.** Release kernels are precompiled for
  `intel_gpu_bmg_g21` (no oneAPI needed at runtime). Inputs are standard GGUF
  with in-process tokenizer or native XeBit safetensors (4-bit and native
  3-bit). Quality modes (`lossless`, `balanced`, `speed`) and arithmetic
  guarantees: [docs/quality-modes.md](docs/quality-modes.md).
- **Speculation.** Production uses MTP4 adaptive; DFlash2 (`--dflash`) is
  opt-in and mutually exclusive with MTP; `--mtp-head <donor.gguf>` loads a
  refreshed MTP layer without touching the target GGUF. Adaptive depth, DFlash2
  and donor-head measurements: [docs/mtp-depth-audit.md](docs/mtp-depth-audit.md),
  [docs/mtp-head.md](docs/mtp-head.md), [docs/benches.md](docs/benches.md).
- **Serving and warm sessions.** `--serve` keeps running state in host RAM
  (`--ckpt-slots`/`--ckpt-budget-mb`) and supports opt-in system-prefix base
  snapshots (`--base-slots`, AEB1 NVMe tier, `--base-pin`, `--base-dir`
  background preload). Opt-in cooperative cancellation/progress and
  deterministic sampling/penalties are documented in
  [docs/serve-cancel-progress.md](docs/serve-cancel-progress.md),
  [docs/warm-state-determinism.md](docs/warm-state-determinism.md) and
  [docs/sampling-penalties.md](docs/sampling-penalties.md).
- **Vision.** `--vision <mmproj.gguf>` attaches the native Qwen4 ViT with 3D
  M-RoPE; `--vision-card` moves encoder, scratch, slab and ViT ops to a third
  card. Picture cache and cold-encode notes:
  [docs/vision-picture-cache.md](docs/vision-picture-cache.md),
  [docs/vision-vit-prepack.md](docs/vision-vit-prepack.md).
- **Long context (opt-in).** Bit-exact prefill/QSA fast paths, indexer pool
  options and `q4v` KV: [docs/ctx-memory.md](docs/ctx-memory.md),
  [docs/qsa-decode-pipeline.md](docs/qsa-decode-pipeline.md),
  [docs/performance.md](docs/performance.md#long-context-opt-in).
- **Arc A770M (DG2) is a different GPU.** These Xe2 kernels do not run there;
  the working path is llama.cpp Vulkan (26–31 tok/s decode, 400–435 tok/s
  prefill on Qwen4 `IQ2_S` at 128K): [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md).

```mermaid
graph LR
    GGUF["GGUF<br/>Qwen4 · IQ1–4 · Gemma · Llama"] --> ENG["b70_engine<br/>C++20 / SYCL"]
    XEBIT["XeBit safetensors<br/>xebit_qwen4/1 · 4-bit / 3-bit"] --> ENG
    ENG --> AOT["AOT kernels<br/>intel_gpu_bmg_g21"]
    AOT --> GPU["Arc B580<br/>Xe2"]
    ENG --> SPEC["MTP · DFlash2"]
    ENG --> SERVE["--serve<br/>checkpoints · base snapshots"]
```

Vendored from Steve Seguin’s
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(upstream targets Arc Pro B70 / G31; this tree defaults to B580 / G21).

## Models

Model files (`*.gguf`, `*.safetensors`) are gitignored.

- **Qwen4-35B-A3B GGUF** plus a PLE ngram (`--ple`). `UD-IQ4_XS` wants two
  cards; `GSQ IQ3_S` is the long-context quant; `IQ2_XXS` can sit on one card.
- **Qwen4-35B-A3B XeBit safetensors** (`xebit_qwen4/1`, 4-bit as-is, 3-bit
  with `B70_XEBIT3=1`). PLE sidecar (`ngram_int8_row128.bin` /
  `ngram_lm4_row128.bin`) lives in the directory or is passed with `--ple`.
- Optional MTP/DFlash2 drafter files (`--dflash`, `--mtp-head`); smaller
  models (Qwen, Gemma, Llama, Phi) fit a single B580.

## What's inside

| Path | Role |
|---|---|
| `b70-engine/` | the engine, CLI, Qwen4 graph, DFlash2 |
| `shared/` | SYCL kernels, GGUF, safetensors/XeBit loader, IQ, checkpoints, control vectors |
| `scripts/` | build, package, install, AOT check |
| `docker/` | GHCR image, compose, DG2 helper images |
| `gateway/` | Go OpenAI-compatible front door (loopback) |
| `tools/` | Go spill gate, invariance matrix, serve determinism, JSON-schema gate, Zebin extractor |
| `docs/` | performance scorecard, benches, context/VRAM, quality, serve, vision, DG2 |

## Documentation

**Full index: [docs/README.md](docs/README.md)** — key entry points:

[performance scorecard](docs/performance.md) ·
[benches](docs/benches.md) ·
[context & VRAM](docs/ctx-memory.md) ·
[quality modes](docs/quality-modes.md) ·
[QSA decode pipeline](docs/qsa-decode-pipeline.md) ·
[serve cancel/progress](docs/serve-cancel-progress.md) ·
[sampling penalties](docs/sampling-penalties.md) ·
[vision picture cache](docs/vision-picture-cache.md) ·
[warm-state determinism](docs/warm-state-determinism.md) ·
[MTP donor head](docs/mtp-head.md) ·
[DG2 / A770M](docs/llama-sycl-dg2.md) ·
[contributing](CONTRIBUTING.md) ·
[upstream](UPSTREAM.md)

## Acknowledgements

`arc-engine` builds on work from Steve Seguin's
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab) (vendored,
Unlicense), [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; IQ tables
and format/reference behavior), [Strata](https://github.com/alesha-pro/Strata)
(MIT; control-vector design) and
[`xe-serve`](https://github.com/SergiioB/xe-serve) (Apache-2.0; adapted XeBit
and kernel code). Benchmarks use Qwen4-35B-A3B (Qwen Team, Alibaba Group) and
public community checkpoints from ISTA-DASLab, Unsloth, SergiioB, RadixArk and
omkardamame; model weights are not distributed here.

See [NOTICE](NOTICE) for third-party notices, license links and the list of
model checkpoints evaluated in benchmarks.

## License

[MIT](LICENSE). Copyright (c) 2026 Andriy Oblivantsev.

`LICENSE` covers this project's own code and documentation. Vendored and
adapted third-party code remains under its upstream licenses; see
[NOTICE](NOTICE).
