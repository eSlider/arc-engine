# arc-engine — Intel Arc B580 GGUF inference

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-blue.svg)](UNLICENSE)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Run GGUF LLMs natively on Intel Arc B580** (Battlemage / Xe2).
One C++/SYCL binary — **no llama.cpp**.

| You have | You get |
|----------|---------|
| 1× Arc B580 (12 GB) | Qwen / Gemma / Llama / Phi, or Qwen4 `IQ2_XXS` |
| 2× Arc B580 | Qwen4-35B — **~147 tok/s** (`--mtp 1`), **~212 tok/s** DFlash2 @ 64K, **~102 tok/s** @ 128K on `IQ3_S` |

## Run (one command)

Pick one. All start the native `--serve` worker. Needs an Arc GPU on the host
(`/dev/dri` + Level Zero).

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

### Docker Compose

```bash
docker compose up
```

Edit `docker-compose.yml` for cards, context, and model path. Weights live in
`./models` on the host.

### Curl (bare metal)

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Installs under `~/.local/share/arc-engine`, fetches a GGUF if missing, runs
`--serve`. Useful env: `ARC_ENGINE_MODEL`, `ARC_ENGINE_CARDS`, `ARC_ENGINE_CTX`,
`ARC_ENGINE_KV`, `ARC_ENGINE_SKIP_RUN=1`.

## Requirements

- Linux x86-64 + **Intel Arc B580** (or other Xe2 `bmg_g21`)
- `/dev/dri` visible (Docker: `--device /dev/dri`, often also `video`/`render` groups)
- GGUF weights (downloaded automatically, or mount your own)

## Performance (2× B580, 2026-12)

Qwen4-35B-A3B `UD-IQ4_XS`, TP=2 — decode medians (repeat / natural):

| Mode | Decode |
|------|--------|
| `--mtp 1` | **168.5 / 147.3 tok/s** (best lossless default) |
| DFlash2 `--spec 7` @ 64K q8 | **212.3 tok/s** (bit-exact vs `--mtp 0`) |
| GSQ `IQ3_S` @ 128K q8 | **102.0 tok/s** |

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

Build from source, CI/CD, semver releases, layout, upstream patches:
**[CONTRIBUTING.md](CONTRIBUTING.md)**.

## License

[Unlicense](UNLICENSE) (public domain). Upstream
[`b70_engine`](https://github.com/steveseguin/b70-optimization-lab);
IQ tables carry MIT attribution from llama.cpp.
