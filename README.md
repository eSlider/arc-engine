# arc-engine — Intel Arc B580 GGUF inference

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20 / SYCL](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20ESIMD-00599C.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
[![GPU: Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%20(Xe2)-0071C5.svg)](#requirements)
[![GHCR](https://img.shields.io/badge/ghcr.io-eSlider%2Farc--engine-blue)](https://github.com/eSlider/arc-engine/pkgs/container/arc-engine)
[![CI](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/eSlider/arc-engine/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/tag/eSlider/arc-engine?sort=semver&label=release)](https://github.com/eSlider/arc-engine/releases)

**Native GGUF inference for Intel Arc B580** (Xe2, `intel_gpu_bmg_g21`).
One C++/SYCL AOT binary. No llama.cpp, OpenCL, or Vulkan shim on B580.

Fork of Steve Seguin’s [`b70_engine`](https://github.com/steveseguin/b70-optimization-lab)
(B70/G31 upstream; this repo defaults to **B580/G21**). Latest release:
**[v0.9.0](https://github.com/eSlider/arc-engine/releases/tag/v0.9.0)**
(AOT G21, **55.3 MiB**, 17 device markers).

**DG2 / A770M:** Xe-HPG cannot run these kernels. Use
[docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md) (Vulkan **26–31** tok/s decode,
**400–435** prefill @ `-ub 2048`, `IQ2_S` / 128K).

## Headline (2× B580, natural text)

Qwen4-35B-A3B, TP=2. Repeat-prompt peaks are **not** claims. Full tables:
[docs/benches.md](docs/benches.md).

| Setup | Result |
|-------|--------|
| `UD-IQ4_XS` `--mtp 1` @ 4K | **147.3 tok/s** decode (+69% vs MTP0 87.1) |
| `UD-IQ4_XS` DFlash2 `--spec 7` @ 4K | **110.3 tok/s** (bit-exact vs MTP0; slower than MTP1 here) |
| `GSQ IQ3_S` DFlash2 Go / prose @ 4K | **84.5 / 101.9 tok/s** (accept 51% / 68%) |
| `GSQ IQ3_S` DFlash2 agent ~18K | **50–75 tok/s** (accept 35–45%) |
| `GSQ IQ3_S` prefill E14 | **765.1 / 744.8 / 633.1 tok/s** @ 11 501 / 29 835 / 185 480 |
| Long ctx on 2×12 GB | 64K `IQ4` / 128K–262K `IQ3`; filled long-prompt natural decode `not measured` |

Default on natural English: `--mtp 1`. DFlash2 wins on repetitive text.

## Run

Linux x86-64, Arc B580 (`/dev/dri`), glibc ≥ 2.43. No oneAPI to *run* the
binary or GHCR image.

```bash
docker run --rm -it --device /dev/dri \
  -v "$PWD/models:/models" -e ARC_ENGINE_CARDS=0 \
  ghcr.io/eslider/arc-engine:v0.9.0
```

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

```bash
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

Build: oneAPI **2026.2** + pinned `ocloc`/`libigc2` — [CONTRIBUTING.md](CONTRIBUTING.md).
`--spirv` is dev-only.

## Models & knobs

- **Qwen4-35B-A3B** + PLE (`--ple`): `UD-IQ4_XS` → TP=2; `GSQ IQ3_S` for 64K–262K;
  `IQ2_XXS` can fit one card. Smaller GGUFs (Qwen/Gemma/Llama/Phi) fit 1× B580.
- Serve: `--serve`, checkpoints `--ckpt-slots` / `--ckpt-budget-mb` (~151 MiB/ckpt,
  restore **8 ms** vs **65 s** cold in one measured compaction).
- Opt-in `--cvec` — [docs/control-vector.md](docs/control-vector.md).
- Docker env: `ARC_ENGINE_MODEL`, `ARC_ENGINE_CARDS`, `ARC_ENGINE_CTX`,
  `ARC_ENGINE_KV`, `ARC_ENGINE_EXTRA`.

## Docs

| | |
|--|--|
| Full benches & parity | [docs/benches.md](docs/benches.md) |
| DG2 llama.cpp Vulkan | [docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md) |
| Why Vulkan IQ prefill is slow | [docs/llama-vulkan-iq-prefill.md](docs/llama-vulkan-iq-prefill.md) |
| Native DG2 port (not usable yet) | [docs/dg2-engine-port-notes.md](docs/dg2-engine-port-notes.md) |
| Develop / upstream | [CONTRIBUTING.md](CONTRIBUTING.md) · [UPSTREAM.md](UPSTREAM.md) |
| Work mirror | [vado/arc-engine](https://git.produktor.io/vado/arc-engine) |

## License

[MIT](LICENSE) — Copyright (c) 2026 Andriy Oblivantsev.

Upstream `b70_engine` is public domain (Unlicense); IQ tables keep llama.cpp MIT
attribution.
