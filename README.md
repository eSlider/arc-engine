# arc-engine

Fork of [`steveseguin/b70-optimization-lab`](https://github.com/steveseguin/b70-optimization-lab)
`b70_engine` — a single C++/SYCL executable for Intel Arc B580 (Xe2, G21) that
runs GGUF models natively (no llama.cpp). This repository is the vendored
engine plus a reproducible build; upstream history is **not** imported (see
[UPSTREAM.md](UPSTREAM.md)).

Epic: `vad/e2b-tiler#551`, this step: `vad/e2b-tiler#553` (E1).

## Status

- E0 (2026-12-06) on 3× Arc B580: G21 AOT build works, 53 MB binary.
- Qwen4-35B-A3B `UD-IQ4_XS`, 2 cards: **109.0 tok/s** decode (`--mtp 0`),
  **128.9 tok/s** (`--mtp 2`, lossless), prefill 884–888 tok/s.
- Known blocker (E2): IQ1/IQ2/IQ3 GGML types are not implemented, so
  `IQ2_XXS`/`IQ3_XXS` models do not load.
- Full E0 report: `vad/e2b-tiler` PR #563,
  `docs/reports/arc-engine-e0-2026-12-06.md`.

## Requirements

- Linux x86-64, Intel Arc B580 (or another Xe2 `intel_gpu_bmg_g21` device).
- Intel oneAPI **2026.2** DPC++ (`/opt/intel/oneapi/setvars.sh`).
- `curl`, `sha256sum`, `dpkg-deb` for the ocloc bootstrap.
- ≥ 5 GiB free host RAM during the AOT link (override with
  `B70_MIN_FREE_GIB` only if you know the host can take it).

## Build

oneAPI 2026.2 does **not** ship `ocloc`, which `icpx` needs for AOT. The
bootstrap downloads the pinned `intel-ocloc 26.05.37020.3-1` package, verifies
its SHA-256, unpacks it into `.ocloc/` and prints `PATH`/`LD_LIBRARY_PATH`
exports. Nothing is installed system-wide.

```sh
git clone https://git.produktor.io/vado/arc-engine.git
cd arc-engine

# AOT for Arc B580 (default target intel_gpu_bmg_g21)
scripts/build.sh                     # automatically bootstraps ocloc if missing
# -> build/b70_engine (+ build/arcane symlink)

# Explicit bootstrap (same thing, if you want the env in your shell):
eval "$(scripts/bootstrap-ocloc.sh)"
scripts/build.sh
```

JIT SPIR-V fallback (fast, no ocloc/AOT; kernels compile at first launch):

```sh
scripts/build.sh --spirv            # -> build/b70_engine
```

Options: `--out PATH`, `--target TARGET`, `--jobs N`, `--with-inkling`
(needs an `inkling2/` tree, not vendored), `--no-inkling` (default).

The build is deterministic in the inputs it controls: pinned upstream SHA,
pinned ocloc version + checksum, fixed oneAPI 2026.2 flags
(`-fp-model=precise -ffp-contract=off`, `intel_gpu_bmg_g21`). `b70-engine/scripts/build.sh`
is the upstream compile driver, kept close to upstream; `scripts/build.sh` is
this repository's entry point.

## Models

The engine consumes standard GGUF files:

- **Qwen4-35B-A3B**: merged model GGUF plus the separate PLE ngram GGUF
  (`--ple`). E0 used `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` as
  `--model` and the `ngram`/shard-2 GGUF as `--ple`; weights are ~20.5 GB, so
  TP=2 is required on 12 GB cards.
- Optional MTP draft GGUF (`--mtp 0..7`) for speculative decode.
- Smaller models (Qwen3.6-14B `Q4_K_M`, Gemma 4, Qwen2/3, Llama, Phi-3) fit
  on one card.

Models are **not** part of this repository and are not committed
(`*.gguf` is ignored).

## Run

```sh
# Qwen4 on two cards, 4K context, MTP=2
build/b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 2 \
  --prompt "Explain what a GPU is in one paragraph."

# One-card model
build/b70_engine --model /path/Qwen3.6-14B-Q4_K_M.gguf --card 0 --ctx 4096 \
  --prompt "Hello"
```

`--help` lists all flags (`--serve`, `--slots`, `--kv q8_0`, `--spec`,
`--draft`, `--vision`, TP=1/2/4, etc.).

## Layout

```
b70-engine/     vendored engine sources (upstream experiments/own-xpu-runtime/b70-engine)
shared/         vendored shared Xe2 headers (upstream experiments/own-xpu-runtime/shared)
scripts/build.sh            build entry point (G21 default, --spirv fallback)
scripts/bootstrap-ocloc.sh  pinned ocloc fetch/unpack into .ocloc/
UPSTREAM.md     upstream URL, SHA, license, local patches
UNLICENSE       upstream Unlicense text
```

Relative includes are preserved: `b70-engine/...` includes `../shared/...`.

## CI

`.gitea/workflows/ci.yml` runs on Gitea Actions:

- **static** (always): shell syntax of all scripts, presence/integrity of the
  vendored tree and license, tracked-artifact check, and the upstream
  host-only CPU test suite (`shared/test_shared_cpu.cpp`, no GPU/SYCL needed).
- **build** (only when the runner has oneAPI `icpx`): full G21 AOT build with
  the pinned ocloc bootstrap. If the runner has no toolchain the job is
  reported as **skipped**, never as a passed build.

## License

Upstream is released under the [Unlicense](UNLICENSE) (public domain). The
vendored files keep that license; see [UPSTREAM.md](UPSTREAM.md) for
attribution and update instructions.
