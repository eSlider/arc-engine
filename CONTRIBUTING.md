# Contributing to arc-engine

This file is for people changing the engine, CI, or release packaging.
If you only want to **run** inference, see [README.md](README.md).

## Build from source

```bash
git clone https://github.com/eSlider/arc-engine.git
cd arc-engine

# Intel oneAPI 2026.2 (icpx) at /opt/intel/oneapi — the pinned ocloc + IGC
# (libigc2) packages are bootstrapped into .ocloc/ and SHA-256 verified.
scripts/build.sh                 # AOT → build/b70_engine  (Arc B580 / G21)
scripts/build.sh --spirv         # JIT SPIR-V, DEV ONLY (not releasable)
```

Requirements: Linux x86-64, oneAPI **2026.2**, Ubuntu 26.04 / glibc ≥ 2.43
(the pinned `libigc2` is built against it), `curl` / `sha256sum` / `dpkg-deb`,
≥ 5 GiB free RAM during AOT (`B70_MIN_FREE_GIB` to override). Older hosts can
still do local `--spirv` dev builds.

Releases are **AOT-only**. `scripts/build.sh` and `scripts/package-release.sh`
run [`scripts/verify-aot.sh`](scripts/verify-aot.sh), which fails unless the
binary embeds `intel_gpu_bmg_g21`. `--spirv` JIT-compiles every kernel at first
token; it exists for quick local checks and is never packaged.

```bash
# Two-card Qwen4 — --mtp 1 is the sweet spot
build/b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

`build/b70_engine --help` lists all flags.

## Layout

| Path | Role |
|------|------|
| `b70-engine/` | Vendored engine (upstream `experiments/own-xpu-runtime/b70-engine`) |
| `shared/` | Xe2 headers, IQ tables, host-only tests |
| `scripts/build.sh` | G21 AOT entry; `--spirv` dev-only JIT |
| `scripts/bootstrap-ocloc.sh` | Pinned ocloc + `libigc2` into `.ocloc/` |
| `scripts/verify-aot.sh` | Fail unless a binary is AOT G21 |
| `scripts/install-run.sh` | Consumer curl-install (see README) |
| `scripts/changelog.sh` | Deterministic release notes from `git log` |
| `scripts/next-version.sh` | Semver bump from conventional commits |
| `scripts/package-release.sh` | linux-x86_64 tarball + `.sha256` |
| `tools/zebin-extract/` | AOT Zebin extractor for `ocloc disasm` |
| `tools/spill-gate/` | AOT `.ze_info` 0-spill audit (`B70_SPILL_GATE=report\|fail`) |
| `docker/` | Image entrypoint + rootfs helpers |
| `Dockerfile` | Runtime image (`ubuntu:26.04` + release binary) |
| `docker-compose.yml` | Consumer compose stack |
| [UPSTREAM.md](UPSTREAM.md) | Upstream SHA, local patches, re-vendor recipe |

Relative includes are preserved: `b70-engine/...` → `../shared/...`.

## Commit style

Conventional commits drive the auto-release bump:

| Prefix | Semver |
|--------|--------|
| `feat:` / `feat(scope):` | minor |
| `fix:` / `perf:` / `refactor:` / `revert:` | patch |
| `feat!:` / `BREAKING CHANGE:` | major |
| `docs:` / `chore:` / `ci:` / `test:` only | **no release** |

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml):

- **static** — shell syntax, vendored-tree integrity, deterministic changelog
  self-check, AOT-verifier self-test, host-only CPU tests
  (`shared/test_shared_cpu.cpp`). The runner image provides C++20 `std::bit_cast`.
- **build (GitHub)** — always installs oneAPI DPC++ on `ubuntu-26.04`, builds
  AOT G21 with the pinned ocloc + `libigc2`, and fails unless
  `scripts/verify-aot.sh` passes. A green CI badge means the binary compiled.

## Release / CD (GitHub only)

[`.github/workflows/release.yml`](.github/workflows/release.yml) runs on `main`
for `eSlider/arc-engine` only:

1. `scripts/next-version.sh` → next `vX.Y.Z` (or skip).
2. `scripts/changelog.sh` → **deterministic** notes (no dates/authors; same
   commit range → same bytes).
3. Install oneAPI DPC++ on `ubuntu-26.04`, build AOT G21 with the pinned
   ocloc + `libigc2`; fail the job unless `scripts/verify-aot.sh` passes
   (**no SPIR-V fallback**).
4. `scripts/package-release.sh` → `dist/arc-engine-<ver>-linux-x86_64.tar.gz`
   (re-verifies AOT before packing).
5. Tag, GitHub Release (tarball + `.sha256`), and push
   `ghcr.io/eslider/arc-engine:<ver>` + `:latest` (package set public).

Manual: **Actions → Release → Run workflow** (optional force patch, and
`dry_run` to run `decide` + `build` on a real runner without tagging,
publishing or pushing GHCR).

To rebuild/push only the container from an existing release (no new tag):
**Actions → Docker publish → Run workflow** with tag `vX.Y.Z`.

### Local package / image

```bash
scripts/build.sh
scripts/package-release.sh v0.0.0-dev
docker build -t arc-engine:dev .
```

Why not Alpine? Bundled oneAPI / SYCL `.so` are **glibc**. The image uses
`ubuntu:26.04` (glibc ≥ 2.43, same generation as the AOT release runner) and
copies only the release binary + non-system libs (near-empty runtime, not a
full oneAPI toolkit).

## Models

Two inputs are supported (`*.gguf` and `*.safetensors` are gitignored):

- **GGUF**: `--model file.gguf`. Qwen4-35B also needs the PLE shard
  (`--ple`). IQ1/IQ2/IQ3 load on `main`.
- **XeBit safetensors directory** (`xebit_qwen4/1`): `--model <dir>`. The
  4-bit tier loads as-is; the 3-bit tier uses `B70_XEBIT3=1` (native kernels)
  or `B70_XEBIT3_EXPAND=1` (4-bit expansion). The PLE sidecar
  (`ngram_int8_row128.bin` / `ngram_lm4_row128.bin`) lives in the directory or
  is passed with `--ple`.

`--kv` accepts `f16`, `q8_0`, and the opt-in `q4v` / `k8v4` (Qwen4 only, K
`q8_0` + V block-32 4-bit; lossy on V, PPL/KL gate not yet run); `--kv q4` /
`q4_0` (4-bit K) are rejected. Context/VRAM limits and the 512K opt-in profile
are documented in [README.md](README.md) and
[docs/ctx-memory.md](docs/ctx-memory.md).

## Upstream

See [UPSTREAM.md](UPSTREAM.md). Keep the local delta small; send useful fixes
upstream when possible.

## Public repository hygiene

Keep everything committed here public-safe:

- no credentials, tokens, private keys, or personal data;
- no local absolute paths, internal hostnames, or private tracker/forge links;
- no internal-only notes, session logs, or agent/workspace instructions.

Public docs and commit messages are in English. Prefer small, reviewable
changes that keep the tree buildable.
