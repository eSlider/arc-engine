# Contributing to arc-engine

This file is for people changing the engine, CI, or release packaging.
If you only want to **run** inference, see [README.md](README.md).

## Build from source

```bash
git clone https://github.com/eSlider/arc-engine.git
cd arc-engine

# Intel oneAPI 2026.2 (icpx) at /opt/intel/oneapi — ocloc is bootstrapped into .ocloc/
scripts/build.sh                 # AOT → build/b70_engine  (Arc B580 / G21)
scripts/build.sh --spirv         # JIT SPIR-V fallback (no ocloc)
```

Requirements: Linux x86-64, oneAPI **2026.2**, `curl` / `sha256sum` / `dpkg-deb`,
≥ 5 GiB free RAM during AOT (`B70_MIN_FREE_GIB` to override).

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
| `scripts/build.sh` | G21 AOT entry; `--spirv` fallback |
| `scripts/bootstrap-ocloc.sh` | Pinned ocloc into `.ocloc/` |
| `scripts/install-run.sh` | Consumer curl-install (see README) |
| `scripts/changelog.sh` | Deterministic release notes from `git log` |
| `scripts/next-version.sh` | Semver bump from conventional commits |
| `scripts/package-release.sh` | linux-x86_64 tarball + `.sha256` |
| `docker/` | Image entrypoint + rootfs helpers |
| `Dockerfile` | Runtime image (`ubuntu:24.04` + release binary) |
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

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) (mirrored under `.gitea/`):

- **static** — shell syntax, vendored-tree integrity, deterministic changelog
  self-check, host-only CPU tests (`shared/test_shared_cpu.cpp`). Gitea runners
  use the `ubuntu-latest` container (needs C++20 `std::bit_cast`).
- **build** — full G21 AOT only when the runner has `icpx`; otherwise
  **skipped** (never reported as a green build).

## Release / CD (GitHub only)

[`.github/workflows/release.yml`](.github/workflows/release.yml) runs on `main`
for `eSlider/arc-engine` only (the Gitea mirror must not publish):

1. `scripts/next-version.sh` → next `vX.Y.Z` (or skip).
2. `scripts/changelog.sh` → **deterministic** notes (no dates/authors; same
   commit range → same bytes).
3. Install oneAPI DPC++ on `ubuntu-latest`, build AOT G21 (SPIR-V fallback).
4. `scripts/package-release.sh` → `dist/arc-engine-<ver>-linux-x86_64.tar.gz`.
5. Tag, GitHub Release (tarball + `.sha256`), and push
   `ghcr.io/eslider/arc-engine:<ver>` + `:latest` (package set public).

Manual: **Actions → Release → Run workflow** (optional force patch).

To rebuild/push only the container from an existing release (no new tag):
**Actions → Docker publish → Run workflow** with tag `vX.Y.Z`.

### Local package / image

```bash
scripts/build.sh
scripts/package-release.sh v0.0.0-dev
docker build -t arc-engine:dev .
```

Why not Alpine? Bundled oneAPI / SYCL `.so` are **glibc**. The image uses
`ubuntu:24.04` (same glibc generation as Actions `ubuntu-latest`) and copies
only the release binary + non-system libs
(near-empty runtime, not a full oneAPI toolkit).

## Models

GGUF only (`*.gguf` gitignored). Qwen4-35B needs the merged GGUF + PLE shard
(`--ple`). IQ1/IQ2/IQ3 load on `main`; `--kv` accepts only `f16` / `q8_0`.

## Upstream

See [UPSTREAM.md](UPSTREAM.md). Keep the local delta small; send useful fixes
upstream when possible.
