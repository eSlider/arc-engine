# Upstream provenance

Public home: [`eSlider/arc-engine`](https://github.com/eSlider/arc-engine).
Work mirror: `vado/arc-engine` on `git.produktor.io`.

This repository vendors the `b70_engine` sources from
[`steveseguin/b70-optimization-lab`](https://github.com/steveseguin/b70-optimization-lab)
and retargets the default AOT device from Arc Pro B70 (`bmg_g31`) to
**Intel Arc B580** (`bmg_g21`).

| field | value |
|---|---|
| Upstream URL | https://github.com/steveseguin/b70-optimization-lab |
| Commit | `f401114fdf09447c74338951a444f638d3df02fd` |
| Commit date | 2026-12-06 11:21:12 -0500 |
| Commit subject | Wave-8J: Cooperative-SLM XeBit4 XMX V2 (+12.7% P2048), Speed DFlash-2 Auto-TopK (+10%), hc_up M>=33 & Backlog |
| License | Unlicense (public domain), upstream root `LICENSE`, copied here as [`UNLICENSE`](UNLICENSE) |
| Vendored on | 2026-12-06 |

## What is vendored

| path | upstream path |
|---|---|
| `b70-engine/` | `experiments/own-xpu-runtime/b70-engine/` |
| `shared/` | `experiments/own-xpu-runtime/shared/` |

`b70-engine/README.md` is the upstream engine README (unmodified); its links
to `inkling2/`, releases and `serve/` refer to the full lab, not this fork.

## What is deliberately not vendored

The upstream lab is ~3.7 GB of experiments, logs, models and releases. This
repository keeps only what the engine needs to build:

- `experiments/own-xpu-runtime/inkling2/` — the Inkling-2 backend is optional
  (`B70_NO_INKLING=1` is the default here; the backend TUs remain in
  `b70-engine/src/` but are not compiled).
- `b70-engine/serve/universal_server.py` — Python serving wrapper; the native
  C++ `--serve` path in `b70-engine` is used instead.
- `b70-engine/scripts/make-release.sh` — packager for the upstream release
  tarball (needs `inkling2/` and the Python server).
- binaries, GGUF/safetensors models, `.deb` artifacts, receipts and run logs.

## Local patches (not in upstream)

1. `b70-engine/scripts/build.sh`
   - default AOT target changed from `intel_gpu_bmg_g31` to
     `intel_gpu_bmg_g21` (Arc B580) and made overridable via
     `B70_SYCL_TARGETS`; `scripts/build.sh --spirv` selects `spir64`.
   - `B70_NO_INKLING=1` is the default when `../inkling2` is absent.
   - the free-RAM gate accepts `B70_MIN_FREE_GIB` (default stays 5 GiB).
2. `shared/gguf.hpp`
   - unsupported-tensor errors include tensor name, GGML type id and file path
     (diagnostic added during E0).
   - native IQ1 / IQ2 / IQ3 block geometry, CPU dequant, and generic GEMV hooks
     (E2); see also `shared/iq_tables.hpp` and `shared/xe2_gemv.hpp`.
3. `shared/iq_tables.hpp` — new file; IQ grids attributed MIT from
   llama.cpp `ggml-common.h`.

Vendored sources otherwise track the pinned commit; the IQ path is a local
extension on top of that snapshot.

## Updating upstream

There is no git history from upstream in this repository, so refresh is an
explicit re-vendor, not a merge:

```sh
cd /tmp
git clone --filter=blob:none --sparse \
  https://github.com/steveseguin/b70-optimization-lab.git b70-lab
cd b70-lab
git sparse-checkout set --no-cone \
  experiments/own-xpu-runtime/b70-engine \
  experiments/own-xpu-runtime/shared
git checkout <new-sha>

# Re-apply the local patches, then diff before replacing:
diff -ru /tmp/b70-lab/experiments/own-xpu-runtime/b70-engine \
        /path/to/arc-engine/b70-engine
diff -ru /tmp/b70-lab/experiments/own-xpu-runtime/shared \
        /path/to/arc-engine/shared

rsync -a --delete /tmp/b70-lab/experiments/own-xpu-runtime/b70-engine/ \
                  /path/to/arc-engine/b70-engine/
rsync -a --delete /tmp/b70-lab/experiments/own-xpu-runtime/shared/ \
                  /path/to/arc-engine/shared/
# re-apply the two patches listed above, update this file's SHA/date,
# run scripts/build.sh and commit.
```

Keep the delta small: if a change is useful upstream, send it upstream and
drop it from this list when it lands.
