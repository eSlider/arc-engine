# Upstream provenance

Public home: [`eSlider/arc-engine`](https://github.com/eSlider/arc-engine).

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
| Upstream license | Unlicense (public domain) at upstream root `LICENSE` |
| This fork | [MIT](LICENSE) — Copyright (c) 2026 Andriy Oblivantsev |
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
2. `shared/gguf.hpp` / `shared/xe2_gemv.hpp` / `shared/device.hpp`
   - unsupported-tensor errors include tensor name, GGML type id and file path.
   - native IQ1 / IQ2 / IQ3 geometry + fused 8-group GEMV + pinned USM staging
     for weight upload; see also `shared/iq_tables.hpp`.
3. `shared/iq_tables.hpp` — new file; IQ grids attributed MIT from
   llama.cpp `ggml-common.h`.
4. `b70-engine/tools/b70_engine.cpp` — unknown `--kv` values exit with an
   error instead of silently falling back to f16.
5. `b70-engine/src/models/qwen4_{graph,dflash2}.hpp` — DFlash-2 prefills on the
   same TP pipeline as plain decode (bit-exact vs `--mtp 0`);
   `b70-engine/scripts/parity-df2.sh` is the regression harness.
6. `b70-engine/src/models/qwen4_graph.hpp` (+ `engine.hpp` /
   `model_graph.hpp`) — skip DFlash-2 tap/inject for prompt rows outside the
   drafter window (`notify_prefill_total` / `df2_tap_needed`). An earlier
   MTP-verify `VerifyScope` wrap was **reverted**: on GSQ `IQ3_S` it made
   MTP1≠MTP2 (token 197) with no speed gain; without it MTP0/MTP1/MTP2 match
   on the repeating prompt (natural text can still near-tie-flip vs MTP0).
7. `shared/xe2_gemv.hpp` — opt-in `B70_MOE_PREFETCH` (default `0`): the scalar
   IQ MoE gate-up/down kernels keep two output rows per subgroup in flight
   (four / two weight rows). Bit-identical to the scalar path; see
   `docs/moe-prefetch.md`.
8. `shared/prefill_warmup.hpp`, `b70-engine/src/models/qwen4_graph.hpp`,
   `engine.hpp`, `model_graph.hpp` — opt-in `B70_PREFILL_WARMUP` (default `0`):
   post-load prefill rewarm for non-Lossless/DFlash2 payloads, `prof_prefill_first`
   split and exception/BCS hardening ported from upstream `644070b10`. The
   constructor prewarm keeps its `B70_PREWARM` (default on) gate so existing
   defaults do not change; see `docs/prefill-warmup.md`.
9. `shared/xe2_vit_ops.hpp` / `shared/vit_pack.hpp` /
   `b70-engine/src/models/qwen35_vision.hpp` — opt-in `B70_VIT_PREPACK`
   (default `0`, **rejected negative**): one-time 16-bit ViT weight prepack to
   DPAS B layout; bit-exact but 3.8–5.7 % slower encode and +0.23 s load, so
   the raw hardware-transpose path stays the default. Opt-in
   `B70_VIT_PROF=1` (with `B70_PROF=1`) reports encode phase timings; see
   `docs/vision-vit-prepack.md`.
10. `shared/gguf.hpp` / `b70-engine/src/engine.hpp` — fail-closed GGUF guards
    backported from upstream `b64a87099`/`8ee2efeea` and `6c027b53e`/`6db478aa6`:
    reject mixed split MoE `ffn_gate_exps`/`ffn_up_exps` tensor types or shapes
    (full mixed kernels are P3), and warn/reject invalid `qwen4exp`
    `rope.section_order` when `rope.dimension_sections` is present; see
    `docs/gguf-fail-closed-guards.md`.

Vendored sources otherwise track the pinned commit; the items above are local
extensions on top of that snapshot.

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

## Upstream status (checked 2026-12-28)

Upstream `main` is `0f5948b910699013acfd8d45950cc5f05eb2030e` and has moved the
engine under `arcane/`; the legacy `experiments/own-xpu-runtime/` paths above are
symlinks into it. This fork keeps its pinned snapshot plus the B580/XeBit3 local
changes rather than replacing them with a wholesale re-vendor. Per-device SYCL
context isolation in `shared/device.hpp` follows upstream's per-card-context
direction for `intel/llvm#24149`.
