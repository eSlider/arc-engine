# Running Qwen4-35B-A3B on the Arc A770M (DG2)

`arc-engine` targets Xe2/Battlemage only (`intel_gpu_bmg_g21`). The A770M is
DG2/Xe-HPG, and on it the engine fails at startup:

```
joint_matrix with parameters matrix_type::bf16, use::b, Rows=16, Cols=16 is not supported on this device
```

and with `B70_XMX_PREFILL=0`:

```
level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)
```

The XMX tiles, 256-GRF kernels and 2D block loads in `shared/` are Xe2 shapes.
Porting them to DG2 is a separate project. The A770M runs llama.cpp instead, and
**Vulkan is the fast backend here** — see the numbers below.

## Why Vulkan, not SYCL

SYCL on this box is CPU-bound by kernel submission: while decoding, the process
spends ~330 ms of CPU per token (40% of it in the kernel, ~800 launches/token)
and the GPU idles. 330 ms of CPU → 3–4 tok/s no matter how good the kernels are.
Vulkan batches the whole graph into command buffers, so the same model decodes
around **26–31 tok/s**.

| Backend | Startup | Prefill | Decode |
|---|---|---|---|
| SYCL JIT `spir64` | ~4.5 min (kernel JIT) | 84 tok/s (4K) | 3.3 tok/s |
| SYCL AOT `dg2` | ~4 s | 200 tok/s (4K), 130 tok/s (10K) | 3.8–4.3 tok/s |
| Vulkan (lower `-ub`) | ~16 s (shader compile) | **287–330 tok/s** | **26–28 tok/s** |
| **Vulkan serve default** (`-ub`/`-b` 2048) | ~16 s | **400–435 tok/s** | **26–31 tok/s** |

All rows: Qwen4-35B-A3B **IQ2_S**, ctx **128K**, KV **q8_0**, one slot,
`--reasoning-effort off`, A770M. The serve script defaults to `-ub 2048`
/`-b 2048` (the bottom row). The 287–330 band matches the opencode2 e2e run
below and earlier lower-`-ub` sweeps.

MTP speculative decoding **hurts** on Vulkan (acceptance ~21%): decode drops
from ~28 into the **17–26 tok/s** band, so the default is not an MTP draft. On
SYCL it helped a little (3.8 → 4.3).

**n-gram** speculative decoding (`--spec-type ngram-simple`) is different: it
needs no draft model, it drafts from text the model has already seen, and every
draft is verified, so it costs nothing when it misses. Measured on the A770M
(IQ-MMQ build, 128K ctx, KV q8_0, temp 0, 3 264-token prompt):

| task | no spec | `ngram-simple` n=8 |
|---|---|---|
| rewrite the file back (1 200 tokens) | 29.6 tok/s | **66.9 tok/s** (draft 1117, accepted 1076) |
| same, 300 tokens | 29.4 tok/s | **65.0 tok/s** (263/277) |
| prose answer (no copying) | 27.8 tok/s | 29.1 tok/s, **0 drafts**, byte-identical output |

So it is a **2.2×** decode win on file rewrites and free elsewhere; the serve
script defaults to `ngram-simple` with `--spec-draft-n-max 8`. `n=4/6/12/16/32`
all land at 65 tok/s; `ngram-cache` is much slower (12.8) and `ngram-mod` /
`ngram-map-k` / `ngram-map-k4v` are indistinguishable from `ngram-simple` here.
On inputs where the drafts are approximate rather than exact, the output can
differ slightly from a non-speculative run, because verification batches change
the summation order; on the copy tasks above 300 tokens it was byte-identical.

## End-to-end with opencode2

One `opencode2 run` that reads a file and answers:

- first turn: 10 126 prompt tokens, **35 s** of prefill (**287 tok/s**);
- decode: 32 tokens at **26.3 tok/s**;
- next turn after the tool result: 38 new prompt tokens, **0.74 s** (prefix cache);
- whole run: **40 s**.

Without prefix caching the second turn would pay the full 10K prefill again, so
never rewrite earlier turns (timestamps, tool-schema ordering) — any change above
the newest message throws the cache away.

## Cross-over from arc-engine

Two ideas from `arc-engine` are worth having on the llama.cpp path:

1. **Running-state checkpoints / prompt cache.** `arc-engine` snapshots the
   recurrent state so a compaction or session switch does not re-prefill.
   llama.cpp has the same machinery (`--cache-ram`, `--ctx-checkpoints`,
   `--checkpoint-min-step`); our serve script sets **16 GiB / 16 / 2048**.
   Verified A → B → A on two 9K prompts: 23 s, 21 s, then **0.4 s** with
   `cache_n=9028`.
2. **Grouped MoE prefill ("weight once") / IQ MMQ.** On this DG2 Vulkan path,
   MoE prefill tops out around **400–435 tok/s** at `-ub 2048` (IQ2_S). Same
   card, Qwen3-8B Q4_K_M Vulkan is **547 tok/s** prefill vs OpenVINO int4
   **4852 tok/s** (~9×). Root cause for our IQ2_S build: llama.cpp only puts
   IQ3_S/IQ4_* on the integer `mul_mmq` path; IQ1/IQ2 codebook experts stay on
   fp16 SIMT LUT decode — see
   [llama-vulkan-iq-prefill.md](llama-vulkan-iq-prefill.md). Grouped MoE and
   LUT-on-MMQ are both unported.

Not worth porting: the PLE `io_uring`/row-cache machinery (measured ~330 minor
page faults per token, ~0.3–0.7 ms of a 33 ms step, ~2%) and the Xe2 quant
layouts (SYCL-only).

## What is built

- `docker/llama-sycl.Dockerfile` — Ubuntu 26.04 + oneAPI 2026.2 + oneDNN 2026.1
  + oneMKL 2026.2 + `libigc2`/`libigdfcl2` + `intel-ocloc` + Mesa Vulkan
  (`mesa-vulkan-drivers`, `libvulkan-dev`, `glslc`, `spirv-headers`).
- `scripts/llama-build.sh` — clones llama.cpp master and builds a backend:
  `LLAMA_VULKAN=1` → `build-vk/` (default for serving),
  `LLAMA_AOT=dg2` → `build-dg2/` (SYCL AOT).
- `scripts/llama-serve.sh` — `llama-server` on 127.0.0.1:18081 plus the Go
  gateway on 127.0.0.1:18080. `--stop` stops both. Override host paths with
  `ARC_MODELS_DIR` / `LLAMA_BIN_DIR` (defaults point at a local lab layout).
- `gateway/` — Go OpenAI front door: stable model id, `max_tokens`
  normalisation, unbuffered SSE, `/health`, `/metrics`, warm-up, thinking fix-up.

## Image / build pitfalls (SYCL path)

1. `libze_intel_gpu.so.1` dlopens **`libigc.so.2` / `libigdfcl.so.2`**. The
   `libigc1`/`libigdfcl1` (IGC 1.x) packages are the wrong major version: every
   SYCL JIT build fails with `The program was built for 1 devices`. Install
   `libigc2` + `libigdfcl2`.
2. llama.cpp's SYCL backend requires oneDNN (`GGML_SYCL_DNN=ON`) and oneMKL, or
   CMake fails at `FindDNNL.cmake` / `FindMKL.cmake`.
3. The Vulkan backend needs `libvulkan-dev`, `glslc` **and** `spirv-headers`.

## Commands

```bash
LLAMA_VULKAN=1 scripts/llama-build.sh    # Vulkan build -> build-vk/
LLAMA_AOT=dg2  scripts/llama-build.sh    # SYCL AOT build -> build-dg2/
scripts/llama-serve.sh                   # llama-server + gateway (Vulkan)
ARC_BACKEND=sycl scripts/llama-serve.sh  # SYCL path
scripts/llama-serve.sh --stop
python3 scripts/test-serve.py --base http://127.0.0.1:18080/v1
python3 scripts/bench-serve.py --sweep 2000,8000
```

Vulkan exposes the iGPU first: the A770M is `Vulkan1`. `ARC_DEVICE` overrides it.

opencode2 uses the `arc` provider in `~/.config/opencode/opencode.jsonc`
(`http://127.0.0.1:18080/v1`, model `qwen4-35b-a3b`).

## Knobs

| Env | Default | Meaning |
|---|---|---|
| `ARC_BACKEND` | `vulkan` | `vulkan` or `sycl` |
| `ARC_DEVICE` | `Vulkan1` | `Vulkan1` is the A770M, `Vulkan0` the Iris Xe |
| `ARC_CTX` | `131072` | context window |
| `ARC_KV` | `q8_0` | KV cache type for K and V |
| `ARC_SPEC` | `ngram-simple` | `none`, `ngram-simple` (default), `draft-mtp`, comma-chained |
| `ARC_SPEC_N` | `8` | `--spec-draft-n-max`; 8 is the sweet spot on Vulkan |
| `ARC_UB` / `ARC_BATCH` | `2048` | prefill micro-batch / batch (serve default) |
| `ARC_POLL` | `50` | `--poll` level; 0/50/100 measured identical here |
| `ARC_DOCKER_ENV` | unset | extra `-e KEY=VAL` for the llama container, e.g. `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` |
| `ARC_SPEC_EXTRA` | unset | extra llama-server flags, e.g. `--spec-ngram-simple-min-hits 2` |
| `ARC_EFFORT` | `off` | `off`, `low`, `high`, `xhigh` (thinking mode) |
| `ARC_MODELS_DIR` | lab path | host directory mounted at `/models` |
| `LLAMA_BIN_DIR` | lab `build-vk/bin` | directory with `llama-server` |

## What did not help (measured, do not retry)

All on the A770M, IQ-MMQ build, 35B IQ2_S:

| change | result |
|---|---|
| KV `q4_0` instead of `q8_0` | PPL 4.909 vs 4.917 (f16 4.900) and +7% prefill at depth 8K (351 vs 327 t/s), decode unchanged — not worth the long-context risk |
| `-ub` 1536 / 2048 / 2560 at depth 8K | 327.6 / 327.9 / 328.0 t/s — flat |
| `GGML_VK_MMVQ_MAX_COLS=8` (coopmat2 cap 4) | no change at all: the routed experts use `MUL_MAT_ID`, which has no multi-column mat-vec path; the cap only affects dense `MUL_MAT` |
| `--poll` 0 / 50 / 100 | 64.6 / 65.2 / 64.9 t/s under n-gram spec — fence waiting is not the cost |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` / `ALLOW_GRAPHICS_QUEUE` / `DISABLE_ASYNC` | pp8192 543 / 543 / 535 vs 544, decode 28.1 / 27.7 / 28.2 vs 27.6 — noise |
| `-t` 1 / 6 / 12 / 20 | 29.95 / 30.89 / 30.85 / 30.89 t/s — GPU-bound |
| `rm_iq` 8 instead of 4 (IQ mat-vec rows/workgroup) | +4% on IQ2_XXS, −2% on IQ1_S, and `test-backend-ops MUL_MAT` hung on the next run — reverted as unsafe |
| `GGML_VK_DISABLE_FA_FLIP=1` | 30.70 vs 30.65 t/s at d0, 27.63 vs 27.41 at d8192 — noise at r=3 |
| `GGML_VK_DISABLE_FUSION=1` / `DISABLE_MULTI_ADD=1` | pp8192 531 / 542 vs 541 — no gain |
| `-fa auto` | identical to `-fa on` (329 / 27.6 at d8192) |
| KV `q4_0` at 128K, long rewrite task | 67.6 vs 66.3 t/s — the 94 t/s seen on a short copy task was a perfect-draft artifact (282/282 vs 263/277), not a KV effect |
| `--spec-type draft-mtp,ngram-simple` | requires KV `q4_0` to fit the MTP context at 128K; prose 30.7-33.6 vs 28.5 (MTP fills where n-gram has no match), copy task 91.4 vs 94.1 — mixed, and not worth the extra 1.2 GiB and the q4_0 KV risk |

The remaining decode gap (≈30 t/s ≈ 200 GFLOPS against a ~1 TOPS roofline at this
arithmetic intensity) is per-dispatch overhead on ~200 small MoE mat-vecs per
token, i.e. a kernel/fusion problem, not a flag.

### The IQ mat-vec is LDS-gather bound (measured, 2026-12-08)

Timing spike: replace `iq2xxs_grid[qs]` with a constant in
`mul_mat_vec_iq2_xxs.comp` (wrong results on purpose, timing only) on an 8B
IQ2_XXS model, `-p 8 -n 64`:

| build | tg64 |
|---|---|
| real gather | 38.40 t/s |
| gather removed | **65.05 t/s** (1.69×) |

On the 35B IQ2_S build (iq2_xxs is a minority of its tensors) the same spike
moves 30 → 31.3 t/s. So the shared-memory gather plus its unpack is ~40% of the
IQ decode cost, which matches ef777/a770-qwen-xe1 ("a table lookup per 2 weights
costs about as much as the rest of the matvec", SYCL, same card).

That is the ceiling for a kernel rewrite: grid in SLM as int8, activations
quantized to int8 per 32 values once per workgroup, dot via `dotPacked4x8EXT`.
It is the decode analog of the IQ-MMQ patch and the only remaining large win.

Decomposing the gap (same 8B IQ2_XXS model, `-p 8 -n 64`):

| variant | tg64 | what it shows |
|---|---|---|
| real gather | 38.40 | baseline |
| same-address (broadcast) gather | 49.95 | address divergence costs ~23% |
| two 4-byte arrays instead of one 8-byte array | 39.07 | bank conflicts are only ~2% |
| no gather at all | 65.05 | the load + unpack is the rest |

So the cost is the *number of distinct LDS transactions* per warp, not bank
conflicts — a layout fix cannot help, and only a restructured kernel (fewer
lookups per weight, int8/dp4a math) can move it. That is a multi-day change with
an upper bound of ~1.3-1.7x on the IQ share of decode, not a tuning knob.

## Operating rule: one slot, no parallel GPU work

The serving container is the only consumer of the A770M. With 128K context it
holds ~14 GiB of the 16 GiB card, so anything else on the GPU competes for VRAM:
a benchmark started beside the server runs slow, and a `test-backend-ops` run
once hung outright (that was enough to make an 8-rows-per-workgroup mat-vec
experiment look good and then time out).

Use `scripts/llama-bench.sh` for every measurement: it refuses to start when
another bench/test is running, stops the serve stack, runs `llama-bench`, and
restores the server (`--no-restore` to keep it down). One `--parallel 1` slot,
always; no background benches, no second model load, no SPEC runs in parallel.

**Never the iGPU.** The Iris Xe (ADL, `pci=0x46a6`, Vulkan0 / Level Zero device 0)
must not run inference: it is integrated, shares system memory, and has no XMX.
`scripts/llama-serve.sh` passes `--device Vulkan1`, `scripts/llama-bench.sh`
injects `-dev Vulkan1`, and the xe-serve fork refuses integrated devices
outright. Benchmarks that silently landed on Vulkan0 would be meaningless.

```bash
scripts/llama-bench.sh -- -m /models/qwen4-gsq/...gguf -dev Vulkan1 -ngl 99 \
  -ctk q8_0 -ctv q8_0 -ub 2048 -p 8192 -n 32 -r 1 -fa on
```

## Prior art checked (2026-12)

- **ggml-org/llama.cpp#34104** — IQ3_S/IQ3_XXS `LOAD_VEC_A=8` in `mul_mm` for
  non-coopmat2 devices. Applied locally: neutral here (our prefill runs through
  `mul_mmq`, and IQ3_S was already on that path), tests green, not carried.
- **#33170** — `topk_moe` register spilling fix. Neutral (decode 28.92 vs 28.76,
  within noise), not carried.
- **#33306** — enable Intel FA shaders on Mesa Xe1: only for *integrated* Xe1
  (Arc 130T etc.); the A770M is discrete and stays on the default FA path.
- **#32706** — enable coopmat on Intel Alchemist dGPU: **adopted**. Prefill
  +2.5% (pp512) and +1.6% (pp8192) in a same-binary `GGML_VK_DISABLE_COOPMAT`
  A/B, decode unchanged, 10.1k agent prompt 21.2 → 20.8 s. See
  `llama-vulkan-coop-alchemist.md`.
- **#33745** — fused MoE expert kernels (gate+up, down+expert sum): rejected.
  Author measures +5–10% on an RTX 5090, but here tg32 is unchanged
  (30.41–30.60) and prose decode drops ~2% (29.07 vs 29.6–30.0): the DG2
  decode is weight-bandwidth bound, not launch bound. The PR is also unmerged
  and conflicting, and enabling it changes greedy output (different summation
  order) on untested IQ types.
- **#33923** — pinned host buffers per device: neutral (pp8192 556–559 vs
  552–554, agent turn identical), because the host-imported PLE table is read
  over PCIe either way.
- **#30641** — q8/q4 KV on the Xe FA kernel: not applicable, the quantized KV
  decode path is gated to `INTEL_XE2`; the A770M is Xe1.
- **#33076** — clamp the matmul tile to medium on Intel Xe2 under ANV: not
  applicable, Xe2 only.
- **#25666** — AMD disables MMVQ for speculative steps; not applicable (Intel).
- **issue #30240** — on DG2 the mat-vec-id kernel beats the matrix kernel up to
  ~128-256 rows, but our verification batches are 9-17 tokens and raising the
  dispatcher threshold to 16 changed nothing, so the MoE path is not the limiter.
- **ef777/a770-qwen-xe1** (SYCL, same card) — the i-quant mat-vec is SLM-gather
  bound: "a table lookup per 2 weights costs about as much as the rest of the
  matvec"; their fix is an int8/dp4a kernel with per-workgroup activation
  quantization, ~3x on IQ2. Everything else they tried (replicated tables,
  global instead of SLM, register lookup) was neutral or slower. That is the
  shape of the remaining Vulkan work.

## Known limits

- The 20B n-gram table stays in host RAM (`CPU_Mapped`), as designed.
- 128K with q8_0 KV fits with one slot; four slots do not.
- Switching the A770M from the `i915` kernel driver to `xe` may help further;
  it needs a reboot and `i915.force_probe=!56a0 xe.force_probe=56a0`. Not done.
