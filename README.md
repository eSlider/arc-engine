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
IQ or XeBit weights, and a native `--serve` that can resume a session without
prefilling it again.

Latest release: **[v0.38.4](https://github.com/eSlider/arc-engine/releases/tag/v0.38.4)**
(AOT G21; tag `b297887`). Public `main` `b297887` carries the same runtime.

## Context capacity and VRAM (2× Arc B580 12 GB)

Qwen4-35B-A3B natively supports `max_position_embeddings = 1,048,576` with
default RoPE and no YaRN. VRAM is the practical ceiling: the measured engine
slope is **~14.0 KiB/token**, and the practical wall across the two main cards
is **~21.99 GiB** (measured at 262144, `q8_0`, XeBit3; production uses
`B70_MEM_RESERVE_MB=64`, with 58 MiB/card free at 262144). The vision encoder runs on a third card
(`--vision-card 2` / host DRM node `card3`) and does not reduce the main-graph
ceiling; the old card-0 layout that reduced context to 81920 is no longer
current.

| Context | KV + speculation | Main settings | VRAM / fit on 2×12 GB | Status |
|---:|---|---|---|---|
| **262144** | `q8_0`, MTP4 adaptive | production profile; optional vision on card3 | **~21.99 GiB — fits** (58 MiB/card free) | production default |
| **393216** | `q8_0`, MTP0 | `B70_QSA_SCORE_CHUNK=65536`, F16 indexer pool (`B70_IDX_POOL_FP8=0`); vision on card3; opt-in `B70_QSA_FAST=1` | **~21.8 GiB — fits**; 296,923-token needle **3/3**, prefill **3621 tok/s** (#80), decode **106.1 tok/s** with fast flags (#88) | measured, supported opt-in |
| **524288** | `q4v` rev1 (K `q8_0` + V block-32 4-bit, FWHT-256 rotation + 4 exact BF16 sinks), MTP0 | `B70_QSA_SCORE_CHUNK=65536`, `B70_IDX_POOL_FP8=1`, `B70_QSA_IDX_XMX=1`, `B70_MEM_RESERVE_MB=64`; opt-in `B70_QSA_FAST=1`, `B70_QSA_IDX_TP_SPLIT=1` (+ optional `B70_QSA_IDX_TP_P2P=1`) | **21.76 GiB static** (272–278 MiB/card free); paged KV **18.01 GiB**; 412,485-token needle **3/3**, prefill **3426 tok/s** (~118 s), decode **97.3 tok/s** with fast flags (79.1 tok/s baseline); vision on card3 works | supported opt-in / experimental — lossy V; 4K PPL gate passes, long-tier 256-row upper95 > +1% |
| **1048576** | exact `q8_0` does not fit | native model max; ~32.55 GiB today; stretch needs 4-bit K (rotated/manifold; plain `q4_0` K rejected by upstream quality data) + tail MoE offload (~5% experts, ~0.65 GiB) + MTP0 + chunked/fp8 pool (~22.15 GiB) | does not fit — no exact `q8_0` 1M profile | stretch / deferred, not supported today |

`--kv` accepts `f16`, `q8_0`, and the opt-in `q4v` (alias `k8v4`, K `q8_0` +
V block-32 4-bit, `qwen4exp` only); `--kv q4` / `q4_0` (4-bit K) are still
rejected. q4v revision 1 adds V FWHT-256 rotation and four exact BF16 attention
sinks for positions 0..3; old q4v snapshots fail closed (tag 3), while
`q8_0`/`f16` are unchanged. The 512K row is supported opt-in/experimental and
lossy on V: the 4K cached-position PPL/KL gate passes, and mean KL improves
over old q4v at every tier, but the 256-row 60K/190K upper95 bound is still
above +1%, so q4v stays experimental. The production default stays
`262144 / q8_0 / MTP4`.

Measured MTP4 max static context (reserve 64, 2×B580): `q4v` **401,408**
tokens (22.50 GiB, ~5 MiB/card free) and `q8_0` **294,912** tokens (22.46 GiB,
~5 MiB/card free); both are too thin for production, so 262,144 stays the MTP4
production profile. MTP1 q4v reaches 409,600; reduced-state MTP4
(`B70_TP_LOCAL_MTP=0 B70_MTP_SHORTLIST=0`) reaches 458,752. Paged KV starts at
401,408/524,288 in startup probes only; full-fill was not verified. The 1M row
remains a stretch/roadmap target (4-bit K and MoE tail offload are not
implemented). Without `--vision`, the text path is identical
(no 3D M-RoPE buffers, the `--slots 1` restriction is lifted, and serve image
commands fail with `@@ERR no_vision`); 512K remains the largest practical
context with margin on 2×12 GB. Details and budget math:
[docs/ctx-memory.md](docs/ctx-memory.md).

### Indexer pool, chunked scores and prefill

- **F16 vs E4M3 indexer pool.** `B70_IDX_POOL_FP8=0` (default) keeps the F16
  pool. `B70_IDX_POOL_FP8=1` stores each block as 128 E4M3 codes + one `f16`
  row scale (130 B instead of 256 B): **0.34 → 0.17 GiB/rank at 512K** and
  **0.69 → 0.35 GiB/rank at 1M**. It is lossy (3 mantissa bits) and gates on
  prefill-logit KL vs F16 ≤ 0.02, needle 60K/190K not below F16, and decode
  within −2 %. Picture chunks work with either pool format.
- **C-RHT-2b pool (opt-in, default off).** `B70_QSA_INDEX=crht2b` stores each
  pooled indexer key group as 32 B 2-bit Lloyd-Max codes + 2 B FP16 RMS
  (34 B vs 130 B E4M3 / 256 B F16; 3.82x / 7.53x smaller). Queries stay
  asymmetric INT8 with the per-head bias path; top-k selection is exact over the
  approximate scores. It is lossy 2-bit key quantization, currently requires
  128-dim / 4-head / kpool 4 (no vision/M-RoPE/DDTree), and carries codec tag
  `2` in base snapshots/checkpoints (older F16/E4M3 snapshots stay valid, cross
  codec restore fails closed). Host snapshot evaluation shows lower Gaussian
  rank1 than E4M3, so it stays opt-in and is not default; see
  [docs/ctx-memory.md](docs/ctx-memory.md) for the measured parity/recall gate.
- **XMX score path.** Without `B70_QSA_IDX_XMX=1`, the E4M3 score path falls
  back to the scalar kernel and cost **~2.4–2.7× prefill** at 262K. With the
  XMX path the E4M3 prefill cost returns to F16 parity:

  | workload | `fp8=0` F16 | `fp8=1` scalar (legacy) | `fp8=1` XMX |
  |---|---:|---:|---:|
  | 262K NIAH prefill (239,841 tok) | 84.9 s | 207.4 s | **85.1 s** |
  | 153K prefill (153,549 tok) | 52.9 s | 103.2 s | **53.1 s** |
  | 153K decode (128 tok) | 83.3 tok/s | 81.1 tok/s | 81.1 tok/s |

  All three arms had exact needle recall 1/1; decode keeps the scalar E4M3
  path.
- **Chunked scores.** `B70_QSA_SCORE_CHUNK=<blocks>` walks the score matrix
  in block-column chunks and merges candidates; selection is identical, not
  approximate. It saves 0.25 → 0.13 GiB/rank at 512K and 0.50 → 0.13 GiB/rank
  at 1M. Oversized prefill scan/chunk combinations fail closed at graph init or
  launch with a clear `ctx`/`rows`/`scan_w` error.
- **Vision on card3.** The encoder, scratch, slab and ViT ops move off the
  main cards with `--vision-card` (engine index `0,1,2`, host DRM node
  `card3`/`renderD131`, or PCI BDF). Picture rows cross via host memory, so
  the main-graph context budget is unchanged.

### Opt-in fast decode and prefill paths (2026-12-18)

- **`B70_QSA_FAST=1`** — tiled QSA decode/verify attention plus a
  register-resident radix top-512 selector. Dense rows are capped at 131,072
  tokens; sparse rows work up to 524,288 tokens, with legacy fallback beyond
  and for dense q4v/DDTree. Bit-identical (0-ULP GPU parity, md5-identical on
  production-profile 4K/60K cells): +4.1% 4K / +10.9% 60K adaptive decode
  (#82), sparse q4v attention included (#88).
- **`B70_QSA_IDX_TP_SPLIT=1`** — for M=1 non-tree long-context chunked
  indexer, splits score/top-k work across TP ranks and exchanges exact
  candidate slices; the unchanged merge is bit-exact. **`B70_QSA_IDX_TP_P2P=1`**
  (requires the split flag and `B70_TP_P2P=1`) exchanges the 24 KiB/rank
  candidate stage over peer VRAM instead of host staging. Together with
  `B70_QSA_FAST=1` at 412,485 tokens: decode 79.05 -> 97.32 tok/s (+23.1%)
  (#88); the P2P exchange adds a further ~+1.2-1.6% (#92), with prefill parity,
  facts 3/3 and md5 identical.
- **Bit-exact prefill top-k + TP QSA row sharding** — prefill chunk top-k uses
  the per-subgroup 8-bit radix kernel and rows are split across TP ranks with a
  bounded host staging buffer (#80): 412,485-token prefill 2679 -> 3489 tok/s
  (154.0 -> 118.2 s) and 393K q8_0 prefill +14.2%.
- **`B70_GDN_FUSED=1`** — single-launch fused GDN decode/verify step, 0-ULP
  (494/494 GPU cases), about 30 fewer launches/step, +0.4-1.3% decode (#76).
  **`B70_PLE_ASYNC_TP=1`** — deferred Layer-0 TP PLE staging, md5-identical,
  +0.4-1.1% decode (#86). Both are default off.

## Model formats

| input | flag | notes |
|---|---|---|
| GGUF (IQ1–IQ3, Q4–Q6, Q8_0) | `--model file.gguf` | GSQ IQ3_S is the reference checkpoint; Qwen4-35B also needs `--ple <shard2.gguf>` |
| safetensors, XeBit `xebit_qwen4/1` | `--model <dir>` | 4-bit tier works as-is; 3-bit tier via `B70_XEBIT3=1` (native DPAS kernels), `B70_XEBIT3_EXPAND=1` keeps the old 4-bit expansion; PLE sidecar `ngram_int8_row128.bin` in the directory or `--ple` |

On 2× B580, XeBit3 is the production checkpoint: **262144 `q8_0` MTP4 fits at
21.99 GiB**, greedy decode is **190.2 tok/s** and prefill is **4,835 / 4,197
tok/s** at 3,926 / 58,191 tokens ([#64](https://github.com/eSlider/arc-engine/issues/64)).
Opt-in `B70_QSA_FAST=1` adds +4.1% 4K / +10.9% 60K adaptive decode with
identical output (#82). Greedy output from the native 3-bit path is
byte-identical to the 4-bit expansion. Details: [docs/ctx-memory.md](docs/ctx-memory.md) and
[docs/decode-verify-xmx.md](docs/decode-verify-xmx.md).

## What you get

| You want | You get |
|---|---|
| Qwen4-35B on 2× B580, production profile (XeBit3, 262K, `q8_0`, MTP4 adaptive) | **190.2 tok/s** greedy decode (192 tok); prefill **4,835 / 4,197 tok/s** at 3,926 / 58,191 tok (#64); opt-in `B70_QSA_FAST=1` measured **+4.1% 4K / +10.9% 60K** adaptive decode with identical md5 (#82) |
| Sampled coding-agent workload (512 tok, T=1.0, top-p 0.95, top-k 20) | MTP4 adaptive **184.0 tok/s** coding / **171.5 tok/s** natural; DFlash2-v1/v2 ~193 coding / ~144 natural, opt-in only |
| Long context on 2×12 GB | 393,216 `q8_0` MTP0 with chunked scores: ~21.8 GiB; 296,923-token needle prefill **3621 tok/s**, decode **106.1 tok/s** with opt-in fast flags (#80/#88). Opt-in 524,288 `q4v` rev1 MTP0: 21.76 GiB static; 412,485-token needle **3/3**, prefill **3426 tok/s** (~118 s), decode **97.3 tok/s** with `B70_QSA_FAST=1 B70_QSA_IDX_TP_SPLIT=1` (79.1 tok/s baseline); experimental — lossy V, long-tier quality gate open (#88/#90) |
| Warm prefix restore | **119 ms** / **286 ms** / **589 ms** TTFT (restore + suffix) for 4K / 60K / 190K q4v base snapshots vs **3.2 s / 48.5 s / 158.4 s** cold (#90); AEB1 preload overlaps model construct (`--base-dir`), md5 parity; earlier prod-profile warm TTFT **57 ms** vs **1,653 ms** cold (#64) |
| Compaction without paying prefill again | `--serve` checkpoints (`--ckpt-slots`/`--ckpt-budget-mb`) and opt-in prefix base snapshots (`--base-slots`/`--base-budget-mb`, AEB1 NVMe tier, `--base-pin` pinned system bases, `--base-dir` background preload) |

Earlier 2026-12-06 / 12-07 numbers measured on the legacy AOT `v0.9.0` binary
(`55.3 MiB`, 17× `intel_gpu_bmg_g21`; e.g. `UD-IQ4_XS` 4K MTP1 147.3 tok/s,
GSQ `IQ3_S` DFlash2 Go/prose 84.5 / 101.9 tok/s, ~18K agent 50–75 tok/s) are
kept in [docs/benches.md](docs/benches.md) as the historical baseline, not
current claims. Full current tables are in [docs/benches.md](docs/benches.md).

Arc A770M (DG2) is a different GPU. These Xe2 kernels do not run there. The
working path is llama.cpp Vulkan: **26–31 tok/s** decode, **400–435 tok/s**
prefill on Qwen4 `IQ2_S` at 128K. See
[docs/llama-sycl-dg2.md](docs/llama-sycl-dg2.md).

## How it works

- **AOT for G21.** Releases ship kernels already compiled for
  `intel_gpu_bmg_g21`. No oneAPI is required to run the binary or the container.
- **Two model inputs.** Standard GGUF with in-process tokenizer, or native
  XeBit `/ safetensors` (`xebit_qwen4/1`) with 4-bit and native 3-bit tiers.
  KV is `f16`, `q8_0`, or opt-in `q4v` (Qwen4 only; rev1 K `q8_0` + V
  block-32 4-bit with FWHT-256 rotation and exact BF16 attention sinks). IQ1 through IQ4 load; grouped MoE prefill reads each
  expert's weights once per batch and an `IQ4_XS` dense path shares the XMX
  GEMM family with `Q4_K` (E31: 1093 tok/s at 11.5K, 1050 at 30K, 848 at 185K;
  exact medians in [docs/benches.md](docs/benches.md)).
- **Quality modes.** `--mode lossless` (default) uses `f16` KV and exact FP32
  TP allreduce on both decode and prefill (`B70_TP_PREFILL_Q16` forced `0`), with
  identical greedy output for base, MTP and DFlash-2. `balanced` switches to
  `q8_0` KV + Q16_64 prefill allreduce; `speed` adds MoE pruning, relaxed
  acceptance and Q12_64 prefill allreduce. Exact contract, scope and env
  precedence: [docs/quality-modes.md](docs/quality-modes.md).
- **Two cards.** `--cards 0,1` splits the model. Four cards work the same way.
- **Speculation when it pays.** `--mtp 0` is the CLI default; MTP is enabled
  with `--mtp N` (production uses `--mtp 4 --mtp-adaptive`). On the early
  Dec-6 natural-English benchmark `--mtp 1` was the best depth
  (legacy baseline, see benches). DFlash2 (`--dflash`, `--spec 2..7`) is
  optional and mutually exclusive with MTP. Draft depth adapts; the default
  EWMA beat the windowed alternative on long answers, so it stays the default.
- **Refreshable MTP head.** `--mtp-head <donor.gguf>` loads a compatible
  `blk.<N>.*` MTP layer from a head-only donor GGUF for Qwen4 GGUF targets
  without modifying the target file on disk. Donor tensor names, shapes and
  types are validated fail-closed before upload; the flag is opt-in, requires
  `--slots 1` with MTP enabled, and is mutually exclusive with
  `--dflash`/`--xedraft`. See [docs/mtp-head.md](docs/mtp-head.md) for the
  2026-12-07 Qwen MTP drafter refresh workflow.
  Marginal per-slot depth (`B70_DF2_MARGINAL=1`, `B70_DF2_MARGINAL_MIN=0.50`)
  is opt-in: it cuts depth on prose (+7.5% lossless, +2% q8_0) but gains only
  ~4.5% on `nat`, below the 5% default gate.
- **Serve responsiveness (opt-in).** Legacy `--serve` clients are unchanged;
  clients that opt in with `X 1` (advertised as `@@CAP ... cancel=1
  progress=1`) get cooperative cancellation (`A`) between prefill chunks and
  decode steps and rate-limited committed-prefill progress (`@@PROG prefill
  committed=... total=... elapsed_ms=...`), with full partial-state reset and
  freshness parity after `@@ABORTED`. Protocol, abort-latency bounds and
  limitations: [docs/serve-cancel-progress.md](docs/serve-cancel-progress.md).
- **Serve with memory.** `--serve` keeps Qwen4 running state in host RAM
  (`--ckpt-slots`, `--ckpt-budget-mb`). A session switch restores the state
  instead of replaying the prompt. Opt-in system-prefix bases
  (`--base-slots N --base-budget-mb M`, default 0/off; protocol `BS`/`BL`/`BU`,
  plus `BP`/`BR` for the opt-in AEB1 NVMe tier) snapshot
  KV+indexer+running state of the leading system block so A→B→A restores
  without a cold prefill and survives a restart from an AEB1 file
  (header/fingerprint CRC32C, atomic write, O_DIRECT/fallback read).
  Optional `--base-pin N` pins up to N system bases against LRU (pinned
  entries count toward the slot/byte budget); `--base-dir <dir>` preloads
  valid AEB1 files in the background while the model constructs, so the
  first `BR` after a restart promotes an already-validated snapshot without
  repeated disk I/O or CRC32C (default off; corrupt/changed files fail
  closed).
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
  `mmproj-F16.gguf`) attaches the native Qwen4 ViT (~1 GiB VRAM + 256 MiB
  slab) and 3D M-RoPE for picture rows. By default it runs on the first main
  card; `--vision-card` (engine index `0,1,2`, host DRM node `card3`/
  `renderD131`, or PCI BDF `0d:00.0`) moves the encoder, scratch, slab and ViT
  ops to another card while the Qwen4 graph stays on `--cards 0,1`; picture
  rows cross via host memory. Use `--vision-card 2`/`card3` for long contexts
  so the encoder does not take main-card KV budget. `--vision` runs one
  sequence (`--slots 1`). In `--serve`, `I <key> <w> <h> <rgb file>` encodes
  an 8-bit RGB picture and answers `@@IMG <key> <rows> <first id> <seconds>`;
  the prompt uses the contiguous ids `first .. first + rows - 1` between
  `<|vision_start|>` and `<|vision_end|>`. Without `--vision`, text-only
  prompts take the unchanged path and image commands answer
  `@@ERR no_vision`. Picture chunks pool indexer keys with 3D M-RoPE in
  both F16 and E4M3 (`B70_IDX_POOL_FP8`) pool modes. Picture cache key reuse,
  refresh, eviction and cached-vs-cold invariants are documented in
  [docs/vision-picture-cache.md](docs/vision-picture-cache.md). Cold-image
  encode latency and the opt-in ViT weight prepack audit (clean negative,
  defaults unchanged) are in
  [docs/vision-vit-prepack.md](docs/vision-vit-prepack.md).

```mermaid
graph LR
    GGUF["GGUF<br/>Qwen4 · IQ1–4 · Gemma · Llama"] --> ENG["b70_engine<br/>C++20 / SYCL"]
    XEBIT["XeBit safetensors<br/>xebit_qwen4/1 · 4-bit / 3-bit"] --> ENG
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
  ghcr.io/eslider/arc-engine:v0.38.4
```

No model in `/models` downloads Qwen2.5-3B Q4_K_M (GGUF). Point
`ARC_ENGINE_MODEL` at your own GGUF or XeBit safetensors directory.

### Docker Compose and automatic model download

`docker compose up` starts the **optimal 2× Arc B580 Qwen4 profile** from the
annotated [`docker-compose.yml`](docker-compose.yml): XeBit3, 262144 context,
`q8_0`, balanced, MTP4 adaptive, checkpoints/base snapshots and the fast
opt-in runtime flags. On first run it automatically downloads
`SergiioB/Qwen4-35B-A3B-XeBit3` (Apache-2.0; ~39 GB including
`ngram_int8_row128.bin` PLE) into `./models/Qwen4-35B-A3B-XeBit3` via the
generic Hugging Face repo download path (`ARC_ENGINE_HF_REPO`: HF API file list,
atomic per-file `.part` download/resume, existing non-empty files skipped). It
needs network access and ~40 GB free disk space; set `ARC_ENGINE_HF_REPO=`
(empty) to disable downloads and provide the model directory manually.

Every compose key and env var is annotated with what it does, allowed values
and what to change. Override single-card/small-model use from the shell or
`.env`, e.g. `ARC_ENGINE_CARDS=0 ARC_ENGINE_CTX=4096 ARC_ENGINE_HF_REPO=
ARC_ENGINE_MODEL=/models/your.gguf docker compose up` (generic single-file GGUF
auto-download uses `ARC_ENGINE_MODEL_URL`; default Qwen2.5-3B-Instruct Q4_K_M).
The public image runs `b70_engine --serve` (the stdio engine protocol); an
OpenAI-compatible HTTP front such as `arc-engine-serve` is separate.

Or install the release binary and serve:

```bash
curl -fsSL https://raw.githubusercontent.com/eSlider/arc-engine/main/scripts/install-run.sh | bash
```

Two-card Qwen4 on the production profile (XeBit3, 262144, `q8_0`, MTP4
adaptive):

```bash
B70_XEBIT3=1 b70_engine \
  --model /path/Qwen4-35B-A3B-XeBit3 \
  --cards 0,1 --ctx 262144 --mode balanced --mtp 4 --mtp-adaptive \
  --prompt "Explain what a GPU is in one paragraph."
```

Two-card Qwen4 from GGUF (the earlier `UD-IQ4_XS` + PLE layout, 4K):

```bash
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

| Env | Default | Meaning |
|-----|---------|---------|
| `ARC_ENGINE_MODEL` | auto-download GGUF | path to `.gguf` or XeBit safetensors directory |
| `ARC_ENGINE_MODEL_URL` | Qwen2.5-3B Q4_K_M | GGUF URL used only when a single-file model is missing |
| `ARC_ENGINE_HF_REPO` | empty | Hugging Face repo id auto-downloaded into `ARC_ENGINE_MODEL` when files are missing (e.g. `SergiioB/Qwen4-35B-A3B-XeBit3`) |
| `ARC_ENGINE_CARDS` | `0` | `0` or `0,1` (or `0,1,2,3`) |
| `ARC_ENGINE_CTX` | `4096` | context |
| `ARC_ENGINE_KV` | `q8_0` | `f16`, `q8_0`, or opt-in `q4v` (Qwen4 only) |
| `ARC_ENGINE_EXTRA` | empty | extra args, e.g. `--mtp 4 --mtp-adaptive --ckpt-slots 4` |
| `ARC_ENGINE_PLE` / `ARC_ENGINE_PLE_URL` | empty | optional PLE sidecar path and download URL; `--ple` is appended automatically when configured |

Build from source needs oneAPI 2026.2 and the pinned `ocloc` / `libigc2`.
That is [CONTRIBUTING.md](CONTRIBUTING.md). `--spirv` is a dev JIT path and is
not what the releases ship.

## Models

Model files (`*.gguf`, `*.safetensors`) are gitignored.

- **Qwen4-35B-A3B GGUF** plus a PLE ngram (`--ple`). `UD-IQ4_XS` (~20.5 GB)
  wants two cards. `GSQ IQ3_S` is the long-context quant (64K–262K). `IQ2_XXS`
  can sit on one card.
- **Qwen4-35B-A3B XeBit safetensors** (`xebit_qwen4/1` directory, 4-bit as-is,
  3-bit with `B70_XEBIT3=1`). The PLE sidecar (`ngram_int8_row128.bin` or
  `ngram_lm4_row128.bin`) lives in the directory or is passed with `--ple`.
- Optional MTP draft or a DFlash2 drafter directory (`--dflash`). For Qwen4
  GGUF targets, `--mtp-head <donor.gguf>` can replace the target's
  `blk.<N>.*` MTP layer with a compatible head-only donor GGUF (for example
  the Qwen MTP drafter refresh of 2026-12-07) without touching the target
  file; validation is fail-closed. See [docs/mtp-head.md](docs/mtp-head.md).
- Smaller models (Qwen, Gemma, Llama, Phi) fit a single B580.

## What's inside

| Path | Role |
|------|------|
| `b70-engine/` | the engine, CLI, Qwen4 graph, DFlash2 |
| `shared/` | SYCL kernels, GGUF, safetensors/XeBit loader, IQ, checkpoints, control vectors |
| `scripts/` | build, package, install, AOT check |
| `docker/` | GHCR image, compose, DG2 helper images |
| `gateway/` | Go OpenAI-compatible front door (loopback) |
| `tools/` | Go spill gate, invariance matrix, serve determinism, JSON-schema gate, Zebin extractor |
| `docs/` | context/VRAM, benches, quality modes, sampling, vision cache, determinism, DG2 |

## Docs

[context & VRAM](docs/ctx-memory.md) ·
[benches](docs/benches.md) ·
[quality modes](docs/quality-modes.md) ·
[sampling penalties](docs/sampling-penalties.md) ·
[vision picture cache](docs/vision-picture-cache.md) ·
[QSA decode pipeline](docs/qsa-decode-pipeline.md) ·
[GDN fusion](docs/gdn-fusion.md) ·
[MTP dead-work flags](docs/mtp-deadwork.md) ·
[MTP donor head](docs/mtp-head.md) ·
[serve warm-state determinism](docs/warm-state-determinism.md) ·
[serve cancel/progress](docs/serve-cancel-progress.md) ·
[speculative stop/base boundaries](docs/spec-boundaries.md) ·
[device ISA audit](docs/device-isa-audit.md) ·
[decode/verify XMX](docs/decode-verify-xmx.md) ·
[launch overhead](docs/launch-overhead.md) ·
[async TP PLE](docs/async-ple.md) ·
[DG2 / A770M](docs/llama-sycl-dg2.md) ·
[perf summary](docs/llama-perf-summary.md) ·
[IQ-MMQ patch](docs/llama-vulkan-iq-mmq-patch.md) ·
[coopmat patch](docs/llama-vulkan-coop-alchemist.md) ·
[xe-serve review](docs/xe-serve-review.md) ·
[control vectors](docs/control-vector.md) ·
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

See [NOTICE](NOTICE) for the full third-party notices, license links and the
list of model checkpoints evaluated in benchmarks.


## License

[MIT](LICENSE). Copyright (c) 2026 Andriy Oblivantsev.

`LICENSE` covers this project's own code and documentation. Vendored and
adapted third-party code remains under its upstream licenses; see
[NOTICE](NOTICE).
