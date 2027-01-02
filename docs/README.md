---
type: reference
status: current
subject: engine
related:
  - README.md
---

# Documentation index

Reference material for `arc-engine`. Start with
[performance.md](performance.md) for the current scorecard and
[benches.md](benches.md) for the full chronological measurement log.

## Performance and capacity

- [performance.md](performance.md) — best verified results, live `--serve`
  session peaks, session switching/cache, long-context summary, opt-in changes.
- [benches.md](benches.md) — complete benchmark history, per-feature A/Bs,
  parity gates and rejection records.
- [ctx-memory.md](ctx-memory.md) — context/VRAM budget math, indexer pool
  formats, chunked scores, `q4v`, 512K profile, MTP limits and the 1M stretch.
- [quality-modes.md](quality-modes.md) — `lossless` / `balanced` / `speed`
  contract, KV selection and arithmetic-invariance rules.

## Serving, sessions and memory

- [serve-cancel-progress.md](serve-cancel-progress.md) — opt-in cooperative
  cancellation and committed-prefill progress protocol.
- [serve-delta-snapshots.md](serve-delta-snapshots.md) — opt-in delta-edge
  snapshots (`DS`/`DL`/`DU`/`DP`/`DR`, `base_edges=1`): base+tail tree
  protocol, AEB1 v2 delta container and fail-closed restore contract.
- [warm-state-determinism.md](warm-state-determinism.md) — serve warm-state
  reset/restore invariants.
- [spec-boundaries.md](spec-boundaries.md) — speculative stop/EOS commit and
  prefix-base boundaries.
- [sampling-penalties.md](sampling-penalties.md) — temperature/top-k/top-p,
  deterministic sampling, opt-in penalties and top-k fast path.
- [control-vector.md](control-vector.md) — control-vector support.
- [mtp-head.md](mtp-head.md) — donor GGUF MTP head refresh (`--mtp-head`).
- [vision-picture-cache.md](vision-picture-cache.md) — Qwen4 vision picture
  cache keying, eviction and refresh invariants.
- [vision-vit-prepack.md](vision-vit-prepack.md) — vision encoder audit and
  negative ViT prepack result.
- [vision-residency.md](vision-residency.md) — opt-in `--vision-residency ram`:
  ViT weights in host RAM, group-staged VRAM arena, planner and A/B results.

## Kernels and optimization notes

- [qsa-decode-pipeline.md](qsa-decode-pipeline.md) — QSA decode/verify fast
  path, radix top-k, long sparse attention and TP index split.
- [qsa-virtual-pages.md](qsa-virtual-pages.md) — offline recall/scan gate for
  training-free virtual-page QSA indexer grouping (no-go).
- [qsa-dosa-plusplus-feasibility.md](qsa-dosa-plusplus-feasibility.md) —
  host-only feasibility probe of DoSA++ query folding/shared rerank for Qwen4
  QSA (no-go).
- [gdn-fusion.md](gdn-fusion.md) — fused single-launch GDN decode/verify.
- [async-ple.md](async-ple.md) — async TP PLE staging.
- [mtp-deadwork.md](mtp-deadwork.md) — MTP dead-work skips.
- [mtp-depth-audit.md](mtp-depth-audit.md) — adaptive vs fixed MTP depth.
- [mtp-prefill-audit.md](mtp-prefill-audit.md) — MTP-layer prefill overhead.
- [decode-verify-xmx.md](decode-verify-xmx.md) — decode/verify XMX kernels.
- [decode-moe-exact.md](decode-moe-exact.md) — exact decode MoE work.
- [decode-moe-verify-rowreuse.md](decode-moe-verify-rowreuse.md) — rejected
  verify-row duplicate-expert reuse audit.
- [moe-prefetch.md](moe-prefetch.md) — MoE prefetch notes.
- [moe-w3a8-prefill.md](moe-w3a8-prefill.md) — W3A8 prefill MoE kernel.
- [hc-chain.md](hc-chain.md) — HC chain notes.
- [wide-sparse-qsa.md](wide-sparse-qsa.md) — wide-batch sparse QSA feasibility
  audit.
- [wide-chunk-prefill.md](wide-chunk-prefill.md) — opt-in slot-aware dense
  wide chunked prefill (#127): contract, parity gate and follow-up.
- [wide-prefix-snapshot.md](wide-prefix-snapshot.md) — opt-in per-slot dense
  wide prefix snapshot/restore (#129): contract, parity gate and measurements.
- [launch-overhead.md](launch-overhead.md) — launch-overhead measurements.
- [device-isa-audit.md](device-isa-audit.md) — device ISA audit.

## DG2 / A770M and llama.cpp notes

- [llama-sycl-dg2.md](llama-sycl-dg2.md) — Arc A770M (DG2) llama.cpp Vulkan
  path.
- [llama-perf-summary.md](llama-perf-summary.md) — DG2 performance summary.
- [llama-vulkan-coop-alchemist.md](llama-vulkan-coop-alchemist.md) — coopmat
  Alchemist notes; patch in `patches/`.
- [llama-vulkan-iq-mmq-patch.md](llama-vulkan-iq-mmq-patch.md) — IQ-MMQ patch
  notes.
- [llama-vulkan-iq-prefill.md](llama-vulkan-iq-prefill.md) — DG2 IQ prefill
  notes.
- [dg2-engine-port-notes.md](dg2-engine-port-notes.md) — DG2 engine port notes.
- [xe-serve-review.md](xe-serve-review.md) — xe-serve review.

## Repository guides

- [README.md](../README.md) — overview, best results, quick start.
- [CONTRIBUTING.md](../CONTRIBUTING.md) — build, CI, release and public-repo
  hygiene.
- [UPSTREAM.md](../UPSTREAM.md) — upstream pin and local patches.
- [NOTICE](../NOTICE) — third-party notices.
