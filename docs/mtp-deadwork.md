# MTP dead-work skips (`B70_MTP_SHARE_QSA_INDEX`, `B70_SKIP_DEAD_ARGMAX`, `B70_SKIP_SPLIT_INJECT`)

Status: two flags default on (preserving public `main` `6473e01` behaviour),
dead sampling argmax opt-in default off. Audited and measured on 2x Arc B580
(Qwen4-35B-A3B XeBit3, TP=2, 262144 `q8_0` balanced, MTP4 adaptive/fixed),
AOT G21.

These are the lossless Wave-16L dead-work skips for the Qwen4 MTP draft/target
path. Defaults preserve existing `main` behaviour (`=0` rolls back to the
legacy path); the new dead-argmax skip is opt-in off. No production config,
unit or `dist/` artifacts are changed.

## Audit and flags

| flag | default | scope | what is skipped | invariants |
|---|---|---|---|---|
| `B70_MTP_SHARE_QSA_INDEX` | **on** | MTP draft steps `j >= 1`, `M == 1`, non-tree | draft layer-40 QSA index query projection, norm, RoPE, score and top-k | draft `idx_k_proj`, `store_k_raw` and block pooling still run every draft; record is cleared at the entry of every `run_qsa_block_rank`, on `reset()`, checkpoint restore and base restore; trunk layers never pass a draft index and always run exact top-k; a changed visible complete-block count forces a fresh selection; target verifies every draft |
| `B70_SKIP_DEAD_ARGMAX` | off | sampled target verify and sampled `forward_chunk` rows | full-vocab batched greedy argmax kernel and its D2H | rank-uniform condition: sampling request overwrites ids, no `out_best_vals`, no draft-logit gather, no JSON mask; same `q.wait_and_throw()` and TP barrier arrive as the argmax D2H path; missing draft-value consumers keep the `-1e38f` sentinel; greedy path unchanged |
| `B70_SKIP_SPLIT_INJECT` | **on** | MTP KV-only resync / non-last-logit MTP (`compute_last_logit == false`) | split `inject` GEMM and scale when `d_hc_inject` is never read | `want_inject` still selects the same kernels and P1 emit / DPAS gate, so `d_hc_lo` / `d_cur` are bit-identical; fused down+inject weights already compute inject in-kernel and are untouched |

Public `main` before this change already carried part of Wave-16L: draft QSA
index reuse (`B70_MTP_SHARE_QSA_INDEX`, default on) and an unconditional
split-inject skip on the KV-only resync. This change keeps both default on to
preserve existing `main` behaviour (with `=0` rollback), adds host-testable
dispatch predicates in `shared/deadwork.hpp`, clears the selection record on
reset and checkpoint restore, and implements the sampling dead-argmax skip
(opt-in default off) for this engine's sampled speculative verify (#749) and
sampled `forward_chunk` rows.

## Verification gates

- Host CPU suite (`g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp`):
  `ALL SHARED CPU UNIT TESTS PASSED!`, including the Wave-16L predicate tests
  (opt-in/reuse conditions, adaptive MTP4 block-boundary simulation, dead-argmax
  guards, split-inject guards). `go test -race ./...` and `go vet ./...` pass.
- AOT G21: `scripts/build.sh` and `scripts/verify-aot.sh` pass. Spill gate:
  18 images, 1909 kernels, 3 pre-existing spilling kernels, 63,488 B total spill
  for both baseline and new binary (0 new spills; no device kernels changed).
- Warm-state determinism (`tools/serve-determinism`, ctx 4096 f16 lossless, MTP4
  adaptive, slots 2): all cases pass with defaults (flags unset), with the three
  flags off and all on: repeat, A->B->A, B->A->B, checkpoint prefix restore,
  base prefix restore, adaptive MTP vs MTP0, MTP option restore, wide-slot reuse.
- Parity vs public main `6473e01` (262144 `q8_0` balanced, prompts 6,342 and
  89,525 tokens): new binary with defaults (flags unset) matches baseline md5 on
  4K/60K, MTP4 adaptive and fixed, greedy and sampling:

  | case | md5 (baseline == new default) |
  |---|---|
  | 4K greedy adaptive | `af9347ff4040322a34de06168ce55b8d` |
  | 4K sampling adaptive | `41ad0102a79764ccfbcbd035609625a2` |
  | 60K greedy adaptive | `912535bc254e8b58dde8d183b5ad5ccc` |
  | 60K sampling adaptive | `9c82c632d40593c997a00207054edf2f` |
  | 4K greedy fixed | `929b5dca4ca1fd97ddc35dd214fe8aa1` |
  | 4K sampling fixed | `31be9a8bcb48727d95faa90bf9706526` |
  | 60K greedy fixed | `912535bc254e8b58dde8d183b5ad5ccc` |
  | 60K sampling fixed | `9c82c632d40593c997a00207054edf2f` |

- Rollback parity (lossless `f16`, ctx 8192, MTP4 fixed, 4K): baseline,
  rollback (`=0`) and default (and all-on) match on greedy
  (`e6bfc8464becae0ca5208439cd45c520`) and sampling
  (`d5c1610b44edffb6f8e236450ba25976`). In balanced `q8_0` the verify batch size
  is not arithmetic-invariant across draft schedules
  ([quality modes](quality-modes.md)), so fixed MTP4 rollback (`=0`) can
  diverge in low-order logits from the default path while target verification
  remains lossless; the lossless gate above is exact and the refreshed default
  gate matches baseline in balanced `q8_0` too.
- Sampled verify dead-argmax path with `B70_SPEC_VERIFY_FAST=0`: 4K non-profiled
  baseline/off/on md5 `6633cacec29e7df9df15f899f80b00ea`; profiled 4K/60K off/on
  match each other (`b5ca536276380197d0a7724285c67d27`,
  `5881b90400d60c748539aa26139cb226`). Note `B70_PROF=1` changes balanced-mode
  sampled tokens on this engine regardless of these flags; compare profiled
  runs only against profiled arms.
- 512K `q4v` MTP0 needle control (ctx 524288, 412,485 tokens, chunk 65536,
  E4M3 pool, `B70_QSA_IDX_DECODE_SCALAR=1`): baseline prefill 2679.5 tok/s,
  decode 40 tok 506 ms / 79.05 tok/s, facts 3/3, md5 `a3d7633a...`; new binary
  prefill 2679.4 tok/s, decode 504 ms / 79.37 tok/s, facts 3/3, same
  md5, VRAM 21.76 GiB. MTP0 is unchanged.

## Measured effect (2x Arc B580, AOT G21, prod env)

MTP4 adaptive, decode 128 tokens; 4K = 6,342 prompt tokens (2 reps), 60K =
89,525 prompt tokens (1 rep), 262144 `q8_0` balanced, greedy vs sampling
(`T=1.0, top-p=0.95, top-k=20, seed=12345`):

| arm | 4K greedy ms | 4K sample ms | 60K greedy ms | 60K sample ms |
|---|---:|---:|---:|---:|
| baseline `6473e01` | 591 / 592 | 726 / 725 | 642.2 | 715.3 |
| new default (share+inject on, argmax off) | 591.0 / 591.2 | 724.6 / 726.1 | 642.2 | 714.2 |
| legacy rollback (share+inject+argmax off) | 581 / 580 | 720 / 717 | 658.5 | 727.1 |
| `SHARE_QSA_INDEX=1` only (inject/argmax off) | 591 / 592 | 727 / 724 | 642.3 | 718.9 |
| `SKIP_SPLIT_INJECT=1` only (share/argmax off) | 581 / 580 | 720 / 718 | 656.1 | 726.7 |
| `SKIP_DEAD_ARGMAX=1` only (share/inject off) | 581 / 581 | 721 / 722 | 656.5 | 727.5 |
| all on (default + dead argmax) | 591 / 592 | 725 / 724 | 642.8 | 718.0 |

`B70_PROF=1` decode at 60K (MTP4 adaptive greedy, 64 tokens, 25 steps):

| arm | launches/step | mtp_layer launches | mtp_layer ms/step | wall ms/step |
|---|---:|---:|---:|---:|
| legacy rollback (all off) | 1144.2 | 100.7 | 1.051 | 19.354 |
| new, share only | 1139.4 | 95.8 | 0.965 | 19.192 |
| new, inject only | 1142.2 | 98.7 | 1.048 | 19.074 |
| new default + argmax on (all on) | 1137.4 | 93.8 | 0.961 | 18.940 |
| baseline `6473e01` | 1137.4 | 93.8 | 0.962 | 19.093 |

`gpu_busy` at 60K is dominated by noisy TP allreduce buckets (12.8-14.2 ms/step
across single runs); launch counts and the `mtp_layer` bucket are the clean
lever signals.

## Honest per-lever findings

- **Draft QSA index reuse (`B70_MTP_SHARE_QSA_INDEX`).** Real win at long
  context: 60K adaptive greedy 658.5 -> 642.3 ms (+2.5%), sampling 727.1 ->
  718.9 ms (+1.1%), same 51/52 MTP steps and acceptance; `B70_PROF` removes
  4.8 launches/step and 0.086 ms/step from `mtp_layer`. At 4K the draft
  trajectory changes acceptance by one adaptive step (55 vs 56 steps), so the
  net is a small regression (greedy 581 -> 591 ms, sampling 718 -> 725 ms);
  the per-step time is unchanged because the 4K draft indexer cost is tiny.
  Fixed 60K greedy 749.6 -> 708.1 ms, but acceptance/step count also changed,
  so that delta is not pure launch savings. Trunk indexers stay exact top-k.
- **Sampling dead argmax (`B70_SKIP_DEAD_ARGMAX`).** With production
  `B70_SPEC_VERIFY_FAST=1` the sampled verify path already runs LM-head logits
  only (#755), so the lever is neutral there (0 decode launches saved; only the
  prefill logits row skips its argmax). On the non-fast sampled-verify path
  (`B70_SPEC_VERIFY_FAST=0`) it removes 3 launches/step (batched argmax plus
  gather/D2H accounting) and ~0.011 ms/step of GPU argmax time; measured
  profiled wall 21.36 -> 21.09 ms/step at 4K and 20.92 -> 20.81 ms/step at 60K,
  within noise (~0.5-1.3%). Output is unchanged (md5 parity above).
- **Split inject skip (`B70_SKIP_SPLIT_INJECT`).** Applies only to the split
  inject weights of the MTP resync (KV-only, `compute_last_logit == false`);
  on this XeBit3 model the MTP layer uses split inject while trunk HC uses fused
  down+inject. Saves 2.0 launches/step (`mtp_layer` launches 100.7 -> 98.7) and
  0.003 ms/step in `mtp_layer`; decode wall difference is below noise.
- **Default / rollback framing.** Public `main` already had index reuse and the
  split-inject skip on, so the new default keeps `B70_MTP_SHARE_QSA_INDEX=1`
  and `B70_SKIP_SPLIT_INJECT=1` (dead argmax stays opt-in off) and matches
  baseline `6473e01` behaviour and performance. Rolling both off to the legacy
  path (`=0`) is ~2.5% slower at 60K adaptive greedy and ~1.1% slower at 60K
  sampling. Production configs/units/`dist` were not changed; no deploy.
