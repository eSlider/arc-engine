# xe-serve on DG2/Xe1 (A770M): progress and remaining gaps

Final status 2026-12-15 for the XeBit3 DG2 port (Epic #63). Earlier
compiler/DPAS verdicts are in `docs/xe-serve-dg2-verdict.md`; reusable upstream
references are in `docs/xe-serve-dg2-xmx-reuse.md`.

## Current baseline

Fork `eSlider/xe-serve` branch `dg2` @ `fc5bae2`, **31 kernel modules**, Xe2
strict 0-spill gates intact, each ported DG2 SG8 kernel has a numeric oracle,
native `dpas.8x8`/`dpas.8x1`, and 0 spill.

Model: `SergiioB/Qwen4-35B-A3B-XeBit3` (`/media/ano/3TB/ai/models/xebit3-qwen4`,
16.24 GiB) + PLE `ngram_lm4_row128.bin` 9.54 GiB (host RAM).
Baseline flags: `--kv-quant int8 --max-seq 8192 --moe-cache-slots auto
--moe-host-gb 14 --no-vision`, 29-token prompt, max_tokens=32.

| stage | warm prefill | decode | main effect |
|---|---:|---:|---|
| FMA-shim baseline | 39 t/s | 15.6 t/s | correct, slow |
| T3 MoE SG8 (1c0f355) | 78.9 t/s | 16.44 t/s | MoE 405.8→82.4 ms (4.92×) |
| T4 HC SG8 (5db9ee9) | 137–138 t/s | 18.9 t/s | HC ~170→34 ms |
| T5 QSA/GDN+W4A8 SG8 (1a39a0e) | **168–180 t/s** (cold 59) | 18.8 t/s | GDN 71.3→42.7, QSA 23.3→14.8 ms |
| T8b DFlash2 SG8 (fc5bae2) | — | DFlash K=3 **21.5/24.6/25.0 t/s** @29/485/1849 | oracle 26/26, ndiff=0 |

- Output stable `"Hello! It's great to meet you."`; no `DEVICE_LOST` on
  M=718/1631/1849 (T3/T5 fixed the M≥256 W3A8 flat-LSC and GDN-v2 flat-LSC
  paths).
- Profile M=29 ~184.5 ms: **MoE ~85 ms (46%)**, GDN 42.7 (23%), HC ~34 (19%),
  QSA 14.8 (8%), PLE 9.6, LMH 4.2.

## Decode, memory and speculation

- Plain full-resident config `--no-mtp --no-vision --no-kv-unified
  --vram-reserve-mb 512 --prefill-chunk 512`: all 256 experts fit, graph replay
  on → prefill 141.8–142.3 t/s, **plain decode 30.1–30.3 t/s** (vs 16.35–18.8
  baseline).
- `--dflash --dflash-k 3` at max-seq 8192 does not fit all experts (free
  11.40 < 12.30 GiB → 5461 slots → 22.75 t/s). DFlash actual drafter 0.67 GiB
  vs 1.24 GiB reserved. Base DFlash layout: 1.92 GiB base + 6.56 MoE cache +
  5.45 KV + 0.30 scratch + 0.50 reserve = 15.11 GiB.
- DFlash K=3 is best speculative arm (DFlash K=7 verify cost dominates ~281 ms);
  embedded MTP K=3 measured 14.16/20.67/18.16 t/s, lower than DFlash K=3 under
  baseline flags. Embedded MTP is 344.9 MiB; `--no-mtp` frees ~0.4 GiB; the
  1207 XeBit4 MTP sidecar (440.9 MiB) and MTP+full-resident fit are untested.
- PLE/ngram table is already host-RAM (`--ngram-residency
  auto|ram|nvme|mmap`); it uses no VRAM. `ram` = mmap+hugepage+prefault+mlock
  (needs `MemAvailable >= table + 4 GiB`); `nvme` = O_DIRECT row cache.
  Host: 62 GiB RAM, ~38 GiB available, 20 threads; PLE 9.54 + model 16.24 +
  host MoE mirror 14 ≈ 40 GiB is tight. PR #146: PLE mlock failure costs
  35–40 t/s on B70.
- RT cores are irrelevant for LLM inference. A770M (32 XC / 512 XMX / 16 GB
  512 GB/s, 1.65–2.05 GHz) vs B580 (20 XC / 160 XMX / 12 GB 456 GB/s) and B70
  (32 XC / 256 XMX / 32 GB 608 GB/s): the ~20× prefill and ~4–6× decode gap is
  software/kernel generation, not a proportional hardware deficit.

## What is ready/queued (Epic #63)

- **T8c #87** (GPU window): grouped M=2..8 XeBit3 SG8 verify kernels + PR #145
  host grouping; scratch branch `dg2-t8c` 0 spill, CPU 30/30, oracle prepared.
- **T6 #69**: LMH/PLE/dense SG8 kernels + T12 host patches (#152 QSA boundary,
  #146 PLE mlock warning, #150 penalty_last_n) — scratch prep 0 spill, CPU
  build passes; integrate in next GPU window after T8c.
- **T7 #70**: MoE long-M prefill optimization — profile MoE, A/B T2c adapted
  arcint XeBit3 SG8 row-sets (`mul_mm_id_xebit3_i8_sg8`, 0 spill) vs T3
  tile64/128; prepack only if profile shows global-load bottleneck.
- **T9 #72**: tuning + extended benchmark (folded T8 #71): DFlash K=3 +
  lower max-seq/full-resident, partial cache/hot-profile/CPU-cold experts, PLE
  mlock, plain/MTP/DFlash matrix, long-prompt sweep 29/512/1k/2k/4k; close #61.
- **T10 #73**: final docs/PR/2dph facts, benchmark vs B-series, close epic.
- **EXL3 3.17** (`turboderp/Qwen4-35B-A3B-exl3`, 14.83 GiB excl duplicate
  ngram; 4.17 18.90 GiB, 3.65 16.77 GiB) exists, but EXL3 fails closed on DG2
  (6 t512 kernels SLM>64K, spills) and is not expected to be faster than tuned
  XeBit3; optional later branch only. Q2/GGUF is not supported in xe-serve;
  llama.cpp Vulkan IQ2_S remains the separate fallback stack (540–640 prefill,
  ~29 decode).

## Efficient next steps

1. Finish T8c GPU validation; rebase/apply T6 + T12 patches in one GPU window.
2. Profile MoE at M=29/512/1849, A/B T2c row-set kernels, integrate for long-M;
   keep small-M path if row-sets pad.
3. One tuning/benchmark window: best DFlash/MTP config, full-resident +
   lower max-seq, PLE RAM/mlock, graph replay, extended contexts.
4. Only if still >5–10× off after T6/T7/T9: focused big-tile/DPASW/inline-vISA
   or launch/fusion pass based on per-kernel profile; do not switch formats to
   chase speed.


## Final results (2026-12-15, `origin/dg2` @ `01eb10a`)

All hot XeBit3 paths now run native SG8 DPAS on the A770M:
- T6 (#69): SG8 LM head / PLE / shared-dense XeBit4 kernels + T12 host
  patches (#152 QSA boundary, #146 PLE mlock warning, #150 penalty window).
  Profile M=29: **185.2 → 158.0 ms**; PLE **9.87 → 0.65 ms**, LMH **4.23 →
  1.88 ms**. Fixes found on GPU: XeBit4 dense nibble order, BF16 partial
  subgroup collective loads (`N/V=257`), MTP layer-major prefill parity.
- T8c (#87): grouped M=2..8 XeBit3 SG8 verify kernels; oracle **28/28 PASS**,
  grouped M=2/5/8 == M=1 `bitdiff=0`; performance neutral on 256 experts
  (kept enabled, exact).
- T7 (#70): 5 SG8 XeBit3 row-set kernels in `qwen4_dg2_sg8`; GPU oracle PASS
  0/8; neutral/slower even when all experts resident (4–5% slower at long M
  due to other overheads), kept opt-in (`XE_MOE_ROWSET=1` /
  `XE_MOE_ROWSET_MIN_M`), default T3 tile64/128.
- T9 (#72, folded T8 #71): `01eb10a` sizes DFlash-2 reserve from safetensors
  (0.736 GiB instead of 1.236 GiB), enabling **all 256 experts + DFlash K=3
  full-resident**. `tests/test_xedraft_contract_cpu.cpp` and 4 relevant CPU
  suites pass.

### Best A770M configs (greedy, n=3 medians, max_tokens=32; prefill/decode t/s)

Full-res = `--no-mtp --no-vision --no-kv-unified --vram-reserve-mb 512
--prefill-chunk 512 --max-seq 8192`.
DFlash full-res = same + `--vram-reserve-mb 128 --prefill-chunk 256
--dflash /media/ano/3TB/ai/models/qwen4-dflash2 --dflash-k 3 --max-seq 8192`.

| config | 29 tok | 512 tok | 1024 tok | 2048 tok | 4096 tok |
|---|---|---|---|---|---|
| **Full-res + DFlash K3** | 224.7 / **118.6** | 719.3 / **121.1** | 700.7 / **116.8** | 687.2 / **100.2** | 680.9 / **105.2** |
| Full-res + MTP-1207 K3 | 195.4 / 84.0 | 818.7 / 79.6 | 812.9 / 78.2 | 804.3 / 64.5 | 772.0 / 63.1 |
| Full-res plain | 224.9 / 69.4 | **889.2** / 62.3 | **879.0** / 62.3 | **868.7** / 52.4 | **835.4** / 51.5 |
| Partial + DFlash K3 | 207.8 / 55.8 | 841.6 / 60.3 | 867.3 / 57.6 | 820.1 / 50.4 | 821.7 / 52.9 |
| Partial plain baseline | 208.1 / 23.2 | 838.8 / 23.0 | 863.9 / 22.5 | 844.5 / 21.0 | 833.4 / 20.4 |

- Full-res + DFlash K3 acceptance **91.7–100%**; K=3 best (K=5 96.5, K=7
  90.6 on short chat; adaptive off 99.2). DFlash full-res VRAM 14.97/15.11 GiB
  at max-seq 8192 — tight; use `--max-seq 4096 --prefill-chunk 256` for
  ~0.18 GiB more margin.
- PLE: `--ngram-residency ram` + `ulimit -l unlimited` → `ram-pinned,
  mlock=yes` (9.54 GiB, MemAvailable ~27–28 GiB full-resident); without ulimit
  host RLIMIT triggers PR #146 warning and falls back to `mmap-fast`.
- Partial-cache tuning: `XE_MOE_ROUTE_OVERLAP=1` +7% decode; per-layer 22.8,
  rrip 23.2, CPU-cold 22.2, host-gb16 23.1.
- Long-prompt stability: char2556 (568 tok), char4096 (911 tok), tok2048,
  tok4096 ×3 all passed; all 6 config arms passed 4096×3; no
  `0x70000001`/`0x70000003`/OOM; #61 closed. `ndiff=0` plain / MTP-1207 K3 /
  DFlash K3 full-resident at 29 and 1056 tokens.
- Compared with B-series (B580 20 XC/160 XMX 12 GB 456 GB/s; B70 32 XC/256
  XMX 32 GB 608 GB/s): decode target 100+ t/s is reached on A770M with
  full-resident + DFlash K3 (100–121 t/s); prefill is 681–889 t/s plain /
  225–719 DFlash across 29–4096 (still below ~4k B-series due to DG2 SG8/1D
  block IO/old KGP generation, not a format issue). RT cores are irrelevant.
  llama.cpp Vulkan IQ2_S remains the separate fallback stack (540–640
  prefill, ~29 decode plain / ~70 n-gram). Q2/GGUF not supported in xe-serve;
  EXL3 3.17 exists (14.83 GiB excl duplicate ngram) but DG2 EXL3 remains
  fail-closed and was not pursued.

All open child issues closed; T10 docs/facts completed. Serving stack on this
host remains llama.cpp (restored and healthy; A770M only). The DG2 fork stays
as the native XeBit3 OpenCL C + Level Zero artifact, branch `dg2` @
`01eb10a`.


## T13–T15 prefill optimization series (2026-12-15, `dg2` @ `1fc7db7`)

After the B-series prefill roadmap (indexer XMX, W3A8 opt, attention XMX, HC
traffic, V2B) was reviewed, three GPU windows on the A770M (pci `0x5690`,
`renderD129` + `card1`) raised full-res plain prefill from **836–889 t/s** to
**1,508–1,513 t/s** (+70–81%) while keeping greedy `ndiff=0`, all DG2
oracles PASS, 31/31 modules, Xe2 strict gates PASS and 0 spill on loaded
`acm_g10` builds.

### T13 (#101): B70 prefill adaptations — `975b31e`

- Mapped arc-engine B70 commits (attention XMX `571ba54`, W3A8 opt `559c7f3`,
  HC traffic `1781233`, GDN fusion `9bf5443`, V2B `6f21d59`, upstream rc.4
  DeepSeek indexer/attention ideas) onto the xe-serve SG8 OpenCL C kernels.
- DG2 `qwen4_moe_kernels` W3A8 `_r32` tile variants reuse W/U across 32 rows
  instead of 8 (`XE_MOE_TILE_R32`, default ON); QSA prefill `_qh` hoists Q
  A-operands out of the tile loop (`XE_QSA_QHOIST`, default ON). HC traffic
  recompute (`XE_HC_TRAFFIC`) and indexer `kpool` pack (`XE_IDX_KPACK`) stayed
  opt-in OFF (slower/no net win in A/B). GDN direct B70 fusion has no
  equivalent split path on SG8 (documented).
- A/B full-res plain M=512/1024/4096: **889.3/880.4/836.5 → 918.3/913.7/
  884.8 t/s**; partial/131K M=4096 839.0 → 878.8 t/s (+4.7%). Oracles: MoE
  0/35, HC diffs=0, QSA bit-diffs=0, indexer 0/14848.

### T14 (#103): dense/HC M-reuse + 128-GRF — `4336b1e`

- Profile showed `qwen4_dense_x4_i8_sg8_t32` ×160 = 159.6 ms (29.0%) per
  512-token chunk re-reading/unpacking W4 weights every 32 rows, HC down
  86.7 ms, MoE tile128 54.1 ms.
- Dense `qwen4_dense_x4_i8_sg8_m32n128` default (32×128 WG tile, G=4 M-blocks
  × HN=2 N-blocks/SG, 8 KiB SLM, 128-GRF, int32/epilogue bit-exact);
  `m32n256`/`m64n128` opt-in slower. Added BF16 `t8` and `m64n64` kernels.
  HC `qwen4_hc_down_w8g32_pre_m32n32` default (32×32 WG, 8 K-splits, packed
  DPAS A SLM) and rewritten packed-A `hc_up v3`, bit-exact. MoE r32 down moved
  to 128-GRF 0-spill.
- A/B full-res plain: base 945.4/941.1/910.6 → **1,293.0/1,284.2/1,230.0
  t/s** (+35–37%); partial/131K M=4096 892.7 → 1,203.6 (+34.8%). Oracles all
  PASS; greedy `ndiff=0`.

### T15 (#107): 1.5k target reached — `1fc7db7`

- Stock-resident layer-major prefill (`moe_slots_ == 0`, `XE_RESIDENT_LAYER_MAJOR=1`)
  merges expert waves across chunks and avoids mid-prompt prefix snapshots
  (final snapshot preserved).
- GDN WY sub-range default 256 → 512 on `acm_g10` for `Hv > 16` (doubles prep
  occupancy; GDN `wyout` −~190 ms @4096).
- Dense `m64n128_v2` (Local=128, 128-GRF, 0 spill, 16 KiB SLM, 64-row weight
  reuse, bit-exact). HC down `m32n32_v2` (Local=256, 128-GRF, 0 spill) and up
  `v3_m16` (16-row tile, 128-GRF, 0 spill), bit-exact.
- MoE packed-A layer-major path (`XE_MOE_APACK=1`): SLM row→DPAS-A tile
  packer, fused GU `i512_pk` writing packed-A down layout directly (skips
  down pack), down `tile128_r32_pk`, bit-exact. Module counts on `acm_g10`:
  `qwen4_ops*` 164→165, `qwen4_moe_kernels*` 91→94, `qwen4_i8_tiers*`
  47→49; Xe2 counts unchanged.
- A/B (3-run medians, greedy gen=32, flags full-res plain `--no-mtp --no-vision
  --no-kv-unified --vram-reserve-mb 512 --prefill-chunk 512 --max-seq 8192
  --kv-quant int8 --moe-cache-slots auto --moe-host-gb 14`; partial/131K
  `--no-mtp --no-vision --max-seq 131072 --kv-quant int8 --moe-cache-slots
  auto --moe-host-gb 14`):

| config | M=512 | M=1024 | M=4096 |
|---|---:|---:|---:|
| full-res T14 | 1,297.2 | 1,284.6 | 1,229.8 |
| full-res T15 | **1,508.1** | **1,500.4** | **1,513.4** (+23.1%) |
| partial/131K M=4096 T14 | - | - | 1,202.3 |
| partial/131K M=4096 T15 | - | - | **1,530.7** (+27.3%) |

- Parity: greedy hashes identical T14 vs T15 at M=29/512/4096 and partial/131K
  M=4096 (`ndiff=0`); no `DEVICE_LOST`/OOM/Xe errors. Oracles: MoE 0/40, T6
  dense/BF16 0 failures, HC 0 failures bit-exact/M-invariance, QSA/GDN 0
  failures. CPU 5/5 suites incl. `test_dg2_t15_layout_cpu.py`; static audit
  ABI 1026 launches/0 mismatches, 0 warnings.
- Residual after T15: ~2.71 s per 4096 prefill; remaining cost is int8 DPAS
  dense/MoE GEMMs near observed ~13–15 TOP/s plus BF16 QSA/GDN-WY/HC. Next
  possible step if more is wanted: QSA sparse attention and GDN WY
  occupancy/instruction cost, and gather+pack fusion for MoE A.
- `arc-xe`, `arc-llama`, `arc-gateway` were left stopped after the GPU
  windows per user instruction; local 128K serving config remains ready to
  restart. Detail lives in xe-serve `docs/DG2.md` (T13–T15 sections) and
  Gitea issues #101/#103/#107.
