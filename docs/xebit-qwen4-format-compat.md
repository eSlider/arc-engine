# XeBit Qwen4 format compatibility audit (XeBit4.3 / 4.9 / 6.1 / 8.6)

Host-only audit of public `xebit_qwen4/1` Qwen4-35B-A3B checkpoints against the
current `arc-engine` loader and kernels. No GPU window and no multi-GB weight
download were used: formats were inspected from the public Hugging Face
`config.json`, `model.safetensors.index.json`, and safetensors shard headers
(Range request for headers only).

## 1. Public checkpoint inventory (2026-12)

All inspected checkpoints have 40 trunk layers, 256 routed experts (top-8),
`shared_expert_intermediate_size=512`, one MTP layer, 248320 vocab, and
`format_version: xebit_qwen4/1`, `group_size: 16`, `had_block: 128`,
`had_seed: 101`, with the same five `hadamard_sign_sha256` digests
(K = 256, 512, 2048, 4096, 8192).

| Public model | Dense / shared expert | MoE `gate_up` | MoE `down` | MTP | Decoder tensors |
|---|---|---|---:|---:|---:|---:|
| `SergiioB/Qwen4-35B-A3B-XeBit3` | XeBit q_pack 4-bit | XeBit 3 | XeBit 3 | XeBit 3 / 3 | 16.24 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit3.6m` | XeBit q_pack 4-bit | XeBit 3 | XeBit 4 | XeBit 3 / 3 | 17.49 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit4` | XeBit q_pack 4-bit | XeBit 4 | XeBit 4 | XeBit 4 / 4 | 20.08 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit4.3` | `int8_had128` | XeBit 3 | XeBit 4 | XeBit 4 / 4 | 18.19 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit4.9` | `int8_had128` | XeBit 4 | XeBit 4 | XeBit 4 / 4 | 20.69 GiB |
| `SharkQuant/Swift-Qwen4-35B-A3B-XeBit4.9` | `int8_had128` | XeBit 4 | XeBit 4 | XeBit 4 / 4 | 20.69 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit6.1` | `int8_had128` | XeBit 4 | `int8_g128` 3D | XeBit 4 / 4 | 25.62 GiB |
| `SergiioB/Qwen4-35B-A3B-XeBit8.6` | `int8_had128` | `int8_g128` 3D | `int8_g128` 3D | XeBit 4 / 4 | 35.58 GiB |

Observations that matter for the loader:

- New tiers change only the trunk dense/shared-expert storage and selected MoE
  projections. MTP dense projections, MTP shared expert, MTP routed experts,
  `mtp.fc_embedding`, `mtp.fc_hidden`, `lm_head_draft`, `embed_tokens`,
  `lm_head.weight`, norms, routers, and Hyper-Connections keep their existing
  layout (MTP is XeBit4 in 4.3/4.9/6.1/8.6; 3.6m keeps XeBit3 MTP).
- `quantization_config.dense_bits`: `4` for GDN/QSA/shared in XeBit3/3.6m/4 and
  `8` in 4.3/4.9/6.1/8.6 (`hc: 16` in all tiers; trunk HC weights are BF16 on
  disk and already quantized to Q8_0_P on load by `arc-engine`).
- `quantization_config.int8: {group_size: 0, had_block: 128}` declares
  `int8_had128` for dense/shared modules in 4.3/4.9/6.1/8.6.
- 6.1 declares `quantized_modules["...mlp.experts.down_proj"] =
  {bits: 8, group_size: 128, had_block: 0}` (`int8_g128`). 8.6 declares both
  `gate_up_proj` and `down_proj` the same way.
- `moe_bits` matches the observed trunk tiers (`{gate_up, down}` as above);
  `mtp_moe_bits` is 3 for XeBit3/3.6m and 4 for the rest.
- The PLE n-gram table is not bundled in these repositories. The layer-side PLE
  tensors are small BF16 projections plus I64 metadata; the large table comes
  from the separate public `SergiioB/Qwen4-35B-A3B-PLE` repository, and current
  `arc-engine` still requires `ngram_int8_row128.bin`/`ngram_lm4_row128.bin` in
  the model directory or via `--ple`.

## 2. Format contract (`int8_had128` and `int8_g128`)

Public xe-serve format contract for the W8A16 INT8 tiers:

- `<module>.i8_weight`: `I8`, row-major `[N, K]` for dense/shared projections or
  `[E, N, K]` for routed experts.
- `<module>.i8_scale`: `F32`.
  - `int8_had128` (`group_size=0`, `had_block=128`): dense/shared only, shape
    `[N]` (one symmetric scale per row, `s[n] = max|w[n]| / 127`). The cutter
    stores weights in the Hadamard-rotated basis per 128-block
    (`w'[n] = FWHT128(signs * w[n])`, same seed/block/sign convention as
    XeBit4), and the engine feeds `FWHT128(signs * x)` so the dot product equals
    the original `w . x`.
  - `int8_g128` (`group_size=128`, `had_block=0`): scale `[N, K/128]` for
    dense/shared, `[E, N, K/128]` for routed experts; not rotated.
- Every `i8_weight` module must be declared by `quantization_config.int8`
  (checkpoint default) or `quantized_modules["<module>"]` with
  `{bits: 8, group_size, had_block}`. `i8_weight` conflicts with any of
  `.weight`, `.q_pack`, `.u_pack`, `.d_row`, `.bias_corr` on the same module.
- Routed experts support `int8_g128` only; `int8_had128` is dense/shared only.

## 3. Compatibility with current `arc-engine` (`gh/main` 55e72ee)

| Tier / format | Current verdict | Reason |
|---|---|---|
| XeBit3 (q_pack dense 4, experts 3/3, MTP 3/3) | **Supported** | `B70_XEBIT3=1` (native 3-bit kernels) or `B70_XEBIT3_EXPAND=1` (load-time 3->4 expansion) |
| XeBit4 (q_pack dense 4, experts 4/4, MTP 4/4) | **Supported** | Existing XeBit4 loader/kernels |
| XeBit3.6m (experts 3/4, MTP 3/3) | **Supported** | Per-tensor mixed MoE dispatch (`B70_XEBIT3=1` native or `B70_XEBIT3_EXPAND=1` expansion); MTP stays 3/3 |
| XeBit4.3 (`int8_had128` dense/shared, experts 3/4, MTP 4/4) | **Rejected (dense loader)** | Mixed MoE gate is supported; still blocked by missing `int8_had128` dense/shared loader and GEMM |
| XeBit4.9 + Swift 4.9 (`int8_had128` dense/shared, experts 4/4, MTP 4/4) | **Rejected (loader)** | No `int8_had128` dense/shared loader/GEMM; MoE/MTP q_pack 4 path is reusable |
| XeBit6.1 (`int8_had128` dense/shared, gate_up 4, down `int8_g128` 3D, MTP 4/4) | **Rejected (loader)** | No `int8_had128` dense, no `int8_g128` routed-expert loader/kernels, mixed 4/8 |
| XeBit8.6 (`int8_had128` dense/shared, both experts `int8_g128` 3D, MTP 4/4) | **Rejected (loader)** | No `int8_had128` dense, no `int8_g128` routed-expert loader/kernels |

Source audit details:

- `shared/safetensors.hpp` accepted `xebit_qwen4/1` only as `q_pack`/`u_pack`/
  `d_row` (3/4 bits derived from geometry; 3-bit allowed only under
  `.mlp.experts.`). Previously `i8_weight`/`i8_scale` modules were ignored during
  validation and failed later as a missing tensor in the graph; this slice adds
  an explicit metadata audit before any upload and rejects unsupported formats
  fail-closed with a reason list.
- `shared/device.hpp` has:
  - `upload_sf_xebit4_2d` (4-bit only), `upload_sf_xebit4_2d_concat_n` (4-bit
    only), `upload_sf_xebit4_2d_row_indices` (4-bit only), and
  - `upload_sf_xebit4_3d_moe` (per-tensor 3/4-bit, including per-expert slices
    and 3->4 expansion).
  It has no W8A16/W8A8 INT8 weight/scale uploader, VNNI packer, or per-row
  scale path.
- `b70-engine/src/models/qwen4_graph.hpp` (`is_xe` branch) requires `.q_pack`,
  `.u_pack`, `.d_row` for every trunk dense and shared-expert projection, and
  rejects mismatched MoE tiers explicitly:
  `if (dn_q.xebit_bits != gu_q.xebit_bits) throw ... "packing tiers differ"`.
  The decode MoE dispatch also takes `xb = xebit_bits_of(w_gate_exps.type)` and
  uses it for the down reduction, and the XeBit prefill fast path in
  `shared/xe2_gemv.hpp` requires `w_down_type == w_gu_type`; mixed tiers would
  need per-tensor dispatch and a mixed-kernel or slower scalar fallback.
- Existing `int8_had128` activation rotation helpers exist in the XeBit4 FWHT
  path (`xebit4_fwht_*`, `launch_xebit4_*_fwht*`), and XeBit4 activation
  quantization (`actq8`) + int8 DPAS exists for routed MoE W3A8; dense int8
  GEMM and shared-expert int8 consumers are not wired.

## 4. Host-only format audit API (this slice)

`shared/safetensors.hpp` now exposes:

```cpp
struct XebitTensorMeta { std::string name, dtype; std::vector<int64_t> shape; size_t nbytes; };
struct XebitFormatAudit {
    bool valid, compatible, requires_xebit3_flag;
    bool needs_dense_int8_had128, needs_dense_int8_g128;
    bool needs_moe_int8_g128, needs_moe_mixed_tiers;
    std::map<std::string,int> qpack_bits;
    std::vector<std::string> blockers, errors;
    std::string describe() const;
};
XebitFormatAudit audit_xebit_qwen4_format(const JsonVal& quantization_config,
                                          const std::vector<XebitTensorMeta>& tensors);
```

What it does (host-only, no SYCL/L0):

- Detects legacy `q_pack` tiers, mixed MoE tiers, `int8_had128` dense/shared,
  and `int8_g128` dense/routed-expert modules.
- Validates dtypes, ranks/shapes, byte counts, Hadamard sign declarations, INT8
  tier declarations (`int8` / `quantized_modules`), sidecar conflicts, and
  `moe_bits` / `mtp_moe_bits` consistency against the tensor metadata.
- Returns errors for malformed/contradictory formats and blockers for valid
  formats that need new loaders/kernels (no silent fallback).
- `SafetensorsSet` runs it after mapping shards and throws a clear fail-closed
  error (`invalid xebit_qwen4/1 format: ...` or `unsupported xebit_qwen4/1
  format: ...`) before weight upload; legacy compatible checkpoints still load.
- `shared/test_shared_cpu.cpp` covers synthetic tensor metadata for all tier
  layouts (legacy 3/4, mixed 3.6m/4.3, `int8_had128` 4.9, mixed 4/8 6.1,
  `int8_g128` 8.6), malformed/contradictory negatives, and a synthetic
  `SafetensorsSet` rejection of an `int8_had128` directory.

## 5. Memory / context estimate on 2x Arc B580 (24 GiB total)

Projection from public tensor metadata and the measured long-context runtime
slope (about `14.0 KiB/token` total + ~2.16 GiB fixed; the same model reproduces
the measured XeBit3 21.99 GiB @262144 within ~0.1 GiB). Assumptions for the
"TP=2 weights" and total columns:

- Decoder tensor bytes from the public index/headers (excludes external PLE host
  table and vision sidecar).
- `arc-engine` loads `embed_tokens` on both ranks (+one copy vs disk),
  quantizes BF16 `lm_head` and BF16 HC weights to Q8_0_P on load, includes MTP
  weights, and uses q8_0 KV with MTP4 default.
- Vision sidecar (~0.85 GiB) is not included; subtract/add accordingly.

| Tier | Disk tensors | TP=2 weights | 128K total (per GPU) | 262K total (per GPU) |
|---|---:|---:|---:|---:|
| XeBit3 (baseline) | 16.24 GiB | 16.44 GiB | 20.35 (10.18) | 22.10 (11.05) |
| XeBit3.6m | 17.49 GiB | 17.69 GiB | 21.60 (10.80) | 23.35 (11.68) |
| XeBit4 | 20.08 GiB | 20.28 GiB | 24.19 (12.10) | 25.94 (12.97) |
| XeBit4.3 | 18.19 GiB | 18.40 GiB | 22.31 (11.15) | 24.06 (12.03) |
| XeBit4.9 | 20.69 GiB | 20.90 GiB | 24.81 (12.40) | 26.56 (13.28) |
| XeBit6.1 | 25.62 GiB | 25.82 GiB | 29.73 (14.86) | 31.48 (15.74) |
| XeBit8.6 | 35.58 GiB | 35.78 GiB | 39.69 (19.85) | 41.44 (20.72) |

Conclusions for a pair of 12 GiB B580s:

- **XeBit4.3** is the only new tier that fits 128K comfortably (~22.3 GiB total)
  and is borderline at 262K with MTP+vision (~24.1 GiB; dropping MTP/vision or
  offloading ~0.5 GiB brings it under 24 GiB).
- **XeBit4.9** needs ~24.8 GiB at 128K with MTP+vision (slightly over 24 GiB),
  and ~26.6 GiB at 262K. It would require moving/sharding `embed_tokens` to host
  (~0.95 GiB saving), dropping MTP/vision, or MoE offload to fit 128K; 262K does
  not fit.
- **XeBit6.1** weights alone exceed 24 GiB (25.8 GiB TP=2); requires larger GPUs
  or/router-expert host/NVMe offload.
- **XeBit8.6** needs ~35.8 GiB of weights; target 2x 32 GiB class GPUs or
  substantial offload.
- Saving the per-rank duplicate of `embed_tokens` would reduce all totals by
  ~0.95 GiB and is the cheapest way to move 4.9 towards 128K on 2xB580.

## 6. Work / risk estimate and plan

1. **Host format audit + tests + docs (this slice)**: done; no GPU/kernel
   changes, no production defaults.
2. **Mixed MoE tier gate (XeBit3.6m, XeBit4.3 trunk)**: done in the
   mixed-tier follow-up. The host format audit accepts legacy XeBit 3/4 mixed
   pairs, keeps 6.1/8.6 blocked and rejects mixed MTP tiers fail-closed; the
   graph loader requires `B70_XEBIT3`/`B70_XEBIT3_EXPAND` when either side is
   3-bit; decode/prefill dispatch uses each tensor's own bit-width (XMX kernel
   `bits_gu`/`bits_dn`, W3A8 gated to 3/3, Wave-8G gated to 4/4); MTP mixed
   tiers are rejected because `mtp_moe_bits` is a single scalar tier.
   Host/AOT gates cover the loader/dispatch policy and code generation; real
   3.6m weight load and logit parity remain an open validation gap.
3. **Dense `int8_had128` loader + W8A16/W8A8 GEMM (4.3/4.9/6.1/8.6)**:
   - Loader: validate against the host audit, upload `[N,K]` I8 +
     per-row scale (VNNI-packed `[N/16,K/32,8,16]` or lossless load-time
     dequant to BF16), 128-aligned TP row/K slicing, `i8_reject_sidecars`
     equivalent.
   - Functional path: W8A16 with BF16 activations + FWHT128 rotation (reuse
     XeBit4 rotation helpers) and per-row scale epilogue; wire trunk GDN/QSA
     projections and shared expert gate/up/down (including fused silu/gate
     output rotation and shared-expert reuse). MTP dense remains XeBit4 and
     needs no new path.
   - Fast path: W8A8 INT8 DPAS for dense prefill (same pattern as W3A8 MoE)
     behind an opt-in/balanced gate, with exact lossless BF16 path unchanged.
   - Estimate ~3-5 engineer-days for functional W8A16 correctness + AOT/spill
     and quality checks; +2-4 days for W8A8 DPAS performance. Risks: dense
     activations quality (FWHT+int8 vs BF16), new AOT kernels/spill gate,
     shared-expert fusion semantics, TP=2 alignment, and existing #182 dense
     int8 prefill probe scope.
4. **MoE `int8_g128` (6.1 down, 8.6 both)**: 3D `[E,N,K]` weights +
   `[E,N,K/128]` scales; needs MoE VNNI/VNNI-DPAS or load-time BF16 dequant
   (VRAM cost) plus mixed gate handling. Estimate ~3-5 engineer-days and AOT/
   perf gates; defer unless 6.1/8.6 target hardware or offload is in scope.
5. **Validation gates for any future slice**: exact greedy parity on a small
   synthetic tensor fixture first; then real public-safe checkpoint (4.9/4.3)
   lossless/balanced PPL/KL/needle/agent quality, MTP/output parity, AOT G21
   zero new spills, and no decode/ITL regression. PLE table must be supplied
   from the public PLE repo (`--ple` or model dir) and verified.

## 7. Audit card

- **Claim**: Public Qwen4 XeBit4.3/4.9/6.1/8.6 checkpoints are not loadable by
  current `arc-engine`; they are `xebit_qwen4/1` with `int8_had128` dense/shared
  (plus mixed tiers and `int8_g128` for 6.1/8.6), and a host fail-closed audit
  can classify all tiers without downloading weights.
- **Premises**: FACT-HF1 public HF `config.json`/index/shard-header snapshots
  for XeBit3/3.6m/4/4.3/4.9/6.1/8.6 and Swift4.9; FACT-FMT1 public xe-serve
  `int8_had128`/`int8_g128` contract; FACT-AE1 source audit of
  `shared/safetensors.hpp`, `shared/device.hpp`,
  `b70-engine/src/models/qwen4_graph.hpp`, `shared/xe2_gemv.hpp`; FACT-TEST1
  synthetic host audit tests; FACT-MEM1 public metadata memory projection
  calibrated to the measured XeBit3 slope.
- **Inference**: deduction from format contract and source; induction from
  public metadata snapshots and synthetic tests.
- **Gaps**: OPEN-1 no real new-tier weight load or logit/quality parity yet;
  OPEN-2 no W8A16/W8A8 dense kernel perf data; OPEN-3 mixed-tier MoE dispatch
  landed (3/4 legacy pairs; AOT+host verified) but no real 3.6m GPU parity run
  yet; OPEN-4 external PLE table path for new public repos.
- **Counter**: 4.3 fits 128K on 2xB580 and most of the new format is shared
  (`int8_had128` dense + XeBit4 MoE/MTP), so an incremental mixed-gate +
  `int8_had128` path could unlock 4.3/4.9; however 6.1/8.6 exceed 2xB580 VRAM
  weight-only, so priority is hardware-dependent.
- **Verdict**: accept audit; **NO-GO for a full kernel port in this slice**.
  Recommend PO treat the host validator as landed and schedule a bounded
  mixed-tier gate + `int8_had128` W8A16 correctness slice only if 4.3/4.9 on
  2xB580 is a target; defer 6.1/8.6 to 2x32 GiB/offload work.

## 8. Mixed MoE tier support (follow-up)

Legacy `xebit_qwen4/1` mixed routed-expert tiers are now supported for
`gate_up`/`down` bit-width pairs 3/4 and 4/3:

- `shared/gguf.hpp` exposes `xebit_moe_tier_policy(gu_bits, dn_bits)` for the
  loader/audit gate; host tests cover all valid/invalid pairs.
- `shared/safetensors.hpp` accepts 3/4 and 4/3 legacy pairs, keeps non-legacy
  mixed pairs blocked, and rejects mixed MTP tiers fail-closed (even if
  `mtp_moe_bits` is omitted).
- `b70-engine/src/models/qwen4_graph.hpp` validates both tensors, requires
  `B70_XEBIT3=1` or `B70_XEBIT3_EXPAND=1` when either side is 3-bit, rejects
  mixed MTP layers, and dispatches decode with separate `gate_up`/`down`
  bit-widths (Wave-8G stays 4-bit-only; shared-expert fusion uses the
  gate-up bit-width).
- `shared/xe2_gemv.hpp` passes separate `bits_gu`/`bits_dn` through the XMX
  prefill path and the decode fallback; W3A8 prefill remains gated to 3/3.
- Validation: host CPU test suite (O0/O2/O3), G21 AOT build with zero-spill
  gate, and CI. Real XeBit3.6m weights are not downloaded or run in this
  slice; logit/quality parity remains OPEN-1. XeBit4.3 remains blocked only by
  `int8_had128` dense/shared (section 6 item 3).
