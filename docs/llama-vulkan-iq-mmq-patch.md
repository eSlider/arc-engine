# llama.cpp patch: IQ1/IQ2 on the Vulkan integer-dot MMQ path

`docs/patches/llama-vulkan-iq-mmq.patch` — diff against llama.cpp `6e782a1`
(2026-12), applies with `git apply` in a llama.cpp checkout.

Upstream PR: [ggml-org/llama.cpp#34096](https://github.com/ggml-org/llama.cpp/pull/34096),
branch `vulkan-iq-mmq` in [eSlider/llama.cpp](https://github.com/eSlider/llama.cpp).

## What it does

The Vulkan backend only ran K-quants (plus `iq3_s`, `iq4_nl`, `iq4_xs`) through the
integer-dot matmul (`mul_mmq`); IQ1/IQ2 types — every routed expert in the
GSQ-RCO IQ2_S build — fell back to LUT decode with fp16 math, i.e. no tensor-core
path at all. The patch gives five types a `block_a_cache` tile and a grid decode
that writes int8 values, keeping the block scale for the int32 accumulator:

| type | scale layout | tile |
|---|---|---|
| `iq2_s` | 4-bit per 16 → two per 32 | `int32 qs[8]`, `FLOAT_TYPEV2 dm` |
| `iq2_xs` | 4-bit per 16 → two per 32 | `int32 qs[8]`, `FLOAT_TYPEV2 dm` |
| `iq2_xxs` | one per 32 | `int32 qs[8]`, `FLOAT_TYPE dm` |
| `iq1_s` | one per 32, delta folded as `k = 8g ± 1` | `int32 qs[8]`, `FLOAT_TYPE dm` |
| `iq1_m` | 2 × 3-bit per 32, fp16 `d` from nibbles | `int32 qs[8]`, `FLOAT_TYPEV2 dm` |

The dot product is the usual two-term form (`q_sum0*dm.x + q_sum1*dm.y`) for the
two-scale tiles, a single `dm` otherwise.

The shader side is grouped the same way the tile structs already are:
`block_a_to_shmem()` stays per type (the bit layouts differ), while
`block_a_to_registers()` and `mmq_dot_product()` are written once per scale
family (`iq2_s || iq2_xs || iq1_m`, `iq2_xxs || iq1_s`), and the 8-value group
store is two small helpers (`iq2_store_group()`, `iq1_store_group()`). That took
the patch from +395 to +282 lines without changing a single arithmetic op.

## Measured on the Arc A770M (DG2, Vulkan, oneAPI/Mesa stack of this repo)

- `test-backend-ops -b Vulkan1`: `MUL_MAT` 2928/2928, `MUL_MAT_ID` 1506/1506 after
  each type was added.
- Single-type 8B models, pp512: `iq2_xs` +155.6%, `iq2_xxs` +165.0%,
  `iq1_s` +155.4%, `iq1_m` +137.9%.
- Real model `Qwen4-35B-A3B-GSQ-RCO-IQ2_S`, `-p 512 -n 32 -r 3`:
  **pp512 444.4 → 618.7 tok/s (+38.8%)**, tg32 30.7 → 30.9 (decode uses
  `mul_mat_vec`, not MMQ, so it must not change).
- Agent turn (opencode2, 10,126-token prompt): prefill 24.5 s → 21.5 s
  (414 → 470 tok/s at depth), whole run 32 s → 26.4 s.
- Perplexity within 1% of the CPU reference on a mixed 27B IQ build.
- After the shader deduplication above: `MUL_MAT` 49/49 (`iq2_s`, `iq2_xs`,
  `iq1_s`, `iq1_m`), 78/78 (`iq2_xxs`), `MUL_MAT_ID` 4-84/4-84 per type, and the
  real-model bench is unchanged at pp512 621.7 ± 10.3, tg32 30.6 ± 0.2.

## Two lessons worth keeping

1. **Use 32-bit ALU for scale assembly on DG2.** The first `iq1_m` version built
   the fp16 `d` with `u16vec4` shifts; that made the kernel no faster than the
   dequant fallback. Rewritten as 32-bit ops on `data_a_packed32[].scales` (hoisted
   into the `iqs == 0` branch) it reached 590-604 tok/s.
2. **Latent bug found upstream:** `dequant_funcs.glsl`'s `DATA_A_IQ1_M::dequantize4()`
   omits the fp16 `d` factor that `dequant_iq1_m.comp` and the CPU reference use.
   Not touched here; the MMQ decode uses the full formula.

## Not done

- `iq3_xxs` is still on the fp16 LUT path (the build uses mostly `iq3_s`, which
  already had MMQ).
- Opened as ggml-org/llama.cpp#34096; the local llama.cpp clone keeps the same
  work on branch `iq-mmq`.
