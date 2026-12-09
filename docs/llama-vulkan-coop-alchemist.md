# llama.cpp patch: cooperative matrices on the Alchemist dGPU

`docs/patches/llama-vulkan-coop-alchemist.patch` — the upstream diff of
[ggml-org/llama.cpp#32706](https://github.com/ggml-org/llama.cpp/pull/32706)
("vulkan: enable coopmat on Intel Alchemist dGPU"), unmerged as of 2026-12-09.

This is the second patch in our stack, applied on top of the IQ-MMQ patch
(`docs/llama-vulkan-iq-mmq-patch.md`), which together build
`build-iqmmq-coop`.

## Why it matters

Upstream deliberately disabled `VK_KHR_cooperative_matrix` on Xe1 discrete
("older hardware (ex. Arc A770) has performance regressions"), so every A770M
prefill ran the subgroup `mul_mat` / `mul_mmq` shaders. The A770M (DG2) does
have XMX units and Mesa/ANV exports `KHR_coopmat`; the PR turns it on for
Alchemist on non-Windows drivers and simultaneously re-tunes the tiles:

- only the `s` and `m` warptiles are created (the `l` tile would be a duplicate),
- 16x16 per subgroup at SIMD8, larger blocks spill registers,
- the int8 dot-product pipelines stay, because on Alchemist they beat coopmat
  for quantized weights.

After the patch the device line in the log changes from `matrix cores: none` to
`matrix cores: KHR_coopmat`.

## Measured on the Arc A770M (DG2, 16 GB, this repo's stack)

A/B in the *same binary* using `GGML_VK_DISABLE_COOPMAT`, so build and thermal
drift cannot explain the difference:

| test | coopmat off | coopmat on | change |
|---|---|---|---|
| `llama-bench` pp512 | 620.9 ± 8.6 | **636.7 ± 5.6** | **+2.5%** |
| `llama-bench` pp8192 | 544.1–544.5 | **552.2–553.8** | **+1.6%** |
| `llama-bench` tg32 | 30.44 ± 0.06 | 30.63 ± 0.14 | noise |
| server prefill, 300-token task | 620.5 | 629.4–631.4 | +1.7% |
| opencode2 first turn, 10 126-token prompt | 21.15–21.28 s (478 t/s) | 19.40–20.76 s (487–521 t/s), whole run 27.2 → 21.8–26.9 s | −1.4 s median |
| decode, copy task / prose | 69.7 / 29.6–30.0 | 70.0 / 29.6 | unchanged |

Decode is untouched because token generation runs `mul_mat_vec`, not the
cooperative-matrix path. The win is prefill only, which is exactly the first
turn of an agent session.

## Merging with the IQ-MMQ patch

The PR moves the int8-dot pipeline creation into `create_mmq_int()` /
`create_mmqid_int()` lambdas and deletes the old inline block. Our IQ patch adds
five `sg_create_mmq` lines to that block, so `git apply` rejects exactly those
two hunks. Re-add the lines inside the lambdas, right after the `IQ3_S` ones:

```cpp
sg_create_mmq({GGML_TYPE_IQ2_S,   GGML_TYPE_Q8_1, false, false}, tc_mmq_int_k, "matmul_iq2_s_q8_1", ...);
sg_create_mmq({GGML_TYPE_IQ2_XS,  GGML_TYPE_Q8_1, false, false}, tc_mmq_int_k, "matmul_iq2_xs_q8_1", ...);
sg_create_mmq({GGML_TYPE_IQ2_XXS, GGML_TYPE_Q8_1, false, false}, tc_mmq_int_k, "matmul_iq2_xxs_q8_1", ...);
sg_create_mmq({GGML_TYPE_IQ1_S,   GGML_TYPE_Q8_1, false, false}, tc_mmq_int_k, "matmul_iq1_s_q8_1", ...);
sg_create_mmq({GGML_TYPE_IQ1_M,   GGML_TYPE_Q8_1, false, false}, tc_mmq_int_k, "matmul_iq1_m_q8_1", ...);
```

(and the matching `mul_mat_id` variants with `true, false` and
`matmul_id_subgroup_*` names in `create_mmqid_int()`).

Correctness after the merge: `test-backend-ops -b Vulkan1` `MUL_MAT`
2928/2928 and `MUL_MAT_ID` 1506/1506, model output unchanged on fixed prompts,
`test-backend-ops` green on all three backends.

## Not carried

- Intra-token prefill speed is still bandwidth and LDS bound; coopmat only
  changes the dense matmul, and the routed experts stay on the IQ-MMQ path.
- The `l` (large) tile is disabled by the PR on Alchemist; enabling it again
  would need a register-pressure fix first.
