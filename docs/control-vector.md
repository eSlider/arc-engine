# Control vector (`--cvec`) — residual-stream steering

`b70_engine` can add a GGUF control vector on the Qwen4 residual stream. The
published `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored` package is the same
weights as ours plus such a vector; the vector is applied at runtime and the
weights and tokenizer are not modified.

Opt-in, **default off**. Without the flag the engine launches exactly the same
kernels as before, so greedy `TOKENS` are bit-identical.

## Flags

| flag | meaning |
|---|---|
| `--cvec <file.gguf>[:<coef>]` | control-vector GGUF; `coef` defaults to `1.0` |
| `--cvec-layers <a> <b>` | 0-based trunk layers, inclusive; default `1 .. n_trunk-1` |

Runtime `O cvec_scale_milli <int>` sets the steering strength between requests:
`0` disables it (the direction pointer is `nullptr` on every layer, identical to
no `--cvec`), `1000` (the default) is the loaded scale, up to `4000` scales the
current `s_l` linearly. Without `--cvec` the option is accepted as a no-op.

Example (the published package’s vector on our model):

```sh
b70_engine \
  --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --cards 0,1 --ctx 32768 \
  --cvec /path/to/qwen4-35b-a3b-cvec-nht.gguf:1.0 \
  --cvec-layers 1 39
```

## File format

The vector is a GGUF v3 with `general.architecture = controlvector`,
`controlvector.model_hint = qwen4exp` and `controlvector.layers = 39`. It holds
39 tensors `direction.1 .. direction.39`, each `n_embd = 2048` f32 (unit norm
in the published file, 321 KB total). Layer 0 has no direction; layers past the
trunk are ignored, as in llama.cpp/Strata.

The loader validates the architecture, tensor type (`f32`), width (`n_embd`)
and that at least one direction exists in the requested range. A missing file,
a different model hint, a bad width, a truncated payload or a zero coefficient
is a startup error — the engine refuses to run instead of silently serving
unsteered.

## Math (project mode)

For layer `l` with stored direction `d_l`, after that layer's FFN write every
hyper-connection residual stream `h` becomes

```
v_l = d_l / |d_l|
s_l = coef * |d_l|
h  <- h - s_l (h . v_l) v_l
```

With the published unit directions `s_l = coef`, so `coef = 1` removes the
component along `d_l` exactly. The projection is applied to all four HC
streams per token. It is fused into the existing HC post-combine + RMSNorm
pass (`Xe2`, one work-group per token/stream), so there is no extra residual
read/write on the hot path.

## Implementation

- `shared/cvec.hpp` — host loader (`load_cvec_gguf`), `CvecTable`,
  `cvec_project_ref` reference; no SYCL, tested by the host CPU suite.
- `shared/xe2_ops.hpp` — `launch_hc_cvec_project` and the control-vector branch
  in `HcPostCombineAndNorm2048Kernel` / `launch_hc_post_combine[_and_norm]`.
- `b70-engine/src/models/qwen4_graph.hpp` — loads the table in
  `finish_init_runtime_buffers`, mirrors it to every TP rank, and passes it at
  the FFN combine of each steered layer (flat/single-token, pipelined prefill
  and wide-batch paths all share the same two combine calls).

Attribution: see [NOTICE](../NOTICE). The design is adapted from
`alesha-pro/Strata` (MIT).

## Verification

Host CPU (no GPU):

```sh
g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY shared/test_shared_cpu.cpp -o /tmp/test_shared_cpu
/tmp/test_shared_cpu
```

Covers the loader (unit/layer tables, coefficient, layer range, real published
file when present) and the project math (component removed at `s = 1`,
reflected at `s = 2`, untouched when off), plus the fail-closed cases.

GPU window (does not stop or kill a running engine):

```sh
b70-engine/scripts/parity-cvec.sh \
  --bin build/b70_engine --ref-bin <previous build> \
  --model <Qwen4 shard1> --cvec <cvec-nht.gguf> \
  --cards 0,1 --gen 128
```

The harness checks that cvec OFF is deterministic and, with `--ref-bin`, still
matches the previous binary token-for-token; cvec ON must be deterministic
across runs. The refusal/grammar A/B (10 prompts) and the prose-256 speed
regression (≤ 2 %) are measured in the same window when a live GPU and the
published vector file are available; they are **not** claimed as CI medians.
