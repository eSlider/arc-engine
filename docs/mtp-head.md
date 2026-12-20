# Qwen4 MTP head from a donor GGUF (`--mtp-head`)

Qwen refreshed the Qwen4-35B-A3B MTP drafter weights on **2026-12-07**
without changing the main model. Existing Qwen4 GGUF checkpoints can keep
their old `blk.<N>.*` MTP layer; refreshing the head does not require
re-quantizing or re-downloading the target checkpoint.

`--mtp-head <donor.gguf>` loads the MTP layer from a separate head-only donor
GGUF into the in-memory graph instead of the target's MTP layer. The target
GGUF on disk is never modified. Target verification keeps greedy output
identical; the refreshed head changes draft acceptance, not model quality.

## Workflow

1. Export the refreshed MTP layer as a head-only GGUF. Its tensors use the
   same `blk.<N>.*` names, shapes and GGML types as the target's MTP layer,
   where `N` is the target's trunk layer count
   (`block_count - nextn_predict_layers`; `40` for Qwen4-35B-A3B).
2. Pass the donor with `--mtp-head` when loading the target GGUF:

```bash
b70_engine \
  --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple   /path/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --mtp-head /path/Qwen4-35B-A3B-mtp-head-2026-12-07.gguf \
  --cards 0,1 --ctx 4096 --mtp 1 \
  --prompt "Explain what a GPU is in one paragraph."
```

Without `--mtp-head`, loading and decoding are unchanged.

## Fail-closed donor validation

Validation runs on the host before any weight upload or serve loop:

- the donor must be a readable GGUF;
- if the donor declares `general.architecture`, it must match the target
  (`qwen4exp`);
- the donor must be head-only: every tensor in it must belong to the target's
  MTP layer (`blk.<N>.*`);
- the donor's MTP tensor set must match the target's MTP layer exactly in
  tensor names, dimensions and GGML types; missing, extra, duplicate or
  mismatched tensors are rejected with a clear error.

The donor mapping stays alive for the lifetime of the loaded graph.

## Restrictions

`--mtp-head` applies to Qwen4 (`qwen4exp`) GGUF targets only and requires the
MTP layer to be loaded:

- `--slots 1` (wide-slot mode does not load MTP);
- MTP enabled (do not combine with `--mtp 0`);
- mutually exclusive with `--dflash` and `--xedraft`.

Unsupported architectures and combinations fail closed with an error.
