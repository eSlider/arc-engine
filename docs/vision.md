# Qwen4 vision — rejected experiments

## `B70_VIT_FAST_FP16` (rejected, 2026-12-15)

`B70_VIT_FAST_FP16=1` is **not deployed** and is not enabled in prod.
Measured 3.73 → 3.85 docs/s (**+3 %**), but the A-prompt quality gate scored
**9/10** against **10/10** for the exact ViT. That gain does not justify the
quality risk on DZH/documents, and a wider quality gate on the prod GPU window
is not worth +3 %. The exact ViT remains the default.

Decision: `vado/arc-engine#117` (epic `vad/e2b-tiler#712`).
