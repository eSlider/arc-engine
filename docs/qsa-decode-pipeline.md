# QSA sparse decode K/V staging pipeline (`B70_QSA_ATTN_DECODE_PIPE`)

Opt-in `B70_QSA_ATTN_DECODE_PIPE=1` (default `0`) selects
`QsaSparseAttn256XmxQ8DecodePipeKernel` for the small-M (`M = 2..8`)
q8_0/q4v sparse decode/verify path; when the flag is off the existing
`QsaSparseAttn256XmxQ8Kernel<256, true>` is used unchanged. Both kernels are
templated on the V codec (`B70_KV_Q8` or `B70_KV_Q4`; K stays q8_0), and the
GPU test checks the q4v V1/pipe paths against the FP32 shared-KV reference too.

The kernel keeps the V1 BK=16 tile grid, split boundaries and online-softmax
arithmetic, so the partial `(O, max, sum)` and the reduced output are
bit-identical to the V1 decode XMX kernel (GPU test checks `memcmp == 0` for
M=1..8 and splits 32/7). Staging is pipelined:

- the next tile's K and V are prefetched into registers before the QK DPAS;
- both are committed after the score barrier (K over the finished current K
  tile, V into the alternate buffer of a double-buffered V SLM);
- PV reads the current V buffer, so the trailing PV barrier is gone:
  2 WG barriers per tile instead of 4.

ISA/spill (`18 images, 1872 kernels, 3 spilling, total 63488 B`, AOT
`intel_gpu_bmg_g21`): the new kernel is 256 GRF, SIMD16, 0 B spill / 0 B
private / 0 B scratch, SLM 39.75 KiB/WG (was 31 KiB for the single-buffer V1).
The 3 spilling kernels are the pre-existing `GqaFlashAttn256Fa2Kernel` x2 and
the unused 128-GRF `QsaSparseAttn256XmxQ8Kernel<128, false>`.

Microbench (one B580, rank-local geometry n_heads=8/n_kv_heads=1, pos0=60000,
n_top_pool=512, 32 splits; union builder + kernel + reduce):

| shape | shared top-k V1 / pipe | delta | random top-k V1 / pipe | delta |
|---|---:|---:|---:|---:|
| M=2 | 0.0508 / 0.0492 ms | +3.0 % | 0.0632 / 0.0606 ms | +4.2 % |
| M=3 | 0.0534 / 0.0518 ms | +3.1 % | 0.0781 / 0.0750 ms | +4.0 % |
| M=5 | 0.0576 / 0.0561 ms | +2.6 % | 0.1039 / 0.0980 ms | +5.7 % |
| M=8 | 0.0604 / 0.0587 ms | +2.7 % | 0.1336 / 0.1269 ms | +5.0 % |

Engine decode profile (`B70_PROF:decode`, prod flags, ctx 262144, q8_0,
balanced, MTP4 adaptive), `qsa_attn` ms/step V1 -> pipe:
16K 0.551 -> 0.525 (-4.7 %), 32K 0.626 -> 0.597 (-4.6 %),
64K 0.718 -> 0.685 (-4.6 %), 128K 0.835 -> 0.803 (-3.8 %).

Unprofiled end-to-end A/B (3 interleaved runs, medians, same binary env 0/1):
60K MTP4 adaptive 644.16 -> 642.29 ms (+0.29 %), 4K 591.17 -> 590.15 ms
(+0.17 %). Greedy TOKENS md5 and lossless f16 fixtures (`rep`, `nat`, `short`,
60K) are identical; dense/short-context paths are untouched. The end-to-end
gain is below the +1..3 % expectation of because the prior QSA decode XMX
switch already reduced `qsa_attn` to 2.8..4.4 % of wall; default stays off.
