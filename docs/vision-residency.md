# Vision weight residency: `--vision-residency vram|ram`

The Qwen4 image encoder (`qwen3vl_merger` ViT) can keep its weights resident in VRAM (the
default) or in host RAM, streaming one weight group at a time through a small VRAM arena
while an image encodes. The opt-in `ram` mode trades VRAM for host RAM and per-image copy
time and does not change the encoder math.

## Interface

- `--vision-residency vram|ram` (default `vram`), environment default
  `B70_QWEN4_VISION_RESIDENCY`. The flag wins over the environment.
- The flag fails closed (exit 2) on an unknown value, when it is passed without
  `--vision <mmproj.gguf>`, and on a target that is not `qwen4exp`. The environment
  value is ignored for text-only runs and is validated only when an encoder is attached.
- `--print-dispatch` reports `vision_residency=none|vram|ram`.

## How the `ram` path works

`b70-engine/src/models/qwen35_vision_residency.hpp` is the GPU-free planner; the encoder
applies it and measures every tensor against its planned slot before copying.

- All weights live in one host buffer, pinned host USM (`sycl::malloc_host`) when the
  driver provides it, otherwise a pageable fallback. The buffer is `[stem | 27 blocks |
  merger]`; every tensor is 64-byte aligned, and matrix sizes use the real GGUF dtypes
  (F16/BF16/F32). Patch weights are dequantized and summed on the host into F32 buffers
  exactly as the `vram` path does.
- Default `mmproj-F16.gguf` (27 blocks, D=1152, FF=4304, output 2048, 576 max merged rows):

  | item | bytes | MiB |
  | --- | ---: | ---: |
  | host weights | 906,507,200 | 864.5 |
  | stem group | 21,404,160 | 20.4 |
  | one block group | 30,508,352 | 29.1 |
  | merger group (= VRAM arena) | 61,377,536 | 58.5 |
  | persistent encode scratch | 126,443,520 | 120.6 |
  | `ram` persistent VRAM (scratch only) | 126,443,520 | 120.6 |
  | `ram` peak VRAM (scratch + arena) | 187,821,056 | 179.1 |
  | `vram` persistent VRAM (weights + scratch) | 1,032,950,720 | 985.1 |

- During an encode the encoder stages the stem, each of the 27 blocks, and the merger in
  order through one VRAM arena sized to the largest group. Copies and kernels share the
  in-order queue; the arena is allocated per encode and released after it (also on a
  throw), so no vision weight stays in VRAM between images.
- `ram` checks `/proc/meminfo` `MemAvailable` against `host_bytes + 1 GiB` headroom and
  fails closed with the measured values and the `vram` fallback in the error message.
- `B70_VIT_PREPACK=1` is supported with `ram`: matrices are packed on the host buffer and
  staged packed, with the same size plan. `B70_VISION_DEV_MB=0` continues to skip the
  picture slab. The graph reserves the transient arena when sizing the slab and its
  external-card busy check uses the ram encode peak instead of the full weight footprint.

## Measurements

Arc B580 card 2, production engine stopped, `mmproj-F16.gguf` (27-block `qwen3vl_merger`
tower), `vit_encode_bench` synthetic 1024x768 and 512x512 RGB inputs; median of 15 warm
same-geometry encodes. `rows.bin` for `vram`, `ram`, both `B70_VIT_PREPACK=1` runs and a
pre-change `gh/main` baseline are byte-identical:
SHA-256 `f5a65987c43c6190f02ea9e2de0a009df5f17d5c8970b9bb6a83411f8795f7f7`
(`ndiff=0`). Per-size output digests also match (`f7e48dc0…` 1024x768, `fdbe4e93…`
512x512) for every run.

| mode | load | persistent DEVICE_BYTES | free VRAM after load | 1024x768 cold / warm | 512x512 cold / warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vram` | 0.668 s | 1,032,950,720 B | 10,930 MiB | 0.1133 / 0.1127 s | 0.0447 / 0.0455 s |
| `ram` | 0.300 s | 126,443,520 B | 11,605 MiB | 0.2483 / 0.2445 s | 0.1764 / 0.1763 s |
| `ram` + prepack | 0.455 s | 126,443,520 B | 11,605 MiB | 0.2527 / 0.2492 s | 0.1793 / 0.1791 s |

- Persistent VRAM drops by 906,507,200 B (864.5 MiB / 0.844 GiB); peak encode VRAM drops
  by 845,129,664 B (806.0 MiB / 0.787 GiB). Free VRAM reported by the driver's
  `free_memory` query moved by +675 MiB between runs; `DEVICE_BYTES` is the exact allocator
  charge.
- The `ram` path adds a constant ~131 ms per encode for both image sizes because it streams
  all 864.5 MiB of weights each time (warm encode is ~2.2x at 1024x768, ~3.9x at 512x512).
  Picture-cache hits skip the encode entirely and reply `cached`.
- The GPU reports a 2.5 GT/s x1 PCIe link on all three cards (`lspci`/sysfs
  `current_link_speed`), but `gate0_h2d_bench` measured 7,035.7 MB/s H2D and 7,115.5 MB/s
  D2H streaming on card 2, matching the ~6.9 GB/s effective weight copy (`906.5 MB /
  ~0.13 s`). Do not extrapolate per-image cost from the reported link speed alone; measure
  on the target host.
- Engine smoke on the same card: `--vision-residency ram` with `B70_VISION_DEV_MB=0`
  loaded the encoder and generated tokens; the load line reported `VRAM=16.37 GiB` versus
  `17.21 GiB` with `vram` and `16.25 GiB` without vision (`-0.84 GiB`). A serve `I` image
  request with the default slab (`device_out` path) replied `@@IMG 0 256 … 0.225` and a
  repeated request replied `cached`.

## Tests and reproduce

```bash
# Host-only planner test (no GPU / no SYCL), also run by CI static
g++ -std=c++20 -O2 -Wall -Wextra -Werror \
    b70-engine/tests/qwen35_vision_residency_cpu_test.cpp -o /tmp/qwen35_vision_residency_cpu_test
/tmp/qwen35_vision_residency_cpu_test

# GPU A/B (AOT G21, isolated card)
/tmp/vit_encode_bench /path/mmproj-F16.gguf 2 /tmp/vram.bin
B70_QWEN4_VISION_RESIDENCY=ram /tmp/vit_encode_bench /path/mmproj-F16.gguf 2 /tmp/ram.bin
cmp /tmp/vram.bin /tmp/ram.bin
```
