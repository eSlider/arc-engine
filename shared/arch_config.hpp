#pragma once
// --------------------------------------------------------------------------------------
// arch_config.hpp — compile-time device profile.
//
// The kernels in shared/xe2_* were written for Xe2 (Battlemage): 256 GRF, bf16 XMX
// B-tiles of 16x16 with a 16-lane sub-group, 128 KB SLM and 2D block loads. DG2
// (Xe-HPG, Arc A-series) has 128 GRF, 64 KB SLM, an 8-lane XMX sub-group, rejects
// bf16 16x16 B-tiles and has no usable lsc 2D block loads.
//
// The profile is chosen at build time, like llama.cpp's per-architecture AOT builds
// (-DGGML_SYCL_DEVICE_ARCH=dg2 selects sub-group 8 there). scripts/build.sh defines
// B70_ARCH_DG2 when the SYCL target is acm/dg2, so one source tree serves both.
//
// Runtime detection still exists in shared/device.hpp (DeviceCaps) for logging and
// for guards that must fail loudly when binary and device disagree.
// --------------------------------------------------------------------------------------

#if defined(B70_ARCH_DG2)
inline constexpr bool B70_IS_DG2        = true;
inline constexpr int  B70_XMX_SG        = 8;    // lanes per XMX tile
inline constexpr int  B70_GRF           = 128;  // registers per thread
inline constexpr int  B70_SLM_KB        = 64;   // SLM per work-group
inline constexpr bool B70_HAS_2D_LOAD   = false;
inline constexpr bool B70_XMX_FP16_ONLY = true; // no bf16 16x16 B-tiles on DG2
inline constexpr bool B70_HAS_XMX       = false; // DG2 XMX tiles are 8x8x16/SG8 only; engine tiles are 16-wide SG16
#else
inline constexpr bool B70_IS_DG2        = false;
inline constexpr int  B70_XMX_SG        = 16;
inline constexpr int  B70_GRF           = 256;
inline constexpr int  B70_SLM_KB        = 128;
inline constexpr bool B70_HAS_2D_LOAD   = true;
inline constexpr bool B70_XMX_FP16_ONLY = false;
inline constexpr bool B70_HAS_XMX       = true;
#endif
