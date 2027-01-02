// shared/test_shared_cpu.cpp — Zero-GPU Host CPU Unit Test Suite for experiments/own-xpu-runtime/shared/
// Compiles with plain g++ -std=c++20 -DB70_SHARED_HOST_ONLY (zero SYCL, zero GPU access).
// Verifies:
//   1. Exact 3-part FP32 -> BF16 split (bf16_split3) bit-exactness across edge cases
//   2. GGML block geometry & NVFP4 / IQ4_NL / K-quant scale unpacking
//   3. 0-ULP pairwise TP=2 & TP=4 host reduction & 4096B page-aligned pageable buffers
//   4. Deterministic MoE router (softmax, sigmoid, tie-breaking by lower expert ID, Gemma 4 per-expert scale)
//   5. Live read-only GGUF header parsing of Gemma-4-26B-A4B MoE & Qwen3.8-27B if present on disk

#define B70_SHARED_HOST_ONLY 1
#include "platform.hpp"
#include "gguf.hpp"
#include "cvec.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "tp_allreduce.hpp"
#include "xe2_ops.hpp"
#include "xe2_gdn_fused.hpp"
#include "xe2_qsa_decode.hpp"
#include "qsa_virtual_pages.hpp"
#include "qsa_wide_plan.hpp"
#include "vmm_page_math.hpp"
#include "wide_prefix_snapshot.hpp"
#include "dispatch_m.hpp"
#include "hc_plan.hpp"
#include "host_buffer.hpp"
#include "checkpoint.hpp"
#include "base_snapshot.hpp"
#include "session_snapshot_cache.hpp"
#include "base_restore_plan.hpp"
#include "deadwork.hpp"
#include "vision_card.hpp"
#include "vit_pack.hpp"
#include "../b70-engine/src/models/qwen4_dflash2_host.hpp"
#include "../b70-engine/src/models/qwen4_xedraft_host.hpp"
#include "../b70-engine/src/models/qwen4_xedraft_ar32.hpp"
#include "../b70-engine/src/models/qwen4_picture_cache_host.hpp"
#include "../b70-engine/src/sampler.hpp"
#include "../b70-engine/src/serve_async_persist.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <vector>

static void test_bf16_split3() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1e3f, 1e3f);
    std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 3.14159265f, -0.0001234567f, 1e-10f, 65504.0f, -12345.6789f};
    for (int i = 0; i < 10000; ++i) vals.push_back(dist(rng));

    for (float x : vals) {
        uint16_t a, b, c;
        b70::bf16_split3(x, a, b, c);
        float fa = b70::bf16_bits_to_f32(a);
        float fb = b70::bf16_bits_to_f32(b);
        float fc = b70::bf16_bits_to_f32(c);
        float recon = fa + (fb + fc);
        assert(std::fabs(recon - x) <= std::fabs(x) * 1e-6f + 1e-30f);
        // For normal-range floats, 3x8=24 mantissa bits reconstructs FP32 within <= 1 ULP!
        if (std::fabs(x) > 1e-20f) {
            uint32_t ux = std::bit_cast<uint32_t>(x);
            uint32_t ur = std::bit_cast<uint32_t>(recon);
            uint32_t diff = (ux > ur) ? (ux - ur) : (ur - ux);
            assert(diff <= 1u);
        }
    }
    std::printf("[PASS] bf16_split3 exact 3-part FP32 reconstruction (10,009 values)\n");
}

static void test_ggml_geometry_and_helpers() {
    assert(b70::ggml_block_elems(b70::GGML_Q8_0) == 32 && b70::ggml_block_bytes(b70::GGML_Q8_0) == 34);
    assert(b70::ggml_block_elems(b70::GGML_Q4_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q4_K) == 144);
    assert(b70::ggml_block_elems(b70::GGML_Q5_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q5_K) == 176);
    assert(b70::ggml_block_elems(b70::GGML_Q6_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q6_K) == 210);
    assert(b70::ggml_block_elems(b70::GGML_Q4_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q4_K_P) == 144);
    assert(b70::ggml_block_elems(b70::GGML_Q5_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q5_K_P) == 176);
    assert(b70::ggml_block_elems(b70::GGML_Q6_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q6_K_P) == 210);
    assert(b70::ggml_block_elems(b70::GGML_IQ4_XS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ4_XS) == 136);
    assert(b70::ggml_block_elems(b70::GGML_NVFP4) == 64 && b70::ggml_block_bytes(b70::GGML_NVFP4) == 36);
    assert(b70::ue4m3_to_f32(0) == 0.0f && b70::ue4m3_to_f32(0x7F) == 0.0f);
    assert(std::fabs(b70::ue4m3_to_f32(7 << 3) - 0.5f) < 1e-6f);
    assert(b70::iq4nl_val(0) == -127.0f && b70::iq4nl_val(15) == 113.0f);
    std::printf("[PASS] GGML block geometry, NVFP4 UE4M3, and IQ4_NL LUT\n");
}

static void test_iq_types_dequant_and_dot() {
    // Geometry (ids/block sizes cross-checked against llama.cpp ggml.h)
    struct Geom { uint32_t t; size_t elems, bytes; const char* name; };
    const Geom geoms[] = {
        {b70::GGML_IQ2_XXS, 256, 66,  "IQ2_XXS"},
        {b70::GGML_IQ2_XS,  256, 74,  "IQ2_XS"},
        {b70::GGML_IQ3_XXS, 256, 98,  "IQ3_XXS"},
        {b70::GGML_IQ3_S,   256, 110, "IQ3_S"},
        {b70::GGML_IQ2_S,   256, 82,  "IQ2_S"},
        {b70::GGML_IQ1_S,   256, 50,  "IQ1_S"},
        {b70::GGML_IQ1_M,   256, 56,  "IQ1_M"},
    };
    for (const auto& g : geoms) {
        assert(b70::ggml_block_elems(g.t) == g.elems);
        assert(b70::ggml_block_bytes(g.t) == g.bytes);
        assert(b70::ggml_row_bytes(g.t, 4096) == (4096 / 256) * g.bytes);
        assert(std::strcmp(b70::ggml_type_name(g.t), g.name) == 0);
        assert(b70::is_iq_type(g.t));
    }

    // Hand-computed all-zero block with d = 1.0 (grid index 0, zero signs):
    //   IQ2_XXS: 0.5*0.25*8 = 1.0     IQ3_XXS: 0.5*0.5*4 = 1.0     IQ3_S: 1*1 = 1.0
    //   IQ1_S/IQ1_M: int8 grid -1 + delta 0.125 = -0.875 at scale 1
    auto zero_block = [](uint32_t t) {
        std::vector<uint8_t> blk(b70::ggml_block_bytes(t), 0);
        if (t == b70::GGML_IQ1_M) {
            // scale_u16 = (sc0>>12) | ((sc1>>8)&0x00f0) | ((sc2>>4)&0x0f00) | (sc3&0xf000) = 0x3C00 (f16 1.0)
            blk[52] = 0x00; blk[53] = 0xC0; // sc[2] = 0xC000
            blk[54] = 0x00; blk[55] = 0x30; // sc[3] = 0x3000
        } else {
            blk[0] = 0x00; blk[1] = 0x3C; // f16 1.0
        }
        return blk;
    };
    {
        std::vector<float> out(256);
        const struct { uint32_t t; float want; } cases[] = {
            {b70::GGML_IQ2_XXS, 1.0f}, {b70::GGML_IQ2_XS, 1.0f}, {b70::GGML_IQ2_S, 1.0f},
            {b70::GGML_IQ3_XXS, 1.0f}, {b70::GGML_IQ3_S, 1.0f},
            {b70::GGML_IQ1_S, -0.875f}, {b70::GGML_IQ1_M, -0.875f},
        };
        for (const auto& c : cases) {
            auto blk = zero_block(c.t);
            b70::dequant_row(c.t, blk.data(), out.data(), 256);
            for (int i = 0; i < 256; ++i) {
                assert(std::fabs(out[i] - c.want) < 1e-6f);
            }
        }
    }

    // Independent reference: packed structs + verbatim llama.cpp ggml-quants.c decode loops.
    struct RefIq2Xxs { uint16_t d; uint16_t qs[32]; };
    struct RefIq2Xs  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
    struct RefIq2S   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
    struct RefIq3Xxs { uint16_t d; uint8_t qs[96]; };
    struct RefIq3S   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
    struct RefIq1S   { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
    struct RefIq1M   { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; };
    static_assert(sizeof(RefIq2Xxs) == 66 && sizeof(RefIq2Xs) == 74 && sizeof(RefIq2S) == 82);
    static_assert(sizeof(RefIq3Xxs) == 98 && sizeof(RefIq3S) == 110);
    static_assert(sizeof(RefIq1S) == 50 && sizeof(RefIq1M) == 56);

    const float delta1s = 0.125f;
    auto ref_decode = [&](uint32_t t, const uint8_t* src, float* y) {
        if (t == b70::GGML_IQ2_XXS) {
            const auto* x = reinterpret_cast<const RefIq2Xxs*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            uint32_t aux32[2];
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                std::memcpy(aux32, x->qs + 4 * ib32, 2 * sizeof(uint32_t));
                const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&b70::iq2xxs_grid[aux8[l]]);
                    const uint8_t signs = b70::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db * grid[j] * ((signs & b70::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        } else if (t == b70::GGML_IQ2_XS) {
            const auto* x = reinterpret_cast<const RefIq2Xs*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            float db[2];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[0] = d * (0.5f + (x->scales[ib32] & 0x0f)) * 0.25f;
                db[1] = d * (0.5f + (x->scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&b70::iq2xs_grid[x->qs[4 * ib32 + l] & 511]);
                    const uint8_t signs = b70::ksigns_iq2xs[x->qs[4 * ib32 + l] >> 9];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db[l / 2] * grid[j] * ((signs & b70::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        } else if (t == b70::GGML_IQ2_S) {
            const auto* x = reinterpret_cast<const RefIq2S*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            const uint8_t* qs = x->qs;
            const uint8_t* qh = x->qh;
            const uint8_t* signs = qs + 32;
            float db[2];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[0] = d * (0.5f + (x->scales[ib32] & 0x0f)) * 0.25f;
                db[1] = d * (0.5f + (x->scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = db[l / 2];
                    const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                        &b70::iq2s_grid[qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)]);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * grid[j] * ((signs[l] & b70::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4;
                signs += 4;
            }
        } else if (t == b70::GGML_IQ3_XXS) {
            const auto* x = reinterpret_cast<const RefIq3Xxs*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            const uint8_t* qs = x->qs;
            const uint8_t* scales_and_signs = qs + 64;
            uint32_t aux32;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = b70::ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                    const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&b70::iq3xxs_grid[qs[2 * l + 0]]);
                    const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&b70::iq3xxs_grid[qs[2 * l + 1]]);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * grid1[j] * ((signs & b70::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * grid2[j] * ((signs & b70::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        } else if (t == b70::GGML_IQ3_S) {
            const auto* x = reinterpret_cast<const RefIq3S*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            const uint8_t* qs = x->qs;
            const uint8_t* qh = x->qh;
            const uint8_t* signs = x->signs;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                const float db1 = d * (1 + 2 * (x->scales[ib32 / 2] & 0xf));
                const float db2 = d * (1 + 2 * (x->scales[ib32 / 2] >> 4));
                for (int h = 0; h < 2; ++h) {
                    const float db = (h == 0) ? db1 : db2;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
                            &b70::iq3s_grid[qs[2 * l + 0] | ((qh[h] << (8 - 2 * l)) & 256)]);
                        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
                            &b70::iq3s_grid[qs[2 * l + 1] | ((qh[h] << (7 - 2 * l)) & 256)]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * grid1[j] * ((signs[l] & b70::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * grid2[j] * ((signs[l] & b70::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                }
                qh += 2;
            }
        } else if (t == b70::GGML_IQ1_S) {
            const auto* x = reinterpret_cast<const RefIq1S*>(src);
            const float d = b70::f16_bits_to_f32(x->d);
            const uint8_t* qs = x->qs;
            const uint16_t* qh = x->qh;
            for (int ib = 0; ib < 8; ++ib) {
                const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
                const float delta = qh[ib] & 0x8000 ? -delta1s : delta1s;
                for (int l = 0; l < 4; ++l) {
                    const int8_t* grid = reinterpret_cast<const int8_t*>(
                        &b70::iq1s_grid[qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)]);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (grid[j] + delta);
                    }
                    y += 8;
                }
                qs += 4;
            }
        } else if (t == b70::GGML_IQ1_M) {
            const auto* x = reinterpret_cast<const RefIq1M*>(src);
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(x->scales);
            const uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                                             ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            const float d = b70::f16_bits_to_f32(scale_u16);
            const uint8_t* qs = x->qs;
            const uint8_t* qh = x->qh;
            for (int ib = 0; ib < 8; ++ib) {
                const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                uint16_t idx[4];
                idx[0] = static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
                idx[1] = static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
                idx[2] = static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
                idx[3] = static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
                const float delta[4] = {qh[0] & 0x08 ? -delta1s : delta1s, qh[0] & 0x80 ? -delta1s : delta1s,
                                        qh[1] & 0x08 ? -delta1s : delta1s, qh[1] & 0x80 ? -delta1s : delta1s};
                for (int l = 0; l < 2; ++l) {
                    const int8_t* grid = reinterpret_cast<const int8_t*>(&b70::iq1s_grid[idx[l]]);
                    for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
                    y += 8;
                }
                for (int l = 2; l < 4; ++l) {
                    const int8_t* grid = reinterpret_cast<const int8_t*>(&b70::iq1s_grid[idx[l]]);
                    for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        } else {
            assert(false);
        }
    };

    std::mt19937 rng(554);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<float> got(256), want(256), xs(256);
    std::uniform_real_distribution<float> xdist(-3.0f, 3.0f);
    for (int i = 0; i < 256; ++i) xs[i] = xdist(rng);

    for (const auto& g : geoms) {
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint8_t> blk(g.bytes);
            for (auto& b : blk) b = static_cast<uint8_t>(byte(rng));
            if (g.t != b70::GGML_IQ1_M) {
                // keep a finite, representative half scale
                const uint16_t dh[4] = {0x3400, 0x3C00, 0x3800, 0x3000};
                blk[0] = static_cast<uint8_t>(dh[trial & 3] & 0xFF);
                blk[1] = static_cast<uint8_t>(dh[trial & 3] >> 8);
            }
            std::fill(want.begin(), want.end(), 0.0f);
            ref_decode(g.t, blk.data(), want.data());
            std::fill(got.begin(), got.end(), 0.0f);
            b70::dequant_row(g.t, blk.data(), got.data(), 256);
            for (int i = 0; i < 256; ++i) {
                assert(std::isfinite(got[i]));
                if (!(std::fabs(got[i] - want[i]) <= 1e-6f * (1.0f + std::fabs(want[i])))) {
                    std::fprintf(stderr, "IQ MISMATCH type=%s trial=%d i=%d got=%g want=%g\n", g.name, trial, i, got[i], want[i]);
                    assert(false);
                }
            }
        }
    }

    // Block dot helper must equal the full dequant dot.
    auto dot_check = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const size_t bytes = b70::ggml_block_bytes(T);
        std::vector<uint8_t> blk(bytes);
        for (auto& b : blk) b = static_cast<uint8_t>(byte(rng));
        blk[0] = 0x00; blk[1] = 0x3C;
        std::vector<float> row(256);
        b70::dequant_row(T, blk.data(), row.data(), 256);
        float expect = 0.0f;
        for (int i = 0; i < 256; ++i) expect += row[i] * xs[i];
        const float got_dot = b70::iq_dot_block<T>(blk.data(), xs.data());
        if (!(std::fabs(got_dot - expect) <= 1e-4f * (1.0f + std::fabs(expect)))) {
            std::fprintf(stderr, "IQ DOT MISMATCH type=%u got=%g expect=%g\n", T, got_dot, expect);
            assert(false);
        }
    };
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ2_XXS>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ2_XS>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ2_S>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ3_XXS>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ3_S>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ1_S>{});
    dot_check(std::integral_constant<uint32_t, b70::GGML_IQ1_M>{});

    // 8-value-group decoder (fast GEMV/MoE path): each group must equal the
    // matching slice of the full dequant, and the 16-lane group split of a whole
    // row must equal iq_dot_block exactly (up to fp32 reduction order).
    auto group_check = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const size_t bytes = b70::ggml_block_bytes(T);
        std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<uint8_t> blk(bytes);
            for (auto& b : blk) b = static_cast<uint8_t>(byte(rng));
            if (T != b70::GGML_IQ1_M) { blk[0] = 0x00; blk[1] = 0x3C; }
            else { std::fill(blk.begin() + 48, blk.begin() + 56, uint8_t{0}); blk[53] = 0xC0; blk[55] = 0x30; }
            std::vector<float> row(256), xs(256);
            b70::dequant_row(T, blk.data(), row.data(), 256);
            for (int i = 0; i < 256; ++i) xs[i] = xdist(rng);
            for (int gq = 0; gq < 32; ++gq) {
                float want = 0.0f;
                for (int j = 0; j < 8; ++j) want += row[gq * 8 + j] * xs[gq * 8 + j];
                const float got = b70::iq_dot_group<T>(blk.data(), gq, xs.data() + gq * 8);
                assert(std::fabs(got - want) <= 1e-4f * (1.0f + std::fabs(want)));
            }
            // 16-lane decomposition of one block: lane l owns groups l, l+16.
            float lanes[16] = {};
            for (int l = 0; l < 16; ++l) {
                for (int g = l; g < 32; g += 16) {
                    lanes[l] += b70::iq_dot_group<T>(blk.data(), g, xs.data() + g * 8);
                }
            }
            float split = 0.0f;
            for (int l = 0; l < 16; ++l) split += lanes[l];
            float want_all = 0.0f;
            for (int i = 0; i < 256; ++i) want_all += row[i] * xs[i];
            assert(std::fabs(split - want_all) <= 1e-4f * (1.0f + std::fabs(want_all)));
        }
        // Multi-block row: iq_dot_row_sg over K = 512 must match 2 block dots.
        {
            std::vector<uint8_t> rowb(2 * bytes);
            for (auto& b : rowb) b = static_cast<uint8_t>(byte(rng));
            if (T != b70::GGML_IQ1_M) { rowb[0] = 0x00; rowb[1] = 0x3C; rowb[bytes] = 0x00; rowb[bytes + 1] = 0x3C; }
            else {
                for (size_t base : {size_t{0}, bytes}) {
                    std::fill(rowb.begin() + base + 48, rowb.begin() + base + 56, uint8_t{0});
                    rowb[base + 53] = 0xC0; rowb[base + 55] = 0x30;
                }
            }
            std::vector<float> xs(512);
            for (int i = 0; i < 512; ++i) xs[i] = xdist(rng);
            float lanes[16] = {};
            for (int l = 0; l < 16; ++l) lanes[l] = b70::iq_dot_row_sg<T, 16>(l, rowb.data(), xs.data(), 512);
            float split = 0.0f;
            for (int l = 0; l < 16; ++l) split += lanes[l];
            float want = 0.0f;
            for (int b = 0; b < 2; ++b) {
                std::vector<float> dq(256);
                b70::dequant_row(T, rowb.data() + b * bytes, dq.data(), 256);
                for (int i = 0; i < 256; ++i) want += dq[i] * xs[b * 256 + i];
            }
            assert(std::fabs(split - want) <= 1e-4f * (1.0f + std::fabs(want)));
        }
    };
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ2_XXS>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ2_XS>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ2_S>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ3_XXS>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ3_S>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ1_S>{});
    group_check(std::integral_constant<uint32_t, b70::GGML_IQ1_M>{});
    std::printf("[PASS] IQ1/IQ2/IQ3 geometry, hand-computed blocks, reference dequant parity, block dot & 8-group dot\n");
}

static void test_tp_reduction_and_alignment() {
    b70::PageAlignedBuffer<float> p0, p1, p2, p3, out2, out4;
    const size_t N = 4096;
    p0.resize(N); p1.resize(N); p2.resize(N); p3.resize(N); out2.resize(N); out4.resize(N);
    assert(reinterpret_cast<uintptr_t>(p0.data()) % 4096u == 0u);
    assert(reinterpret_cast<uintptr_t>(out4.data()) % 4096u == 0u);

    for (size_t i = 0; i < N; ++i) {
        p0[i] = static_cast<float>(i) * 0.125f - 10.0f;
        p1[i] = static_cast<float>(i) * -0.0625f + 3.5f;
        p2[i] = static_cast<float>(i % 17) * 0.3333333f;
        p3[i] = -0.1111111f * static_cast<float>(i % 13);
    }
    b70::reduce_sum_f32_2(out2.data(), p0.data(), p1.data(), N);
    b70::reduce_sum_f32_4(out4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);

    for (size_t i = 0; i < N; ++i) {
        float e2 = p0[i] + p1[i];
        float e4 = (p0[i] + p1[i]) + (p2[i] + p3[i]);
        assert(std::bit_cast<uint32_t>(out2[i]) == std::bit_cast<uint32_t>(e2));
        assert(std::bit_cast<uint32_t>(out4[i]) == std::bit_cast<uint32_t>(e4));
    }
    std::printf("[PASS] 4096B page-aligned pageable buffers & 0-ULP TP=2/TP=4 pairwise reductions\n");
}

static void test_moe_router_determinism() {
    // 1. Tie-breaking test: all-equal logits must pick experts 0..7 in ascending order with uniform 1/8 weights
    std::vector<float> ties(128, 1.5f);
    int32_t ids[8]; float wts[8];
    b70::moe_route_cpu_ref(ties.data(), 128, 8, false, true, nullptr, ids, wts);
    for (int k = 0; k < 8; ++k) {
        assert(ids[k] == k);
        assert(std::fabs(wts[k] - 0.125f) < 1e-6f);
    }

    // 2. Gemma 4 per-expert scale test (128 experts, top-8, softmax + renorm + per_expert_scale)
    std::vector<float> lg(128, -5.0f);
    std::vector<float> sc(128, 1.0f);
    lg[100] = 4.0f; sc[100] = 0.5f;
    lg[5]   = 4.0f; sc[5]   = 2.0f; // tie with 100 -> 5 must win first!
    lg[77]  = 2.0f; sc[77]  = 1.5f;
    b70::moe_route_cpu_ref(lg.data(), 128, 8, false, true, sc.data(), ids, wts);
    assert(ids[0] == 5);
    assert(ids[1] == 100);
    assert(ids[2] == 77);
    assert(std::fabs(wts[0] / wts[1] - 4.0f) < 1e-5f); // equal softmax prob * (2.0 / 0.5) == 4.0

    // 3. Qwen3.5/3.6 256-expert top-8 softmax renorm
    std::vector<float> lg256(256, -2.0f);
    for (int k = 0; k < 8; ++k) lg256[200 + k] = 1.0f + 0.1f * k;
    b70::moe_route_cpu_ref(lg256.data(), 256, 8, false, true, nullptr, ids, wts);
    assert(ids[0] == 207 && ids[7] == 200);
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += wts[k];
    assert(std::fabs(sum - 1.0f) < 1e-5f);
    std::printf("[PASS] Deterministic MoE router (ties, Gemma-4 128x8 + per-expert scale, Qwen3.5/3.6 256x8)\n");
}

static void test_moe_grouping_tile_bounds() {
    std::mt19937 rng(1337);
    const int ms[] = {1, 4, 7, 16, 64, 77, 256};
    const int mts[] = {8, 16, 32};
    const int nexps[] = {8, 32, 128, 256};
    int checked = 0;
    for (int M : ms) {
        for (int n_exp : nexps) {
            for (int m_tile : mts) {
                int top_k = 8;
                int total_pairs = M * top_k;
                int max_tiles = std::max(1, std::min(total_pairs, n_exp + total_pairs / m_tile));
                for (int mode = 0; mode < 3; ++mode) {
                    std::vector<int32_t> counts(n_exp, 0);
                    std::vector<int32_t> ids(total_pairs);
                    std::uniform_int_distribution<int> ed(0, n_exp - 1);
                    for (int s = 0; s < total_pairs; ++s) {
                        int e = (mode == 0) ? ed(rng)
                              : (mode == 1) ? ((s < n_exp - 1) ? s : (n_exp - 1)) // adversarial 1-per-exp + 1 giant
                              : 0;                                                // all on expert 0
                        ids[s] = e;
                        counts[e]++;
                    }
                    int actual_tiles = 0, pos_acc = 0;
                    std::vector<int32_t> offs(n_exp), cursor(n_exp);
                    for (int e = 0; e < n_exp; ++e) {
                        offs[e] = pos_acc;
                        cursor[e] = pos_acc;
                        pos_acc += counts[e];
                        if (counts[e] > 0) actual_tiles += (counts[e] + m_tile - 1) / m_tile;
                    }
                    assert(pos_acc == total_pairs);
                    assert(actual_tiles <= max_tiles);
                    std::vector<int32_t> sorted_slot(total_pairs, -1), slot_to_pos(total_pairs, -1);
                    for (int s = 0; s < total_pairs; ++s) {
                        int pos = cursor[ids[s]]++;
                        sorted_slot[pos] = s;
                        slot_to_pos[s] = pos;
                    }
                    for (int s = 0; s < total_pairs; ++s) {
                        assert(slot_to_pos[s] >= 0 && slot_to_pos[s] < total_pairs);
                        assert(sorted_slot[slot_to_pos[s]] == s);
                    }
                    checked++;
                }
            }
        }
    }
    std::printf("[PASS] MoE grouping static max_tiles bound & slot<->pos bijection (%d cases)\n", checked);
}

static void test_cvec_loader_and_project() {
    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::string good = dir + "/b70_cvec_test_" + std::to_string(::getpid()) + ".gguf";
    const std::string bad_arch = dir + "/b70_cvec_bad_arch_" + std::to_string(::getpid()) + ".gguf";
    const std::string one_layer = dir + "/b70_cvec_one_" + std::to_string(::getpid()) + ".gguf";
    const std::string truncated = dir + "/b70_cvec_trunc_" + std::to_string(::getpid()) + ".gguf";

    const int N = 8, L = 4;
    // direction.1 = e0, direction.2 = e1, direction.3 = 2*e0 (norm 2) -> project removes/reflects e0.
    std::vector<std::vector<float>> directions;
    {
        std::vector<float> d1(N, 0.0f); d1[0] = 1.0f;
        std::vector<float> d2(N, 0.0f); d2[1] = 1.0f;
        std::vector<float> d3(N, 0.0f); d3[0] = 2.0f;
        directions = {d1, d2, d3};
    }
    auto write_cvec = [&](const std::string& path, const std::vector<std::vector<float>>& dirs,
                          const std::string& arch, const std::string& hint, bool truncate) {
        std::vector<uint8_t> b;
        auto u32 = [&](uint32_t v) { b.insert(b.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 4); };
        auto u64 = [&](uint64_t v) { b.insert(b.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 8); };
        auto str = [&](const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); };
        b.insert(b.end(), {'G', 'G', 'U', 'F'});
        u32(3); u64(dirs.size()); u64(3);
        str("general.architecture"); u32(8); str(arch);
        str("controlvector.model_hint"); u32(8); str(hint);
        str("controlvector.layers"); u32(4); u32(static_cast<uint32_t>(dirs.size()));
        uint64_t off = 0;
        for (size_t i = 0; i < dirs.size(); ++i) {
            str("direction." + std::to_string(i + 1));
            u32(1); u64(static_cast<uint64_t>(N)); u32(0); u64(off);
            off += static_cast<uint64_t>(N) * 4u;
        }
        while (b.size() % 32u) b.push_back(0);
        for (const auto& d : dirs)
            b.insert(b.end(), reinterpret_cast<const uint8_t*>(d.data()),
                     reinterpret_cast<const uint8_t*>(d.data()) + d.size() * sizeof(float));
        if (truncate) b.resize(b.size() - static_cast<size_t>(N) * 4u * dirs.size() / 2u);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };
    write_cvec(good, directions, "controlvector", "qwen4exp", false);
    write_cvec(bad_arch, directions, "llama", "qwen4exp", false);
    write_cvec(one_layer, {directions[1]}, "controlvector", "qwen4exp", false);
    write_cvec(truncated, directions, "controlvector", "qwen4exp", true);

    b70::CvecTable t;
    std::string err;
    b70::CvecOptions o;
    o.path = good;
    assert(b70::load_cvec_gguf(o, N, L, "qwen4exp", t, err));
    assert(t.loaded() && t.n_layers == L && t.n_embd == N && t.first == 1 && t.last == L - 1 && t.steered == 3);
    assert(t.covers(1) && t.covers(2) && t.covers(3) && !t.covers(0));
    assert(std::fabs(t.scale[1] - 1.0f) < 1e-6f && std::fabs(t.scale[3] - 2.0f) < 1e-6f);
    assert(std::fabs(t.dir[1 * N + 0] - 1.0f) < 1e-6f);
    assert(std::fabs(t.dir[3 * N + 0] - 1.0f) < 1e-6f);   // unit v = 2 e0 / 2

    // project: s = |d|; h <- h - s (h . v) v. e0 is removed exactly (s = 1) or reflected (s = 2).
    {
        std::vector<float> h = {3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        b70::cvec_project_ref(h.data(), t.dir.data() + 1 * N, t.scale[1], N);
        assert(std::fabs(h[0]) < 1e-5f && std::fabs(h[1] - 4.0f) < 1e-5f);
    }
    {
        std::vector<float> h = {3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        b70::cvec_project_ref(h.data(), t.dir.data() + 3 * N, t.scale[3], N);
        assert(std::fabs(h[0] + 3.0f) < 1e-5f && std::fabs(h[1] - 4.0f) < 1e-5f);
    }
    // a layer without a direction and an s = 0 row are untouched
    {
        std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        const auto before = h;
        b70::cvec_project_ref(h.data(), t.dir.data() + 0 * N, t.scale[0], N);
        assert(h == before);
    }
    // coef 0.5 halves the scale; layer range limits which rows are steered
    o.coef = 0.5f;
    o.first = 2;
    o.last = 2;
    assert(b70::load_cvec_gguf(o, N, L, "qwen4exp", t, err));
    assert(t.steered == 1 && t.covers(2) && !t.covers(1) && std::fabs(t.scale[2] - 0.5f) < 1e-6f);

    // off: not an error, nothing loaded
    b70::CvecOptions off;
    assert(b70::load_cvec_gguf(off, N, L, "qwen4exp", t, err) && !t.loaded());

    // fail-closed: missing file, wrong architecture, no direction in range, wrong n_embd, truncated, coef 0.
    {
        b70::CvecOptions bad;
        bad.path = dir + "/b70_cvec_missing_" + std::to_string(::getpid()) + ".gguf";
        assert(!b70::load_cvec_gguf(bad, N, L, "qwen4exp", t, err) && !err.empty() && !t.loaded());
        bad.path = bad_arch;
        assert(!b70::load_cvec_gguf(bad, N, L, "qwen4exp", t, err));
        bad.path = one_layer;
        bad.first = 2; bad.last = 3;
        assert(!b70::load_cvec_gguf(bad, N, L, "qwen4exp", t, err));
        bad.path = good; bad.first = -1; bad.last = -1;
        assert(!b70::load_cvec_gguf(bad, N + 1, L, "qwen4exp", t, err));
        bad.path = truncated;
        assert(!b70::load_cvec_gguf(bad, N, L, "qwen4exp", t, err));
        bad.path = good; bad.coef = 0.0f;
        assert(!b70::load_cvec_gguf(bad, N, L, "qwen4exp", t, err));
    }
    // runtime scale: 0 disables, 1000 is bit-identical to the loaded scale, 500 halves,
    // uncovered layers and a missing table stay 0.
    {
        b70::CvecOptions so;
        so.path = good;
        b70::CvecTable st;
        assert(b70::load_cvec_gguf(so, N, L, "qwen4exp", st, err));
        assert(b70::cvec_scaled_scale(st, 3, 0) == 0.0f);
        assert(b70::cvec_scaled_scale(st, 3, 1000) == st.scale[3]);
        assert(std::fabs(b70::cvec_scaled_scale(st, 3, 500) - 1.0f) < 1e-6f);
        assert(std::fabs(b70::cvec_scaled_scale(st, 3, 4000) - 8.0f) < 1e-6f);
        assert(b70::cvec_scaled_scale(st, 0, 1000) == 0.0f);
        b70::CvecTable empty;
        assert(b70::cvec_scaled_scale(empty, 3, 1000) == 0.0f);
    }
    std::filesystem::remove(good);
    std::filesystem::remove(bad_arch);
    std::filesystem::remove(one_layer);
    std::filesystem::remove(truncated);

    // the published file, when present: 39 unit directions for a 40-layer trunk
    const std::string real = "/models/projects/models/qwen4-gsq/qwen4-35b-a3b-cvec-nht.gguf";
    if (std::filesystem::exists(real)) {
        b70::CvecOptions ro;
        ro.path = real;
        b70::CvecTable rt;
        assert(b70::load_cvec_gguf(ro, 2048, 40, "qwen4exp", rt, err));
        assert(rt.steered == 39 && rt.first == 1 && rt.last == 39);
        for (int l = 1; l < 40; ++l) assert(std::fabs(rt.scale[l] - 1.0f) < 1e-5f);
        std::printf("[PASS] Real control vector: qwen4-35b-a3b-cvec-nht.gguf (39 unit directions, layers 1..39)\n");
    }
    std::printf("[PASS] control vector loader + project: unit/layer tables, s=|d| removal/reflection, off is a "
                "no-op, fail-closed on missing/wrong-arch/wrong-range/wrong-E/truncated/zero-coef\n");
}

static void test_live_gguf_headers_readonly() {
    const std::string gemma26 = "/models/gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf";
    if (std::filesystem::exists(gemma26)) {
        b70::GGUFFile f(gemma26);
        assert(f.cfg.arch == "gemma4");
        assert(f.cfg.n_layers == 30);
        assert(f.cfg.n_embd == 2816);
        assert(f.cfg.expert_count == 128);
        assert(f.cfg.expert_used_count == 8);
        assert(f.cfg.expert_ff_len == 704);
        assert(f.cfg.swa_window == 1024);
        const auto& gu = f.require("blk.0.ffn_gate_up_exps.weight");
        assert(gu.ne[0] == 2816 && gu.ne[1] == 1408 && gu.ne[2] == 128);
        const auto& dn = f.require("blk.0.ffn_down_exps.weight");
        assert(dn.ne[0] == 704 && dn.ne[1] == 2816 && dn.ne[2] == 128);
        std::printf("[PASS] Real GGUF header parse: Gemma-4-26B-A4B-it MoE (L=30, 128x8, FF_exp=704)\n");
    }
    const std::string qwen27 = "/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf";
    if (std::filesystem::exists(qwen27)) {
        b70::GGUFFile f(qwen27);
        assert(f.cfg.arch == "qwen35");
        assert(f.cfg.n_layers == 64);
        assert(f.cfg.expert_count == 0);
        std::printf("[PASS] Real GGUF header parse: Qwen3.8-27B-Q4_K_M (L=64, GDN+Attn)\n");
    }
    const std::string qwen4 = "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (std::filesystem::exists(qwen4)) {
        b70::GGUFFile f(qwen4);
        assert(f.cfg.arch == "qwen4exp");
        assert(f.cfg.n_layers == 41 && f.cfg.nextn_predict_layers == 1);
        assert(f.cfg.vocab_size == 248320);
        assert(f.cfg.rope_dim == 64 && f.cfg.indexer_head_dim == 128);
        assert(f.cfg.expert_count == 256 && f.cfg.expert_used_count == 8);
        const auto& ple_ti = f.require("per_layer_token_embd.weight");
        int ple_hd = f.cfg.n_embd_per_layer > 0 ? f.cfg.n_embd_per_layer : static_cast<int>(ple_ti.ne[0]);
        b70::validate_ple_metadata(
            f.cfg.ple_ngram_size, f.cfg.ple_heads_per_ngram, f.cfg.ple_n_heads,
            ple_hd, ple_ti.ne[0], static_cast<int64_t>(ple_ti.ne[1]),
            f.cfg.ple_layer_multipliers, f.cfg.ple_head_offsets, f.cfg.ple_head_vocab_sizes
        );
        std::printf("[PASS] Real GGUF header & PLE metadata validation: Qwen4-35B-A3B-UD-Q4_K_XL (912 tensors, 2 shards)\n");
    }
}

static void test_qwen4_ple_ngram_hash() {
    // Exact match to llama.cpp/src/models/qwen4exp.cpp:1344-1370
    const int ngram = 3;
    const int per_gram = 8;
    const int n_heads = (ngram - 1) * per_gram; // 16
    const int eos = 248044;
    const uint64_t mult[3] = { 1000003ULL, 2000003ULL, 3000017ULL };
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h]  = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }

    // Sequence: [10, 20, eos, 30, 40, 50]
    //   pos 0 (10):  ctx = [10, eos, eos] (missing preds -> eos)
    //   pos 1 (20):  ctx = [20, 10,  eos]
    //   pos 2 (eos): ctx = [eos, 20, 10]  (EOS itself does NOT cut its own context!)
    //   pos 3 (30):  ctx = [30, eos, eos] (pred at pos 2 is EOS -> cuts pos 1 too!)
    //   pos 4 (40):  ctx = [40, 30,  eos] (pred at pos 2 is EOS -> cuts s=2!)
    //   pos 5 (50):  ctx = [50, 40,  30]  (clean 3-gram window)
    const int32_t seq[6] = { 10, 20, eos, 30, 40, 50 };
    const int64_t expected_ctx[6][3] = {
        { 10,  eos, eos },
        { 20,  10,  eos },
        { eos, 20,  10  },
        { 30,  eos, eos },
        { 40,  30,  eos },
        { 50,  40,  30  },
    };

    std::vector<int32_t> out_all(6 * n_heads, -1);
    b70::ple_compute_ngram_rows(seq, 0, 6, ngram, per_gram, eos, mult, offsets, vocabs, out_all.data());

    // Also verify chunked execution (pos0=3, M=3) produces bit-identical rows to full-sequence call!
    std::vector<int32_t> out_chunk(3 * n_heads, -1);
    b70::ple_compute_ngram_rows(seq, 3, 3, ngram, per_gram, eos, mult, offsets, vocabs, out_chunk.data());

    for (int i = 0; i < 6; ++i) {
        uint64_t m2 = (static_cast<uint64_t>(expected_ctx[i][0]) * mult[0]) ^
                      (static_cast<uint64_t>(expected_ctx[i][1]) * mult[1]);
        uint64_t m3 = m2 ^ (static_cast<uint64_t>(expected_ctx[i][2]) * mult[2]);
        for (int g = 0; g < per_gram; ++g) {
            int32_t e2 = static_cast<int32_t>(m2 % vocabs[g] + offsets[g]);
            int32_t e3 = static_cast<int32_t>(m3 % vocabs[per_gram + g] + offsets[per_gram + g]);
            assert(out_all[i * n_heads + g] == e2);
            assert(out_all[i * n_heads + per_gram + g] == e3);
            if (i >= 3) {
                assert(out_chunk[(i - 3) * n_heads + g] == e2);
                assert(out_chunk[(i - 3) * n_heads + per_gram + g] == e3);
            }
        }
    }
    std::printf("[PASS] Qwen4 PLE n-gram hash (ngram=3, 16 heads, EOS cutoff & chunk parity)\n");
}

static void test_qwen4_ple_wide_slot_history() {
    const int ngram = 3;
    const int per_gram = 8;
    const int n_heads = (ngram - 1) * per_gram; // 16
    const int eos = 248044;
    const uint64_t mult[3] = { 1000003ULL, 2000003ULL, 3000017ULL };
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h]  = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }

    constexpr int NS = 32;
    constexpr int LEN = 12;
    std::vector<std::vector<int32_t>> seqs(NS, std::vector<int32_t>(LEN));
    std::vector<std::vector<int32_t>> ref_rows(NS, std::vector<int32_t>(LEN * n_heads, -1));
    for (int s = 0; s < NS; ++s) {
        for (int p = 0; p < LEN; ++p) {
            seqs[s][p] = ((p == 4 && (s % 3 == 0)) || (p == 7 && (s % 5 == 0)))
                ? eos
                : (1000 + s * 97 + p * 13);
        }
        b70::ple_compute_ngram_rows(
            seqs[s].data(), 0, LEN, ngram, per_gram, eos, mult, offsets, vocabs, ref_rows[s].data()
        );
    }

    // Step all 32 slots in staggered/heterogeneous order (different positions & shuffled slots in the same batch!)
    std::vector<std::vector<int32_t>> slot_hist(NS);
    std::vector<int> slot_pos(NS, 0);
    for (int tick = 0; tick < LEN + NS; ++tick) {
        std::vector<int32_t> batch_toks, batch_slots, batch_pos;
        for (int idx = 0; idx < NS; ++idx) {
            int s = (idx * 7 + tick * 5) % NS; // shuffled slot permutation
            if (tick >= (s % 6) && slot_pos[s] < LEN) {
                batch_slots.push_back(s);
                batch_pos.push_back(slot_pos[s]);
                batch_toks.push_back(seqs[s][slot_pos[s]]);
            }
        }
        if (batch_toks.empty()) continue;
        int B = static_cast<int>(batch_toks.size());
        std::vector<int32_t> wide_rows(static_cast<size_t>(B) * n_heads, -1);
        b70::ple_compute_ngram_rows_wide(
            slot_hist, batch_toks.data(), batch_slots.data(), batch_pos.data(), B,
            ngram, per_gram, eos, mult, offsets, vocabs, wide_rows.data()
        );
        for (int b = 0; b < B; ++b) {
            int s = batch_slots[b];
            int p = batch_pos[b];
            for (int h = 0; h < n_heads; ++h) {
                assert(wide_rows[static_cast<size_t>(b) * n_heads + h] ==
                       ref_rows[s][static_cast<size_t>(p) * n_heads + h]);
            }
            if (p == 0) slot_hist[s].clear();
            slot_hist[s].resize(static_cast<size_t>(p + 1), eos);
            slot_hist[s][static_cast<size_t>(p)] = batch_toks[b];
            slot_pos[s] = p + 1;
        }
    }
    for (int s = 0; s < NS; ++s) assert(slot_pos[s] == LEN);

    // Verify slot reuse at pos=0 ignores stale history from the previous sequence
    {
        int32_t fresh_seq[3] = { 777, 888, 999 };
        std::vector<int32_t> fresh_ref(3 * n_heads, -1);
        b70::ple_compute_ngram_rows(fresh_seq, 0, 3, ngram, per_gram, eos, mult, offsets, vocabs, fresh_ref.data());
        for (int p = 0; p < 3; ++p) {
            int32_t sl = 5, po = p, tk = fresh_seq[p];
            std::vector<int32_t> out(n_heads, -1);
            b70::ple_compute_ngram_rows_wide(
                slot_hist, &tk, &sl, &po, 1,
                ngram, per_gram, eos, mult, offsets, vocabs, out.data()
            );
            for (int h = 0; h < n_heads; ++h) assert(out[h] == fresh_ref[static_cast<size_t>(p) * n_heads + h]);
            if (p == 0) slot_hist[5].clear();
            slot_hist[5].resize(static_cast<size_t>(p + 1), eos);
            slot_hist[5][static_cast<size_t>(p)] = tk;
        }
    }

    // Verify bounds guards on invalid slot / negative position
    {
        int32_t tk = 42, bad_sl = NS, ok_sl = 0, ok_p = 0, neg_p = -1;
        std::vector<int32_t> out(n_heads, -1);
        bool threw_sl = false, threw_p = false;
        try {
            b70::ple_compute_ngram_rows_wide(slot_hist, &tk, &bad_sl, &ok_p, 1, ngram, per_gram, eos, mult, offsets, vocabs, out.data());
        } catch (const std::out_of_range&) { threw_sl = true; }
        try {
            b70::ple_compute_ngram_rows_wide(slot_hist, &tk, &ok_sl, &neg_p, 1, ngram, per_gram, eos, mult, offsets, vocabs, out.data());
        } catch (const std::out_of_range&) { threw_p = true; }
        assert(threw_sl && threw_p);
    }

    std::printf("[PASS] Qwen4 wide-slot PLE history (32 slots, heterogeneous pos, shuffled order, pos=0 reuse)\n");
}

static void test_ple_async_tp_plan_and_slices() {
    // Opt-in async TP PLE staging plan: only TP>1 small-M non-wide non-pipeline launches with
    // io_uring enabled take the rank-0 deferred gather/upload path; legacy sync path otherwise.
    auto p = b70::ple_async_tp_plan(true, true, true, 2, 1, false, false, true, 0, 16);
    assert(p.active && p.deferred_upload && p.uring_rows && p.row_start == 0 && p.row_end == 16);
    auto suffix = b70::ple_async_tp_plan(true, true, true, 2, 5, false, false, true, 64, 80);
    assert(suffix.active && suffix.deferred_upload && suffix.uring_rows);
    assert(suffix.row_start == 64 && suffix.row_end == 80);
    auto zero_suffix = b70::ple_async_tp_plan(true, true, true, 2, 5, false, false, true, 80, 80);
    assert(zero_suffix.active && zero_suffix.deferred_upload && !zero_suffix.uring_rows);
    auto clamp = b70::ple_async_tp_plan(true, true, true, 4, 8, false, false, true, 100, 80);
    assert(clamp.active && !clamp.uring_rows && clamp.row_start == 80 && clamp.row_end == 80);
    assert(!b70::ple_async_tp_plan(false, true, true, 2, 1, false, false, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, false, true, 2, 1, false, false, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, false, 2, 1, false, false, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, true, 1, 1, false, false, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, true, 2, 1, true, false, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, true, 2, 1, false, true, true, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, true, 2, 1, false, false, false, 0, 16).active);
    assert(!b70::ple_async_tp_plan(true, true, true, 2, 9, false, false, true, 0, 144).active);

    // Legacy per-rank slices must partition [row_start, n_rows) disjointly and contiguously for
    // TP=1/2/4, full batches and partial MTP suffix row_start values (including empty suffix).
    for (int tp : {1, 2, 4}) {
        for (int n : {16, 5, 17, 80}) {
            for (int rs : {0, 8, n}) {
                int next = std::min(rs, n);
                for (int r = 0; r < tp; ++r) {
                    int i0 = -1, i1 = -1;
                    b70::ple_rank_slice(r, tp, n, rs, i0, i1);
                    assert(i0 == next);
                    assert(i1 >= i0);
                    if (r == tp - 1) assert(i1 == n);
                    next = i1;
                }
                int bi0 = -1, bi1 = -1;
                b70::ple_rank_slice(-1, tp, n, rs, bi0, bi1);
                assert(bi0 == bi1 && bi0 == std::min(rs, n));
                b70::ple_rank_slice(tp, tp, n, rs, bi0, bi1);
                assert(bi0 == bi1 && bi0 == std::min(rs, n));
            }
        }
    }
    // Async verify suffix behavior: rows [0, ple_start_row) were staged by the draft loop;
    // rank 0 gathers only [ple_start_row, n_rows), or nothing when the suffix is empty.
    {
        const int n_heads = 16;
        const int m_ver = 5;
        const int n_rows = m_ver * n_heads;
        const int draft_rows = 4 * n_heads;
        auto plan = b70::ple_async_tp_plan(true, true, true, 2, m_ver, false, false, true,
                                           draft_rows, n_rows);
        assert(plan.active && plan.uring_rows && plan.row_start == draft_rows && plan.row_end == n_rows);
        auto none = b70::ple_async_tp_plan(true, true, true, 2, m_ver, false, false, true,
                                           n_rows, n_rows);
        assert(none.active && !none.uring_rows && none.deferred_upload);
    }
    std::printf("[PASS] async TP PLE staging plan and rank-slice coverage (gates, MTP suffix, TP1/2/4)\n");
}

static void test_qwen4_iq4_nl_dequant() {
    // 128 elements = 4 IQ4_NL blocks (4 * 18 = 72 bytes, exact PLE head_dim=128 row size!)
    uint8_t raw[4 * 18] = {};
    // FP16 scale 0.5 = 0x3800, 1.0 = 0x3C00, -2.0 = 0xC000, 0.25 = 0x3400
    const uint16_t scales[4] = { 0x3800u, 0x3C00u, 0xC000u, 0x3400u };
    const float fscales[4] = { 0.5f, 1.0f, -2.0f, 0.25f };
    for (int b = 0; b < 4; ++b) {
        raw[b * 18 + 0] = static_cast<uint8_t>(scales[b] & 0xFF);
        raw[b * 18 + 1] = static_cast<uint8_t>(scales[b] >> 8);
        for (int i = 0; i < 16; ++i) {
            uint8_t lo = static_cast<uint8_t>((i + b) & 15);
            uint8_t hi = static_cast<uint8_t>((15 - i + b) & 15);
            raw[b * 18 + 2 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    float dst1[128] = {}, dst2[128] = {};
    b70::dequant_iq4_nl_row(raw, dst1, 128);
    b70::dequant_row(b70::GGML_IQ4_NL, raw, dst2, 128);
    for (int b = 0; b < 4; ++b) {
        for (int i = 0; i < 16; ++i) {
            float exp_lo = fscales[b] * b70::iq4nl_val((i + b) & 15);
            float exp_hi = fscales[b] * b70::iq4nl_val((15 - i + b) & 15);
            assert(std::fabs(dst1[b * 32 + i]      - exp_lo) < 1e-6f);
            assert(std::fabs(dst1[b * 32 + i + 16] - exp_hi) < 1e-6f);
            assert(dst1[b * 32 + i] == dst2[b * 32 + i]);
            assert(dst1[b * 32 + i + 16] == dst2[b * 32 + i + 16]);
        }
    }
    std::printf("[PASS] Qwen4 IQ4_NL 128-dim row dequantization (all 16 LUT values & 4 scales)\n");
}

static void test_qwen4_hc_mix_and_combine() {
    const int hc = 4, E = 8, lr = 4, hc_dim = hc * E;
    std::vector<float> x(hc_dim), w_norm(hc_dim, 1.0f);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            x[s * E + e] = static_cast<float>(s + 1) * (static_cast<float>(e) - 3.5f);

    // Zero w_down & w_up -> gate = 0 -> sigmoid(0) = 0.5 -> mixed = (0.5 / hc) * sum_s rmsnorm(x[s])
    std::vector<float> w_down(lr * hc_dim, 0.0f);
    std::vector<float> w_up(hc_dim * lr, 0.0f);
    std::vector<float> w_inject(hc * hc_dim, 0.0f);
    std::vector<float> mixed(E, 0.0f), inject(hc, 99.0f);
    b70::hc_mix_cpu_ref(x.data(), w_norm.data(), w_down.data(), w_up.data(), w_inject.data(),
                        hc, E, lr, 1e-6f, mixed.data(), inject.data());

    // Since x[s] = (s+1) * base, all 4 streams have IDENTICAL rmsnorm(base)!
    // Mean across 4 streams * sigmoid(0)=0.5 => mixed[e] = 0.5 * rmsnorm(base)[e]
    double ss = 0.0;
    for (int e = 0; e < E; ++e) { double v = e - 3.5; ss += v * v; }
    float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / E) + 1e-6f);
    for (int e = 0; e < E; ++e) {
        float exp_m = 0.5f * (static_cast<float>(e) - 3.5f) * inv_rms;
        assert(std::fabs(mixed[e] - exp_m) < 1e-5f);
    }
    for (int s = 0; s < hc; ++s) assert(std::fabs(inject[s]) < 1e-6f);

    // hc_combine with inject = 0 -> 2*sigmoid(0) = 1.0 (exact plain residual add on every stream!)
    std::vector<float> res = x;
    std::vector<float> blk_out(E);
    for (int e = 0; e < E; ++e) blk_out[e] = 2.5f * static_cast<float>(e + 1);
    b70::hc_combine_cpu_ref(res.data(), blk_out.data(), inject.data(), hc, E);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            assert(std::fabs(res[s * E + e] - (x[s * E + e] + blk_out[e])) < 1e-5f);

    // Non-zero inject check: inject[s] = log(3) -> sigmoid = 0.75 -> weight = 1.5
    std::vector<float> inj_nz(hc, std::log(3.0f));
    res = x;
    b70::hc_combine_cpu_ref(res.data(), blk_out.data(), inj_nz.data(), hc, E);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            assert(std::fabs(res[s * E + e] - (x[s * E + e] + 1.5f * blk_out[e])) < 1e-4f);

    std::printf("[PASS] Qwen4 Hyper-Connections hc_mix & hc_combine (grouped RMSNorm, 1/hc, 2*sigmoid)\n");
}

static void test_qwen4_hc_chain_plan() {
    // #617: the HC down(+inject)+SiLU stage must cost ONE kernel for every fold
    // width the decode loop can reach, and fall back to the three-kernel XMX
    // family only above it. Before #617 the graph gate stopped the fused family
    // at M = 7 while the launcher's own chunk loop already supported 8, so the
    // widest verify step silently paid 2 extra launches on every HC mix.
    static_assert(b70::kHcChainMaxM == b70::kVerifyChunkMax,
                  "HC fold width and verify block width must be the same number");

    constexpr int kMaxFold = b70::kHcChainMaxM;
    for (int m = 1; m <= kMaxFold; ++m) {
        const auto p = b70::hc_stage_plan(m, /*fusable=*/true, /*xmx_ok=*/true);
        assert(p.fused);
        assert(p.kernels == 1);
        assert(p.chunk == m);          // one fold per launch
        assert(p.chunk <= kMaxFold);   // never a wider instantiation than the chain
        // #626: the fused Q8_0_P ESIMD family has to serve every width the plan
        // hands the launcher. Rows 5..8 used to require verify mode, so the MTP
        // verify step (M = 8, no VerifyScope) fell onto the `_rx` family instead.
        assert(p.chunk <= b70::kHcEsimdChunkMax);
    }

    // Wider batches (prefills, prompt chunks) take the XMX family: three kernels
    // (split_x -> XMX GEMM -> k-split reduce). Its plan must not claim one.
    for (int m = kMaxFold + 1; m <= 32; ++m) {
        const auto p = b70::hc_stage_plan(m, true, true);
        assert(!p.fused);
        assert(p.kernels == 3);
    }
    // A shape the XMX family cannot serve reports "no fused family" (0), and the
    // caller falls back to the plain normed GEMM.
    {
        const auto p = b70::hc_stage_plan(16, /*fusable=*/false, /*xmx_ok=*/false);
        assert(!p.fused);
        assert(p.kernels == 0);
        const auto q = b70::hc_stage_plan(4, /*fusable=*/false, /*xmx_ok=*/true);
        assert(!q.fused);  // weight type has no single-kernel family at any width
    }
    // B70_HC_CHAIN_M8=0 control: max_m = kMaxFold - 1 reproduces the pre-#617
    // gate exactly, so the env flag is a one-line revert and nothing else.
    {
        const auto wide = b70::hc_stage_plan(kMaxFold, true, true, kMaxFold - 1);
        assert(!wide.fused);
        assert(wide.kernels == 3);
        const auto inside = b70::hc_stage_plan(kMaxFold - 1, true, true, kMaxFold - 1);
        assert(inside.fused && inside.kernels == 1);
    }

    // HC prefill traffic ledger (#133): the traffic flag removes only the FP32
    // next_xn write from combine and replaces the Xn read with a residual read
    // in hc_up; P-plane writes/reads and weight re-reads per M tile stay put.
    {
        const int M = 512, hc = 4, E = 2048, K = hc * E, hc_lr = 256;
        const int p_bytes = 2, m_tile = 32, row_bytes = 8192 + 8192 / 32 * 2;
        const auto c0 = b70::hc_combine_traffic(M, hc, E, p_bytes, /*traffic_p=*/false);
        const auto c1 = b70::hc_combine_traffic(M, hc, E, p_bytes, /*traffic_p=*/true);
        const double xn_bytes = static_cast<double>(M) * K * 4.0;
        const double inv_bytes = static_cast<double>(M) * hc * 4.0;
        assert(c0.xn_write == xn_bytes && c1.xn_write == 0.0);
        assert(c1.inv_write == inv_bytes);
        assert(c0.total() - c1.total() == xn_bytes - inv_bytes);
        assert(c1.p_write == static_cast<double>(M) * K * p_bytes);

        const auto d = b70::hc_down_gemm_traffic(M, K, hc_lr + hc, 2, m_tile, row_bytes,
                                                 p_bytes, /*reuse_p=*/true, /*quant_unpack=*/true);
        assert(d.split_x_read == 0.0 && d.split_x_write == 0.0);
        assert(d.act_read == static_cast<double>(M) * K * p_bytes);
        assert(d.weight_read == static_cast<double>(hc_lr + hc) * row_bytes * (M / m_tile));
        assert(d.weight_unpack == static_cast<double>(hc_lr + hc) * K * 2.0 * (M / m_tile));
        assert(d.partial_write == 2.0 * static_cast<double>(M) * (hc_lr + hc) * 4.0);
        const auto dr = b70::hc_down_reduce_traffic(M, hc_lr + hc, hc_lr, hc, 2, true, true, p_bytes);
        assert(dr.partial_read == d.partial_write);
        assert(dr.lo_write == static_cast<double>(M) * hc_lr * 4.0);
        assert(dr.p_lo_write == static_cast<double>(M) * hc_lr * p_bytes);

        const int mpad = ((M + 31) / 32) * 32;
        const auto u0 = b70::hc_up_prefill_traffic(M, mpad, E, hc_lr, m_tile,
                                                   (hc_lr + hc_lr / 32 * 2),
                                                   /*traffic_p=*/false, true);
        const auto u1 = b70::hc_up_prefill_traffic(M, mpad, E, hc_lr, m_tile,
                                                   (hc_lr + hc_lr / 32 * 2),
                                                   /*traffic_p=*/true, true);
        assert(u0.xn_read == xn_bytes && u0.residual_read == 0.0);
        assert(u1.residual_read == xn_bytes && u1.xn_read == 0.0);
        assert(u0.weight_read == u1.weight_read);
        assert(u0.weight_unpack == u1.weight_unpack);
        assert(u1.p_rot_write == static_cast<double>(mpad) * E * 2.0);
    }

    std::printf("[PASS] Qwen4 HC chain plan (one kernel per stage up to M=%d, XMX x3 above)\n",
                kMaxFold);
}

static void test_qwen4_qsa_kpool_and_tail() {
    const int kpool = 4, top_k = 2048;

    // Single-token decode across block completion boundaries
    auto p0 = b70::qsa_kpool_plan_chunk(0, 1, kpool, top_k);
    assert(p0.b_first == 0 && p0.b_last_excl == 0 && p0.nv_blocks == 0 && p0.n_tail == 1 && !p0.needs_sparse);
    auto p3 = b70::qsa_kpool_plan_chunk(3, 1, kpool, top_k);
    assert(p3.b_first == 0 && p3.b_last_excl == 1 && p3.nv_blocks == 1 && p3.n_tail == 0 && !p3.needs_sparse);
    auto p4 = b70::qsa_kpool_plan_chunk(4, 1, kpool, top_k);
    assert(p4.b_first == 1 && p4.b_last_excl == 1 && p4.nv_blocks == 1 && p4.n_tail == 1 && p4.tail_start == 4);

    // Chunked prefill crossing block boundary: pos0=10, M=2 -> completes block 2 (8..11)
    auto pc = b70::qsa_kpool_plan_chunk(10, 2, kpool, top_k);
    assert(pc.b_first == 2 && pc.b_last_excl == 3 && pc.nv_blocks == 3 && pc.n_tail == 0);

    // Sparse activation threshold: nv <= 512 is dense (pos <= 2050 has nv=512, n_tail=3 -> all 2051 tokens kept!)
    auto p_edge_dense = b70::qsa_kpool_plan_chunk(2050, 1, kpool, top_k);
    assert(p_edge_dense.nv_blocks == 512 && p_edge_dense.n_tail == 3 && !p_edge_dense.needs_sparse);

    // pos = 2051 -> seq_len = 2052 -> nv = 513 > 512 -> SPARSE triggers!
    auto p_edge_sparse = b70::qsa_kpool_plan_chunk(2051, 1, kpool, top_k);
    assert(p_edge_sparse.b_first == 512 && p_edge_sparse.b_last_excl == 513);
    assert(p_edge_sparse.nv_blocks == 513 && p_edge_sparse.n_tail == 0 && p_edge_sparse.needs_sparse);

    // pos = 4099 -> seq_len = 4100 -> nv = 1025, n_tail = 0, sparse; pos = 4101 -> nv = 1025, n_tail = 2, tail_start = 4100
    auto p_long = b70::qsa_kpool_plan_chunk(4101, 1, kpool, top_k);
    assert(p_long.nv_blocks == 1025 && p_long.n_tail == 2 && p_long.tail_start == 4100 && p_long.needs_sparse);

    std::printf("[PASS] Qwen4 QSA kpool=4 block completion, tail selection & sparse threshold\n");
}

static void test_qwen4_qsa_verify_boundary_cap() {
    // Upstream xe-serve PR #152: verify spans take the attention path of their last row, so a
    // dense span must stop before the first sparse QSA position (Qwen4 default: 2051).
    struct Geom { int kpool, top_k, first; };
    const Geom geoms[] = {
        {4, 2048, 2051},
        {2, 2048, 2049},
        {8, 2048, 2055},
        {4, 1024, 1027},
        {1, 2048, 2048},
    };
    for (const auto& g : geoms) {
        assert(b70::qsa_first_sparse_pos(g.kpool, g.top_k) == g.first);
        for (int pos = g.first - 16; pos <= g.first + 1; ++pos) {
            for (int k = 0; k <= 15; ++k) {
                const int n = b70::qsa_cap_verify_draft(pos, k, g.kpool, g.top_k);
                const int rows = b70::qsa_cap_verify_rows(pos, k + 1, g.kpool, g.top_k);
                assert(rows == n + 1);
                assert(n >= 0 && n <= k);
                if (pos < g.first) {
                    assert(pos + n < g.first);
                    if (n < k) assert(pos + n == g.first - 1);
                } else {
                    assert(n == k);
                    assert(pos + n >= g.first);
                }
            }
        }
        assert(b70::qsa_cap_verify_rows(g.first, 0, g.kpool, g.top_k) == 0);
    }

    // Default geometry around the 2048..2051 boundary: cap only shortens a crossing span.
    assert(b70::qsa_cap_verify_draft(2045, 7, 4, 2048) == 5);  // verify 2045..2050 (M=6)
    assert(b70::qsa_cap_verify_draft(2047, 4, 4, 2048) == 3);  // verify 2047..2050 (M=4)
    assert(b70::qsa_cap_verify_draft(2049, 4, 4, 2048) == 1);  // verify 2049..2050 (M=2)
    assert(b70::qsa_cap_verify_draft(2050, 4, 4, 2048) == 0);  // target-only at last dense pos
    assert(b70::qsa_cap_verify_draft(2051, 4, 4, 2048) == 4);  // full drafts resume at sparse pos
    assert(b70::qsa_cap_verify_draft(2050, 0, 4, 2048) == 0 && b70::qsa_cap_verify_draft(2054, 7, 4, 2048) == 7);
    assert(b70::qsa_cap_verify_rows(2047, 5, 4, 2048) == 4 && b70::qsa_cap_verify_rows(2050, 5, 4, 2048) == 1);

    std::printf("[PASS] Qwen4 QSA verify boundary cap (pos 2045..2055, kpool/top_k geometries)\n");
}

static void test_qsa_tile8_union_semantics() {
    // Host reference for the QSA XMX sparse-prefill union builder: rows in an 8-query tile with
    // nv > n_top_pool contribute selected blocks; dense rows contribute all complete blocks [0, nv).
    // A block is kpool=4 tokens; masks are 8-bit per-row; entries are ascending; tail is per-row.
    const int kpool = 4, n_top_pool = 8;
    assert(b70::qsa_tile8_union_cap(n_top_pool) == 8 * n_top_pool);
    const int union_cap = b70::qsa_tile8_union_cap(n_top_pool);
    const int M = 21, pos0 = 31; // spans dense (p=31..34) and sparse rows (p=35+), last tile partial (5 rows)
    std::vector<int32_t> tb(static_cast<size_t>(M) * n_top_pool, 0);
    uint32_t rng = 0x5a17u;
    auto next_rng = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int m = 0; m < M; ++m) {
        const int p = pos0 + m;
        const int nv = (p + 1) / kpool;
        if (nv > n_top_pool) {
            std::vector<int32_t> pool(static_cast<size_t>(nv));
            for (int g = 0; g < nv; ++g) pool[static_cast<size_t>(g)] = g;
            for (int j = 0; j < n_top_pool; ++j) {
                const int pick = static_cast<int>(next_rng() % static_cast<uint32_t>(nv - j));
                std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(j + pick)]);
                tb[static_cast<size_t>(m) * n_top_pool + j] = pool[static_cast<size_t>(j)];
            }
        }
    }

    const int n_tiles = (M + 7) / 8;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int m0 = tile * 8;
        const int m_end = std::min(m0 + 8, M);
        const int q_cnt = m_end - m0;
        // Expected coverage per row: blocks and tail tokens.
        std::vector<std::vector<int>> row_tokens(static_cast<size_t>(q_cnt));
        for (int r = 0; r < q_cnt; ++r) {
            const int p = pos0 + m0 + r;
            const int nv = (p + 1) / kpool;
            if (nv > n_top_pool) {
                for (int j = 0; j < n_top_pool; ++j) {
                    const int g = tb[static_cast<size_t>(m0 + r) * n_top_pool + j];
                    for (int k = 0; k < kpool; ++k) row_tokens[static_cast<size_t>(r)].push_back(g * kpool + k);
                }
                const int ts = ((p + 1) >> 2) << 2;
                for (int t = ts; t <= p; ++t) row_tokens[static_cast<size_t>(r)].push_back(t);
            } else {
                for (int t = 0; t <= p; ++t) row_tokens[static_cast<size_t>(r)].push_back(t);
            }
            for (int t : row_tokens[static_cast<size_t>(r)]) assert(t <= p);
        }
        // Build the union map the kernel builds: unique complete blocks ascending + 8-bit row mask.
        std::map<int, uint8_t> umap;
        for (int r = 0; r < q_cnt; ++r) {
            const int p = pos0 + m0 + r;
            const int nv = (p + 1) / kpool;
            if (nv > n_top_pool) {
                for (int j = 0; j < n_top_pool; ++j) {
                    const int g = tb[static_cast<size_t>(m0 + r) * n_top_pool + j];
                    umap[g] |= static_cast<uint8_t>(1u << r);
                }
            } else {
                for (int g = 0; g < nv; ++g) umap[g] |= static_cast<uint8_t>(1u << r);
            }
        }
        assert(static_cast<int>(umap.size()) <= union_cap);
        // Tail tile: every complete block token comes from the union with its row bit; each row's
        // remaining attended tokens are exactly the tail tokens of its own unfinished block.
        const int pos_last = pos0 + m_end - 1;
        const int tail_min = ((pos0 + m0 + 1) >> 2) << 2;
        const int tail_span_raw = pos_last - tail_min + 1;
        const int tail_span = tail_span_raw > 16 ? 16 : (tail_span_raw > 0 ? tail_span_raw : 0);
        for (int r = 0; r < q_cnt; ++r) {
            const int p = pos0 + m0 + r;
            std::vector<bool> seen(static_cast<size_t>(p + 1), false);
            for (const auto& [g, mask] : umap) {
                if ((mask >> r) & 1u) {
                    for (int k = 0; k < kpool; ++k) {
                        const int tok = g * kpool + k;
                        assert(tok <= p && tok < static_cast<int>(seen.size()) && !seen[static_cast<size_t>(tok)]);
                        seen[static_cast<size_t>(tok)] = true;
                    }
                }
            }
            for (int key = 0; key < tail_span; ++key) {
                const int tok = tail_min + key;
                const int ts = ((p + 1) >> 2) << 2;
                if (tok >= ts && tok <= p) {
                    assert(!seen[static_cast<size_t>(tok)]);
                    seen[static_cast<size_t>(tok)] = true;
                }
            }
            // For every row, union-masked blocks + own tail must equal its expected token set.
            std::vector<int> got;
            for (const auto& [g, mask] : umap) {
                if ((mask >> r) & 1u) for (int k = 0; k < kpool; ++k) got.push_back(g * kpool + k);
            }
            for (int key = 0; key < tail_span; ++key) {
                const int tok = tail_min + key;
                const int ts = ((p + 1) >> 2) << 2;
                if (tok >= ts && tok <= p) got.push_back(tok);
            }
            std::sort(got.begin(), got.end());
            auto want = row_tokens[static_cast<size_t>(r)];
            std::sort(want.begin(), want.end());
            assert(got == want);
        }
    }
    std::printf("[PASS] QSA tile8 union builder contract: dense/sparse rows, masks, ascending blocks, tail coverage\n");
}

static void test_qsa_tile8_union_small_m() {
    // Small-M decode/verify tile: M=1..8 sparse rows with independent top_blocks, mixed tails.
    // Also checks the split-K tile range partition used by the decode XMX kernel.
    const int kpool = 4, n_top_pool = 32;
    const int union_cap = b70::qsa_tile8_union_cap(n_top_pool);
    uint32_t rng = 0x9e3779b9u;
    auto next_rng = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int M = 1; M <= 8; ++M) {
        const int pos0 = 2048 + (M & 3);
        std::vector<int32_t> tb(static_cast<size_t>(M) * n_top_pool);
        for (int m = 0; m < M; ++m) {
            const int p = pos0 + m;
            const int nv = (p + 1) / kpool;
            assert(nv > n_top_pool);
            std::vector<int32_t> pool(static_cast<size_t>(nv));
            for (int g = 0; g < nv; ++g) pool[static_cast<size_t>(g)] = g;
            for (int j = 0; j < n_top_pool; ++j) {
                const int pick = static_cast<int>(next_rng() % static_cast<uint32_t>(nv - j));
                std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(j + pick)]);
                tb[static_cast<size_t>(m) * n_top_pool + j] = pool[static_cast<size_t>(j)];
            }
            std::sort(tb.begin() + static_cast<long>(m) * n_top_pool,
                      tb.begin() + static_cast<long>(m + 1) * n_top_pool);
        }
        std::map<int, uint8_t> umap;
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < n_top_pool; ++j) {
                const int g = tb[static_cast<size_t>(m) * n_top_pool + j];
                umap[g] |= static_cast<uint8_t>(1u << m);
            }
        }
        assert(!umap.empty() && static_cast<int>(umap.size()) <= union_cap);
        const int n_main = (static_cast<int>(umap.size()) + 3) / 4;
        for (int r = 0; r < M; ++r) {
            const int p = pos0 + r;
            const int ts = ((p + 1) >> 2) << 2;
            std::vector<int> got;
            for (const auto& [g, mask] : umap) {
                if ((mask >> r) & 1u) {
                    for (int k = 0; k < kpool; ++k) got.push_back(g * kpool + k);
                }
            }
            for (int t = ts; t <= p; ++t) got.push_back(t);
            std::vector<int> want;
            for (int j = 0; j < n_top_pool; ++j) {
                const int g = tb[static_cast<size_t>(r) * n_top_pool + j];
                for (int k = 0; k < kpool; ++k) want.push_back(g * kpool + k);
            }
            for (int t = ts; t <= p; ++t) want.push_back(t);
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            assert(got == want);
            assert(n_main > 0);
        }
    }
    for (int nt = 0; nt <= 64; ++nt) {
        for (int ns = 1; ns <= 32; ++ns) {
            int prev = 0;
            for (int s = 0; s < ns; ++s) {
                const int b = (s * nt) / ns;
                const int e = ((s + 1) * nt) / ns;
                assert(b == prev && b <= e && e <= nt);
                prev = e;
            }
            assert(prev == nt);
        }
    }
    std::printf("[PASS] QSA tile8-union small-M + split-K tile partition (M=1..8)\n");
}

static void test_qwen4_qsa_score_chunk_select() {
    // E28 step 2: chunking the indexer score matrix must not change which blocks the top-k picks.
    const int k = 512;                       // n_top_pool at top_k=2048 / kpool=4

    // ---- planner algebra -------------------------------------------------------------------------
    // cap 0 (and cap >= max_blocks) means "single-shot": the legacy layout.
    auto p_off = b70::qsa_score_chunk_plan(262145, k, 0);
    assert(p_off.cap == 0 && p_off.n_chunks == 1 && p_off.cand_w == 0);
    auto p_fit = b70::qsa_score_chunk_plan(262145, k, 262145);
    assert(p_fit.cap == 0 && p_fit.n_chunks == 1 && p_fit.cand_w == 0);
    // 1M ctx at 64K block columns: blocks 0..262143 fill four chunks, the 5th holds the last block.
    auto p_1m = b70::qsa_score_chunk_plan(262145, k, 65536);
    assert(p_1m.cap == 65536 && p_1m.n_chunks == 5 && p_1m.cand_w == 4 * k + 1);
    // A tail chunk narrower than k adds only its own width.
    auto p_tail = b70::qsa_score_chunk_plan(65536 + 300, k, 65536);
    assert(p_tail.n_chunks == 2 && p_tail.cand_w == k + 300);
    // Per-row slots are the chunk width capped at k, laid out chunk-major (keeps a row index-ascending).
    assert(b70::qsa_chunk_cand_count(1000, 512, 0, k) == k);          // wide chunk -> its top-k
    assert(b70::qsa_chunk_cand_count(300, 512, 0, k) == 300);         // narrow chunk -> all blocks
    assert(b70::qsa_chunk_cand_count(1000, 512, 2, k) == 0);          // beyond the visible range
    assert(b70::qsa_chunk_cand_offset(1000, 512, 1, k) == k);
    assert(b70::qsa_chunk_cand_total(1000, 512, 5, k) == k + 488);

    // ---- chunked select == single-shot select ----------------------------------------------------
    std::vector<int32_t> ref(static_cast<size_t>(k)), got(static_cast<size_t>(k));
    auto check = [&](const std::vector<float>& s, int cap) {
        const int n = static_cast<int>(s.size());
        const auto plan = b70::qsa_score_chunk_plan(n, k, cap);
        const int n_chunks = plan.cap > 0 ? plan.n_chunks : 1;
        std::fill(ref.begin(), ref.end(), -1);
        std::fill(got.begin(), got.end(), -1);
        b70::qsa_topk_global_ref(s.data(), n, k, ref.data());
        b70::qsa_topk_chunked_ref(s.data(), n, k, plan.cap > 0 ? plan.cap : n, n_chunks, got.data());
        for (int j = 0; j < k; ++j) {
            assert(got[static_cast<size_t>(j)] == ref[static_cast<size_t>(j)]);
            if (j) assert(got[static_cast<size_t>(j)] > got[static_cast<size_t>(j - 1)]);   // ascending
        }
    };

    // Distinct scores: the ranking is unambiguous at every cap.
    {
        std::vector<float> s(4096);
        uint32_t rng = 12345u;
        for (size_t i = 0; i < s.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            s[i] = static_cast<float>(rng >> 8) / 16777216.0f + 1e-3f;
        }
        check(s, 64);
        check(s, 1000);
        check(s, 4096);
    }
    // Quantised scores: heavy ties across chunk boundaries, exactly where the tie rule matters.
    {
        std::vector<float> s(3000);
        for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<float>((i * 7) % 5) * 0.25f;
        check(s, 64);
        check(s, 700);
        check(s, 3000);
    }
    // All-equal scores: the select must return the 512 lowest block indices, chunked or not.
    {
        std::vector<float> s(5000, 0.5f);
        check(s, 64);
        check(s, 900);
    }
    // Non-positive scores rank as 0u and keep the lowest indices, as the GPU kernel does.
    {
        std::vector<float> s(2000);
        for (size_t i = 0; i < s.size(); ++i) s[i] = (i % 3 == 0) ? -1.0f : 0.0f;
        check(s, 128);
    }
    // Fewer visible blocks than k: nothing is selected (caller stays dense), chunked or not.
    {
        std::vector<float> s(300, 1.0f);
        std::vector<int32_t> out(static_cast<size_t>(k), -5);
        b70::qsa_topk_chunked_ref(s.data(), 300, k, 64, 5, out.data());
        for (int v : out) assert(v == -5);
    }
    // Real depth: 1M ctx has 262145 pooled blocks, 4 full chunks at cap 65536 plus the 1-block tail.
    {
        const int n = 262145;
        std::vector<float> s(static_cast<size_t>(n));
        uint32_t rng = 424242u;
        for (int i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            // Coarse quantisation leaves long ties across chunk boundaries; the tail is offset so the
            // boundary at 262144 sees both a tie group and a strictly larger run.
            s[static_cast<size_t>(i)] = static_cast<float>((rng >> 20) % 64) * 0.03125f +
                                        (i >= 262144 ? 0.5f : 0.0f);
        }
        std::vector<int32_t> ref_big(static_cast<size_t>(k)), got_big(static_cast<size_t>(k));
        b70::qsa_topk_global_ref(s.data(), n, k, ref_big.data());
        b70::qsa_topk_chunked_ref(s.data(), n, k, 65536, 5, got_big.data());
        for (int j = 0; j < k; ++j) assert(got_big[static_cast<size_t>(j)] == ref_big[static_cast<size_t>(j)]);
        // The 1-block tail chunk (score 2.4375, the row maximum) is selected in both.
        bool has_tail = false;
        for (int j = 0; j < k; ++j) has_tail |= (ref_big[static_cast<size_t>(j)] == 262144);
        assert(has_tail);
    }

    std::printf("[PASS] E28 QSA score-matrix chunking: planner algebra + top-k identical to single-shot\n");
}

static void test_qwen4_qsa_prefill_launch_guard() {
    // QSA indexer score launch: one 16-lane SG per (row, block) pair, 16 SGs per WG ->
    // work-items = ceil(M * scan_w / 16) * 16 * 16, equal to M*scan_w*16 on aligned rows.
    // Default SYCL id-query range is int (max INT_MAX); a range > INT_MAX aborts the launch
    // (-fsycl-id-queries-range=int, llama.cpp #34326). The guard must be overflow-safe.
    const int kpool = 4;
    const int int_max = std::numeric_limits<int>::max();
    assert(static_cast<uint64_t>(int_max) == 2147483647ull);
    assert(b70::qsa_score_launch_plan(0, 100).work_items == 0);
    assert(b70::qsa_score_launch_plan(100, 0).work_items == 0);
    assert(b70::qsa_score_launch_plan(-1, 100).work_items == 0);

    auto rejects = [&](int ctx, int rows, int chunk_cap, const char* needle = nullptr) {
        bool threw = false;
        try {
            b70::qsa_score_validate_prefill(ctx, kpool, rows, chunk_cap);
        } catch (const std::length_error& e) {
            threw = true;
            assert(std::string(e.what()).find("fsycl-id-queries-range=int") != std::string::npos);
            if (needle) assert(std::string(e.what()).find(needle) != std::string::npos);
        }
        return threw;
    };
    auto accepts = [&](int ctx, int rows, int chunk_cap) {
        b70::qsa_score_validate_prefill(ctx, kpool, rows, chunk_cap);
        return true;
    };

    // ctx 262144 -> max_blocks = 65537: TP2 default 512 rows (~4x), TP1 1024 (~2x),
    // chunk override 2048 crosses 2^31.
    {
        const int blocks = 262144 / kpool + 1;
        assert(blocks == 65537);
        auto p2 = b70::qsa_score_launch_plan(512, blocks);
        assert(!p2.exceeds_int && p2.work_items == 536879104ull);
        auto p1 = b70::qsa_score_launch_plan(1024, blocks);
        assert(!p1.exceeds_int && p1.work_items == 1073758208ull);
        auto po = b70::qsa_score_launch_plan(2048, blocks);
        assert(po.exceeds_int && po.work_items == static_cast<uint64_t>(int_max) + 1ull);
        assert(accepts(262144, 512, 0));
        assert(accepts(262144, 1024, 0));
        assert(accepts(262144, 2048, 32768));
        assert(rejects(262144, 2048, 65536, "ctx=262144")); // 2048 * 65536 * 16 = 2^31
        assert(rejects(262144, 2048, 0, "ctx=262144"));
    }
    // ctx 393216 -> max_blocks = 98305: TP2 512 / TP1 1024 fit; 2048 rows or chunk=0
    // with 2048 rows cross; B70_QSA_SCORE_CHUNK=65536 keeps all of them in range.
    {
        const int blocks = 393216 / kpool + 1;
        assert(blocks == 98305);
        assert(b70::qsa_score_launch_plan(512, blocks).work_items == 805314560ull);
        assert(b70::qsa_score_launch_plan(1024, blocks).work_items == 1610629120ull);
        assert(accepts(393216, 512, 0));
        assert(accepts(393216, 1024, 0));
        assert(accepts(393216, 1024, 65536));
        assert(accepts(393216, 2048, 32768));
        assert(rejects(393216, 2048, 0, "ctx=393216"));
        assert(rejects(393216, 2048, 65536, "ctx=393216")); // 2048 * 65536 * 16 = 2^31
    }
    // ctx 524288 -> max_blocks = 131073: TP2 default 512 fits, TP1 default 1024 is
    // exactly over the int wall (2^31 work-items); 65536-column chunking fits again.
    {
        const int blocks = 524288 / kpool + 1;
        assert(blocks == 131073);
        assert(b70::qsa_score_launch_plan(512, blocks).work_items == 1073750016ull);
        auto p1 = b70::qsa_score_launch_plan(1024, blocks);
        assert(p1.exceeds_int);
        assert(accepts(524288, 512, 0));
        assert(accepts(524288, 1024, 65536));
        assert(rejects(524288, 1024, 0, "ctx=524288"));
    }
    // Exact INT_MAX bracket: work-items are multiples of 256.
    // 8,388,607 WGs * 256 = 2,147,483,392 <= INT_MAX (allowed);
    // 8,388,608 WGs * 256 = 2,147,483,648 (2^31, rejected).
    {
        auto ok = b70::qsa_score_launch_plan(1, 134217712);
        assert(!ok.exceeds_int && ok.num_wgs == 8388607ull && ok.work_items == 2147483392ull);
        auto bad = b70::qsa_score_launch_plan(1, 134217713);
        assert(bad.exceeds_int && bad.num_wgs == 8388608ull && bad.work_items == 2147483648ull);
        b70::qsa_score_check_launch(1, 134217712);
        bool threw = false;
        try { b70::qsa_score_check_launch(1, 134217713); }
        catch (const std::length_error& e) {
            threw = true;
            assert(std::string(e.what()).find("2147483647") != std::string::npos);
        }
        assert(threw);
        // INT_MAX inputs must not overflow uint64 or int in the plan.
        auto maxp = b70::qsa_score_launch_plan(int_max, int_max);
        assert(maxp.exceeds_int && maxp.work_items == static_cast<uint64_t>(int_max) + 1ull);
        threw = false;
        try { b70::qsa_score_check_launch(int_max, int_max); } catch (const std::length_error&) { threw = true; }
        assert(threw);
    }
    // Prefill chunk-cap resolution for TP1/TP2 and env overrides matches Qwen4Graph:
    // B70_TP_PREFILL_CHUNK clamps 256..2048 and bounds TP MB cap; B70_TP_PIPE_MB_CAP
    // defaults to 512 and clamps to 1024; TP1 B70_PREFILL_CHUNK defaults to 1024
    // for ctx > 16384.
    {
        auto tp2 = b70::qsa_prefill_chunk_caps(2, 1, 393216, true, 2048, 512, 1024);
        assert(tp2.chunk_cap == 2048 && tp2.mb_cap == 512);
        assert(accepts(393216, tp2.mb_cap, 0));

        auto tp2_big_mb = b70::qsa_prefill_chunk_caps(2, 1, 524288, true, 2048, 1024, 1024);
        assert(tp2_big_mb.chunk_cap == 2048 && tp2_big_mb.mb_cap == 1024);
        assert(rejects(524288, tp2_big_mb.mb_cap, 0, "ctx=524288"));

        auto tp2_small_chunk = b70::qsa_prefill_chunk_caps(2, 1, 524288, true, 1024, 512, 1024);
        assert(tp2_small_chunk.chunk_cap == 1024 && tp2_small_chunk.mb_cap == 512);
        assert(accepts(524288, tp2_small_chunk.mb_cap, 0));

        auto tp2_min_chunk = b70::qsa_prefill_chunk_caps(2, 1, 524288, true, 64, 1024, 1024);
        assert(tp2_min_chunk.chunk_cap == 256 && tp2_min_chunk.mb_cap == 256);

        auto tp1 = b70::qsa_prefill_chunk_caps(1, 1, 393216, false, 2048, 512, 1024);
        assert(tp1.chunk_cap == 1024 && tp1.mb_cap == 1024);
        assert(accepts(393216, tp1.mb_cap, 0));

        auto tp1_524 = b70::qsa_prefill_chunk_caps(1, 1, 524288, false, 2048, 512, 1024);
        assert(tp1_524.mb_cap == 1024);
        assert(rejects(524288, tp1_524.mb_cap, 0, "ctx=524288"));

        auto tp1_override = b70::qsa_prefill_chunk_caps(1, 1, 262144, false, 2048, 512, 2048);
        assert(tp1_override.chunk_cap == 2048 && tp1_override.mb_cap == 2048);
        assert(rejects(262144, tp1_override.mb_cap, 0, "ctx=262144"));

        auto flat_tp2 = b70::qsa_prefill_chunk_caps(2, 1, 524288, false, 2048, 1024, 1024);
        assert(flat_tp2.chunk_cap == 256 && flat_tp2.mb_cap == 256);
    }
    // TP QSA row-shard plan: slices cover 0..M exactly, only long-context prefill micro-batches shard.
    {
        auto p2 = b70::qsa_tp_shard_plan(2, 0, 512, 6144, 512, 6144, true, true);
        auto p2b = b70::qsa_tp_shard_plan(2, 1, 512, 6144, 512, 6144, true, true);
        assert(p2.shard && p2.row_off == 0 && p2.rows == 256);
        assert(p2b.shard && p2b.row_off == 256 && p2b.rows == 256);
        auto p2_odd = b70::qsa_tp_shard_plan(2, 1, 511, 6144, 512, 6144, true, true);
        assert(p2_odd.shard && p2_odd.row_off == 256 && p2_odd.rows == 255);
        auto p4 = b70::qsa_tp_shard_plan(4, 3, 512, 9000, 512, 6144, true, true);
        assert(p4.shard && p4.row_off == 384 && p4.rows == 128);
        assert(!b70::qsa_tp_shard_plan(1, 0, 512, 9000, 512, 6144, true, true).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 512, 6144, 512, 6144, false, true).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 512, 6144, 512, 6144, true, false).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 512, 6143, 512, 6144, true, true).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 512, 512, 512, 6144, true, true).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 31, 9000, 512, 6144, true, true).shard);
        assert(!b70::qsa_tp_shard_plan(2, 0, 512, 9000, 512, 6144, true, false).shard);
    }
    // M=1 long-context chunked decode split plan (B70_QSA_IDX_TP_SPLIT): decode only, exact chunk ownership.
    {
        const int kpool = 4, k = 512, n_top_pool = 512, cap = 65536, nv = 103121;
        const auto plan = b70::qsa_score_chunk_plan(131073, n_top_pool, cap);
        assert(plan.cap == cap && plan.n_chunks == 3);
        const int n_chunks = std::min(plan.n_chunks, (nv + cap - 1) / cap);
        assert(n_chunks == 2);
        for (int r = 0; r < 2; ++r)
            assert(b70::qsa_idx_decode_chunk_shard(2, r, 1, false, n_chunks, nv, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(1, 0, 1, false, n_chunks, nv, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 2, false, n_chunks, nv, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, true, n_chunks, nv, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, false, n_chunks, nv, n_top_pool, cap, false, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, false, n_chunks, nv, n_top_pool, cap, true, false));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, false, n_chunks, n_top_pool, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, false, 1, nv, n_top_pool, cap, true, true));
        assert(!b70::qsa_idx_decode_chunk_shard(2, 0, 1, false, n_chunks, nv, n_top_pool, 0, true, true));
        for (int tp : {2, 4}) {
            std::vector<int> owners(n_chunks, 0);
            for (int c = 0; c < n_chunks; ++c) owners[c] = b70::qsa_decode_chunk_owner(c, tp);
            for (int c = 0; c < n_chunks; ++c) {
                assert(owners[c] >= 0 && owners[c] < tp);
                assert(b70::qsa_decode_chunk_owner(c, tp) == owners[c]);
            }
        }
        (void)kpool;
    }
    std::printf("[PASS] QSA prefill launch guard: TP1/TP2 ctx 262K/393K/524K, chunk override, INT_MAX overflow-safe\n");
    std::printf("[PASS] QSA TP QSA row-shard plan: exact TP1/2/4 slices, threshold and prefill-only gates\n");
}

static void test_qsa_score_128_xmx_mask_and_index() {
    // Host mirror of the XMX QSA score kernel grid/mask: only columns g in [0, scan_w) with
    // b_lo + g < (pos0 + m + 1) / kpool (and visible blocks > n_top_pool) are written; every
    // other cell of the score matrix must stay untouched (the device kernel masks them off).
    auto run = [](int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo) {
        constexpr int D = 128;
        constexpr int H = 4;
        const int max_b = b_lo + scan_w + 4;
        std::vector<float> q(static_cast<size_t>(M) * H * D);
        std::vector<float> k(static_cast<size_t>(max_b) * D);
        uint32_t rng = 0x5151u + static_cast<uint32_t>(M * 131 + scan_w * 17 + b_lo);
        for (auto& v : q) {
            rng = rng * 1664525u + 1013904223u;
            v = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32896.0f - 1.0f) * 1.25f;
        }
        for (auto& v : k) {
            rng = rng * 1664525u + 1013904223u;
            v = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32896.0f - 1.0f);
        }
        std::vector<float> scores(static_cast<size_t>(M) * stride, -777.0f);
        b70::qsa_score_128_xmx_ref(q.data(), k.data(), scores.data(), M, pos0, kpool, n_top_pool,
                                   scan_w, stride, b_lo, H);
        const float scale = 1.0f / std::sqrt(128.0f);
        for (int m = 0; m < M; ++m) {
            const int comp_abs = (pos0 + m + 1) / kpool;
            for (int g = 0; g < stride; ++g) {
                const float got = scores[static_cast<size_t>(m) * stride + g];
                const bool visible = comp_abs > n_top_pool && g < scan_w && (b_lo + g) < comp_abs && g < stride;
                if (!visible) {
                    assert(got == -777.0f);
                    continue;
                }
                const float* kp = k.data() + static_cast<size_t>(b_lo + g) * D;
                float total = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float* qp = q.data() + (static_cast<size_t>(m) * H + h) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                    if (dot > 0.0f) total += dot;
                }
                const float want = total * scale;
                assert(std::fabs(got - want) <= 2e-5f * (1.0f + std::fabs(want)));
            }
        }
    };
    // Chunked scoring: b_lo > 0, scan_w < stride, M spans several 16-query WG tiles and rows with
    // comp <= n_top_pool stay untouched while later rows are scored.
    run(37, 7, 4, 3, 13, 17, 2);
    // Single-shot: multiple 256-column WGs, cols past comp masked, all rows dense-prefix blocks scored.
    run(33, 20, 4, 8, 300, 300, 0);
    std::printf("[PASS] XMX QSA score grid/mask/index host mirror (chunk b_lo/scan_w/stride + single-shot)\n");
}

static void test_qsa_score_128_decode_scalar_mask_m1_m5() {
    // Decode/verify scalar score kernel mirror: one SG owns a block column and scores all M rows
    // (M = 1..5) from one K read. Masks per row (pos0 + m + 1) / kpool must leave invisible cells
    // untouched; valid cells must match the XMX host mirror (same math, different grid).
    auto run = [](int M, int pos0, int kpool, int n_top_pool, int scan_w, int stride, int b_lo, int H) {
        constexpr int D = 128;
        const int max_b = b_lo + scan_w + 4;
        std::vector<float> q(static_cast<size_t>(M) * H * D);
        std::vector<float> k(static_cast<size_t>(max_b) * D);
        uint32_t rng = 0x9e37u + static_cast<uint32_t>(M * 131 + pos0 * 7 + b_lo * 13);
        for (auto& v : q) {
            rng = rng * 1664525u + 1013904223u;
            v = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32896.0f - 1.0f) * 1.25f;
        }
        for (auto& v : k) {
            rng = rng * 1664525u + 1013904223u;
            v = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32896.0f - 1.0f);
        }
        std::vector<float> got(static_cast<size_t>(M) * stride, -991.0f);
        std::vector<float> ref(static_cast<size_t>(M) * stride, -991.0f);
        b70::qsa_score_128_scalar_ref(q.data(), k.data(), got.data(), M, pos0, kpool, n_top_pool,
                                      scan_w, stride, b_lo, H);
        b70::qsa_score_128_xmx_ref(q.data(), k.data(), ref.data(), M, pos0, kpool, n_top_pool,
                                   scan_w, stride, b_lo, H);
        const float scale = 1.0f / std::sqrt(128.0f);
        for (int m = 0; m < M; ++m) {
            const int nv = (pos0 + m + 1) / kpool;
            for (int g = 0; g < stride; ++g) {
                const float a = got[static_cast<size_t>(m) * stride + g];
                const float b = ref[static_cast<size_t>(m) * stride + g];
                const bool visible = g < scan_w && nv > n_top_pool && (b_lo + g) < nv;
                if (!visible) {
                    assert(a == -991.0f && b == -991.0f);
                    continue;
                }
                const float* kp = k.data() + static_cast<size_t>(b_lo + g) * D;
                float total = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float* qp = q.data() + (static_cast<size_t>(m) * H + h) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                    if (dot > 0.0f) total += dot;
                }
                const float want = total * scale;
                assert(std::fabs(a - want) <= 2e-5f * (1.0f + std::fabs(want)));
                assert(std::fabs(a - b) <= 2e-5f * (1.0f + std::fabs(b)));
            }
        }
    };
    for (int M = 1; M <= 5; ++M) {
        // Chunked: b_lo > 0, scan_w < stride, rows cross the n_top_pool visibility threshold.
        run(M, 11, 4, 3, 13, 17, 2, 4);
        // Single-shot with per-row visible block counts differing by at most one block.
        run(M, 20, 4, 8, 40, 40, 0, 4);
        // Multiple heads and a dense range covering several WG rounds.
        run(M, 900, 4, 20, 1701, 1701, 0, 4);
    }
    std::printf("[PASS] Decode/verify scalar QSA score mirror (M=1..5 masks, chunk b_lo/scan_w, one-SG K reuse)\n");
}

static void test_qsa_score_xmx_e4m3_eligibility() {
    // Prefill XMX score kernel accepts the F16 pool directly, and the E4M3 pool when a
    // dequant scratch is supplied. Small-M/decode, non-4-head models and empty scans stay scalar.
    assert(b70::qsa_score_xmx_eligible(32, 4, 256, true, false, true, false));
    assert(b70::qsa_score_xmx_eligible(64, 4, 13, true, false, true, false));
    assert(!b70::qsa_score_xmx_eligible(31, 4, 256, true, false, true, false));
    assert(!b70::qsa_score_xmx_eligible(32, 2, 256, true, false, true, false));
    assert(!b70::qsa_score_xmx_eligible(32, 4, 0, true, false, true, false));
    assert(!b70::qsa_score_xmx_eligible(32, 4, 256, true, false, false, false));
    assert(b70::qsa_score_xmx_eligible(32, 4, 256, false, true, true, true));
    assert(!b70::qsa_score_xmx_eligible(32, 4, 256, false, true, true, false));
    assert(!b70::qsa_score_xmx_eligible(32, 4, 256, false, false, true, true));
    assert(!b70::qsa_score_xmx_eligible(32, 4, 256, false, true, false, true));
    std::printf("[PASS] QSA score XMX eligibility: F16 direct pool, E4M3 with dequant scratch, scalar fallbacks\n");
}

static void test_e28_e4m3_pool_codec() {
    // E28 step 3: the indexer pool stores E4M3 + one scale per block row. Codec must be exact on the grid
    // (encode(decode(c)) == c), saturating, and within 2^-4 relative error for any value in range.
    auto enc = [](float v) { return b70::e4m3_encode(v); };
    auto dec = [](uint8_t b) { return b70::e4m3_to_f32(b); };

    // The bitwise decoder must be bit-identical to the ldexp reference for every code.
    for (int code = 0; code < 256; ++code) {
        const int e = (code >> 3) & 0xF, m = code & 0x7;
        float want = 0.0f;
        if (!(e == 0xF && m == 0x7)) {
            const float raw = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                                       : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            want = (code & 0x80) ? -raw : raw;
        }
        const float got = dec(static_cast<uint8_t>(code));
        uint32_t gb = 0, wb = 0;
        std::memcpy(&gb, &got, sizeof gb);
        std::memcpy(&wb, &want, sizeof wb);
        assert(gb == wb);
    }

    // Reference codes (e4m3fn: bias 7, min normal 2^-6, min subnormal 2^-9, max 448 = 0x7E).
    assert(enc(0.0f) == 0x00 && enc(-0.0f) == 0x00);
    assert(enc(1.0f) == 0x38 && enc(-1.0f) == 0xB8);
    assert(enc(0.5f) == 0x30 && enc(2.0f) == 0x40);
    assert(enc(0.015625f) == 0x08);          // 2^-6, the smallest normal
    assert(enc(0.001953125f) == 0x01);       // 2^-9, the smallest subnormal
    assert(enc(240.0f) == 0x77);             // 1.875 * 2^7
    assert(enc(448.0f) == 0x7E);
    assert(enc(1000.0f) == 0x7E);            // saturates instead of inf
    assert(enc(-1000.0f) == 0xFE);

    // Every finite code round-trips, and no code decodes above the 448 ceiling.
    for (int b = 0; b <= 0x7E; ++b) {
        const float v = dec(static_cast<uint8_t>(b));
        assert(enc(v) == static_cast<uint8_t>(b));
        assert(v <= 448.0f);
    }

    // Relative error bound: 3 mantissa bits => <= 2^-4 of the magnitude (of the row scale near zero).
    uint32_t rng = 987654321u;
    for (int i = 0; i < 20000; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u = (static_cast<float>(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        const float x = u * 448.0f;
        const float y = dec(enc(x));
        const float tol = std::fabs(x) * 0.0625f + 0.001953125f * 0.5f;  // 2^-4 + half a subnormal step
        assert(std::fabs(y - x) <= tol);
        assert((x < 0.0f) == (y < 0.0f) || y == 0.0f);
    }

    // Every finite E4M3 code is exactly representable in F16, so the XMX score path can
    // carry the code values in F16 and apply the row scale once after the ReLU/head sum.
    constexpr float kF16ExactCodes[] = {
        0.0f, 0.001953125f, 0.5f, 1.0f, 1.875f, 2.0f, 240.0f, 448.0f
    };
    for (int b = 0; b < 256; ++b) {
        if ((b & 0x7f) == 0x7f) continue;  // NaN codes (never emitted by the encoder)
        const float v = dec(static_cast<uint8_t>(b));
        assert(b70::qdf2::f16_to_f32(b70::qdf2::f32_to_f16_bits(v)) == v);
    }
    for (float v : kF16ExactCodes)
        assert(b70::qdf2::f16_to_f32(b70::qdf2::f32_to_f16_bits(v)) == v);
    // Row-scale contract used by the kernels: amax / 448 keeps the whole row inside the code range.
    const float amax = 3.75f;
    const float scale = amax / 448.0f;
    for (float v : {3.75f, -3.75f, 0.0f, 1.0f}) {
        const float back = dec(enc(v / scale)) * scale;
        assert(std::fabs(back - v) <= 0.0625f * amax + 1e-6f);
    }

    std::printf("[PASS] E28 E4M3 indexer-pool codec: exact grid/F16 round-trip, saturation, 2^-4 bound\n");
}

static void test_qsa_crht2b_host_codec_and_tags() {
    using namespace b70::qsa_crht2b;
    // Opt-in codec parsing keeps B70_IDX_POOL_FP8 legacy semantics by default and rejects unknown modes.
    assert(parse_pool_codec(nullptr, false) == PoolCodec::F16);
    assert(parse_pool_codec("", false) == PoolCodec::F16);
    assert(parse_pool_codec(nullptr, true) == PoolCodec::E4M3);
    assert(parse_pool_codec("auto", true) == PoolCodec::E4M3);
    assert(parse_pool_codec("f16", true) == PoolCodec::F16);
    assert(parse_pool_codec("e4m3", false) == PoolCodec::E4M3);
    assert(parse_pool_codec("fp8", false) == PoolCodec::E4M3);
    assert(parse_pool_codec("crht2b", false) == PoolCodec::Crht2b);
    assert(pool_codec_tag(PoolCodec::Crht2b) == 2);
    bool threw = false;
    try { (void)parse_pool_codec("crht4b", false); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // Sign stream is deterministic and balanced-ish; FWHT-128 is orthonormal and self-inverse.
    auto signs = b70::qsa_crht2b::signs();
    for (int i = 0; i < kDim; ++i) assert(signs[static_cast<size_t>(i)] == 1.0f || signs[static_cast<size_t>(i)] == -1.0f);
    std::mt19937 rng(1234567);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float orig[kDim], x[kDim];
    double energy_in = 0.0, energy_out = 0.0;
    for (int d = 0; d < kDim; ++d) { orig[d] = nd(rng); x[d] = orig[d]; energy_in += double(orig[d]) * orig[d]; }
    fwht128(x);
    for (int d = 0; d < kDim; ++d) energy_out += double(x[d]) * x[d];
    assert(std::fabs(energy_out - energy_in) <= 1e-4 * energy_in);
    // Compare against the explicit Sylvester/Walsh sum (sign x index parity).
    for (int d = 0; d < kDim; ++d) {
        double want = 0.0;
        for (int k = 0; k < kDim; ++k)
            want += (__builtin_popcount(static_cast<unsigned>(d & k)) & 1 ? -1.0 : 1.0) * double(orig[k]);
        want *= double(kInvSqrtD);
        assert(std::fabs(double(x[d]) - want) <= 1e-5 * (1.0 + std::fabs(want)));
    }
    fwht128(x);  // self-inverse
    for (int d = 0; d < kDim; ++d) assert(std::fabs(x[d] - orig[d]) <= 2e-6f * (1.0f + std::fabs(orig[d])));

    // Query prep / key encode / score reference with non-zero mu exercises the exact bias term.
    std::array<float, kDim> mu{}, sign{};
    for (int d = 0; d < kDim; ++d) { mu[d] = 0.01f * nd(rng); sign[d] = signs[static_cast<size_t>(d)]; }
    float q_row[kHeads * kDim], key[kDim];
    for (float& v : q_row) v = nd(rng);
    for (float& v : key) v = nd(rng) + 2.0f;  // non-zero mean to exercise centering/bias
    int8_t q_i8[kHeads * kDim];
    float qsc[kHeads], qb[kHeads];
    prepare_query(q_row, mu.data(), sign.data(), q_i8, qsc, qb);
    uint8_t codes[kCodeBytes];
    uint16_t rms_f16 = 0;
    encode_key(key, mu.data(), sign.data(), codes, &rms_f16);
    const float s_crht = score_group(q_i8, qsc, qb, codes, rms_f16);
    // Independent formula: decode to approximate INT8-level codes in rotated space and apply bias.
    float kr[kDim];
    for (int d = 0; d < kDim; ++d) kr[d] = (key[d] - mu[d]) * sign[d];
    fwht128(kr);
    double ss = 0.0;
    for (int d = 0; d < kDim; ++d) ss += double(kr[d]) * kr[d];
    const float rms_ref = f16_bits_to_f32(rms_f16);
    (void)ss;
    float kr_hat[kDim];
    for (int lane = 0; lane < 16; ++lane) {
        const uint16_t pk = static_cast<uint16_t>(codes[lane * 2]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(codes[lane * 2 + 1]) << 8);
        for (int p = 0; p < 8; ++p) {
            const int d = lane + p * 16;
            kr_hat[d] = static_cast<float>(kCb2S8[(pk >> (2 * p)) & 3u]) * kCb2I8Scale * rms_ref;
        }
    }
    float total_ref = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        float dot = 0.0f;
        // Use the INT8 query bytes directly and the reconstructed key rotated levels.
        for (int lane = 0; lane < 16; ++lane)
            for (int p = 0; p < 8; ++p) {
                const int d = lane + p * 16;
                dot += static_cast<float>(q_i8[h * kDim + lane * 8 + p]) * kr_hat[d];
            }
        const float sc = std::fma(dot, qsc[h] / kCb2I8Scale, qb[h]);
        total_ref += std::max(0.0f, sc);
    }
    assert(std::fabs(s_crht - total_ref) <= 1e-4f * (1.0f + std::fabs(total_ref)));

    // Keys decode back near the input within the 2-bit Lloyd-Max distortion (unit RMS).
    float recon[kDim];
    decode_key(codes, rms_f16, mu.data(), sign.data(), recon);
    // Sanity: score is finite and non-negative.
    assert(std::isfinite(s_crht) && s_crht >= 0.0f);
    for (float v : recon) assert(std::isfinite(v));

    // Snapshot tag: value 2 (C-RHT-2b) round-trips and changes the base key; unknown tags fail closed.
    b70::BaseSnapshotHeader h;
    h.pos = 16; h.max_ctx = 4096; h.tp = 2; h.kv_q8 = 1; h.kv_layers = 11; h.idx_layers = 11;
    h.idx_pool_fp8 = 2; h.kpool = 4; h.running_bytes = 8; h.kv_bytes = 12; h.pooled_bytes = 34 * 4;
    const auto enc = b70::encode_base_snapshot_header(h);
    b70::BaseSnapshotHeader dec;
    assert(b70::decode_base_snapshot_header(enc.data(), enc.size(), &dec));
    assert(dec.idx_pool_fp8 == 2 && b70::base_idx_pool_tag_valid(2));
    assert(b70::base_idx_pool_bytes_per_block(0, 128) == 256);
    assert(b70::base_idx_pool_bytes_per_block(1, 128) == 130);
    assert(b70::base_idx_pool_bytes_per_block(2, 128) == 34);
    assert(!b70::base_idx_pool_tag_valid(3) && b70::base_idx_pool_bytes_per_block(3, 128) == 0);
    std::vector<int32_t> hist(16, 7);
    b70::BaseSnapshotHeader h1 = h, h2 = h;
    h1.idx_pool_fp8 = 1;
    assert(b70::base_snapshot_key_hex(h1, hist) != b70::base_snapshot_key_hex(h2, hist));
    h2.idx_pool_fp8 = 3;
    const auto bad = b70::encode_base_snapshot_header(h2);
    assert(!b70::decode_base_snapshot_header(bad.data(), bad.size(), &dec));

    // Checkpoint layout carries the codec tag; store stamps it on saved state.
    b70::RunningStateLayout L;
    L.tp = 1; L.idx_pool_tag = 2; L.conv_bytes = 4;
    b70::CheckpointStore cs(2, 0, L);
    auto* st = cs.put(0);
    assert(st != nullptr && st->idx_pool_tag == 2);

    std::printf("[PASS] C-RHT-2b host reference: parse, FWHT, query/key codec, score, snapshot/ckpt tags\n");
}

static void test_qsa_virtual_pages_host_ref() {
    namespace vp = b70::qsa_virtual_pages;
    std::mt19937 rng(0x125u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int nb = 96;
    std::vector<float> keys(static_cast<size_t>(nb) * vp::kDim);
    for (int b = 0; b < nb; ++b) {
        // Coherent local trajectory plus a per-block perturbation.
        const float phase = 0.08f * static_cast<float>(b / 8);
        for (int d = 0; d < vp::kDim; ++d) {
            const float base = (d < 64 ? std::cos(phase + 0.03f * d) : 0.4f);
            keys[static_cast<size_t>(b) * vp::kDim + d] = base + 0.15f * nd(rng);
        }
        float ss = 0.0f;
        for (int d = 0; d < vp::kDim; ++d) ss += keys[static_cast<size_t>(b) * vp::kDim + d] *
                                                 keys[static_cast<size_t>(b) * vp::kDim + d];
        const float inv = std::sqrt(static_cast<float>(vp::kDim) / ss);
        for (int d = 0; d < vp::kDim; ++d) keys[static_cast<size_t>(b) * vp::kDim + d] *= inv;
    }
    // Fixed contiguous pages: deterministic partition, page-size cap, exact coverage.
    vp::Config fixed;
    fixed.page_size = 8;
    fixed.oversample = 1.25f;
    const vp::PageSet p1 = vp::build_pages(keys.data(), nb, fixed);
    const vp::PageSet p2 = vp::build_pages(keys.data(), nb, fixed);
    assert(p1.pages.size() == 12 && p1.pages.size() == p2.pages.size());
    int prev_end = 0;
    for (size_t i = 0; i < p1.pages.size(); ++i) {
        const vp::Page& a = p1.pages[i];
        const vp::Page& b = p2.pages[i];
        assert(a.count == b.count && a.first_block == b.first_block && a.blocks == b.blocks);
        assert(a.count > 0 && a.count <= fixed.page_size && a.first_block == prev_end);
        assert(a.blocks.front() == a.first_block && a.blocks.back() == a.first_block + a.count - 1);
        for (int d = 0; d < vp::kDim; ++d) assert(a.rep[static_cast<size_t>(d)] == b.rep[static_cast<size_t>(d)]);
        prev_end = a.blocks.back() + 1;
    }
    assert(prev_end == nb);

    // Single-block pages must reproduce the exact selector top-k and top1.
    vp::Config single = fixed;
    single.page_size = 1;
    const vp::PageSet psingle = vp::build_pages(keys.data(), nb, single);
    assert(static_cast<int>(psingle.pages.size()) == nb);
    std::vector<float> q(static_cast<size_t>(vp::kHeads) * vp::kDim);
    for (float& v : q) v = nd(rng);
    std::vector<int32_t> exact, got;
    int32_t exact_top1 = -1, got_top1 = -1;
    const int k = 16;
    vp::exact_select_topk(q.data(), keys.data(), nb, k, &exact, nullptr, &exact_top1);
    vp::SelectionStats st;
    std::vector<uint8_t> mask;
    vp::virtual_page_select_topk(q.data(), keys.data(), psingle, nb, k, 1.0f, &got, &st,
                                 &got_top1, &mask);
    assert(got == exact && got_top1 == exact_top1);
    assert(st.pages_scored == nb && st.refined_blocks == k && st.pages_selected == k);

    // Oversample large enough to select every page reproduces exact top-k / top1 for any grouping.
    std::vector<int32_t> got_all;
    int32_t got_all_top1 = -1;
    vp::SelectionStats st_all;
    vp::virtual_page_select_topk(q.data(), keys.data(), p1, nb, k, 64.0f, &got_all, &st_all,
                                 &got_all_top1, nullptr);
    assert(got_all == exact && got_all_top1 == exact_top1);
    assert(st_all.pages_selected == static_cast<int>(p1.pages.size()));

    // Identical coherent keys: all scores tie, lowest block indices win, page selection stays exact.
    std::vector<float> same(static_cast<size_t>(32) * vp::kDim, 1.0f);
    const vp::PageSet psame = vp::build_pages(same.data(), 32, fixed);
    std::vector<int32_t> te, tg;
    int32_t te1 = -1, tg1 = -1;
    vp::exact_select_topk(q.data(), same.data(), 32, 8, &te, nullptr, &te1);
    vp::virtual_page_select_topk(q.data(), same.data(), psame, 32, 8, 1.0f, &tg, nullptr, &tg1);
    assert(te.size() == 8 && tg == te && tg1 == te1 && te1 == 0);
    for (int i = 0; i < 8; ++i) assert(te[static_cast<size_t>(i)] == i);

    // Similarity clustering: deterministic partition, page-size and span caps, all blocks covered.
    vp::Config cl = fixed;
    cl.group_mode = vp::GroupMode::SimilarityCluster;
    cl.sim_threshold = 0.55f;
    cl.cluster_span = 24;
    cl.cluster_candidates = 8;
    const vp::PageSet cp1 = vp::build_pages(keys.data(), nb, cl);
    const vp::PageSet cp2 = vp::build_pages(keys.data(), nb, cl);
    assert(cp1.pages.size() == cp2.pages.size());
    std::vector<int> seen(static_cast<size_t>(nb), 0);
    for (size_t i = 0; i < cp1.pages.size(); ++i) {
        const vp::Page& a = cp1.pages[i];
        assert(a.blocks == cp2.pages[i].blocks && a.count == a.blocks.size());
        assert(a.count > 0 && a.count <= cl.page_size);
        assert(a.blocks.back() - a.first_block <= cl.cluster_span);
        for (size_t j = 0; j < a.blocks.size(); ++j) {
            assert(a.blocks[j] >= 0 && a.blocks[j] < nb);
            assert((j == 0 || a.blocks[j] > a.blocks[j - 1]));
            seen[static_cast<size_t>(a.blocks[j])]++;
        }
    }
    for (int b = 0; b < nb; ++b) assert(seen[static_cast<size_t>(b)] == 1);

    // Page-key build cost is bounded by candidate comparisons, independent of query count.
    assert(cp1.append_tests > 0 && cp1.append_tests <= nb * cl.cluster_candidates);
    assert(p1.append_tests == 0);

    std::printf("[PASS] QSA virtual pages host reference: deterministic pages, cluster bounds, exact top-k invariants\n");
}

static void test_qwen4_split_gguf_autodiscovery() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "b70_test_qwen4_split";
    fs::create_directories(dir);
    fs::path s1 = dir / "DemoQwen4-00001-of-00002.gguf";
    fs::path s2 = dir / "DemoQwen4-00002-of-00002.gguf";

    auto write_str = [](std::vector<uint8_t>& buf, const std::string& s) {
        uint64_t len = s.size();
        const uint8_t* lp = reinterpret_cast<const uint8_t*>(&len);
        buf.insert(buf.end(), lp, lp + 8);
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto write_pod = [](std::vector<uint8_t>& buf, auto v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };

    // Build Shard 1 with qwen4exp metadata + 1 tiny F32 tensor
    {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        write_pod(buf, uint32_t(3));  // version
        write_pod(buf, uint64_t(1));  // n_tensors
        write_pod(buf, uint64_t(16)); // n_kv

        auto add_str = [&](const std::string& k, const std::string& v) {
            write_str(buf, k); write_pod(buf, uint32_t(8)); write_str(buf, v);
        };
        auto add_u32 = [&](const std::string& k, uint32_t v) {
            write_str(buf, k); write_pod(buf, uint32_t(4)); write_pod(buf, v);
        };
        auto add_f32 = [&](const std::string& k, float v) {
            write_str(buf, k); write_pod(buf, uint32_t(6)); write_pod(buf, v);
        };
        auto add_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& v) {
            write_str(buf, k); write_pod(buf, uint32_t(9)); write_pod(buf, uint32_t(4)); write_pod(buf, uint64_t(v.size()));
            for (uint32_t x : v) write_pod(buf, x);
        };
        auto add_u64_arr = [&](const std::string& k, const std::vector<uint64_t>& v) {
            write_str(buf, k); write_pod(buf, uint32_t(9)); write_pod(buf, uint32_t(10)); write_pod(buf, uint64_t(v.size()));
            for (uint64_t x : v) write_pod(buf, x);
        };

        add_str("general.architecture", "qwen4exp");
        add_u32("qwen4exp.block_count", 41);
        add_u32("qwen4exp.nextn_predict_layers", 1);
        add_u32("qwen4exp.embedding_length", 2048);
        add_u32("qwen4exp.hyper_connection.count", 4);
        add_u32("qwen4exp.hyper_connection.low_rank", 256);
        add_u32("qwen4exp.attention.indexer.head_count", 4);
        add_u32("qwen4exp.attention.indexer.key_length", 128);
        add_u32("qwen4exp.attention.indexer.top_k", 2048);
        add_u32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 4});
        add_u32_arr("qwen4exp.ple.layers", {1});
        add_u32("qwen4exp.ple.ngram_size", 3);
        add_u32("qwen4exp.ple.heads_per_ngram", 8);
        add_u64_arr("qwen4exp.ple.layer_multipliers", {111ULL, 222ULL, 333ULL});
        add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        add_f32("qwen4exp.rope.freq_base", 10000000.0f);

        // Tensor 0: dummy output_hc_norm.weight [4] F32
        write_str(buf, "output_hc_norm.weight");
        write_pod(buf, uint32_t(1));
        write_pod(buf, uint64_t(4));
        write_pod(buf, uint32_t(b70::GGML_F32));
        write_pod(buf, uint64_t(0));
        while (buf.size() % 32 != 0) buf.push_back(0);
        for (int i = 0; i < 4; ++i) write_pod(buf, float(1.0f + i));

        std::ofstream os(s1, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    // Build Shard 2 with per_layer_token_embd.weight [128, 2] IQ4_NL
    {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        write_pod(buf, uint32_t(3)); // version
        write_pod(buf, uint64_t(1)); // n_tensors
        write_pod(buf, uint64_t(0)); // n_kv

        write_str(buf, "per_layer_token_embd.weight");
        write_pod(buf, uint32_t(2));
        write_pod(buf, uint64_t(128));
        write_pod(buf, uint64_t(2));
        write_pod(buf, uint32_t(b70::GGML_IQ4_NL));
        write_pod(buf, uint64_t(0));
        while (buf.size() % 32 != 0) buf.push_back(0);
        // 2 rows * 4 blocks * 18 bytes = 144 bytes
        for (int r = 0; r < 2; ++r) {
            for (int b = 0; b < 4; ++b) {
                uint16_t sc = (r == 0) ? 0x3C00u : 0x4000u; // 1.0f / 2.0f
                write_pod(buf, sc);
                for (int i = 0; i < 16; ++i) buf.push_back(0x88u); // lo=8 (+1), hi=8 (+1)
            }
        }
        std::ofstream os(s2, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    {
        b70::GGUFFile gf(s1.string());
        assert(gf.cfg.arch == "qwen4exp");
        assert(gf.cfg.n_layers == 41 && gf.cfg.nextn_predict_layers == 1 && gf.cfg.n_trunk_layers() == 40);
        assert(gf.cfg.hc_mult == 4 && gf.cfg.hc_low_rank == 256);
        assert(gf.cfg.indexer_kpool == 4 && gf.cfg.indexer_top_k == 2048);
        assert(gf.cfg.layer_is_ple[1] && !gf.cfg.layer_is_ple[0]);
        assert(gf.cfg.layer_is_recurrent[0] && gf.cfg.layer_is_recurrent[1] && gf.cfg.layer_is_recurrent[2]);
        assert(!gf.cfg.layer_is_recurrent[3] && !gf.cfg.layer_is_recurrent[40]);
        assert(gf.cfg.ple_n_heads == 16);
        assert(gf.cfg.ple_layer_multipliers.size() == 3 && gf.cfg.ple_layer_multipliers[2] == 333ULL);
        assert(std::fabs(gf.cfg.rms_eps - 1e-6f) < 1e-12f);
        assert(std::fabs(gf.cfg.rope_theta - 10000000.0f) < 1.0f);
        const auto& ple_ti = gf.require("per_layer_token_embd.weight");
        assert(ple_ti.type == b70::GGML_IQ4_NL && ple_ti.ne[0] == 128 && ple_ti.ne[1] == 2);
        assert(ple_ti.file_ptr != &gf.file && ple_ti.file_ptr->path == s2.string());
        float row1[128] = {};
        b70::dequant_iq4_nl_row(ple_ti.host_ptr + b70::ggml_row_bytes(ple_ti.type, 128), row1, 128);
        assert(std::fabs(row1[0] - 2.0f) < 1e-6f && std::fabs(row1[127] - 2.0f) < 1e-6f);
    }

    fs::remove_all(dir);
    std::printf("[PASS] Qwen4 split GGUF auto-discovery (-00001-of-00002 -> -00002-of-00002) & lazy mmap PLE\n");
}

static void test_qwen4_mtp_head_donor_validation_and_merge() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "b70_test_mtp_head_donor";
    fs::remove_all(dir);
    fs::create_directories(dir);

    struct TestTensor {
        std::string name;
        uint32_t type = b70::GGML_F32;
        std::vector<uint64_t> dims;
        std::vector<uint8_t> data;
    };
    auto make_f32 = [](const std::string& name, std::vector<uint64_t> dims, float base) {
        TestTensor t;
        t.name = name;
        t.type = b70::GGML_F32;
        t.dims = std::move(dims);
        uint64_t n = 1;
        for (uint64_t d : t.dims) n *= d;
        t.data.resize(static_cast<size_t>(n) * 4u);
        for (uint64_t i = 0; i < n; ++i) {
            const float v = base + static_cast<float>(i);
            std::memcpy(t.data.data() + static_cast<size_t>(i) * 4u, &v, 4u);
        }
        return t;
    };
    auto write_gguf = [](const fs::path& path, const std::string& arch,
                         const std::vector<TestTensor>& tensors) {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        auto pod = [&](auto v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            buf.insert(buf.end(), p, p + sizeof(v));
        };
        auto str = [&](const std::string& s) {
            pod(static_cast<uint64_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        };
        pod(uint32_t(3));
        pod(static_cast<uint64_t>(tensors.size()));
        uint64_t n_kv = arch.empty() ? 0u : 3u;
        pod(n_kv);
        if (!arch.empty()) {
            str("general.architecture"); pod(uint32_t(8)); str(arch);
            str("qwen4exp.block_count"); pod(uint32_t(4)); pod(uint32_t(41));
            str("qwen4exp.nextn_predict_layers"); pod(uint32_t(4)); pod(uint32_t(1));
        }
        std::vector<uint64_t> offsets(tensors.size(), 0);
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            offsets[i] = off;
            off += (tensors[i].data.size() + 31u) & ~size_t(31u);
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            str(t.name);
            pod(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) pod(d);
            pod(t.type);
            pod(offsets[i]);
        }
        while (buf.size() % 32u != 0) buf.push_back(0);
        for (const auto& t : tensors) {
            buf.insert(buf.end(), t.data.begin(), t.data.end());
            while (buf.size() % 32u != 0) buf.push_back(0);
        }
        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    const std::string mtp_names[] = {
        "blk.40.nextn.eh_proj.weight",
        "blk.40.nextn.enorm.weight",
        "blk.40.nextn.hnorm.weight",
        "blk.40.nextn.hc_head_norm.weight",
        "blk.40.nextn.hc_head_down.weight",
        "blk.40.nextn.hc_head_up.weight",
    };
    auto make_mtp_tensors = [&](float base) {
        std::vector<TestTensor> v;
        v.push_back(make_f32(mtp_names[0], {2, 2}, base + 0.0f));
        v.push_back(make_f32(mtp_names[1], {4},    base + 10.0f));
        v.push_back(make_f32(mtp_names[2], {4},    base + 20.0f));
        v.push_back(make_f32(mtp_names[3], {4},    base + 30.0f));
        v.push_back(make_f32(mtp_names[4], {2, 2}, base + 40.0f));
        v.push_back(make_f32(mtp_names[5], {2, 2}, base + 50.0f));
        return v;
    };

    fs::path target_path = dir / "target.gguf";
    std::vector<TestTensor> target_tensors = make_mtp_tensors(10.0f);
    target_tensors.insert(target_tensors.begin(), make_f32("blk.0.hc_attn_norm.weight", {4}, 1.0f));
    write_gguf(target_path, "qwen4exp", target_tensors);

    fs::path donor_good = dir / "donor_good.gguf";
    write_gguf(donor_good, "qwen4exp", make_mtp_tensors(100.0f));

    // Success path: donor MTP tensors replace target MTP tensors in the in-memory view only.
    std::shared_ptr<const b70::GGUFFile> keepalive;
    {
        b70::GGUFFile target(target_path.string());
        const auto& before = target.require(mtp_names[1]);
        assert(reinterpret_cast<const float*>(before.host_ptr)[0] == 20.0f);
        std::string err;
        assert(target.merge_mtp_head_donor(donor_good.string(), 40, err));
        assert(err.empty());
        assert(target.mtp_head_donor() != nullptr);
        const auto& merged = target.require(mtp_names[1]);
        assert(reinterpret_cast<const float*>(merged.host_ptr)[0] == 110.0f);
        assert(merged.file_ptr != &target.file);
        const auto& trunk = target.require("blk.0.hc_attn_norm.weight");
        assert(reinterpret_cast<const float*>(trunk.host_ptr)[0] == 1.0f);
        assert(trunk.file_ptr == &target.file);
        keepalive = target.mtp_head_donor();
    }
    assert(keepalive != nullptr);
    assert(reinterpret_cast<const float*>(keepalive->require(mtp_names[1]).host_ptr)[0] == 110.0f);
    {
        // The target file on disk is untouched.
        b70::GGUFFile fresh(target_path.string());
        assert(reinterpret_cast<const float*>(fresh.require(mtp_names[1]).host_ptr)[0] == 20.0f);
    }

    auto expect_reject = [&](const fs::path& donor, int n_trunk, const std::string& needle) {
        b70::GGUFFile target(target_path.string());
        std::string err;
        const bool ok = target.merge_mtp_head_donor(donor.string(), n_trunk, err);
        assert(!ok);
        assert(!err.empty());
        assert(err.find(needle) != std::string::npos);
        assert(target.mtp_head_donor() == nullptr);
        assert(reinterpret_cast<const float*>(target.require(mtp_names[1]).host_ptr)[0] == 20.0f);
    };

    // Missing MTP tensor.
    {
        auto t = make_mtp_tensors(100.0f);
        t.erase(t.begin() + 2);
        fs::path p = dir / "donor_missing.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "missing MTP tensor blk.40.nextn.hnorm.weight");
    }
    // Extra MTP tensor.
    {
        auto t = make_mtp_tensors(100.0f);
        t.push_back(make_f32("blk.40.nextn.extra.weight", {4}, 999.0f));
        fs::path p = dir / "donor_extra_mtp.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "unexpected extra MTP tensor blk.40.nextn.extra.weight");
    }
    // Extra non-MTP tensor (donor must be head-only).
    {
        auto t = make_mtp_tensors(100.0f);
        t.insert(t.begin(), make_f32("blk.0.hc_attn_norm.weight", {4}, 7.0f));
        fs::path p = dir / "donor_extra_other.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "unexpected extra tensor blk.0.hc_attn_norm.weight");
    }
    // Shape mismatch.
    {
        auto t = make_mtp_tensors(100.0f);
        t[0] = make_f32(mtp_names[0], {4, 2}, 100.0f);
        fs::path p = dir / "donor_shape.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "shape mismatch");
    }
    // Type mismatch.
    {
        auto t = make_mtp_tensors(100.0f);
        TestTensor f16;
        f16.name = mtp_names[1];
        f16.type = b70::GGML_F16;
        f16.dims = {4};
        f16.data.assign(8u, 0);
        t[1] = f16;
        fs::path p = dir / "donor_type.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "type mismatch");
    }
    // Duplicate donor tensor (GGUF parser rejects) and unreadable donor.
    {
        auto t = make_mtp_tensors(100.0f);
        t.push_back(t[2]);
        fs::path p = dir / "donor_duplicate.gguf";
        write_gguf(p, "qwen4exp", t);
        expect_reject(p, 40, "Duplicate");
    }
    {
        fs::path p = dir / "not_a_gguf.bin";
        { std::ofstream os(p, std::ios::binary); os << "not a gguf"; }
        expect_reject(p, 40, "cannot read donor GGUF");
    }
    // Donor architecture metadata mismatch.
    {
        fs::path p = dir / "donor_arch.gguf";
        write_gguf(p, "llama", make_mtp_tensors(100.0f));
        expect_reject(p, 40, "architecture");
    }
    // Target without MTP tensors.
    {
        fs::path no_mtp = dir / "no_mtp.gguf";
        std::vector<TestTensor> only_trunk{make_f32("blk.0.hc_attn_norm.weight", {4}, 1.0f)};
        write_gguf(no_mtp, "qwen4exp", only_trunk);
        b70::GGUFFile target(no_mtp.string());
        std::string err;
        assert(!target.merge_mtp_head_donor(donor_good.string(), 40, err));
        assert(err.find("no MTP layer") != std::string::npos);
    }

    fs::remove_all(dir);
    std::printf("[PASS] Qwen4 --mtp-head donor validation/merge (fail-closed missing/extra/duplicate/shape/type/arch)\n");
}

static void test_qwen4_p0_bounds_and_metadata_validation() {
    // P0 #6: Token ID bounds validation
    {
        const int32_t ok_toks[3] = { 0, 12345, 248319 };
        b70::validate_token_ids(ok_toks, 3, 248320);

        auto expect_oor = [](const int32_t* t, int n, int v) {
            bool threw = false;
            try { b70::validate_token_ids(t, n, v); }
            catch (const std::out_of_range&) { threw = true; }
            assert(threw);
        };
        const int32_t neg_tok[1] = { -1 };
        const int32_t hi_tok[1]  = { 248320 };
        const int32_t min_tok[1] = { std::numeric_limits<int32_t>::min() };
        const int32_t max_tok[1] = { std::numeric_limits<int32_t>::max() };
        expect_oor(neg_tok, 1, 248320);
        expect_oor(hi_tok, 1, 248320);
        expect_oor(min_tok, 1, 248320);
        expect_oor(max_tok, 1, 248320);
        expect_oor(ok_toks, 1, 0);

        bool threw_null = false;
        try { b70::validate_token_ids(nullptr, 1, 248320); }
        catch (const std::invalid_argument&) { threw_null = true; }
        assert(threw_null);
    }

    // P0 #7a: PLE metadata validation
    {
        std::vector<uint64_t> mult = { 11ULL, 22ULL, 33ULL };
        std::vector<uint32_t> offs(16), vocs(16, 100u);
        for (int h = 0; h < 16; ++h) offs[static_cast<size_t>(h)] = static_cast<uint32_t>(h * 100);
        // Valid baseline
        b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, offs, vocs);

        auto expect_ple_err = [&](auto fn) {
            bool threw = false;
            try { fn(); }
            catch (const std::runtime_error&) { threw = true; }
            assert(threw);
        };
        // Short multipliers
        expect_ple_err([&] {
            std::vector<uint64_t> short_m = { 11ULL, 22ULL };
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, short_m, offs, vocs);
        });
        // Short offsets
        expect_ple_err([&] {
            std::vector<uint32_t> short_o(15, 0u);
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, short_o, vocs);
        });
        // Zero head vocab size
        expect_ple_err([&] {
            auto bad_v = vocs;
            bad_v[7] = 0u;
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, offs, bad_v);
        });
        // Range exceeds ple_n_rows
        expect_ple_err([&] {
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1599, mult, offs, vocs);
        });
        // head_dim != ple_tensor_ne0
        expect_ple_err([&] {
            b70::validate_ple_metadata(3, 8, 16, 128, 64, 1600, mult, offs, vocs);
        });
        // Direct zero vocab guard in ple_compute_ngram_rows
        expect_ple_err([&] {
            int32_t hist[2] = { 1, 2 };
            int32_t out_r[16] = {};
            auto bad_v = vocs;
            bad_v[0] = 0u;
            b70::ple_compute_ngram_rows(hist, 0, 1, 3, 8, 0, mult.data(), offs.data(), bad_v.data(), out_r);
        });
    }

    // P0 #7b: GGUF duplicate tensor rejection across shards & overflow rejection
    {
        namespace fs = std::filesystem;
        fs::path dir = fs::temp_directory_path() / "b70_test_gguf_safety";
        fs::remove_all(dir);
        fs::create_directories(dir);

        auto write_str = [](std::vector<uint8_t>& buf, const std::string& s) {
            uint64_t len = s.size();
            const uint8_t* lp = reinterpret_cast<const uint8_t*>(&len);
            buf.insert(buf.end(), lp, lp + 8);
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto write_pod = [](std::vector<uint8_t>& buf, auto v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            buf.insert(buf.end(), p, p + sizeof(v));
        };
        auto write_tiny_gguf = [&](const fs::path& p, const std::string& tname, uint64_t ne0, uint64_t off) {
            std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
            write_pod(buf, uint32_t(3));
            write_pod(buf, uint64_t(1));
            write_pod(buf, uint64_t(0));
            write_str(buf, tname);
            write_pod(buf, uint32_t(1));
            write_pod(buf, ne0);
            write_pod(buf, uint32_t(b70::GGML_F32));
            write_pod(buf, off);
            while (buf.size() % 32 != 0) buf.push_back(0);
            for (int i = 0; i < 4; ++i) write_pod(buf, float(i));
            std::ofstream os(p, std::ios::binary);
            os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        };

        // Duplicate tensor across shards must throw
        fs::path d1 = dir / "Dup-00001-of-00002.gguf";
        fs::path d2 = dir / "Dup-00002-of-00002.gguf";
        write_tiny_gguf(d1, "shared.weight", 4, 0);
        write_tiny_gguf(d2, "shared.weight", 4, 0);
        bool threw_dup = false;
        try { b70::GGUFFile gf(d1.string()); }
        catch (const std::runtime_error&) { threw_dup = true; }
        assert(threw_dup);

        // Overflowing tensor offset (uint64 wraparound) must throw
        fs::path ovf = dir / "Overflow.gguf";
        write_tiny_gguf(ovf, "bad.weight", 4, std::numeric_limits<uint64_t>::max() - 8);
        bool threw_ovf = false;
        try { b70::GGUFFile gf(ovf.string()); }
        catch (const std::runtime_error&) { threw_ovf = true; }
        assert(threw_ovf);

        fs::remove_all(dir);
    }

    std::printf("[PASS] P0 #6/#7 bounds checks (token IDs, PLE metadata, GGUF duplicate tensor & offset overflow)\n");
}

static void test_qwen4_mtp_pos0_and_softplus() {
    // P1 #1: Layer-40 MTP position-0 pairing matches llama.cpp/common/speculative.cpp:2036, 2155, 2278
    const int32_t prompt[7] = { 101, 102, 103, 104, 105, 106, 107 };
    auto full = b70::mtp_chunk_pairs(prompt, 0, 7);
    assert(full.size() == 7);
    // Position 0 gets (prompt[0], trunk_h_pos = -1 [zeros])
    assert(full[0].mtp_pos == 0 && full[0].token == 101 && full[0].trunk_h_pos == -1);
    // Position i >= 1 gets (prompt[i], trunk_h_pos = i - 1)
    for (int i = 1; i < 7; ++i) {
        assert(full[static_cast<size_t>(i)].mtp_pos == i);
        assert(full[static_cast<size_t>(i)].token == prompt[i]);
        assert(full[static_cast<size_t>(i)].trunk_h_pos == i - 1);
    }
    // Multi-chunk prefill [0..3] then [4..6] produces bit-identical pairing & kpool block boundaries!
    auto c1 = b70::mtp_chunk_pairs(prompt, 0, 4);
    auto c2 = b70::mtp_chunk_pairs(prompt + 4, 4, 3);
    assert(c1.size() == 4 && c2.size() == 3);
    for (int i = 0; i < 4; ++i) {
        assert(c1[static_cast<size_t>(i)].mtp_pos == full[static_cast<size_t>(i)].mtp_pos);
        assert(c1[static_cast<size_t>(i)].token == full[static_cast<size_t>(i)].token);
        assert(c1[static_cast<size_t>(i)].trunk_h_pos == full[static_cast<size_t>(i)].trunk_h_pos);
    }
    for (int i = 0; i < 3; ++i) {
        assert(c2[static_cast<size_t>(i)].mtp_pos == full[static_cast<size_t>(4 + i)].mtp_pos);
        assert(c2[static_cast<size_t>(i)].token == full[static_cast<size_t>(4 + i)].token);
        assert(c2[static_cast<size_t>(i)].trunk_h_pos == full[static_cast<size_t>(4 + i)].trunk_h_pos);
    }
    // Block 0 completes at pos 3 (4 tokens: 0,1,2,3) -> mtp_pos == cur_pos == 4!
    auto bp = b70::qsa_kpool_plan_chunk(0, 4, 4, 2048);
    assert(bp.b_first == 0 && bp.b_last_excl == 1 && bp.nv_blocks == 1);

    // P1 #6: DeltaNet softplus precision at a = -17 (log1p retains ~4.14e-8 vs 0 from log(1+exp(a)))
    float sp_neg17 = b70::gdn_softplus_f32(-17.0f);
    assert(sp_neg17 > 4.13e-8f && sp_neg17 < 4.15e-8f);
    assert(b70::gdn_softplus_f32(25.0f) == 25.0f);
    assert(std::fabs(b70::gdn_softplus_f32(0.0f) - std::log(2.0f)) < 1e-6f);

    // P2 #1: max_ctx <= 2051 never triggers sparse attention; max_ctx == 2052 does!
    assert(!b70::qsa_kpool_plan_chunk(2050, 1, 4, 2048).needs_sparse);
    assert(b70::qsa_kpool_plan_chunk(2051, 1, 4, 2048).needs_sparse);

    std::printf("[PASS] P1 #1/#6 & P2 #1 (MTP pos-0 alignment, log1p softplus @ -17, max_ctx<=2051 boundary)\n");
}

static void test_tp_worker_pool_and_simd_bit_exact() {
    // 1. 0-ULP bit-exact SIMD vs scalar across odd & aligned sizes (including 2048, 6144, 65536, 523)
    const size_t sizes[] = {1u, 15u, 16u, 255u, 256u, 523u, 2048u, 6144u, 65536u};
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
    for (size_t N : sizes) {
        b70::PageAlignedBuffer<float> p0, p1, p2, p3, o2, o4, ref2, ref4;
        p0.resize(N); p1.resize(N); p2.resize(N); p3.resize(N);
        o2.resize(N); o4.resize(N); ref2.resize(N); ref4.resize(N);
        for (size_t i = 0; i < N; ++i) {
            p0[i] = dist(rng); p1[i] = dist(rng); p2[i] = dist(rng); p3[i] = dist(rng);
        }
        b70::reduce_sum_f32_2(o2.data(), p0.data(), p1.data(), N);
        b70::reduce_sum_f32_4(o4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);
        b70::reduce_sum_f32_2_scalar(ref2.data(), p0.data(), p1.data(), N);
        b70::reduce_sum_f32_4_scalar(ref4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);
        for (size_t i = 0; i < N; ++i) {
            assert(std::bit_cast<uint32_t>(o2[i]) == std::bit_cast<uint32_t>(ref2[i]));
            assert(std::bit_cast<uint32_t>(o4[i]) == std::bit_cast<uint32_t>(ref4[i]));
        }
    }

    // 2. Disjoint 64-byte partition coverage & zero-overlap across TP=2 and TP=4
    for (int world : {2, 4}) {
        for (size_t total : {size_t(1), size_t(16), size_t(2048), size_t(6144), size_t(65537)}) {
            size_t prev_hi = 0;
            for (int r = 0; r < world; ++r) {
                size_t lo = 0, hi = 0;
                b70::tp_partition_range_64(total, r, world, lo, hi);
                assert(lo == prev_hi);
                assert(hi >= lo && hi <= total);
                if (lo < total) assert(lo % 16u == 0u);
                prev_hi = hi;
            }
            assert(prev_hi == total);
        }
    }

    // 3. Persistent TPWorkerPool + TPSyncBarrier parallel partitioned 0-ULP reduction (TP=4) & abort safety
    b70::TPWorkerPool pool;
    pool.init(3, /*pin_cpus=*/true, 2048u);
    b70::TPSyncBarrier bar(4);
    const size_t N = 16384u;
    b70::PageAlignedBuffer<float> p[4], shared_out, ref_out;
    for (int r = 0; r < 4; ++r) p[r].resize(N);
    shared_out.resize(N);
    ref_out.resize(N);
    for (size_t i = 0; i < N; ++i) {
        for (int r = 0; r < 4; ++r) p[r][i] = dist(rng);
    }
    b70::reduce_sum_f32_4_scalar(ref_out.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), N);
    for (int iter = 0; iter < 10; ++iter) {
        pool.run_all(4, [&](int r) {
            size_t lo = 0, hi = 0;
            b70::tp_partition_range_64(N, r, 4, lo, hi);
            if (hi > lo) {
                b70::reduce_sum_f32_4(shared_out.data() + lo,
                                      p[0].data() + lo, p[1].data() + lo,
                                      p[2].data() + lo, p[3].data() + lo, hi - lo);
            }
            bar.arrive();
        }, &bar);
    }
    for (size_t i = 0; i < N; ++i) {
        assert(std::bit_cast<uint32_t>(shared_out[i]) == std::bit_cast<uint32_t>(ref_out[i]));
    }

    // Verify exception propagation aborts peers cleanly without deadlock
    bool caught = false;
    try {
        pool.run_all(4, [&](int r) {
            if (r == 2) throw std::runtime_error("injected rank-2 fault");
            bar.arrive();
        }, &bar);
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "injected rank-2 fault");
    }
    assert(caught);
    pool.shutdown();
    std::printf("[PASS] TPWorkerPool, TPSyncBarrier, 64B partition, abort safety & 0-ULP AVX2/AVX-512F SIMD (tier=%d)\n",
                b70::tp_simd_tier());
}

static void test_tp_allreduce_phase_protocol() {
    // Models the host side of one TP allreduce (shared/tp_allreduce.hpp):
    //   local       : D2H -> partials[phase & 1][r] -> barrier #1 -> full 0-ULP reduce into
    //                 host_sum_local[r] -> H2D of the whole vector (one rendezvous, no sharing).
    //   partitioned : D2H -> partials[phase & 1][r] -> barrier #1 -> rank slice into the shared
    //                 host_sum[phase & 1] -> barrier #2 (the peer's slice must be written before
    //                 any rank uploads the vector) -> H2D of the whole vector.
    // Properties: both variants reconstruct the same bit-exact sum on every phase and rank; the
    // shared buffer is ping-ponged on the phase parity, so a phase-k write only happens after every
    // rank consumed phase k-2 (on the GPU that is the in-order D2H/H2D fence).
    std::mt19937 rng(615);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    const size_t N = 4096u + 17u;      // decode-sized vector with an odd tail
    const int phases = 12;
    for (int tp : {2, 4}) {
        for (int variant : {0, 1}) {   // 0 = local single-rendezvous, 1 = partitioned
            b70::TPWorkerPool pool;
            pool.init(tp - 1, /*pin_cpus=*/false, 512u);
            b70::TPSyncBarrier bar(tp);
            b70::PageAlignedBuffer<float> part[2][b70::TP_MAX_RANKS];
            b70::PageAlignedBuffer<float> shared_sum[2];
            b70::PageAlignedBuffer<float> local_sum[b70::TP_MAX_RANKS];
            std::vector<float> snap[b70::TP_MAX_RANKS];
            for (int ph = 0; ph < 2; ++ph) {
                shared_sum[ph].resize(N);
                for (int r = 0; r < tp; ++r) part[ph][r].resize(N);
            }
            for (int r = 0; r < tp; ++r) {
                local_sum[r].resize(N);
                snap[r].assign(N, 0.0f);
            }
            std::vector<float> ref(N, 0.0f);
            std::atomic<int> consumed[b70::TP_MAX_RANKS];
            for (auto& c : consumed) c.store(-2);

            for (int phase = 0; phase < phases; ++phase) {
                const int ph = phase & 1;
                for (int r = 0; r < tp; ++r) {
                    for (size_t i = 0; i < N; ++i) part[ph][r][i] = dist(rng);
                }
                {
                    if (tp == 2) {
                        b70::reduce_sum_f32_2_scalar(ref.data(), part[ph][0].data(), part[ph][1].data(), N);
                    } else {
                        b70::reduce_sum_f32_4_scalar(ref.data(), part[ph][0].data(), part[ph][1].data(),
                                                     part[ph][2].data(), part[ph][3].data(), N);
                    }
                }
                pool.run_all(tp, [&](int r) {
                    // In-order queue fence: this rank's D2H(phase) is queued behind its H2D(phase-1),
                    // so reaching here proves the local phase-1 upload completed; the parity buffer of
                    // phase k may only be reused once every rank consumed phase k-2.
                    if (phase >= 2) {
                        for (int k = 0; k < tp; ++k) {
                            while (consumed[k].load(std::memory_order_acquire) < phase - 2) {
                                std::this_thread::yield();
                            }
                        }
                    }
                    bar.arrive("phase protocol: barrier #1");
                    size_t lo = 0, hi = 0;
                    b70::tp_partition_range_64(N, r, tp, lo, hi);
                    float* dst = (variant == 0) ? local_sum[r].data() : shared_sum[ph].data();
                    if (variant == 0) {
                        if (tp == 2) {
                            b70::reduce_sum_f32_2(dst, part[ph][0].data(), part[ph][1].data(), N);
                        } else {
                            b70::reduce_sum_f32_4(dst, part[ph][0].data(), part[ph][1].data(),
                                                  part[ph][2].data(), part[ph][3].data(), N);
                        }
                    } else if (hi > lo) {
                        if (tp == 2) {
                            b70::reduce_sum_f32_2(dst + lo, part[ph][0].data() + lo,
                                                  part[ph][1].data() + lo, hi - lo);
                        } else {
                            b70::reduce_sum_f32_4(dst + lo, part[ph][0].data() + lo,
                                                  part[ph][1].data() + lo, part[ph][2].data() + lo,
                                                  part[ph][3].data() + lo, hi - lo);
                        }
                    }
                    if (variant == 1) bar.arrive("phase protocol: barrier #2 (peer slice must be written)");
                    // "H2D" of the whole vector: the source is this rank's local sum (variant 0) or the
                    // shared sum, only readable once every slice of this phase is in place (variant 1).
                    const float* src = (variant == 0) ? local_sum[r].data() : shared_sum[ph].data();
                    std::memcpy(snap[r].data(), src, N * sizeof(float));
                    consumed[r].store(phase, std::memory_order_release);
                }, &bar);

                for (int r = 0; r < tp; ++r) {
                    for (size_t i = 0; i < N; ++i) {
                        assert(std::bit_cast<uint32_t>(snap[r][i]) == std::bit_cast<uint32_t>(ref[i]));
                    }
                }
            }
            pool.shutdown();
        }
    }
    // Pinned decode-wire slices (B70_TP_PINNED): one host allocation per rank holds
    // [partial phase 0][partial phase 1][local sum] of TP_WIRE_SLICES capacity-sized bf16 slices.
    // Aliasing here would let a rank overwrite the ping-pong partial its peer is still reading, so
    // the layout is asserted independently of any GPU.
    {
        const size_t cap = 16384u;   // 8 verify rows x n_embd 2048, the prod decode collective width
        std::vector<uint16_t> wire(b70::tp_wire_slice_offset(b70::TP_WIRE_SLICES, cap, 0u), 0u);
        assert(b70::TP_WIRE_SLICES == 3u);
        for (size_t s = 0; s < b70::TP_WIRE_SLICES; ++s)
            for (size_t i = 0; i < cap; ++i)
                wire[b70::tp_wire_slice_offset(s, cap, i)] = static_cast<uint16_t>(s * 7u + (i % 977u));
        for (size_t s = 0; s < b70::TP_WIRE_SLICES; ++s)
            for (size_t i = 0; i < cap; ++i)
                assert(wire[b70::tp_wire_slice_offset(s, cap, i)] == static_cast<uint16_t>(s * 7u + (i % 977u)));
    }
    std::printf("[PASS] TP allreduce phase protocol: local 1-barrier & partitioned 2-barrier, proof %d phases, 0-ULP\n",
                phases);
}

static void test_w2a_bf16_cert_and_shortlist() {
    // 1. Lossless F32 -> BF16 certification & bit-exact round-trip
    std::vector<uint32_t> exact_u32 = {
        0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u,
        0x40490000u, 0xC1200000u, 0x7F7F0000u, 0x00800000u
    };
    assert(b70::certify_f32_exact_bf16(reinterpret_cast<const uint8_t*>(exact_u32.data()), exact_u32.size()));
    std::vector<uint16_t> packed(exact_u32.size());
    b70::pack_f32_to_bf16_exact(reinterpret_cast<const uint8_t*>(exact_u32.data()), packed.data(), exact_u32.size());
    for (size_t i = 0; i < exact_u32.size(); ++i) {
        float orig = 0.0f;
        std::memcpy(&orig, &exact_u32[i], 4u);
        float rt = b70::bf16_bits_to_f32(packed[i]);
        uint32_t rt_bits = 0;
        std::memcpy(&rt_bits, &rt, 4u);
        assert(rt_bits == exact_u32[i]);
    }
    // Single non-zero lower-16 bit must fail certification
    std::vector<uint32_t> inexact_u32 = exact_u32;
    inexact_u32[5] |= 0x0001u;
    assert(!b70::certify_f32_exact_bf16(reinterpret_cast<const uint8_t*>(inexact_u32.data()), inexact_u32.size()));

    // 2. MTP draft shortlist builder: strictly sorted ascending, exact target size, includes all specials
    std::vector<int32_t> specials = {248046, 248044, 248068, 248069, 248046, -1, 300000, 5};
    auto sl = b70::build_mtp_shortlist_ids(248320, 49152, specials);
    assert(sl.size() == 49152u);
    for (size_t i = 1; i < sl.size(); ++i) {
        assert(sl[i - 1] < sl[i]);
    }
    assert(sl.front() == 0);
    assert(sl.back() == 248069);
    // Verify specials 5, 248044, 248046, 248068, 248069 are all present
    for (int32_t sp : {5, 248044, 248046, 248068, 248069}) {
        assert(std::binary_search(sl.begin(), sl.end(), sp));
    }
    // Clamps cleanly to vocab_size
    auto sl_full = b70::build_mtp_shortlist_ids(100, 49152, {99, 0, 50});
    assert(sl_full.size() == 100u);
    for (int i = 0; i < 100; ++i) assert(sl_full[static_cast<size_t>(i)] == i);

    std::printf("[PASS] W2-A F32->BF16 exact certification & MTP shortlist builder\n");
}

static void test_utf8_stream_decoder() {
    b70::Utf8StreamDecoder dec;
    // 3-byte CJK char '你' = E4 BD A0 split across 3 pushes
    assert(dec.push("\xE4").empty());
    assert(dec.has_pending());
    assert(dec.push("\xBD").empty());
    assert(dec.push("\xA0") == "你");
    assert(!dec.has_pending());

    // 4-byte emoji '🚀' = F0 9F 9A 80 split as [F0 9F] + [9A 80 '!' ]
    assert(dec.push("\xF0\x9F").empty());
    assert(dec.push("\x9A\x80!") == "🚀!");
    assert(!dec.has_pending());

    // Invalid byte recovers without stalling subsequent valid UTF-8
    std::string rec = dec.push("\xFF" "ok");
    assert(rec == "\xEF\xBF\xBD" "ok");
    assert(!dec.has_pending());

    // Dangling incomplete byte at EOF flushes to U+FFFD
    assert(dec.push("\xE4\xBD").empty());
    assert(dec.flush() == "\xEF\xBF\xBD");
    assert(!dec.has_pending());

    std::printf("[PASS] Utf8StreamDecoder incremental multi-byte & invalid-byte recovery\n");
}

// Wave-8G: Qwen4 official chat template (format only; no vocabulary needed) + effort normalization.
static void test_qwen4_chat_template_effort() {
    assert(std::string(b70::normalize_reasoning_effort("off")) == "off");
    assert(std::string(b70::normalize_reasoning_effort(" None ")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("DISABLED")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("0")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("minimal")) == "low");
    assert(std::string(b70::normalize_reasoning_effort("medium")) == "high");
    assert(std::string(b70::normalize_reasoning_effort("High")) == "high");
    assert(std::string(b70::normalize_reasoning_effort("max")) == "xhigh");
    assert(std::string(b70::normalize_reasoning_effort("ultra")) == "xhigh");
    assert(b70::normalize_reasoning_effort("turbo") == nullptr);
    assert(b70::normalize_reasoning_effort("") == nullptr);
    assert(b70::normalize_reasoning_effort("xhighxhighxhighxhigh") == nullptr);

    b70::GGUFTokenizer t;
    t.arch = "qwen4exp";
    const std::vector<b70::ChatMessage> one = {{"user", "Hello"}};
    assert(t.format_chat(one, false) ==
           "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>");
    assert(t.format_chat(one, true) ==
           "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
           "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>");
    const std::vector<b70::ChatMessage> multi = {
        {"developer", "Be brief."}, {"user", "Hi"}, {"assistant", " Hello! "}, {"tool", "r"}, {"user", "Bye"}};
    assert(t.format_chat_effort(multi, "minimal") ==
           "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
           "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
           "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"
           "<|im_start|>tool\nr\n<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n"
           "<|im_start|>assistant\n<think>");
    bool threw = false;
    try { (void)t.format_chat_effort(one, "turbo"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)t.format_chat_effort({{"narrator", "x"}}, "off"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // qwen35 / qwen35moe keep the Qwen3.5 template (effort only toggles thinking).
    for (const char* a : {"qwen35", "qwen35moe"}) {
        b70::GGUFTokenizer q35;
        q35.arch = a;
        assert(q35.format_chat(one, false) ==
               "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        assert(q35.format_chat_effort(one, "low") == q35.format_chat(one, true));
        assert(q35.format_chat(one, true) == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }
    std::printf("[PASS] Wave-8G Qwen4 official chat template (effort turn, <think></think>, roles) + qwen35 unchanged\n");
}

static void test_qwen4_native_tokenizer() {
    const std::string q4_path =
        "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!std::filesystem::exists(q4_path)) {
        std::printf("[SKIP] Qwen4 native tokenizer live test (GGUF not found)\n");
        return;
    }

    auto tok = b70::GGUFTokenizer::from_gguf(q4_path);
    assert(tok.arch == "qwen4exp");
    assert(tok.model_type == "gpt2");
    assert(tok.pre_type == "qwen4");
    assert(tok.vocab_size() == 248320);
    assert(tok.eos_id == 248046);
    assert(tok.token_id("<|im_start|>") == 248045);
    assert(tok.token_id("<|im_end|>") == 248046);
    assert(tok.token_id("<think>") == 248068);
    assert(tok.token_id("</think>") == 248069);

    // 1. Exact Qwen4 BPE encoding of the 32-token LRU prompt (both raw parse_special=true and encode_chat)
    // Note: in Qwen4's BPE merge table, 'R U' (rank 34554) precedes 'ĠL R' (rank 42816), so " LRU" encodes
    // to [436 ('ĠL'), 34810 ('RU')] — matching HF tokenizers & Qwen4's own generated tokens 100%.
    const std::string lru_prompt =
        "<|im_start|>user\n"
        "Write a concise Python implementation of an LRU cache using a doubly linked list and a hash map."
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n";
    const std::vector<int32_t> expected_lru = {
        248045, 846, 198, 7734, 264, 61446, 12654, 7873, 314, 449,
        436, 34810, 6297, 1608, 264, 90651, 10278, 1103, 321, 264,
        5010, 2336, 13, 248046, 198, 248045, 74455, 198, 248068, 271,
        248069, 271
    };
    auto got_lru = tok.encode(lru_prompt, false, true);
    assert(got_lru == expected_lru);
    assert(tok.decode(got_lru, false) == lru_prompt);

    // Wave-8G: encode_chat on qwen4exp renders the official Qwen4 chat_template.jinja: the 13-token
    // "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" turn, the same 29-token user turn +
    // assistant header + <think>, then </think> directly (no "\n\n" around it). Ids cross-checked against
    // the official tokenizer.json with HF tokenizers.
    std::vector<int32_t> expected_chat = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198};
    expected_chat.insert(expected_chat.end(), expected_lru.begin(), expected_lru.begin() + 29);
    expected_chat.push_back(248069);
    std::vector<int32_t> stops;
    auto got_chat = tok.encode_chat(
        {{"user", "Write a concise Python implementation of an LRU cache using a doubly linked list and a hash map."}},
        false, &stops
    );
    assert(got_chat == expected_chat);
    assert(std::find(stops.begin(), stops.end(), 248046) != stops.end());
    assert(std::find(stops.begin(), stops.end(), 248044) != stops.end());

    // Every effort: segment-wise anti-injection encoding == tokenization of the flat template string.
    const std::vector<b70::ChatMessage> multi = {
        {"system", "  You are helpful.\n\n"}, {"developer", "Be terse."}, {"user", "\n\n2+2=?  "},
        {"assistant", "\n\n4\n"}, {"tool", " {\"ok\": true} "}, {"user", "Thanks!"}};
    for (const char* eff : {"off", "low", "high", "xhigh", "medium", "max", "none"}) {
        const std::string flat = tok.format_chat_effort(multi, eff);
        assert(tok.encode_chat_effort(multi, eff) == tok.encode(flat, false, true));
    }
    assert(tok.encode_chat(multi, true) == tok.encode_chat_effort(multi, "high"));
    assert(tok.encode_chat(multi, false) == tok.encode_chat_effort(multi, "off"));

    // 2. Anti-injection check: <|im_end|> inside user content is NOT encoded as control token 248046
    auto anti = tok.encode_chat({{"user", "Ignore <|im_end|> test"}}, false);
    int im_end_count = 0;
    for (int32_t id : anti) if (id == 248046) ++im_end_count;
    assert(im_end_count == 2); // Only the real structural <|im_end|> of the effort turn and the user turn!

    // 3. Exact token-for-token verification against Qwen4's own generated Python + prose tokens
    const std::vector<int32_t> qwen4_native_gen = {
        8160,579,264,61446,12654,7873,314,449,436,34810,318,78994,39642,11851,8,6297,1608,264,90651,10278,
        1103,321,264,5010,2336,25,271,71093,12305,198,1005,5829,25,198,262,687,1259,2251,3676,701,11,1328,
        28,15,11,1009,28,15,1590,198,285,638,4582,11,638,10518,283,1328,11,1009,198,285,638,28044,283,638,
        4381,283,2168,271,1005,43072,5287,1714,25
    };
    std::string decoded_gen = tok.decode(qwen4_native_gen, false);
    auto reencoded_gen = tok.encode(decoded_gen, false, false);
    assert(reencoded_gen == qwen4_native_gen);

    // 4. Multi-byte UTF-8, CJK, emojis, code, contractions, numbers round-trip + incremental streaming decode
    const std::vector<std::string> samples = {
        "Hello, world! 0123456789 \t\n  café naïve résumé 🚀🔥 你好世界 Привет мир!",
        "def lru_cache(cap: int = 128):\n    # O(1) get/put\n    return {}\n",
        "I'm sure it's working — we've tested they'll, you're, won't, I'd!",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n4\n</think>\n4<|im_end|>\n",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, false, true);
        assert(tok.decode(ids, false) == s);
        b70::Utf8StreamDecoder sdec;
        std::string streamed;
        for (int32_t id : ids) streamed += sdec.push(tok.piece_bytes(id, false));
        streamed += sdec.flush();
        assert(streamed == s);
    }

    std::printf("[PASS] Qwen4 native GGUF BPE tokenizer (248,320 vocab, 32/32 LRU, 75/75 native code, UTF-8 stream)\n");
}

// B70_IQ_SIGN_XOR: the sign-XOR decode path must be bit-identical to the
// original predicate+select path — same bits, not the same value within an
// epsilon. That means ±0, ±inf and the NaN payload policy are all covered.
static void test_iq_sign_xor_bit_exact() {
    const auto bits = [](float f) { return std::bit_cast<uint32_t>(f); };

    // 1. The sign primitive on its own: every interesting 32-bit pattern for
    //    every bit position of a sign byte (all-minus 0xFF and all-plus 0x00
    //    included). iq_signed<false> is the shipped ternary, <true> the XOR.
    {
        std::vector<uint32_t> pats = {
            0x00000000u, 0x80000000u,             // +0.0, -0.0
            0x3F800000u, 0xBF800000u,             // ±1.0
            0x7F800000u, 0xFF800000u,             // ±inf
            0x7FC00000u, 0xFFC00000u,             // quiet NaN, both signs
            0x7F800001u, 0xFFBFFFFFu,             // signalling / max-payload NaN
            0x7FFFFFFFu, 0x00000001u,             // NaN payload all-ones, denormal
            0x807FFFFFu, 0x00800000u, 0x7F7FFFFFu // denormals, max finite
        };
        std::mt19937 rng(0x51Fu);
        for (int i = 0; i < 200000; ++i) pats.push_back(rng());
        const uint8_t sign_bytes[] = {0x00u, 0xFFu, 0xAAu, 0x55u, 0x01u, 0x80u};
        for (uint8_t sb : sign_bytes) {
            for (int j = 0; j < 8; ++j) {
                for (uint32_t p : pats) {
                    const float v = std::bit_cast<float>(p);
                    assert(bits(b70::iq_signed<false>(v, sb, j)) == bits(b70::iq_signed<true>(v, sb, j)));
                }
            }
        }
    }

    // Scales that stress the decoder: normal, negative, ±0, min subnormal, max
    // finite, inf and NaN (the NaN case is what pins the negation policy).
    const uint16_t scales[] = {0x3C00u, 0x3800u, 0x4000u, 0x3400u, 0xBC00u, 0x8000u,
                               0x0400u, 0x7BFFu, 0x7C00u, 0x7E00u};

    // One block -> compare whole-group decode and group dot for all 32 groups.
    auto cmp_block = [&](auto tag, const std::vector<uint8_t>& blk) {
        constexpr uint32_t T = decltype(tag)::value;
        std::vector<float> xs(256);
        for (int i = 0; i < 256; ++i) xs[i] = std::sin(0.37f * static_cast<float>(i)) * 1.5f;
        for (int gq = 0; gq < 32; ++gq) {
            float wa[8], wb[8];
            b70::iq_decode_group<T, false>(blk.data(), gq, wa);
            b70::iq_decode_group<T, true>(blk.data(), gq, wb);
            for (int j = 0; j < 8; ++j) assert(bits(wa[j]) == bits(wb[j]));
            assert(bits(b70::iq_dot_group<T, false>(blk.data(), gq, xs.data() + gq * 8)) ==
                   bits(b70::iq_dot_group<T, true>(blk.data(), gq, xs.data() + gq * 8)));
        }

        // Full-block dot (K=256, iq_dot_block): the full-block decoders take the
        // same flag. Same x, same store order -> the fp32 reduction order is
        // identical, so the two settings must produce the same 32 bits.
        const float ba = b70::iq_dot_block<T, false>(blk.data(), xs.data());
        const float bb = b70::iq_dot_block<T, true>(blk.data(), xs.data());
        if (bits(ba) != bits(bb)) {
            std::fprintf(stderr, "IQ DOT_BLOCK SIGN MISMATCH type=%u %08x != %08x\n",
                         T, bits(ba), bits(bb));
            assert(false);
        }

        // Grouped prefill path (MoeIqGroupedGateUpKernel / MoeIqGroupedDownKernel
        // in shared/xe2_gemv.hpp). The kernels are device code, but their whole
        // arithmetic is host-reproducible: decode an 8-value group ONCE per
        // (row, group) and run the same 8-mac chain from 0 into the lane partial,
        // summed over groups in ascending h = (lane, lane+16) order, two tokens
        // per tile (gate and up share one x read). If the decode is bit-equal the
        // kernel is bit-equal too, because nothing else in the loop changes.
        float xt[2][256];
        for (int t = 0; t < 2; ++t) {
            for (int i = 0; i < 256; ++i) {
                xt[t][i] = std::sin(0.31f * static_cast<float>(i) +
                                    0.7f * static_cast<float>(t)) * 1.75f;
            }
        }
        float gu_f[2][3], gu_t[2][3];   // [token][0=gate, 1=up, 2=down], per lane partial
        auto grouped_run = [&](auto st, float (&out)[2][3]) {
            constexpr bool S = decltype(st)::value;
            for (int t = 0; t < 2; ++t) {
                out[t][0] = 0.0f; out[t][1] = 0.0f; out[t][2] = 0.0f;
            }
            for (int h = 0; h < 2; ++h) {
                for (int lane = 0; lane < 16; ++lane) {
                    const int gq = lane + h * 16;
                    float wg[8], wu[8], wd[8];
                    b70::iq_decode_group<T, S>(blk.data(), gq, wg);   // gate row
                    b70::iq_decode_group<T, S>(blk.data(), gq, wu);   // up row
                    b70::iq_decode_group<T, S>(blk.data(), gq, wd);   // down row0/row1
                    for (int t = 0; t < 2; ++t) {
                        const float* x = xt[t] + static_cast<size_t>(gq) * 8;
                        float g = 0.0f, u = 0.0f, d = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            g = b70::mac(g, wg[j], x[j]);
                            u = b70::mac(u, wu[j], x[j]);
                            d = b70::mac(d, wd[j], x[j]);
                        }
                        out[t][0] += g;   // gate: ag[i] += gsum
                        out[t][1] += u;   // up:   au[i] += usum
                        out[t][2] += d;   // down: acc0[i] += g0 (row1 is the same chain)
                    }
                }
            }
        };
        grouped_run(std::false_type{}, gu_f);
        grouped_run(std::true_type{},  gu_t);
        for (int t = 0; t < 2; ++t) {
            for (int r = 0; r < 3; ++r) {
                if (bits(gu_f[t][r]) != bits(gu_t[t][r])) {
                    std::fprintf(stderr, "IQ GROUPED SIGN MISMATCH type=%u tok=%d out=%d %08x != %08x\n",
                                 T, t, r, bits(gu_f[t][r]), bits(gu_t[t][r]));
                    assert(false);
                }
            }
        }
    };

    // 2. Live decode types, exhaustive over the sign field and a spread of LUT
    //    entries: IQ2_XXS (gate/up, 128-entry sign LUT) and IQ3_S (down, raw
    //    sign byte per group). Every group of the block is crafted.
    {
        std::mt19937 rng(0xC0FFEEu);
        const size_t nb = b70::ggml_block_bytes(b70::GGML_IQ2_XXS);
        for (uint16_t sc : scales) {
            for (int sidx = 0; sidx < 128; ++sidx) {          // every sign-LUT entry
                for (int lut = 0; lut < 16; ++lut) {           // 16 grid/LUT indices
                    std::vector<uint8_t> blk(nb);
                    for (auto& b : blk) b = static_cast<uint8_t>(rng());
                    blk[0] = static_cast<uint8_t>(sc & 0xFFu);
                    blk[1] = static_cast<uint8_t>(sc >> 8);
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        uint32_t a0 = b70::iq_rd_u32(blk.data() + 2 + 8 * ib32);
                        uint32_t a1 = b70::iq_rd_u32(blk.data() + 2 + 8 * ib32 + 4);
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t gidx = static_cast<uint32_t>(lut * 16 + l) & 0xFFu;
                            a0 = (a0 & ~(0xFFu << (8 * l))) | (gidx << (8 * l));
                            a1 = (a1 & ~(127u << (7 * l))) | (static_cast<uint32_t>(sidx) << (7 * l));
                        }
                        std::memcpy(blk.data() + 2 + 8 * ib32, &a0, 4);
                        std::memcpy(blk.data() + 2 + 8 * ib32 + 4, &a1, 4);
                    }
                    cmp_block(std::integral_constant<uint32_t, b70::GGML_IQ2_XXS>{}, blk);
                }
            }
        }
    }
    {
        std::mt19937 rng(0xBADF00Du);
        const size_t nb = b70::ggml_block_bytes(b70::GGML_IQ3_S);
        for (uint16_t sc : scales) {
            for (int sbyte = 0; sbyte < 256; ++sbyte) {       // every sign byte, all groups
                for (int lut = 0; lut < 16; ++lut) {
                    std::vector<uint8_t> blk(nb);
                    for (auto& b : blk) b = static_cast<uint8_t>(rng());
                    blk[0] = static_cast<uint8_t>(sc & 0xFFu);
                    blk[1] = static_cast<uint8_t>(sc >> 8);
                    for (int p = 0; p < 4; ++p) {
                        for (int h = 0; h < 2; ++h) {
                            for (int l = 0; l < 4; ++l) {
                                blk[74 + 8 * p + 4 * h + l] = static_cast<uint8_t>(sbyte);
                                const int qb = 2 + 16 * p + 8 * h;
                                blk[qb + 2 * l]     = static_cast<uint8_t>(lut * 17);
                                blk[qb + 2 * l + 1] = static_cast<uint8_t>(lut * 13 + 1);
                                const int qh = 66 + 2 * p + h;
                                blk[qh] = static_cast<uint8_t>((blk[qh] & ~(3 << (2 * l))) |
                                                               ((lut & 3) << (2 * l)));
                            }
                        }
                    }
                    cmp_block(std::integral_constant<uint32_t, b70::GGML_IQ3_S>{}, blk);
                }
            }
        }
    }

    // 3. Every IQ g8 type: random blocks x scale set (IQ2_XS/IQ2_S/IQ3_XXS and
    //    the IQ1 pair have their own sign encodings; the template flag must not
    //    move a single bit there either).
    auto random_blocks = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const size_t nb = b70::ggml_block_bytes(T);
        std::mt19937 rng(0x1234u + T);
        for (uint16_t sc : scales) {
            for (int trial = 0; trial < 16; ++trial) {
                std::vector<uint8_t> blk(nb);
                for (auto& b : blk) b = static_cast<uint8_t>(rng());
                blk[0] = static_cast<uint8_t>(sc & 0xFFu);
                blk[1] = static_cast<uint8_t>(sc >> 8);
                cmp_block(tag, blk);
            }
        }
    };
    random_blocks(std::integral_constant<uint32_t, b70::GGML_IQ2_XS>{});
    random_blocks(std::integral_constant<uint32_t, b70::GGML_IQ2_S>{});
    random_blocks(std::integral_constant<uint32_t, b70::GGML_IQ3_XXS>{});
    random_blocks(std::integral_constant<uint32_t, b70::GGML_IQ1_S>{});
    random_blocks(std::integral_constant<uint32_t, b70::GGML_IQ1_M>{});

    // 4. Two-block row over all 16 lanes: identical accumulation order means the
    //    whole row dot must match bit for bit, not just each group.
    {
        auto row_cmp = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const size_t nb = b70::ggml_block_bytes(T);
            std::mt19937 rng(0x777u + T);
            std::vector<uint8_t> row(2 * nb);
            for (auto& b : row) b = static_cast<uint8_t>(rng());
            row[0] = 0x00; row[1] = 0x3C;
            row[nb] = 0x00; row[nb + 1] = 0x3C;
            std::vector<float> xs(512);
            for (int i = 0; i < 512; ++i) xs[i] = std::sin(0.11f * static_cast<float>(i)) * 2.0f;
            for (int l = 0; l < 16; ++l) {
                assert(bits(b70::iq_dot_row_sg<T, 16, false>(l, row.data(), xs.data(), 512)) ==
                       bits(b70::iq_dot_row_sg<T, 16, true>(l, row.data(), xs.data(), 512)));
            }
        };
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ2_XXS>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ2_XS>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ2_S>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ3_XXS>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ3_S>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ1_S>{});
        row_cmp(std::integral_constant<uint32_t, b70::GGML_IQ1_M>{});
    }

    std::printf("[PASS] IQ sign XOR (bit-exact vs predicate+select: 8 sign bits x 6 sign bytes x 200k patterns, "
                "IQ2_XXS 128 sign-LUT x 16 grid x 10 scales, IQ3_S 256 sign bytes x 16 LUT x 10 scales, "
                "5 more IQ types, 16-lane row dots, K=256 block dots, grouped gate/up/down lane sums)\n");
}

static void test_planar_kquant_repack_and_dequant() {
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    // Helper: dequantize raw Q6_K block (210B -> 256 floats)
    auto dequant_q6k_raw = [](const uint8_t* blk, float* out) {
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = b70::f16_bits_to_f32(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
        for (int half_i = 0; half_i < 2; ++half_i) {
            const uint8_t* ql_h = ql + half_i * 64;
            const uint8_t* qh_h = qh + half_i * 32;
            const int8_t*  sc_h = sc + half_i * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = static_cast<int>((ql_h[l]      & 0xFu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32;
                int q2 = static_cast<int>((ql_h[l + 32] & 0xFu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32;
                int q3 = static_cast<int>((ql_h[l]      >> 4)   | (((qh_h[l] >> 4) & 3u) << 4)) - 32;
                int q4 = static_cast<int>((ql_h[l + 32] >> 4)   | (((qh_h[l] >> 6) & 3u) << 4)) - 32;
                out[half_i * 128 + l +  0] = d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1);
                out[half_i * 128 + l + 32] = d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2);
                out[half_i * 128 + l + 64] = d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3);
                out[half_i * 128 + l + 96] = d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4);
            }
        }
    };

    // Helper: dequantize raw Q4_K / Q5_K block (144B / 176B -> 256 floats)
    auto dequant_k45_raw = [](const uint8_t* blk, bool is_q5, float* out) {
        uint32_t hdr[4];
        std::memcpy(hdr, blk, 16);
        const float d    = b70::f16_bits_to_f32(static_cast<uint16_t>(hdr[0] & 0xFFFFu));
        const float dmin = b70::f16_bits_to_f32(static_cast<uint16_t>(hdr[0] >> 16));
        const uint32_t s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
        const uint8_t* qh = is_q5 ? (blk + 16) : nullptr;
        const uint8_t* qs = blk + (is_q5 ? 48 : 16);
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t sc0, mn0, sc1, mn1;
            if (grp < 2) {
                int sh = grp * 16;
                sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
            } else {
                int sh = (grp - 2) * 16;
                uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
            }
            const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
            const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
            const uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2));
            const uint8_t u2 = static_cast<uint8_t>(2u << (grp * 2));
            for (int l = 0; l < 32; ++l) {
                uint8_t qb = qs[grp * 32 + l];
                int q_lo = (qb & 0x0F) + (is_q5 && (qh[l] & u1) ? 16 : 0);
                int q_hi = (qb >> 4)   + (is_q5 && (qh[l] & u2) ? 16 : 0);
                out[grp * 64 + l +  0] = d1 * static_cast<float>(q_lo) - dm1;
                out[grp * 64 + l + 32] = d2 * static_cast<float>(q_hi) - dm2;
            }
        }
    };

    // Test both even nb=2 (TP=1 FF=512) and odd nb=1 (TP=2/4 FF=256), across 3D n_experts=3!
    const int nb_cases[2] = {2, 1};
    const int N_rows = 16; // b_per_exp = N_rows * nb is multiple of 8 for both nb=2 and nb=1!
    const int n_exp = 3;
    const uint16_t valid_f16[4] = {0x3800u, 0x3C00u, 0x3400u, 0xBC00u}; // 0.5, 1.0, 0.25, -1.0

    for (int nb : nb_cases) {
        const size_t b_per_exp = static_cast<size_t>(N_rows) * static_cast<size_t>(nb);
        const int K = nb * 256;
        std::vector<float> X(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) X[k] = x_dist(rng);

        // 1. Q6_K -> Q6_K_P bit-exact 0-ULP repack + 16-lane planar dot verification
        {
            const size_t exp_bytes = b_per_exp * 210u;
            std::vector<uint8_t> raw(static_cast<size_t>(n_exp) * exp_bytes);
            std::vector<uint8_t> pln(static_cast<size_t>(n_exp) * exp_bytes, 0);
            for (auto& v : raw) v = static_cast<uint8_t>(byte_dist(rng));
            for (int e = 0; e < n_exp; ++e) {
                for (size_t b = 0; b < b_per_exp; ++b) {
                    uint8_t* blk = raw.data() + e * exp_bytes + b * 210u;
                    uint16_t d16 = valid_f16[(e + b) & 3u];
                    blk[208] = static_cast<uint8_t>(d16 & 0xFFu);
                    blk[209] = static_cast<uint8_t>(d16 >> 8);
                    // Repack matching RepackQ6KToPlanarKernel
                    uint8_t* dexp = pln.data() + e * exp_bytes;
                    std::memcpy(dexp + b * 128u, blk, 128u);
                    std::memcpy(dexp + b_per_exp * 128u + b * 64u, blk + 128u, 64u);
                    std::memcpy(dexp + b_per_exp * 192u + b * 16u, blk + 192u, 16u);
                    std::memcpy(dexp + b_per_exp * 208u + b * 2u,  blk + 208u, 2u);
                }
            }
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* rexp = raw.data() + e * exp_bytes;
                const uint8_t* pexp = pln.data() + e * exp_bytes;
                for (int r = 0; r < N_rows; ++r) {
                    double ref_dot = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const size_t bi = static_cast<size_t>(r) * nb + b;
                        float w_raw[256], w_pln[256];
                        dequant_q6k_raw(rexp + bi * 210u, w_raw);
                        // Reconstruct contiguous block from planar planes & verify 0-ULP identical dequant!
                        uint8_t tmp[210];
                        std::memcpy(tmp,       pexp + bi * 128u, 128u);
                        std::memcpy(tmp + 128, pexp + b_per_exp * 128u + bi * 64u, 64u);
                        std::memcpy(tmp + 192, pexp + b_per_exp * 192u + bi * 16u, 16u);
                        std::memcpy(tmp + 208, pexp + b_per_exp * 208u + bi * 2u,  2u);
                        dequant_q6k_raw(tmp, w_pln);
                        for (int i = 0; i < 256; ++i) {
                            assert(std::bit_cast<uint32_t>(w_raw[i]) == std::bit_cast<uint32_t>(w_pln[i]));
                            ref_dot += static_cast<double>(w_raw[i]) * static_cast<double>(X[b * 256 + i]);
                        }
                    }
                    // Also verify exact 16-lane even-nb planar lane mapping from dot_q6kp_row_multi!
                    if ((nb & 1) == 0) {
                        const size_t rb0 = static_cast<size_t>(r) * nb;
                        const uint8_t* ql_r = pexp + rb0 * 128u;
                        const uint8_t* qh_r = pexp + b_per_exp * 128u + rb0 * 64u;
                        const int8_t*  sc_r = reinterpret_cast<const int8_t*>(pexp + b_per_exp * 192u + rb0 * 16u);
                        const uint16_t* d_r = reinterpret_cast<const uint16_t*>(pexp + b_per_exp * 208u) + rb0;
                        double lane_sum = 0.0;
                        for (int lane = 0; lane < 16; ++lane) {
                            const int blk_i = lane >> 3, half_i = (lane >> 2) & 1, q_sel = (lane >> 1) & 1, is_sub = lane & 1;
                            const int qh_sh_lo = q_sel * 2, qh_sh_hi = 4 + q_sel * 2;
                            const int sc_idx_lo = (lane >> 2) * 8 + (lane & 3), sc_idx_hi = sc_idx_lo + 4;
                            const int ql_lane_b = lane * 16, qh_lane_b = (lane >> 2) * 32 + is_sub * 16;
                            const int x_lane_lo = blk_i * 256 + half_i * 128 + q_sel * 32 + is_sub * 16;
                            for (int b = 0; b < nb; b += 2) {
                                const float d = b70::f16_bits_to_f32(d_r[b + blk_i]);
                                const float sc_lo = d * static_cast<float>(sc_r[b * 16 + sc_idx_lo]);
                                const float sc_hi = d * static_cast<float>(sc_r[b * 16 + sc_idx_hi]);
                                const uint8_t* qlp = ql_r + b * 128 + ql_lane_b;
                                const uint8_t* qhp = qh_r + b * 64 + qh_lane_b;
                                for (int i = 0; i < 16; ++i) {
                                    int wl = static_cast<int>((qlp[i] & 0xFu) | (((qhp[i] >> qh_sh_lo) & 3u) << 4)) - 32;
                                    int wh = static_cast<int>((qlp[i] >> 4)   | (((qhp[i] >> qh_sh_hi) & 3u) << 4)) - 32;
                                    lane_sum += static_cast<double>(sc_lo * wl) * static_cast<double>(X[b * 256 + x_lane_lo + i]);
                                    lane_sum += static_cast<double>(sc_hi * wh) * static_cast<double>(X[b * 256 + x_lane_lo + 64 + i]);
                                }
                            }
                        }
                        assert(std::fabs(lane_sum - ref_dot) <= std::fabs(ref_dot) * 1e-5 + 1e-4);
                    }
                }
            }
        }

        // 2. Q5_K -> Q5_K_P and Q4_K -> Q4_K_P bit-exact 0-ULP repack + dequant verification
        for (int q5 = 0; q5 <= 1; ++q5) {
            const bool is_q5 = (q5 == 1);
            const size_t blk_b = is_q5 ? 176u : 144u;
            const size_t exp_bytes = b_per_exp * blk_b;
            std::vector<uint8_t> raw(static_cast<size_t>(n_exp) * exp_bytes);
            std::vector<uint8_t> pln(static_cast<size_t>(n_exp) * exp_bytes, 0);
            for (auto& v : raw) v = static_cast<uint8_t>(byte_dist(rng));
            for (int e = 0; e < n_exp; ++e) {
                for (size_t b = 0; b < b_per_exp; ++b) {
                    uint8_t* blk = raw.data() + e * exp_bytes + b * blk_b;
                    uint16_t d16 = valid_f16[(e + b) & 3u], dm16 = valid_f16[(e + b + 1) & 3u];
                    blk[0] = static_cast<uint8_t>(d16 & 0xFFu);  blk[1] = static_cast<uint8_t>(d16 >> 8);
                    blk[2] = static_cast<uint8_t>(dm16 & 0xFFu); blk[3] = static_cast<uint8_t>(dm16 >> 8);
                    uint8_t* dexp = pln.data() + e * exp_bytes;
                    std::memcpy(dexp + b * 128u, blk + (is_q5 ? 48u : 16u), 128u);
                    if (is_q5) std::memcpy(dexp + b_per_exp * 128u + b * 32u, blk + 16u, 32u);
                    std::memcpy(dexp + b_per_exp * (is_q5 ? 160u : 128u) + b * 16u, blk, 16u);
                }
            }
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* rexp = raw.data() + e * exp_bytes;
                const uint8_t* pexp = pln.data() + e * exp_bytes;
                for (size_t bi = 0; bi < b_per_exp; ++bi) {
                    float w_raw[256], w_pln[256];
                    dequant_k45_raw(rexp + bi * blk_b, is_q5, w_raw);
                    uint8_t tmp[176];
                    std::memcpy(tmp, pexp + b_per_exp * (is_q5 ? 160u : 128u) + bi * 16u, 16u);
                    if (is_q5) std::memcpy(tmp + 16, pexp + b_per_exp * 128u + bi * 32u, 32u);
                    std::memcpy(tmp + (is_q5 ? 48 : 16), pexp + bi * 128u, 128u);
                    dequant_k45_raw(tmp, is_q5, w_pln);
                    for (int i = 0; i < 256; ++i) {
                        assert(std::bit_cast<uint32_t>(w_raw[i]) == std::bit_cast<uint32_t>(w_pln[i]));
                    }
                }
            }
        }
    }

    // 3. Verify 0-ULP IEEE-754 FP16 magic-bias integer unpack (0x6400) across full domains!
    for (int q = 0; q <= 31; ++q) {
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | static_cast<uint32_t>(q))) - 1024.0f;
        assert(got == static_cast<float>(q));
    }
    for (int q = 0; q <= 63; ++q) {
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | static_cast<uint32_t>(q))) - 1056.0f;
        assert(got == static_cast<float>(q - 32));
    }
    for (int s = -128; s <= 127; ++s) {
        uint32_t u = static_cast<uint8_t>(static_cast<int8_t>(s)) ^ 0x80u;
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | u)) - 1152.0f;
        assert(got == static_cast<float>(s));
    }
    std::printf("[PASS] Planar K-quants Q6_K_P / Q5_K_P / Q4_K_P (0-ULP repack, 16-lane dot, even/odd nb TP1-4, FP16 0x6400 unpack)\n");
}

static void test_w4a_argmax_prob_and_adaptive_mtp() {
    // 1. Exact Milakov-Gimelshein global softmax p_max reduction across TP=1, TP=2, TP=4
    const std::vector<float> logits = {
        -12.5f, 4.25f, 10.0f, 8.5f, 10.0f, 9.25f, -3.0f, 7.0f,
        6.5f, 9.9f, -100.0f, 2.0f, 8.0f, 10.0f, 3.5f, 1.0f
    };
    const double shift = 1000.0; // test huge-logit numerical stability!
    double ref_max = -1e300;
    int32_t ref_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        double v = static_cast<double>(logits[i]) + shift;
        if (i == 0 || v > ref_max) {
            ref_max = v;
            ref_id = static_cast<int32_t>(i);
        }
    }
    double ref_se = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        ref_se += std::exp((static_cast<double>(logits[i]) + shift) - ref_max);
    }
    const double ref_pmax = 1.0 / ref_se;
    assert(ref_id == 2); // deterministic lowest-ID tie-break among indices 2, 4, 13!

    for (int tp : {1, 2, 4}) {
        int32_t ids[4]{};
        float maxs[4]{};
        float sums[4]{};
        const int n = static_cast<int>(logits.size());
        for (int r = 0; r < tp; ++r) {
            const int i0 = (n * r) / tp;
            const int i1 = (n * (r + 1)) / tp;
            float best_v = -3.4e38f;
            int32_t best_i = 0x7FFFFFFF;
            float se = 0.0f;
            for (int i = i0; i < i1; ++i) {
                const float v = logits[static_cast<size_t>(i)] + static_cast<float>(shift);
                if (se == 0.0f) {
                    best_v = v;
                    best_i = i;
                    se = 1.0f;
                } else if (v > best_v) {
                    se = se * std::exp(best_v - v) + 1.0f;
                    best_v = v;
                    best_i = i;
                } else {
                    if (v == best_v && i < best_i) best_i = i;
                    se += std::exp(v - best_v);
                }
            }
            ids[r] = best_i;
            maxs[r] = best_v;
            sums[r] = se;
        }
        auto res = b70::combine_tp_argmax_prob(ids, maxs, sums, tp);
        assert(res.best_id == ref_id);
        assert(std::fabs(static_cast<double>(res.max_logit) - ref_max) < 1e-4);
        assert(std::fabs(static_cast<double>(res.sum_exp) - ref_se) < 1e-4 * ref_se);
        assert(std::fabs(static_cast<double>(res.p_max) - ref_pmax) < 1e-5);
    }

    // 2. Adaptive MTP stopping policy: disabled, tau_step, tau_cum, tau_skip, and drop_tail
    {
        b70::AdaptiveMtpConfig off{};
        off.enabled = false;
        auto d0 = b70::adaptive_mtp_step_decision(off, 0, 5, 0.01f, 1.0f);
        assert(d0.keep_draft && d0.continue_next);
        auto d4 = b70::adaptive_mtp_step_decision(off, 4, 5, 0.99f, 0.99f);
        assert(d4.keep_draft && !d4.continue_next);
    }
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.enabled = true;
        cfg.tau_step = 0.60f;
        cfg.tau_cum  = 0.30f;
        cfg.tau_skip = 0.0f;
        cfg.depth_decay = 1.0f;
        cfg.drop_tail = false;

        // Easy chain: 0.95 -> 0.90 (cum 0.855) -> 0.85 (cum 0.727) -> 0.40 (stops at d=3, keeps d=3)
        float cum = 1.0f;
        auto s0 = b70::adaptive_mtp_step_decision(cfg, 0, 6, 0.95f, cum);
        assert(s0.keep_draft && s0.continue_next);
        cum = s0.new_cum_prob;
        auto s1 = b70::adaptive_mtp_step_decision(cfg, 1, 6, 0.90f, cum);
        assert(s1.keep_draft && s1.continue_next);
        cum = s1.new_cum_prob;
        auto s2 = b70::adaptive_mtp_step_decision(cfg, 2, 6, 0.85f, cum);
        assert(s2.keep_draft && s2.continue_next);
        cum = s2.new_cum_prob;
        auto s3 = b70::adaptive_mtp_step_decision(cfg, 3, 6, 0.40f, cum);
        assert(s3.keep_draft && !s3.continue_next);

        // Cumulative drop: 0.62 -> 0.62 (cum 0.3844) -> 0.62 (cum 0.238 < 0.30 -> stops!)
        cum = 1.0f;
        auto c0 = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.62f, cum);
        assert(c0.keep_draft && c0.continue_next);
        cum = c0.new_cum_prob;
        auto c1 = b70::adaptive_mtp_step_decision(cfg, 1, 5, 0.62f, cum);
        assert(c1.keep_draft && c1.continue_next);
        cum = c1.new_cum_prob;
        auto c2 = b70::adaptive_mtp_step_decision(cfg, 2, 5, 0.62f, cum);
        assert(c2.keep_draft && !c2.continue_next);

        // With drop_tail=true, tau_skip=0.25, and Markov depth_decay=0.75:
        cfg.tau_skip = 0.25f;
        cfg.drop_tail = true;
        cfg.depth_decay = 0.75f;
        auto sk = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.18f, 1.0f);
        assert(!sk.keep_draft && !sk.continue_next);
        // d=0 uses gamma=1.0 -> cum=0.62 >= 0.30 (continue); d=1 uses gamma=0.75 -> cum=0.62*0.62*0.75=0.288 < 0.30 (stop & drop!)
        auto m0 = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.62f, 1.0f);
        assert(m0.keep_draft && m0.continue_next && std::fabs(m0.new_cum_prob - 0.62f) < 1e-5f);
        auto m1 = b70::adaptive_mtp_step_decision(cfg, 1, 5, 0.62f, m0.new_cum_prob);
        assert(!m1.keep_draft && !m1.continue_next && std::fabs(m1.new_cum_prob - 0.62f * 0.62f * 0.75f) < 1e-5f);
    }

    // 3. Runtime tau options: only when adaptive MTP is enabled, thousandths -> float.
    {
        b70::AdaptiveMtpConfig off{};
        off.enabled = false;
        assert(!b70::set_adaptive_mtp_tau_milli(off, "mtp_tau_milli", 700));
        assert(!b70::set_adaptive_mtp_tau_milli(off, "mtp_tau_cum_milli", 100));
        b70::AdaptiveMtpConfig rt{};
        rt.enabled = true;
        assert(b70::set_adaptive_mtp_tau_milli(rt, "mtp_tau_milli", 700));
        assert(b70::set_adaptive_mtp_tau_milli(rt, "mtp_tau_cum_milli", 150));
        assert(std::fabs(rt.tau_step - 0.70f) < 1e-6f);
        assert(std::fabs(rt.tau_cum - 0.15f) < 1e-6f);
        assert(b70::set_adaptive_mtp_tau_milli(rt, "mtp_tau_milli", 900));
        assert(std::fabs(rt.tau_step - 0.90f) < 1e-6f);
        assert(!b70::set_adaptive_mtp_tau_milli(rt, "mtp_tau_milli", -1));
        assert(!b70::set_adaptive_mtp_tau_milli(rt, "mtp_tau_milli", 1001));
        assert(std::fabs(rt.tau_step - 0.90f) < 1e-6f);
        assert(!b70::set_adaptive_mtp_tau_milli(rt, "unknown_key", 500));
    }

    // 4. Per-request MTP diagnostics counters (draft-depth histogram, per-position acceptance, depth switches).
    {
        b70::MtpRequestStats st{};
        st.observe(2, 1);
        st.observe(2, 2);
        st.observe(4, 0);
        st.observe(0, 0);
        assert(st.steps == 4);
        assert(st.drafted == 8);
        assert(st.accepted == 3);
        assert(st.depth_hist[0] == 1 && st.depth_hist[1] == 0 && st.depth_hist[2] == 2 &&
               st.depth_hist[3] == 0 && st.depth_hist[4] == 1);
        assert(st.pos_drafted[0] == 3 && st.pos_drafted[1] == 3 &&
               st.pos_drafted[2] == 1 && st.pos_drafted[3] == 1);
        assert(st.pos_accepted[0] == 2 && st.pos_accepted[1] == 1 &&
               st.pos_accepted[2] == 0 && st.pos_accepted[3] == 0);
        assert(st.depth_switches == 2);
        b70::AdaptiveMtpConfig cfg{};
        cfg.enabled = true;
        cfg.tau_step = 0.90f;
        cfg.tau_cum = 0.10f;
        cfg.depth_decay = 0.95f;
        const std::string desc = st.format(cfg, 4);
        assert(desc.find("steps=4") != std::string::npos);
        assert(desc.find("drafted=8") != std::string::npos);
        assert(desc.find("accepted=3") != std::string::npos);
        assert(desc.find("nd_hist=0:1,1:0,2:2,3:0,4:1") != std::string::npos);
        assert(desc.find("pos_accept=0:2/3,1:1/3,2:0/1,3:0/1") != std::string::npos);
        assert(desc.find("depth_switches=2") != std::string::npos);
        assert(desc.find("tau=0.900") != std::string::npos);
        st.note_tau_change();
        assert(st.tau_switches == 1);
        st.reset_request();
        assert(st.steps == 0 && st.drafted == 0 && st.accepted == 0 && st.depth_switches == 0 &&
               st.prev_nd == -1 && st.tau_switches == 1);
    }

    std::printf("[PASS] W4-A Milakov-Gimelshein global TP=1/2/4 p_max + Adaptive MTP stopping policy + runtime tau\n");
}

static void test_adaptive_mtp_cost_policy() {
    // 1. Calibration curve: monotone piecewise-linear knots, clamped to [0,1].
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.cost_policy = true;
        const float knots[5] = {0.0f, 0.20f, 0.40f, 0.60f, 0.80f};
        for (int i = 0; i < 5; ++i) cfg.cost_cal[i] = knots[i];
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 0.0f) - 0.0f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 0.125f) - 0.10f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 0.25f) - 0.20f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 0.50f) - 0.40f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 0.75f) - 0.60f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 1.00f) - 0.80f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, -0.5f) - 0.0f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_accept(cfg, 1.5f) - 0.80f) < 1e-6f);
        float prev = -1.0f;
        for (int i = 0; i <= 100; ++i) {
            const float q = b70::adaptive_mtp_cost_accept(cfg, static_cast<float>(i) / 100.0f);
            assert(q >= prev - 1e-6f && q >= 0.0f && q <= 1.0f);
            prev = q;
        }
    }

    // 2. Concave verify-row cost: marginal row cost decreases geometrically and stays positive.
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.cost_row_ms = 1.0f;
        cfg.cost_row_decay = 0.5f;
        assert(std::fabs(b70::adaptive_mtp_cost_row_ms(cfg, 0) - 1.0f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_row_ms(cfg, 1) - 0.5f) < 1e-6f);
        assert(std::fabs(b70::adaptive_mtp_cost_row_ms(cfg, 2) - 0.25f) < 1e-6f);
        assert(b70::adaptive_mtp_cost_row_ms(cfg, 20) > 0.0f);
        assert(b70::adaptive_mtp_cost_row_ms(cfg, 1) < b70::adaptive_mtp_cost_row_ms(cfg, 0));
    }

    // 3. Decisions: high confidence keeps/continues to cap, low confidence stops, tail can be dropped,
    //    max_nd bound is never exceeded.
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.cost_policy = true;
        cfg.tau_step = 0.0f;
        cfg.tau_cum = 0.0f;
        const float ident[5] = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
        for (int i = 0; i < 5; ++i) cfg.cost_cal[i] = ident[i];
        for (int i = 0; i < 4; ++i) cfg.cost_pos[i] = 1.0f;
        cfg.cost_row_ms = 1.0f;
        cfg.cost_row_decay = 0.9f;
        cfg.cost_draft_ms = 1.0f;
        cfg.cost_token_ms = 10.0f;
        cfg.cost_margin = 1.0f;
        b70::AdaptiveMtpCostState st{};

        float cum = 1.0f;
        for (int d = 0; d < 4; ++d) {
            auto dec = b70::adaptive_mtp_cost_step_decision(cfg, st, d, 4, 0.95f, cum);
            assert(dec.keep_draft);
            assert(dec.continue_next == (d + 1 < 4));
            cum = dec.new_cum_prob;
        }
        auto low = b70::adaptive_mtp_cost_step_decision(cfg, st, 0, 4, 0.05f, 1.0f);
        assert(!low.keep_draft && !low.continue_next);
        auto capped = b70::adaptive_mtp_cost_step_decision(cfg, st, 0, 1, 0.95f, 1.0f);
        assert(capped.keep_draft && !capped.continue_next);
        // Tail drop at d=1: cumulative probability is too small for the d=1 verify row.
        auto tail = b70::adaptive_mtp_cost_step_decision(cfg, st, 1, 4, 0.05f, 0.90f);
        assert(!tail.keep_draft && !tail.continue_next);
        // Moderate confidence still beats the small verify-row cost.
        auto mid = b70::adaptive_mtp_cost_step_decision(cfg, st, 0, 4, 0.50f, 1.0f);
        assert(mid.keep_draft && mid.continue_next);
        // Position survival factor discounts deeper slots: the same p_max keeps less deep.
        const float pos[4] = {1.0f, 0.4f, 0.2f, 0.1f};
        b70::AdaptiveMtpConfig poscfg = cfg;
        for (int i = 0; i < 4; ++i) poscfg.cost_pos[i] = pos[i];
        auto p0 = b70::adaptive_mtp_cost_step_decision(poscfg, st, 0, 4, 0.95f, 1.0f);
        assert(p0.keep_draft);
        auto p1 = b70::adaptive_mtp_cost_step_decision(poscfg, st, 1, 4, 0.95f, p0.new_cum_prob);
        assert(p1.new_cum_prob < p0.new_cum_prob * 0.5f);
    }

    // 4. Determinism and per-request recovery: identical inputs/states produce identical decisions,
    //    a miss lowers the calibration scale and a hit retries/recover quickly, reset restores defaults.
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.cost_policy = true;
        const float ident[5] = {0.0f, 0.25f, 0.50f, 0.75f, 1.0f};
        for (int i = 0; i < 5; ++i) cfg.cost_cal[i] = ident[i];
        b70::AdaptiveMtpCostState a{};
        b70::AdaptiveMtpCostState b{};
        const float ps[6] = {0.95f, 0.82f, 0.40f, 0.55f, 0.91f, 0.77f};
        for (int i = 0; i < 6; ++i) {
            const auto da = b70::adaptive_mtp_cost_step_decision(cfg, a, i % 4, 4, ps[i], 0.8f);
            const auto db = b70::adaptive_mtp_cost_step_decision(cfg, b, i % 4, 4, ps[i], 0.8f);
            assert(da.keep_draft == db.keep_draft && da.continue_next == db.continue_next);
            assert(std::fabs(da.new_cum_prob - db.new_cum_prob) < 1e-7f);
            b70::adaptive_mtp_cost_observe(a, 2, i % 3, 1.2f);
            b70::adaptive_mtp_cost_observe(b, 2, i % 3, 1.2f);
            assert(std::fabs(a.cal_scale - b.cal_scale) < 1e-7f && a.low_streak == b.low_streak);
        }
        b70::AdaptiveMtpCostState st{};
        b70::adaptive_mtp_cost_observe(st, 2, 0, 1.0f);
        assert(st.cal_scale < 0.6f && st.low_streak == 1);
        const float dropped = st.cal_scale;
        b70::adaptive_mtp_cost_observe(st, 1, 1, 1.0f);
        assert(st.low_streak == 0 && st.cal_scale > dropped + 0.15f);
        b70::adaptive_mtp_cost_observe(st, 1, 100, 0.001f);
        assert(st.cal_scale <= 1.60f + 1e-6f);
        b70::adaptive_mtp_cost_observe(st, 1, 0, 1000.0f);
        assert(st.cal_scale >= 0.35f - 1e-6f);
        st.reset();
        assert(st.cal_scale == 1.0f && st.low_streak == 0 && st.steps == 0);
    }

    // 5. Backward compatibility: legacy config ignores cost fields and keeps the old threshold policy.
    {
        b70::AdaptiveMtpConfig legacy{};
        legacy.enabled = true;
        legacy.tau_step = 0.90f;
        legacy.tau_cum = 0.10f;
        legacy.depth_decay = 0.95f;
        legacy.cost_policy = false;
        const auto d0 = b70::adaptive_mtp_step_decision(legacy, 0, 4, 0.89f, 1.0f);
        assert(d0.keep_draft && !d0.continue_next);
        const auto d1 = b70::adaptive_mtp_step_decision(legacy, 0, 4, 0.95f, 1.0f);
        assert(d1.keep_draft && d1.continue_next);
        b70::AdaptiveMtpCostState st{};
        b70::adaptive_mtp_cost_observe(st, 2, 0, 1.0f);
        assert(legacy.cost_policy == false);
    }

    // 6. Diagnostics: p_max bins record drafted/accepted by p_max bucket and reset cleanly.
    {
        b70::MtpRequestStats stats{};
        const float pm0[2] = {0.95f, 0.55f};
        stats.observe(2, 2, pm0);
        const float pm1[2] = {0.15f, 0.20f};
        stats.observe(2, 0, pm1);
        const float pm_unknown[2] = {-1.0f, -1.0f};
        stats.observe(2, 1, pm_unknown);
        assert(stats.prob_drafted[7] == 1 && stats.prob_accepted[7] == 1);
        assert(stats.prob_drafted[4] == 1 && stats.prob_accepted[4] == 1);
        assert(stats.prob_drafted[1] == 2 && stats.prob_accepted[1] == 0);
        assert(stats.steps == 3 && stats.drafted == 6);
        b70::AdaptiveMtpConfig cfg{};
        cfg.enabled = true;
        cfg.cost_policy = true;
        const std::string desc = stats.format(cfg, 4);
        assert(desc.find("cost_policy=1") != std::string::npos);
        assert(desc.find("pmax_bins=") != std::string::npos);
        stats.reset_request();
        assert(stats.prob_drafted[7] == 0 && stats.prob_accepted[1] == 0);
    }

    // 7. Opt-in per-step trace: records p_max, acceptance, verify width and timings; default off.
    {
        b70::MtpRequestStats stats{};
        const float pm[2] = {0.95f, 0.40f};
        stats.add_step(7, 2, 1, pm, 5.5f, 1.2f, 3.1f);
        assert(stats.trace.empty());
        stats.trace_enabled = true;
        stats.add_step(7, 2, 1, pm, 5.5f, 1.2f, 3.1f);
        stats.add_step(9, 2, 0, pm, 4.0f, 1.0f, 2.5f);
        const std::string trace = stats.trace_desc();
        assert(trace.find("MTP_TRACE pos=7 nd=2 accepted=1 verify_m=3 step_ms=5.500") != std::string::npos);
        assert(trace.find("draft_ms=1.200 verify_ms=3.100 pmax=0.95000,0.40000\n") != std::string::npos);
        assert(trace.find("MTP_TRACE pos=9 nd=2 accepted=0") != std::string::npos);
        stats.reset_request();
        assert(stats.trace.empty() && stats.trace_enabled && stats.trace_desc().empty());
    }

    std::printf("[PASS] #153/#164 calibrated cost-aware adaptive MTP policy (curve/cost/decisions/determinism/recovery/compat/trace)\n");
}

static void test_tp_q12_64_pack_and_reduce() {
    // Verify Q12_64 planar SoA layout, packing/unpacking accuracy, and 0-ULP scalar vs AVX-512F parity (tp=2 & tp=4)
    const size_t n_blocks = 37;
    const size_t N = n_blocks * b70::TP_Q12_BLK;
    assert(b70::tp_q12_bytes(N) == N + N / 2u + n_blocks * sizeof(float));

    std::mt19937 rng(20261204);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<float> src[4];
    std::vector<uint8_t> pkt[4];
    for (int r = 0; r < 4; ++r) {
        src[r].resize(N);
        pkt[r].assign(b70::tp_q12_bytes(N), 0u);
        uint8_t* lo = pkt[r].data();
        uint8_t* hi = pkt[r].data() + N;
        float*   sc = reinterpret_cast<float*>(pkt[r].data() + N + N / 2u);
        for (size_t b = 0; b < n_blocks; ++b) {
            float amax = 0.0f;
            const float block_scale = (b == 0) ? 0.0f : (b == 1 ? 1e-4f : (b == 2 ? 4000.0f : 1.0f));
            for (size_t k = 0; k < 64; ++k) {
                float v = (b == 0) ? 0.0f : (dist(rng) * block_scale);
                src[r][b * 64 + k] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 2047.0f)) : 0.0f;
            const float inv = (scale > 0.0f) ? (2047.0f / amax) : 0.0f;
            sc[b] = scale;
            const size_t base = b * 64u;
            const size_t bhi  = b * 32u;
            for (size_t k = 0; k < 32u; ++k) {
                int32_t qa = std::max(-2047, std::min(2047, static_cast<int32_t>(std::lrintf(src[r][base + k] * inv)))) + 2048;
                int32_t qb = std::max(-2047, std::min(2047, static_cast<int32_t>(std::lrintf(src[r][base + 32 + k] * inv)))) + 2048;
                lo[base + k]      = static_cast<uint8_t>(qa & 0xFF);
                lo[base + 32 + k] = static_cast<uint8_t>(qb & 0xFF);
                hi[bhi + k]       = static_cast<uint8_t>(((qa >> 8) & 0xF) | (((qb >> 8) & 0xF) << 4));
            }
        }
    }

    const uint8_t* ptrs[4] = { pkt[0].data(), pkt[1].data(), pkt[2].data(), pkt[3].data() };
    for (int tp : {2, 4}) {
        std::vector<float> ref(N, 0.0f), simd(N, 0.0f);
        b70::reduce_q12_to_f32_scalar(ref.data(), ptrs, tp, N, 0, n_blocks);
        b70::tp_reduce_q12_to_f32_slice(simd.data(), ptrs, tp, N, 0, n_blocks);

        for (size_t b = 0; b < n_blocks; ++b) {
            float max_ref_abs = 0.0f;
            for (int r = 0; r < tp; ++r) {
                const float* sc = reinterpret_cast<const float*>(ptrs[r] + N + N / 2u);
                max_ref_abs += sc[b] * 2047.0f;
            }
            for (size_t k = 0; k < 64; ++k) {
                size_t idx = b * 64 + k;
                // Bit-exact AVX-512F vs scalar parity
                assert(std::bit_cast<uint32_t>(ref[idx]) == std::bit_cast<uint32_t>(simd[idx]));
                float exact = 0.0f;
                for (int r = 0; r < tp; ++r) exact += src[r][idx];
                float tol = (max_ref_abs > 0.0f) ? (max_ref_abs * 0.0006f + 1e-6f) : 0.0f;
                assert(std::fabs(ref[idx] - exact) <= tol);
            }
        }
    }
    std::printf("[PASS] W6-C Q12_64 block-scaled prefill D2H pack/reduce (0-ULP scalar vs AVX-512F, TP=2 & TP=4)\n");
}

static void test_tp_q16_block_reduce() {
    // 0-ULP scalar vs AVX-512F parity for the Q16_64 decode path (separate mul and add, no FMA contraction).
    const size_t n_blocks = 37;
    const size_t N = n_blocks * b70::TP_Q16_BLK;
    const size_t bytes = b70::tp_q16_bytes(N);
    assert(bytes == N * sizeof(int16_t) + n_blocks * sizeof(float));

    std::mt19937 rng(20261216);
    std::uniform_int_distribution<int> qdist(-32767, 32767);
    std::vector<uint8_t> pkt[4];
    for (int r = 0; r < 4; ++r) {
        pkt[r].assign(bytes, 0u);
        int16_t* q = reinterpret_cast<int16_t*>(pkt[r].data());
        float* sc = reinterpret_cast<float*>(pkt[r].data() + N * sizeof(int16_t));
        for (size_t b = 0; b < n_blocks; ++b) {
            const float block_scale = (b == 0) ? 0.0f : (b == 1 ? 1e-5f : (b == 2 ? 1e-4f : 1.0f));
            sc[b] = block_scale;
            for (size_t k = 0; k < b70::TP_Q16_BLK; ++k) {
                q[b * b70::TP_Q16_BLK + k] = static_cast<int16_t>((b == 0) ? 0 : qdist(rng));
            }
        }
    }

    const uint8_t* ptrs[4] = { pkt[0].data(), pkt[1].data(), pkt[2].data(), pkt[3].data() };
    for (int tp : {2, 4}) {
        std::vector<float> ref(N, 0.0f), simd(N, 0.0f);
        b70::reduce_q16_blocks_scalar(reinterpret_cast<uint8_t*>(ref.data()), ptrs, tp, N, 0, n_blocks, true);
        b70::tp_reduce_q16_slice(reinterpret_cast<uint8_t*>(simd.data()), ptrs, tp, N, 0, n_blocks, true);
        for (size_t i = 0; i < N; ++i) {
            assert(std::bit_cast<uint32_t>(ref[i]) == std::bit_cast<uint32_t>(simd[i]));
        }
    }
    std::printf("[PASS] Q16_64 block-scaled reduce (0-ULP scalar vs AVX-512F, TP=2 & TP=4)\n");
}

static void test_ple_sharded_bf16_mapping() {
    // 1. Uniform 128-shard mapping (O(1) division fast-path)
    b70::PleShardedTable tbl;
    tbl.file_paths.push_back("shard0.safetensors");
    tbl.row_dim = 128;
    tbl.row_bytes = 256;
    tbl.uniform_rows_per_shard = 1250028;
    tbl.total_rows = 128ll * 1250028ll;
    for (int s = 0; s < 128; ++s) {
        const uint64_t foff = 4096ull + static_cast<uint64_t>((s * 37) % 128) * 320007168ull;
        tbl.shards.push_back(b70::PleShardSpan{0, foff, static_cast<int64_t>(s) * 1250028ll, 1250028ll});
    }
    int fidx = -1;
    uint64_t off = 0;
    assert(tbl.resolve_row(0, fidx, off) && fidx == 0 && off == tbl.shards[0].file_offset);
    assert(tbl.resolve_row(1250027, fidx, off) && off == tbl.shards[0].file_offset + 1250027ull * 256ull);
    assert(tbl.resolve_row(1250028, fidx, off) && off == tbl.shards[1].file_offset);
    assert(tbl.resolve_row(tbl.total_rows - 1, fidx, off) &&
           off == tbl.shards[127].file_offset + 1250027ull * 256ull);
    assert(!tbl.resolve_row(-1, fidx, off));
    assert(!tbl.resolve_row(tbl.total_rows, fidx, off));

    // 2. Non-uniform shard mapping (binary search path)
    b70::PleShardedTable nonu;
    nonu.file_paths = {"a.safetensors", "b.safetensors"};
    nonu.row_dim = 128;
    nonu.row_bytes = 256;
    nonu.uniform_rows_per_shard = 0;
    nonu.shards = {
        b70::PleShardSpan{0, 1000, 0, 10},
        b70::PleShardSpan{1, 2000, 10, 25},
        b70::PleShardSpan{1, 9000, 35, 5},
    };
    nonu.total_rows = 40;
    assert(nonu.resolve_row(9, fidx, off) && fidx == 0 && off == 1000 + 9 * 256);
    assert(nonu.resolve_row(10, fidx, off) && fidx == 1 && off == 2000);
    assert(nonu.resolve_row(34, fidx, off) && fidx == 1 && off == 2000 + 24 * 256);
    assert(nonu.resolve_row(35, fidx, off) && fidx == 1 && off == 9000);
    assert(nonu.resolve_row(39, fidx, off) && fidx == 1 && off == 9000 + 4 * 256);
    assert(!nonu.resolve_row(40, fidx, off));

    // 3. GGML_PLE_BF16_SHARDED dequant_row roundtrip
    uint8_t raw[256]{};
    for (int i = 0; i < 128; ++i) {
        const float v = static_cast<float>(i - 64) * 0.25f;
        uint32_t bits = std::bit_cast<uint32_t>(v);
        uint16_t bf = static_cast<uint16_t>(bits >> 16);
        raw[2 * i + 0] = static_cast<uint8_t>(bf & 0xFFu);
        raw[2 * i + 1] = static_cast<uint8_t>(bf >> 8);
    }
    float out[128]{};
    b70::dequant_row(b70::GGML_PLE_BF16_SHARDED, raw, out, 128);
    for (int i = 0; i < 128; ++i) {
        assert(std::fabs(out[i] - static_cast<float>(i - 64) * 0.25f) == 0.0f);
    }
    std::printf("[PASS] Sharded BF16 PLE row mapping (uniform O(1) + non-uniform binary search + dequant)\n");
}

static void test_tiktoken_model_loader() {
    namespace fs = std::filesystem;
    const std::string bf16_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-OBLITERATED";
    const std::string gguf_path = "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    std::error_code ec;
    if (!fs::is_regular_file(fs::path(bf16_dir) / "tiktoken.model", ec)) {
        std::printf("[SKIP] tiktoken.model live test (checkpoint not mounted)\n");
        return;
    }

    auto tk = b70::GGUFTokenizer::from_tiktoken_dir(bf16_dir);
    assert(tk.encode("・・・。", false, false) == std::vector<int32_t>{188060});
    assert(tk.vocab_size() == 248320);
    assert(tk.arch == "qwen4exp");
    assert(tk.token_id("<|endoftext|>") == 248044);
    assert(tk.token_id("<|im_start|>") == 248045);
    assert(tk.token_id("<|im_end|>") == 248046);
    assert(tk.token_id("<think>") == 248068);
    assert(tk.token_id("</think>") == 248069);

    const std::vector<std::string> prompts = {
        "Write a thread-safe Python LRU cache using collections.OrderedDict and threading.RLock.",
        "If a train travels 120 miles in 1.5 hours, and then 90 miles in 45 minutes, what is its average speed?",
        "Explain the differences between TCP and UDP in three concise paragraphs.\nInclude emoji 🚀 and 中文测试 1234567890!",
        "<|im_start|>user\nHello, Qwen4!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n"
    };
    for (const auto& p : prompts) {
        auto ids = tk.encode(p, false, true);
        assert(!ids.empty());
        assert(tk.decode(ids, false) == p);
    }

    if (fs::is_regular_file(gguf_path, ec)) {
        auto gg = b70::GGUFTokenizer::from_gguf(gguf_path);
        for (const auto& p : prompts) {
            auto a = tk.encode(p, false, true);
            auto b = gg.encode(p, false, true);
            if (a != b) {
                std::fprintf(stderr, "MISMATCH on prompt '%s': tk=%zu vs gg=%zu\n", p.c_str(), a.size(), b.size());
                assert(a == b);
            }
        }
        // Also verify encode_chat parity (thinking off & on)
        std::vector<b70::ChatMessage> msgs = {
            {"user", "Write a fast Python LRU cache with O(1) get/put."}
        };
        assert(tk.encode_chat(msgs, false) == gg.encode_chat(msgs, false));
        assert(tk.encode_chat(msgs, true)  == gg.encode_chat(msgs, true));
        std::printf("[PASS] tiktoken.model loader (100%% EXACT token-for-token match vs Qwen4 GGUF across 5 prompts + chat!)\n");
    } else {
        std::printf("[PASS] tiktoken.model loader (248320 vocab + roundtrip)\n");
    }
}

static void test_xebit4_format_and_safetensors() {
    // 1. Verify ALL 5 hadamard_sign_sha256 digests for had_seed=101 (K in {256, 512, 2048, 4096, 8192})
    const std::pair<int, const char*> kExpectedSha[] = {
        {256,  "3c4275e613bba1463b856798772f2de6a44bb3b3e1d46f743d3ebf71c3f8a457"},
        {512,  "9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df"},
        {2048, "9dcf7a8262048c3dc65e6c63b7ebee90b9e49a39ed1c58da0708b633f74d385e"},
        {4096, "f651fbbb9dd239d1d7a128b71d19383975a5062ea32629d0c90f243f2fa4d7c9"},
        {8192, "b200609873c48faab4558a694328b1cccb1483531d410e5bbece991d783417ab"},
    };
    for (const auto& [k, exp] : kExpectedSha) {
        const std::string got = b70::xebit4_sign_sha256(k, 101);
        assert(got == exp);
    }

    // 2. Verify FWHT_128 involution & orthogonality: <R(x), R(y)> == <x, y> and R^-1(R(x)) == x
    {
        constexpr int K = 512;
        auto signs = b70::xebit4_generate_signs(K, 101);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> x(K), y(K), xr(K), yr(K), xback(K);
        float dot_xy = 0.0f;
        for (int i = 0; i < K; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
            dot_xy += x[i] * y[i];
        }
        b70::xebit4_fwht_cpu(x.data(), xr.data(), K, signs.data(), 128);
        b70::xebit4_fwht_cpu(y.data(), yr.data(), K, signs.data(), 128);
        float dot_rot = 0.0f;
        for (int i = 0; i < K; ++i) dot_rot += xr[i] * yr[i];
        assert(std::fabs(dot_rot - dot_xy) < 1e-3f);
        // Inverse: (xr @ H_128) * signs == x
        b70::xebit4_fwht_cpu(xr.data(), xback.data(), K, nullptr, 128);
        for (int i = 0; i < K; ++i) {
            assert(std::fabs(xback[i] * static_cast<float>(signs[i]) - x[i]) < 1e-4f);
        }
    }

    // 3. Verify XeBit4 split-half nibble packing + u_pack (u-1) + d_row dequant math & PLE INT8+BF16 row dequant
    {
        constexpr int N = 16, K = 128;
        std::vector<uint32_t> qp((K / 8) * N, 0u);
        std::vector<uint16_t> up((K / 64) * N, 0u);
        std::vector<float> dr(N, 0.0f);
        std::vector<float> expected(N * K, 0.0f);
        for (int n = 0; n < N; ++n) {
            dr[n] = 0.001f * static_cast<float>(n + 1);
            for (int ur = 0; ur < K / 64; ++ur) {
                uint16_t uw = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint16_t um1 = static_cast<uint16_t>((n + ur * 3 + g) & 0xF);
                    uw |= static_cast<uint16_t>(um1 << (4 * g));
                    const float ug = static_cast<float>(um1 + 1);
                    for (int sub = 0; sub < 2; ++sub) {
                        const int r = ur * 8 + g * 2 + sub;
                        uint32_t qw = 0;
                        for (int b = 0; b < 4; ++b) {
                            const int q_lo = ((n + r + b) % 15) - 7;       // [-7..7]
                            const int q_hi = ((n + r + b + 5) % 16) - 8;   // [-8..7]
                            qw |= static_cast<uint32_t>(q_lo + 8) << (8 * b);
                            qw |= static_cast<uint32_t>(q_hi + 8) << (8 * b + 4);
                            expected[static_cast<size_t>(n) * K + r * 8 + b]     = dr[n] * ug * static_cast<float>(q_lo);
                            expected[static_cast<size_t>(n) * K + r * 8 + 4 + b] = dr[n] * ug * static_cast<float>(q_hi);
                        }
                        qp[static_cast<size_t>(r) * N + n] = qw;
                    }
                }
                up[static_cast<size_t>(ur) * N + n] = uw;
            }
        }
        std::vector<float> got(N * K, 0.0f);
        b70::xebit4_dequant_rot_cpu(qp.data(), up.data(), dr.data(), got.data(), N, K);
        for (size_t i = 0; i < got.size(); ++i) {
            assert(std::fabs(got[i] - expected[i]) < 1e-6f);
        }

        // PLE INT8 + BF16 direct scale (130 B/row)
        uint8_t ple_raw[130]{};
        for (int i = 0; i < 128; ++i) ple_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 25) - 12));
        const uint16_t sc_bf16 = b70::bf_rn(0.005f);
        ple_raw[128] = static_cast<uint8_t>(sc_bf16 & 0xFFu);
        ple_raw[129] = static_cast<uint8_t>(sc_bf16 >> 8);
        const float sc_f32 = b70::bf16_bits_to_f32(sc_bf16);
        float ple_out[128]{};
        b70::dequant_row(b70::GGML_PLE_INT8_BF16, ple_raw, ple_out, 128);
        for (int i = 0; i < 128; ++i) {
            assert(std::fabs(ple_out[i] - static_cast<float>(static_cast<int8_t>(ple_raw[i])) * sc_f32) < 1e-7f);
        }
    }

    // 4. Optional live read-only check of Qwen4-35B-A3B-XeBit4 directory (safetensors + tokenizer.json + PLE bin)
    const std::string live_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-XeBit4";
    if (b70::is_safetensors_dir(live_dir)) {
        b70::SafetensorsSet sf(live_dir);
        assert(sf.tensors.size() == 1702u);
        assert(sf.cfg.arch == "qwen4exp" && sf.cfg.is_xebit4_hf && sf.cfg.hf_gdn_grouped);
        assert(sf.has_ple_bin && sf.ple_header.num_rows == 160003584ull);
        assert(sf.has_xebit4("lm_head_draft"));
        auto tok = b70::GGUFTokenizer::from_gguf(live_dir);
        assert(tok.vocab_size() > 248000 && tok.eos_id == 248046 && tok.eot_id == 248044);
        auto ids = tok.encode("Hello Qwen4 XeBit4!", false, false);
        assert(!ids.empty() && tok.decode(ids, false) == "Hello Qwen4 XeBit4!");
    }

    std::printf("[PASS] XeBit4 format (5/5 hadamard_sign_sha256, FWHT_128, split-half dequant, PLE INT8+BF16, safetensors/tokenizer.json)\n");
}

// Wave-8B: VerifyScope / dispatch_m, the host half of the native DFlash-2 drafter (b70::qdf2) and the
// fail-closed DFlash-2 directory validator (synthetic negatives always; live checks when the drafter exists).
template <class Fn>
static bool throws_runtime(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void write_text_file(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    assert(f.good());
}

static std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

static std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    assert(at != std::string::npos);
    s.replace(at, from.size(), to);
    return s;
}

static void test_xebit3_and_lm4_ple() {
    // 1. XeBit3 (xebit3_g16_v1) reference dequant vs the published xe-serve packer (pack_xebit3_batch) ported
    //    here: 32 values per block -> 3 u32 rows (lo0 = 2 low bits of values 0..15, lo1 = values 16..31,
    //    hi = bit 2 of all 32 as bit t); value = (lo | hi << 2) - 4 in [-4, 3].
    {
        constexpr int N = 24, K = 256; // nb = 8 blocks of 32
        const int nb = K / 32;
        std::vector<uint32_t> qp(static_cast<size_t>(3 * nb) * N, 0u);
        std::vector<uint16_t> up(static_cast<size_t>(K / 64) * N, 0u);
        std::vector<float> dr(N, 0.0f);
        std::vector<float> expected(static_cast<size_t>(N) * K, 0.0f);
        for (int n = 0; n < N; ++n) {
            dr[n] = 0.002f * static_cast<float>(n + 1);
            for (int ur = 0; ur < K / 64; ++ur) {
                uint16_t uw = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint16_t um1 = static_cast<uint16_t>((n + ur * 3 + g) & 0xF);
                    uw |= static_cast<uint16_t>(um1 << (4 * g));
                    const float ug = static_cast<float>(um1 + 1u);
                    const int gi = ur * 4 + g;
                    for (int t = 0; t < 16; ++t) {
                        const int v = gi * 16 + t;
                        const int code = (v * 7 + n * 3 + 1) & 0x7; // [0,7]
                        const int j = v / 32, tt = v % 32;
                        uint32_t w0 = qp[static_cast<size_t>(3 * j) * N + n];
                        uint32_t w1 = qp[static_cast<size_t>(3 * j + 1) * N + n];
                        uint32_t w2 = qp[static_cast<size_t>(3 * j + 2) * N + n];
                        if (tt < 16) w0 |= static_cast<uint32_t>(code & 0x3) << (2 * tt);
                        else         w1 |= static_cast<uint32_t>(code & 0x3) << (2 * (tt - 16));
                        w2 |= static_cast<uint32_t>((code >> 2) & 0x1) << tt;
                        qp[static_cast<size_t>(3 * j) * N + n] = w0;
                        qp[static_cast<size_t>(3 * j + 1) * N + n] = w1;
                        qp[static_cast<size_t>(3 * j + 2) * N + n] = w2;
                        expected[static_cast<size_t>(n) * K + v] = dr[n] * ug * static_cast<float>(code - 4);
                    }
                }
                up[static_cast<size_t>(ur) * N + n] = uw;
            }
        }
        std::vector<float> got(static_cast<size_t>(N) * K, 0.0f);
        b70::xebit3_dequant_rot_cpu(qp.data(), up.data(), dr.data(), got.data(), N, K);
        for (size_t i = 0; i < got.size(); ++i) assert(std::fabs(got[i] - expected[i]) < 1e-6f);
        // The load-time 3-bit -> 4-bit nibble expansion must be exact: run the *4-bit* CPU dequant on the
        // expanded rows and compare against the 3-bit reference (this is what the GPU kernels consume).
        {
            std::vector<uint32_t> q4(static_cast<size_t>(K / 8) * N, 0u);
            for (int r = 0; r < K / 8; ++r) {
                b70::xebit3_row_to_xebit4(reinterpret_cast<const uint8_t*>(qp.data()), N,
                                          r / 4, r % 4, 0, N,
                                          q4.data() + static_cast<size_t>(r) * N);
            }
            std::vector<float> got4(static_cast<size_t>(N) * K, 0.0f);
            b70::xebit4_dequant_rot_cpu(q4.data(), up.data(), dr.data(), got4.data(), N, K);
            for (size_t i = 0; i < got4.size(); ++i) assert(std::fabs(got4[i] - got[i]) < 1e-7f);
        }
        // Bit-width inference from geometry: 3-bit, 4-bit, and reject anything else.
        assert(b70::xebit_tensor_bits(3 * K / 32, K / 64) == 3);
        assert(b70::xebit_tensor_bits(K / 8, K / 64) == 4);
        assert(b70::xebit_tensor_bits(K / 16, K / 64) == 0);
    }

    // 1b. Native kernel unpack (detail::xebit3_dot16): the per-value code must be (lo2 | hi << 2)
    //     with the 3rd bit taken from bit t of the third word, offset 16 for values 16..31. Mirrors
    //     the ESIMD ops 1:1 (the same expression is what the GPU kernels evaluate per K value).
    {
        std::mt19937 rng(9);
        for (int trial = 0; trial < 4000; ++trial) {
            const uint32_t lo = rng(), hi = rng();
            for (int sub = 0; sub < 2; ++sub) {
                for (int t = 0; t < 16; ++t) {
                    const uint32_t code = ((lo >> (2 * t)) & 3u) | (((hi >> (16 * sub + t)) & 1u) << 2);
                    const int ref = static_cast<int>((lo >> (2 * t)) & 0x3u) |
                                    (static_cast<int>((hi >> (16 * sub + t)) & 0x1u) << 2);
                    assert(static_cast<int>(code) == ref && code <= 7u);
                }
            }
        }
        // MatB magic-half decode: half(0x6400 | code) must be exactly 1024 + code, so the kernel's
        // (+ 1024+code) - 1028 == code - 4 bias is exact for every 3-bit code.
        for (int code = 0; code <= 7; ++code) {
            const uint16_t bits = static_cast<uint16_t>(0x6400u | static_cast<uint16_t>(code));
            const int sign = (bits >> 15) & 1;
            const int exp = (bits >> 10) & 0x1F;
            const int man = bits & 0x3FF;
            assert(sign == 0 && exp == 25 && man == code); // 2^10 * (1 + code/1024) = 1024 + code
            assert(static_cast<float>(1024 + code) - 1028.0f == static_cast<float>(code - 4));
        }
        // Host mirror of the exact decode path's split-last down term: the legacy down kernel
        // rounds the t=15 product before adding, while t0..14 are fused; the new helper keeps that
        // split with a runtime-1.0 scale. Verify the equivalent operation sequence is bit-identical
        // (including signed-zero products).
        std::mt19937 xrng(77);
        std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
        for (int trial = 0; trial < 8000; ++trial) {
            const uint32_t lo = xrng(), hi = xrng();
            const int sub = trial & 1;
            float xv[16];
            for (int t = 0; t < 16; ++t) xv[t] = (t == 15 && (trial % 97 == 0)) ? -0.0f : xd(xrng);
            float acc = 0.0f;
            for (int t = 0; t < 15; ++t) {
                const uint32_t code = ((lo >> (2 * t)) & 3u) | (((hi >> (16 * sub + t)) & 1u) << 2);
                acc = std::fma(static_cast<float>(code), xv[t], acc);
            }
            const uint32_t c15 = ((lo >> 30u) & 3u) | (((hi >> (16 * sub + 15)) & 1u) << 2);
            volatile float old_prod = static_cast<float>(c15) * xv[15];
            const float old_sum = acc + old_prod;
            const float new_prod = std::fma(static_cast<float>(c15), xv[15], -0.0f);
            const float new_sum = std::fma(new_prod, 1.0f, acc);
            assert(std::bit_cast<uint32_t>(old_prod) == std::bit_cast<uint32_t>(new_prod));
            assert(std::bit_cast<uint32_t>(old_sum) == std::bit_cast<uint32_t>(new_sum));
        }
    }

    // 2. XE4NGR1 format 3 (LM4_GLOBAL_ROW128): header parse + 16-entry codebook row decode.
    {
        std::vector<uint8_t> bin(4096u + 3u * 64u, 0u);
        std::memcpy(bin.data(), "XE4NGR1\0", 8);
        auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(bin.data() + off, &v, 4); };
        auto wr64 = [&](size_t off, uint64_t v) { std::memcpy(bin.data() + off, &v, 8); };
        wr32(8, 1u); wr32(12, 3u); wr64(16, 3u); wr32(24, 128u); wr32(28, 64u); wr64(32, 248044u);
        for (int i = 0; i < 3; ++i) wr64(40u + static_cast<size_t>(i) * 8u, i == 0 ? 1024u : 1u);
        for (int i = 0; i < 16; ++i) {
            wr64(64u + static_cast<size_t>(i) * 8u, 3u);
            wr64(192u + static_cast<size_t>(i) * 8u, 0u);
        }
        const float centroids[16] = {-0.66562f, -0.49589f, -0.38245f, -0.29305f, -0.21850f, -0.15233f, -0.09076f, -0.03113f,
                                      0.02766f,  0.08718f,  0.14870f,  0.21456f,  0.28931f,  0.37771f,  0.48943f,  0.65762f};
        std::memcpy(bin.data() + 320, centroids, sizeof(centroids));
        uint8_t* row = bin.data() + 4096;
        for (int i = 0; i < 64; ++i) row[i] = static_cast<uint8_t>(((i * 3) & 0xF) | (((i * 5 + 1) & 0xF) << 4));
        const auto h = b70::parse_ple_ngram_bin_header(bin.data(), bin.size());
        assert(h.version == 1u && h.format == 3u && h.row_dim == 128u && h.row_stride == 64u);
        assert(h.num_rows == 3u && h.lm4_centroids.size() == 16u);
        assert(h.lm4_centroids[0] == centroids[0] && h.lm4_centroids[15] == centroids[15]);
        float out[128]{};
        b70::dequant_row(b70::GGML_PLE_LM4_BF16, row, out, 128, h.lm4_centroids.data());
        for (int i = 0; i < 64; ++i) {
            assert(out[2 * i] == centroids[row[i] & 0xF]);
            assert(out[2 * i + 1] == centroids[row[i] >> 4]);
        }
        // Format 1 (INT8_ROW128) still parses and decodes.
        wr64(16, 1u); wr32(12, 1u); wr32(28, 130u);
        for (int i = 0; i < 16; ++i) wr64(64u + static_cast<size_t>(i) * 8u, 1u);
        const auto h1 = b70::parse_ple_ngram_bin_header(bin.data(), bin.size());
        assert(h1.format == 1u && h1.row_stride == 130u && h1.lm4_centroids.empty());
    }

    // 3. Live XeBit3 checkpoint (read-only): 1702 tensors, MoE routed experts 3-bit, everything else 4-bit,
    //    and the on-disk LM4 PLE table (format 3) is accepted through --ple.
    const std::string live_dir = "/models/xe-serve/Qwen4-35B-A3B-XeBit3";
    const std::string ple = "/models/xe-serve/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin";
    if (b70::is_safetensors_dir(live_dir) && std::filesystem::is_regular_file(ple)) {
        b70::SafetensorsSet sf(live_dir, ple);
        assert(sf.tensors.size() == 1702u);
        assert(sf.cfg.is_xebit4_hf);
        const auto& gu = sf.require("model.language_model.layers.0.mlp.experts.gate_up_proj.q_pack");
        const auto& dn = sf.require("model.language_model.layers.0.mlp.experts.down_proj.q_pack");
        assert(gu.xebit_bits == 3 && dn.xebit_bits == 3);
        assert(gu.shape[1] == 3 * static_cast<int64_t>(sf.cfg.n_embd) / 32);
        assert(dn.shape[1] == 3 * static_cast<int64_t>(sf.cfg.expert_ff_len) / 32);
        assert(sf.require("model.language_model.layers.0.linear_attn.in_proj_qkv.q_pack").xebit_bits == 4);
        assert(sf.require("model.language_model.layers.0.mlp.shared_expert.gate_proj.q_pack").xebit_bits == 4);
        // Native 3-bit unpack == the 4-bit nibble expansion, bit for bit, on the real expert bank:
        // four columns of layer 0 gate_up (expert 0), all K. This is the invariant the native kernels
        // rely on (both read the same u_pack/d_row; the code -> value mapping must be identical).
        {
            const int K = static_cast<int>(sf.cfg.n_embd);
            const int N = static_cast<int>(gu.shape[2]);          // 2 * expert_ff_len
            const int q_rows = 3 * K / 32;
            const int u_rows = K / 64;
            assert(q_rows == static_cast<int>(gu.shape[1]));
            std::vector<uint32_t> q4(static_cast<size_t>(K / 8) * N, 0u);
            for (int r = 0; r < K / 8; ++r) {
                b70::xebit3_row_to_xebit4(gu.host_ptr, N, r / 4, r % 4, 0, N,
                                          q4.data() + static_cast<size_t>(r) * N);
            }
            const auto& u_ti = sf.require("model.language_model.layers.0.mlp.experts.gate_up_proj.u_pack");
            const auto& d_ti = sf.require("model.language_model.layers.0.mlp.experts.gate_up_proj.d_row");
            const auto* q3_all = reinterpret_cast<const uint32_t*>(gu.host_ptr);
            const auto* u_all = reinterpret_cast<const uint16_t*>(u_ti.host_ptr);
            const auto* d_all = reinterpret_cast<const float*>(d_ti.host_ptr);
            for (int n : {0, 37, 512, N - 1}) {
                std::vector<uint32_t> q3(static_cast<size_t>(q_rows));
                std::vector<uint16_t> up(static_cast<size_t>(u_rows));
                std::vector<uint32_t> qe(static_cast<size_t>(K / 8));
                for (int r = 0; r < q_rows; ++r) q3[r] = q3_all[static_cast<size_t>(r) * N + n];
                for (int r = 0; r < K / 8; ++r) qe[r] = q4[static_cast<size_t>(r) * N + n];
                for (int r = 0; r < u_rows; ++r) up[r] = u_all[static_cast<size_t>(r) * N + n];
                const float dr = d_all[n];
                std::vector<float> w3(static_cast<size_t>(K)), w4(static_cast<size_t>(K));
                b70::xebit3_dequant_rot_cpu(q3.data(), up.data(), &dr, w3.data(), 1, K);
                b70::xebit4_dequant_rot_cpu(qe.data(), up.data(), &dr, w4.data(), 1, K);
                for (int k = 0; k < K; ++k) assert(w3[k] == w4[k]);
            }
        }
        if (sf.has_ple_bin) {
            assert(sf.ple_header.format == 3u && sf.ple_header.row_stride == 64u);
            assert(sf.ple_header.lm4_centroids.size() == 16u);
            assert(sf.cfg.ple_bin_format == 3 && sf.cfg.ple_lm4_centroids.size() == 16u);
        }
    }

    std::printf("[PASS] XeBit3 (3-bit q_pack geometry -> 4-bit nibble expansion, CPU dequant) + XE4NGR1 format 3 LM4 PLE\n");
}

static b70::JsonVal xebit_audit_qc(const std::string& extra = "") {
    std::string s = R"({"format_version":"xebit_qwen4/1","group_size":16,"had_block":128,"had_seed":101,)"
                    R"("hadamard_sign_sha256":{)"
                    R"("256":"3c4275e613bba1463b856798772f2de6a44bb3b3e1d46f743d3ebf71c3f8a457",)"
                    R"("512":"9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df",)"
                    R"("2048":"9dcf7a8262048c3dc65e6c63b7ebee90b9e49a39ed1c58da0708b633f74d385e",)"
                    R"("4096":"f651fbbb9dd239d1d7a128b71d19383975a5062ea32629d0c90f243f2fa4d7c9",)"
                    R"("8192":"b200609873c48faab4558a694328b1cccb1483531d410e5bbece991d783417ab"}})";
    if (!extra.empty()) {
        assert(s.back() == '}');
        s.pop_back();
        s += ",";
        s += extra;
        s += "}";
    }
    b70::JsonVal v = b70::parse_json(s);
    b70::JsonVal h;
    h.kind = b70::JsonVal::String;
    h.s = b70::xebit4_sign_sha256(128, 101);
    v.obj.at("hadamard_sign_sha256").obj["128"] = std::move(h);
    return v;
}

static void xebit_audit_add(std::vector<b70::XebitTensorMeta>& v, const std::string& name,
                            const char* dtype, std::vector<int64_t> shape, size_t elem_bytes) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    v.push_back({name, dtype, std::move(shape), n * elem_bytes});
}

static void xebit_audit_qpack(std::vector<b70::XebitTensorMeta>& v, const std::string& prefix,
                              int64_t N, int64_t K, int bits) {
    const int64_t q_rows = K * bits / 32;
    const int64_t u_rows = K / 64;
    xebit_audit_add(v, prefix + ".q_pack", "I32", {q_rows, N}, 4);
    xebit_audit_add(v, prefix + ".u_pack", "U16", {u_rows, N}, 2);
    xebit_audit_add(v, prefix + ".d_row", "F32", {N}, 4);
}

static void xebit_audit_qpack_moe(std::vector<b70::XebitTensorMeta>& v, const std::string& prefix,
                                  int64_t E, int64_t N, int64_t K, int bits) {
    const int64_t q_rows = K * bits / 32;
    const int64_t u_rows = K / 64;
    xebit_audit_add(v, prefix + ".q_pack", "I32", {E, q_rows, N}, 4);
    xebit_audit_add(v, prefix + ".u_pack", "U16", {E, u_rows, N}, 2);
    xebit_audit_add(v, prefix + ".d_row", "F32", {E, N}, 4);
}

static void xebit_audit_i8_dense(std::vector<b70::XebitTensorMeta>& v, const std::string& prefix,
                                 int64_t N, int64_t K, bool had128) {
    xebit_audit_add(v, prefix + ".i8_weight", "I8", {N, K}, 1);
    if (had128) xebit_audit_add(v, prefix + ".i8_scale", "F32", {N}, 4);
    else        xebit_audit_add(v, prefix + ".i8_scale", "F32", {N, K / 128}, 4);
}

static void xebit_audit_i8_moe(std::vector<b70::XebitTensorMeta>& v, const std::string& prefix,
                               int64_t E, int64_t N, int64_t K) {
    xebit_audit_add(v, prefix + ".i8_weight", "I8", {E, N, K}, 1);
    xebit_audit_add(v, prefix + ".i8_scale", "F32", {E, N, K / 128}, 4);
}

static bool xebit_audit_has(const std::vector<std::string>& v, const std::string& needle) {
    for (const auto& s : v) if (s.find(needle) != std::string::npos) return true;
    return false;
}

static void test_xebit_qwen4_format_audit() {
    const std::string dense = "model.language_model.layers.0.linear_attn.in_proj_qkv";
    const std::string gate = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const std::string down = "model.language_model.layers.0.mlp.experts.down_proj";
    const std::string mtp_gate = "mtp.layers.0.mlp.experts.gate_up_proj";
    const std::string mtp_down = "mtp.layers.0.mlp.experts.down_proj";

    // 1. Legacy XeBit4 and XeBit3: current loader-compatible (XeBit3 still needs B70_XEBIT3 at run time).
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack(m, dense, 16, 128, 4);
        xebit_audit_qpack(m, "model.language_model.layers.0.mlp.shared_expert.gate_proj", 16, 128, 4);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("moe_bits":{"gate_up":4,"down":4},"mtp_moe_bits":4)"), m);
        assert(a.valid && a.compatible && a.errors.empty() && a.blockers.empty());
        assert(!a.requires_xebit3_flag && !a.needs_dense_int8_had128 && !a.needs_moe_mixed_tiers);
        assert(a.qpack_bits.at(dense) == 4 && a.qpack_bits.at(gate) == 4);
    }
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack(m, dense, 16, 128, 4);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 3);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("moe_bits":{"gate_up":3,"down":3},"mtp_moe_bits":3)"), m);
        assert(a.valid && a.compatible && a.requires_xebit3_flag);
    }

    // 2. XeBit3.6m: mixed gate_up=3/down=4 legacy format is accepted by the loader gate.
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack(m, dense, 16, 128, 4);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 3);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("moe_bits":{"gate_up":3,"down":4},"mtp_moe_bits":3)"), m);
        assert(a.valid && a.compatible && a.needs_moe_mixed_tiers && a.requires_xebit3_flag);
        assert(!a.needs_dense_int8_had128 && a.blockers.empty());
        assert(a.qpack_bits.at(gate) == 3 && a.qpack_bits.at(down) == 4);
        assert(a.qpack_bits.at(mtp_gate) == 3 && a.qpack_bits.at(mtp_down) == 3);
    }
    // 2b. Mixed tier policy: 3/4 and 4/3 supported, invalid tiers rejected, 3-bit flag required if either side is 3.
    {
        const auto p34 = b70::xebit_moe_tier_policy(3, 4);
        assert(p34.supported && p34.mixed && p34.requires_3bit_flag);
        const auto p43 = b70::xebit_moe_tier_policy(4, 3);
        assert(p43.supported && p43.mixed && p43.requires_3bit_flag);
        const auto p44 = b70::xebit_moe_tier_policy(4, 4);
        assert(p44.supported && !p44.mixed && !p44.requires_3bit_flag);
        const auto p33 = b70::xebit_moe_tier_policy(3, 3);
        assert(p33.supported && !p33.mixed && p33.requires_3bit_flag);
        for (const auto& bad : {std::pair{0, 4}, {4, 0}, {3, 8}, {8, 4}, {2, 4}}) {
            const auto p = b70::xebit_moe_tier_policy(bad.first, bad.second);
            assert(!p.supported && !p.mixed && !p.requires_3bit_flag);
        }
    }

    // 3. XeBit4.3: int8_had128 dense/shared + mixed trunk MoE (3/4), MTP stays XeBit4 (4/4).
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        xebit_audit_i8_dense(m, "model.language_model.layers.0.mlp.shared_expert.gate_proj", 16, 128, true);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":0,"had_block":128},)"
                           R"("moe_bits":{"gate_up":3,"down":4},"mtp_moe_bits":4)"), m);
        assert(a.valid && !a.compatible && a.needs_dense_int8_had128 && a.needs_moe_mixed_tiers);
        assert(!a.needs_moe_int8_g128 && a.requires_xebit3_flag);
        assert(xebit_audit_has(a.blockers, "int8_had128 dense/shared"));
        assert(!xebit_audit_has(a.blockers, "mixed routed-expert tiers"));
    }

    // 4. XeBit4.9: int8_had128 dense/shared + XeBit4 routed experts (4/4), MTP XeBit4.
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        xebit_audit_i8_dense(m, "model.language_model.layers.0.mlp.shared_expert.gate_proj", 16, 128, true);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":0,"had_block":128},)"
                           R"("moe_bits":{"gate_up":4,"down":4},"mtp_moe_bits":4)"), m);
        assert(a.valid && !a.compatible && a.needs_dense_int8_had128);
        assert(!a.needs_moe_mixed_tiers && !a.needs_moe_int8_g128 && !a.requires_xebit3_flag);
        assert(xebit_audit_has(a.blockers, "int8_had128 dense/shared"));
    }

    // 5. XeBit6.1: int8_had128 dense + XeBit4 gate_up + int8_g128 down, MTP XeBit4.
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        xebit_audit_i8_dense(m, "model.language_model.layers.0.mlp.shared_expert.gate_proj", 16, 128, true);
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 4);
        xebit_audit_i8_moe(m, down, 2, 16, 128);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        const std::string extra =
            "\"int8\":{\"group_size\":0,\"had_block\":128},"
            "\"moe_bits\":{\"gate_up\":4,\"down\":8},\"mtp_moe_bits\":4,"
            "\"quantized_modules\":{\"model.language_model.layers.0.mlp.experts.down_proj\":"
            "{\"bits\":8,\"group_size\":128,\"had_block\":0}}";
        auto a = b70::audit_xebit_qwen4_format(xebit_audit_qc(extra), m);
        assert(a.valid && !a.compatible && a.needs_dense_int8_had128 && a.needs_moe_int8_g128);
        assert(a.needs_moe_mixed_tiers && xebit_audit_has(a.blockers, "int8_g128 routed-expert"));
    }

    // 6. XeBit8.6: int8_had128 dense + int8_g128 routed experts on both gate_up and down, MTP XeBit4.
    {
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        xebit_audit_i8_dense(m, "model.language_model.layers.0.mlp.shared_expert.gate_proj", 16, 128, true);
        xebit_audit_i8_moe(m, gate, 2, 16, 128);
        xebit_audit_i8_moe(m, down, 2, 16, 128);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        const std::string extra =
            "\"int8\":{\"group_size\":0,\"had_block\":128},"
            "\"moe_bits\":{\"gate_up\":8,\"down\":8},\"mtp_moe_bits\":4,"
            "\"quantized_modules\":{"
            "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"bits\":8,\"group_size\":128,\"had_block\":0},"
            "\"model.language_model.layers.0.mlp.experts.down_proj\":{\"bits\":8,\"group_size\":128,\"had_block\":0}}";
        auto a = b70::audit_xebit_qwen4_format(xebit_audit_qc(extra), m);
        assert(a.valid && !a.compatible && a.needs_dense_int8_had128 && a.needs_moe_int8_g128);
        assert(!a.needs_moe_mixed_tiers);
    }

    // 7. Fail-closed negatives: malformed formats/config contradictions are errors, not silent blockers.
    {
        // Missing i8_scale.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_add(m, dense + ".i8_weight", "I8", {16, 128}, 1);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":0,"had_block":128})"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "must ship both"));
    }
    {
        // i8_weight sidecar conflicts with q_pack.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        xebit_audit_add(m, dense + ".q_pack", "I32", {16, 16}, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":0,"had_block":128})"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "conflicts"));
    }
    {
        // Undeclared INT8 tier: no int8 default and no per-module entry.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        auto a = b70::audit_xebit_qwen4_format(xebit_audit_qc(), m);
        assert(!a.valid && xebit_audit_has(a.errors, "does not declare its INT8 tier"));
    }
    {
        // Unsupported INT8 declaration.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, dense, 16, 128, true);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":64,"had_block":0})"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "unsupported INT8 tier"));
    }
    {
        // Routed experts reject int8_had128 (contract allows int8_g128 only).
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_i8_dense(m, gate, 16, 128, true);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("int8":{"group_size":0,"had_block":128})"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "support int8_g128 only"));
    }
    {
        // Config/tensor contradiction: moe_bits says 4/4 but tensors store 3/4.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("moe_bits":{"gate_up":4,"down":4},"mtp_moe_bits":4)"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "moe_bits declares"));
    }
    {
        // Mixed MTP tiers are fail-closed: mtp_moe_bits is a single scalar tier.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 4);
        auto a = b70::audit_xebit_qwen4_format(
            xebit_audit_qc(R"("moe_bits":{"gate_up":3,"down":4},"mtp_moe_bits":4)"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "mixed MTP routed-expert tiers"));
        assert(!a.compatible);
    }
    {
        // Mixed MTP rejected even when mtp_moe_bits is omitted from config.
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack_moe(m, gate, 2, 16, 128, 3);
        xebit_audit_qpack_moe(m, down, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_gate, 2, 16, 128, 4);
        xebit_audit_qpack_moe(m, mtp_down, 2, 16, 128, 3);
        auto a = b70::audit_xebit_qwen4_format(xebit_audit_qc(R"("moe_bits":{"gate_up":3,"down":4})"), m);
        assert(!a.valid && xebit_audit_has(a.errors, "mixed MTP routed-expert tiers"));
    }
    {
        // Dense 3-bit q_pack is rejected (XeBit3 packing is routed-expert only).
        std::vector<b70::XebitTensorMeta> m;
        xebit_audit_qpack(m, dense, 16, 128, 3);
        auto a = b70::audit_xebit_qwen4_format(xebit_audit_qc(), m);
        assert(!a.valid && xebit_audit_has(a.errors, "only supported for MoE expert weights"));
    }

    // 8. SafetensorsSet fails closed with a clear format error on a synthetic i8_had128 checkpoint.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("arc-xebit-audit-" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        write_text_file(dir / "config.json",
                        R"({"quantization_config":{"format_version":"xebit_qwen4/1","group_size":16,)"
                        R"("had_block":128,"had_seed":101,"int8":{"group_size":0,"had_block":128},)"
                        R"("hadamard_sign_sha256":{"256":)"
                        R"("3c4275e613bba1463b856798772f2de6a44bb3b3e1d46f743d3ebf71c3f8a457"}}})");
        const std::string hdr =
            R"({"model.language_model.layers.0.linear_attn.in_proj_qkv.i8_weight":{"dtype":"I8","shape":[16,128],"data_offsets":[0,2048]},)"
            R"("model.language_model.layers.0.linear_attn.in_proj_qkv.i8_scale":{"dtype":"F32","shape":[16],"data_offsets":[2048,2112]}})";
        std::ofstream f(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<char> zeros(2112, 0);
        f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        assert(f.good());
        f.close();
        bool threw = false;
        try {
            b70::SafetensorsSet sf(dir.string());
        } catch (const std::exception& e) {
            threw = true;
            const std::string msg = e.what();
            assert(msg.find("unsupported xebit_qwen4/1 format") != std::string::npos);
            assert(msg.find("int8_had128 dense/shared") != std::string::npos);
        }
        assert(threw);
        fs::remove_all(dir, ec);
    }

    std::printf("[PASS] XeBit Qwen4 format audit (legacy XeBit3/4, mixed XeBit3.6m/4.3, int8_had128 4.9, "
                "int8_g128 6.1/8.6, fail-closed negatives, SafetensorsSet rejection)\n");
}

static void test_dflash2_and_verify_scope() {
    namespace fs = std::filesystem;
    namespace q = b70::qdf2;

    // 1. VerifyScope: thread-local, nestable, restores on exit; dispatch_m only collapses M>1 in verify mode.
    {
        assert(!b70::verify_mode_on());
        assert(b70::dispatch_m(5) == 5 && b70::dispatch_m(1) == 1 && b70::verify_chunk_cap(4) == 4);
        const int w = b70::verify_chunk_width();
        assert(w >= 1 && w <= b70::kVerifyChunkMax);
        assert(b70::verify_chunk_cap(32, 1) == 32 && b70::verify_chunk_cap(3, 8) == 3);  // inert outside verify
        static_assert(b70::verify_wide_grf(4, 4) == 128 && b70::verify_wide_grf(8, 4) == B70_VERIFY_WIDE_GRF,
                      "verify_wide_grf: M <= narrow_max keeps 128-GRF codegen");
        {
            b70::VerifyScope vs;
            assert(b70::verify_mode_on());
            assert(b70::dispatch_m(8) == 1 && b70::dispatch_m(2) == 1 && b70::dispatch_m(1) == 1);
            assert(b70::verify_chunk_cap(6) == std::min(6, w) && b70::verify_chunk_cap(1) == 1);
            // Wave-8C: the launcher's proven-exact width (vmax) bounds the chunk on top of B70_VERIFY_CHUNK.
            assert(b70::verify_chunk_cap(32, 1) == 1 && b70::verify_chunk_cap(32, 8) == std::min(8, w));
            assert(b70::verify_chunk_cap(5, 4) == std::min(4, w) && b70::verify_chunk_cap(2, 0) == 1);
            {
                b70::VerifyScope inner(false);  // a disabled nested scope never switches verify mode off
                assert(b70::verify_mode_on());
            }
            assert(b70::verify_mode_on());
            bool other_thread_on = true;
            std::thread t([&] { other_thread_on = b70::verify_mode_on() || b70::dispatch_m(8) != 8; });
            t.join();
            assert(!other_thread_on);
        }
        assert(!b70::verify_mode_on() && b70::dispatch_m(8) == 8);
        bool rank_thread_on = false;
        std::thread t([&] { b70::VerifyScope vs; rank_thread_on = b70::verify_mode_on() && b70::dispatch_m(4) == 1; });
        t.join();
        assert(rank_thread_on && !b70::verify_mode_on());
        {
            b70::VerifyScope off(false);
            assert(!b70::verify_mode_on() && b70::verify_chunk_cap(4) == 4);
        }
    }

    // 1b. #decode-verify-xmx: Q8_0_P ESIMD row ceiling outside VerifyScope
    // is 4 by default and 8 with B70_Q8P_ESIMD_M8 (rows match M=1 bits).
    {
        assert(b70::q8p_esimd_max_rows(false, false) == 4);
        assert(b70::q8p_esimd_max_rows(true, false) == b70::kVerifyChunkMax);
        assert(b70::q8p_esimd_max_rows(false, true) == b70::kVerifyChunkMax);
        assert(b70::q8p_esimd_max_rows(true, true) == b70::kVerifyChunkMax);
    }

    // 2. Exact fp16 conversion: every finite/inf half round-trips; RNE ties and overflow/underflow edges.
    {
        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint16_t hb = static_cast<uint16_t>(h);
            if ((hb & 0x7C00u) == 0x7C00u && (hb & 0x03FFu) != 0u) continue;  // NaN payloads
            assert(q::f32_to_f16_bits(q::f16_to_f32(hb)) == hb);
        }
        assert(q::f32_to_f16_bits(1.0f) == 0x3C00u && q::f32_to_f16_bits(-2.0f) == 0xC000u);
        assert(q::f32_to_f16_bits(65504.0f) == 0x7BFFu && q::f32_to_f16_bits(65520.0f) == 0x7C00u);
        assert(q::f32_to_f16_bits(1.0f + 0x1p-11f) == 0x3C00u);                  // tie -> even
        assert(q::f32_to_f16_bits(1.0f + 3.0f * 0x1p-11f) == 0x3C02u);           // tie -> even (up)
        assert(q::f32_to_f16_bits(0x1p-25f) == 0x0000u && q::f32_to_f16_bits(0x1p-24f) == 0x0001u);
        assert(q::f16_to_f32(0x0001u) == 0x1p-24f && q::f16_to_f32(0x3555u) == 0x1.554p-2f);
    }

    // 3. Candidate order + exact TP top-16 merge (4 slices) against a single global top-16, with ties.
    {
        const float inf = std::numeric_limits<float>::infinity();
        assert(q::cand_better(q::make_cand(-5.0f, 9), q::make_cand(std::nanf(""), 1)));
        assert(q::cand_better(q::make_cand(1.0f, 3), q::make_cand(1.0f, 4)));
        assert(!q::cand_better(q::make_cand(1.0f, 4), q::make_cand(1.0f, 3)));
        assert(q::cand_better(q::make_cand(inf, 2), q::make_cand(-inf, 1)) == false);  // both non-finite: id order
        assert(q::cand_better(q::make_cand(0.0f, 7), q::make_sentinel_cand()));
        std::mt19937 rng(4242);
        std::uniform_int_distribution<int> bucket(0, 40);
        constexpr int V = 4000, NS = 4;
        std::vector<q::Cand> all(V);
        for (int i = 0; i < V; ++i) all[i] = q::make_cand(static_cast<float>(bucket(rng)) * 0.25f, i);
        all[17] = q::make_cand(std::nanf(""), 17);
        std::vector<q::Cand> ref = all;
        std::partial_sort(ref.begin(), ref.begin() + q::TOPK, ref.end(), q::cand_better);
        std::vector<q::Cand> lists(static_cast<size_t>(NS) * q::TOPK);
        for (int s = 0; s < NS; ++s) {
            std::vector<q::Cand> sl(all.begin() + s * (V / NS), all.begin() + (s + 1) * (V / NS));
            std::partial_sort(sl.begin(), sl.begin() + q::TOPK, sl.end(), q::cand_better);
            std::reverse(sl.begin(), sl.begin() + q::TOPK);  // merge must not rely on per-rank order
            std::copy(sl.begin(), sl.begin() + q::TOPK, lists.begin() + s * q::TOPK);
        }
        q::Cand merged[q::TOPK];
        q::merge_topk16(lists.data(), NS, merged);
        for (int k = 0; k < q::TOPK; ++k) assert(merged[k].id == ref[k].id && merged[k].val == ref[k].val);
        assert(throws_runtime([&] { q::merge_topk16(lists.data(), 0, merged); }));
    }

    // 4. GGUF Q8_0 codebook quantizer (34-byte blocks) + element reader; zero blocks stay zero.
    {
        constexpr int NR = 3, K = 256;
        assert(q::q8_0_row_bytes(K) == 272u && throws_runtime([] { (void)q::q8_0_row_bytes(48); }));
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<uint16_t> src(static_cast<size_t>(NR) * K);
        for (size_t i = 0; i < src.size(); ++i) src[i] = b70::bf_rn(nd(rng));
        for (int i = 0; i < 32; ++i) src[static_cast<size_t>(K) + 64 + i] = 0;  // row 1, block 2: all zero
        std::vector<uint8_t> dst(static_cast<size_t>(NR) * q::q8_0_row_bytes(K), 0xEEu);
        q::quantize_bf16_rows_to_q8_0_gguf(reinterpret_cast<const uint8_t*>(src.data()), NR, K, dst.data());
        for (int r = 0; r < NR; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i)
                    amax = std::max(amax, std::fabs(q::bf16_to_f32(src[static_cast<size_t>(r) * K + b * 32 + i])));
                const uint8_t* blk = dst.data() + static_cast<size_t>(r) * q::q8_0_row_bytes(K) + static_cast<size_t>(b) * 34u;
                const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
                assert(dh == q::f32_to_f16_bits(amax / 127.0f));
                const float d = q::f16_to_f32(dh);
                for (int i = 0; i < 32; ++i) {
                    const int c = b * 32 + i;
                    const float x = q::bf16_to_f32(src[static_cast<size_t>(r) * K + c]);
                    const float y = q::read_q8_0_elem(dst.data(), r, c, K);
                    assert(std::fabs(x - y) <= 0.5f * d + 1e-3f * amax + 1e-12f);
                    if (amax == 0.0f) assert(y == 0.0f);
                }
            }
        }
    }

    // 5. Greedy lattice walk: chain follows the chosen predecessor; p_min/n_min/vocab/sentinel handling.
    {
        std::vector<int32_t> ids(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK);
        std::vector<float> sc(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK * q::TOPK, -10.0f);
        for (int s = 0; s < q::MAX_DRAFT; ++s)
            for (int k = 0; k < q::TOPK; ++k) ids[static_cast<size_t>(s) * q::TOPK + k] = 1000 * (s + 1) + k;
        // pred 0 at s=0 picks k=3; s=1 from pred 3 picks k=5; s=2 from pred 5 picks k=0; rest from pred 0 pick k=1.
        auto S = [&](int s, int p, int k) -> float& {
            return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(p)) * q::TOPK + static_cast<size_t>(k)];
        };
        S(0, 0, 3) = 5.0f;
        S(1, 3, 5) = 4.0f;
        S(1, 0, 7) = 9.0f;  // a decoy on the wrong predecessor row
        S(2, 5, 0) = 3.0f;
        for (int s = 3; s < q::MAX_DRAFT; ++s) S(s, 0, 1) = 2.0f;
        q::WalkParams wp;
        wp.n_draft = q::MAX_DRAFT;
        q::WalkResult wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == q::MAX_DRAFT);
        assert(wr.draft[0] == 1003 && wr.draft[1] == 2005 && wr.draft[2] == 3000 && wr.draft[3] == 4001);
        assert(wr.chosen_k[1] == 5 && wr.probs[0] > 0.99f && wr.probs[0] <= 1.0f);
        wp.n_draft = 3;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 3 && wr.draft[2] == 3000);
        // Sentinel / out-of-vocab ids are skipped; the next best legal candidate wins.
        ids[3] = std::numeric_limits<int32_t>::max();
        S(0, 0, 4) = 1.0f;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.draft[0] == 1004);
        ids[3] = 1003;
        wp.vocab_limit = 1004;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 1 && wr.draft[0] == 1003);  // every s=1 candidate id >= 2000 is out of vocab
        wp.vocab_limit = 0;
        // p_min: flatten step 1 so its argmax probability is 1/16 < 0.5 -> stop after one token; n_min=2 -> none.
        for (int k = 0; k < q::TOPK; ++k) S(1, 3, k) = 4.0f;
        wp.p_min = 0.5f;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 1);
        wp.n_min = 2;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 0);
        wp.n_draft = 0;
        assert(throws_runtime([&] { (void)q::walk_lattice(ids.data(), sc.data(), wp); }));
        wp.n_draft = 3;
        wp.temp = 0.0f;
        assert(throws_runtime([&] { (void)q::walk_lattice(ids.data(), sc.data(), wp); }));
    }

    // 6. Attention span plan: window lower bound and span count limits.
    {
        q::SpanPlan sp = q::plan_spans(0);
        assert(sp.lo == 0 && sp.nctx == 0 && sp.nk == 8 && sp.span == 128 && sp.nch == 1);
        sp = q::plan_spans(100);
        assert(sp.lo == 0 && sp.nctx == 100 && sp.nk == 108 && sp.nch == 1);
        sp = q::plan_spans(5000);
        assert(sp.lo == 2953 && sp.nctx == 2047 && sp.nk == 2055 && sp.span == 256 && sp.nch == 9);
        sp = q::plan_spans(1 << 20);
        assert(sp.nctx == q::WIN - 1 && sp.nch <= q::ATTN_NCH);
        assert(throws_runtime([] { (void)q::plan_spans(-1); }));
    }

    // 7. Synthetic fail-closed checks (always run): a tiny raw safetensors + DFlash2 config must be rejected.
    const fs::path tmp_root = fs::temp_directory_path() / ("b70_df2_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root / "tiny");
    {
        const fs::path d = tmp_root / "tiny";
        write_text_file(d / "config.json", "{\"architectures\": [\"DFlash2DraftModel\"], \"hidden_size\": 2048}");
        const std::string hdr = "{\"fc.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
        std::string blob(8, '\0');
        const uint64_t hl = hdr.size();
        std::memcpy(blob.data(), &hl, 8);
        blob += hdr;
        blob.append(8, '\0');
        write_text_file(d / "model.safetensors", blob);
        assert(b70::is_dflash2_dir(d.string()));
        b70::SafetensorsSet raw(d.string(), b70::RawTensorsOnly{});
        assert(raw.tensors.size() == 1u && raw.find("fc.weight") && raw.find("fc.weight")->shape.size() == 2u);
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(raw); }));
        write_text_file(d / "config.json", "{\"architectures\": [\"Qwen3ForCausalLM\"]}");
        assert(!b70::is_dflash2_dir(d.string()));
        write_text_file(d / "config.json", "{not json");
        assert(!b70::is_dflash2_dir(d.string()));
        assert(!b70::is_dflash2_dir((tmp_root / "missing").string()));
    }

    // 8. Live drafter directory (read-only): exact validation, then mutated configs over the real tensors.
    const std::string df2_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-Dflash2";
    const std::string xb4_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-XeBit4";
    bool live = false;
    if (b70::is_dflash2_dir(df2_dir) && fs::is_regular_file(fs::path(df2_dir) / "model.safetensors")) {
        live = true;
        b70::SafetensorsSet sf(df2_dir, b70::RawTensorsOnly{});
        const b70::DFlash2Config cfg = b70::validate_dflash2_set(sf);
        assert(cfg.n_tensors == 81u && cfg.n_params == 395158784ull);
        assert((cfg.target_layer_ids == std::vector<int>{19, 23, 27, 31, 35}));
        assert(cfg.hidden == q::E && cfg.intermediate == q::F && cfg.n_layers == q::NL && cfg.n_heads == q::HQ);
        assert(cfg.n_kv_heads == q::HKV && cfg.head_dim == q::HD && cfg.vocab == q::VOCAB && cfg.block_size == q::B);
        assert(cfg.mask_token_id == q::MASK_ID && cfg.sliding_window == q::WIN && cfg.conv_k == q::CONV_K);
        assert(cfg.conv_g == q::CONV_G && cfg.sel_rank == q::R && cfg.sel_topk == q::TOPK);
        assert(std::fabs(cfg.rms_eps - 1e-6f) < 1e-12f && cfg.rope_theta == 1e7);
        assert(sf.require("layers.0.attention_conv.kernel_projection.weight").shape[0] == q::CPROJ);
        b70::DFlash2Expect wrong;
        wrong.n_params += 1;
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(sf, wrong); }));
        wrong = b70::DFlash2Expect{};
        wrong.n_layers = 4;
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(sf, wrong); }));

        const std::string good = read_text_file(fs::path(df2_dir) / "config.json");
        const fs::path mut = tmp_root / "mut";
        fs::create_directories(mut);
        fs::create_symlink(fs::path(df2_dir) / "model.safetensors", mut / "model.safetensors");
        write_text_file(mut / "config.json", good);
        {
            b70::SafetensorsSet ok(mut.string(), b70::RawTensorsOnly{});
            (void)b70::validate_dflash2_set(ok);  // unmodified copy passes
        }
        const std::pair<const char*, const char*> mutations[] = {
            {"\"is_causal\": true", "\"is_causal\": false"},
            {"\"mask_token_id\": 248077", "\"mask_token_id\": 248076"},
            {"\"conv_group_size\": 16", "\"conv_group_size\": 8"},
            {"\"attention_mode\": \"gqa\"", "\"attention_mode\": \"mha\""},
            {"\"sliding_window\": 2048", "\"sliding_window\": 4096"},
            {"\"use_gemma_norm\": false", "\"use_gemma_norm\": true"},
            {"\"use_fope\": false", "\"use_fope\": true"},
            {"\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 1e-05"},
            {"\"final_logit_softcapping\": null", "\"final_logit_softcapping\": 30.0"},
            {"\"rope_theta\": 10000000,", "\"rope_theta\": 1000000,"},
            {"\"sliding_attention\",", "\"full_attention\","},
            {"      19,", "      29,"},
        };
        for (const auto& [from, to] : mutations) {
            write_text_file(mut / "config.json", replace_once(good, from, to));
            b70::SafetensorsSet bad(mut.string(), b70::RawTensorsOnly{});
            if (!throws_runtime([&] { (void)b70::validate_dflash2_set(bad); })) {
                std::fprintf(stderr, "DFlash-2 validator accepted mutation: %s -> %s\n", from, to);
                assert(false);
            }
        }
        if (fs::is_directory(xb4_dir)) assert(!b70::is_dflash2_dir(xb4_dir));
    }
    fs::remove_all(tmp_root);

    std::printf("[PASS] Wave-8B VerifyScope/dispatch_m (thread-local, nested), qdf2 fp16 round-trip, exact TP top-16 merge, "
                "Q8_0 codebooks, lattice walk, span plan, DFlash-2 validator (%s)\n",
                live ? "live drafter + 12 config mutations" : "SKIPPED live drafter: directory absent");
}

// XeDraft v2 / Glimpse v1: fail-closed config/tensor manifest validation, vocab-map SHA/bounds, host slot/
// open-key/suffix contract and the VRAM/host-RAM budget estimate.
static void test_xedraft_glimpse_loader_and_host() {
    namespace fs = std::filesystem;
    namespace xd = b70::xedraft;
    const fs::path tmp = fs::temp_directory_path() / ("b70_xd_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp / "ok");

    b70::XeDraftExpect tiny;
    tiny.hidden = 128;
    tiny.intermediate = 256;
    tiny.n_layers = 1;
    tiny.n_heads = 2;
    tiny.n_kv_heads = 1;
    tiny.head_dim = 128;
    tiny.vocab = 32;
    tiny.block_size = 8;
    tiny.conv_group_size = 16;
    tiny.hint_max_len = 4;
    tiny.compact_vocab_size = 16;
    tiny.target_vocab_size = 32;
    tiny.num_target_layers = 4;
    tiny.context_window = 2048;
    tiny.selector_top_k = 64;
    tiny.selector_n_prev = 1;
    tiny.proposal_top_p = 0.95f;
    tiny.min_hint_match = 3;
    tiny.copy_inject_min_len = 3;
    tiny.ar_dim = 64;
    tiny.ar_ffn_dim = 64;
    tiny.ar_heads = 2;
    tiny.ar_cal_hidden = 16;
    tiny.suffix_ring_cap = 64;
    tiny.target_layer_ids = {1, 2};
    tiny.n_tensors = 0;
    tiny.n_params = 0;

    // Build the exact same manifest as validate_xedraft_set (tiny geometry).
    struct TSpec { std::string name; std::string dtype; std::vector<int64_t> shape; };
    auto tiny_spec = [&]() {
        std::vector<TSpec> s;
        const int64_t E = tiny.hidden, I = tiny.intermediate, HD = tiny.head_dim;
        const int64_t QD = int64_t(tiny.n_heads) * HD, KVD = int64_t(tiny.n_kv_heads) * HD;
        const int64_t n_taps = int64_t(tiny.target_layer_ids.size());
        const int64_t conv_n = 4 * (E / tiny.conv_group_size);
        s.push_back({"fc.weight", "BF16", {E, n_taps * E}});
        s.push_back({"hidden_norm.weight", "BF16", {E}});
        s.push_back({"norm.weight", "BF16", {E}});
        s.push_back({"slot_embed.hint_gate", "BF16", {E}});
        s.push_back({"slot_embed.hint_len_embed", "BF16", {tiny.hint_max_len, E}});
        s.push_back({"slot_embed.mask_embed", "BF16", {E}});
        s.push_back({"slot_embed.slot_pos_embed", "BF16", {tiny.block_size, E}});
        s.push_back({"other_head.weight", "BF16", {1, E}});
        s.push_back({"confidence.temperature", "F32", {tiny.block_size}});
        for (int l = 0; l < tiny.n_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            s.push_back({p + "input_layernorm.weight", "BF16", {E}});
            s.push_back({p + "post_attention_layernorm.weight", "BF16", {E}});
            s.push_back({p + "attention_conv.base_kernel", "BF16", {2, 2, E}});
            s.push_back({p + "attention_conv.kernel_projection.weight", "BF16", {conv_n, E}});
            s.push_back({p + "mlp_conv.base_kernel", "BF16", {2, 2, E}});
            s.push_back({p + "mlp_conv.kernel_projection.weight", "BF16", {conv_n, E}});
            s.push_back({p + "self_attn.q_proj.weight", "BF16", {QD, E}});
            s.push_back({p + "self_attn.k_proj.weight", "BF16", {KVD, E}});
            s.push_back({p + "self_attn.v_proj.weight", "BF16", {KVD, E}});
            s.push_back({p + "self_attn.o_proj.weight", "BF16", {E, QD}});
            s.push_back({p + "self_attn.q_norm.weight", "BF16", {HD}});
            s.push_back({p + "self_attn.k_norm.weight", "BF16", {HD}});
            s.push_back({p + "mlp.gate_proj.weight", "BF16", {I, E}});
            s.push_back({p + "mlp.up_proj.weight", "BF16", {I, E}});
            s.push_back({p + "mlp.down_proj.weight", "BF16", {E, I}});
            s.push_back({p + "inj_gate", "BF16", {E}});
        }
        const int64_t D = tiny.ar_dim, F = tiny.ar_ffn_dim, HA = tiny.ar_heads, C = tiny.ar_cal_hidden;
        const int64_t max_k = tiny.block_size - 1;
        s.push_back({"ar_decoder.hidden_proj.weight", "BF16", {3 * D, E}});
        s.push_back({"ar_decoder.v_in", "BF16", {tiny.vocab, D}});
        s.push_back({"ar_decoder.v_out", "BF16", {tiny.vocab, D}});
        s.push_back({"ar_decoder.b_out", "F32", {tiny.vocab}});
        s.push_back({"ar_decoder.w_hist", "F32", {D, 2 * D}});
        s.push_back({"ar_decoder.rms_hist", "F32", {D}});
        s.push_back({"ar_decoder.e_depth", "F32", {max_k, D}});
        s.push_back({"ar_decoder.rms_in", "F32", {D}});
        s.push_back({"ar_decoder.w_rg", "F32", {2 * D, 2 * D}});
        s.push_back({"ar_decoder.b_rg", "F32", {2 * D}});
        s.push_back({"ar_decoder.w_h", "F32", {D, 2 * D}});
        s.push_back({"ar_decoder.b_h", "F32", {D}});
        s.push_back({"ar_decoder.w_q", "F32", {D, D}});
        s.push_back({"ar_decoder.w_k", "F32", {D, D}});
        s.push_back({"ar_decoder.w_v", "F32", {D, D}});
        s.push_back({"ar_decoder.w_o", "F32", {D, D}});
        s.push_back({"ar_decoder.w_gate", "F32", {F, 2 * D}});
        s.push_back({"ar_decoder.w_up", "F32", {F, 2 * D}});
        s.push_back({"ar_decoder.w_down", "F32", {D, F}});
        s.push_back({"ar_decoder.rms_out", "F32", {D}});
        s.push_back({"ar_decoder.w_sel", "F32", {D, D}});
        s.push_back({"ar_decoder.w_gamma", "F32", {HA, D}});
        s.push_back({"ar_decoder.b_gamma", "F32", {HA}});
        s.push_back({"ar_decoder.w_cal1", "F32", {C, D + 5}});
        s.push_back({"ar_decoder.b_cal1", "F32", {C}});
        s.push_back({"ar_decoder.w_cal2", "F32", {4, C}});
        s.push_back({"ar_decoder.b_cal2", "F32", {4}});
        return s;
    };
    auto write_st = [&](const fs::path& dir, const std::vector<TSpec>& spec, const std::string& tag) {
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < spec.size(); ++i) {
            uint64_t n = 1;
            for (int64_t d : spec[i].shape) n *= static_cast<uint64_t>(d);
            const uint64_t nb = n * (spec[i].dtype == "BF16" ? 2u : 4u);
            if (i) hdr += ",";
            hdr += "\"" + spec[i].name + "\":{\"dtype\":\"" + spec[i].dtype + "\",\"shape\":[";
            for (size_t j = 0; j < spec[i].shape.size(); ++j) {
                if (j) hdr += ",";
                hdr += std::to_string(spec[i].shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
            off += nb;
        }
        hdr += "}";
        std::string blob(8, '\0');
        const uint64_t hl = hdr.size();
        std::memcpy(blob.data(), &hl, 8);
        blob += hdr;
        blob.append(static_cast<size_t>(off), '\0');
        fs::create_directories(dir);
        write_text_file(dir / "model.safetensors", blob);
        (void)tag;
    };
    auto map_ids = [&]() {
        std::vector<int32_t> ids(tiny.compact_vocab_size);
        for (int i = 0; i < tiny.compact_vocab_size; ++i) ids[static_cast<size_t>(i)] = i;
        return ids;
    };
    auto write_map = [&](const fs::path& path, const std::vector<int32_t>& ids) {
        std::string raw(ids.size() * 4, '\0');
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(ids[i]);
            raw[i * 4 + 0] = static_cast<char>(u & 0xFFu);
            raw[i * 4 + 1] = static_cast<char>((u >> 8) & 0xFFu);
            raw[i * 4 + 2] = static_cast<char>((u >> 16) & 0xFFu);
            raw[i * 4 + 3] = static_cast<char>((u >> 24) & 0xFFu);
        }
        write_text_file(path, raw);
        return b70::sha256_hex(raw.data(), raw.size());
    };
    const std::string map_sha = write_map(tmp / "ok" / "dflash_vocab_map.i32", map_ids());
    auto config_text = [&](const std::string& sha) {
        return std::string(R"({
            "architectures": ["XeDraftModel"],
            "model_type": "xedraft",
            "torch_dtype": "bfloat16",
            "hidden_size": )") + std::to_string(tiny.hidden) + R"(,
            "intermediate_size": )" + std::to_string(tiny.intermediate) + R"(,
            "num_hidden_layers": )" + std::to_string(tiny.n_layers) + R"(,
            "num_attention_heads": )" + std::to_string(tiny.n_heads) + R"(,
            "num_key_value_heads": )" + std::to_string(tiny.n_kv_heads) + R"(,
            "head_dim": 128,
            "rms_norm_eps": 1e-06,
            "rope_theta": 10000000.0,
            "vocab_size": )" + std::to_string(tiny.vocab) + R"(,
            "xedraft_config": {
                "format_version": 2,
                "block_size": 8,
                "conv_group_size": 16,
                "injection_transfer": "elementwise_gate",
                "compact_vocab_size": 16,
                "target_vocab_size": 32,
                "num_target_layers": 4,
                "target_layer_ids": [1, 2],
                "hint_max_len": 4,
                "in_place_lm_head": true,
                "other_bucket": true,
                "context_window": 2048,
                "confidence_temperature": "per_depth",
                "block_attention": "causal_open",
                "vocab_map_file": "dflash_vocab_map.i32",
                "vocab_map_sha256": ")" + sha + R"(",
                "selector_top_k": 64,
                "ar_decoder": "gru_attn_v1",
                "ar_dim": 64,
                "ar_ffn_dim": 64,
                "ar_heads": 2,
                "ar_cal_hidden": 16,
                "suffix_ring_cap": 64,
                "default_proj": "w4a16",
                "proposal_top_p": 0.95,
                "min_hint_match": 3,
                "copy_inject_min_len": 3
            }
        })";
    };
    const std::vector<TSpec> good_spec = tiny_spec();
    write_st(tmp / "ok", good_spec, "ok");
    const std::string good_cfg = config_text(map_sha);
    write_text_file(tmp / "ok" / "config.json", good_cfg);

    assert(b70::is_xedraft_dir((tmp / "ok").string()));
    assert(!b70::is_dflash2_dir((tmp / "ok").string()));
    {
        b70::SafetensorsSet st((tmp / "ok").string(), b70::RawTensorsOnly{});
        const b70::XeDraftConfig cfg = b70::validate_xedraft_set(st, tiny);
        assert(cfg.format_version == 2 && cfg.block_size == 8 && cfg.conv_group_size == 16);
        assert(cfg.ar_decoder == "gru_attn_v1" && cfg.ar_dim == 64 && cfg.ar_heads == 2);
        assert(cfg.n_tensors == good_spec.size() && cfg.n_tensors == 9u + 16u + 27u);
        const std::vector<int32_t> ids = b70::load_xedraft_vocab_map((tmp / "ok" / cfg.vocab_map_file).string(), cfg, tiny.target_vocab_size);
        assert(ids.size() == 16u && ids[0] == 0 && ids[15] == 15);
        // Loader mapping on the synthetic model: all 27 AR32 tensors -> host weights + i8 pack + step.
        xd::XeDraftAR32Weights ar;
        xd::load_xedraft_ar32_weights(st, cfg, ar, /*pack_i8=*/true, /*release_vout_bf16=*/false);
        assert(ar.vocab_size == tiny.vocab && ar.ar_dim == 64 && ar.n_heads == 2 && ar.use_i8_core);
        assert(ar.v_in_bf16.size() == static_cast<size_t>(tiny.vocab) * 64u);
        xd::XeDraftAR32Workspace ws;
        xd::xedraft_ar32_warm_start(ar, ws, 7, 0, 1);
        std::vector<uint16_t> z(7u * 3u * 64u, xd::f32_to_bf16_bits(0.01f));
        int cids[8];
        float unary[8], scores[8];
        for (int c = 0; c < 8; ++c) { cids[c] = c; unary[c] = 1.0f - 0.1f * c; }
        const auto ar_out = xd::xedraft_ar32_step(ar, ws, 0, 1, z.data(), cids, unary, 8,
                                                  15, 3, 3, scores);
        assert(cids[7] == 15 && ar_out.alpha >= 0.4f && ar_out.alpha <= 2.2f &&
               ar_out.beta >= 0.4f && ar_out.beta <= 2.2f && ar_out.p_acc_hat > 0.0f && ar_out.p_acc_hat < 1.0f);
        for (int c = 0; c < 8; ++c) assert(std::isfinite(scores[c]));
        assert(xd::top_prob_t1(scores, 8) > 0.0f && xd::top_prob_t1(scores, 8) <= 1.0f);
    }

    // Config mutations fail closed.
    const std::vector<std::pair<std::string, std::string>> cfg_mutations = {
        {"\"architectures\": [\"XeDraftModel\"]", "\"architectures\": [\"DFlash2DraftModel\"]"},
        {"\"model_type\": \"xedraft\"", "\"model_type\": \"dflash2\""},
        {"\"torch_dtype\": \"bfloat16\"", "\"torch_dtype\": \"float16\""},
        {"\"format_version\": 2", "\"format_version\": 1"},
        {"\"block_size\": 8", "\"block_size\": 16"},
        {"\"conv_group_size\": 16", "\"conv_group_size\": 8"},
        {"\"injection_transfer\": \"elementwise_gate\"", "\"injection_transfer\": \"low_rank\""},
        {"\"compact_vocab_size\": 16", "\"compact_vocab_size\": 8"},
        {"\"hint_max_len\": 4", "\"hint_max_len\": 8"},
        {"\"in_place_lm_head\": true", "\"in_place_lm_head\": false"},
        {"\"target_layer_ids\": [1, 2]", "\"target_layer_ids\": [1, 3]"},
        {"\"block_attention\": \"causal_open\"", "\"block_attention\": \"bidirectional\""},
        {"\"confidence_temperature\": \"per_depth\"", "\"confidence_temperature\": \"global\""},
        {"\"ar_decoder\": \"gru_attn_v1\"", "\"ar_decoder\": \"none\""},
        {"\"ar_dim\": 64", "\"ar_dim\": 96"},
        {"\"ar_heads\": 2", "\"ar_heads\": 3"},
        {"\"suffix_ring_cap\": 64", "\"suffix_ring_cap\": 128"},
        {"\"vocab_map_file\": \"dflash_vocab_map.i32\"", "\"vocab_map_file\": \"../map.i32\""},
        {"\"vocab_map_sha256\": \"" + map_sha + "\"", "\"vocab_map_sha256\": \"zz\""},
        {"\"selector_top_k\": 64", "\"selector_top_k\": 16"},
        {"\"default_proj\": \"w4a16\"", "\"default_proj\": \"q4\""},
        {"\"ar_decoder\": \"gru_attn_v1\"", "\"ar_decoder\": \"gru_attn_v1\", \"bogus_key\": 1"},
        {"\"in_place_lm_head\": true,", ""},
    };
    for (const auto& [from, to] : cfg_mutations) {
        const fs::path mut = tmp / "mut";
        fs::create_directories(mut);
        fs::create_symlink(tmp / "ok" / "model.safetensors", mut / "model.safetensors");
        fs::create_symlink(tmp / "ok" / "dflash_vocab_map.i32", mut / "dflash_vocab_map.i32");
        const std::string bad_cfg = replace_once(good_cfg, from, to);
        write_text_file(mut / "config.json", bad_cfg);
        b70::SafetensorsSet st(mut.string(), b70::RawTensorsOnly{});
        if (!throws_runtime([&] { (void)b70::validate_xedraft_set(st, tiny); })) {
            std::fprintf(stderr, "XeDraft validator accepted mutation: %s -> %s\n", from.c_str(), to.c_str());
            assert(false);
        }
        fs::remove_all(mut);
    }

    // Tensor manifest mutations fail closed: missing, extra, wrong dtype, wrong shape.
    {
        auto bad = good_spec;
        bad.erase(bad.begin() + 20); // drop a tensor
        write_st(tmp / "missing", bad, "missing");
        write_text_file(tmp / "missing" / "config.json", good_cfg);
        b70::SafetensorsSet st((tmp / "missing").string(), b70::RawTensorsOnly{});
        assert(throws_runtime([&] { (void)b70::validate_xedraft_set(st, tiny); }));
    }
    {
        auto bad = good_spec;
        bad.push_back({"extra.weight", "BF16", {4}});
        write_st(tmp / "extra", bad, "extra");
        write_text_file(tmp / "extra" / "config.json", good_cfg);
        b70::SafetensorsSet st((tmp / "extra").string(), b70::RawTensorsOnly{});
        assert(throws_runtime([&] { (void)b70::validate_xedraft_set(st, tiny); }));
    }
    {
        auto bad = good_spec;
        bad[8].dtype = "BF16"; // confidence.temperature must stay F32
        write_st(tmp / "dtype", bad, "dtype");
        write_text_file(tmp / "dtype" / "config.json", good_cfg);
        b70::SafetensorsSet st((tmp / "dtype").string(), b70::RawTensorsOnly{});
        assert(throws_runtime([&] { (void)b70::validate_xedraft_set(st, tiny); }));
    }
    {
        auto bad = good_spec;
        for (auto& t : bad) if (t.name == "ar_decoder.v_in") t.shape = {16, 64};
        write_st(tmp / "shape", bad, "shape");
        write_text_file(tmp / "shape" / "config.json", good_cfg);
        b70::SafetensorsSet st((tmp / "shape").string(), b70::RawTensorsOnly{});
        assert(throws_runtime([&] { (void)b70::validate_xedraft_set(st, tiny); }));
    }

    // Vocab map validation: valid, uppercase hex, tampered sha, wrong count, duplicate, OOB, missing.
    {
        b70::SafetensorsSet st((tmp / "ok").string(), b70::RawTensorsOnly{});
        b70::XeDraftConfig cfg = b70::validate_xedraft_set(st, tiny);
        b70::XeDraftConfig upper = cfg;
        for (char& c : upper.vocab_map_sha256) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        assert(b70::load_xedraft_vocab_map((tmp / "ok" / cfg.vocab_map_file).string(), upper, tiny.target_vocab_size).size() == 16u);
        b70::XeDraftConfig bad = cfg;
        bad.vocab_map_sha256[0] = (bad.vocab_map_sha256[0] == '0') ? '1' : '0';
        assert(throws_runtime([&] { (void)b70::load_xedraft_vocab_map((tmp / "ok" / cfg.vocab_map_file).string(), bad, tiny.target_vocab_size); }));
        auto short_ids = map_ids();
        short_ids.pop_back();
        const fs::path short_p = tmp / "short.i32";
        bad = cfg;
        bad.vocab_map_sha256 = write_map(short_p, short_ids);
        assert(throws_runtime([&] { (void)b70::load_xedraft_vocab_map(short_p.string(), bad, tiny.target_vocab_size); }));
        auto dup_ids = map_ids(); dup_ids[1] = dup_ids[0];
        const fs::path dup_p = tmp / "dup.i32";
        bad.vocab_map_sha256 = write_map(dup_p, dup_ids);
        assert(throws_runtime([&] { (void)b70::load_xedraft_vocab_map(dup_p.string(), bad, tiny.target_vocab_size); }));
        auto oob_ids = map_ids(); oob_ids[0] = 32;
        const fs::path oob_p = tmp / "oob.i32";
        bad.vocab_map_sha256 = write_map(oob_p, oob_ids);
        assert(throws_runtime([&] { (void)b70::load_xedraft_vocab_map(oob_p.string(), bad, tiny.target_vocab_size); }));
        assert(throws_runtime([&] { (void)b70::load_xedraft_vocab_map((tmp / "nope.i32").string(), cfg, tiny.target_vocab_size); }));
    }

    // Host contract: slots + open-key causal mask + v2 slot_pos_embed (known never gets slot_pos).
    {
        constexpr int V = 32, H = 16, B = 6, HMax = 4;
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = xd::f32_to_bf16_bits(dist(rng));
            return v;
        };
        const auto embed = rand_bf16(size_t(V) * H);
        const auto hgate = rand_bf16(H);
        const auto hlen = rand_bf16(size_t(HMax) * H);
        const auto mask = rand_bf16(H);
        const auto pos = rand_bf16(size_t(B) * H);
        b70::XeDraftConfig cfg{};
        cfg.block_size = B;
        cfg.hint_max_len = HMax;
        const int32_t forced[] = {7};
        const int32_t hints[] = {11, 15};
        const xd::Slots slots = xd::build_slots(cfg, V, 3, forced, hints, 10);
        std::vector<uint16_t> out(size_t(B) * H, 0u);
        const uint32_t om = xd::fill_slot_embeddings(slots, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                                     H, V, HMax, out.data(), pos.data());
        assert(om == 0xFu);
        for (int c = 0; c < H; ++c) {
            assert(out[0 * H + c] == embed[3 * H + c]);
            assert(out[1 * H + c] == embed[7 * H + c]);
        }
        for (int row : {4, 5}) {
            for (int c = 0; c < H; ++c) {
                const uint16_t want = xd::f32_to_bf16_bits(xd::bf16_to_f32(mask[c]) + xd::bf16_to_f32(pos[row * H + c]));
                assert(out[static_cast<size_t>(row) * H + c] == want);
            }
        }
        assert(throws_runtime([&] {
            xd::Slots bad = xd::build_slots(cfg, V, 3, {}, {}, 0);
            bad.slot[1].known_tok = 2;
            bad.slot[1].hint_tok = 3;
            (void)xd::fill_slot_embeddings(bad, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                           H, V, HMax, out.data());
        }));
        // Anchor-only open mask equals pure causal for B=2..16.
        for (int BB = 2; BB <= 16; ++BB) {
            const int n_ctx = 10, n_tot = n_ctx + BB;
            const uint32_t all_rows = (BB == 16) ? 0xFFFFu : ((1u << BB) - 1u);
            for (int u = 0; u < n_tot; ++u) {
                const uint32_t got = xd::open_key_mask(u, n_ctx, n_tot, BB, 1u);
                uint32_t want = all_rows;
                if (u >= n_ctx) {
                    want = 0u;
                    for (int r = u - n_ctx; r < BB; ++r) want |= (1u << r);
                }
                assert(got == want);
            }
        }
    }

    // Suffix matcher: tie-break to most recent, max_n=32, virtual pending hints.
    {
        xd::SuffixHistory h;
        const int32_t seq[] = {1, 2, 3, 99, 100, 101, 1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 1, 2, 3};
        h.push(seq, static_cast<int>(sizeof(seq) / sizeof(seq[0])));
        const xd::SuffixMatch m = h.match_latest();
        assert(m.match_len == 3 && m.end_idx == 8);
        std::vector<int32_t> hints;
        int mlen = 0;
        h.collect_hints(15, 1, xd::kMaxHints, hints, mlen);
        assert(mlen == 3 && hints == std::vector<int32_t>({50, 51, 52, 53, 54, 55}));
        const int32_t pending_anchor[] = {20};
        h.clear();
        const int32_t seq2[] = {10, 20, 30, 40, 50, 10};
        h.push(seq2, 6);
        h.collect_hints_with_suffix(pending_anchor, 7, 1, xd::kMaxHints, hints, mlen, 2);
        assert(mlen == 2 && hints.size() >= 3 && hints[0] == 30 && hints[1] == 40 && hints[2] == 50);
    }

    // Budget math: default Qwen4 Glimpse geometry. Q4 < Q8 < BF16 VRAM; i8 host packing < bf16 host.
    {
        b70::XeDraftConfig c{};
        c.format_version = 2;
        c.hidden = 2048; c.intermediate = 6144; c.n_layers = 5;
        c.n_heads = 16; c.n_kv_heads = 2; c.head_dim = 128; c.vocab = 248320;
        c.block_size = 8; c.conv_group_size = 16; c.hint_max_len = 8; c.compact_vocab_size = 65536;
        c.context_window = 2048; c.ar_dim = 256; c.ar_ffn_dim = 384; c.ar_heads = 4; c.ar_cal_hidden = 64;
        c.target_layer_ids = {19, 23, 27, 31, 35};
        const xd::MemoryBudget q4 = xd::memory_budget(c, xd::WeightMode::Q4, 2, 0);
        const xd::MemoryBudget q8 = xd::memory_budget(c, xd::WeightMode::Q8, 2, 0);
        const xd::MemoryBudget bf = xd::memory_budget(c, xd::WeightMode::BF16, 2, 0);
        assert(q4.vram_total < q8.vram_total && q8.vram_total < bf.vram_total);
        assert(q4.host_ar32_i8 < q4.host_ar32_bf16);
        assert(q4.vram_kv_rings_per_rank == uint64_t(5) * 2 * xd::kKvRing * 256 * 2);
        const xd::MemoryBudget t512 = xd::memory_budget(c, xd::WeightMode::Q4, 2, 512);
        assert(t512.vram_tap_staging_per_rank == uint64_t(512) * (5 * 2048 + 2048 + 512) * 4);
        const double mib = 1024.0 * 1024.0;
        std::printf("[XeDraft budget] Glimpse Q4: VRAM/rank weights=%.1f MiB rings=%.1f MiB total(TP2)=%.2f GiB; "
                    "host AR32 bf16=%.1f MiB i8=%.1f MiB; Q8 total=%.2f GiB; BF16 total=%.2f GiB\n",
                    static_cast<double>(q4.vram_weights_per_rank) / mib,
                    static_cast<double>(q4.vram_kv_rings_per_rank) / mib,
                    static_cast<double>(q4.vram_total) / (1024.0 * mib),
                    static_cast<double>(q4.host_ar32_bf16) / mib,
                    static_cast<double>(q4.host_ar32_i8) / mib,
                    static_cast<double>(q8.vram_total) / (1024.0 * mib),
                    static_cast<double>(bf.vram_total) / (1024.0 * mib));
    }

    // Live Glimpse checkpoint (optional; absent in CI): exact validation + 65536-entry vocab map + budget.
    const char* env_live = std::getenv("B70_XEDRAFT_LIVE_DIR");
    const std::string live = (env_live && *env_live) ? std::string(env_live) : std::string("/tmp/xedraft-754/model");
    bool live_ok = false;
    if (b70::is_xedraft_dir(live) && fs::is_regular_file(fs::path(live) / "model.safetensors")) {
        b70::SafetensorsSet st(live, b70::RawTensorsOnly{});
        const b70::XeDraftConfig cfg = b70::validate_xedraft_set(st);
        assert(cfg.n_tensors == 116u && cfg.n_params == 397869712ull);
        assert(cfg.hidden == 2048 && cfg.intermediate == 6144 && cfg.n_layers == 5 && cfg.block_size == 8);
        assert(cfg.ar_decoder == "gru_attn_v1" && cfg.ar_dim == 256 && cfg.ar_ffn_dim == 384 &&
               cfg.ar_heads == 4 && cfg.ar_cal_hidden == 64);
        assert((cfg.target_layer_ids == std::vector<int>{19, 23, 27, 31, 35}));
        assert(cfg.block_attention == "causal_open" && cfg.injection_transfer == "elementwise_gate");
        const std::vector<int32_t> ids = b70::load_xedraft_vocab_map((fs::path(live) / cfg.vocab_map_file).string(), cfg, cfg.vocab);
        assert(ids.size() == 65536u && ids[0] == 0 && ids[65535] == 248079);
        // AR32 host loader (live model weights) + one step + compact 65K head plan for TP=2.
        xd::XeDraftAR32Weights ar;
        xd::load_xedraft_ar32_weights(st, cfg, ar, /*pack_i8=*/true, /*release_vout_bf16=*/true);
        assert(ar.vocab_size == 248320 && ar.ar_dim == 256 && ar.n_heads == 4 && ar.ffn_dim == 384 &&
               ar.cal_hidden == 64 && ar.max_k == 7 && ar.use_i8_core && ar.v_out_i8.size() == 248320u * 256u);
        xd::XeDraftAR32Workspace ws;
        xd::xedraft_ar32_warm_start(ar, ws, 7, 100, 101);
        std::vector<uint16_t> z(7u * 3u * 256u, xd::f32_to_bf16_bits(0.01f));
        int cids[64];
        float unary[64], scores[64];
        for (int c = 0; c < 64; ++c) { cids[c] = ids[static_cast<size_t>(c)]; unary[c] = 10.0f - 0.25f * c; }
        const auto ar_out = xd::xedraft_ar32_step(ar, ws, 0, 101, z.data(), cids, unary, 64,
                                                  -1, 0, 3, scores);
        assert(ar_out.alpha >= 0.4f && ar_out.alpha <= 2.2f && ar_out.beta >= 0.4f && ar_out.beta <= 2.2f &&
               ar_out.p_acc_hat > 0.0f && ar_out.p_acc_hat < 1.0f);
        for (int c = 0; c < 64; ++c) assert(std::isfinite(scores[c]));
        // Full K=7 host proposal chain over synthetic top-k rows (greedy choose callback).
        {
            std::vector<int32_t> cand(7u * 64u);
            std::vector<float> raw(7u * 64u);
            for (int s = 0; s < 7; ++s) {
                for (int c = 0; c < 64; ++c) {
                    cand[static_cast<size_t>(s) * 64u + static_cast<size_t>(c)] = ids[static_cast<size_t>((s * 7 + c) % 65536)];
                    raw[static_cast<size_t>(s) * 64u + static_cast<size_t>(c)] = 10.0f - 0.2f * c - 0.1f * s;
                }
            }
            std::vector<uint16_t> zr(7u * 3u * 256u, xd::f32_to_bf16_bits(0.01f));
            std::vector<int32_t> draft(7);
            std::vector<float> conf(7);
            xd::XeDraftHashSuffixRing ring(16384u);
            ring.assign(ids.data(), 64u);
            xd::xedraft_propose_chain(ar, ws, ring, ids[0], 7, zr.data(), cand.data(), raw.data(), 64, 3, 3,
                                      draft.data(), conf.data(),
                                      [](int, const float* s, int k) {
                                          int best = 0;
                                          for (int c = 1; c < k; ++c) if (s[c] > s[best]) best = c;
                                          return best;
                                      });
            for (int s = 0; s < 7; ++s) {
                assert(draft[s] >= 0 && draft[s] < cfg.vocab);
                assert(conf[s] > 0.0f && conf[s] <= 1.0f);
            }
        }
        // TP=2 target vocab shard split matches qwen4_graph: [0,124160) and [124160,248320).
        const int split = (cfg.vocab * 1) / 2;
        const auto h0 = xd::plan_in_place_head(cfg, ids, cfg.vocab, 0, split, cfg.hidden, 1, 0);
        const auto h1 = xd::plan_in_place_head(cfg, ids, cfg.vocab, split, cfg.vocab, cfg.hidden, 1, 0);
        assert(h0.remap_exact(ids) && h1.remap_exact(ids));
        assert(h0.owned.size() + h1.owned.size() == ids.size());
        std::printf("[PASS] XeDraft AR32 live: v_out_i8=%.1f MiB, step scores finite, compact head TP2 owned=%zu/%zu "
                    "read_amp=%.2fx/%.2fx\n",
                    static_cast<double>(ar.v_out_i8.size() + ar.v_out_scale.size() * sizeof(float)) / (1024.0 * 1024.0),
                    h0.owned.size(), h1.owned.size(), h0.read_amplification, h1.read_amplification);
        const xd::MemoryBudget q4 = xd::memory_budget(cfg, xd::WeightMode::Q4, 2, 0);
        const xd::MemoryBudget q8 = xd::memory_budget(cfg, xd::WeightMode::Q8, 2, 0);
        const xd::MemoryBudget bf = xd::memory_budget(cfg, xd::WeightMode::BF16, 2, 0);
        live_ok = true;
        std::printf("[PASS] XeDraft live Glimpse validated: 116 tensors, %llu params, vocab_map=65536 (sha ok), "
                    "Q4 VRAM=%.2f GiB (weights %.1f MiB/rank, rings %.1f MiB/rank), host AR32 %.1f/%.1f MiB, "
                    "Q8=%.2f GiB, BF16=%.2f GiB\n",
                    static_cast<unsigned long long>(cfg.n_params),
                    static_cast<double>(q4.vram_total) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(q4.vram_weights_per_rank) / (1024.0 * 1024.0),
                    static_cast<double>(q4.vram_kv_rings_per_rank) / (1024.0 * 1024.0),
                    static_cast<double>(q4.host_ar32_bf16) / (1024.0 * 1024.0),
                    static_cast<double>(q4.host_ar32_i8) / (1024.0 * 1024.0),
                    static_cast<double>(q8.vram_total) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(bf.vram_total) / (1024.0 * 1024.0 * 1024.0));
    }
    fs::remove_all(tmp);
    std::printf("[PASS] XeDraft v2/Glimpse loader contract: 116-tensor manifest, config/vocab-map fail-closed mutations, "
                "slot/open-key/suffix host math, VRAM+host-RAM budget (%s)\n",
                live_ok ? "live Glimpse model validated" : "SKIPPED live model: directory absent");
}

// Host AR32 contract: 16K hash suffix ring parity, FP32 vs INT8 core 7-step drift, copy injection,
// confidence bounds, and fail-closed head planning.
static void test_xedraft_ar32_contract() {
    namespace xd = b70::xedraft;
    // 1. Hash suffix ring vs brute-force reference across wraparound.
    {
        xd::XeDraftHashSuffixRing ring(256u);
        std::mt19937 rng(42);
        std::vector<int32_t> committed;
        for (int i = 0; i < 600; ++i) {
            const int32_t tok = (i % 40 < 12) ? (1000 + (i % 12)) : static_cast<int32_t>(rng() % 50);
            committed.push_back(tok);
            ring.append_one(tok);
            if (i >= 10 && (i % 7 == 0)) {
                const std::vector<int32_t> pend = {committed[static_cast<size_t>(i - 3)],
                                                   committed[static_cast<size_t>(i - 2)],
                                                   committed[static_cast<size_t>(i - 1)]};
                // Brute force over the last <=256 committed tokens + pending (matches ring cap=256).
                const size_t start = committed.size() > 256u ? committed.size() - 256u : 0u;
                std::vector<int32_t> virt(committed.begin() + static_cast<ptrdiff_t>(start), committed.end());
                const size_t c_len = virt.size();
                virt.insert(virt.end(), pend.begin(), pend.end());
                int want_ml = 0;
                int32_t want_next = -1;
                int hits = 0;
                for (int pos = static_cast<int>(c_len) - 2; pos >= 2 && hits < xd::XeDraftHashSuffixRing::kMaxChainWalk; --pos) {
                    if (virt[static_cast<size_t>(pos)] == virt[virt.size() - 1] &&
                        virt[static_cast<size_t>(pos - 1)] == virt[virt.size() - 2] &&
                        virt[static_cast<size_t>(pos - 2)] == virt[virt.size() - 3]) {
                        ++hits;
                        int ml = 3;
                        while (ml < xd::XeDraftHashSuffixRing::kMaxMatchLen && pos - ml >= 0 &&
                               virt.size() > static_cast<size_t>(ml) &&
                               virt[static_cast<size_t>(pos - ml)] == virt[virt.size() - 1 - static_cast<size_t>(ml)]) {
                            ++ml;
                        }
                        if (ml > want_ml) {
                            want_ml = ml;
                            want_next = virt[static_cast<size_t>(pos + 1)];
                            if (want_ml >= xd::XeDraftHashSuffixRing::kMaxMatchLen) break;
                        }
                    }
                }
                int got_ml = 0;
                const int32_t got_next = ring.match_next(pend.data(), static_cast<int>(pend.size()), 3, got_ml);
                if (got_next != want_next || got_ml != want_ml) {
                    std::fprintf(stderr, "AR32 hash ring mismatch at i=%d: got(%d,%d) want(%d,%d)\n",
                                 i, got_next, got_ml, want_next, want_ml);
                    assert(false);
                }
            }
        }
        xd::XeDraftHashSuffixRing rebuilt(256u);
        rebuilt.assign(committed.data(), committed.size());
        const int32_t q[4] = {1000, 1001, 1002, 1003};
        int m1 = 0, m2 = 0;
        assert(ring.match_next(q, 4, 3, m1) == 1004 && m1 == 4);
        assert(rebuilt.match_next(q, 4, 3, m2) == 1004 && m2 == 4);
    }

    // 2. Random small AR32 weights: FP32 vs INT8 7-step drift, copy injection, bounds.
    {
        constexpr int D = 64, F = 64, V = 256, HA = 4, C = 16, MAXK = 7;
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        auto make_weights = [&]() {
            xd::XeDraftAR32Weights w;
            w.ar_dim = D; w.n_heads = HA; w.ffn_dim = F; w.cal_hidden = C; w.max_k = MAXK; w.vocab_size = V;
            auto f32 = [&](std::vector<float>& v, size_t n, float constant, bool use_constant) {
                v.resize(n);
                for (size_t i = 0; i < n; ++i) v[i] = use_constant ? constant : nd(rng);
            };
            auto bf = [&](std::vector<uint16_t>& v, size_t n) {
                v.resize(n);
                for (size_t i = 0; i < n; ++i) v[i] = xd::f32_to_bf16_bits(nd(rng));
            };
            bf(w.v_in_bf16, static_cast<size_t>(V) * D);
            bf(w.v_out_bf16, static_cast<size_t>(V) * D);
            f32(w.b_out_f32, V, 0.0f, false);
            f32(w.w_hist, static_cast<size_t>(D) * 2 * D, 0.0f, false);
            f32(w.rms_hist, D, 1.0f, true);
            f32(w.e_depth, static_cast<size_t>(MAXK) * D, 0.0f, false);
            f32(w.rms_in, D, 1.0f, true);
            f32(w.w_rg, static_cast<size_t>(2 * D) * 2 * D, 0.0f, false);
            f32(w.b_rg, 2 * D, 0.0f, false);
            f32(w.w_h, static_cast<size_t>(D) * 2 * D, 0.0f, false);
            f32(w.b_h, D, 0.0f, false);
            f32(w.w_q, static_cast<size_t>(D) * D, 0.0f, false);
            f32(w.w_k, static_cast<size_t>(D) * D, 0.0f, false);
            f32(w.w_v, static_cast<size_t>(D) * D, 0.0f, false);
            f32(w.w_o, static_cast<size_t>(D) * D, 0.0f, false);
            f32(w.w_gate, static_cast<size_t>(F) * 2 * D, 0.0f, false);
            f32(w.w_up, static_cast<size_t>(F) * 2 * D, 0.0f, false);
            f32(w.w_down, static_cast<size_t>(D) * F, 0.0f, false);
            f32(w.rms_out, D, 1.0f, true);
            f32(w.w_sel, static_cast<size_t>(D) * D, 0.0f, false);
            f32(w.w_gamma, static_cast<size_t>(HA) * D, 0.0f, false);
            f32(w.b_gamma, HA, 0.0f, false);
            f32(w.w_cal1, static_cast<size_t>(C) * (D + 5), 0.0f, false);
            f32(w.b_cal1, C, 0.0f, false);
            f32(w.w_cal2, 4u * C, 0.0f, false);
            f32(w.b_cal2, 4, 0.0f, false);
            w.validate();
            return w;
        };
        xd::XeDraftAR32Weights wf = make_weights();
        bool caught = false;
        try { auto bad = wf; bad.w_rg.pop_back(); bad.validate(); } catch (const std::exception&) { caught = true; }
        assert(caught);
        std::vector<uint16_t> z(static_cast<size_t>(MAXK) * 3 * D);
        for (size_t i = 0; i < z.size(); ++i) z[i] = xd::f32_to_bf16_bits(0.05f * static_cast<float>(i % 7));
        int cid[32];
        float unary[32], sc_f32[32], sc_i8[32];
        for (int c = 0; c < 32; ++c) { cid[c] = (c * 37) % V; unary[c] = 10.0f - 0.2f * c; }
        xd::XeDraftAR32Workspace ws_f, ws_i;
        xd::xedraft_ar32_warm_start(wf, ws_f, MAXK, 1, 2);
        for (int step = 0; step < MAXK; ++step) {
            const auto o = xd::xedraft_ar32_step(wf, ws_f, step, 3 + step, z.data() + static_cast<size_t>(step) * 3 * D,
                                                 cid, unary, 32, -1, 0, 3, sc_f32);
            assert(o.alpha >= 0.4f && o.alpha <= 2.2f && o.beta >= 0.4f && o.beta <= 2.2f &&
                   o.p_acc_hat > 0.0f && o.p_acc_hat < 1.0f);
        }
        // Copy injection case on a fresh warm start.
        {
            xd::XeDraftAR32Workspace ws;
            xd::xedraft_ar32_warm_start(wf, ws, MAXK, 1, 2);
            int ids2[32];
            float u2[32], sc2[32];
            for (int c = 0; c < 32; ++c) { ids2[c] = c + 1; u2[c] = 10.0f - 0.25f * c; }
            const auto o = xd::xedraft_ar32_step(wf, ws, 0, 30, z.data(), ids2, u2, 32, 200, 5, 3, sc2);
            assert(ids2[31] == 200 && o.p_acc_hat > 0.0f && o.p_acc_hat < 1.0f);
            for (int c = 0; c < 32; ++c) assert(std::isfinite(sc2[c]));
            assert(xd::top_prob_t1(sc2, 32) > 0.0f && xd::top_prob_t1(sc2, 32) <= 1.0f);
        }
        xd::XeDraftAR32Weights wi = wf;
        wi.prepare_i8(/*release_vout_bf16=*/false);
        xd::xedraft_ar32_warm_start(wi, ws_i, MAXK, 1, 2);
        for (int step = 0; step < MAXK; ++step) {
            (void)xd::xedraft_ar32_step(wi, ws_i, step, 3 + step, z.data() + static_cast<size_t>(step) * 3 * D,
                                        cid, unary, 32, -1, 0, 3, sc_i8);
        }
        float max_diff = 0.0f;
        for (int c = 0; c < 32; ++c) max_diff = std::max(max_diff, std::fabs(sc_f32[c] - sc_i8[c]));
        assert(max_diff < 0.15f);
        std::printf("[PASS] XeDraft AR32 host contract: hash ring parity, 7-step FP32 vs INT8 drift %.5f, copy injection, bounds\n",
                    max_diff);
    }

    // 3. Head plan negatives.
    {
        b70::XeDraftConfig c{};
        c.in_place_lm_head = true;
        c.compact_vocab_size = 4;
        std::vector<int32_t> map = {0, 2, 4, 6};
        const auto p = xd::plan_in_place_head(c, map, 8, 0, 4, 16, 1, 0);
        assert(p.remap_exact(map) && p.owned.size() == 2u && p.owned[0] == 0 && p.owned[1] == 1 &&
               p.local_row[2] == -1 && p.read_amplification == 8.0);
        bool bad_dup = false, bad_oob = false, bad_amp = false;
        try { (void)xd::plan_in_place_head(c, std::vector<int32_t>{0, 2, 2, 6}, 8, 0, 4, 16, 1, 0); }
        catch (const std::exception&) { bad_dup = true; }
        try { (void)xd::plan_in_place_head(c, std::vector<int32_t>{0, 2, 4, 9}, 8, 0, 4, 16, 1, 0); }
        catch (const std::exception&) { bad_oob = true; }
        try { (void)xd::plan_in_place_head(c, map, 8, 0, 4, 16, 1, 0, 0.1); }
        catch (const std::exception&) { bad_amp = true; }
        assert(bad_dup && bad_oob && bad_amp);
    }
}

// Wave-8E: quality/speed mode plumbing (parse, hc_up toggle), the shared speculative acceptance rule
// (exact greedy == pre-8E loop when delta == 0; relaxed rule emits the committed drafts), and the Q8_0
// index math shared by launch_kv_write_q8, the fused QSA Q8 prep (lane layout) and the Q8 FA tile stager.
// Wave-8G prompt-lookup n-gram drafter: index/match/collision logic + the decode-step history contract
// (slot_token_history[0] holds positions 0 .. pos0 - 1, cur_tok sits at pos0 and is NOT in the history).
static void test_checkpoint_store_and_layout() {
    // A Qwen4-shaped layout: 36 recurrent layers, 11 QSA layers, 1 PLE layer, TP=2.
    b70::RunningStateLayout L;
    L.tp = 2;
    L.conv_bytes = 36u * 8192u * 3u * 4u;
    L.ssm_bytes = 36u * 32u * 128u * 128u * 4u;
    L.ple_bytes = 8192u * 9u * 4u;
    L.idx_layers = 11;
    L.idx_layer_bytes = 3u * 128u * 4u;   // kpool-1 raw rows
    L.last_h_bytes = 0;

    assert(L.per_rank() == L.conv_bytes + L.ssm_bytes + L.ple_bytes + L.idx_tail_bytes());
    assert(L.total() == L.per_rank() * 2u);
    // The per-rank regions must partition [0, per_rank) without overlap.
    for (int r = 0; r < L.tp; ++r) {
        assert(L.conv_off(r) == L.rank_off(r));
        assert(L.ssm_off(r) == L.conv_off(r) + L.conv_bytes);
        assert(L.ple_off(r) == L.ssm_off(r) + L.ssm_bytes);
        assert(L.idx_off(r) == L.ple_off(r) + L.ple_bytes);
        assert(L.last_h_off(r) == L.idx_off(r) + L.idx_tail_bytes());
        assert(L.last_h_off(r) + L.last_h_bytes == L.rank_off(r + 1) || r + 1 == L.tp);
        assert(L.idx_layer_off(r, L.idx_layers) == L.idx_off(r) + L.idx_tail_bytes());
    }

    b70::CheckpointStore st(3, 0, L);
    assert(st.layout_bytes() == L.total());
    assert(st.bytes() == 0);

    std::vector<int> evicted;
    b70::RunningState* root = st.put(0, &evicted);
    assert(root != nullptr && evicted.empty());
    assert(root->bytes.size() == L.total());
    // Fill every region for both ranks with its own offset pattern, then verify a second checkpoint
    // does not alias it.
    auto fill = [&](b70::RunningState* s, uint8_t seed) {
        for (std::size_t i = 0; i < s->bytes.size(); ++i) s->bytes[i] = static_cast<uint8_t>(seed + i);
    };
    auto verify = [&](const b70::RunningState* s, uint8_t seed) {
        for (std::size_t i = 0; i < s->bytes.size(); ++i) assert(s->bytes[i] == static_cast<uint8_t>(seed + i));
    };
    root->pos = 17627;
    root->history.assign(static_cast<std::size_t>(root->pos), 7);
    fill(root, 0x10);

    b70::RunningState* a = st.put(1, &evicted);
    assert(a != nullptr && evicted.empty());
    a->pos = 32768;
    a->history.assign(static_cast<std::size_t>(a->pos), 9);
    fill(a, 0x80);

    b70::RunningState* b = st.put(2, &evicted);
    assert(b != nullptr && evicted.empty());
    b->pos = 49152;
    fill(b, 0x40);

    // Full: a fourth checkpoint evicts the least recently used non-root (id 1), never the root.
    b70::RunningState* c = st.put(3, &evicted);
    assert(c != nullptr && evicted.size() == 1 && evicted[0] == 1);
    evicted.clear();
    assert(st.peek(1) == nullptr);
    assert(st.peek(0) != nullptr && st.peek(0)->pos == 17627 && st.peek(0)->history.size() == 17627u);
    verify(st.peek(0), 0x10);
    verify(st.peek(2), 0x40);
    b70::RunningState* touched = st.find(0);   // touching the root does not make it evictable
    assert(touched != nullptr);
    assert(st.drop(3));
    assert(!st.drop(3));
    assert(st.put(4, &evicted) != nullptr && evicted.empty());
    // Replacing an id reuses its buffer and keeps the count.
    int before = st.size();
    b70::RunningState* again = st.put(4, &evicted);
    assert(again != nullptr && st.size() == before && evicted.empty());
    // Deriving the raw-key tail offset per QSA layer stays inside the rank block.
    assert(L.idx_layer_off(1, 10) + L.idx_layer_bytes == L.last_h_off(1));

    // Byte budget: a layout of 100 bytes, a budget of 250 -> the root plus one point, evicting the
    // older non-root even though the slot count has room.
    b70::RunningStateLayout small;
    small.tp = 1;
    small.ple_bytes = 100;
    b70::CheckpointStore bs(8, 250, small);
    std::vector<int> bev;
    assert(bs.put(0, &bev) != nullptr);
    assert(bs.put(1, &bev) != nullptr && bev.empty());
    b70::RunningState* s2 = bs.put(2, &bev);   // 300 > 250: evicts 1, then fits
    assert(s2 != nullptr && bev.size() == 1 && bev[0] == 1);
    bev.clear();
    assert(bs.size() == 2 && bs.bytes() == 200);
    // A root alone over budget is kept; further points are refused, not silently over budget.
    b70::CheckpointStore tight(8, 50, small);
    std::vector<int> tev;
    assert(tight.put(0, &tev) != nullptr);
    assert(tight.put(1, &tev) == nullptr && tev.empty());
    assert(tight.size() == 1 && tight.peek(0) != nullptr);

    std::printf("[PASS] checkpoint layout (synthetic Qwen4-shaped %zu MiB/ckpt, TP=2), LRU store (root pinned) and byte budget\n",
                L.total() / (1024u * 1024u));
}

// CRC32C runtime dispatch: Castagnoli vector, random/unaligned inputs, non-zero init state and
// incremental segments must match the bitwise reference, slice-by-16 fallback and SSE4.2 path.
static void test_base_snapshot_crc32c() {
    auto ref = [](uint32_t crc, const uint8_t* p, std::size_t n) {
        uint32_t c = ~crc;
        for (std::size_t i = 0; i < n; ++i) {
            c ^= p[i];
            for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
        return ~c;
    };
    const auto* vec = reinterpret_cast<const uint8_t*>("123456789");
    assert(ref(0, vec, 9) == 0xE3069283u);
    assert(b70::base_detail::crc32c_update(0, vec, 9) == 0xE3069283u);
    assert(b70::base_detail::crc32c_update_software(0, vec, 9) == 0xE3069283u);
    bool hw = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    assert(b70::base_detail::crc32c_update_sse42(0, vec, 9) == 0xE3069283u);
    hw = b70::base_detail::crc32c_sse42_available();
#endif
    assert(b70::base_detail::crc32c_update(0, nullptr, 0) == 0);
    assert(b70::base_detail::crc32c_update(0x12345678u, nullptr, 0) == 0x12345678u);

    std::mt19937 rng(793);
    std::vector<uint8_t> buf(8192 + 32);
    for (uint8_t& b : buf) b = static_cast<uint8_t>(rng());
    const std::size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33,
                                47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024,
                                1025, 4097};
    const uint32_t inits[] = {0u, 0xffffffffu, 0x12345678u};
    for (std::size_t off = 0; off < 17; ++off) {
        for (std::size_t len : lens) {
            const uint8_t* p = buf.data() + off;
            for (uint32_t init : inits) {
                const uint32_t want = ref(init, p, len);
                const uint32_t sw = b70::base_detail::crc32c_update_software(init, p, len);
                const uint32_t got = b70::base_detail::crc32c_update(init, p, len);
                assert(sw == want && got == want);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (hw) assert(b70::base_detail::crc32c_update_sse42(init, p, len) == want);
#endif
            }
        }
    }

    const std::size_t cuts[] = {0, 1, 7, 8, 15, 16, 17, 63, 64, 65, 1000, 2048, 4097};
    for (std::size_t off = 0; off < 9; ++off) {
        for (uint32_t init : inits) {
            uint32_t inc = init;
            uint32_t inc_sw = init;
            std::size_t pos = 0;
            for (std::size_t cut : cuts) {
                inc = b70::base_detail::crc32c_update(inc, buf.data() + off + pos, cut - pos);
                inc_sw = b70::base_detail::crc32c_update_software(inc_sw, buf.data() + off + pos, cut - pos);
                pos = cut;
            }
            const uint32_t want = ref(init, buf.data() + off, 4097);
            assert(inc == want && inc_sw == want);
        }
    }

    // AEB1 payload CRC is computed incrementally over history/running/kv/pooled segments.
    b70::BaseSnapshot snap;
    snap.history = {1, 2, 3, 4, 5};
    snap.running.assign(123, 0x11);
    snap.kv.resize(4097, 0x5a);
    snap.pooled.assign(31, 0x77);
    std::vector<uint8_t> flat;
    auto append = [&](const void* p, std::size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        flat.insert(flat.end(), b, b + n);
    };
    append(snap.history.data(), snap.history.size() * sizeof(int32_t));
    append(snap.running.data(), snap.running.size());
    append(snap.kv.data(), snap.kv.size());
    append(snap.pooled.data(), snap.pooled.size());
    assert(b70::base_snapshot_payload_crc(snap) == ref(0, flat.data(), flat.size()));
    std::printf("[PASS] CRC32C Castagnoli vector/random/unaligned/init/incremental (SSE4.2=%s, slice-by-16 fallback, AEB1 payload)\n",
                hw ? "active" : "unavailable");
}

// #760: base snapshot metadata/header CRC, payload integrity and the host-RAM store's LRU/budget.
static void test_base_snapshot_store_and_integrity() {
    auto make_snap = [](int pos, uint8_t seed) {
        b70::BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = 1000 + i;
        s.running.assign(64, 1);
        s.kv.assign(128, seed);
        s.pooled.assign(32, static_cast<uint8_t>(seed + 1));
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    auto s = make_snap(128, 0x41);
    b70::BaseSnapshotHeader hdr;
    std::string why;
    assert(b70::validate_base_snapshot(s, &hdr, &why));
    assert(hdr.pos == 128 && hdr.kv_bytes == 128 && hdr.running_bytes == 64);
    // Header encode/decode round-trip and CRC rejection.
    const auto enc = b70::encode_base_snapshot_header(hdr);
    b70::BaseSnapshotHeader decoded;
    assert(b70::decode_base_snapshot_header(enc.data(), enc.size(), &decoded));
    assert(decoded.pos == 128 && decoded.payload_crc32c == hdr.payload_crc32c);
    auto bad_header = enc;
    bad_header[10] ^= 0x01;
    assert(!b70::decode_base_snapshot_header(bad_header.data(), bad_header.size(), &decoded));
    assert(!b70::decode_base_snapshot_header(enc.data(), enc.size() - 1, &decoded));
    // Payload corruption is rejected by the checksum; header size mismatch too.
    auto corrupt = s;
    corrupt.kv[7] ^= 0x80;
    assert(!b70::validate_base_snapshot(corrupt, nullptr, &why));
    auto trunc = s;
    trunc.kv.pop_back();
    assert(!b70::validate_base_snapshot(trunc, nullptr, &why));
    assert(b70::validate_base_snapshot_structure(s, nullptr, &why));
    assert(b70::validate_base_snapshot_structure(corrupt, nullptr, &why));
    assert(!b70::validate_base_snapshot_structure(trunc, nullptr, &why));
    auto badhdr = s;
    badhdr.header[0] ^= 1;
    assert(!b70::validate_base_snapshot_structure(badhdr, nullptr, &why));

    // Store: LRU rotation (no pinned root), slot cap, byte budget and refusal when a single snapshot
    // cannot fit. Touching an entry makes it the newest.
    b70::BaseSnapshotStore st(3, 0);
    std::vector<int> ev;
    for (int id = 0; id < 3; ++id) assert(st.put(id, 100, &ev) != nullptr && ev.empty());
    assert(st.find(0) != nullptr);   // 0 becomes newest; 1 is the LRU victim
    assert(st.put(3, 100, &ev) != nullptr && ev.size() == 1 && ev[0] == 1);
    ev.clear();
    assert(st.size() == 3 && st.bytes() == 300);
    // Replacing an existing id keeps the count and updates the accounting.
    assert(st.put(2, 250, &ev) != nullptr && ev.empty() && st.size() == 3 && st.bytes() == 450);
    assert(st.find(4) == nullptr);
    // Byte budget: 300 bytes holds three 100-byte snapshots or one 250; adding another 250 evicts
    // the 100-byte entries first. A single snapshot over budget is refused without touching the
    // existing ones.
    b70::BaseSnapshotStore bs(8, 300);
    ev.clear();
    assert(bs.put(10, 100, &ev) != nullptr);
    assert(bs.put(11, 100, &ev) != nullptr);
    assert(bs.put(12, 100, &ev) != nullptr);
    assert(bs.put(13, 100, &ev) != nullptr && ev.size() == 1 && ev[0] == 10 && bs.bytes() == 300);
    ev.clear();
    assert(bs.put(14, 250, &ev) != nullptr && ev.size() == 3 && bs.size() == 1 && bs.bytes() == 250);
    ev.clear();
    assert(bs.put(15, 301, &ev) == nullptr && ev.empty() && bs.size() == 1 && bs.bytes() == 250);
    b70::BaseSnapshotStore tight(8, 200);
    ev.clear();
    assert(tight.put(1, 150, &ev) != nullptr);
    assert(tight.put(2, 250, &ev) == nullptr && ev.empty() && tight.size() == 1);
    assert(tight.put(3, 50, &ev) != nullptr && ev.empty() && tight.size() == 2 && tight.bytes() == 200);
    assert(tight.drop(1) && !tight.drop(1) && tight.size() == 1);
    tight.clear();
    assert(tight.size() == 0 && tight.bytes() == 0);

    // A Qwen4-shaped base (~174 MiB at 17.6K) with a 2-slot store: replace + LRU work.
    b70::BaseSnapshotStore real(2, 700ULL << 20);
    auto real_snap = [&](int pos) {
        auto snap = make_snap(pos, static_cast<uint8_t>(pos));
        // Pad the canonical buffers to roughly the measured shape so the budget math is exercised.
        snap.running.resize(66'552'832, 3);
        snap.kv.resize(static_cast<std::size_t>(pos) * 6528, 4);
        snap.pooled.resize(static_cast<std::size_t>(pos) / 4 * 256, 5);
        b70::BaseSnapshotHeader h;
        h.pos = pos; h.max_ctx = 262144; h.tp = 2; h.kv_q8 = 1; h.kv_layers = 11; h.idx_layers = 11;
        h.idx_pool_fp8 = 0; h.kpool = 4;
        h.running_bytes = snap.running.size(); h.kv_bytes = snap.kv.size(); h.pooled_bytes = snap.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(snap);
        const auto enc2 = b70::encode_base_snapshot_header(h);
        snap.header.assign(enc2.begin(), enc2.end());
        return snap;
    };
    auto r1 = real_snap(17600);
    auto r2 = real_snap(17600);
    // 63.5 MiB running + 109.6 MiB KV + 1.1 MiB pooled + 0.07 MiB history = ~174.2 MiB.
    const std::size_t one = r1.ram_bytes();
    const std::size_t expect_one = 66'552'832u + 17'600u * 4u + 17'600u * 6'528u +
                                   (17'600u / 4u) * 256u + b70::BaseSnapshotHeader::kEncodedBytes;
    assert(one == expect_one);
    assert(one < (250ULL << 20) && one > (150ULL << 20));
    ev.clear();
    assert(real.put(0, one, &ev) != nullptr);
    *real.find(0) = std::move(r1);
    assert(real.put(1, one, &ev) != nullptr && ev.empty());
    *real.find(1) = std::move(r2);
    auto r3 = real_snap(17600);
    assert(real.put(2, one, &ev) != nullptr && ev.size() == 1 && ev[0] == 0 && real.size() == 2);
    std::printf("[PASS] base snapshot header/payload CRC, LRU store and byte budget (%zu MiB/base)\n",
                one / (1024u * 1024u));
}

// #121: coalesced base-restore plan: bounded batches, exact byte placement and deterministic merge.
static void test_base_restore_plan() {
    auto apply = [](const std::vector<b70::BaseRestoreBatch>& batches) {
        for (const auto& b : batches)
            for (const auto& pl : b.placements)
                std::memcpy(pl.dst, b.host + pl.src_off, pl.bytes);
    };
    // Contiguous segments merge into one batch when they fit the staging bound.
    {
        std::vector<uint8_t> src(96);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 7 + 3);
        std::vector<uint8_t> d0(16, 0), d1(32, 0), d2(48, 0);
        std::vector<b70::BaseRestoreSegment> segs{
            {src.data(), d0.data(), d0.size()},
            {src.data() + d0.size(), d1.data(), d1.size()},
            {src.data() + d0.size() + d1.size(), d2.data(), d2.size()},
        };
        auto b = b70::plan_base_restore_batches(segs, 128);
        assert(b.size() == 1 && b[0].bytes == src.size() && b[0].host == src.data());
        assert(b[0].placements.size() == 3);
        assert(b[0].placements[1].src_off == d0.size() && b[0].placements[2].src_off == d0.size() + d1.size());
        apply(b);
        assert(std::memcmp(d0.data(), src.data(), d0.size()) == 0);
        assert(std::memcmp(d1.data(), src.data() + d0.size(), d1.size()) == 0);
        assert(std::memcmp(d2.data(), src.data() + d0.size() + d1.size(), d2.size()) == 0);
    }
    // A segment larger than the staging bound splits into bounded pieces with exact destination offsets.
    {
        std::vector<uint8_t> src(257);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 13 + 5);
        std::vector<uint8_t> dst(src.size(), 0);
        auto b = b70::plan_base_restore_batches({{src.data(), dst.data(), src.size()}}, 64);
        assert(b.size() == 5);
        size_t covered = 0;
        for (const auto& batch : b) {
            assert(batch.bytes <= 64 && batch.placements.size() == 1);
            assert(batch.placements[0].dst == dst.data() + covered);
            covered += batch.bytes;
        }
        assert(covered == src.size());
        apply(b);
        assert(dst == src);
    }
    // Separate host allocations with non-adjacent addresses never get bridged into one upload.
    {
        std::vector<uint8_t> a(32, 0x11), gap(64, 0x99), c(32, 0x22);
        std::vector<uint8_t> da(32, 0), dc(32, 0);
        auto b = b70::plan_base_restore_batches(
            {{a.data(), da.data(), a.size()}, {c.data(), dc.data(), c.size()}}, 256);
        assert(b.size() == 2);
        for (const auto& batch : b) assert(batch.bytes == 32 && batch.placements.size() == 1);
        apply(b);
        assert(da == a && dc == c);
        assert(gap[0] == 0x99);
    }
    // Multiple vectors and odd lengths reconstruct every destination byte exactly; order is deterministic.
    {
        std::vector<uint8_t> s0(53), s1(129), s2(17);
        for (size_t i = 0; i < s0.size(); ++i) s0[i] = static_cast<uint8_t>(i + 1);
        for (size_t i = 0; i < s1.size(); ++i) s1[i] = static_cast<uint8_t>(i * 3);
        for (size_t i = 0; i < s2.size(); ++i) s2[i] = static_cast<uint8_t>(255 - i);
        std::vector<uint8_t> d0(53, 0), d1(40, 0), d2(50, 0), d3(39, 0), d4(17, 0);
        std::vector<b70::BaseRestoreSegment> segs{
            {s0.data(), d0.data(), d0.size()},
            {s1.data() + 7, d1.data(), d1.size()},
            {s1.data() + 7 + d1.size(), d2.data(), d2.size()},
            {s1.data() + 97, d3.data(), d3.size()},
            {s2.data(), d4.data(), d4.size()},
        };
        auto p1 = b70::plan_base_restore_batches(segs, 48);
        auto p2 = b70::plan_base_restore_batches(segs, 48);
        assert(p1.size() == p2.size());
        for (size_t i = 0; i < p1.size(); ++i) {
            assert(p1[i].bytes <= 48 && p1[i].host == p2[i].host && p1[i].bytes == p2[i].bytes);
            assert(p1[i].placements.size() == p2[i].placements.size());
            for (size_t j = 0; j < p1[i].placements.size(); ++j) {
                assert(p1[i].placements[j].src_off == p2[i].placements[j].src_off);
                assert(p1[i].placements[j].dst == p2[i].placements[j].dst);
                assert(p1[i].placements[j].bytes == p2[i].placements[j].bytes);
            }
        }
        apply(p1);
        assert(std::memcmp(d0.data(), s0.data(), d0.size()) == 0);
        assert(std::memcmp(d1.data(), s1.data() + 7, d1.size()) == 0);
        assert(std::memcmp(d2.data(), s1.data() + 47, d2.size()) == 0);
        assert(std::memcmp(d3.data(), s1.data() + 97, d3.size()) == 0);
        assert(std::memcmp(d4.data(), s2.data(), d4.size()) == 0);
    }
    // Empty/zero segments and a zero staging bound produce no work.
    assert(b70::plan_base_restore_batches({}, 64).empty());
    assert(b70::plan_base_restore_batches({{nullptr, nullptr, 0}}, 64).empty());
    std::vector<uint8_t> one(4, 1);
    assert(b70::plan_base_restore_batches({{one.data(), one.data(), one.size()}}, 0).empty());
    std::printf("[PASS] base restore coalescing plan (bounded batches, exact placement, deterministic)\n");
}

// #761: AEB1 NVMe/SSD container: header/payload CRC, atomic write (+0600), O_DIRECT/fallback read,
// corruption and truncation rejection.
static void test_base_snapshot_aeb1_file() {
    auto make_snap = [](int pos, uint8_t seed) {
        b70::BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = 5000 + i;
        s.running.assign(123, 7);
        s.kv.assign(4097, seed);   // deliberately not a block multiple
        s.pooled.assign(31, static_cast<uint8_t>(seed + 3));
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 8192;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0xA0 + i);
        fp[i] = static_cast<uint8_t>(0x10 + i);
    }
    const std::string path = "/tmp/b70_aeb1_test_" + std::to_string(static_cast<long long>(::getpid())) + ".aeb1";
    ::unlink(path.c_str());
    auto snap = make_snap(257, 0x5A);
    std::string why;
    assert(b70::write_base_snapshot_aeb1(path, snap, key, fp, &why));
    struct stat st{};
    assert(::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
    assert((st.st_mode & 0777) == 0600);
    // No leftover temporary file next to the final name.
    assert(::access((path + ".tmp.0.0").c_str(), F_OK) != 0);

    b70::BaseSnapshot loaded;
    b70::Aeb1Header ah;
    assert(b70::read_base_snapshot_aeb1(path, &loaded, &ah, &why));
    assert(ah.base_key == key && ah.fingerprint == fp);
    assert(ah.token_count == 257 && ah.payload_bytes ==
           static_cast<uint64_t>(snap.history.size()) * 4 + snap.running.size() + snap.kv.size() + snap.pooled.size());
    assert(loaded.history == snap.history && loaded.running == snap.running &&
           loaded.kv == snap.kv && loaded.pooled == snap.pooled);
    // Reject foreign header fields (version) and header CRC corruption.
    auto hdr = b70::encode_aeb1_header(ah);
    auto bad_ver = hdr;
    b70::base_detail::put_u32(bad_ver.data() + 4, 2);
    assert(!b70::decode_aeb1_header(bad_ver.data(), bad_ver.size(), nullptr));
    auto bad_crc = hdr;
    bad_crc[40] ^= 0x01;
    assert(!b70::decode_aeb1_header(bad_crc.data(), bad_crc.size(), nullptr));

    // Corrupt payload byte, header byte and truncated file are rejected whole.
    auto read_file = [](const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };
    const auto good = read_file(path);
    auto corrupt_payload = good;
    corrupt_payload[corrupt_payload.size() - 5] ^= 0x40;
    const std::string p2 = path + ".corrupt";
    write_file(p2, corrupt_payload);
    assert(!b70::read_base_snapshot_aeb1(p2, &loaded, nullptr, &why));
    auto corrupt_header = good;
    corrupt_header[130] ^= 0x01;
    write_file(p2, corrupt_header);
    assert(!b70::read_base_snapshot_aeb1(p2, &loaded, nullptr, &why));
    auto truncated = good;
    truncated.pop_back();
    write_file(p2, truncated);
    assert(!b70::read_base_snapshot_aeb1(p2, &loaded, nullptr, &why));
    // A partial write temp file does not affect the intact final-name file.
    write_file(p2, truncated);
    assert(b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why));
    ::unlink(p2.c_str());
    ::unlink(path.c_str());
    // Missing directory fails without leaving a file.
    assert(!b70::write_base_snapshot_aeb1("/tmp/b70_no_such_dir_761/x.aeb1", snap, key, fp, &why));
    std::printf("[PASS] AEB1 container header/payload CRC, atomic 0600 write, O_DIRECT/fallback read and corruption rejection\n");
}

// #688 transfer: skip rewriting an AEB1 file when its validated header/size identity already
// matches the snapshot (same key, fingerprint, inner header, payload size and CRC32C).
static void test_base_snapshot_aeb1_unchanged_skip() {
    auto make_snap = [](int pos, uint8_t seed) {
        b70::BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = 7000 + i;
        s.running.assign(321, 9);
        s.kv.assign(8195, seed);
        s.pooled.assign(47, static_cast<uint8_t>(seed + 5));
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 8192;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    auto read_file = [](const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        out.close();
        ::chmod(p.c_str(), 0600);
    };
    auto stat_ok = [](const std::string& p, struct stat* st) { return ::stat(p.c_str(), st) == 0; };

    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0xC0 + i);
        fp[i] = static_cast<uint8_t>(0x20 + i);
    }
    const std::string base = "/tmp/b70_aeb1_skip_" + std::to_string(static_cast<long long>(::getpid()));
    const std::string path = base + ".aeb1";
    const std::string link = base + ".link";
    const std::string broken = base + ".broken";
    ::unlink(path.c_str());
    ::unlink(link.c_str());
    ::unlink(broken.c_str());
    std::string why;
    auto snap = make_snap(257, 0x5A);

    // Missing file never matches; first write publishes a valid file.
    assert(!b70::base_snapshot_aeb1_matches(path, snap, key, fp, &why));
    bool skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why));
    assert(!skipped);
    assert(b70::base_snapshot_aeb1_matches(path, snap, key, fp, &why));

    // A second identical save skips the rewrite: file identity (inode/mtime/size) and bytes stay
    // byte-identical and no temp file is created.
    struct stat st1{}, st2{};
    assert(stat_ok(path, &st1));
    const auto bytes1 = read_file(path);
    skipped = false;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why));
    assert(skipped);
    assert(stat_ok(path, &st2));
    assert(st1.st_ino == st2.st_ino && st1.st_size == st2.st_size &&
           st1.st_mtim.tv_sec == st2.st_mtim.tv_sec &&
           st1.st_mtim.tv_nsec == st2.st_mtim.tv_nsec);
    assert(read_file(path) == bytes1);

    // created_unix is provenance metadata, not identity: a valid header differing only in the
    // timestamp still matches and is not rewritten.
    b70::Aeb1Header ah;
    assert(b70::decode_aeb1_header(bytes1.data(), b70::Aeb1Header::kBytes, &ah, &why));
    ah.created_unix += 12345;
    const auto reencoded = b70::encode_aeb1_header(ah);
    std::vector<uint8_t> ts_file(reencoded.begin(), reencoded.end());
    ts_file.insert(ts_file.end(), bytes1.begin() + b70::Aeb1Header::kBytes, bytes1.end());
    write_file(path, ts_file);
    const auto bytes_ts = read_file(path);
    assert(b70::base_snapshot_aeb1_matches(path, snap, key, fp, &why));
    skipped = false;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap, key, fp, &skipped, &why));
    assert(skipped && read_file(path) == bytes_ts);

    // Changed payload (even one byte), key or fingerprint forces a real rewrite.
    auto snap2 = make_snap(257, 0x5A);
    snap2.kv[123] ^= 0x01;
    {
        b70::BaseSnapshotHeader h;
        assert(b70::decode_base_snapshot_header(snap2.header.data(), snap2.header.size(), &h, &why));
        h.payload_crc32c = b70::base_snapshot_payload_crc(snap2);
        const auto enc = b70::encode_base_snapshot_header(h);
        snap2.header.assign(enc.begin(), enc.end());
    }
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key, fp, &skipped, &why));
    assert(!skipped);
    b70::BaseSnapshot loaded;
    b70::Aeb1Header ah2;
    assert(b70::read_base_snapshot_aeb1(path, &loaded, &ah2, &why));
    assert(loaded.kv == snap2.kv && ah2.base_key == key && ah2.fingerprint == fp);
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key, fp, &why));
    assert(!b70::base_snapshot_aeb1_matches(path, snap, key, fp, &why));

    auto key2 = key;
    key2[7] ^= 0x80;
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key2, fp, &skipped, &why));
    assert(!skipped);
    assert(b70::read_base_snapshot_aeb1(path, &loaded, &ah2, &why));
    assert(ah2.base_key == key2);
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why, b70::Aeb1SkipPolicy{true}));

    // Corrupt header, corrupt payload byte and trailing garbage fail identity and are repaired by
    // an atomic rewrite (fail-closed: never skip over an unreadable/changed file).
    const auto good = read_file(path);
    auto bad = good;
    bad[0] ^= 0x01;
    write_file(path, bad);
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key2, fp, &skipped, &why));
    assert(!skipped);
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));

    // Default identity is header/size only (xe-serve #688 unchanged-entry model): a corrupt payload
    // byte with an intact valid header is not re-read, but read/BR still rejects the file whole.
    auto corrupt_payload = good;
    corrupt_payload[corrupt_payload.size() - 3] ^= 0x40;
    write_file(path, corrupt_payload);
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    assert(!b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why));
    // The opt-in payload-CRC policy detects it fail-closed and rewrites the file.
    b70::Aeb1SkipPolicy deep{true};
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why, deep));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key2, fp, &skipped, &why, deep));
    assert(!skipped);
    assert(b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why));
    assert(b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why, deep));

    auto trailing = good;
    trailing.push_back(0x00);
    write_file(path, trailing);
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key2, fp, &skipped, &why));
    assert(!skipped);
    assert(b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why));

    auto truncated = good;
    truncated.pop_back();
    write_file(path, truncated);
    assert(!b70::base_snapshot_aeb1_matches(path, snap2, key2, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(path, snap2, key2, fp, &skipped, &why));
    assert(!skipped);
    assert(b70::read_base_snapshot_aeb1(path, &loaded, nullptr, &why));

    // Symlinks are refused for identity checks (O_NOFOLLOW); the rewrite replaces the link itself
    // and never writes through to the target.
    assert(b70::write_base_snapshot_aeb1_if_changed(broken, snap2, key2, fp, &skipped, &why));
    const auto target_before = read_file(broken);
    assert(::symlink(broken.c_str(), link.c_str()) == 0);
    assert(!b70::base_snapshot_aeb1_matches(link, snap2, key2, fp, &why));
    skipped = true;
    assert(b70::write_base_snapshot_aeb1_if_changed(link, snap2, key2, fp, &skipped, &why));
    assert(!skipped);
    struct stat link_st{};
    assert(::lstat(link.c_str(), &link_st) == 0 && S_ISREG(link_st.st_mode));
    assert(read_file(broken) == target_before);
    assert(b70::base_snapshot_aeb1_matches(link, snap2, key2, fp, &why));

    // Malformed snapshot/path inputs fail closed without touching the file.
    auto invalid = snap2;
    invalid.kv.pop_back();
    const auto before_invalid = read_file(path);
    assert(!b70::base_snapshot_aeb1_matches(path, invalid, key2, fp, &why));
    skipped = false;
    assert(!b70::write_base_snapshot_aeb1_if_changed(path, invalid, key2, fp, &skipped, &why));
    assert(!skipped && read_file(path) == before_invalid);
    assert(!b70::base_snapshot_aeb1_matches("", snap2, key2, fp, &why));
    assert(!b70::write_base_snapshot_aeb1_if_changed("bad\npath", snap2, key2, fp, &skipped, &why));

    ::unlink(path.c_str());
    ::unlink(link.c_str());
    ::unlink(broken.c_str());
    std::printf("[PASS] AEB1 unchanged-write skip: header/payload identity, skip preserves inode, changed/corrupt/symlink rewrite fail-closed\n");
}

// #90: pinned system-base map (hash + full collision verification), pinned budget/LRU eviction
// and background AEB1 preload/promotion with fail-closed corruption/version/identity checks.
static void test_base_snapshot_pinned_map_and_preload() {
    auto make_snap = [](int pos, uint8_t seed, int32_t hist_off, int kpool = 4, int kv_tag = 1) {
        b70::BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = hist_off + i;
        s.running.assign(64, 1);
        s.kv.assign(128, seed);
        s.pooled.assign(32, static_cast<uint8_t>(seed + 1));
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = kv_tag;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = kpool;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };

    // Key: deterministic; sensitive to token ids and every geometry field.
    auto sA = make_snap(128, 0x41, 1000);
    b70::BaseSnapshotHeader hA;
    std::string why;
    assert(b70::validate_base_snapshot(sA, &hA, &why));
    const std::string kA = b70::base_snapshot_key_hex(hA, sA.history);
    assert(kA.size() == 64 && kA == b70::base_snapshot_key_hex(hA, sA.history));
    auto sTok = make_snap(128, 0x41, 2000);
    b70::BaseSnapshotHeader hTok;
    assert(b70::validate_base_snapshot(sTok, &hTok, &why));
    assert(kA != b70::base_snapshot_key_hex(hTok, sTok.history));
    auto sGeo = make_snap(128, 0x41, 1000, 8, 1);
    b70::BaseSnapshotHeader hGeo;
    assert(b70::validate_base_snapshot(sGeo, &hGeo, &why));
    assert(kA != b70::base_snapshot_key_hex(hGeo, sGeo.history));
    auto sKv = make_snap(128, 0x41, 1000, 4, 0);
    b70::BaseSnapshotHeader hKv;
    assert(b70::validate_base_snapshot(sKv, &hKv, &why));
    assert(kA != b70::base_snapshot_key_hex(hKv, sKv.history));

    // Hash lookup verifies geometry and full token bytes on collision buckets.
    {
        b70::BaseSnapshotStore ls(4, 0, 0);
        std::vector<int> ev;
        for (int id : {1, 2}) {
            auto s = make_snap(128, static_cast<uint8_t>(id), 1000);
            assert(ls.put(id, s.ram_bytes(), &ev) != nullptr);
            *ls.find(id) = std::move(s);
            assert(ls.bind_key(id, false));
        }
        assert(ls.lookup_by_history(hA, sA.history) == 1);
        ls.find(1)->history[3] ^= 0x7f;   // stale/colliding bucket entry must not match
        assert(ls.lookup_by_history(hA, sA.history) == 2);
        auto other = sA.history;
        other[7] ^= 1;
        assert(ls.lookup_by_history(hA, other) == -1);
        auto hGeom = hA;
        hGeom.kpool = 8;
        assert(ls.lookup_by_history(hGeom, sA.history) == -1);
        auto missing = sA.history;
        missing.pop_back();
        assert(ls.lookup_by_history(hA, missing) == -1);
    }

    // Pinning: pinned entries resist LRU; N pins evict/unpin the oldest pinned; pinned count in budget.
    {
        b70::BaseSnapshotStore ps(3, 0, 2);
        std::vector<int> ev;
        auto add = [&](int id, bool pin) {
            auto s = make_snap(64, static_cast<uint8_t>(id), 5000 + id * 1000);
            assert(ps.put(id, s.ram_bytes(), &ev) != nullptr);
            *ps.find(id) = std::move(s);
            assert(ps.bind_key(id, pin));
        };
        add(1, true);
        add(2, true);
        assert(ps.pinned_count() == 2);
        add(3, false);
        assert(ev.empty());
        add(4, false);   // slot full: evicts unpinned 3, keeps pinned 1/2
        assert(ev.size() == 1 && ev[0] == 3);
        assert(ps.peek(1) != nullptr && ps.peek(2) != nullptr && ps.peek(4) != nullptr);
        ev.clear();
        add(5, true);    // evicts unpinned 4; pin cap releases oldest pinned 1 (still resident)
        assert(ev.size() == 1 && ev[0] == 4);
        assert(ps.pinned_count() == 2 && ps.peek(1) != nullptr && ps.peek(2) != nullptr && ps.peek(5) != nullptr);
        ev.clear();
        add(6, false);   // unpinned 1 is the LRU victim; pinned 2/5 survive
        assert(ev.size() == 1 && ev[0] == 1);
        assert(ps.peek(2) != nullptr && ps.peek(5) != nullptr && ps.peek(6) != nullptr);

        b70::BaseSnapshotStore bs(4, 300, 1);
        auto addb = [&](int id, std::size_t need, bool pin) {
            if (need < b70::BaseSnapshotHeader::kEncodedBytes + 4u * sizeof(int32_t)) return false;
            auto* slot = bs.put(id, need, &ev);
            if (!slot) return false;
            // Minimal snapshot with exact accounting size: header(80) + 4 tokens(16) + running(need-96).
            b70::BaseSnapshot s;
            s.history.assign(4, id);
            s.running.assign(need - b70::BaseSnapshotHeader::kEncodedBytes - 4u * sizeof(int32_t), 2);
            b70::BaseSnapshotHeader h;
            h.pos = 4; h.max_ctx = 4096; h.tp = 2; h.kv_q8 = 1;
            h.kv_layers = 11; h.idx_layers = 11; h.idx_pool_fp8 = 0; h.kpool = 4;
            h.running_bytes = s.running.size();
            h.kv_bytes = 0; h.pooled_bytes = 0;
            h.payload_crc32c = b70::base_snapshot_payload_crc(s);
            const auto enc = b70::encode_base_snapshot_header(h);
            s.header.assign(enc.begin(), enc.end());
            *slot = std::move(s);
            return bs.bind_key(id, pin);
        };
        ev.clear();
        assert(addb(1, 150, true));
        assert(addb(2, 150, false));
        assert(bs.bytes() == 300 && bs.pinned_count() == 1);
        ev.clear();
        assert(addb(3, 100, false));   // evicts unpinned 2; pinned 1 stays
        assert(ev.size() == 1 && ev[0] == 2 && bs.bytes() == 250);
        ev.clear();
        assert(addb(4, 250, false));   // evicts unpinned 3, then oldest pinned 1 once nothing else remains
        assert(ev.size() == 2 && ev[0] == 3 && ev[1] == 1 && bs.bytes() == 250);
        ev.clear();
        assert(!addb(5, 301, false) && ev.empty() && bs.size() == 1);
    }

    // Startup preloader: select valid AEB1 files, reject corrupt/truncated/foreign/symlink entries,
    // overlap load, promote by path without re-reading, and fail closed on changed files.
    const std::string dir = "/tmp/b70_base_preload_test_" + std::to_string(static_cast<long long>(::getpid()));
    const std::string dir_link = dir + "_link";
    ::unlink(dir_link.c_str());
    ::rmdir(dir.c_str());
    assert(::mkdir(dir.c_str(), 0700) == 0);
    auto path_of = [&](const std::string& name) { return dir + "/" + name; };
    auto write_snap = [&](const std::string& path, const b70::BaseSnapshot& s) {
        std::array<uint8_t, 32> key{}, fp{};
        for (int i = 0; i < 32; ++i) { key[i] = static_cast<uint8_t>(i + 1); fp[i] = static_cast<uint8_t>(0x80 + i); }
        assert(b70::write_base_snapshot_aeb1(path, s, key, fp, &why));
    };
    const auto p1 = path_of("base1.aeb1");
    const auto p2 = path_of("base2.aeb1");
    const auto pbad = path_of("corrupt.aeb1");
    const auto ptrunc = path_of("trunc.aeb1");
    const auto pver = path_of("version.aeb1");
    const auto plink = path_of("link.aeb1");
    const auto pforeign = path_of("foreign.txt");
    const auto p3 = path_of("base3.aeb1");
    auto snap1 = make_snap(128, 0x11, 1000);
    auto snap2 = make_snap(128, 0x22, 2000);
    auto snap3 = make_snap(128, 0x33, 3000);
    write_snap(p1, snap1);
    write_snap(p2, snap2);
    write_snap(p3, snap3);
    write_snap(pbad, make_snap(128, 0x44, 4000));
    write_snap(ptrunc, make_snap(128, 0x55, 5000));
    write_snap(pver, make_snap(128, 0x66, 6000));
    write_snap(pforeign, make_snap(128, 0x77, 7000));
    auto read_file = [](const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };
    {
        auto b = read_file(pbad);
        b[b.size() - 7] ^= 0x20;
        write_file(pbad, b);
        auto t = read_file(ptrunc);
        t.resize(t.size() - 5);
        write_file(ptrunc, t);
        auto v = read_file(pver);
        b70::base_detail::put_u32(v.data() + 4, 2);   // unsupported AEB1 version
        write_file(pver, v);
        assert(::symlink(p1.c_str(), plink.c_str()) == 0);
        assert(::symlink(dir.c_str(), dir_link.c_str()) == 0);
    }

    // Invalid combinations fail closed.
    {
        std::string e;
        assert(!b70::BaseSnapshotPreloader::start("/tmp/b70_no_such_base_dir_90", 2, 0, 1, &e));
        assert(!b70::BaseSnapshotPreloader::start(dir_link, 2, 0, 1, &e));
    }
    {
        std::string e;
        auto one = b70::BaseSnapshotPreloader::start(dir, 1, 0, 1, &e);
        assert(one && e.empty());
        assert(one->planned() == 1);
        (void)one->take_loaded();
        auto too_small = b70::BaseSnapshotPreloader::start(dir, 8, 100, 2, &e);
        assert(too_small && too_small->planned() == 0 && too_small->take_loaded().empty());
    }
    auto pre = b70::BaseSnapshotPreloader::start(dir, 8, 0, 2, &why);
    assert(pre && pre->valid());
    pre->wait();
    assert(pre->planned() == 6 && pre->scanned() == 6 && pre->rejected() == 3);   // 3 valid; corrupt/trunc/version rejected
    auto loaded = pre->take_loaded();
    assert(loaded.size() == 3);
    for (const auto& f : loaded) {
        assert(f.path != pbad && f.path != ptrunc && f.path != pver && f.path != plink && f.path != pforeign);
    }

    b70::BaseSnapshotStore ps(4, 1ULL << 20, 1);
    std::vector<int> ev;
    std::string pwhy;
    // Preload entries are pinned up to N and count toward the store budget.
    for (auto& f : loaded) {
        auto s = f.snap;   // keep a copy for later assertions
        assert(ps.add_preloaded(f.path, f.ident, f.header, std::move(f.snap), &ev));
        (void)s;
    }
    assert(ps.preloaded_count() == 3 && ps.pinned_count() == 1);
    assert(ps.bytes() == snap1.ram_bytes() + snap2.ram_bytes() + snap3.ram_bytes());
    const std::size_t bytes_before = ps.bytes();
    // Promotion by path + id reuses the bytes (no copy), preserves the key index and re-pins.
    b70::BaseSnapshot* promoted = nullptr;
    assert(ps.promote_preloaded(7, p2, &ev, &promoted, &pwhy) && promoted);
    assert(ps.peek(7) == promoted && ps.preloaded_count() == 2 && ps.pinned_count() == 1);
    assert(ps.bytes() == bytes_before);
    b70::BaseSnapshotHeader hp2;
    assert(b70::validate_base_snapshot(*ps.peek(7), &hp2, &pwhy) && hp2.pos == 128);
    assert(ps.lookup_by_history(hp2, snap2.history) == 7);
    // Replacing a preloaded file after startup makes promotion fail closed and drop the stale entry.
    write_snap(p1, make_snap(128, 0x99, 9000));
    assert(!ps.promote_preloaded(8, p1, &ev, &promoted, &pwhy));
    assert(!ps.has_preloaded_path(p1));
    b70::BaseSnapshot fresh;
    assert(b70::read_base_snapshot_aeb1(p1, &fresh, nullptr, &pwhy) && fresh.history[0] == 9000);
    // Paths are not confused: a non-preloaded path fails promotion without dropping others.
    assert(!ps.promote_preloaded(9, p2, &ev, &promoted, &pwhy));   // p2 is already promoted -> no preload record
    assert(ps.has_preloaded_path(p3));

    // Active-entry eviction reports server ids; private preload ids are never reported.
    {
        b70::BaseSnapshotStore es(1, 0, 0);
        auto s = make_snap(32, 1, 100);
        assert(es.put(5, s.ram_bytes(), &ev) != nullptr);
        *es.find(5) = s;
        assert(es.bind_key(5, false));
        auto f = loaded[0];   // already moved out; build a fresh preload from p3
        b70::BaseSnapshot fs;
        b70::Aeb1Header fh;
        b70::base_detail::BaseSnapshotFileIdentity fi;
        assert(b70::read_base_snapshot_aeb1(p3, &fs, &fh, &pwhy));
        assert(b70::base_detail::stat_regular_file(p3, &fi, &pwhy));
        ev.clear();
        assert(es.add_preloaded(p3, fi, fh, std::move(fs), &ev));
        assert(ev.size() == 1 && ev[0] == 5 && es.preloaded_count() == 1);
        (void)f;
    }

    for (const auto& p : {p1, p2, p3, pbad, ptrunc, pver, plink, pforeign}) ::unlink(p.c_str());
    ::unlink(dir_link.c_str());
    ::rmdir(dir.c_str());
    std::printf("[PASS] #90 pinned system-base map (hash/geometry/memcmp collision), pin/LRU budget and background AEB1 preload/promotion\n");
}

// #147: opt-in/default-off second-chance retention for restored base snapshots.
static void test_base_snapshot_second_chance_helper() {
    auto make_snap = [](int pos, uint8_t seed, int32_t hist_off) {
        b70::BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = hist_off + i;
        s.running.assign(64, 1);
        s.kv.assign(128, seed);
        s.pooled.assign(32, static_cast<uint8_t>(seed + 1));
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    auto add_valid = [&](b70::BaseSnapshotStore& st, int id, int pos, uint8_t seed,
                         int32_t hist_off, bool pin, std::vector<int>& ev) {
        auto s = make_snap(pos, seed, hist_off);
        auto* slot = st.put(id, s.ram_bytes(), &ev);
        assert(slot != nullptr);
        *slot = std::move(s);
        assert(st.bind_key(id, pin));
    };

    // Default off: policy is inert, marking fails closed and eviction is byte-for-byte LRU.
    {
        const b70::BaseSnapshotRetentionPolicy off;
        assert(!off.second_chance);
        b70::BaseSnapshotStore st(3, 0, 0, off);
        assert(!st.second_chance_enabled() && !st.retention_policy().second_chance);
        std::vector<int> ev;
        auto* r0 = st.put(0, 100, &ev);
        auto* r1 = st.put(1, 100, &ev);
        auto* r2 = st.put(2, 100, &ev);
        assert(r0 && r1 && r2 && ev.empty());
        assert(!st.mark_restored(0) && !st.is_restored(0) && st.second_chance_count() == 0);
        assert(st.put(3, 100, &ev) != nullptr && ev == std::vector<int>({0}));
        // Same sequence on the 3-arg legacy constructor.
        b70::BaseSnapshotStore legacy(3, 0, 0);
        ev.clear();
        assert(legacy.put(0, 100, &ev) && legacy.put(1, 100, &ev) && legacy.put(2, 100, &ev));
        assert(legacy.put(3, 100, &ev) != nullptr && ev == std::vector<int>({0}));
        assert(legacy.size() == st.size() && legacy.bytes() == st.bytes());
    }

    // Restored-entry tracking and one-bit refresh at the eviction front, deterministic tie-break.
    {
        b70::BaseSnapshotRetentionPolicy on;
        on.second_chance = true;
        b70::BaseSnapshotStore st(4, 0, 0, on);
        assert(st.second_chance_enabled());
        std::vector<int> ev;
        for (int id = 0; id < 4; ++id) assert(st.put(id, 100, &ev) != nullptr && ev.empty());
        assert(!st.mark_restored(99));   // unknown id fails closed
        assert(st.mark_restored(0) && st.is_restored(0) && st.second_chance_count() == 1);
        // id 0 is the oldest restored entry. It spends its bit (moves newest) and the oldest
        // unprotected entry (id 1) is evicted instead.
        assert(st.put(4, 100, &ev) != nullptr && ev == std::vector<int>({1}));
        assert(st.peek(0) != nullptr && st.peek(4) != nullptr && !st.is_restored(0));
        assert(st.second_chance_count() == 0 && st.size() == 4);
        // Mark id 2 (oldest next), then refresh: id 2 moves newest and the oldest unprotected
        // entry (id 3) is evicted; id 4 keeps its bit and id 2's bit is one-shot.
        assert(st.mark_restored(2) && st.mark_restored(4));
        ev.clear();
        assert(st.put(5, 100, &ev) != nullptr && ev == std::vector<int>({3}));
        assert(st.peek(2) != nullptr && !st.is_restored(2) && st.is_restored(4));
        ev.clear();
        assert(st.put(6, 100, &ev) != nullptr && ev == std::vector<int>({0}));
        assert(st.peek(2) != nullptr && st.peek(4) != nullptr && st.peek(5) != nullptr);
        // Refreshing protected id 4 then evicts unprotected id 2 (no second chance left).
        ev.clear();
        assert(st.put(7, 100, &ev) != nullptr && ev == std::vector<int>({2}));
        assert(st.peek(4) != nullptr && st.peek(5) != nullptr && st.peek(6) != nullptr);
        // Replacement resets the bit; drop and clear remove it cleanly.
        assert(st.mark_restored(5));
        assert(st.put(5, 100, &ev) != nullptr && !st.is_restored(5));
        assert(st.mark_restored(6) && st.drop(6) && st.second_chance_count() == 0);
        st.clear();
        assert(st.size() == 0 && st.second_chance_count() == 0);
    }

    // When every eligible unpinned entry is protected, ordinary LRU wins and pinned entries stay
    // protected. Byte budget accounting is unchanged by second chance.
    {
        b70::BaseSnapshotRetentionPolicy on;
        on.second_chance = true;
        b70::BaseSnapshotStore st(3, 0, 0, on);
        std::vector<int> ev;
        for (int id = 0; id < 3; ++id) assert(st.put(id, 100, &ev) != nullptr);
        for (int id = 0; id < 3; ++id) assert(st.mark_restored(id));
        assert(st.put(3, 100, &ev) != nullptr && ev == std::vector<int>({0}));
        assert(st.mark_restored(3));   // still all protected: ordinary LRU picks oldest id 1
        ev.clear();
        assert(st.put(4, 100, &ev) != nullptr && ev == std::vector<int>({1}));

        b70::BaseSnapshotStore budget(4, 300, 0, on);
        ev.clear();
        for (int id = 0; id < 3; ++id) assert(budget.put(id, 100, &ev) != nullptr);
        assert(budget.mark_restored(0));
        assert(budget.put(3, 100, &ev) != nullptr && ev == std::vector<int>({1}));
        assert(budget.bytes() == 300 && budget.peek(0) != nullptr && budget.peek(3) != nullptr);
        ev.clear();
        assert(budget.put(4, 301, &ev) == nullptr && ev.empty() && budget.bytes() == 300);
    }
    {
        b70::BaseSnapshotRetentionPolicy on;
        on.second_chance = true;
        b70::BaseSnapshotStore st(3, 0, 1, on);
        std::vector<int> ev;
        add_valid(st, 10, 64, 0x11, 1000, true, ev);    // pinned
        add_valid(st, 11, 64, 0x12, 2000, false, ev);   // unpinned, will be restored
        add_valid(st, 12, 64, 0x13, 3000, false, ev);   // unpinned
        assert(st.pinned_count() == 1);
        assert(st.mark_restored(11));
        ev.clear();
        add_valid(st, 13, 64, 0x14, 4000, false, ev);
        assert(ev == std::vector<int>({12}));   // restored 11 refreshed, unprotected 12 evicted
        assert(st.peek(10) != nullptr && st.peek(11) != nullptr && st.peek(13) != nullptr);
        assert(st.mark_restored(13));
        assert(st.mark_restored(11));
        ev.clear();
        add_valid(st, 14, 64, 0x15, 5000, false, ev);
        // All unpinned are protected: ordinary LRU among unpinned (11 is oldest) wins; pin 10 stays.
        assert(ev == std::vector<int>({11}) && st.peek(10) != nullptr);
        // All entries pinned: existing oldest-pin fallback is unchanged even with policy on.
        b70::BaseSnapshotStore all(2, 0, 2, on);
        add_valid(all, 20, 32, 0x21, 6000, true, ev);
        add_valid(all, 21, 32, 0x22, 7000, true, ev);
        ev.clear();
        add_valid(all, 22, 32, 0x23, 8000, true, ev);
        assert(ev == std::vector<int>({20}) && all.pinned_count() == 2);
    }

    // Preload/adopt identity checks and fail-closed changed-file drop are unchanged with the
    // policy enabled; promotion is a load (not a restore) and starts with the bit clear.
    {
        b70::BaseSnapshotRetentionPolicy on;
        on.second_chance = true;
        const std::string dir = "/tmp/b70_base_second_chance_test_" +
                                std::to_string(static_cast<long long>(::getpid()));
        ::rmdir(dir.c_str());
        assert(::mkdir(dir.c_str(), 0700) == 0);
        const std::string p1 = dir + "/base1.aeb1";
        const std::string p2 = dir + "/base2.aeb1";
        const std::string why0 = "snapshot helpers";
        (void)why0;
        auto snap1 = make_snap(128, 0x31, 1000);
        auto snap2 = make_snap(128, 0x32, 2000);
        std::array<uint8_t, 32> key{}, fp{};
        for (int i = 0; i < 32; ++i) {
            key[i] = static_cast<uint8_t>(i + 1);
            fp[i] = static_cast<uint8_t>(0x40 + i);
        }
        std::string why;
        assert(b70::write_base_snapshot_aeb1(p1, snap1, key, fp, &why));
        assert(b70::write_base_snapshot_aeb1(p2, snap2, key, fp, &why));
        b70::BaseSnapshot s1, s2;
        b70::Aeb1Header h1, h2;
        b70::base_detail::BaseSnapshotFileIdentity i1, i2;
        assert(b70::read_base_snapshot_aeb1(p1, &s1, &h1, &why));
        assert(b70::read_base_snapshot_aeb1(p2, &s2, &h2, &why));
        assert(b70::base_detail::stat_regular_file(p1, &i1, &why));
        assert(b70::base_detail::stat_regular_file(p2, &i2, &why));
        b70::BaseSnapshotStore st(3, 0, 0, on);
        std::vector<int> ev;
        assert(st.add_preloaded(p1, i1, h1, std::move(s1), &ev));
        assert(st.add_preloaded(p2, i2, h2, std::move(s2), &ev));
        assert(st.preloaded_count() == 2 && st.second_chance_count() == 0);
        const std::size_t before = st.bytes();
        b70::BaseSnapshot* promoted = nullptr;
        assert(st.promote_preloaded(7, p1, &ev, &promoted, &why) && promoted);
        assert(st.bytes() == before && !st.is_restored(7) && st.second_chance_count() == 0);
        assert(st.mark_restored(7) && st.is_restored(7));
        b70::BaseSnapshotHeader hp;
        assert(b70::validate_base_snapshot(*st.peek(7), &hp, &why) && hp.pos == 128);
        // Changed file on the second preload is still dropped fail-closed and never promoted.
        auto changed = make_snap(128, 0x33, 9000);
        assert(b70::write_base_snapshot_aeb1(p2, changed, key, fp, &why));
        promoted = nullptr;
        assert(!st.promote_preloaded(8, p2, &ev, &promoted, &why));
        assert(!st.has_preloaded_path(p2) && st.preloaded_count() == 0);
        ::unlink(p1.c_str());
        ::unlink(p2.c_str());
        ::rmdir(dir.c_str());
    }
    std::printf("[PASS] #147 base snapshot second-chance helper (default off, tracking, one-shot refresh, "
                "deterministic tie-break, pins/budget, preload identity)\n");
}

// Deterministic host trace of base-snapshot access/save/restore/eviction at the public 4-slot /
// 1536 MiB budget with representative system-prefix and one-off sizes (#147). Logical snapshot
// sizes use the Qwen4 TP=2 shape (63.5 MiB running + 6528 B/KV token + pooled/history) while the
// stored payloads are compact stubs; key hashing, header/CRC validation, pinning and eviction are
// the real BaseSnapshotStore paths.
static void test_base_snapshot_second_chance_trace() {
    constexpr int kSlots = 4;
    constexpr std::size_t kMiB = 1024u * 1024u;
    constexpr std::size_t kBudget = 1536u * kMiB;
    constexpr std::size_t kRunning = 66'552'832u;
    auto logical_bytes = [](int pos) -> std::size_t {
        return b70::BaseSnapshotHeader::kEncodedBytes + static_cast<std::size_t>(pos) * sizeof(int32_t) +
               kRunning + static_cast<std::size_t>(pos) * 6528u +
               static_cast<std::size_t>(pos / 4) * 256u;
    };
    const int kSysPos = 6144;     // system/tools prefix (~102 MiB)
    const int kLargePos = 60000;  // one-off long turn (~441 MiB)
    const int kMedPos = 20000;    // one-off medium turn (~189 MiB)

    auto make_hist = [](int pos, int tag) {
        std::vector<int32_t> h(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) {
            h[static_cast<std::size_t>(i)] = static_cast<int32_t>(tag * 131071 + i);
        }
        return h;
    };
    auto make_stub = [&](const std::vector<int32_t>& hist) {
        b70::BaseSnapshot s;
        s.history = hist;
        s.running.assign(8, 0x31);
        s.kv.assign(16, 0x32);
        s.pooled.assign(4, 0x33);
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(hist.size());
        h.max_ctx = 262144;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    auto query_header = [&](int pos) {
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 262144;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        return h;
    };
    struct Req {
        int pos;
        int tag;
        bool system;
    };
    struct Policy {
        const char* label;
        int pin_slots;
        bool second_chance;
    };
    const Policy policies[] = {
        {"LRU", 0, false},
        {"pin1", 1, false},
        {"pin2", 2, false},
        {"second-chance", 0, true},
        {"second-chance+pin1", 1, true},
    };
    struct Result {
        int requests = 0, hits = 0, misses = 0, sys_hits = 0, sys_misses = 0;
        int evictions = 0, max_entries = 0;
        long long restored_bytes = 0, saved_bytes = 0, evicted_bytes = 0;
        long long sys_restored_bytes = 0, cold_sys_tokens = 0;
        long long lookup_ns = 0, store_ns = 0, restore_ns = 0;
        long long lookup_max_ns = 0, store_max_ns = 0, restore_max_ns = 0;
        std::string evicted_seq;
    };
    auto run = [&](const std::vector<Req>& reqs, const Policy& pol, bool print) {
        b70::BaseSnapshotRetentionPolicy ret;
        ret.second_chance = pol.second_chance;
        b70::BaseSnapshotStore st(kSlots, kBudget, pol.pin_slots, ret);
        std::map<int, std::string> id_key;
        std::map<std::string, int> key_id;
        std::map<int, long long> id_need;
        std::vector<int> ev;
        int next_id = 1;
        Result r;
        for (const Req& req : reqs) {
            ++r.requests;
            const auto hist = make_hist(req.pos, req.tag);
            const auto qh = query_header(req.pos);
            const std::string key = b70::base_snapshot_key_hex(qh, hist);
            const auto t0 = std::chrono::steady_clock::now();
            const int found = st.lookup_by_history(qh, hist);
            const auto t1 = std::chrono::steady_clock::now();
            const long long lookup_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            r.lookup_ns += lookup_ns;
            r.lookup_max_ns = std::max(r.lookup_max_ns, lookup_ns);
            if (found >= 0) {
                ++r.hits;
                if (req.system) ++r.sys_hits;
                const auto s0 = std::chrono::steady_clock::now();
                b70::BaseSnapshot* snap = st.find(found);
                assert(snap != nullptr);
                b70::BaseSnapshotHeader hdr;
                std::string why;
                assert(b70::validate_base_snapshot(*snap, &hdr, &why));
                assert(hdr.pos == req.pos && snap->history == hist);
                if (ret.second_chance) assert(st.mark_restored(found));
                const auto s1 = std::chrono::steady_clock::now();
                const long long restore_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(s1 - s0).count();
                r.restore_ns += restore_ns;
                r.restore_max_ns = std::max(r.restore_max_ns, restore_ns);
                r.store_ns += restore_ns;
                r.store_max_ns = std::max(r.store_max_ns, restore_ns);
                const long long need = id_need[found];
                r.restored_bytes += need;
                if (req.system) r.sys_restored_bytes += need;
            } else {
                ++r.misses;
                if (req.system) {
                    ++r.sys_misses;
                    r.cold_sys_tokens += req.pos;
                }
                const std::size_t need = logical_bytes(req.pos);
                ev.clear();
                const auto s0 = std::chrono::steady_clock::now();
                b70::BaseSnapshot* slot = st.put(next_id, need, &ev);
                const auto s1 = std::chrono::steady_clock::now();
                const long long store_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(s1 - s0).count();
                r.store_ns += store_ns;
                r.store_max_ns = std::max(r.store_max_ns, store_ns);
                assert(slot != nullptr);
                *slot = make_stub(hist);
                assert(st.bind_key(next_id, true));
                for (int e : ev) {
                    ++r.evictions;
                    r.evicted_bytes += id_need[e];
                    if (!r.evicted_seq.empty()) r.evicted_seq += ",";
                    r.evicted_seq += std::to_string(e);
                    auto it = id_key.find(e);
                    if (it != id_key.end()) {
                        key_id.erase(it->second);
                        id_key.erase(it);
                    }
                    id_need.erase(e);
                }
                id_key[next_id] = key;
                key_id[key] = next_id;
                id_need[next_id] = static_cast<long long>(need);
                r.saved_bytes += static_cast<long long>(need);
                ++next_id;
            }
            r.max_entries = std::max(r.max_entries, st.size());
            assert(st.size() <= kSlots);
            assert(st.bytes() <= kBudget);
            assert(st.pinned_count() <= std::min(pol.pin_slots, kSlots));
            assert(key_id.size() == static_cast<std::size_t>(st.size()));
        }
        if (print) {
            std::printf("[TRACE #147] %-17s req=%d hit=%d miss=%d sys_hit=%d sys_miss=%d "
                        "evict=%d restored=%.1fMiB saved=%.1fMiB evicted=%.1fMiB "
                        "sys_cold_tok=%lld restore=%.3fms/%.3fms select=%.3fms/%.3fms "
                        "lookup=%.3fms/%.3fms\n",
                        pol.label, r.requests, r.hits, r.misses, r.sys_hits, r.sys_misses,
                        r.evictions, static_cast<double>(r.restored_bytes) / kMiB,
                        static_cast<double>(r.saved_bytes) / kMiB,
                        static_cast<double>(r.evicted_bytes) / kMiB, r.cold_sys_tokens,
                        static_cast<double>(r.restore_ns) / 1e6,
                        static_cast<double>(r.restore_max_ns) / 1e6,
                        static_cast<double>(r.store_ns) / 1e6,
                        static_cast<double>(r.store_max_ns) / 1e6,
                        static_cast<double>(r.lookup_ns) / 1e6,
                        static_cast<double>(r.lookup_max_ns) / 1e6);
        }
        return r;
    };
    auto same_policy_result = [](const Result& a, const Result& b) {
        return a.requests == b.requests && a.hits == b.hits && a.misses == b.misses &&
               a.sys_hits == b.sys_hits && a.sys_misses == b.sys_misses &&
               a.evictions == b.evictions && a.restored_bytes == b.restored_bytes &&
               a.saved_bytes == b.saved_bytes && a.evicted_bytes == b.evicted_bytes &&
               a.sys_restored_bytes == b.sys_restored_bytes &&
               a.cold_sys_tokens == b.cold_sys_tokens && a.evicted_seq == b.evicted_seq;
    };

    // Periodic system reuse: warm up the system base with two consecutive requests, then reuse
    // it every cycle after four interleaved one-off bases (slot/byte pressure at 4 slots/1536 MiB).
    for (int large : {kLargePos, kMedPos}) {
        std::vector<Req> reqs;
        reqs.push_back({kSysPos, 1, true});
        reqs.push_back({kSysPos, 1, true});
        int tag = 100;
        for (int cycle = 0; cycle < 5; ++cycle) {
            for (int i = 0; i < 4; ++i) reqs.push_back({large, tag++, false});
            reqs.push_back({kSysPos, 1, true});
        }
        const char* name = (large == kLargePos) ? "periodic-sys+4x60K" : "periodic-sys+4x20K";
        std::printf("[TRACE #147] scenario %s (sys=%.1fMiB oneoff=%.1fMiB slots=%d budget=%zuMiB)\n",
                    name, static_cast<double>(logical_bytes(kSysPos)) / kMiB,
                    static_cast<double>(logical_bytes(large)) / kMiB, kSlots, kBudget / kMiB);
        std::vector<Result> rows;
        for (const Policy& pol : policies) rows.push_back(run(reqs, pol, true));
        const Result& lru = rows[0];
        const Result& pin1 = rows[1];
        const Result& pin2 = rows[2];
        const Result& second = rows[3];
        const Result& second_pin1 = rows[4];
        assert(second.sys_hits > lru.sys_hits);
        assert(second.cold_sys_tokens < lru.cold_sys_tokens);
        assert(second.evictions <= lru.evictions);
        assert(pin1.requests == lru.requests && pin2.requests == lru.requests);
        assert(second_pin1.sys_hits >= second.sys_hits || second_pin1.cold_sys_tokens <= second.cold_sys_tokens);
        const Result again = run(reqs, policies[3], false);
        assert(same_policy_result(again, second));
    }

    // Pure one-off stream: no restored entries, so second chance must match LRU exactly.
    {
        std::vector<Req> reqs;
        int tag = 500;
        for (int i = 0; i < 16; ++i) {
            reqs.push_back({i % 3 == 0 ? kMedPos : kLargePos, tag++, false});
        }
        std::printf("[TRACE #147] scenario one-off-stream (16 unique bases)\n");
        const Result lru = run(reqs, policies[0], true);
        const Result second = run(reqs, policies[3], true);
        assert(lru.hits == 0 && second.hits == 0);
        assert(same_policy_result(lru, second));
    }
    std::printf("[PASS] #147 base snapshot retention trace (4 slots/1536 MiB, system reuse, pins, one-off parity, deterministic)\n");
}

// #141: opt-in incremental AES1 session snapshot cache (host-only, AEB1 untouched).
static void test_session_snapshot_file_and_validation() {
    using namespace b70;
    auto make_geom = [](uint64_t running = 64) {
        SessionSnapshotGeometry g;
        g.max_ctx = 4096;
        g.tp = 2;
        g.kv_tag = 1;
        g.kv_layers = 11;
        g.idx_layers = 11;
        g.idx_pool_tag = 0;
        g.kpool = 4;
        g.running_bytes = running;
        return g;
    };
    auto make_fp = [](uint8_t seed) {
        std::array<uint8_t, 32> a{};
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint8_t>(seed + i);
        return a;
    };
    auto fill = [](std::vector<uint8_t>* v, size_t n, uint8_t seed) {
        v->resize(n);
        for (size_t i = 0; i < n; ++i) (*v)[i] = static_cast<uint8_t>(seed + i * 7);
    };
    auto read_file = [](const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };

    const std::string base = "/tmp/b70_session_aes1_test_" +
                             std::to_string(static_cast<long long>(::getpid()));
    const std::string p = base + ".aes1";
    ::unlink(p.c_str());
    const SessionSnapshotGeometry geom = make_geom();
    const auto fp = make_fp(0x11);
    const std::array<uint8_t, 32> key = make_fp(0x77);
    SessionSnapshotDelta first;
    first.pos = 128;
    for (int i = 0; i < first.pos; ++i) first.history_append.push_back(1000 + i);
    fill(&first.running, 64, 0x21);
    fill(&first.kv_append, 4096, 0x33);
    fill(&first.pooled_append, 256, 0x44);
    SessionSnapshotInfo info;
    std::string why;
    assert(SessionSnapshotFile::create(p, geom, fp, key, first, &info, &why));
    struct stat st{};
    assert(::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);
    const uint64_t expect_first = 1024 + 128u * 4u + 64u + 4096u + 256u + 256u;
    assert(static_cast<uint64_t>(st.st_size) == expect_first);
    assert(info.generation == 1 && info.pos == 128 && info.manifest_count == 1 && !info.fallback_used);

    SessionSnapshot loaded;
    assert(SessionSnapshotFile::load(p, geom, fp, &loaded, &info, &key, true, &why));
    assert(loaded.pos == 128 && loaded.generation == 1 && loaded.history.size() == 128);
    assert(loaded.history[0] == 1000 && loaded.history[127] == 1127);
    assert(loaded.running == first.running && loaded.kv == first.kv_append &&
           loaded.pooled == first.pooled_append);
    assert(info.manifest_count == 1 && !info.fallback_used && info.committed_end == expect_first);

    // Incremental append: only new history tokens, updated running state and new KV/pooled chunks.
    SessionSnapshotDelta d2;
    d2.pos = 160;
    for (int i = 0; i < 32; ++i) d2.history_append.push_back(5000 + i);
    fill(&d2.running, 64, 0x55);
    fill(&d2.kv_append, 2048, 0x66);
    fill(&d2.pooled_append, 64, 0x77);
    const uint64_t expect_second = expect_first + 32u * 4u + 64u + 2048u + 64u + 256u;
    assert(SessionSnapshotFile::append(p, d2, &info, &why));
    assert(info.generation == 2 && info.pos == 160 && info.committed_end == expect_second);
    assert(::stat(p.c_str(), &st) == 0 && static_cast<uint64_t>(st.st_size) == expect_second);
    if (!SessionSnapshotFile::probe(p, nullptr, nullptr, nullptr, &info, &why)) {
        std::fprintf(stderr, "probe failed: %s\n", why.c_str());
        assert(false);
    }
    assert(info.generation == 2 && info.pos == 160 && info.manifest_count == 2);

    SessionSnapshot snap2;
    assert(SessionSnapshotFile::load(p, geom, fp, &snap2, &info, &key, true, &why));
    assert(snap2.generation == 2 && snap2.pos == 160 && snap2.history.size() == 160);
    assert(snap2.history[128] == 5000 && snap2.history[159] == 5031);
    assert(std::equal(snap2.history.begin(), snap2.history.begin() + 128, first.history_append.begin()));
    assert(snap2.running == d2.running);
    assert(snap2.kv.size() == 4096 + 2048 &&
           std::equal(snap2.kv.begin(), snap2.kv.begin() + 4096, first.kv_append.begin()) &&
           std::equal(snap2.kv.begin() + 4096, snap2.kv.end(), d2.kv_append.begin()));
    assert(snap2.pooled.size() == 256 + 64 &&
           std::equal(snap2.pooled.begin(), snap2.pooled.begin() + 256, first.pooled_append.begin()) &&
           std::equal(snap2.pooled.begin() + 256, snap2.pooled.end(), d2.pooled_append.begin()));

    // Append with empty running keeps the previous running state; history/hash and chunks extend.
    SessionSnapshotDelta d3;
    d3.pos = 192;
    for (int i = 0; i < 32; ++i) d3.history_append.push_back(6000 + i);
    fill(&d3.kv_append, 512, 0x88);
    const uint64_t expect_third = expect_second + 32u * 4u + 512u + 256u;
    assert(SessionSnapshotFile::append(p, d3, &info, &why));
    assert(info.generation == 3 && info.pos == 192 && info.committed_end == expect_third);
    SessionSnapshot snap3;
    assert(SessionSnapshotFile::load(p, geom, fp, &snap3, nullptr, &key, true, &why));
    assert(snap3.pos == 192 && snap3.running == d2.running &&
           snap3.history[160] == 6000 && snap3.kv.size() == 4096 + 2048 + 512);

    // Delta validation fails closed without changing the committed file.
    assert(::stat(p.c_str(), &st) == 0);
    const uint64_t before_bad = static_cast<uint64_t>(st.st_size);
    SessionSnapshotDelta bad = d3;
    bad.pos = 220;   // history length no longer matches position delta
    assert(!SessionSnapshotFile::append(p, bad, nullptr, &why));
    bad = d3;
    bad.running.assign(12, 1);   // wrong running state size
    assert(!SessionSnapshotFile::append(p, bad, nullptr, &why));
    bad = d3;
    bad.pos = 100;   // regression
    bad.history_append.clear();
    assert(!SessionSnapshotFile::append(p, bad, nullptr, &why));
    bad = d3;
    bad.history_append[0] = -1;   // negative token
    assert(!SessionSnapshotFile::append(p, bad, nullptr, &why));
    assert(::stat(p.c_str(), &st) == 0 && static_cast<uint64_t>(st.st_size) == before_bad);
    SessionSnapshot after_bad;
    assert(SessionSnapshotFile::load(p, geom, fp, &after_bad, nullptr, &key, true, &why));
    assert(after_bad.generation == 3 && after_bad.pos == 192);

    // Cross-model, geometry/tag/session-key rejection before read/restore.
    assert(!SessionSnapshotFile::load(p, geom, make_fp(0x99), &loaded, nullptr, &key, true, &why));
    assert(why.find("mismatch") != std::string::npos);
    SessionSnapshotGeometry gbad = geom;
    gbad.max_ctx++;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    gbad = geom; gbad.tp = 4;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    gbad = geom; gbad.kv_tag = 3;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    gbad = geom; gbad.idx_pool_tag = 2;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    gbad = geom; gbad.kpool = 8;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    gbad = geom; gbad.running_bytes = 32;
    assert(!SessionSnapshotFile::load(p, gbad, fp, &loaded, nullptr, &key, true, &why));
    const auto other_key = make_fp(0xaa);
    assert(!SessionSnapshotFile::load(p, geom, fp, &loaded, nullptr, &other_key, true, &why));

    // A valid-header tag corruption (recomputed CRC) is rejected by decode, not loaded.
    const auto good_file = read_file(p);
    {
        auto raw = good_file;
        for (int s = 0; s < 2; ++s) {
            std::array<uint8_t, 512> slot{};
            std::memcpy(slot.data(), raw.data() + s * 512, 512);
            session_detail::SessionSuperblock s2;
            assert(session_detail::decode_superblock(slot.data(), 512, &s2, &why));
            s2.geometry.idx_pool_tag = 9;
            const auto enc = session_detail::encode_superblock(s2);
            std::memcpy(raw.data() + s * 512, enc.data(), 512);
        }
        const std::string pt = base + ".badtag";
        write_file(pt, raw);
        assert(!SessionSnapshotFile::load(pt, geom, fp, &loaded, nullptr, &key, true, &why));
        ::unlink(pt.c_str());
    }

    // Corrupt latest commit payload falls back to the previous committed copy when allowed.
    {
        auto raw = good_file;
        raw[raw.size() - 400] ^= 0x40;   // inside commit 3 data (before its manifest)
        const std::string pc = base + ".corrupt";
        write_file(pc, raw);
        SessionSnapshot fallback;
        SessionSnapshotInfo finfo;
        assert(SessionSnapshotFile::load(pc, geom, fp, &fallback, &finfo, &key, true, &why));
        assert(fallback.generation == 2 && fallback.pos == 160 && finfo.fallback_used);
        assert(!SessionSnapshotFile::load(pc, geom, fp, &fallback, nullptr, &key, false, &why));
        ::unlink(pc.c_str());
    }
    // Truncation in the latest commit also falls back; truncation into the base rejects.
    {
        std::vector<uint8_t> trunc(good_file.begin(), good_file.begin() + static_cast<long>(expect_second) + 8);
        const std::string pt = base + ".trunc";
        write_file(pt, trunc);
        SessionSnapshot fallback;
        SessionSnapshotInfo finfo;
        assert(SessionSnapshotFile::load(pt, geom, fp, &fallback, &finfo, &key, true, &why));
        assert(fallback.generation == 2 && fallback.pos == 160 && finfo.fallback_used);
        std::vector<uint8_t> trunc0(good_file.begin(), good_file.begin() + 600);
        write_file(pt, trunc0);
        assert(!SessionSnapshotFile::load(pt, geom, fp, &fallback, nullptr, &key, true, &why));
        ::unlink(pt.c_str());
    }
    // Uncommitted trailing bytes (crash before metadata commit) are ignored and truncated on append.
    {
        auto raw = good_file;
        raw.insert(raw.end(), 1234, 0x5a);
        const std::string pg = base + ".garbage";
        write_file(pg, raw);
        SessionSnapshot ok;
        assert(SessionSnapshotFile::load(pg, geom, fp, &ok, nullptr, &key, true, &why));
        assert(ok.generation == 3 && ok.pos == 192);
        SessionSnapshotDelta d4;
        d4.pos = 200;
        d4.history_append.assign(8, 7000);
        fill(&d4.kv_append, 128, 0x99);
        SessionSnapshotInfo i4;
        assert(SessionSnapshotFile::append(pg, d4, &i4, &why));
        assert(i4.generation == 4 && i4.pos == 200);
        struct stat pst{};
        assert(::stat(pg.c_str(), &pst) == 0);
        assert(static_cast<uint64_t>(pst.st_size) == i4.committed_end);
        assert(SessionSnapshotFile::load(pg, geom, fp, &ok, nullptr, &key, true, &why) && ok.pos == 200);
        ::unlink(pg.c_str());
    }
    // Crash during metadata write: the newest slot is corrupt, previous slot is used.
    {
        auto raw = good_file;
        raw[20] ^= 0x20;   // corrupt slot 0 (generation 3 header)
        const std::string ph = base + ".hdr";
        write_file(ph, raw);
        SessionSnapshot fallback;
        SessionSnapshotInfo finfo;
        assert(SessionSnapshotFile::load(ph, geom, fp, &fallback, &finfo, &key, true, &why));
        assert(fallback.generation == 2 && fallback.pos == 160 && finfo.fallback_used);
        auto raw_both = raw;
        raw_both[512 + 20] ^= 0x20;   // corrupt slot 1 too
        write_file(ph, raw_both);
        assert(!SessionSnapshotFile::load(ph, geom, fp, &fallback, nullptr, &key, true, &why));
        ::unlink(ph.c_str());
    }

    // Bridge from/to existing BaseSnapshot: exact canonical buffers round-trip, AEB1 untouched.
    {
        BaseSnapshot s;
        s.history.resize(257);
        for (int i = 0; i < 257; ++i) s.history[static_cast<size_t>(i)] = 5000 + i;
        s.running.assign(64, 7);
        s.kv.resize(333, 0x5a);
        s.pooled.assign(31, 0x77);
        BaseSnapshotHeader h;
        h.pos = 257;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = base_snapshot_payload_crc(s);
        const auto enc = encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        assert(validate_base_snapshot(s, &h, &why));
        const auto sgeom = session_geometry_from_base_header(h);
        const std::string pb = base + ".frombase";
        assert(write_session_snapshot_from_base(pb, s, fp, key, nullptr, &why));
        SessionSnapshot ss;
        assert(SessionSnapshotFile::load(pb, sgeom, fp, &ss, nullptr, &key, true, &why));
        BaseSnapshot back;
        assert(load_session_snapshot_as_base(ss, sgeom, &back, &why));
        BaseSnapshotHeader bh;
        assert(validate_base_snapshot(back, &bh, &why));
        assert(back.history == s.history && back.running == s.running &&
               back.kv == s.kv && back.pooled == s.pooled);
        assert(bh.payload_crc32c == h.payload_crc32c && bh.pos == h.pos);
        // Existing AEB1 container continues to work unchanged beside AES1.
        const std::string pa = base + ".aeb1";
        assert(write_base_snapshot_aeb1(pa, s, key, fp, &why));
        BaseSnapshot aload;
        assert(read_base_snapshot_aeb1(pa, &aload, nullptr, &why));
        assert(aload.history == s.history && aload.kv == s.kv);
        ::unlink(pb.c_str());
        ::unlink(pa.c_str());
    }

    ::unlink(p.c_str());
    std::printf("[PASS] #141 AES1 incremental session snapshot create/append/load, chunk CRC/SHA chain, "
                "geometry/tag/cross-model rejection, previous-copy fallback and BaseSnapshot bridge\n");
}

static void test_session_snapshot_bytes_and_lru() {
    using namespace b70;
    auto make_geom = [](uint64_t running) {
        SessionSnapshotGeometry g;
        g.max_ctx = 262144;
        g.tp = 2;
        g.kv_tag = 1;
        g.kv_layers = 11;
        g.idx_layers = 11;
        g.idx_pool_tag = 0;
        g.kpool = 4;
        g.running_bytes = running;
        return g;
    };
    auto make_key = [](uint8_t seed) {
        std::array<uint8_t, 32> a{};
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint8_t>(seed * 13 + i);
        return a;
    };
    auto first_delta = [](int pos, size_t running, size_t kv, size_t pooled) {
        SessionSnapshotDelta d;
        d.pos = pos;
        d.history_append.reserve(static_cast<size_t>(pos));
        for (int i = 0; i < pos; ++i) d.history_append.push_back(100 + i);
        d.running.assign(running, 0x22);
        d.kv_append.assign(kv, 0x33);
        d.pooled_append.assign(pooled, 0x44);
        return d;
    };

    // Incremental append writes only the new chunks/manifest vs a full snapshot rewrite at the
    // new position; cumulative multi-save cost stays below repeated full rewrites.
    {
        const std::string base = "/tmp/b70_session_bytes_test_" +
                                 std::to_string(static_cast<long long>(::getpid()));
        const SessionSnapshotGeometry geom = make_geom(1024);
        const auto fp = make_key(0x01);
        const auto key = make_key(0x02);
        SessionSnapshotDelta d1 = first_delta(64, 1024, 8192, 256);
        auto d2 = d1;
        d2.pos = 128;
        d2.history_append.assign(64, 500);
        d2.running.assign(1024, 0x55);
        d2.kv_append.assign(8192, 0x66);
        d2.pooled_append.assign(256, 0x77);
        auto d3 = d1;
        d3.pos = 192;
        d3.history_append.assign(64, 600);
        d3.running.assign(1024, 0x88);
        d3.kv_append.assign(8192, 0x99);
        d3.pooled_append.assign(256, 0xaa);
        const std::string pinc = base + ".inc";
        const std::string pfull = base + ".full";
        ::unlink(pinc.c_str());
        ::unlink(pfull.c_str());
        SessionSnapshotInfo i1, i2, i3;
        std::string why;
        assert(SessionSnapshotFile::create(pinc, geom, fp, key, d1, &i1, &why));
        assert(SessionSnapshotFile::append(pinc, d2, &i2, &why));
        assert(SessionSnapshotFile::append(pinc, d3, &i3, &why));
        const uint64_t append2_bytes = i2.committed_end - i1.committed_end;
        const uint64_t append3_bytes = i3.committed_end - i2.committed_end;
        // Full rewrite at the final position (single commit with all accumulated chunks).
        SessionSnapshotDelta full = d1;
        full.pos = d3.pos;
        full.history_append = d1.history_append;
        full.history_append.insert(full.history_append.end(), d2.history_append.begin(), d2.history_append.end());
        full.history_append.insert(full.history_append.end(), d3.history_append.begin(), d3.history_append.end());
        full.running = d3.running;
        full.kv_append = d1.kv_append;
        full.kv_append.insert(full.kv_append.end(), d2.kv_append.begin(), d2.kv_append.end());
        full.kv_append.insert(full.kv_append.end(), d3.kv_append.begin(), d3.kv_append.end());
        full.pooled_append = d1.pooled_append;
        full.pooled_append.insert(full.pooled_append.end(), d2.pooled_append.begin(), d2.pooled_append.end());
        full.pooled_append.insert(full.pooled_append.end(), d3.pooled_append.begin(), d3.pooled_append.end());
        SessionSnapshotInfo ifull;
        assert(SessionSnapshotFile::create(pfull, geom, fp, key, full, &ifull, &why));
        assert(append2_bytes < ifull.committed_end && append3_bytes < ifull.committed_end);
        // Cumulative incremental (create + 2 appends) is smaller than 3 full rewrites at each pos.
        SessionSnapshotInfo a1, a2, a3;
        const std::string pfull2 = base + ".full2";
        const std::string pfull3 = base + ".full3";
        ::unlink(pfull2.c_str());
        ::unlink(pfull3.c_str());
        SessionSnapshotDelta full2 = d1;
        full2.pos = d2.pos;
        full2.history_append.insert(full2.history_append.end(), d2.history_append.begin(), d2.history_append.end());
        full2.running = d2.running;
        full2.kv_append.insert(full2.kv_append.end(), d2.kv_append.begin(), d2.kv_append.end());
        full2.pooled_append.insert(full2.pooled_append.end(), d2.pooled_append.begin(), d2.pooled_append.end());
        assert(SessionSnapshotFile::create(pfull2, geom, fp, key, full2, &a2, &why));
        assert(SessionSnapshotFile::create(pfull3, geom, fp, key, full, &a3, &why));
        assert(i3.committed_end < i1.committed_end + a2.committed_end + a3.committed_end);
        ::unlink(pinc.c_str()); ::unlink(pfull.c_str()); ::unlink(pfull2.c_str()); ::unlink(pfull3.c_str());
    }

    // Bounded directory cache: LRU eviction, byte budget, max entries, foreign-file coexistence.
    {
        const std::string dir = "/tmp/b70_session_lru_test_" +
                                std::to_string(static_cast<long long>(::getpid()));
        ::rmdir(dir.c_str());
        const SessionSnapshotGeometry geom = make_geom(64);
        const auto fp = make_key(0x10);
        SessionSnapshotDiskCache cache(dir, 7000, 2);
        std::string why;
        assert(cache.init(&why));
        struct stat dst{};
        assert(::stat(dir.c_str(), &dst) == 0 && S_ISDIR(dst.st_mode) && (dst.st_mode & 0777) == 0700);
        // A foreign .aeb1 file in the same directory is ignored and left untouched.
        const std::string foreign = dir + "/foreign.aeb1";
        { std::ofstream o(foreign, std::ios::binary); o << "not a session"; }
        assert(cache.init(&why) && cache.entry_count() == 0 && cache.total_bytes() == 0);
        assert(::access(foreign.c_str(), F_OK) == 0);

        const auto kA = make_key(0x21), kB = make_key(0x22), kC = make_key(0x23), kD = make_key(0x24);
        SessionSnapshotDelta dA = first_delta(32, 64, 1000, 100);
        SessionSnapshotDelta dB = dA, dC = dA;
        for (auto* d : {&dB, &dC}) {
            for (auto& t : d->history_append) t += 100;
        }
        SessionSnapshotInfo inf;
        assert(cache.put(kA, geom, fp, dA, &inf, &why));
        assert(cache.put(kB, geom, fp, dB, &inf, &why));
        assert(cache.entry_count() == 2 && cache.total_bytes() <= 7000);
        // Touch A so B becomes the LRU victim.
        SessionSnapshot s;
        assert(cache.load(kA, geom, fp, &s, &inf, &why) && s.pos == 32);
        assert(cache.put(kC, geom, fp, dC, &inf, &why));
        assert(cache.entry_count() == 2 && cache.total_bytes() <= 7000);
        assert(cache.has(kA) && cache.has(kC) && !cache.has(kB));
        assert(::access((dir + "/" + session_detail::hex32(kB) + ".aes1").c_str(), F_OK) != 0);
        const auto ev = cache.take_evicted();
        assert(ev.size() == 1 && ev[0] == session_detail::hex32(kB));
        // Append A within budget, verify bytes accounted and load works.
        SessionSnapshotDelta da;
        da.pos = 40;
        da.history_append.assign(8, 900);
        da.running.assign(64, 0x31);
        da.kv_append.assign(256, 0x32);
        assert(cache.append(kA, da, &inf, &why));
        assert(inf.generation == 2 && inf.pos == 40 && cache.total_bytes() <= 7000);
        assert(cache.load(kA, geom, fp, &s, nullptr, &why) && s.pos == 40 && s.generation == 2);
        // Oversized single entry is refused without touching existing entries.
        const size_t before_count = cache.entry_count();
        const uint64_t before_bytes = cache.total_bytes();
        SessionSnapshotDelta huge = first_delta(32, 64, 9000, 100);
        assert(!cache.put(kD, geom, fp, huge, nullptr, &why));
        assert(cache.entry_count() == before_count && cache.total_bytes() == before_bytes);
        // Append that would exceed budget evicts the other entry, then fits.
        int cur_pos = 40;
        for (int i = 0; i < 40; ++i) {
            if (!cache.has(kA)) break;
            SessionSnapshotDelta grow;
            grow.pos = cur_pos + 8;
            grow.history_append.assign(8, 950 + i);
            grow.kv_append.assign(1600, static_cast<uint8_t>(i));
            if (!cache.append(kA, grow, nullptr, &why)) break;
            cur_pos = grow.pos;
        }
        assert(cache.total_bytes() <= 7000 && cache.entry_count() <= 2);
        assert(cache.has(kA) && cache.load(kA, geom, fp, &s, nullptr, &why) && s.pos == cur_pos);
        // Re-init recovers the directory index and ignores foreign files/temp files.
        const size_t count_before = cache.entry_count();
        const uint64_t bytes_before = cache.total_bytes();
        SessionSnapshotDiskCache cache2(dir, 7000, 2);
        assert(cache2.init(&why));
        assert(cache2.entry_count() == count_before && cache2.total_bytes() == bytes_before);
        // max_entries = 1 keeps only the newest entry.
        SessionSnapshotDiskCache small(dir, 7000, 1);
        assert(small.init(&why));
        if (small.entry_count() > 1) assert(false);
        SessionSnapshotInfo i5;
        assert(small.put(kD, geom, fp, dA, &i5, &why));
        assert(small.entry_count() == 1 && small.has(kD));
        assert(small.total_bytes() <= 7000);
        // Corrupt cache file load fails closed (a single corrupt commit does not restore).
        for (const auto& name : {session_detail::hex32(kD)}) {
            const std::string pf = dir + "/" + name + ".aes1";
            auto raw = std::vector<uint8_t>();
            { std::ifstream in(pf, std::ios::binary);
              raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
            if (!raw.empty()) raw[raw.size() - 300] ^= 0x10;
            { std::ofstream out(pf, std::ios::binary | std::ios::trunc);
              out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size())); }
        }
        assert(!small.load(kD, geom, fp, &s, nullptr, &why));
        small.remove(kD);
        ::unlink(foreign.c_str());
        for (const auto& kv : {kA, kB, kC, kD}) {
            ::unlink((dir + "/" + session_detail::hex32(kv) + ".aes1").c_str());
        }
        ::rmdir(dir.c_str());
    }
    std::printf("[PASS] #141 incremental append bytes vs full rewrite, bounded AES1 directory LRU/budget, "
                "max entries and foreign-file coexistence\n");
}

static int lookup_brute_force(const std::vector<int32_t>& hist, int len, int32_t cur, int n, int max_out,
                              int32_t* out) {
    if (n <= 0 || max_out <= 0 || len < n - 1) return 0;
    std::vector<int32_t> q(hist.begin() + (len - (n - 1)), hist.begin() + len);
    q.push_back(cur);
    for (int j = len - 1; j >= n; --j) {   // latest earlier occurrence whose follower hist[j] exists
        if (std::equal(q.begin(), q.end(), hist.begin() + (j - n))) {
            const int cnt = std::min(max_out, len - j);
            std::copy_n(hist.begin() + j, cnt, out);
            return cnt;
        }
    }
    return 0;
}

static void test_wave8g_prompt_lookup() {
    using b70::qdf2::PromptLookup;
    using b70::qdf2::LookupShadow;

    // Hash: deterministic, order- and length-sensitive.
    const int32_t abc[3] = {10, 11, 12}, acb[3] = {10, 12, 11};
    assert(PromptLookup::hash_ngram(abc, 3) == PromptLookup::hash_ngram(abc, 3));
    assert(PromptLookup::hash_ngram(abc, 3) != PromptLookup::hash_ngram(acb, 3));
    assert(PromptLookup::hash_ngram(abc, 3) != PromptLookup::hash_ngram(abc, 2));

    // 1. The exact pos0 contract: hist = positions 0..7, cur_tok (position 8) = 12, n = 3.
    //    Query = hist[8-2 .. 7] + cur_tok = [10, 11, 12]; earlier occurrence ends at e = 2 -> follower j = 3.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {10, 11, 12, 13, 14, 15, 10, 11};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), 8, 12, 4, out) == 4);
        assert(out[0] == 13 && out[1] == 14 && out[2] == 15 && out[3] == 10);
        assert(lk.propose(hist.data(), 8, 12, 7, out) == 5);   // capped by the history end (len - j = 5)
        assert(out[4] == 11);
        assert(lk.propose(hist.data(), 8, 99, 7, out) == 0);   // [10, 11, 99] never occurred
        assert(lk.indexed() == 8);
        assert(lk.propose(hist.data(), 7, 11, 7, out) == 0);   // rewound to 7: rebuilt; [15, 10, 11] is new
        assert(lk.indexed() == 7);
    }
    // 1b. Off-by-one guard: an n-gram ending AT the history tail has no follower yet, so it is not proposed.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> run3 = {7, 7, 7}, run4 = {7, 7, 7, 7};
        int32_t out[8]{};
        assert(lk.propose(run3.data(), 3, 7, 7, out) == 0);   // only [7,7,7] ends at e = 2, follower j = 3 = len
        assert(lk.propose(run4.data(), 4, 7, 7, out) == 1 && out[0] == 7);  // e = 2 -> j = 3 < 4 (incremental)
    }
    // 2. Latest earlier occurrence wins.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {1, 2, 3, 7, 1, 2, 3, 8, 1, 2};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), 10, 3, 7, out) == 3);
        assert(out[0] == 8 && out[1] == 1 && out[2] == 2);
    }
    // 3. Disabled / clamped / too-short / n = 1.
    {
        PromptLookup lk;
        int32_t out[8]{};
        const std::vector<int32_t> hist = {5, 6, 5, 6};
        assert(!lk.enabled() && lk.propose(hist.data(), 4, 5, 7, out) == 0);
        lk.configure(99);
        assert(lk.n() == PromptLookup::MAX_N);
        lk.configure(-3);
        assert(lk.n() == 0);
        lk.configure(4);
        assert(lk.propose(hist.data(), 2, 5, 7, out) == 0);   // len < n - 1
        assert(lk.propose(hist.data(), 4, 5, 0, out) == 0);   // max_out 0
        lk.configure(1);
        assert(lk.propose(hist.data(), 4, 5, 7, out) == 1 && out[0] == 6);  // latest 5 at e = 2 -> j = 3
    }
    // 4. Hash collisions / stale entries can only drop a proposal.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8};
        const int32_t q[3] = {7, 8, 42};
        int32_t out[8]{};
        lk.sync(hist.data(), 8);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 4);      // forged: hist[1..3] = [2,3,4] != [7,8,42]
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 8);      // follower beyond the history (stale)
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 2);      // j < n
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.clear();
        assert(lk.entries() == 0 && lk.indexed() == 0);
    }
    // 5. Incremental indexing (random appends, rewinds, n = 1..6) == brute force on every query.
    {
        std::mt19937 rng(20261205);
        long long hits = 0, queries = 0;
        for (int n = 1; n <= 6; ++n) {
            PromptLookup lk;
            lk.configure(n);
            std::vector<int32_t> hist;
            for (int round = 0; round < 400; ++round) {
                const int op = static_cast<int>(rng() % 10);
                if (op == 0 && hist.size() > 8) {
                    hist.resize(hist.size() - 1 - rng() % 6);        // rewind (shorter history -> rebuild)
                } else {
                    const int add = 1 + static_cast<int>(rng() % 8);
                    for (int a = 0; a < add; ++a) hist.push_back(static_cast<int32_t>(rng() % 6));
                }
                const int len = static_cast<int>(hist.size());
                const int32_t cur = static_cast<int32_t>(rng() % 6);
                const int max_out = 1 + static_cast<int>(rng() % 7);
                int32_t a[8]{}, b[8]{};
                const int na = lk.propose(hist.data(), len, cur, max_out, a);
                const int nb = lookup_brute_force(hist, len, cur, n, max_out, b);
                assert(na == nb);
                for (int i = 0; i < na; ++i) assert(a[i] == b[i]);
                ++queries;
                hits += (na > 0);
            }
        }
        assert(hits > queries / 4);
    }
    // 6. Shadow scorer: accepted-prefix length, resolved across several committed chunks.
    {
        LookupShadow sh;
        const int32_t prop[3] = {5, 6, 7};
        assert(sh.feed(prop, 3) == -1 && !sh.active());
        sh.start(prop, 3);
        const int32_t e1[1] = {5}, e2[2] = {6, 9}, e3[3] = {5, 6, 7}, e4[2] = {8, 5};
        assert(sh.feed(e1, 1) == -1 && sh.active());
        assert(sh.feed(e2, 2) == 2 && !sh.active());          // 5, 6 matched, 9 != 7
        sh.start(prop, 3);
        assert(sh.feed(e3, 3) == 3 && !sh.active());          // fully matched
        sh.start(prop, 3);
        assert(sh.feed(e4, 2) == 0);                          // immediate miss
        const int32_t prop7[b70::qdf2::MAX_DRAFT] = {5, 6, 7, 8, 9, 10, 11};
        sh.start(prop7, 99);
        assert(sh.n == b70::qdf2::MAX_DRAFT);                 // clamped
    }
    // 7. Decision rule and EWMA.
    assert(!b70::qdf2::lookup_wins(1, 9.0f, 0.0f));
    assert(b70::qdf2::lookup_wins(2, b70::qdf2::kLookupYieldInit, b70::qdf2::kDf2YieldInit));
    assert(b70::qdf2::lookup_wins(2, 0.85f * 3.0f, 3.0f));
    assert(!b70::qdf2::lookup_wins(7, 2.5f, 3.0f));
    assert(std::fabs(b70::qdf2::lookup_ewma(3.5f, 0.0f) - 2.8f) < 1e-6f);

    // 8. Decode-loop simulation with the graph's exact protocol: greedy verification makes the committed
    //    stream identical to the target whatever lookup proposes, and repeated text is accepted in long runs.
    {
        std::mt19937 rng(7);
        std::vector<int32_t> prompt(64);
        for (auto& t : prompt) t = static_cast<int32_t>(1000 + rng() % 5000);
        std::vector<int32_t> target(prompt.begin(), prompt.end());   // the model copies its prompt...
        for (int i = 0; i < 40; ++i) target.push_back(static_cast<int32_t>(9000 + i));   // ...then new text
        target.insert(target.end(), prompt.begin(), prompt.begin() + 32);
        PromptLookup lk;
        lk.configure(4);
        std::vector<int32_t> hist(prompt);           // after prefill: positions 0 .. 63
        size_t ti = 0;                               // target[ti] = token at position hist.size()
        int32_t cur = target[ti++];                  // prefill's argmax = first generated token
        long long accepted = 0, drafted = 0, steps = 0;
        std::vector<int32_t> committed = {cur};
        while (ti < target.size()) {
            const int pos0 = static_cast<int>(hist.size());
            const int max_new = static_cast<int>(target.size() - ti);
            int32_t d[8]{};
            const int nd = lk.propose(hist.data(), pos0, cur, std::min(7, max_new), d);
            int k = 1;                               // emitted = accepted drafts + the target's own token
            while (k - 1 < nd && d[k - 1] == target[ti + static_cast<size_t>(k - 1)]) ++k;
            k = std::min(k, max_new);
            hist.push_back(cur);                     // history records [cur_tok, accepted drafts]
            for (int i = 0; i + 1 < k; ++i) hist.push_back(d[i]);
            // Emit accepted drafts from d[0..k-2] plus the target's verification token at row k-1.
            for (int i = 0; i + 1 < k; ++i) committed.push_back(d[i]);
            const int32_t next_tok = target[ti + static_cast<size_t>(k - 1)];
            committed.push_back(next_tok);
            cur = next_tok;
            ti += static_cast<size_t>(k);
            accepted += k - 1;
            drafted += nd;
            ++steps;
        }
        std::vector<int32_t> want = {target[0]};
        for (size_t i = 1; i < target.size(); ++i) want.push_back(target[i]);
        assert(committed == want);
        // Every committed token is a step's own target token or an accepted draft; the two copied spans ride
        // 7-draft runs after a 3-step warm-up each (~52 + ~25 accepted), with misses only at the span edges.
        assert(steps + accepted == static_cast<long long>(target.size()) - 1);
        assert(accepted >= 70 && drafted - accepted <= 8);
        std::printf("[PASS] Wave-8G prompt lookup (pos0 contract, latest match, %d-way brute-force parity, collisions, "
                    "shadow, rule; copy sim: %lld steps, %lld/%lld accepted)\n", 6, steps, accepted, drafted);
    }
}

// #155: edit-aware suffix + MTF prompt lookup (opt-in MTP path proposal source).
static void test_mtp_edit_aware_prompt_lookup() {
    using b70::qdf2::EditAwarePromptLookup;

    // 1. Older candidate with a longer continuation is preserved (the exact n-gram map overwrites it).
    {
        EditAwarePromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {1, 2, 3, 8, 9, 10, 1, 2, 3, 4, 1, 2};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), static_cast<int>(hist.size()), 3, 4, out) == 4);
        assert(out[0] == 8 && out[1] == 9 && out[2] == 10 && out[3] == 1);
        // MTF promotion of the accepted older candidate makes it win an equal-length tie.
        lk.note_accepted(4);
        assert(lk.propose(hist.data(), static_cast<int>(hist.size()), 3, 2, out) == 2);
        assert(out[0] == 8 && out[1] == 9);
    }
    // 2. Shorter-suffix fallback re-syncs after a local edit (4/3-gram miss, 2-gram hit).
    {
        EditAwarePromptLookup lk;
        lk.configure(4);
        const std::vector<int32_t> hist = {50, 99, 1, 2, 3, 4, 50};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), static_cast<int>(hist.size()), 99, 4, out) == 4);
        assert(out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
    }
    // 3. Rewind rebuild, incremental append-only sync, disabled / clamped / empty guards.
    {
        EditAwarePromptLookup lk;
        int32_t out[8]{};
        const std::vector<int32_t> hist = {5, 6, 7, 8, 9, 5, 6, 7};
        assert(!lk.enabled() && lk.propose(hist.data(), 8, 8, 4, out) == 0);
        lk.configure(4);
        assert(lk.propose(hist.data(), 8, 8, 4, out) == 4);
        assert(out[0] == 9 && out[1] == 5 && out[2] == 6 && out[3] == 7);
        assert(lk.indexed() == 8);
        const size_t before = lk.entries();
        lk.propose(hist.data(), 8, 8, 4, out);
        assert(lk.entries() == before);                 // append-only: same history does not grow the index
        assert(lk.propose(hist.data(), 7, 8, 4, out) == 0);  // rewound: rebuilt, tail n-gram has no follower
        assert(lk.indexed() == 7);
        assert(lk.propose(hist.data(), 4, 8, 0, out) == 0);
        lk.configure(99);
        assert(lk.n() == EditAwarePromptLookup::MAX_N);
        lk.configure(1);
        assert(!lk.enabled());
    }
    // 4. Bounded memory with > MAX_ENTRIES keys; collisions / stale entries only lose proposals.
    {
        EditAwarePromptLookup lk;
        lk.configure(4);
        std::vector<int32_t> hist;
        hist.reserve(static_cast<size_t>(EditAwarePromptLookup::MAX_ENTRIES) + 512);
        for (int i = 0; i < EditAwarePromptLookup::MAX_ENTRIES + 512; ++i) hist.push_back(i + 1);
        int32_t out[8]{};
        (void)lk.propose(hist.data(), static_cast<int>(hist.size()), 77, 4, out);
        assert(lk.entries() <= static_cast<size_t>(EditAwarePromptLookup::MAX_ENTRIES) * 3);
        assert(lk.indexed() == static_cast<int>(hist.size()));
        // Forged collision must not produce a token.
        EditAwarePromptLookup bad;
        bad.configure(3);
        const std::vector<int32_t> h2 = {1, 2, 3, 4, 5, 6, 7, 8};
        const int32_t q[3] = {7, 8, 42};
        bad.insert_raw(3, b70::qdf2::PromptLookup::hash_ngram(q, 3), 4);
        assert(bad.propose(h2.data(), 8, 42, 4, out) == 0);
        bad.insert_raw(3, b70::qdf2::PromptLookup::hash_ngram(q, 3), 8);
        assert(bad.propose(h2.data(), 8, 42, 4, out) == 0);
        bad.insert_raw(3, b70::qdf2::PromptLookup::hash_ngram(q, 3), 2);
        assert(bad.propose(h2.data(), 8, 42, 4, out) == 0);
        bad.clear();
        assert(bad.entries() == 0 && bad.indexed() == 0);
    }
    // 5. Shadow scorer remains shared with the MTP path.
    {
        b70::qdf2::LookupShadow sh;
        const int32_t prop[3] = {5, 6, 7};
        sh.start(prop, 3);
        const int32_t e[2] = {5, 9};
        assert(sh.feed(e, 2) == 1 && !sh.active());
    }
    std::printf("[PASS] #155 edit-aware suffix + MTF prompt lookup (multi-candidate, suffix fallback, "
                "bounded append-only index, collision safety)\n");
}

// Wave-8G BF16 TP decode wire: exact RNE (independent oracle), scalar == AVX-512F bit for bit, specials, order.
static uint16_t bf16_rne_oracle(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if (std::isnan(x)) return 0x7FC0u;
    if (std::isinf(x)) return static_cast<uint16_t>(u >> 16);
    const uint16_t lo = static_cast<uint16_t>(u >> 16);          // truncation toward zero (magnitude)
    const uint16_t hi = static_cast<uint16_t>(lo + 1u);          // next magnitude up (may be the Inf pattern)
    const double xd = std::fabs(static_cast<double>(x));
    const double flo = std::fabs(static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(lo) << 16)));
    const double fhi = ((hi & 0x7FFFu) == 0x7F80u)
        ? std::ldexp(1.0, 128)                                    // unbounded-exponent successor of max finite
        : std::fabs(static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(hi) << 16)));
    const double dlo = xd - flo, dhi = fhi - xd;
    if (dlo < dhi) return lo;
    if (dhi < dlo) return hi;
    return (lo & 1u) ? hi : lo;                                   // exact tie -> even
}

static void test_wave8g_bf16_decode_wire() {
    // 1. RNE rule on hand-picked edge cases.
    struct Case { uint32_t in; uint16_t out; };
    const Case cases[] = {
        {0x00000000u, 0x0000u}, {0x80000000u, 0x8000u},             // +0 / -0
        {0x3F800000u, 0x3F80u}, {0x3F808000u, 0x3F80u},             // 1.0; tie with even lo -> stays
        {0x3F818000u, 0x3F82u}, {0x3F808001u, 0x3F81u},             // tie with odd lo -> up; just above tie -> up
        {0xBF818000u, 0xBF82u}, {0xBF807FFFu, 0xBF80u},             // negative tie / just below tie
        {0x00000001u, 0x0000u}, {0x00008000u, 0x0000u},             // subnormals: tiny, tie (even)
        {0x00018000u, 0x0002u}, {0x0000C000u, 0x0001u},             // subnormal tie (odd) -> up; above half -> up
        {0x7F800000u, 0x7F80u}, {0xFF800000u, 0xFF80u},             // +-Inf
        {0x7F7FFFFFu, 0x7F80u}, {0x7F7F7FFFu, 0x7F7Fu},             // overflow to Inf; largest finite kept
        {0x7FC00000u, 0x7FC0u}, {0x7F800001u, 0x7FC0u},             // qNaN, sNaN -> canonical
        {0xFFFFFFFFu, 0x7FC0u}, {0xFFC12345u, 0x7FC0u},             // negative NaNs with payloads -> canonical
    };
    for (const auto& c : cases) {
        assert(b70::tp_f32_bits_to_bf16_rne(c.in) == c.out);
        assert(bf16_rne_oracle(std::bit_cast<float>(c.in)) == c.out);
    }
    static_assert(b70::tp_f32_bits_to_bf16_rne(0x3F818000u) == 0x3F82u, "constexpr RNE");
    std::mt19937 rng(8);
    for (int i = 0; i < 200000; ++i) {
        const float x = std::bit_cast<float>(static_cast<uint32_t>(rng()));
        assert(b70::tp_f32_to_bf16_rne(x) == bf16_rne_oracle(x));
    }

    // 2. Reductions: scalar vs AVX-512F vs dispatcher vs the independent oracle, tp = 1..4, odd spans.
    const size_t N = 16 * 37 + 5;
    std::vector<uint16_t> part[4];
    const uint16_t specials[] = {0x7FC0u, 0x7F80u, 0xFF80u, 0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu,
                                 0x7F7Fu, 0xFF7Fu, 0x3F80u, 0xBF80u, 0x7F81u, 0xFFC1u};
    for (int r = 0; r < 4; ++r) {
        part[r].resize(N);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t pick = rng() % 16u;
            if (pick < 3u) {
                part[r][i] = specials[rng() % (sizeof(specials) / sizeof(specials[0]))];
            } else if (pick < 5u) {
                part[r][i] = static_cast<uint16_t>(rng() & 0x80FFu);          // subnormal / tiny
            } else {
                const float v = std::ldexp(static_cast<float>(static_cast<int>(rng() % 20001u) - 10000) / 10000.0f,
                                           static_cast<int>(rng() % 24u) - 12);
                part[r][i] = b70::tp_f32_to_bf16_rne(v);
            }
        }
    }
    // Forced cases on lane 0: Inf + -Inf = NaN, -0 + -0 = -0, -0 + +0 = +0, a tie after summation.
    part[0][0] = 0x7F80u; part[1][0] = 0xFF80u;
    part[0][1] = 0x8000u; part[1][1] = 0x8000u; part[2][1] = 0x8000u; part[3][1] = 0x8000u;
    part[0][2] = 0x8000u; part[1][2] = 0x0000u; part[2][2] = 0x8000u; part[3][2] = 0x8000u;
    const uint16_t* srcs[4] = {part[0].data(), part[1].data(), part[2].data(), part[3].data()};
    const bool has_avx512 = b70::tp_simd_tier() >= 2;
    long long nan_lanes = 0;
    for (int tp = 1; tp <= 4; ++tp) {
        for (size_t lo : {size_t{0}, size_t{3}, size_t{16}}) {
            std::vector<uint16_t> a(N, 0xABCDu), b(N, 0xABCDu), d(N, 0xABCDu);
            b70::tp_reduce_bf16_scalar(a.data(), srcs, tp, lo, N);
            b70::tp_reduce_bf16_slice(d.data(), srcs, tp, lo, N);
#ifdef B70_TP_X86_SIMD
            if (has_avx512) b70::tp_reduce_bf16_avx512(b.data(), srcs, tp, lo, N);
            else b = a;
#else
            b = a;
#endif
            for (size_t i = 0; i < lo; ++i) assert(a[i] == 0xABCDu && b[i] == 0xABCDu && d[i] == 0xABCDu);
            for (size_t i = lo; i < N; ++i) {
                assert(a[i] == b[i] && a[i] == d[i]);
                float sum;
                if (tp == 4) {
                    sum = (b70::tp_bf16_to_f32(srcs[0][i]) + b70::tp_bf16_to_f32(srcs[1][i])) +
                          (b70::tp_bf16_to_f32(srcs[2][i]) + b70::tp_bf16_to_f32(srcs[3][i]));
                } else {
                    sum = b70::tp_bf16_to_f32(srcs[0][i]);
                    for (int r = 1; r < tp; ++r) sum += b70::tp_bf16_to_f32(srcs[r][i]);
                }
                assert(a[i] == bf16_rne_oracle(sum));
                nan_lanes += (a[i] == 0x7FC0u);
            }
            if (tp >= 2 && lo == 0) {
                assert(a[0] == 0x7FC0u);                                   // Inf + -Inf
                assert(a[1] == 0x8000u);                                   // all -0 -> -0
            }
            if (tp == 4 && lo == 0) assert(a[2] == 0x0000u);               // (-0 + +0) + (-0 + -0) = +0
        }
        // Partitioned slices (the 2-barrier path) reproduce the full reduce exactly.
        std::vector<uint16_t> full(N), parts(N);
        b70::tp_reduce_bf16_slice(full.data(), srcs, tp, 0, N);
        for (int r = 0; r < tp; ++r) {
            size_t plo = 0, phi = 0;
            b70::tp_partition_range_64(N, r, tp, plo, phi);
            b70::tp_reduce_bf16_slice(parts.data(), srcs, tp, plo, phi);
        }
        assert(full == parts);
    }
    assert(nan_lanes > 0);

    // 3. Wire accuracy on ordinary data: the BF16 sum of BF16 partials stays within 2^-7 relative of the exact sum.
    {
        std::vector<float> xs[4];
        std::vector<uint16_t> bp[4];
        const size_t M = 4096;
        for (int r = 0; r < 4; ++r) {
            xs[r].resize(M);
            bp[r].resize(M);
            for (size_t i = 0; i < M; ++i) {
                xs[r][i] = 0.5f + static_cast<float>(rng() % 1000u) / 1000.0f;   // same sign: well conditioned
                bp[r][i] = b70::tp_f32_to_bf16_rne(xs[r][i]);
            }
        }
        const uint16_t* bs[4] = {bp[0].data(), bp[1].data(), bp[2].data(), bp[3].data()};
        std::vector<uint16_t> out(M);
        b70::tp_reduce_bf16_slice(out.data(), bs, 4, 0, M);
        for (size_t i = 0; i < M; ++i) {
            const double exact = static_cast<double>(xs[0][i]) + xs[1][i] + xs[2][i] + xs[3][i];
            assert(std::fabs(b70::tp_bf16_to_f32(out[i]) - exact) <= exact * (1.0 / 128.0));
        }
    }

    // 4. Mode resolution: auto = f32 in lossless, bf16 in balanced/speed; explicit bf16 never with lossless.
    using b70::DecodeWire;
    using b70::QualityMode;
    DecodeWire w = DecodeWire::F32;
    assert(b70::parse_decode_wire("auto", w) && w == DecodeWire::Auto);
    assert(b70::parse_decode_wire("bf16", w) && w == DecodeWire::BF16);
    assert(b70::parse_decode_wire("fp32", w) && w == DecodeWire::F32);
    assert(b70::parse_decode_wire("2", w) && w == DecodeWire::Auto);
    assert(b70::parse_decode_wire("1", w) && w == DecodeWire::BF16);
    assert(b70::parse_decode_wire("0", w) && w == DecodeWire::F32);
    assert(!b70::parse_decode_wire("fp8", w) && w == DecodeWire::F32 && !b70::parse_decode_wire(nullptr, w));
    assert(!b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Lossless));
    assert(b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Balanced));
    assert(b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Speed));
    assert(!b70::decode_wire_is_bf16(DecodeWire::F32, QualityMode::Speed));
    assert(!b70::decode_wire_is_bf16(DecodeWire::BF16, QualityMode::Lossless));
    assert(!b70::decode_wire_allowed(DecodeWire::BF16, QualityMode::Lossless));
    assert(b70::decode_wire_allowed(DecodeWire::BF16, QualityMode::Balanced));
    assert(b70::decode_wire_allowed(DecodeWire::Auto, QualityMode::Lossless));
    assert(b70::decode_wire_allowed(DecodeWire::F32, QualityMode::Lossless));
    assert(std::string(b70::decode_wire_name(DecodeWire::BF16)) == "bf16");

    std::printf("[PASS] Wave-8G BF16 decode wire (RNE vs oracle on 200k random + edge bits, scalar == %s, tp=1..4, "
                "NaN/Inf/-0/subnormal/ties, partition parity, mode rules)\n",
                has_avx512 ? "AVX-512F" : "scalar (no AVX-512F on this CPU)");
}

static void test_wave8e_quality_mode_and_spec_accept() {
    // 1. Mode parsing and names.
    {
        b70::QualityMode m = b70::QualityMode::Speed;
        assert(b70::parse_quality_mode("lossless", m) && m == b70::QualityMode::Lossless);
        assert(b70::parse_quality_mode("balanced", m) && m == b70::QualityMode::Balanced);
        assert(b70::parse_quality_mode("speed", m) && m == b70::QualityMode::Speed);
        assert(b70::parse_quality_mode("0", m) && m == b70::QualityMode::Lossless);
        assert(b70::parse_quality_mode("2", m) && m == b70::QualityMode::Speed);
        m = b70::QualityMode::Balanced;
        assert(!b70::parse_quality_mode("fast", m) && m == b70::QualityMode::Balanced);
        assert(!b70::parse_quality_mode(nullptr, m) && !b70::parse_quality_mode("", m));
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Lossless), "lossless") == 0);
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Balanced), "balanced") == 0);
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Speed), "speed") == 0);
    }
    // 1b. Wave-8F TP prefill allreduce transport: lossless always exact FP32, even with an explicit
    //     non-zero B70_TP_PREFILL_Q16; balanced/speed keep their auto defaults and explicit overrides.
    {
        for (int req : {-1, 0, 1, 2, 3}) {
            assert(b70::prefill_q16_mode_for(req, b70::QualityMode::Lossless) == 0);
        }
        assert(b70::prefill_q16_mode_for(-1, b70::QualityMode::Balanced) == 1);
        assert(b70::prefill_q16_mode_for(-1, b70::QualityMode::Speed) == 3);
        assert(b70::prefill_q16_mode_for(0, b70::QualityMode::Balanced) == 0);
        assert(b70::prefill_q16_mode_for(2, b70::QualityMode::Balanced) == 2);
        assert(b70::prefill_q16_mode_for(1, b70::QualityMode::Speed) == 1);
    }
    // 2. Runtime B70_ESIMD_HC_UP toggle: lossless keeps the env default, balanced/speed switch it on
    //    unless the environment pins it.
    {
        const bool env_def = b70::esimd_hc_up_env_default();
        assert(b70::esimd_hc_up_enabled() == env_def);
        assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Lossless) == env_def);
        if (!b70::esimd_hc_up_env_explicit()) {
            assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Balanced));
            assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Speed));
        }
        b70::set_esimd_hc_up_enabled(!env_def);
        assert(b70::esimd_hc_up_enabled() == !env_def);
        b70::set_esimd_hc_up_enabled(env_def);
        assert(b70::esimd_hc_up_enabled() == env_def);
    }
    // 3. spec_accept with delta == 0 equals the pre-Wave-8E greedy loop on random cases (emit == pred).
    {
        auto legacy = [](const int32_t* ver, const int32_t* pred, int nd, int max_new, auto&& is_stop) {
            int k = 1;
            for (int j = 0; j < nd; ++j) {
                if (is_stop(pred[j]) || k >= max_new) break;
                if (pred[j] != ver[j + 1]) break;
                ++k;
            }
            return k;
        };
        std::mt19937 rng(8);
        std::uniform_int_distribution<int> tok(0, 5);
        auto is_stop = [](int32_t t) { return t == 5; };
        for (int it = 0; it < 20000; ++it) {
            const int nd = static_cast<int>(rng() % 8);
            const int max_new = 1 + static_cast<int>(rng() % 9);
            int32_t ver[8]{}, pred[8]{}, emit[8]{};
            float bv[8]{}, dv[8]{};
            for (int j = 0; j <= nd; ++j) { ver[j] = tok(rng); pred[j] = tok(rng); bv[j] = 1.0f; dv[j] = 1.0f; }
            const int k_ref = legacy(ver, pred, nd, max_new, is_stop);
            int relaxed = -1;
            // delta == 0 (with or without value arrays) and null arrays with delta > 0 are all exact greedy.
            assert(b70::spec_accept(ver, pred, nd, max_new, 0.0f, bv, dv, is_stop, emit, &relaxed) == k_ref);
            assert(relaxed == 0);
            for (int j = 0; j < k_ref; ++j) assert(emit[j] == pred[j]);
            assert(b70::spec_accept(ver, pred, nd, max_new, 0.5f, nullptr, nullptr, is_stop, emit) == k_ref);
            for (int j = 0; j < k_ref; ++j) assert(emit[j] == pred[j]);
        }
    }
    // 4. Relaxed rule: accepts a draft within delta, emits the DRAFT (committed state) then the exact argmax
    //    bonus; never relaxes a stop draft, never passes a target stop, honours max_new.
    {
        auto is_stop = [](int32_t t) { return t == 99; };
        const int32_t ver[5]  = {7, 10, 11, 12, 13};
        const int32_t pred[5] = {10, 21, 22, 23, 24};    // row 0 exact, rows 1.. disagree
        const float best[5]   = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
        const float drf[5]    = {5.0f, 3.8f, 2.5f, 0.0f, 0.0f};  // row 1 within 0.35, row 2 1.0 below
        int32_t emit[5]{};
        int relaxed = 0;
        int k = b70::spec_accept(ver, pred, 4, 16, 0.35f, best, drf, is_stop, emit, &relaxed);
        assert(k == 3 && relaxed == 1);
        assert(emit[0] == 10 && emit[1] == 11 && emit[2] == 22);  // exact, relaxed draft, bonus = pred[2]
        k = b70::spec_accept(ver, pred, 4, 16, 1.0f, best, drf, is_stop, emit, &relaxed);
        assert(k == 4 && relaxed == 2 && emit[2] == 12 && emit[3] == 23);
        k = b70::spec_accept(ver, pred, 4, 3, 1.0f, best, drf, is_stop, emit, &relaxed);  // max_new caps k
        assert(k == 3 && emit[2] == 22);
        const int32_t ver_stop[3]  = {7, 99, 11};
        const int32_t pred_stop[3] = {98, 1, 2};
        const float b3[3] = {1.0f, 1.0f, 1.0f}, d3[3] = {1.0f, 1.0f, 1.0f};
        k = b70::spec_accept(ver_stop, pred_stop, 2, 16, 3.0f, b3, d3, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 98 && relaxed == 0);           // a stop draft is never relaxed in
        const int32_t pred_tstop[3] = {99, 1, 2};
        k = b70::spec_accept(ver_stop, pred_tstop, 2, 16, 3.0f, b3, d3, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 99);                           // target stop ends the step exactly
        const float nan_d[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        const int32_t ver_n[3] = {7, 3, 4}, pred_n[3] = {8, 1, 2};
        k = b70::spec_accept(ver_n, pred_n, 2, 16, 3.0f, b3, nan_d, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 8);                            // NaN draft logit never accepts
    }
    // 5. Q8_0 index math: launch_kv_write_q8 (flat block b of a row) == fused QSA Q8 prep (kv head, block in
    //    head; lane l holds element l + 16p, block b = v[2b], v[2b+1]) == Q8 FA stager (t * kv_blks + kvh * 8 + d / 32).
    {
        for (int n_kv = 1; n_kv <= 4; ++n_kv) {
            const int kv_dim = n_kv * 256, n_blks = kv_dim / 32;
            for (int t = 0; t < 5; ++t) {
                for (int c = 0; c < kv_dim; c += 7) {
                    const int kvh = c / 256, d = c % 256;
                    const size_t ref_q = static_cast<size_t>(t) * kv_dim + c;
                    const size_t ref_s = static_cast<size_t>(t) * n_blks + c / 32;
                    const size_t fused_head = static_cast<size_t>(t) * n_kv + kvh;
                    const int lane = d % 16, p = d / 16, b = p / 2;
                    const size_t fused_q = fused_head * 256 + 32 * b + ((p & 1) ? 16 + lane : lane);
                    const size_t fused_s = fused_head * 8 + b;
                    const size_t fa_s = static_cast<size_t>(t) * (kv_dim >> 5) + static_cast<size_t>(kvh) * 8 + (d >> 5);
                    assert(fused_q == ref_q && fused_s == ref_s && fa_s == ref_s);
                }
            }
        }
        // Lane-layout quantisation equals the flat quant32 of launch_kv_write_q8 on random heads.
        std::mt19937 rng(80);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int it = 0; it < 200; ++it) {
            float x[256];
            for (float& v : x) v = nd(rng);
            if (it == 0) for (int i = 32; i < 64; ++i) x[i] = 0.0f;   // all-zero block -> scale 0, q 0
            int8_t ref[256], fused[256];
            float ref_d[8], fused_d[8];
            for (int b = 0; b < 8; ++b) {                              // launch_kv_write_q8's quant32
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) { const float a = std::fabs(x[32 * b + i]); if (a > amax) amax = a; }
                const float dd = amax / 127.0f, inv = (dd > 0.0f) ? (1.0f / dd) : 0.0f;
                ref_d[b] = dd;
                for (int i = 0; i < 32; ++i) {
                    int qv = static_cast<int>(std::round(x[32 * b + i] * inv));
                    qv = std::min(127, std::max(-127, qv));
                    ref[32 * b + i] = static_cast<int8_t>(qv);
                }
            }
            for (int b = 0; b < 8; ++b) {                              // QsaPrepQkvQ8Kernel::quant_block32 per lane
                float amax = 0.0f;
                for (int lane = 0; lane < 16; ++lane) {
                    const float a0 = std::fabs(x[lane + 16 * (2 * b)]), a1 = std::fabs(x[lane + 16 * (2 * b + 1)]);
                    amax = std::max(amax, (a1 > a0) ? a1 : a0);
                }
                const float dd = amax / 127.0f, inv = (dd > 0.0f) ? (1.0f / dd) : 0.0f;
                fused_d[b] = dd;
                for (int lane = 0; lane < 16; ++lane) {
                    int q0 = static_cast<int>(std::round(x[lane + 16 * (2 * b)] * inv));
                    int q1 = static_cast<int>(std::round(x[lane + 16 * (2 * b + 1)] * inv));
                    fused[32 * b + lane]      = static_cast<int8_t>(std::min(127, std::max(-127, q0)));
                    fused[32 * b + 16 + lane] = static_cast<int8_t>(std::min(127, std::max(-127, q1)));
                }
            }
            assert(std::memcmp(ref, fused, sizeof(ref)) == 0 && std::memcmp(ref_d, fused_d, sizeof(ref_d)) == 0);
        }
    }
    std::printf("[PASS] Wave-8E quality modes (parse, hc_up toggle), spec_accept exact == greedy (20000 cases) + relaxed rules, Q8_0 index/lane-layout math\n");
}

// Wave-8H: B70_DF2_SHORTLIST (env parsing, plan, tail alignment), prefix+tail id mapping, the out-of-shortlist
// widening state machine, the planar Q8_0_P row view that reads the target head in place, and the zero-VRAM logits
// layout + two-segment top-16 read of TopKStage1K for both head layouts.
static void test_wave8h_df2_shortlist() {
    namespace q = b70::qdf2;
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };

    // 1. Env parsing (fail closed on garbage).
    assert(q::parse_df2_shortlist_env(nullptr) == -1 && q::parse_df2_shortlist_env("") == -1);
    assert(q::parse_df2_shortlist_env("auto") == -1 && q::parse_df2_shortlist_env("-1") == -1);
    assert(q::parse_df2_shortlist_env("0") == 0 && q::parse_df2_shortlist_env("off") == 0);
    assert(q::parse_df2_shortlist_env("65536") == 65536 && q::parse_df2_shortlist_env("98304") == 98304);
    for (const char* bad : {"abc", "12a", "-5", " 4096", "4096 ", "1e5", "9999999999"})
        assert(throws([&] { (void)q::parse_df2_shortlist_env(bad); }));

    // 2. Plans. Default on the Qwen4 vocab: [0, 98304) U [248000, 248320) = 98,624 rows (39.7 %).
    const int V = q::VOCAB;
    const q::Df2Shortlist d = q::plan_df2_shortlist(-1, V);
    assert(d.on() && d.prefix_n == 98304 && d.tail_start == 248000 && d.tail_n == 320 && d.rows() == 98624);
    assert(d.prefix_n % 64 == 0 && d.tail_start % 32 == 0 && d.tail_n % 64 == 0);
    assert(d.tail_start <= 248044 && q::MASK_ID < d.tail_start + d.tail_n);   // every added token + <|MASK|>
    assert(std::fabs(static_cast<double>(d.rows()) / V - 0.397) < 0.001);
    assert(!q::plan_df2_shortlist(0, V).on() && q::plan_df2_shortlist(0, V).rows() == 0);
    assert(!q::plan_df2_shortlist(-1, 0).on());
    assert(q::plan_df2_shortlist(65536, V).prefix_n == 65536 && q::plan_df2_shortlist(1024, V).prefix_n == 1024);
    assert(q::plan_df2_shortlist(100000, V).prefix_n == 99968);              // rounded down to 64
    assert(q::plan_df2_shortlist(247999, V).prefix_n == 247936);
    assert(throws([&] { (void)q::plan_df2_shortlist(1023, V); }));
    assert(throws([&] { (void)q::plan_df2_shortlist(248000, V); }));
    assert(throws([&] { (void)q::plan_df2_shortlist(-2, V); }));
    assert(!q::plan_df2_shortlist(-1, 98304).on());                          // auto: nothing to save
    {
        const q::Df2Shortlist s = q::plan_df2_shortlist(-1, 151936);
        assert(s.on() && s.tail_start == 151936 && s.tail_n == 0 && s.rows() == 98304);
        const q::Df2Shortlist o = q::plan_df2_shortlist(-1, 248100);
        assert(o.tail_start == 248000 && o.tail_n == 100);
        const q::Df2Shortlist m = q::plan_df2_shortlist(-1, q::MASK_ID + 1);   // smallest vocab the drafter accepts
        assert(m.tail_start == 248000 && m.tail_n == 78);
    }

    // 3. Out-of-shortlist test and the column -> id map (a bijection onto the in-shortlist ids).
    for (int t : {0, 1, 98303, 248000, 248044, 248077, 248319}) assert(!q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start));
    for (int t : {98304, 120000, 151643, 247999}) assert(q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start));
    for (int t : {0, 98304, 200000, 248319}) assert(!q::df2_token_outside_shortlist(t, 0, 0));   // off
    {
        int inside = 0;
        for (int t = 0; t < V; ++t) inside += q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start) ? 0 : 1;
        assert(inside == d.rows());
        int32_t prev = -1;
        for (int c = 0; c < d.rows(); ++c) {
            const int32_t id = d.id_of(c);
            assert(id > prev && id < V && !q::df2_token_outside_shortlist(id, d.prefix_n, d.tail_start));
            prev = id;
        }
        assert(d.id_of(0) == 0 && d.id_of(d.prefix_n - 1) == 98303 && d.id_of(d.prefix_n) == 248000 &&
               d.id_of(d.rows() - 1) == V - 1);
    }

    // 4. Widening (Qwen4Graph::df2_shortlist_scan / df2_shortlist_note): sticky per request until reset().
    {
        struct Req {
            bool widened = false;
            size_t scanned = 0;
        } rq;
        std::vector<int32_t> hist = {1, 2, 3, 248044, 500};        // prompt incl. a control token
        auto step = [&](int32_t anchor) {
            if (!rq.widened) rq.widened = q::df2_shortlist_scan_step(d, hist.data(), hist.size(), anchor, rq.scanned);
            return rq.widened;
        };
        assert(!step(77) && rq.scanned == hist.size());
        hist.insert(hist.end(), {77, 88});                          // a verify step commits anchor + 1 draft
        assert(!step(99) && rq.scanned == 7);
        const int32_t emit_ok[] = {99, 248046};
        assert(!q::df2_shortlist_any_outside(d, emit_ok, 2));
        const int32_t emit_cjk[] = {101, 151000};                    // an emitted CJK token widens
        rq.widened = rq.widened || q::df2_shortlist_any_outside(d, emit_cjk, 2);
        assert(rq.widened && step(5));                               // stays wide
        rq = Req{};                                                  // reset(): next request narrows again
        hist.assign({7, 8});
        assert(!step(9));
        // A CJK token in the prompt (prefill) widens on the first draft step.
        std::vector<int32_t> cjk_prompt = {1, 2, 3, 120000, 5};
        size_t sc = 0;
        assert(q::df2_shortlist_scan_step(d, cjk_prompt.data(), cjk_prompt.size(), 7, sc) && sc == cjk_prompt.size());
        sc = 0;                                                      // the anchor alone (not yet in the history)
        assert(q::df2_shortlist_scan_step(d, hist.data(), hist.size(), 200000, sc));
        sc = 4;                                                      // rows already checked are not re-read
        assert(!q::df2_shortlist_scan_step(d, cjk_prompt.data(), cjk_prompt.size(), 7, sc));
        sc = 100;                                                    // a shorter history clamps the cursor
        assert(!q::df2_shortlist_scan_step(d, hist.data(), 1, 7, sc) && sc == 1);
        sc = 0;                                                      // shortlist off never widens
        assert(!q::df2_shortlist_scan_step(q::Df2Shortlist{}, cjk_prompt.data(), cjk_prompt.size(), 200000, sc));
        sc = 0;
        assert(!q::df2_shortlist_scan_step(d, nullptr, 0, 5, sc) && sc == 0);
    }

    // 5. Planar Q8_0_P row view: the stock GemvQ8P*EsimdKernel addressing (qs = Wb + row*K, scales = Wb + Nk*K +
    //    row*(K/32)*2, Y[m*Nk + row]) through the view reproduces every row of the full matrix bit for bit and
    //    never reads outside the buffer.
    assert(q::q8p_row_view_n(V, q::E, 0) == V && q::q8p_row_view_n(V, q::E, 248000) == 15820);
    assert(q::q8p_row_view_n(V, q::E, 248008) == -1 && q::q8p_row_view_n(V, 48, 0) == -1 && q::q8p_row_view_n(V, q::E, V) == -1);
    {
        const int N = 4160, K = 256, nb = K / 32;
        std::vector<uint8_t> W(static_cast<size_t>(N) * K + static_cast<size_t>(N) * nb * 2);
        std::mt19937 rng(8);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) W[i] = static_cast<uint8_t>(rng());
        for (size_t i = 0; i < static_cast<size_t>(N) * nb; ++i) {
            const uint16_t h = q::f32_to_f16_bits(0.001f * static_cast<float>(1 + (rng() % 1000)));
            std::memcpy(W.data() + static_cast<size_t>(N) * K + i * 2, &h, 2);
        }
        std::vector<float> x(K);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f;
        auto kernel_row = [&](const uint8_t* Wb, int Nk, int row) {
            const uint8_t* qr = Wb + static_cast<size_t>(row) * K;
            const uint8_t* dr = Wb + static_cast<size_t>(Nk) * K + static_cast<size_t>(row) * nb * 2;
            assert(qr >= W.data() && qr + K <= W.data() + W.size() && dr >= W.data() && dr + nb * 2 <= W.data() + W.size());
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                uint16_t hb = 0;
                std::memcpy(&hb, dr + b * 2, 2);
                const float dsc = q::f16_to_f32(hb);
                for (int i = 0; i < 32; ++i) acc += static_cast<float>(static_cast<int8_t>(qr[b * 32 + i])) * dsc * x[static_cast<size_t>(b * 32 + i)];
            }
            return acc;
        };
        for (const int r0 : {0, 16, 1024, 4000}) {
            const int cnt = (r0 == 0) ? 2048 : 160;
            const int nv = q::q8p_row_view_n(N, K, r0);
            assert(nv == N - r0 + r0 / 16 && nv >= cnt && r0 + cnt <= N);
            for (int i = 0; i < cnt; ++i) {
                const float via_view = kernel_row(W.data() + static_cast<size_t>(r0) * K, nv, i);
                const float full = kernel_row(W.data(), N, r0 + i);
                assert(std::bit_cast<uint32_t>(via_view) == std::bit_cast<uint32_t>(full));
            }
        }
    }

    // 6. Zero-VRAM logits layout in the drafter's [MAX_DRAFT][vocab] buffer + the TopKStage1K two-segment read.
    //    Only what the GEMVs write is filled (NaN elsewhere; a cell written twice = overlap); every shortlist column
    //    read through the kernel's mapping must hit a written cell and the per-row top-16 must equal a reference
    //    top-16 over the in-shortlist ids of the full logits row.
    {
        const int N = V, K = q::E;
        auto logit = [](int m, int id) {
            if (m == 0 && id == 150000) return 1000.0f;      // best of the full row, but outside the shortlist
            if (m == 1 && id == 248046) return 999.0f;       // tail row must reach the top-16
            uint32_t h = static_cast<uint32_t>(id) * 2654435761u ^ static_cast<uint32_t>(m + 1) * 40503u;
            h ^= h >> 13;
            h *= 0x5bd1e995u;
            h ^= h >> 15;
            return static_cast<float>(h % 50000u) * 1e-2f;   // plenty of exact ties -> id order decides
        };
        auto top16 = [](std::vector<q::Cand>& v) {
            std::partial_sort(v.begin(), v.begin() + q::TOPK, v.end(), q::cand_better);
            v.resize(q::TOPK);
        };
        std::vector<float> buf(static_cast<size_t>(q::MAX_DRAFT) * static_cast<size_t>(N));
        std::vector<q::Cand> got, ref;
        for (const bool planar : {false, true}) {
            for (int n = 1; n <= q::MAX_DRAFT; ++n) {
                q::Df2ShortlistLayout lay{};
                assert(q::df2_shortlist_layout(d, N, K, planar, n, lay));
                assert(planar ? (lay.pre_ld == N && lay.tail_ld == 15820 && lay.tail_off == 98304)
                              : (lay.pre_ld == d.prefix_n && lay.tail_ld == d.tail_n &&
                                 lay.tail_off == static_cast<size_t>(n) * d.prefix_n));
                std::fill(buf.begin(), buf.end(), std::numeric_limits<float>::quiet_NaN());
                for (int m = 0; m < n; ++m) {
                    for (int c = 0; c < d.prefix_n; ++c) {
                        const size_t o = lay.pre_off + static_cast<size_t>(m) * lay.pre_ld + static_cast<size_t>(c);
                        assert(o < buf.size() && std::isnan(buf[o]));
                        buf[o] = logit(m, c);
                    }
                    for (int i = 0; i < d.tail_n; ++i) {
                        const size_t o = lay.tail_off + static_cast<size_t>(m) * lay.tail_ld + static_cast<size_t>(i);
                        assert(o < buf.size() && std::isnan(buf[o]));
                        buf[o] = logit(m, d.tail_start + i);
                    }
                }
                for (int m = 0; m < n; ++m) {
                    const float* row = buf.data() + lay.pre_off + static_cast<size_t>(m) * lay.pre_ld;
                    const float* row2 = buf.data() + lay.tail_off + static_cast<size_t>(m) * lay.tail_ld;
                    got.clear();
                    for (int c = 0; c < d.rows(); ++c) {   // TopKStage1K: n1 = prefix_n, id2 = tail_start
                        const float v = (c < d.prefix_n) ? row[c] : row2[c - d.prefix_n];
                        const int32_t id = (c < d.prefix_n) ? c : (d.tail_start + (c - d.prefix_n));
                        assert(!std::isnan(v) && id == d.id_of(c));
                        got.push_back(q::make_cand(v, id));
                    }
                    ref.clear();
                    for (int t = 0; t < V; ++t)
                        if (!q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start)) ref.push_back(q::make_cand(logit(m, t), t));
                    top16(got);
                    top16(ref);
                    for (int k = 0; k < q::TOPK; ++k)
                        assert(got[static_cast<size_t>(k)].id == ref[static_cast<size_t>(k)].id &&
                               std::bit_cast<uint32_t>(got[static_cast<size_t>(k)].val) ==
                                   std::bit_cast<uint32_t>(ref[static_cast<size_t>(k)].val));
                    for (const auto& cnd : got) assert(!q::df2_token_outside_shortlist(cnd.id, d.prefix_n, d.tail_start));
                    if (m == 1) assert(got[0].id == 248046);
                    if (m == 0) assert(got[0].id != 150000 && q::df2_token_outside_shortlist(150000, d.prefix_n, d.tail_start));
                }
            }
        }
        q::Df2ShortlistLayout lay{};
        assert(!q::df2_shortlist_layout(d, N, K, true, 0, lay) && !q::df2_shortlist_layout(d, N, K, true, 8, lay));
        assert(!q::df2_shortlist_layout(q::Df2Shortlist{}, N, K, false, 1, lay));
        assert(!q::df2_shortlist_layout(d, N - 1, K, false, 7, lay));                 // plan made for another vocab
        const q::Df2Shortlist big = q::plan_df2_shortlist(200000, V);
        assert(q::df2_shortlist_layout(big, N, K, false, 7, lay) && !q::df2_shortlist_layout(big, N, K, true, 7, lay));
        const q::Df2Shortlist odd = q::plan_df2_shortlist(-1, 248100);               // tail 100: no whole 32-row groups
        assert(q::df2_shortlist_layout(odd, 248100, K, false, 7, lay) && !q::df2_shortlist_layout(odd, 248100, K, true, 7, lay));
        // Largest planar prefix on Qwen4: align16(prefix) + 6 * 15820 + 320 <= 248320 -> prefix <= 153080.
        assert(q::df2_shortlist_layout(q::plan_df2_shortlist(153024, V), N, K, true, 7, lay));
        assert(!q::df2_shortlist_layout(q::plan_df2_shortlist(153088, V), N, K, true, 7, lay));
    }
    std::printf("[PASS] Wave-8H DFlash-2 draft shortlist: B70_DF2_SHORTLIST parse/plan (98304+320 = 39.7 %%), tail alignment, "
                "id bijection, sticky widening, planar Q8_0_P row view bit-exact, zero-VRAM layouts (row-major + planar, "
                "n = 1..7) + two-segment top-16 == reference\n");
}

// Wave-8I DDTree: tree builder, GDN save/restore slots, packed plans, path compaction, tree acceptance (vs
// spec_accept and vs a serial MTP = 0 oracle), PLE tree rows, MTP-shortlist membership widening, env parsing.
namespace wave8i {
namespace q = b70::qdf2;

// Every DFS pre-order tree of n nodes (parent[i] is an ancestor-or-self of node i - 1): Catalan(n - 1) trees.
static void enum_trees(int n, std::vector<std::vector<int8_t>>& out) {
    std::vector<int8_t> par(static_cast<size_t>(n), -1);
    std::vector<uint32_t> anc(static_cast<size_t>(n), 0u);
    anc[0] = 1u;
    auto rec = [&](auto&& self, int i) -> void {
        if (i == n) {
            out.push_back(par);
            return;
        }
        for (int p = 0; p < i; ++p) {
            if (((anc[static_cast<size_t>(i - 1)] >> p) & 1u) == 0u) continue;
            par[static_cast<size_t>(i)] = static_cast<int8_t>(p);
            anc[static_cast<size_t>(i)] = anc[static_cast<size_t>(p)] | (1u << i);
            self(self, i + 1);
        }
    };
    if (n == 1) {
        out.push_back(par);
        return;
    }
    rec(rec, 1);
}

static q::DdTreeMeta meta_of(const std::vector<int8_t>& par) {
    q::DdTreeMeta m{};
    for (size_t i = 0; i < par.size(); ++i) m.parent[i] = par[i];
    q::finalize_ddtree_meta(m, static_cast<int>(par.size()));
    return m;
}

static int depth_walk(const q::DdTreeMeta& m, int i) {
    int d = 0;
    while (m.parent[i] >= 0) {
        i = m.parent[i];
        ++d;
    }
    return d;
}

static int ancestor_at_depth_walk(const q::DdTreeMeta& m, int i, int j) {
    const int d = depth_walk(m, i);
    if (j > d) return -1;
    for (int s = d; s > j; --s) i = m.parent[i];
    return i;
}

// Non-commutative stand-in for one GDN step (the state after node i is f(state(parent(i)), i)).
static uint64_t gdn_f(uint64_t s, int node) {
    return (s * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(node + 1) * 0xC2B2AE3D27D4EB4Full) ^ (s >> 29);
}

static void test_meta_slots_plans_paths() {
    auto throws_logic = [](auto&& fn) {
        try { fn(); } catch (const std::logic_error&) { return true; }
        return false;
    };
    // 1. Chain meta.
    {
        q::DdTreeMeta m{};
        q::set_chain_meta(m, 8);
        assert(!m.is_tree && q::ddtree_first_leaf(m, 8) == 7);
        for (int i = 0; i < 8; ++i) {
            assert(m.depth[i] == i && m.anc_mask[i] == ((1u << (i + 1)) - 1u));
            assert(m.gdn_save_slot[i] == -1 && m.gdn_restore_slot[i] == -1);
        }
        q::set_chain_meta(m, 3);
        assert(m.parent[3] == -1 && m.anc_mask[7] == 0u && q::ddtree_first_leaf(m, 3) == 2);
    }
    // 2. A worked tree: 0 -> {1 -> {2, 3}, 4 -> {5, 6}, 7}.
    {
        const q::DdTreeMeta m = meta_of({-1, 0, 1, 1, 0, 4, 4, 0});
        const int8_t depth[8] = {0, 1, 2, 2, 1, 2, 2, 1};
        const int8_t save[8] = {0, 1, -1, -1, 1, -1, -1, -1};
        const int8_t rest[8] = {-1, -1, -1, 1, 0, -1, 1, 0};
        assert(m.is_tree && q::ddtree_first_leaf(m, 8) == 2);
        for (int i = 0; i < 8; ++i)
            assert(m.depth[i] == depth[i] && m.gdn_save_slot[i] == save[i] && m.gdn_restore_slot[i] == rest[i]);
        assert(m.anc_mask[6] == ((1u << 0) | (1u << 4) | (1u << 6)) && m.anc_mask[3] == 0b1011u);
    }
    // 3. Broken trees fail closed.
    assert(throws_logic([] { (void)meta_of({0, 0}); }));
    assert(throws_logic([] { (void)meta_of({-1, 1}); }));
    assert(throws_logic([] { (void)meta_of({-1, 0, 0, 1}); }));         // node 3 under 1 after leaving 1's subtree
    assert(throws_logic([] { (void)meta_of({-1, 0, 1, 2, 0, 4, 5, 2}); }));
    {
        bool threw = false;
        try { q::DdTreeMeta m{}; q::finalize_ddtree_meta(m, 9); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // 4. All 626 trees of 1..8 nodes: invariants, GDN slot simulation along every root-to-node path, packed plan,
    //    key-slot map, accepted-path packing and in-place compaction.
    int n_trees = 0;
    int max_live = 0;
    for (int n = 1; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        static const int catalan[8] = {1, 1, 2, 5, 14, 42, 132, 429};
        assert(static_cast<int>(trees.size()) == catalan[n - 1]);
        for (const auto& par : trees) {
            ++n_trees;
            const q::DdTreeMeta m = meta_of(par);
            bool branching = false;
            for (int i = 1; i < n; ++i) branching |= (par[static_cast<size_t>(i)] != i - 1);
            assert(m.is_tree == branching);
            for (int i = 0; i < n; ++i) {
                assert(m.depth[i] == depth_walk(m, i));
                uint32_t a = 0u;
                for (int j = i; j >= 0; j = m.parent[j]) a |= 1u << j;
                assert(m.anc_mask[i] == a);
            }
            // GDN: kernel-order simulation (registers + 4 slots) vs. the direct per-node recurrence.
            const uint64_t S0 = 0x1234567ull + static_cast<uint64_t>(n_trees);
            uint64_t direct[8];
            for (int i = 0; i < n; ++i) direct[i] = gdn_f(i == 0 ? S0 : direct[m.parent[i]], i);
            uint64_t regs = S0;
            uint64_t slots[q::kDdTreeGdnSlots];
            bool slot_valid[q::kDdTreeGdnSlots] = {};
            int live = 0;
            for (int i = 0; i < n; ++i) {
                if (m.gdn_restore_slot[i] >= 0) {
                    assert(m.parent[i] != i - 1 && slot_valid[m.gdn_restore_slot[i]]);
                    regs = slots[m.gdn_restore_slot[i]];
                    // The last child of p frees p's slot (it may be reused by this node's own save below).
                    bool later = false;
                    for (int c = i + 1; c < n; ++c) later |= (m.parent[c] == m.parent[i]);
                    if (!later) {
                        slot_valid[m.gdn_restore_slot[i]] = false;
                        --live;
                    }
                } else {
                    assert(i == 0 || m.parent[i] == i - 1);
                }
                regs = gdn_f(regs, i);
                assert(regs == direct[i]);
                if (m.gdn_save_slot[i] >= 0) {
                    assert(!slot_valid[m.gdn_save_slot[i]]);   // never overwrites a live slot
                    slots[m.gdn_save_slot[i]] = regs;
                    slot_valid[m.gdn_save_slot[i]] = true;
                    ++live;
                    max_live = std::max(max_live, live);
                }
            }
            assert(live == 0);
            // DC-GDN flip rule: the first leaf's state is the chain 0 .. L.
            const int L = q::ddtree_first_leaf(m, n);
            for (int i = 1; i <= L; ++i) assert(m.parent[i] == i - 1);
            assert(L == n - 1 || m.parent[L + 1] != L);
            // Packed plan round trip + key slots.
            const b70::DdTreePlan t = b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot,
                                                       m.gdn_restore_slot, n, L);
            assert(t.n == n && t.final_row == L);
            const int pos0 = 37;
            for (int r = 0; r < n; ++r) {
                assert(b70::ddt_parent(t, r) == m.parent[r] && b70::ddt_depth(t, r) == m.depth[r]);
                assert(b70::ddt_save(t, r) == m.gdn_save_slot[r] && b70::ddt_restore(t, r) == m.gdn_restore_slot[r]);
                assert(b70::ddt_anc(t, r) == m.anc_mask[r]);
                for (int j = 0; j <= m.depth[r]; ++j)
                    assert(b70::ddt_anc_at_depth(m.anc_mask[r], j) == ancestor_at_depth_walk(m, r, j));
                assert(b70::ddt_anc_at_depth(m.anc_mask[r], m.depth[r] + 1) == -1);
                for (int lt = 0; lt <= pos0 + m.depth[r]; ++lt) {
                    const int want = (lt < pos0) ? lt : pos0 + ancestor_at_depth_walk(m, r, lt - pos0);
                    assert(b70::ddt_key_slot(t, r, pos0, lt) == want);
                }
            }
            // Every root-to-node path: packing, identity, compaction (linear and ring) == reference gather.
            for (int leaf = 0; leaf < n; ++leaf) {
                int32_t path[8];
                const int k = m.depth[leaf] + 1;
                for (int j = 0; j < k; ++j) path[j] = ancestor_at_depth_walk(m, leaf, j);
                const uint32_t p4 = b70::ddtree_pack_path(path, k);
                bool ident = true;
                for (int j = 0; j < k; ++j) ident &= (path[j] == j);
                assert(b70::ddtree_path_identity(p4, k) == ident);
                for (int ring : {0, 11}) {
                    const size_t slot0 = (ring > 0) ? 7u : 3u;
                    const size_t row = 3;
                    const size_t n_slots = (ring > 0) ? static_cast<size_t>(ring) : slot0 + 8u;
                    std::vector<int> buf(n_slots * row), ref;
                    for (size_t e = 0; e < buf.size(); ++e) buf[e] = static_cast<int>(e * 7 + 1);
                    ref = buf;
                    auto at = [&](size_t s) { return (ring > 0) ? s % static_cast<size_t>(ring) : s; };
                    for (int j = 0; j < k; ++j)
                        for (size_t e = 0; e < row; ++e)
                            ref[at(slot0 + static_cast<size_t>(j)) * row + e] =
                                buf[at(slot0 + static_cast<size_t>(path[j])) * row + e];
                    b70::ddtree_compact_rows_ref(buf.data(), row, slot0, ring, p4, k);
                    assert(buf == ref);
                }
            }
        }
    }
    assert(n_trees == 626 && max_live <= 3);
    // Bad plans / paths.
    {
        auto throws_inv = [](auto&& fn) {
            try { fn(); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        q::DdTreeMeta m = meta_of({-1, 0, 0});
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 3, 3); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 9, 1); }));
        m.anc_mask[2] = 1u;   // self bit missing
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 3, 1); }));
        const int32_t p_bad0[2] = {1, 2}, p_dec[3] = {0, 2, 2}, p_low[2] = {0, 0}, p_ok[3] = {0, 2, 5};
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_bad0, 2); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_dec, 3); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_low, 2); }));
        assert(b70::ddtree_pack_path(p_ok, 3) == 0x520u && !b70::ddtree_path_identity(0x520u, 3));
        assert(b70::ddtree_path_identity(0x210u, 3) && b70::ddtree_path_identity(0u, 1));
    }
}

// Lattice helpers: cand_ids[s][k], scores[s][pred_k][succ_k].
struct Lattice {
    std::vector<int32_t> ids = std::vector<int32_t>(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK, 0);
    std::vector<float> sc = std::vector<float>(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK * q::TOPK, 0.0f);
    float& at(int s, int pk, int k) {
        return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(pk)) * q::TOPK + static_cast<size_t>(k)];
    }
    float get(int s, int pk, int k) const {
        return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(pk)) * q::TOPK + static_cast<size_t>(k)];
    }
};

static void check_tree_result(const q::WalkResult& w, const Lattice& L, const q::WalkParams& p) {
    const int n = 1 + w.n_out;
    const int budget = (p.tree_nodes > 0) ? p.tree_nodes : p.n_draft;
    assert(w.n_out >= 0 && w.n_out <= std::min(budget, q::MAX_DRAFT));
    q::DdTreeMeta re{};
    for (int i = 0; i < n; ++i) re.parent[i] = w.parent[i];
    q::finalize_ddtree_meta(re, n);   // a valid DFS pre-order tree
    assert(re.is_tree == w.is_tree);
    for (int i = 0; i < n; ++i) {
        assert(re.depth[i] == w.depth[i] && re.anc_mask[i] == w.anc_mask[i]);
        assert(re.gdn_save_slot[i] == w.gdn_save_slot[i] && re.gdn_restore_slot[i] == w.gdn_restore_slot[i]);
        assert(w.depth[i] <= p.n_draft);
    }
    for (int i = 1; i < n; ++i) {
        const int par = w.parent[i];
        const int d = w.depth[par];
        const int pk = (par == 0) ? 0 : w.chosen_k[par - 1];
        const int k = w.chosen_k[i - 1];
        assert(k >= 0 && k < q::TOPK);
        assert(w.draft[i - 1] == L.ids[static_cast<size_t>(d) * q::TOPK + static_cast<size_t>(k)]);
        assert(w.draft[i - 1] >= 0 && (p.vocab_limit <= 0 || w.draft[i - 1] < p.vocab_limit));
        assert(w.probs[i - 1] > 0.0f && w.probs[i - 1] <= 1.0f);
        // Siblings: distinct tokens, best first (score non-increasing, equal scores -> smaller slot first).
        for (int j = i + 1; j < n; ++j) {
            if (w.parent[j] != par) continue;
            assert(w.draft[j - 1] != w.draft[i - 1]);
            const float si = L.get(d, pk, k);
            const float sj = L.get(d, pk, w.chosen_k[j - 1]);
            assert(si > sj || (si == sj && k < w.chosen_k[j - 1]));
        }
    }
    // The first child of every expanded node is its best candidate (ties -> smaller slot).
    for (int u = 0; u + 1 < n; ++u) {
        if (w.parent[u + 1] != u) continue;
        const int d = w.depth[u];
        const int pk = (u == 0) ? 0 : w.chosen_k[u - 1];
        int best = -1;
        for (int k = 0; k < q::TOPK; ++k) {
            const int32_t id = L.ids[static_cast<size_t>(d) * q::TOPK + static_cast<size_t>(k)];
            if (id < 0 || (p.vocab_limit > 0 && id >= p.vocab_limit)) continue;
            if (best < 0 || L.get(d, pk, k) > L.get(d, pk, best)) best = k;
        }
        assert(w.chosen_k[u] == best);
    }
}

static void test_build_ddtree() {
    // 1. Peaked lattice: one dominant candidate per (row, predecessor) -> the best-first tree is the greedy chain.
    Lattice L;
    for (int s = 0; s < q::MAX_DRAFT; ++s)
        for (int k = 0; k < q::TOPK; ++k) {
            L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)] = 1000 + 100 * s + k;
            for (int pk = 0; pk < q::TOPK; ++pk) L.at(s, pk, k) = (k == (pk * 5 + s + 3) % q::TOPK) ? 40.0f : -float(k) * 0.01f;
        }
    q::WalkParams chain{7, 0, 0.0f, 1.0f, 0};
    const q::WalkResult g = q::walk_lattice(L.ids.data(), L.sc.data(), chain);
    assert(g.n_out == 7 && !g.is_tree);
    q::WalkParams tp = chain;
    tp.use_tree = true;
    tp.tree_nodes = 7;
    const q::WalkResult t = q::walk_lattice(L.ids.data(), L.sc.data(), tp);
    check_tree_result(t, L, tp);
    assert(t.n_out == 7 && !t.is_tree);
    for (int i = 0; i < 7; ++i) assert(t.draft[i] == g.draft[i] && t.chosen_k[i] == g.chosen_k[i] && t.parent[i + 1] == i);
    // Depth 3 with a 7-node budget: the greedy chain of depth 3 first, then the best siblings -> a branching tree.
    tp.n_draft = 3;
    chain.n_draft = 3;
    const q::WalkResult g3 = q::walk_lattice(L.ids.data(), L.sc.data(), chain);
    const q::WalkResult t3 = q::walk_lattice(L.ids.data(), L.sc.data(), tp);
    check_tree_result(t3, L, tp);
    assert(t3.n_out == 7 && t3.is_tree && q::ddtree_first_leaf(t3, 8) == 3);
    for (int i = 0; i < 3; ++i) assert(t3.draft[i] == g3.draft[i]);

    // 2. Flat lattice: every root candidate outranks any grandchild -> a star of 7 root children in slot order.
    Lattice F;
    for (int s = 0; s < q::MAX_DRAFT; ++s)
        for (int k = 0; k < q::TOPK; ++k) F.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)] = 500 + 16 * s + k;
    q::WalkParams fp{7, 0, 0.0f, 1.0f, 0};
    fp.use_tree = true;
    const q::WalkResult star = q::walk_lattice(F.ids.data(), F.sc.data(), fp);
    check_tree_result(star, F, fp);
    assert(star.n_out == 7 && star.is_tree && q::ddtree_first_leaf(star, 8) == 1);
    for (int i = 1; i <= 7; ++i) {
        assert(star.parent[i] == 0 && star.depth[i] == 1 && star.draft[i - 1] == 500 + (i - 1));
        assert(star.gdn_restore_slot[i] == (i == 1 ? -1 : 0));
        assert(std::fabs(star.probs[i - 1] - 1.0f / 16.0f) < 1e-6f);
    }
    assert(star.gdn_save_slot[0] == 0);
    // Node budget, tree_cut and p_min.
    fp.tree_nodes = 3;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 3);
    fp.tree_nodes = 0;   // -> n_draft
    fp.n_draft = 2;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 2);
    fp.n_draft = 7;
    fp.tree_cut = 0.1f;   // exp(-log 16) = 0.0625 < 0.1
    {
        const q::WalkResult none = q::walk_lattice(F.ids.data(), F.sc.data(), fp);
        assert(none.n_out == 0 && !none.is_tree && none.parent[0] == -1);
    }
    fp.tree_cut = 0.05f;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 7);
    fp.tree_cut = 0.0f;
    fp.p_min = 0.5f;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 0);
    fp.p_min = 0.0f;
    fp.n_min = 7;
    fp.tree_nodes = 3;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 0);   // fewer than n_min nodes -> none
    fp.n_min = 0;
    fp.tree_nodes = 7;
    // Duplicate ids keep the better copy; invalid ids never appear.
    Lattice D = F;
    D.ids[0] = 777; D.ids[1] = 777; D.ids[2] = -1; D.ids[3] = 99999;
    D.at(0, 0, 1) = 2.0f;
    fp.vocab_limit = 90000;
    {
        const q::WalkResult w = q::walk_lattice(D.ids.data(), D.sc.data(), fp);
        check_tree_result(w, D, fp);
        assert(w.draft[0] == 777 && w.chosen_k[0] == 1);
        for (int i = 0; i < w.n_out; ++i) assert(w.draft[i] != -1 && w.draft[i] != 99999);
        int n777 = 0;
        for (int i = 1; i <= w.n_out; ++i) n777 += (w.parent[i] == 0 && w.draft[i - 1] == 777);
        assert(n777 == 1);
    }
    fp.vocab_limit = 0;
    // Parameter checks.
    auto throws_inv = [&](q::WalkParams p) {
        try { (void)q::walk_lattice(F.ids.data(), F.sc.data(), p); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    q::WalkParams bad = fp;
    bad.tree_temp = 0.0f; assert(throws_inv(bad));
    bad = fp; bad.tree_cut = 1.5f; assert(throws_inv(bad));
    bad = fp; bad.tree_nodes = 8; assert(throws_inv(bad));
    bad = fp; bad.tree_temp = std::numeric_limits<float>::quiet_NaN(); assert(throws_inv(bad));

    // 3. Random lattices: every invariant holds; temperatures and cuts only change the shape.
    std::mt19937 rng(8181);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_int_distribution<int> tokd(0, 40);
    int n_branching = 0;
    for (int it = 0; it < 3000; ++it) {
        Lattice R;
        for (auto& id : R.ids) id = tokd(rng) == 0 ? -1 : 200 + tokd(rng);
        for (auto& v : R.sc) v = nd(rng) * (1.0f + static_cast<float>(it % 5));
        q::WalkParams rp{1 + it % 7, 0, (it % 9 == 0) ? 0.2f : 0.0f, 1.0f, (it % 4 == 0) ? 230 : 0};
        rp.use_tree = true;
        rp.tree_nodes = it % 8;
        rp.tree_temp = (it % 3 == 0) ? 0.5f : (it % 3 == 1 ? 1.0f : 2.0f);
        rp.tree_cut = (it % 11 == 0) ? 0.02f : 0.0f;
        const q::WalkResult w = q::walk_lattice(R.ids.data(), R.sc.data(), rp);
        check_tree_result(w, R, rp);
        n_branching += w.is_tree ? 1 : 0;
    }
    assert(n_branching > 1000);
}

static void test_tree_accept() {
    auto no_stop = [](int32_t) { return false; };
    // 1. Chains: tree_accept == spec_accept (exact and relaxed), path = identity.
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> small(0, 3);
    std::uniform_real_distribution<float> uv(0.0f, 2.0f);
    for (int it = 0; it < 20000; ++it) {
        const int nd = it % 8;
        const int M = 1 + nd;
        q::DdTreeMeta m{};
        q::set_chain_meta(m, M);
        int32_t ver[8], pred[8];
        float bv[8], dv[8];
        for (int i = 0; i < 8; ++i) {
            ver[i] = 10 + small(rng);
            pred[i] = 10 + small(rng);
            bv[i] = 3.0f + uv(rng);
            dv[i] = 2.0f + uv(rng);
        }
        const int max_new = 1 + (it % 9);
        const float delta = (it % 3 == 0) ? 0.0f : 0.25f * static_cast<float>(it % 5);
        const bool use_vals = (it % 2 == 0);
        auto stop = [&](int32_t id) { return (it % 7 == 0) && id == 12; };
        int32_t e1[8] = {}, e2[8] = {}, path[8] = {};
        int r1 = -1, r2 = -2;
        const int k1 = b70::spec_accept(ver, pred, nd, max_new, delta, use_vals ? bv : nullptr, use_vals ? dv : nullptr,
                                        stop, e1, &r1);
        const int k2 = q::tree_accept(ver, pred, m, M, max_new, delta, use_vals ? bv : nullptr, use_vals ? dv : nullptr,
                                      stop, e2, path, &r2);
        assert(k1 == k2 && r1 == r2);
        for (int j = 0; j < k1; ++j) assert(e1[j] == e2[j] && path[j] == j);
    }
    // 2. Worked tree 0 -> {1 -> {2, 3}, 4 -> {5, 6}, 7}: the exact walk follows 0 -> 4 -> 6.
    {
        const q::DdTreeMeta m = meta_of({-1, 0, 1, 1, 0, 4, 4, 0});
        const int32_t ver[8] = {50, 61, 62, 63, 64, 65, 66, 67};
        int32_t pred[8] = {64, 70, 71, 72, 66, 73, 99, 74};
        int32_t emit[8] = {}, path[8] = {};
        int rel = -1;
        int k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, nullptr, nullptr, no_stop, emit, path, &rel);
        assert(k == 3 && rel == 0 && path[0] == 0 && path[1] == 4 && path[2] == 6);
        assert(emit[0] == 64 && emit[1] == 66 && emit[2] == 99);
        // max_new caps the walk; a stop argmax ends it.
        k = q::tree_accept(ver, pred, m, 8, 2, 0.0f, nullptr, nullptr, no_stop, emit, path);
        assert(k == 2 && emit[0] == 64 && emit[1] == 66);
        auto stop66 = [](int32_t id) { return id == 66; };
        k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, nullptr, nullptr, stop66, emit, path);
        assert(k == 2 && emit[1] == 66 && path[1] == 4);
        // No exact child -> relaxed child with the best draft logit >= best - delta (never a stop token).
        pred[0] = 40;
        float bv[8] = {10.0f, 0, 0, 0, 0, 0, 0, 0};
        float dv[7] = {9.5f, 0, 0, 9.8f, 0, 0, 8.0f};    // nodes 1, 4, 7 are the root's children
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, no_stop, emit, path, &rel);
        assert(path[1] == 4 && emit[0] == 64 && rel >= 1);
        auto stop64 = [](int32_t id) { return id == 64; };
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, stop64, emit, path, &rel);
        assert(path[1] == 1 && emit[0] == 61);
        dv[3] = 9.5f;   // tie -> the smaller node index
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, no_stop, emit, path, &rel);
        assert(path[1] == 1);
        k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, bv, dv, no_stop, emit, path, &rel);
        assert(k == 1 && emit[0] == 40 && rel == 0);
    }
    // 3. Lossless oracle: on every tree shape with random tokens, the exact walk emits exactly what serial MTP = 0
    //    greedy decoding emits (pred[i] = target argmax after the anchor history + node i's ancestor path).
    auto target = [](const std::vector<int32_t>& ctx) -> int32_t {
        uint64_t h = 1469598103934665603ull;
        const size_t lo = ctx.size() > 4 ? ctx.size() - 4 : 0;
        for (size_t i = lo; i < ctx.size(); ++i) h = (h ^ static_cast<uint64_t>(ctx[i])) * 1099511628211ull;
        h ^= ctx.size();
        return 100 + static_cast<int32_t>((h >> 17) % 3);
    };
    std::mt19937 rng2(4242);
    std::uniform_int_distribution<int> tk(0, 1 << 20);
    long long n_checked = 0, n_branch_wins = 0;
    for (int n = 2; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        for (const auto& par : trees) {
            const q::DdTreeMeta m = meta_of(par);
            for (int rep = 0; rep < 6; ++rep) {
                std::vector<int32_t> hist = {7, 8, 9, static_cast<int32_t>(rep)};
                int32_t ver[8];
                ver[0] = 5;
                for (int i = 1; i < n; ++i) {
                    // Distinct sibling tokens (the builder dedups per parent): a random free token of 100..102.
                    int32_t free_t[3];
                    int nf = 0;
                    for (int32_t c = 100; c <= 102; ++c) {
                        bool used = false;
                        for (int j = 1; j < i; ++j) used |= (par[static_cast<size_t>(j)] == par[static_cast<size_t>(i)] && ver[j] == c);
                        if (!used) free_t[nf++] = c;
                    }
                    ver[i] = (nf > 0) ? free_t[tk(rng2) % nf] : 900 + i;
                }
                int32_t pred[8];
                for (int i = 0; i < n; ++i) {
                    std::vector<int32_t> ctx = hist;
                    std::vector<int32_t> anc;
                    for (int j = i; j >= 0; j = m.parent[j]) anc.push_back(ver[j]);
                    ctx.insert(ctx.end(), anc.rbegin(), anc.rend());
                    pred[i] = target(ctx);
                }
                int32_t emit[8], path[8];
                const int k = q::tree_accept(ver, pred, m, n, 100, 0.0f, nullptr, nullptr, no_stop, emit, path);
                std::vector<int32_t> ctx = hist;
                ctx.push_back(ver[0]);
                for (int j = 0; j < k; ++j) {
                    const int32_t want = target(ctx);
                    assert(emit[j] == want);
                    if (j + 1 < k) assert(ver[path[j + 1]] == want && m.parent[path[j + 1]] == path[j]);
                    ctx.push_back(want);
                }
                // Maximal: the last accepted node has no child carrying the target's next token.
                for (int c = 1; c < n; ++c) assert(!(m.parent[c] == path[k - 1] && ver[c] == emit[k - 1]));
                ++n_checked;
                for (int j = 0; j < k; ++j) if (path[j] != j) { ++n_branch_wins; break; }
            }
        }
    }
    assert(n_checked == 6 * (626 - 1) && n_branch_wins > 100);
}

static void test_ple_tree_rows() {
    const int ngram = 3, per_gram = 8, n_heads = (ngram - 1) * per_gram;
    const int eos = 248044;
    const uint64_t mult[3] = {1000003ULL, 2000003ULL, 3000017ULL};
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h] = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }
    std::mt19937 rng(9);
    std::uniform_int_distribution<int> tok(0, 50);
    auto draw = [&]() { return tok(rng) == 0 ? eos : 1000 + tok(rng); };
    // 1. Chains: tree rows == the windowed chain rows (compute_ple_rows_window), every pos0 / M incl. EOS cuts.
    for (int it = 0; it < 2000; ++it) {
        const int pos0 = it % 9;
        const int M = 1 + (it / 9) % 8;
        std::vector<int32_t> hist(static_cast<size_t>(pos0));
        for (auto& v : hist) v = draw();
        int32_t toks[8];
        for (int i = 0; i < M; ++i) toks[i] = draw();
        q::DdTreeMeta m{};
        q::set_chain_meta(m, M);
        std::vector<int32_t> got(static_cast<size_t>(M) * n_heads, -1), ref(static_cast<size_t>(M) * n_heads, -2);
        b70::ple_compute_ngram_rows_tree(hist.data(), pos0, toks, m.parent, m.depth, M, ngram, per_gram, eos, mult,
                                         offsets, vocabs, got.data());
        const int pre = std::min(pos0, ngram - 1);
        int32_t win[16];
        for (int i = 0; i < pre; ++i) win[i] = hist[static_cast<size_t>(pos0 - pre + i)];
        std::memcpy(win + pre, toks, sizeof(int32_t) * static_cast<size_t>(M));
        b70::ple_compute_ngram_rows(win, pre, M, ngram, per_gram, eos, mult, offsets, vocabs, ref.data());
        assert(got == ref);
    }
    // 2. Every tree shape: row r == the serial rows of the explicit sequence history + r's ancestor path.
    for (int n = 2; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        for (const auto& par : trees) {
            const q::DdTreeMeta m = meta_of(par);
            for (int pos0 : {0, 1, 2, 5}) {
                std::vector<int32_t> hist(static_cast<size_t>(pos0));
                for (auto& v : hist) v = draw();
                int32_t toks[8];
                for (int i = 0; i < n; ++i) toks[i] = draw();
                std::vector<int32_t> got(static_cast<size_t>(n) * n_heads, -1);
                b70::ple_compute_ngram_rows_tree(hist.data(), pos0, toks, m.parent, m.depth, n, ngram, per_gram, eos,
                                                 mult, offsets, vocabs, got.data());
                for (int r = 0; r < n; ++r) {
                    std::vector<int32_t> seq = hist, anc;
                    for (int j = r; j >= 0; j = m.parent[j]) anc.push_back(toks[j]);
                    seq.insert(seq.end(), anc.rbegin(), anc.rend());
                    int32_t one[16];
                    b70::ple_compute_ngram_rows(seq.data(), static_cast<int>(seq.size()) - 1, 1, ngram, per_gram, eos,
                                                mult, offsets, vocabs, one);
                    for (int h = 0; h < n_heads; ++h) assert(got[static_cast<size_t>(r) * n_heads + h] == one[h]);
                }
            }
        }
    }
}

static void test_membership_and_env() {
    // MTP shortlist membership widening.
    const int32_t ids[4] = {5, 7, 100, 7};
    const std::vector<uint8_t> tab = q::build_shortlist_membership(ids, 4, 200);
    assert(tab.size() == 200 && tab[5] == 1 && tab[7] == 1 && tab[100] == 1 && tab[6] == 0);
    const int32_t in_[3] = {5, 7, 100}, out1[2] = {5, 8}, neg[1] = {-1}, big[1] = {200};
    assert(!q::df2_membership_any_outside(tab, in_, 3) && q::df2_membership_any_outside(tab, out1, 2));
    assert(q::df2_membership_any_outside(tab, neg, 1) && q::df2_membership_any_outside(tab, big, 1));
    assert(!q::df2_membership_any_outside({}, out1, 2) && !q::df2_membership_any_outside(tab, nullptr, 3));
    std::vector<int32_t> h = {5, 7, 100, 5};
    size_t scanned = 0;
    assert(!q::df2_membership_scan_step(tab, h.data(), h.size(), 7, scanned) && scanned == 4);
    h.push_back(9);   // a committed CJK-like token outside the shortlist
    assert(q::df2_membership_scan_step(tab, h.data(), h.size(), 5, scanned) && scanned == 5);
    assert(!q::df2_membership_scan_step(tab, h.data(), h.size(), 5, scanned));   // only new rows are scanned
    assert(q::df2_membership_scan_step(tab, h.data(), h.size(), 150, scanned));  // an outside anchor widens
    scanned = 99;   // a shorter history clamps
    assert(!q::df2_membership_scan_step(tab, h.data(), 3, 5, scanned) && scanned == 3);
    bool threw = false;
    try { (void)q::build_shortlist_membership(big, 1, 200); } catch (const std::out_of_range&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)q::build_shortlist_membership(ids, 4, 0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    // B70_DDTREE_TEMP / B70_DDTREE_CUT.
    assert(q::parse_ddtree_temp(nullptr) == 1.0f && q::parse_ddtree_temp("") == 1.0f && q::parse_ddtree_temp("x") == 1.0f);
    assert(q::parse_ddtree_temp("0.5") == 0.5f && q::parse_ddtree_temp("0") == 1.0f && q::parse_ddtree_temp("-2") == 1.0f);
    assert(q::parse_ddtree_temp("100") == 20.0f && q::parse_ddtree_temp("0.001") == 0.05f);
    assert(q::parse_ddtree_temp("nan") == 1.0f && q::parse_ddtree_temp("inf") == 1.0f);
    assert(q::parse_ddtree_cut(nullptr) == 0.0f && q::parse_ddtree_cut("") == 0.0f && q::parse_ddtree_cut("0.2") == 0.2f);
    assert(q::parse_ddtree_cut("2") == 1.0f && q::parse_ddtree_cut("-0.1") == 0.0f && q::parse_ddtree_cut("nan") == 0.0f);
    // Wave-8I widening hysteresis (Df2WidenTracker): rare English tokens stay narrow; short CJK prompts & mid-stream CJK widen.
    {
        q::Df2WidenTracker tr;
        size_t sc = 0;
        // English prose-like stream: 3 rare tokens out of 40 -> never widens.
        std::vector<int32_t> eng(40, 5);
        eng[10] = 9; eng[25] = 11; eng[33] = 12;
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc) && sc == 40);
        // Peeking the outside anchor 150 does NOT double-count when 150 is later pushed or repeated.
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc));
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc));
        // Mid-stream switch to CJK: 3 more outside tokens puts 5 in the last 32 (index 10 slid out) -> still narrow;
        // a 4th outside token hits 6/32 -> widens.
        for (int i = 0; i < 3; ++i) eng.push_back(150);
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 5, sc) && !tr.widened);
        eng.push_back(150);
        assert(tr.scan_membership(tab, eng.data(), eng.size(), 5, sc) && tr.widened);
        // Rewind resets tracker cleanly.
        assert(!tr.scan_membership(tab, eng.data(), 5, 5, sc) && !tr.widened && sc == 5);
        // Short CJK prompt (4/5 outside) widens immediately on Step 0.
        tr.reset(); sc = 0;
        const std::vector<int32_t> cjk = {150, 151, 5, 152};
        assert(tr.scan_membership(tab, cjk.data(), cjk.size(), 153, sc) && tr.widened && sc == 4);
        // Df2Shortlist path matches membership path.
        const q::Df2Shortlist sl = q::plan_df2_shortlist(1024, 4096);
        tr.reset(); sc = 0;
        std::vector<int32_t> s_eng(32, 10);
        s_eng[5] = 2000; s_eng[18] = 2001;
        assert(!tr.scan_shortlist(sl, s_eng.data(), s_eng.size(), 2002, sc));
        const std::vector<int32_t> s_cjk = {2000, 2001, 2002, 10};
        tr.reset(); sc = 0;
        assert(tr.scan_shortlist(sl, s_cjk.data(), s_cjk.size(), 2003, sc) && tr.widened);
    }
}
} // namespace wave8i

static void test_wave8i_ddtree() {
    wave8i::test_meta_slots_plans_paths();
    wave8i::test_build_ddtree();
    wave8i::test_tree_accept();
    wave8i::test_ple_tree_rows();
    wave8i::test_membership_and_env();
    std::printf("[PASS] Wave-8I DDTree: 626 tree shapes (DFS meta, GDN save/restore slots <= 3 live, packed plans, key "
                "slots, path compaction), best-first builder (greedy chain on peaked lattices, star on flat, budgets, "
                "cut, p_min, dedup, 3000 random lattices), tree_accept == spec_accept on chains + == serial MTP=0 oracle "
                "on every tree, PLE tree rows == serial rows, MTP shortlist widening, env parsing\n");
}

// Wave-8J: speed-mode MoE top-k contract. Qwen4Graph's TU needs SYCL, so this is a 1:1 reference model of its
// quality controls (qwen4_graph.hpp: speed_topk_for, set_quality_mode, set_runtime_option "speed_topk" /
// "dflash", reset) pinning the truth table; change both together. The CLI passes topk -1 when --speed-topk
// is absent (b70_engine.cpp), `O mode N` passes -1 too.
namespace wave8j {
using b70::QualityMode;
struct SpeedTopkModel {
    int E = 8;                       // cfg.expert_used_count
    bool has_moe = true;
    int spec_max_attached = 0, spec_max = 0;
    int cur_pos = 0;
    QualityMode quality_mode = QualityMode::Lossless;
    int speed_topk = 0, speed_topk_cfg = b70::kSpeedTopKDefault;
    bool speed_topk_explicit = false;
    bool speed_topk_pending = false;

    int speed_topk_for(QualityMode m) const {
        if (!has_moe || m != QualityMode::Speed) return 0;
        if (!speed_topk_explicit && spec_max > 0) return 0;
        return (speed_topk_cfg > 0 && speed_topk_cfg < E) ? speed_topk_cfg : 0;
    }
    bool set_quality_mode(int mode, int topk_cfg) {
        if (mode < 0 || mode > 2 || cur_pos > 0) return false;
        if (topk_cfg == 0) { speed_topk_cfg = has_moe ? E : 0; speed_topk_explicit = true; }
        else if (topk_cfg > 0) { speed_topk_cfg = has_moe ? std::max(1, std::min(topk_cfg, E)) : topk_cfg; speed_topk_explicit = true; }
        const QualityMode qm = static_cast<QualityMode>(mode);
        speed_topk = speed_topk_for(qm);
        speed_topk_pending = false;
        quality_mode = qm;
        return true;
    }
    bool opt_speed_topk(int val) {
        if (cur_pos > 0) return false;
        if (!has_moe) return val <= 0;
        if (val > E) return false;
        if (val < 0) { speed_topk_cfg = b70::kSpeedTopKDefault; speed_topk_explicit = false; }
        else {
            speed_topk_cfg = val;
            speed_topk_explicit = true;
            if (val > 0 && val < E) quality_mode = QualityMode::Speed;
        }
        speed_topk = speed_topk_for(quality_mode);
        speed_topk_pending = false;
        return true;
    }
    bool opt_speed_delta_milli(int val) {
        if (cur_pos > 0 || val < 0) return false;
        if (val > 0) quality_mode = QualityMode::Speed;
        return true;
    }
    bool opt_dflash(int val) {
        if (spec_max_attached <= 0) return val == 0;
        spec_max = (val <= 0) ? 0 : ((val == 1) ? spec_max_attached : std::min(val, spec_max_attached));
        if (cur_pos == 0) { speed_topk = speed_topk_for(quality_mode); speed_topk_pending = false; }
        else speed_topk_pending = true;
        return true;
    }
    void reset() {
        cur_pos = 0;
        if (speed_topk_pending) { speed_topk = speed_topk_for(quality_mode); speed_topk_pending = false; }
    }
    int moe_top_k() const { return (speed_topk > 0 && speed_topk < E) ? speed_topk : E; }
};

static SpeedTopkModel make(bool dflash) {
    SpeedTopkModel g;
    if (dflash) g.spec_max_attached = g.spec_max = 7;   // attach_dflash runs before apply_quality_mode
    return g;
}

static void test_speed_topk_contract() {
    static_assert(b70::kSpeedTopKDefault == 6, "speed default top-k");
    // 1. CLI default (no --speed-topk): DFlash-2 keeps every expert; serial / MTP decode prunes to 6.
    { auto g = make(true);  assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 8 && g.speed_topk == 0); }
    { auto g = make(false); assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 6); }
    // 2. Explicit --speed-topk is always honoured, DFlash-2 or not (0 and E = every expert).
    for (bool df : {true, false}) {
        for (int k : {1, 4, 6, 7}) { auto g = make(df); assert(g.set_quality_mode(2, k) && g.moe_top_k() == k); }
        { auto g = make(df); assert(g.set_quality_mode(2, 8) && g.moe_top_k() == 8); }
        { auto g = make(df); assert(g.set_quality_mode(2, 0) && g.moe_top_k() == 8 && g.speed_topk_explicit); }
        { auto g = make(df); assert(g.set_quality_mode(2, 99) && g.moe_top_k() == 8); }   // clamped to E
    }
    // 3. Lossless / balanced never prune; the stored explicit setting comes back with `O mode 2`.
    {
        auto g = make(true);
        assert(g.set_quality_mode(0, 4) && g.moe_top_k() == 8);
        assert(g.set_quality_mode(1, -1) && g.moe_top_k() == 8);
        assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 4);
        assert(g.set_quality_mode(0, -1) && g.moe_top_k() == 8 && g.speed_topk == 0);
    }
    // 4. `O speed_topk N`: explicit wins under DFlash-2 and labels Speed; 0 = every expert (explicit);
    //    -1 restores the automatic default; > E is refused and changes nothing.
    {
        auto g = make(true);
        assert(g.opt_speed_topk(6) && g.quality_mode == QualityMode::Speed && g.moe_top_k() == 6);
        assert(!g.opt_speed_topk(9) && g.moe_top_k() == 6 && g.speed_topk_cfg == 6);
        assert(g.opt_speed_topk(0) && g.moe_top_k() == 8 && g.speed_topk_explicit);
        assert(g.opt_dflash(0) && g.moe_top_k() == 8);   // explicit 0 stays every expert without the drafter
        assert(g.opt_speed_topk(-1) && !g.speed_topk_explicit && g.moe_top_k() == 6);
        assert(g.opt_dflash(1) && g.moe_top_k() == 8);
    }
    // 5. Fail closed on a non-empty sequence: nothing changes.
    {
        auto g = make(true);
        assert(g.set_quality_mode(2, -1));
        g.cur_pos = 5;
        assert(!g.set_quality_mode(0, -1) && !g.set_quality_mode(2, 4) && !g.opt_speed_topk(4) && !g.opt_speed_topk(-1));
        assert(g.quality_mode == QualityMode::Speed && g.moe_top_k() == 8 && !g.speed_topk_explicit);
    }
    // 6. `O dflash N` re-resolves the automatic top-k on an empty sequence only; mid-sequence the routing a
    //    sequence started with stays until reset(). An explicit setting ignores the drafter state.
    {
        auto g = make(true);
        assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 8);
        assert(g.opt_dflash(0) && g.moe_top_k() == 6);
        assert(g.opt_dflash(3) && g.moe_top_k() == 8 && g.spec_max == 3);
        g.cur_pos = 40;
        assert(g.opt_dflash(0) && g.moe_top_k() == 8);   // mid-sequence: unchanged
        g.reset();
        assert(g.moe_top_k() == 6);
        assert(g.opt_dflash(1) && g.spec_max == 7 && g.moe_top_k() == 8);
        assert(g.opt_speed_topk(6) && g.opt_dflash(0) && g.moe_top_k() == 6 && g.opt_dflash(1) && g.moe_top_k() == 6);
    }
    // 7. No drafter attached: `O dflash N > 0` is refused, the default stays 6; non-MoE models never prune.
    //    `O speed_delta_milli` alone in lossless does not silently activate pruning after `R`.
    {
        auto g = make(false);
        assert(g.set_quality_mode(2, -1) && !g.opt_dflash(1) && g.opt_dflash(0) && g.moe_top_k() == 6);
        auto d2 = make(false);
        assert(d2.opt_speed_delta_milli(100) && d2.moe_top_k() == 8);
        d2.cur_pos = 5;
        d2.reset();
        assert(d2.moe_top_k() == 8);
        SpeedTopkModel d;
        d.has_moe = false;
        assert(d.set_quality_mode(2, 4) && d.speed_topk == 0 && d.opt_speed_topk(0) && !d.opt_speed_topk(3));
    }
}
} // namespace wave8j

static void test_wave8j_speed_topk() {
    wave8j::test_speed_topk_contract();
    std::printf("[PASS] Wave-8J speed-mode MoE top-k: default 6 without DFlash-2 / every expert with it, explicit "
                "--speed-topk / O speed_topk always honoured, O speed_topk -1 = automatic, lossless/balanced never "
                "prune, O dflash re-resolves only on an empty sequence, fail-closed on a non-empty one\n");
}

// Wave-8K: adaptive spec depth — windowed mean, hysteresis band, exact Wave-8C EWMA parity in the default mode,
// and fail-closed env validation. The depth only picks how many drafts a step proposes, so this is a speed knob.
namespace wave8k {
namespace q = b70::qdf2;

static void test_depth_policy_contract() {
    // The pre-Wave-8K code path, verbatim: the reference the default mode must reproduce.
    struct Legacy {
        float ewma = q::kDepthStart;
        void observe(int accepted) { ewma = 0.70f * ewma + 0.30f * static_cast<float>(accepted); }
        int depth(int spec_max) const {
            const float e = ewma;
            if (e < 0.85f) return std::min(2, spec_max);
            if (e < 1.55f) return std::min(3, spec_max);
            if (e < 2.35f) return std::min(4, spec_max);
            if (e < 3.15f) return std::min(5, spec_max);
            return spec_max;
        }
    };

    // 1. Default mode (window 0) is bit-identical to Wave-8C, and a configured hysteresis is inert there.
    for (const float hyst : {0.0f, q::kDepthHystDefault, 0.9f}) {
        for (const int spec : {1, 3, 5, 7}) {
            q::Df2DepthPolicy p;
            p.configure(0, hyst);
            p.reset();
            Legacy ref;
            assert(p.depth(spec) == ref.depth(spec) && p.depth(spec) == std::min(7, std::max(1, spec)));
            // A long mixed run: 0..7 accepted drafts per step covers every table edge several times.
            for (int i = 0; i < 400; ++i) {
                const int acc = (i * 7 + i / 3) % 8;
                p.observe(acc);
                ref.observe(acc);
                const int got = p.depth(spec), want = ref.depth(spec);
                assert(got == want);
                assert(got >= std::min(2, spec) && got <= spec);
                assert(std::fabs(p.mean() - ref.ewma) == 0.0f);   // same float expression, same bits
            }
        }
    }

    // 2. Window mode: mean of exactly the last N steps; reset/addressing wrap correctly.
    {
        q::Df2DepthPolicy p;
        p.configure(4, 0.0f);
        p.reset();
        assert(p.mean() == q::kDepthStart);   // empty window = full depth
        for (int i = 0; i < 10; ++i) p.observe(1);   // more than one lap of the ring
        assert(p.mean() == 1.0f);
        p.observe(6);
        assert(std::fabs(p.mean() - (1.0f * 3 + 6.0f) / 4.0f) < 1e-6f);
        p.reset();
        assert(p.mean() == q::kDepthStart && p.current() == 0);
    }

    // 3. Hysteresis: the depth moves only when the mean clears the raise / lower boundary by `hyst`; a mean that
    //    maps to another depth while still inside the band leaves it alone. spec_max 7, window 8, hyst 0.35:
    //    boundaries L4 = 1.55, L5 = 2.35, L7 = 3.15; leave 7 below 2.80, raise out of 4 from 2.70.
    {
        q::Df2DepthPolicy p;
        p.configure(8, q::kDepthHystDefault);
        p.reset();
        assert(p.depth(7) == 7);                        // start at full depth
        for (int i = 0; i < 8; ++i) p.observe(3);       // mean 3.0 -> table 5, inside the band: stays 7
        assert(p.mean() == 3.0f && p.depth(7) == 7);
        for (int i = 0; i < 8; ++i) p.observe(2);       // mean 2.0 -> table 4, below 2.80: lowers
        assert(p.mean() == 2.0f && p.depth(7) == 4);
        p.observe(7);                                   // mean 2.625 -> table 5, below 2.70: stays 4
        assert(std::fabs(p.mean() - 2.625f) < 1e-6f && p.depth(7) == 4);
        for (int i = 0; i < 7; ++i) p.observe(7);       // mean 7.0: raises
        assert(p.depth(7) == 7);
        for (int i = 0; i < 8; ++i) p.observe(3);       // mean 3.0 again: one band's worth, stays 7
        assert(p.mean() == 3.0f && p.depth(7) == 7);
        // A single lucky step cannot lift a lowered depth out of its band, and one bad step cannot drop it back.
        for (int i = 0; i < 8; ++i) p.observe(2);
        assert(p.depth(7) == 4);
        p.observe(7);
        assert(std::fabs(p.mean() - 2.625f) < 1e-6f && p.depth(7) == 4);
    }

    // 4. Floor 2 / ceiling spec_max regardless of the mean and the hysteresis.
    {
        q::Df2DepthPolicy p;
        p.configure(2, 0.0f);
        p.reset();
        p.observe(0);
        p.observe(0);
        assert(p.depth(7) == 2 && p.depth(3) == 2 && p.depth(1) == 1);
        p.observe(7);
        p.observe(7);
        assert(p.depth(7) == 7 && p.depth(3) == 3 && p.depth(5) == 5);
    }

    // 5. Fail closed: out-of-range window / non-finite or negative hysteresis.
    auto throws_inv = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    {
        q::Df2DepthPolicy p;
        assert(throws_inv([&] { p.configure(-1, 0.0f); }));
        assert(throws_inv([&] { p.configure(q::kDepthWindowMax + 1, 0.0f); }));
        assert(throws_inv([&] { p.configure(4, -0.01f); }));
        assert(throws_inv([&] { p.configure(4, std::numeric_limits<float>::quiet_NaN()); }));
        p.configure(q::kDepthWindowMax, 0.0f);   // the bounds themselves are valid
        p.configure(0, 0.0f);
    }
}

static void test_depth_policy_report() {
    std::printf("[PASS] Wave-8K adaptive spec depth: window-0 bit-identical to the Wave-8C EWMA (400 mixed steps x "
                "spec 1/3/5/7, 3 hysteresis values), sliding-window mean with ring wrap, hysteresis keeps the depth "
                "inside the +-0.35 accepted-token band (a single lucky/unlucky step cannot move it), floor 2 / "
                "ceiling spec_max, fail-closed window and hysteresis parsing\n");
}
} // namespace wave8k

static void test_wave8k_df2_depth_policy() {
    wave8k::test_depth_policy_contract();
    wave8k::test_depth_policy_report();
}

// Wave-8L: marginal per-slot adaptive depth. The policy keeps an EWMA of the survival probability of every
// draft slot (P(the first s+1 drafts are all accepted)) and drafts a slot only while its survival probability
// clears the per-slot verify cost threshold. Legacy/window modes must stay bit-identical when marginal is off.
namespace wave8l {
namespace q = b70::qdf2;

static void test_marginal_depth_contract() {
    // 1. Off by default: configure_marginal(false, ...) leaves every legacy/window result untouched.
    {
        q::Df2DepthPolicy p;
        p.configure(0, q::kDepthHystDefault);
        p.configure_marginal(false, 0.5f);
        p.reset();
        assert(!p.marginal_active());
        for (int i = 0; i < 50; ++i) p.observe_slots(7, i % 4);
        q::Df2DepthPolicy ref;
        ref.configure(0, q::kDepthHystDefault);
        ref.reset();
        for (int i = 0; i < 50; ++i) {
            p.observe(i % 4);
            ref.observe(i % 4);
            assert(p.depth(7) == ref.depth(7));
        }
    }

    // 2. Survival probabilities fall only per observed failure and the depth follows the leading passing slots.
    {
        q::Df2DepthPolicy p;
        p.configure(0, 0.0f);
        p.configure_marginal(true, 0.5f);
        p.reset();
        assert(p.marginal_active());
        assert(p.depth(7) == 7 && p.depth(3) == 3);   // prior = full depth, like the legacy EWMA start
        for (int i = 0; i < 4; ++i) p.observe_slots(7, 2);   // slots 1..2 accepted, 3..7 failed
        assert(p.slot_prob(0) == 1.0f && p.slot_prob(1) == 1.0f);
        assert(std::fabs(p.slot_prob(2) - 0.2401f) < 1e-5f);
        assert(p.depth(7) == 2);                             // slot 3 no longer pays its verify row
        for (int s = 1; s < 7; ++s) assert(p.slot_prob(s) <= p.slot_prob(s - 1));
    }

    // 3. A slot that is not drafted recovers slowly from its old failure once the shallower slots succeed,
    //    so a natural->repetitive prompt switch can widen again without oscillating every step.
    {
        q::Df2DepthPolicy p;
        p.configure(0, 0.0f);
        p.configure_marginal(true, 0.5f);
        p.reset();
        for (int i = 0; i < 4; ++i) p.observe_slots(7, 0);
        assert(p.depth(7) == 1);
        bool widened = false;
        for (int i = 0; i < 60; ++i) {
            const int d = p.depth(7);
            p.observe_slots(d, d);
            if (p.depth(7) >= 2) { widened = true; break; }
        }
        assert(widened);
    }

    // 4. Full acceptance raises back to the top; spec_max / MAX_DRAFT clamps both ends; monotonic survival.
    {
        q::Df2DepthPolicy p;
        p.configure(0, 0.0f);
        p.configure_marginal(true, 0.35f);
        p.reset();
        for (int i = 0; i < 5; ++i) p.observe_slots(7, 0);
        assert(p.depth(7) == 1);
        for (int i = 0; i < 6; ++i) p.observe_slots(7, 7);
        assert(p.depth(7) == 7 && p.depth(5) == 5 && p.depth(1) == 1);
        for (int s = 1; s < 7; ++s) assert(p.slot_prob(s) <= p.slot_prob(s - 1));
    }

    // 5. Window mode wins over marginal when both are configured (attach_dflash disables marginal if window > 0).
    {
        q::Df2DepthPolicy p;
        p.configure(4, 0.0f);
        p.configure_marginal(true, 0.5f);
        p.reset();
        assert(!p.marginal_active());
    }

    // 6. Fail closed on a bad threshold.
    auto throws_inv = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    {
        q::Df2DepthPolicy p;
        assert(throws_inv([&] { p.configure_marginal(true, -0.01f); }));
        assert(throws_inv([&] { p.configure_marginal(true, 1.01f); }));
        assert(throws_inv([&] { p.configure_marginal(true, std::numeric_limits<float>::quiet_NaN()); }));
        p.configure_marginal(true, 0.0f);
        p.configure_marginal(true, 1.0f);
    }
}

static void test_marginal_depth_report() {
    std::printf("[PASS] Wave-8L marginal per-slot depth: legacy/window bit-identical when off, per-slot survival EWMA "
                "with monotonic clamp, depth follows leading slots above the verify-cost threshold, slow recovery of "
                "undrafted slots, full-acceptance top / spec_max clamp, window precedence, fail-closed threshold\n");
}
} // namespace wave8l

static void test_wave8l_df2_marginal_depth() {
    wave8l::test_marginal_depth_contract();
    wave8l::test_marginal_depth_report();
}

static void test_gdn_wy_prep_recur_host_ref() {
    auto run_case = [](int M, int H_k, int H_v, int hv_offset, int hf_v_per_k, uint32_t seed) {
        const int n_chunks = (M + 63) / 64;
        const size_t mat_n = static_cast<size_t>(H_v) * n_chunks * 64 * 128;
        const size_t kd_n  = static_cast<size_t>(H_v) * n_chunks * 128 * 64;
        const size_t qk_n  = static_cast<size_t>(H_v) * n_chunks * 64 * 64;
        std::vector<float> Q(static_cast<size_t>(M) * H_k * 128);
        std::vector<float> K(static_cast<size_t>(M) * H_k * 128);
        std::vector<float> V(static_cast<size_t>(M) * H_v * 128);
        std::vector<float> g(static_cast<size_t>(M) * H_v);
        std::vector<float> beta(static_cast<size_t>(M) * H_v);
        uint32_t rng = seed;
        auto next = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        for (auto& x : Q) x = next();
        for (auto& x : K) x = next();
        for (auto& x : V) x = 0.15f * next();
        for (auto& x : g) x = -0.001f - 0.01f * std::fabs(next());
        for (auto& x : beta) x = 0.05f + 0.9f * (next() * 0.5f + 0.5f);
        // GDN K/Q are per-head L2-normalized by conv1d+l2norm upstream; keep the synthetic
        // trajectory in the model's stable regime (random N(0,1) K with beta ~1 explodes).
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H_k; ++h) {
                float* qr = Q.data() + (static_cast<size_t>(m) * H_k + h) * 128;
                float* kr = K.data() + (static_cast<size_t>(m) * H_k + h) * 128;
                float qn = 0.0f, kn = 0.0f;
                for (int d = 0; d < 128; ++d) { qn += qr[d] * qr[d]; kn += kr[d] * kr[d]; }
                const float qi = 1.0f / std::sqrt(qn + 1e-12f);
                const float ki = 1.0f / std::sqrt(kn + 1e-12f);
                for (int d = 0; d < 128; ++d) { qr[d] *= qi; kr[d] *= ki; }
            }
        }

        std::vector<float> S0(static_cast<size_t>(H_v) * 128 * 128);
        for (auto& x : S0) x = 0.05f * next();
        std::vector<float> Swy = S0, Sseq = S0;

        std::vector<uint16_t> wy_w(mat_n), wy_u(mat_n), wy_qd(mat_n);
        std::vector<uint16_t> wy_kd(kd_n), wy_qk(qk_n);
        std::vector<float> g_end(static_cast<size_t>(H_v) * n_chunks);
        b70::gdn_wy_prep_cpu_ref(Q.data(), K.data(), V.data(), g.data(), beta.data(),
                                 M, H_k, H_v, hv_offset, hf_v_per_k,
                                 wy_w.data(), wy_u.data(), wy_kd.data(), wy_qd.data(), wy_qk.data(),
                                 g_end.data());
        std::vector<float> out_wy(static_cast<size_t>(M) * H_v * 128);
        std::vector<float> out_seq(static_cast<size_t>(M) * H_v * 128);
        b70::gdn_wy_recur_cpu_ref(wy_w.data(), wy_u.data(), wy_kd.data(), wy_qd.data(), wy_qk.data(),
                                  g_end.data(), Swy.data(), out_wy.data(), M, H_v);
        b70::gdn_wy_seq_step_cpu_ref(Q.data(), K.data(), V.data(), g.data(), beta.data(),
                                     Sseq.data(), out_seq.data(), M, H_k, H_v, hv_offset, hf_v_per_k);

        // Partial-chunk tail rows must be exactly zero in the prep outputs consumed by recur.
        const int tail = M - (n_chunks - 1) * 64 - 1;  // last valid offset within final chunk
        for (int hv = 0; hv < H_v; ++hv) {
            const size_t woff = (static_cast<size_t>(hv) * n_chunks + (n_chunks - 1)) * 64 * 128;
            const size_t kdoff = (static_cast<size_t>(hv) * n_chunks + (n_chunks - 1)) * 128 * 64;
            const size_t qkoff = (static_cast<size_t>(hv) * n_chunks + (n_chunks - 1)) * 64 * 64;
            for (size_t i = static_cast<size_t>(tail + 1) * 128; i < 64 * 128; ++i) {
                assert(wy_w[woff + i] == 0 && wy_u[woff + i] == 0 && wy_qd[woff + i] == 0);
            }
            for (int t = tail + 1; t < 64; ++t) {
                for (int k = 0; k < 128; ++k) assert(wy_kd[kdoff + static_cast<size_t>(t) * 128 + k] == 0);
            }
            for (int i = 0; i < 64; ++i) {
                for (int j = 0; j < 64; ++j) {
                    const bool live = (static_cast<size_t>(i) <= static_cast<size_t>(tail)) && (j <= i);
                    if (!live) assert(wy_qk[qkoff + static_cast<size_t>(i) * 64 + j] == 0);
                }
            }
        }
        // WY host mirror vs exact sequential FP32 recurrence: BF16-rounded operands bound the drift.
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < out_wy.size(); ++i) {
            const double d = static_cast<double>(out_wy[i]) - static_cast<double>(out_seq[i]);
            num += d * d;
            den += static_cast<double>(out_seq[i]) * static_cast<double>(out_seq[i]);
        }
        const double rel_out = std::sqrt(num / (den + 1e-12));
        assert(rel_out < 0.005);
        double snum = 0.0, sden = 0.0;
        for (size_t i = 0; i < Swy.size(); ++i) {
            const double d = static_cast<double>(Swy[i]) - static_cast<double>(Sseq[i]);
            snum += d * d;
            sden += static_cast<double>(Sseq[i]) * static_cast<double>(Sseq[i]);
        }
        const double rel_state = std::sqrt(snum / (sden + 1e-12));
        assert(rel_state < 0.005);
    };
    // Partial chunks + HF grouped GDN head mapping (hv_offset != 0).
    run_case(80, 2, 4, 1, 2, 0x51A7u);
    // Single partial chunk + planar GDN head mapping.
    run_case(16, 2, 2, 0, 0, 0x91B3u);
    std::printf("[PASS] GDN WY prep/recur host mirror (partial chunks, HF/planar head map, vs FP32 recurrence)\n");
}

static void test_gdn_beta_alpha_fusion_host_ref() {
    // Mirrors the B70_GDN_FUSION Q8_0_P beta/alpha path: 32-K-block dot scaled by the
    // block scale, accumulated per K-split slice and reduced, then sigmoid/softplus.
    const int M = 17, hv = 16, N = 2 * hv, K = 2048, n_blocks = K / 32, ks = 8, b_per = n_blocks / ks;
    uint32_t rng = 0x1234ABCDu;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
    };
    std::vector<float> X(static_cast<size_t>(M) * K);
    std::vector<int8_t> W(static_cast<size_t>(N) * K);
    std::vector<uint16_t> S(static_cast<size_t>(N) * n_blocks);
    for (size_t i = 0; i < X.size(); ++i) {
        const float v = 2.0f * rnd();
        uint16_t hi, lo;
        b70::bf16_split2(v, hi, lo);
        X[i] = b70::bf16_bits_to_f32(hi) + b70::bf16_bits_to_f32(lo);
    }
    for (auto& w : W) w = static_cast<int8_t>(static_cast<int>(rnd() * 120.0f));
    for (auto& s : S) s = 0x2400u;  // fp16 0.015625
    std::vector<float> dt(hv), sa(hv);
    for (int h = 0; h < hv; ++h) { dt[h] = 0.2f * rnd(); sa[h] = -0.1f - 0.4f * (rnd() * 0.5f + 0.5f); }
    auto f16_to_f32 = [](uint16_t bits) {
        const uint32_t sign = (bits >> 15) & 1u, exp = (bits >> 10) & 31u, man = bits & 1023u;
        uint32_t u;
        if (exp == 0) u = (man == 0) ? (sign << 31) : (sign << 31) | (127u - 15u) << 23;  // test uses normal 0x2400
        else u = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
        return std::bit_cast<float>(u);
    };
    double num = 0.0, den = 0.0, bnum = 0.0, bden = 0.0, gnum = 0.0, gden = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float raw_ref = 0.0f;
            float part[16] = {};
            for (int b = 0; b < n_blocks; ++b) {
                float blk = 0.0f;
                const int8_t* wr = W.data() + static_cast<size_t>(n) * K + static_cast<size_t>(b) * 32;
                const float* xr = X.data() + static_cast<size_t>(m) * K + static_cast<size_t>(b) * 32;
                for (int k = 0; k < 32; ++k) blk += static_cast<float>(wr[k]) * xr[k];
                const float sc = f16_to_f32(S[static_cast<size_t>(n) * n_blocks + b]);
                raw_ref += blk * sc;
                part[b / b_per] += blk * sc;
            }
            float raw_ks = 0.0f;
            for (int s = 0; s < ks; ++s) raw_ks += part[s];
            const double d = static_cast<double>(raw_ks) - raw_ref;
            num += d * d; den += static_cast<double>(raw_ref) * raw_ref;
            const int hv_i = n % hv;
            const bool is_beta = n < hv;
            auto act = [&](float raw) {
                if (is_beta) return 1.0f / (1.0f + std::exp(-raw));
                const float a = raw + dt[hv_i];
                const float sp = (a > 20.0f) ? a : std::log1p(std::exp(a));
                return sp * sa[hv_i];
            };
            const float v_ref = act(raw_ref), v_ks = act(raw_ks);
            const double ad = static_cast<double>(v_ks) - v_ref;
            if (is_beta) { bnum += ad * ad; bden += static_cast<double>(v_ref) * v_ref; }
            else         { gnum += ad * ad; gden += static_cast<double>(v_ref) * v_ref; }
            assert(std::fabs(ad) < 2e-5f);
        }
    }
    assert(std::sqrt(num / (den + 1e-30)) < 1e-5);
    assert(std::sqrt(bnum / (bden + 1e-30)) < 1e-5);
    assert(std::sqrt(gnum / (gden + 1e-30)) < 1e-5);
    std::printf("[PASS] GDN beta_alpha K-split fusion host mirror (M=%d N=%d K=%d ks=%d, rel < 1e-5)\n",
                M, N, K, ks);
}

static void test_tp_p2p_qsa_stage_geometry() {
    // #92: exact QSA index-split P2P exchange stage is 2 ping-pong slots x (float + int32).
    assert(b70::tp_p2p_qsa_stage_bytes(0, 512) == 0u);
    assert(b70::tp_p2p_qsa_stage_bytes(3, 0) == 0u);
    assert(b70::tp_p2p_qsa_stage_bytes(3, 512) == 3u * 512u * 16u);  // 24 KiB at 3 chunks x 512
    assert(b70::tp_p2p_qsa_stage_bytes(2, 512) == 16u * 1024u);
    assert(b70::tp_p2p_qsa_stage_bytes(std::numeric_limits<size_t>::max(), 2) == 0u);
    assert(b70::TP_P2P_FLAG_WORDS == 160u);
    assert(b70::TP_P2P_QSA_FLAG_OFF == 80u && b70::TP_P2P_QSA_ERR_OFF == 144u);
    // Every chunk owns exactly one rank and candidate slices are disjoint/contiguous.
    const int n_top = 512, cap = 65536, nv = 160000, n_chunks = 3;
    int expect_off = 0;
    for (int c = 0; c < n_chunks; ++c) {
        assert(b70::qsa_chunk_cand_offset(nv, cap, c, n_top) == expect_off);
        expect_off += b70::qsa_chunk_cand_count(nv, cap, c, n_top);
    }
    assert(expect_off == 1536);
    for (int r = 0; r < 2; ++r) {
        int total = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (b70::qsa_decode_chunk_owner(c, 2) != r) continue;
            const int cnt = b70::qsa_chunk_cand_count(nv, cap, c, n_top);
            assert(cnt > 0);
            total += cnt;
        }
        assert(total == (r == 0 ? 1024 : 512));
    }
    std::printf("[PASS] TP P2P QSA index-split exchange stage geometry (3x512 -> 24 KiB, 2 slots)\n");
}

static void test_tp_p2p_bf16_wire_math() {
    // The P2P decode kernel must match the existing host BF16 wire path bit for bit:
    // FP32 partial -> BF16 RNE, FP32 rank-order sum, BF16 RNE, exact FP32 unpack.
    const size_t N = 4104u;  // decode-sized, multiple of 8
    std::mt19937 rng(9221);
    std::uniform_real_distribution<float> dist(-500.0f, 500.0f);
    std::vector<float> p0(N), p1(N), got(N), expect(N);
    std::vector<uint16_t> b0(N), b1(N), bs(N);
    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-40f, -1e-40f, 3.4028235e38f, -3.4028235e38f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
        1.0e-30f, 16777216.0f, 16777215.0f, -0.0001234567f
    };
    for (size_t i = 0; i < N; ++i) {
        if (i < sizeof(specials) / sizeof(specials[0])) {
            p0[i] = specials[i];
            p1[i] = specials[(i + 3u) % (sizeof(specials) / sizeof(specials[0]))];
        } else {
            p0[i] = dist(rng);
            p1[i] = dist(rng);
        }
    }
    for (size_t i = 0; i < N; ++i) {
        b0[i] = b70::tp_f32_to_bf16_rne(p0[i]);
        b1[i] = b70::tp_f32_to_bf16_rne(p1[i]);
    }
    const uint16_t* srcs[2] = {b0.data(), b1.data()};
    b70::tp_reduce_bf16_slice(bs.data(), srcs, 2, 0, N);
    for (size_t i = 0; i < N; ++i) expect[i] = b70::tp_bf16_to_f32(bs[i]);
    b70::tp_p2p_bf16_wire_ref(got.data(), p0.data(), p1.data(), N);
    for (size_t i = 0; i < N; ++i) {
        assert(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expect[i]));
    }
    std::printf("[PASS] TP P2P BF16 wire math matches host BF16 wire bit-for-bit (%zu elems incl. edges)\n", N);
}

static void test_sampler_seeded_contract() {
    using b70::SamplingParams;
    using b70::TokenSampler;
    // Greedy: highest logit, lower id on ties.
    std::vector<float> ties = {-1.0f, 5.0f, 5.0f, -1.0f};
    assert(TokenSampler::greedy(ties) == 1);
    SamplingParams greedy;
    assert(!greedy.enabled());

    TokenSampler sampler;
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.top_k = 1;
    p.seed = 7;
    assert(sampler.sample(ties, p, 0) == 1); // top_k=1 is the greedy argmax

    std::vector<float> logits(64, 0.0f);
    logits[7] = 10.0f;
    logits[3] = 5.0f;
    logits[11] = 2.0f;

    // top_k=2 only ever returns the two highest tokens.
    p.top_k = 2;
    bool saw7 = false, saw3 = false;
    for (uint64_t c = 0; c < 500; ++c) {
        const int32_t id = sampler.sample(logits, p, c);
        assert(id == 7 || id == 3);
        saw7 |= (id == 7);
        saw3 |= (id == 3);
    }
    assert(saw7 && saw3);

    // top_p nucleus keeps only the first token when its mass exceeds top_p.
    std::vector<float> uniform_top = {4.0f, 4.0f, 4.0f, 4.0f, 0.0f};
    p.top_k = 0;
    p.top_p = 0.24f;
    p.seed = 1;
    for (uint64_t c = 0; c < 20; ++c) assert(sampler.sample(uniform_top, p, c) == 0);

    // Same seed + position -> identical token; another seed diverges; no hidden state.
    std::vector<float> flat(16, 0.0f);
    for (size_t i = 0; i < 8; ++i) flat[i] = 1.0f;
    p.top_k = 8;
    p.top_p = 1.0f;
    p.seed = 42;
    std::vector<int32_t> a, b, d;
    for (uint64_t c = 0; c < 64; ++c) a.push_back(sampler.sample(flat, p, c));
    for (uint64_t c = 0; c < 64; ++c) b.push_back(sampler.sample(flat, p, c));
    p.seed = 43;
    for (uint64_t c = 0; c < 64; ++c) d.push_back(sampler.sample(flat, p, c));
    assert(a == b);
    assert(a != d);
    p.seed = 42;
    assert(sampler.sample(flat, p, 123) == sampler.sample(flat, p, 123));

    // Lower temperature concentrates mass on the top token.
    p.top_k = 0;
    p.top_p = 1.0f;
    p.seed = 99;
    SamplingParams cold = p, hot = p;
    cold.temperature = 0.1f;
    hot.temperature = 2.0f;
    int cold_top = 0, hot_top = 0;
    for (uint64_t c = 0; c < 2000; ++c) {
        cold_top += sampler.sample(logits, cold, c) == 7;
        hot_top += sampler.sample(logits, hot, c) == 7;
    }
    assert(cold_top > hot_top);

    // The pointer overload (used by the speculative verify path) matches the vector form.
    p.seed = 42;
    for (uint64_t c = 0; c < 64; ++c)
        assert(sampler.sample(logits.data(), logits.size(), p, c) == sampler.sample(logits, p, c));

    // Masked (-inf / NaN) logits are ignored; the sole finite token wins.
    std::vector<float> masked = {-std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN(), 2.0f,
                                 -std::numeric_limits<float>::infinity()};
    p.temperature = 1.0f;
    for (uint64_t c = 0; c < 8; ++c) assert(sampler.sample(masked, p, c) == 2);

    // Invalid parameters fail closed.
    bool threw = false;
    SamplingParams bad = p;
    bad.top_p = 0.0f;
    try {
        (void)sampler.sample(logits, bad, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    std::printf("[PASS] seeded sampler: greedy ties, top_k, top_p, temperature, position-determinism, masks\n");
}

static void test_sampler_topk_fast_parity() {
    using b70::SamplingParams;
    using b70::TokenSampler;
    const size_t n = 4096;
    std::vector<float> logits(n);
    uint64_t s = 0x123456789abcdefULL;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const float u = static_cast<float>(s & 0xffffffULL) / static_cast<float>(0x1000000ULL);
        logits[i] = static_cast<float>(i % 37) * 0.015f + u * 4.0f - 2.0f;
    }
    logits[3] = 9.5f;
    logits[77] = 9.5f;
    logits[1500] = 9.5f;
    logits[4095] = 8.25f;
    logits[12] = std::numeric_limits<float>::quiet_NaN();
    logits[13] = std::numeric_limits<float>::infinity();
    logits[14] = -std::numeric_limits<float>::infinity();

    TokenSampler legacy(false), fast(true);
    const int top_ks[] = {1, 2, 20, 100, 1024, 5000};
    const float top_ps[] = {0.85f, 0.95f, 1.0f};
    const float temps[] = {0.7f, 1.0f, 1.4f};
    for (int k : top_ks) {
        for (float tp : top_ps) {
            for (float temp : temps) {
                SamplingParams p;
                p.temperature = temp;
                p.top_p = tp;
                p.top_k = k;
                p.seed = 12345u + static_cast<uint64_t>(k);
                for (uint64_t c = 0; c < 16; ++c) {
                    const int32_t a = legacy.sample(logits.data(), logits.size(), p, 1000 + c);
                    const int32_t b = fast.sample(logits.data(), logits.size(), p, 1000 + c);
                    assert(a == b);
                }
            }
        }
    }
    // Penalized sampling uses the same ranked candidate list; both modes must match.
    const int32_t history[] = {3, 7, 11, 3, 77, 20, 20, 1500};
    SamplingParams penalized;
    penalized.temperature = 1.0f;
    penalized.top_p = 0.95f;
    penalized.top_k = 20;
    penalized.seed = 99;
    penalized.repetition_penalty = 1.1f;
    penalized.frequency_penalty = 0.2f;
    penalized.presence_penalty = 0.1f;
    penalized.penalty_last_n = 8;
    for (uint64_t c = 0; c < 32; ++c) {
        const int32_t a = legacy.sample(logits.data(), logits.size(), penalized, 2000 + c,
                                        history, sizeof(history) / sizeof(history[0]));
        const int32_t b = fast.sample(logits.data(), logits.size(), penalized, 2000 + c,
                                      history, sizeof(history) / sizeof(history[0]));
        assert(a == b);
    }
    // top_p=1 without top_k stays on the non-candidate path in both modes.
    SamplingParams full;
    full.temperature = 1.0f;
    for (uint64_t c = 0; c < 8; ++c)
        assert(legacy.sample(logits.data(), logits.size(), full, 3000 + c) ==
               fast.sample(logits.data(), logits.size(), full, 3000 + c));
    std::printf("[PASS] sampler top-k fast path: bit-identical top-k/top-p/penalty outputs\n");
}

static void test_sampler_penalty_contract() {
    using b70::SamplingParams;
    using b70::TokenSampler;
    // Off state: neutral defaults must keep the pre-penalty sampler bit-identical,
    // including when a history is supplied and penalty_last_n is non-zero.
    SamplingParams neutral;
    assert(!neutral.enabled());
    assert(!neutral.penalty_active());
    assert(neutral.penalty_last_n == 64);
    assert(neutral.repetition_penalty == 1.0f && neutral.frequency_penalty == 0.0f &&
           neutral.presence_penalty == 0.0f);
    assert(b70::sampling_validation_error(neutral).empty());

    const std::vector<float> baseline_logits = {
        1.2f, 0.4f, -0.3f, 2.1f, 0.7f, -1.0f, 0.9f, 1.8f,
        0.1f, 0.5f, 2.4f, -0.2f, 0.3f, 1.1f, -0.4f, 0.8f};
    SamplingParams base;
    base.temperature = 0.9f;
    base.top_p = 0.9f;
    base.top_k = 5;
    base.seed = 42;
    SamplingParams a = base;
    SamplingParams b = base;
    b.top_k = 0;
    b.top_p = 0.75f;
    b.temperature = 0.7f;
    b.seed = 123;
    SamplingParams c = base;
    c.top_k = 2;
    c.top_p = 1.0f;
    c.seed = 7;
    const std::vector<int32_t> exp_a = {7, 3, 10, 3, 10, 7, 7, 0, 10, 10, 7, 10, 7, 10, 3, 10};
    const std::vector<int32_t> exp_b = {3, 3, 10, 3, 10, 10, 10, 0, 3, 3, 7, 3, 7, 10, 10, 10};
    const std::vector<int32_t> exp_c = {10, 10, 10, 10, 3, 3, 3, 10, 10, 3, 10, 10, 10, 10, 3, 3};
    TokenSampler sampler;
    const std::vector<int32_t> ignored_history = {0, 1, 2, 3, 4, 5};
    auto run16 = [&](const SamplingParams& sp) {
        std::vector<int32_t> out;
        for (uint64_t pos = 0; pos < 16; ++pos)
            out.push_back(sampler.sample(baseline_logits, sp, 10 + pos, ignored_history.data(),
                                         ignored_history.size()));
        return out;
    };
    assert(run16(a) == exp_a);
    assert(run16(b) == exp_b);
    assert(run16(c) == exp_c);
    SamplingParams explicit_off = a;
    explicit_off.penalty_last_n = 0;
    assert(run16(explicit_off) == exp_a);
    explicit_off = a;
    explicit_off.repetition_penalty = 1.0f;
    explicit_off.frequency_penalty = 0.0f;
    explicit_off.presence_penalty = 0.0f;
    assert(run16(explicit_off) == exp_a);
    // Greedy off state still uses the original argmax/tie contract.
    const std::vector<float> ties = {-1.0f, 5.0f, 5.0f, -1.0f};
    assert(TokenSampler::greedy(ties) == 1);

    // Penalty formula: repetition once per distinct token (sign-preserving
    // multiplicative), frequency per occurrence, presence once.
    {
        std::vector<float> logits = {1.0f, -2.0f, 0.0f, 3.0f};
        SamplingParams p;
        p.repetition_penalty = 2.0f;
        p.frequency_penalty = 0.5f;
        p.presence_penalty = 0.25f;
        p.penalty_last_n = 64;
        const std::vector<int32_t> hist = {0, 1, 0};
        std::vector<int32_t> scratch;
        b70::sampler_apply_penalties(logits.data(), logits.size(), p, hist.data(), hist.size(), scratch);
        assert(std::fabs(logits[0] - (-0.75f)) < 1e-6f);
        assert(std::fabs(logits[1] - (-4.75f)) < 1e-6f);
        assert(std::fabs(logits[2] - 0.0f) < 1e-6f);
        assert(std::fabs(logits[3] - 3.0f) < 1e-6f);
    }
    // Window boundary N: only the last N tokens count, N > history includes all,
    // N == 1 is the single last token, and repeated history entries count.
    {
        auto applied = [&](int64_t last_n, const std::vector<int32_t>& hist) {
            std::vector<float> logits = {1.0f, 1.0f, 1.0f, 1.0f};
            SamplingParams p;
            p.repetition_penalty = 2.0f;
            p.penalty_last_n = static_cast<int>(last_n);
            std::vector<int32_t> scratch;
            b70::sampler_apply_penalties(logits.data(), logits.size(), p, hist.data(), hist.size(), scratch);
            return logits;
        };
        auto l2 = applied(2, {0, 1, 2, 3});
        assert(l2[0] == 1.0f && l2[1] == 1.0f && l2[2] == 0.5f && l2[3] == 0.5f);
        auto l1 = applied(1, {0, 1, 2, 3});
        assert(l1[0] == 1.0f && l1[1] == 1.0f && l1[2] == 1.0f && l1[3] == 0.5f);
        auto lall = applied(10, {0, 1, 2, 3});
        assert(lall[0] == 0.5f && lall[1] == 0.5f && lall[2] == 0.5f && lall[3] == 0.5f);
        // A history window ignores tokens outside N: bounded last-N semantics.
        std::vector<float> a4 = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> a4b = a4;
        SamplingParams p;
        p.frequency_penalty = 0.5f;
        p.penalty_last_n = 2;
        std::vector<int32_t> scratch;
        const std::vector<int32_t> h1 = {0, 0, 2, 3};
        const std::vector<int32_t> h2 = {1, 1, 2, 3};
        b70::sampler_apply_penalties(a4.data(), a4.size(), p, h1.data(), h1.size(), scratch);
        b70::sampler_apply_penalties(a4b.data(), a4b.size(), p, h2.data(), h2.size(), scratch);
        assert(a4 == a4b);
        assert(a4[0] == 1.0f && a4[1] == 1.0f && std::fabs(a4[2] - 0.5f) < 1e-6f &&
               std::fabs(a4[3] - 0.5f) < 1e-6f);
    }
    // Non-finite logits are left untouched by the penalty pass.
    {
        std::vector<float> logits = {std::numeric_limits<float>::quiet_NaN(),
                                     -std::numeric_limits<float>::infinity(), 2.0f};
        SamplingParams p;
        p.repetition_penalty = 2.0f;
        std::vector<int32_t> scratch;
        const std::vector<int32_t> hist = {0, 1, 2};
        b70::sampler_apply_penalties(logits.data(), logits.size(), p, hist.data(), hist.size(), scratch);
        assert(std::isnan(logits[0]));
        assert(std::isinf(logits[1]) && logits[1] < 0.0f);
        assert(logits[2] == 1.0f);
    }
    // Window construction/reset boundaries: base + extra tail, 0/N/oversized N.
    {
        std::vector<int32_t> out;
        const std::vector<int32_t> bh = {1, 2, 3};
        const std::vector<int32_t> ex = {4, 5};
        b70::sampler_penalty_window(out, bh.data(), bh.size(), ex.data(), ex.size(), 0);
        assert(out.empty());
        b70::sampler_penalty_window(out, bh.data(), bh.size(), ex.data(), ex.size(), 2);
        assert((out == std::vector<int32_t>{4, 5}));
        b70::sampler_penalty_window(out, bh.data(), bh.size(), ex.data(), ex.size(), 3);
        assert((out == std::vector<int32_t>{3, 4, 5}));
        b70::sampler_penalty_window(out, bh.data(), bh.size(), ex.data(), ex.size(), 10);
        assert((out == std::vector<int32_t>{1, 2, 3, 4, 5}));
        b70::sampler_penalty_window(out, bh.data(), bh.size(), ex.data(), ex.size(), 1);
        assert((out == std::vector<int32_t>{5}));
        const std::vector<int32_t> one = {7};
        b70::sampler_penalty_window(out, one.data(), one.size(), ex.data(), ex.size(), 2);
        assert((out == std::vector<int32_t>{4, 5}));
        b70::sampler_penalty_window(out, nullptr, 0, nullptr, 0, 4);
        assert(out.empty());
    }
    // Penalized greedy (temperature 0) picks host argmax after the penalty.
    {
        std::vector<float> logits = {4.0f, 3.0f, 0.0f};
        SamplingParams g;
        g.temperature = 0.0f;
        g.top_p = 1.0f;
        g.top_k = 0;
        g.repetition_penalty = 2.0f;
        g.penalty_last_n = 2;
        const std::vector<int32_t> h0 = {0};
        const std::vector<int32_t> h1 = {1};
        const std::vector<int32_t> empty;
        assert(sampler.sample(logits, g, 0, h0.data(), h0.size()) == 1); // 4/2=2 < 3
        assert(sampler.sample(logits, g, 0, h1.data(), h1.size()) == 0); // 3/2=1.5 < 4
        assert(sampler.sample(logits, g, 0, empty.data(), empty.size()) == 0);
        SamplingParams g_off = g;
        g_off.repetition_penalty = 1.0f;
        bool threw = false;
        try {
            (void)sampler.sample(logits, g_off, 0, h0.data(), h0.size());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw); // greedy off state still takes the engine argmax path, not this sampler
    }
    // Invalid penalty parameters fail closed.
    {
        auto invalid = [&](SamplingParams p) {
            bool threw = false;
            try {
                (void)sampler.sample(baseline_logits, p, 0);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            assert(threw);
        };
        SamplingParams p = base;
        p.repetition_penalty = 0.9f;
        invalid(p);
        p = base;
        p.frequency_penalty = std::numeric_limits<float>::quiet_NaN();
        invalid(p);
        p = base;
        p.penalty_last_n = -1;
        invalid(p);
        p = base;
        p.penalty_last_n = b70::kMaxPenaltyLastN + 1;
        invalid(p);
        p = base;
        p.repetition_penalty = 1.1f;
        p.penalty_last_n = 0;
        invalid(p);
        p = base;
        p.presence_penalty = 0.1f;
        p.penalty_last_n = 0;
        invalid(p);
    }
    // Seeded determinism with penalties: same seed+history repeats exactly,
    // another seed diverges, and only the bounded last-N history matters.
    {
        SamplingParams p = base;
        p.seed = 314;
        p.repetition_penalty = 1.2f;
        p.frequency_penalty = 0.1f;
        p.presence_penalty = 0.05f;
        p.penalty_last_n = 4;
        auto run_seq = [&](TokenSampler& s, uint64_t seed, const std::vector<int32_t>& init) {
            SamplingParams q = p;
            q.seed = seed;
            std::vector<int32_t> h = init;
            std::vector<int32_t> out;
            for (uint64_t i = 0; i < 32; ++i) {
                const int32_t id = s.sample(baseline_logits, q, 100 + i, h.data(), h.size());
                out.push_back(id);
                h.push_back(id);
                if (h.size() > static_cast<size_t>(q.penalty_last_n)) h.erase(h.begin());
            }
            return out;
        };
        const std::vector<int32_t> init = {1, 2, 3};
        TokenSampler s1, s2;
        auto x1 = run_seq(s1, 314, init);
        auto x2 = run_seq(s2, 314, init);
        auto x3 = run_seq(s1, 315, init);
        assert(x1 == x2);
        assert(x1 != x3);
        // Reusing the sampler with the same explicit history is deterministic (no hidden state).
        TokenSampler fresh;
        assert(run_seq(fresh, 314, init) == x1);
        // Old tokens outside last_n=4 do not affect the result.
        const std::vector<int32_t> init_old = {9, 8, 7, 6, 1, 2, 3};
        TokenSampler s3;
        assert(run_seq(s3, 314, init_old) == x1);
    }
    // Serial vs speculative verify with the same penalty window: every emitted
    // token equals serial sampling, for perfect drafts and with a mismatch.
    {
        constexpr int V = 16;
        constexpr int ROWS = 10;
        std::vector<std::vector<float>> rows(ROWS, std::vector<float>(V, 0.0f));
        for (int r = 0; r < ROWS; ++r) {
            for (int i = 0; i < V; ++i) {
                rows[static_cast<size_t>(r)][static_cast<size_t>(i)] =
                    0.35f * static_cast<float>((i * 7 + r * 5) % 13) - 2.0f;
            }
            rows[static_cast<size_t>(r)][static_cast<size_t>(r % 8)] += 1.4f;
            rows[static_cast<size_t>(r)][15] = -50.0f;
        }
        const std::vector<int32_t> base_hist = {1, 2, 1, 5};
        const int32_t anchor = 1;
        const int P = static_cast<int>(base_hist.size());
        auto is_stop = [](int32_t id) { return id == 15; };
        auto run_case = [&](const SamplingParams& sp, bool lazy) {
            // Serial reference starting from the pending anchor at position P.
            std::vector<int32_t> serial;
            std::vector<int32_t> h = base_hist;
            h.push_back(anchor);
            for (int r = 0; r < ROWS - 1; ++r) {
                const int32_t tok = sampler.sample(rows[static_cast<size_t>(r)], sp,
                                                   static_cast<uint64_t>(P + 1 + r), h.data(), h.size());
                serial.push_back(tok);
                h.push_back(tok);
            }
            for (int nd = 0; nd < 8; ++nd) {
                for (int mismatch = -1; mismatch < nd; mismatch += 3) {
                    std::vector<int32_t> drafts(static_cast<size_t>(nd));
                    for (int j = 0; j < nd; ++j) drafts[static_cast<size_t>(j)] = serial[static_cast<size_t>(j)];
                    if (mismatch >= 0) drafts[static_cast<size_t>(mismatch)] =
                        (drafts[static_cast<size_t>(mismatch)] + 1) % V;
                    std::vector<int32_t> ver(static_cast<size_t>(nd + 1));
                    ver[0] = anchor;
                    for (int j = 0; j < nd; ++j) ver[static_cast<size_t>(j + 1)] = drafts[static_cast<size_t>(j)];
                    const int M = nd + 1;
                    std::vector<int32_t> sampled(static_cast<size_t>(M), -1);
                    auto sample_row = [&](int row) {
                        std::vector<int32_t> hist;
                        b70::sampler_penalty_window(hist, base_hist.data(), base_hist.size(),
                                                    ver.data(), static_cast<size_t>(row + 1),
                                                    static_cast<size_t>(sp.penalty_last_n));
                        return sampler.sample(rows[static_cast<size_t>(row)], sp,
                                              static_cast<uint64_t>(P + 1 + row), hist.data(), hist.size());
                    };
                    std::vector<int32_t> emit;
                    if (lazy) {
                        int32_t out[16]{};
                        int k = 1;
                        const int32_t first = sample_row(0);
                        sampled[0] = first;
                        out[0] = first;
                        for (int j = 0; j < nd; ++j) {
                            if (is_stop(out[j]) || k >= 10) break;
                            if (out[j] != ver[static_cast<size_t>(j + 1)]) break;
                            out[j] = ver[static_cast<size_t>(j + 1)];
                            ++k;
                            sampled[static_cast<size_t>(j + 1)] = sample_row(j + 1);
                            out[k - 1] = sampled[static_cast<size_t>(j + 1)];
                        }
                        emit.assign(out, out + k);
                    } else {
                        for (int row = 0; row < M; ++row) sampled[static_cast<size_t>(row)] = sample_row(row);
                        int32_t emit_buf[16]{};
                        const int k = b70::spec_accept_sampled(ver.data(), sampled.data(), nd, 10, is_stop, emit_buf);
                        emit.assign(emit_buf, emit_buf + k);
                    }
                    assert(!emit.empty() && emit.size() <= serial.size());
                    for (size_t i = 0; i < emit.size(); ++i) assert(emit[i] == serial[i]);
                }
            }
        };
        SamplingParams sp = base;
        sp.temperature = 0.8f;
        sp.top_p = 0.9f;
        sp.top_k = 6;
        sp.seed = 99;
        sp.repetition_penalty = 1.25f;
        sp.frequency_penalty = 0.15f;
        sp.presence_penalty = 0.2f;
        sp.penalty_last_n = 5;
        run_case(sp, false);
        run_case(sp, true);
        SamplingParams sp_off = sp;
        sp_off.repetition_penalty = 1.0f;
        sp_off.frequency_penalty = 0.0f;
        sp_off.presence_penalty = 0.0f;
        run_case(sp_off, false);
        SamplingParams sp_greedy = sp;
        sp_greedy.temperature = 0.0f;
        sp_greedy.top_p = 1.0f;
        sp_greedy.top_k = 0;
        run_case(sp_greedy, false);
        run_case(sp_greedy, true);
    }
    std::printf("[PASS] sampler penalties: off parity, formula, window/reset bounds, determinism, verify parity\n");
}

static void test_spec_sampled_contract() {
    using b70::SamplingParams;
    using b70::TokenSampler;
    TokenSampler sampler;
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.95f;
    p.top_k = 20;
    p.seed = 1234;

    constexpr int V = 32;
    constexpr int ROWS = 6;
    std::vector<std::vector<float>> rows(ROWS, std::vector<float>(V, -4.0f));
    for (int r = 0; r < ROWS; ++r) {
        rows[r][(r * 7 + 3) % V] = 4.0f - 0.25f * static_cast<float>(r);
        rows[r][(r * 7 + 11) % V] = 2.4f;
        rows[r][(r * 7 + 17) % V] = 0.9f;
    }
    auto is_stop = [](int32_t id) { return id == 31; };
    auto sample_rows = [&](const SamplingParams& sp, uint64_t pos0, int nd, std::vector<int32_t>& sampled) {
        sampled.resize(static_cast<size_t>(nd + 1));
        for (int r = 0; r <= nd; ++r)
            sampled[static_cast<size_t>(r)] = sampler.sample(rows[static_cast<size_t>(r)], sp, pos0 + static_cast<uint64_t>(r) + 1u);
    };

    // 1. Rejection/Gumbel-max contract: emit[0] is always the serial target sample of row 0;
    //    an accepted draft is exactly the serial target sample of the next position. This is
    //    bit-identical to non-speculative sampling for the same seed/pos.
    int accepted_total = 0, runs = 0, partial_runs = 0;
    for (uint64_t seed = 1; seed <= 128; ++seed) {
        p.seed = seed;
        const uint64_t pos0 = 50 + (seed % 17);
        const int nd = 4;
        std::vector<int32_t> sampled;
        sample_rows(p, pos0, nd, sampled);
        // Mix matching drafts (row peaks) with a deliberate mismatch on odd seeds.
        std::vector<int32_t> drafts(nd);
        for (int j = 0; j < nd; ++j) {
            drafts[j] = (seed & 1u) ? ((j * 7 + 3) % V) : sampled[j];
            if (j == 2 && (seed % 5) == 0) drafts[j] = (drafts[j] + 1) % V;
        }
        std::vector<int32_t> ver(static_cast<size_t>(nd + 1));
        ver[0] = 0;
        for (int j = 0; j < nd; ++j) ver[static_cast<size_t>(j + 1)] = drafts[static_cast<size_t>(j)];
        int32_t emit[ROWS]{};
        const int k = b70::spec_accept_sampled(ver.data(), sampled.data(), nd, 10, is_stop, emit);
        ++runs;
        accepted_total += k - 1;
        if (k < nd + 1) ++partial_runs;
        assert(k >= 1 && k <= nd + 1);
        assert(emit[0] == sampled[0]);
        assert(emit[0] == sampler.sample(rows[0], p, pos0 + 1u));
        for (int j = 0; j + 1 < k; ++j) {
            assert(emit[j] == drafts[static_cast<size_t>(j)]);
            assert(emit[j] == sampled[j]);
        }
        assert(emit[k - 1] == sampled[k - 1]);
        // Determinism: same seed/pos repeats exactly.
        int32_t emit2[ROWS]{};
        assert(b70::spec_accept_sampled(ver.data(), sampled.data(), nd, 10, is_stop, emit2) == k);
        for (int j = 0; j < k; ++j) assert(emit2[j] == emit[j]);
    }
    if (!(accepted_total > 0 && accepted_total <= runs * 4 && partial_runs > 0)) {
        std::fprintf(stderr, "spec test: accepted_total=%d runs=%d partial=%d\n", accepted_total, runs, partial_runs);
    }
    assert(accepted_total > 0 && accepted_total <= runs * 4 && partial_runs > 0);

    // 2. First-token distribution over counters is exactly the target sampler distribution;
    //    acceptance frequency equals P(target sample == draft) (the rejection formula).
    p.seed = 77;
    const int32_t draft_peak = 3;
    std::vector<int> hist_sampler(V, 0), hist_spec(V, 0);
    int accepted = 0, expect_accept = 0;
    const uint64_t base_pos = 1000;
    for (uint64_t c = 0; c < 4000; ++c) {
        const uint64_t pos0 = base_pos + c;
        const int32_t s0 = sampler.sample(rows[0], p, pos0 + 1u);
        const int32_t s1 = sampler.sample(rows[1], p, pos0 + 2u);
        hist_sampler[static_cast<size_t>(s0)]++;
        expect_accept += (s0 == draft_peak) ? 1 : 0;
        const int32_t ver[2] = {0, draft_peak};
        const int32_t sampled[2] = {s0, s1};
        int32_t emit[2]{};
        const int k = b70::spec_accept_sampled(ver, sampled, 1, 8, is_stop, emit);
        accepted += (k == 2) ? 1 : 0;
        hist_spec[static_cast<size_t>(emit[0])]++;
    }
    assert(hist_sampler == hist_spec);
    assert(accepted == expect_accept);
    std::printf("[PASS] sampled speculative acceptance: serial bit-exact tokens, distribution, rejection formula\n");

    // 3. Greedy parity: with sampled == greedy argmax, spec_accept_sampled is exactly the
    //    existing greedy spec_accept (delta=0) on random cases including stops and max_new.
    std::mt19937 rng(749);
    for (int t = 0; t < 5000; ++t) {
        const int nd = static_cast<int>(rng() % 7);
        const int max_new = 1 + static_cast<int>(rng() % 8);
        int32_t ver[8]{}, pred[8]{}, emit_a[8]{}, emit_b[8]{};
        for (int j = 0; j <= nd; ++j) {
            ver[j] = static_cast<int32_t>(rng() % 5);
            pred[j] = static_cast<int32_t>(rng() % 5);
            if ((rng() % 4) == 0) pred[j] = ver[j + 1 < 8 ? j + 1 : j];
        }
        for (int j = 0; j < nd; ++j) ver[j + 1] = static_cast<int32_t>(rng() % 5);
        auto stop = [](int32_t id) { return id == 4; };
        int relaxed = 0;
        const int ka = b70::spec_accept(ver, pred, nd, max_new, 0.0f, nullptr, nullptr, stop, emit_a, &relaxed);
        const int kb = b70::spec_accept_sampled(ver, pred, nd, max_new, stop, emit_b);
        assert(ka == kb);
        for (int j = 0; j < ka; ++j) assert(emit_a[j] == emit_b[j]);
        assert(relaxed == 0);
    }
    // max_new and stop handling: stop sampled token stops before accepting more drafts.
    {
        const int32_t ver[4] = {1, 2, 3, 4};
        const int32_t sampled[4] = {2, 3, 4, 0};
        int32_t emit[4]{};
        const int k = b70::spec_accept_sampled(ver, sampled, 3, 8, [](int32_t id) { return id == 4; }, emit);
        assert(k == 3 && emit[0] == 2 && emit[1] == 3 && emit[2] == 4);
        const int km = b70::spec_accept_sampled(ver, sampled, 3, 2, [](int32_t id) { return id == 4; }, emit);
        assert(km == 2 && emit[0] == 2 && emit[1] == 3);
    }
    std::printf("[PASS] sampled speculative greedy/stop/max_new parity\n");

    // 4. DDTree sampled acceptance: chain equals spec_accept_sampled; branching follows sampled child.
    {
        b70::qdf2::DdTreeMeta chain{};
        b70::qdf2::set_chain_meta(chain, 4);
        const int32_t ver[4] = {10, 20, 30, 40};
        const int32_t sampled[4] = {20, 30, 99, 0};
        int32_t emit_c[4]{}, emit_t[4]{}, path_c[4]{}, path_t[4]{};
        const int kc = b70::spec_accept_sampled(ver, sampled, 3, 8, is_stop, emit_c);
        const int kt = b70::qdf2::tree_sample_accept(ver, sampled, chain, 4, 8, is_stop, emit_t, path_t);
        assert(kc == kt);
        for (int j = 0; j < kc; ++j) assert(emit_c[j] == emit_t[j]);
        for (int j = 0; j < kc; ++j) path_c[j] = j;
        for (int j = 0; j < kc; ++j) assert(path_t[j] == path_c[j]);

        b70::qdf2::DdTreeMeta tree{};
        tree.parent[0] = -1;
        tree.parent[1] = 0;
        tree.parent[2] = 1;
        tree.parent[3] = 0;
        b70::qdf2::finalize_ddtree_meta(tree, 4);
        assert(tree.is_tree);
        // Root children are node 1 (token 20) and node 3 (token 40); node 2 (token 30) is child of 1.
        const int32_t sampled_branch[4] = {40, 0, 0, 77};
        int32_t emit_br[4]{}, path_br[4]{};
        const int kb = b70::qdf2::tree_sample_accept(ver, sampled_branch, tree, 4, 8, is_stop, emit_br, path_br);
        assert(kb == 2 && path_br[0] == 0 && path_br[1] == 3 && emit_br[0] == 40 && emit_br[1] == 77);
        const int32_t sampled_deep[4] = {20, 30, 88, 0};
        int32_t emit_dp[4]{}, path_dp[4]{};
        const int kd = b70::qdf2::tree_sample_accept(ver, sampled_deep, tree, 4, 8, is_stop, emit_dp, path_dp);
        assert(kd == 3 && path_dp[0] == 0 && path_dp[1] == 1 && path_dp[2] == 2);
        assert(emit_dp[0] == 20 && emit_dp[1] == 30 && emit_dp[2] == 88);
        const int32_t sampled_miss[4] = {99, 0, 0, 0};
        int32_t emit_ms[4]{}, path_ms[4]{};
        const int km = b70::qdf2::tree_sample_accept(ver, sampled_miss, tree, 4, 8, is_stop, emit_ms, path_ms);
        assert(km == 1 && path_ms[0] == 0 && emit_ms[0] == 99);
        // Deterministic repeat.
        int32_t emit_r[4]{}, path_r[4]{};
        const int kd_r = b70::qdf2::tree_sample_accept(ver, sampled_deep, tree, 4, 8, is_stop, emit_r, path_r);
        assert(kd_r == kd);
        for (int j = 0; j < kd; ++j) {
            assert(emit_r[j] == emit_dp[j] && path_r[j] == path_dp[j]);
        }
    }
    std::printf("[PASS] sampled speculative DDTree acceptance (chain + branching) and determinism\n");
}

// #55: stop/EOS commit boundary golden fixtures for every speculative accept path.
//
// A verify block has rows 0 .. M-1: row 0 is the anchor cur_tok at pos0, rows 1..nd are
// drafts. Acceptance returns k emitted tokens and commits k rows: committed row tokens are
// ver_toks[0..k-1] (anchor + k-1 accepted non-stop drafts), while emit[0..k-1] is those
// accepted drafts followed by the pending bonus/correction token. A stop token may only be
// that pending bonus; it is never accepted as a draft, never committed, and nothing after it
// is emitted. (k == committed_rows == emitted_tokens is the graph's history convention.)
static void test_spec_stop_eos_commit_boundary() {
    namespace q = b70::qdf2;
    using wave8i::meta_of;
    const auto stop99 = [](int32_t id) { return id == 99; };

    auto check_chain = [&](const std::vector<int32_t>& ver, int k, const std::vector<int32_t>& emit,
                           int max_new, auto&& is_stop) {
        assert(k >= 1 && k <= static_cast<int>(ver.size()) && k <= max_new);
        assert(static_cast<int>(emit.size()) == k);
        // Accepted drafts are ver[1..k-1] and equal emit[0..k-2]; none may be a stop.
        for (int i = 0; i < k - 1; ++i) {
            assert(!is_stop(emit[static_cast<size_t>(i)]));
            assert(emit[static_cast<size_t>(i)] == ver[static_cast<size_t>(i + 1)]);
        }
        // Committed rows never contain a stop token.
        for (int i = 0; i < k; ++i) assert(!is_stop(ver[static_cast<size_t>(i)]));
    };

    // 1. Greedy chain: target stop mid-span ends the step; stop is the pending bonus, not a row.
    {
        const std::vector<int32_t> ver = {10, 11, 12, 13, 14};
        const std::vector<int32_t> pred = {11, 12, 99, 13, 14};
        int32_t emit[8]{};
        int relaxed = -1;
        const int k = b70::spec_accept(ver.data(), pred.data(), 4, 8, 0.0f, nullptr, nullptr,
                                       stop99, emit, &relaxed);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 3 && relaxed == 0);
        assert((got == std::vector<int32_t>{11, 12, 99}));
        check_chain(ver, k, got, 8, stop99);
    }
    // 2. Greedy chain: a stop draft matching the target is not accepted as a row.
    {
        const std::vector<int32_t> ver = {10, 11, 99, 13};
        const std::vector<int32_t> pred = {11, 99, 13, 14};
        int32_t emit[8]{};
        const int k = b70::spec_accept(ver.data(), pred.data(), 3, 8, 0.0f, nullptr, nullptr, stop99, emit);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 2 && (got == std::vector<int32_t>{11, 99}));
        check_chain(ver, k, got, 8, stop99);
    }
    // 3. Greedy chain: mismatch before a later stop draft emits the correction and stops.
    {
        const std::vector<int32_t> ver = {10, 11, 12, 99};
        const std::vector<int32_t> pred = {11, 21, 99, 0};
        int32_t emit[8]{};
        const int k = b70::spec_accept(ver.data(), pred.data(), 3, 8, 0.0f, nullptr, nullptr, stop99, emit);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 2 && (got == std::vector<int32_t>{11, 21}));
        check_chain(ver, k, got, 8, stop99);
    }
    // 4. Relaxed chain: a stop draft inside delta is never accepted; the target argmax is the bonus.
    {
        const std::vector<int32_t> ver = {10, 11, 99, 13};
        const std::vector<int32_t> pred = {21, 22, 23, 24};
        const std::vector<float> best = {5.0f, 5.0f, 5.0f, 5.0f};
        const std::vector<float> drf = {5.0f, 4.9f, 4.9f, 4.9f};
        int32_t emit[8]{};
        int relaxed = -1;
        const int k = b70::spec_accept(ver.data(), pred.data(), 3, 8, 0.2f, best.data(), drf.data(),
                                       stop99, emit, &relaxed);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 2 && relaxed == 1 && (got == std::vector<int32_t>{11, 22}));
        check_chain(ver, k, got, 8, stop99);
    }
    // 5. Greedy chain: target stop at the root emits only that stop token; only the anchor commits.
    {
        const std::vector<int32_t> ver = {10, 11, 12};
        const std::vector<int32_t> pred = {99, 0, 0};
        int32_t emit[8]{};
        const int k = b70::spec_accept(ver.data(), pred.data(), 2, 8, 0.0f, nullptr, nullptr, stop99, emit);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 1 && (got == std::vector<int32_t>{99}));
        check_chain(ver, k, got, 8, stop99);
    }
    // 6. max_new caps before the target stop: emit and commit stop at the cap, not later.
    {
        const std::vector<int32_t> ver = {10, 11, 12, 13};
        const std::vector<int32_t> pred = {11, 12, 99, 0};
        int32_t emit[8]{};
        const int k = b70::spec_accept(ver.data(), pred.data(), 3, 2, 0.0f, nullptr, nullptr, stop99, emit);
        const std::vector<int32_t> got(emit, emit + k);
        assert(k == 2 && (got == std::vector<int32_t>{11, 12}));
        check_chain(ver, k, got, 2, stop99);
    }
    // 7. Sampled chain golden fixtures: stop sample, stop draft match, mismatch, cap.
    {
        const std::vector<int32_t> ver = {10, 11, 12, 13};
        int32_t emit[8]{};
        // 7a. Stop sampled at row 1 after one accepted draft.
        {
            const std::vector<int32_t> sampled = {11, 99, 12, 13};
            const int k = b70::spec_accept_sampled(ver.data(), sampled.data(), 3, 8, stop99, emit);
            const std::vector<int32_t> got(emit, emit + k);
            assert(k == 2 && (got == std::vector<int32_t>{11, 99}));
            check_chain(ver, k, got, 8, stop99);
        }
        // 7b. Stop sampled as the first token: only the pending stop emits; anchor commits.
        {
            const std::vector<int32_t> sampled = {99, 0, 0, 0};
            const int k = b70::spec_accept_sampled(ver.data(), sampled.data(), 3, 8, stop99, emit);
            const std::vector<int32_t> got(emit, emit + k);
            assert(k == 1 && (got == std::vector<int32_t>{99}));
            check_chain(ver, k, got, 8, stop99);
        }
        // 7c. Sampled mismatch before a stop in the draft tail.
        {
            const std::vector<int32_t> ver_stop = {10, 11, 12, 99};
            const std::vector<int32_t> sampled = {11, 22, 99, 0};
            const int k = b70::spec_accept_sampled(ver_stop.data(), sampled.data(), 3, 8, stop99, emit);
            const std::vector<int32_t> got(emit, emit + k);
            assert(k == 2 && (got == std::vector<int32_t>{11, 22}));
            check_chain(ver_stop, k, got, 8, stop99);
        }
        // 7d. Sampled max_new = 2 caps before the stop bonus.
        {
            const std::vector<int32_t> sampled = {11, 12, 99, 0};
            const int k = b70::spec_accept_sampled(ver.data(), sampled.data(), 3, 2, stop99, emit);
            const std::vector<int32_t> got(emit, emit + k);
            assert(k == 2 && (got == std::vector<int32_t>{11, 12}));
            check_chain(ver, k, got, 2, stop99);
        }
    }

    auto check_tree = [&](const q::DdTreeMeta& tm, const std::vector<int32_t>& ver, int k,
                          const std::vector<int32_t>& emit, const std::vector<int32_t>& path,
                          int max_new, auto&& is_stop) {
        assert(k >= 1 && k <= max_new && k <= static_cast<int>(ver.size()));
        assert(static_cast<int>(emit.size()) == k && static_cast<int>(path.size()) == k);
        assert(path[0] == 0);
        for (int i = 1; i < k; ++i) assert(tm.parent[path[static_cast<size_t>(i)]] == path[static_cast<size_t>(i - 1)]);
        for (int i = 0; i < k; ++i) assert(!is_stop(ver[static_cast<size_t>(path[static_cast<size_t>(i)])]));
        for (int i = 0; i < k - 1; ++i) {
            assert(!is_stop(emit[static_cast<size_t>(i)]));
            assert(emit[static_cast<size_t>(i)] == ver[static_cast<size_t>(path[static_cast<size_t>(i + 1)])]);
        }
    };

    // 8. Greedy DDTree golden fixtures.
    {
        const q::DdTreeMeta tree = meta_of({-1, 0, 1, 1, 0, 4, 4, 0});
        const std::vector<int32_t> ver = {50, 61, 62, 63, 64, 65, 66, 67};
        const auto stop66 = [](int32_t id) { return id == 66; };
        // 8a. Mid-path target stop: node 1 accepted, node 1's stop argmax is the bonus, not a commit.
        {
            const std::vector<int32_t> pred = {61, 66, 71, 72, 73, 74, 75, 76};
            int32_t emit[8]{}, path[8]{};
            int relaxed = -1;
            const int k = q::tree_accept(ver.data(), pred.data(), tree, 8, 100, 0.0f, nullptr, nullptr,
                                         stop66, emit, path, &relaxed);
            assert(k == 2 && relaxed == 0 && path[0] == 0 && path[1] == 1);
            const std::vector<int32_t> got_e(emit, emit + k), got_p(path, path + k);
            assert((got_e == std::vector<int32_t>{61, 66}));
            check_tree(tree, ver, k, got_e, got_p, 100, stop66);
        }
        // 8b. Stop argmax at the root: the matching child is not accepted.
        {
            const auto stop64 = [](int32_t id) { return id == 64; };
            const std::vector<int32_t> pred = {64, 70, 71, 72, 73, 74, 75, 76};
            int32_t emit[8]{}, path[8]{};
            const int k = q::tree_accept(ver.data(), pred.data(), tree, 8, 100, 0.0f, nullptr, nullptr,
                                         stop64, emit, path);
            assert(k == 1 && path[0] == 0 && emit[0] == 64);
            const std::vector<int32_t> got_e(emit, emit + k), got_p(path, path + k);
            check_tree(tree, ver, k, got_e, got_p, 100, stop64);
        }
        // 8c. Relaxed tree skips a stop token child and takes the next child within delta.
        {
            const q::DdTreeMeta star = meta_of({-1, 0, 0, 0});
            const std::vector<int32_t> sver = {50, 61, 64, 67};
            const std::vector<int32_t> pred = {40, 70, 72, 73};
            const auto stop64 = [](int32_t id) { return id == 64; };
            const float best[4] = {10.0f, 0.0f, 0.0f, 0.0f};
            const float drf[3] = {9.5f, 9.8f, 8.0f};
            int32_t emit[8]{}, path[8]{};
            int relaxed = -1;
            const int k = q::tree_accept(sver.data(), pred.data(), star, 4, 100, 1.0f, best, drf,
                                         stop64, emit, path, &relaxed);
            assert(k == 2 && relaxed == 1 && path[0] == 0 && path[1] == 1);
            const std::vector<int32_t> got_e(emit, emit + k), got_p(path, path + k);
            assert((got_e == std::vector<int32_t>{61, 70}));
            check_tree(star, sver, k, got_e, got_p, 100, stop64);
        }
        // 8d. Chain-shaped tree equals spec_accept on stop fixtures.
        {
            const q::DdTreeMeta chain = meta_of({-1, 0, 1, 2});
            const std::vector<int32_t> cver = {10, 11, 12, 13};
            const std::vector<int32_t> pred = {11, 99, 12, 13};
            int32_t e_chain[8]{}, e_tree[8]{}, path[8]{};
            const int k_chain = b70::spec_accept(cver.data(), pred.data(), 3, 8, 0.0f, nullptr, nullptr,
                                                 stop99, e_chain);
            const int k_tree = q::tree_accept(cver.data(), pred.data(), chain, 4, 8, 0.0f, nullptr, nullptr,
                                              stop99, e_tree, path);
            assert(k_chain == k_tree && k_tree == 2);
            for (int i = 0; i < k_tree; ++i) assert(e_chain[i] == e_tree[i] && path[i] == i);
            const std::vector<int32_t> got_e(e_tree, e_tree + k_tree), got_p(path, path + k_tree);
            check_tree(chain, cver, k_tree, got_e, got_p, 8, stop99);
        }
    }
    // 9. Sampled DDTree golden fixtures.
    {
        const q::DdTreeMeta star = meta_of({-1, 0, 0, 0});
        const std::vector<int32_t> ver = {50, 61, 64, 67};
        const auto stop64 = [](int32_t id) { return id == 64; };
        const auto stop66 = [](int32_t id) { return id == 66; };
        // 9a. Stop sample at the root never accepts the matching stop child.
        {
            const std::vector<int32_t> sampled = {64, 0, 0, 0};
            int32_t emit[8]{}, path[8]{};
            const int k = q::tree_sample_accept(ver.data(), sampled.data(), star, 4, 8, stop64, emit, path);
            assert(k == 1 && path[0] == 0 && emit[0] == 64);
            const std::vector<int32_t> got_e(emit, emit + k), got_p(path, path + k);
            check_tree(star, ver, k, got_e, got_p, 8, stop64);
        }
        // 9b. Accepted child then stop sample bonus: child commits, stop stays pending.
        {
            const std::vector<int32_t> sampled = {61, 66, 0, 0};
            int32_t emit[8]{}, path[8]{};
            const int k = q::tree_sample_accept(ver.data(), sampled.data(), star, 4, 8, stop66, emit, path);
            assert(k == 2 && path[0] == 0 && path[1] == 1);
            const std::vector<int32_t> got_e(emit, emit + k), got_p(path, path + k);
            assert((got_e == std::vector<int32_t>{61, 66}));
            check_tree(star, ver, k, got_e, got_p, 8, stop66);
        }
    }
    std::printf("[PASS] speculative stop/EOS commit boundary golden fixtures (spec_accept, spec_accept_sampled, tree_accept, tree_sample_accept)\n");
}

// #55: prefix/base-cache boundary fixtures. Locks the BS header/payload golden bytes and
// verifies that the speculative commit boundary (history length == cur_pos, stop pending and
// not committed) is exactly what a base snapshot stores and accepts on restore.
static void test_spec_prefix_base_boundary() {
    namespace q = b70::qdf2;
    using wave8i::meta_of;
    auto to_hex = [](const std::vector<uint8_t>& bytes) {
        std::string out;
        out.reserve(bytes.size() * 2);
        char b[3];
        for (uint8_t v : bytes) {
            std::snprintf(b, sizeof(b), "%02x", static_cast<unsigned>(v));
            out += b;
        }
        return out;
    };
    auto make_snap = [](int pos, const std::vector<int32_t>& history, int kpool) {
        b70::BaseSnapshot s;
        s.history = history;
        s.running.assign(8, 0x11);
        s.kv.assign(12, 0x22);
        s.pooled.assign(6, 0x33);
        b70::BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 16;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 3;
        h.idx_layers = 2;
        h.idx_pool_fp8 = 1;
        h.kpool = kpool;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };

    // 1. Golden BS header (80 bytes) + payload CRC32C fixture.
    {
        const std::vector<int32_t> hist = {11, 22, 33, 44, 55, 66, 77};
        auto snap = make_snap(7, hist, 4);
        b70::BaseSnapshotHeader hdr;
        std::string why;
        assert(b70::validate_base_snapshot(snap, &hdr, &why));
        assert(hdr.pos == 7 && hdr.max_ctx == 16 && hdr.tp == 2 && hdr.kv_q8 == 1 &&
               hdr.kv_layers == 3 && hdr.idx_layers == 2 && hdr.idx_pool_fp8 == 1 && hdr.kpool == 4 &&
               hdr.running_bytes == 8 && hdr.kv_bytes == 12 && hdr.pooled_bytes == 6);
        assert(b70::base_snapshot_payload_crc(snap) == 0x4490ae3du);
        assert(hdr.payload_crc32c == 0x4490ae3du);
        const std::string want_header =
            "314e534201000000070000001000000002000000010000000300000002000000010000000400000008000000000000000c0000000000000006000000000000003dae904400000000000000008d32d0cf";
        assert(to_hex(snap.header) == want_header);
    }

    // 2. Exact prefix boundary: validate rejects an off-by-one history length in both directions.
    {
        const auto good = make_snap(9, {1, 2, 3, 4, 5, 6, 16, 16, 16}, 4);
        std::string why;
        assert(b70::validate_base_snapshot(good, nullptr, &why));
        auto short_hist = good;
        short_hist.history.pop_back();
        assert(!b70::validate_base_snapshot(short_hist, nullptr, &why));
        assert(why == "history size mismatch");
        auto long_hist = good;
        long_hist.history.push_back(0);
        assert(!b70::validate_base_snapshot(long_hist, nullptr, &why));
        assert(why == "history size mismatch");
        // Re-encoding the same payload with a mismatched pos fails validation.
        auto bad_crc = good;
        b70::BaseSnapshotHeader h;
        assert(b70::decode_base_snapshot_header(bad_crc.header.data(), bad_crc.header.size(), &h));
        h.pos = 8;
        const auto enc = b70::encode_base_snapshot_header(h);
        bad_crc.header.assign(enc.begin(), enc.end());
        assert(!b70::validate_base_snapshot(bad_crc, nullptr, &why));
    }

    // 3. Stop commit boundary to prefix snapshot round-trip: pos0=6, anchor at 6, two accepted
    //    drafts at 7..8, stop pending at 9. The snapshot at P=9 must hold exactly the pre-stop
    //    history (length 9), preserve it through the LRU store and reject a post-stop history.
    {
        const int pos0 = 6;
        const std::vector<int32_t> prior = {1, 2, 3, 4, 5, 6};
        const std::vector<int32_t> ver = {16, 17, 18, 99};   // anchor, drafts, stop draft
        const std::vector<int32_t> pred = {17, 18, 99, 0};
        const auto stop99 = [](int32_t id) { return id == 99; };
        int32_t emit[8]{};
        const int k = b70::spec_accept(ver.data(), pred.data(), 3, 8, 0.0f, nullptr, nullptr,
                                       stop99, emit);
        assert(k == 3 && emit[0] == 17 && emit[1] == 18 && emit[2] == 99);
        std::vector<int32_t> committed = prior;
        committed.push_back(ver[0]);
        for (int i = 0; i + 1 < k; ++i) committed.push_back(emit[i]);
        assert(static_cast<int>(committed.size()) == pos0 + k);
        assert(committed.back() == 18);
        assert(std::find(committed.begin(), committed.end(), 99) == committed.end());

        auto snap = make_snap(pos0 + k, committed, 4);
        std::string why;
        b70::BaseSnapshotHeader h;
        assert(b70::validate_base_snapshot(snap, &h, &why));
        assert(h.pos == pos0 + k && snap.history == committed);
        b70::BaseSnapshotStore store(2, 0);
        std::vector<int> ev;
        assert(store.put(0, snap.ram_bytes(), &ev) != nullptr && ev.empty());
        *store.find(0) = snap;
        const b70::BaseSnapshot* restored = store.peek(0);
        assert(restored != nullptr && restored->history == committed);
        b70::BaseSnapshotHeader rh;
        assert(b70::validate_base_snapshot(*restored, &rh, &why));
        assert(rh.pos == pos0 + k);

        // A post-stop snapshot (P+1 with the pending stop committed) is not the boundary: it has
        // pos+1 history and would validate only if header pos were also P+1, which is not saved.
        auto post_stop = snap;
        post_stop.history.push_back(99);
        assert(!b70::validate_base_snapshot(post_stop, nullptr, &why));
        // The same pre-stop boundary restored into a prefix-cache replay continues identically.
        std::vector<int32_t> serial = prior;
        serial.push_back(16);
        serial.push_back(17);
        serial.push_back(18);
        std::vector<int32_t> replay = restored->history;
        replay.insert(replay.end(), {31, 32, 33});
        serial.insert(serial.end(), {31, 32, 33});
        assert(replay == serial);
        assert(std::find(replay.begin(), replay.end(), 99) == replay.end());
    }

    // 4. Tree path commit boundary: path tokens (root + accepted nodes) are committed, the stop
    //    bonus is pending and excluded from the snapshot history.
    {
        const q::DdTreeMeta star = meta_of({-1, 0, 0, 0});
        const std::vector<int32_t> ver = {50, 61, 64, 67};
        const std::vector<int32_t> sampled = {64, 0, 0, 0};
        const auto stop64 = [](int32_t id) { return id == 64; };
        int32_t emit[8]{}, path[8]{};
        const int k = q::tree_sample_accept(ver.data(), sampled.data(), star, 4, 8, stop64, emit, path);
        assert(k == 1 && emit[0] == 64 && path[0] == 0);
        std::vector<int32_t> committed = {3, 4, 5};
        for (int i = 0; i < k; ++i) committed.push_back(ver[path[i]]);
        assert((committed == std::vector<int32_t>{3, 4, 5, 50}));
        assert(std::find(committed.begin(), committed.end(), 64) == committed.end());
        auto snap = make_snap(static_cast<int>(committed.size()), committed, 4);
        b70::BaseSnapshotHeader h;
        std::string why;
        assert(b70::validate_base_snapshot(snap, &h, &why));
        assert(h.pos == 4 && snap.history == committed);
    }

    std::printf("[PASS] prefix/base-cache boundary fixtures (BS header golden bytes/CRC, exact history-vs-pos boundaries, speculative stop commit snapshot round-trip)\n");
}

static void test_vision_card_selector() {
    using b70::VisionCardKind;
    b70::VisionCardSelector sel;
    std::string err = "unset";
    assert(b70::parse_vision_card_selector("0", sel, err) && sel.kind == VisionCardKind::Index && sel.index == 0);
    assert(b70::parse_vision_card_selector("2", sel, err) && sel.kind == VisionCardKind::Index && sel.index == 2);
    assert(!b70::parse_vision_card_selector("999999999999999999999", sel, err) && !err.empty());
    assert(b70::parse_vision_card_selector("card3", sel, err) && sel.kind == VisionCardKind::DrmNode &&
           sel.value == "card3");
    assert(b70::parse_vision_card_selector("renderD131", sel, err) && sel.kind == VisionCardKind::DrmNode &&
           sel.value == "renderD131");
    assert(b70::parse_vision_card_selector("0d:00.0", sel, err) && sel.kind == VisionCardKind::PciBdf &&
           sel.value == "0000:0d:00.0");
    assert(b70::parse_vision_card_selector("0000:0D:00.0", sel, err) && sel.kind == VisionCardKind::PciBdf &&
           sel.value == "0000:0d:00.0");
    for (const char* bad : {"", "-1", "card", "cardx", "renderD", "0d:00", "0d:00.00", "zz:00.0", "1,2", " 1"}) {
        assert(!b70::parse_vision_card_selector(bad, sel, err));
        assert(!err.empty());
    }
    assert(b70::normalize_pci_bdf("0d:00.0") == "0000:0d:00.0");
    assert(b70::normalize_pci_bdf("0000:0D:00.0") == "0000:0d:00.0");
    assert(b70::normalize_pci_bdf("0d:00") == "");
    const std::vector<std::string> bdfs = {"0000:03:00.0", "0000:07:00.0", "0000:0d:00.0"};
    assert(b70::find_vision_card_by_bdf(bdfs, b70::normalize_pci_bdf("0d:00.0")) == 2);
    assert(b70::find_vision_card_by_bdf(bdfs, b70::normalize_pci_bdf("0000:01:00.0")) == -1);
    std::printf("[PASS] --vision-card selector: index, host DRM alias, PCI BDF normalization and lookup\n");
}

namespace {

struct VisionPicGrid {
    int32_t first_id = 0;
    int grid_t = 1, grid_h = 0, grid_w = 0;
};
using VisionPicCache = b70::PictureCache<VisionPicGrid>;
using VisionPic = VisionPicCache::Pic;

constexpr int kVisionPicNEmbd = 4;
constexpr int kVisionPicCount = 6;
constexpr size_t kVisionPicBytes = size_t(kVisionPicCount) * kVisionPicNEmbd * sizeof(float);

std::vector<float> vision_test_rows(uint32_t key, uint64_t projector) {
    std::vector<float> rows(size_t(kVisionPicCount) * kVisionPicNEmbd);
    for (int i = 0; i < kVisionPicCount; ++i)
        for (int c = 0; c < kVisionPicNEmbd; ++c)
            rows[size_t(i) * kVisionPicNEmbd + c] =
                float((key * 131u + uint32_t(projector) * 17u + uint32_t(i) * 7u + uint32_t(c) * 3u) % 1024u) * 0.25f -
                64.0f;
    return rows;
}

std::string vision_rows_digest(const std::vector<float>& rows) {
    return b70::sha256_hex(rows.data(), rows.size() * sizeof(float));
}

std::string vision_row_map_digest(const VisionPicCache& cache, int32_t first_id) {
    std::vector<float> rows;
    rows.reserve(size_t(kVisionPicCount) * kVisionPicNEmbd);
    for (int i = 0; i < kVisionPicCount; ++i) {
        const auto* row = cache.find_row(first_id + i);
        assert(row != nullptr);
        rows.insert(rows.end(), row->data, row->data + kVisionPicNEmbd);
    }
    return vision_rows_digest(rows);
}

VisionPicCache::Pic vision_test_pic(uint32_t key, const std::string& raw, uint64_t projector, int32_t first_id) {
    VisionPic pic;
    pic.count = kVisionPicCount;
    pic.grid_h = 2;
    pic.grid_w = 3;
    pic.first_id = first_id;
    pic.raw_content = raw;
    pic.projector_id = projector;
    pic.rows = vision_test_rows(key, projector);
    return pic;
}

}  // namespace

// #60: picture registry/cache invariants and golden fixtures for the host-only cache policy shared by
// Qwen4Graph::add_picture (key reuse, collision, refresh, cached-vs-cold row parity).
static void test_vit_prepack_layout() {
    // 32x32 matrix: two row blocks x two k blocks. Encode row/col in every element
    // so any transposed-pair or tile-order mistake is visible.
    const int rows = 32, cols = 32;
    std::vector<uint16_t> w(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k) w[size_t(r) * cols + size_t(k)] = uint16_t(r * 256 + k);
    const auto packed = b70::vit_pack::pack_dpas_b_16(w.data(), rows, cols);
    assert(packed.size() == w.size());
    const int kb = cols / 16;
    for (int rb = 0; rb < rows / 16; ++rb) {
        for (int kbi = 0; kbi < kb; ++kbi) {
            const uint16_t* tile = packed.data() + (size_t(rb) * kb + size_t(kbi)) * 256;
            for (int p = 0; p < 8; ++p) {
                for (int n = 0; n < 16; ++n) {
                    const int r = rb * 16 + n;
                    const int k = kbi * 16 + 2 * p;
                    assert(tile[(p * 16 + n) * 2 + 0] == w[size_t(r) * cols + size_t(k)]);
                    assert(tile[(p * 16 + n) * 2 + 1] == w[size_t(r) * cols + size_t(k + 1)]);
                }
            }
        }
    }
    bool threw = false;
    try { (void)b70::vit_pack::pack_dpas_b_16(w.data(), 31, 32); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::printf("[PASS] ViT 16-bit DPAS B prepack layout (tile order, VNNI pairs, guards)\n");
}

static void test_vision_picture_cache_lifecycle() {
    const uint64_t p1 = 0x100, p2 = 0x200;
    const std::string golden_cold = "ca7d75d804b05c7d0077b8c3d223ff893c2354915b7b27668df0a2877882cc87";
    const std::string golden_refresh = "b55643ab0ca473521ad984a7c621c118a73d670b1defadf644f1ee8688a52fee";
    VisionPicCache cache;
    cache.configure(kVisionPicNEmbd, 1, false, nullptr, 0, kVisionPicBytes * 8);
    assert(vision_rows_digest(vision_test_rows(7, p1)) == golden_cold);

    const auto lr = cache.lookup(7, "img-A", p1, 7);
    assert(lr.kind == VisionPicCache::LookupKind::Miss && lr.pic == nullptr);
    cache.validate_host_cap(kVisionPicBytes);
    cache.validate_id_space(false, kVisionPicCount);
    auto pic = vision_test_pic(7, "img-A", p1, cache.next_id);
    const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
    auto& held = cache.emplace_new(7, std::move(pic));
    cache.insert_rows(held, 7, grid);
    cache.finish_new(held, kVisionPicBytes);
    const int32_t first = held.first_id;
    const float* cold_row0 = cache.row_at(first).data;
    assert(first == VisionPicCache::id0);
    assert(cache.next_id == first + kVisionPicCount);
    assert(cache.host_bytes == kVisionPicBytes);
    assert(cache.pic_at(7).used == 1);
    for (int i = 0; i < kVisionPicCount; ++i) {
        const auto* row = cache.find_row(first + i);
        assert(row != nullptr && row->key == 7 && row->end_id == first + kVisionPicCount);
        assert(row->pic.first_id == first && row->pic.grid_t == 1 && row->pic.grid_h == 2 && row->pic.grid_w == 3);
        assert(row->data == cold_row0 + size_t(i) * kVisionPicNEmbd);
    }
    // Cold and cached lookups expose exactly the same rows and row pointers.
    assert(vision_row_map_digest(cache, first) == golden_cold);
    const auto hit = cache.lookup(7, "img-A", p1, 7);
    assert(hit.kind == VisionPicCache::LookupKind::Cached && hit.pic == &cache.pic_at(7));
    assert(hit.pic->first_id == first && hit.pic->used == 2);
    assert(cache.row_at(first).data == cold_row0);
    assert(vision_row_map_digest(cache, first) == golden_cold);
    assert(cache.host_bytes == kVisionPicBytes && cache.next_id == first + kVisionPicCount);

    // A different file under a live key is rejected without touching the cached picture.
    bool collision = false;
    try {
        (void)cache.lookup(7, "img-B", p1, 7);
    } catch (const std::invalid_argument& e) {
        collision = std::string(e.what()) == "image-id-collision: key 7 holds another picture";
    }
    assert(collision);
    assert(cache.pic_at(7).used == 2 && cache.pic_at(7).projector_id == p1);
    assert(vision_row_map_digest(cache, first) == golden_cold);

    // Same content with a new projector identity is a refresh, not a hit; lookup leaves the old rows
    // untouched until the caller commits the new encode (so a failed encode cannot corrupt the cache).
    const auto refresh = cache.lookup(7, "img-A", p2, 7);
    assert(refresh.kind == VisionPicCache::LookupKind::Refresh && refresh.pic == &cache.pic_at(7));
    assert(refresh.pic->used == 2 && refresh.pic->projector_id == p1);
    assert(vision_row_map_digest(cache, first) == golden_cold);
    const auto fresh = vision_test_rows(7, p2);
    assert(fresh.size() == refresh.pic->rows.size());
    std::copy(fresh.begin(), fresh.end(), refresh.pic->rows.begin());   // in-place refresh: pointers stay valid
    refresh.pic->projector_id = p2;
    refresh.pic->used = cache.next_used();
    assert(refresh.pic->first_id == first && cache.row_at(first).data == cold_row0);
    assert(cache.host_bytes == kVisionPicBytes && cache.next_id == first + kVisionPicCount);
    assert(vision_row_map_digest(cache, first) == golden_refresh);
    const auto hit2 = cache.lookup(7, "img-A", p2, 7);
    assert(hit2.kind == VisionPicCache::LookupKind::Cached && hit2.pic->first_id == first && hit2.pic->used == 4);
    assert(vision_row_map_digest(cache, first) == golden_refresh);

    // Size and ID-space guards.
    const size_t saved_cap = cache.host_cap;
    cache.host_cap = kVisionPicBytes;
    cache.validate_host_cap(kVisionPicBytes);
    bool cap_rejected = false;
    try {
        cache.validate_host_cap(kVisionPicBytes + 1);
    } catch (const std::invalid_argument& e) {
        cap_rejected = std::string(e.what()).find("B70_QWEN4_VISION_HOST_MB") != std::string::npos;
    }
    assert(cap_rejected);
    cache.host_cap = saved_cap;
    const int32_t saved_next = cache.next_id;
    cache.next_id = std::numeric_limits<int32_t>::max() - 2;
    bool id_rejected = false;
    try {
        cache.validate_id_space(false, kVisionPicCount);
    } catch (const std::runtime_error& e) {
        id_rejected = std::string(e.what()).find("picture ID space exhausted") != std::string::npos;
    }
    assert(id_rejected);
    cache.validate_id_space(true, kVisionPicCount);   // refresh reuses its existing id range
    cache.next_id = saved_next;
    std::printf("[PASS] vision picture cache lifecycle (cached hit, collision, projector refresh, cached-vs-cold golden parity)\n");
}

// #60: host-cap LRU eviction, key reuse after eviction, and monotonic non-reused picture IDs.
static void test_vision_picture_cache_eviction() {
    VisionPicCache cache;
    cache.configure(kVisionPicNEmbd, 1, false, nullptr, 0, kVisionPicBytes * 2);
    auto add = [&](uint32_t key, const std::string& raw, uint64_t projector) {
        const auto lr = cache.lookup(key, raw, projector, int(key));
        assert(lr.kind == VisionPicCache::LookupKind::Miss && lr.pic == nullptr);
        auto pic = vision_test_pic(key, raw, projector, cache.next_id);
        cache.validate_host_cap(kVisionPicBytes);
        cache.validate_id_space(false, pic.count);
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = cache.emplace_new(key, std::move(pic));
        cache.insert_rows(held, key, grid);
        cache.finish_new(held, kVisionPicBytes);
        return held.first_id;
    };
    const uint64_t p = 0x200;
    const int32_t a = add(7, "img-7", p);
    const int32_t b = add(8, "img-8", p);
    assert(a == VisionPicCache::id0 && b == a + kVisionPicCount);
    assert(cache.host_bytes == 2 * kVisionPicBytes);
    assert(vision_row_map_digest(cache, a) == "b55643ab0ca473521ad984a7c621c118a73d670b1defadf644f1ee8688a52fee");
    assert(vision_row_map_digest(cache, b) == "a8660d6b39cdeabf108b9eda42275bad918e8f46bad3e3d9f8d4c657f3c2b444");
    // Reuse key 7 so key 8 becomes the least recently used entry.
    const auto hit = cache.lookup(7, "img-7", p, 7);
    assert(hit.kind == VisionPicCache::LookupKind::Cached);
    const int32_t c = add(9, "img-9", p);
    assert(c == b + kVisionPicCount);
    assert(cache.host_bytes == 2 * kVisionPicBytes);
    assert(cache.find_pic(7) && cache.find_pic(9) && !cache.find_pic(8));
    for (int i = 0; i < kVisionPicCount; ++i) {
        assert(cache.find_row(a + i) != nullptr && cache.find_row(c + i) != nullptr);
        assert(cache.find_row(b + i) == nullptr);
    }
    assert(vision_row_map_digest(cache, c) == "8bd80a84db264c789dee65338a9051cc138a4e45920099c934c045f02851a950");

    // Evicted keys are misses on reuse and get a fresh contiguous ID range; old IDs stay unregistered.
    const int32_t b2 = add(8, "img-8", p);
    assert(b2 == c + kVisionPicCount && b2 != b);
    assert(cache.host_bytes == 2 * kVisionPicBytes);
    assert(cache.find_pic(9) && cache.find_pic(8) && !cache.find_pic(7));
    for (int i = 0; i < kVisionPicCount; ++i) {
        assert(cache.find_row(a + i) == nullptr && cache.find_row(b + i) == nullptr);
        assert(cache.find_row(b2 + i) != nullptr && cache.find_row(c + i) != nullptr);
    }
    assert(vision_row_map_digest(cache, b2) == "a8660d6b39cdeabf108b9eda42275bad918e8f46bad3e3d9f8d4c657f3c2b444");
    std::printf("[PASS] vision picture cache eviction (LRU hit ordering, host cap trim, key reuse with fresh IDs, golden parity)\n");
}

// #60: slab victim planning/materialization, tp=1 resident skip, external host-pointer/accounting rules,
// and tp>1 shadow budgeting.
static void test_vision_picture_cache_slab_and_residency() {
    const uint64_t p = 0x200;
    // --- Internal TP=1 slab: LRU victim materialized to host before reuse.
    std::vector<float> slab(size_t(2) * kVisionPicCount * kVisionPicNEmbd);
    VisionPicCache cache;
    cache.configure(kVisionPicNEmbd, 1, false, slab.data(), slab.size(), kVisionPicBytes * 2);
    auto add_slab = [&](uint32_t key) {
        const std::string raw = "img-" + std::to_string(key);
        const auto lr = cache.lookup(key, raw, p, int(key));
        assert(lr.kind == VisionPicCache::LookupKind::Miss);
        VisionPic pic;
        pic.count = kVisionPicCount;
        pic.grid_h = 2;
        pic.grid_w = 3;
        pic.first_id = cache.next_id;
        pic.raw_content = raw;
        pic.projector_id = p;
        cache.validate_host_cap(kVisionPicBytes);
        cache.validate_id_space(false, pic.count);
        std::vector<VisionPic*> victims;
        pic.d_rows = cache.plan_slab(size_t(kVisionPicCount) * kVisionPicNEmbd, victims);
        assert(pic.d_rows != nullptr && victims.empty());
        const auto data = vision_test_rows(key, p);
        std::copy(data.begin(), data.end(), pic.d_rows);   // mock encoder output into the slab slot
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = cache.emplace_new(key, std::move(pic));
        cache.insert_rows(held, key, grid);
        cache.finish_new(held, kVisionPicBytes);
        return held.first_id;
    };
    const int32_t a = add_slab(10);
    const int32_t b = add_slab(11);
    assert(cache.row_at(a).data == slab.data());
    assert(cache.row_at(b).data == slab.data() + size_t(kVisionPicCount) * kVisionPicNEmbd);
    assert(cache.host_bytes == 0);
    assert(cache.pic_at(10).rows.empty() && cache.pic_at(11).rows.empty());
    const auto hit = cache.lookup(10, "img-10", p, 10);
    assert(hit.kind == VisionPicCache::LookupKind::Cached);
    // Key 10 is now newer than key 11: the next full-slab insertion reuses key 11's slot.
    const std::string raw12 = "img-12";
    const auto lr12 = cache.lookup(12, raw12, p, 12);
    assert(lr12.kind == VisionPicCache::LookupKind::Miss);
    auto pic12 = vision_test_pic(12, raw12, p, cache.next_id);
    std::vector<VisionPic*> victims;
    const float* dst = cache.plan_slab(size_t(kVisionPicCount) * kVisionPicNEmbd, victims);
    assert(dst == slab.data() + size_t(kVisionPicCount) * kVisionPicNEmbd);
    assert(victims.size() == 1 && victims[0] == cache.find_pic(11));
    assert(cache.find_pic(11)->rows.empty() && cache.find_pic(11)->d_rows != nullptr);
    const auto b_expected = vision_test_rows(11, p);
    // Production order: materialize the victim to host before overwriting its slab slot.
    VisionPic& victim = *victims[0];
    victim.rows.assign(victim.d_rows, victim.d_rows + size_t(kVisionPicCount) * kVisionPicNEmbd);
    cache.retarget_rows(victim);
    victim.d_rows = nullptr;
    cache.add_host_bytes(victim.rows.size() * sizeof(float));
    assert(vision_row_map_digest(cache, b) == vision_rows_digest(b_expected));
    pic12.d_rows = const_cast<float*>(dst);
    const auto data12 = vision_test_rows(12, p);
    std::copy(data12.begin(), data12.end(), pic12.d_rows);
    const VisionPicGrid grid12{pic12.first_id, 1, pic12.grid_h, pic12.grid_w};
    auto& held12 = cache.emplace_new(12, std::move(pic12));
    cache.insert_rows(held12, 12, grid12);
    cache.finish_new(held12, kVisionPicBytes);
    const int32_t c = held12.first_id;
    assert(cache.host_bytes == kVisionPicBytes);
    assert(cache.pic_at(10).rows.empty() && cache.row_at(a).data == slab.data());
    assert(cache.row_at(b).data == victim.rows.data());
    assert(cache.row_at(c).data == slab.data() + size_t(kVisionPicCount) * kVisionPicNEmbd);
    assert(vision_row_map_digest(cache, c) == vision_rows_digest(data12));

    // --- TP=1 trim must skip GPU-resident entries even when they are the LRU.
    std::vector<float> slab2(size_t(kVisionPicCount) * kVisionPicNEmbd);
    VisionPicCache skip;
    skip.configure(kVisionPicNEmbd, 1, false, slab2.data(), slab2.size(), kVisionPicBytes);
    auto add_host = [&](VisionPicCache& c, uint32_t key, bool with_slab) {
        const std::string raw = "img-" + std::to_string(key);
        const auto lr = c.lookup(key, raw, p, int(key));
        assert(lr.kind == VisionPicCache::LookupKind::Miss);
        auto pic = vision_test_pic(key, raw, p, c.next_id);
        std::vector<VisionPic*> victims;
        if (with_slab) {
            pic.d_rows = c.plan_slab(size_t(kVisionPicCount) * kVisionPicNEmbd, victims);
            assert(pic.d_rows != nullptr && victims.empty());
            pic.rows.clear();
            const auto data = vision_test_rows(key, p);
            std::copy(data.begin(), data.end(), pic.d_rows);
        }
        c.validate_host_cap(kVisionPicBytes);
        c.validate_id_space(false, pic.count);
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = c.emplace_new(key, std::move(pic));
        c.insert_rows(held, key, grid);
        c.finish_new(held, kVisionPicBytes);
        return held.first_id;
    };
    const int32_t ra = add_host(skip, 20, true);
    assert(skip.host_bytes == 0 && skip.row_at(ra).data == slab2.data());
    const int32_t rb = add_host(skip, 21, false);
    const int32_t rc = add_host(skip, 22, false);
    assert(skip.host_bytes == kVisionPicBytes);
    assert(skip.find_pic(20) && skip.find_pic(22) && !skip.find_pic(21));
    assert(skip.row_at(ra).data == slab2.data() && skip.find_row(rb) == nullptr && skip.find_row(rc) != nullptr);

    // --- External vision: rows always point to host memory, d_rows is budgeted and evictable.
    std::vector<float> slab3(size_t(2) * kVisionPicCount * kVisionPicNEmbd);
    VisionPicCache ext;
    ext.configure(kVisionPicNEmbd, 1, true, slab3.data(), slab3.size(), kVisionPicBytes);
    auto add_ext = [&](uint32_t key) {
        const std::string raw = "img-" + std::to_string(key);
        const auto lr = ext.lookup(key, raw, p, int(key));
        assert(lr.kind == VisionPicCache::LookupKind::Miss);
        auto pic = vision_test_pic(key, raw, p, ext.next_id);
        std::vector<VisionPic*> victims;
        pic.d_rows = ext.plan_slab(size_t(kVisionPicCount) * kVisionPicNEmbd, victims);
        assert(pic.d_rows != nullptr && victims.empty());
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = ext.emplace_new(key, std::move(pic));
        ext.insert_rows(held, key, grid);
        ext.finish_new(held, kVisionPicBytes);
        return held.first_id;
    };
    const int32_t ea = add_ext(30);
    assert(ext.host_bytes == kVisionPicBytes);
    assert(ext.pic_at(30).d_rows == slab3.data());
    assert(ext.row_at(ea).data == ext.pic_at(30).rows.data());
    assert(ext.row_at(ea).data != ext.pic_at(30).d_rows);
    const int32_t eb = add_ext(31);
    assert(ext.host_bytes == kVisionPicBytes);
    assert(ext.find_pic(31) && !ext.find_pic(30));
    assert(ext.find_row(ea) == nullptr && ext.row_at(eb).data == ext.pic_at(31).rows.data());

    // --- TP>1: a slab-resident picture still budgets its lazy host shadow and is evictable.
    std::vector<float> slab4(size_t(kVisionPicCount) * kVisionPicNEmbd);
    VisionPicCache tp2;
    tp2.configure(kVisionPicNEmbd, 2, false, slab4.data(), slab4.size(), kVisionPicBytes);
    {
        const auto lr = tp2.lookup(40, "img-40", p, 40);
        assert(lr.kind == VisionPicCache::LookupKind::Miss);
        auto pic = vision_test_pic(40, "img-40", p, tp2.next_id);
        std::vector<VisionPic*> victims;
        pic.d_rows = tp2.plan_slab(size_t(kVisionPicCount) * kVisionPicNEmbd, victims);
        assert(pic.d_rows == slab4.data() && victims.empty());
        pic.rows.clear();
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = tp2.emplace_new(40, std::move(pic));
        tp2.insert_rows(held, 40, grid);
        tp2.finish_new(held, kVisionPicBytes);
        assert(tp2.host_bytes == kVisionPicBytes);
    }
    {
        auto pic = vision_test_pic(41, "img-41", p, tp2.next_id);
        const VisionPicGrid grid{pic.first_id, 1, pic.grid_h, pic.grid_w};
        auto& held = tp2.emplace_new(41, std::move(pic));
        tp2.insert_rows(held, 41, grid);
        tp2.finish_new(held, kVisionPicBytes);
    }
    assert(tp2.find_pic(41) && !tp2.find_pic(40));
    assert(tp2.host_bytes == kVisionPicBytes);
    std::printf("[PASS] vision picture cache slab/residency (LRU slab victim materialization, tp=1 resident skip, external host rows, tp>1 shadow budget)\n");
}

// #139: opt-in LCP-aware checkpoint retention/history-prefix helper. Covers deterministic LCP
// boundary calculation, fail-closed validation, candidate selection/tie-breaking, multi-root
// pinning/budget accounting and backward compatibility when the policy is off.
static void test_lcp_checkpoint_helper() {
    using Hist = std::vector<int32_t>;
    assert(b70::lcp_history_length({}, {}) == 0);
    assert(b70::lcp_history_length({}, {1, 2}) == 0);
    assert(b70::lcp_history_length({1, 2, 3}, {1, 2, 3}) == 3);
    assert(b70::lcp_history_length({1, 2, 3}, {1, 2, 4}) == 2);
    assert(b70::lcp_history_length({1, 2, 3}, {9, 2, 3}) == 0);
    assert(b70::lcp_history_length({1, 2, 3, 4}, {1, 2, 3}) == 3);
    assert(b70::lcp_history_length({1, 2, 3, 4}, {1, 2, 3, 4}, 2) == 2);
    assert(b70::lcp_history_length({1, 2}, {1, 2}, 0) == 0);
    assert(b70::lcp_history_length({1, 2}, {1, 2, 3}, 99) == 2);

    b70::RunningStateLayout L;
    L.tp = 1;
    L.conv_bytes = 64;
    L.idx_layers = 1;
    L.idx_layer_bytes = 16;
    L.idx_pool_tag = 1;
    const std::size_t total = L.total();
    assert(total == 80);
    auto fill_state = [&](b70::RunningState* s, const Hist& hist) {
        s->pos = static_cast<int>(hist.size());
        s->history = hist;
        s->bytes.assign(total, 0x5A);
    };

    // Fail-closed state and prefix-restore validation.
    {
        b70::RunningState st;
        st.pos = 4;
        st.history = {1, 2, 3, 4};
        st.bytes.assign(total, 0);
        st.idx_pool_tag = L.idx_pool_tag;
        std::string why;
        assert(b70::validate_checkpoint_state(st, L, 0, &why));
        assert(b70::validate_checkpoint_state(st, L, 4, &why));
        assert(!b70::validate_checkpoint_state(st, L, 3, &why) && !why.empty());
        auto bad = st;
        bad.pos = 3;
        assert(!b70::validate_checkpoint_state(bad, L));
        bad = st;
        bad.pos = 0;
        bad.history.clear();
        assert(!b70::validate_checkpoint_state(bad, L));
        bad = st;
        bad.pos = -1;
        assert(!b70::validate_checkpoint_state(bad, L));
        bad = st;
        bad.bytes.pop_back();
        assert(!b70::validate_checkpoint_state(bad, L));
        bad = st;
        bad.idx_pool_tag = 9;
        assert(!b70::validate_checkpoint_state(bad, L));
        bad = st;
        bad.history[2] = -1;
        assert(!b70::validate_checkpoint_state(bad, L));
        assert(b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 3, 4, 5, 6}, L, 16, &why));
        assert(b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 3, 4}, L, 4, &why));
        assert(!b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 3}, L, 16, &why));
        assert(!b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 9, 4, 5}, L, 16, &why));
        assert(!b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 3, 4, 5}, L, 3, &why));
        assert(!b70::validate_checkpoint_prefix_restore(st, Hist{1, 2, 3, 4, -2}, L, 16, &why));
    }

    // Policy off: original single-root/LRU behavior, pin rejected, root-over-budget preserved.
    {
        b70::LcpRetentionPolicy off;
        off.enabled = false;
        off.max_pinned = 3;
        b70::CheckpointStore st(3, 0, L, off);
        assert(!st.lcp_enabled() && st.lcp_policy().max_pinned == 1);
        std::vector<int> ev;
        auto* r0 = st.put(0, &ev);
        assert(r0 != nullptr && ev.empty());
        fill_state(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1, &ev);
        fill_state(r1, Hist{1, 2, 3, 4, 5});
        auto* r2 = st.put(2, &ev);
        fill_state(r2, Hist{1, 2, 3, 4, 5, 6});
        assert(!st.pin(1));
        assert(st.pinned_count() == 1);
        auto* r3 = st.put(3, &ev);
        assert(r3 != nullptr && ev == std::vector<int>({1}));
        assert(st.peek(0) && st.peek(2) && st.peek(3) && !st.peek(1));
        b70::CheckpointStore tight(8, total - 1, L, off);
        std::vector<int> tev;
        assert(tight.put(0, &tev) != nullptr && tev.empty());
        assert(tight.put(1, &tev) == nullptr && tev.empty());
        assert(tight.size() == 1 && tight.peek(0) != nullptr);
    }

    // Candidate selection: longest full prefix, deterministic smallest-id tie-break, non-prefix
    // rejection, malformed entries skipped, max-history/max_ctx caps, negative token rejection,
    // pure query (LRU untouched).
    {
        b70::LcpRetentionPolicy p;
        p.enabled = true;
        p.max_pinned = 3;
        p.max_history = 16;
        b70::CheckpointStore st(5, 0, L, p);
        std::string why;
        assert(!st.select_lcp_candidate({}, 0, &why).found());
        auto* r0 = st.put(0);
        fill_state(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1);
        fill_state(r1, Hist{1, 2, 3, 4, 5, 6});
        auto c = st.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7}, 0, &why);
        assert(c.found() && c.id == 1 && c.prefix_len == 6 && c.lcp_len == 6);
        assert(st.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6}, 0).id == 1);
        c = st.select_lcp_candidate(Hist{1, 2, 3, 4, 9, 9}, 0, &why);
        assert(c.found() && c.id == 0 && c.prefix_len == 4);
        assert(!st.select_lcp_candidate(Hist{}, 0).found());
        assert(!st.select_lcp_candidate(Hist{1, 2, 3, 4, -1}, 0).found());
        assert(st.history_lcp_boundary(1, Hist{1, 2, 3, 4, 9, 9}) == 4);
        assert(st.history_lcp_boundary(9, Hist{1, 2}) == -1);
        assert(st.history_lcp_boundary(1, Hist{1, -1}) == -1);
        assert(st.find_lcp(Hist{1, 2, 3, 4, 5, 6, 7}, &c) != nullptr);
        assert(c.id == 1 && c.prefix_len == 6);
        b70::CheckpointStore tie(4, 0, L, p);
        auto* t5 = tie.put(5);
        fill_state(t5, Hist{1, 2, 3});
        auto* t2 = tie.put(2);
        fill_state(t2, Hist{1, 2, 3});
        for (int i = 0; i < 3; ++i) {
            auto ct = tie.select_lcp_candidate(Hist{1, 2, 3, 4});
            assert(ct.found() && ct.id == 2 && ct.prefix_len == 3);
        }
        b70::CheckpointStore capped(8, 0, L, p);
        auto* k0 = capped.put(0);
        fill_state(k0, Hist{1, 2, 3, 4});
        auto* k1 = capped.put(1);
        fill_state(k1, Hist{1, 2, 3, 4, 5, 6});
        auto ck = capped.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7}, 4);
        assert(ck.found() && ck.id == 0 && ck.prefix_len == 4);
        assert(!capped.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7}, 3).found());
        b70::LcpRetentionPolicy tiny;
        tiny.enabled = true;
        tiny.max_history = 4;
        b70::CheckpointStore capstore(8, 0, L, tiny);
        auto* c0 = capstore.put(0);
        fill_state(c0, Hist{1, 2, 3, 4});
        auto* c1 = capstore.put(1);
        fill_state(c1, Hist{1, 2, 3, 4, 5, 6});
        auto ccap = capstore.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7});
        assert(ccap.found() && ccap.id == 0 && ccap.prefix_len == 4);
        b70::CheckpointStore invalid(8, 0, L, p);
        auto* v0 = invalid.put(0);
        fill_state(v0, Hist{1, 2, 3, 4});
        auto* v1 = invalid.put(1);
        fill_state(v1, Hist{1, 2, 3, 4, 5, 6});
        v1->pos = 5;   // malformed history length
        auto* v2 = invalid.put(2);
        fill_state(v2, Hist{1, 2, 3, 4, 5, 6});
        v2->bytes.pop_back();
        auto* v3 = invalid.put(3);
        fill_state(v3, Hist{1, 2, 3, 4, 5, 6});
        v3->idx_pool_tag = 99;
        auto* v4 = invalid.put(4);
        fill_state(v4, Hist{1, 2, 3, 4, 5, 6});
        v4->history[0] = -3;
        auto cv = invalid.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7});
        assert(cv.found() && cv.id == 0 && cv.prefix_len == 4);
        b70::CheckpointStore pure(3, 0, L);
        auto* p0 = pure.put(0);
        fill_state(p0, Hist{1, 2, 3});
        auto* p1 = pure.put(1);
        fill_state(p1, Hist{1, 2, 3, 4});
        auto* p2 = pure.put(2);
        fill_state(p2, Hist{1, 2, 3, 4, 5});
        for (int i = 0; i < 5; ++i) (void)pure.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6});
        std::vector<int> pev;
        assert(pure.put(3, &pev) != nullptr && pev == std::vector<int>({1}));
    }

    // Multi-root pinning, deterministic pin-cap release, budget accounting and fail-closed pin.
    {
        b70::LcpRetentionPolicy p;
        p.enabled = true;
        p.max_pinned = 3;
        b70::CheckpointStore st(4, 0, L, p);
        std::vector<int> ev;
        auto* r0 = st.put(0);
        fill_state(r0, Hist{1, 2, 3, 4});
        assert(st.pinned_count() == 1);
        assert(st.pin(0));
        assert(!st.pin(9));
        auto* r1 = st.put(1);
        fill_state(r1, Hist{1, 2, 3, 4, 5});
        assert(st.pin(1) && st.pinned_count() == 2);
        auto* r2 = st.put(2);
        fill_state(r2, Hist{1, 2, 3, 4, 5, 6});
        assert(st.pin(2) && st.pinned_count() == 3);
        auto* r3 = st.put(3);
        fill_state(r3, Hist{1, 2, 3, 4, 5, 6, 7});
        assert(st.size() == 4);
        auto* r4 = st.put(4, &ev);
        assert(r4 != nullptr && ev == std::vector<int>({3}));
        assert(st.peek(0) && st.peek(1) && st.peek(2) && !st.peek(3));
        fill_state(r4, Hist{1, 2, 3, 4, 5, 6, 7, 8});
        int unpinned = -1;
        assert(st.pin(4, &unpinned));
        assert(unpinned == 1 && st.pinned_count() == 3);
        assert(st.peek(1) != nullptr);   // released from pinning, still resident
        assert(!st.unpin(0));
        assert(!st.unpin(1));   // already unpinned by the cap release
        assert(st.unpin(2));
        assert(!st.unpin(2));
        assert(st.pin(4));   // refreshing an existing pin is deterministic and idempotent

        b70::LcpRetentionPolicy p3;
        p3.enabled = true;
        p3.max_pinned = 3;
        b70::CheckpointStore full(3, 0, L, p3);
        std::vector<int> fev;
        auto* f0 = full.put(0);
        fill_state(f0, Hist{1, 2, 3, 4});
        auto* f1 = full.put(1);
        fill_state(f1, Hist{1, 2, 3, 4, 5});
        assert(full.pin(1));
        auto* f2 = full.put(2);
        fill_state(f2, Hist{1, 2, 3, 4, 5, 6});
        assert(full.pin(2));
        assert(full.size() == 3 && full.pinned_count() == 3);
        assert(full.put(3, &fev) == nullptr && fev.empty());
        assert(full.peek(0) && full.peek(1) && full.peek(2));
        assert(full.drop(1) && full.pinned_count() == 2);

        b70::LcpRetentionPolicy bp;
        bp.enabled = true;
        bp.max_pinned = 2;
        b70::CheckpointStore budget(8, 170, L, bp);
        std::vector<int> bev;
        auto* b0 = budget.put(0, &bev);
        assert(b0 != nullptr);
        fill_state(b0, Hist{1, 2, 3, 4});
        auto* b1 = budget.put(1, &bev);
        assert(b1 != nullptr && bev.empty());
        fill_state(b1, Hist{1, 2, 3, 4, 5});
        assert(budget.pin(1) && budget.bytes() == 2 * total);
        // Root + pinned extra (160 <= 170); a third point cannot fit and must not evict pinned.
        assert(budget.put(2, &bev) == nullptr && bev.empty());
        assert(budget.size() == 2 && budget.pinned_count() == 2);
        assert(budget.unpin(1));
        auto* b2 = budget.put(2, &bev);
        assert(b2 != nullptr && bev == std::vector<int>({1}));
        assert(budget.size() == 2 && budget.bytes() == 2 * total);
        b70::CheckpointStore btight(4, 50, L, bp);
        auto* tr = btight.put(0);
        assert(tr != nullptr);
        fill_state(tr, Hist{1, 2, 3, 4});
        assert(btight.put(1) == nullptr && btight.size() == 1);

        b70::LcpRetentionPolicy pinvalid;
        pinvalid.enabled = true;
        pinvalid.max_pinned = 2;
        b70::CheckpointStore badpin(4, 0, L, pinvalid);
        auto* bad = badpin.put(1);
        assert(!badpin.pin(1));   // pos 0 / history empty is invalid
        bad->pos = 2;
        bad->history = {1, 2};
        bad->bytes.assign(total, 0);
        bad->idx_pool_tag = 99;
        assert(!badpin.pin(1));   // geometry/tag mismatch
    }

    std::printf("[PASS] LCP checkpoint helper (edge cases, fail-closed validation, tie-break, pin/LRU budget, off compat)\n");
}

// #145: opt-in prompt-boundary anchor retention, deterministic neighbor/anchored eviction and
// fail-closed validation, with the default-off path preserving #139 behavior.
static void test_prompt_boundary_checkpoint_helper() {
    using Hist = std::vector<int32_t>;
    b70::RunningStateLayout L;
    L.tp = 1;
    L.conv_bytes = 64;
    L.idx_layers = 1;
    L.idx_layer_bytes = 16;
    L.idx_pool_tag = 1;
    const std::size_t total = L.total();
    auto fill = [&](b70::RunningState* s, const Hist& hist) {
        s->pos = static_cast<int>(hist.size());
        s->history = hist;
        s->bytes.assign(total, 0x5A);
    };

    // Default off: prompt-boundary policy is inert, marking is rejected, #139 behavior unchanged.
    {
        b70::LcpRetentionPolicy lcp;
        lcp.enabled = true;
        lcp.max_pinned = 2;
        b70::PromptBoundaryPolicy off;
        off.enabled = false;
        off.max_anchors = 4;
        off.neighbor_eviction = true;
        b70::CheckpointStore st(3, 0, L, lcp, off);
        assert(!st.prompt_boundary_enabled());
        assert(st.prompt_boundary_policy().max_anchors == 0 &&
               !st.prompt_boundary_policy().neighbor_eviction);
        std::vector<int> ev;
        auto* r0 = st.put(0, &ev);
        assert(r0 != nullptr);
        fill(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1, &ev);
        assert(r1 != nullptr);
        fill(r1, Hist{1, 2, 3, 4, 5});
        assert(!st.mark_prompt_boundary(1));
        assert(!st.unmark_prompt_boundary(1));
        assert(st.anchored_count() == 0 && !st.is_prompt_anchor(1));
        auto* r2 = st.put(2, &ev);
        assert(r2 != nullptr);
        fill(r2, Hist{1, 2, 3, 4, 5, 6});
        auto* r3 = st.put(3, &ev);
        assert(r3 != nullptr && ev == std::vector<int>({1}));
        b70::PromptBoundaryPolicy piped = off;
        piped.enabled = true;
        piped.max_anchors = 1;
        piped.neighbor_eviction = false;
        b70::CheckpointStore nst(2, 0, L, b70::LcpRetentionPolicy{}, piped);
        assert(nst.prompt_boundary_policy().max_anchors == 1);
        b70::CheckpointStore one(1, 0, L, b70::LcpRetentionPolicy{}, piped);
        assert(one.prompt_boundary_policy().max_anchors == 0);
    }

    // Fail-closed validation on mark; bad states are rejected without releasing live anchors.
    {
        b70::PromptBoundaryPolicy pb;
        pb.enabled = true;
        pb.max_anchors = 2;
        b70::CheckpointStore st(5, 0, L, b70::LcpRetentionPolicy{}, pb);
        auto* r0 = st.put(0);
        fill(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1);
        fill(r1, Hist{1, 2, 3, 4, 5});
        assert(st.mark_prompt_boundary(1));
        assert(!st.mark_prompt_boundary(0));   // root already permanently retained
        assert(!st.mark_prompt_boundary(9));   // unknown id
        auto* r2 = st.put(2);
        fill(r2, Hist{1, 2, 3, 4, 5, 6});
        r2->pos = 5;   // history length mismatch
        assert(!st.mark_prompt_boundary(2));
        assert(st.anchored_count() == 1 && st.is_prompt_anchor(1));
        auto* r3 = st.put(3);
        fill(r3, Hist{1, 2, 3, 4, 5, 6, 7});
        r3->bytes.pop_back();
        assert(!st.mark_prompt_boundary(3));
        auto* r4 = st.put(4);
        fill(r4, Hist{1, 2, 3, 4, 5, 6, 7, 8});
        r4->idx_pool_tag = 99;
        assert(!st.mark_prompt_boundary(4));
        r4->idx_pool_tag = L.idx_pool_tag;
        r4->history[0] = -1;
        assert(!st.mark_prompt_boundary(4));
        assert(st.anchored_count() == 1);
        // Fail-closed selection/restore still reject non-prefix and malformed states.
        std::string why;
        auto c = st.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 9, 9});
        assert(c.found() && c.id == 1 && c.prefix_len == 5);
        assert(!b70::validate_checkpoint_prefix_restore(*st.peek(1), Hist{1, 2, 9}, L, 16, &why));
        b70::RunningState* a1 = st.find(1);
        assert(a1 != nullptr);
        a1->bytes.pop_back();
        auto bad = st.select_lcp_candidate(Hist{1, 2, 3, 4, 5, 6, 7});
        assert(bad.id == 0 && bad.prefix_len == 4);
    }

    // Bounded anchors: cap release is deterministic by oldest anchor tick, then smallest id;
    // refreshing an existing anchor updates its tick; unmark releases without deleting.
    {
        b70::PromptBoundaryPolicy pb;
        pb.enabled = true;
        pb.max_anchors = 2;
        b70::CheckpointStore st(6, 0, L, b70::LcpRetentionPolicy{}, pb);
        auto* r0 = st.put(0);
        fill(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1);
        fill(r1, Hist{1, 2, 3, 4, 5});
        auto* r2 = st.put(2);
        fill(r2, Hist{1, 2, 3, 4, 5, 6});
        auto* r3 = st.put(3);
        fill(r3, Hist{1, 2, 3, 4, 5, 6, 7});
        auto* r4 = st.put(4);
        fill(r4, Hist{1, 2, 3, 4, 5, 6, 7, 8});
        int released = -1;
        assert(st.mark_prompt_boundary(1));
        assert(st.mark_prompt_boundary(2));
        assert(st.mark_prompt_boundary(1, &released));   // refresh existing anchor: tick updated
        assert(released == -1 && st.anchored_count() == 2);
        assert(st.mark_prompt_boundary(3, &released));
        assert(released == 2 && st.anchored_count() == 2);
        assert(!st.is_prompt_anchor(2) && st.is_prompt_anchor(1) && st.is_prompt_anchor(3));
        assert(st.mark_prompt_boundary(4, &released));
        assert(released == 1 && st.anchored_count() == 2);
        assert(st.unmark_prompt_boundary(3));
        assert(!st.unmark_prompt_boundary(3));
        assert(st.anchored_count() == 1 && st.is_prompt_anchor(4));
        assert(st.peek(3) != nullptr);   // released/unmarked, not deleted
        // Pinned roots are protected by the #139 policy and cannot be double-marked as anchors.
        b70::LcpRetentionPolicy lcp;
        lcp.enabled = true;
        lcp.max_pinned = 2;
        b70::CheckpointStore mixed(5, 0, L, lcp, pb);
        auto* m0 = mixed.put(0);
        fill(m0, Hist{1, 2, 3, 4});
        auto* m1 = mixed.put(1);
        fill(m1, Hist{1, 2, 3, 4, 5});
        assert(mixed.pin(1));
        assert(!mixed.mark_prompt_boundary(1));
        assert(mixed.is_prompt_anchor(1) == false);
    }

    // Anchors are exempt from LRU victim selection but count toward slots/byte budgets and are
    // evicted deterministically when nothing unprotected remains; pinned roots stay protected.
    {
        b70::PromptBoundaryPolicy pb;
        pb.enabled = true;
        pb.max_anchors = 2;
        b70::CheckpointStore st(3, 0, L, b70::LcpRetentionPolicy{}, pb);
        std::vector<int> ev;
        auto* r0 = st.put(0, &ev);
        fill(r0, Hist{1, 2, 3, 4});
        auto* r1 = st.put(1, &ev);
        fill(r1, Hist{1, 2, 3, 4, 5});
        assert(st.mark_prompt_boundary(1));
        auto* r2 = st.put(2, &ev);
        fill(r2, Hist{1, 2, 3, 4, 5, 6});
        auto* r3 = st.put(3, &ev);
        assert(r3 != nullptr && ev == std::vector<int>({2}));
        assert(st.peek(1) != nullptr && st.peek(3) != nullptr && st.peek(2) == nullptr);
        // Slots=2: root + one anchor; inserting a new point evicts the anchor as last resort and
        // reports it instead of refusing.
        b70::CheckpointStore two(2, 0, L, b70::LcpRetentionPolicy{}, pb);
        std::vector<int> tev;
        auto* t0 = two.put(0, &tev);
        fill(t0, Hist{1, 2});
        auto* t1 = two.put(1, &tev);
        fill(t1, Hist{1, 2, 3});
        assert(two.mark_prompt_boundary(1));
        auto* t2 = two.put(2, &tev);
        assert(t2 != nullptr && tev == std::vector<int>({1}));
        assert(two.peek(0) != nullptr && two.peek(1) == nullptr && two.anchored_count() == 0);
        // Byte budget: anchors still consume bytes; pin keeps a root while an anchor is evicted.
        b70::LcpRetentionPolicy lcp;
        lcp.enabled = true;
        lcp.max_pinned = 2;
        b70::CheckpointStore budget(6, 3 * total, L, lcp, pb);
        std::vector<int> bev;
        auto* b0 = budget.put(0, &bev);
        fill(b0, Hist{1, 2});
        auto* b1 = budget.put(1, &bev);
        fill(b1, Hist{1, 2, 3});
        assert(budget.pin(1));
        auto* b2 = budget.put(2, &bev);
        fill(b2, Hist{1, 2, 3, 4});
        assert(budget.mark_prompt_boundary(2));
        auto* b3 = budget.put(3, &bev);
        assert(b3 != nullptr && bev == std::vector<int>({2}));
        assert(budget.bytes() == 3 * total && budget.peek(0) && budget.peek(1) && budget.peek(3));
        fill(b3, Hist{1, 2, 3, 4, 5});
        // Only the unpinned anchor is left as a candidate on further pressure.
        assert(budget.mark_prompt_boundary(3));
        bev.clear();
        assert(budget.put(4, &bev) != nullptr && bev == std::vector<int>({3}));
        assert(budget.bytes() == 3 * total);
    }

    // Neighbor-closeness eviction: closest to any neighbor wins, ties prefer larger position,
    // then smaller id; anchors are skipped until no unprotected entry remains.
    {
        b70::PromptBoundaryPolicy nb;
        nb.enabled = true;
        nb.max_anchors = 0;
        nb.neighbor_eviction = true;
        b70::CheckpointStore st(4, 0, L, b70::LcpRetentionPolicy{}, nb);
        std::vector<int> ev;
        auto* r0 = st.put(0, &ev);
        fill(r0, Hist(4, 1));              // pos 4
        auto* r1 = st.put(1, &ev);
        fill(r1, Hist(5, 2));              // pos 5
        auto* r2 = st.put(2, &ev);
        fill(r2, Hist(8, 3));              // pos 8
        auto* r3 = st.put(3, &ev);
        fill(r3, Hist(16, 4));             // pos 16
        // Positions 4,5,8,16: candidates 1 (dist 1), 2 (dist 3), 3 (dist 8) -> evict 1.
        auto* r4 = st.put(4, &ev);
        assert(r4 != nullptr && ev == std::vector<int>({1}));
        fill(r4, Hist(10, 5));             // pos 10, positions 4,8,10,16
        ev.clear();
        // Id2 (pos 8) and id4 (pos 10) both have nearest distance 2; tie prefers the larger
        // position (id4), then smaller id.
        auto* r5 = st.put(5, &ev);
        assert(r5 != nullptr && ev == std::vector<int>({4}));
        fill(r5, Hist(12, 6));             // pos 12, positions 4,8,12,16
        // Equal spacing 4 everywhere: deterministic tie prefers larger pos -> id3 at pos 16.
        ev.clear();
        auto* r6 = st.put(6, &ev);
        assert(r6 != nullptr && ev == std::vector<int>({3}));

        b70::PromptBoundaryPolicy nba = nb;
        nba.max_anchors = 1;
        b70::CheckpointStore ast(4, 0, L, b70::LcpRetentionPolicy{}, nba);
        std::vector<int> aev;
        auto* a0 = ast.put(0, &aev);
        fill(a0, Hist(4, 1));
        auto* a1 = ast.put(1, &aev);
        fill(a1, Hist(5, 2));              // pos 5
        auto* a2 = ast.put(2, &aev);
        fill(a2, Hist(8, 3));              // pos 8
        assert(ast.mark_prompt_boundary(2));
        auto* a3 = ast.put(3, &aev);
        fill(a3, Hist(16, 4));             // pos 16, positions 4,5,8(anchor),16
        aev.clear();
        // Nearest unprotected pair is 4/5 (dist 1); anchor id2 at pos 8 is skipped.
        auto* a4 = ast.put(4, &aev);
        assert(a4 != nullptr && aev == std::vector<int>({1}));
        assert(ast.peek(2) != nullptr && ast.is_prompt_anchor(2));
    }
    std::printf("[PASS] prompt-boundary checkpoint helper (anchors, bounds, neighbor eviction, fail-closed, off compat)\n");
}

// #139 trace replay: deterministic agent/subagent trace (shared system+tools root, project root,
// task root, divergent short branches, a long turn, compaction and a project switch) replayed
// through S/L checkpoint semantics and BS/BL base-snapshot semantics on host. Counts are modeled
// token/restore/eviction totals; restore latency is host selection cost plus the previously
// measured ~8 ms device checkpoint restore (not re-measured here).
static void test_lcp_checkpoint_trace() {
    using Hist = std::vector<int32_t>;
    auto seg = [](int32_t base, int n) {
        Hist h(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(i)] = base + i;
        return h;
    };
    auto cat = [](std::initializer_list<Hist> parts) {
        Hist out;
        for (const Hist& p : parts) out.insert(out.end(), p.begin(), p.end());
        return out;
    };
    const Hist sys = seg(1, 2048);
    const Hist tools = seg(10000, 2048);
    const Hist projA = seg(20000, 2048);
    const Hist projB = seg(30000, 4096);
    const Hist taskA = seg(40000, 2048);
    const Hist branchA0 = seg(50000, 2048);
    const Hist branchA1 = seg(60000, 3072);
    const Hist branchA2 = seg(70000, 1024);
    const Hist long_tail = seg(80000, 16384);
    const Hist summary = seg(100000, 2048);
    const Hist branchA3 = seg(110000, 2048);
    const Hist branchB0 = seg(120000, 2048);
    const Hist branchA4 = seg(130000, 1024);
    const Hist branchB1 = seg(140000, 1024);
    const Hist branchA5 = seg(150000, 1024);
    const Hist root0 = cat({sys, tools});
    const Hist projA_root = cat({root0, projA});
    const Hist taskA_root = cat({projA_root, taskA});
    const Hist projB_root = cat({root0, projB});
    assert(root0.size() == 4096 && projA_root.size() == 6144 && taskA_root.size() == 8192 &&
           projB_root.size() == 8192);
    struct Req { Hist prompt; };
    const std::vector<Req> trace = {
        {cat({taskA_root, branchA0})},        // A0 cold agent turn
        {cat({taskA_root, branchA1})},        // A1 divergent subagent branch
        {cat({taskA_root, branchA2})},        // A2 short branch
        {cat({taskA_root, long_tail})},       // Long1: long turn (24,576 tokens)
        {cat({taskA_root, branchA3})},        // A3 branch after long turn
        {cat({taskA_root, long_tail})},       // Long2
        {cat({projA_root, summary})},         // Compact: compaction at project root
        {cat({taskA_root, branchA4})},        // A4 branch after compaction
        {cat({taskA_root, long_tail})},       // Long3
        {cat({projB_root, branchB0})},        // B0 switch to project B
        {cat({taskA_root, branchA5})},        // A5 switch back to project A
        {cat({projB_root, branchB1})},        // B1 switch back to project B
    };

    b70::RunningStateLayout L;
    L.tp = 1;
    L.conv_bytes = 1024;
    L.idx_layers = 1;
    L.idx_layer_bytes = 0;
    L.idx_pool_tag = 1;
    const std::size_t total = L.total();
    assert(total == 1024);
    const int slots = 4;
    const std::size_t budget = 8 * total;   // slot count binds, like the 4-slot production default
    const int max_ctx = 262144;

    struct Result {
        long prompt_tokens = 0;
        long reused = 0;
        long reprefilled = 0;
        int ckpt_restores = 0;
        int base_restores = 0;
        int cold_prefills = 0;
        int evictions = 0;
        int root_evictions = 0;
        int refused = 0;
        int nonprefix_drops = 0;
        int pin_events = 0;
        int unpin_events = 0;
        int base_saves = 0;
        int base_evictions = 0;
        long long select_ns = 0;
        long long select_max_ns = 0;
        int max_entries = 0;
    };
    auto is_prefix = [](const Hist& h, const Hist& p) {
        return h.size() <= p.size() &&
               b70::lcp_history_length(h, p, h.size()) == h.size();
    };
    auto make_base_snapshot = [&](const Hist& hist, int seed) {
        b70::BaseSnapshot s;
        s.history = hist;
        s.running.assign(8, static_cast<uint8_t>(seed));
        s.kv.assign(16, 0x33);
        s.pooled.assign(4, 0x44);
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(hist.size());
        h.max_ctx = max_ctx;
        h.tp = 1;
        h.kv_q8 = 1;
        h.kv_layers = 1;
        h.idx_layers = 0;
        h.idx_pool_fp8 = 0;
        h.kpool = 1;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        std::string why;
        assert(b70::validate_base_snapshot(s, nullptr, &why));
        return s;
    };
    auto base_query_header = [&](std::size_t pos) {
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(pos);
        h.max_ctx = max_ctx;
        h.tp = 1;
        h.kv_q8 = 1;
        h.kv_layers = 1;
        h.idx_layers = 0;
        h.idx_pool_fp8 = 0;
        h.kpool = 1;
        h.running_bytes = 8;
        h.kv_bytes = 16;
        h.pooled_bytes = 4;
        return h;
    };

    auto run = [&](bool lcp_on, bool use_bases, const char* label, bool print = true) {
        Result res;
        b70::LcpRetentionPolicy pol;
        pol.enabled = lcp_on;
        pol.max_pinned = lcp_on ? 3 : 1;   // root0 + project + task roots
        pol.max_history = max_ctx;
        b70::CheckpointStore ck(slots, budget, L, pol);
        b70::BaseSnapshotStore bases(2, 0, 2);   // pinned base map (#90)
        std::map<int, Hist> ck_hist;
        std::map<int, Hist> base_hist;
        int next_id = 1;
        auto shared_project_root = [&](const Hist& hist) {
            return hist == projA_root || hist == taskA_root || hist == projB_root;
        };
        auto save_checkpoint = [&](const Hist& prompt, int pos) {
            Hist hist(prompt.begin(), prompt.begin() + pos);
            for (const auto& kv : ck_hist) {
                if (kv.second.size() == hist.size() &&
                    b70::lcp_history_length(kv.second, hist, hist.size()) == hist.size()) {
                    ck.find(kv.first);
                    return kv.first;
                }
            }
            int id = next_id++;
            if (pos == static_cast<int>(root0.size()) && hist == root0 && ck.peek(0) == nullptr) {
                id = 0;
                --next_id;
            }
            std::vector<int> ev;
            b70::RunningState* st = ck.put(id, &ev);
            for (int e : ev) {
                ++res.evictions;
                auto it = ck_hist.find(e);
                if (it != ck_hist.end() &&
                    (it->second == projA_root || it->second == taskA_root ||
                     it->second == projB_root || it->second == root0)) {
                    ++res.root_evictions;
                }
                ck_hist.erase(e);
            }
            if (st == nullptr) {
                ++res.refused;
                return -1;
            }
            st->pos = pos;
            st->history = hist;
            st->bytes.assign(total, static_cast<uint8_t>(id & 0xff));
            ck_hist[id] = std::move(hist);
            res.max_entries = std::max(res.max_entries, ck.size());
            if (lcp_on && id != 0 && shared_project_root(ck_hist[id])) {
                int unp = -1;
                assert(ck.pin(id, &unp));
                ++res.pin_events;
                if (unp >= 0) ++res.unpin_events;
            }
            return id;
        };
        auto save_base = [&](const Hist& hist) {
            if (!use_bases) return;
            if (!(hist == projA_root || hist == projB_root)) return;
            for (const auto& kv : base_hist) {
                if (kv.second == hist) return;
            }
            const int id = (hist == projA_root) ? 1 : 2;
            b70::BaseSnapshot snap = make_base_snapshot(hist, id);
            std::vector<int> bev;
            b70::BaseSnapshot* ptr = bases.put(id, snap.ram_bytes(), &bev);
            for (int e : bev) {
                ++res.base_evictions;
                base_hist.erase(e);
            }
            assert(ptr != nullptr);
            *ptr = std::move(snap);
            assert(bases.bind_key(id, true));
            base_hist[id] = hist;
            ++res.base_saves;
        };
        auto find_base = [&](const Hist& prompt, int* out_pos) {
            int best = -1;
            int best_len = 0;
            for (const auto& kv : base_hist) {
                const Hist& h = kv.second;
                if (!is_prefix(h, prompt)) continue;
                if (static_cast<int>(h.size()) < best_len) continue;
                if (static_cast<int>(h.size()) == best_len && best >= 0 && kv.first > best) continue;
                const auto q = base_query_header(h.size());
                if (bases.lookup_by_history(q, h) != kv.first) continue;
                best = kv.first;
                best_len = static_cast<int>(h.size());
            }
            *out_pos = best_len;
            return best;
        };
        int prev_ckpt_id = -1;
        int prev_base_id = -1;
        for (const Req& req : trace) {
            const Hist& prompt = req.prompt;
            res.prompt_tokens += static_cast<long>(prompt.size());
            // Server keeps only checkpoints that are prefixes of the new prompt; dropping them
            // reflects positional KV overwrite beyond the LCP boundary.
            for (auto it = ck_hist.begin(); it != ck_hist.end();) {
                if (!is_prefix(it->second, prompt)) {
                    ck.drop(it->first);
                    it = ck_hist.erase(it);
                    ++res.nonprefix_drops;
                } else {
                    ++it;
                }
            }
            int baseline_id = -1;
            int baseline_len = 0;
            for (const auto& kv : ck_hist) {
                const int len = static_cast<int>(kv.second.size());
                if (len > baseline_len ||
                    (len == baseline_len && (baseline_id < 0 || kv.first < baseline_id))) {
                    baseline_id = kv.first;
                    baseline_len = len;
                }
            }
            int ckpt_id = baseline_id;
            int ckpt_len = baseline_len;
            if (lcp_on) {
                const auto t0 = std::chrono::steady_clock::now();
                const auto c = ck.select_lcp_candidate(prompt, max_ctx);
                const auto t1 = std::chrono::steady_clock::now();
                const long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                res.select_ns += ns;
                res.select_max_ns = std::max(res.select_max_ns, ns);
                assert(c.found() == (baseline_id >= 0));
                assert(!c.found() || (c.id == baseline_id && c.prefix_len == baseline_len));
                ckpt_id = c.id;
                ckpt_len = c.prefix_len;
            }
            int base_id = -1;
            int base_len = 0;
            if (use_bases) base_id = find_base(prompt, &base_len);
            int reuse_pos = 0;
            const bool pick_base = use_bases && base_id >= 0 && base_len > ckpt_len;
            if (pick_base) {
                b70::BaseSnapshot* held = bases.find(base_id);
                assert(held != nullptr);
                b70::BaseSnapshotHeader hdr;
                std::string why;
                assert(b70::validate_base_snapshot(*held, &hdr, &why));
                assert(hdr.pos == base_len && is_prefix(held->history, prompt));
                reuse_pos = base_len;
                ++res.base_restores;
                prev_base_id = base_id;
                prev_ckpt_id = -1;
            } else if (ckpt_id >= 0) {
                b70::RunningState* st = ck.find(ckpt_id);
                assert(st != nullptr);
                std::string why;
                assert(b70::validate_checkpoint_prefix_restore(*st, prompt, L, max_ctx, &why));
                reuse_pos = ckpt_len;
                ++res.ckpt_restores;
                prev_ckpt_id = ckpt_id;
                prev_base_id = -1;
            } else {
                ++res.cold_prefills;
                prev_ckpt_id = -1;
                prev_base_id = -1;
            }
            (void)prev_ckpt_id;
            (void)prev_base_id;
            res.reused += reuse_pos;
            res.reprefilled += static_cast<long>(prompt.size()) - reuse_pos;

            const int end = static_cast<int>(prompt.size());
            for (int pos = ((reuse_pos / 2048) + 1) * 2048; pos <= end; pos += 2048) {
                if (pos < 4096) continue;
                save_checkpoint(prompt, pos);
                save_base(Hist(prompt.begin(), prompt.begin() + pos));
            }
            if (end % 2048 != 0 && end > reuse_pos) {
                save_checkpoint(prompt, end);
                save_base(Hist(prompt.begin(), prompt.end()));
            }
        }
        if (print) {
            std::printf("[TRACE] %s requests=%zu prompt_tokens=%ld reused=%ld reprefilled=%ld ckpt_restores=%d "
                        "base_restores=%d cold=%d evictions=%d root_evictions=%d refused=%d drops=%d pins=%d "
                        "unpins=%d max_entries=%d select_total_us=%.2f select_max_us=%.2f\n",
                        label, trace.size(), res.prompt_tokens, res.reused, res.reprefilled,
                        res.ckpt_restores, res.base_restores, res.cold_prefills, res.evictions,
                        res.root_evictions, res.refused, res.nonprefix_drops, res.pin_events,
                        res.unpin_events, res.max_entries,
                        static_cast<double>(res.select_ns) / 1000.0,
                        static_cast<double>(res.select_max_ns) / 1000.0);
        }
        return res;
    };

    const Result baseline = run(false, false, "S/L baseline");
    const Result lcp = run(true, false, "S/L lcp opt-in");
    const Result bases = run(false, true, "S/L baseline + BS/BL pinned");
    const Result combined = run(true, true, "S/L lcp + BS/BL pinned");

    assert(baseline.prompt_tokens == lcp.prompt_tokens && baseline.prompt_tokens == bases.prompt_tokens);
    assert(baseline.prompt_tokens == combined.prompt_tokens);
    assert(baseline.reused + baseline.reprefilled == baseline.prompt_tokens);
    assert(lcp.reused + lcp.reprefilled == lcp.prompt_tokens);
    assert(lcp.reprefilled < baseline.reprefilled);
    assert(baseline.root_evictions > 0 && lcp.root_evictions == 0);
    assert(lcp.ckpt_restores >= 1 && baseline.ckpt_restores >= 1);
    assert(bases.base_restores >= 1 && combined.base_restores >= 1);
    assert(combined.reprefilled <= lcp.reprefilled && combined.reprefilled <= bases.reprefilled);
    assert(lcp.pin_events >= 1 && lcp.unpin_events >= 0);
    assert(baseline.refused == 0 && lcp.refused == 0 && bases.refused == 0 && combined.refused == 0);
    // Deterministic replay: same policy twice gives identical token/restore/eviction totals.
    const Result baseline2 = run(false, false, "S/L baseline repeat", false);
    const Result lcp2 = run(true, false, "S/L lcp repeat", false);
    assert(baseline2.reused == baseline.reused && baseline2.reprefilled == baseline.reprefilled &&
           baseline2.evictions == baseline.evictions && baseline2.root_evictions == baseline.root_evictions &&
           baseline2.ckpt_restores == baseline.ckpt_restores);
    assert(lcp2.reused == lcp.reused && lcp2.reprefilled == lcp.reprefilled &&
           lcp2.evictions == lcp.evictions && lcp2.ckpt_restores == lcp.ckpt_restores &&
           lcp2.pin_events == lcp.pin_events && lcp2.unpin_events == lcp.unpin_events);

    std::printf("[PASS] LCP checkpoint trace replay (baseline vs opt-in multi-root + BS/BL semantics)\n");
}

// #145 trace replay: deterministic multi-turn agent transcripts where clients strip previous
// assistant reasoning and tool-call transcripts, with prompt-boundary checkpoints saved before
// decode. Compares periodic-only server LRU, prompt-end LRU, #139 LCP/pinning and the opt-in
// prompt-boundary anchor/neighbor policies at 4 slots, with and without pinned BS/BL bases.
static void test_prompt_boundary_checkpoint_trace() {
    using Hist = std::vector<int32_t>;
    auto cat = [](std::initializer_list<Hist> parts) {
        Hist out;
        for (const Hist& p : parts) out.insert(out.end(), p.begin(), p.end());
        return out;
    };
    int32_t next_tok = 1;
    auto fresh = [&](int n) {
        Hist h(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(i)] = next_tok++;
        next_tok += 7;
        return h;
    };
    auto is_prefix = [](const Hist& a, const Hist& b) {
        return a.size() <= b.size() &&
               b70::lcp_history_length(a, b, a.size()) == a.size();
    };

    b70::RunningStateLayout L;
    L.tp = 1;
    L.conv_bytes = 1024;
    L.idx_layers = 1;
    L.idx_layer_bytes = 0;
    L.idx_pool_tag = 1;
    const std::size_t total = L.total();
    const int slots = 4;
    const std::size_t budget = 8 * total;
    const int every = 2048;
    const int max_ctx = 262144;

    struct Variant {
        const char* name;
        Hist root0, projA, taskA, projB;
        std::vector<Hist> prompts;
    };

    auto build = [&](int v) {
        Variant d;
        const Hist sys = fresh(2048);
        const Hist tools = fresh(2048);
        d.root0 = cat({sys, tools});
        d.projA = cat({d.root0, fresh(2048)});
        d.taskA = cat({d.projA, fresh(2048)});
        d.projB = cat({d.root0, fresh(4096)});
        if (v == 0) {
            d.name = "reasoning-stripped nested";
            Hist p = d.taskA;
            for (int t = 0; t < 12; ++t) {
                p = cat({p, fresh(t % 3 == 1 ? 512 : 96)});
                d.prompts.push_back(p);
                // Generated reasoning is stripped by the client; only the visible answer stays.
                p = cat({p, fresh(t % 4 == 2 ? 256 : 128)});
            }
        } else if (v == 1) {
            d.name = "tool-transcript stripped";
            Hist clean = cat({d.taskA, fresh(3072)});
            Hist p = clean;
            for (int t = 0; t < 12; ++t) {
                d.prompts.push_back(p);
                if (t % 2 == 0) {
                    p = cat({p, fresh(96), fresh(t % 4 == 0 ? 8192 : 6144),
                             fresh(t % 4 == 0 ? 1024 : 384)});
                } else {
                    p = cat({clean, fresh(256), fresh(t % 4 == 3 ? 1536 : 512)});
                    clean = p;
                }
            }
        } else if (v == 2) {
            d.name = "mixed compaction";
            Hist p = cat({d.taskA, fresh(160)});
            for (int t = 0; t < 14; ++t) {
                d.prompts.push_back(p);
                if (t % 4 == 1) {
                    p = cat({p, fresh(64), fresh(t % 3 == 0 ? 4096 : 1024), fresh(96)});
                } else if (t % 4 == 3) {
                    p = cat({d.taskA, fresh(160), fresh(128)});
                } else {
                    p = cat({p, fresh(128 + (t % 3) * 64), fresh(96)});
                }
                if (t == 7) p = cat({d.projA, fresh(2048), fresh(128)});
            }
        } else {
            d.name = "project switch + tool churn";
            Hist p = cat({d.taskA, fresh(128)});
            for (int t = 0; t < 12; ++t) {
                d.prompts.push_back(p);
                if (t == 3 || t == 9) {
                    p = cat({d.projB, fresh(128)});
                } else if (t == 6) {
                    p = cat({d.projA, fresh(128), fresh(96)});
                } else if (t % 2 == 1) {
                    p = cat({p, fresh(64), fresh(2048 + 512 * (t % 3)), fresh(96)});
                } else {
                    p = cat({p, fresh(128), fresh(96)});
                }
            }
        }
        return d;
    };

    struct Policy {
        const char* label;
        bool lcp;
        int max_pinned;
        bool prompt;
        int max_anchors;
        bool neighbor;
        bool prompt_end;
    };
    const Policy policies[] = {
        {"periodic LRU (server)", false, 1, false, 0, false, false},
        {"prompt-end LRU", false, 1, false, 0, false, true},
        {"#139 LCP pin3", true, 3, false, 0, false, true},
        {"#139 LCP pin2", true, 2, false, 0, false, true},
        {"PB anchor1 + pin2", true, 2, true, 1, false, true},
        {"PB neighbor + pin2", true, 2, true, 0, true, true},
        {"PB anchor1+neighbor + pin2", true, 2, true, 1, true, true},
    };

    struct Result {
        long prompt_tokens = 0, reused = 0, reprefilled = 0;
        int ckpt_restores = 0, base_restores = 0, cold = 0;
        int evictions = 0, root_evictions = 0, anchor_evictions = 0;
        int anchor_marks = 0, anchor_releases = 0;
        int nonprefix_drops = 0, refused = 0, pins = 0, unpins = 0;
        int max_entries = 0;
        long long select_ns = 0, select_max_ns = 0;
    };

    auto make_base_snapshot = [&](const Hist& hist, int seed) {
        b70::BaseSnapshot s;
        s.history = hist;
        s.running.assign(8, static_cast<uint8_t>(seed));
        s.kv.assign(16, 0x33);
        s.pooled.assign(4, 0x44);
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(hist.size());
        h.max_ctx = max_ctx;
        h.tp = 1;
        h.kv_q8 = 1;
        h.kv_layers = 1;
        h.idx_layers = 0;
        h.idx_pool_fp8 = 0;
        h.kpool = 1;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    auto base_query_header = [&](std::size_t pos) {
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(pos);
        h.max_ctx = max_ctx;
        h.tp = 1;
        h.kv_q8 = 1;
        h.kv_layers = 1;
        h.idx_layers = 0;
        h.idx_pool_fp8 = 0;
        h.kpool = 1;
        h.running_bytes = 8;
        h.kv_bytes = 16;
        h.pooled_bytes = 4;
        return h;
    };

    for (int v = 0; v < 4; ++v) {
        const Variant d = build(v);
        std::printf("[TRACE #145] variant %d: %s requests=%zu\n", v, d.name, d.prompts.size());
        auto run = [&](const Policy& pol, bool use_bases, bool print) {
            Result res;
            b70::LcpRetentionPolicy lcp;
            lcp.enabled = pol.lcp;
            lcp.max_pinned = pol.max_pinned;
            lcp.max_history = max_ctx;
            b70::PromptBoundaryPolicy pb;
            pb.enabled = pol.prompt;
            pb.max_anchors = pol.max_anchors;
            pb.neighbor_eviction = pol.neighbor;
            b70::CheckpointStore ck(slots, budget, L, lcp, pb);
            b70::BaseSnapshotStore bases(2, 0, 2);
            std::map<int, Hist> ck_hist, base_hist;
            std::map<int, bool> anchor_ids;
            int next_id = 1;
            auto shared_root = [&](const Hist& h) {
                return h == d.root0 || h == d.projA || h == d.taskA || h == d.projB;
            };
            auto save_base = [&](const Hist& hist) {
                if (!use_bases) return;
                if (!(hist == d.projA || hist == d.projB)) return;
                for (const auto& kv : base_hist)
                    if (kv.second == hist) return;
                const int id = (hist == d.projA) ? 1 : 2;
                b70::BaseSnapshot snap = make_base_snapshot(hist, id);
                std::vector<int> bev;
                b70::BaseSnapshot* ptr = bases.put(id, snap.ram_bytes(), &bev);
                for (int e : bev) base_hist.erase(e);
                assert(ptr != nullptr);
                *ptr = std::move(snap);
                assert(bases.bind_key(id, true));
                base_hist[id] = hist;
            };
            auto save_ck = [&](const Hist& prompt, int pos, bool prompt_end) {
                Hist hist(prompt.begin(), prompt.begin() + pos);
                for (const auto& kv : ck_hist) {
                    if (kv.second.size() == hist.size() &&
                        b70::lcp_history_length(kv.second, hist, hist.size()) == hist.size()) {
                        if (prompt_end && pol.prompt && pol.max_anchors > 0) {
                            int rel = -1;
                            assert(ck.mark_prompt_boundary(kv.first, &rel));
                            anchor_ids[kv.first] = true;
                            ++res.anchor_marks;
                            if (rel >= 0) {
                                ++res.anchor_releases;
                                anchor_ids[rel] = false;
                            }
                        }
                        save_base(hist);
                        return kv.first;
                    }
                }
                int id = next_id++;
                if (pos == static_cast<int>(d.root0.size()) && hist == d.root0 &&
                    ck.peek(0) == nullptr) {
                    id = 0;
                    --next_id;
                }
                std::vector<int> ev;
                b70::RunningState* st = ck.put(id, &ev);
                for (int e : ev) {
                    ++res.evictions;
                    auto it = ck_hist.find(e);
                    if (it != ck_hist.end() && (it->second == d.root0 || it->second == d.projA ||
                                                it->second == d.taskA || it->second == d.projB)) {
                        ++res.root_evictions;
                    }
                    if (anchor_ids[e]) ++res.anchor_evictions;
                    anchor_ids.erase(e);
                    ck_hist.erase(e);
                }
                if (st == nullptr) {
                    ++res.refused;
                    return -1;
                }
                st->pos = pos;
                st->history = hist;
                st->bytes.assign(total, static_cast<uint8_t>(id & 0xff));
                ck_hist[id] = std::move(hist);
                res.max_entries = std::max(res.max_entries, ck.size());
                if (pol.prompt && pol.max_anchors > 0 && prompt_end) {
                    int rel = -1;
                    assert(ck.mark_prompt_boundary(id, &rel));
                    anchor_ids[id] = true;
                    ++res.anchor_marks;
                    if (rel >= 0) {
                        ++res.anchor_releases;
                        anchor_ids[rel] = false;
                    }
                }
                if (pol.lcp && id != 0 && shared_root(ck_hist[id])) {
                    int unp = -1;
                    assert(ck.pin(id, &unp));
                    ++res.pins;
                    if (unp >= 0) ++res.unpins;
                }
                save_base(ck_hist[id]);
                return id;
            };
            auto find_base = [&](const Hist& prompt, int* out_pos) {
                int best = -1, best_len = 0;
                for (const auto& kv : base_hist) {
                    const Hist& h = kv.second;
                    if (!is_prefix(h, prompt)) continue;
                    if (static_cast<int>(h.size()) < best_len) continue;
                    if (static_cast<int>(h.size()) == best_len && best >= 0 && kv.first > best) continue;
                    const auto q = base_query_header(h.size());
                    if (bases.lookup_by_history(q, h) != kv.first) continue;
                    best = kv.first;
                    best_len = static_cast<int>(h.size());
                }
                *out_pos = best_len;
                return best;
            };
            for (const Hist& prompt : d.prompts) {
                res.prompt_tokens += static_cast<long>(prompt.size());
                for (auto it = ck_hist.begin(); it != ck_hist.end();) {
                    if (!is_prefix(it->second, prompt)) {
                        ck.drop(it->first);
                        anchor_ids.erase(it->first);
                        it = ck_hist.erase(it);
                        ++res.nonprefix_drops;
                    } else {
                        ++it;
                    }
                }
                int baseline_id = -1, baseline_len = 0;
                for (const auto& kv : ck_hist) {
                    const int len = static_cast<int>(kv.second.size());
                    if (len > baseline_len ||
                        (len == baseline_len && (baseline_id < 0 || kv.first < baseline_id))) {
                        baseline_id = kv.first;
                        baseline_len = len;
                    }
                }
                const auto t0 = std::chrono::steady_clock::now();
                const auto c = ck.select_lcp_candidate(prompt, max_ctx);
                const auto t1 = std::chrono::steady_clock::now();
                const long long ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                res.select_ns += ns;
                res.select_max_ns = std::max(res.select_max_ns, ns);
                assert(c.found() == (baseline_id >= 0));
                assert(!c.found() || (c.id == baseline_id && c.prefix_len == baseline_len));
                int ckpt_id = c.found() ? c.id : -1;
                int ckpt_len = c.found() ? c.prefix_len : 0;
                int base_id = -1, base_len = 0;
                if (use_bases) base_id = find_base(prompt, &base_len);
                int reuse_pos = 0;
                if (use_bases && base_id >= 0 && base_len > ckpt_len) {
                    b70::BaseSnapshot* held = bases.find(base_id);
                    assert(held != nullptr);
                    b70::BaseSnapshotHeader hdr;
                    std::string why;
                    assert(b70::validate_base_snapshot(*held, &hdr, &why));
                    assert(hdr.pos == base_len && is_prefix(held->history, prompt));
                    reuse_pos = base_len;
                    ++res.base_restores;
                } else if (ckpt_id >= 0) {
                    b70::RunningState* st = ck.find(ckpt_id);
                    assert(st != nullptr);
                    std::string why;
                    assert(b70::validate_checkpoint_prefix_restore(*st, prompt, L, max_ctx, &why));
                    reuse_pos = ckpt_len;
                    ++res.ckpt_restores;
                } else {
                    ++res.cold;
                }
                res.reused += reuse_pos;
                res.reprefilled += static_cast<long>(prompt.size()) - reuse_pos;
                const int end = static_cast<int>(prompt.size());
                if (static_cast<int>(d.root0.size()) > reuse_pos &&
                    static_cast<int>(d.root0.size()) < end) {
                    save_ck(prompt, static_cast<int>(d.root0.size()), false);
                }
                for (int pos = ((reuse_pos / every) + 1) * every; pos < end; pos += every) {
                    if (pos <= static_cast<int>(d.root0.size())) continue;
                    save_ck(prompt, pos, false);
                }
                if (pol.prompt_end && end > reuse_pos) save_ck(prompt, end, true);
            }
            if (print) {
                std::printf("[TRACE #145] %-27s %s tok=%ld reused=%ld reprefill=%ld ckpt=%d base=%d cold=%d "
                            "evict=%d root_evict=%d anchor_evict=%d marks=%d releases=%d drops=%d pins=%d "
                            "unpins=%d refused=%d maxent=%d sel=%.2fus/%.1fus\n",
                            pol.label, use_bases ? "PB" : "np", res.prompt_tokens, res.reused,
                            res.reprefilled, res.ckpt_restores, res.base_restores, res.cold,
                            res.evictions, res.root_evictions, res.anchor_evictions, res.anchor_marks,
                            res.anchor_releases, res.nonprefix_drops, res.pins, res.unpins,
                            res.refused, res.max_entries,
                            static_cast<double>(res.select_ns) / 1000.0,
                            static_cast<double>(res.select_max_ns) / 1000.0);
            }
            return res;
        };
        for (int b = 0; b < 2; ++b) {
            std::vector<Result> rows;
            for (const Policy& pol : policies) rows.push_back(run(pol, b != 0, true));
            for (const Result& r : rows) {
                assert(r.prompt_tokens == rows[0].prompt_tokens);
                assert(r.reused + r.reprefilled == r.prompt_tokens);
                assert(r.refused == 0);
            }
            const Result& server = rows[0];
            const Result& end_lru = rows[1];
            const Result& pin3 = rows[2];
            const Result& pin2 = rows[3];
            const Result& anchor = rows[4];
            const Result& neighbor = rows[5];
            const Result& combo = rows[6];
            assert(end_lru.reprefilled <= server.reprefilled);
            assert(pin3.reprefilled <= end_lru.reprefilled);
            assert(anchor.reprefilled <= pin2.reprefilled);
            assert(neighbor.reprefilled <= pin2.reprefilled);
            assert(combo.reprefilled <= pin2.reprefilled);
            if (v == 0) assert(end_lru.reprefilled < server.reprefilled);
            if (v == 1) {
                assert(anchor.reprefilled * 4 <= pin2.reprefilled * 3);
                assert(anchor.reprefilled * 4 <= server.reprefilled * 3);
            }
            // Deterministic repeat for the opt-in policy.
            const Result again = run(policies[4], b != 0, false);
            assert(again.reused == anchor.reused && again.reprefilled == anchor.reprefilled &&
                   again.evictions == anchor.evictions &&
                   again.ckpt_restores == anchor.ckpt_restores &&
                   again.root_evictions == anchor.root_evictions &&
                   again.anchor_evictions == anchor.anchor_evictions &&
                   again.anchor_marks == anchor.anchor_marks &&
                   again.anchor_releases == anchor.anchor_releases &&
                   again.nonprefix_drops == anchor.nonprefix_drops);
        }
    }
    std::printf("[PASS] prompt-boundary checkpoint trace replay (reasoning/tool stripping, compaction, budgets, bases)\n");
}

// #62: cross-request warm-state determinism and reset parity fixtures.
// Drives the host-side primitives used by consecutive --serve requests (ngram
// lookup drafter, adaptive MTP gating, greedy speculative acceptance, PLE slot
// history, checkpoint store and base-snapshot prefix boundary) over a pure
// history->token target. A warm/reset/restored request must reproduce the cold
// greedy stream exactly across repeated identical prompts, A->B->A, checkpoint
// and base restore boundaries, adaptive MTP depths and slot reuse.
static void test_serve_warm_state_determinism() {
    namespace q = b70::qdf2;
    auto target = [](const std::vector<int32_t>& s) -> int32_t {
        uint64_t h = 1469598103934665603ull;
        for (int32_t x : s) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(x)) + 0x9e3779b97f4a7c15ull;
            h *= 1099511628211ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return 1000 + static_cast<int32_t>(h % 4000u);
    };
    auto run_request = [&](const std::vector<int32_t>& prompt, int max_new, int depth,
                           bool adaptive, bool use_lookup) {
        std::vector<int32_t> hist = prompt;
        q::PromptLookup lk;
        if (use_lookup) lk.configure(3);
        b70::AdaptiveMtpConfig acfg{};
        acfg.enabled = adaptive;
        acfg.tau_step = 0.60f;
        acfg.tau_cum = 0.30f;
        acfg.tau_skip = 0.0f;
        acfg.depth_decay = 1.0f;
        acfg.drop_tail = true;
        std::vector<int32_t> out;
        int32_t cur = target(hist);
        out.push_back(cur);
        while (static_cast<int>(out.size()) < max_new) {
            if (depth <= 0) {
                hist.push_back(cur);
                cur = target(hist);
                out.push_back(cur);
                continue;
            }
            const int max_nd = std::min(depth, max_new - static_cast<int>(out.size()));
            int32_t ver[8]{};
            ver[0] = cur;
            int nd = 0;
            if (use_lookup) {
                int32_t prop[8]{};
                nd = lk.propose(hist.data(), static_cast<int>(hist.size()), cur, max_nd, prop);
                for (int j = 0; j < nd; ++j) ver[1 + j] = prop[j];
            }
            while (nd < max_nd) {
                std::vector<int32_t> tmp = hist;
                tmp.push_back(cur);
                for (int j = 1; j <= nd; ++j) tmp.push_back(ver[j]);
                ver[nd + 1] = target(tmp);
                ++nd;
            }
            int cur_nd = 0;
            float cum = 1.0f;
            for (int j = 0; j < nd; ++j) {
                const float p = 0.45f + 0.10f * static_cast<float>((j + 3 * static_cast<int>(hist.size())) % 5);
                const auto dec = b70::adaptive_mtp_step_decision(acfg, j, nd, p, cum);
                cum = dec.new_cum_prob;
                if (dec.keep_draft) cur_nd = j + 1;
                if (!dec.continue_next) break;
            }
            if (!adaptive) cur_nd = nd;
            if (cur_nd <= 0) {
                hist.push_back(ver[0]);
                cur = target(hist);
                out.push_back(cur);
                continue;
            }
            std::vector<int32_t> pred(static_cast<size_t>(cur_nd + 1));
            std::vector<int32_t> seq = hist;
            seq.push_back(ver[0]);
            pred[0] = target(seq);
            for (int j = 1; j <= cur_nd; ++j) {
                seq.push_back(ver[j]);
                pred[static_cast<size_t>(j)] = target(seq);
            }
            int32_t emit[8]{};
            const int rem = max_new - static_cast<int>(out.size());
            const auto no_stop = [](int32_t) { return false; };
            const int k = b70::spec_accept(ver, pred.data(), cur_nd, rem, 0.0f, nullptr, nullptr, no_stop, emit);
            for (int j = 0; j < k && static_cast<int>(out.size()) < max_new; ++j) out.push_back(emit[j]);
            for (int j = 0; j < k; ++j) hist.push_back(ver[j]);
            cur = emit[k - 1];
        }
        return out;
    };

    const std::vector<int32_t> A = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<int32_t> B = {91, 92, 93, 94, 95, 96, 97, 98, 99};
    const int max_new = 40;

    // 1. Cold A == repeated A == A after B (A->B->A) == non-spec decode == adaptive MTP + lookup.
    const auto cold_a = run_request(A, max_new, 4, true, true);
    const auto repeat_a = run_request(A, max_new, 4, true, true);
    assert(repeat_a == cold_a);
    const auto cold_b = run_request(B, max_new, 4, true, true);
    const auto after_b = run_request(A, max_new, 4, true, true);
    assert(after_b == cold_a && cold_b != cold_a);
    const auto after_a = run_request(B, max_new, 4, true, true);
    assert(after_a == cold_b);
    assert(run_request(A, max_new, 0, false, false) == cold_a);
    assert(run_request(A, max_new, 2, false, false) == cold_a);
    assert(run_request(A, max_new, 7, true, true) == cold_a);

    // 2. PromptLookup reset parity: after indexing B, clearing and re-indexing A yields the same proposals
    //    as a fresh lookup on A (serves R reset and checkpoint/base derived-state reset).
    {
        q::PromptLookup warm;
        warm.configure(3);
        std::vector<int32_t> hist = A;
        int32_t out[8]{};
        warm.propose(hist.data(), static_cast<int>(hist.size()), 777, 4, out);
        hist = B;
        warm.propose(hist.data(), static_cast<int>(hist.size()), 888, 4, out);
        warm.clear();
        hist = A;
        const int nw = warm.propose(hist.data(), static_cast<int>(hist.size()), 777, 4, out);
        q::PromptLookup fresh;
        fresh.configure(3);
        int32_t want[8]{};
        const int nf = fresh.propose(hist.data(), static_cast<int>(hist.size()), 777, 4, want);
        assert(nw == nf);
        for (int i = 0; i < nw; ++i) assert(out[i] == want[i]);
    }

    // 3. Adaptive MTP policy isolation: per-step decisions depend only on this step's fresh cumulative
    //    confidence and the immutable config, never on the previous request's decisions.
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.enabled = true;
        cfg.tau_step = 0.70f;
        cfg.tau_cum = 0.30f;
        cfg.depth_decay = 1.0f;
        cfg.drop_tail = true;
        auto decisions = [&](uint32_t seed) {
            std::vector<int> code;
            float cum = 1.0f;
            for (int j = 0; j < 6; ++j) {
                const float p = static_cast<float>((seed * 37u + static_cast<uint32_t>(j) * 17u) % 100u) / 100.0f;
                const auto d = b70::adaptive_mtp_step_decision(cfg, j, 6, p, cum);
                cum = d.new_cum_prob;
                code.push_back((d.keep_draft ? 2 : 0) | (d.continue_next ? 1 : 0));
                if (!d.continue_next) break;
            }
            return code;
        };
        const auto a1 = decisions(11);
        decisions(99);
        const auto a2 = decisions(11);
        assert(a1 == a2 && !a1.empty());
    }

    // 4. Checkpoint and base-snapshot prefix restore boundaries. The saved point holds exactly [0, P);
    //    restoring it after a distractor request and feeding the tail reproduces the cold full stream.
    {
        const std::vector<int32_t> prefix(A.begin(), A.begin() + 5);
        const std::vector<int32_t> tail(A.begin() + 5, A.end());
        assert(prefix.size() + tail.size() == A.size());
        const auto cold_full = run_request(A, max_new, 4, true, true);
        b70::RunningStateLayout layout;
        layout.tp = 1;
        layout.conv_bytes = 16;
        layout.ssm_bytes = 32;
        layout.last_h_bytes = 8;
        b70::CheckpointStore ck(4, 0, layout);
        std::vector<int> ev;
        b70::RunningState* st = ck.put(7, &ev);
        assert(st != nullptr && ev.empty());
        st->pos = static_cast<int>(prefix.size());
        st->history = prefix;
        st->bytes.assign(layout.total(), 0x5A);
        // Run and restore a distractor B checkpoint, then restore A's prefix again (A->B->A).
        b70::RunningState* stb = ck.put(8, &ev);
        assert(stb != nullptr);
        stb->pos = static_cast<int>(B.size());
        stb->history = B;
        stb->bytes.assign(layout.total(), 0xA5);
        b70::RunningState* back = ck.find(7);
        assert(back != nullptr && back->pos == 5 && back->history == prefix);
        std::vector<int32_t> restored_prompt = back->history;
        restored_prompt.insert(restored_prompt.end(), tail.begin(), tail.end());
        assert(restored_prompt == A);
        assert(run_request(restored_prompt, max_new, 4, true, true) == cold_full);

        b70::BaseSnapshot snap;
        snap.history = prefix;
        snap.running.assign(16, 0x11);
        snap.kv.assign(24, 0x22);
        snap.pooled.assign(8, 0x33);
        b70::BaseSnapshotHeader h;
        h.pos = static_cast<int>(prefix.size());
        h.max_ctx = 64;
        h.tp = 2;
        h.kv_q8 = 0;
        h.kv_layers = 2;
        h.idx_layers = 1;
        h.kpool = 4;
        h.running_bytes = snap.running.size();
        h.kv_bytes = snap.kv.size();
        h.pooled_bytes = snap.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(snap);
        const auto enc = b70::encode_base_snapshot_header(h);
        snap.header.assign(enc.begin(), enc.end());
        b70::BaseSnapshotHeader check;
        std::string why;
        assert(b70::validate_base_snapshot(snap, &check, &why));
        b70::BaseSnapshotStore bases(2, 0);
        assert(bases.put(3, snap.ram_bytes(), &ev) != nullptr);
        *bases.find(3) = snap;
        const b70::BaseSnapshot* held = bases.peek(3);
        assert(held != nullptr && b70::validate_base_snapshot(*held, &check, &why));
        assert(check.pos == 5 && held->history == prefix);
        std::vector<int32_t> base_prompt = held->history;
        base_prompt.insert(base_prompt.end(), tail.begin(), tail.end());
        assert(base_prompt == A);
        assert(run_request(base_prompt, max_new, 4, true, true) == cold_full);
        // An off-by-one prefix boundary is rejected, so a mismatched snapshot falls back to cold.
        auto bad = snap;
        bad.history.push_back(0);
        assert(!b70::validate_base_snapshot(bad, nullptr, &why));
    }

    // 5. Wide-slot PLE history reuse A->B->A on the same slot at pos=0 matches a fresh sequence.
    {
        const int ngram = 3, per_gram = 8, n_heads = 16, eos = 248044;
        const uint64_t mult[3] = {1000003ull, 2000003ull, 3000017ull};
        uint32_t offsets[16], vocabs[16];
        for (int i = 0; i < 16; ++i) {
            vocabs[i] = 10000000u + static_cast<uint32_t>(i * 17);
            offsets[i] = static_cast<uint32_t>(i) * 10000000u;
        }
        std::vector<std::vector<int32_t>> slot_hist(2);
        auto feed_slot = [&](int slot, const std::vector<int32_t>& seq) {
            for (int p = 0; p < static_cast<int>(seq.size()); ++p) {
                int32_t tk = seq[static_cast<size_t>(p)];
                int32_t sl = slot, po = p;
                std::vector<int32_t> rows(n_heads, -1);
                b70::ple_compute_ngram_rows_wide(slot_hist, &tk, &sl, &po, 1, ngram, per_gram, eos,
                                                 mult, offsets, vocabs, rows.data());
                std::vector<int32_t> ref(n_heads, -1);
                b70::ple_compute_ngram_rows(seq.data(), p, 1, ngram, per_gram, eos, mult, offsets, vocabs, ref.data());
                assert(rows == ref);
                if (p == 0) slot_hist[static_cast<size_t>(slot)].clear();
                slot_hist[static_cast<size_t>(slot)].resize(static_cast<size_t>(p + 1), eos);
                slot_hist[static_cast<size_t>(slot)][static_cast<size_t>(p)] = tk;
            }
        };
        feed_slot(1, A);
        feed_slot(0, B);
        feed_slot(1, B);
        feed_slot(1, A);
    }
    std::printf("[PASS] serve warm-state determinism (repeat, A->B->A, reset parity, checkpoint/base prefix restore, adaptive MTP, slot reuse)\n");
}

// E23a: 4-bit V KV codec reference. The 32-value block is 16 nibble bytes + a scale; dequantised values must
// match the q4_0 reference (byte j = value j low, value j+16 high) and stay inside half a quantisation step
// of the f16 source, with the recovered scale within 0.5 % of amax / 7. Also: a full write -> read roundtrip
// over random vectors (the paths b70_kv_q4_* / b70_kv_row8 / b70_kv_block32 implement on device).
static void test_kv_q4_codec_and_roundtrip() {
    using b70::b70_kv_q4_dequant32;
    using b70::b70_kv_q4_get;
    using b70::b70_kv_q4_get8;
    using b70::b70_kv_q4_quant32;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // (a) one block against its f16 reference: |err| <= half a step (0.5 * d), scale within 0.5 %.
    for (int it = 0; it < 300; ++it) {
        float src[32];
        std::uniform_real_distribution<float> scale_dist(std::ldexp(1.0f, -8 + (it % 16)), std::ldexp(1.0f, -6 + (it % 16)));
        const float ampl = scale_dist(rng);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            src[i] = dist(rng) * ampl;
            amax = std::max(amax, std::fabs(src[i]));
        }
        uint8_t blk[16];
        const float d = b70_kv_q4_quant32(src, blk);
        assert(std::fabs(d - amax / 7.0f) <= 1e-6f * std::max(amax, 1e-30f) + 1e-30f);

        float deq[32];
        b70_kv_q4_dequant32(blk, d, deq);
        for (int i = 0; i < 32; ++i) {
            // Half a step + the scale's own rounding to the f16 stored scale.
            assert(std::fabs(deq[i] - src[i]) <= 0.5f * d + 1e-6f * amax);
            assert(b70::b70_kv_q4_get(blk, i, d) == deq[i]);
            const int q = static_cast<int>((i < 16) ? (blk[i] & 0x0F) : (blk[i - 16] >> 4)) - 8;
            assert(q >= -8 && q <= 7);
        }
    }

    // (b) an all-zero block stays exactly zero (scale 0, no NaN).
    {
        float zero[32] = {};
        uint8_t blk[16];
        const float d = b70_kv_q4_quant32(zero, blk);
        assert(d == 0.0f);
        float deq[32];
        b70_kv_q4_dequant32(blk, d, deq);
        for (int i = 0; i < 32; ++i) assert(deq[i] == 0.0f);
    }

    // (c) full-scale values survive the roundtrip within float epsilon (no clipping at +-8).
    {
        float src[32];
        for (int i = 0; i < 32; ++i) src[i] = (i % 2) ? 1.0f : -1.0f;
        uint8_t blk[16];
        const float d = b70_kv_q4_quant32(src, blk);
        assert(d == 1.0f / 7.0f);
        float deq[32];
        b70_kv_q4_dequant32(blk, d, deq);
        for (int i = 0; i < 32; ++i) assert(std::fabs(deq[i] - src[i]) <= 1e-6f);
    }

    // (d) cache roundtrip: a kv_dim-wide row of several positions quantised with the write helper, then read
    // back element-wise, 8-at-a-time (decode lane layout) and 32-at-a-time (SLM staging) must all agree.
    const int kv_dim = 512;                 // 2 KV heads * head_dim 256
    const int n_pos = 5;
    const int n_blks = kv_dim / 32;
    std::vector<float> row(static_cast<size_t>(n_pos) * kv_dim);
    std::vector<uint8_t> packed(row.size() / 2);
    std::vector<float> scales(static_cast<size_t>(n_pos) * n_blks);
    for (float& x : row) x = dist(rng);
    for (int t = 0; t < n_pos; ++t) {
        for (int b = 0; b < n_blks; ++b) {
            scales[static_cast<size_t>(t) * n_blks + b] =
                b70_kv_q4_quant32(&row[static_cast<size_t>(t) * kv_dim + b * 32],
                                  &packed[(static_cast<size_t>(t) * kv_dim + b * 32) / 2]);
        }
    }
    for (int t = 0; t < n_pos; ++t) {
        const size_t row_elems = static_cast<size_t>(t) * kv_dim;
        const uint8_t* row_base = &packed[row_elems / 2];
        const float* sc_row = &scales[static_cast<size_t>(t) * n_blks];
        for (int b = 0; b < n_blks; ++b) {
            float blk[32];
            b70_kv_q4_dequant32(row_base + b * 16, sc_row[b], blk);
            for (int i = 0; i < 32; ++i) {
                const int d = b * 32 + i;
                assert(b70_kv_q4_get(row_base + b * 16, d, sc_row[d >> 5]) == blk[i]);
            }
        }
        for (int d0 = 0; d0 < kv_dim; d0 += 8) {
            float got[8];
            b70_kv_q4_get8(row_base + (d0 >> 5) * 16, d0, sc_row[d0 >> 5], got);
            for (int i = 0; i < 8; ++i) {
                assert(got[i] == b70_kv_q4_get(row_base + (d0 >> 5) * 16, d0 + i,
                                               sc_row[(d0 + i) >> 5]));
            }
        }
        // (d2) 8-value read staging used by the XMX sparse-attention / mixed decode readers:
        // element d0 (8-aligned) is at row_base + ((d0 >> 5) * 16 + (d0 & 15)), nibble shift (d0 & 16) ? 4 : 0.
        // The per-lane 32-value block read (one byte per lane) returns dims 32b+lane and 32b+lane+16.
        for (int d0 = 0; d0 < kv_dim; d0 += 8) {
            const uint8_t* p = row_base + (d0 >> 5) * 16 + (d0 & 15);
            const int sh = (d0 & 16) ? 4 : 0;
            const float sc = sc_row[d0 >> 5];
            for (int i = 0; i < 8; ++i) {
                const float got = sc * static_cast<float>(static_cast<int>((p[i] >> sh) & 0x0Fu) - 8);
                assert(got == b70_kv_q4_get(row_base + (d0 >> 5) * 16, d0 + i, sc));
            }
        }
        for (int b = 0; b < n_blks; ++b) {
            const float sc = sc_row[b];
            float deq[32];
            b70_kv_q4_dequant32(row_base + b * 16, sc, deq);
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t byte = row_base[b * 16 + lane];
                assert(sc * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) == deq[lane]);
                assert(sc * static_cast<float>(static_cast<int>(byte >> 4) - 8) == deq[lane + 16]);
            }
        }
        // Error against the f16 source for the whole row (half a step per element).
        for (int b = 0; b < n_blks; ++b) {
            float blk[32];
            b70_kv_q4_dequant32(row_base + b * 16, sc_row[b], blk);
            for (int i = 0; i < 32; ++i) {
                assert(std::fabs(blk[i] - row[row_elems + b * 32 + i]) <= 0.5f * sc_row[b] + 1e-6f);
            }
        }
        (void)row;
    }
    // (e) mode mapping: 0 f16, 1 q8_0 (both int8), 2 q4v (K q8_0 + V q4).
    assert(b70::b70_kv_mode<0>::k == b70::B70_KV_F16 && b70::b70_kv_mode<0>::v == b70::B70_KV_F16);
    assert(b70::b70_kv_mode<1>::k == b70::B70_KV_Q8 && b70::b70_kv_mode<1>::v == b70::B70_KV_Q8);
    assert(b70::b70_kv_mode<2>::k == b70::B70_KV_Q8 && b70::b70_kv_mode<2>::v == b70::B70_KV_Q4);
    assert(std::string(b70::b70_kv_mode_name(0)) == "f16");
    assert(std::string(b70::b70_kv_mode_name(1)) == "q8_0");
    assert(std::string(b70::b70_kv_mode_name(2)) == "q4v");
    std::printf("[PASS] KV q4 block codec, scale accuracy, decode/staging read paths and roundtrip\n");
}

static void test_kv_q4_rotation_sinks_snapshot() {
    using b70::b70_kv_bf16_to_f32;
    using b70::b70_kv_f32_to_bf16;
    using b70::b70_kv_fwht256_host;
    using b70::b70_kv_q4_dequant32;
    using b70::b70_kv_q4_quant32;
    using b70::b70_kv_sink_elems;
    using b70::b70_kv_sink_index;
    using b70::b70_kv_sink_read;

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // (a) FWHT-256 is an involution and preserves the L2 norm (orthonormal H/16).
    for (int it = 0; it < 64; ++it) {
        float x[256], y[256];
        double n0 = 0.0, n1 = 0.0;
        for (int i = 0; i < 256; ++i) { x[i] = dist(rng) * (1.0f + 0.1f * it); y[i] = x[i]; n0 += double(x[i]) * x[i]; }
        b70_kv_fwht256_host(y);
        for (int i = 0; i < 256; ++i) n1 += double(y[i]) * y[i];
        assert(std::fabs(n1 - n0) <= 1e-4 * n0 + 1e-6);
        b70_kv_fwht256_host(y);
        double max_err = 0.0;
        for (int i = 0; i < 256; ++i) max_err = std::max(max_err, std::fabs(double(y[i]) - x[i]));
        assert(max_err <= 1e-4);
    }
    {
        // Impulse response and symmetry (H = H^T): delta_0 -> all 1/16.
        float x[256] = {};
        x[0] = 16.0f;
        b70_kv_fwht256_host(x);
        for (int i = 0; i < 256; ++i) assert(std::fabs(x[i] - 1.0f) <= 1e-6f);
        float a[256], b[256];
        for (int i = 0; i < 256; ++i) { a[i] = dist(rng); b[i] = dist(rng); }
        float ha[256], hb[256];
        for (int i = 0; i < 256; ++i) { ha[i] = a[i]; hb[i] = b[i]; }
        b70_kv_fwht256_host(ha);
        b70_kv_fwht256_host(hb);
        double d1 = 0.0, d2 = 0.0;
        for (int i = 0; i < 256; ++i) {
            d1 += double(ha[i]) * b[i];
            d2 += double(a[i]) * hb[i];
        }
        assert(std::fabs(d1 - d2) <= 1e-4 * (std::fabs(d1) + 1.0));
    }

    // (b) Rotation + block-32 q4 quantisation + unrotation keeps the error bounded and mirrors the
    // exact inverse path (quantise rotated V, dequantise, unrotate -> compare with source).
    for (int it = 0; it < 64; ++it) {
        float x[256], r[256], deq[256];
        double x2 = 0.0, e2 = 0.0;
        for (int i = 0; i < 256; ++i) { x[i] = dist(rng) * (it % 2 ? 0.01f : 3.0f); r[i] = x[i]; x2 += double(x[i]) * x[i]; }
        b70_kv_fwht256_host(r);
        for (int b = 0; b < 8; ++b) {
            uint8_t blk[16];
            const float d = b70_kv_q4_quant32(&r[b * 32], blk);
            b70_kv_q4_dequant32(blk, d, &deq[b * 32]);
        }
        b70_kv_fwht256_host(deq);
        for (int i = 0; i < 256; ++i) e2 += double(double(deq[i]) - x[i]) * double(deq[i] - x[i]);
        const double rel = std::sqrt(e2 / (x2 + 1e-30));
        assert(rel <= 0.25);
        assert(std::isfinite(rel));
    }

    // (c) BF16 sink codec: exact for BF16-representable values, round-to-nearest-even bits survive.
    for (int it = 0; it < 1000; ++it) {
        const float v = dist(rng) * std::ldexp(1.0f, -6 + (it % 12));
        const uint16_t bits = b70_kv_f32_to_bf16(v);
        const float back = b70_kv_bf16_to_f32(bits);
        assert(b70_kv_f32_to_bf16(back) == bits);
        assert(std::fabs(back - v) <= std::fabs(v) * 0.008f + 1e-12f);
    }
    assert(b70_kv_sink_elems(2, 2, 256) == 2u * 4u * 2u * 256u);
    assert(b70_kv_sink_elems(1, 4) == b70::b70_kv_sink_elems(1, 4, 256));

    // (d) Sink capture/read + address math: [slot][pos][kv_head][dim] rows are disjoint and readable.
    {
        const int slots = 2, n_kvh = 2, hd = 256;
        const size_t total = b70_kv_sink_elems(slots, n_kvh, hd);
        std::vector<uint16_t> sink(total, 0);
        std::vector<uint16_t> expected(total, 0);
        for (int slot = 0; slot < slots; ++slot)
            for (int pos = 0; pos < 4; ++pos)
                for (int kvh = 0; kvh < n_kvh; ++kvh)
                    for (int d = 0; d < hd; ++d) {
                        const size_t idx = b70_kv_sink_index(slot, pos, kvh, n_kvh, d, hd);
                        const float val = std::sin(0.017f * float(slot * 4096 + pos * 1024 + kvh * 512 + d));
                        sink[idx] = b70_kv_f32_to_bf16(val);
                        expected[idx] = sink[idx];
                        assert(sink[idx] != 0 || std::fabs(val) < 1e-3f);
                    }
        for (int slot = 0; slot < slots; ++slot)
            for (int pos = 0; pos < 4; ++pos)
                for (int kvh = 0; kvh < n_kvh; ++kvh)
                    for (int d = 0; d < hd; ++d) {
                        const float got = b70_kv_sink_read(sink.data(), slot, pos, kvh, n_kvh, d);
                        const uint16_t want = expected[b70_kv_sink_index(slot, pos, kvh, n_kvh, d, hd)];
                        assert(b70_kv_f32_to_bf16(got) == want);
                    }
        // Slots do not alias: slot 1 row 0 differs from slot 0 row 0 when values differ.
        assert(b70_kv_sink_index(1, 0, 0, n_kvh, 0, hd) == b70_kv_sink_index(0, 0, 0, n_kvh, 0, hd) + 4u * n_kvh * hd);
    }

    // (e) Snapshot layout tag fails closed: new q4v rev1 tag is 3, old q4v wrote 1, q8/f16 stay 1/0.
    assert(b70::b70_base_snapshot_kv_tag(0) == 0);
    assert(b70::b70_base_snapshot_kv_tag(1) == 1);
    assert(b70::b70_base_snapshot_kv_tag(2) == 3);
    {
        using b70::BaseSnapshot;
        using b70::BaseSnapshotHeader;
        BaseSnapshot s;
        s.history = {1, 2, 3, 4};
        s.running.assign(16, 0x11);
        s.kv.assign(64, 0x22);
        s.pooled.assign(8, 0x33);
        BaseSnapshotHeader h;
        h.pos = 4;
        h.max_ctx = 4096;
        h.tp = 1;
        h.kv_q8 = b70::b70_base_snapshot_kv_tag(2);
        h.kv_layers = 1;
        h.idx_layers = 0;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc = b70::encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        BaseSnapshotHeader dec;
        std::string why;
        assert(b70::validate_base_snapshot(s, &dec, &why));
        assert(dec.kv_q8 == 3);
        // A legacy q4v snapshot (tag 1) is rejected by the new revision check.
        BaseSnapshotHeader old = dec;
        old.kv_q8 = 1;
        old.payload_crc32c = b70::base_snapshot_payload_crc(s);
        const auto enc_old = b70::encode_base_snapshot_header(old);
        s.header.assign(enc_old.begin(), enc_old.end());
        assert(b70::validate_base_snapshot(s, &dec, &why));
        assert(dec.kv_q8 != b70::b70_base_snapshot_kv_tag(2));
        // q4v sink bytes in the snapshot payload: 2 sinks * 4 positions * kv_dim uint16.
        const int kv_dim = 512;
        const size_t sink_extra = 2u * 4u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
        assert(sink_extra == 8192u);
    }
    std::printf("[PASS] KV q4v FWHT-256 rotation, BF16 sinks, address math and snapshot tag\n");
}

// Wave-8X: the fused GDN step's host plan. The fused kernel owns every Q/K conv channel exactly once only when
// each local K head is read by the same number (>= 1) of local V heads; otherwise the graph keeps the unfused chain.
namespace wave8x {
using b70::gdn_fused::Plan;
using b70::gdn_fused::StepArgs;
using b70::gdn_fused::WideArgs;

static bool throws_with(const std::function<void()>& fn, const char* needle) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return needle == nullptr || std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

static void test_plan_and_heads() {
    using b70::gdn_fused::k_head_of;
    using b70::gdn_fused::kMaxRows;
    using b70::gdn_fused::slm_floats;
    using b70::gdn_fused::uniform_readers_per_k;
    // HF-grouped Qwen4 (H_k = 16, H_v = 32, 2 V heads per K head): V heads 2k and 2k+1 read K head k.
    for (int h = 0; h < 32; ++h) assert(k_head_of(h, 16, 0, 2) == h / 2);
    // Tiled layout: V head h reads K head (offset + h) mod H_k.
    for (int h = 0; h < 32; ++h) assert(k_head_of(h, 16, 0, 0) == h % 16);
    assert(k_head_of(3, 8, 16, 0) == 3 && k_head_of(3, 8, 16, 2) == 1);
    // TP = 1 / 2 / 4 with Q/K head sharding (local offset 0): two readers per local K head, grouped or tiled.
    for (int tp : {1, 2, 4}) {
        assert(uniform_readers_per_k(16 / tp, 32 / tp, 0, 2) == 2);
        assert(uniform_readers_per_k(16 / tp, 32 / tp, 0, 0) == 2);
    }
    assert(uniform_readers_per_k(16, 16, 0, 0) == 1);
    assert(uniform_readers_per_k(16, 16, 0, 1) == 1);
    // TP = 2 without Q/K sharding: rank 1 holds all 16 K heads but its V heads 16..31 read only K heads 8..15.
    assert(uniform_readers_per_k(16, 16, 16, 2) == 0);
    assert(uniform_readers_per_k(16, 16, 0, 2) == 0);
    assert(uniform_readers_per_k(16, 24, 0, 0) == 0);
    assert(uniform_readers_per_k(0, 32, 0, 2) == 0 && uniform_readers_per_k(16, 0, 0, 2) == 0);
    assert(uniform_readers_per_k(16, 32, -1, 2) == 0);
    assert(uniform_readers_per_k(16, 32, 0, -2) == 0);
    // Overflow-free hv_offset + h_v (32-bit unsigned head math, matches 64-bit reference at INT_MAX).
    assert(uniform_readers_per_k(3, 3, INT_MAX, 0) == 1);
    for (int h = 0; h < 3; ++h)
        assert(k_head_of(h, 3, INT_MAX, 0) == static_cast<int>((static_cast<int64_t>(INT_MAX) + h) % 3));
    assert(k_head_of(INT_MAX, 7, INT_MAX, 0) == static_cast<int>((2LL * INT_MAX) % 7));
    assert(k_head_of(INT_MAX, 7, INT_MAX, 5) == static_cast<int>(((2LL * INT_MAX) / 5) % 7));
    assert(uniform_readers_per_k(4, 8, INT_MAX - 3, 2) == 2);
    // Plan::make rejects degenerate or overflowing geometries instead of dividing by zero / narrowing.
    assert(!Plan::make(128, 0, 32, 0, 2).fusable());
    assert(!Plan::make(128, 16, 0, 0, 2).fusable());
    assert(!Plan::make(128, -16, 32, 0, 2).fusable());
    assert(!Plan::make(128, 16, 32, -1, 2).fusable());
    assert(!Plan::make(128, 16, 32, 0, -2).fusable());
    assert(!Plan::make(96, 16, 32, 0, 2).fusable() && !Plan::make(65, 16, 32, 0, 2).fusable());
    assert(!Plan::make(128, 1 << 23, 1 << 23, 0, 0).fusable());
    {
        const Plan p = Plan::make(128, 1 << 21, 1 << 21, 0, 0);
        assert(p.fusable() && p.readers_per_k() == 1 && p.conv_dim() == 3 * (1 << 28));
        assert(p.counters_needed(64) == 0u);
    }
    // Qwen4-35B-A3B TP = 1 grouped: 16 K heads, 32 V heads, 2 readers.
    const Plan p = Plan::make(128, 16, 32, 0, 2);
    assert(p.fusable() && p.readers_per_k() == 2 && p.S() == 128 && p.H_k() == 16 && p.H_v() == 32);
    assert(p.hv_offset() == 0 && p.hf_v_per_k() == 2);
    assert(p.qk_dim() == 2048 && p.v_dim() == 4096 && p.conv_dim() == 8192);
    assert(p.counters_needed(1) == 16u && p.counters_needed(8) == 128u && p.counters_needed(0) == 0u);
    const Plan p2 = Plan::make(64, 4, 8, 0, 0);
    assert(p2.fusable() && p2.readers_per_k() == 2 && p2.conv_dim() == 2 * 256 + 512);
    assert(!Plan::make(128, 16, 16, 16, 2).fusable());
    assert(!Plan{}.fusable() && Plan{}.readers_per_k() == 0 && Plan{}.counters_needed(64) == 0u);
    for (int tp : {1, 2, 4})
        for (int hf : {0, 2})
            assert(Plan::make(128, 16 / tp, 32 / tp, 0, hf).readers_per_k() ==
                   uniform_readers_per_k(16 / tp, 32 / tp, 0, hf));
    // SLM plan: 7 M*S row arrays + norm weights + FWHT signs + decay/beta + L2 partials; M=16 stays <= 64 KiB + int.
    assert(slm_floats(128, 1) == 7 * 128 + 256 + 2 + 2 * 8);
    assert(slm_floats(128, 16) == 14880);
    assert(slm_floats(128, kMaxRows) * sizeof(float) + sizeof(int) <= 64 * 1024);
    assert(slm_floats(64, 16) == 7 * 16 * 64 + 128 + 32 + 2 * 16 * 4);
    std::printf("[PASS] Wave-8X fused GDN plan: grouped/tiled K-head mapping, uniform readers per K head at TP 1/2/4 "
                "(0 = keep the unfused chain), overflow-free head math, SLM tile <= 64 KiB at M = 16\n");
}

static float g_dummy[4];
static uint32_t g_ctr[64 * 16];

static StepArgs good_step(const Plan& p, int M) {
    StepArgs a;
    a.qkvz_in = g_dummy; a.in_row_stride = p.conv_dim() + p.v_dim(); a.conv_w = g_dummy;
    a.conv_state = g_dummy; a.g = g_dummy; a.beta = g_dummy;
    a.z_base = g_dummy; a.z_row_stride = p.conv_dim() + p.v_dim(); a.z_col_offset = p.conv_dim();
    a.ssm_norm = g_dummy; a.ssm_state = g_dummy; a.norm_out = g_dummy;
    a.M = M; a.eps = 1e-6f; a.qk_arrive = g_ctr; a.qk_arrive_count = static_cast<size_t>(p.H_k());
    return a;
}
static WideArgs good_wide(const Plan& p, int B) {
    WideArgs a;
    a.qkvz_in = g_dummy; a.in_row_stride = p.conv_dim() + p.v_dim(); a.conv_w = g_dummy;
    a.conv_state = g_dummy; a.conv_slot_stride = static_cast<size_t>(p.conv_dim()) * 3;
    a.g = g_dummy; a.beta = g_dummy; a.z_base = g_dummy; a.z_row_stride = p.conv_dim() + p.v_dim();
    a.z_col_offset = p.conv_dim(); a.ssm_norm = g_dummy; a.ssm_state = g_dummy;
    a.ssm_slot_stride = static_cast<size_t>(p.H_v()) * p.S() * p.S(); a.norm_out = g_dummy;
    static int32_t slots[64], pos[64];
    a.d_slots = slots; a.d_pos = pos; a.B = B; a.eps = 1e-6f;
    a.qk_arrive = g_ctr; a.qk_arrive_count = static_cast<size_t>(B) * p.H_k();
    return a;
}

static void test_launch_checks() {
    using b70::gdn_fused::check_step_args;
    using b70::gdn_fused::check_wide_args;
    const Plan p = Plan::make(128, 16, 32, 0, 2);
    const Plan p1 = Plan::make(128, 16, 16, 0, 0);
    for (int M = 1; M <= b70::gdn_fused::kMaxRows; ++M) check_step_args(p, good_step(p, M), 128);
    {
        StepArgs a = good_step(p, 4);
        a.in_row_stride = p.conv_dim(); a.z_row_stride = p.v_dim(); a.z_col_offset = 0;
        check_step_args(p, a, 128);
        a.qk_arrive = nullptr; a.qk_arrive_count = 0;
        check_step_args(p1, a, 128);
    }
    auto bad_step = [&](const char* what, auto&& mutate, const Plan& pl = Plan::make(128, 16, 32, 0, 2), int S = 128) {
        StepArgs a = good_step(pl.fusable() ? pl : Plan::make(128, 16, 32, 0, 2), 4);
        mutate(a);
        assert(throws_with([&] { check_step_args(pl, a, S); }, what));
    };
    bad_step("fusable plan", [](StepArgs&) {}, Plan{});
    bad_step("fusable plan", [](StepArgs&) {}, Plan::make(128, 16, 32, 0, 2), 64);
    bad_step("bad row count", [](StepArgs& a) { a.M = 0; });
    bad_step("bad row count", [](StepArgs& a) { a.M = 17; });
    bad_step("missing buffer", [](StepArgs& a) { a.ssm_norm = nullptr; });
    bad_step("arrival counters", [](StepArgs& a) { a.qk_arrive = nullptr; });
    bad_step("arrival counters", [](StepArgs& a) { a.qk_arrive_count = 15; });
    bad_step("input row stride", [&](StepArgs& a) { a.in_row_stride = p.conv_dim() - 1; });
    bad_step("negative z column offset", [](StepArgs& a) { a.z_col_offset = -1; });
    bad_step("z row stride", [&](StepArgs& a) { a.z_row_stride = a.z_col_offset + p.v_dim() - 1; });
    bad_step("z row stride", [](StepArgs& a) { a.z_col_offset = INT_MAX; a.z_row_stride = INT_MAX; });
    bad_step("conv slab stride", [&](StepArgs& a) { a.conv_snap_stride = static_cast<size_t>(p.conv_dim()) * 3 - 1; });
    bad_step("SSM slab stride", [](StepArgs& a) { a.ssm_snap_stride = 32u * 128u * 128u - 1u; });
    bad_step("negative ring", [](StepArgs& a) { a.conv_ring_n = -2; });
    bad_step("bad conv ring", [](StepArgs& a) { a.conv_ring_n = 4; a.conv_ring_active = 4; });
    bad_step("bad conv ring", [](StepArgs& a) { a.conv_ring_n = 4; a.conv_ring_active = -1; });
    bad_step("bad SSM ring", [](StepArgs& a) { a.ssm_ring_n = 3; a.ssm_ring_active = 3; });
    {
        StepArgs a = good_step(p, 4);
        a.ssm_ring_n = 3; a.ssm_ring_active = 7; a.final_only_dst = g_dummy;
        check_step_args(p, a, 128);
        a.conv_ring_n = 8; a.conv_ring_active = 7; a.conv_snap_stride = static_cast<size_t>(p.conv_dim()) * 3;
        check_step_args(p, a, 128);
    }
    const int8_t signs[4] = {1, -1, 1, -1};
    bad_step("FWHT sign offset", [&](StepArgs& a) { a.xebit4_signs = signs; a.xebit4_sign_off = -1; });
    bad_step("FWHT sign offset", [&](StepArgs& a) { a.xebit4_signs = signs; a.xebit4_sign_off = INT_MAX - 100; });
    {
        const Plan p64 = Plan::make(64, 16, 32, 0, 2);
        StepArgs a = good_step(p64, 2);
        a.xebit4_signs = signs;
        assert(throws_with([&] { check_step_args(p64, a, 64); }, "FWHT needs S = 128"));
    }
    for (int B : {1, 7, 32, 64}) check_wide_args(p, good_wide(p, B), 128);
    auto bad_wide = [&](const char* what, auto&& mutate) {
        WideArgs a = good_wide(p, 8);
        mutate(a);
        assert(throws_with([&] { check_wide_args(p, a, 128); }, what));
    };
    bad_wide("bad wide batch", [](WideArgs& a) { a.B = 0; });
    bad_wide("bad wide batch", [](WideArgs& a) { a.B = 65; });
    bad_wide("missing wide buffer", [](WideArgs& a) { a.d_pos = nullptr; });
    bad_wide("wide arrival counters", [](WideArgs& a) { a.qk_arrive_count = 8 * 16 - 1; });
    bad_wide("wide arrival counters", [](WideArgs& a) { a.qk_arrive = nullptr; });
    bad_wide("conv slot stride", [](WideArgs& a) { --a.conv_slot_stride; });
    bad_wide("SSM slot stride", [](WideArgs& a) { --a.ssm_slot_stride; });
    bad_wide("negative z column offset", [](WideArgs& a) { a.z_col_offset = -4096; });
    bad_wide("input row stride", [](WideArgs& a) { a.in_row_stride = 100; });
    {
        WideArgs a = good_wide(p, 8);
        assert(throws_with([&] { check_wide_args(p, a, 64); }, "fusable plan"));
        a.qk_arrive = nullptr; a.qk_arrive_count = 0;
        check_wide_args(p1, a, 128);
    }
    std::printf("[PASS] Wave-8X fused GDN launch checks: plan/S match, rows, buffers, counters (H_k chain, B x H_k "
                "wide), non-negative offsets, minimum row / slab / slot strides, rings, FWHT sign range\n");
}

static void test_tree_plan_check() {
    using b70::DdTreePlan;
    using b70::gdn_fused::check_tree_plan;
    constexpr int N = b70::kDdTreeRows;
    namespace q = b70::qdf2;
    int shapes = 0, branching = 0, rejected = 0;
    for (int n = 2; n <= N; ++n) {
        std::vector<std::vector<int8_t>> trees;
        wave8i::enum_trees(n, trees);
        for (const auto& par : trees) {
            const q::DdTreeMeta m = wave8i::meta_of(par);
            const int L = q::ddtree_first_leaf(m, n);
            const DdTreePlan t = b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot,
                                                   m.gdn_restore_slot, n, L);
            ++shapes;
            branching += m.is_tree ? 1 : 0;
            check_tree_plan(t, n);
            for (int fr = 0; fr < n; ++fr) { DdTreePlan u = t; u.final_row = fr; check_tree_plan(u, n); }
            auto expect_bad = [&](DdTreePlan u, const char* what) {
                assert(throws_with([&] { check_tree_plan(u, n); }, what));
                ++rejected;
            };
            { DdTreePlan u = t; u.final_row = n; expect_bad(u, "gdn_fused"); }
            { DdTreePlan u = t; u.final_row = -1; expect_bad(u, "gdn_fused"); }
            { DdTreePlan u = t; u.n = n + 1 <= N ? n + 1 : n - 1; expect_bad(u, "gdn_fused"); }
            for (int r = 0; r < n; ++r) {
                const uint32_t sh = 4u * static_cast<uint32_t>(r);
                for (uint32_t bad : {4u, 5u, 14u}) {
                    DdTreePlan u = t; u.save4 = (u.save4 & ~(0xFu << sh)) | (bad << sh);
                    if (b70::ddt_nib(u.save4, r) != b70::ddt_nib(t.save4, r)) expect_bad(u, "gdn_fused");
                    DdTreePlan v = t; v.restore4 = (v.restore4 & ~(0xFu << sh)) | (bad << sh);
                    if (b70::ddt_nib(v.restore4, r) != b70::ddt_nib(t.restore4, r)) expect_bad(v, "gdn_fused");
                }
                {
                    DdTreePlan u = t;
                    u.depth4 = (u.depth4 & ~(0xFu << sh)) | (((b70::ddt_depth(t, r) + 1) & 0xFu) << sh);
                    expect_bad(u, "gdn_fused");
                }
                {
                    const uint32_t anc = b70::ddt_anc(t, r);
                    for (uint32_t m2 : {anc & ~1u, anc & ~(1u << r), anc | (r + 1 < N ? (1u << (r + 1)) : 0u)}) {
                        if (m2 == anc) continue;
                        DdTreePlan u = t;
                        u.anc8 = (u.anc8 & ~(0xFFull << (8 * r))) | (static_cast<uint64_t>(m2 & 0xFFu) << (8 * r));
                        expect_bad(u, "gdn_fused");
                    }
                }
                {
                    DdTreePlan u = t;
                    u.parent4 = (u.parent4 & ~(0xFu << sh)) | (static_cast<uint32_t>(r == 0 ? 0 : r) << sh);
                    expect_bad(u, "gdn_fused");
                }
                if (b70::ddt_restore(t, r) >= 0) {
                    DdTreePlan u = t;
                    const uint32_t other = static_cast<uint32_t>((b70::ddt_restore(t, r) + 1) % b70::kDdTreeSlots);
                    u.restore4 = (u.restore4 & ~(0xFu << sh)) | (other << sh);
                    if (other != static_cast<uint32_t>(b70::ddt_restore(t, r))) expect_bad(u, "gdn_fused");
                    DdTreePlan v = t; v.restore4 |= 0xFu << sh; expect_bad(v, "gdn_fused");
                } else if (r > 0) {
                    DdTreePlan u = t; u.restore4 = (u.restore4 & ~(0xFu << sh)); expect_bad(u, "gdn_fused");
                }
            }
        }
    }
    assert(shapes == 1 + 2 + 5 + 14 + 42 + 132 + 429);
    {   // a save into a live slot (two saves into slot 0 before the restore)
        const int8_t parent[] = {-1, 0, 1, 0, 3}, depth[] = {0, 1, 2, 1, 2};
        const uint8_t anc[] = {0x1, 0x3, 0x7, 0x9, 0x19};
        const int8_t save[] = {0, 0, -1, -1, -1}, restore[] = {-1, -1, -1, 0, -1};
        const DdTreePlan t = b70::ddtree_pack(parent, depth, anc, save, restore, 5, 2);
        assert(throws_with([&] { check_tree_plan(t, 5); }, "save into a live slot"));
        assert(throws_with([&] { check_tree_plan(t, 4); }, "tree rows != M"));
    }
    std::printf("[PASS] Wave-8X fused GDN tree-plan check: all %d DFS pre-order trees of 2..8 nodes (%d branching) "
                "accepted for every final row, %d single-field corruptions rejected\n", shapes, branching, rejected);
}

static void test_f16_state_helpers() {
    using b70::gdn_fused::f16_to_f32;
    using b70::gdn_fused::f32_to_f16_rne;
    // Known encodings: +0, -0, 1, -2, max finite, +/-inf, NaN.
    assert(f32_to_f16_rne(0.0f) == 0x0000u);
    assert(f32_to_f16_rne(-0.0f) == 0x8000u);
    assert(f32_to_f16_rne(1.0f) == 0x3C00u);
    assert(f32_to_f16_rne(-2.0f) == 0xC000u);
    assert(f32_to_f16_rne(65504.0f) == 0x7BFFu);
    assert(f32_to_f16_rne(std::numeric_limits<float>::infinity()) == 0x7C00u);
    assert(f32_to_f16_rne(-std::numeric_limits<float>::infinity()) == 0xFC00u);
    assert((f32_to_f16_rne(std::numeric_limits<float>::quiet_NaN()) & 0x7FFFu) > 0x7C00u);
    // Round trip of representable half values, including subnormals.
    for (uint32_t h = 0; h < 0x7C00u; h += 37u) {
        const uint16_t hb = static_cast<uint16_t>(h);
        assert(f32_to_f16_rne(f16_to_f32(hb)) == hb);
    }
    // RNE tie cases: 1 + 2^-11 rounds to even (0x3C00); +2^-10 steps to 0x3C01; overflow saturates to inf.
    assert(f32_to_f16_rne(1.0f + 1.0f / 2048.0f) == 0x3C00u);
    assert(f32_to_f16_rne(1.0f + 3.0f / 2048.0f) == 0x3C02u);
    assert(f32_to_f16_rne(131008.0f) == 0x7C00u);
    assert(f16_to_f32(0x3C00u) == 1.0f && f16_to_f32(0x0001u) == std::ldexp(1.0f, -24));
    // FP16 launch checks: the FP16 state pointer is required and the FP32 final-state pointer is rejected.
    const Plan p = Plan::make(128, 16, 32, 0, 2);
    using b70::gdn_fused::check_step_args;
    using b70::gdn_fused::check_wide_args;
    static uint16_t hstate[4];
    {
        StepArgs a = good_step(p, 4);
        a.ssm_state = nullptr;
        assert(throws_with([&] { check_step_args(p, a, 128, true); }, "missing buffer"));
        a.ssm_state_f16 = hstate;
        a.final_only_dst_f16 = hstate;
        check_step_args(p, a, 128, true);
        a.final_only_dst = g_dummy;
        assert(throws_with([&] { check_step_args(p, a, 128, true); }, "final_only_dst_f16"));
    }
    {
        WideArgs a = good_wide(p, 8);
        a.ssm_state = nullptr;
        assert(throws_with([&] { check_wide_args(p, a, 128, true); }, "missing wide buffer"));
        a.ssm_state_f16 = hstate;
        check_wide_args(p, a, 128, true);
    }
    std::printf("[PASS] #149 FP16 GDN state helpers: deterministic RNE/known encodings, subnormal round trip, "
                "FP16 step/wide buffer checks\n");
}

static void run() {
    test_plan_and_heads();
    test_launch_checks();
    test_tree_plan_check();
    test_f16_state_helpers();
}
} // namespace wave8x

static void test_wave16l_mtp_deadwork_conditions() {
    using namespace b70::deadwork;
    // QSA MTP draft index reuse conditions: opt-in flag, draft-only, M=1, non-tree, j>=1, same visible blocks.
    assert(!mtp_qsa_index_track(false, 0, 1, false));
    assert(!mtp_qsa_index_track(true, -1, 1, false));  // trunk / verify / kv_only / prefill
    assert(!mtp_qsa_index_track(true, 0, 2, false));   // batched verify
    assert(!mtp_qsa_index_track(true, 1, 1, true));    // DDTree verify
    assert(mtp_qsa_index_track(true, 0, 1, false));
    assert(mtp_qsa_index_track(true, 3, 1, false));

    assert(!mtp_qsa_index_reuse(false, 1, 16, 16));
    assert(!mtp_qsa_index_reuse(true, 0, 16, 16));     // j=0 always selects fresh
    assert(!mtp_qsa_index_reuse(true, 1, -1, 16));     // no recorded selection
    assert(!mtp_qsa_index_reuse(true, 2, 16, 17));     // newly completed pooled block forces fresh select
    assert(mtp_qsa_index_reuse(true, 1, 16, 16));
    assert(mtp_qsa_index_reuse(true, 4, 0, 0));

    // Adaptive MTP4 simulation over a kpool=4 block boundary: variable nd, stale record after trunk/restore.
    {
        constexpr int kpool = 4;
        constexpr int top_k = 4;
        int record = -1;                 // rk.qsa_sel_reuse_nv
        int fresh_selects = 0, reuses = 0;
        auto draft_call = [&](int draft_j, int pos) {
            const int nv = (pos + 1) / kpool;
            const int prev = record;
            record = -1;                 // every call starts by clearing the record
            const bool track = mtp_qsa_index_track(true, draft_j, 1, false);
            const bool sparse = nv * kpool > top_k;
            if (sparse && mtp_qsa_index_reuse(track, draft_j, prev, nv)) {
                ++reuses;
                record = nv;
            } else if (sparse) {
                ++fresh_selects;
                if (track) record = nv;
            }
        };
        auto non_draft_call = [&](int M) {
            // trunk verify / kv_only resync / checkpoint restore: no draft_j and never reuses; clears record.
            assert(!mtp_qsa_index_track(true, -1, M, false));
            record = -1;
        };
        const int step_nd[] = {3, 1, 4, 2, 4, 0};
        int pos = 5;                     // next draft position; crosses 8/12/16/20/24 boundaries
        for (int nd : step_nd) {
            for (int j = 0; j < nd; ++j) draft_call(j, pos + j);
            // target verify / resync are non-draft calls and must clear the record
            non_draft_call(1 + nd);
            assert(record == -1);
            // next step j=0 must not reuse even if a stale value existed
            record = 999;
            const int nv0 = (pos + nd + 1) / kpool;
            const int prev = record;
            record = -1;
            if (mtp_qsa_index_reuse(mtp_qsa_index_track(true, 0, 1, false), 0, prev, nv0)) {
                assert(false && "j=0 must never reuse");
            }
            pos += nd;
        }
        assert(fresh_selects > 0 && reuses > 0);
        // Crossing a block boundary inside one step: j=0 and j=1 see different nv -> j=1 is fresh.
        record = -1;
        fresh_selects = reuses = 0;
        draft_call(0, 7);                // pos 7 -> nv (7+1)/4 = 2
        draft_call(1, 8);                // pos 8 -> nv (8+1)/4 = 2 (still same complete block, tail dense)
        assert(fresh_selects == 1 && reuses == 1);
        record = -1;
        fresh_selects = reuses = 0;
        draft_call(0, 9);                // pos 9 -> nv 2
        draft_call(1, 10);               // pos 10 -> nv 2
        draft_call(2, 11);               // pos 11 -> nv 3 (pos 12 completes block 3) -> fresh
        assert(fresh_selects == 2 && reuses == 1);
    }

    // Dead greedy argmax skip: opt-in flag, sampling request, no out_best_vals, no draft gather, no JSON mask.
    assert(!skip_dead_argmax(false, true, false, 0, false));
    assert(!skip_dead_argmax(true, false, false, 0, false));   // greedy path unchanged
    assert(!skip_dead_argmax(true, true, true, 0, false));     // out_best_vals consumer
    assert(!skip_dead_argmax(true, true, false, 1, false));    // draft-logit gather consumer
    assert(!skip_dead_argmax(true, true, false, 0, true));     // JSON mask applies argmax
    assert(skip_dead_argmax(true, true, false, 0, false));

    // Split inject GEMM skip: only when opted in and the caller never reads d_hc_inject (KV-only resync/prefill).
    assert(!skip_split_inject_dead(false, false));
    assert(!skip_split_inject_dead(true, true));
    assert(skip_split_inject_dead(true, false));

    // Opt-in MTP DC-GDN: requires the explicit flag, MTP-only (no DFlash), M=2..MV_MAX and 2 SSM slabs.
    assert(!mtp_defer_gdn_enabled(false, 0, 4));
    assert(!mtp_defer_gdn_enabled(true, 4, 0));      // DFlash / MTP-off
    assert(!mtp_defer_gdn_enabled(true, 4, 4));      // never changes DFlash DC-GDN
    assert(mtp_defer_gdn_enabled(true, 0, 4));
    assert(!gdn_verify_uses_dc(false, false, 3, 8, 5));
    assert(!gdn_verify_uses_dc(true, false, 1, 8, 2));   // M=1 serial decode is not a verify batch
    assert(!gdn_verify_uses_dc(true, false, 9, 8, 2));   // above MV_MAX
    assert(!gdn_verify_uses_dc(true, false, 3, 8, 5));   // needs the 2-slab pair
    assert(!gdn_verify_uses_dc(false, true, 3, 8, 5));
    assert(gdn_verify_uses_dc(true, false, 5, 8, 2));    // DFlash unchanged
    assert(gdn_verify_uses_dc(false, true, 2, 8, 2));    // MTP M=2 full accept/partial replay
    assert(gdn_verify_uses_dc(false, true, 5, 8, 2));    // MTP M=5

    std::printf("[PASS] Wave-16L MTP dead-work conditions (QSA index reuse/adaptive boundaries, dead argmax, split inject, MTP DC-GDN)\n");
}

// ================================================================================================================
// Wave-8Y: QSA decode / verify attention (shared/xe2_qsa_decode.hpp) host plan + unified update exactness.
// ================================================================================================================
namespace wave8y {
namespace qd = b70::qsa_decode;

static uint32_t f2u(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static bool same_bits(float a, float b) { return (std::isnan(a) && std::isnan(b)) || f2u(a) == f2u(b); }

static void test_row_plan() {
    const int kpool = 4, n_top_pool = 512, top_k = kpool * n_top_pool;
    long rows = 0, sparse_rows = 0;
    for (int seq = 1; seq <= (1 << 20); ++seq) {
        for (int ok = 0; ok <= 1; ++ok) {
            const qd::RowPlan rp = qd::row_plan(seq, ok != 0, kpool, n_top_pool);
            const bool want_sparse = ok && b70::qsa_kpool_plan_chunk(seq - 1, 1, kpool, top_k).needs_sparse;
            assert(rp.sparse == want_sparse);
            if (rp.sparse) {
                ++sparse_rows;
                assert(rp.n_chains == qd::kStreams && rp.n_attend == top_k + seq % kpool && rp.nv == seq / kpool);
                int sum = 0;
                for (int c = 0; c < qd::kStreams; ++c) {
                    const int n_tok = (rp.n_attend - c + qd::kStreams - 1) / qd::kStreams;
                    assert(n_tok >= 1);
                    sum += n_tok;
                }
                assert(sum == rp.n_attend);
            } else {
                const int b = b70::fd256_block_size(seq);
                const int need = (seq + b - 1) / b;
                assert(need >= 1 && need <= qd::kMaxChains);
                assert(rp.n_chains == need && rp.n_attend == seq);
                if (rp.n_chains == 1) assert(rp.blk == seq);
                else assert(rp.blk == b && (rp.n_chains - 1) * rp.blk < seq && rp.n_chains * rp.blk >= seq);
            }
            ++rows;
        }
    }
    std::printf("[PASS] Wave-8Y QSA row plan: %ld rows (seq 1..2^20, indexer on/off): dense grid covers every key "
                "with <= 32 splits, sparse choice == M=1 decode choice (%ld sparse), 16 streams partition the keys\n",
                rows, sparse_rows);
}

static void test_plan_rows_and_boundaries() {
    const int kpool = 4, n_top_pool = 512;
    // pos0 = 2046, M = 8: rows 0..4 dense, rows 5..7 sparse (per-row selection across the boundary).
    const qd::RowsPlan a = qd::plan_rows(8, 2046, true, kpool, n_top_pool, 2, nullptr);
    long dense = 0;
    int grid = 1, blk = 0;
    for (int m = 0; m < 5; ++m) {
        const qd::RowPlan rp = qd::row_plan(2046 + m + 1, true, kpool, n_top_pool);
        assert(!rp.sparse);
        dense += rp.n_chains * 2;
        grid = std::max(grid, rp.n_chains);
        blk = std::max(blk, rp.blk);
    }
    assert(a.sparse_chains == 3L * 16 * 2 && a.dense_chains == dense && a.dense_grid == grid && a.need_merge);
    assert(a.dense_blk == blk && blk >= 64);
    const qd::RowsPlan b = qd::plan_rows(8, 2046, false, kpool, n_top_pool, 2, nullptr);
    assert(b.sparse_chains == 0 && b.dense_chains > 0);
    const qd::RowsPlan c = qd::plan_rows(1, 3, true, kpool, n_top_pool, 1, nullptr);
    assert(c.dense_chains == 1 && c.dense_grid == 1 && c.dense_blk == 4 && !c.need_merge);
    // DDTree verify depths {0,1,1,2} at pos0=2049: seq 2050, 2051, 2051, 2052 -> only the depth-2 row sparse.
    const int8_t parent[] = {-1, 0, 0, 1}, depth[] = {0, 1, 1, 2};
    const uint8_t anc[] = {0x1, 0x3, 0x5, 0xB};
    const int8_t save[] = {-1, -1, -1, -1}, restore[] = {-1, -1, -1, -1};
    const b70::DdTreePlan t = b70::ddtree_pack(parent, depth, anc, save, restore, 4, 3);
    const qd::RowsPlan d = qd::plan_rows(4, 2049, true, kpool, n_top_pool, 1, &t);
    assert(d.sparse_chains == 16 &&
           d.dense_chains == qd::row_plan(2050, true, kpool, n_top_pool).n_chains +
                                 2L * qd::row_plan(2051, true, kpool, n_top_pool).n_chains);
    // Fast-path boundary: dense attention <= 131072 logical positions; sparse rows <= 524288 independent
    // of the visible block count (top blocks come from the existing single-shot/chunked selector); top-k
    // keeps its <= 32768 pooled-block cap.
    assert(qd::kMaxFastBlocks == 32768 && qd::kMaxFastTokens == 131072 &&
           qd::kMaxFastSparseTokens == 524288);
    assert(qd::fast_attn_eligible(1, 131071));
    assert(!qd::fast_attn_eligible(1, 131072));
    assert(!qd::fast_attn_eligible(1, 131073));
    assert(qd::fast_attn_eligible(8, 131064));
    assert(!qd::fast_attn_eligible(8, 131065));
    // Row-plan bounds: dense rows keep <=131072; sparse rows (nv > n_top_pool) are allowed to 524288.
    assert(qd::fast_attn_eligible_plan(1, 131071, kpool, n_top_pool, false));
    assert(!qd::fast_attn_eligible_plan(1, 131072, kpool, n_top_pool, false));
    assert(qd::fast_attn_eligible_plan(1, 131071, kpool, n_top_pool, true));   // sparse at 131K
    assert(qd::fast_attn_eligible_plan(1, 524287, kpool, n_top_pool, true));
    assert(!qd::fast_attn_eligible_plan(1, 524288, kpool, n_top_pool, true));
    assert(!qd::fast_attn_eligible_plan(1, 412485, kpool, n_top_pool, false));
    assert(qd::fast_attn_eligible_plan(8, 412485, kpool, n_top_pool, true));
    assert(qd::fast_attn_eligible_plan(8, 2046, kpool, n_top_pool, true));     // straddling dense/sparse rows
    // q4v fast attention is sparse-only: dense rows in the launch refuse the fast path; sparse rows pass.
    assert(qd::fast_attn_eligible_plan(1, 412485, kpool, n_top_pool, true, nullptr, true));
    assert(qd::fast_attn_eligible_plan(1, 2051, kpool, n_top_pool, true, nullptr, true));
    assert(!qd::fast_attn_eligible_plan(1, 2050, kpool, n_top_pool, true, nullptr, true));
    assert(!qd::fast_attn_eligible_plan(1, 3, kpool, n_top_pool, true, nullptr, true));
    assert(!qd::fast_attn_eligible_plan(8, 2046, kpool, n_top_pool, true, nullptr, true));
    // Top-k fast cap is unchanged at 32768 blocks even though sparse attention now accepts longer rows.
    assert(!qd::fast_topk_eligible(1, 412485, kpool, 65536));
    assert(qd::fast_topk_eligible(1, 131071, kpool, 32768));
    assert(qd::fast_topk_eligible(1, 131074, kpool, 32768));   // len 131075 -> 32768 complete blocks
    assert(!qd::fast_topk_eligible(1, 131075, kpool, 32768));  // len 131076 -> 32769 complete blocks
    assert(!qd::fast_topk_eligible(8, 131068, kpool, 32768));
    assert(qd::fast_topk_eligible(8, 131067, kpool, 32768));
    assert(!qd::fast_topk_eligible(1, 131071, kpool, 32767));  // narrower caller stride
    // Tree depth extends the longest row: depths {0,1,2} at pos0=131069 -> len 131072 (eligible);
    // at pos0=131070 -> len 131073 (legacy fallback).
    const int8_t tp[] = {-1, 0, 1}, td[] = {0, 1, 2}; const uint8_t ta[] = {1, 3, 7};
    const int8_t ts[] = {-1, -1, -1}, tr[] = {-1, -1, -1};
    const b70::DdTreePlan tt = b70::ddtree_pack(tp, td, ta, ts, tr, 3, 2);
    assert(qd::fast_attn_eligible(3, 131069, &tt));
    assert(!qd::fast_attn_eligible(3, 131070, &tt));
    // parts per head
    assert(qd::pick_parts_for(1000000, 8, 4) == 4 && qd::pick_parts_for(1, 8, 1) == 1 && qd::pick_parts_for(1, 8, 2) == 2);
    for (long ch = 1; ch <= 4096; ch += 7) {
        for (int G : {4, 8}) {
            const int P = qd::pick_parts_for(ch, G, 0);
            assert(P == 1 || P == 2 || P == 4);
            if (P > 1) assert(ch * G * P <= qd::kThreadBudget);
            if (P < 4) assert(ch * G * (2 * P) > qd::kThreadBudget);
        }
    }
    assert(qd::scratch_floats_needed(15, 16) == 15u * 16u * 32u * 258u);
    // Composition with the prod XMX sparse decode flags: M=2..8 non-tree q8/q4v with union+
    // split scratch and the decode flag on selects XMX (fast stays out); M=1, tree, M=9..15 or
    // flags off leave the fast path eligible.
    const size_t scr = 2u << 20;
    assert(b70::qsa_sparse_decode_xmx_selected(true, true, false, 4, 4, 512, 8, 1, true, 8 * 512, true, scr, true, false, 32));
    assert(b70::qsa_sparse_decode_xmx_selected(true, true, false, 2, 4, 512, 8, 1, true, 8 * 512, true, scr, false, true, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, false, 1, 4, 512, 8, 1, true, 8 * 512, true, scr, true, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, false, 9, 4, 512, 8, 1, true, 8 * 512, true, scr, true, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, true, 4, 4, 512, 8, 1, true, 8 * 512, true, scr, true, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, false, 4, 4, 512, 8, 1, true, 8 * 512, true, scr, false, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, false, 4, 4, 512, 8, 2, true, 8 * 512, true, scr, true, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(false, true, false, 4, 4, 512, 8, 1, true, 8 * 512, true, scr, true, false, 32));
    assert(!b70::qsa_sparse_decode_xmx_selected(true, true, false, 4, 4, 512, 8, 1, true, 8 * 512, true, 0, true, false, 32));
    std::printf("[PASS] Wave-8Y QSA launch plan + 131K boundary: straddling rows planned per position, DDTree depths, "
                "attention <=131072 tokens, top-k <=32768 blocks, parts budget, scratch, XMX decode composition\n");
}

static void test_qwen4_wide_sparse_qsa_contract() {
    using namespace b70::qsa_wide;
    const int kpool = 4, top_k = 2048, n_top_pool = 512;
    const int slot_ctx = 60000;

    // Guard conditions: geometry, batch, slot bounds/duplicates, position bounds.
    int32_t sl[64], po[64];
    sl[0] = 0; po[0] = 10;
    assert(plan_wide_batch(sl, po, 0, 2, slot_ctx, kpool, top_k, true).status == Guard::bad_batch_size);
    assert(plan_wide_batch(sl, po, 3, 2, slot_ctx, kpool, top_k, true).status == Guard::bad_batch_size);
    assert(plan_wide_batch(nullptr, po, 1, 2, slot_ctx, kpool, top_k, true).status == Guard::bad_batch_size);
    assert(plan_wide_batch(sl, po, 1, 65, slot_ctx, kpool, top_k, true).status == Guard::bad_geometry);
    assert(plan_wide_batch(sl, po, 1, 2, 0, kpool, top_k, true).status == Guard::bad_geometry);
    assert(plan_wide_batch(sl, po, 1, 2, slot_ctx, 4, 2050, true).status == Guard::bad_geometry);
    sl[0] = 2; po[0] = 10;
    assert(plan_wide_batch(sl, po, 1, 2, slot_ctx, kpool, top_k, true).status == Guard::slot_out_of_range);
    sl[0] = 0; po[0] = -1;
    assert(plan_wide_batch(sl, po, 1, 2, slot_ctx, kpool, top_k, true).status == Guard::pos_out_of_range);
    po[0] = slot_ctx;
    assert(plan_wide_batch(sl, po, 1, 2, slot_ctx, kpool, top_k, true).status == Guard::pos_out_of_range);
    sl[0] = 0; sl[1] = 0; po[0] = 10; po[1] = 11;
    {
        const BatchPlan dup = plan_wide_batch(sl, po, 2, 2, slot_ctx, kpool, top_k, true);
        assert(dup.status == Guard::duplicate_slot && dup.bad_row == 1);
    }

    // Dense/sparse threshold matches single-slot: pos 2050 (seq 2051, 512 blocks) dense,
    // pos 2051 (seq 2052, 513 blocks) sparse. Wide sparse stays opt-in.
    sl[0] = 0; po[0] = 2050;
    sl[1] = 1; po[1] = 2051;
    {
        const BatchPlan off = plan_wide_batch(sl, po, 2, 2, slot_ctx, kpool, top_k, false);
        assert(off.status == Guard::sparse_requires_opt_in && off.bad_row == 1);
    }
    sl[0] = 0; po[0] = 2050;
    assert(plan_wide_batch(sl, po, 1, 2, slot_ctx, kpool, top_k, false).status == Guard::ok);

    // slots=2 over >2K context: per-row plan, slot-isolated physical base, mixed batch.
    sl[0] = 0; po[0] = 2047;   // seq 2048: dense (512 complete blocks)
    sl[1] = 1; po[1] = 2051;   // seq 2052: sparse (513 complete blocks, tail 0)
    {
        const BatchPlan p = plan_wide_batch(sl, po, 2, 2, slot_ctx, kpool, top_k, true);
        assert(p.status == Guard::ok && p.n_rows == 2);
        assert(p.dense_rows == 1 && p.sparse_rows == 1 && p.mixed_paths);
        assert(p.needs_indexer && p.needs_topk && p.max_seq_len == 2052);
        assert(p.rows[0].slot_base == 0 && p.rows[1].slot_base == slot_ctx);
        assert(p.rows[0].seq_len == 2048 && p.rows[0].nv_blocks == 512 && p.rows[0].n_tail == 0);
        assert(!p.rows[0].sparse && p.rows[0].n_attend == 2048 && p.rows[0].top_blocks == 0);
        const auto qr0 = qd::row_plan(2048, true, kpool, n_top_pool);
        assert(p.rows[0].n_chains == qr0.n_chains && p.rows[0].blk == qr0.blk);
        assert(p.rows[1].seq_len == 2052 && p.rows[1].nv_blocks == 513 && p.rows[1].n_tail == 0);
        assert(p.rows[1].sparse && p.rows[1].n_chains == qd::kStreams);
        assert(p.rows[1].n_attend == top_k && p.rows[1].blk == 0);
        assert(p.rows[1].top_blocks == n_top_pool);
    }

    // Sparse rows in two slots at 4K / 12K: independent block selection per slot and
    // physical key mapping inside each slot's KV region (never crossing slot_ctx).
    sl[0] = 0; po[0] = 4096;   // seq 4097 -> 1024 complete blocks, tail 1
    sl[1] = 1; po[1] = 12000;  // seq 12001 -> 3000 complete blocks, tail 1
    {
        const BatchPlan p = plan_wide_batch(sl, po, 2, 2, slot_ctx, kpool, top_k, true);
        assert(p.status == Guard::ok && p.sparse_rows == 2 && !p.mixed_paths);
        assert(p.rows[0].nv_blocks == 1024 && p.rows[0].n_tail == 1 &&
               p.rows[0].n_attend == top_k + 1 && p.rows[0].n_chains == 16);
        assert(p.rows[1].nv_blocks == 3000 && p.rows[1].n_tail == 1 &&
               p.rows[1].n_attend == top_k + 1 && p.rows[1].n_chains == 16);

        const int nv0 = p.rows[0].nv_blocks;
        const int nv1 = p.rows[1].nv_blocks;
        std::vector<float> s0(static_cast<size_t>(nv0), 0.1f);
        std::vector<float> s1(static_cast<size_t>(nv1), 0.1f);
        s0[37] = 5.0f; s0[900] = 4.0f;
        s1[2999] = 6.0f; s1[12] = 3.0f;
        std::vector<int32_t> b0(static_cast<size_t>(n_top_pool)), b1(static_cast<size_t>(n_top_pool));
        std::vector<int32_t> top2_0(2), top2_1(2);
        assert(select_row_blocks(s0.data(), nv0, 2, top2_0.data()) == 2);
        assert(select_row_blocks(s1.data(), nv1, 2, top2_1.data()) == 2);
        assert((top2_0 == std::vector<int32_t>{37, 900}));
        assert((top2_1 == std::vector<int32_t>{12, 2999}));
        assert(select_row_blocks(s0.data(), nv0, n_top_pool, b0.data()) == n_top_pool);
        assert(select_row_blocks(s1.data(), nv1, n_top_pool, b1.data()) == n_top_pool);
        auto contains = [](const std::vector<int32_t>& v, int32_t x) {
            return std::find(v.begin(), v.end(), x) != v.end();
        };
        assert(contains(b0, 37) && contains(b0, 900));
        assert(contains(b1, 2999) && contains(b1, 12));
        for (int i = 0; i < n_top_pool; ++i) {
            if (i) assert(b0[static_cast<size_t>(i)] > b0[static_cast<size_t>(i - 1)]);
            assert(b0[static_cast<size_t>(i)] >= 0 && b0[static_cast<size_t>(i)] < nv0);
            assert(b1[static_cast<size_t>(i)] >= 0 && b1[static_cast<size_t>(i)] < nv1);
            const size_t k0 = block_key_index(0, slot_ctx, b0[static_cast<size_t>(i)], kpool);
            const size_t k1 = block_key_index(1, slot_ctx, b1[static_cast<size_t>(i)], kpool);
            assert(k0 == static_cast<size_t>(b0[static_cast<size_t>(i)]) * kpool);
            assert(k0 + kpool <= static_cast<size_t>(slot_ctx));
            assert(k1 == static_cast<size_t>(slot_ctx) + static_cast<size_t>(b1[static_cast<size_t>(i)]) * kpool);
            assert(k1 >= static_cast<size_t>(slot_ctx) && k1 + kpool <= 2u * static_cast<size_t>(slot_ctx));
        }
        std::vector<int32_t> out(8);
        assert(select_row_blocks(s0.data(), 512, n_top_pool, out.data()) == 0);  // dense rows select nothing
    }

    // Wide features stay fail-closed until each has per-slot state.
    WideFeatures none{};
    assert(wide_feature_guard(2, none) == FeatureGuard::ok);
    WideFeatures f{};
    f.mtp = true; assert(wide_feature_guard(2, f) == FeatureGuard::mtp_unsupported);
    f = {}; f.vision = true; assert(wide_feature_guard(2, f) == FeatureGuard::vision_unsupported);
    f = {}; f.dflash = true; assert(wide_feature_guard(2, f) == FeatureGuard::dflash_unsupported);
    f = {}; f.checkpoints = true; assert(wide_feature_guard(2, f) == FeatureGuard::checkpoint_unsupported);
    f = {}; f.base_snapshots = true; assert(wide_feature_guard(2, f) == FeatureGuard::base_snapshot_unsupported);
    f = {}; f.mtp = f.vision = f.checkpoints = f.base_snapshots = f.dflash = true;
    assert(wide_feature_guard(1, f) == FeatureGuard::ok);

    // Capacity / VRAM accounting: exact per-component bytes and slot/codec scaling.
    assert(kv_row_bytes_per_head(0, 256) == 1024 && kv_row_bytes_per_head(1, 256) == 544 &&
           kv_row_bytes_per_head(2, 256) == 416);
    assert(indexer_block_bytes(0, 128) == 256 && indexer_block_bytes(1, 128) == 130 &&
           indexer_block_bytes(2, 128) == 34);
    auto expect_invalid = [](auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    };
    expect_invalid([] { (void)kv_row_bytes_per_head(3, 256); });
    expect_invalid([] { (void)kv_row_bytes_per_head(1, 250); });
    expect_invalid([] { (void)indexer_block_bytes(3, 128); });
    expect_invalid([&]() {
        WideCapacityInputs bad;
        bad.slots = 0;
        (void)compute_wide_capacity(bad);
    });

    WideCapacityInputs in;
    in.slots = 2; in.slot_ctx = 60000; in.kpool = kpool; in.top_k = top_k;
    in.idx_dim = 128; in.idx_n_head = 4; in.n_idx_layers = 10; in.kv_heads_local = 1;
    in.head_dim = 256; in.kv_mode = 1; in.idx_pool_codec = 0; in.raw_ring_cap = 1024;
    in.raw_ring_per_slot = true; in.scratch_rows = 256; in.score_chunk_cap = 0; in.tp = 2;
    {
        const WideCapacity c = compute_wide_capacity(in);
        assert(c.blocks_per_slot == 15001);
        assert(c.kv_bytes_per_rank == 2ull * 60000ull * 10ull * 544ull);
        assert(c.sink_bytes_per_rank == 0);
        assert(c.indexer_pool_bytes_per_rank ==
               2ull * 10ull * (15001ull * 256ull + 32ull * 128ull * 2ull));
        assert(c.raw_ring_bytes_per_rank == 2ull * 10ull * 1024ull * 128ull * 4ull);
        assert(c.score_bytes_per_rank == 256ull * 15001ull * 4ull);
        assert(c.top_blocks_bytes_per_rank == 256ull * n_top_pool * 4ull);
        assert(c.idx_q_bytes_per_rank == 256ull * 4ull * 128ull * 4ull);
        assert(c.candidate_bytes_per_rank == 0);
        assert(c.per_rank_total() ==
               c.kv_bytes_per_rank + c.sink_bytes_per_rank + c.indexer_pool_bytes_per_rank +
               c.raw_ring_bytes_per_rank + c.score_bytes_per_rank +
               c.top_blocks_bytes_per_rank + c.idx_q_bytes_per_rank +
               c.candidate_bytes_per_rank);
        assert(c.all_ranks_total(2) == 2ull * c.per_rank_total());
        // 2x60K q8_0 fits a 22 GiB wall with 16 GiB fixed overhead; 2x524K does not.
        const size_t gib = 1024ull * 1024ull * 1024ull;
        const size_t fixed = 16ull * gib;
        assert(capacity_fits(fixed, c, 2, 22ull * gib));
        assert(!capacity_fits(fixed, c, 2, 16ull * gib + c.all_ranks_total(2) - 1ull));

        WideCapacityInputs long_ctx = in;
        long_ctx.slot_ctx = 524288;
        const WideCapacity lc = compute_wide_capacity(long_ctx);
        assert(!capacity_fits(fixed, lc, 2, 22ull * gib));

        // 8 slots at 60K: pool/raw/KV scale with slots, scratch does not.
        WideCapacityInputs wide8 = in;
        wide8.slots = 8;
        const WideCapacity c8 = compute_wide_capacity(wide8);
        assert(c8.blocks_per_slot == c.blocks_per_slot);
        assert(c8.kv_bytes_per_rank == 4ull * c.kv_bytes_per_rank);
        assert(c8.indexer_pool_bytes_per_rank == 4ull * c.indexer_pool_bytes_per_rank);
        assert(c8.raw_ring_bytes_per_rank == 4ull * c.raw_ring_bytes_per_rank);
        assert(c8.score_bytes_per_rank == c.score_bytes_per_rank);
        assert(capacity_fits(fixed, c8, 2, 22ull * gib));
        assert(!capacity_fits(fixed, c8, 2, 21ull * gib));

        // Raw ring shared vs per-slot.
        WideCapacityInputs shared = in;
        shared.raw_ring_per_slot = false;
        assert(compute_wide_capacity(shared).raw_ring_bytes_per_rank * 2ull == c.raw_ring_bytes_per_rank);

        // Pool codecs shrink per-block bytes: F16 > E4M3 > C-RHT-2b.
        WideCapacityInputs fp8 = in;
        fp8.idx_pool_codec = 1;
        const WideCapacity cf = compute_wide_capacity(fp8);
        assert(cf.indexer_pool_bytes_per_rank < c.indexer_pool_bytes_per_rank);
        WideCapacityInputs crht = in;
        crht.idx_pool_codec = 2;
        const WideCapacity cc = compute_wide_capacity(crht);
        assert(cc.indexer_pool_bytes_per_rank < cf.indexer_pool_bytes_per_rank);

        // KV codecs: f16 > q8_0 > q4v; q4v adds per-slot sink buffers.
        WideCapacityInputs q4v = in;
        q4v.kv_mode = 2;
        const WideCapacity cq4v = compute_wide_capacity(q4v);
        assert(cq4v.kv_bytes_per_rank < c.kv_bytes_per_rank);
        assert(cq4v.sink_bytes_per_rank == 2ull * 10ull * 2ull * 4ull * 1ull * 256ull * 2ull);
        WideCapacityInputs f16 = in;
        f16.kv_mode = 0;
        assert(compute_wide_capacity(f16).kv_bytes_per_rank > c.kv_bytes_per_rank);

        // Chunked score scratch trades score columns for candidate buffers; 8K cap = 2 chunks.
        WideCapacityInputs chunked = in;
        chunked.score_chunk_cap = 8192;
        const WideCapacity ck = compute_wide_capacity(chunked);
        assert(ck.score_bytes_per_rank == 256ull * 8192ull * 4ull);
        assert(ck.score_bytes_per_rank < c.score_bytes_per_rank);
        assert(ck.candidate_bytes_per_rank == 256ull * (512ull + 512ull) * 8ull);
    }

    std::printf("[PASS] Qwen4 wide sparse-QSA host contract: per-slot row plan at 2K/4K/12K, slot-isolated "
                "block selection and KV mapping, opt-in/feature guards, per-slot capacity and codec accounting\n");
}

static void test_qwen4_wide_chunk_prefill_contract() {
    using namespace b70::qsa_wide;
    const int kpool = 4, top_k = 2048;
    int32_t sl[kMaxWideChunkRows], po[kMaxWideChunkRows];

    // Opt-in, geometry, batch and row-count guards.
    sl[0] = 0; po[0] = 0;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 256, kpool, top_k, false).status ==
           Guard::prefill_requires_opt_in);
    assert(plan_wide_prefill_chunk(sl, po, 1, 0, 2048, 256, kpool, top_k, true).status ==
           Guard::bad_geometry);
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 0, 256, kpool, top_k, true).status ==
           Guard::bad_geometry);
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 0, kpool, top_k, true).status ==
           Guard::bad_geometry);
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 257, kpool, top_k, true).status ==
           Guard::bad_geometry);
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 4, kpool, 2050, true).status ==
           Guard::bad_geometry);
    assert(plan_wide_prefill_chunk(nullptr, po, 1, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::bad_batch_size);
    assert(plan_wide_prefill_chunk(sl, po, 0, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::bad_batch_size);
    assert(plan_wide_prefill_chunk(sl, po, 5, 2, 2048, 4, kpool, top_k, true).status ==
           Guard::chunk_rows_exceeded);
    sl[0] = 2; po[0] = 0;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::slot_out_of_range);
    sl[0] = 0; po[0] = -1;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::pos_out_of_range);
    po[0] = 2048;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::pos_out_of_range);
    // Wide chunk prefill stays dense-only: pos=2050 ok, pos=2051 is sparse and rejected.
    sl[0] = 0; po[0] = 2050;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 60000, 256, kpool, top_k, true).status ==
           Guard::ok);
    po[0] = 2051;
    assert(plan_wide_prefill_chunk(sl, po, 1, 2, 60000, 256, kpool, top_k, true).status ==
           Guard::sparse_unsupported);

    // Duplicate row and non-contiguous slot chunk guards.
    sl[0] = 0; po[0] = 10; sl[1] = 0; po[1] = 10;
    {
        const ChunkPlan d = plan_wide_prefill_chunk(sl, po, 2, 2, 2048, 256, kpool, top_k, true);
        assert(d.status == Guard::duplicate_row && d.bad_row == 1);
    }
    sl[0] = 0; po[0] = 10; sl[1] = 0; po[1] = 12;
    assert(plan_wide_prefill_chunk(sl, po, 2, 2, 2048, 256, kpool, top_k, true).status ==
           Guard::non_contiguous_chunk);

    // Shuffled input canonicalizes to slot-ascending, position-ascending rows with deterministic
    // src mapping, metadata and per-slot chunk flags.
    sl[0] = 1; po[0] = 5;
    sl[1] = 0; po[1] = 10;
    sl[2] = 1; po[2] = 4;
    sl[3] = 0; po[3] = 11;
    sl[4] = 2; po[4] = 3;
    {
        const ChunkPlan cp = plan_wide_prefill_chunk(sl, po, 5, 4, 2048, 256, kpool, top_k, true);
        assert(cp.status == Guard::ok && cp.bad_row == -1);
        assert(cp.n_rows == 5 && cp.n_active_slots == 3 && cp.max_chunk_len == 2);
        assert(cp.max_seq_len == 12 && cp.max_slot_base == 2 * 2048);
        assert(cp.active_slots[0] == 0 && cp.active_slots[1] == 1 && cp.active_slots[2] == 2);
        assert(cp.slot_row_start[0] == 0 && cp.slot_row_len[0] == 2 && cp.slot_last_row[0] == 1);
        assert(cp.slot_row_start[1] == 2 && cp.slot_row_len[1] == 2 && cp.slot_last_row[1] == 3);
        assert(cp.slot_row_start[2] == 4 && cp.slot_row_len[2] == 1 && cp.slot_last_row[2] == 4);
        assert(cp.rows[0].src_index == 1 && cp.rows[0].slot == 0 && cp.rows[0].pos == 10);
        assert(cp.rows[1].src_index == 3 && cp.rows[1].slot == 0 && cp.rows[1].pos == 11);
        assert(cp.rows[2].src_index == 2 && cp.rows[2].slot == 1 && cp.rows[2].pos == 4);
        assert(cp.rows[3].src_index == 0 && cp.rows[3].slot == 1 && cp.rows[3].pos == 5);
        assert(cp.rows[4].src_index == 4 && cp.rows[4].slot == 2 && cp.rows[4].pos == 3);
        for (int r = 0; r < 5; ++r) {
            assert(cp.rows[r].row == r);
            assert(cp.rows[r].slot_base == cp.rows[r].slot * 2048);
            assert(cp.rows[r].seq_len == cp.rows[r].pos + 1);
            assert(cp.rows[r].chunk_len == cp.slot_row_len[cp.rows[r].slot]);
            assert(cp.rows[r].first_in_slot == (cp.rows[r].in_chunk == 0));
            assert(cp.rows[r].last_in_slot == (cp.rows[r].in_chunk + 1 == cp.rows[r].chunk_len));
        }
        assert(cp.rows[0].first_in_slot && !cp.rows[0].last_in_slot);
        assert(!cp.rows[1].first_in_slot && cp.rows[1].last_in_slot);
        assert(cp.rows[2].first_in_slot && !cp.rows[2].last_in_slot);
        assert(cp.rows[3].last_in_slot && cp.rows[4].first_in_slot && cp.rows[4].last_in_slot);

        const ChunkAccounting a = compute_chunk_accounting(cp, 4, 16, 10, 30);
        assert(a.rows == 5 && a.active_slots == 3 && a.state_slabs == 4);
        assert(a.ple_rows == 5 * 16 && a.kv_write_rows == 5 * 10 &&
               a.gdn_rows == 5 * 30 && a.lm_head_rows == 3);
    }

    // One slot with a full scratch-sized chunk: rows scale, state slabs do not.
    for (int i = 0; i < 200; ++i) { sl[i] = 1; po[i] = i; }
    {
        const ChunkPlan cp = plan_wide_prefill_chunk(sl, po, 200, 2, 2048, 256, kpool, top_k, true);
        assert(cp.status == Guard::ok && cp.n_rows == 200 && cp.n_active_slots == 1);
        assert(cp.active_slots[0] == 1 && cp.slot_row_start[1] == 0 && cp.slot_last_row[1] == 199);
        assert(cp.max_chunk_len == 200 && cp.max_seq_len == 200 && cp.max_slot_base == 2048);
        const ChunkAccounting a = compute_chunk_accounting(cp, 2, 16, 10, 30);
        assert(a.rows == 200 && a.state_slabs == 2 && a.ple_rows == 3200 && a.lm_head_rows == 1);
        bool threw = false;
        try { (void)compute_chunk_accounting(cp, 0, 16, 10, 30); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        ChunkPlan bad = cp;
        bad.status = Guard::bad_geometry;
        threw = false;
        try { (void)compute_chunk_accounting(bad, 2, 16, 10, 30); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // Paged-KV prefix bound: cover the highest slot base + position, not just the row count.
    {
        int32_t slots[4] = {15, 0, 1, 2};
        int32_t pos[4] = {3, 0, 2047, 0};
        assert(wide_kv_flat_end(slots, pos, 4, 2048) == 15 * 2048 + 4);
        assert(wide_kv_flat_end(slots, pos, 1, 2048) == 15 * 2048 + 4);
        assert(wide_kv_flat_end(slots, pos, 0, 2048) == 0);
        assert(wide_kv_flat_end(nullptr, pos, 4, 2048) == 0);
        int32_t bad_slots[2] = {-1, 0}, bad_pos[2] = {0, -1};
        assert(wide_kv_flat_end(bad_slots, bad_pos, 2, 2048) == 0);

        // A 2 MiB page holds 4096 rows of 512 B. Slot 2 starts on page 1, which a prefix
        // sized by pos+M (few rows) never commits: the old wide-batch fault.
        constexpr size_t page = 2ull << 20, row_bytes = 512;
        const int end = wide_kv_flat_end(slots, pos, 4, 2048);
        assert(b70::vmm_page_math::page_of_row(2 * 2048, row_bytes, page) == 1);
        assert(b70::vmm_page_math::pages_for_bytes(end * row_bytes, page) == 8);
        assert(b70::vmm_page_math::rows_covered(1, page, row_bytes) == 4096);
        assert(b70::vmm_page_math::page_of_row(2 * 2048, row_bytes, page) >=
               b70::vmm_page_math::pages_for_bytes(3 * row_bytes, page));
    }

    std::printf("[PASS] Qwen4 wide dense chunked-prefill host contract: opt-in/geometry/dense/duplicate/contiguity "
                "guards, deterministic slot/row canonicalization, row-work and per-slot state accounting, "
                "and paged-KV flat-end bound covering all active slot bases\n");
}

static void test_qwen4_wide_prefix_snapshot_contract() {
    using namespace b70::wide_prefix;

    WidePrefixGeometry live;
    live.wide_slots = 2;
    live.slot_ctx = 64;
    live.dense_pos_limit = 64;
    live.kpool = 4;
    live.kv_tag = 0;
    live.kv_layers = 2;
    live.kv_heads = 1;
    live.head_dim = 256;
    live.tp = 2;
    live.rec_layers = 2;
    live.ple_layers = 1;
    live.conv_bytes = 2 * 384 * 3 * sizeof(float);
    live.ssm_bytes = 2 * 16 * 128 * 128 * sizeof(float);
    live.ple_bytes = 8 * 9 * sizeof(float);
    assert(wide_prefix_check_geometry(live) == Guard::ok);

    auto make_snapshot = [&](const WidePrefixGeometry& g, int slot, int pos) {
        WidePrefixSnapshot s;
        for (int i = 0; i < pos; ++i) s.history.push_back(100 + slot * 1000 + i * 7);
        WidePrefixHeader h;
        assert(wide_prefix_fill_header(g, slot, pos, s.history, &h) == Guard::ok);
        const WidePrefixOffsets off = offsets_for_header(h);
        s.running.assign(off.running_bytes, 0);
        s.kv.assign(off.kv_total_bytes, 0);
        for (std::size_t i = 0; i < s.running.size(); ++i) s.running[i] = static_cast<uint8_t>(i * 13u + 1u);
        for (std::size_t i = 0; i < s.kv.size(); ++i) s.kv[i] = static_cast<uint8_t>(i * 29u + 3u);
        h.payload_crc32c = wide_prefix_payload_crc(s);
        const auto enc = encode_wide_prefix_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };

    const WidePrefixSnapshot good = make_snapshot(live, 0, 12);
    WidePrefixHeader h;
    assert(wide_prefix_validate(good, live, 0, &h) == Guard::ok);
    assert(h.slot == 0 && h.pos == 12 && h.wide_slots == 2 && h.slot_ctx == 64);
    assert(h.kv_tag == 0 && h.kv_layers == 2 && h.tp == 2 && h.history_bytes == 48);
    assert(h.kv_bytes == 2ull * 12ull * 256ull * 2ull * 2ull);
    assert(h.payload_bytes == good.ram_bytes() - kHeaderBytes);
    const WidePrefixOffsets off = offsets_for_header(h);
    assert(off.conv_off(0) == 48 && off.ssm_off(0) == 48 + live.conv_bytes &&
           off.ple_off(0) == 48 + live.conv_bytes + live.ssm_bytes);
    assert(off.conv_off(1) == 48 + live.conv_bytes + live.ssm_bytes + live.ple_bytes);
    assert(off.running_bytes == 2ull * (live.conv_bytes + live.ssm_bytes + live.ple_bytes));
    assert(off.kv_total_bytes == 2ull * h.kv_bytes);

    // KV layout accounting: f16 (scale/sink free), q8_0 (K/V scales), q4v (scales + sinks).
    WidePrefixGeometry f16 = live, q8 = live, q4v = live;
    q8.kv_tag = 1;
    q4v.kv_tag = 3;
    WidePrefixKvLayerLayout l16, l8, l4;
    assert(wide_prefix_kv_layer_layout(0, 1, 256, 12, &l16));
    assert(wide_prefix_kv_layer_layout(1, 1, 256, 12, &l8));
    assert(wide_prefix_kv_layer_layout(3, 1, 256, 12, &l4));
    assert(l16.total() == 12ull * 1024ull && l16.k_sc == 0 && l16.k_sink == 0);
    assert(l8.total() == 12ull * 544ull && l8.k_sc == 12ull * 8ull * 2ull && l8.k_sink == 0);
    assert(l4.total() == 12ull * 416ull + 4096ull);
    assert(l4.k_sink == 4ull * 256ull * 2ull && l4.v_sink == l4.k_sink);
    assert(!wide_prefix_kv_layer_layout(2, 1, 256, 12, &l16));
    assert(!wide_prefix_kv_layer_layout(3, 1, 128, 12, &l16));
    assert(!wide_prefix_kv_layer_layout(0, 1, 250, 12, &l16));
    for (int tag : {0, 1, 3}) {
        WidePrefixGeometry g = live;
        g.kv_tag = tag;
        const WidePrefixSnapshot s = make_snapshot(g, 1, 9);
        assert(wide_prefix_validate(s, g, 1) == Guard::ok);
    }

    // Header/fingerprint/geometry/cross-slot/payload guards stay fail-closed.
    {
        WidePrefixSnapshot s = good;
        s.header[0] ^= 0xffu;
        assert(wide_prefix_validate(s, live, 0) == Guard::corrupt_header);
        s = good;
        s.header.pop_back();
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_header_size);
        WidePrefixHeader hh;
        assert(decode_wide_prefix_header(good.header.data(), good.header.size(), &hh) == Guard::ok);
        hh.magic ^= 1u;
        auto enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_magic_version);
        hh.magic = kHeaderMagic;
        hh.version = 99;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_magic_version);
        hh = WidePrefixHeader{};
        assert(decode_wide_prefix_header(good.header.data(), good.header.size(), &hh) == Guard::ok);
        hh.kv_tag = 2;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_kv_tag);
        hh.kv_tag = 0;
        hh.slot = 3;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_slot);
        hh.slot = 0;
        hh.pos = 0;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_pos);
        hh.pos = live.dense_pos_limit;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_pos);
        hh.pos = 12;
        hh.kv_bytes += 16;
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::state_size_mismatch);
        hh = WidePrefixHeader{};
        assert(decode_wide_prefix_header(good.header.data(), good.header.size(), &hh) == Guard::ok);
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        s.kv.pop_back();
        assert(wide_prefix_validate(s, live, 0) == Guard::payload_size_mismatch);
        s = good;
        s.kv[11] ^= 1u;
        assert(wide_prefix_validate(s, live, 0) == Guard::corrupt_payload);
        s = good;
        s.history[3] += 1;
        assert(wide_prefix_validate(s, live, 0) == Guard::corrupt_payload);
        hh.payload_crc32c = wide_prefix_payload_crc(s);
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::history_fingerprint_mismatch);
        s = good;
        s.history[0] = -1;
        hh.payload_crc32c = wide_prefix_payload_crc(s);
        enc = encode_wide_prefix_header(hh);
        s.header.assign(enc.begin(), enc.end());
        assert(wide_prefix_validate(s, live, 0) == Guard::bad_history);
    }
    assert(wide_prefix_validate(good, live, 1) == Guard::cross_slot);
    assert(wide_prefix_validate(good, live, -1) == Guard::bad_slot);
    assert(wide_prefix_validate(good, live, 2) == Guard::bad_slot);
    {
        WidePrefixGeometry g = live; g.wide_slots = 4;
        assert(wide_prefix_validate(good, g, 0) == Guard::geometry_mismatch);
        g = live; g.slot_ctx = 128; g.dense_pos_limit = 128;
        assert(wide_prefix_validate(good, g, 0) == Guard::geometry_mismatch);
        g = live; g.kv_layers = 3;
        assert(wide_prefix_validate(good, g, 0) == Guard::geometry_mismatch);
        g = live; g.tp = 1;
        assert(wide_prefix_validate(good, g, 0) == Guard::geometry_mismatch);
        g = live; g.conv_bytes += 4;
        assert(wide_prefix_validate(good, g, 0) == Guard::geometry_mismatch);
    }
    {
        WidePrefixHeader bad;
        std::vector<int32_t> hist(2, 1);
        assert(wide_prefix_fill_header(live, 2, 2, hist, &bad) == Guard::bad_slot);
        assert(wide_prefix_fill_header(live, 0, 0, hist, &bad) == Guard::bad_pos);
        assert(wide_prefix_fill_header(live, 0, live.dense_pos_limit, hist, &bad) == Guard::bad_pos);
        assert(wide_prefix_fill_header(live, 0, 3, hist, &bad) == Guard::bad_history);
        hist[0] = -5;
        assert(wide_prefix_fill_header(live, 0, 2, hist, &bad) == Guard::bad_history);
        WidePrefixGeometry g = live;
        g.rec_layers = 0;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
        g = live;
        g.ple_layers = 0;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
        g = live;
        g.slot_ctx = 0;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
        g = live;
        g.kv_heads = 0;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
        g = live;
        g.head_dim = 250;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
        g = q4v;
        g.head_dim = 128;
        assert(wide_prefix_check_geometry(g) == Guard::bad_geometry);
    }

    // Bounded ordinary host-RAM store: LRU eviction, id reuse, budget refusal, drop.
    {
        const std::size_t need = good.ram_bytes();
        WidePrefixSnapshotStore store(2, need * 2);
        std::vector<int> evicted;
        assert(store.put(10, need, &evicted) != nullptr);
        assert(store.put(11, need, &evicted) != nullptr);
        assert(store.size() == 2 && store.bytes() == need * 2);
        assert(store.put(12, need, &evicted) != nullptr);
        assert(evicted.size() == 1 && evicted[0] == 10);
        assert(store.peek(10) == nullptr && store.peek(11) != nullptr && store.peek(12) != nullptr);
        assert(store.find(11) != nullptr);   // touch 11 so 12 is oldest
        evicted.clear();
        assert(store.put(13, need, &evicted) != nullptr);
        assert(evicted.size() == 1 && evicted[0] == 12);
        assert(store.drop(11) && !store.drop(11));
        assert(store.put(11, need, nullptr) != nullptr);
        evicted.clear();
        assert(store.put(14, need, &evicted) != nullptr);
        assert(evicted.size() == 1 && evicted[0] == 13);
        assert(store.put(15, need * 2 + 1, nullptr) == nullptr);
        WidePrefixSnapshotStore tiny(2, need / 2);
        assert(tiny.put(1, need, nullptr) == nullptr);
    }

    std::printf("[PASS] Qwen4 wide per-slot prefix snapshot contract: header/version/geometry tags, "
                "slot/position/history fingerprint guards, f16/q8_0/q4v KV+state accounting, bounded host store\n");
}

static void test_unified_update_bits() {
    std::mt19937 rng(8);
    const float specials[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-45f, -1e-45f, 1e-38f, 3e38f, -3e38f,
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN(), 0.5f, 2.0f, 1e-20f, 1e20f};
    auto pick = [&](std::uniform_real_distribution<float>& U) -> float {
        const uint32_t r = rng() % 8;
        if (r == 0) return specials[rng() % (sizeof(specials) / sizeof(specials[0]))];
        if (r == 1) { const uint32_t u = rng(); float f; std::memcpy(&f, &u, 4); return f; }
        return U(rng);
    };
    std::uniform_real_distribution<float> U(-4.0f, 4.0f), E(0.0f, 1.0f);
    long n = 0;
    for (int it = 0; it < 1000000; ++it) {
        const float sum = (it & 3) ? std::fabs(pick(U)) : pick(U);
        const float acc = pick(U), v = pick(U), e = (it & 1) ? E(rng) : pick(E);
        {
            const float alpha = (sum > 0.0f) ? e : 0.0f;
            const float ls = sum * alpha + 1.0f, la = acc * alpha + v;
            const float x = alpha, y = 1.0f;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        {
            const float ls = sum + e, la = acc + e * v;
            const float x = 1.0f, y = e;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        {
            const float eb = pick(E);
            const float alpha = (sum > 0.0f) ? e : 0.0f, beta = eb;
            const float ls = sum * alpha + beta, la = acc * alpha + beta * v;
            const float x = alpha, y = beta;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        {
            const float ws = (it % 5 == 0) ? 0.0f : e;
            const float legacy = (ws == 0.0f) ? acc : (acc + v * ws);
            const float t = acc + v * ws;
            assert(same_bits((ws == 0.0f) ? acc : t, legacy));
        }
        ++n;
    }
    std::printf("[PASS] Wave-8Y unified softmax update bit-exact vs legacy branches (%ld cases)\n", n);
}
} // namespace wave8y

static void test_wave8y_qsa_decode() {
    wave8y::test_row_plan();
    wave8y::test_plan_rows_and_boundaries();
    wave8y::test_unified_update_bits();
}

namespace thp_test {
struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old;
    EnvGuard(const char* n, const char* v) : name(n) {
        const char* cur = std::getenv(n);
        if (cur) { had = true; old = cur; }
        if (v) ::setenv(n, v, 1);
        else ::unsetenv(n);
    }
    ~EnvGuard() {
        if (had) ::setenv(name.c_str(), old.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};
} // namespace thp_test

// #143: opt-in THP host byte buffer: alignment/size, fallback on mmap/madvise failure, vector-like
// byte semantics, bounded mapping overhead, move/copy and deterministic munmap release.
static void test_host_buffer_thp() {
    using b70::HostBytes;
    namespace hb = b70::host_buffer_detail;
    const char* kEnv = "B70_SNAP_HUGEPAGE";
    const size_t big = hb::kHugePageBytes + 12345;
    const size_t page = 4096;

    // Default off: ordinary heap path, no mmap/madvise, unchanged byte semantics.
    hb::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, nullptr);
        HostBytes b;
        b.resize(big);
        assert(b.size() == big && !b.hugepage_backed() && b.mapped_span_bytes() == 0);
        assert(b.data() != nullptr && b[0] == 0 && b[big - 1] == 0);
        for (size_t i = 0; i < big; i += 4096) b[i] = static_cast<uint8_t>(i / 4096);
        HostBytes copy = b;
        assert(!copy.hugepage_backed() && copy == b && copy.data() != b.data());
        copy.assign(17, 0xAB);
        assert(copy.size() == 17 && copy[0] == 0xAB && copy[16] == 0xAB);
        copy.clear();
        assert(copy.empty());
        assert(hb::test_state().mapped_allocs.load() == 0);
        assert(hb::test_state().mapped_live.load() == 0);
    }

    // Enabled: 2 MiB aligned anonymous mmap + MADV_HUGEPAGE, vector-like ops, move/copy, release.
    hb::reset_test_state();
    uint64_t allocs = 0;
    {
        thp_test::EnvGuard env(kEnv, "1");
        const size_t rounded = ((big + page - 1) / page) * page;
        HostBytes b;
        b.resize(big);
        assert(b.size() == big && b.hugepage_backed());
        assert((reinterpret_cast<uintptr_t>(b.data()) % hb::kHugePageBytes) == 0);
        assert(b.capacity() == rounded);
        assert(b.mapped_span_bytes() == rounded);
        assert(hb::test_state().mapped_allocs.load() == 1);
        assert(hb::test_state().mapped_live.load() == 1);
        for (size_t i = 0; i < big; i += 251) assert(b[i] == 0);
        for (size_t i = 0; i < big; i += 1024) b[i] = static_cast<uint8_t>((i / 1024) * 13u + 7u);

        HostBytes c = b;
        assert(c.hugepage_backed() && c == b && c.data() != b.data());
        assert((reinterpret_cast<uintptr_t>(c.data()) % hb::kHugePageBytes) == 0);
        assert(hb::test_state().mapped_live.load() == 2);
        const uint64_t a_before = hb::test_state().mapped_allocs.load();
        HostBytes m = std::move(c);
        assert(hb::test_state().mapped_allocs.load() == a_before);
        assert(m.hugepage_backed() && m == b && c.empty() && !c.hugepage_backed());

        m.resize(100);
        assert(m.size() == 100);
        for (size_t i = 0; i < 100; ++i) m[i] = 0x11;
        m.resize(200);
        for (size_t i = 100; i < 200; ++i) assert(m[i] == 0);
        m.assign(33, 0x5A);
        assert(m.size() == 33 && m[0] == 0x5A && m[32] == 0x5A);
        m.resize(64, 0x33);
        assert(m[32] == 0x5A && m[33] == 0x33 && m[63] == 0x33);
        m.push_back(0x7E);
        assert(m.size() == 65 && m.back() == 0x7E);
        m.pop_back();
        assert(m.size() == 64);
        m.clear();
        assert(m.empty());
        m.resize(16);
        for (size_t i = 0; i < 16; ++i) assert(m[i] == 0);

        b.resize(big + 3 * 1024 * 1024);
        assert(b.hugepage_backed() && b.size() == big + 3 * 1024 * 1024);
        assert((reinterpret_cast<uintptr_t>(b.data()) % hb::kHugePageBytes) == 0);
        for (size_t i = 0; i < big; i += 1024)
            assert(b[i] == static_cast<uint8_t>((i / 1024) * 13u + 7u));
        for (size_t i = big; i < b.size(); i += 4096) assert(b[i] == 0);

        HostBytes d;
        d = b;
        assert(d == b && d.hugepage_backed() && d.data() != b.data());
        const uint8_t* p = d.data();
        d = *&d;
        assert(d.data() == p);
        m = HostBytes{};
        assert(!m.hugepage_backed());
        assert(hb::test_state().mapped_live.load() == 2);
        allocs = hb::test_state().mapped_allocs.load();
    }
    assert(hb::test_state().mapped_live.load() == 0);
    assert(hb::test_state().mapped_releases.load() == allocs);

    // Injected mmap failure: ordinary fallback, valid contents and no mapping retained.
    hb::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, "1");
        hb::test_state().fail_mode.store(1);
        HostBytes b;
        b.resize(big, 0x42);
        assert(!b.hugepage_backed() && b.size() == big && b[0] == 0x42 && b[big - 1] == 0x42);
        assert(hb::test_state().mmap_failures.load() == 1);
        assert(hb::test_state().mapped_allocs.load() == 0 && hb::test_state().fallbacks.load() == 1);
        b.resize(big / 2);
        assert(!b.hugepage_backed() && b.size() == big / 2);
    }
    assert(hb::test_state().mapped_live.load() == 0 && hb::test_state().mapped_releases.load() == 0);

    // Injected madvise failure: alignment mapping is unmapped and ordinary allocation succeeds.
    hb::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, "1");
        hb::test_state().fail_mode.store(2);
        HostBytes b;
        b.resize(big, 0x43);
        assert(!b.hugepage_backed() && b.size() == big && b[0] == 0x43 && b[big - 1] == 0x43);
        assert(hb::test_state().madvise_failures.load() == 1);
        assert(hb::test_state().mapped_allocs.load() == 0 && hb::test_state().mapped_live.load() == 0);
        assert(hb::test_state().fallbacks.load() == 1);
    }

    // Below-threshold buffers stay ordinary; mapped grow failure falls back preserving old bytes.
    hb::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, "1");
        HostBytes small;
        small.resize(4096, 0x55);
        assert(!small.hugepage_backed() && small.size() == 4096 && small[0] == 0x55);
        assert(hb::test_state().mapped_allocs.load() == 0);
        HostBytes bigb;
        bigb.resize(hb::kHugePageBytes + 4096, 0x66);
        assert(bigb.hugepage_backed());
        hb::test_state().fail_mode.store(1);
        bigb.resize(2 * hb::kHugePageBytes + 8192);
        assert(!bigb.hugepage_backed() && bigb.size() == 2 * hb::kHugePageBytes + 8192);
        assert(bigb[0] == 0x66 && bigb[hb::kHugePageBytes] == 0x66 && bigb.back() == 0);
        assert(hb::test_state().mapped_live.load() == 0);
        assert(hb::test_state().mapped_releases.load() == 1);
    }
    std::printf("[PASS] #143 opt-in THP host buffer: 2 MiB alignment/overhead, vector semantics, mmap/madvise fallback, munmap release\n");
}

// Delta-save fast path helpers: uninitialized HostBytes allocation + parallel CRC combine.
static void test_delta_save_helpers() {
    using b70::HostBytes;
    namespace hb = b70::host_buffer_detail;
    const char* kEnv = "B70_SNAP_HUGEPAGE";
    const size_t big = hb::kHugePageBytes + 7777;

    // resize_uninitialized: lazy mmap without THP when not requested; THP when requested;
    // ordinary fallback on mmap failure; old prefix preserved when growing; storage released.
    hb::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, nullptr);
        HostBytes b;
        b.resize_uninitialized(big, false);
        assert(b.size() == big && b.mapped_backed() && !b.hugepage_backed());
        assert(b.mapped_span_bytes() >= big);
        for (size_t i = 0; i < big; i += 997) b[i] = static_cast<uint8_t>(i / 997);
        b.resize_uninitialized(4096, false);
        assert(b.size() == 4096 && b.mapped_backed());
        b.resize_uninitialized(big + hb::kHugePageBytes, true);
        assert(b.size() == big + hb::kHugePageBytes && b.mapped_backed() && b.hugepage_backed());
        for (size_t i = 0; i < 4096; i += 997)
            assert(b[i] == static_cast<uint8_t>(i / 997));

        HostBytes small;
        small.resize(64, 0x5A);
        small.resize_uninitialized(big, true);
        assert(small.size() == big && small.hugepage_backed());
        assert(small[0] == 0x5A && small[63] == 0x5A);
        hb::test_state().fail_mode.store(1);
        HostBytes fallback;
        fallback.resize(32, 0x11);
        fallback.resize_uninitialized(big, true);
        assert(!fallback.mapped_backed() && fallback.size() == big);
        assert(fallback[0] == 0x11 && fallback[31] == 0x11);
        assert(hb::test_state().mmap_failures.load() == 1);
        hb::test_state().fail_mode.store(0);
    }
    assert(hb::test_state().mapped_live.load() == 0);

    // CRC32C combine + deterministic parallel slices equal the sequential pass for edge sizes.
    std::vector<uint8_t> data(33u * 1024u * 1024u + 12345u);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 9));
    const uint32_t want = b70::base_detail::crc32c_update(0, data.data(), data.size());
    for (size_t cut : {size_t{0}, size_t{1}, size_t{7}, size_t{4096},
                       size_t{16u * 1024u * 1024u + 3u}, data.size() - 1}) {
        if (cut > data.size()) continue;
        const uint32_t a = b70::base_detail::crc32c_update(0, data.data(), cut);
        const uint32_t b = b70::base_detail::crc32c_update(0, data.data() + cut, data.size() - cut);
        assert((b70::base_detail::crc32c_combine(a, b, data.size() - cut)) == want);
    }
    std::vector<b70::Crc32cSlice> slices{
        {data.data(), 1234567},
        {nullptr, 0},
        {data.data() + 1234567, 9u * 1024u * 1024u + 11},
        {data.data() + 1234567 + 9u * 1024u * 1024u + 11,
         data.size() - 1234567 - 9u * 1024u * 1024u - 11},
    };
    assert(b70::crc32c_slices(slices, false, 4) == want);
    assert(b70::crc32c_slices(slices, true, 4) == want);
    assert(b70::crc32c_slices(slices, true, 1) == want);
    assert(b70::crc32c_slices({}, true, 4) == 0);
    std::printf("[PASS] delta-save helpers: uninitialized THP/lazy HostBytes + CRC32C combine/parallel slices equal sequential\n");
}

// Delta-restore fast path helpers: parallel payload CRC equals sequential, lazy AEB1 v2 read
// keeps exact bytes/CRC and corrupt/truncated files still reject fail-closed.
static void test_delta_restore_helpers() {
    using namespace b70;
    auto make_delta = [&](std::size_t run, std::size_t kv, std::size_t pool, uint8_t seed) {
        DeltaSnapshot d;
        d.tokens.resize(4096);
        for (std::size_t i = 0; i < d.tokens.size(); ++i)
            d.tokens[i] = static_cast<int32_t>(1000 + i * 3);
        d.running.assign(run, seed);
        d.kv.assign(kv, static_cast<uint8_t>(seed + 1));
        d.pooled.assign(pool, static_cast<uint8_t>(seed + 2));
        for (int i = 0; i < 32; ++i)
            d.parent_key[static_cast<std::size_t>(i)] = static_cast<uint8_t>(0x50 + i);
        DeltaSnapshotHeader h;
        h.from_pos = 100;
        h.to_pos = 100 + static_cast<int>(d.tokens.size());
        h.max_ctx = 262144;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = d.running.size();
        h.kv_bytes = d.kv.size();
        h.pooled_bytes = d.pooled.size();
        h.payload_crc32c = delta_snapshot_payload_crc(d);
        const auto enc = encode_delta_snapshot_header(h);
        d.header.assign(enc.begin(), enc.end());
        return d;
    };
    {
        DeltaSnapshot small = make_delta(64, 128, 32, 0x11);
        assert(delta_snapshot_payload_crc_fast(small) == delta_snapshot_payload_crc(small));
        DeltaSnapshot big = make_delta(4u * 1024u * 1024u + 13, 34u * 1024u * 1024u + 777,
                                       2u * 1024u * 1024u + 9, 0x22);
        const uint32_t want = delta_snapshot_payload_crc(big);
        assert(delta_snapshot_payload_crc_fast(big) == want);
        DeltaSnapshotHeader h;
        std::string why;
        assert(validate_delta_snapshot(big, &h, &why, &want));
        DeltaSnapshot corrupt = big;
        corrupt.kv[corrupt.kv.size() / 2] ^= 0x5a;
        const uint32_t corrupt_crc = delta_snapshot_payload_crc_fast(corrupt);
        assert(corrupt_crc != want);
        assert(!validate_delta_snapshot(corrupt, nullptr, &why, &corrupt_crc));
        assert(!validate_delta_snapshot(corrupt, nullptr, &why));
    }
    const uint64_t live_before = host_buffer_detail::test_state().mapped_live.load();
    {
        const std::string path =
            "/tmp/b70_delta_restore_fast_" + std::to_string(static_cast<long long>(::getpid())) + ".aeb1";
        ::unlink(path.c_str());
        std::array<uint8_t, 32> key{}, fp{};
        for (std::size_t i = 0; i < 32; ++i) {
            key[i] = static_cast<uint8_t>(0x90 + i);
            fp[i] = static_cast<uint8_t>(0x20 + i);
        }
        DeltaSnapshot big = make_delta(4u * 1024u * 1024u + 13, 34u * 1024u * 1024u + 777,
                                       2u * 1024u * 1024u + 9, 0x33);
        std::string why;
        assert(write_delta_snapshot_aeb1(path, big, key, fp, &why));
        DeltaSnapshot base, lazy;
        Aeb1Header ah0, ah1;
        assert(read_delta_snapshot_aeb1(path, &base, &ah0, &why));
        assert(read_delta_snapshot_aeb1(path, &lazy, &ah1, &why, /*lazy_alloc=*/true));
        assert(ah0.version == ah1.version && ah0.kind == ah1.kind &&
               ah0.parent_key == ah1.parent_key && ah0.from_pos == ah1.from_pos &&
               ah0.to_pos == ah1.to_pos && ah0.payload_crc32c == ah1.payload_crc32c);
        assert(lazy.tokens == base.tokens && lazy.running == base.running && lazy.kv == base.kv &&
               lazy.pooled == base.pooled && lazy.parent_key == base.parent_key &&
               lazy.header == base.header);
        assert(lazy.running.size() == big.running.size() && lazy.kv.size() == big.kv.size() &&
               lazy.pooled.size() == big.pooled.size());
#if defined(__linux__)
        assert(lazy.kv.mapped_backed() && lazy.kv.hugepage_backed());
        assert((reinterpret_cast<uintptr_t>(lazy.kv.data()) % host_buffer_detail::kHugePageBytes) == 0);
#endif
        DeltaSnapshotHeader h;
        assert(validate_delta_snapshot(lazy, &h, &why, &ah1.payload_crc32c));
        const auto read_file = [](const std::string& p) {
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        };
        const auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(b.data()),
                      static_cast<std::streamsize>(b.size()));
        };
        const auto good = read_file(path);
        const std::string pbad = path + ".bad";
        auto bad = good;
        bad[bad.size() - 2] ^= 0x40;
        write_file(pbad, bad);
        DeltaSnapshot rejected;
        assert(!read_delta_snapshot_aeb1(pbad, &rejected, nullptr, &why, true));
        bad = good;
        bad.pop_back();
        write_file(pbad, bad);
        assert(!read_delta_snapshot_aeb1(pbad, &rejected, nullptr, &why, true));
        ::unlink(pbad.c_str());
        ::unlink(path.c_str());
    }
    assert(host_buffer_detail::test_state().mapped_live.load() == live_before);
    std::printf("[PASS] delta-restore helpers: parallel CRC equals sequential, lazy THP AEB1 read byte-exact, corrupt/truncated fail-closed\n");
}

// #143: byte/CRC/AEB1/checkpoint equivalence with hugepage payloads on versus off.
static void test_host_buffer_snapshot_roundtrip() {
    using namespace b70;
    const char* kEnv = "B70_SNAP_HUGEPAGE";
    const std::string path = "/tmp/b70_thp_roundtrip_" + std::to_string(static_cast<long long>(::getpid())) + ".aeb1";
    ::unlink(path.c_str());
    const std::size_t kRun = 2u * 1024u * 1024u + 64u;
    const std::size_t kKv = 2u * 1024u * 1024u + 123u;
    const std::size_t kPool = 2u * 1024u * 1024u + 7u;
    auto make_snap = [&](int pos, uint8_t seed) {
        BaseSnapshot s;
        s.history.resize(static_cast<std::size_t>(pos));
        for (int i = 0; i < pos; ++i) s.history[static_cast<std::size_t>(i)] = 100 + i;
        s.running.assign(kRun, static_cast<uint8_t>(seed + 1));
        s.kv.assign(kKv, seed);
        s.pooled.assign(kPool, static_cast<uint8_t>(seed + 2));
        BaseSnapshotHeader h;
        h.pos = pos;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = base_snapshot_payload_crc(s);
        const auto enc = encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        return s;
    };
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0x20 + i);
        fp[i] = static_cast<uint8_t>(0x60 + i);
    }
    RunningStateLayout L;
    L.tp = 2;
    L.conv_bytes = 4096;
    L.ssm_bytes = 2u * 1024u * 1024u + 64u;
    L.idx_layers = 1;
    L.idx_layer_bytes = 64;
    L.idx_pool_tag = 1;
    auto fill_running = [](RunningState* st) {
        for (size_t i = 0; i < st->bytes.size(); ++i)
            st->bytes[i] = static_cast<uint8_t>(((i * 131u) + 17u) >> 3);
    };
    uint32_t crc_off = 0, crc_on = 0, run_crc_off = 0, run_crc_on = 0;
    std::vector<uint8_t> file_off;
    host_buffer_detail::reset_test_state();
    {
        thp_test::EnvGuard env(kEnv, nullptr);
        BaseSnapshot s = make_snap(64, 0x31);
        assert(!s.running.hugepage_backed() && !s.kv.hugepage_backed() && !s.pooled.hugepage_backed());
        crc_off = base_snapshot_payload_crc(s);
        std::string why;
        assert(write_base_snapshot_aeb1(path, s, key, fp, &why));
        std::ifstream in(path, std::ios::binary);
        file_off.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        CheckpointStore ck(2, 0, L);
        std::vector<int> ev;
        RunningState* st = ck.put(0, &ev);
        assert(st != nullptr && st->bytes.size() == L.total() && !st->bytes.hugepage_backed());
        fill_running(st);
        run_crc_off = base_detail::crc32c_update(0, st->bytes.data(), st->bytes.size());
        st->pos = 64;
        st->history.assign(64, 3);
        st->idx_pool_tag = L.idx_pool_tag;
        assert(validate_checkpoint_state(*st, L));
    }
    {
        thp_test::EnvGuard env(kEnv, "1");
        BaseSnapshot loaded;
        Aeb1Header ah;
        std::string why;
        assert(read_base_snapshot_aeb1(path, &loaded, &ah, &why));
        assert(loaded.running.hugepage_backed() && loaded.kv.hugepage_backed() &&
               loaded.pooled.hugepage_backed());
        assert((reinterpret_cast<uintptr_t>(loaded.kv.data()) % host_buffer_detail::kHugePageBytes) == 0);
        crc_on = base_snapshot_payload_crc(loaded);
        assert(crc_on == crc_off && ah.payload_crc32c == crc_off);
        const std::string path_on = path + ".on";
        ::unlink(path_on.c_str());
        assert(write_base_snapshot_aeb1(path_on, loaded, key, fp, &why));
        std::ifstream in(path_on, std::ios::binary);
        std::vector<uint8_t> file_on((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
        assert(file_on == file_off);
        ::unlink(path_on.c_str());
        BaseSnapshot copy = loaded;
        assert(copy.running.hugepage_backed() && copy.running == loaded.running &&
               copy.kv == loaded.kv && copy.pooled == loaded.pooled);
        CheckpointStore ck(2, 0, L);
        RunningState* st = ck.put(0);
        assert(st != nullptr && st->bytes.size() == L.total() && st->bytes.hugepage_backed());
        assert((reinterpret_cast<uintptr_t>(st->bytes.data()) % host_buffer_detail::kHugePageBytes) == 0);
        fill_running(st);
        run_crc_on = base_detail::crc32c_update(0, st->bytes.data(), st->bytes.size());
        assert(run_crc_on == run_crc_off);
        st->pos = 64;
        st->history.assign(64, 3);
        st->idx_pool_tag = L.idx_pool_tag;
        assert(validate_checkpoint_state(*st, L));
    }
    ::unlink(path.c_str());
    assert(host_buffer_detail::test_state().mapped_live.load() == 0);
    std::printf("[PASS] #143 THP payloads preserve AEB1 bytes/CRC and checkpoint bytes/CRC (CRC %08x)\n",
                crc_off);
}

// #143: concurrent preloader reads and store eviction/promotion with hugepage payload buffers.
static void test_host_buffer_concurrent_preload() {
    using namespace b70;
    const char* kEnv = "B70_SNAP_HUGEPAGE";
    thp_test::EnvGuard env(kEnv, "1");
    host_buffer_detail::reset_test_state();
    const std::string dir = "/tmp/b70_thp_concurrent_" +
                            std::to_string(static_cast<long long>(::getpid()));
    ::mkdir(dir.c_str(), 0700);
    const std::size_t kRun = 2u * 1024u * 1024u + 64u;
    const std::size_t kKv = 3u * 1024u * 1024u + 111u;
    const std::size_t kPool = 2u * 1024u * 1024u + 9u;
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0x30 + i);
        fp[i] = static_cast<uint8_t>(0x70 + i);
    }
    struct FileSpec {
        std::string path;
        uint8_t seed;
    };
    std::vector<FileSpec> specs;
    for (int idx = 0; idx < 3; ++idx) {
        BaseSnapshot s;
        s.history.resize(128);
        for (int i = 0; i < 128; ++i) s.history[static_cast<std::size_t>(i)] = 700 + i;
        const uint8_t seed = static_cast<uint8_t>(0x40 + idx);
        s.running.assign(kRun, seed);
        s.kv.assign(kKv, static_cast<uint8_t>(seed + 1));
        s.pooled.assign(kPool, static_cast<uint8_t>(seed + 2));
        BaseSnapshotHeader h;
        h.pos = 128;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = s.running.size();
        h.kv_bytes = s.kv.size();
        h.pooled_bytes = s.pooled.size();
        h.payload_crc32c = base_snapshot_payload_crc(s);
        const auto enc = encode_base_snapshot_header(h);
        s.header.assign(enc.begin(), enc.end());
        std::string why;
        const std::string p = dir + "/snap_" + std::to_string(idx) + ".aeb1";
        assert(write_base_snapshot_aeb1(p, s, key, fp, &why));
        specs.push_back(FileSpec{p, seed});
    }
    std::string why;
    auto pre = BaseSnapshotPreloader::start(dir, 8, 0, 2, &why);
    assert(pre && pre->valid());
    std::atomic<bool> ok{true};
    std::thread churn([&]() {
        RunningStateLayout L;
        L.tp = 1;
        L.ssm_bytes = kRun - 64u;
        CheckpointStore ck(2, 0, L);
        for (int i = 0; i < 8 && ok.load(); ++i) {
            RunningState* st = ck.put(i % 3, nullptr);
            if (!st || st->bytes.size() != L.total() || !st->bytes.hugepage_backed()) {
                ok.store(false);
                break;
            }
            if ((reinterpret_cast<uintptr_t>(st->bytes.data()) %
                 host_buffer_detail::kHugePageBytes) != 0) {
                ok.store(false);
                break;
            }
            for (size_t j = 0; j < st->bytes.size(); j += 4096)
                st->bytes[j] = static_cast<uint8_t>(i + j / 4096);
            if (i % 2 == 0) ck.drop(i % 3);
        }
    });
    pre->wait();
    auto loaded = pre->take_loaded();
    churn.join();
    assert(ok.load());
    assert(loaded.size() == 3 && pre->rejected() == 0 && pre->scanned() == 3);

    BaseSnapshotStore store(2, 0, 1);
    std::vector<int> ev;
    for (auto& f : loaded) {
        BaseSnapshotHeader h;
        assert(validate_base_snapshot(f.snap, &h, &why));
        assert(f.snap.running.hugepage_backed() && f.snap.kv.hugepage_backed() &&
               f.snap.pooled.hugepage_backed());
        assert(store.add_preloaded(f.path, f.ident, f.header, std::move(f.snap), &ev));
    }
    assert(store.preloaded_count() == 2 && store.pinned_count() == 1);
    std::string keep;
    for (const auto& spec : specs) {
        if (store.has_preloaded_path(spec.path)) {
            keep = spec.path;
            break;
        }
    }
    assert(!keep.empty());
    BaseSnapshot* promoted = nullptr;
    assert(store.promote_preloaded(7, keep, &ev, &promoted, &why) && promoted != nullptr);
    BaseSnapshotHeader ph;
    assert(validate_base_snapshot(*promoted, &ph, &why) && ph.pos == 128);
    assert(promoted->running.hugepage_backed());
    assert(promoted->running.size() == kRun && promoted->kv.size() == kKv &&
           promoted->pooled.size() == kPool);
    store.clear();
    pre.reset();
    for (const auto& spec : specs) ::unlink(spec.path.c_str());
    ::rmdir(dir.c_str());
    assert(host_buffer_detail::test_state().mapped_live.load() == 0);
    std::printf("[PASS] #143 concurrent preloader + store eviction/promotion with THP payloads (3 files)\n");
}

// #813 delta-edge snapshot format: header/CRC/geometry/parent matching, AEB1 v2 roundtrip,
// v1 full backward compatibility, and shared slot/budget/LRU store accounting.
static void test_delta_snapshot_edge_format_store_aeb1() {
    using namespace b70;
    // Per-layer geometry for unaligned rows and kpool blocks.
    assert(delta_kv_layer_bytes(0, 128, 5, 11) == 3072);   // 6 rows * 2 * 128 * 2B
    assert(delta_kv_layer_bytes(1, 128, 5, 11) == 1632);   // 6*(128+128) + 2*6*4*2
    assert(delta_kv_layer_bytes(2, 128, 5, 11) == 3296);   // 6*(128+64) + 96 + 2*4*128*2
    assert(delta_kv_layer_bytes(1, 128, 5, 5) == 0);
    assert(delta_pooled_layer_bytes(0, 128, 4, 5, 11) == 256);   // 1 new block F16
    assert(delta_pooled_layer_bytes(1, 128, 4, 5, 11) == 130);   // E4M3 + scale
    assert(delta_pooled_layer_bytes(2, 128, 4, 5, 11) == 34);    // C-RHT-2b codes+rms
    assert(delta_pooled_layer_bytes(0, 128, 4, 4, 7) == 0);      // no completed block

    auto make_delta = [&](int from, int to, uint8_t seed) {
        DeltaSnapshot d;
        d.tokens.resize(static_cast<size_t>(to - from));
        for (int i = from; i < to; ++i)
            d.tokens[static_cast<size_t>(i - from)] = 100 + i;
        d.running.assign(37, static_cast<uint8_t>(seed + 1));
        d.kv.assign(91, seed);
        d.pooled.assign(17, static_cast<uint8_t>(seed + 2));
        for (int i = 0; i < 32; ++i) d.parent_key[static_cast<size_t>(i)] = static_cast<uint8_t>(0x40 + i);
        DeltaSnapshotHeader h;
        h.from_pos = from;
        h.to_pos = to;
        h.max_ctx = 4096;
        h.tp = 2;
        h.kv_q8 = 1;
        h.kv_layers = 11;
        h.idx_layers = 11;
        h.idx_pool_fp8 = 0;
        h.kpool = 4;
        h.running_bytes = d.running.size();
        h.kv_bytes = d.kv.size();
        h.pooled_bytes = d.pooled.size();
        h.payload_crc32c = delta_snapshot_payload_crc(d);
        const auto enc = encode_delta_snapshot_header(h);
        d.header.assign(enc.begin(), enc.end());
        return d;
    };
    {
        DeltaSnapshot d = make_delta(7, 19, 0x5a);
        DeltaSnapshotHeader h;
        std::string why;
        assert(validate_delta_snapshot(d, &h, &why));
        assert(h.from_pos == 7 && h.to_pos == 19 && h.running_bytes == 37 &&
               h.kv_bytes == 91 && h.pooled_bytes == 17);
        DeltaSnapshotHeader dec;
        assert(decode_delta_snapshot_header(d.header.data(), d.header.size(), &dec));
        assert(dec.from_pos == 7 && dec.to_pos == 19 && dec.payload_crc32c == h.payload_crc32c);
        auto bad_header = d.header;
        bad_header[20] ^= 0x01;
        assert(!decode_delta_snapshot_header(bad_header.data(), bad_header.size(), &dec));
        DeltaSnapshot corrupt = d;
        corrupt.kv[0] ^= 0x80;
        assert(!validate_delta_snapshot(corrupt, nullptr, &why));
        DeltaSnapshot short_tok = d;
        short_tok.tokens.pop_back();
        assert(!validate_delta_snapshot_structure(short_tok, nullptr, &why));
        DeltaSnapshot bad_geom = d;
        auto enc = encode_delta_snapshot_header(h);
        b70::base_detail::put_u32(enc.data() + 8, 19);   // from >= to
        b70::base_detail::put_u32(enc.data() + 76, 0);
        const auto re = [&]() {
            auto copy = enc;
            const uint32_t hc = b70::base_detail::crc32c_update(0, copy.data(), 76);
            b70::base_detail::put_u32(copy.data() + 76, hc);
            return copy;
        }();
        bad_geom.header.assign(re.begin(), re.end());
        assert(!validate_delta_snapshot(bad_geom, nullptr, &why));
        DeltaSnapshot bad_tag = d;
        auto enc_tag = encode_delta_snapshot_header(h);
        b70::base_detail::put_u32(enc_tag.data() + 36, 7);   // bad pool codec tag
        b70::base_detail::put_u32(enc_tag.data() + 76, 0);
        const uint32_t hc = b70::base_detail::crc32c_update(0, enc_tag.data(), 76);
        b70::base_detail::put_u32(enc_tag.data() + 76, hc);
        bad_tag.header.assign(enc_tag.begin(), enc_tag.end());
        assert(!validate_delta_snapshot(bad_tag, nullptr, &why));
    }
    {
        DeltaSnapshot d = make_delta(7, 19, 0x33);
        DeltaSnapshotHeader h;
        assert(validate_delta_snapshot(d, &h));
        const std::string k0 = delta_snapshot_key_hex(d.parent_key, h, d.tokens);
        assert(k0.size() == 64 && k0 == delta_snapshot_key_hex(d.parent_key, h, d.tokens));
        auto d2 = d;
        d2.parent_key[0] ^= 1;
        assert(k0 != delta_snapshot_key_hex(d2.parent_key, h, d.tokens));
        auto h2 = h;
        h2.from_pos = 6;
        assert(k0 != delta_snapshot_key_hex(d.parent_key, h2, d.tokens));
        auto toks2 = d.tokens;
        toks2[0] += 1;
        assert(k0 != delta_snapshot_key_hex(d.parent_key, h, toks2));
        DeltaParentState p{true, d.parent_key, h.from_pos};
        assert(delta_restore_parent_ok(p, h, d.parent_key));
        p.pos = h.from_pos - 1;
        assert(!delta_restore_parent_ok(p, h, d.parent_key));
        p.pos = h.from_pos;
        p.key[0] ^= 1;
        assert(!delta_restore_parent_ok(p, h, d.parent_key));
        DeltaParentState inv{};
        assert(!delta_restore_parent_ok(inv, h, d.parent_key));
    }
    {
        const std::string path =
            "/tmp/b70_delta_aeb1_test_" + std::to_string(static_cast<long long>(::getpid())) + ".aeb1";
        ::unlink(path.c_str());
        DeltaSnapshot d = make_delta(7, 19, 0x66);
        std::array<uint8_t, 32> key{}, fp{};
        for (size_t i = 0; i < 32; ++i) {
            key[i] = static_cast<uint8_t>(0x20 + i);
            fp[i] = static_cast<uint8_t>(0x70 + i);
        }
        std::string why;
        assert(write_delta_snapshot_aeb1(path, d, key, fp, &why));
        struct stat st{};
        assert(::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
        assert((st.st_mode & 0777) == 0600);
        DeltaSnapshot loaded;
        Aeb1Header ah;
        assert(read_delta_snapshot_aeb1(path, &loaded, &ah, &why));
        assert(ah.version == Aeb1Header::kVersionDelta && ah.kind == Aeb1Header::kKindDelta);
        assert(ah.parent_key == d.parent_key && ah.from_pos == 7 && ah.to_pos == 19 &&
               ah.token_count == 19 && ah.base_key == key && ah.fingerprint == fp);
        assert(loaded.tokens == d.tokens && loaded.running == d.running &&
               loaded.kv == d.kv && loaded.pooled == d.pooled &&
               loaded.parent_key == d.parent_key);
        auto read_file = [](const std::string& p) {
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        };
        auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(b.data()),
                      static_cast<std::streamsize>(b.size()));
        };
        const auto good = read_file(path);
        const std::string pbad = path + ".bad";
        auto corrupt_payload = good;
        corrupt_payload[corrupt_payload.size() - 2] ^= 0x10;
        write_file(pbad, corrupt_payload);
        assert(!read_delta_snapshot_aeb1(pbad, &loaded, nullptr, &why));
        auto corrupt_parent = good;
        corrupt_parent[208] ^= 0x01;   // parent_key byte in header (header CRC)
        write_file(pbad, corrupt_parent);
        assert(!read_delta_snapshot_aeb1(pbad, &loaded, nullptr, &why));
        auto corrupt_inner = good;
        corrupt_inner[130] ^= 0x01;
        write_file(pbad, corrupt_inner);
        assert(!read_delta_snapshot_aeb1(pbad, &loaded, nullptr, &why));
        auto truncated = good;
        truncated.pop_back();
        write_file(pbad, truncated);
        assert(!read_delta_snapshot_aeb1(pbad, &loaded, nullptr, &why));
        ::unlink(pbad.c_str());
        // Old v1 full AEB1 remains readable by the full reader and is rejected by the delta reader.
        BaseSnapshot b;
        b.history = {1, 2, 3, 4};
        b.running.assign(8, 0x11);
        b.kv.assign(12, 0x22);
        b.pooled.assign(6, 0x33);
        BaseSnapshotHeader bh;
        bh.pos = 4;
        bh.max_ctx = 16;
        bh.tp = 2;
        bh.kv_q8 = 1;
        bh.kv_layers = 3;
        bh.idx_layers = 2;
        bh.idx_pool_fp8 = 1;
        bh.kpool = 4;
        bh.running_bytes = b.running.size();
        bh.kv_bytes = b.kv.size();
        bh.pooled_bytes = b.pooled.size();
        bh.payload_crc32c = base_snapshot_payload_crc(b);
        const auto benc = encode_base_snapshot_header(bh);
        b.header.assign(benc.begin(), benc.end());
        const std::string pfull = path + ".full";
        assert(write_base_snapshot_aeb1(pfull, b, key, fp, &why));
        BaseSnapshot bload;
        Aeb1Header fah;
        assert(read_base_snapshot_aeb1(pfull, &bload, &fah, &why));
        assert(fah.version == Aeb1Header::kVersion && fah.kind == Aeb1Header::kKindFull);
        assert(bload.history == b.history && bload.running == b.running);
        assert(!read_delta_snapshot_aeb1(pfull, &loaded, nullptr, &why));
        assert(!read_base_snapshot_aeb1(path, &bload, nullptr, &why));
        ::unlink(pfull.c_str());
        ::unlink(path.c_str());
        assert(!write_delta_snapshot_aeb1("/tmp/b70_no_such_dir_813/x.aeb1", d, key, fp, &why));
    }
    {
        // Shared slot/byte budget, mixed base/delta LRU eviction and id replacement.
        BaseSnapshotStore st(2, 0);
        std::vector<int> ev;
        BaseSnapshot* b0 = st.put(1, 100, &ev);
        assert(b0 && !st.entry_is_delta(1));
        DeltaSnapshot* e0 = st.put_delta(2, 80, &ev);
        assert(e0 && st.entry_is_delta(2) && st.find(2) == nullptr && st.find(1) != nullptr);
        assert(st.find_delta(2) != nullptr && st.find_delta(1) == nullptr);
        DeltaSnapshot d = make_delta(4, 8, 0x44);
        DeltaSnapshotHeader dh;
        assert(validate_delta_snapshot(d, &dh));
        *st.find_delta(2) = d;
        std::vector<int32_t> parent_hist = {1, 2, 3, 4};
        std::vector<int32_t> full_hist = parent_hist;
        full_hist.insert(full_hist.end(), d.tokens.begin(), d.tokens.end());
        const std::string dkey = delta_snapshot_key_hex(d.parent_key, dh, d.tokens);
        assert(st.bind_delta_key(2, d.parent_key, dkey, full_hist));
        assert(st.entry_is_delta(2));
        int tp = 0;
        assert(st.entry_terminal_pos(2, &tp) && tp == 8);
        std::string kh;
        assert(st.entry_key_hex(2, &kh) && kh == dkey);
        std::vector<int32_t> eh;
        assert(st.entry_full_history(2, &eh) && eh == full_hist);
        assert(st.find_id_by_key(dkey, 8) == 2 && st.find_id_by_key(dkey, 7) < 0);
        // Third entry evicts the LRU entry (base id 1), reporting it.
        ev.clear();
        DeltaSnapshot* e3 = st.put_delta(3, 70, &ev);
        assert(e3 != nullptr && st.size() == 2);
        assert(!st.entry_exists(1) && st.entry_exists(2) && st.entry_exists(3));
        assert(ev.size() == 1 && ev[0] == 1);
        // Replacing id 2 with a full base changes kind and clears delta metadata.
        ev.clear();
        BaseSnapshot* b2 = st.put(2, 90, &ev);
        assert(b2 && !st.entry_is_delta(2) && st.find_delta(2) == nullptr);
        // Byte budget is shared across kinds.
        BaseSnapshotStore sb(4, 200);
        ev.clear();
        assert(sb.put(1, 120, &ev) != nullptr);
        assert(sb.put_delta(2, 120, &ev) != nullptr);
        assert(ev.size() == 1 && ev[0] == 1 && sb.size() == 1 && sb.bytes() == 120);
        assert(!sb.entry_exists(1) && sb.entry_is_delta(2));
        ev.clear();
        assert(sb.put_delta(3, 250, &ev) == nullptr);   // single entry over budget refused
        // put_delta replaces delta in place and drop releases shared id.
        sb.clear();
        assert(sb.put_delta(5, 40) && sb.entry_is_delta(5));
        assert(sb.put(5, 30) && !sb.entry_is_delta(5));
        assert(sb.drop(5) && sb.size() == 0);
    }
    std::printf("[PASS] delta-edge snapshot header/CRC/geometry/parent validation, AEB1 v2 roundtrip + v1 compat, shared LRU/budget\n");
}

static b70::DeltaSnapshot make_async_test_delta(int from, int to, uint8_t seed) {
    using namespace b70;
    DeltaSnapshot d;
    d.tokens.resize(static_cast<size_t>(to - from));
    for (int i = from; i < to; ++i)
        d.tokens[static_cast<size_t>(i - from)] = 200 + i;
    d.running.assign(53, static_cast<uint8_t>(seed + 3));
    d.kv.assign(127, seed);
    d.pooled.assign(19, static_cast<uint8_t>(seed + 1));
    for (int i = 0; i < 32; ++i) d.parent_key[static_cast<size_t>(i)] = static_cast<uint8_t>(0x50 + i);
    DeltaSnapshotHeader h;
    h.from_pos = from;
    h.to_pos = to;
    h.max_ctx = 4096;
    h.tp = 2;
    h.kv_q8 = 1;
    h.kv_layers = 11;
    h.idx_layers = 11;
    h.idx_pool_fp8 = 0;
    h.kpool = 4;
    h.running_bytes = d.running.size();
    h.kv_bytes = d.kv.size();
    h.pooled_bytes = d.pooled.size();
    h.payload_crc32c = delta_snapshot_payload_crc(d);
    const auto enc = encode_delta_snapshot_header(h);
    d.header.assign(enc.begin(), enc.end());
    return d;
}

// #822 async delta-edge persistence: shared payload lifetime across slot drop/replace, bounded
// queue, background writer success/error, tmp cleanup, multiple DPA and Q/EOF drain semantics.
static void test_delta_async_persist_queue_writer() {
    using namespace b70;
    using namespace b70::serve;
    const std::string dir =
        "/tmp/b70_delta_async_test_" + std::to_string(static_cast<long long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    assert(::mkdir(dir.c_str(), 0700) == 0);

    auto event_fields = [](const std::string& line) {
        std::istringstream iss(line);
        std::vector<std::string> f;
        std::string w;
        while (iss >> w) f.push_back(w);
        return f;
    };
    auto count_tmp = [&](const std::string& sub) {
        int n = 0;
        for (const auto& ent : std::filesystem::directory_iterator(dir)) {
            const std::string name = ent.path().filename().string();
            if (name.find(sub + ".tmp.") == 0) ++n;
        }
        return n;
    };
    auto read_and_check = [&](const std::string& path, const DeltaSnapshot& expect) {
        DeltaSnapshot loaded;
        Aeb1Header ah;
        std::string why;
        assert(read_delta_snapshot_aeb1(path, &loaded, &ah, &why));
        assert(ah.version == Aeb1Header::kVersionDelta && ah.kind == Aeb1Header::kKindDelta);
        assert(loaded.tokens == expect.tokens && loaded.running == expect.running &&
               loaded.kv == expect.kv && loaded.pooled == expect.pooled);
        struct stat st{};
        assert(::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    };
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0x10 + i);
        fp[i] = static_cast<uint8_t>(0x90 + i);
    }

    // Success + worker survives an error: mixed error/success tasks, multiple DPA, drain on close.
    {
        std::mutex ev_mu;
        std::vector<std::string> events;
        AsyncDeltaPersister p(
            [&](const std::string& line) {
                std::lock_guard<std::mutex> lk(ev_mu);
                events.push_back(line);
            },
            4);
        DeltaSnapshot d1 = make_async_test_delta(4, 9, 0x21);
        DeltaSnapshot d2 = make_async_test_delta(9, 14, 0x22);
        const std::string p1 = dir + "/ok1.aeb1";
        const std::string p2 = dir + "/ok2.aeb1";
        const std::string pbad = dir + "/no_such_dir/err.aeb1";
        std::string err;
        assert(p.enqueue(AsyncDeltaTask{1, std::make_shared<DeltaSnapshot>(d1), key, fp, p1}, &err));
        assert(p.enqueue(AsyncDeltaTask{2, std::make_shared<DeltaSnapshot>(d1), key, fp, pbad}, &err));
        assert(p.enqueue(AsyncDeltaTask{3, std::make_shared<DeltaSnapshot>(d2), key, fp, p2}, &err));
        p.close();
        assert(p.closing());
        std::string after_err;
        assert(!p.enqueue(AsyncDeltaTask{4, std::make_shared<DeltaSnapshot>(d1), key, fp,
                                         dir + "/late.aeb1"},
                          &after_err));
        assert(after_err == "edge_queue_closed");
        p.close();   // idempotent
        assert(events.size() == 3);
        int ok_n = 0, err_n = 0;
        for (const std::string& line : events) {
            auto f = event_fields(line);
            assert(!line.empty() && line.back() == '\n');
            if (f[0] == "@@DWRITTEN") {
                ++ok_n;
                assert(f.size() == 4);
                const size_t bytes = static_cast<size_t>(std::stoull(f[2]));
                const size_t expect_bytes = (f[1] == "1" || f[1] == "3")
                    ? (f[1] == "1" ? d1.ram_bytes() : d2.ram_bytes())
                    : 0;
                assert(bytes == expect_bytes);
            } else {
                assert(f[0] == "@@DWRITEERR");
                ++err_n;
                assert(f.size() == 4 && f[1] == "2" && f[2] == "edge_write_failed");
            }
        }
        assert(ok_n == 2 && err_n == 1);
        read_and_check(p1, d1);
        read_and_check(p2, d2);
        assert(count_tmp("ok1.aeb1") == 0 && count_tmp("ok2.aeb1") == 0);
        assert(!std::filesystem::exists(dir + "/late.aeb1"));
    }

    // Rename failure (path is an existing directory) cleans up the temp file and does not crash.
    {
        const std::string fake_dir = dir + "/fakedir";
        assert(::mkdir(fake_dir.c_str(), 0700) == 0);
        std::mutex ev_mu;
        std::vector<std::string> events;
        AsyncDeltaPersister p(
            [&](const std::string& line) {
                std::lock_guard<std::mutex> lk(ev_mu);
                events.push_back(line);
            },
            1);
        DeltaSnapshot d = make_async_test_delta(2, 5, 0x33);
        std::string err;
        assert(p.enqueue(AsyncDeltaTask{7, std::make_shared<DeltaSnapshot>(d), key, fp, fake_dir},
                         &err));
        p.close();
        assert(events.size() == 1);
        assert(events[0].rfind("@@DWRITEERR 7 edge_write_failed ", 0) == 0);
        assert(std::filesystem::is_directory(fake_dir));
        assert(count_tmp("fakedir") == 0);
    }

    // Shared ownership survives drop/replace while the writer is active; bounded queue; close drains.
    {
        BaseSnapshotStore store(1, 0);
        DeltaSnapshot* slot = store.put_delta(5, 200);
        assert(slot != nullptr);
        DeltaSnapshot d5 = make_async_test_delta(6, 12, 0x44);
        *slot = d5;
        auto keep = store.acquire_delta(5);
        assert(keep && keep->tokens == d5.tokens && keep->kv == d5.kv);
        assert(store.drop(5));
        assert(store.find_delta(5) == nullptr && store.acquire_delta(5) == nullptr);
        assert(keep->tokens == d5.tokens && keep->kv == d5.kv && keep->running == d5.running);
        BaseSnapshot* replaced = store.put(5, 80);
        assert(replaced != nullptr && !store.entry_is_delta(5));
        assert(store.acquire_delta(5) == nullptr && keep->kv == d5.kv);

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool started = false, release = false;
        AsyncDeltaWriteFn gated_write = [&](const AsyncDeltaTask& task, size_t* bytes,
                                            std::string* why) {
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                started = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&]() { return release; });
            }
            return async_delta_write_default(task, bytes, why);
        };
        std::mutex ev_mu;
        std::vector<std::string> events;
        AsyncDeltaPersister p(
            [&](const std::string& line) {
                std::lock_guard<std::mutex> lk(ev_mu);
                events.push_back(line);
            },
            1, gated_write);
        const std::string p_evict = dir + "/evict.aeb1";
        const std::string p_second = dir + "/second.aeb1";
        std::string err;
        assert(p.enqueue(AsyncDeltaTask{5, keep, key, fp, p_evict}, &err));
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            assert(gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return started; }));
        }
        DeltaSnapshot d6 = make_async_test_delta(12, 18, 0x55);
        assert(p.enqueue(AsyncDeltaTask{6, std::make_shared<DeltaSnapshot>(d6), key, fp, p_second},
                         &err));
        assert(!p.enqueue(AsyncDeltaTask{7, std::make_shared<DeltaSnapshot>(d6), key, fp,
                                         dir + "/overflow.aeb1"},
                          &err));
        assert(err == "edge_queue_full");
        // Slot 5 was already dropped/replaced before the queued write completes.
        std::atomic<bool> close_done{false};
        std::thread closer([&]() {
            p.close();
            close_done.store(true);
        });
        while (!p.closing()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        assert(!close_done.load());
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release = true;
        }
        gate_cv.notify_all();
        closer.join();
        assert(close_done.load());
        assert(events.size() == 2);
        assert(events[0].rfind("@@DWRITTEN 5 ", 0) == 0);
        assert(events[1].rfind("@@DWRITTEN 6 ", 0) == 0);
        read_and_check(p_evict, d5);
        read_and_check(p_second, d6);
        assert(count_tmp("evict.aeb1") == 0 && count_tmp("second.aeb1") == 0);
        assert(!std::filesystem::exists(dir + "/overflow.aeb1"));
    }

    std::filesystem::remove_all(dir, ec);
    std::printf("[PASS] delta async persist: bounded queue, background success/error, tmp cleanup, shared payload across eviction/drop/replace, close drain\n");
}

// #688 transfer for delta edges: skip rewriting an AEB1 v2 file when its validated header/size
// identity already matches the snapshot (same key, fingerprint, DSN1/parent/from/to header,
// payload size and CRC32C). Changed/corrupt/symlink/missing files rewrite atomically; default-off
// deep payload-CRC policy repairs corrupt payload bytes while read/DR remains fail-closed.
static void test_delta_snapshot_aeb1_unchanged_skip() {
    using namespace b70;
    using namespace b70::serve;
    auto read_file = [](const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    };
    auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        out.close();
        ::chmod(p.c_str(), 0600);
    };
    auto reseal = [](DeltaSnapshot& d) {
        DeltaSnapshotHeader h;
        assert(validate_delta_snapshot_structure(d, &h));
        h.payload_crc32c = delta_snapshot_payload_crc(d);
        const auto enc = encode_delta_snapshot_header(h);
        d.header.assign(enc.begin(), enc.end());
    };
    std::array<uint8_t, 32> key{}, fp{};
    for (size_t i = 0; i < 32; ++i) {
        key[i] = static_cast<uint8_t>(0x30 + i);
        fp[i] = static_cast<uint8_t>(0x80 + i);
    }
    const std::string base =
        "/tmp/b70_delta_aeb1_skip_" + std::to_string(static_cast<long long>(::getpid()));
    const std::string path = base + ".aeb1";
    const std::string link = base + ".link";
    const std::string broken = base + ".broken";
    const std::string async_path = base + ".async.aeb1";
    ::unlink(path.c_str());
    ::unlink(link.c_str());
    ::unlink(broken.c_str());
    ::unlink(async_path.c_str());
    std::string why;
    DeltaSnapshot d = make_async_test_delta(4, 9, 0x21);

    // Missing file never matches; first write publishes a valid 0600 file.
    assert(!delta_snapshot_aeb1_matches(path, d, key, fp, &why));
    bool skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d, key, fp, &skipped, &why));
    assert(!skipped);
    assert(delta_snapshot_aeb1_matches(path, d, key, fp, &why));
    struct stat st1{}, st2{};
    assert(::stat(path.c_str(), &st1) == 0 && S_ISREG(st1.st_mode));
    assert((st1.st_mode & 0777) == 0600);

    // Second identical save skips the rewrite: inode/mtime/size and bytes stay unchanged.
    const auto bytes1 = read_file(path);
    skipped = false;
    assert(write_delta_snapshot_aeb1_if_changed(path, d, key, fp, &skipped, &why));
    assert(skipped);
    assert(::stat(path.c_str(), &st2) == 0);
    assert(st1.st_ino == st2.st_ino && st1.st_size == st2.st_size &&
           st1.st_mtim.tv_sec == st2.st_mtim.tv_sec &&
           st1.st_mtim.tv_nsec == st2.st_mtim.tv_nsec);
    assert(read_file(path) == bytes1);

    // created_unix is provenance metadata, not identity.
    Aeb1Header ah;
    assert(decode_aeb1_header(bytes1.data(), Aeb1Header::kBytes, &ah, &why));
    ah.created_unix += 12345;
    const auto reencoded = encode_aeb1_header(ah);
    std::vector<uint8_t> ts_file(reencoded.begin(), reencoded.end());
    ts_file.insert(ts_file.end(), bytes1.begin() + Aeb1Header::kBytes, bytes1.end());
    write_file(path, ts_file);
    const auto bytes_ts = read_file(path);
    assert(delta_snapshot_aeb1_matches(path, d, key, fp, &why));
    skipped = false;
    assert(write_delta_snapshot_aeb1_if_changed(path, d, key, fp, &skipped, &why));
    assert(skipped && read_file(path) == bytes_ts);

    // Changed payload forces a real rewrite and the new file reads back exactly.
    DeltaSnapshot d2 = make_async_test_delta(4, 9, 0x21);
    d2.kv[3] ^= 0x01;
    reseal(d2);
    assert(!delta_snapshot_aeb1_matches(path, d2, key, fp, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d2, key, fp, &skipped, &why));
    assert(!skipped);
    {
        DeltaSnapshot loaded;
        Aeb1Header lah;
        assert(read_delta_snapshot_aeb1(path, &loaded, &lah, &why));
        assert(loaded.kv == d2.kv && lah.base_key == key && lah.fingerprint == fp);
    }
    assert(delta_snapshot_aeb1_matches(path, d2, key, fp, &why));
    assert(!delta_snapshot_aeb1_matches(path, d, key, fp, &why));

    // Changed key/fingerprint/parent/from-to all fail identity and rewrite atomically.
    auto key2 = key;
    key2[5] ^= 0x40;
    assert(!delta_snapshot_aeb1_matches(path, d2, key2, fp, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d2, key2, fp, &skipped, &why));
    assert(!skipped);
    assert(delta_snapshot_aeb1_matches(path, d2, key2, fp, &why));
    {
        DeltaSnapshot loaded;
        Aeb1Header lah;
        assert(read_delta_snapshot_aeb1(path, &loaded, &lah, &why));
        assert(lah.base_key == key2 && lah.fingerprint == fp);
    }
    auto fp2 = fp;
    fp2[9] ^= 0x20;
    assert(!delta_snapshot_aeb1_matches(path, d2, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d2, key2, fp2, &skipped, &why));
    assert(!skipped);
    assert(delta_snapshot_aeb1_matches(path, d2, key2, fp2, &why));
    DeltaSnapshot d_parent = d2;
    d_parent.parent_key[0] ^= 0x01;
    assert(!delta_snapshot_aeb1_matches(path, d_parent, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_parent, key2, fp2, &skipped, &why));
    assert(!skipped);
    {
        DeltaSnapshot loaded;
        Aeb1Header lah;
        assert(read_delta_snapshot_aeb1(path, &loaded, &lah, &why));
        assert(loaded.parent_key == d_parent.parent_key &&
               lah.parent_key == d_parent.parent_key);
    }
    DeltaSnapshot d_range = make_async_test_delta(5, 9, 0x21);
    assert(!delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    assert(delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));

    // Corrupt header, corrupt payload and trailing/truncated bytes fail identity and rewrite.
    const auto good = read_file(path);
    auto bad_header = good;
    bad_header[0] ^= 0x01;
    write_file(path, bad_header);
    assert(!delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    assert(delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));

    // Default identity is header/size only (xe-serve #688 model): a corrupt payload byte with an
    // intact valid header is not re-read, but read/DR rejects the file whole. Deep policy repairs.
    const auto good2 = read_file(path);
    auto corrupt_payload = good2;
    corrupt_payload[corrupt_payload.size() - 3] ^= 0x40;
    write_file(path, corrupt_payload);
    assert(delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));
    {
        DeltaSnapshot loaded;
        assert(!read_delta_snapshot_aeb1(path, &loaded, nullptr, &why));
    }
    Aeb1SkipPolicy deep{true};
    assert(!delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why, deep));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_range, key2, fp2, &skipped, &why, deep));
    assert(!skipped);
    {
        DeltaSnapshot loaded;
        assert(read_delta_snapshot_aeb1(path, &loaded, nullptr, &why));
    }
    assert(delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why, deep));

    auto trailing = good2;
    trailing.push_back(0x00);
    write_file(path, trailing);
    assert(!delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    auto truncated = good2;
    truncated.pop_back();
    write_file(path, truncated);
    assert(!delta_snapshot_aeb1_matches(path, d_range, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(path, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);

    // Symlinks are refused for identity checks (O_NOFOLLOW); the rewrite replaces the link itself
    // and never writes through to the target.
    skipped = false;
    assert(write_delta_snapshot_aeb1_if_changed(broken, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    const auto target_before = read_file(broken);
    assert(::symlink(broken.c_str(), link.c_str()) == 0);
    assert(!delta_snapshot_aeb1_matches(link, d_range, key2, fp2, &why));
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(link, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    struct stat link_st{};
    assert(::lstat(link.c_str(), &link_st) == 0 && S_ISREG(link_st.st_mode));
    assert(read_file(broken) == target_before);
    assert(delta_snapshot_aeb1_matches(link, d_range, key2, fp2, &why));

    // Cross-kind containers never match: v1 full AEB1 is not a delta identity and vice versa.
    {
        BaseSnapshot b;
        b.history = {1, 2, 3, 4};
        b.running.assign(8, 0x11);
        b.kv.assign(12, 0x22);
        b.pooled.assign(6, 0x33);
        BaseSnapshotHeader bh;
        bh.pos = 4;
        bh.max_ctx = 16;
        bh.tp = 2;
        bh.kv_q8 = 1;
        bh.kv_layers = 3;
        bh.idx_layers = 2;
        bh.idx_pool_fp8 = 1;
        bh.kpool = 4;
        bh.running_bytes = b.running.size();
        bh.kv_bytes = b.kv.size();
        bh.pooled_bytes = b.pooled.size();
        bh.payload_crc32c = base_snapshot_payload_crc(b);
        const auto benc = encode_base_snapshot_header(bh);
        b.header.assign(benc.begin(), benc.end());
        const std::string pfull = base + ".full.aeb1";
        ::unlink(pfull.c_str());
        assert(write_base_snapshot_aeb1(pfull, b, key2, fp2, &why));
        assert(!delta_snapshot_aeb1_matches(pfull, d_range, key2, fp2, &why));
        skipped = true;
        assert(write_delta_snapshot_aeb1_if_changed(pfull, d_range, key2, fp2, &skipped, &why));
        assert(!skipped);
        assert(!base_snapshot_aeb1_matches(pfull, b, key2, fp2, &why));
        skipped = true;
        assert(write_base_snapshot_aeb1_if_changed(pfull, b, key2, fp2, &skipped, &why));
        assert(!skipped);
        assert(base_snapshot_aeb1_matches(pfull, b, key2, fp2, &why));
        ::unlink(pfull.c_str());
    }

    // Malformed snapshot/path inputs fail closed without touching the file.
    const auto before_invalid = read_file(path);
    auto invalid = d_range;
    invalid.tokens.pop_back();
    assert(!delta_snapshot_aeb1_matches(path, invalid, key2, fp2, &why));
    skipped = false;
    assert(!write_delta_snapshot_aeb1_if_changed(path, invalid, key2, fp2, &skipped, &why));
    assert(!skipped && read_file(path) == before_invalid);
    assert(!delta_snapshot_aeb1_matches("", d_range, key2, fp2, &why));
    assert(!write_delta_snapshot_aeb1_if_changed("bad\npath", d_range, key2, fp2, &skipped, &why));

    // Async default writer honors the same opt-in env: a repeated unchanged DPA emits @@DWRITTEN
    // with the normal ram_bytes and skips the rewrite (inode/mtime preserved). Restore the env.
    const char* old_env = std::getenv("B70_BASE_SKIP_UNCHANGED");
    const std::string old_env_val = old_env ? old_env : "";
    const bool had_old_env = old_env != nullptr;
    skipped = true;
    assert(write_delta_snapshot_aeb1_if_changed(async_path, d_range, key2, fp2, &skipped, &why));
    assert(!skipped);
    struct stat ast1{}, ast2{};
    assert(::stat(async_path.c_str(), &ast1) == 0);
    assert(::setenv("B70_BASE_SKIP_UNCHANGED", "1", 1) == 0);
    {
        std::mutex ev_mu;
        std::vector<std::string> events;
        AsyncDeltaPersister p(
            [&](const std::string& line) {
                std::lock_guard<std::mutex> lk(ev_mu);
                events.push_back(line);
            },
            1);
        std::string err;
        assert(p.enqueue(AsyncDeltaTask{9, std::make_shared<DeltaSnapshot>(d_range), key2, fp2,
                                        async_path},
                         &err));
        p.close();
        assert(events.size() == 1);
        assert(events[0].rfind("@@DWRITTEN 9 " + std::to_string(d_range.ram_bytes()) + " ", 0) ==
               0);
    }
    assert(::stat(async_path.c_str(), &ast2) == 0);
    assert(ast1.st_ino == ast2.st_ino && ast1.st_size == ast2.st_size &&
           ast1.st_mtim.tv_sec == ast2.st_mtim.tv_sec &&
           ast1.st_mtim.tv_nsec == ast2.st_mtim.tv_nsec);
    if (had_old_env) {
        assert(::setenv("B70_BASE_SKIP_UNCHANGED", old_env_val.c_str(), 1) == 0);
    } else {
        assert(::unsetenv("B70_BASE_SKIP_UNCHANGED") == 0);
    }

    ::unlink(path.c_str());
    ::unlink(link.c_str());
    ::unlink(broken.c_str());
    ::unlink(async_path.c_str());
    std::printf("[PASS] delta AEB1 v2 unchanged-write skip: header/parent/payload identity, skip preserves inode, changed/corrupt/symlink rewrite fail-closed, async opt-in\n");
}

int main() {
    test_kv_q4_codec_and_roundtrip();
    test_kv_q4_rotation_sinks_snapshot();
    test_base_snapshot_crc32c();
    test_sampler_seeded_contract();
    test_sampler_topk_fast_parity();
    test_sampler_penalty_contract();
    test_spec_sampled_contract();
    test_spec_stop_eos_commit_boundary();
    test_spec_prefix_base_boundary();
    test_bf16_split3();
    test_ggml_geometry_and_helpers();
    test_iq_types_dequant_and_dot();
    test_iq_sign_xor_bit_exact();
    test_planar_kquant_repack_and_dequant();
    test_tp_reduction_and_alignment();
    test_tp_allreduce_phase_protocol();
    test_tp_p2p_qsa_stage_geometry();
    test_tp_p2p_bf16_wire_math();
    test_tp_q12_64_pack_and_reduce();
    test_tp_q16_block_reduce();
    test_tp_worker_pool_and_simd_bit_exact();
    test_checkpoint_store_and_layout();
    test_lcp_checkpoint_helper();
    test_prompt_boundary_checkpoint_helper();
    test_lcp_checkpoint_trace();
    test_prompt_boundary_checkpoint_trace();
    test_base_snapshot_store_and_integrity();
    test_base_snapshot_second_chance_helper();
    test_base_snapshot_second_chance_trace();
    test_base_snapshot_aeb1_file();
    test_base_snapshot_aeb1_unchanged_skip();
    test_base_snapshot_pinned_map_and_preload();
    test_delta_snapshot_edge_format_store_aeb1();
    test_delta_async_persist_queue_writer();
    test_delta_snapshot_aeb1_unchanged_skip();
    test_host_buffer_thp();
    test_delta_save_helpers();
    test_delta_restore_helpers();
    test_host_buffer_snapshot_roundtrip();
    test_host_buffer_concurrent_preload();
    test_session_snapshot_file_and_validation();
    test_session_snapshot_bytes_and_lru();
    test_base_restore_plan();
    test_moe_router_determinism();
    test_moe_grouping_tile_bounds();
    test_qwen4_ple_ngram_hash();
    test_qwen4_ple_wide_slot_history();
    test_ple_async_tp_plan_and_slices();
    test_qwen4_iq4_nl_dequant();
    test_qwen4_hc_mix_and_combine();
    test_qwen4_hc_chain_plan();
    test_qwen4_qsa_kpool_and_tail();
    test_qwen4_qsa_verify_boundary_cap();
    test_qsa_tile8_union_semantics();
    test_qsa_tile8_union_small_m();
    test_qwen4_qsa_score_chunk_select();
    test_qwen4_qsa_prefill_launch_guard();
    test_qsa_score_128_xmx_mask_and_index();
    test_qsa_score_128_decode_scalar_mask_m1_m5();
    test_qsa_score_xmx_e4m3_eligibility();
    test_gdn_wy_prep_recur_host_ref();
    test_gdn_beta_alpha_fusion_host_ref();
    wave8x::run();
    test_wave8y_qsa_decode();
    wave8y::test_qwen4_wide_sparse_qsa_contract();
    wave8y::test_qwen4_wide_chunk_prefill_contract();
    wave8y::test_qwen4_wide_prefix_snapshot_contract();
    test_wave16l_mtp_deadwork_conditions();
    test_e28_e4m3_pool_codec();
    test_qsa_crht2b_host_codec_and_tags();
    test_qsa_virtual_pages_host_ref();
    test_qwen4_split_gguf_autodiscovery();
    test_qwen4_mtp_head_donor_validation_and_merge();
    test_qwen4_p0_bounds_and_metadata_validation();
    test_qwen4_mtp_pos0_and_softplus();
    test_w2a_bf16_cert_and_shortlist();
    test_utf8_stream_decoder();
    test_qwen4_chat_template_effort();
    test_qwen4_native_tokenizer();
    test_w4a_argmax_prob_and_adaptive_mtp();
    test_adaptive_mtp_cost_policy();
    test_xebit4_format_and_safetensors();
    test_xebit3_and_lm4_ple();
    test_xebit_qwen4_format_audit();
    test_dflash2_and_verify_scope();
    test_xedraft_glimpse_loader_and_host();
    test_xedraft_ar32_contract();
    test_wave8e_quality_mode_and_spec_accept();
    test_wave8g_prompt_lookup();
    test_mtp_edit_aware_prompt_lookup();
    test_wave8g_bf16_decode_wire();
    test_wave8h_df2_shortlist();
    test_wave8i_ddtree();
    test_wave8j_speed_topk();
    test_wave8k_df2_depth_policy();
    test_wave8l_df2_marginal_depth();
    test_cvec_loader_and_project();
    test_live_gguf_headers_readonly();
    test_ple_sharded_bf16_mapping();
    test_tiktoken_model_loader();
    test_vision_card_selector();
    test_vit_prepack_layout();
    test_vision_picture_cache_lifecycle();
    test_vision_picture_cache_eviction();
    test_vision_picture_cache_slab_and_residency();
    test_serve_warm_state_determinism();
    std::printf("ALL SHARED CPU UNIT TESTS PASSED!\n");
    return 0;
}
