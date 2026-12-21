#pragma once
// shared/vit_pack.hpp — host-only 16-bit ViT weight packing to the Xe2 XMX
// DPAS B-tile layout used by shared/xe2_vit_ops.hpp.
//
// The raw GEMM loads a 16-channel x 16-K weight tile through a hardware 2D LSC
// transpose load on every encode. Packing the immutable weight once at load
// stores the exact bytes DPAS consumes, so the kernel can read each tile with
// one contiguous 512-byte block load. Tile layout:
//   [row_block][k_block][k_pair p (0..7)][channel n (0..15)][2 halfs]
// with weight element (r, k) = raw[(row_block*16 + n)*cols + k_block*16 + 2*p + j].
// The two halfs of a k pair stay adjacent, matching the VNNI-2 B order.

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace b70::vit_pack {

inline constexpr size_t dpas_b_tile_elems = 256;
inline constexpr size_t dpas_b_tile_bytes = dpas_b_tile_elems * 2;

// Packs a row-major 16-bit (F16/BF16 bits) matrix [rows][cols] into DPAS B
// tiles. rows and cols must be positive multiples of 16. Bit-exact reorder.
inline std::vector<uint16_t> pack_dpas_b_16(const uint16_t* w, int rows, int cols) {
    if (!w || rows <= 0 || cols <= 0 || (rows & 15) != 0 || (cols & 15) != 0)
        throw std::invalid_argument("vit_pack: 16-bit DPAS packing needs rows/cols multiples of 16");
    const size_t rb = size_t(rows / 16), kb = size_t(cols / 16);
    std::vector<uint16_t> out(size_t(rows) * size_t(cols));
    for (size_t r = 0; r < rb; ++r) {
        for (size_t k = 0; k < kb; ++k) {
            uint16_t* tile = out.data() + (r * kb + k) * dpas_b_tile_elems;
            for (int p = 0; p < 8; ++p) {
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* src = w + (r * 16 + size_t(n)) * size_t(cols) + k * 16 + size_t(2 * p);
                    uint16_t* dst = tile + size_t(p * 16 + n) * 2;
                    dst[0] = src[0];
                    dst[1] = src[1];
                }
            }
        }
    }
    return out;
}

}  // namespace b70::vit_pack
