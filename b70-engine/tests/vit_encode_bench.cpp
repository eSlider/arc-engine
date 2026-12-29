// b70-engine/tests/vit_encode_bench.cpp — standalone Qwen35/Qwen4 ViT encode benchmark.
//
// Loads only the mmproj (no text model), encodes a deterministic synthetic RGB
// picture twice sizes: 1024x768 (a typical screenshot/downscaled crop) and
// 512x512, and reports cold-geometry vs warm-geometry encode latency, VRAM and
// an output digest. Optional output file stores the raw F32 rows for bitwise
// A/B comparisons between raw-weight and prepacked-weight builds.
//
// Build (AOT G21):
//   source /opt/intel/oneapi/setvars.sh
//   eval "$(OCLOC_DIR=./.ocloc bash scripts/bootstrap-ocloc.sh)"
//   icpx -fsycl -O2 -std=c++20 -fsycl-targets=intel_gpu_bmg_g21 \
//        -I shared b70-engine/tests/vit_encode_bench.cpp -o /tmp/vit_encode_bench
// Run:
//   /tmp/vit_encode_bench <mmproj.gguf> <card> [rows.bin]

#include "../src/models/qwen35_vision.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint8_t> make_rgb(int w, int h, int seed) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3;
            const int checker = ((x / 16) ^ (y / 16)) & 1;
            p[0] = uint8_t((x * 255 / std::max(1, w - 1) + checker * 37 + seed * 13) & 255);
            p[1] = uint8_t((y * 255 / std::max(1, h - 1) + checker * 71 + seed * 29) & 255);
            p[2] = uint8_t(((x + y) * 255 / std::max(1, w + h - 2) + seed * 53) & 255);
        }
    }
    return rgb;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <mmproj.gguf> <card> [rows.bin]\n", argv[0]);
        return 2;
    }
    const std::string mmproj = argv[1];
    const int card = std::atoi(argv[2]);
    const std::string out_path = argc > 3 ? argv[3] : "";
    const auto gpus = b70::enumerate_intel_gpus();
    if (card < 0 || size_t(card) >= gpus.size()) {
        std::fprintf(stderr, "need Intel GPU %d, found %zu\n", card, gpus.size());
        return 2;
    }
    b70::q35_vision::VisionResidency residency = b70::q35_vision::VisionResidency::Device;
    try {
        if (const char* r = std::getenv("B70_QWEN4_VISION_RESIDENCY"); r && *r)
            residency = b70::q35_vision::parse_vision_residency(r, "B70_QWEN4_VISION_RESIDENCY");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vit_encode_bench: %s\n", e.what());
        return 2;
    }
    b70::DeviceContext dc(gpus[size_t(card)], card, false, nullptr);
    auto free_vram_mib = [&]() -> long {
        if (!dc.dev.has(sycl::aspect::ext_intel_free_memory)) return -1;
        return long(dc.dev.get_info<sycl::ext::intel::info::device::free_memory>() >> 20);
    };
    const auto t0 = std::chrono::steady_clock::now();
    b70::q35_vision::Encoder enc(mmproj, dc, 2048, nullptr, residency);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* prepack_env = std::getenv("B70_VIT_PREPACK");
    std::printf("LOAD_S=%.3f DEVICE_BYTES=%zu PREPACK=%d FAST_FP16=%d RESIDENCY=%s HOST_WEIGHT_BYTES=%zu "
                "ARENA_BYTES=%zu FREE_VRAM_MIB=%ld\n",
                load_s, enc.device_bytes(),
                (prepack_env && std::atoi(prepack_env) != 0) ? 1 : 0, b70::vit_fast_fp16_enabled() ? 1 : 0,
                b70::q35_vision::vision_residency_name(residency), enc.host_weight_bytes(), enc.arena_bytes(),
                free_vram_mib());
    std::ofstream out;
    if (!out_path.empty()) {
        out.open(out_path, std::ios::binary | std::ios::trunc);
        if (!out) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 1; }
    }
    const int widths[2] = {1024, 512};
    const int heights[2] = {768, 512};
    for (int s = 0; s < 2; ++s) {
        const int w = widths[s], h = heights[s];
        const auto rgb = make_rgb(w, h, s + 1);
        std::vector<float> rows;
        const auto a0 = std::chrono::steady_clock::now();
        const int nrows = enc.encode(rgb.data(), rgb.size(), w, h, rows, nullptr);
        const double cold_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        const std::string digest = b70::sha256_hex(rows.data(), rows.size() * sizeof(float));
        std::printf("SIZE=%dx%d ROWS=%d COLD_WALL_S=%.6f COLD_LAST_S=%.6f DIGEST=%s\n", w, h, nrows,
                    cold_wall, enc.last_seconds(), digest.c_str());
        if (out) {
            const uint32_t hdr[2] = {uint32_t(nrows), 0};
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(float)));
        }
        std::vector<double> wall, gpu;
        for (int i = 0; i < 15; ++i) {
            const auto a = std::chrono::steady_clock::now();
            enc.encode(rgb.data(), rgb.size(), w, h, rows, nullptr);
            wall.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
            gpu.push_back(enc.last_seconds());
        }
        std::sort(wall.begin(), wall.end());
        std::sort(gpu.begin(), gpu.end());
        const std::string warm_digest = b70::sha256_hex(rows.data(), rows.size() * sizeof(float));
        std::printf("SIZE=%dx%d WARM_WALL_MEDIAN_S=%.6f WARM_WALL_MIN_S=%.6f WARM_LAST_MEDIAN_S=%.6f DIGEST=%s "
                    "FREE_VRAM_MIB=%ld\n",
                    w, h, median(wall), wall.front(), median(gpu), warm_digest.c_str(), free_vram_mib());
    }
    return 0;
}
