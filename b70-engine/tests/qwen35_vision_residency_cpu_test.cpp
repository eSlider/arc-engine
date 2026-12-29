// qwen35_vision_residency_cpu_test.cpp — host-only validation for the ViT weight-residency planner
// (--vision-residency vram|ram). No GPU, no SYCL: the planner is pure arithmetic over VisionResidencyConfig.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror b70-engine/tests/qwen35_vision_residency_cpu_test.cpp -o /tmp/qwen35_vision_residency_cpu_test
//   /tmp/qwen35_vision_residency_cpu_test
#include "../src/models/qwen35_vision_residency.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name.c_str());
        ++failures;
    }
}

template <class Fn>
bool throws_saying(Fn&& fn, const std::string& needle) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
}

void test_parser() {
    using b70::q35_vision::VisionResidency;
    check(b70::q35_vision::parse_vision_residency("vram", "--vision-residency") == VisionResidency::Device,
          "parser: vram selects device residency");
    check(b70::q35_vision::parse_vision_residency("ram", "--vision-residency") == VisionResidency::HostRam,
          "parser: ram selects host-RAM residency");
    check(std::string(b70::q35_vision::vision_residency_name(VisionResidency::Device)) == "vram" &&
              std::string(b70::q35_vision::vision_residency_name(VisionResidency::HostRam)) == "ram",
          "parser: residency names round-trip to the accepted spellings");
    for (const char* bad : {"", "VRAM", "RAM", " ram", "ram ", "host", "pinned", "nvme", "auto", "vram,ram"}) {
        check(throws_saying(
                  [&] { (void)b70::q35_vision::parse_vision_residency(bad, "--vision-residency"); },
                  "--vision-residency must be vram or ram"),
              std::string("parser fail-closed: rejects '") + bad + "'");
    }
    check(throws_saying([] { (void)b70::q35_vision::parse_vision_residency("nvme", "B70_QWEN4_VISION_RESIDENCY"); },
                        "B70_QWEN4_VISION_RESIDENCY must be vram or ram (got 'nvme')"),
          "parser fail-closed: the error names the source and rejected value");
}

void test_geometry_gate() {
    using namespace b70::q35_vision;
    VisionResidencyConfig ok;
    bool accepted = true;
    try {
        (void)plan_host_weights(ok);
    } catch (...) {
        accepted = false;
    }
    check(accepted, "geometry: the default Qwen3-VL vision shape is supported");

    struct Variant {
        const char* name;
        VisionResidencyConfig cfg;
    };
    std::vector<Variant> bad;
    auto add = [&](const char* name, auto mutate) {
        VisionResidencyConfig c;
        mutate(c);
        bad.push_back({name, c});
    };
    add("depth 0", [](auto& c) { c.depth = 0; });
    add("hidden 1153", [](auto& c) { c.hidden = 1153; c.heads = 16; });
    add("head_dim 6", [](auto& c) { c.hidden = 96; c.heads = 16; });
    add("patch 0", [](auto& c) { c.patch = 0; });
    add("merge 0", [](auto& c) { c.merge = 0; });
    add("projection 0", [](auto& c) { c.projection = 0; });
    add("max_tokens 4097", [](auto& c) { c.max_tokens = 4097; });
    for (const auto& v : bad) {
        const std::string label = std::string("geometry fail-closed: rejects ") + v.name;
        check(throws_saying([&] { (void)plan_host_weights(v.cfg); }, "qwen35 vision residency"),
              label + " (host layout)");
        check(throws_saying([&] { (void)plan_scratch(v.cfg); }, "qwen35 vision residency"),
              label + " (scratch plan)");
    }
}

void test_host_layout_default() {
    using namespace b70::q35_vision;
    const VisionResidencyConfig cfg;
    const HostWeightLayout l = plan_host_weights(cfg);
    const auto stem = stem_tensors(cfg);
    const auto block = block_tensors(cfg);
    const auto merger = merger_tensors(cfg);

    check(l.stem.count() == 5 && l.block.count() == 12 && l.merger.count() == 6,
          "layout: 5 + 12 + 6 tensors per group (GPU preproc)");
    check(stem[0].bytes() == 7077888 && stem[1].bytes() == 3538944 && stem[2].bytes() == 4608 &&
              stem[3].bytes() == 10616832 && stem[4].bytes() == 165888,
          "layout: stem holds patch pair 7,077,888 B, patch sum 3,538,944 B, bias 4,608 B, "
          "position 10,616,832 B, axis 165,888 B");
    check(block[2].bytes() == 7962624 && block[4].bytes() == 2654208 && block[8].bytes() == 9916416 &&
              block[10].bytes() == 9916416 && block[9].bytes() == 17216,
          "layout: block matrix sizes follow (3DD, DD, DI, ID) F16 elements");
    check(merger[2].bytes() == 42467328 && merger[4].bytes() == 18874368,
          "layout: merger matrices are (4D)^2 and O*4D F16 elements");

    check(l.stem.bytes == 21404160, "layout: stem group is 21,404,160 B");
    check(l.block.bytes == 30508352, "layout: block group is 30,508,352 B");
    check(l.merger.bytes == 61377536, "layout: merger group is 61,377,536 B");
    check(l.stem_offset == 0 && l.blocks_offset == l.stem.bytes &&
              l.merger_offset == l.blocks_offset + 27 * l.block.bytes,
          "layout: buffer is [stem | 27 blocks | merger]");
    check(l.total_bytes == 906507200, "layout: default host buffer is 906,507,200 B");
    check(l.arena_bytes == l.merger.bytes && l.arena_bytes == 61377536,
          "layout: arena is the largest group (58.5 MiB merger)");

    auto check_group = [&](const GroupLayout& g, const std::vector<TensorSpec>& specs, const char* name) {
        bool ok = g.count() == specs.size();
        size_t expected_offset = 0;
        for (size_t i = 0; ok && i < specs.size(); ++i) {
            ok = g.offset[i] == expected_offset && g.size[i] == specs[i].bytes() &&
                 g.offset[i] % kWeightAlign == 0;
            expected_offset += align_up(specs[i].bytes(), kWeightAlign);
        }
        ok = ok && g.bytes == expected_offset && g.bytes % kWeightAlign == 0;
        check(ok, std::string("layout: ") + name + " offsets are 64-byte aligned in tensor order");
    };
    check_group(l.stem, stem, "stem");
    check_group(l.block, block, "block");
    check_group(l.merger, merger, "merger");
}

void test_layout_types_and_alignment() {
    using namespace b70::q35_vision;
    VisionResidencyConfig f32;
    f32.block_matrix = {VisionWeightType::F32, VisionWeightType::F32, VisionWeightType::F32, VisionWeightType::F32};
    f32.merger_matrix = {VisionWeightType::F32, VisionWeightType::F32};
    const HostWeightLayout l32 = plan_host_weights(f32);
    check(l32.block.bytes == 60958016, "layout F32: one block is 60,958,016 B");
    check(l32.merger.bytes == 122719232, "layout F32: merger is 122,719,232 B");
    check(l32.arena_bytes == l32.merger.bytes, "layout F32: arena is the largest group (merger)");
    check(l32.total_bytes == 21404160 + 27 * 60958016 + 122719232, "layout F32: total host bytes");
    check(f32.block_matrix.up == VisionWeightType::F32, "layout F32: block matrix dtype is carried through");

    VisionResidencyConfig bf16;
    bf16.block_matrix = {VisionWeightType::BF16, VisionWeightType::BF16, VisionWeightType::BF16, VisionWeightType::BF16};
    bf16.merger_matrix = {VisionWeightType::BF16, VisionWeightType::BF16};
    const HostWeightLayout lbf16 = plan_host_weights(bf16);
    check(lbf16.total_bytes == plan_host_weights(VisionResidencyConfig{}).total_bytes,
          "layout BF16: same byte sizes as F16");

    VisionResidencyConfig mixed;
    mixed.block_matrix.qkv = VisionWeightType::F32;
    mixed.projection = 2051;  // bias 8204 B is not a multiple of 64
    const HostWeightLayout lmixed = plan_host_weights(mixed);
    const auto merger = merger_tensors(mixed);
    const size_t bias_bytes = merger[5].bytes();
    check(bias_bytes == 8204, "layout mixed: projection bias is 8204 B");
    check(lmixed.merger.offset[5] % kWeightAlign == 0 && lmixed.merger.bytes % kWeightAlign == 0,
          "layout mixed: a non-64-byte tensor is still 64-byte aligned and padded at the group tail");
    // The 8204 B tail is rounded up to 8256 B after the previous tensors.
    const size_t expected_mixed = align_up(4608, 64) + align_up(4608, 64) + align_up(42467328, 64) +
                                  align_up(18432, 64) + align_up(18902016, 64) + align_up(8204, 64);
    check(lmixed.merger.bytes == expected_mixed && lmixed.merger.bytes == 61405248,
          "layout mixed: group bytes round every tensor up to 64 B");

    VisionResidencyConfig cpu_preproc;
    cpu_preproc.gpu_preproc = false;
    const HostWeightLayout lcpu = plan_host_weights(cpu_preproc);
    check(lcpu.stem.count() == 3 && lcpu.stem.bytes == 10621440,
          "layout CPU preproc: stem has 3 tensors and is 10,621,440 B");
    check(lcpu.total_bytes == 906507200 - 10616832 - 165888,
          "layout CPU preproc: host buffer omits the device position and axis tables");

    VisionResidencyConfig tensor_cfg;
    tensor_cfg.block_matrix.qkv = VisionWeightType::F32;
    tensor_cfg.block_matrix.down = VisionWeightType::F32;
    const auto bt = block_tensors(tensor_cfg);
    check(bt[2].bytes() == 3 * 1152 * 1152 * 4 && bt[10].bytes() == 4304 * 1152 * 4 &&
              bt[4].bytes() == 1152 * 1152 * 2,
          "layout types: each block matrix uses its own GGUF dtype");
}

void test_scratch_and_vram() {
    using namespace b70::q35_vision;
    const VisionResidencyConfig cfg;
    const ScratchPlan s = plan_scratch(cfg);
    const size_t np = 576 * 2 * 2;
    const size_t expected = (np * 768 + np * 1152 + np * 1152 + np * 1152 + np * 3 * 1152 + np * 1152 +
                             np * 4304 + np * 36 + np * 36 + 576 * 2048) * sizeof(float);
    check(s.patches == np && s.total_bytes() == expected && s.total_bytes() == 126443520,
          "scratch: ten persistent F32 buffers total 126,443,520 B");
    check(s.pix == np * 768 * 4 && s.qkv == np * 3 * 1152 * 4 && s.ff == np * 4304 * 4 &&
              s.out == 576 * 2048 * 4,
          "scratch: individual buffers match the encoder's max-picture sizes");

    const HostWeightLayout l = plan_host_weights(cfg);
    check(vision_persistent_vram_bytes(cfg, VisionResidency::Device) == 1032950720,
          "vram: persistent bytes equal weights + scratch (1,032,950,720 B)");
    check(vision_peak_vram_bytes(cfg, VisionResidency::Device) == 1032950720,
          "vram: peak equals persistent bytes");
    check(vision_transient_vram_bytes(cfg, VisionResidency::Device) == 0,
          "vram: no transient arena");
    check(vision_persistent_vram_bytes(cfg, VisionResidency::HostRam) == 126443520,
          "ram: persistent bytes are only the encode scratch");
    check(vision_transient_vram_bytes(cfg, VisionResidency::HostRam) == l.arena_bytes,
          "ram: transient VRAM is the arena");
    check(vision_peak_vram_bytes(cfg, VisionResidency::HostRam) == 126443520 + l.arena_bytes &&
              vision_peak_vram_bytes(cfg, VisionResidency::HostRam) == 187821056,
          "ram: peak VRAM is scratch + 58.5 MiB arena (187,821,056 B)");
}

void test_host_ram_check() {
    using namespace b70::q35_vision;
    const HostWeightLayout layout = plan_host_weights(VisionResidencyConfig{});
    const uint64_t need = uint64_t(layout.total_bytes) + kHostRamHeadroomBytes;
    check(!throws_saying([&] { check_host_ram_available(layout, need); }, ""),
          "host RAM: exactly the weights plus 1 GiB headroom is enough");
    check(throws_saying([&] { check_host_ram_available(layout, need - 1); },
                        "Fail-closed: --vision-residency ram needs"),
          "host RAM fail-closed: one byte short is rejected");
    check(throws_saying([&] { check_host_ram_available(layout, 512ULL << 20); },
                        "use --vision-residency vram"),
          "host RAM fail-closed: the error names the vram fallback");
    check(throws_saying([&] { check_host_ram_available(layout, 512ULL << 20); },
                        "MemAvailable is 512 MiB"),
          "host RAM fail-closed: the error reports MemAvailable in MiB");
    check(!throws_saying([&] { check_host_ram_available(layout, 0); }, ""),
          "host RAM: an unreported MemAvailable skips the check");
}

}  // namespace

int main() {
    test_parser();
    test_geometry_gate();
    test_host_layout_default();
    test_layout_types_and_alignment();
    test_scratch_and_vram();
    test_host_ram_check();
    if (failures == 0) {
        std::printf("all qwen35 vision residency CPU checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "%d qwen35 vision residency CPU check(s) failed\n", failures);
    return 1;
}
