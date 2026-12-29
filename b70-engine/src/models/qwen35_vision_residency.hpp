#pragma once
// GPU-free residency planner for the Qwen35/Qwen4 vision encoder (qwen3vl_merger ViT).
//
// --vision-residency vram (default) uploads every ViT tensor once and keeps it in VRAM for the process lifetime.
// --vision-residency ram keeps the weights in one host-RAM buffer and copies one group at a time (stem, one
// transformer block, merger) through a small VRAM arena while an image encodes. No vision weight stays in VRAM
// between images. B70_QWEN4_VISION_RESIDENCY is the environment default when the flag is absent.
//
// Every byte count the runtime depends on is planned here without SYCL or a GPU: the host layout with 64-byte
// aligned tensors, the arena size (largest group), the persistent encode scratch, the peak VRAM of one encode and
// the host-RAM headroom check. b70-engine/tests/qwen35_vision_residency_cpu_test.cpp checks it against
// hand-computed values.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::q35_vision {

inline constexpr int max_tokens_limit = 4096;   // merged rows per picture at most

// Where the ViT weights live between two images.
enum class VisionResidency { Device, HostRam };

inline const char* vision_residency_name(VisionResidency r) {
    return r == VisionResidency::HostRam ? "ram" : "vram";
}

// Accepts exactly "vram" or "ram". Empty, padded, other-case and unknown values fail closed.
inline VisionResidency parse_vision_residency(const std::string& text, const std::string& source) {
    if (text == "vram") return VisionResidency::Device;
    if (text == "ram") return VisionResidency::HostRam;
    throw std::runtime_error(source + " must be vram or ram (got '" + text + "')");
}

// Tensor element type as stored in the mmproj GGUF. Only the three dtypes the loader accepts are planned.
enum class VisionWeightType : uint8_t { F32, F16, BF16 };

inline size_t vision_weight_type_bytes(VisionWeightType t) {
    return t == VisionWeightType::F32 ? 4u : 2u;
}

inline const char* vision_weight_type_name(VisionWeightType t) {
    switch (t) {
        case VisionWeightType::F32: return "F32";
        case VisionWeightType::F16: return "F16";
        case VisionWeightType::BF16: return "BF16";
    }
    return "?";
}

inline size_t vision_tensor_bytes(VisionWeightType t, uint64_t elements) {
    const size_t width = vision_weight_type_bytes(t);
    if (elements > uint64_t(std::numeric_limits<size_t>::max() / width))
        throw std::runtime_error("qwen35 vision residency: tensor size overflow");
    return size_t(elements) * width;
}

struct VisionMatrixTypes {
    VisionWeightType qkv = VisionWeightType::F16;
    VisionWeightType o = VisionWeightType::F16;
    VisionWeightType up = VisionWeightType::F16;
    VisionWeightType down = VisionWeightType::F16;
};

struct VisionMergerTypes {
    VisionWeightType mm0 = VisionWeightType::F16;
    VisionWeightType mm2 = VisionWeightType::F16;
};

struct VisionResidencyConfig {
    int depth = 27;
    int hidden = 1152;
    int heads = 16;
    int intermediate = 4304;
    int projection = 2048;
    int patch = 16;
    int merge = 2;
    int grid = 48;
    int max_tokens = 576;
    bool gpu_preproc = true;
    VisionMatrixTypes block_matrix{};
    VisionMergerTypes merger_matrix{};
};

inline constexpr size_t kWeightAlign = 64;

inline size_t align_up(size_t bytes, size_t alignment) {
    if (alignment == 0 || (bytes > std::numeric_limits<size_t>::max() - alignment + 1))
        throw std::runtime_error("qwen35 vision residency: alignment overflow");
    return (bytes + alignment - 1) / alignment * alignment;
}

inline int64_t checked_product(std::initializer_list<int64_t> factors) {
    int64_t out = 1;
    for (int64_t f : factors) {
        if (f < 0 || (f != 0 && out > std::numeric_limits<int64_t>::max() / f))
            throw std::runtime_error("qwen35 vision residency: dimension product overflow");
        out *= f;
    }
    return out;
}

inline void validate_vision_config(const VisionResidencyConfig& cfg) {
    if (cfg.depth < 1 || cfg.hidden < 1 || cfg.heads < 1 || cfg.intermediate < 1 || cfg.projection < 1 ||
        cfg.patch < 1 || cfg.merge < 1 || cfg.grid < 1 || cfg.max_tokens < 1 ||
        cfg.max_tokens > max_tokens_limit)
        throw std::runtime_error("qwen35 vision residency: invalid vision geometry");
    if (cfg.hidden % cfg.heads != 0)
        throw std::runtime_error("qwen35 vision residency: hidden size is not a multiple of head count");
    const int head_dim = cfg.hidden / cfg.heads;
    if (head_dim % 4 != 0)
        throw std::runtime_error("qwen35 vision residency: each head needs two equal sets of rotary pairs");
    checked_product({cfg.grid, cfg.grid, cfg.hidden});
    checked_product({cfg.hidden, cfg.merge, cfg.merge});
    checked_product({cfg.patch, cfg.patch, 3});
    checked_product({cfg.max_tokens, cfg.merge, cfg.merge});
}

// One tensor of an upload unit: its element type and element count. The planned byte length is exact.
struct TensorSpec {
    VisionWeightType type = VisionWeightType::F16;
    uint64_t elements = 0;
    size_t bytes() const { return vision_tensor_bytes(type, elements); }
};

// One upload unit of the ram path: ordered tensors, each padded to kWeightAlign.
struct GroupLayout {
    std::vector<size_t> offset; // byte offset of tensor i from the start of the group
    std::vector<size_t> size;   // planned byte length of tensor i
    size_t bytes = 0;           // size of the group including the padding of its last tensor
    size_t count() const { return offset.size(); }
};

// Layout of the host buffer: [stem | block 0 .. block depth-1 | merger]. Every block has the same layout.
struct HostWeightLayout {
    GroupLayout stem;    // patch_w2, patch_w, patch_b, position table, RoPE axis table (F32 uploads)
    GroupLayout block;   // ln1/ln2, qkv, out, up, down weights (GGUF dtype) and F32 biases
    GroupLayout merger;  // post_ln, mm.0, mm.2 weights (GGUF dtype) and F32 biases
    size_t stem_offset = 0;
    size_t blocks_offset = 0;
    size_t merger_offset = 0;
    size_t total_bytes = 0;
    size_t arena_bytes = 0;   // VRAM arena: the largest of the three groups
};

// Tensor shapes in the exact order the encoder fills each group. The patch convolution is summed and paired
// on the host into F32 buffers (patch_w and patch_w2); its GGUF source dtype therefore does not change their
// size. Position and axis tables are dequantized to F32; the latter two only live on the device when GPU
// preproc is enabled (the CPU preproc path keeps the position table in host memory).
inline std::vector<TensorSpec> stem_tensors(const VisionResidencyConfig& cfg) {
    const uint64_t D = uint64_t(cfg.hidden);
    const uint64_t KP = uint64_t(checked_product({3, cfg.patch, cfg.patch}));
    const uint64_t HALF = uint64_t(cfg.hidden / cfg.heads / 2);
    std::vector<TensorSpec> t;
    t.push_back({VisionWeightType::F32, 2u * D * KP});            // patch_w2 (temporal pair)
    t.push_back({VisionWeightType::F32, D * KP});                 // patch_w (summed)
    t.push_back({VisionWeightType::F32, D});                      // patch_b
    if (cfg.gpu_preproc) {
        t.push_back({VisionWeightType::F32, uint64_t(checked_product({cfg.grid, cfg.grid, cfg.hidden}))});
        t.push_back({VisionWeightType::F32, uint64_t(checked_product({cfg.max_tokens, cfg.merge})) * HALF});
    }
    return t;
}

inline std::vector<TensorSpec> block_tensors(const VisionResidencyConfig& cfg) {
    const uint64_t D = uint64_t(cfg.hidden);
    const uint64_t I = uint64_t(cfg.intermediate);
    const auto F32 = VisionWeightType::F32;
    return {
        {F32, D},                                       // ln1.weight
        {F32, D},                                       // ln1.bias
        {cfg.block_matrix.qkv, 3u * D * D},             // attn_qkv.weight
        {F32, 3u * D},                                  // attn_qkv.bias
        {cfg.block_matrix.o, D * D},                    // attn_out.weight
        {F32, D},                                       // attn_out.bias
        {F32, D},                                       // ln2.weight
        {F32, D},                                       // ln2.bias
        {cfg.block_matrix.up, D * I},                   // ffn_up.weight
        {F32, I},                                       // ffn_up.bias
        {cfg.block_matrix.down, I * D},                 // ffn_down.weight
        {F32, D},                                       // ffn_down.bias
    };
}

inline std::vector<TensorSpec> merger_tensors(const VisionResidencyConfig& cfg) {
    const uint64_t D = uint64_t(cfg.hidden);
    const uint64_t M = uint64_t(checked_product({cfg.hidden, cfg.merge, cfg.merge}));
    const uint64_t O = uint64_t(cfg.projection);
    const auto F32 = VisionWeightType::F32;
    return {
        {F32, D},                                       // post_ln.weight
        {F32, D},                                       // post_ln.bias
        {cfg.merger_matrix.mm0, M * M},                 // mm.0.weight
        {F32, M},                                       // mm.0.bias
        {cfg.merger_matrix.mm2, M * O},                 // mm.2.weight
        {F32, O},                                       // mm.2.bias
    };
}

inline GroupLayout make_group(const std::vector<TensorSpec>& tensors) {
    GroupLayout g;
    g.offset.reserve(tensors.size());
    g.size.reserve(tensors.size());
    size_t off = 0;
    for (const auto& t : tensors) {
        const size_t bytes = t.bytes();
        g.offset.push_back(off);
        g.size.push_back(bytes);
        const size_t aligned = align_up(bytes, kWeightAlign);
        if (off > std::numeric_limits<size_t>::max() - aligned)
            throw std::runtime_error("qwen35 vision residency: group size overflow");
        off += aligned;
    }
    g.bytes = off;
    return g;
}

inline HostWeightLayout plan_host_weights(const VisionResidencyConfig& cfg) {
    validate_vision_config(cfg);
    HostWeightLayout l;
    l.stem = make_group(stem_tensors(cfg));
    l.block = make_group(block_tensors(cfg));
    l.merger = make_group(merger_tensors(cfg));
    l.stem_offset = 0;
    l.blocks_offset = l.stem.bytes;
    if (l.block.bytes > 0 && size_t(cfg.depth) > (std::numeric_limits<size_t>::max() - l.blocks_offset) / l.block.bytes)
        throw std::runtime_error("qwen35 vision residency: block layout overflow");
    l.merger_offset = l.blocks_offset + l.block.bytes * size_t(cfg.depth);
    if (l.merger_offset > std::numeric_limits<size_t>::max() - l.merger.bytes)
        throw std::runtime_error("qwen35 vision residency: host layout overflow");
    l.total_bytes = l.merger_offset + l.merger.bytes;
    l.arena_bytes = std::max({l.stem.bytes, l.block.bytes, l.merger.bytes});
    return l;
}

// Persistent device scratch the encoder allocates for the largest allowed picture; it mirrors the ten F32
// buffers in Encoder's constructor and stays allocated across encodes in both residencies.
struct ScratchPlan {
    size_t max_tokens = 0;
    size_t patches = 0;
    size_t pix = 0;        // d_pix: [patches][3*patch*patch]
    size_t hidden = 0;     // d_x: [patches][hidden]
    size_t pos_cache = 0;  // d_pos_cache: [patches][hidden]
    size_t xn = 0;         // d_xn: [patches][hidden]
    size_t qkv = 0;        // d_qkv: [patches][3*hidden]
    size_t att = 0;        // d_att: [patches][hidden]
    size_t ff = 0;         // d_ff: [patches][max(intermediate, hidden)]
    size_t cs = 0;         // d_cs: [patches][head_dim/2]
    size_t sn = 0;         // d_sn: [patches][head_dim/2]
    size_t out = 0;        // d_out: [max_tokens][projection]
    size_t total_bytes() const {
        return pix + hidden + pos_cache + xn + qkv + att + ff + cs + sn + out;
    }
};

inline ScratchPlan plan_scratch(const VisionResidencyConfig& cfg) {
    validate_vision_config(cfg);
    const size_t np = size_t(checked_product({cfg.max_tokens, cfg.merge, cfg.merge}));
    const size_t D = size_t(cfg.hidden);
    const size_t I = size_t(cfg.intermediate);
    const size_t KP = size_t(checked_product({3, cfg.patch, cfg.patch}));
    const size_t HALF = size_t(cfg.hidden / cfg.heads / 2);
    const size_t O = size_t(cfg.projection);
    const size_t f32 = sizeof(float);
    ScratchPlan s;
    s.max_tokens = size_t(cfg.max_tokens);
    s.patches = np;
    s.pix = np * KP * f32;
    s.hidden = np * D * f32;
    s.pos_cache = np * D * f32;
    s.xn = np * D * f32;
    s.qkv = np * 3 * D * f32;
    s.att = np * D * f32;
    s.ff = np * std::max(I, D) * f32;
    s.cs = np * HALF * f32;
    s.sn = np * HALF * f32;
    s.out = size_t(cfg.max_tokens) * O * f32;
    return s;
}

// VRAM one ram encode holds on top of the persistent scratch while the arena is alive.
inline size_t vision_transient_vram_bytes(const VisionResidencyConfig& cfg, VisionResidency residency) {
    if (residency == VisionResidency::Device) return 0;
    return plan_host_weights(cfg).arena_bytes;
}

// Peak VRAM of an attached encoder: vram keeps every weight resident; ram only requests the arena per encode.
inline size_t vision_peak_vram_bytes(const VisionResidencyConfig& cfg, VisionResidency residency) {
    const HostWeightLayout w = plan_host_weights(cfg);
    const size_t scratch = plan_scratch(cfg).total_bytes();
    return residency == VisionResidency::Device ? w.total_bytes + scratch : scratch + w.arena_bytes;
}

inline size_t vision_persistent_vram_bytes(const VisionResidencyConfig& cfg, VisionResidency residency) {
    const HostWeightLayout w = plan_host_weights(cfg);
    const size_t scratch = plan_scratch(cfg).total_bytes();
    return residency == VisionResidency::Device ? w.total_bytes + scratch : scratch;
}

// Host RAM the ram path leaves free after it pins the weights. Linux overcommits, so without this check an
// allocation that does not fit can succeed and the page touch that follows ends in the OOM killer.
inline constexpr uint64_t kHostRamHeadroomBytes = 1ULL << 30;

// Fails closed when the host cannot hold the weights. mem_available_bytes == 0 means the host did not report
// MemAvailable; the check is skipped then.
inline void check_host_ram_available(const HostWeightLayout& layout, uint64_t mem_available_bytes) {
    if (mem_available_bytes == 0) return;
    const uint64_t need = uint64_t(layout.total_bytes) + kHostRamHeadroomBytes;
    if (mem_available_bytes < need) {
        const auto mib = [](uint64_t b) { return std::to_string(b >> 20); };
        throw std::runtime_error("Fail-closed: --vision-residency ram needs " + mib(uint64_t(layout.total_bytes)) +
                                 " MiB of host RAM plus " + mib(kHostRamHeadroomBytes) +
                                 " MiB headroom, but MemAvailable is " + mib(mem_available_bytes) +
                                 " MiB. Free host RAM or use --vision-residency vram");
    }
}

// MemAvailable in bytes from /proc/meminfo, 0 when the host does not report it.
inline uint64_t read_mem_available_bytes() {
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        uint64_t result = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                if (kb <= std::numeric_limits<uint64_t>::max() / 1024ULL) result = uint64_t(kb) * 1024ULL;
                break;
            }
        }
        std::fclose(f);
        return result;
    }
#endif
    return 0;
}

}  // namespace b70::q35_vision
