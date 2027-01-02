// gguf_fail_closed_guards_cpu_test.cpp — host-only checks for GGUF fail-closed guards:
//   - split MoE gate/up tensor type/shape validation (mixed GGML types are rejected)
//   - M-RoPE rope.section_order policy for qwen4exp (warn missing, reject invalid/conflicting)
//
// Build + run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -DB70_SHARED_HOST_ONLY -I shared
//       b70-engine/tests/gguf_fail_closed_guards_cpu_test.cpp -o /tmp/gguf_fail_closed_guards_cpu_test
//   /tmp/gguf_fail_closed_guards_cpu_test

#define B70_SHARED_HOST_ONLY 1
#include "gguf.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace b70;

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

TensorInfo make_tensor(const std::string& name, uint32_t type, uint32_t n_dims = 3,
                       uint64_t ne0 = 256, uint64_t ne1 = 16, uint64_t ne2 = 4, uint64_t ne3 = 1) {
    TensorInfo t;
    t.name = name;
    t.type = type;
    t.n_dims = n_dims;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    return t;
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

void test_split_moe_pair_guard() {
    const uint32_t same_types[] = {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_BF16, GGML_IQ2_XS, GGML_IQ3_S};
    for (uint32_t t : same_types) {
        const TensorInfo gate = make_tensor("blk.3.ffn_gate_exps.weight", t);
        const TensorInfo up = make_tensor("blk.3.ffn_up_exps.weight", t);
        std::string err;
        try {
            require_matching_split_moe_gate_up(gate, up);
        } catch (const std::exception& e) {
            err = e.what();
        }
        check(err.empty(), std::string("same-type split gate/up rejected: ") + ggml_type_name(t) + " (" + err + ")");
    }

    const std::pair<uint32_t, uint32_t> mixed[] = {
        {GGML_Q4_K, GGML_Q5_K},     {GGML_Q5_K, GGML_Q6_K},   {GGML_Q6_K, GGML_Q8_0},
        {GGML_BF16, GGML_Q4_K},     {GGML_Q4_0, GGML_Q8_0},   {GGML_IQ2_XS, GGML_IQ3_S},
        {GGML_IQ1_S, GGML_Q4_K},    {GGML_XEBIT4, GGML_Q4_K},
    };
    for (const auto& p : mixed) {
        TensorInfo gate = make_tensor("blk.7.ffn_gate_exps.weight", p.first);
        TensorInfo up = make_tensor("blk.7.ffn_up_exps.weight", p.second);
        std::string err;
        try {
            require_matching_split_moe_gate_up(gate, up);
        } catch (const std::runtime_error& e) {
            err = e.what();
        }
        const std::string label = std::string(ggml_type_name(p.first)) + "/" + ggml_type_name(p.second);
        check(has(err, "Unsupported mixed split MoE gate/up tensor types") && has(err, gate.name) &&
                  has(err, up.name) && has(err, ggml_type_name(p.first)) && has(err, ggml_type_name(p.second)),
              "mixed split gate/up rejected with both names/types: " + label + " (" + err + ")");
    }

    // Shape validation is independent of the type pair, including when types also differ.
    struct ShapeCase {
        const char* label;
        TensorInfo gate, up;
    };
    const ShapeCase shape_cases[] = {
        {"n_dims", make_tensor("g", GGML_Q4_K, 3), make_tensor("u", GGML_Q4_K, 2)},
        {"ne0", make_tensor("g", GGML_Q4_K), make_tensor("u", GGML_Q4_K, 3, 128)},
        {"ne1", make_tensor("g", GGML_Q4_K), make_tensor("u", GGML_Q4_K, 3, 256, 8)},
        {"ne2", make_tensor("g", GGML_Q4_K), make_tensor("u", GGML_Q4_K, 3, 256, 16, 2)},
        {"ne3", make_tensor("g", GGML_Q4_K), make_tensor("u", GGML_Q4_K, 3, 256, 16, 4, 2)},
        {"mixed+shape", make_tensor("g", GGML_Q5_K), make_tensor("u", GGML_IQ1_S, 3, 256, 8)},
    };
    for (const auto& c : shape_cases) {
        std::string err;
        try {
            require_matching_split_moe_gate_up(c.gate, c.up);
        } catch (const std::runtime_error& e) {
            err = e.what();
        }
        check(has(err, "Mismatched split MoE gate/up tensor shape") && has(err, c.gate.name) && has(err, c.up.name),
              std::string("shape mismatch rejected: ") + c.label + " (" + err + ")");
    }
}

void test_rope_section_order_policy() {
    const std::vector<int> sections = {11, 11, 10, 0};
    const std::unordered_map<std::string, std::string> none;
    const std::unordered_map<std::string, std::string> ok{{"qwen4exp.rope.section_order", "zyxt"}};
    const std::unordered_map<std::string, std::string> conflict{{"qwen4exp.rope.section_order", "xyzt"}};

    check(is_mrope_section_order_arch("qwen4exp"), "arch qwen4exp is checked");
    for (const char* arch : {"llama", "gemma4", "qwen3", "qwen35", "qwen35moe", "qwen3moe", ""})
        check(!is_mrope_section_order_arch(arch), std::string("arch not checked: ") + arch);

    // Empty dimension_sections or an architecture that does not consume M-RoPE sections: not applicable.
    check(check_mrope_section_order("qwen4exp", {}, conflict).status == RopeSectionOrderStatus::Ok,
          "qwen4exp without dimension_sections is ok");
    check(check_mrope_section_order("qwen35", sections, conflict).status == RopeSectionOrderStatus::Ok,
          "non-qwen4exp with sections is not applicable");
    check(check_mrope_section_order("llama", sections, conflict).status == RopeSectionOrderStatus::Ok,
          "llama with sections is not applicable");

    const auto missing = check_mrope_section_order("qwen4exp", sections, none);
    check(missing.status == RopeSectionOrderStatus::WarnDefaultZyxt && has(missing.message, "qwen4exp.rope.section_order") &&
              has(missing.message, "missing") && has(missing.message, "zyxt"),
          "missing section_order warns default zyxt");
    const auto good = check_mrope_section_order("qwen4exp", sections, ok);
    check(good.status == RopeSectionOrderStatus::Ok && good.message.empty(), "section_order zyxt accepted");
    const auto bad = check_mrope_section_order("qwen4exp", sections, conflict);
    check(bad.status == RopeSectionOrderStatus::Conflict && has(bad.message, "qwen4exp.rope.section_order") &&
              has(bad.message, "zyxt") && has(bad.message, "xyzt"),
          "conflicting section_order rejected");

    const std::string invalid[] = {
        "",           " zyxt",       "zyxt ",        "zy\txt",      "zyxt\n",     "zyxt\r\n",
        std::string("zy\0xt", 5), "\x01zyxt", "\x7f", "\x1b[31m", "zyxt;id", "../zyxt",
        "zyxt=1",     "\"zyxt\"",   "'zyxt'",       "\xC3\xA9",    std::string(1, static_cast<char>(0xFF)),
        std::string(65, 'q'),
    };
    for (const std::string& s : invalid) {
        const std::unordered_map<std::string, std::string> meta{{"qwen4exp.rope.section_order", s}};
        const auto r = check_mrope_section_order("qwen4exp", sections, meta);
        check(!is_valid_rope_section_order_ident(s), "invalid ident rejected: len=" + std::to_string(s.size()));
        check(r.status == RopeSectionOrderStatus::InvalidString && has(r.message, "invalid section_order string"),
              "invalid section_order rejected: len=" + std::to_string(s.size()));
    }
    check(is_valid_rope_section_order_ident("zyxt") && is_valid_rope_section_order_ident("A-Z_0.9-x") &&
              is_valid_rope_section_order_ident(std::string(64, 'q')),
          "valid section_order idents accepted");
}

// Minimal synthetic GGUF writer for load-time integration checks.
struct TestTensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;
};

void write_gguf(const std::filesystem::path& path, const std::vector<TestTensor>& tensors,
                bool with_sections, std::optional<std::string> section_order) {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    auto pod = [&](auto v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto str = [&](const std::string& s) {
        pod(static_cast<uint64_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto kv_key_str = [&](const std::string& k, const std::string& v) {
        str(k);
        pod(uint32_t(8));
        str(v);
    };
    auto kv_key_u32 = [&](const std::string& k, uint32_t v) {
        str(k);
        pod(uint32_t(4));
        pod(v);
    };
    auto kv_key_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& v) {
        str(k);
        pod(uint32_t(9));
        pod(uint32_t(4));
        pod(static_cast<uint64_t>(v.size()));
        for (uint32_t x : v) pod(x);
    };

    uint64_t n_kv = 8 + (with_sections ? 1 : 0) + (section_order ? 1 : 0);
    pod(uint32_t(3));
    pod(static_cast<uint64_t>(tensors.size()));
    pod(n_kv);
    kv_key_str("general.architecture", "qwen4exp");
    kv_key_u32("qwen4exp.block_count", 1);
    kv_key_u32("qwen4exp.embedding_length", 256);
    kv_key_u32("qwen4exp.feed_forward_length", 256);
    kv_key_u32("qwen4exp.attention.head_count", 1);
    kv_key_u32("qwen4exp.attention.head_count_kv", 1);
    kv_key_u32("qwen4exp.attention.key_length", 64);
    kv_key_u32("qwen4exp.rope.dimension_count", 64);
    if (with_sections) kv_key_u32_arr("qwen4exp.rope.dimension_sections", {11, 11, 10, 0});
    if (section_order) kv_key_str("qwen4exp.rope.section_order", *section_order);

    struct Layout {
        uint64_t offset;
        size_t nbytes;
    };
    std::vector<Layout> layout;
    uint64_t data_bytes = 0;
    for (const auto& t : tensors) {
        layout.push_back({data_bytes, 0});
        uint64_t rows = 1;
        for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
        layout.back().nbytes = ggml_row_bytes(t.type, t.dims[0]) * static_cast<size_t>(rows);
        data_bytes = (layout.back().offset + layout.back().nbytes + 31u) & ~uint64_t(31u);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        str(tensors[i].name);
        pod(static_cast<uint32_t>(tensors[i].dims.size()));
        for (uint64_t d : tensors[i].dims) pod(d);
        pod(tensors[i].type);
        pod(layout[i].offset);
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + static_cast<size_t>((layout.empty() ? 0 : layout.back().offset + layout.back().nbytes)), 0);

    std::ofstream os(path, std::ios::binary);
    os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

std::string load_error(const std::filesystem::path& path) {
    try {
        GGUFFile gf(path.string());
        return {};
    } catch (const std::runtime_error& e) {
        return e.what();
    }
}

void test_gguf_loader_integration() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("b70_gguf_guards_" + std::to_string(static_cast<long long>(::getpid())));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::vector<uint64_t> shape = {256, 16, 4};

    const fs::path same = dir / "same.gguf";
    write_gguf(same, {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q4_K, shape}},
               false, std::nullopt);
    {
        bool ok = true;
        try {
            GGUFFile gf(same.string());
            ok = gf.cfg.arch == "qwen4exp" && gf.find("blk.0.ffn_gate_exps.weight") &&
                 gf.find("blk.0.ffn_up_exps.weight") && gf.cfg.rope_sections.empty();
        } catch (...) {
            ok = false;
        }
        check(ok, "GGUFFile accepts same-type split gate/up");
    }

    const fs::path mixed = dir / "mixed.gguf";
    write_gguf(mixed, {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q5_K, shape}},
               false, std::nullopt);
    const std::string mixed_err = load_error(mixed);
    check(has(mixed_err, "Unsupported mixed split MoE gate/up tensor types") &&
              has(mixed_err, "blk.0.ffn_gate_exps.weight") && has(mixed_err, "blk.0.ffn_up_exps.weight") &&
              has(mixed_err, "Q4_K") && has(mixed_err, "Q5_K"),
          "GGUFFile rejects mixed split gate/up at load: " + mixed_err);

    const fs::path mixed_iq = dir / "mixed_iq.gguf";
    write_gguf(mixed_iq, {{"blk.0.ffn_gate_exps.weight", GGML_IQ2_XS, shape}, {"blk.0.ffn_up_exps.weight", GGML_IQ3_S, shape}},
               false, std::nullopt);
    check(has(load_error(mixed_iq), "Unsupported mixed split MoE gate/up tensor types"),
          "GGUFFile rejects mixed IQ split gate/up at load");

    const fs::path bad_shape = dir / "bad_shape.gguf";
    write_gguf(bad_shape,
               {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q4_K, {256, 8, 4}}},
               false, std::nullopt);
    check(has(load_error(bad_shape), "Mismatched split MoE gate/up tensor shape"),
          "GGUFFile rejects mismatched split gate/up shape at load");

    const fs::path rope = dir / "rope.gguf";
    write_gguf(rope, {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q4_K, shape}},
               true, std::string("zyxt"));
    {
        GGUFFile gf(rope.string());
        check(gf.cfg.rope_sections.size() == 4 && gf.cfg.rope_sections[0] == 11 && gf.cfg.rope_sections[2] == 10,
              "GGUFFile parses rope.dimension_sections");
        const auto r = check_mrope_section_order(gf.cfg.arch, gf.cfg.rope_sections, gf.meta_s);
        check(r.status == RopeSectionOrderStatus::Ok, "GGUFFile meta_s carries section_order=zyxt");
    }
    const fs::path rope_bad = dir / "rope_bad.gguf";
    write_gguf(rope_bad, {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q4_K, shape}},
               true, std::string("wxyt"));
    {
        GGUFFile gf(rope_bad.string());
        const auto r = check_mrope_section_order(gf.cfg.arch, gf.cfg.rope_sections, gf.meta_s);
        check(r.status == RopeSectionOrderStatus::Conflict && has(r.message, "wxyt"),
              "GGUFFile meta_s conflicting section_order surfaces Conflict");
    }
    const fs::path rope_missing = dir / "rope_missing.gguf";
    write_gguf(rope_missing, {{"blk.0.ffn_gate_exps.weight", GGML_Q4_K, shape}, {"blk.0.ffn_up_exps.weight", GGML_Q4_K, shape}},
               true, std::nullopt);
    {
        GGUFFile gf(rope_missing.string());
        const auto r = check_mrope_section_order(gf.cfg.arch, gf.cfg.rope_sections, gf.meta_s);
        check(r.status == RopeSectionOrderStatus::WarnDefaultZyxt,
              "GGUFFile meta_s missing section_order surfaces WarnDefaultZyxt");
    }

    fs::remove_all(dir);
}

} // namespace

int main() {
    test_split_moe_pair_guard();
    test_rope_section_order_policy();
    test_gguf_loader_integration();
    std::printf("GGUF_FAIL_CLOSED_GUARDS_CPU %s: %d checks, %d failures\n", g_fails ? "FAIL" : "PASS", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
