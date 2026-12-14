// json_schema_mask_cpu_test.cpp — CPU-only tests for the E32 structured JSON mask.
// No GPU / no SYCL: host json_schema_mask.hpp + ModelGraph hooks + EngineJson + J protocol parsing.
//
// Build/run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread
//       b70-engine/tests/json_schema_mask_cpu_test.cpp -o /tmp/json_schema_mask_cpu_test
//   /tmp/json_schema_mask_cpu_test
// Toy serve protocol harness (for Go protocol tests):
//   /tmp/json_schema_mask_cpu_test --serve

#define B70_SHARED_HOST_ONLY 1
#include "../src/json_engine.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using b70::EngineJson;
using b70::ModelGraph;
using b70::ModelConfig;
using b70::json_schema::Engine;
using b70::json_schema::Mask;
using b70::json_schema::Schema;

struct ToyTokenizer {
    int32_t vocab_size() const { return 258; }
    std::string piece_bytes(int32_t id, bool /*skip_special*/) const {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        if (id == 256) return "<|im_end|>";
        if (id == 257) return "<|endoftext|>";
        return {};
    }
};

struct DummyGraph final : ModelGraph {
    int pos = 0;
    void reset() override { pos = 0; }
    int32_t forward_chunk(const int32_t*, int, bool) override { return -1; }
    int current_pos() const override { return pos; }
    size_t total_vram_bytes() const override { return 0; }
    bool supports_json_schema() const override { return true; }
    bool json_check(std::string_view text) const {
        return json_engine_ && json_engine_->check(text);
    }
};

static std::string hex_encode(std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(raw.size() * 2u);
    for (size_t i = 0; i < raw.size(); ++i) {
        const uint8_t b = static_cast<uint8_t>(raw[i]);
        out[i * 2u] = kHex[b >> 4];
        out[i * 2u + 1u] = kHex[b & 0x0Fu];
    }
    return out;
}

static bool allowed(const Mask& mask, int id) {
    return id >= 0 && static_cast<uint32_t>(id) < mask.size() * 32u &&
           ((mask[static_cast<size_t>(id) >> 5u] >> (id & 31)) & 1u) != 0u;
}

// Deterministic greedy pick over allowed logits: highest logit, ties broken by lower id.
static int greedy_pick(const Mask& mask, const std::vector<float>& logits) {
    float best_v = -std::numeric_limits<float>::infinity();
    int best_id = -1;
    for (int id = 0; id < static_cast<int>(logits.size()); ++id) {
        if (!allowed(mask, id)) continue;
        const float v = logits[static_cast<size_t>(id)];
        if (best_id < 0 || v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    return best_id;
}

static void test_schema_compile_and_engine() {
    using b70::json_schema::Vocabulary;
    std::vector<std::string> pieces(258);
    for (int i = 0; i < 256; ++i) pieces[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
    pieces[256] = "<|im_end|>";
    pieces[257] = "<|endoftext|>";
    const auto base = b70::json_schema::VocabBase::from_pieces(pieces);
    const Vocabulary vocab = Vocabulary::from_base(base, 258, {256, 257});

    const Schema grep = Schema::compile(R"({
        "type":"object","additionalProperties":false,"required":["pattern"],
        "properties":{"pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":"string"}}
    })");
    Engine e(vocab, grep);
    assert(e.check(R"({"pattern":"abc"})"));
    assert(e.check(R"({"pattern":"a b","path":"/tmp","include":"*.go"})"));
    assert(!e.check(R"({})"));
    assert(!e.check(R"({"pattern":1})"));
    assert(!e.check(R"({"pattern":"a","extra":"x"})"));
    assert(!e.check(R"({"pattern":"a",})"));

    const auto& m0 = e.allowed_mask();
    assert(allowed(m0, '{') && allowed(m0, ' '));
    assert(!allowed(m0, '}'));
    assert(!allowed(m0, 256));   // stop not allowed at root of a nonempty object
    assert(!e.step('}'));
    assert(e.allowed_mask() == m0);  // rejection leaves the cursor unchanged
    assert(e.step('{'));
    assert(!allowed(e.allowed_mask(), '}'));
    assert(e.feed("\"pattern\":\"abc\"}"));
    assert(e.accepting() && !e.stopped());
    assert(allowed(e.allowed_mask(), 256) && allowed(e.allowed_mask(), 257));
    assert(e.step(256) && e.stopped());
    assert(!e.feed(" "));

    // Greedy masked selection: a huge disallowed logit must never win.
    Engine g(vocab, grep);
    std::vector<float> logits(258, 0.0f);
    logits[0] = 1e6f;      // NUL is disallowed at root
    logits[256] = 1e6f;    // stop is disallowed at root
    logits['{'] = 3.0f;
    logits[' '] = 2.0f;
    assert(greedy_pick(g.allowed_mask(), logits) == '{');
    assert(g.step('{'));
    logits.assign(258, 0.0f);
    logits['}'] = 1e6f;    // closing an object with a missing required key
    logits['"'] = 4.0f;
    assert(greedy_pick(g.allowed_mask(), logits) == '"');

    // Stop overlay: a request stop set replaces defaults and is only allowed when accepting.
    Engine custom(Vocabulary::from_base(base, 258, {0}, 256, 257), grep);
    assert(custom.feed(R"({"pattern":"abc"})"));
    assert(allowed(custom.allowed_mask(), 0) && !allowed(custom.allowed_mask(), 256));
    assert(custom.step(0) && custom.stopped());

    // Schema errors are rejected at setup.
    bool threw = false;
    try { (void)Schema::compile(R"({"type":"nope"})"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)Schema::compile("{bad"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // JsonVerifyPlan (ported for the later MTP/DFlash path) builds chain rows.
    Engine plan_e(vocab, grep);
    b70::JsonVerifyPlan plan(plan_e, 258, 2);
    assert(plan.rows() == 1 && plan.valid[0]);
    const int32_t ver[2] = {'{', '"'};
    plan.chain(plan_e, ver, 2);
    assert(plan.rows() >= 1);
    std::printf("[PASS] schema compile, engine allowed mask/step/check, greedy pick, JsonVerifyPlan\n");
}

static void test_engine_json_and_commands() {
    ToyTokenizer tok;
    ModelConfig cfg;
    cfg.vocab_size = 258;
    cfg.eos_id = 256;
    cfg.eot_id = 257;
    DummyGraph graph;
    EngineJson json(graph, cfg, &tok);
    assert(json.supported());

    const std::string schema = R"({"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"],"additionalProperties":false})";
    const std::string schema_hex = hex_encode(schema);
    std::vector<std::string_view> cmd{"J", "schema_hex", schema_hex};
    b70::set_json_command(cmd, json);
    assert(json.active());
    assert(graph.json_mask_bits() == 258);
    assert(graph.json_mask_words() == 9);
    assert(allowed(graph.json_allowed_mask(), '{'));

    // Invalid schema leaves the active mode intact and requires no reset.
    const auto before = graph.json_allowed_mask();
    bool threw = false;
    try {
        const std::string bad = "{bad";
        const std::string bad_hex_text = hex_encode(bad);
        std::vector<std::string_view> bad_cmd{"J", "schema_hex", bad_hex_text};
        b70::set_json_command(bad_cmd, json);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    assert(json.active() && graph.json_allowed_mask() == before);

    // Invalid hex / stops are rejected without changing the mode.
    threw = false;
    try {
        std::vector<std::string_view> bad_hex{"J", "schema_hex", "0"};
        b70::set_json_command(bad_hex, json);
    } catch (const std::invalid_argument&) { threw = true; }
    assert(threw && json.active());

    // Transactional commit: a byte disallowed by the current state throws and leaves state unchanged.
    threw = false;
    try { graph.json_commit('}'); } catch (const b70::JsonDeadEnd&) { threw = true; }
    assert(threw);
    assert(graph.json_allowed_mask() == before);

    // Greedy masked generation over the toy lm-head vocabulary.
    std::string out;
    out.push_back('{');
    graph.json_commit('{');
    for (char c : std::string("\"pattern\":\"abc\"}")) {
        // Bias toward a disallowed token to prove the mask filters it.
        std::vector<float> logits(258, 0.0f);
        logits[0] = 1000.0f;
        logits[256] = 500.0f;
        logits[static_cast<unsigned char>(c)] = 10.0f;
        const int id = greedy_pick(graph.json_allowed_mask(), logits);
        assert(id == static_cast<int>(static_cast<unsigned char>(c)));
        graph.json_commit(id);
        out.push_back(static_cast<char>(id));
    }
    assert(graph.json_complete());
    assert(graph.json_check(out));
    assert(allowed(graph.json_allowed_mask(), 256));
    graph.json_commit(256);
    assert(graph.json_stopped());

    // R retains the schema and resets the cursor until J reset.
    graph.json_reset();
    assert(json.active() && !graph.json_stopped());
    assert(graph.json_check(out));
    assert(allowed(graph.json_allowed_mask(), '{'));

    // Stops contract and J reset:
    std::vector<std::string_view> with_stops{"J", "json_object", "stops=1,2"};
    b70::set_json_command(with_stops, json);
    std::vector<int32_t> stops{2, 1};
    assert(json.match_stops(stops) && stops == (std::vector<int32_t>{1, 2}));
    std::vector<int32_t> wrong_stops{1};
    assert(!json.match_stops(wrong_stops));
    std::vector<std::string_view> reset{"J", "reset"};
    b70::set_json_command(reset, json);
    assert(!json.active());
    assert(!graph.json_check(out));

    std::printf("[PASS] EngineJson, J schema_hex/json_object/reset/stops, commit rejection, greedy mask loop\n");
}

// ---- Toy --serve protocol harness (same J/F/G lines as b70_engine.cpp) ----
// Emits a deterministic valid JSON document chosen from a small candidate list
// that the active schema accepts, token by token through the allowed mask.

static int toy_serve() {
    ToyTokenizer tok;
    ModelConfig cfg;
    cfg.vocab_size = 258;
    cfg.eos_id = 256;
    cfg.eot_id = 257;
    DummyGraph graph;
    EngineJson json(graph, cfg, &tok);
    static const std::vector<std::string> candidates = {
        "{}",
        R"({"pattern":"abc"})",
        R"({"filePath":"/tmp/a"})",
        R"({"command":"ls"})",
        R"({"a":1})",
        R"({"name":"grep","arguments":{"pattern":"abc"}})",
    };
    std::string target;
    int next_pos = 0;
    int32_t pending_tok = -1;
    auto choose_target = [&]() {
        target.clear();
        next_pos = 0;
        pending_tok = -1;
        if (!json.active()) return;
        for (const auto& c : candidates) {
            if (graph.json_check(c)) { target = c; return; }
        }
    };
    std::printf("@@READY arch=toy ctx=4096 kv=f16 vocab=258 eos=256 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none json_schema=%d ckpt=0 mode=lossless\n",
                json.supported() ? 1 : 0);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "Q") {
            std::printf("@@BYE\n");
            std::fflush(stdout);
            break;
        } else if (cmd == "J") {
            std::vector<std::string> store;
            std::string s;
            while (iss >> s) store.push_back(s);
            std::vector<std::string_view> fields{"J"};
            for (const auto& x : store) fields.push_back(x);
            try {
                b70::set_json_command(fields, json);
                choose_target();
                std::printf("@@OK\n");
            } catch (const std::exception& e) {
                std::printf("@@ERR bad_request J: %s\n", e.what());
            }
            std::fflush(stdout);
        } else if (cmd == "R") {
            graph.pos = 0;
            graph.json_reset();
            pending_tok = -1;
            next_pos = 0;
            std::printf("@@OK\n");
            std::fflush(stdout);
        } else if (cmd == "F") {
            if (!json.active() || target.empty()) {
                std::printf("@@ERR bad_request F: toy requires J schema\n");
            } else {
                pending_tok = static_cast<int32_t>(static_cast<unsigned char>(target[0]));
                next_pos = 1;
                std::printf("@@FED 1 %d 0.00\n", pending_tok);
            }
            std::fflush(stdout);
        } else if (cmd == "G") {
            int max_gen = 64;
            iss >> max_gen;
            std::vector<int32_t> stops;
            int32_t st;
            while (iss >> st) stops.push_back(st);
            if (!json.active()) {
                std::printf("@@ERR bad_request G: toy requires J schema\n");
                std::fflush(stdout);
                continue;
            }
            if (!json.match_stops(stops)) {
                std::printf("@@ERR bad_request G: stop ids do not match J\n");
                std::fflush(stdout);
                continue;
            }
            try {
                int gen = 0;
                if (pending_tok >= 0) {
                    if (!allowed(graph.json_allowed_mask(), pending_tok))
                        throw b70::JsonDeadEnd();
                    graph.json_commit(pending_tok);
                    std::printf("@@TOK %d\n", pending_tok);
                    gen++;
                    pending_tok = -1;
                }
                while (gen < max_gen && next_pos < static_cast<int>(target.size())) {
                    const int32_t t = static_cast<unsigned char>(target[static_cast<size_t>(next_pos)]);
                    if (!allowed(graph.json_allowed_mask(), t)) throw b70::JsonDeadEnd();
                    graph.json_commit(t);
                    std::printf("@@TOK %d\n", t);
                    gen++;
                    next_pos++;
                }
                if (next_pos >= static_cast<int>(target.size()) && graph.json_complete()) {
                    if (!allowed(graph.json_allowed_mask(), 256)) throw b70::JsonDeadEnd();
                    graph.json_commit(256);
                    std::printf("@@EOS 256\n");
                }
                std::printf("@@DONE %d 0.00 json_complete=%d\n", gen, graph.json_complete() ? 1 : 0);
            } catch (const b70::JsonDeadEnd&) {
                std::printf("@@ERR json_dead_end\n");
            }
            std::fflush(stdout);
        } else {
            std::printf("@@ERR unknown_cmd\n");
            std::fflush(stdout);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--serve") == 0) return toy_serve();
    test_schema_compile_and_engine();
    test_engine_json_and_commands();
    std::printf("json_schema_mask_cpu_test: PASS\n");
    return 0;
}
