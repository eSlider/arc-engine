#pragma once
// E32: host-only structured-output coordinator for the --serve worker.
// Adapted from b70up Wave-17B EngineJson (arcane/src/engine.hpp) to the
// fork's ModelGraph (greedy-only graph, no Wave-10B sampler).

#include "models/model_graph.hpp"
#include "../../shared/gguf.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace b70 {

// One per loaded serving engine. Only the graph owns the mutable sequence
// cursor; the tokenizer is borrowed at construction and never consulted on J.
class EngineJson {
    using Stops = std::vector<int32_t>;
    ModelGraph& graph_;
    const int32_t logits_vocab_;
    std::shared_ptr<const json_schema::VocabBase> base_;
    Stops defaults_, active_stops_;
    std::map<Stops, json_schema::Vocabulary> vocabularies_;
    std::optional<json_schema::Schema> object_, schema_;
    std::string schema_text_;

    static void normalize(Stops& ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    const json_schema::Vocabulary& vocabulary(const Stops& stops) {
        auto it = vocabularies_.find(stops);
        if (it != vocabularies_.end()) return it->second;
        auto vocab = json_schema::Vocabulary::from_base(base_, logits_vocab_, stops);
        if (vocabularies_.size() >= 8) {
            auto victim = vocabularies_.begin();
            if (victim->first == defaults_) ++victim;
            vocabularies_.erase(victim);
        }
        return vocabularies_.emplace(stops, std::move(vocab)).first->second;
    }
    void install(const json_schema::Schema& schema, Stops stops) {
        if (!supported()) throw std::invalid_argument("json mask: unsupported");
        if (stops.empty()) stops = defaults_;
        else normalize(stops);
        // Validate the overlay and build the cursor before replacing anything.
        const auto& vocab = vocabulary(stops);
        auto next = std::make_unique<json_schema::Engine>(vocab, schema);
        graph_.set_json_mode(std::move(next), vocab.size());
        active_stops_ = std::move(stops);
    }

public:
    template<class Tokenizer>
    EngineJson(ModelGraph& graph, const ModelConfig& cfg, const Tokenizer* tok)
        : graph_(graph), logits_vocab_(cfg.vocab_size) {
        if (!tok || !graph.supports_json_schema()) return;
        try {
            base_ = json_schema::VocabBase::from_arcane(*tok);
            if (cfg.eos_id >= 0) defaults_.push_back(cfg.eos_id);
            if (cfg.eot_id >= 0) defaults_.push_back(cfg.eot_id);
            normalize(defaults_);
            vocabulary(defaults_);
        } catch (const std::exception& e) {
            // A tokenizer with missing byte fallbacks can still serve text.
            base_.reset();
            std::fprintf(stderr, "[b70_engine] JSON output unavailable: %s\n", e.what());
        }
    }
    bool supported() const { return bool(base_); }
    bool active() const { return graph_.json_active(); }
    bool complete() const { return graph_.json_complete(); }
    void clear() {
        graph_.set_json_mode(nullptr);
        active_stops_.clear();
    }
    void json_object(Stops stops = {}) {
        if (!object_) object_ = json_schema::Schema::json_object();
        install(*object_, std::move(stops));
    }
    void json_schema_text(std::string text, Stops stops = {}) {
        if (!schema_ || schema_text_ != text) {
            auto compiled = json_schema::Schema::compile(text);
            schema_text_ = std::move(text);
            schema_ = std::move(compiled);
        }
        install(*schema_, std::move(stops));
    }
    bool match_stops(Stops& stops) const {
        if (stops.empty()) stops = defaults_;
        else normalize(stops);
        return stops == active_stops_;
    }
};

namespace json_cmd_detail {

inline bool parse_stop_id(std::string_view s, int32_t& out) {
    if (s.empty() || s.front() == '-') return false;
    int v = 0;
    const char* beg = s.data();
    const char* end = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(beg, end, v, 10);
    if (ec != std::errc() || ptr != end) return false;
    out = static_cast<int32_t>(v);
    return true;
}

inline bool hex_decode(std::string_view hx, std::string& out) {
    out.clear();
    if (hx.size() % 2u != 0u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.reserve(hx.size() / 2u);
    for (size_t i = 0; i < hx.size(); i += 2u) {
        int hi = nib(hx[i]);
        int lo = nib(hx[i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return true;
}

inline std::vector<int32_t> parse_stops(std::string_view csv) {
    if (csv.empty()) throw std::invalid_argument("expected stops=<csv>");
    std::vector<int32_t> stops;
    for (;;) {
        const size_t comma = csv.find(',');
        const std::string_view id = csv.substr(0, comma);
        int32_t value = 0;
        if (!parse_stop_id(id, value)) throw std::invalid_argument("invalid stop id");
        stops.push_back(value);
        if (comma == std::string_view::npos) break;
        csv.remove_prefix(comma + 1);
    }
    return stops;
}

} // namespace json_cmd_detail

// fields[0] == "J"; throws invalid_argument on malformed input without
// touching the active mode (the EngineJson itself is transactional too).
inline void set_json_command(const std::vector<std::string_view>& fields, EngineJson& json) {
    using namespace json_cmd_detail;
    if (fields.size() == 2 && fields[1] == "reset") {
        json.clear();
        return;
    }
    if (fields.size() < 2 || (fields[1] != "json_object" && fields[1] != "schema_hex"))
        throw std::invalid_argument("expected reset, json_object or schema_hex <hex>");
    const bool schema = fields[1] == "schema_hex";
    const size_t n = schema ? 3 : 2;
    if (fields.size() < n || fields.size() > n + 1)
        throw std::invalid_argument("wrong number of arguments");
    std::vector<int32_t> stops;
    if (fields.size() > n) {
        auto csv = fields[n];
        if (!csv.starts_with("stops=")) throw std::invalid_argument("expected stops=<csv>");
        csv.remove_prefix(6);
        stops = parse_stops(csv);
    }
    if (schema) {
        std::string text;
        if (!hex_decode(fields[2], text)) throw std::invalid_argument("invalid schema hex");
        json.json_schema_text(std::move(text), std::move(stops));
    } else {
        json.json_object(std::move(stops));
    }
}

} // namespace b70
