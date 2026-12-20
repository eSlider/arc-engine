#pragma once
// models/prefill_backend.hpp — Prefill execution facade.
//
// UniversalEngine owns the backend selected by B70_PREFILL_MODE (default: chunked) and
// delegates every prompt prefill to it. ChunkedPrefill is the pre-facade engine path
// (ChunkedPrefill is the current logic verbatim: same chunk size source, same calls,
// same order). layer_major and merged are explicit stubs for future backends.

#include "model_graph.hpp"
#include "../../../shared/platform.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

enum class PrefillMode {
    Chunked,
    LayerMajor,
    Merged,
};

inline const char* prefill_mode_name(PrefillMode mode) {
    switch (mode) {
        case PrefillMode::Chunked:    return "chunked";
        case PrefillMode::LayerMajor: return "layer_major";
        case PrefillMode::Merged:     return "merged";
    }
    return "unknown";
}

inline bool parse_prefill_mode(const char* raw, PrefillMode& out) {
    if (!raw || !*raw) {
        out = PrefillMode::Chunked;
        return true;
    }
    if (std::strcmp(raw, "chunked") == 0) {
        out = PrefillMode::Chunked;
        return true;
    }
    if (std::strcmp(raw, "layer_major") == 0) {
        out = PrefillMode::LayerMajor;
        return true;
    }
    if (std::strcmp(raw, "merged") == 0) {
        out = PrefillMode::Merged;
        return true;
    }
    return false;
}

inline PrefillMode prefill_mode_from_env() {
    const char* raw = std::getenv("B70_PREFILL_MODE");
    PrefillMode mode = PrefillMode::Chunked;
    if (!parse_prefill_mode(raw, mode)) {
        throw std::runtime_error(std::string("B70_PREFILL_MODE=") + raw +
                                 ": expected chunked|layer_major|merged");
    }
    return mode;
}

// Engine state needed by a prefill backend. forward_chunk is the engine's
// UniversalEngine::forward_chunk (updates cur_pos; returns the next token on the last chunk).
struct PrefillContext {
    ModelGraph* graph = nullptr;
    int cur_pos = 0;
    int prefill_total_hint = -1;
    int max_prefill_chunk_fallback = 256;
    int32_t (*forward_chunk)(void* self, const int32_t* tokens, int M, bool compute_logits) = nullptr;
    void* self = nullptr;
    // #103 opt-in cooperative cancel / committed-prefill progress (null = legacy path).
    bool (*cancel_requested)(void* control) = nullptr;
    void (*progress)(void* control, int committed, int total, double elapsed_ms) = nullptr;
    void* control = nullptr;
};

class PrefillBackend {
public:
    virtual ~PrefillBackend() = default;
    virtual PrefillMode mode() const = 0;
    virtual int32_t run(const std::vector<int32_t>& tokens, PrefillContext& ctx) const = 0;
};

// Current path: notify the prompt end, split at max_prefill_chunk()/B70_PREFILL_CHUNK,
// call engine.forward_chunk for each piece with compute_logits on the last one only.
class ChunkedPrefill final : public PrefillBackend {
public:
    PrefillMode mode() const override { return PrefillMode::Chunked; }

    int32_t run(const std::vector<int32_t>& toks, PrefillContext& ctx) const override {
        if (toks.empty()) return -1;
        if (ctx.graph) ctx.graph->notify_prefill_total(ctx.prefill_total_hint > 0
                                                           ? ctx.prefill_total_hint
                                                           : ctx.cur_pos + static_cast<int>(toks.size()));
        const int g_max = ctx.graph ? ctx.graph->max_prefill_chunk() : ctx.max_prefill_chunk_fallback;
        const int max_chunk = std::max(1, std::min(g_max, env_int("B70_PREFILL_CHUNK", g_max)));
        const auto t0 = std::chrono::steady_clock::now();
        const int total = static_cast<int>(toks.size());
        size_t off = 0;
        int32_t next_tok = -1;
        auto cancelled = [&]() {
            return ctx.cancel_requested && ctx.cancel_requested(ctx.control);
        };
        while (off < toks.size()) {
            if (cancelled()) throw RequestCancelled();
            int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), toks.size() - off));
            bool is_last = (off + chunk == toks.size());
            next_tok = ctx.forward_chunk(ctx.self, toks.data() + off, chunk, is_last);
            off += chunk;
            if (ctx.progress) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                ctx.progress(ctx.control, static_cast<int>(off), total, ms);
            }
        }
        if (cancelled()) throw RequestCancelled();
        return next_tok;
    }
};

class LayerMajorPrefill final : public PrefillBackend {
public:
    PrefillMode mode() const override { return PrefillMode::LayerMajor; }
    int32_t run(const std::vector<int32_t>&, PrefillContext&) const override {
        throw std::runtime_error("B70_PREFILL_MODE=layer_major: not implemented");
    }
};

class MergedPrefill final : public PrefillBackend {
public:
    PrefillMode mode() const override { return PrefillMode::Merged; }
    int32_t run(const std::vector<int32_t>&, PrefillContext&) const override {
        throw std::runtime_error("B70_PREFILL_MODE=merged: not implemented");
    }
};

inline std::unique_ptr<PrefillBackend> make_prefill_backend(PrefillMode mode) {
    switch (mode) {
        case PrefillMode::Chunked:    return std::make_unique<ChunkedPrefill>();
        case PrefillMode::LayerMajor: return std::make_unique<LayerMajorPrefill>();
        case PrefillMode::Merged:     return std::make_unique<MergedPrefill>();
    }
    throw std::runtime_error("B70_PREFILL_MODE: unknown prefill mode");
}

inline std::unique_ptr<PrefillBackend> make_prefill_backend_from_env() {
    return make_prefill_backend(prefill_mode_from_env());
}

} // namespace b70
