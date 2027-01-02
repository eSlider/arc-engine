#pragma once
// models/model_graph.hpp — Thin common interface implemented by every architecture graph
// (single-sequence prefill/decode + optional wide-batch B<=32 multi-sequence decode).

#include "../json_schema_mask.hpp"
#include "../sampler.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70 {

struct DeltaSnapshot;

// E32: greedy selection hit a state with no allowed finite logit token.
struct JsonDeadEnd : std::runtime_error {
    JsonDeadEnd() : std::runtime_error("json_mask: no allowed token") {}
};

// #103: cooperative cancellation requested between prefill chunks / decode steps.
struct RequestCancelled : std::runtime_error {
    RequestCancelled() : std::runtime_error("request cancelled") {}
};

// ModelGraphBase::add_picture's default (no image encoder attached). The serve loop answers it with
// "@@ERR no_vision"; every other add_picture failure is a bad request or a failure.
struct NoVisionError : std::runtime_error {
    NoVisionError() : std::runtime_error("vision encoder not loaded") {}
};

inline uint32_t json_mask_word_count(uint32_t bits) noexcept {
    return bits / 32u + (bits % 32u != 0);
}

// Adaptive-disabled first increment: the plan builder is kept for the later
// MTP/DFlash verify path; Qwen4 decode_step_mtp falls back to single-step decode
// whenever json_active() (see Qwen4Graph::decode_step_mtp / b70_engine G).
struct JsonVerifyPlan {
    uint32_t mask_bits = 0, mask_words = 0;
    json_schema::Mask masks;
    std::vector<uint8_t> valid;

    int rows() const noexcept { return static_cast<int>(valid.size()); }
    std::span<const uint32_t> row(int m) const {
        if (m < 0 || m >= rows()) throw std::out_of_range("json mask: verify row");
        return std::span<const uint32_t>(masks).subspan(size_t(m) * mask_words, mask_words);
    }

    static bool mask_has_bit(const json_schema::Mask& mask) noexcept {
        for (uint32_t w : mask) if (w) return true;
        return false;
    }

    JsonVerifyPlan() = default;
    JsonVerifyPlan(json_schema::Engine& root, uint32_t bits, int count)
        : mask_bits(bits), mask_words(json_mask_word_count(bits)) {
        if (count < 1) throw std::invalid_argument("json mask: invalid verify width");
        if (root.stopped()) return;
        const auto& m0 = root.allowed_mask();
        if (!mask_has_bit(m0)) return;
        if (mask_words && static_cast<size_t>(count) >
                              SIZE_MAX / sizeof(uint32_t) / static_cast<size_t>(mask_words))
            throw std::overflow_error("json mask: verify plan overflow");
        masks.reserve(size_t(count) * mask_words);
        valid.reserve(count);
        append(m0, true);
    }

    void chain(const json_schema::Engine& root, const int32_t* ver_toks, int M) {
        if (!rows() || M == 1) return;
        auto cursor = root;
        for (int m = 1; m < M; ++m) {
            if (!cursor.step(ver_toks[m]) || cursor.stopped()) break;
            const auto& mask = cursor.allowed_mask();
            if (!mask_has_bit(mask)) break;
            append(mask, true);
        }
    }

    static bool json_tree_checkpoint_enabled() {
        static const bool on = [] {
            const char* value = std::getenv("ARCANE_JSON_TREE_CHECKPOINT");
            return !value || !value[0] ||
                   (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
        }();
        return on;
    }

    template<class Parent>
    void tree(const json_schema::Engine& root, const int32_t* ver_toks, int M, Parent parent) {
        if (!rows()) return;
        if (json_tree_checkpoint_enabled()) {
            if (M <= 1) return;
            auto cursor = root;
            std::vector<std::optional<json_schema::detail::State>> states(static_cast<size_t>(M));
            states[0] = cursor.checkpoint();
            for (int m = 1; m < M; ++m) {
                const int p = parent(m);
                if (p < 0 || p >= m) throw std::invalid_argument("json mask: invalid tree parent");
                if (states[static_cast<size_t>(p)]) {
                    cursor.restore_checkpoint(*states[static_cast<size_t>(p)]);
                    if (cursor.step(ver_toks[m]) && !cursor.stopped()) {
                        const auto& next_mask = cursor.allowed_mask();
                        if (mask_has_bit(next_mask)) {
                            append(next_mask, true);
                            states[static_cast<size_t>(m)] = cursor.checkpoint();
                            continue;
                        }
                    }
                }
                const size_t offset = masks.size();
                masks.resize(offset + mask_words);
                std::copy_n(masks.begin(), mask_words, masks.begin() + offset);
                valid.push_back(false);
            }
            return;
        }
        std::vector<int> path;
        for (int m = 1; m < M; ++m) {
            path.clear();
            for (int i = m; i > 0; ) {
                path.push_back(i);
                const int p = parent(i);
                if (p < 0 || p >= i) throw std::invalid_argument("json mask: invalid tree parent");
                i = p;
            }
            auto cursor = root;
            bool ok = true;
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                if (!cursor.step(ver_toks[*it]) || cursor.stopped()) { ok = false; break; }
            }
            const json_schema::Mask* next_mask = nullptr;
            if (ok) {
                next_mask = &cursor.allowed_mask();
                if (!mask_has_bit(*next_mask)) ok = false;
            }
            if (ok) append(*next_mask, true);
            else {
                const size_t offset = masks.size();
                masks.resize(offset + mask_words);
                std::copy_n(masks.begin(), mask_words, masks.begin() + offset);
                valid.push_back(false);
            }
        }
    }

private:
    void append(const json_schema::Mask& mask, bool reachable) {
        if (mask.size() != mask_words) throw std::logic_error("json mask: vocabulary width mismatch");
        masks.insert(masks.end(), mask.begin(), mask.end());
        valid.push_back(reachable);
    }
};

class ModelGraph {
public:
    virtual ~ModelGraph() = default;
    virtual void reset() = 0;
    virtual int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) = 0;
    virtual int current_pos() const = 0;
    // Optional: full-vocabulary logits row produced by the last forward_chunk(compute_logits=true), gathered
    // across TP vocab shards. Used by the --ppl quality gate and the #607 sampler; graphs without a full-vocab
    // head report false.
    virtual bool copy_last_logits(std::vector<float>& /*out*/) { return false; }
    // Optional: tail of the committed token history (prompt + accepted tokens)
    // for the opt-in recent-token penalty window; false when the graph keeps
    // no history and the caller must track its own input tokens.
    virtual bool copy_recent_tokens(std::vector<int32_t>& /*out*/, size_t /*max_n*/) const { return false; }
    virtual size_t total_vram_bytes() const = 0;
    virtual int max_prefill_chunk() const { return 256; }
    // Optional hint: total tokens about to be prefilled. Graphs with a sliding-window drafter use it to skip
    // context work for prompt rows the drafter can never attend; default keeps the previous behaviour.
    virtual void notify_prefill_total(int /*total*/) {}

    // Optional built-in Multi-Token Prediction (MTP) speculative decoding (e.g. Qwen4 blk.40)
    virtual bool supports_mtp() const { return false; }
    virtual int mtp_draft_count() const { return 0; }
    virtual bool mtp_is_adaptive() const { return false; }
    virtual float mtp_tau_step() const { return 0.0f; }
    virtual float mtp_tau_cum() const { return 0.0f; }
    // Speculative-decode kind ("mtp", "dflash2", "none") and per-request acceptance stats on stderr (Wave-8B).
    virtual const char* spec_kind() const { return supports_mtp() ? "mtp" : "none"; }
    virtual void set_spec_stats(bool /*on*/) {}
    // Opt-in per-request MTP diagnostics (B70_MTP_STATS=1); empty when unsupported.
    virtual void reset_mtp_stats() {}
    virtual std::string mtp_stats_desc() const { return {}; }
    virtual std::string mtp_trace_desc() const { return {}; }
    virtual bool set_runtime_option(const std::string& /*key*/, int /*val*/) { return false; }
    // Called once by UniversalEngine after the load-time configuration (quality mode,
    // decode wire, attached encoders) is final, before the first request. Optional.
    virtual void finalize_load() {}

    // Wave-8E quality/speed mode (0 lossless, 1 balanced, 2 speed; see shared/dispatch_m.hpp).
    // speed_topk / speed_delta are the speed-mode settings (< 0 keeps the stored value; speed_topk 0 =
    // every expert); they become active only in mode 2. The KV format is fixed at allocation, so graphs
    // without MoE pruning or speculative decoding accept lossless and balanced and refuse speed.
    virtual bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) {
        return mode == 0 || mode == 1;
    }
    virtual int active_moe_top_k() const { return 0; }        // 0 = the model's own expert count
    virtual float active_speed_delta() const { return 0.0f; } // 0 = exact greedy acceptance
    // Wave-8G: TP decode allreduce wire currently in force ("f32" everywhere except Qwen4's BF16 wire).
    virtual const char* decode_wire_active() const { return "f32"; }

    // #582: running-state checkpoints for --serve (Qwen4 only). save copies the running state at the
    // graph's current position; restore rewinds to a saved point (positional KV stays in place). ids
    // are assigned by the protocol; 0 is the pinned root. Graphs without support report 0 slots.
    virtual bool supports_checkpoints() const { return false; }
    virtual int checkpoint_slots() const { return 0; }
    virtual size_t checkpoint_bytes() { return 0; }
    virtual bool checkpoint_save(int /*id*/, int* /*pos*/, size_t* /*bytes*/, std::vector<int>* /*evicted*/) { return false; }
    virtual bool checkpoint_restore(int /*id*/, int* /*pos*/, size_t* /*bytes*/) { return false; }
    virtual bool checkpoint_drop(int /*id*/) { return false; }
    // #760: host-RAM system-prefix snapshots (KV + pooled indexer + running state). 0 slots = off.
    virtual bool supports_base_snapshots() const { return false; }
    virtual int base_snapshot_slots() const { return 0; }
    virtual bool base_snapshot_save(int /*id*/, int* /*pos*/, size_t* /*bytes*/, std::vector<int>* /*evicted*/) { return false; }
    virtual bool base_snapshot_restore(int /*id*/, int* /*pos*/, size_t* /*bytes*/) { return false; }
    virtual bool base_snapshot_drop(int /*id*/) { return false; }
    // #761: NVMe/SSD tier. Persist a RAM base id as AEB1 at path; load an AEB1 file into a RAM id.
    virtual bool base_snapshot_write_file(int /*id*/, const std::string& /*path*/,
                                          const std::array<uint8_t, 32>& /*key*/,
                                          const std::array<uint8_t, 32>& /*fp*/,
                                          size_t* /*bytes*/) { return false; }
    virtual bool base_snapshot_load_file(int /*id*/, const std::string& /*path*/, int* /*pos*/,
                                         size_t* /*bytes*/, std::vector<int>* /*evicted*/,
                                         std::string* /*err*/) { return false; }
    // #813: delta-edge snapshots on top of the shared base-slot store (Qwen4 only, opt-in via --base-slots).
    virtual bool supports_delta_snapshots() const { return false; }
    virtual bool delta_snapshot_save(int /*id*/, int /*parent_id*/, int* /*from_pos*/, int* /*to_pos*/,
                                     size_t* /*bytes*/, std::vector<int>* /*evicted*/,
                                     std::string* /*err*/) { return false; }
    virtual bool delta_snapshot_restore(int /*id*/, int* /*from_pos*/, int* /*to_pos*/,
                                        size_t* /*bytes*/, std::string* /*err*/) { return false; }
    virtual bool delta_snapshot_drop(int /*id*/) { return false; }
    // #822: acquire shared ownership of an immutable delta payload for async persistence.
    virtual bool delta_snapshot_acquire(int /*id*/,
                                        std::shared_ptr<const DeltaSnapshot>* /*out*/,
                                        std::string* /*err*/) { return false; }
    virtual bool delta_snapshot_write_file(int /*id*/, const std::string& /*path*/,
                                           const std::array<uint8_t, 32>& /*key*/,
                                           const std::array<uint8_t, 32>& /*fp*/,
                                           size_t* /*bytes*/, std::string* /*err*/) { return false; }
    virtual bool delta_snapshot_load_file(int /*id*/, const std::string& /*path*/,
                                          int* /*from_pos*/, int* /*to_pos*/,
                                          size_t* /*bytes*/, std::vector<int>* /*evicted*/,
                                          std::string* /*err*/) { return false; }
    // #129: opt-in per-slot wide prefix snapshots (dense wide Qwen4 only). 0 = off/unsupported.
    virtual bool supports_wide_prefix_snapshots() const { return false; }
    virtual bool wide_prefix_snapshot_save(int /*slot*/, int /*id*/, int* /*pos*/, size_t* /*bytes*/,
                                           std::vector<int>* /*evicted*/) { return false; }
    virtual bool wide_prefix_snapshot_restore(int /*slot*/, int /*id*/, int* /*pos*/, size_t* /*bytes*/) {
        return false;
    }
    virtual bool wide_prefix_snapshot_drop(int /*id*/) { return false; }
    virtual void decode_step_mtp(
        int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
        int* out_drafted = nullptr, int* out_accepted = nullptr,
        const std::vector<int32_t>* /*stop_ids*/ = nullptr
    ) {
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0) {
            out_tokens.clear();
            return;
        }
        out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
    }
    // #749: sampled speculative decode (temperature > 0, B70_SPEC_SAMPLING default on;
    // B70_SPEC_SAMPLING=0 restores the sampled single-step path). Graphs that implement
    // it use the deterministic target sample of every verify row and accept a draft iff
    // it matches that sample (bit-identical to serial sampling).
    // Tell the graph that the caller samples from the logits row and overwrites the returned next token.
    // Graphs may use this to skip a dead greedy argmax when B70_SKIP_DEAD_ARGMAX is enabled.
    virtual void set_sampling_request(bool /*enabled*/) {}
    virtual bool supports_spec_sampling() const { return false; }
    virtual void decode_step_mtp_sampled(
        int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
        int* out_drafted, int* out_accepted, const std::vector<int32_t>* stop_ids,
        const SamplingParams& /*params*/, TokenSampler& /*sampler*/
    ) {
        decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
    }

    // Wide-batch concurrent multi-sequence decode (B <= 32 sequences with independent KV slots & positions).
    // Linear projections batch across M = B (engaging Xe2 XMX DPAS for B >= 8!).
    virtual bool supports_wide_batch() const { return false; }
    virtual int max_wide_slots() const { return 1; }
    virtual int slot_ctx_limit() const { return 0; }
    virtual void forward_wide_batch(
        const int32_t* /*tokens*/,
        const int32_t* /*slots*/,
        const int32_t* /*pos_arr*/,
        int /*B*/,
        int32_t* /*out_next_tokens*/
    ) {
        throw std::runtime_error("Wide-batch multi-sequence decode not implemented for this graph");
    }

    // Opt-in slot-aware multi-token dense wide prefill (#127). `slots`/`pos_arr` carry one
    // row per token; rows of the same slot must be position-contiguous. Outputs are indexed
    // by slot id and written for active slots in ascending slot order.
    virtual bool supports_wide_prefill_chunk() const { return false; }
    virtual void forward_wide_prefill_chunk(
        const int32_t* /*tokens*/,
        const int32_t* /*slots*/,
        const int32_t* /*pos_arr*/,
        int /*R*/,
        int32_t* /*out_next_by_slot*/
    ) {
        throw std::runtime_error("Slot-aware wide chunked prefill not implemented for this graph");
    }

    // Model-agnostic pictures (serve `I <key> <w> <h> <rgb file>`): encode an 8-bit RGB file
    // (w x h, rows top first) with the graph's image encoder and register its rows; `reply` gets
    // the "@@IMG ..." line. Prompt ids >= vocab are accepted only where is_picture() says so.
    virtual bool supports_vision() const { return false; }
    virtual void add_picture(int /*key*/, int /*w*/, int /*h*/, const std::string& /*rgb_path*/,
                             std::string& /*reply*/) {
        throw NoVisionError();
    }
    virtual bool is_picture(int32_t /*tok*/) const noexcept { return false; }

    // E32 structured JSON output (serve J schema_hex): graphs opt in only after
    // wiring every greedy target head (prefill pick + decode step).
    virtual bool supports_json_schema() const { return false; }
    virtual bool json_active() const { return json_engine_ != nullptr; }
    virtual bool json_complete() const {
        return !json_engine_ || json_engine_->stopped() || json_engine_->accepting();
    }
    virtual void set_json_mode(std::unique_ptr<json_schema::Engine> engine, uint32_t mask_bits = 0) {
        if (engine && (!supports_json_schema() || !mask_bits))
            throw std::invalid_argument("json mask: unsupported graph or empty vocabulary");
        json_mask_bits_ = engine ? mask_bits : 0;
        json_engine_ = std::move(engine);
    }
    bool json_stopped() const { return json_engine_ && json_engine_->stopped(); }
    const json_schema::Mask& json_allowed_mask() {
        if (!json_engine_) throw std::logic_error("json mask: no active schema");
        return json_engine_->allowed_mask();
    }
    uint32_t json_mask_bits() const { return json_mask_bits_; }
    uint32_t json_mask_words() const { return json_mask_word_count(json_mask_bits_); }
    void json_reset() { if (json_engine_) json_engine_->reset(); }
    // The worker calls this once per emitted token, including EOS, after
    // selection. F and rejected drafts never commit.
    void json_commit(int32_t token) {
        if (json_engine_ && (token < 0 || !json_engine_->step(uint32_t(token)))) throw JsonDeadEnd();
    }
    JsonVerifyPlan json_verify_plan(const int32_t* ver_toks, int M) const {
        if (!json_engine_) return {};
        JsonVerifyPlan plan(*json_engine_, json_mask_bits_, M);
        plan.chain(*json_engine_, ver_toks, M);
        return plan;
    }
    template<class Parent>
    JsonVerifyPlan json_tree_plan(const int32_t* ver_toks, int M, Parent parent) const {
        if (!json_engine_) return {};
        JsonVerifyPlan plan(*json_engine_, json_mask_bits_, M);
        plan.tree(*json_engine_, ver_toks, M, parent);
        return plan;
    }

protected:
    std::unique_ptr<json_schema::Engine> json_engine_;
    uint32_t json_mask_bits_ = 0;
};

} // namespace b70
