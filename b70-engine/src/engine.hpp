#pragma once
// engine.hpp — Unified Xe2 B70 Runtime Façade
// Dispatches GGUF models onto thin per-architecture graphs backed by experiments/own-xpu-runtime/shared/:
//   - DenseGraph  : llama, qwen2, qwen3, phi3, qwen3moe  (1x/2x/4x TP, XMX prefill, wide batch B<=32)
//   - Gemma4Graph : gemma4 dense (12B) & MoE (26B-A4B)   (1x, SWA+Global HD=512, XMX prefill, wide batch B<=32)
//   - Qwen35Graph : qwen35 (9B/27B) & qwen35moe (35B-A3B)(1x/2x/4x TP/EP, 3:1 GDN+Full Attn, XMX prefill)
//   - Qwen4Graph  : qwen4exp (Qwen4-35B-A3B)             (1x/2x/4x TP/EP, HC=4, PLE, GDN+QSA, MoE XMX, MTP)

#include "../../shared/gguf.hpp"
#include "../../shared/safetensors.hpp"
#include "../../shared/tokenizer.hpp"
#include "models/dense_graph.hpp"
#include "models/gemma4_graph.hpp"
#include "models/prefill_backend.hpp"
#include "models/qwen35_graph.hpp"
#include "models/qwen4_graph.hpp"
#include "sampler.hpp"
#include "json_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace b70 {

// b70_engine sets B70_QWEN4_VISION_PATH from --vision <mmproj.gguf> on qwen4exp.
// Consumed (and cleared) before the weights load so a failed launch never leaks the path.
inline std::string take_qwen4_vision_path() {
    const char* env = std::getenv("B70_QWEN4_VISION_PATH");
    std::string path = (env && *env) ? std::string(env) : std::string();
#if defined(__linux__)
    unsetenv("B70_QWEN4_VISION_PATH");
#endif
    return path;
}

// b70_engine sets B70_QWEN4_VISION_CARD from --vision-card / the environment.
inline std::string take_qwen4_vision_card() {
    const char* env = std::getenv("B70_QWEN4_VISION_CARD");
    std::string card = (env && *env) ? std::string(env) : std::string();
#if defined(__linux__)
    unsetenv("B70_QWEN4_VISION_CARD");
#endif
    return card;
}

// b70_engine sets B70_QWEN4_VISION_RESIDENCY from --vision-residency / the environment.
inline q35_vision::VisionResidency take_qwen4_vision_residency(bool vision_attached = true) {
    const char* env = std::getenv("B70_QWEN4_VISION_RESIDENCY");
    std::string text = (env && *env) ? std::string(env) : std::string();
#if defined(__linux__)
    unsetenv("B70_QWEN4_VISION_RESIDENCY");
#endif
    if (!vision_attached || text.empty()) return q35_vision::VisionResidency::Device;
    return q35_vision::parse_vision_residency(text, "B70_QWEN4_VISION_RESIDENCY");
}

inline int32_t resolve_qwen4_image_token(const GGUFFile* gguf, const std::string& model_path,
                                         const ModelConfig& cfg, int current) {
    if (current > 0 && current < cfg.vocab_size) return current;
    if (gguf) {
        const auto ple_id = gguf->meta_i.find(cfg.arch + ".ple.image_token_id");
        if (ple_id != gguf->meta_i.end() && ple_id->second > 0 && ple_id->second < cfg.vocab_size)
            return static_cast<int32_t>(ple_id->second);
    }
    int32_t id = -1;
    try {
        id = GGUFTokenizer::from_gguf(model_path).token_id("<|image_pad|>");
    } catch (const std::runtime_error& e) {
        if (!std::string_view(e.what()).starts_with("GGUFTokenizer: missing tokenizer.ggml.tokens in ")) throw;
    }
    return id >= 0 && id < cfg.vocab_size ? id : 0;
}

class UniversalEngine {
public:
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    ModelConfig cfg;
    std::vector<int> cards;
    int max_ctx = 8192;
    int wide_slots = 1;
    int kv_mode = 1;   // b70_kv_mode: 0 f16, 1 q8_0, 2 q4v (K q8_0 + V 4-bit)
    // Wave-8E quality/speed mode (shared/dispatch_m.hpp). The KV format (kv_mode) is fixed at load; the
    // ESIMD hc_up toggle, MoE pruning and relaxed speculative acceptance switch at runtime (`O mode`).
    QualityMode mode = QualityMode::Lossless;
    int cur_pos = 0;
    size_t total_vram_bytes = 0;
    int prefill_total_hint = -1;   // #582: absolute prompt end of the current F sequence (-1 = cur_pos + size)

    std::unique_ptr<ModelGraph> graph;
    std::unique_ptr<PrefillBackend> prefill_backend;
    // #607 sampler: temperature <= 0 keeps the graph argmax path untouched.
    SamplingParams sampling_;
    std::vector<float> sample_logits_;
    TokenSampler sampler_;
    std::vector<int32_t> sampler_history_;      // fallback window for graphs without token history
    std::vector<int32_t> sampler_recent_;       // scratch for graph-supplied history
    // #749: sampled speculative decode (B70_SPEC_SAMPLING, default on; 0 restores the #607
    // sampled single-step path). Greedy never reads it.
    bool spec_sampling_ = true;

    // dflash_dir (Wave-8B): native Qwen4 DFlash-2 drafter directory; spec_k = max drafts 1..7 (-1 -> 7).
    // Only qwen4exp supports it; any other architecture throws.
    UniversalEngine(const std::string& gguf_path, const std::vector<int>& card_list,
                    int ctx_limit, int use_kv_mode, int num_slots = 1,
                    const std::string& ple_path = "", int mtp_draft = -1,
                    const AdaptiveMtpConfig& mtp_adaptive = {},
                    const std::string& dflash_dir = "", int spec_k = -1,
                    QualityMode quality = QualityMode::Lossless,
                    int speed_topk_cfg = -1, float speed_delta_cfg = kSpeedDeltaDefault,
                    DecodeWire decode_wire = DecodeWire::Auto, int ckpt_slots = 0, int ckpt_budget_mb = 1536,
                    const CvecOptions& cvec = {}, int base_slots = 0, int base_budget_mb = 1536,
                    int base_pin_slots = 0, const std::string& mtp_head_path = "")
        : cards(card_list.empty() ? std::vector<int>{0} : card_list),
          wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))),
          kv_mode(use_kv_mode) {
        spec_sampling_ = env_flag("B70_SPEC_SAMPLING", true);
        prefill_backend = make_prefill_backend_from_env();
        auto t0 = std::chrono::steady_clock::now();
        const int df2_spec = dflash_dir.empty() ? -1 : spec_k;
        const std::string vis_path = take_qwen4_vision_path();
        const std::string vis_card = take_qwen4_vision_card();
        const q35_vision::VisionResidency vis_residency = take_qwen4_vision_residency(!vis_path.empty());
        auto reject_dflash = [&](const std::string& arch) {
            if (!dflash_dir.empty())
                throw std::runtime_error("--dflash supports only qwen4exp targets (got arch=" + arch + ")");
        };
        if (is_safetensors_dir(gguf_path)) {
            if (!mtp_head_path.empty())
                throw std::runtime_error("--mtp-head supports only Qwen4 GGUF targets (got safetensors directory)");
            SafetensorsSet sf(gguf_path, ple_path);
            cfg = sf.cfg;
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (!vis_path.empty() && cfg.arch != "qwen4exp")
                throw std::runtime_error("--vision supports only qwen4exp targets (got arch=" + cfg.arch + ")");
            if (cfg.arch == "qwen4exp") {
                auto g = std::make_unique<Qwen4Graph>(sf, cards, max_ctx, kv_mode, mtp_draft, wide_slots, mtp_adaptive,
                                                      dflash_dir, df2_spec, ckpt_slots, ckpt_budget_mb, cvec,
                                                      base_slots, base_budget_mb, base_pin_slots);
                if (!vis_path.empty()) {
                    g->cfg.ple_image_token_id = resolve_qwen4_image_token(nullptr, gguf_path, g->cfg,
                                                                           g->cfg.ple_image_token_id);
                    g->attach_vision(vis_path, vis_card, vis_residency);
                }
                graph = std::move(g);
            } else {
                throw std::runtime_error("Unsupported safetensors architecture for arc-engine: " + cfg.arch);
            }
        } else {
            GGUFFile gguf(gguf_path, ple_path);
            {
                const auto rope_order = check_mrope_section_order(gguf.cfg.arch, gguf.cfg.rope_sections, gguf.meta_s);
                if (rope_order.status == RopeSectionOrderStatus::WarnDefaultZyxt) {
                    std::fprintf(stderr, "[arc-engine] WARN: %s\n", rope_order.message.c_str());
                } else if (rope_order.status == RopeSectionOrderStatus::Conflict ||
                           rope_order.status == RopeSectionOrderStatus::InvalidString) {
                    throw std::runtime_error("Invalid M-RoPE rope.section_order: " + rope_order.message);
                }
            }
            cfg = gguf.cfg;
            if (!mtp_head_path.empty()) {
                if (cfg.arch != "qwen4exp")
                    throw std::runtime_error("--mtp-head supports only qwen4exp GGUF targets (got arch=" + cfg.arch + ")");
                if (!dflash_dir.empty())
                    throw std::runtime_error("--mtp-head cannot be combined with --dflash/--xedraft (MTP layer is not loaded)");
                if (wide_slots > 1)
                    throw std::runtime_error("--mtp-head requires --slots 1 (MTP layer is not loaded in wide-slot mode; got slots=" +
                                             std::to_string(wide_slots) + ")");
                if (mtp_draft == 0)
                    throw std::runtime_error("--mtp-head requires MTP to be loaded (do not pass --mtp 0)");
                const int n_trunk = cfg.n_trunk_layers();
                std::string mtp_err;
                if (!gguf.merge_mtp_head_donor(mtp_head_path, n_trunk, mtp_err))
                    throw std::runtime_error("--mtp-head: " + mtp_err);
                std::fprintf(stderr, "[arc-engine] --mtp-head: donor %s supplies blk.%d.* MTP tensors\n",
                             mtp_head_path.c_str(), n_trunk);
            }
            // Qwen4 configures its own TP kernels in both standalone loaders.
            // The other graphs share the BF16 decode launchers as well.
            if (cfg.arch != "qwen4exp") xebit4_set_multi_gpu(cards.size() > 1);
            max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
            if (cfg.arch != "qwen4exp") reject_dflash(cfg.arch);
            if (!vis_path.empty() && cfg.arch != "qwen4exp")
                throw std::runtime_error("--vision supports only qwen4exp targets (got arch=" + cfg.arch + ")");
            if (use_kv_mode < 0 || use_kv_mode > 2)
                throw std::runtime_error("--kv: unknown KV mode " + std::to_string(use_kv_mode));
            if (cfg.arch != "qwen4exp" && use_kv_mode > 1)
                throw std::runtime_error("--kv q4v (4-bit V) is implemented for qwen4exp only (arch=" + cfg.arch + ")");

            if (cfg.arch == "llama" || cfg.arch == "qwen2" || cfg.arch == "qwen3" ||
                cfg.arch == "phi3"  || cfg.arch == "qwen3moe") {
                graph = std::make_unique<DenseGraph>(gguf, cards, max_ctx, kv_mode != 0, wide_slots);
            } else if (cfg.arch == "gemma4") {
                if (cards.size() != 1) {
                    throw std::runtime_error("gemma4 currently runs on 1 card (got " + std::to_string(cards.size()) + ")");
                }
                graph = std::make_unique<Gemma4Graph>(gguf, cards[0], max_ctx, kv_mode != 0, wide_slots);
            } else if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe") {
                graph = std::make_unique<Qwen35Graph>(gguf, cards, max_ctx, kv_mode != 0);
            } else if (cfg.arch == "qwen4exp") {
                auto g = std::make_unique<Qwen4Graph>(gguf, cards, max_ctx, kv_mode, mtp_draft, wide_slots, mtp_adaptive,
                                                      dflash_dir, df2_spec, ckpt_slots, ckpt_budget_mb, cvec,
                                                      base_slots, base_budget_mb, base_pin_slots);
                if (!vis_path.empty()) {
                    g->cfg.ple_image_token_id = resolve_qwen4_image_token(&gguf, gguf_path, g->cfg,
                                                                           g->cfg.ple_image_token_id);
                    g->attach_vision(vis_path, vis_card, vis_residency);
                }
                graph = std::move(g);
            } else {
                throw std::runtime_error("Unsupported architecture for arc-engine: " + cfg.arch);
            }
        }
        if (cvec.enabled() && cfg.arch != "qwen4exp") {
            throw std::runtime_error("--cvec applies to the qwen4exp residual stream only (arch=" + cfg.arch + ")");
        }
        if (!graph->supports_wide_batch()) {
            wide_slots = graph->max_wide_slots();
        }
        if (graph->slot_ctx_limit() > 0) {
            max_ctx = graph->slot_ctx_limit();
        }

        // Wave-8E: lossless leaves every lever at its default (identical to the pre-mode engine).
        // Q8_0 KV can never be labelled lossless (the CLI already maps it to balanced).
        if (kv_mode != 0 && quality == QualityMode::Lossless) quality = QualityMode::Balanced;
        if (!apply_quality_mode(quality, speed_topk_cfg, speed_delta_cfg)) {
            std::fprintf(stderr,
                         "[arc-engine] WARN: --mode %s: arch=%s has no MoE pruning / relaxed speculative decoding; "
                         "running as balanced\n", quality_mode_name(quality), cfg.arch.c_str());
            apply_quality_mode(QualityMode::Balanced, speed_topk_cfg, speed_delta_cfg);
        }
        // Wave-8F strict lossless (#579): TP prefill allreduce is forced to FP32 (q16=0) inside Qwen4Graph.
        // An explicit non-zero B70_TP_PREFILL_Q16 is ignored in lossless; warn so it is not silently surprising.
        if (mode == QualityMode::Lossless && cfg.arch == "qwen4exp" && cards.size() > 1) {
            const char* q16 = std::getenv("B70_TP_PREFILL_Q16");
            if (q16 && *q16 && std::atoi(q16) > 0) {
                std::fprintf(stderr,
                             "[arc-engine] WARN: B70_TP_PREFILL_Q16=%s ignored in --mode lossless "
                             "(exact FP32 prefill allreduce; use --mode balanced/speed to quantize)\n", q16);
            }
        }
        // Wave-8G TP decode wire (Qwen4Graph implements BF16; auto is every graph's default). An explicit bf16
        // never runs lossless: fail closed instead of relabelling the mode.
        if (decode_wire != DecodeWire::Auto && !graph->set_runtime_option("decode_wire", static_cast<int>(decode_wire))) {
            if (decode_wire == DecodeWire::BF16 && !decode_wire_allowed(decode_wire, mode)) {
                throw std::runtime_error("--decode-wire bf16 rounds the TP partial sums, so it cannot run --mode lossless "
                                         "(use --mode balanced or speed)");
            }
            if (decode_wire == DecodeWire::BF16 && cards.size() > 1) {
                std::fprintf(stderr, "[arc-engine] WARN: --decode-wire bf16: arch=%s has no BF16 decode wire; using f32\n",
                             cfg.arch.c_str());
            }
        }

        graph->finalize_load();
        total_vram_bytes = graph->total_vram_bytes();
        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();

        std::string card_s;
        for (size_t i = 0; i < cards.size(); ++i) {
            if (i) card_s += ",";
            card_s += std::to_string(cards[i]);
        }
        std::string mtp_s = std::to_string(graph->mtp_draft_count());
        if (std::string(graph->spec_kind()) == "dflash2" || std::string(graph->spec_kind()) == "xedraft") {
            mtp_s = "0 spec=" + std::string(graph->spec_kind()) + "(k=" + std::to_string(graph->mtp_draft_count()) + ")";
        } else if (graph->mtp_is_adaptive()) {
            char mbuf[96];
            std::snprintf(mbuf, sizeof(mbuf), "%d(adapt tau=%.2f,cum=%.2f)",
                          graph->mtp_draft_count(), graph->mtp_tau_step(), graph->mtp_tau_cum());
            mtp_s = mbuf;
        }
        std::fprintf(
            stderr,
            "[arc-engine] Loaded %s (arch=%s%s, L=%d, E=%d, FF=%d, H=%d/%d, HD=%d, V=%d) on card(s) %s (TP=%zu) | "
            "ctx=%d slots=%d kv=%s %s%s mtp=%s | VRAM=%.2f GiB | %.2fs\n",
            cfg.name.c_str(), cfg.arch.c_str(),
            cfg.expert_count > 0 ? (" MoE " + std::to_string(cfg.expert_count) + "x" + std::to_string(cfg.expert_used_count)).c_str() : "",
            cfg.n_layers, cfg.n_embd, cfg.n_ff,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size,
            card_s.c_str(), cards.size(),
            max_ctx, wide_slots, kv_name(), quality_desc(" ").c_str(), wire_desc(" ").c_str(),
            mtp_s.c_str(),
            static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0), load_s
        );
    }

    UniversalEngine(const std::string& gguf_path, int card, int ctx_limit, int use_kv_mode, int num_slots = 1)
        : UniversalEngine(gguf_path, std::vector<int>{card}, ctx_limit, use_kv_mode, num_slots) {}

    int mtp_draft_count() const { return graph ? graph->mtp_draft_count() : 0; }
    bool mtp_is_adaptive() const { return graph && graph->mtp_is_adaptive(); }
    const char* spec_kind() const { return graph ? graph->spec_kind() : "none"; }
    void set_spec_stats(bool on) { if (graph) graph->set_spec_stats(on); }
    // #582: running-state checkpoints (Qwen4 single-sequence). 0 slots = unsupported/off.
    int checkpoint_slots() const { return graph ? graph->checkpoint_slots() : 0; }
    size_t checkpoint_bytes() { return graph ? graph->checkpoint_bytes() : 0; }
    bool checkpoint_save(int id, int* pos, size_t* bytes, std::vector<int>* evicted) {
        return graph && graph->checkpoint_save(id, pos, bytes, evicted);
    }
    bool checkpoint_restore(int id, int* pos, size_t* bytes) {
        if (!graph || !graph->checkpoint_restore(id, pos, bytes)) return false;
        cur_pos = graph->current_pos();
        prefill_total_hint = -1;   // a restored point is not the end of the request being served
        return true;
    }
    bool checkpoint_drop(int id) { return graph && graph->checkpoint_drop(id); }
    // #760: host-RAM system-prefix snapshots (Qwen4 single-sequence). 0 slots = unsupported/off.
    int base_snapshot_slots() const { return graph ? graph->base_snapshot_slots() : 0; }
    bool base_snapshot_save(int id, int* pos, size_t* bytes, std::vector<int>* evicted) {
        return graph && graph->base_snapshot_save(id, pos, bytes, evicted);
    }
    bool base_snapshot_restore(int id, int* pos, size_t* bytes) {
        if (!graph || !graph->base_snapshot_restore(id, pos, bytes)) return false;
        cur_pos = graph->current_pos();
        prefill_total_hint = -1;
        return true;
    }
    bool base_snapshot_drop(int id) { return graph && graph->base_snapshot_drop(id); }
    bool base_snapshot_write_file(int id, const std::string& path, const std::array<uint8_t, 32>& key,
                                  const std::array<uint8_t, 32>& fp, size_t* bytes) {
        return graph && graph->base_snapshot_write_file(id, path, key, fp, bytes);
    }
    bool base_snapshot_load_file(int id, const std::string& path, int* pos, size_t* bytes,
                                 std::vector<int>* evicted, std::string* err) {
        return graph && graph->base_snapshot_load_file(id, path, pos, bytes, evicted, err);
    }
    // #813: delta-edge snapshots share the base slot namespace/budget.
    bool supports_delta_snapshots() const { return graph && graph->supports_delta_snapshots(); }
    bool delta_snapshot_save(int id, int parent_id, int* from_pos, int* to_pos, size_t* bytes,
                             std::vector<int>* evicted, std::string* err) {
        return graph && graph->delta_snapshot_save(id, parent_id, from_pos, to_pos, bytes, evicted, err);
    }
    bool delta_snapshot_restore(int id, int* from_pos, int* to_pos, size_t* bytes, std::string* err) {
        if (!graph || !graph->delta_snapshot_restore(id, from_pos, to_pos, bytes, err)) return false;
        cur_pos = graph->current_pos();
        prefill_total_hint = -1;
        return true;
    }
    bool delta_snapshot_drop(int id) { return graph && graph->delta_snapshot_drop(id); }
    bool delta_snapshot_acquire(int id, std::shared_ptr<const DeltaSnapshot>* out,
                                std::string* err) {
        if (out) out->reset();
        return graph && graph->delta_snapshot_acquire(id, out, err);
    }
    bool delta_snapshot_write_file(int id, const std::string& path,
                                   const std::array<uint8_t, 32>& key,
                                   const std::array<uint8_t, 32>& fp, size_t* bytes,
                                   std::string* err) {
        return graph && graph->delta_snapshot_write_file(id, path, key, fp, bytes, err);
    }
    bool delta_snapshot_load_file(int id, const std::string& path, int* from_pos, int* to_pos,
                                  size_t* bytes, std::vector<int>* evicted, std::string* err) {
        return graph && graph->delta_snapshot_load_file(id, path, from_pos, to_pos, bytes, evicted, err);
    }
    // #129: opt-in per-slot wide prefix snapshots (dense wide Qwen4, ordinary host RAM).
    bool supports_wide_prefix_snapshots() const {
        return graph && graph->supports_wide_prefix_snapshots();
    }
    bool wide_prefix_snapshot_save(int slot, int id, int* pos, size_t* bytes,
                                   std::vector<int>* evicted = nullptr) {
        return graph && graph->wide_prefix_snapshot_save(slot, id, pos, bytes, evicted);
    }
    bool wide_prefix_snapshot_restore(int slot, int id, int* pos, size_t* bytes) {
        return graph && graph->wide_prefix_snapshot_restore(slot, id, pos, bytes);
    }
    bool wide_prefix_snapshot_drop(int id) { return graph && graph->wide_prefix_snapshot_drop(id); }
    // #90: adopt AEB1 snapshots loaded in the background before model construction.
    bool install_base_preload(std::unique_ptr<BaseSnapshotPreloader> preloader) {
        auto* q = dynamic_cast<Qwen4Graph*>(graph.get());
        return q && q->install_base_preload(std::move(preloader));
    }
    // Server hint: the absolute prompt end of the F sequence now starting. The drafter's tap window is
    // masked from it; chunked prefill (checkpoints split F) must not look like a short prompt.
    void set_prefill_total_hint(int total) { prefill_total_hint = total; }
    bool set_runtime_option(const std::string& key, int val) {
        if (key == "verify_chunk") {
            ::b70::set_verify_chunk_width(val);
            return true;
        }
        // Wave-8E: `O mode 0|1|2` (lossless|balanced|speed; KV format stays as allocated),
        // `O esimd_hc_up 0|1`; `O speed_topk` / `O speed_delta_milli` go to the graph.
        // Quality controls change only on an empty sequence (`R` first), and the mode label always
        // follows the lossiest active lever: lossless is refused with Q8_0 KV, active pruning /
        // relaxed acceptance label the engine speed, ESIMD hc_up lifts lossless to balanced.
        // Wave-8G: `O decode_wire 0|1|2` (f32|bf16|auto) is a quality control too; bf16 is refused in lossless
        // and lossless is refused while bf16 is requested (both enforced by the graph).
        const bool quality_key = (key == "mode" || key == "speed_topk" || key == "speed_delta_milli" ||
                                  key == "esimd_hc_up" || key == "decode_wire");
        if (quality_key && (!graph || graph->current_pos() > 0 || cur_pos > 0)) return false;
        if (key == "mode") {
            if (val < 0 || val > 2) return false;
            if (val == static_cast<int>(QualityMode::Lossless) && kv_mode != 0) return false;
            return apply_quality_mode(static_cast<QualityMode>(val), -1, -1.0f);
        }
        if (key == "esimd_hc_up") {
            const bool on = (val != 0);
            if (on && mode == QualityMode::Lossless) {
                if (!graph->set_quality_mode(static_cast<int>(QualityMode::Balanced), -1, -1.0f)) return false;
                mode = QualityMode::Balanced;
            }
            ::b70::set_esimd_hc_up_enabled(on);
            return true;
        }
        if (!graph || !graph->set_runtime_option(key, val)) return false;
        if ((key == "speed_topk" && val >= 1 && val < cfg.expert_used_count) ||
            (key == "speed_delta_milli" && val > 0)) {
            mode = QualityMode::Speed;
        }
        return true;
    }

    // Switch the runtime levers of a mode (speed_topk_cfg / speed_delta_cfg < 0 keep the stored speed
    // settings; speed_topk_cfg 0 = every expert). Returns false, changing nothing, when the graph cannot
    // run the mode.
    bool apply_quality_mode(QualityMode m, int speed_topk_cfg, float speed_delta_cfg) {
        if (!graph || !graph->set_quality_mode(static_cast<int>(m), speed_topk_cfg, speed_delta_cfg)) return false;
        ::b70::set_esimd_hc_up_enabled(esimd_hc_up_for_mode(m));
        mode = m;
        return true;
    }

    const char* kv_name() const {
        static const char* names[3] = {"f16", "q8_0", "q4v"};
        return names[(kv_mode >= 0 && kv_mode <= 2) ? kv_mode : 0];
    }
    // Wave-8G: "<sep>wire=f32|bf16" (the TP decode allreduce wire in force) on TP > 1, "" on one card.
    const char* decode_wire_active() const { return graph ? graph->decode_wire_active() : "f32"; }
    std::string wire_desc(const char* sep) const {
        return (cards.size() > 1) ? std::string(sep) + "wire=" + decode_wire_active() : std::string();
    }
    int active_moe_top_k() const { return graph ? graph->active_moe_top_k() : 0; }
    float active_speed_delta() const { return graph ? graph->active_speed_delta() : 0.0f; }
    // Pictures, forwarded to the graph (ModelGraph::add_picture / is_picture).
    bool supports_vision() const { return graph && graph->supports_vision(); }
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) {
        if (!graph) throw NoVisionError();
        graph->add_picture(key, w, h, path, reply);
    }
    bool is_picture(int32_t id) const noexcept { return graph && graph->is_picture(id); }

    // "mode=lossless<sep>prefill=fp32" | "mode=balanced" | "mode=speed<sep>topk=6<sep>delta=1.50"
    // (topk/delta only in speed; prefill=fp32 on TP > 1 marks the strict lossless exact FP32 prefill wire).
    std::string quality_desc(const char* sep) const {
        std::string d = std::string("mode=") + quality_mode_name(mode);
        if (mode == QualityMode::Lossless && cards.size() > 1) d += std::string(sep) + "prefill=fp32";
        if (mode == QualityMode::Speed) {
            char buf[96];
            const int tk = active_moe_top_k();
            std::snprintf(buf, sizeof(buf), "%stopk=%d%sdelta=%.2f", sep, tk > 0 ? tk : cfg.expert_used_count,
                          sep, static_cast<double>(active_speed_delta()));
            d += buf;
        }
        return d;
    }

    void reset() {
        graph->reset();
        cur_pos = 0;
        prefill_total_hint = -1;
        sampler_history_.clear();
    }

    void set_sampling(const SamplingParams& params) {
        sampling_ = params;
        if (graph) graph->set_sampling_request(params.enabled());
    }
    const SamplingParams& sampling() const noexcept { return sampling_; }
    bool sampling_enabled() const noexcept { return sampling_.enabled(); }
    bool spec_sampling_enabled() const noexcept {
        return spec_sampling_ && graph && graph->supports_spec_sampling();
    }
    // True when the decode loop may take the speculative step: greedy is always allowed,
    // sampled decode unless B70_SPEC_SAMPLING=0 and only on graphs that implement sampled verify.
    bool speculative_allowed() const noexcept {
        return !sampling_.enabled() || spec_sampling_enabled();
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        int32_t tok = graph->forward_chunk(tokens, M, compute_logits);
        cur_pos = graph->current_pos();
        if (tokens != nullptr && M > 0) {
            const size_t max_hist = static_cast<size_t>(kMaxPenaltyLastN);
            sampler_history_.insert(sampler_history_.end(), tokens, tokens + M);
            if (sampler_history_.size() > max_hist)
                sampler_history_.erase(sampler_history_.begin(),
                                       sampler_history_.end() - static_cast<std::ptrdiff_t>(max_hist));
        }
        if (compute_logits && sampling_.enabled()) {
            if (!graph->copy_last_logits(sample_logits_))
                throw std::runtime_error("sampling requires full logits, but this graph has no logits row");
            const int32_t* hist = nullptr;
            size_t hist_len = 0;
            if (sampling_.penalty_active()) {
                const size_t want = static_cast<size_t>(sampling_.penalty_last_n);
                if (graph->copy_recent_tokens(sampler_recent_, want)) {
                    sampler_recent_.resize(std::min(sampler_recent_.size(), want));
                    hist = sampler_recent_.data();
                    hist_len = sampler_recent_.size();
                } else if (!sampler_history_.empty()) {
                    hist = sampler_history_.data();
                    hist_len = sampler_history_.size();
                }
            }
            tok = sampler_.sample(sample_logits_, sampling_, static_cast<uint64_t>(cur_pos), hist, hist_len);
        }
        return tok;
    }

    // Full-vocabulary logits row of the last forward_chunk(compute_logits=true) — used by the --ppl gate.
    bool copy_last_logits(std::vector<float>& out) { return graph->copy_last_logits(out); }

    int32_t prefill(const std::vector<int32_t>& toks,
                    bool (*cancel_requested)(void* control) = nullptr, void* control = nullptr,
                    void (*progress)(void* control, int committed, int total, double elapsed_ms) = nullptr) {
        PrefillContext ctx;
        ctx.graph = graph.get();
        ctx.cur_pos = cur_pos;
        ctx.prefill_total_hint = prefill_total_hint;
        ctx.max_prefill_chunk_fallback = MAX_PREFILL_CHUNK;
        ctx.self = this;
        ctx.forward_chunk = [](void* self, const int32_t* tokens, int M, bool compute_logits) -> int32_t {
            return static_cast<UniversalEngine*>(self)->forward_chunk(tokens, M, compute_logits);
        };
        ctx.cancel_requested = cancel_requested;
        ctx.progress = progress;
        ctx.control = control;
        return prefill_backend->run(toks, ctx);
    }

    int32_t decode_step(int32_t tok) {
        return forward_chunk(&tok, 1, true);
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) {
        if (sampling_.enabled() && spec_sampling_enabled())
            graph->decode_step_mtp_sampled(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids,
                                           sampling_, sampler_);
        else
            graph->decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
        cur_pos = graph->current_pos();
    }

    void decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                     const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next) {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() ||
            tokens.size() > MAX_WIDE_BATCH) {
            throw std::invalid_argument("decode_wide: invalid token, slot or position vector length");
        }
        const int B = static_cast<int>(tokens.size());
        out_next.resize(B);
        graph->forward_wide_batch(tokens.data(), slots.data(), pos_arr.data(), B, out_next.data());
    }

    // Opt-in dense wide prefill chunk (#127): R token rows (may repeat slots) -> next
    // token per active slot, indexed by slot id.
    bool supports_wide_prefill_chunk() const {
        return graph && graph->supports_wide_prefill_chunk();
    }

    void prefill_wide_chunk(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                            const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_by_slot) {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() || tokens.empty() ||
            tokens.size() > static_cast<size_t>(b70::qsa_wide::kMaxWideChunkRows)) {
            throw std::invalid_argument("prefill_wide_chunk: invalid token, slot or position vector length");
        }
        const int R = static_cast<int>(tokens.size());
        out_by_slot.assign(static_cast<size_t>(wide_slots), -1);
        graph->forward_wide_prefill_chunk(tokens.data(), slots.data(), pos_arr.data(), R, out_by_slot.data());
    }
};

} // namespace b70
