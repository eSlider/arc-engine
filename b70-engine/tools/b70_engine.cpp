// b70_engine.cpp — Single-binary unified Xe2 SYCL/ESIMD GGUF engine CLI & persistent --serve worker.
// Supports ALL models in ONE executable:
//   - Inkling-2-Mini (inkling2 / inkling2_loop): embedded Mega-Win #62 single/TP2/TP4/DFlash2 & Wide B<=32/Split+Pipe
//   - Qwen4-35B-A3B (qwen4exp): HC=4, lazy-mmap PLE, GDN+QSA, 256x8 MoE XMX, MTP 0..7 + adaptive, TP=1/2/4, wide B<=32
//   - Gemma 4 (gemma4), Qwen 3.5/3.6/3.8 (qwen35 / qwen35moe), Llama / Qwen2 / Qwen3 / Qwen3MoE / Phi3
// with native zero-dependency GGUF BPE tokenizer, FP16/Q8_0 KV, 1x/2x/4x TP, Xe2 XMX DPAS prefill, & wide batching.

#include "../src/engine.hpp"
#include "../src/inkling2_backend.hpp"
#include "../src/serve_control.hpp"
#include "../src/serve_async_persist.hpp"
#include "../../shared/tokenizer.hpp"
#include "../../shared/vision_card.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

static std::string hex_encode(std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(raw.size() * 2u);
    for (size_t i = 0; i < raw.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(raw[i]);
        out[i * 2u]      = kHex[b >> 4];
        out[i * 2u + 1u] = kHex[b & 0xFu];
    }
    return out;
}

static bool hex_decode(std::string_view hx, std::string& out) {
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

static std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static std::vector<int> parse_csv_cards(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static bool parse_sampling_params(const std::string& st, const std::string& sp,
                                  const std::string& sk, const std::string& ss,
                                  const std::string* srep, const std::string* sfreq,
                                  const std::string* spres, const std::string* slast,
                                  b70::SamplingParams& out) {
    char* end = nullptr;
    errno = 0;
    const double temperature = std::strtod(st.c_str(), &end);
    if (end == st.c_str() || *end != '\0' || errno != 0 || !std::isfinite(temperature) ||
        temperature < 0.0 || temperature > 1000.0)
        return false;
    errno = 0;
    const double top_p = std::strtod(sp.c_str(), &end);
    if (end == sp.c_str() || *end != '\0' || errno != 0 || !std::isfinite(top_p) ||
        !(top_p > 0.0 && top_p <= 1.0))
        return false;
    errno = 0;
    const long long top_k = std::strtoll(sk.c_str(), &end, 10);
    if (end == sk.c_str() || *end != '\0' || errno != 0 || top_k < 0 ||
        top_k > std::numeric_limits<int>::max())
        return false;
    errno = 0;
    const unsigned long long seed = std::strtoull(ss.c_str(), &end, 10);
    if (end == ss.c_str() || *end != '\0' || errno != 0)
        return false;
    out.temperature = static_cast<float>(temperature);
    out.top_p = static_cast<float>(top_p);
    out.top_k = static_cast<int>(top_k);
    out.seed = static_cast<uint64_t>(seed);
    if (srep != nullptr) {
        errno = 0;
        const double rp = std::strtod(srep->c_str(), &end);
        if (end == srep->c_str() || *end != '\0' || errno != 0 || !std::isfinite(rp) ||
            rp < 1.0 || !std::isfinite(static_cast<float>(rp)))
            return false;
        out.repetition_penalty = static_cast<float>(rp);
    }
    if (sfreq != nullptr) {
        errno = 0;
        const double v = std::strtod(sfreq->c_str(), &end);
        if (end == sfreq->c_str() || *end != '\0' || errno != 0 || !std::isfinite(v) ||
            !std::isfinite(static_cast<float>(v)))
            return false;
        out.frequency_penalty = static_cast<float>(v);
    }
    if (spres != nullptr) {
        errno = 0;
        const double v = std::strtod(spres->c_str(), &end);
        if (end == spres->c_str() || *end != '\0' || errno != 0 || !std::isfinite(v) ||
            !std::isfinite(static_cast<float>(v)))
            return false;
        out.presence_penalty = static_cast<float>(v);
    }
    if (slast != nullptr) {
        errno = 0;
        const long long v = std::strtoll(slast->c_str(), &end, 10);
        if (end == slast->c_str() || *end != '\0' || errno != 0 || v < 0 ||
            v > b70::kMaxPenaltyLastN)
            return false;
        out.penalty_last_n = static_cast<int>(v);
    }
    return b70::sampling_validation_error(out).empty();
}

static void run_serve_loop(b70::UniversalEngine& eng, const b70::GGUFTokenizer* tok) {
    b70::EngineJson json(*eng.graph, eng.cfg, tok);
    b70::serve::ServeControl ctrl;
    b70::serve::LineReader input(STDIN_FILENO);
    b70::serve::AsyncDeltaPersister async_persist;
    struct PrefillSession {
        b70::serve::ServeControl* ctrl = nullptr;
        b70::serve::LineReader* input = nullptr;
        b70::serve::ProgressThrottle throttle;
        int committed = 0;
        int total = 0;
        double elapsed_ms = 0.0;

        static bool cancel_requested(void* self) {
            auto* s = static_cast<PrefillSession*>(self);
            if (!s->ctrl->opt_in) return false;
            if (s->ctrl->abort_requested) return true;
            s->input->poll_for_cancel(s->ctrl->abort_requested);
            return s->ctrl->abort_requested;
        }
        static void progress(void* self, int done, int total_n, double elapsed) {
            auto* s = static_cast<PrefillSession*>(self);
            s->committed = done;
            s->total = total_n;
            s->elapsed_ms = elapsed;
            if (!s->throttle.should_emit(elapsed)) return;
            std::printf("@@PROG prefill committed=%d total=%d elapsed_ms=%.1f\n", done, total_n, elapsed);
            std::fflush(stdout);
        }
    } pfs;
    pfs.ctrl = &ctrl;
    pfs.input = &input;
    std::printf("@@CAP g2=1 sampling=1 penalties=1 host_cache=0 vision=%d wide_mask=0 slot_chunk=0 lookup=0 video=0 json_schema=%d ckpt=%d cancel=1 progress=1 base_edges=1 edge_persist_async=1\n",
                eng.graph->supports_vision() ? 1 : 0, json.supported() ? 1 : 0, eng.checkpoint_slots());
    // mtp= stays the speculative draft depth (blk.40 MTP or DFlash-2 --spec); spec= names which one.
    // Wave-8E: kv=f16|q8_0 plus mode=lossless|balanced|speed (speed adds topk=<k> delta=<d>).
    std::printf("@@READY arch=%s ctx=%d kv=%s vocab=%d eos=%d tp=%zu slots=%d mtp=%d mtp_adaptive=%d tok=%d spec=%s json_schema=%d ckpt=%d ckpt_bytes=%zu base=%d base_edges=1 edge_persist_async=1 %s%s\n",
                eng.cfg.arch.c_str(), eng.max_ctx, eng.kv_name(),
                eng.cfg.vocab_size, eng.cfg.eos_id, eng.cards.size(), eng.wide_slots,
                eng.mtp_draft_count(), eng.mtp_is_adaptive() ? 1 : 0, tok ? 1 : 0, eng.spec_kind(),
                json.supported() ? 1 : 0, eng.checkpoint_slots(), eng.checkpoint_bytes(),
                eng.base_snapshot_slots(),
                eng.quality_desc(" ").c_str(), eng.wire_desc(" ").c_str());
    std::fflush(stdout);

    int32_t pending_tok = -1;
    std::string line;
    while (input.read_line(line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "Q") {
            async_persist.close();   // drain pending DPA writes (events before BYE)
            std::printf("@@BYE\n");
            std::fflush(stdout);
            break;
        } else if (cmd == "V") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                const int32_t nv = tok->vocab_size();
                std::printf("@@VOCAB %d\n", nv);
                for (int32_t i = 0; i < nv; ++i) {
                    std::string hx = hex_encode(tok->piece_bytes(i, false));
                    std::printf("%s\n", hx.c_str());
                }
            }
            std::fflush(stdout);
        } else if (cmd == "E" || cmd == "E0") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                std::string hx;
                iss >> hx;
                std::string raw;
                if (!hx.empty() && !hex_decode(hx, raw)) {
                    std::printf("@@ERR bad_hex\n");
                } else {
                    const bool parse_special = (cmd == "E");
                    auto ids = tok->encode(raw, false, parse_special);
                    std::string line = "@@IDS";
                    for (int32_t id : ids) {
                        line.push_back(' ');
                        line += std::to_string(id);
                    }
                    line.push_back('\n');
                    b70::serve::write_line_locked(stdout, line);
                }
            }
            std::fflush(stdout);
        } else if (cmd == "D") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                std::vector<int32_t> ids;
                int32_t id = 0;
                while (iss >> id) ids.push_back(id);
                std::string hx = hex_encode(tok->decode(ids, false));
                std::printf("@@HEX %s\n", hx.c_str());
            }
            std::fflush(stdout);
        } else if (cmd == "O") {
            std::string key;
            int val = 0;
            if ((iss >> key >> val) && eng.set_runtime_option(key, val)) {
                std::printf("@@OK\n");
            } else {
                std::printf("@@ERR bad_option\n");
            }
            std::fflush(stdout);
        } else if (cmd == "K") {
            // K <temperature> <top_p> <top_k> <seed>
            //   [<repetition_penalty> <frequency_penalty> <presence_penalty> <penalty_last_n>]
            // per-request sampling (#607) and opt-in recent-token penalties (#51).
            // Temperature 0 is greedy (default) and leaves the engine path unchanged
            // unless penalties are enabled.
            std::string st, sp, sk, ss, extra;
            std::string srep, sfreq, spres, slast;
            b70::SamplingParams params;
            bool ok = static_cast<bool>(iss >> st >> sp >> sk >> ss);
            const std::string* prep = nullptr;
            const std::string* pfreq = nullptr;
            const std::string* ppres = nullptr;
            const std::string* plast = nullptr;
            if (ok && (iss >> srep)) {
                if (!(iss >> sfreq >> spres >> slast) || (iss >> extra)) {
                    ok = false;
                } else {
                    prep = &srep;
                    pfreq = &sfreq;
                    ppres = &spres;
                    plast = &slast;
                }
            } else if (ok && (iss >> extra)) {
                ok = false;
            }
            if (!ok || !parse_sampling_params(st, sp, sk, ss, prep, pfreq, ppres, plast, params)) {
                std::printf("@@ERR bad_sampling K <temperature> <top_p> <top_k> <seed> "
                            "[<repetition_penalty> <frequency_penalty> <presence_penalty> <penalty_last_n>]\n");
            } else {
                eng.set_sampling(params);
                std::printf("@@OK\n");
            }
            std::fflush(stdout);
        } else if (cmd == "J") {
            std::vector<std::string> token_store;
            std::string token;
            while (iss >> token) token_store.push_back(token);
            std::vector<std::string_view> fields;
            fields.push_back("J");
            for (const auto& s : token_store) fields.push_back(s);
            const bool is_reset = fields.size() == 2 && fields[1] == "reset";
            if (eng.cur_pos > 0 || pending_tok >= 0) {
                std::printf("@@ERR bad_sampling reset sequence before changing structured output\n");
            } else if (!json.supported() && !is_reset) {
                std::printf("@@ERR bad_sampling unsupported\n");
            } else {
                // Host-only and transactional: invalid schemas leave the previous mode intact.
                try {
                    b70::set_json_command(fields, json);
                    std::printf("@@OK\n");
                } catch (const std::exception& e) {
                    std::printf("@@ERR bad_request J: %s\n", e.what());
                }
            }
            std::fflush(stdout);
        } else if (cmd == "X") {
            bool enabled = false;
            int interval_ms = b70::serve::kDefaultProgressMs;
            if (b70::serve::parse_x_command(line, enabled, interval_ms)) {
                ctrl.set_opt_in(enabled, interval_ms);
                std::printf("@@OK\n");
            } else {
                std::printf("@@ERR bad_control X <0|1> [progress_ms]\n");
            }
            std::fflush(stdout);
        } else if (cmd == "A") {
            if (ctrl.opt_in) {
                std::printf("@@ERR no_active_request\n");
            } else {
                std::printf("@@ERR unknown_cmd\n");
            }
            std::fflush(stdout);
        } else if (cmd == "R") {
            b70::serve::reset_request_state(eng, pending_tok);   // retains schema/stop overlay until J reset
            std::printf("@@OK\n");
            std::fflush(stdout);
        } else if (cmd == "T") {
            int32_t total = -1;
            if (!(iss >> total) || total < 0) {
                std::printf("@@ERR bad_total\n");
            } else {
                eng.set_prefill_total_hint(total);
                std::printf("@@OK\n");
            }
            std::fflush(stdout);
        } else if (cmd == "I") {
            // I <key> <width> <height> <rgb file>: encode a picture (8-bit RGB rows, top first; a regular
            // file of exactly width x height x 3 bytes) with the --vision encoder and register its rows.
            // Later F prompts feed the contiguous picture IDs first .. first + rows - 1 from the reply.
            // Reply: "@@IMG <key> <rows> <first id> <seconds>[ cached]"; no encoder: "@@ERR no_vision".
            if (!eng.graph || !eng.graph->supports_vision()) {
                std::printf("@@ERR no_vision\n");
                std::fflush(stdout);
                continue;
            }
            int key = -1, w = 0, h = 0;
            std::string rgb_path;
            if (!(iss >> key >> w >> h) || key < 0 || w < 1 || h < 1 || !(iss >> rgb_path)) {
                std::printf("@@ERR bad_request I: I <key> <width> <height> <rgb file>\n");
                std::fflush(stdout);
                continue;
            }
            try {
                std::string out;
                eng.add_picture(key, w, h, rgb_path, out);
                std::printf("%s\n", out.c_str());
            } catch (const b70::NoVisionError&) {
                std::printf("@@ERR no_vision\n");
            } catch (const std::invalid_argument& e) {
                std::printf("@@ERR bad_request I: %s\n", e.what());
            } catch (const std::exception& e) {
                std::printf("@@ERR failed I: %s\n", e.what());
            }
            std::fflush(stdout);
        } else if (cmd == "S") {
            int32_t cid = -1;
            if (!(iss >> cid) || cid < 0) {
                std::printf("@@ERR bad_ckpt_id\n");
                std::fflush(stdout);
                continue;
            }
            if (eng.checkpoint_slots() <= 0) {
                std::printf("@@ERR ckpt_unsupported\n");
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int32_t pos = 0;
            size_t bytes = 0;
            std::vector<int> evicted;
            bool ok = false;
            try {
                ok = eng.checkpoint_save(cid, &pos, &bytes, &evicted);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[arc-engine] checkpoint save %d failed: %s\n", cid, e.what());
                ok = false;
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                std::string ev;
                for (size_t i = 0; i < evicted.size(); ++i) {
                    if (i) ev += ",";
                    ev += std::to_string(evicted[i]);
                }
                if (!ev.empty()) std::printf("@@SAVED %d %d %zu %.2f evicted=%s\n", cid, pos, bytes, ms, ev.c_str());
                else std::printf("@@SAVED %d %d %zu %.2f evicted=-\n", cid, pos, bytes, ms);
            } else {
                std::printf("@@ERR ckpt_failed\n");
            }
            std::fflush(stdout);
        } else if (cmd == "L") {
            int32_t cid = -1;
            if (!(iss >> cid) || cid < 0) {
                std::printf("@@ERR bad_ckpt_id\n");
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int32_t pos = 0;
            size_t bytes = 0;
            bool ok = false;
            try {
                ok = eng.checkpoint_restore(cid, &pos, &bytes);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[arc-engine] checkpoint restore %d failed: %s\n", cid, e.what());
                ok = false;
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ok) {
                pending_tok = -1;   // the restored point has no pending token: the next F produces one
                std::printf("@@LOADED %d %d %.2f\n", cid, pos, ms);
            } else {
                std::printf("@@ERR ckpt_unknown\n");
            }
            std::fflush(stdout);
        } else if (cmd == "U") {
            int32_t cid = -1;
            if (!(iss >> cid) || cid < 0) {
                std::printf("@@ERR bad_ckpt_id\n");
            } else {
                eng.checkpoint_drop(cid);   // idempotent: an already-gone id is not an error
                std::printf("@@OK\n");
            }
            std::fflush(stdout);
        } else if (cmd == "BS" || cmd == "BL" || cmd == "BU") {
            // #760: host-RAM system-prefix base snapshots: BS <id> save, BL <id> restore, BU <id> drop.
            int32_t bid = -1;
            if (!(iss >> bid) || bid < 0) {
                std::printf("@@ERR bad_base_id\n");
                std::fflush(stdout);
                continue;
            }
            if (cmd == "BU") {
                eng.base_snapshot_drop(bid);   // idempotent
                std::printf("@@OK\n");
                std::fflush(stdout);
                continue;
            }
            if (eng.base_snapshot_slots() <= 0) {
                std::printf("@@ERR base_unsupported\n");
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int32_t pos = 0;
            size_t bytes = 0;
            bool ok = false;
            std::vector<int> evicted;
            if (cmd == "BS") {
                try {
                    ok = eng.base_snapshot_save(bid, &pos, &bytes, &evicted);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[arc-engine] base save %d failed: %s\n", bid, e.what());
                    ok = false;
                }
            } else {
                try {
                    ok = eng.base_snapshot_restore(bid, &pos, &bytes);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[arc-engine] base restore %d failed: %s\n", bid, e.what());
                    ok = false;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (cmd == "BS") {
                if (ok) {
                    std::string ev;
                    for (size_t i = 0; i < evicted.size(); ++i) {
                        if (i) ev += ",";
                        ev += std::to_string(evicted[i]);
                    }
                    if (!ev.empty())
                        std::printf("@@BSAVED %d %d %zu %.2f evicted=%s\n", bid, pos, bytes, ms, ev.c_str());
                    else
                        std::printf("@@BSAVED %d %d %zu %.2f evicted=-\n", bid, pos, bytes, ms);
                } else {
                    std::printf("@@ERR base_failed\n");
                }
            } else if (ok) {
                pending_tok = -1;   // restored point has no pending token: the next F produces one
                std::printf("@@BLOADED %d %d %zu %.2f\n", bid, pos, bytes, ms);
            } else {
                std::printf("@@ERR base_unknown\n");
            }
            std::fflush(stdout);
        } else if (cmd == "BP" || cmd == "BR") {
            // #761: NVMe/SSD tier. BP <id> <keyhex> <fphex> <path> persists a RAM base as AEB1;
            // BR <id> <path> loads an AEB1 file into a RAM base slot (validated, then BL restores).
            int32_t bid = -1;
            std::string keyhex, fphex, path;
            bool parsed = false;
            if (cmd == "BP") {
                parsed = static_cast<bool>(iss >> bid >> keyhex >> fphex);
                std::getline(iss, path);
            } else {
                parsed = static_cast<bool>(iss >> bid);
                std::getline(iss, path);
            }
            while (!path.empty() && (path.front() == ' ' || path.front() == '\t')) path.erase(path.begin());
            while (!path.empty() && (path.back() == '\r' || path.back() == '\n')) path.pop_back();
            auto hexval = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            auto parse_hex32 = [&](const std::string& s, std::array<uint8_t, 32>* out) -> bool {
                if (s.size() != 64 || !out) return false;
                for (size_t i = 0; i < 32; ++i) {
                    const int hi = hexval(s[i * 2]);
                    const int lo = hexval(s[i * 2 + 1]);
                    if (hi < 0 || lo < 0) return false;
                    (*out)[i] = static_cast<uint8_t>((hi << 4) | lo);
                }
                return true;
            };
            if (!parsed || bid < 0 || path.empty()) {
                std::printf("@@ERR bad_base_request\n");
                std::fflush(stdout);
                continue;
            }
            if (eng.base_snapshot_slots() <= 0) {
                std::printf("@@ERR base_unsupported\n");
                std::fflush(stdout);
                continue;
            }
            std::array<uint8_t, 32> key{}, fp{};
            if (cmd == "BP" && (!parse_hex32(keyhex, &key) || !parse_hex32(fphex, &fp))) {
                std::printf("@@ERR bad_base_key\n");
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int32_t pos = 0;
            size_t bytes = 0;
            bool ok = false;
            std::string err;
            std::vector<int> evicted;
            try {
                if (cmd == "BP") {
                    ok = eng.base_snapshot_write_file(bid, path, key, fp, &bytes);
                    if (!ok) err = "base_write_failed";
                } else {
                    ok = eng.base_snapshot_load_file(bid, path, &pos, &bytes, &evicted, &err);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[arc-engine] base %s %d failed: %s\n", cmd.c_str(), bid, e.what());
                ok = false;
                if (err.empty()) err = cmd == "BP" ? "base_write_failed" : "base_bad_file";
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (!ok) {
                std::printf("@@ERR %s\n", err.c_str());
            } else if (cmd == "BP") {
                std::printf("@@BWRITTEN %d %zu %.2f\n", bid, bytes, ms);
            } else {
                std::string ev;
                for (size_t i = 0; i < evicted.size(); ++i) {
                    if (i) ev += ",";
                    ev += std::to_string(evicted[i]);
                }
                if (ev.empty())
                    std::printf("@@BRLOADED %d %d %zu %.2f evicted=-\n", bid, pos, bytes, ms);
                else
                    std::printf("@@BRLOADED %d %d %zu %.2f evicted=%s\n", bid, pos, bytes, ms, ev.c_str());
            }
            std::fflush(stdout);
        } else if (cmd == "DS" || cmd == "DL" || cmd == "DU" || cmd == "DP" || cmd == "DPA" ||
                   cmd == "DR") {
            // #813/#822 delta-edge snapshots share the base slot namespace/budget:
            //   DS <id> <parent_id>                    save edge [parent.pos..cur_pos)
            //   DL <id>                                restore edge over exactly restored parent
            //   DU <id>                                drop base/edge slot id (idempotent)
            //   DP <id> <keyhex> <fphex> <path>        persist edge as AEB1 v2 (kind=delta), sync
            //   DPA <id> <keyhex> <fphex> <path>       enqueue async AEB1 v2 write -> @@DQUEUED,
            //                                          later @@DWRITTEN/@@DWRITEERR event
            //   DR <id> <path>                         load AEB1 v2 delta into a slot (parent must be stored)
            auto hexval = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            auto parse_hex32 = [&](const std::string& s, std::array<uint8_t, 32>* out) -> bool {
                if (s.size() != 64 || !out) return false;
                for (size_t i = 0; i < 32; ++i) {
                    const int hi = hexval(s[i * 2]);
                    const int lo = hexval(s[i * 2 + 1]);
                    if (hi < 0 || lo < 0) return false;
                    (*out)[i] = static_cast<uint8_t>((hi << 4) | lo);
                }
                return true;
            };
            int32_t bid = -1;
            int32_t parent = -1;
            std::string keyhex, fphex, path, extra;
            bool parsed = false;
            if (cmd == "DS") {
                parsed = static_cast<bool>(iss >> bid >> parent) && !(iss >> extra);
            } else if (cmd == "DL" || cmd == "DU") {
                parsed = static_cast<bool>(iss >> bid) && !(iss >> extra);
            } else if (cmd == "DP" || cmd == "DPA") {
                parsed = static_cast<bool>(iss >> bid >> keyhex >> fphex);
                std::getline(iss, path);
            } else {
                parsed = static_cast<bool>(iss >> bid);
                std::getline(iss, path);
            }
            while (!path.empty() && (path.front() == ' ' || path.front() == '\t'))
                path.erase(path.begin());
            while (!path.empty() && (path.back() == '\r' || path.back() == '\n'))
                path.pop_back();
            if (!parsed || bid < 0 ||
                ((cmd == "DS") && parent < 0) ||
                ((cmd == "DP" || cmd == "DPA" || cmd == "DR") && path.empty())) {
                std::printf("@@ERR bad_edge_request\n");
                std::fflush(stdout);
                continue;
            }
            if (cmd == "DU") {
                eng.delta_snapshot_drop(bid);   // idempotent; drops base or edge under the shared id
                std::printf("@@OK\n");
                std::fflush(stdout);
                continue;
            }
            if (eng.base_snapshot_slots() <= 0) {
                std::printf("@@ERR base_unsupported\n");
                std::fflush(stdout);
                continue;
            }
            std::array<uint8_t, 32> key{}, fp{};
            if ((cmd == "DP" || cmd == "DPA") &&
                (!parse_hex32(keyhex, &key) || !parse_hex32(fphex, &fp))) {
                std::printf("@@ERR bad_edge_key\n");
                std::fflush(stdout);
                continue;
            }
            if (cmd == "DPA") {
                std::shared_ptr<const b70::DeltaSnapshot> snap;
                std::string aerr;
                if (!eng.delta_snapshot_acquire(bid, &snap, &aerr)) {
                    std::printf("@@ERR %s\n", aerr.empty() ? "edge_unknown" : aerr.c_str());
                    std::fflush(stdout);
                    continue;
                }
                b70::serve::AsyncDeltaTask task;
                task.id = bid;
                task.snapshot = std::move(snap);
                task.key = key;
                task.fp = fp;
                task.path = std::move(path);
                std::string qerr;
                if (!async_persist.enqueue(std::move(task), &qerr)) {
                    std::printf("@@ERR %s\n", qerr.empty() ? "edge_queue_full" : qerr.c_str());
                    std::fflush(stdout);
                    continue;
                }
                std::printf("@@DQUEUED %d\n", bid);
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int32_t from = 0, to = 0;
            size_t bytes = 0;
            bool ok = false;
            std::string err;
            std::vector<int> evicted;
            try {
                if (cmd == "DS") {
                    ok = eng.delta_snapshot_save(bid, parent, &from, &to, &bytes, &evicted, &err);
                } else if (cmd == "DL") {
                    ok = eng.delta_snapshot_restore(bid, &from, &to, &bytes, &err);
                } else if (cmd == "DP") {
                    ok = eng.delta_snapshot_write_file(bid, path, key, fp, &bytes, &err);
                } else {
                    ok = eng.delta_snapshot_load_file(bid, path, &from, &to, &bytes, &evicted, &err);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[arc-engine] delta %s %d failed: %s\n", cmd.c_str(), bid, e.what());
                ok = false;
                if (err.empty()) err = cmd == "DP" ? "edge_write_failed" : "edge_failed";
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::string ev;
            for (size_t i = 0; i < evicted.size(); ++i) {
                if (i) ev += ",";
                ev += std::to_string(evicted[i]);
            }
            if (!ok) {
                std::printf("@@ERR %s\n", err.empty() ? "edge_failed" : err.c_str());
            } else if (cmd == "DS") {
                if (ev.empty())
                    std::printf("@@ESAVED %d %d %d %d %zu %.2f evicted=-\n", bid, parent, from, to,
                                bytes, ms);
                else
                    std::printf("@@ESAVED %d %d %d %d %zu %.2f evicted=%s\n", bid, parent, from, to,
                                bytes, ms, ev.c_str());
            } else if (cmd == "DL") {
                pending_tok = -1;   // restored point has no pending token: the next F produces one
                std::printf("@@DLOADED %d %d %d %zu %.2f\n", bid, from, to, bytes, ms);
            } else if (cmd == "DP") {
                std::printf("@@DWRITTEN %d %zu %.2f\n", bid, bytes, ms);
            } else {
                if (ev.empty())
                    std::printf("@@DRLOADED %d %d %d %zu %.2f evicted=-\n", bid, from, to, bytes, ms);
                else
                    std::printf("@@DRLOADED %d %d %d %zu %.2f evicted=%s\n", bid, from, to, bytes,
                                ms, ev.c_str());
            }
            std::fflush(stdout);
        } else if (cmd == "F") {
            std::vector<int32_t> toks;
            int32_t t;
            while (iss >> t) toks.push_back(t);
            pfs.committed = 0;
            pfs.total = static_cast<int>(toks.size());
            pfs.elapsed_ms = 0.0;
            pfs.throttle.reset(ctrl.progress_ms);
            auto t0 = std::chrono::steady_clock::now();
            try {
                if (ctrl.opt_in)
                    pending_tok = eng.prefill(toks, &PrefillSession::cancel_requested, &pfs,
                                              &PrefillSession::progress);
                else
                    pending_tok = eng.prefill(toks);
                if (json.active() && (pending_tok < 0 || pending_tok >= eng.cfg.vocab_size))
                    throw b70::JsonDeadEnd();
            } catch (const b70::RequestCancelled&) {
                b70::serve::reset_request_state(eng, pending_tok);
                ctrl.abort_requested = false;
                auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("@@ABORTED prefill committed=%d total=%d elapsed_ms=%.2f\n",
                            pfs.committed, pfs.total, ms);
                std::fflush(stdout);
                continue;
            } catch (const b70::JsonDeadEnd&) {
                pending_tok = -1;
                std::printf("@@ERR json_dead_end\n");
                std::fflush(stdout);
                continue;
            } catch (const std::exception& e) {
                pending_tok = -1;
                std::printf("@@ERR failed F: %s\n", e.what());
                std::fflush(stdout);
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("@@FED %zu %d %.2f\n", toks.size(), pending_tok, ms);
            std::fflush(stdout);
        } else if (cmd == "W" && json.active()) {
            std::printf("@@ERR bad_sampling structured output requires single-sequence F and G\n");
            std::fflush(stdout);
        } else if (cmd == "W") {
            // Wide batch step: W <B> <slot0:pos0:tok0> <slot1:pos1:tok1> ...
            int B = 0;
            iss >> B;
            std::vector<int32_t> slots, pos_arr, toks, out_next;
            std::string tup;
            for (int b = 0; b < B && (iss >> tup); ++b) {
                auto c1 = tup.find(':');
                auto c2 = tup.find(':', c1 + 1);
                if (c1 == std::string::npos || c2 == std::string::npos) break;
                slots.push_back(std::stoi(tup.substr(0, c1)));
                pos_arr.push_back(std::stoi(tup.substr(c1 + 1, c2 - c1 - 1)));
                toks.push_back(std::stoi(tup.substr(c2 + 1)));
            }
            if (static_cast<int>(toks.size()) != B || B <= 0) {
                std::printf("@@ERR bad_wide_args\n");
            } else {
                auto t0 = std::chrono::steady_clock::now();
                eng.decode_wide(toks, slots, pos_arr, out_next);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::string line = "@@WTOK";
                for (int32_t nt : out_next) {
                    line.push_back(' ');
                    line += std::to_string(nt);
                }
                char msbuf[32];
                std::snprintf(msbuf, sizeof(msbuf), " %.2f\n", ms);
                line += msbuf;
                b70::serve::write_line_locked(stdout, line);
            }
            std::fflush(stdout);
        } else if (cmd == "G") {
            int max_gen = 64;
            iss >> max_gen;
            std::vector<int32_t> stops;
            int32_t st;
            while (iss >> st) stops.push_back(st);
            const bool constrained = json.active();
            if (constrained) {
                if (!json.match_stops(stops)) {
                    std::printf("@@ERR bad_request G: stop ids do not match J\n");
                    std::fflush(stdout);
                    continue;   // keep the pending prediction for a corrected request
                }
            } else {
                if (stops.empty() && eng.cfg.eos_id >= 0) stops.push_back(eng.cfg.eos_id);
                if (eng.cfg.eot_id >= 0) stops.push_back(eng.cfg.eot_id);
            }

            auto is_stop = [&](int32_t id) {
                for (int32_t s : stops) if (s == id) return true;
                return false;
            };

            if (eng.graph) eng.graph->reset_mtp_stats();
            auto t0 = std::chrono::steady_clock::now();
            int gen_n = 0;
            int32_t cur = pending_tok;
            pending_tok = -1;
            std::vector<int32_t> step_toks;
            char out_buf[256];
            // B70_TP_DIAG: the same step/acceptance counters the --prompt path prints in DECODE, so a
            // slow serve request can be told apart from a slow engine (they were confused in #618).
            const bool diag_gen = b70::env_flag("B70_TP_DIAG", false);
            int total_drafted = 0, total_accepted = 0, mtp_steps = 0;
            auto check_cancel = [&]() -> bool {
                if (!ctrl.opt_in) return false;
                if (ctrl.abort_requested) return true;
                input.poll_for_cancel(ctrl.abort_requested);
                return ctrl.abort_requested;
            };
            try {
                if (check_cancel()) throw b70::RequestCancelled();
                if (gen_n < max_gen && cur >= 0) {
                    if (constrained) eng.graph->json_commit(cur);
                    if (is_stop(cur)) {
                        std::printf("@@EOS %d\n", cur);
                        std::fflush(stdout);
                        cur = -1;
                    } else {
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
                while (gen_n < max_gen && cur >= 0 && eng.cur_pos + 1 < eng.max_ctx) {
                    if (check_cancel()) throw b70::RequestCancelled();
                    if (eng.mtp_draft_count() > 0 && !constrained && eng.speculative_allowed()) {
                        int rem = max_gen - gen_n;
                        int dn = 0, an = 0;
                        eng.decode_step_mtp(cur, rem, step_toks, &dn, &an, &stops);
                        total_drafted += dn;
                        total_accepted += an;
                        ++mtp_steps;
                        if (step_toks.empty()) break;
                        int bpos = 0;
                        bool stopped = false;
                        for (size_t si = 0; si < step_toks.size(); ++si) {
                            int32_t t = step_toks[si];
                            if (is_stop(t)) {
                                bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@EOS %d\n", t);
                                stopped = true;
                                break;
                            }
                            bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@TOK %d\n", t);
                            gen_n++;
                            cur = t;
                            if (gen_n >= max_gen) { stopped = true; break; }
                        }
                        if (bpos > 0) {
                            std::fwrite(out_buf, 1, static_cast<size_t>(bpos), stdout);
                            std::fflush(stdout);
                        }
                        if (stopped) break;
                    } else {
                        cur = eng.decode_step(cur);
                        if (constrained) eng.graph->json_commit(cur);
                        if (cur < 0) break;
                        if (is_stop(cur)) {
                            std::printf("@@EOS %d\n", cur);
                            std::fflush(stdout);
                            break;
                        }
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
                if (check_cancel()) throw b70::RequestCancelled();
            } catch (const b70::RequestCancelled&) {
                b70::serve::reset_request_state(eng, pending_tok);
                ctrl.abort_requested = false;
                auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("@@ABORTED decode emitted=%d elapsed_ms=%.2f\n", gen_n, ms);
                std::fflush(stdout);
                continue;
            } catch (const b70::JsonDeadEnd&) {
                pending_tok = -1;
                std::printf("@@ERR json_dead_end\n");
                std::fflush(stdout);
                continue;
            } catch (const std::exception& e) {
                pending_tok = -1;
                std::printf("@@ERR failed G: %s\n", e.what());
                std::fflush(stdout);
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (diag_gen && mtp_steps > 0) {
                std::fprintf(stderr,
                             "[B70_TP_DIAG] serve_gen tok=%d steps=%d tok/step=%.2f avg_nd=%.2f "
                             "accept=%d/%d (%.1f%%) ms/step=%.2f\n",
                             gen_n, mtp_steps, static_cast<double>(gen_n) / mtp_steps,
                             static_cast<double>(total_drafted) / mtp_steps,
                             total_accepted, total_drafted,
                             100.0 * total_accepted / std::max(total_drafted, 1),
                             ms / mtp_steps);
                std::fflush(stderr);
            }
            if (mtp_steps > 0 && eng.mtp_is_adaptive()) {
                const double avg_nd = static_cast<double>(total_drafted) / std::max(mtp_steps, 1);
                const double tok_per_step = static_cast<double>(gen_n) / std::max(mtp_steps, 1);
                const std::string mode_s = eng.quality_desc(", ") + eng.wire_desc(", ");
                std::printf("DECODE  %d tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d(adapt), steps=%d, avg_nd=%.2f, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen_n, ms, gen_n * 1000.0 / std::max(ms, 1e-3),
                            eng.kv_name(), eng.cards.size(), eng.wide_slots,
                            eng.mtp_draft_count(), mtp_steps, avg_nd, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
                std::fflush(stdout);
            }
            if (mtp_steps > 0 && b70::env_flag("B70_MTP_STATS", false) && eng.graph) {
                const std::string stats = eng.graph->mtp_stats_desc();
                if (!stats.empty()) {
                    std::printf("MTP_STATS %s\n", stats.c_str());
                    std::fflush(stdout);
                }
            }
            if (mtp_steps > 0 && b70::env_flag("B70_MTP_TRACE", false) && eng.graph) {
                const std::string trace = eng.graph->mtp_trace_desc();
                if (!trace.empty()) {
                    std::fwrite(trace.data(), 1, trace.size(), stdout);
                    std::fflush(stdout);
                }
            }
            if (constrained) {
                std::printf("@@DONE %d %.2f json_complete=%d\n", gen_n, ms, json.complete() ? 1 : 0);
            } else {
                std::printf("@@DONE %d %.2f\n", gen_n, ms);
            }
            std::fflush(stdout);
        } else {
            std::printf("@@ERR unknown_cmd\n");
            std::fflush(stdout);
        }
    }
}

static int run_wide_prefix_bench(
    b70::UniversalEngine& eng, int B, const std::vector<std::vector<int32_t>>& slot_prompts, int gen_n
) {
    if (!eng.supports_wide_prefix_snapshots()) {
        std::fprintf(stderr, "[arc-engine] ERROR: B70_WIDE_PREFIX_BENCH requires --wide-prefix-snapshots "
                             "(B70_WIDE_PREFIX_SNAPSHOTS=1)\n");
        return 1;
    }
    const int P = static_cast<int>(slot_prompts[0].size());
    if (P < 2) {
        std::fprintf(stderr, "[arc-engine] ERROR: wide prefix bench needs a prompt of at least 2 tokens\n");
        return 1;
    }
    const int split_req = b70::env_int("B70_WIDE_PREFIX_SPLIT", std::max(1, P / 2));
    const int prefix_len = std::max(1, std::min(P - 1, split_req));
    const int suffix_len = P - prefix_len;
    const int vocab = std::max(1, eng.cfg.vocab_size);
    auto safe_tok = [&](int64_t raw) -> int32_t {
        int32_t t = static_cast<int32_t>(((raw % vocab) + vocab) % vocab);
        while (t == eng.cfg.eos_id || t == eng.cfg.eot_id) {
            t = static_cast<int32_t>((static_cast<int64_t>(t) + 1) % vocab);
        }
        return t;
    };
    std::vector<int32_t> slots(static_cast<size_t>(B));
    std::vector<int32_t> pos_arr(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<int32_t> out_next(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = b;

    auto run_token_prompt = [&](const std::vector<std::vector<int32_t>>& seqs, int len, int start_pos,
                                std::vector<std::vector<int32_t>>* gen_out, int gen_steps,
                                std::vector<std::vector<int32_t>>* first_tokens = nullptr) -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < len; ++p) {
            for (int b = 0; b < B; ++b) {
                toks[static_cast<size_t>(b)] = seqs[static_cast<size_t>(b)][static_cast<size_t>(start_pos + p)];
                pos_arr[static_cast<size_t>(b)] = start_pos + p;
            }
            eng.decode_wide(toks, slots, pos_arr, out_next);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (first_tokens) {
            first_tokens->assign(static_cast<size_t>(B), {});
            for (int b = 0; b < B; ++b)
                (*first_tokens)[static_cast<size_t>(b)].push_back(out_next[static_cast<size_t>(b)]);
        }
        if (gen_out) {
            gen_out->assign(static_cast<size_t>(B), {});
            std::vector<int32_t> cur = out_next;
            for (int b = 0; b < B; ++b)
                (*gen_out)[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
            for (int step = 0; step < gen_steps; ++step) {
                for (int b = 0; b < B; ++b) {
                    toks[static_cast<size_t>(b)] = cur[static_cast<size_t>(b)];
                    pos_arr[static_cast<size_t>(b)] = P + step;
                }
                eng.decode_wide(toks, slots, pos_arr, out_next);
                for (int b = 0; b < B; ++b) {
                    cur[static_cast<size_t>(b)] = out_next[static_cast<size_t>(b)];
                    (*gen_out)[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
                }
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        (void)t1; (void)t2;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Cold token-by-token wide reference: full prompt + gen greedy tokens.
    eng.reset();
    std::vector<std::vector<int32_t>> cold_gen;
    (void)run_token_prompt(slot_prompts, P, 0, &cold_gen, gen_n);

    // Prefix prefill (token-by-token) then save one snapshot per slot.
    eng.reset();
    const double token_prefix_ms = run_token_prompt(slot_prompts, prefix_len, 0, nullptr, 0);
    std::vector<size_t> snap_bytes(static_cast<size_t>(B), 0);
    for (int b = 0; b < B; ++b) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t pos = -1;
        size_t bytes = 0;
        std::vector<int> evicted;
        const bool ok = eng.wide_prefix_snapshot_save(b, b, &pos, &bytes, &evicted);
        auto t1 = std::chrono::steady_clock::now();
        if (!ok || pos != prefix_len) {
            std::fprintf(stderr, "[arc-engine] ERROR: wide prefix save slot=%d failed (pos=%d want=%d)\n",
                         b, pos, prefix_len);
            return 1;
        }
        snap_bytes[static_cast<size_t>(b)] = bytes;
        std::printf("WIDE_PREFIX_SAVE slot=%d pos=%d bytes=%zu save_ms=%.2f\n",
                    b, pos, bytes, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // A snapshot captured from one slot must not restore into another slot (fail-closed).
    int cross_slot_rejected = 0;
    if (B >= 2) {
        int32_t cpos = -1;
        size_t cbytes = 0;
        if (!eng.wide_prefix_snapshot_restore(1, 0, &cpos, &cbytes)) ++cross_slot_rejected;
        std::printf("WIDE_PREFIX_CROSS_SLOT_%s\n", cross_slot_rejected ? "REJECTED" : "ACCEPTED");
    }

    // Reuse/overwrite both slots with a different prompt at position 0 (no graph reset).
    std::vector<std::vector<int32_t>> alt_prompts(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        alt_prompts[static_cast<size_t>(b)].resize(static_cast<size_t>(prefix_len));
        for (int i = 0; i < prefix_len; ++i) {
            alt_prompts[static_cast<size_t>(b)][static_cast<size_t>(i)] =
                safe_tok(static_cast<int64_t>(slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(i)]) +
                         101 + 17 * b + i * 5);
        }
    }
    (void)run_token_prompt(alt_prompts, prefix_len, 0, nullptr, 0);

    // Restore each slot's prefix and continue the suffix + generation with the same wide path.
    double restore_total_ms = 0.0;
    for (int b = 0; b < B; ++b) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t pos = -1;
        size_t bytes = 0;
        const bool ok = eng.wide_prefix_snapshot_restore(b, b, &pos, &bytes);
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        restore_total_ms += ms;
        if (!ok || pos != prefix_len) {
            std::fprintf(stderr, "[arc-engine] ERROR: wide prefix restore slot=%d failed (pos=%d want=%d)\n",
                         b, pos, prefix_len);
            return 1;
        }
        std::printf("WIDE_PREFIX_RESTORE slot=%d pos=%d bytes=%zu restore_ms=%.2f\n", b, pos, bytes, ms);
    }

    // Continue suffix in token-by-token wide order and collect next-token + gen greedy stream.
    std::vector<std::vector<int32_t>> restored_gen;
    for (int b = 0; b < B; ++b) restored_gen.push_back({});
    // Feed the suffix tokens; the next token after the last suffix token is the first emitted token.
    for (int p = 0; p < suffix_len; ++p) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] =
                slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(prefix_len + p)];
            pos_arr[static_cast<size_t>(b)] = prefix_len + p;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
    }
    std::vector<int32_t> cur = out_next;
    for (int b = 0; b < B; ++b) restored_gen[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
    for (int step = 0; step < gen_n; ++step) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = cur[static_cast<size_t>(b)];
            pos_arr[static_cast<size_t>(b)] = P + step;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
        for (int b = 0; b < B; ++b) {
            cur[static_cast<size_t>(b)] = out_next[static_cast<size_t>(b)];
            restored_gen[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
        }
    }

    int exact_slots = 0;
    int matched = 0;
    int total = 0;
    for (int b = 0; b < B; ++b) {
        bool exact = cold_gen[static_cast<size_t>(b)].size() == restored_gen[static_cast<size_t>(b)].size();
        const size_t n = std::min(cold_gen[static_cast<size_t>(b)].size(), restored_gen[static_cast<size_t>(b)].size());
        for (size_t i = 0; i < n; ++i) {
            ++total;
            if (cold_gen[static_cast<size_t>(b)][i] == restored_gen[static_cast<size_t>(b)][i]) ++matched;
            else exact = false;
        }
        if (exact) ++exact_slots;
        std::printf("WIDE_PREFIX_TOKENS_COLD slot=%d ", b);
        for (size_t i = 0; i < cold_gen[static_cast<size_t>(b)].size(); ++i)
            std::printf("%s%d", i ? "," : "", cold_gen[static_cast<size_t>(b)][i]);
        std::printf("\n");
        std::printf("WIDE_PREFIX_TOKENS_RESTORED slot=%d ", b);
        for (size_t i = 0; i < restored_gen[static_cast<size_t>(b)].size(); ++i)
            std::printf("%s%d", i ? "," : "", restored_gen[static_cast<size_t>(b)][i]);
        std::printf("\n");
    }
    std::printf("WIDE_PREFIX_PARITY  slots=0..%d tokens=%d/%d (%.2f%%) | exact_slots=%d/%d [%s]\n",
                B - 1, matched, total, 100.0 * static_cast<double>(matched) / std::max(total, 1),
                exact_slots, B, exact_slots == B ? "EXACT PASS" : "DIFF");

    double chunked_prefix_ms = -1.0;
    if (eng.supports_wide_prefill_chunk()) {
        eng.reset();
        const int max_rows = std::min(256, static_cast<int>(b70::qsa_wide::kMaxWideChunkRows));
        std::vector<int> pos(static_cast<size_t>(B), 0);
        std::vector<int32_t> out_by_slot;
        auto c0 = std::chrono::steady_clock::now();
        while (true) {
            int remaining = 0;
            for (int b = 0; b < B; ++b) if (pos[static_cast<size_t>(b)] < prefix_len) ++remaining;
            if (remaining == 0) break;
            const int share = std::max(1, max_rows / remaining);
            std::vector<int32_t> ct, cs, cp;
            for (int b = 0; b < B; ++b) {
                int& pb = pos[static_cast<size_t>(b)];
                if (pb >= prefix_len) continue;
                const int take = std::min(share, prefix_len - pb);
                for (int k = 0; k < take; ++k) {
                    ct.push_back(slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(pb + k)]);
                    cs.push_back(b);
                    cp.push_back(pb + k);
                }
                pb += take;
            }
            if (ct.empty()) break;
            eng.prefill_wide_chunk(ct, cs, cp, out_by_slot);
        }
        auto c1 = std::chrono::steady_clock::now();
        chunked_prefix_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
    }
    const double restore_per_slot = restore_total_ms / std::max(B, 1);
    const double token_per_slot = token_prefix_ms / std::max(B, 1);
    std::printf("WIDE_PREFIX_LATENCY prefix_len=%d suffix_len=%d slots=%d restore_total_ms=%.2f restore_per_slot_ms=%.2f "
                "token_prefill_total_ms=%.2f token_prefill_per_slot_ms=%.2f chunked_prefill_total_ms=%.2f "
                "speedup_vs_token=%.2fx speedup_vs_chunked=%.2fx cross_slot_rejected=%d/%d\n",
                prefix_len, suffix_len, B, restore_total_ms, restore_per_slot,
                token_prefix_ms, token_per_slot, chunked_prefix_ms,
                token_per_slot / std::max(restore_per_slot, 1e-3),
                chunked_prefix_ms > 0.0 ? chunked_prefix_ms / std::max(restore_total_ms, 1e-3) : 0.0,
                cross_slot_rejected, B >= 2 ? 1 : 0);
    return exact_slots == B ? 0 : 1;
}

static int run_wide_bench(
    b70::UniversalEngine& eng, int B, const std::vector<int32_t>& user_prompt, int gen_n
) {
    if (!eng.graph || !eng.graph->supports_wide_batch()) {
        std::fprintf(stderr, "[arc-engine] ERROR: architecture '%s' does not support wide-batch mode\n",
                     eng.cfg.arch.c_str());
        return 1;
    }
    if (B <= 0 || B > eng.wide_slots) {
        std::fprintf(stderr, "[arc-engine] ERROR: --wide-bench %d exceeds allocated slots=%d\n", B, eng.wide_slots);
        return 1;
    }

    auto safe_tok = [&](int64_t raw) -> int32_t {
        int64_t v = std::max<int64_t>(1, eng.cfg.vocab_size);
        int32_t t = static_cast<int32_t>(((raw % v) + v) % v);
        while (t == eng.cfg.eos_id || t == eng.cfg.eot_id) {
            t = static_cast<int32_t>((static_cast<int64_t>(t) + 1) % v);
        }
        return t;
    };

    const int32_t bos = (eng.cfg.bos_id >= 0) ? eng.cfg.bos_id : 1;
    std::vector<std::vector<int32_t>> slot_prompts(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        if (!user_prompt.empty()) {
            slot_prompts[static_cast<size_t>(b)] = user_prompt;
            if (b > 0) {
                slot_prompts[static_cast<size_t>(b)].back() =
                    safe_tok(static_cast<int64_t>(user_prompt.back()) + static_cast<int64_t>(b) * 7);
            }
        } else {
            slot_prompts[static_cast<size_t>(b)] = {
                bos,
                safe_tok(static_cast<int64_t>(bos) + 11 + static_cast<int64_t>(b) * 3),
                safe_tok(static_cast<int64_t>(bos) + 37 + static_cast<int64_t>(b) * 5),
                safe_tok(static_cast<int64_t>(bos) + 73 + static_cast<int64_t>(b) * 11),
            };
        }
    }

    const int P = static_cast<int>(slot_prompts[0].size());
    if (P + gen_n > eng.max_ctx) {
        std::fprintf(stderr, "[arc-engine] ERROR: prompt(%d) + gen(%d) exceeds max_ctx(%d)\n",
                     P, gen_n, eng.max_ctx);
        return 1;
    }

    eng.reset();
    std::vector<int32_t> slots(static_cast<size_t>(B));
    std::vector<int32_t> pos_arr(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<int32_t> out_next(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = b;

    auto t0 = std::chrono::steady_clock::now();
    int chunk_calls = 0;
    int chunk_rows_total = 0;
    if (b70::env_flag("B70_WIDE_CHUNK_PREFILL", false) && eng.supports_wide_prefill_chunk()) {
        const int max_rows = std::min(256, static_cast<int>(b70::qsa_wide::kMaxWideChunkRows));
        std::vector<int> pos(static_cast<size_t>(B), 0);
        std::vector<int32_t> out_by_slot;
        while (true) {
            int remaining_slots = 0;
            for (int b = 0; b < B; ++b) if (pos[static_cast<size_t>(b)] < P) ++remaining_slots;
            if (remaining_slots == 0) break;
            const int share = std::max(1, max_rows / remaining_slots);
            std::vector<int32_t> ct, cs, cp;
            ct.reserve(static_cast<size_t>(max_rows));
            cs.reserve(static_cast<size_t>(max_rows));
            cp.reserve(static_cast<size_t>(max_rows));
            for (int b = 0; b < B; ++b) {
                int& pb = pos[static_cast<size_t>(b)];
                if (pb >= P) continue;
                const int take = std::min(share, P - pb);
                for (int k = 0; k < take; ++k) {
                    ct.push_back(slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(pb + k)]);
                    cs.push_back(static_cast<int32_t>(b));
                    cp.push_back(static_cast<int32_t>(pb + k));
                }
                pb += take;
            }
            if (ct.empty()) break;
            if (ct.size() > static_cast<size_t>(max_rows)) {
                std::fprintf(stderr, "[arc-engine] ERROR: wide chunk prefill exceeded max rows\n");
                return 1;
            }
            eng.prefill_wide_chunk(ct, cs, cp, out_by_slot);
            chunk_rows_total += static_cast<int>(ct.size());
            ++chunk_calls;
            for (int b = 0; b < B; ++b) {
                if (pos[static_cast<size_t>(b)] == P && out_by_slot[static_cast<size_t>(b)] >= 0) {
                    out_next[static_cast<size_t>(b)] = out_by_slot[static_cast<size_t>(b)];
                }
            }
        }
        std::printf("WIDE_CHUNK_PREFILL calls=%d rows=%d max_rows=%d\n", chunk_calls, chunk_rows_total, max_rows);
    } else {
        for (int p = 0; p < P; ++p) {
            for (int b = 0; b < B; ++b) {
                toks[static_cast<size_t>(b)] = slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(p)];
                pos_arr[static_cast<size_t>(b)] = p;
            }
            eng.decode_wide(toks, slots, pos_arr, out_next);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::vector<int32_t>> wide_gen(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        wide_gen[static_cast<size_t>(b)].reserve(static_cast<size_t>(gen_n + 1));
        wide_gen[static_cast<size_t>(b)].push_back(out_next[static_cast<size_t>(b)]);
    }

    std::vector<int32_t> cur = out_next;
    auto t2 = std::chrono::steady_clock::now();
    for (int step = 0; step < gen_n; ++step) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = cur[static_cast<size_t>(b)];
            pos_arr[static_cast<size_t>(b)] = P + step;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
        for (int b = 0; b < B; ++b) {
            cur[static_cast<size_t>(b)] = out_next[static_cast<size_t>(b)];
            wide_gen[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    const int pref_toks = B * P;
    const int dec_toks  = B * gen_n;
    const double pref_agg_tps = pref_toks * 1000.0 / std::max(pref_ms, 1e-3);
    const double dec_agg_tps  = dec_toks  * 1000.0 / std::max(dec_ms,  1e-3);
    const double dec_slot_tps = gen_n     * 1000.0 / std::max(dec_ms,  1e-3);
    const double step_ms      = dec_ms / std::max(gen_n, 1);

    std::printf("WIDE_PREFILL B=%d P=%d (%d tok) in %.2f ms (%.1f agg tok/s)\n",
                B, P, pref_toks, pref_ms, pref_agg_tps);
    std::printf("WIDE_DECODE  B=%d gen=%d (%d tok) in %.2f ms | %.2f agg tok/s | %.2f tok/s/slot | %.2f ms/step [kv=%s, tp=%zu, slots=%d, ctx=%d]\n",
                B, gen_n, dec_toks, dec_ms, dec_agg_tps, dec_slot_tps, step_ms,
                eng.kv_name(), eng.cards.size(), eng.wide_slots, eng.max_ctx);

    // Exact parity check of slots 0..B-1 against single-slot forward_chunk
    const int default_parity = (B * gen_n <= 256) ? gen_n : std::min(gen_n, std::max(8, 10 - P));
    const int req_parity = b70::env_int("B70_WIDE_PARITY_STEPS", default_parity);
    const int parity_steps = (req_parity < 0) ? gen_n : std::min(gen_n, req_parity);
    if (parity_steps > 0) {
        int matched_toks = 0;
        int total_toks = 0;
        int exact_slots = 0;
        int first_bad_slot = -1, first_bad_step = -1;
        int32_t first_bad_wide = -1, first_bad_ref = -1;

        for (int b = 0; b < B; ++b) {
            eng.reset();
            int32_t ref_tok = eng.forward_chunk(slot_prompts[static_cast<size_t>(b)].data(), P, true);
            bool slot_ok = true;
            ++total_toks;
            if (ref_tok == wide_gen[static_cast<size_t>(b)][0]) {
                ++matched_toks;
            } else {
                slot_ok = false;
                if (first_bad_slot < 0) {
                    first_bad_slot = b; first_bad_step = 0;
                    first_bad_wide = wide_gen[static_cast<size_t>(b)][0];
                    first_bad_ref  = ref_tok;
                }
            }
            for (int step = 0; step < parity_steps; ++step) {
                ref_tok = eng.forward_chunk(&ref_tok, 1, true);
                ++total_toks;
                const int32_t wtok = wide_gen[static_cast<size_t>(b)][static_cast<size_t>(step + 1)];
                if (ref_tok == wtok) {
                    ++matched_toks;
                } else {
                    slot_ok = false;
                    if (first_bad_slot < 0) {
                        first_bad_slot = b; first_bad_step = step + 1;
                        first_bad_wide = wtok;
                        first_bad_ref  = ref_tok;
                    }
                }
            }
            if (slot_ok) ++exact_slots;
        }
        const double match_pct = 100.0 * static_cast<double>(matched_toks) / std::max(total_toks, 1);
        std::printf("WIDE_PARITY  slots=0..%d steps=%d/%d | tokens=%d/%d (%.2f%%) | exact_slots=%d/%d [%s]\n",
                    B - 1, parity_steps, gen_n, matched_toks, total_toks, match_pct,
                    exact_slots, B, (exact_slots == B) ? "EXACT PASS" : "DIFF");
        if (first_bad_slot >= 0) {
            std::printf("WIDE_PARITY_FIRST_DIFF slot=%d step=%d wide=%d ref=%d\n",
                        first_bad_slot, first_bad_step, first_bad_wide, first_bad_ref);
        }
    }

    if (b70::env_flag("B70_WIDE_BENCH_MIXED", false) && B >= 2) {
        auto prefill_one_slot = [&](int slot, const std::vector<int32_t>& pt, int& next_tok) -> double {
            auto t_start = std::chrono::steady_clock::now();
            next_tok = -1;
            const int PP = static_cast<int>(pt.size());
            if (eng.supports_wide_prefill_chunk()) {
                const int max_rows = std::min(256, static_cast<int>(b70::qsa_wide::kMaxWideChunkRows));
                for (int p0 = 0; p0 < PP; p0 += max_rows) {
                    const int take = std::min(max_rows, PP - p0);
                    std::vector<int32_t> ct(static_cast<size_t>(take));
                    std::vector<int32_t> cs(static_cast<size_t>(take), slot);
                    std::vector<int32_t> cp(static_cast<size_t>(take));
                    for (int k = 0; k < take; ++k) {
                        ct[static_cast<size_t>(k)] = pt[static_cast<size_t>(p0 + k)];
                        cp[static_cast<size_t>(k)] = p0 + k;
                    }
                    std::vector<int32_t> out_by_slot;
                    eng.prefill_wide_chunk(ct, cs, cp, out_by_slot);
                    next_tok = out_by_slot[static_cast<size_t>(slot)];
                }
            } else {
                std::vector<int32_t> t1(1), s1(1), p1(1), o1(1);
                s1[0] = slot;
                for (int p = 0; p < PP; ++p) {
                    t1[0] = pt[static_cast<size_t>(p)];
                    p1[0] = p;
                    eng.decode_wide(t1, s1, p1, o1);
                    next_tok = o1[0];
                }
            }
            auto t_end = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t_end - t_start).count();
        };

        const int mixed_gen = std::max(1, gen_n);
        std::vector<int32_t> one_tok(1), one_slot(1), one_pos(1), one_out(1);
        one_slot[0] = 0;

        // Phase 1: slot 0 decodes while slot 1 stays dormant.
        eng.reset();
        int32_t cur0 = -1;
        (void)prefill_one_slot(0, slot_prompts[0], cur0);
        auto td0 = std::chrono::steady_clock::now();
        double dormant_sum = 0.0;
        for (int step = 0; step < mixed_gen; ++step) {
            one_tok[0] = cur0;
            one_pos[0] = P + step;
            auto ts = std::chrono::steady_clock::now();
            eng.decode_wide(one_tok, one_slot, one_pos, one_out);
            auto te = std::chrono::steady_clock::now();
            dormant_sum += std::chrono::duration<double, std::milli>(te - ts).count();
            cur0 = one_out[0];
        }
        auto td1 = std::chrono::steady_clock::now();
        const double dormant_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        std::printf("WIDE_MIXED_DORMANT B=%d gen=%d slot0_itl_ms=%.2f slot0_step_ms=%.2f slot0_tok_s=%.2f total_ms=%.2f\n",
                    B, mixed_gen, dormant_sum / mixed_gen, dormant_ms / mixed_gen,
                    mixed_gen * 1000.0 / std::max(dormant_ms, 1e-3), dormant_ms);

        // Phase 2: slot 0 decodes while slot 1 prefills in chunks (or token steps when chunk off).
        eng.reset();
        cur0 = -1;
        (void)prefill_one_slot(0, slot_prompts[0], cur0);
        int pos1 = 0;
        int32_t slot1_next = -1;
        const int P1 = P;
        const int chunk_per_step = std::max(1, (P1 + mixed_gen - 1) / mixed_gen);
        double active_decode_sum = 0.0;
        double active_prefill_sum = 0.0;
        int prefill_calls = 0;
        for (int step = 0; step < mixed_gen; ++step) {
            one_tok[0] = cur0;
            one_pos[0] = P + step;
            auto ts = std::chrono::steady_clock::now();
            eng.decode_wide(one_tok, one_slot, one_pos, one_out);
            auto te = std::chrono::steady_clock::now();
            active_decode_sum += std::chrono::duration<double, std::milli>(te - ts).count();
            cur0 = one_out[0];
            if (pos1 < P1) {
                const int take = std::min(chunk_per_step, P1 - pos1);
                auto ps = std::chrono::steady_clock::now();
                if (eng.supports_wide_prefill_chunk()) {
                    std::vector<int32_t> ct(static_cast<size_t>(take));
                    std::vector<int32_t> cs(static_cast<size_t>(take), 1);
                    std::vector<int32_t> cp(static_cast<size_t>(take));
                    for (int k = 0; k < take; ++k) {
                        ct[static_cast<size_t>(k)] = slot_prompts[1][static_cast<size_t>(pos1 + k)];
                        cp[static_cast<size_t>(k)] = pos1 + k;
                    }
                    std::vector<int32_t> out_by_slot;
                    eng.prefill_wide_chunk(ct, cs, cp, out_by_slot);
                    if (pos1 + take >= P1) slot1_next = out_by_slot[1];
                } else {
                    std::vector<int32_t> s1(1, 1), p1(1), o1(1);
                    for (int k = 0; k < take; ++k) {
                        std::vector<int32_t> t1(1, slot_prompts[1][static_cast<size_t>(pos1 + k)]);
                        p1[0] = pos1 + k;
                        eng.decode_wide(t1, s1, p1, o1);
                        slot1_next = o1[0];
                    }
                }
                auto pe = std::chrono::steady_clock::now();
                active_prefill_sum += std::chrono::duration<double, std::milli>(pe - ps).count();
                pos1 += take;
                ++prefill_calls;
            }
        }
        std::printf("WIDE_MIXED_PREFILL B=%d gen=%d slot0_itl_ms=%.2f slot0_step_ms=%.2f slot0_tok_s=%.2f "
                    "slot1_chunk_ms=%.2f chunk_calls=%d slot1_next=%d\n",
                    B, mixed_gen, active_decode_sum / mixed_gen, active_decode_sum / mixed_gen,
                    mixed_gen * 1000.0 / std::max(active_decode_sum, 1e-3),
                    active_prefill_sum / std::max(prefill_calls, 1), prefill_calls, slot1_next);
    }

    if (b70::env_flag("B70_WIDE_PREFIX_BENCH", false)) {
        const int rc = run_wide_prefix_bench(eng, B, slot_prompts, gen_n);
        if (rc != 0) return rc;
    }

    std::printf("SLOT0_TOKENS ");
    for (size_t i = 0; i < wide_gen[0].size(); ++i) {
        std::printf("%s%d", i ? "," : "", wide_gen[0][i]);
    }
    std::printf("\n");
    return 0;
}

static std::string path_basename(const char* p) {
    if (!p) return "";
    std::string_view sv(p);
    auto slash = sv.find_last_of("/\\");
    return std::string(slash == std::string_view::npos ? sv : sv.substr(slash + 1));
}

static bool is_inkling2_arch(std::string_view arch) {
    return arch == "inkling2" || arch == "inkling2_loop";
}

static bool env_wants_inkling2_wide() {
    if (const char* sp = std::getenv("INK_SPLIT_PIPE"); sp && sp[0] != '\0' && std::strcmp(sp, "0") != 0) {
        return true;
    }
    if (const char* sq = std::getenv("INK_SEQS"); sq && sq[0] != '\0') {
        if (std::atoi(sq) > 8) return true;
    }
    return false;
}

// Fast, zero-GPU GGUF header metadata peeker for `general.architecture`.
// Only reads the leading KV table (never maps tensors or touches any GPU).
static std::string peek_gguf_architecture(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    auto rd_u32 = [&](uint32_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 4));
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 8));
    };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n) || n > (1ull << 24)) return false;
        s.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        return static_cast<bool>(f.read(s.data(), static_cast<std::streamsize>(n)));
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(f);
    };
    auto scalar_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](uint32_t t) -> bool {
        if (t == 8) {
            uint64_t n = 0;
            return rd_u64(n) && skip_bytes(n);
        }
        if (t == 9) {
            uint32_t at = 0;
            uint64_t cnt = 0;
            if (!rd_u32(at) || !rd_u64(cnt)) return false;
            if (at == 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t n = 0;
                    if (!rd_u64(n) || !skip_bytes(n)) return false;
                }
                return true;
            }
            const uint64_t sz = scalar_size(at);
            return sz > 0 && skip_bytes(sz * cnt);
        }
        const uint64_t sz = scalar_size(t);
        return sz > 0 && skip_bytes(sz);
    };

    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return "";
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(ver) || (ver != 2 && ver != 3) || !rd_u64(n_tensors) || !rd_u64(n_kv)) return "";
    (void)n_tensors;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd_str(key) || !rd_u32(vtype)) return "";
        if (key == "general.architecture" && vtype == 8) {
            std::string arch;
            return rd_str(arch) ? arch : "";
        }
        if (!skip_val(vtype)) return "";
    }
    return "";
}

struct ScopedTempFile {
    std::string path;
    ~ScopedTempFile() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

static int dispatch_shifted_inkling2(int argc, char** argv, bool wide) {
    std::vector<char*> sub_argv;
    sub_argv.reserve(static_cast<size_t>(argc));
    sub_argv.push_back(argv[0]);
    for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
    const int sub_argc = static_cast<int>(sub_argv.size());
    return wide ? b70::inkling2_wide_main(sub_argc, sub_argv.data())
                : b70::inkling2_single_main(sub_argc, sub_argv.data());
}

int main(int argc, char** argv) {
    // Level Zero VMM KV (B70_VMM_KV) needs the free-VRAM aspect, which only exists
    // when the sysman environment variable is set before the SYCL runtime initializes.
    ::setenv("ZES_ENABLE_SYSMAN", "1", /*overwrite=*/0);
    std::string vision_card_env;
    if (const char* vc = std::getenv("B70_QWEN4_VISION_CARD"); vc && *vc) vision_card_env = vc;
    std::string vision_residency_env;
    if (const char* vr = std::getenv("B70_QWEN4_VISION_RESIDENCY"); vr && *vr) vision_residency_env = vr;
#if defined(__linux__)
    // Private CLI-to-factory handoff: an inherited path must never attach an encoder.
    unsetenv("B70_QWEN4_VISION_PATH");
    unsetenv("B70_QWEN4_VISION_CARD");
    unsetenv("B70_QWEN4_VISION_RESIDENCY");
#endif
    // 1) Drop-in compatibility dispatch when invoked via ink_run / ink_run_multi symlink
    const std::string prog_name = path_basename(argc > 0 ? argv[0] : nullptr);
    if (prog_name == "ink_run") {
        return b70::inkling2_single_main(argc, argv);
    }
    if (prog_name == "ink_run_multi") {
        return b70::inkling2_wide_main(argc, argv);
    }

    // 2) Explicit embedded Inkling-2-Mini submodes & native positional invocation
    if (argc > 1) {
        std::string_view a1(argv[1]);
        if (a1 == "--inkling2-single") {
            return dispatch_shifted_inkling2(argc, argv, false);
        }
        if (a1 == "--inkling2-wide") {
            return dispatch_shifted_inkling2(argc, argv, true);
        }
        if (a1 == "-multi-bench") {
            return b70::inkling2_wide_main(argc, argv);
        }
        if (argc >= 4 && !a1.empty() && a1[0] != '-') {
            const std::string pos_arch = peek_gguf_architecture(std::string(a1));
            if (is_inkling2_arch(pos_arch)) {
                return env_wants_inkling2_wide()
                    ? b70::inkling2_wide_main(argc, argv)
                    : b70::inkling2_single_main(argc, argv);
            }
        }
    }

    std::string model_path;
    std::string ple_path;
    std::string draft_path;
    std::string mtp_head_path; // --mtp-head <donor.gguf>: Qwen4 GGUF MTP head donor
    std::string vision_path;
    std::string vision_card = vision_card_env;
    bool vision_card_cli = false;
    std::string vision_residency = vision_residency_env;
    bool vision_residency_cli = false;
    std::string dflash_dir;   // Wave-8B: native Qwen4 DFlash-2 drafter (safetensors dir); --spec = max drafts
    std::string xedraft_dir;  // #754: opt-in XeDraft v2/Glimpse drafter (mutually exclusive with --dflash)
    int spec_k = -1;
    bool force_wide = false;
    bool wide_chunk_prefill = b70::env_flag("B70_WIDE_CHUNK_PREFILL", false);
    bool wide_prefix_snapshots = b70::env_flag("B70_WIDE_PREFIX_SNAPSHOTS", false);
    bool print_dispatch = false;
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
    std::string cards_csv;
    int max_ctx = 8192;
    int slots = 1;
    int mtp_draft = -1;
    b70::AdaptiveMtpConfig mtp_adaptive{};
    mtp_adaptive.enabled = b70::env_flag("B70_MTP_ADAPTIVE", false);
    bool mtp_tau_explicit = false;
    bool mtp_tau_cum_explicit = false;
    bool mtp_decay_explicit = false;
    bool mtp_drop_tail_explicit = false;
    int mtp_min_nd_cli = -1;
    if (const char* s = std::getenv("B70_MTP_TAU"))         { mtp_adaptive.tau_step    = std::strtof(s, nullptr); mtp_tau_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_CUM"))     { mtp_adaptive.tau_cum     = std::strtof(s, nullptr); mtp_tau_cum_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_SKIP"))    mtp_adaptive.tau_skip    = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_DEPTH_DECAY")) { mtp_adaptive.depth_decay = std::strtof(s, nullptr); mtp_decay_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_DROP_TAIL"); s && s[0] != '\0') {
        mtp_adaptive.drop_tail = b70::env_flag("B70_MTP_DROP_TAIL", mtp_adaptive.drop_tail);
        mtp_drop_tail_explicit = true;
    }
    // #153: opt-in calibrated cost-aware adaptive depth policy (default off; requires adaptive MTP).
    mtp_adaptive.cost_policy = b70::env_flag("B70_MTP_COST_POLICY", false);
    if (const char* s = std::getenv("B70_MTP_COST_CAL"); s && s[0] != '\0') {
        float vals[5]{};
        int n = 0;
        const char* p = s;
        while (*p && n < 5) {
            char* end = nullptr;
            const float v = std::strtof(p, &end);
            if (end == p) break;
            vals[n++] = v;
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        if (n == 5) {
            for (int i = 0; i < 5; ++i) mtp_adaptive.cost_cal[i] = vals[i];
        }
    }
    if (const char* s = std::getenv("B70_MTP_COST_POS"); s && s[0] != '\0') {
        float vals[4]{};
        int n = 0;
        const char* p = s;
        while (*p && n < 4) {
            char* end = nullptr;
            const float v = std::strtof(p, &end);
            if (end == p) break;
            vals[n++] = v;
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        if (n == 4) {
            for (int i = 0; i < 4; ++i) mtp_adaptive.cost_pos[i] = vals[i];
        }
    }
    if (const char* s = std::getenv("B70_MTP_COST_ROW_MS"))    mtp_adaptive.cost_row_ms    = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_COST_ROW_DECAY")) mtp_adaptive.cost_row_decay = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_COST_DRAFT_MS"))  mtp_adaptive.cost_draft_ms  = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_COST_TOKEN_MS"))  mtp_adaptive.cost_token_ms  = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_COST_MARGIN"))    mtp_adaptive.cost_margin    = std::strtof(s, nullptr);
    int wide_bench = 0;
    int kv_mode = 1;   // --kv: 0 f16, 1 q8_0, 2 q4v (K q8_0 + V 4-bit)
    bool kv_explicit = false;
    int ckpt_slots = 4;          // #582: --serve running-state checkpoints in host RAM (0 = off)
    int ckpt_budget_mb = 1536;   // #582: byte budget for those checkpoints (0 = only the slot count)
    int base_slots = 0;          // #760: --serve system-prefix base snapshots in host RAM (0 = off)
    int base_budget_mb = 1536;   // #760: byte budget for those base snapshots (0 = only the slot count)
    int base_pin_slots = 0;      // #90: --serve pinned system bases (0 = LRU only, default off)
    std::string base_dir;        // #90: --serve AEB1 directory preloaded in the background before construct
    // E19: --cvec <file>[:coef] residual-stream control vector (opt-in, default off; qwen4exp only).
    b70::CvecOptions cvec_opts;
    // Wave-8E quality/speed mode: --mode/--quality (default lossless, or B70_MODE), --speed-topk, --speed-delta.
    b70::QualityMode quality = b70::QualityMode::Lossless;
    bool mode_explicit = false;
    if (const char* s = std::getenv("B70_MODE"); s && s[0] != '\0') {
        if (!b70::parse_quality_mode(s, quality)) {
            std::fprintf(stderr, "ERROR: B70_MODE=%s: expected lossless, balanced or speed\n", s);
            return 2;
        }
        mode_explicit = true;
    }
    // Wave-8G TP decode wire: --decode-wire auto|f32|bf16 (or B70_TP_DECODE_WIRE), default auto.
    b70::DecodeWire decode_wire = b70::DecodeWire::Auto;
    if (const char* s = std::getenv("B70_TP_DECODE_WIRE"); s && s[0] != '\0') {
        if (!b70::parse_decode_wire(s, decode_wire)) {
            std::fprintf(stderr, "ERROR: B70_TP_DECODE_WIRE=%s: expected auto, f32 or bf16\n", s);
            return 2;
        }
    }
    int speed_topk_cli = -1;       // -1 = unset (speed default 6), 0 = every expert
    bool speed_delta_set = false;
    float speed_delta_cli = 0.0f;
    bool serve = false;
    bool tokenize_only = false;
    b70::SamplingParams sampling{};   // #607: temperature 0 = greedy (default, unchanged)
    std::string chat_effort = "off";  // Wave-8G: qwen4exp official effort off|low|high|xhigh (--think = high)
    bool has_prompt = false;
    bool has_chat = false;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string tokens_csv;
    std::string decode_csv;
    std::string ppl_file;       // --ppl-file: teacher-forced NLL over a text corpus (quality gate)
    int ppl_tokens = 8192;      // --ppl-tokens: positions scored
    int ppl_prefill = 0;        // --ppl-prefill: KV warmup tokens consumed before scoring
    std::string ppl_logits_path; // --ppl-logits: raw float32 logits rows (for KL comparison)
    std::string ppl_ref_path;    // --ppl-ref-logits: reference float32 logits rows -> KL/top-1/NLL delta
    std::string ppl_items_path;  // --ppl-items: per-position TSV (KL, top-1, NLL)
    int gen_n = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--vision-card" && i + 1 < argc) { vision_card = argv[++i]; vision_card_cli = true; }
        else if (a == "--vision-card") {
            std::fprintf(stderr, "ERROR: --vision-card requires a value (index, cardN, renderD node or PCI BDF)\n");
            return 2;
        }
        else if (a == "--vision-residency" && i + 1 < argc) {
            vision_residency = argv[++i];
            vision_residency_cli = true;
        }
        else if (a == "--vision-residency") {
            std::fprintf(stderr, "ERROR: --vision-residency requires a value (vram or ram)\n");
            return 2;
        }
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--xedraft" && i + 1 < argc) xedraft_dir = argv[++i];
        else if (a == "--spec" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (a == "--wide") force_wide = true;
        else if (a == "--wide-chunk-prefill") wide_chunk_prefill = true;
        else if (a == "--wide-prefix-snapshots") wide_prefix_snapshots = true;
        else if (a == "--print-dispatch") print_dispatch = true;
        else if (a == "--mtp-head") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::fprintf(stderr, "ERROR: --mtp-head requires a donor GGUF path\n");
                return 2;
            }
            mtp_head_path = argv[++i];
        }
        else if (a == "--mtp" && i + 1 < argc) mtp_draft = std::atoi(argv[++i]);
        else if (a == "--mtp-adaptive") mtp_adaptive.enabled = true;
        else if (a == "--no-mtp-adaptive") mtp_adaptive.enabled = false;
        else if (a == "--mtp-tau" && i + 1 < argc) { mtp_adaptive.tau_step = std::strtof(argv[++i], nullptr); mtp_tau_explicit = true; }
        else if (a == "--mtp-tau-cum" && i + 1 < argc) { mtp_adaptive.tau_cum = std::strtof(argv[++i], nullptr); mtp_tau_cum_explicit = true; }
        else if (a == "--mtp-tau-skip" && i + 1 < argc) mtp_adaptive.tau_skip = std::strtof(argv[++i], nullptr);
        else if (a == "--mtp-depth-decay" && i + 1 < argc) { mtp_adaptive.depth_decay = std::strtof(argv[++i], nullptr); mtp_decay_explicit = true; }
        else if (a == "--mtp-drop-tail") { mtp_adaptive.drop_tail = true; mtp_drop_tail_explicit = true; }
        else if (a == "--no-mtp-drop-tail") { mtp_adaptive.drop_tail = false; mtp_drop_tail_explicit = true; }
        else if (a == "--mtp-min-nd" && i + 1 < argc) mtp_min_nd_cli = std::atoi(argv[++i]);
        else if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--cards" && i + 1 < argc) cards_csv = argv[++i];
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) slots = std::atoi(argv[++i]);
        else if (a == "--wide-bench" && i + 1 < argc) wide_bench = std::atoi(argv[++i]);
        else if (a == "--ckpt-slots" && i + 1 < argc) {
            ckpt_slots = std::atoi(argv[++i]);
            if (ckpt_slots < 0 || ckpt_slots > 16) {
                std::fprintf(stderr, "ERROR: --ckpt-slots %d: expected 0..16\n", ckpt_slots);
                return 2;
            }
        }
        else if (a == "--ckpt-budget-mb" && i + 1 < argc) {
            ckpt_budget_mb = std::atoi(argv[++i]);
            if (ckpt_budget_mb < 0) {
                std::fprintf(stderr, "ERROR: --ckpt-budget-mb %d: expected >= 0 (0 = no byte cap)\n",
                             ckpt_budget_mb);
                return 2;
            }
        }
        else if (a == "--base-slots" && i + 1 < argc) {
            base_slots = std::atoi(argv[++i]);
            if (base_slots < 0 || base_slots > 16) {
                std::fprintf(stderr, "ERROR: --base-slots %d: expected 0..16\n", base_slots);
                return 2;
            }
        }
        else if (a == "--base-budget-mb" && i + 1 < argc) {
            base_budget_mb = std::atoi(argv[++i]);
            if (base_budget_mb < 0) {
                std::fprintf(stderr, "ERROR: --base-budget-mb %d: expected >= 0 (0 = no byte cap)\n",
                             base_budget_mb);
                return 2;
            }
        }
        else if (a == "--base-pin" && i + 1 < argc) {
            base_pin_slots = std::atoi(argv[++i]);
            if (base_pin_slots < 0 || base_pin_slots > 16) {
                std::fprintf(stderr, "ERROR: --base-pin %d: expected 0..16 (0 = LRU only)\n", base_pin_slots);
                return 2;
            }
        }
        else if (a == "--base-dir" && i + 1 < argc) {
            base_dir = argv[++i];
            if (base_dir.empty() || base_dir.find('\n') != std::string::npos ||
                base_dir.find('\r') != std::string::npos) {
                std::fprintf(stderr, "ERROR: --base-dir expects a non-empty directory path\n");
                return 2;
            }
        }
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            if (kv == "q8" || kv == "q8_0" || kv == "balanced") {
                kv_mode = 1;
            } else if (kv == "f16" || kv == "fp16") {
                kv_mode = 0;
            } else if (kv == "q4v" || kv == "k8v4") {
                kv_mode = 2;   // K q8_0 + V block-32 4-bit: 9.4 KiB/token (512K without offload)
            } else if (kv == "q4" || kv == "k4v4") {
                // 4-bit K is not built in this binary (the quantised K kernels spill enough to make
                // IGC emit SPV_INTEL_int4 on the spill retry, which the vendored ocloc rejects).
                std::fprintf(stderr, "ERROR: --kv %s: 4-bit K is not built in this binary; "
                                     "use --kv q4v (K q8_0 + V 4-bit)\n", kv.c_str());
                return 2;
            } else {
                // Before the guard, an unknown value (e.g. q4_0) silently meant f16, which
                // made a memory/context experiment report the wrong KV footprint.
                std::fprintf(stderr, "ERROR: --kv %s: expected f16, q8_0 or q4v (K q8_0 + V 4-bit)\n",
                             kv.c_str());
                return 2;
            }
            kv_explicit = true;
        }
        else if ((a == "--mode" || a == "--quality") && i + 1 < argc) {
            const char* mv = argv[++i];
            if (!b70::parse_quality_mode(mv, quality)) {
                std::fprintf(stderr, "ERROR: %s %s: expected lossless, balanced or speed\n", a.c_str(), mv);
                return 2;
            }
            mode_explicit = true;
        }
        else if (a == "--decode-wire" && i + 1 < argc) {
            const char* wv = argv[++i];
            if (!b70::parse_decode_wire(wv, decode_wire)) {
                std::fprintf(stderr, "ERROR: --decode-wire %s: expected auto, f32 or bf16\n", wv);
                return 2;
            }
        }
        else if (a == "--tp-local-max" && i + 1 < argc) {
            // Elements below which one TP rank reduces the whole vector locally
            // (single barrier, <= TP_LOCAL_REDUCE_MAX = 8192). Above it the collective
            // takes the partitioned path (second rendezvous + staging). Decode/MTP-verify
            // vectors are 2048..8192 elements, so the old 4096 default pushed part of
            // every verify round through the slower path (#603/#615).
            const int lm = std::atoi(argv[++i]);
            if (lm < 0 || lm > 65536) {
                std::fprintf(stderr, "ERROR: --tp-local-max %d: expected 0..65536\n", lm);
                return 2;
            }
            char lm_buf[16];
            std::snprintf(lm_buf, sizeof(lm_buf), "%d", lm);
            setenv("B70_TP_LOCAL_MAX", lm_buf, 1);
        }
        else if (a == "--speed-topk" && i + 1 < argc) {
            speed_topk_cli = std::atoi(argv[++i]);  // clamped to [1, expert_used_count] by the graph; 0 = every expert
            if (speed_topk_cli < 0) {
                std::fprintf(stderr, "ERROR: --speed-topk must be >= 0 (got %d)\n", speed_topk_cli);
                return 2;
            }
        }
        else if (a == "--speed-delta" && i + 1 < argc) {
            speed_delta_cli = std::strtof(argv[++i], nullptr);
            if (!(speed_delta_cli >= 0.0f)) speed_delta_cli = 0.0f;  // clamp >= 0 (NaN -> 0)
            speed_delta_set = true;
        }
        else if (a == "--cvec" && i + 1 < argc) {
            std::string spec = argv[++i];
            // <file>[:<coef>]: the coefficient is the last ':'-separated field only when it parses as a float.
            const size_t colon = spec.rfind(':');
            if (colon != std::string::npos && colon + 1 < spec.size()) {
                char* end = nullptr;
                const float coef = std::strtof(spec.c_str() + colon + 1, &end);
                if (end != nullptr && *end == '\0') {
                    cvec_opts.coef = coef;
                    spec.resize(colon);
                }
            }
            if (spec.empty()) {
                std::fprintf(stderr, "ERROR: --cvec expects <file.gguf>[:<coefficient>]\n");
                return 2;
            }
            cvec_opts.path = spec;
        }
        else if (a == "--cvec-layers") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "ERROR: --cvec-layers expects two layer indices (a b)\n");
                return 2;
            }
            cvec_opts.first = std::atoi(argv[++i]);
            cvec_opts.last  = std::atoi(argv[++i]);
        }
        else if (a == "--serve") serve = true;
        else if (a == "--tokenize-only") tokenize_only = true;
        else if (a == "--temperature" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const double tv = std::strtod(sv, &end);
            if (end == sv || *end != '\0' || errno != 0 || !std::isfinite(tv) || tv < 0.0 || tv > 1000.0) {
                std::fprintf(stderr, "ERROR: --temperature %s: expected a number in [0, 1000]\n", sv);
                return 2;
            }
            sampling.temperature = static_cast<float>(tv);
        }
        else if (a == "--top-p" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const double pv = std::strtod(sv, &end);
            if (end == sv || *end != '\0' || errno != 0 || !std::isfinite(pv) || !(pv > 0.0 && pv <= 1.0)) {
                std::fprintf(stderr, "ERROR: --top-p %s: expected a number in (0, 1]\n", sv);
                return 2;
            }
            sampling.top_p = static_cast<float>(pv);
        }
        else if (a == "--top-k" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long long kv = std::strtoll(sv, &end, 10);
            if (end == sv || *end != '\0' || errno != 0 || kv < 0 || kv > std::numeric_limits<int>::max()) {
                std::fprintf(stderr, "ERROR: --top-k %s: expected an integer >= 0\n", sv);
                return 2;
            }
            sampling.top_k = static_cast<int>(kv);
        }
        else if (a == "--seed" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            if (sv[0] == '-') {
                std::fprintf(stderr, "ERROR: --seed %s: expected an unsigned integer\n", sv);
                return 2;
            }
            const unsigned long long uv = std::strtoull(sv, &end, 10);
            if (end == sv || *end != '\0' || errno != 0) {
                std::fprintf(stderr, "ERROR: --seed %s: expected an unsigned integer\n", sv);
                return 2;
            }
            sampling.seed = static_cast<uint64_t>(uv);
        }
        else if (a == "--repetition-penalty" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const double rv = std::strtod(sv, &end);
            if (end == sv || *end != '\0' || errno != 0 || !std::isfinite(rv) || rv < 1.0 ||
                !std::isfinite(static_cast<float>(rv))) {
                std::fprintf(stderr, "ERROR: --repetition-penalty %s: expected a finite number >= 1 "
                                     "(default 1 = off)\n", sv);
                return 2;
            }
            sampling.repetition_penalty = static_cast<float>(rv);
        }
        else if (a == "--frequency-penalty" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const double fv = std::strtod(sv, &end);
            if (end == sv || *end != '\0' || errno != 0 || !std::isfinite(fv) ||
                !std::isfinite(static_cast<float>(fv))) {
                std::fprintf(stderr, "ERROR: --frequency-penalty %s: expected a finite number (default 0 = off)\n", sv);
                return 2;
            }
            sampling.frequency_penalty = static_cast<float>(fv);
        }
        else if (a == "--presence-penalty" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const double pv = std::strtod(sv, &end);
            if (end == sv || *end != '\0' || errno != 0 || !std::isfinite(pv) ||
                !std::isfinite(static_cast<float>(pv))) {
                std::fprintf(stderr, "ERROR: --presence-penalty %s: expected a finite number (default 0 = off)\n", sv);
                return 2;
            }
            sampling.presence_penalty = static_cast<float>(pv);
        }
        else if (a == "--penalty-last-n" && i + 1 < argc) {
            const char* sv = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long long nv = std::strtoll(sv, &end, 10);
            if (end == sv || *end != '\0' || errno != 0 || nv < 0 || nv > b70::kMaxPenaltyLastN) {
                std::fprintf(stderr, "ERROR: --penalty-last-n %s: expected an integer in [0, %d]\n",
                             sv, b70::kMaxPenaltyLastN);
                return 2;
            }
            sampling.penalty_last_n = static_cast<int>(nv);
        }
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) { prompt_text = argv[++i]; has_prompt = true; }
        else if (a == "--ppl-file" && i + 1 < argc) ppl_file = argv[++i];
        else if (a == "--ppl-tokens" && i + 1 < argc) ppl_tokens = std::atoi(argv[++i]);
        else if (a == "--ppl-prefill" && i + 1 < argc) ppl_prefill = std::atoi(argv[++i]);
        else if (a == "--ppl-logits" && i + 1 < argc) ppl_logits_path = argv[++i];
        else if (a == "--ppl-ref-logits" && i + 1 < argc) ppl_ref_path = argv[++i];
        else if (a == "--ppl-items" && i + 1 < argc) ppl_items_path = argv[++i];
        else if (a == "--chat" && i + 1 < argc) { chat_text = argv[++i]; has_chat = true; }
        else if (a == "--system" && i + 1 < argc) system_text = argv[++i];
        else if (a == "--think") chat_effort = "high";
        else if (a == "--no-think") chat_effort = "off";
        else if ((a == "--reasoning-effort" || a == "--effort") && i + 1 < argc) {
            const char* ev = argv[++i];
            const char* eff = b70::normalize_reasoning_effort(ev);
            if (!eff) {
                std::fprintf(stderr, "ERROR: %s %s: expected off, low, high or xhigh "
                                     "(aliases none/disabled, minimal, medium, max/ultra)\n", a.c_str(), ev);
                return 2;
            }
            chat_effort = eff;
        }
        else if ((a == "--tokens" || a == "--prompt-ids") && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--decode" && i + 1 < argc) decode_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) gen_n = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::printf(
                "arc-engine — Single-Binary Unified Xe2 SYCL/ESIMD GGUF Engine\n"
                "  Architectures: inkling2 / inkling2_loop (Mega-Win #62 single/TP/DFlash2 & wide),\n"
                "                 qwen4exp, gemma4, qwen35, qwen35moe, qwen3, qwen3moe, qwen2, llama, phi3\n"
                "Usage: arc-engine --model <file.gguf> [--ple <shard2.gguf>] [--draft <dflash2.gguf>] [--spec 1..7] [--vision <mmproj.gguf>]\n"
                "                  --vision <mmproj.gguf> [--vision-card <card>] [--vision-residency vram|ram]: Qwen4\n"
                "                    (qwen4exp) image encoder (qwen3vl_merger mmproj). --vision-card selects the encoder\n"
                "                    card: engine index (0,1,2), host DRM node (card3 / renderD131) or PCI BDF (0d:00.0);\n"
                "                    default is the first main card. --vision-residency (B70_QWEN4_VISION_RESIDENCY,\n"
                "                    default vram): vram keeps the ViT weights in VRAM; ram keeps them in one host-RAM\n"
                "                    buffer and stages one group at a time through a small VRAM arena while an image\n"
                "                    encodes. In serve mode, I <key> <w> <h> <rgb file> registers a picture and F\n"
                "                    prompts take its ids.\n"
                "                  [--dflash <Qwen4-DFlash2 dir> [--spec 1..7]]   (qwen4exp only; --slots 1, no --mtp > 0)\n"
                "                  [--xedraft <Qwen4-XeDraft dir> [--spec 1..7]]  (qwen4exp only; --slots 1, no --mtp > 0, exclusive with --dflash)\n"
                "                  [--mtp 0..7] [--mtp-adaptive] [--mtp-min-nd <n>] [--mtp-tau <f>] [--mtp-tau-cum <f>]\n"
                "                  [--mtp-head <donor.gguf>]  qwen4exp GGUF: load blk.<N>.* MTP head from a head-only donor\n"
                "                    GGUF (validated fail-closed; target file unchanged; --slots 1 and MTP enabled;\n"
                "                    exclusive with --dflash/--xedraft)\n"
                "                  [--card 0 | --cards 0,1 | --cards 0,1,2,3] [--ctx 8192] [--slots 1..64] [--wide] [--wide-chunk-prefill] [--wide-prefix-snapshots] [--kv f16|q8_0|q4v]\n"
                "                  [--ckpt-slots 0..16]  --serve: Qwen4 running-state checkpoints kept in host RAM\n"
                "                                        (default 4, 0 off; the KV stays positional and is not copied)\n"
                "                  [--ckpt-budget-mb N]  --serve: host RAM cap for those checkpoints (default 1536, 0 off)\n"
                "                  [--base-slots 0..16]  --serve: Qwen4 system-prefix base snapshots (KV+indexer+state) kept in host RAM\n"
                "                                        (default 0 off; opt-in #760; host RAM only, no disk)\n"
                "                  [--base-budget-mb N]  --serve: host RAM cap for those base snapshots (default 1536, 0 off)\n"
                "                  [--base-pin 0..16]    --serve: pin up to N system bases against LRU (default 0 = LRU only;\n"
                "                                        pinned entries count toward --base-slots/--base-budget-mb)\n"
                "                  [--base-dir <dir>]    --serve: preload valid AEB1 files from <dir> in the background while the\n"
                "                                        model constructs (requires --base-slots > 0; default off)\n"
                "                  [--cvec <cvec.gguf>[:coef]] [--cvec-layers a b]  qwen4exp residual-stream control\n"
                "                    vector (project mode, opt-in, default off; layers default 1..n_trunk-1)\n"
                "                  [--mode|--quality lossless|balanced|speed] [--speed-topk <n>] [--speed-delta <nats>]\n"
                "                    lossless (default, B70_MODE): FP16 KV, exact greedy output (MTP=0 == MTP == DFlash-2),\n"
                "                              exact FP32 TP prefill+decode allreduce (no Q16/Q12 quantization)\n"
                "                    balanced: Q8_0 KV + ESIMD hc_up prefill + Q16_64 TP prefill allreduce (near-lossless)\n"
                "                    speed   : balanced + MoE top-k pruning (--speed-topk; default 6, but every expert\n"
                "                              while DFlash-2 drafts) + relaxed speculative acceptance within\n"
                "                              --speed-delta nats of the target argmax (default 1.50); lossy\n"
                "                    an explicit --kv wins over the mode's KV; --kv q8_0 without --mode means balanced\n"
                "                  [--decode-wire auto|f32|bf16] (B70_TP_DECODE_WIRE; TP > 1 decode allreduce wire)\n"
                "                    auto (default): f32 in lossless, bf16 in balanced/speed; bf16 halves the PCIe bytes\n"
                "                    but rounds the partial sums, so it is refused with lossless\n"
                "                  [--tp-local-max N] (B70_TP_LOCAL_MAX; one rank reduces up to N elements; default 4096/2048)\n"
                "                  [--serve | --wide-bench 1..64 --gen 64 | --print-dispatch |\n"
                "                   --prompt \"text\" | --chat \"user msg\" [--system \"sys\"] [--think|--no-think]\n"
                "                     [--reasoning-effort off|low|high|xhigh] (qwen4exp: official chat_template.jinja\n"
                "                     effort system turn; --think = high, default off) |\n"
                "                   --tokens/--prompt-ids 1,2,3 --gen 64 |\n"
                "                   --tokenize-only (--prompt \"...\" | --chat \"...\" | --decode 1,2,3)]\n"
                "                  [--temperature T (default 0 = greedy, bit-identical argmax path)] [--top-p P (0,1]]\n"
                "                  [--top-k K (0 = off)] [--seed S (default 0; deterministic per sample position)]\n"
                "                    sampling with temperature > 0 uses deterministic sampled speculative verify\n"
                "                    (MTP/DFlash, #749); B70_SPEC_SAMPLING=0 restores sampled single-step decode\n"
                "                  [--repetition-penalty R (default 1 = off; >= 1, once per distinct token)]\n"
                "                  [--frequency-penalty F (default 0 = off)] [--presence-penalty P (default 0 = off)]\n"
                "                  [--penalty-last-n N (default 64; 0..4096; bounded recent committed tokens)]\n"
                "                    opt-in logit penalties over the last N prompt+generated tokens; neutral\n"
                "                    defaults keep greedy and existing sampling bit-identical; penalized greedy\n"
                "                    (temperature 0) applies the penalty then picks the host argmax\n"
                "                  [--ppl-file <text> [--ppl-tokens 8192] [--ppl-prefill 0]]\n"
                "                  [--ppl-logits <f32>] [--ppl-ref-logits <f32>] [--ppl-items <tsv>]\n"
                "                    teacher-forced PPL/NLL over a text corpus on the running checkpoint\n"
                "                    (quality gate: same corpus and chunk for every tier)\n"
                "       arc-engine [--inkling2-single | --inkling2-wide] <inkling2.gguf> <card> <tokens.txt|/dev/null> [n_gen] [ctx]\n"
                "       arc-engine -multi-bench <n_seqs> <n_gen> <ctx> <inkling2.gguf> <card> <tokens.txt|/dev/null>\n"
            );
            return 0;
        }
    }

    if (const std::string err = b70::sampling_validation_error(sampling); !err.empty()) {
        std::fprintf(stderr, "ERROR: sampling settings: %s\n", err.c_str());
        return 2;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
    }
    // Wave-8E mode <-> KV resolution. No --kv: lossless -> f16, balanced/speed -> q8_0. An explicit --kv always
    // wins; --kv q8_0 without --mode keeps the old meaning (balanced). Explicit lossless + --kv q8_0 cannot be
    // lossless (compressed KV), so it is reported as balanced rather than mislabelled.
    if (kv_explicit) {
        if (kv_mode != 0 && !mode_explicit) quality = b70::QualityMode::Balanced;
        if (kv_mode != 0 && quality == b70::QualityMode::Lossless) {
            std::fprintf(stderr, "[arc-engine] WARN: --kv %s compresses the KV cache, so the output is not lossless; "
                                 "running --mode balanced\n", b70::b70_kv_mode_name(kv_mode));
            quality = b70::QualityMode::Balanced;
        }
    } else {
        kv_mode = (quality != b70::QualityMode::Lossless) ? 1 : 0;
    }
    // Wave-8J: -1 (no --speed-topk) leaves the graph's automatic default: kSpeedTopKDefault for serial / MTP
    // decode, every expert while a DFlash-2 drafter is active. Any --speed-topk N >= 0 is explicit and always wins.
    const int speed_topk_cfg = speed_topk_cli;
    const float speed_delta_cfg = speed_delta_set ? speed_delta_cli : b70::kSpeedDeltaDefault;
    if (quality != b70::QualityMode::Speed && (speed_topk_cli >= 0 || speed_delta_set)) {
        std::fprintf(stderr, "[arc-engine] WARN: --speed-topk/--speed-delta take effect only with --mode speed "
                             "(stored for `O mode 2`)\n");
    }
    if (!xedraft_dir.empty()) {
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --xedraft and --dflash are mutually exclusive\n");
            return 2;
        }
        if (mtp_draft > 0) {
            std::fprintf(stderr, "ERROR: --xedraft and --mtp %d are mutually exclusive (XeDraft replaces blk.40 MTP)\n", mtp_draft);
            return 2;
        }
        if (slots > 1) {
            std::fprintf(stderr, "ERROR: --xedraft requires --slots 1 (got %d)\n", slots);
            return 2;
        }
        if (wide_bench > 0) {
            std::fprintf(stderr, "ERROR: --xedraft cannot be combined with --wide-bench\n");
            return 2;
        }
        if (spec_k == 0 || spec_k < -1 || spec_k > 7) {
            std::fprintf(stderr, "ERROR: --spec must be 1..7 with --xedraft (got %d)\n", spec_k);
            return 2;
        }
        if (spec_k < 0) spec_k = 7;
        dflash_dir = xedraft_dir;
    }
    if (!dflash_dir.empty()) {
        // Wave-8B DFlash-2 is single-sequence greedy speculative decoding replacing blk.40 MTP.
        if (mtp_draft > 0) {
            std::fprintf(stderr, "ERROR: --dflash and --mtp %d are mutually exclusive (DFlash-2 replaces blk.40 MTP)\n", mtp_draft);
            return 2;
        }
        if (slots > 1) {
            std::fprintf(stderr, "ERROR: --dflash requires --slots 1 (got %d)\n", slots);
            return 2;
        }
        if (wide_bench > 0) {
            std::fprintf(stderr, "ERROR: --dflash cannot be combined with --wide-bench\n");
            return 2;
        }
        if (spec_k == 0 || spec_k < -1 || spec_k > 7) {
            std::fprintf(stderr, "ERROR: --spec must be 1..7 with --dflash (got %d)\n", spec_k);
            return 2;
        }
        if (spec_k < 0) spec_k = 7;
    }

    if (tokenize_only) {
        try {
            auto tok = b70::GGUFTokenizer::from_gguf(model_path);
            if (!decode_csv.empty()) {
                auto ids = parse_csv_tokens(decode_csv);
                std::string text = tok.decode(ids, false);
                std::printf("TEXT %s\n", text.c_str());
                return 0;
            }
            std::vector<int32_t> ids;
            if (has_chat) {
                std::vector<b70::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text});
                msgs.push_back({"user", chat_text});
                ids = tok.encode_chat_effort(msgs, chat_effort);
            } else {
                ids = tok.encode(prompt_text, false, true);
            }
            std::printf("TOKENS ");
            for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
            std::printf("\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[arc-engine] FATAL (tokenize-only): %s\n", e.what());
            return 1;
        }
    }

    if (wide_bench > 0) {
        if (slots < wide_bench) slots = wide_bench;
        if (mtp_draft < 0) mtp_draft = 0;
    }
    if (wide_chunk_prefill) {
        if (slots <= 1) {
            std::fprintf(stderr, "ERROR: --wide-chunk-prefill requires --slots > 1 or --wide-bench >= 2\n");
            return 2;
        }
        if (mtp_draft > 0 || !dflash_dir.empty() || !xedraft_dir.empty()) {
            std::fprintf(stderr, "ERROR: --wide-chunk-prefill requires MTP and DFlash/XeDraft off (wide mode is dense-only)\n");
            return 2;
        }
    }
    if (wide_prefix_snapshots) {
        if (slots <= 1) {
            std::fprintf(stderr, "ERROR: --wide-prefix-snapshots requires --slots > 1 or --wide-bench >= 2\n");
            return 2;
        }
        if (mtp_draft > 0 || !dflash_dir.empty() || !xedraft_dir.empty()) {
            std::fprintf(stderr, "ERROR: --wide-prefix-snapshots requires MTP and DFlash/XeDraft off (wide mode is dense-only)\n");
            return 2;
        }
    }

    // #90: opt-in pinned system-base map / startup AEB1 preload. Fail closed on invalid combos.
    if (base_pin_slots > 0) {
        if (base_slots <= 0) {
            std::fprintf(stderr, "ERROR: --base-pin requires --base-slots > 0\n");
            return 2;
        }
        if (base_pin_slots > base_slots) {
            std::fprintf(stderr, "ERROR: --base-pin %d exceeds --base-slots %d\n", base_pin_slots, base_slots);
            return 2;
        }
    }
    if (!base_dir.empty()) {
        if (!serve || base_slots <= 0) {
            std::fprintf(stderr, "ERROR: --base-dir requires --serve and --base-slots > 0\n");
            return 2;
        }
    }

    std::vector<int> cards = cards_csv.empty() ? std::vector<int>{card} : parse_csv_cards(cards_csv);
    if (cards.empty()) cards.push_back(card);
    std::string cards_joined;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) cards_joined += ",";
        cards_joined += std::to_string(cards[i]);
    }

    // 3) Auto-dispatch Inkling-2-Mini GGUFs to the compiled-in Mega-Win #62 backend
    const std::string detected_arch = peek_gguf_architecture(model_path);
    if (!mtp_head_path.empty()) {
        if (detected_arch != "qwen4exp") {
            const std::string got = detected_arch.empty()
                ? (b70::is_safetensors_dir(model_path) ? std::string("safetensors directory") : std::string("unknown"))
                : detected_arch;
            std::fprintf(stderr, "ERROR: --mtp-head supports only qwen4exp GGUF targets (got %s)\n", got.c_str());
            return 2;
        }
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --mtp-head cannot be combined with --dflash/--xedraft (MTP layer is not loaded)\n");
            return 2;
        }
        if (slots > 1 || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: --mtp-head requires --slots 1 (MTP layer is not loaded in wide-slot mode)\n");
            return 2;
        }
        if (mtp_draft == 0) {
            std::fprintf(stderr, "ERROR: --mtp-head requires MTP to be loaded (do not pass --mtp 0)\n");
            return 2;
        }
    }
    if (is_inkling2_arch(detected_arch)) {
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --dflash is the native Qwen4 DFlash-2 drafter; for Inkling-2 use --draft <gguf>\n");
            return 2;
        }
        const bool use_wide = force_wide || (wide_bench > 0) || (slots > 8) || env_wants_inkling2_wide();
        const int eff_seqs = std::max(slots, wide_bench);
        if (print_dispatch) {
            std::printf("DISPATCH backend=%s arch=%s model=%s cards=%s ctx=%d slots=%d draft=%s serve=%d\n",
                        use_wide ? "inkling2-wide" : "inkling2-single",
                        detected_arch.c_str(), model_path.c_str(), cards_joined.c_str(),
                        max_ctx, eff_seqs, draft_path.empty() ? "none" : draft_path.c_str(),
                        serve ? 1 : 0);
            return 0;
        }
#if defined(__linux__)
        if (!draft_path.empty()) {
            setenv("INK_DRAFT", draft_path.c_str(), 1);
            if (spec_k >= 0) setenv("INK_SPEC", std::to_string(spec_k).c_str(), 1);
            else setenv("INK_SPEC", "7", 0);
        } else if (spec_k > 0) {
            setenv("INK_SPEC", std::to_string(spec_k).c_str(), 1);
        }
        if (!vision_path.empty()) {
            setenv("INK_VISION", vision_path.c_str(), 1);
        }
        if (serve) {
            setenv("INK_SERVE", "1", 1);
        }
        if (use_wide) {
            if (eff_seqs > 1) setenv("INK_SEQS", std::to_string(eff_seqs).c_str(), 1);
        } else {
            if (eff_seqs > 1) setenv("INK_SEQS", std::to_string(eff_seqs).c_str(), 1);
            if (cards.size() == 2) {
                setenv("INK_TP2", cards_joined.c_str(), 1);
            } else if (cards.size() == 4) {
                setenv("INK_TP4", cards_joined.c_str(), 1);
            } else if (cards.size() != 1) {
                std::fprintf(stderr, "[arc-engine] ERROR: Inkling-2-Mini supports 1, 2 (TP=2), or 4 (TP=4) cards (got %zu)\n", cards.size());
                return 2;
            }
        }
#endif
        ScopedTempFile tmp_toks;
        std::string tok_arg = "/dev/null";
        std::string gen_arg = serve ? "0" : std::to_string(gen_n);
        if (!serve) {
            std::vector<int32_t> prompt_ids;
            if (has_prompt || has_chat) {
                try {
                    auto tok = b70::GGUFTokenizer::from_gguf(model_path);
                    if (has_chat) {
                        std::vector<b70::ChatMessage> msgs;
                        if (!system_text.empty()) msgs.push_back({"system", system_text});
                        msgs.push_back({"user", chat_text});
                        prompt_ids = tok.encode_chat_effort(msgs, chat_effort);
                    } else {
                        prompt_ids = tok.encode(prompt_text, false, true);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[arc-engine] FATAL (inkling2 tokenize): %s\n", e.what());
                    return 1;
                }
            } else if (!tokens_csv.empty()) {
                prompt_ids = parse_csv_tokens(tokens_csv);
            } else {
                prompt_ids = {1};
            }
            if (prompt_ids.empty()) prompt_ids = {1};
#if defined(__linux__)
            char tmpl[] = "/tmp/b70_ink_tok_XXXXXX";
            int fd = mkstemp(tmpl);
            if (fd < 0) {
                std::fprintf(stderr, "[arc-engine] FATAL: mkstemp failed for Inkling-2-Mini prompt tokens\n");
                return 1;
            }
            tmp_toks.path = tmpl;
            FILE* fp = fdopen(fd, "w");
            if (!fp) {
                close(fd);
                std::fprintf(stderr, "[arc-engine] FATAL: fdopen failed for Inkling-2-Mini prompt tokens\n");
                return 1;
            }
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                std::fprintf(fp, "%s%d", i ? " " : "", prompt_ids[i]);
            }
            std::fprintf(fp, "\n");
            std::fclose(fp);
            tok_arg = tmp_toks.path;
#endif
        }

        std::string card_arg = std::to_string(cards[0]);
        std::string ctx_arg  = std::to_string(max_ctx);
        std::vector<char*> ink_argv = {
            argv[0],
            model_path.data(),
            card_arg.data(),
            tok_arg.data(),
            gen_arg.data(),
            ctx_arg.data(),
        };
        return use_wide
            ? b70::inkling2_wide_main(static_cast<int>(ink_argv.size()), ink_argv.data())
            : b70::inkling2_single_main(static_cast<int>(ink_argv.size()), ink_argv.data());
    }

    if (!vision_path.empty()) {
        const bool qwen4_target = detected_arch == "qwen4exp" ||
            (detected_arch.empty() && b70::is_safetensors_dir(model_path));
        if (!qwen4_target) {
            std::fprintf(stderr, "ERROR: --vision requires qwen4exp (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
        if (slots > 1 || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: --vision runs one sequence (--slots 1, no --wide-bench)\n");
            return 2;
        }
        if (!vision_card.empty()) {
            b70::VisionCardSelector parsed;
            std::string err;
            if (!b70::parse_vision_card_selector(vision_card, parsed, err)) {
                std::fprintf(stderr, "ERROR: --vision-card %s: %s\n", vision_card.c_str(), err.c_str());
                return 2;
            }
        }
        const std::string residency_source = vision_residency_cli ? "--vision-residency" : "B70_QWEN4_VISION_RESIDENCY";
        const std::string residency_text = vision_residency.empty() ? std::string("vram") : vision_residency;
        try {
            vision_residency = b70::q35_vision::vision_residency_name(
                b70::q35_vision::parse_vision_residency(residency_text, residency_source));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 2;
        }
    } else if (vision_card_cli) {
        std::fprintf(stderr, "ERROR: --vision-card requires --vision <mmproj.gguf>\n");
        return 2;
    } else if (vision_residency_cli) {
        const std::string residency_text = vision_residency.empty() ? std::string("vram") : vision_residency;
        try {
            (void)b70::q35_vision::parse_vision_residency(residency_text, "--vision-residency");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 2;
        }
        const bool qwen4_target = detected_arch == "qwen4exp" ||
            (detected_arch.empty() && b70::is_safetensors_dir(model_path));
        if (!qwen4_target) {
            std::fprintf(stderr, "ERROR: --vision-residency supports only qwen4exp targets (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
        std::fprintf(stderr, "ERROR: --vision-residency requires --vision <mmproj.gguf>\n");
        return 2;
    } else {
        vision_card.clear();   // an inherited B70_QWEN4_VISION_CARD must not affect text-only runs
        vision_residency.clear(); // an inherited B70_QWEN4_VISION_RESIDENCY must not affect text-only runs
    }

    // Wave-8G: the BF16 decode wire rounds the TP partial sums; it never runs lossless (fail closed, no relabel).
    // Checked before --print-dispatch too so invalid combinations never report a launchable dispatch plan.
    if (!b70::decode_wire_allowed(decode_wire, quality)) {
        std::fprintf(stderr, "ERROR: --decode-wire bf16 (or B70_TP_DECODE_WIRE=bf16) is lossy and cannot run --mode lossless; "
                             "use --mode balanced or speed, or --decode-wire auto|f32\n");
        return 2;
    }

    if (print_dispatch) {
        std::printf("DISPATCH backend=b70-universal arch=%s model=%s cards=%s ctx=%d slots=%d kv=%s serve=%d dflash=%s spec=%d mode=%s decode_wire=%s vision_residency=%s\n",
                    detected_arch.empty() ? "unknown" : detected_arch.c_str(),
                    model_path.c_str(), cards_joined.c_str(),
                    max_ctx, slots, b70::b70_kv_mode_name(kv_mode), serve ? 1 : 0,
                    dflash_dir.empty() ? "none" : dflash_dir.c_str(), dflash_dir.empty() ? 0 : spec_k,
                    b70::quality_mode_name(quality), b70::decode_wire_name(decode_wire),
                    vision_path.empty() ? "none" : vision_residency.c_str());
        return 0;
    }
#if defined(__linux__)
    if (mtp_min_nd_cli > 0) {
        setenv("B70_MTP_MIN_ND", std::to_string(mtp_min_nd_cli).c_str(), 1);
    }
    if (wide_chunk_prefill) {
        setenv("B70_WIDE_CHUNK_PREFILL", "1", 1);
    }
    if (wide_prefix_snapshots) {
        setenv("B70_WIDE_PREFIX_SNAPSHOTS", "1", 1);
    }
    // On multi-card TP>1, disable UR L0 v2 cross-engine copy offload by default on primary compute
    // queues (pure CCS -> lowest decode TPAllReduce latency); q_copy binds directly to hardware BCS
    // via Level Zero immediate-command-list interop for 100% hardware BCS||CCS prefill overlap!
    if (cards.size() > 1 && !b70::env_flag("B70_COPY_OFFLOAD", false)) {
        setenv("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1", 0);
    }
#endif
    // TP-aware lossless adaptive MTP defaults (overridden by any explicit CLI/env setting).
    // On TP=2/4, per-step TP AllReduce is fixed overhead while marginal verify cost per extra draft
    // drops 2x-4x; we keep 100% lossless greedy parity while avoiding early nd=1 stops and ESIMD M>4 cliffs.
    if (mtp_adaptive.enabled && cards.size() > 1) {
        if (cards.size() >= 4) {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.65f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.30f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        } else {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.68f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.35f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        }
    }

    try {
#if defined(__linux__)
        struct VisionPathHandoff {
            bool armed = false;
            ~VisionPathHandoff() {
                if (!armed) return;
                ::unsetenv("B70_QWEN4_VISION_PATH");
                ::unsetenv("B70_QWEN4_VISION_CARD");
                ::unsetenv("B70_QWEN4_VISION_RESIDENCY");
            }
        } vision_handoff;
        if (!vision_path.empty()) {
            if (::setenv("B70_QWEN4_VISION_PATH", vision_path.c_str(), 1) != 0)
                throw std::runtime_error("failed to pass --vision path to model factory");
            vision_handoff.armed = true;
            if (!vision_card.empty() &&
                ::setenv("B70_QWEN4_VISION_CARD", vision_card.c_str(), 1) != 0)
                throw std::runtime_error("failed to pass --vision-card to model factory");
            if (::setenv("B70_QWEN4_VISION_RESIDENCY", vision_residency.c_str(), 1) != 0)
                throw std::runtime_error("failed to pass --vision-residency to model factory");
        }
#endif
        std::unique_ptr<b70::GGUFTokenizer> tok;
        if (serve || has_prompt || has_chat || !ppl_file.empty()) {
            try {
                tok = std::make_unique<b70::GGUFTokenizer>(b70::GGUFTokenizer::from_gguf(model_path));
            } catch (const std::exception& e) {
                if (has_prompt || has_chat) throw;
                std::fprintf(stderr, "[arc-engine] WARN: native tokenizer unavailable (%s)\n", e.what());
            }
        }

        std::unique_ptr<b70::BaseSnapshotPreloader> base_preload;
        if (!base_dir.empty()) {
            std::string why;
            const int max_files = base_pin_slots > 0 ? base_pin_slots : base_slots;
            const size_t max_bytes = base_budget_mb > 0 ? (static_cast<size_t>(base_budget_mb) << 20) : 0;
            base_preload = b70::BaseSnapshotPreloader::start(base_dir, max_files, max_bytes, 2, &why);
            if (!base_preload) {
                std::fprintf(stderr, "ERROR: --base-dir %s: %s\n", base_dir.c_str(), why.c_str());
                return 2;
            }
        }
        b70::UniversalEngine eng(model_path, cards, max_ctx, kv_mode, slots, ple_path, mtp_draft, mtp_adaptive,
                                 dflash_dir, dflash_dir.empty() ? -1 : spec_k,
                                 quality, speed_topk_cfg, speed_delta_cfg, decode_wire, ckpt_slots,
                                 ckpt_budget_mb, cvec_opts, base_slots, base_budget_mb, base_pin_slots,
                                 mtp_head_path);
        if (base_preload) eng.install_base_preload(std::move(base_preload));
        eng.set_sampling(sampling);
        if (serve) {
            eng.set_spec_stats(true);  // per-request DFlash-2 AL / acceptance lines on stderr
            run_serve_loop(eng, tok.get());
            return 0;
        }

        // --ppl-file: teacher-forced PPL/NLL over a text corpus, one M=1 step per scored position.
        // Same text and the same chunk for every tier: the gate compares two checkpoint builds of the
        // same binary, so only the weights differ.
        if (!ppl_file.empty()) {
            if (!tok) throw std::runtime_error("--ppl-file needs the native tokenizer (GGUF) of the model");
            std::ifstream pin(ppl_file, std::ios::binary);
            if (!pin) throw std::runtime_error("--ppl-file: cannot read " + ppl_file);
            const std::string text((std::istreambuf_iterator<char>(pin)), std::istreambuf_iterator<char>());
            const std::vector<int32_t> ids = tok->encode(text, false, true);
            if (ids.size() < 16) throw std::runtime_error("--ppl-file: corpus too short");
            int n_score = std::min<int>(ppl_tokens, static_cast<int>(ids.size()) - 1);
            int n_pre = std::min<int>(ppl_prefill, static_cast<int>(ids.size()) - 1 - n_score);
            if (n_pre < 0) n_pre = 0;
            std::printf("@@PPLSTART corpus_tokens=%zu prefill=%d scored=%d ctx=%d\n", ids.size(), n_pre, n_score,
                        max_ctx);
            std::fflush(stdout);
            if (n_pre > 0) eng.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + n_pre));
            const bool has_logits_out = !ppl_logits_path.empty();
            const bool has_ref_in = !ppl_ref_path.empty();
            const bool has_items_out = !ppl_items_path.empty();
            std::ofstream logits_out;
            if (has_logits_out) {
                logits_out.open(ppl_logits_path, std::ios::binary | std::ios::trunc);
                if (!logits_out) throw std::runtime_error("--ppl-logits: cannot write " + ppl_logits_path);
            }
            std::ifstream ref_in;
            if (has_ref_in) {
                ref_in.open(ppl_ref_path, std::ios::binary);
                if (!ref_in) throw std::runtime_error("--ppl-ref-logits: cannot read " + ppl_ref_path);
            }
            std::ofstream items_out;
            if (has_items_out) {
                items_out.open(ppl_items_path, std::ios::trunc);
                if (!items_out) throw std::runtime_error("--ppl-items: cannot write " + ppl_items_path);
                items_out << "pos\ttarget\tref_top1\tstu_top1\tref_nll\tstu_nll\tkl\n";
            }
            std::vector<float> row, ref_row;
            double nll = 0.0;
            double ref_nll_sum = 0.0, kl_sum = 0.0, kl_max = 0.0;
            double dsum = 0.0, dsum2 = 0.0;
            int counted = 0, top1_match = 0, kl_rows = 0;
            const auto pt0 = std::chrono::steady_clock::now();
            for (int i = n_pre; i < n_pre + n_score; ++i) {
                eng.forward_chunk(&ids[i], 1, /*compute_logits=*/true);
                if (!eng.copy_last_logits(row)) throw std::runtime_error("--ppl-file: logits row unavailable");
                const size_t V = row.size();
                double mx = -std::numeric_limits<double>::infinity();
                int stu_top1 = 0;
                for (size_t j = 0; j < V; ++j) {
                    const double v = row[j];
                    if (v > mx) { mx = v; stu_top1 = static_cast<int>(j); }
                }
                double z = 0.0;
                for (float v : row) z += std::exp(static_cast<double>(v) - mx);
                const double lse = mx + std::log(z);
                const int32_t tgt = ids[i + 1];
                const double nll_i = lse - static_cast<double>(row[static_cast<size_t>(tgt)]);
                nll += nll_i;
                if (has_logits_out) {
                    logits_out.write(reinterpret_cast<const char*>(row.data()),
                                     static_cast<std::streamsize>(V * sizeof(float)));
                    if (!logits_out) throw std::runtime_error("--ppl-logits: write failed");
                }
                double ref_nll_i = 0.0, kl_i = 0.0;
                int ref_top1 = 0;
                if (has_ref_in) {
                    ref_row.resize(V);
                    if (!ref_in.read(reinterpret_cast<char*>(ref_row.data()),
                                     static_cast<std::streamsize>(V * sizeof(float)))) {
                        throw std::runtime_error("--ppl-ref-logits: file shorter than scored rows");
                    }
                    double rmx = -std::numeric_limits<double>::infinity();
                    for (size_t j = 0; j < V; ++j) {
                        const double v = ref_row[j];
                        if (v > rmx) { rmx = v; ref_top1 = static_cast<int>(j); }
                    }
                    double rz = 0.0;
                    for (float v : ref_row) rz += std::exp(static_cast<double>(v) - rmx);
                    const double rlse = rmx + std::log(rz);
                    ref_nll_i = rlse - static_cast<double>(ref_row[static_cast<size_t>(tgt)]);
                    ref_nll_sum += ref_nll_i;
                    // KL(ref || student) = sum_j p_ref[j] * (log p_ref[j] - log p_stu[j])
                    double kl = 0.0;
                    for (size_t j = 0; j < V; ++j) {
                        const double p = std::exp(static_cast<double>(ref_row[j]) - rlse);
                        if (p == 0.0) continue;
                        kl += p * ((static_cast<double>(ref_row[j]) - rlse) -
                                   (static_cast<double>(row[j]) - lse));
                    }
                    kl_i = kl;
                    kl_sum += kl;
                    if (kl > kl_max) kl_max = kl;
                    if (ref_top1 == stu_top1) ++top1_match;
                    const double d = nll_i - ref_nll_i;
                    dsum += d;
                    dsum2 += d * d;
                    ++kl_rows;
                }
                if (has_items_out) {
                    const int32_t tgt_tok = ids[i + 1];
                    const int pos = i;
                    items_out << pos << '\t' << tgt_tok << '\t' << (has_ref_in ? ref_top1 : -1) << '\t'
                              << stu_top1 << '\t' << std::setprecision(9) << ref_nll_i << '\t'
                              << nll_i << '\t' << kl_i << '\n';
                }
                ++counted;
            }
            const auto pt1 = std::chrono::steady_clock::now();
            const double pms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
            const double mean_nll = nll / std::max(1, counted);
            std::printf("@@PPL tokens=%d prefill=%d nll=%.6f ppl=%.4f ms=%.1f tok_per_s=%.2f\n", counted, n_pre,
                        mean_nll, std::exp(mean_nll), pms, counted * 1000.0 / std::max(1.0, pms));
            if (kl_rows > 0) {
                const double mean_ref_nll = ref_nll_sum / kl_rows;
                const double mean_delta = dsum / kl_rows;
                const double var = std::max(0.0, dsum2 / kl_rows - mean_delta * mean_delta);
                const double se = std::sqrt(var / kl_rows);
                const double ppl_point_pct = (std::exp(mean_delta) - 1.0) * 100.0;
                const double ppl_upper95_pct = (std::exp(mean_delta + 1.96 * se) - 1.0) * 100.0;
                std::printf("@@PPLKL rows=%d top1_match=%d top1_match_pct=%.3f mean_kl=%.6f max_kl=%.6f "
                            "ref_nll=%.6f nll_delta=%.6f ppl_point_pct=%.4f ppl_upper95_pct=%.4f\n",
                            kl_rows, top1_match, 100.0 * top1_match / kl_rows,
                            kl_sum / kl_rows, kl_max, mean_ref_nll, mean_delta,
                            ppl_point_pct, ppl_upper95_pct);
            }
            std::fflush(stdout);
            return 0;
        }

        std::vector<int32_t> chat_stops;
        std::vector<int32_t> prompt;
        if (has_chat && tok) {
            std::vector<b70::ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text});
            msgs.push_back({"user", chat_text});
            prompt = tok->encode_chat_effort(msgs, chat_effort, &chat_stops);
        } else if (has_prompt && tok) {
            prompt = tok->encode(prompt_text, false, true);
            chat_stops = tok->default_stop_ids();
        } else if (!tokens_csv.empty()) {
            prompt = parse_csv_tokens(tokens_csv);
        }

        if (wide_bench > 0) {
            return run_wide_bench(eng, wide_bench, prompt, gen_n);
        }

        if (prompt.empty()) {
            prompt = {eng.cfg.bos_id >= 0 ? eng.cfg.bos_id : 1};
        }

        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = eng.prefill(prompt);
        auto t1 = std::chrono::steady_clock::now();
        double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> stops = chat_stops;
        auto add_stop = [&](int32_t id) {
            if (id < 0) return;
            for (int32_t s : stops) if (s == id) return;
            stops.push_back(id);
        };
        add_stop(eng.cfg.eos_id);
        add_stop(eng.cfg.eot_id);
        auto is_stop = [&](int32_t id) {
            for (int32_t s : stops) if (s == id) return true;
            return false;
        };

        std::vector<int32_t> gen;
        gen.reserve(gen_n);
        int total_drafted = 0, total_accepted = 0, mtp_steps = 0;
        if (eng.graph) eng.graph->reset_mtp_stats();
        auto t2 = std::chrono::steady_clock::now();
        int32_t cur = next_tok;
        if (gen_n > 0) {
            gen.push_back(cur);
            std::vector<int32_t> step_toks;
            while (static_cast<int>(gen.size()) < gen_n && !is_stop(cur)) {
                if (eng.mtp_draft_count() > 0 && eng.speculative_allowed()) {
                    int rem = gen_n - static_cast<int>(gen.size());
                    int dn = 0, an = 0;
                    eng.decode_step_mtp(cur, rem, step_toks, &dn, &an, &stops);
                    total_drafted += dn;
                    total_accepted += an;
                    ++mtp_steps;
                    for (int32_t t : step_toks) {
                        gen.push_back(t);
                        cur = t;
                        if (is_stop(cur) || static_cast<int>(gen.size()) >= gen_n) break;
                    }
                } else {
                    cur = eng.decode_step(cur);
                    gen.push_back(cur);
                }
            }
        }
        auto t3 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        int dec_steps = static_cast<int>(gen.size()) > 1 ? static_cast<int>(gen.size()) - 1 : 1;

        std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)\n",
                    prompt.size(), pref_ms, prompt.size() * 1000.0 / std::max(pref_ms, 1e-3));
        // Wave-8E: "mode=..." (+ ", prefill=fp32" lossless TP > 1, ", topk=.., delta=.." in speed);
        // Wave-8G: + ", wire=f32|bf16" on TP > 1.
        const std::string mode_s = eng.quality_desc(", ") + eng.wire_desc(", ");
        if (eng.mtp_draft_count() > 0 && (total_drafted > 0 || mtp_steps > 0)) {
            if (eng.mtp_is_adaptive()) {
                const double avg_nd = static_cast<double>(total_drafted) / std::max(mtp_steps, 1);
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d(adapt), steps=%d, avg_nd=%.2f, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                            eng.kv_name(), cards.size(), slots,
                            eng.mtp_draft_count(), mtp_steps, avg_nd, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            } else {
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                // spec label: "mtp" (blk.40) or "dflash2" (Wave-8B native drafter; the value is --spec)
                const bool is_df2 = std::string(eng.spec_kind()) == "dflash2";
                const bool is_xe = std::string(eng.spec_kind()) == "xedraft";
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, %s=%d, steps=%d, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                            eng.kv_name(), cards.size(), slots,
                            is_xe ? "xedraft" : (is_df2 ? "dflash2" : "mtp"), eng.mtp_draft_count(), mtp_steps, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            }
        } else {
            std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d, %s]\n",
                        gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                        eng.kv_name(), cards.size(), slots, eng.mtp_draft_count(), mode_s.c_str());
        }
        if (mtp_steps > 0 && b70::env_flag("B70_MTP_STATS", false) && eng.graph) {
            const std::string stats = eng.graph->mtp_stats_desc();
            if (!stats.empty()) std::printf("MTP_STATS %s\n", stats.c_str());
        }
        if (mtp_steps > 0 && b70::env_flag("B70_MTP_TRACE", false) && eng.graph) {
            const std::string trace = eng.graph->mtp_trace_desc();
            if (!trace.empty()) std::fwrite(trace.data(), 1, trace.size(), stdout);
        }
        std::printf("TOKENS ");
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
        std::printf("\n");
        if (tok && (has_prompt || has_chat)) {
            std::vector<int32_t> clean_gen = gen;
            if (!clean_gen.empty() && is_stop(clean_gen.back())) clean_gen.pop_back();
            std::string decoded = tok->decode(clean_gen, true);
            std::printf("TEXT %s\n", decoded.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[arc-engine] FATAL: %s\n", e.what());
        return 1;
    }
}
