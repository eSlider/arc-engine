#pragma once
// sampler.hpp — host-side deterministic token sampler (#607).
//
// The engine is greedy by default: SamplingParams::temperature <= 0 leaves the
// GPU argmax path untouched (bit-identical TOKENS). With temperature > 0 the
// caller copies the full logits row and selects here with temperature, top-k,
// top-p (nucleus) and a counter-based deterministic seed. The RNG is keyed by
// (seed, absolute sample position), so a request + seed reproduces the same
// text even after checkpoint restore or prefix reuse.
//
// Opt-in recent-token penalties (#51) operate on a bounded caller-supplied
// history (last penalty_last_n committed tokens). Neutral defaults keep the
// greedy path and the existing temperature sampler bit-identical. Penalized
// greedy (temperature <= 0) copies the row, applies penalties and takes the
// host argmax. Speculative verify passes each row the serial chain history so
// emitted tokens stay bit-identical to non-speculative sampling.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct SamplingParams {
    float temperature = 0.0f; // <= 0: greedy (default, engine unchanged)
    float top_p = 1.0f;       // (0, 1]; 1 disables nucleus filtering
    int top_k = 0;            // 0 disables top-k filtering
    uint64_t seed = 0;

    // Opt-in recent-token penalties. Neutral defaults leave greedy and the
    // existing temperature sampler bit-identical.
    float repetition_penalty = 1.0f; // >= 1; once per distinct token in window (1 = off)
    float frequency_penalty = 0.0f;  // subtract penalty * occurrences in window (0 = off)
    float presence_penalty = 0.0f;   // subtract penalty once per distinct token in window (0 = off)
    int penalty_last_n = 64;         // bounded recent-token window; 0 = off

    bool penalty_active() const noexcept {
        return penalty_last_n > 0 && (repetition_penalty != 1.0f || frequency_penalty != 0.0f ||
                                     presence_penalty != 0.0f);
    }
    bool enabled() const noexcept { return temperature > 0.0f || penalty_active(); }
};

inline constexpr int kMaxPenaltyLastN = 4096;

// Opt-in lossless top-k sampler fast path (B70_SAMPLER_TOPK_FAST=1, default off):
// keeps the exact same top-k set and descending order with a single vocabulary
// pass plus a k-element heap instead of materializing all candidates and running
// std::nth_element. Output tokens are bit-identical for every seed/position.
inline bool sampler_topk_fast_enabled() {
    const char* v = std::getenv("B70_SAMPLER_TOPK_FAST");
    return v && std::atoi(v) != 0;
}

// Validate sampling parameters. Returns an empty string when valid.
inline std::string sampling_validation_error(const SamplingParams& p) {
    if (!std::isfinite(p.temperature) || p.temperature < 0.0f)
        return "temperature must be >= 0";
    if (!std::isfinite(p.top_p) || !(p.top_p > 0.0f && p.top_p <= 1.0f))
        return "top_p must be in (0, 1]";
    if (p.top_k < 0) return "top_k must be >= 0";
    if (!std::isfinite(p.repetition_penalty) || p.repetition_penalty < 1.0f)
        return "repetition_penalty must be >= 1";
    if (!std::isfinite(p.frequency_penalty)) return "frequency_penalty must be finite";
    if (!std::isfinite(p.presence_penalty)) return "presence_penalty must be finite";
    if (p.penalty_last_n < 0 || p.penalty_last_n > kMaxPenaltyLastN)
        return "penalty_last_n must be in [0, " + std::to_string(kMaxPenaltyLastN) + "]";
    if (p.penalty_last_n == 0 &&
        (p.repetition_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f))
        return "penalty_last_n must be > 0 when penalties are enabled";
    return {};
}

// Fill `out` with the last `max_n` tokens of base followed by extra. Both
// inputs are chronological; out is chronological too.
inline void sampler_penalty_window(std::vector<int32_t>& out, const int32_t* base, size_t base_len,
                                   const int32_t* extra, size_t extra_len, size_t max_n) {
    out.clear();
    if (max_n == 0) return;
    const size_t extra_take = std::min(extra_len, max_n);
    const size_t base_take = std::min(base_len, max_n - extra_take);
    out.reserve(base_take + extra_take);
    if (base_take > 0 && base != nullptr)
        out.insert(out.end(), base + (base_len - base_take), base + base_len);
    if (extra_take > 0 && extra != nullptr)
        out.insert(out.end(), extra + (extra_len - extra_take), extra + extra_len);
}

// Apply opt-in penalties in place to the last `penalty_last_n` tokens of
// `history`. Formula order: repetition_penalty (multiplicative, once per
// distinct token: positive logits /= r, negative logits *= r), then
// -frequency_penalty * count - presence_penalty. Non-finite logits are left
// untouched.
inline void sampler_apply_penalties(float* logits, size_t n, const SamplingParams& p,
                                    const int32_t* history, size_t history_len,
                                    std::vector<int32_t>& scratch) {
    if (!p.penalty_active() || history == nullptr || history_len == 0 || n == 0) return;
    const size_t win = std::min(static_cast<size_t>(p.penalty_last_n), history_len);
    scratch.assign(history + (history_len - win), history + history_len);
    std::sort(scratch.begin(), scratch.end());
    for (size_t i = 0; i < scratch.size();) {
        size_t j = i + 1;
        while (j < scratch.size() && scratch[j] == scratch[i]) ++j;
        const int32_t id = scratch[i];
        const size_t count = j - i;
        i = j;
        if (id < 0 || static_cast<size_t>(id) >= n) continue;
        float v = logits[id];
        if (!std::isfinite(v)) continue;
        if (p.repetition_penalty != 1.0f) {
            if (v > 0.0f) v /= p.repetition_penalty;
            else if (v < 0.0f) v *= p.repetition_penalty;
        }
        if (p.frequency_penalty != 0.0f)
            v -= p.frequency_penalty * static_cast<float>(count);
        if (p.presence_penalty != 0.0f) v -= p.presence_penalty;
        logits[id] = v;
    }
}

inline uint64_t sampler_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Counter-based RNG: no per-request state to lose across R / checkpoints.
inline uint64_t sampler_rand_u64(uint64_t seed, uint64_t counter) noexcept {
    return sampler_splitmix64(seed ^ sampler_splitmix64(counter + 0x517CC1B727220A95ULL));
}

inline double sampler_uniform01(uint64_t seed, uint64_t counter) noexcept {
    const uint64_t bits = sampler_rand_u64(seed, counter) >> 11;
    return static_cast<double>(bits) * (1.0 / 9007199254740992.0); // 2^53
}

class TokenSampler {
public:
    TokenSampler() : fast_topk_(sampler_topk_fast_enabled()) {}
    explicit TokenSampler(bool fast_topk) : fast_topk_(fast_topk) {}

    struct Cand {
        float logit;
        int32_t id;
    };

    static bool better(const Cand& a, const Cand& b) noexcept {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }

    // Greedy reference (highest logit, lower id on ties); NaN ignored.
    static int32_t greedy(const std::vector<float>& logits) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = -1;
        for (size_t i = 0; i < logits.size(); ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            const int32_t id = static_cast<int32_t>(i);
            if (best_i < 0 || v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        if (best_i < 0) throw std::runtime_error("sampler: no finite logits");
        return best_i;
    }

    int32_t sample(const std::vector<float>& logits, const SamplingParams& p, uint64_t counter,
                   const int32_t* history = nullptr, size_t history_len = 0) {
        return sample(logits.data(), logits.size(), p, counter, history, history_len);
    }

    int32_t sample(const float* logits, size_t n, const SamplingParams& p, uint64_t counter,
                   const int32_t* history = nullptr, size_t history_len = 0) {
        const std::string err = sampling_validation_error(p);
        if (!err.empty()) throw std::invalid_argument("sampler: " + err);
        const bool penalized = p.penalty_active();
        if (!(p.temperature > 0.0f) && !penalized)
            throw std::invalid_argument("sampler: temperature must be > 0");
        if (n == 0) throw std::invalid_argument("sampler: empty logits");

        const float* use_logits = logits;
        if (penalized) {
            penalty_logits_.assign(logits, logits + n);
            sampler_apply_penalties(penalty_logits_.data(), n, p, history, history_len, penalty_ids_);
            use_logits = penalty_logits_.data();
        }
        // Penalized greedy keeps the exact argmax path when temperature <= 0.
        if (!(p.temperature > 0.0f))
            return greedy(std::vector<float>(use_logits, use_logits + n));
        if (p.top_k == 1) return greedy(std::vector<float>(use_logits, use_logits + n));

        const double inv_t = 1.0 / static_cast<double>(p.temperature);
        const double u = sampler_uniform01(p.seed, counter);

        const bool need_candidates = (p.top_k > 0) || (p.top_p < 1.0f);
        if (!need_candidates) {
            float max_logit = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (std::isfinite(v) && v > max_logit) max_logit = v;
            }
            if (!std::isfinite(max_logit)) throw std::runtime_error("sampler: no finite logits");
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (!std::isfinite(v)) continue;
                sum += std::exp((static_cast<double>(v) - max_logit) * inv_t);
            }
            if (!(sum > 0.0)) throw std::runtime_error("sampler: zero probability mass");
            const double r = u * sum;
            double acc = 0.0;
            int32_t last = -1;
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (!std::isfinite(v)) continue;
                last = static_cast<int32_t>(i);
                acc += std::exp((static_cast<double>(v) - max_logit) * inv_t);
                if (r < acc) return last;
            }
            return last; // rounding fallback: last finite token
        }

        const size_t top_k_n = p.top_k > 0 ? static_cast<size_t>(p.top_k) : 0;
        const bool heap_topk = fast_topk_ && top_k_n > 0 && top_k_n < n &&
                               top_k_n <= 1024 && top_k_n < cand_.max_size();
        cand_.clear();
        float max_logit = -std::numeric_limits<float>::infinity();
        bool sorted = false;
        if (heap_topk) {
            cand_.reserve(top_k_n);
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (!std::isfinite(v)) continue;
                if (v > max_logit) max_logit = v;
                const Cand c{v, static_cast<int32_t>(i)};
                if (cand_.size() < top_k_n) {
                    cand_.push_back(c);
                    std::push_heap(cand_.begin(), cand_.end(), better);
                } else if (better(c, cand_.front())) {
                    std::pop_heap(cand_.begin(), cand_.end(), better);
                    cand_.back() = c;
                    std::push_heap(cand_.begin(), cand_.end(), better);
                }
            }
            if (cand_.empty() || !std::isfinite(max_logit))
                throw std::runtime_error("sampler: no finite logits");
            std::sort(cand_.begin(), cand_.end(), better);
            sorted = true;
        } else {
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (std::isfinite(v) && v > max_logit) max_logit = v;
            }
            if (!std::isfinite(max_logit)) throw std::runtime_error("sampler: no finite logits");
            for (size_t i = 0; i < n; ++i) {
                const float v = use_logits[i];
                if (!std::isfinite(v)) continue;
                cand_.push_back(Cand{v, static_cast<int32_t>(i)});
            }
            if (cand_.empty()) throw std::runtime_error("sampler: no finite logits");
            if (p.top_k > 0 && static_cast<size_t>(p.top_k) < cand_.size()) {
                const size_t k = static_cast<size_t>(p.top_k);
                std::nth_element(cand_.begin(), cand_.begin() + static_cast<std::ptrdiff_t>(k),
                                 cand_.end(), better);
                cand_.resize(k);
                std::sort(cand_.begin(), cand_.end(), better);
                sorted = true;
            }
            // Nucleus filtering needs descending order; without top_k this sorts
            // the whole vocabulary (the common top-k=20 path only sorts 20).
            if (p.top_p < 1.0f && !sorted) {
                std::sort(cand_.begin(), cand_.end(), better);
            }
        }

        weights_.resize(cand_.size());
        double total = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) {
            const double w = std::exp((static_cast<double>(cand_[i].logit) - max_logit) * inv_t);
            weights_[i] = w;
            total += w;
        }
        if (!(total > 0.0)) throw std::runtime_error("sampler: zero probability mass");

        size_t keep = cand_.size();
        double kept_total = total;
        if (p.top_p < 1.0f) {
            const double target = static_cast<double>(p.top_p) * total;
            double acc = 0.0;
            keep = 0;
            for (size_t i = 0; i < cand_.size(); ++i) {
                acc += weights_[i];
                ++keep;
                if (acc >= target) break;
            }
            if (keep == 0) keep = 1;
            kept_total = 0.0;
            for (size_t i = 0; i < keep; ++i) kept_total += weights_[i];
            if (!(kept_total > 0.0)) throw std::runtime_error("sampler: zero nucleus mass");
        }

        const double r = u * kept_total;
        double acc = 0.0;
        int32_t last = cand_[0].id;
        for (size_t i = 0; i < keep; ++i) {
            last = cand_[i].id;
            acc += weights_[i];
            if (r < acc) return last;
        }
        return last; // rounding fallback: last kept candidate
    }

private:
    bool fast_topk_ = false;
    std::vector<Cand> cand_;
    std::vector<double> weights_;
    std::vector<float> penalty_logits_;
    std::vector<int32_t> penalty_ids_;
};

// Deterministic Gumbel-max speculative acceptance (#749).
// sampled[0..nd] are the target sampler's tokens for verify rows 0..nd, each drawn
// from that row's target logits with the same counter (pos, seed) that serial
// sampling would use for that position. Draft ver_toks[j + 1] is accepted iff it
// equals sampled[j] and is not a stop token; on the first mismatch emit sampled[j]
// as the bonus/correction token and stop. Every emitted token is therefore the
// exact serial target sample for its position: with the same seed the output is
// bit-identical to non-speculative sampling, independent of draft quality.
//   ver_toks[0..nd] : anchor + drafted tokens fed to the verify pass
//   sampled[0..nd]  : target samples of verify rows 0..nd
//   emit[0..k-1]    : accepted drafts followed by sampled[k - 1]
template <class StopFn>
inline int spec_accept_sampled(const int32_t* ver_toks, const int32_t* sampled, int nd, int max_new,
                               StopFn&& is_stop, int32_t* emit) noexcept {
    int k = 1;
    for (int j = 0; j < nd; ++j) {
        if (is_stop(sampled[j]) || k >= max_new) break;
        const int32_t d = ver_toks[j + 1];
        if (sampled[j] != d) break;
        emit[j] = d;
        ++k;
    }
    emit[k - 1] = sampled[k - 1];
    return k;
}

} // namespace b70
