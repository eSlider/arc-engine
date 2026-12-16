#pragma once
// sampler.hpp — host-side deterministic token sampler (#607).
//
// The engine is greedy by default: SamplingParams::temperature <= 0 leaves the
// GPU argmax path untouched (bit-identical TOKENS). With temperature > 0 the
// caller copies the full logits row and selects here with temperature, top-k,
// top-p (nucleus) and a counter-based deterministic seed. The RNG is keyed by
// (seed, absolute sample position), so a request + seed reproduces the same
// text even after checkpoint restore or prefix reuse.

#include <algorithm>
#include <cmath>
#include <cstdint>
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

    bool enabled() const noexcept { return temperature > 0.0f; }
};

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

    int32_t sample(const std::vector<float>& logits, const SamplingParams& p, uint64_t counter) {
        return sample(logits.data(), logits.size(), p, counter);
    }

    int32_t sample(const float* logits, size_t n, const SamplingParams& p, uint64_t counter) {
        if (!(p.temperature > 0.0f) || !std::isfinite(p.temperature))
            throw std::invalid_argument("sampler: temperature must be > 0");
        if (!(p.top_p > 0.0f && p.top_p <= 1.0f) || !std::isfinite(p.top_p))
            throw std::invalid_argument("sampler: top_p must be in (0, 1]");
        if (p.top_k < 0) throw std::invalid_argument("sampler: top_k must be >= 0");
        if (n == 0) throw std::invalid_argument("sampler: empty logits");
        if (p.top_k == 1) return greedy(std::vector<float>(logits, logits + n));

        float max_logit = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > max_logit) max_logit = v;
        }
        if (!std::isfinite(max_logit)) throw std::runtime_error("sampler: no finite logits");

        const double inv_t = 1.0 / static_cast<double>(p.temperature);
        const double u = sampler_uniform01(p.seed, counter);

        const bool need_candidates = (p.top_k > 0) || (p.top_p < 1.0f);
        if (!need_candidates) {
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const float v = logits[i];
                if (!std::isfinite(v)) continue;
                sum += std::exp((static_cast<double>(v) - max_logit) * inv_t);
            }
            if (!(sum > 0.0)) throw std::runtime_error("sampler: zero probability mass");
            const double r = u * sum;
            double acc = 0.0;
            int32_t last = -1;
            for (size_t i = 0; i < n; ++i) {
                const float v = logits[i];
                if (!std::isfinite(v)) continue;
                last = static_cast<int32_t>(i);
                acc += std::exp((static_cast<double>(v) - max_logit) * inv_t);
                if (r < acc) return last;
            }
            return last; // rounding fallback: last finite token
        }

        cand_.clear();
        for (size_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) continue;
            cand_.push_back(Cand{v, static_cast<int32_t>(i)});
        }
        if (cand_.empty()) throw std::runtime_error("sampler: no finite logits");

        bool sorted = false;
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
    std::vector<Cand> cand_;
    std::vector<double> weights_;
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
