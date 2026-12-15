#pragma once
// shared/cvec.hpp — control-vector (residual-stream steering) loader and host reference.
//
// Adapted from alesha-pro/Strata (MIT), engine/include/strata/kernels/cvec.hpp and the
// `load_control_vectors` loader in engine/src/program/generate.cpp: a control-vector GGUF
// carries `direction.<layer>` f32 tensors of n_embd elements; project mode turns layer l's
// direction d into a unit vector v = d / |d| and applies
//
//     h <- h - s_l (h . v_l) v_l,      s_l = coef * |d_l|
//
// to every hyper-connection residual stream h after that layer's FFN write. With unit
// directions (what the published files store) this removes the component along v exactly.
// Off is not an error: an empty path loads nothing and the engine runs unsteered.
//
// Host-safe: no SYCL here, so -DB70_SHARED_HOST_ONLY CPU CI exercises the same loader and math.

#include "gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace b70 {

struct CvecOptions {
    std::string path;   ///< control-vector GGUF; empty = off
    float coef = 1.0f;  ///< --cvec <file>:<coef> file scale (project: multiplies |d|)
    int first = -1;     ///< first steered layer, inclusive (-1/0 -> 1: layer 0 has no direction)
    int last = -1;      ///< last steered layer, inclusive (-1 or >= n_layers -> n_layers - 1)
    bool enabled() const noexcept { return !path.empty(); }
};

struct CvecTable {
    std::vector<float> dir;    ///< [n_layers * n_embd], project = the unit v_l; unsteered rows stay 0
    std::vector<float> scale;  ///< [n_layers], project = |d_l| (0 = the layer is not steered)
    int n_layers = 0;
    int n_embd = 0;
    int first = 0;
    int last = -1;
    int steered = 0;           ///< layers in [first, last] that carry a real direction

    bool loaded() const noexcept { return !dir.empty(); }
    bool covers(int l) const noexcept {
        return loaded() && l >= first && l <= last && l < n_layers &&
               scale[static_cast<size_t>(l)] != 0.0f;
    }
    std::string summary() const {
        if (!loaded()) return "off";
        return "project:" + std::to_string(first) + "-" + std::to_string(last) +
               ":" + std::to_string(steered) + " layers";
    }
};

/// Load a control-vector GGUF for a model with `n_embd` and `n_layers` trunk layers.
/// `arch` is the model's GGUF architecture (qwen4exp); a `controlvector.model_hint` that
/// names a different architecture is a warning, as in llama.cpp/Strata. Fail-closed: every
/// malformed or inconsistent file returns false with a message, never a partially loaded table.
inline bool load_cvec_gguf(const CvecOptions& opt, int n_embd, int n_layers,
                           const std::string& arch, CvecTable& out, std::string& err) {
    out = CvecTable{};
    if (!opt.enabled()) return true;   // off
    if (n_embd <= 0 || n_layers <= 0) {
        err = "control vector: invalid model geometry";
        return false;
    }
    if (!std::isfinite(opt.coef) || opt.coef == 0.0f) {
        err = "control vector: coefficient must be finite and non-zero";
        return false;
    }
    try {
        GGUFFile f(opt.path);
        if (f.cfg.arch != "controlvector") {
            err = opt.path + ": not a control vector GGUF (general.architecture is '" +
                  f.cfg.arch + "', expected 'controlvector')";
            return false;
        }
        const auto hint = f.meta_s.find("controlvector.model_hint");
        if (hint != f.meta_s.end() && hint->second != arch) {
            std::fprintf(stderr, "[b70_engine] WARN: control vector %s was made for '%s', not %s\n",
                         opt.path.c_str(), hint->second.c_str(), arch.c_str());
        }
        std::vector<float> data(static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd), 0.0f);
        std::vector<bool> have(static_cast<size_t>(n_layers), false);
        int found = 0;
        for (const auto& kv : f.tensors) {
            const TensorInfo& t = kv.second;
            if (t.name.rfind("direction.", 0) != 0) continue;
            const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
            if (l < 1 || l >= n_layers) continue;   // layer 0 has no vector; past the trunk is ignored
            if (t.n_dims != 1 || t.type != 0 || t.ne[0] != static_cast<uint64_t>(n_embd)) {
                err = opt.path + ": " + t.name + " must be " + std::to_string(n_embd) + " f32 (got " +
                      std::to_string(t.n_dims) + " dims, type " + std::to_string(t.type) +
                      ", ne0 " + std::to_string(static_cast<long long>(t.ne[0])) + ")";
                return false;
            }
            const float* src = reinterpret_cast<const float*>(t.host_ptr);
            float* dst = data.data() + static_cast<size_t>(l) * static_cast<size_t>(n_embd);
            for (int j = 0; j < n_embd; ++j) dst[j] += opt.coef * src[j];
            have[static_cast<size_t>(l)] = true;
            ++found;
        }
        if (found == 0) {
            err = opt.path + ": no direction.<layer> tensors for this model";
            return false;
        }
        const int first = opt.first < 0 ? 1 : opt.first;
        const int last = opt.last < 0 ? n_layers - 1 : opt.last;
        if (first < 0 || first >= n_layers || last < 0 || last >= n_layers || first > last) {
            err = "control vector: layer range " + std::to_string(first) + ".." + std::to_string(last) +
                  " is invalid for a model with " + std::to_string(n_layers) + " trunk layers";
            return false;
        }
        out.dir.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd), 0.0f);
        out.scale.assign(static_cast<size_t>(n_layers), 0.0f);
        int steered = 0;
        for (int l = first; l <= last; ++l) {
            if (!have[static_cast<size_t>(l)]) continue;
            const float* d = data.data() + static_cast<size_t>(l) * static_cast<size_t>(n_embd);
            double ss = 0.0;
            for (int j = 0; j < n_embd; ++j) ss += static_cast<double>(d[j]) * static_cast<double>(d[j]);
            const double nrm = std::sqrt(ss);
            if (!(nrm > 0.0) || !std::isfinite(nrm)) continue;
            out.scale[static_cast<size_t>(l)] = static_cast<float>(nrm);
            float* v = out.dir.data() + static_cast<size_t>(l) * static_cast<size_t>(n_embd);
            for (int j = 0; j < n_embd; ++j) v[j] = static_cast<float>(static_cast<double>(d[j]) / nrm);
            ++steered;
        }
        if (steered == 0) {
            err = opt.path + ": no direction.<layer> in layers " + std::to_string(first) + ".." +
                  std::to_string(last);
            return false;
        }
        out.n_layers = n_layers;
        out.n_embd = n_embd;
        out.first = first;
        out.last = last;
        out.steered = steered;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

/// Runtime scale for one layer: `scale_milli` is 0..4000, 1000 = the loaded scale,
/// 0 = steering off. A layer outside the table or an off vector yields 0.
inline float cvec_scaled_scale(const CvecTable& t, int layer, int scale_milli) noexcept {
    if (scale_milli <= 0 || !t.covers(layer)) return 0.0f;
    const float s = t.scale[static_cast<size_t>(layer)];
    if (scale_milli == 1000) return s;
    return s * (static_cast<float>(scale_milli) / 1000.0f);
}

/// Host reference of the project kernel: h <- h - s (h . v) v for one residual row (double dot).
inline void cvec_project_ref(float* h, const float* v, float s, int n) {
    double dot = 0.0;
    for (int j = 0; j < n; ++j) dot += static_cast<double>(h[j]) * static_cast<double>(v[j]);
    const double q = static_cast<double>(s) * dot;
    for (int j = 0; j < n; ++j) h[j] -= static_cast<float>(q * static_cast<double>(v[j]));
}

}  // namespace b70
