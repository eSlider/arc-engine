#pragma once
// shared/vision_card.hpp — host-only parsing/resolution helpers for --vision-card.
// The engine card index is the position in enumerate_intel_gpus() (Level Zero
// order, e.g. 0=03:00.0, 1=07:00.0, 2=0d:00.0 on the 3x B580 host). People also
// name the host DRM node (`card3`, `renderD131`) or the PCI BDF directly, so the
// selector accepts all three and resolves them to the same engine index.

#include <algorithm>
#include <cctype>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace b70 {

enum class VisionCardKind { Index, DrmNode, PciBdf };

struct VisionCardSelector {
    VisionCardKind kind = VisionCardKind::Index;
    int index = 0;
    std::string value;   // normalized BDF or DRM node name
};

inline std::string vision_card_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Accepts "0d:00.0" (bus:dev.fn) or "0000:0d:00.0" (domain:bus:dev.fn) and
// returns the canonical 4-digit-domain lowercase form; "" on malformed input.
inline std::string normalize_pci_bdf(std::string_view s) {
    std::string v = vision_card_lower(s);
    if (v.empty() || v.find_first_of(" \t\r\n") != std::string::npos) return {};
    const size_t colon1 = v.find(':');
    if (colon1 == std::string::npos) return {};
    const size_t colon2 = v.find(':', colon1 + 1);
    const size_t dot = v.find('.');
    if (dot == std::string::npos || v.find('.', dot + 1) != std::string::npos) return {};

    auto all_hex = [](std::string_view part) {
        if (part.empty()) return false;
        for (char c : part)
            if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
        return true;
    };

    std::string domain, bus, dev, fn;
    if (colon2 == std::string::npos) {
        // bus:dev.fn
        if (dot <= colon1 + 1 || colon1 != 2 || dot - colon1 - 1 != 2 || dot + 1 >= v.size() ||
            v.size() - dot - 1 != 1)
            return {};
        domain = "0000";
        bus = v.substr(0, colon1);
        dev = v.substr(colon1 + 1, dot - colon1 - 1);
        fn = v.substr(dot + 1);
    } else {
        // domain:bus:dev.fn
        if (colon1 != 4 || colon2 - colon1 - 1 != 2 || dot <= colon2 + 1 ||
            dot - colon2 - 1 != 2 || v.size() - dot - 1 != 1)
            return {};
        domain = v.substr(0, colon1);
        bus = v.substr(colon1 + 1, colon2 - colon1 - 1);
        dev = v.substr(colon2 + 1, dot - colon2 - 1);
        fn = v.substr(dot + 1);
    }
    if (!all_hex(domain) || !all_hex(bus) || !all_hex(dev) || !all_hex(fn)) return {};
    return domain + ":" + bus + ":" + dev + "." + fn;
}

inline bool all_digits(std::string_view s) {
    if (s.empty()) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

// Parses the --vision-card value into one of the supported forms. The error
// text names the accepted syntax so a typo is fixed on the first try.
inline bool parse_vision_card_selector(std::string_view raw, VisionCardSelector& out, std::string& err) {
    if (raw.empty()) {
        err = "empty value; use an engine card index (0,1,2), host card (card3), render node (renderD131) or PCI BDF (0d:00.0)";
        return false;
    }
    if (all_digits(raw)) {
        unsigned long long v = 0;
        for (char c : raw) {
            v = v * 10 + static_cast<unsigned long long>(c - '0');
            if (v > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
                err = "card index out of range";
                return false;
            }
        }
        out.kind = VisionCardKind::Index;
        out.index = static_cast<int>(v);
        out.value = std::string(raw);
        return true;
    }
    if (raw.rfind("card", 0) == 0 && all_digits(raw.substr(4))) {
        out.kind = VisionCardKind::DrmNode;
        out.index = 0;
        out.value = std::string(raw);
        return true;
    }
    if (raw.rfind("renderD", 0) == 0 && all_digits(raw.substr(7))) {
        out.kind = VisionCardKind::DrmNode;
        out.index = 0;
        out.value = std::string(raw);
        return true;
    }
    if (raw.find(':') != std::string_view::npos) {
        const std::string bdf = normalize_pci_bdf(raw);
        if (!bdf.empty()) {
            out.kind = VisionCardKind::PciBdf;
            out.index = 0;
            out.value = bdf;
            return true;
        }
    }
    out = {};
    err = "unrecognized value '" + std::string(raw) + "'; use an engine card index (0,1,2), host card (card3), render node (renderD131) or PCI BDF (0d:00.0)";
    return false;
}

// Finds the engine card index whose PCI BDF matches the selector's BDF, or -1.
inline int find_vision_card_by_bdf(const std::vector<std::string>& device_bdfs, const std::string& bdf) {
    for (size_t i = 0; i < device_bdfs.size(); ++i) {
        if (normalize_pci_bdf(device_bdfs[i]) == bdf) return static_cast<int>(i);
    }
    return -1;
}

}  // namespace b70
