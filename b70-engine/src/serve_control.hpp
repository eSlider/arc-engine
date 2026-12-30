#pragma once
// Host-only serve control state for cooperative cancellation and committed-prefill
// progress (#103): capability parsing, opt-in command parsing, rate-limited progress,
// stdin line reader with non-blocking cancel polling, and the shared reset helper.
// No SYCL/GPU dependency; covered by b70-engine/tests/serve_control_cpu_test.cpp.

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#if defined(__linux__) || defined(__APPLE__)
#include <poll.h>
#include <unistd.h>
#endif

namespace b70::serve {

inline constexpr int kDefaultProgressMs = 250;
inline constexpr int kMinProgressMs = 50;
inline constexpr int kMaxProgressMs = 60000;

struct Capabilities {
    bool cancel = false;
    bool progress = false;
    bool base_edges = false;
    bool edge_persist_async = false;
};

// One complete protocol line under the stdio stream lock, so background writers cannot
// split a reply and main-thread printf/fwrite calls cannot split an async event.
inline void write_line_locked(FILE* stream, const std::string& line) {
    if (!stream) return;
#if defined(__linux__) || defined(__APPLE__)
    ::flockfile(stream);
#endif
    std::fwrite(line.data(), 1, line.size(), stream);
    if (line.empty() || line.back() != '\n') std::fputc('\n', stream);
    std::fflush(stream);
#if defined(__linux__) || defined(__APPLE__)
    ::funlockfile(stream);
#endif
}

struct CapField {
    std::string key;
    std::string value;
};

inline std::vector<CapField> parse_cap_fields(std::string_view line) {
    std::vector<CapField> out;
    std::string text(line);
    std::istringstream iss(text);
    std::string token;
    bool first = true;
    while (iss >> token) {
        if (first) {
            first = false;
            if (token != "@@CAP") return out;
            continue;
        }
        const size_t eq = token.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        out.push_back(CapField{token.substr(0, eq), token.substr(eq + 1)});
    }
    return out;
}

inline Capabilities parse_cap_line(std::string_view line) {
    Capabilities caps;
    const auto fields = parse_cap_fields(line);
    for (const auto& f : fields) {
        if (f.key == "cancel") caps.cancel = (f.value == "1");
        else if (f.key == "progress") caps.progress = (f.value == "1");
        else if (f.key == "base_edges") caps.base_edges = (f.value == "1");
        else if (f.key == "edge_persist_async") caps.edge_persist_async = (f.value == "1");
    }
    return caps;
}

// X <0|1> [progress_ms]: opt in or out of cooperative cancellation and
// @@PROG prefill events. Default (no X command) is the legacy synchronous path.
inline bool parse_x_command(std::string_view line, bool& enabled, int& progress_ms) {
    std::string text(line);
    std::istringstream iss(text);
    std::string cmd, on, extra;
    if (!(iss >> cmd) || cmd != "X") return false;
    if (!(iss >> on)) return false;
    if (on == "0") {
        if (iss >> extra) return false;
        enabled = false;
        progress_ms = kDefaultProgressMs;
        return true;
    }
    if (on != "1") return false;
    enabled = true;
    progress_ms = kDefaultProgressMs;
    if (iss >> extra) {
        if (iss >> cmd) return false;   // only one optional numeric argument
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(extra.c_str(), &end, 10);
        if (end == extra.c_str() || *end != '\0' || errno != 0 ||
            v < kMinProgressMs || v > kMaxProgressMs)
            return false;
        progress_ms = static_cast<int>(v);
    }
    return true;
}

inline bool is_cancel_line(std::string_view line) {
    size_t b = 0, e = line.size();
    while (b < e && (line[b] == ' ' || line[b] == '\t' || line[b] == '\r' || line[b] == '\n')) ++b;
    while (e > b && (line[e - 1] == ' ' || line[e - 1] == '\t' || line[e - 1] == '\r' || line[e - 1] == '\n')) --e;
    return e - b == 1 && line[b] == 'A';
}

struct ServeControl {
    bool opt_in = false;          // false = legacy synchronous protocol (no polling, no PROG)
    int progress_ms = kDefaultProgressMs;
    bool abort_requested = false;

    void set_opt_in(bool enabled, int interval_ms) {
        opt_in = enabled;
        progress_ms = enabled ? interval_ms : kDefaultProgressMs;
        abort_requested = false;
    }
};

// Emits at most one progress event per interval of request elapsed time.
struct ProgressThrottle {
    double interval_ms = static_cast<double>(kDefaultProgressMs);
    double last_emit_ms = 0.0;
    int emitted = 0;

    void reset(int interval) {
        interval_ms = static_cast<double>(interval);
        last_emit_ms = 0.0;
        emitted = 0;
    }
    bool should_emit(double elapsed_ms) {
        if (elapsed_ms - last_emit_ms < interval_ms) return false;
        last_emit_ms = elapsed_ms;
        ++emitted;
        return true;
    }
};

// Full request-state reset shared by R and abort paths: graph KV/indexer/state,
// structured-output cursor, sampler history and the pending prediction.
template <class Engine>
inline void reset_request_state(Engine& eng, int32_t& pending_tok) {
    eng.reset();
    if (eng.graph) eng.graph->json_reset();
    pending_tok = -1;
}

#if defined(__linux__) || defined(__APPLE__)
// Line-oriented stdin reader that also supports non-blocking cancel polling
// during an active request without losing pipelined lines for the main loop.
class LineReader {
public:
    explicit LineReader(int fd) : fd_(fd) {}

    bool read_line(std::string& out) {
        for (;;) {
            extract_lines();
            if (!lines_.empty()) {
                out = std::move(lines_.front());
                lines_.pop_front();
                return true;
            }
            if (eof_) {
                if (!buf_.empty()) {
                    out.swap(buf_);
                    buf_.clear();
                    return true;
                }
                return false;
            }
            pollfd pfd{fd_, POLLIN, 0};
            int pr = 0;
            do { pr = ::poll(&pfd, 1, -1); } while (pr < 0 && errno == EINTR);
            if (pr < 0) {
                eof_ = true;
                continue;
            }
            if (pr == 0) continue;
            if (!(pfd.revents & (POLLIN | POLLHUP | POLLERR))) {
                if (pfd.revents & POLLNVAL) eof_ = true;
                continue;
            }
            char tmp[4096];
            const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
            if (n > 0) {
                buf_.append(tmp, static_cast<size_t>(n));
                continue;
            }
            if (n == 0) {
                eof_ = true;
                continue;
            }
            if (errno == EINTR) continue;
            eof_ = true;
        }
    }

    // Non-blocking: extracts any already-buffered or newly-readable cancel lines ("A").
    // Other complete lines stay queued for read_line after the active request ends.
    bool poll_for_cancel(bool& cancel) {
        cancel = false;
        process_complete_lines(cancel);
        if (cancel) return true;
        if (eof_) return false;
        for (;;) {
            pollfd pfd{fd_, POLLIN, 0};
            int pr = 0;
            do { pr = ::poll(&pfd, 1, 0); } while (pr < 0 && errno == EINTR);
            if (pr <= 0) break;
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) {
                char tmp[4096];
                const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
                if (n > 0) {
                    buf_.append(tmp, static_cast<size_t>(n));
                    process_complete_lines(cancel);
                    if (cancel) return true;
                    continue;
                }
                if (n == 0) {
                    eof_ = true;
                    break;
                }
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                eof_ = true;
                break;
            }
            if (pfd.revents & POLLNVAL) {
                eof_ = true;
                break;
            }
            break;
        }
        return cancel;
    }

private:
    void extract_lines() {
        size_t pos = 0;
        while ((pos = buf_.find('\n')) != std::string::npos) {
            lines_.push_back(buf_.substr(0, pos));
            buf_.erase(0, pos + 1);
        }
    }

    void process_complete_lines(bool& cancel) {
        extract_lines();
        for (auto it = lines_.begin(); it != lines_.end();) {
            if (is_cancel_line(*it)) {
                cancel = true;
                it = lines_.erase(it);
            } else {
                ++it;
            }
        }
    }

    int fd_;
    std::string buf_;
    std::deque<std::string> lines_;
    bool eof_ = false;
};
#endif

} // namespace b70::serve
