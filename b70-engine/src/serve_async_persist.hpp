#pragma once
// Host-only async disk persistence for delta-edge snapshots (#822).
//
// The serve loop validates a DPA request on the main thread, acquires shared ownership of the
// immutable DeltaSnapshot payload from the shared base/edge store, and enqueues a bounded task.
// A single background worker writes the same AEB1 v2 delta file as synchronous DP and emits one
// complete event line after the write: @@DWRITTEN or @@DWRITEERR. The payload stays alive even if
// its store slot is dropped/evicted/replaced while the writer is still reading it.
// No SYCL/GPU dependency; covered by host CPU tests.

#include "serve_control.hpp"
#include "../../shared/base_snapshot.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace b70::serve {

struct AsyncDeltaTask {
    int id = -1;
    std::shared_ptr<const DeltaSnapshot> snapshot;
    std::array<uint8_t, 32> key{};
    std::array<uint8_t, 32> fp{};
    std::string path;
};

using AsyncDeltaEventSink = std::function<void(const std::string& line)>;
using AsyncDeltaWriteFn = std::function<bool(const AsyncDeltaTask& task, size_t* bytes,
                                             std::string* why)>;

inline bool async_delta_write_default(const AsyncDeltaTask& task, size_t* bytes,
                                      std::string* why) {
    if (!task.snapshot) {
        if (why) *why = "missing snapshot";
        return false;
    }
    if (env_flag("B70_BASE_SKIP_UNCHANGED", false)) {
        bool skipped = false;
        if (!write_delta_snapshot_aeb1_if_changed(task.path, *task.snapshot, task.key, task.fp,
                                                  &skipped, why))
            return false;
        if (skipped)
            write_line_locked(stderr, "[b70_engine] delta write " + std::to_string(task.id) +
                                          " unchanged: skipped rewrite\n");
    } else if (!write_delta_snapshot_aeb1(task.path, *task.snapshot, task.key, task.fp, why)) {
        return false;
    }
    if (bytes) *bytes = task.snapshot->ram_bytes();
    return true;
}

inline void emit_stdout_async_line(const std::string& line) {
    write_line_locked(stdout, line);
}

class AsyncDeltaPersister {
public:
    explicit AsyncDeltaPersister(AsyncDeltaEventSink emit = {},
                                 std::size_t max_pending = 2,
                                 AsyncDeltaWriteFn write = {})
        : emit_(std::move(emit)),
          write_(std::move(write)),
          max_pending_(max_pending == 0 ? 1 : max_pending) {
        if (!emit_) emit_ = emit_stdout_async_line;
        if (!write_) write_ = async_delta_write_default;
        worker_ = std::thread([this]() { run(); });
    }

    AsyncDeltaPersister(const AsyncDeltaPersister&) = delete;
    AsyncDeltaPersister& operator=(const AsyncDeltaPersister&) = delete;

    ~AsyncDeltaPersister() { close(); }

    // Bounded waiting queue: one task may be active in the worker plus up to max_pending()
    // waiting tasks. Returns false with the protocol error code on overflow/shutdown/OOM.
    bool enqueue(AsyncDeltaTask task, std::string* err = nullptr) {
        if (err) err->clear();
        if (!task.snapshot) {
            if (err) *err = "edge_unknown";
            return false;
        }
        if (task.id < 0) {
            if (err) *err = "bad_edge_request";
            return false;
        }
        try {
            std::lock_guard<std::mutex> lk(mu_);
            if (closing_) {
                if (err) *err = "edge_queue_closed";
                return false;
            }
            if (queue_.size() >= max_pending_) {
                if (err) *err = "edge_queue_full";
                return false;
            }
            queue_.push_back(std::move(task));
        } catch (const std::bad_alloc&) {
            if (err) *err = "edge_oom";
            return false;
        } catch (...) {
            if (err) *err = "edge_failed";
            return false;
        }
        cv_.notify_one();
        return true;
    }

    // Drain all queued writes and join the worker. Idempotent; safe on Q/EOF and destruction.
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closing_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    std::size_t max_pending() const { return max_pending_; }
    std::size_t queued() const {
        std::lock_guard<std::mutex> lk(mu_);
        return queue_.size();
    }
    bool closing() const {
        std::lock_guard<std::mutex> lk(mu_);
        return closing_;
    }

private:
    void run() {
        for (;;) {
            AsyncDeltaTask task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return closing_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (closing_) return;
                    continue;
                }
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            size_t bytes = 0;
            bool ok = false;
            std::string code = "edge_write_failed";
            try {
                std::string why;
                ok = write_(task, &bytes, &why);
            } catch (...) {
                ok = false;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            try {
                char buf[256];
                int n = 0;
                if (ok) {
                    n = std::snprintf(buf, sizeof(buf), "@@DWRITTEN %d %zu %.2f", task.id,
                                      bytes, ms);
                } else {
                    n = std::snprintf(buf, sizeof(buf), "@@DWRITEERR %d %s %.2f", task.id,
                                      code.c_str(), ms);
                }
                if (n > 0) {
                    const std::size_t len =
                        std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1);
                    std::string line(buf, len);
                    line.push_back('\n');
                    emit_(line);
                }
            } catch (...) {
            }
        }
    }

    AsyncDeltaEventSink emit_;
    AsyncDeltaWriteFn write_;
    std::size_t max_pending_ = 2;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<AsyncDeltaTask> queue_;
    bool closing_ = false;
    std::thread worker_;
};

} // namespace b70::serve
