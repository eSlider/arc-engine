// prefill_warmup_cpu_test.cpp — host-only tests for #228 prefill warmup/rewarm gating,
// one-shot rewarm behaviour and the prof_prefill_first bucket split.
// No GPU / no SYCL.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror b70-engine/tests/prefill_warmup_cpu_test.cpp -o /tmp/prefill_warmup_cpu_test
//   /tmp/prefill_warmup_cpu_test

#include "../../shared/prefill_warmup.hpp"

#include <cstdio>
#include <string>

namespace {

using b70::PrefillProfBucket;
using b70::PrefillWarmupGate;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

void test_warmup_gate() {
    check(b70::prefill_warmup_gate(false, 1, 262144, 0, false, false, false) == PrefillWarmupGate::Disabled,
          "gate: disabled flag skips");
    check(b70::prefill_warmup_gate(true, 2, 262144, 0, false, false, false) == PrefillWarmupGate::WideSlots,
          "gate: wide slots skip even with a fresh graph");
    check(b70::prefill_warmup_gate(true, 1, 63, 0, false, false, false) == PrefillWarmupGate::NotFresh,
          "gate: max_ctx below 64 skips");
    check(b70::prefill_warmup_gate(true, 1, 64, 0, false, false, false) == PrefillWarmupGate::Run,
          "gate: max_ctx 64 is the boundary and runs");
    check(b70::prefill_warmup_gate(true, 1, 262144, 1, false, false, false) == PrefillWarmupGate::NotFresh,
          "gate: non-zero cur_pos skips (must not end a sequence)");
    check(b70::prefill_warmup_gate(true, 1, 262144, 0, true, false, false) == PrefillWarmupGate::NotFresh,
          "gate: dirty wide state skips");
    check(b70::prefill_warmup_gate(true, 1, 262144, 0, false, true, false) == PrefillWarmupGate::NotFresh,
          "gate: active profile step skips");
    check(b70::prefill_warmup_gate(true, 1, 262144, 0, false, false, true) == PrefillWarmupGate::NotFresh,
          "gate: active logits selection / JSON mask skips");
    check(b70::prefill_warmup_gate(true, 1, 262144, 0, false, false, false) == PrefillWarmupGate::Run,
          "gate: production single-slot fresh state runs");
}

void test_rewarm_trigger() {
    check(!b70::prefill_rewarm_needed(false, false, false), "rewarm: lossless, no drafter, no PLE-VRAM -> no rewarm");
    check(b70::prefill_rewarm_needed(true, false, false), "rewarm: balanced/speed quality mode triggers");
    check(b70::prefill_rewarm_needed(false, true, false), "rewarm: attached DFlash2/XeDraft triggers");
    check(b70::prefill_rewarm_needed(false, false, true), "rewarm: PLE-in-VRAM triggers");
    check(b70::prefill_rewarm_needed(true, true, true), "rewarm: any trigger is sufficient");
}

void test_one_shot_rewarm() {
    bool done = false;
    check(!b70::prefill_rewarm_attempt(done, false, true, true), "one-shot: failed load pass never rewarns");
    check(done, "one-shot: failed load pass consumes the attempt");
    check(!b70::prefill_rewarm_attempt(done, true, true, true), "one-shot: second call is a no-op");

    done = false;
    check(!b70::prefill_rewarm_attempt(done, true, false, true), "one-shot: flag off skips (default off)");
    check(done, "one-shot: flag-off call consumes the attempt");

    done = false;
    check(!b70::prefill_rewarm_attempt(done, true, true, false), "one-shot: no trigger skips");
    check(done, "one-shot: no-trigger call consumes the attempt");

    done = false;
    check(b70::prefill_rewarm_attempt(done, true, true, true), "one-shot: enabled trigger runs once");
    check(!b70::prefill_rewarm_attempt(done, true, true, true), "one-shot: enabled trigger only once");
}

void test_prof_bucket_split() {
    check(b70::forward_chunk_prof_bucket(1, false) == PrefillProfBucket::Decode,
          "prof: first decode row uses decode bucket");
    check(b70::forward_chunk_prof_bucket(1, true) == PrefillProfBucket::Decode,
          "prof: decode always uses decode bucket");
    check(b70::forward_chunk_prof_bucket(2, false) == PrefillProfBucket::PrefillFirst,
          "prof: first M > 1 chunk after reset uses prefill_first bucket");
    check(b70::forward_chunk_prof_bucket(256, false) == PrefillProfBucket::PrefillFirst,
          "prof: wide first prefill still uses prefill_first bucket");
    check(b70::forward_chunk_prof_bucket(2, true) == PrefillProfBucket::Prefill,
          "prof: steady-state M > 1 chunk uses prefill bucket");
    check(b70::forward_chunk_prof_bucket(512, true) == PrefillProfBucket::Prefill,
          "prof: steady-state 512-row chunk uses prefill bucket");
}

} // namespace

int main() {
    test_warmup_gate();
    test_rewarm_trigger();
    test_one_shot_rewarm();
    test_prof_bucket_split();
    if (failures != 0) {
        std::fprintf(stderr, "prefill_warmup_cpu_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill_warmup_cpu_test: OK\n");
    return 0;
}
