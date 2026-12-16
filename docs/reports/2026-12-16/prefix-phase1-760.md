# #760 — Phase 1: host-RAM system-prefix base snapshots (SE implementation)

Epic: #551. Follow-up to #759. Implemented and merged opt-in Phase 1 (Variant C subset):
`vado/arc-engine` PR #132 (`d6a557f`, merge `96e67b9` on `main`),
`vad/e2b-tiler` PR #762 (`ce69bc89`, merge `2b56b0df` on `release/2.1`).
**GitHub mirror not pushed.** Production defaults untouched (`serve.system_cache_bases` 0,
engine `--base-slots` 0, `etc/arcserve/arcserve.yml` unchanged).

## Дизайн / протокол

- **Движок (`arc-engine`, `shared/base_snapshot.hpp`, `qwen4_graph.hpp`, `b70_engine.cpp`)**
  - `--base-slots 0..16` (default 0/off), `--base-budget-mb N` (default 1536, 0 = по слотам);
    `@@READY` печатает `base=<slots>`; старый движок без поля оставляет прежний путь.
  - `BS <id>` — снять снапшот позиций `[0, cur_pos)` в host RAM (`@@BSAVED id pos bytes ms evicted=...`);
    `BL <id>` — восстановить (`@@BLOADED id pos bytes ms`); `BU <id>` — освободить (идемпотентно).
  - Снапшот: заголовок (magic/версия/pos/max_ctx/tp/kv_q8/число слоёв/idx_pool_fp8/kpool/длины,
    CRC32C заголовка и payload, slicing-by-8), история токенов, running state (GDN conv/ssm,
    PLE conv, QSA raw-key tail, MTP last_h), KV-строки и q8 scales всех full-attn слоёв (включая
    MTP-слой) по рангам/слоям, pooled-блоки QSA-индексера (F16 или E4M3+scale).
  - VMM KV копируется через `vmm_copy_host_dev` и device-scratch (4 MiB/ранг, ленивый), статические
    буферы — `q.memcpy`; restore сбрасывает active slabs, lookup/df2/QSA-selection/picture
    state как checkpoint_restore. Битый/чужой/неполный снапшот отвергается fail-closed.
  - `BaseSnapshotStore`: LRU по слотам/байтам, отказ, если один снапшот не влезает; без диска.
    Протокол `S/L/U` и дефолт без флага не тронуты.
- **Сервер (`e2b-tiler`, `internal/arcserve`)**
  - Config: `serve.system_cache_bases` (default 0, 0..16), `serve.system_cache_budget_mb`
    (default 1536); движку уходят `--base-slots/--base-budget-mb` только при включении.
  - Ключ `baseKey`: SHA-256 ведущих system/developer-токенов + длины + fingerprint движка
    (model, PLE, arch, ctx, kv, mode, cards, TP, MTP/adaptive, spec/DFlash, cvec+слои,
    vision_path+vision_card, vocab); на попадании — полный memcmp токенов.
  - Кэш: до N закреплённых баз, LRU-вытеснение по слотам/бюджету, отказ при превышении,
    ручной сброс — рестарт/`system_cache_bases: 0` (память процесса). Только RAM; в лог —
    только хеш `base_key`, длины/байты, никогда текст/токены; на диск ничего не пишется.
  - Снапшот снимается на паузе prefill в конце ведущих system/developer-сообщений (только
    текст/без vision/constrained). Применение — только когда live-префикс и checkpoint не дают
    восстановления (A→B→A, разные system); после restore невалидные checkpoint удаляются.
    Vision/constrained JSON базы не создают/не используют; отказ/unknown/битый — fallback
    на `R`+cold; рестарт движка базы теряет (host RAM).
  - Метрики: `arc_serve_base_hits_total`, `arc_serve_base_tokens_restored_total`,
    `arc_serve_base_restore_seconds`, `arc_serve_base_evictions_total`,
    `arc_serve_base_errors_total{reason}`, `arc_serve_base_ram_bytes`; лог завершения — `base`
    id, debug — `base_restore_seconds`/`base_key`. Доки: `docs/arc-engine-serve.md`.

## Тесты и числа

- **Go:** `make check` PASS (build, vet, `go test -race ./...`, ONNX build/gate, `stack config
  check`, canon docs check). Новые тесты: unit (`basecache_test.go`: ключ/fingerprint/memcmp,
  LRU/бюджет/отказ/clear, defaults/args, proto parse, metrics; fakeengine: A→B→A restore,
  LRU eviction, unknown→cold, off-by-default, bases без checkpoint, developer turns) и
  opt-in integration `TestLiveBaseCache` (`-tags integration`).
- **C++/CPU:** `shared/base_snapshot.hpp` header/payload CRC round-trip, corruption/truncation
  rejection, store LRU/budget/refusal — standalone PASS; `shared/test_shared_cpu.cpp` собирается
  (полный бинарь по-прежнему падает на существующем `test_tp_q12_64_pack_and_reduce`, как в #759).
- **AOT/spill:** `scripts/build.sh` AOT G21 PASS; `scripts/verify-aot.sh` PASS
  (`intel_gpu_bmg_g21`); spill-gate идентично baseline: **18 images, 1874 kernels, 3 spilling,
  63488 B**.
- **GPU-окно** `bin/arc-window.sh --tag prefixbase760b` (XeBit3 TP2, MTP4, q8_0, 17 079-token
  system-базы; 4 базы = 1196 MiB в бюджете 1536, по 299.1 MiB/база; прод остановлен только
  скриптом):

| сценарий | prompt_tokens | prefill | restore | TTFT |
|---|---:|---:|---:|---:|
| cold A/B/C/D (системы различаются) | 17 097 | 3.62–3.66 s | — | 3.92–3.95 s |
| base restore A/B/C/D (после A→B→C→D) | 17 097 | ~0.047 s | 0.145 s | 0.197–0.203 s |
| same-system A #1–3 (после base restore) | 17 097 | ~0.045 s | 0.145 s | 0.190–0.203 s |
| sampled E restore (seed 42, 0.7/0.9/top20) | 2 097 | — | 0.045 s | 98 ms |

  Reused = 17 079 (99.9%) на restore; greedy-паритет с cold — **true** для A/B/C/D;
  sampled-seed паритет — **true**; `restore` 0.145 s против cold prefill 3.6 s (−96% prefill,
  TTFT −95%). После окна прод: `active`, `/health` ok (`vision:true`), restarts 0.
  (Первый замер выявил, что битовый CRC32C доминировал в restore ~0.85 s; заменён на
  slicing-by-8 до финального замера.)

## Остаток / риски

- Cold-запрос с новой system-базой платит `BS` на паузе prefill (~0.28–0.33 s TTFT в окне);
  последующие — restore.
- После base restore root-чекпойнт не пересоздаётся: повторный same-system запрос снова идёт
  через `BL` (~0.2 s TTFT), а не через root-checkpoint (~0.06 s). Можно пере-пинить root
  после `BL` отдельным шагом.
- DFlash-2 drafter ring в снапшот не входит (проверяется target-ом, качество не страдает;
  для DFlash+base отдельный тест не делался). Phase 1 проверена на MTP4/q8_0 XeBit3 TP2.
- Phase 2 (NVMe AEB1, #761) не начата: снапшоты RAM-only, рестарт движка = cold.
- Дефолт прода не менялся; включение в проде — решение PO (`system_cache_bases: 2..4`,
  бюджет 1536 МиБ).
