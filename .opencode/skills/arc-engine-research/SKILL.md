---
name: arc-engine-research
description: Research and experiment method for arc-engine — Go-first tooling, external scans, hypothesis/bench/gates, exact parity, spill/AOT gates, 3-run medians, negative results, GPU windows and session reports.
---

# arc-engine-research — как делать рисерч

## Принцип
**Go-first, reuse-first, measure-first.** Никаких Python-скриптов и
one-off bash для данных: Go-инструмент (или существующий tool), затем скилл.
Каждая гипотеза проверяется на реальном железе (2×B580, card3 vision) с
честными числами и rollback; отрицательный результат — тоже результат.

## Лейка инструментов (go-research)
1. Существующий Go-тул/скилл в репо или `~/.config/opencode/skill/` → брать его.
2. Локальная библиотека/пакет в репо → импортировать.
3. Каноническая библиотека на GitHub → `go get`, не копировать код.
4. Только потом — минимальный свой Go-код; сразу оформить как переиспользуемый
   инструмент (в репо/скилле, с тестами и документацией).

## Процесс исследования
1. **Факты и контекст:** `README.md`, `CONTRIBUTING.md`, `docs/*`, ветки/PR/
   issues (включая закрытые negative), текущие прод-профили/бэкапы. Не
   переизобретать уже измеренное.
2. **Внешний скан:** сравнить с `GBMilady/qwen4-hyperopt`, `SergiioB/xe-serve`,
   `llama.cpp` и др.; выделить переносимое на Xe2/SYCL/XeBit3, отбросить
   CUDA/Metal/A100-специфику. Кандидаты — отдельные issues с acceptance-гейтами
   (epic #551 в `vad/e2b-tiler`).
3. **Гипотеза → минимальный спайк/микробенч:** сначала измерить узкое место
   (Gate 0: PCIe/H2D, VRAM/RAM, NVMe, launch overhead), потом строить прототип.
   Если спайк показывает, что идея не проходит по бюджету/латентности —
   остановиться и зафиксировать числа (не тратить недели на полный прототип).
4. **Гейты перед принятием:**
   - **Parity:** greedy `TOKENS` бит-в-бит как у baseline на фикстурах;
     для sampled — отдельные тесты/статистика.
   - **Spill-gate:** 0 новых spill на AOT `.ze_info` (`B70_SPILL_GATE=fail`).
   - **AOT:** `scripts/build.sh` + `scripts/verify-aot.sh`; `--spirv` только dev.
   - **Замеры:** 3-run медианы decode/prefill/TTFT, p50/p95, VRAM/RSS/cgroup;
     не использовать repeat-prompt пики как claims; фиксировать контекст,
     kv-тип, MTP/DFlash, карты, температуру/условия.
   - **Long-context:** retrieval/two-hop/decoy/confabulation проверки; не
     путать стеганое состояние (tiled/stitched) с честным 1M.
   - **Принятие:** дефолт меняется только при доказанном выигрыше (напр.
     ≥5% end-to-end) и зелёном качестве; иначе opt-in флаг/negative отчёт.
5. **GPU-окно:** только `arc-window.sh --tag <tag> -- <script>`; прод после
   окна — `active`, `/health ok`, `vision:true`, `restarts:0`. Не оставлять
   фоновые процессы/сборки/мониторы; чистить временные worktree.
6. **Артефакты:** отчёт `docs/reports/YYYY-MM-DD-<topic>.md` (числа, команды,
   ветка/commit, rollback, остаток), комментарий в issue/PR; обновить
   `docs/benches.md`/`AGENTS.md` при изменении фактов/дефолтов.
7. **Git:** ветка от `origin/main`, явные пути, Conventional Commits, push в
   `git.produktor.io/vado/arc-engine`, PR на review, merge через GitHub,
   синк `main` в `eSlider/arc-engine`; ничего не мержить/не деплоить без
   решения PO/владельца.

## Текущие ориентиры (2026-12-16)
- Прод: Qwen4-35B-A3B XeBit3, 2×B580, 262K q8_0, MTP4, vision card3.
- 262K q8_0 = 21.99 GiB; 393K q8 MTP0 = 21.80 GiB (с vision нужно
  `B70_IDX_POOL_FP8=0`); 512K предпочтительно `q4v`; 1M exact q8 + vision
  недостижим через cold slab (см. `docs/reports/2026-12-16/tiered-qsa-slab-1m-784.md`).
- Prefix/base cache: RAM snapshots + NVMe AEB1 (4 GiB, 168h TTL, 0700/0600).
- Гибридный RAG: evidence-first (≥2 независимых источника или
  `(not confirmed)`), relevance gate обязателен против ложного `verified`.
- Проверенные направления/отрицательные: bit-plane LM head (#777), fused QSA
  indexer+top-k (#778), long-context golden (#779), slab (#783/#784, PR #134).

## Ссылки
- `AGENTS.md`, `.opencode/skills/arc-engine-repo/SKILL.md`
- `CONTRIBUTING.md`, `docs/benches.md`, `docs/ctx-memory.md`
- `docs/reports/2026-12-16/session.md`
