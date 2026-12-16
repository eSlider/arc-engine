# AGENTS.md — arc-engine

`arc-engine` — собственный C++20 / SYCL (Xe2, AOT G21) движок инференса для
2× Intel Arc B580 (12 GB) + card3 под Qwen4 vision. Продукт-обвязка —
`arc-engine-serve` в `/root/projects/e2b-tiler` (OpenAI API `:8092`, hybrid
RAG с `2dph`), отдельный репозиторий. Этот репо — движок, ядра, serve-протокол,
Docker/релизы, исследования и отчёты.

## Инварианты

- **Только Go для инструментов/скриптов/тестов; Python запрещён** (исключения
  только в inference-контуре e2b-tiler, не расширять). Движок — C++20/SYCL,
  но новые research/bench/ops-утилиты — Go (`go run`/бинарь) по лестнице
  `go-research`: reuse → локальная либа → GitHub → минимальный Go + скилл.
- **Прод-дефолты не менять без PO/владельца.** Любой эксперимент — opt-in флаг
  или отдельная ветка; прод-бинарь/юнит/`/etc`/`dist` не трогать без явного
  решения, бэкапа и rollback.
- **GPU-окно — только через `arc-window.sh`:** владелец `gpu.lock`, сам
  останавливает/возвращает прод. Нельзя обходить lock, убивать чужие окна,
  `pkill -f`. После окна прод обязан быть `active`, `/health ok`,
  `vision:true`, `restarts:0`.
- **Rollback обязателен:** ветка/коммит до изменений, тег/backup-ветка в
  `git.produktor.io`; для прод-выката — бэкап бинаря/конфига/БД, команды
  отката в отчёте. Один прод-выкат за раз (сериализовать).
- **Git:** только явные пути (`git add <paths>`), Conventional Commits,
  feature-ветка/worktree от `origin/main`, PR → review → merge, main не
  ломать. `arc-engine` зеркалируется в GitHub `eSlider/arc-engine`: после merge
  в `main` синхронизировать `main` на `gh` remote. Секреты/PII не коммитить и
  не логировать. Не менять `e2b-tiler`/`2dph` из этого репо; связь с ними —
  только через версионированный HTTP API.
- **Evidence-first / честные замеры:** 3-run медианы, p50/p95, primary логи;
  bit-exact greedy `TOKENS` parity для оптимизаций; spill-gate 0 новых;
  AOT G21 + `scripts/verify-aot.sh`; отрицательный результат тоже фиксируется
  в отчёте/issue с числами (не прятать).
- **Не путать модели/карты:** card0/1 — TP=2 текст (262K q8_0 MTP4, XeBit3),
  card3 — vision (`mmproj-F16`); `network_mode`/docker-стек `e2b-tiler` —
  отдельный контур.

## Карта репозитория

| путь | что |
|---|---|
| `b70-engine/` | движок, CLI `b70_engine`, `qwen4_graph.hpp`, DFlash2/MTP |
| `shared/` | SYCL/Xe2 ядра, GGUF/IQ, GDN/QSA/checkpoint, VMM KV |
| `scripts/` | `build.sh` (AOT G21; `--spirv` dev-only), `verify-aot.sh`, `package-release.sh`, `docker-*.sh`, `install-run.sh` |
| `tools/` | `spill-gate/`, `zebin-extract/` и др. Go/C++ утилиты |
| `docker/` | `Dockerfile`, `llama-*.Dockerfile`, `xmx-test.Dockerfile`, `gateway.Dockerfile` |
| `Dockerfile`, `docker-compose.yml` | runtime image (`ubuntu:26.04` + AOT бинарь), consumer compose |
| `docs/` | `benches.md`, `ctx-memory.md`, `gdn-fusion.md`, `device-isa-audit.md`, `xe-serve-*.md`, `patches/` |
| `docs/reports/` | отчёты сессий, feasibility/negative-исследования |
| `build/b70_engine` | текущий собранный бинарь (в проде используется этот путь) |
| `.github/workflows/` | `ci.yml`, `release.yml`, `docker-publish.yml`; Gitea-копия `.gitea/` |

**Прод-контур (снаружи репо):**
- `/root/projects/e2b-tiler/dist/arc-engine-serve` — сервер `:8092` (systemd
  `arc-engine.service`), конфиг `/root/projects/e2b-tiler/etc/arcserve/arcserve.yml`.
- `/root/projects/arc-engine/build/b70_engine` — движок (модель
  `/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3`, PLE, vision
  `/mnt/2TB/projects/models/qwen4-35b-a3b/mmproj-F16.gguf --vision-card card3`).
- Prefix/base cache: RAM snapshots + NVMe AEB1 `/mnt/2TB/xe-serve/prefix-cache`
  (quota 4 GiB, TTL 168h, 0700/0600); при смене формата — инвалидация/бэкап.
- Гибридный RAG: `arcserve` → `2dph` HTTP API (`:8630`), никакого прямого
  доступа к `.lbug`; `2dph` — отдельный сервис/репо, сейчас в `eSlider/2dph`.

## Как работать с репо

1. **Ветка/worktree от `origin/main`**, не в основном дереве (если оно занято):
   ```bash
   git -C /root/projects/arc-engine fetch origin
   git -C /root/projects/arc-engine worktree add -B <type>/<subject> /tmp/opencode/wt-arc-<n> origin/main
   ```
   Большие временные worktree после завершения удалять (`git worktree remove`),
   ветки/коммиты остаются в репо/remote; отчёты — в `docs/reports/` и/или
   `/tmp/opencode/*.md` до финального коммита.
2. **Сборка/проверки:**
   - AOT G21: `scripts/build.sh` → `build/b70_engine`; проверка
     `scripts/verify-aot.sh build/b70_engine`; spill-gate (`B70_SPILL_GATE=fail`).
   - CPU/static: тесты из `shared/`/CI (`ci.yml`), shell syntax, `git diff --check`.
   - `--spirv` — только dev JIT, не релиз.
   - Для серверных/Go-изменений — в `e2b-tiler`: `go test -race`, `go vet`,
     `CGO_ENABLED=1 go build -tags onnx ./...`, `make check`.
3. **GPU-замеры:**
   ```bash
   /root/projects/e2b-tiler/bin/arc-window.sh --tag <tag> -- <script/bench>
   ```
   Внутри окна — только твой процесс; после — проверить прод (`curl :8092/health`,
   `systemctl is-active arc-engine`, `restarts:0`, `vision:true`).
4. **Коммит/PR/синк:** Conventional Commits; push ветки в `origin`
   (`git.produktor.io/vado/arc-engine`); PR (GitHub/Gitea по принятому
   процессу) → review → merge через GitHub merge commit (не force/squash);
   после merge синхронизировать `main` в GitHub `eSlider/arc-engine` и
   локальный `main`; rollback — базовый commit/тег/revert.
5. **Прод-выкат** (если явно поручено): бэкап `build/b70_engine` и конфига
   serve → сборка AOT из чистого commit → один рестарт под `gpu.lock` →
   `/health` (`ok`, `vision:true`, `ctx`, `mtp`, `restarts:0`) → короткий
   smoke → отчёт с sha256/revision и командами отката. Не трогать
   `docpipe.db`, `/etc`, юнит, `2dph`-БД.

## Как делать рисерч

Методика (подробнее — `.opencode/skills/arc-engine-research/SKILL.md`):

1. **Сначала факты:** прочитать `README.md`, `CONTRIBUTING.md`, `docs/`,
   текущие ветки/PR/issues; проверить, не решено ли уже (negative/closed тоже
   смотреть). Не переизобретать рутину: использовать существующие Go-тулы,
   `bin/arc-window.sh`, `scripts/`, `tools/`.
2. **Внешний скан (по запросу/циклу):** GitHub/статьи/соседние проекты,
   сравнить с нашим железом (B580/Xe2/SYCL/XeBit3), отделить переносимое от
   CUDA/Metal/A100-специфики; кандидаты заводить отдельными issues с гейтами.
3. **Гипотеза → минимальный замер → гейт:** 3-run медианы decode/prefill/TTFT,
   p50/p95, VRAM/RSS/cgroup, bit-exact greedy `TOKENS` parity, spill-gate 0,
   AOT G21; для long-context — retrieval/two-hop/confabulation тесты.
4. **Критерий принятия:** дефолт меняется только при доказанном выигрыше
   (напр. ≥5% end-to-end) и зелёном паритете/качестве; иначе opt-in флаг или
   negative-отчёт с числами. Не менять прод-дефолты/юнит/`/etc` без PO.
5. **Фиксация:** отчёт в `docs/reports/YYYY-MM-DD-*.md` (и `/tmp/opencode` до
   коммита), комментарий в issue/PR с веткой, SHA, тестами, rollback и
   остатком; кандидаты — в backlog (epic #551 для e2b/arc-engine задач).
6. **Безопасность:** не светить секреты/PII/токены; не коммитить модели,
   `.gguf`, `.lbug`, большие бинари; артефакты замеров — только
   metadata/агрегаты.

## Проверенные факты/решения (2026-12)

- Прод-профиль: XeBit3 + 262K q8_0 + MTP4 + vision card3; 262K q8_0 =
  **21.99 GiB** на 2×B580.
- **393K + vision:** `long`-профиль + `B70_IDX_POOL_FP8=0` (fp8=1 vision не
  поддерживает).
- **512K:** предпочтительно `q4v` (−1.33 GiB, −4.9% decode); **1M exact q8 +
  vision** через cold slab невозможен по VRAM/RAM/card3/NVMe; варианты —
  `q4v`/`q4_0` + card3/host slab, MoE offload или RAG/2dph. Измерения и
  выводы: `docs/reports/2026-12-16/tiered-qsa-slab-1m-784.md`.
- Prefix/base cache: RAM snapshots (~0.2 s TTFT vs 3.9 s cold), NVMe AEB1
  (~0.63 s restart TTFT vs 5.98 s cold); формат AEB1 — только чтение/свой
  контейнер, не ломать старые снапшоты.
- Гибридный контур: `2dph` contract 1.1 (provenance/evidence/status/graph_version,
  `/evidence`, `/resolve`), `arcserve` режимы `normal|rag` (alias `*-rag`,
  `X-ArcServe-Mode`), relevance gate обязателен (иначе ложный `verified` на
  несвязанных вопросах); evidence-first: ≥2 независимых источника или
  `(not confirmed)`.
- Прод-состояние/сессионные отчёты — `docs/reports/2026-12-16/session.md`.

## Полезные ссылки

- `CONTRIBUTING.md` — сборка/CI/релизы/Docker.
- `README.md` — форматы, быстрый старт, измеренные цифры.
- `docs/benches.md`, `docs/ctx-memory.md`, `docs/device-isa-audit.md`.
- `docs/reports/2026-12-16/session.md` — сводка работ сессии и ссылки на отчёты.
- `.opencode/skills/arc-engine-repo/SKILL.md` — чеклист работы с репо/продом.
- `.opencode/skills/arc-engine-research/SKILL.md` — методика исследований.
