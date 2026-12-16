---
name: arc-engine-repo
description: How to work with the arc-engine repository on brainstation — build AOT G21, spill/AOT checks, Dockerfiles, GPU windows, git/PR/GitHub sync, prod deploy/rollback and health verification.
---

# arc-engine-repo — работа с репозиторием и продом

## Когда применять
Перед любой правкой, сборкой, GPU-замером, Docker-образом, PR или прод-выкатом
в `arc-engine` / `arc-engine-serve`.

## Быстрый чеклист

1. **Прочитать:** `AGENTS.md` (корень), `CONTRIBUTING.md`, релевантные
   `docs/*`; проверить ветки/PR/issues — не дублировать закрытое/negative.
2. **Ветка/worktree от `origin/main`:**
   ```bash
   git -C /root/projects/arc-engine fetch origin
   git -C /root/projects/arc-engine worktree add -B <type>/<subject> /tmp/opencode/wt-arc-<n> origin/main
   ```
   Основное дерево `/root/projects/arc-engine` не занимать без нужды.
3. **Сборка/проверки движка:**
   - `scripts/build.sh` — AOT G21 → `build/b70_engine`;
   - `scripts/verify-aot.sh build/b70_engine` — обязателен (никакого SPIR-V
     fallback в релизе; `--spirv` только dev);
   - spill-gate: `B70_SPILL_GATE=fail` на AOT `.ze_info`;
   - `git diff --check`, CPU-тесты/CI из `.github/workflows/ci.yml`.
4. **Go-обвязка (`/root/projects/e2b-tiler`):**
   `go test -race ./...`, `go vet ./...`, `go build ./...`,
   `CGO_ENABLED=1 go build -tags onnx ./...`, `make check`.
5. **GPU — только через окно:**
   ```bash
   /root/projects/e2b-tiler/bin/arc-window.sh --tag <tag> -- <script>
   ```
   `arc-window.sh` владеет `/tmp/opencode/gpu.lock`, сам останавливает и
   возвращает прод. Не обходить lock, не убивать чужие окна, не `pkill -f`.
   После окна проверить:
   `curl -s http://127.0.0.1:8092/health` (`status:ok`, `vision:true`,
   `restarts:0`), `systemctl is-active arc-engine`.
6. **Git/PR/синк:**
   - явные пути `git add <files>`, Conventional Commits;
   - push ветки в `origin` (`git.produktor.io/vado/arc-engine`);
   - PR → review → merge (GitHub merge commit, не force/squash);
   - после merge синхронизировать `main` на `gh`
     (`https://github.com/eSlider/arc-engine.git`) и локальный `main`;
   - rollback: базовый commit/тег/revert; ветки не удалять до принятия.
7. **Прод-выкат (только по явному решению PO):**
   - записать baseline: sha256 `build/b70_engine`, конфиг
     `/root/projects/e2b-tiler/etc/arcserve/arcserve.yml`, `/health`;
   - бэкап бинаря/конфига (+ БД, если меняется 2dph);
   - собрать AOT из чистого commit, один рестарт под `gpu.lock`;
   - проверить `/health` (ctx/vision/mtp/restarts), короткий smoke;
   - отчёт с sha256/revision/бэкапами/командами отката; вернуть прод healthy.
8. **Docker/релизы:**
   - `/Dockerfile` (runtime `ubuntu:26.04` + AOT бинарь), `docker/` —
     доп. образы (`llama-*.Dockerfile`, `xmx-test.Dockerfile`, `gateway.Dockerfile`);
   - `docker-compose.yml`, `scripts/docker-*.sh`;
   - CI/CD: `.github/workflows/{ci,release,docker-publish}.yml`; релиз только
     из `main` GitHub `eSlider/arc-engine`, Gitea-зеркало не публикует;
     Conventional Commits задают semver, `docs:/chore:/ci:` релиз не бампают.

## Прод-пути (снаружи репо)
- Движок: `/root/projects/arc-engine/build/b70_engine` (в проде этот файл).
- Сервер: `/root/projects/e2b-tiler/dist/arc-engine-serve` (`:8092`, systemd
  `arc-engine.service`), конфиг `/root/projects/e2b-tiler/etc/arcserve/arcserve.yml`.
- Модель: `/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit3`; PLE:
  `/mnt/2TB/xe-serve/Qwen4-35B-A3B-XeBit4/ngram_int8_row128.bin`; vision:
  `/mnt/2TB/projects/models/qwen4-35b-a3b/mmproj-F16.gguf --vision-card card3`.
- Prefix/base cache: `/mnt/2TB/xe-serve/prefix-cache` (AEB1, quota 4 GiB,
  TTL 168h, dir 0700/files 0600).
- Гибридный RAG: `arcserve` → `2dph` (`:8630`, контейнер `2dph-brain-1`,
  compose `/root/projects/2dph`), только HTTP API; `.lbug` напрямую не трогать.
- 2dph запуск/остановка: `docker compose -f /root/projects/2dph/compose.yaml
  start|stop brain`; следить за лимитом 2 GiB и памятью.

## Частые грабли
- Нельзя верить idle-скорости PCIe из sysfs — измерять H2D/D2H на pinned
  буферах; у card3→0/1 P2P всего ~963 MB/s (см.
  `docs/reports/2026-12-16/tiered-qsa-slab-1m-784.md`).
- `B70_IDX_POOL_FP8=1` несовместим с vision (`vision does not support ...`).
- Не оставлять после себя worktree-клоны и фоновые сборки/мониторы — чистить
  (`git worktree remove`, `rm` старых `/tmp/opencode/wt-*`).
- Секреты/токены (`~/.tea`, `~/.git-credentials`, `.env`) не коммитить и не
  печатать; отчёты — без PII.
- Если 2dph остановлен для разгрузки памяти, RAG-запросы недоступны; normal
  инференс на `:8092` работает.
