# #356 — независимое ревью и проверка PR #89 (`perf/memory-headroom-355`, SHA `6a73441`)

Дата: 2026-12-16 UTC. Роль: независимый ревьюер/мержер (не автор PR #89). Issue: `eSlider/2dph#356` / `#355`.

## Вердикт

**Код-ревью: PASS. Независимые тесты: PASS. Память/латентность на изолированном стенде: PASS.**
**MERGE НЕ ВЫПОЛНЕН (заблокирован CI-гейтом):** GitHub Actions run `49898369756` на PR #89 красный **только** в job `OCR (tesseract fixture)` — `docker.io/jitesoft/tesseract-ocr:latest` не скачивается на GitHub runner с Docker Hub `429 Too Many Requests` / auth error (3 попытки: 20:33, 20:45, 20:47 UTC). `Test`, `Guard (paths, pycache)`, `Secret scan (gitleaks)` — зелёные. Это внешний rate-limit Docker Hub, не связанный с diff.

По инструкции «если CI красный — не мержить, зафиксировать»: PR #89 оставлен OPEN, merge SHA нет, Gitea `main` не синхронизировался этим ревью; на момент окончания follow-up `main` ушёл вперёд внешним PR #90 (`c288845ddfe477e2061d3596409df3a49c483e3d`, GitHub/Gitea синхронизированы другом сессией), локальный `/root/projects/2dph` clean на `c288845`, прод перезапущен внешним деплоем (не этим ревью). Подробности — раздел 6.

## 1. Код-ревью diff `8da53c2..6a73441` (6 файлов, +241/−57)

| Область | Проверка | Итог |
|---|---|---|
| `internal/brain/model.go` `loadMatrix` | Потоковое декодирование safetensors F32 чанками `1<<20`; проверены seek к `data_offsets`, проверка `size == vocab*dim*4`, границы чанков (все кратны 4), `io.ReadFull` (обрезанный файл => ошибка), пустая матрица, побитовое сравнение с исходными `float32`. Временный независимый тест на 6 размерах (включая ровно на границе чанка и >1 чанка) + truncated case — PASS. | OK |
| `internal/brain/ann/ann.go` `readSnapshot` | Убран `make(map[string]int, 1<<20)`; поведение загрузки/валидации snapshot не менялось; память ANN snapshot падает с ~63.6 MB до ~4.5 MB (pprof автора, подтверждено профилем/кодом). | OK |
| `internal/brain/ann/ann.go` `search` | Bounded top-k heap `O(k)`: корень — худший кандидат (`Less`: меньше sim, при равенстве больший ID), замена через `heap.Fix`, финальная сортировка `sim desc, id asc`. `eligible >= k` эквивалентно старому `len(out) >= k` для escalation при `pred != nil`; unfiltered `NProbe` не изменён; tombstones/pred сохранены. Независимый differential-тест против наивного full-sort на 20 random-корпусах × 40 запросов (куча ties, tombstones, filter `facts`) — побитовое совпадение ID/Score/порядка. | OK |
| `compose.yaml` | `x-env: &env` вынесен наверх; `<<: *env` в `brain` + `GOMEMLIMIT: "800MiB"`. `docker compose config -q` OK; сравнение JSON config старого/нового: список сервисов идентичен, единственное изменение environment — `GOMEMLIMIT=800MiB` **только** у `brain`; `index`/`index-sync`/остальные без изменений. Секретов/хостовых путей не добавлено. | OK |
| Тесты | Добавлены `internal/brain/ann/ann_topk_test.go` (`TestSearchTopKHeapOrderAndTies`: ties k=2 и k>корпуса) и `internal/brain/model_matrix_test.go` (`TestLoadMatrixMultiChunk`: 1.12 MB > 1 MiB чанк, границы 262143/262144/262145). Оба проходят. | OK |
| `PERF.md` | Профиль/таблица/тюнинг соответствуют измерениям. **Некритичное замечание:** в таблице заголовок `Peak anon (GiB)`, но baseline указан `1.81/1.82` (фактически 1813/1826 MiB = 1.77/1.78 GiB); fixed 1401 MiB = 1.37 GiB указан верно. Рекомендуется поправить единицы отдельным follow-up. | minor, non-blocking |
| Контракт/БД/Python/секреты/PII | Diff не меняет API-контракт, схему/БД, не добавляет Python, секреты/PII; тестовые данные синтетические (`TestLoadMatrixMultiChunk`, `ann_topk_test`). | OK |

## 2. Тесты и сборки

| Проверка | Результат |
|---|---|
| `go test -race -count=1 ./internal/brain/ann/` | PASS (23.7s, включая `TestSearchTopKHeapOrderAndTies`, recall/recalibration/tombstone/filter тесты) |
| `go test -race -count=1 -tags cgo,system_ladybug ./internal/brain/` | PASS (156.9s) |
| `go vet` (`./internal/brain/ann/` и `-tags cgo,system_ladybug ./internal/brain/ ./internal/brain/ann/`) | clean |
| Временные независимые тесты (streaming matrix + ANN differential), затем удалены | PASS |
| `docker build --target api` из worktree `6a73441` (`review-2dph-356-pr89`) | PASS (RC=0, слои cached, образ sha256:9b31bcb7…; содержимое соответствует коммиту) |
| GitHub Actions run `49898369756` | `Test`: **success** (go vet/test, Zig CGO builds, brain write-path tests, recall/bench gates); `Guard`: **success**; `Secret scan`: **success**; `OCR (tesseract fixture)`: **failure** ×3 — Docker Hub `429 Too Many Requests` при pull `jitesoft/tesseract-ocr:latest` (attempt 1 auth/rate, attempts 2–3 429), внешняя инфраструктура. Остальные jobs skipped (не release/schedule). |

## 3. Независимый стенд: память и латентность

Изоляция: копия прод-БД только в `/tmp/opencode/review-2dph-356/stand/var` (`kb.lbug` sha256 `b5524f65…961e`, `vector.ann` `c4c2697e…4e1d` — совпали с продом до/после теста, single-writer на копии, порт 18630/pprof 18631, `--memory 2g`, `--network host`, контейнер `review-2dph-356-stand` удалён после прогонов). Модель `/root/projects/2dph/var/hf` и `/root/.config/brain` монтировались `:ro`; прод `2dph-brain-1`, `/root/projects/2dph`, `/etc`, `dist`, БД не изменялись. Go-харнесс: тот же протокол 8w/32w × 30s (search/get/evidence/resolve/stats), 0 HTTP-ошибок.

| Конфиг | Peak anon 8w / 32w (MiB) | Peak cgroup current/peak (MiB) | 8w p50/p95/p99 (ms) | 32w p50/p95/p99 (ms) | 32w RPS | Ошибки |
|---|---|---|---|---|---|---|
| baseline (прод-образ `42a4d48330ca`) | 1815.3 / 1825.5 | 2047.9 / 2048 | 76.9 / 125.0 / 139.1 | 234.4 / 313.2 / 343.6 | 136.2 | 0 |
| fixed (`6a73441`), без `GOMEMLIMIT` | 1637.6 / 1645.9 | 2047.9 / 2048 | 73.1 / 112.7 / 120.5 | 239.1 / 308.4 / 332.6 | 132.9 | 0 |
| fixed + `GOMEMLIMIT=800MiB` (как в compose) | **1400.3 / 1405.7** | 1531.4 / 1537.6 | 72.6 / 113.9 / 122.0 | 236.8 / 322.0 / 352.0 | 134.2 | 0 |

Итоги:
- Подтверждено: **~1.37 GiB anon** (1400–1406 MiB) с `GOMEMLIMIT=800MiB` вместо ~1.78 GiB (1815–1826 MiB) baseline — снижение ~415–420 MiB (~23%). `HeapSys` 791 MB, 32w `TotalAlloc` 1.48 GB; cgroup peak упал с 2048 до ~1538 MiB.
- Латентность значимо не деградировала: 8w p50/p95/p99 72.6/113.9/122.0 vs baseline 76.9/125.0/139.1 (лучше); 32w 236.8/322.0/352.0 vs 234.4/313.2/343.6 (p50 +1.0%, p95 +2.8%, p99 +2.4%, в пределах шума/нагрузки хоста), 0 ошибок, без рестартов/OOM.
- **Неизменность результатов:** 48 ответов (stats, 10 запросов × 4 варианта: default/root=info/root=facts/as_of+sort=date, 5 get, evidence, resolve) baseline vs fixed+800 — **SHA-256 манифесты идентичны, ответы byte-for-byte совпали**. `/stats` на обоих: ANN `loaded:true`, `len:1416`, contract 1.1, schema 1.1, graph_version `6e29af6b8a47884f`, total 1416.

## 4. Merge / Gitea sync / прод

- GitHub PR #89: оставлен **OPEN** (head `6a73441`), merge не выполнялся из-за красного CI (OCR, Docker Hub 429). Merge SHA: **нет**.
- На момент основного ревью GitHub/Gitea `main` = `8da53c2…`; после follow-up (раздел 6) `main` = `c288845…` (внешний merge PR #90), синхронизация Gitea выполнена не этим ревью. Локальный `/root/projects/2dph`: clean, HEAD `c288845`.
- Прод `2dph-brain-1` после follow-up: running, **healthy**, restarts 0, OOMKilled=false, образ `sha256:4b5cc95b…`, started 20:55:34Z (внешний деплой PR #90, не этим ревью); `/stats`: contract 1.1, total 1416 (facts 15, info 1401), ANN loaded 1416.
- Rollback не требовался.

## 5. Следующие шаги

1. Перезапустить только упавший OCR job, когда Docker Hub перестанет отдавать 429 на shared GitHub runners: `gh run rerun 49898369756 -R eSlider/2dph --failed`; проверить, что `Tests` зелёный. Либо PO явно принимает infra-only красный (код-часть PR зелёная).
2. После зелёного CI: `gh pr merge 89 -R eSlider/2dph --merge --delete-branch=false`; зафиксировать merge SHA; `git push origin <merge-sha>:refs/heads/main`; проверить `git ls-remote` GitHub/Gitea; fast-forward локальный `/root/projects/2dph` на новый `main`; обновить `#355`.
3. Некритичный follow-up: поправить единицы в `PERF.md` (baseline ~1.77 GiB / 1813 MiB, не 1.81 GiB).
4. Опционально: ограничить `make(candHeap, 0, k)` при будущем публичном росте `k` (сейчас `n` ограничен API 1..100 и `CandidateCap=2048`, так что не блокер).

## 6. Follow-up: ретраи CI (2026-12-16 20:49–20:58 UTC)

- Проверен статус: run `49898369756` (`https://github.com/eSlider/2dph/actions/runs/49898369756`), attempt 3 — failure; `Test`/`Guard`/`Secret scan` success, `OCR (tesseract fixture)` failure.
- Локально `docker manifest inspect jitesoft/tesseract-ocr:latest` — **RC=0** (образ публичный/доступен, дело в Docker Hub auth/rate-limit на GitHub runners).
- Ретраи `gh run rerun 49898369756 -R eSlider/2dph --failed`:
  - **attempt 4** — 20:49:39 UTC: `429 Too Many Requests` (`auth.docker.io/token`), job `153789457675`, failure;
  - **attempt 5** — 20:52:42 UTC: `429 Too Many Requests`, failure;
  - **attempt 6** — 20:56:11 UTC: `authentication required - incorrect username or password` (Docker Hub pull), job `153794169807`, failure.
- Итог: run `49898369756` — `status=completed`, `conclusion=failure`, `run_attempt=6`, `updated_at=20:56:13Z`; OCR стабильно не скачивает образ из-за внешнего Docker Hub; workflow/код PR не менялись. **Merge не выполнялся** (гейт «красный CI — не мержить»), PR #89 OPEN.
- Внешние изменения во время follow-up (не этим ревью): PR #90 (`fix/relevance-gate#354`) смержен 20:51:01Z в `c288845ddfe477e2061d3596409df3a49c483e3d`; GitHub `main` = Gitea `origin/main` = `c288845ddfe477e2061d3596409df3a49c483e3d`; локальный `/root/projects/2dph` clean на `c288845`; прод `2dph-brain-1` перезапущен 20:55:34Z на образе `sha256:4b5cc95b…` — running/healthy, restarts 0, OOM false, contract 1.1, total 1416, ANN loaded 1416.
- PR #89 `mergeable` на момент проверки `UNKNOWN` (база ушла вперёд после PR #90); при возобновлении merge понадобится актуальный GitHub main и проверка mergeability/CI на новой базе. Issues `#355`/`#356` оставлены OPEN до решения PO/зелёного CI.
