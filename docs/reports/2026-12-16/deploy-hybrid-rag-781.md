# #781 — выкат arc-engine-serve с hybrid RAG normal↔rag + OpenCode alias

Статус: **выполнено**, прод active/healthy, один ручной рестарт сервиса.

## Конфиг / git

- Config PR: `vad/e2b-tiler#782` → merged в `release/2.1`.
- Merge SHA: `b7c4551da97cce24edff9c3b9d7df06f47514f25` (`Merge pull request 'ops(arcserve): enable hybrid RAG in prod with normal default (#781)' (#782)`).
- Commit конфига: `fa530380ddc5a7e613868dd81dad973a438d60fd`, ветка `ops/arcserve-hybrid-prod#781` (pushed в `git.produktor.io`, удалена после merge).
- Основное дерево `/root/projects/e2b-tiler` обновлено `git pull --ff-only` до `b7c4551d`; systemd читает его через `--etc etc`.
- Изменён только блок в `etc/arcserve/arcserve.yml`:
  `serve.hybrid.enabled: true`, `mode: normal`, `brain_url: http://127.0.0.1:8630`,
  `brain_token: ""`, `brain_timeout: 3s`, `timeout: 30s`, `max_loops: 2`,
  `max_repairs: 1`, `max_tokens: 2048`, `top_k: 5`. Остальные ключи/флаги/vision/cache не менялись.
- Проверки: `go run ./cmd/docpipe stack config check -etc etc` — `arcserve: ok` и остальные ok;
  `go test -race ./internal/arcserve ./internal/hybrid ./cmd/arc-engine-serve` — ok.

## Serve бинарь

- Собран из `b7c4551d` в отдельном worktree `/tmp/opencode/wt-781-build`:
  `CGO_ENABLED=1 go build -o /tmp/opencode/arc-engine-serve-781 ./cmd/arc-engine-serve`.
- Новый `dist/arc-engine-serve`:
  - sha256 `b21f1500dedc0f50599658f282c4875662080ad0a6fb10f2400b6ae56f686278`
  - md5 `15fe0b8f25e8a18295c78fd45ea77e4d`
  - `vcs.revision=b7c4551da97cce24edff9c3b9d7df06f47514f25`, `mod=v0.0.0-20261216151218-b7c4551da97c`, `vcs.modified=false`
- Старый serve до выката (`27b1b006`): sha256 `c91bf11da8d39c00e71ded328c23881a97cdc4863a3e3980ae0822f8745df0b9`, md5 `15b203269264c2de4d8cf19421ac244e`.
- Выкат под `flock /tmp/opencode/gpu.lock`: атомарная замена `dist/arc-engine-serve`, один `systemctl restart arc-engine` в `2026-12-16 15:12:53 UTC`; `/health` ok через ~18 c (`HEALTH_OK after 9x2s`).
- Движок `/root/projects/arc-engine/build/b70_engine`, юнит, `/etc`, `docpipe.db`, сервис/БД 2dph не менялись.

## Бэкапы (`TS=20261216T151223Z`)

- `/tmp/opencode/arc-engine-serve.bak-20261216T151223Z` — sha256 `c91bf11da8d39c00e71ded328c23881a97cdc4863a3e3980ae0822f8745df0b9`
- `/tmp/opencode/arcserve.yml.pre-hybrid.bak-20261216T151223Z` — sha256 `380ef3154d7cdbf8a0936cd3d9b1f2c1d9a19f20c63a154b06adc40879197eb9`
- `/tmp/opencode/opencode.jsonc.pre-hybrid.bak-20261216T151223Z` — sha256 `0f0d4dcd688c69db71cf35ac627617087a3d331553c8518853ff0a53f8eaf203`

## Прод-проверка

### Health / models / 2dph

- `/health`: `status:ok`, `vision:true`, `ctx:262144`, `kv:q8_0`, `mtp:4`, `tp:2`, `restarts:0`.
- `systemctl`: `active`, `NRestarts=0`, `ExecMainStartTimestamp=Wed 2026-12-16 15:12:53 UTC`.
- `/v1/models`: оба id с `context_length=262144` и `max_model_len=262144`:
  `qwen4-35b-a3b`, `qwen4-35b-a3b-rag`.
- 2dph `http://127.0.0.1:8630/health`: `{"status":"ok"}`;
  `/stats`: `contract_version=1.0`, `total=1416`, `by_root={facts:15, info:1401}`, `db=/data/var/kb.lbug`.
- Прод-БД 2dph до и после **не менялась**:
  - `/root/projects/2dph/var/kb.lbug`: mtime `2026-12-12 02:40:03.697715605 +0000`, size 22478848, sha256 `cfed282ffbd67a610151aa508b00df36d4248c843dc7df4ca7ddcedc009d8754`
  - `/root/projects/2dph/var/kb.lbug.wal`: mtime `2026-12-12 02:40:03.710785051 +0000`, size 152, sha256 `bcc446fceb9baa349a7c6413a55ac60f634b4dee6a6c8bbaf23cd653110db2dd`
- 2dph не деплоился; PR `eSlider/2dph#351` не мержился.

### Normal

- `POST /v1/chat/completions`, `model:"qwen4-35b-a3b"`, `Say OK.` → HTTP **200**, `OK.`, в JSON нет `evidence`/`hybrid`.
- Priority: `model:"qwen4-35b-a3b-rag"` + `-H 'X-ArcServe-Mode: normal'` → HTTP **200**, `OK.`, нет `evidence`/`hybrid` (заголовок нормализует режим с `-rag`).
- Невалидный `-H 'X-ArcServe-Mode: turbo'` → HTTP **400** `unsupported X-ArcServe-Mode "turbo": want normal or rag`.
- Счётчик `arc_serve_mode_requests_total{mode="normal"}` рос 1→3 на двух normal-запросах; invalid header не увеличил счётчик.
- Лог: `arcserve: completion ... "mode":"normal"`.

### RAG (псевдоним, заголовок, stream, evidence)

Запрос: `What is e2b-tiler?`, `max_tokens:256` (и 128 для stream / 64 для header-теста).

- `model:"qwen4-35b-a3b-rag"` → HTTP **200**; в ответе `evidence[]` (26 claims) и
  `hybrid={route:"grounded-llm", class:"unconfirmed", evidence_id:"chatcmpl-1797434022469168143", loops:2}`,
  `repairs=0`, citations=5, `model` в ответе базовый `qwen4-35b-a3b`.
  Ответ заканчивается `(not confirmed)` — ожидаемый fallback 2dph 1.0/single-source.
- `GET /v1/evidence/chatcmpl-1797434022469168143` → HTTP **200**, сохранены pack (26 claims), route/class/loops/trace (14 шагов).
- `-H 'X-ArcServe-Mode: rag'` + `model:"qwen4-35b-a3b"` → HTTP **200**, `evidence[]` 26, `hybrid` route `grounded-llm`, class `unconfirmed`, loops 2.
- Stream (`model:"qwen4-35b-a3b-rag"`, `stream:true`) → HTTP **200** SSE; финальный чанк содержит `finish_reason:"stop"`, `usage`, `evidence[]` (26) и `hybrid` с `evidence_id:"chatcmpl-1797434033092114044"`, `route:"grounded-llm"`, `class:"unconfirmed"`, `loops:2`.
  `GET /v1/evidence/chatcmpl-1797434033092114044` → HTTP **200**.
- Фактическое поведение hybrid на прод-2dph 1.0: pre-поиск `root=facts` по запросу не дал hits, сработал fallback на info; собрано 26 info-claims, route `grounded-llm`, post-класс `unconfirmed` (single-source / 1.0 без resolve), loops 2, repairs 0. Это ожидаемо для контракта 1.0 и зафиксировано как факт; полный 1.1 требует отдельного деплоя 2dph PR #351 (не делался).
- Метрики после тестов: `mode_requests_total{normal}=4`, `mode_requests_total{rag}=4`,
  `hybrid_requests_total=3`, `hybrid_route_total{grounded-llm}=3`,
  `hybrid_answer_class_total{unconfirmed}=3`, `hybrid_evidence_hits_total=78`,
  `hybrid_loops_total=6`, `hybrid_repairs_total=0`.
- Логи `arcserve: hybrid completion`: `mode=rag`, route/class/loops/repairs/evidence/seconds; PII/секретов и текста запросов/ответов нет.

### Tools / vision

- Vision WebP smoke (`lossless.webp` из `internal/arcserve/testdata/vision/` как data URL, `Say OK.`) → HTTP **200**, content `OK`, `evidence`/`hybrid` отсутствуют.
- Tools в RAG-режиме (`-H 'X-ArcServe-Mode: rag'`, `ping_tool`) → HTTP **200**, вернулся `tool_calls` (`finish:"tool_calls"`), `evidence`/`hybrid` отсутствуют; в логе `arcserve: hybrid bypass mode=rag tools=1 images=false tool_history=false`, обычный completion `mode=rag`. `hybrid_requests_total` при этом не рос (3).
- `mode_requests_total{normal}` вырос до 4 (vision по normal-пути), `mode_requests_total{rag}` до 4 (3 hybrid + 1 bypass).

## OpenCode

- В `~/.config/opencode/opencode.jsonc` в `provider["arc-engine"].models` добавлена модель `qwen4-35b-a3b-rag`:
  `name: "Qwen4 35B A3B (2dph RAG)"`, `tool_call:true`, `reasoning:true`, `interleaved:"reasoning_content"`,
  `options.reasoning_effort:"low"`, `limit:{context:262144, output:8192}`.
- Точечная вставка после `qwen4-35b-a3b`; остальные ключи/комментарии не тронуты.
- `jq empty ~/.config/opencode/opencode.jsonc` — валиден; проверено, что `qwen4-35b-a3b` остался `name:"opencode2"` и с прежними параметрами.
- Новый sha256 `395918aa4ac160df99cf5a0c9e8d4eadc8e6fe9ef629a0ef77b821c2a02dc97d`.
- OpenCode подхватит алиас после reload/restart клиента; активные сессии пользователя не перезапускались.

## Curl-примеры (прод)

```sh
A=http://127.0.0.1:8092
# normal (базовый алиас)
curl -sS -X POST $A/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8}'
# RAG псевдонимом модели
curl -sS -X POST $A/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-rag","messages":[{"role":"user","content":"What is e2b-tiler?"}],"max_tokens":256}'
# RAG заголовком
curl -sS -X POST $A/v1/chat/completions -H 'content-type: application/json' -H 'X-ArcServe-Mode: rag' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is e2b-tiler?"}],"max_tokens":64}'
# stream RAG
curl -sS -N -X POST $A/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-rag","stream":true,"messages":[{"role":"user","content":"What is e2b-tiler?"}],"max_tokens":128}'
# evidence по hybrid.evidence_id
curl -sS $A/v1/evidence/<evidence_id>
```

## Rollback

Вернуть оба файла из бэкапов и сделать один рестарт (конфиг вернётся к pre-hybrid, старый serve `27b1b006`):

```sh
cd /root/projects/e2b-tiler
cp -p /tmp/opencode/arc-engine-serve.bak-20261216T151223Z dist/.arc-engine-serve.rollback
mv -f dist/.arc-engine-serve.rollback dist/arc-engine-serve
cp -p /tmp/opencode/arcserve.yml.pre-hybrid.bak-20261216T151223Z etc/arcserve/arcserve.yml
systemctl restart arc-engine
# ждать /health status:ok (≤240 c)
curl -sS http://127.0.0.1:8092/health
```

OpenCode: вернуть `~/.config/opencode/opencode.jsonc` из
`/tmp/opencode/opencode.jsonc.pre-hybrid.bak-20261216T151223Z`, затем reload/restart OpenCode.
Альтернативно конфиг можно откатить revert-коммитом `fa530380` в `release/2.1` (но для немедленного отката прод-дерева достаточно cp из бэкапа).

## Осталось / риски

- Hybrid на 2dph 1.0 даёт класс `unconfirmed` (single-source/без `/resolve`/`/evidence` 1.1), ответы помечаются `(not confirmed)`; это ожидаемый fallback, не маскировалось.
- Полный 1.1 (resolve/evidence, два независимых источника) требует отдельного решения/деплоя 2dph PR #351 — не выполнялось.
- OpenCode alias появится в UI только после reload/restart клиента.
- Stream в hybrid MVP буферизуется целиком (не токен-стриминг), зафиксировано в docs.
