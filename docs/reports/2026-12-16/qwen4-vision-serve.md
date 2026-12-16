# Qwen4 vision: `arc-engine-serve` (`internal/arcserve`)

**Ветка:** `feat/qwen4-vision-serve` (worktree `/tmp/opencode/wt-vision-serve`)
**Коммит:** `e2b0062c` — `feat(arcserve): accept image_url and feed Qwen4 vision via I protocol`
**PR:** https://git.produktor.io/vad/e2b-tiler/pulls/709 (merged в `release/2.1`)
**Merge sha:** `37720423d27fa054173b41b97be5bebe8c6e4db5`
**CI:** build/vet/race/docs + e2e — success.

## Что изменено

| файл | изменения |
|---|---|
| `internal/arcserve/config.go` | `Serve.VisionPath string mapstructure:"vision_path"` (default `""`), doc-тег; флаг `--serve-vision-path`. |
| `internal/arcserve/engine.go` | `engineArgs`: `--vision <path>` если `vision_path` непустой. Старт: разбор `@@CAP k=v ...` до `@@READY`, merge `vision=1` / `json_schema=1` в `Ready`. `Supervisor.chat`: `prepareImages` до очереди/слота, отказ image+constrained mask. `session.complete`: vision проверяет `ready.Vision`, резолвит `<|vision_start|>/<|image_pad|>/<|vision_end|>` (vocab → E special → Qwen4 id 248053/248054/248056), на image-сегменте регистрирует `I`, вставляет `vision_start + first_id..first_id+rows-1 + vision_end`; vision-запрос всегда с `R`, без prefix/checkpoint/preemption; после ответа инвалидирует tracked/kv; активная E32-маска снимается `R` + `J reset`. |
| `internal/arcserve/vision.go` (new) | `ContentPart`, `ImageData`, `ErrNoVision`; `decodeImageURL` / `decodeImageURLWithLimits`: base64 data URL PNG/JPEG через stdlib `image/png`, `image/jpeg`, лимиты 32 MiB / 16 MP, packed RGB (alpha drop как Pillow `.convert("RGB")`), без http/file. `prepareImages` — декод до слота, кеш по URL, копия сообщений. `registerPicture`: temp `arcserve-img-*.rgb` 0600, `I <key> <w> <h> <path>` (монотонный key `0..2^30-2`), разбор `@@IMG`, удаление файла в defer, `@@ERR no_vision` / `bad_request I` → `requestError` (400, сессия не перезапускается). `resolveVisionToken`. |
| `internal/arcserve/protocol.go` | `LineCap` (`@@CAP`, map `key=value`, терпим к мусору), `LineImg` (`@@IMG <key> <rows> <first_id> <seconds>[ cached]`, `Picture`), `Ready.Vision`. |
| `internal/arcserve/chat.go` | `ChatMessage.Parts []ContentPart`, `Segment.ImageURL/Image`; `chatSegmentsWith` рендерит `system/user/tool/assistant` content parts в порядке parts; image-часть → `<|vision_start|><|image_pad|><|vision_end|>`. Текстовый путь без картинок байт-в-байт прежний. |
| `internal/arcserve/server.go` | `chatContent` парсит `image_url` (object `{"url":...}` или строка), сохраняет порядок частей при наличии картинки; preflight в `handleChat`: нет vision → 400, декод/лимиты → 400 (и для stream до открытия SSE); `constrainedPlan` при картинке → XML fallback (warning, без `J`); `/health` engine `vision` bool; лимит тела запроса 64 MiB под data URL 32 MiB. |
| `internal/arcserve/testdata/fakeengine/main.go` | `@@CAP ... vision=1` (env `ARCSERVE_FAKE_VISION=1`), vocab добавляет `<|vision_start|>` / `<|vision_end|>` / `<|image_pad|>`; `I` проверяет `0600`, размер `w*h*3`, отдаёт `@@IMG`, пишет `IMGDATA` в лог; `F` проверяет непрерывность зарегистрированных picture-ranges; `ARCSERVE_FAKE_I_ERROR=no_vision`; `ARCSERVE_FAKE_VISION_ROWS`. |
| tests | Новый `internal/arcserve/vision_test.go`: `@@CAP`/`@@IMG` парс, PNG/JPEG decode + alpha/limits/errors, рендер parts, `--vision` argv, PNG/JPEG e2e stream/non-stream, RGB bytes/0600/temp cleanup/key stability/F tokens `vision_start + picture ids + vision_end` без `image_pad`, несколько картинок, no vision (cap=0 и `@@ERR no_vision`) + stream 400 + follow-up text, битые image 400, E32 fallback без `J` и снятие активной маски через `J reset`. Обновлены старые тесты, ожидавшие «картинки игнорируются» (`TestChatContentParts`, `TestChatRequestToolResultMediaTag`). |
| docs/config | `docs/arc-engine-serve.md`: таблица `serve.vision_path` + раздел Vision; `etc/arcserve/arcserve.yml`: `vision_path: ""` с комментарием. |

## Протокол image_url → I → picture-ids → F

1. HTTP OpenAI content-массив: `text` + `image_url` (base64 `data:image/png;base64,...` / `data:image/jpeg;base64,...`) в порядке.
2. Сервер декодирует картинку до слота, проверяет лимиты, кладёт RGB в packed bytes.
3. `complete` кодирует сегменты: текст через `E`/`E0`, для image-сегмента пишет RGB в temp 0600, шлёт `I <key> <width> <height> <file>`, читает `@@IMG <key> <rows> <first_id> <seconds>[ cached]`, удаляет temp.
4. В массив токенов промпта вместо `<|image_pad|>` вставляется `first_id .. first_id+rows-1`; вокруг — реальные спецтокены `<|vision_start|>` / `<|vision_end|>`. Промпт начинается с `R`; `F` отправляет ids как обычно (`F id id ...`), затем `G`.
5. `no_vision` / отсутствие `@@CAP vision=1` / битый data URL / лимиты → HTTP 400 `invalid_request_error`, без 500 и без рестарта движка.
6. E32: при картинке + `tools` constrained JSON не включается (XML fallback, warning); если маска была активна с прошлого запроса, перед image-`F` уходит `R` + `J reset`.

## Проверка

- `make check` — build, vet, `go test -race ./...`, ONNX build + gate, `stack config check -etc etc`, docs canon — зелёно.
- `go vet ./...` — чисто.
- `go test -race -count=1 ./internal/arcserve/...` — зелёно.

## Что осталось / ограничения

- Реальный e2e с C++ `b70_engine` после merge vision-порта (`--vision <mmproj.gguf>`, `@@CAP vision=1`, `I`/`@@IMG`) и скоростные замеры DZH-скринов — отдельный шаг; здесь только fake-engine protocol tests.
- Vision-запросы первой версии не используют prefix-кэш/чекпойнты/preemption (всегда `R`) — осознанно, чтобы не смешивать синтетические picture-ids с re-tokenization/чекпойнтами.
- Поддерживаются только base64 data URL PNG/JPEG; http(s) URL и local file не поддерживаются; `detail` игнорируется (нативный размер, лимит 16 MP).
- Прод `dist/arc-engine-serve`, `/etc/arcserve/*`, systemd unit не выкатывались и не менялись (кроме репозиторного `etc/arcserve/arcserve.yml` с пустым дефолтом).
