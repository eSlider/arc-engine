# #761 — Phase 2: NVMe/SSD tier персистентных system-баз (AEB1)

Epic: #551. Follow-up to #760 (Phase 1 RAM system bases). Реализовано и влито:
`vado/arc-engine` PR #133 (`1a5cc90`, merge `fcde494` в `main`),
`vad/e2b-tiler` PR #765 (`34ebc478`, merge `baa794fd` в `release/2.1`).
**GitHub-зеркало не пушилось.** Прод-дефолты не менялись: `serve.system_cache_nvme_dir` по
умолчанию пуст (tier off), `etc/arcserve/arcserve.yml` не тронут. RAM Phase 1 не изменена.

## Формат AEB1 (`shared/base_snapshot.hpp`)

- 512-байтный header (little-endian): magic `AEB1` (`0x31424541`), version 1, header_bytes 512,
  flags, SHA-256 `base_key` (токены+len+fingerprint), SHA-256 fingerprint движка
  (model/PLE/arch/ctx/kv/mode/cards/TP/MTP/spec/DFlash/cvec/vision path+card/vocab),
  `token_count`, `created_unix`, `payload_bytes`, CRC32C payload, CRC32C header (над 512 байтами
  с нулевым полем CRC), `inner_header_bytes=80`, встроенный `BSN1`-заголовок снапшота (80 Б,
  свой CRC32C).
- Payload: history токенов (int32 LE), running state (GDN/conv/SSE/PLE/MTP/QSA tail),
  KV-строки+scales всех full-attn слоёв (вкл. MTP), pooled QSA-индексера.
- Запись: `tmp` рядом с целевым именем (`0600`, `fchmod 0600`) + `fsync` + `rename` +
  `fsync(parent dir)`; temp-имя с pid/seq никогда не становится финальным; `BP` публикует только
  полностью проверенный файл.
- Чтение: `O_DIRECT` с выровненным bounce-буфером 1 MiB, fallback на buffered при отказе
  ФС/невыровненном размере; CRC32C payload считается потоково во время копирования; проверяются
  header CRC, inner header CRC, размер файла = 512+payload_bytes, геометрия и payload CRC;
  битый/усечённый/чужой файл отвергается целиком (fail-closed).
- Протокол движка: `BP <id> <keyhex> <fphex> <path>` (+ `@@BWRITTEN id bytes ms`),
  `BR <id> <path>` (+ `@@BRLOADED id pos bytes ms evicted=...`). `BR` загружает AEB1 в RAM-слот
  `BaseSnapshotStore` с той же проверкой геометрии и LRU/бюджетом; `BS/BL/BU` и дефолт
  `--base-slots 0` не тронуты; `BR` переиспользует существующий `BL`.

## Сервер (`e2b-tiler`, `internal/arcserve`)

- Конфиг (opt-in): `serve.system_cache_nvme_dir` (пусто = off; нужен `system_cache_bases > 0`,
  иначе WARN и tier off), `serve.system_cache_nvme_quota_gb` (дефолт 4 ГиБ, 0 = без лимита,
  LRU-вытеснение), `serve.system_cache_nvme_ttl_hours` (дефолт 168 ч, 0 = без TTL).
- `basedisk.go`: каталог `0700` (создание/проверка, symlink-dir отвергается), файлы `0600`
  (пишет движок); скан при старте/рестарте сессии: проверка имени (=hex base_key), header CRC,
  inner CRC, geometry, digest/fingerprint, точного размера; удаление corrupt/partial/temp,
  key-mismatch, fingerprint-mismatch, expired; TTL и квота/LRU (по atime, обновляется при
  успешном promote). Ручная очистка — `rm` в настроенном каталоге или выключение пути/фичи.
- Поток: после `BS` сервер шлёт `BP`, проверяет записанный AEB1 (header/размер/key/fp/tokens) и
  регистрирует в каталоге; после рестарта/RAM-промаха ищет файл по точному `baseKey`
  (SHA-256 токенов+len+fingerprint), шлёт `BR`, добавляет в RAM `baseCache` (promote), затем
  штатный `BL`. Несовместимый/битый файл удаляется и запрос падает на `R`+cold; RAM-путь Phase 1
  не изменён. Vision/constrained JSON по-прежнему базы не создают/не используют.
- PII/секреты: кэшируется только ведущий system/developer-блок (никогда user/tool-история);
  в header нет текста/токенов — только SHA-256 ключей/fingerprint, длины/count/геометрия; в
  payload остаются token id и KV/state — риск задокументирован в `docs/arc-engine-serve.md`:
  opt-in, `0700/0600`, TTL, ручное удаление; в логах только `base_key` (хеш), токены/байты,
  никогда текст промпта.
- Метрики: `arc_serve_base_disk_loads_total`, `_writes_total`, `_evictions_total`,
  `arc_serve_base_disk_load_seconds` (histogram), `arc_serve_base_disk_errors_total{reason}`,
  `arc_serve_base_disk_bytes` (gauge). Протокол `@@BWRITTEN`/`@@BRLOADED`; fakeengine умеет BP/BR
  с валидным AEB1; доки обновлены в `docs/arc-engine-serve.md`.

## Тесты и числа

- **Go:** `make check` PASS (build, vet, `go test -race -count=1 ./...`, ONNX build/gate,
  `stack config check`, canon docs check). Новые тесты: AEB1 header/CRC/geometry, scan
  integrity/partial/temp/key/fingerprint invalidation, TTL, quota/LRU/reserve/refusal, protocol
  parse, opt-in defaults; fakeengine persist → restart scan → BR promote → BL restore → повторный
  RAM-хит без BR → битый payload в BR → cold fallback + перезапись валидного файла; opt-in
  integration `TestLiveBaseNVME`.
- **C++/CPU:** AEB1 header/payload CRC round-trip, atomic `0600` write, O_DIRECT/fallback read,
  corruption/truncation/missing-dir rejection — standalone PASS; C++-записанный AEB1 проверен
  Go-decoder'ом (кросс-языковой фикстур). Полный `test_shared_cpu` бинарь по-прежнему падает на
  существующих `test_tp_q12_64_pack_and_reduce` из #759 и (после его пропуска) assertion в
  `test_base_snapshot_store_and_integrity` из #760 — к этой правке не относятся, не трогались.
- **AOT/spill:** `scripts/build.sh` AOT G21 PASS; `scripts/verify-aot.sh` PASS
  (`intel_gpu_bmg_g21`); spill-gate идентично baseline: **18 images, 1874 kernels, 3 spilling,
  63488 B**.
- **GPU-окно** `bin/arc-window.sh --tag prefixnvme761b` (XeBit3 TP2, MTP4, q8_0, 17 097-token
  prompts, 2 базы по 299.1 MiB = 598.2 MiB в квоте 4 ГиБ):

| сценарий | prompt_tokens | prefill | restore | TTFT | parity |
|---|---:|---:|---:|---:|---|
| cold A | 17 097 | 5.492 s | — | 5.981 s | — |
| cold B | 17 097 | 5.474 s | — | 5.961 s | — |
| restart A (AEB1 → promote → BL) | 17 097 | 0.063 s | 0.153 s | 628 ms | true |
| restart B (AEB1 → promote → BL) | 17 097 | 0.049 s | 0.150 s | 633 ms | true |

  Restart: reused = 17 079 (99.9%); greedy parity A/B = true; base files 2 × 299.1 MiB =
  598.2 MiB, mode `0600`, dir `0700`. После окна прод: `active`, `/health` ok (`vision:true`),
  restarts 0; каталог `/mnt/2TB/opencode-tmp/prefix-nvme-761` удалён.
  CPU-бенч на том же xfs: 299.1 MiB AEB1 write ~164 ms, read+CRC ~302 ms (потоковый CRC).
  Итого TTFT после рестарта ≈ 302 ms disk load/CRC + 150 ms BL + 50–63 ms prefill = 628–633 ms
  (−89% к cold); сам engine restore (`BL`) 150–153 ms.

## Остаток / риски

- Ожидание «restore из NVMe ~0.2–0.4 s» в терминах полного TTFT не достигнуто: 0.63 s, потому что
  чтение+CRC 299 MiB на xfs ≈ 0.30 s (engine restore 0.15 s). Потенциально можно сократить
  параллельным CRC/чтением или отказом от copy-пути; сейчас fail-closed с полной проверкой
  payload CRC.
- Первый cold с новой базой платит `BS` + `BP` (~0.16 s write) к TTFT; только для opt-in tier.
- В payload AEB1 хранятся token id и KV/state (PII-риск) — только opt-in каталог `0700/0600`,
  TTL/квота/ручная очистка; шифрование не делалось.
- TTL/квота/LRU проверены unit/fake на маленьких файлах, не на GPU; на GPU проверены 2 базы,
  повторный promote и рестарт.
- Дефолт прода не менялся; включение `serve.system_cache_nvme_dir` (+ размер квоты/TTL) —
  решение PO. Прод-конфиг `etc/arcserve/arcserve.yml` не редактировался.
- Старые «хвосты» Phase 1 (DFlash ring не в снапшоте; re-pin root после base restore; холодный
  BS ~0.3 s) остаются.
