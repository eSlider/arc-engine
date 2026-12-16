# #759 — кэш префиксов/system-баз между субагентами + NVMe tier (SE research)

Epic: #551. Итог: baseline измерен на проде; root checkpoint уже работает для одинакового
system+tools; для разных system-баз и рестарта нужен снапшот **KV-префикса**, а не только
running state. Реализован безопасный первый шаг — движок теперь репортит `ckpt_bytes` в
`@@READY` (PR arc-engine #131, `ea943f4`), без изменения дефолтов. Полный multi-base/NVMe
дизайн — ниже, движок/сервер не тронуты под него.

## 1. Baseline на проде (main + 3 субагента, синтетика без PII)

Метод: HTTP `127.0.0.1:8092/v1/chat/completions`, `max_tokens=1`, greedy; 4 синтетических
system-промпта A/B/C/D по 20 410 токенов (разные, одинаковая длина; ~86 KB текста каждый,
tools-блок не добавлял — preamble с tools входит в ведущий turn и префикс не меняет).
Метрики из `journalctl -u arc-engine` и `/metrics`. Прод-процесс не перезапускался.

| сценарий | prompt_tokens | prefix_reused | checkpoint | prefill_seconds | restore_seconds | wall (TTFT) |
|---|---:|---:|---:|---:|---:|---:|
| cold A (первый ход) | 20 410 | 0 | -1 | 4.518 | 0 | 4.575 s |
| A, другой user #1 | 20 410 | 20 393 | 0 (root) | 0.046 | 0.008 | 0.061 s |
| A, другой user #2 | 20 410 | 20 393 | 0 (root) | 0.046 | 0.008 | 0.061 s |
| A, другой user #3 | 20 410 | 20 393 | 0 (root) | 0.046 | 0.008 | 0.061 s |
| cold B (смена system) | 20 410 | 0 | -1 | 4.519 | 0 | 4.565 s |
| back A (A→B→A) | 20 410 | 0 | -1 | 4.522 | 0 | 4.567 s |
| cold C | 20 410 | 0 | -1 | 4.504 | 0 | 4.549 s |
| cold D | 20 410 | 0 | -1 | 4.513 | 0 | 4.559 s |

Выводы:
- **Одинаковый system+tools уже работает**: root checkpoint (id 0, pinned) сохраняется на
  конце ведущих system/developer-сообщений (включая preamble/tools-блок), хит даёт
  `prefix_reused=20393` (99.9%), `restore_seconds=0.008 s`, prefill только хвоста 17 токенов
  `0.046 s`; темп cold prefill ≈ **4 517 tok/s** (20 410 / 4.518).
- **main+3 субагента с одинаковым system**: 4.758 s wall (4.575 + 3×0.061) против
  **18.248 s** для 4 разных system (сумма cold) — −74% (≈13.5 s). В пересчёте на 17.6K:
  cold ≈3.9 s, одинаковый system ≈4.1 s, 4 разных ≈15.6 s.
- **Смена system = полный prefill**: root один (id 0), при system B он заменяется; возврат к A —
  снова cold (KV-ячейки 0..L уже перезаписаны B, running-state root A без KV бесполезен).
  После рестарта движка кэш пуст (по устройству #582).
- Найденный дефект: `@@READY` реального движка не печатал `ckpt_bytes=`, хотя сервер его читает
  (`engineCheckpointBytes`), fakeengine его репортит, а `arc_serve_cache_ram_bytes` /
  `ckpt_budget_mb` на него опираются. В проде gauge показывал **167 636 B** (только ids/text)
  вместо ~133 MB engine state на 2 точки; `perPoint=0`, бюджет по байтам фактически не работал.

## 2. Внешний референс: SergiioB/xe-serve #176 + #166

Прочитаны через GitHub API: PR #176 (head `33d3cc2`, `feat(prefix-cache): add pinned
system-prompt base map`; патч `src/qwen4_prefix_cache.hpp`, CLI `--prefix-cache-system-map N`,
`XE_PREFIX_CACHE_SYSTEM_MAP`, N=0..256, default 0) и PR #166 (DG2-порт + T18 prefix snapshots /
Tier-3 XEP3 v1 из `src/qwen4_nvme_prefix_cache.hpp`).

Что у них:
- **KV paged/COW-снапшоты в RAM (Tier-2)**: `Q4PrefixEntry` хранит копии KV/состояний рангов
  (включая GDN, DFlash K/V), 1024-token QSA KV/indexer блоки дедуплицируются COW; система
  целиком может отдать снапшот префикса в любой момент.
- **System-map**: system-boundary base (`split_len>0 && tokens.size()==split_len`) индексируется
  hash-таблицей по `token_hash`, `len`, `flags` (MTP/DFlash), `gdn dtype`, image layout/hash,
  `mtp_next_token`; хит проверяется полным `memcmp` токенов + image/policy; N закреплённых баз
  считаются в `--prefix-cache-mb`; pinned защищены от LRU, при переполнении N вытесняется самая
  старая pinned; новые базы сразу enqueue в Tier-3; после рестарта restore из NVMe + promote/re-pin.
- **NVMe tier XEP3 v1**: 4096-байтный header (`XEP3`, version 1), payload_bytes/disk_bytes,
  kv quant, gdn dtype, flags, split_len, `model_identity_hash`, `token_count`, `token_hash_64`,
  images hash, `payload_crc32c`/`header_crc32c` (Castagnoli), `entry_key_hash` (XOR с
  `mtp_next_token`); payload в каноническом порядке; `O_DIRECT` с aligned 4 MiB bounce-буфером
  и fallback на buffered (EINVAL/EOPNOTSUPP); temp-file + `rename` (atomic), опциональный fsync;
  один фоновый writer; LRU-квота на диске (`--prefix-cache-nvme-gb`, 1..4096 GiB, default 32);
  startup scan; fail-closed проверка magic/version/size/model/kv/dtype/flags/CRC/zero-tail;
  файлы 0600, каталог задаёт оператор; имена `<keyhash>_<tokens>.xep3`; системные базы
  немедленно пишутся на диск. Файл в их замере: `236 871 680 B` на 14 976 токенов.
- **Их числа**: cold 15K 10.65 s → RAM map 0.20–0.22 s → NVMe restore после рестарта
  0.77–0.86 s; main+3 17.45→7.49 s; 3 разных system после рестарта 38.12→8.61 s.
- **Приватность**: у них есть privacy-scan, но по сути снапшот = полный KV+state промпта;
  в нашем дизайне это надо жёстко ограничить (см. §3).

Что переносимо, а что нет:
- **Не применимо**: COW/paged KV, дедуп 1024-блочных QSA-блоков, «снапшот всегда в RAM» —
  у нас один позиционный KV (VMM-пулы), running-state checkpoint не копирует KV, и разные
  system-промпты на одних позициях 0..L физически не могут сосуществовать в одном KV.
  Running-state-only multi-root (N id без KV) не работает: при смене system нужен полный prefill.
- **Переносимо**: ключ базы (token hash + len + flags + model/ctx/kv/card/cvec/vision
  fingerprint), полный memcmp/токенный verify, N pinned + LRU, учёт pinned в бюджете,
  немедленный spill + promote/re-pin после рестарта, XEP3-подобный формат (magic/version/CRC/
  atomic/O_DIRECT-fallback/0600/0700/квота/LRU/startup-scan), opt-in флаг default 0.

## 3. Дизайн для нас

### 3.1 Размер снапшота (Qwen4-35B-A3B, TP2, q8_0, ctx 262144, MTP4)

По config (`num_hidden_layers=40`, full-attn каждые 4 слоя = 10 sharded слоёв + 1 unsharded
MTP full-attn слой, `n_kv_heads=2`, `head_dim=256`, TP2 → 1 head/rank):
- KV sharded trunk: 10 слоёв × (256 B K + 256 B V + 32 B scales) = **5 440 B/токен/rank**.
- MTP layer (unsharded, дублируется на каждом ранге): 2× (512 B + 32 B scales) =
  **1 088 B/токен/rank**.
- Итого KV: **6 528 B/токен/rank** ≈ 6.4 KiB/токен/rank; обе карты = 13 056 B/токен.
- QSA indexer pooled (F16, 10+1 слоёв × 128×2 B / 4 токена): 704 B/токен/rank; обе = 1 408 B/токен.
- Running state (измерено движком): **66 552 832 B = 63.5 MiB** на точку (conv 2.8 + ssm 60.0 +
  ple 0.6 + idx tail + MTP last_h; 11 QSA-слоёв, TP2).
- **На 17 600 токенов**: KV 219.2 MiB + indexer pooled 23.6 MiB + running state 63.5 MiB =
  **≈306 MiB (321 MB)** на одну system-базу. (Для 20.4K ≈345 MiB; их XEP3 236.9 MB — близкий
  порядок, у них без нашего MTP/indexer пула, но с полным GDN/DFlash.)
- N баз в host RAM: N=2 ≈ 612 MiB; N=4 ≈ 1.22 GiB; N=8 ≈ 2.45 GiB (+ текущие checkpoint-точки
  4×63.5 MiB ≈ 254 MiB; отдельный бюджет `base_cache_budget_mb`, либо общий с явным лимитом).
- Оценка restore (помечено как оценка, не замер): 63.5 MiB running state копируется 8 ms
  (~8 GB/s host→device); 306 MiB RAM→device ≈ 0.04–0.08 s + VMM/commit и kernel overhead →
  **~0.05–0.15 s** (сравнимо с их 0.20–0.22 s). NVMe read 306 MiB при ~2–3 GB/s ≈ 0.10–0.15 s +
  copy → **~0.2–0.4 s** (их 0.77–0.86 s на 236.9 MB). Экономия против cold 3.9 s на 17.6K:
  ~3.4–3.8 s на базу; 3 разных system после рестарта ~10–11 s.

### 3.2 Варианты

| вариант | что кэширует | RAM/диск на базу | плюсы | минусы/риски | вердикт |
|---|---|---:|---|---|---|
| A. status quo | 1 running-state root в RAM | 63.5 MiB / 0 | 0 изменений; уже −74% на одинаковом system | A→B→A и рестарт cold; нет разных system | оставить дефолтом |
| B. N running-state roots без KV | только state | 63.5 MiB / 0 | дёшево | **не работает**: KV-ячейки разных system на одних позициях не совпадают | отклонить |
| C. N pinned KV+state баз в host RAM | полный префикс system+tools | ~306 MiB / 0 | −3.5 s на смену/рестарт system; без диска/PII-следа | нужен новый протокол движка (save/load KV) + VMM copy; RAM N×306 MiB; save ~30–80 ms на cold root | **MVP, opt-in** |
| D. C + NVMe tier (AEB1/XEP3-подобный) | C + файлы на SSD | ~306 MiB (или 0 при spill) / ~300 MiB/базу | восстановление после рестарта; N>RAM; квота/TTL/LRU | PII-риск сильнее (opt-in, 0700, только system-базы); износ SSD малый; CRC/atomic/валидация; инвалидация по fingerprint | **второй шаг, opt-in** |
| E. paged/COW KV как в xe-serve | — | — | их скорость | наша KV не paged/COW; отдельный крупный проект, ломает VMM-модель | отклонить |

### 3.3 Минимальный жизнеспособный subset и протокол

1. **Движок (arc-engine)**:
   - Новый тип точки: `BaseSnapshot` = заголовок + per-rank KV sharded trunk (K/V q8/f16 rows
     для позиций 0..L-1 + scales), MTP layer KV (unsharded), `idx_k_pooled` блоки 0..L/4,
     running state (уже есть в `CheckpointStore`), плюс позиция/токены не хранятся в файле
     (см. privacy) — только count/hash.
   - Команды протокола (capability в `@@READY`, например `base=1`): `BS <id>` — сохранить
     текущий префикс до `cur_pos` в host-буфер движка (running state + KV/indexer);
     `BL <id>` — загрузить буфер обратно в device state, выставить `cur_pos=pos`, сбросить
     lookup/df2-состояния как в `checkpoint_restore`, проверить `pos<=max_ctx` и размеры;
     `BU <id>` — освободить буфер. Для NVMe: `BSE <id> <hex-path>` / `BLI <id> <hex-path>` либо
     движок сам пишет/читает AEB1-файл (проще: кодек и CRC — в C++ рядом с `checkpoint.hpp`,
     Go владеет каталогом/квотой/TTL/правами и передаёт только безопасный путь из hex-имени).
   - Копирование VMM KV только через `vmm_copy_host_dev` с device-scratch (VMM не USM!),
     `ensure_committed` перед restore; лимит буфера; fail-closed при несоответствии layout.
   - Restore: `R`-подобный сброс позиции + запись KV/indexer/running state; pending token
     сбрасывается; `F` получает только суффикс промпта.
2. **Go-сервер (e2b-tiler)**:
   - Конфиг opt-in (default выкл): `serve.base_cache_slots` (0..8, default 0),
     `serve.base_cache_budget_mb` (default напр. 1536), `serve.base_cache_dir` (пусто = RAM only),
     `serve.base_cache_gb`/`ttl` для NVMe; имена по `--serve-base-cache-*`.
   - Ключ базы: root-токены (конец ведущих system/developer, уже `rootTokens`) + length +
     engine fingerprint (модель/размер/quant, `kv`, `mode`, `ctx`, `cards`/`tp`, `mtp`/`spec`/
     `dflash`, `cvec` + layers, `vision_path`/`vision_card`, формат-версия движка); на запросе —
     точный `prefixOf`/hash+len, при необходимости текстовый seam (как в `planResume`).
   - Политика: pinned N, LRU по остальным, pinned считаются в бюджете; новая база сразу
     spill на NVMe (если dir задан) фоновым writer'ом; при старте/рестарте движка —
     lazy restore по хиту + promote/re-pin; TTL-очистка при старте/scrub; `clear` вручную
     (документировать команду/путь).
   - Валидность: база используется только если её токены — префикс нового промпта; иначе
     drop/evict. Vision-запросы по-прежнему `forceReset` и базы не создают/не используют.
   - Метрики: `arc_serve_base_hits_total`, `base_tokens_restored_total`,
     `base_restore_seconds`, `base_ram_bytes`, `base_disk_bytes`, `base_evictions_total`,
     `base_errors_total{reason}`; в лог — `base_hit`, `base_restore_seconds`, `base_key` (hash).
3. **NVMe-формат AEB1 v1** (по мотивам XEP3, но без их COW-специфики):
   - 4096-B header: magic `AEB1`, version 1, header_bytes, payload_bytes, disk_bytes,
     model/engine fingerprint (SHA-256), kv quant/mode, ctx, token_count, token_hash (SHA-256),
     flags (mtp/dflash/vision), per-rank/per-layer sizes, created_ns, `payload_crc32c`,
     `header_crc32c` (Castagnoli); zero padding.
   - Payload канонический (ранги/слои/поля фиксированно), все размеры из header проверяются.
   - Запись: каталог 0700 (root), файлы 0600, `O_NOFOLLOW`; temp `.tmp.<key>.<pid>.<rand>` в
     том же каталоге, `O_DIRECT` + 4 KiB aligned bounce с fallback на buffered при
     EINVAL/EOPNOTSUPP, fsync + `rename` + fsync каталога; один фоновый writer (очередь);
     квота GiB, LRU-эвикция, startup scan заголовков; битый/чужой файл — fail-closed + unlink.
   - Инвалидация: несовпадение fingerprint/quant/flags/ctx/cards/vision/cvec → отказ и
     удаление; при смене модели/флагов/vision-card каталог можно очистить (или ключ включает
     fingerprint — старые файлы просто не матчатся и LRU/TTL уходят).
4. **PII/приватность (обязательно)**:
   - По умолчанию **выключено**; NVMe — отдельный opt-in флаг/каталог.
   - Кэшировать **только** ведущий system/developer блок (то, что уже `rootTokens`); никогда
     не сохранять историю user/assistant/tool-результаты.
   - В файле не хранить сырой текст/токены промпта: только `token_count` + SHA-256 hash;
     memcmp делать на стороне сервера по токенам текущего запроса. (KV-скрытые состояния всё
     равно производны от system-промпта — считать их чувствительными.)
   - Права: каталог 0700, файлы 0600, владелец root; никаких симлинков; лог без промптов и
     токенов (только hash/len/имена метрик); TTL (например 24 ч/7 дней) + ручная очистка;
     лимит диска; износ SSD мал (≈300 MiB на базу, запись один раз на cold base).

### 3.4 Риски и что проверить
- VMM KV read/write: только `vmm_copy_host_dev` (не USM), `ensure_committed` до записи;
  без этого restore молча упадёт/испортит KV. Нужен CPU-тест кодека/раскладки и live GPU-тест
  (AOT G21 + verify-aot + spill-gate, как для checkpoint).
- Корректность restore: позиция, running state, indexer pooled/raw tail, MTP last_h/drafter
  state; очистка lookup/df2-состояний как в `checkpoint_restore`; проверка паритета
  (жадный короткий ответ / long-output оговорка q8 как у prefix/checkpoint).
- Save на cold root добавляет копирование ~280 MiB host/device (~30–80 ms) — делать после
  ответа/асинхронно или на паузе root (как tail отложен), не на горячем пути.
- Память/VRAM: +306 MiB host на базу; VMM страницы уже занимает текущий префикс (не растёт
  VRAM от числа баз, только host RAM/SSD).
- Гонки: один engine slot; буферы/файлы трогать под supervisor; writer фоновый с join при
  остановке; fail-closed при ошибках (кэш — оптимизация, не корректность).
- Приватность/ops: каталог/квота/TTL/очистка; отсутствие секретов в отчётах/логах.

### 3.5 План (первый безопасный шаг уже сделан)
- **Сделано (PR #131, `ea943f4`)**: `@@READY` движка теперь печатает
  `ckpt_bytes=<layout_bytes>` (63.5 MiB/точку, `66 552 832 B` в проде-конфигурации);
  сервер уже читает это поле, поэтому `arc_serve_cache_ram_bytes` и `ckpt_budget_mb`
  начинают учитывать engine state. Дефолты не менялись.
- **Phase 1 (RAM base map, opt-in)**: протокол `BS/BL/BU` + `BaseSnapshot` в C++ (KV+indexer+
  running state, VMM copy), Go cache/ключи/пиннинг/бюджет/метрики, тесты CPU/Go/fakeengine,
  GPU-окно с A/B TTFT (cold vs RAM base), паритет.
- **Phase 2 (NVMe tier, opt-in)**: AEB1-кодек/CRC/atomic/O_DIRECT-fallback, Go-каталог 0700/
  TTL/квота/LRU/фоновый writer/startup scan, promote после рестарта, A/B cold → RAM → NVMe
  after restart, тесты битых файлов/инвалидации.
- **Открытый вопрос для PO**: включать ли `base_cache_slots=2` (2×306 MiB) в прод после Phase 1
  или оставить 0 по умолчанию до отдельного замера; NVMe-каталог/квоту/TTL выбрать при Phase 2.

## 4. Сделано в этой сессии
- Baseline: 8 запросов к проду, без PII (синтетические A/B/C/D), прод не перезапускался.
- Сравнение с xe-serve #176/#166 (GitHub API): qwen4_prefix_cache.hpp patch, qwen4_nvme_prefix_cache.hpp.
- Реализовано и проверено: `fix(serve): report checkpoint state bytes in READY banner (#759)`.
  - Worktree `/tmp/opencode/wt-arc-759`, ветка `fix/ckpt-bytes-banner#759`, commit `ea943f4`,
    PR https://git.produktor.io/vado/arc-engine/pulls/131 (base `main`; GitHub-зеркало не пушилось).
  - Изменения: `b70-engine/src/models/{model_graph,qwen4_graph}.hpp`, `b70-engine/src/engine.hpp`,
    `b70-engine/tools/b70_engine.cpp` (+15/−2).
  - Проверка: `scripts/build.sh` AOT G21 PASS; `scripts/verify-aot.sh` PASS (contains
    `intel_gpu_bmg_g21`); `spill-gate` 18 images / 1874 kernels / 3 pre-existing spilling
    (63488 B) — идентично baseline, ядра не менялись; GPU-окно
    `bin/arc-window.sh --tag prefixcache759-banner` (15 s, prod остановлен на окно): новый движок
    печатает `@@READY ... ckpt=4 ckpt_bytes=66552832 ...`, лог `state=63.5 MiB/ckpt`; после окна
    прод active, `/health` ok (`vision:true`), restarts 0.
  - CPU `shared/test_shared_cpu` на хосте падает на существующем
    `test_tp_q12_64_pack_and_reduce` (не связано с правкой; серверный Go-код не менялся).
- Остаток: Phase 1 (KV-снапшоты/RAM map) и Phase 2 (NVMe tier) — дизайн выше; до их реализации
  multi-system и рестарт остаются cold prefill.
