# Qwen4 vision port in arc-engine (2026-12-15)

Branch `feat/qwen4-vision` (0ffa82e) → PR `vado/arc-engine#114` → merge main `83977ce`
→ pushed `gh origin/main:main` (GitHub `eSlider/arc-engine`). Prod binary/unit/`/etc`
**not touched**; prod returned `active`/healthy after every GPU window (17 B70 flags).

## Что портировано

| файл | строк | что |
|---|---:|---|
| `b70-engine/src/models/qwen35_vision.hpp` | 1197 (new) | `qwen3vl_merger` ViT (27L, D=1152, patch 16, merge 2, mmproj GGUF): smart-resize 32, RGB normalisation, patch conv, learned pos table, 27 блоков (LN/qkv/2D vision RoPE/bidirectional attention/MLP), merger; GPU preproc (`xe2_vit_preproc`) + XMX DPAS (`xe2_vit_ops`); still + video encoder API. Dimensions читаются из GGUF. |
| `shared/xe2_vit_ops.hpp` | 458 (new) | XMX DPAS GEMM (exact 2-pass по умолчанию), GELU, full attention (prepacked + 0-spill), pack kernels. |
| `shared/xe2_vit_preproc.hpp` | 281 (new) | GPU bicubic/bilinear resize, patchify, tap cache, RGB upload выравнивание. |
| `shared/dispatch_m.hpp` | +59 | `vit_fast_fp16_enabled/identity`, `B70_VIT_FAST_FP16` (пока не включается автоматически в balanced/speed). |
| `shared/gguf.hpp` | +5 | `GGUFFile::SingleFileOnly` для mmproj (без split/finalize). |
| `b70-engine/src/models/model_graph.hpp` | +16 | `NoVisionError`, `supports_vision()`, `add_picture()`, `is_picture()`. |
| `b70-engine/src/models/qwen4_graph.hpp` | +626/-29 | `attach_vision(mmproj)`, `add_picture` (RGB-файл, ключи 0..2^30-2, LRU-кэш на host/VRAM slab, cached reply, projector identity, refresh после смены точности), picture registry/ID space (from `1<<30`), `scan_picture_tokens`, инъекция embeddings в `d_emb` до HC init, `MropeLayout`/`MropePlanner` (HF get_rope_index), `stage_picture_positions`, M-RoPE rotate для Q/K/indexer Q, отдельный QSA indexer pool kernel с per-axis позициями, MTP/DFlash текстовые offset + picture-sequences exact greedy / без DDTree, сброс planner в `reset()`/`checkpoint_restore()`. Все фичи форка (VMM KV, E28, QSA XMX/V1/V2C, E32 mask, MTP cap, GDN WY/fusion-off, HC traffic, W3A8, wide) сохранены; fused QSA pre отключается только при активном M-RoPE/offset. |
| `b70-engine/src/engine.hpp` | +62/-4 | `take_qwen4_vision_path()` (env `B70_QWEN4_VISION_PATH`, consume+unset), resolve `<|image_pad|>` (meta/tokenizer fallback), `attach_vision` в GGUF и safetensors ветках, forward `supports_vision/add_picture/is_picture`. |
| `b70-engine/tools/b70_engine.cpp` | +63 | `unsetenv` на старте; `--vision <mmproj.gguf>` только для qwen4exp (GGUF или safetensors dir), requires `--slots 1`; handoff через env; `@@CAP ... vision=%d ...` перед `@@READY`; команда `I`; help/usage. |
| `b70-engine/tests/qwen35_mrope_cpu_test.cpp` | 444 (new) | CPU: M-RoPE axis/layout/planner (сверка с HF get_rope_index, чанки/несколько картинок/декод), smart-resize geometry, tap table; device check на OpenCL CPU. |
| `README.md` | +7 | Qwen4 vision (`--vision`, `I`/`@@IMG`, picture ids). |

Адаптации под форк: include-пути `../../../shared/`; `DeviceContext` форка
(`(dev, card_idx, discard_ev, &ctx)`) для event-producing vision queue;
`Encoder(..., &d0)` для scratch ownership; в графе нет host-cache/sampler форка
upstream — M-RoPE/vision встроены в текущие `run_qsa_block_rank`,
`run_trunk_layers_rank(_impl/pipelined)`, `run_mtp_layers_rank`, `forward_chunk`,
`decode_step_mtp/dflash`; `B70_IDX_POOL_FP8=1` с vision отвергается при attach.

## Протокол `I` / `@@IMG` и картинки в `F` (для Go arcserve)

- Без `--vision`: `@@CAP ... vision=0`, `@@READY` как раньше; `I ...` → `@@ERR no_vision`.
- С `--vision`: перед `@@READY` печатается
  `@@CAP g2=1 sampling=0 host_cache=0 vision=1 wide_mask=0 slot_chunk=0 lookup=0 video=0 json_schema=1 ckpt=4`
  (текущий arcserve-парсер видит неизвестную строку и пропускает; `@@READY` не изменён).
- `I <key> <width> <height> <rgb_file>`: файл — ровно `width*height*3` байт, 8-bit RGB,
  строки сверху вниз (alpha/PNG декодирует клиент). Ключ `0..2^30-2`.
  Ответ: `@@IMG <key> <rows> <first_id> <seconds>` или `... cached`
  (тот же ключ + те же пиксели; иной контент → `image-id-collision`;
  `NoVision` → `@@ERR no_vision`; ошибки `@@ERR bad_request I: ...` / `@@ERR failed I: ...`).
- Picture IDs: `first_id = 1<<30 = 1073741824` (диапазон `first .. first+rows-1`,
  каждый ID — одна merged-строка после ViT+merger), `rows` — число строк картинки
  (например DZH crop 435×125 → 56 строк при 32-выравнивании).
- В `F` картинка передаётся как
  `... <|vision_start|> (248053) <pic id first..first+rows-1> <|vision_end|> (248054) ...`
  в месте, где chat template ставит image-часть; текст токенизируется `E`/`E0`
  (по образцу upstream `_wrap_vision_ids` / `_encode_image_segments`).
  `I` не меняет sequence; `R` сбрасывает sequence и M-RoPE planner, регистрация
  картинок (кэш) сохраняется между запросами. **Go-стороне arcserve:** при разборе
  `F` и проверке диапазона токенов нужно пропускать picture IDs `>= vocab`
  (они не являются vocab-токенами; `E`/`D`/`V` их не отдают). Генерация (`G`)
  возвращает обычные vocab-IDs; `D` декодирует как обычно.
- Ограничения: `--vision` требует `--slots 1`; `B70_IDX_POOL_FP8=1` с vision не
  поддерживается (явный отказ при attach); `V` (video) не подключён в протоколе
  (header умеет `encode_video`, граф — только still `I`); ViT всегда exact 2-pass
  (2-pass XMX) даже в balanced/speed, если не задан `B70_VIT_FAST_FP16=1`.

## Сборка / spill / тесты

- AOT G21: `eval "$(bash scripts/bootstrap-ocloc.sh)"`, `B70_LINK_JOBS=1
  B70_MIN_FREE_GIB=6 B70_SPILL_GATE=report bash b70-engine/scripts/build.sh <out>`
  — успешно; `scripts/verify-aot.sh` → `contains intel_gpu_bmg_g21`.
- Spill gate: `18 images, 1871 kernels, 3 spilling, total spill 63488 B` — все 3
  pre-existing (`GqaFlashAttn256Fa2Kernel<false/true>`,
  `QsaSparseAttn256XmxQ8Kernel<128,false>`); **ViT/XMX ядра — 0 spill**.
- CPU: `qwen35_mrope_cpu_test` (M-RoPE/HF planner, smart-resize, tap table) — OK,
  включая device check на AMD Ryzen OpenCL CPU (`text rows bit-exact vs launch_rope`,
  `max err / tolerance 0.245`). Команда сборки — в шапке файла теста.
  (Локальный `shared/test_shared_cpu.cpp` падает на существующем TP Q12
  scalar-vs-AVX тесте и на baseline `origin/main` в этом окружении — не связано
  с портом.)
- Text path: без `--vision` и с `--vision` на текстовом промпте токены
  (`@@FED`/`@@TOK`/`@@EOS`) байт-идентичны старому бинарю
  `/root/projects/arc-engine/build/b70_engine` на `F 760 6511 314 9564 369` → 16 токенов.
  `I` без vision → `@@ERR no_vision`; `I` дважды тем же ключом → `@@IMG ... cached`;
  `J json_object` + picture-ids + `G` → `@@DONE ... json_complete=1`.

## DZH 10 (2×B580, `--cards 0,1`)

PNG → RGB Go-хелпер (`image/png` decode, RGB bytes); prompt: Qwen4 chat template
(system effort off + user `vlPrompt` + image block + assistant `<think></think>`),
greedy `G 200`, Extracted поле `Verwendungszweck` из полной транскрипции.

**Минимальный профиль (lossless, f16 KV, mtp 0, ctx 8192):**
- **10/10 raw, 10/10 after Canonical** (full page transcription: все 6 полей, затем
  `Verwendungszweck : ...`; все 10 совпали без исправлений).
- ViT encode (`@@IMG`): **14–17 ms** (среднее 15.1 ms); rows 52–76.
- prefill: **81.3–88.3 ms** (среднее 85.0 ms, ~128 токенов промпта).
- decode: **122–127 tok/s** (среднее 125.3 tok/s, 138–155 токенов транскрипции).
  Эталон xe-serve 0.14.1 на DZH: prefill ~82 ms (128 tok), decode ~119 tok/s.
- Артефакт: `/tmp/opencode/vis-dzh-10.json`, лог `/tmp/opencode/qwen4-vision-min/run.log`.

**Прод-профиль (ctx 262144, 17 B70_* флагов юнита, balanced/q8_0/MTP4 adaptive,
prod args):**
- VRAM: **20.21 GiB** total (2×B580, ~10.1 GiB/card, usable 11.3 GiB; +1 GiB
  vision на rank0 влезает, attach_vision/VRAM не падает).
- Без `--cvec`: **10/10 raw, 10/10 Canonical**; encode 15.1 ms, prefill ~69.4 ms,
  decode ~231 tok/s (MTP4 adaptive; gen 133–154 токена).
  Артефакт `/tmp/opencode/vis-dzh-prodnocvec-10.json`.
- С прод-`--cvec .../qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-layers 1 39`:
  **9/10** — только док `11f1cabc...` даёт `S10710:0/` вместо `S1071:0/`; тот же
  эффект воспроизводится без vision и без MTP (lossless mtp0+cvec → `S10710:`),
  т.е. это влияние cvec, не ViT/M-RoPE. Артефакт `/tmp/opencode/vis-dzh-prod-10.json`.
- Прод URI/юнит не менялись; после окон `arc-engine` active/healthy (`restarts 0`).

## Осталось / риски

- Go arcserve: принять picture IDs в `F` (см. выше) и парсить `@@CAP vision=1`,
  чтобы включать `I`-протокол; пока `I` работает напрямую через `b70_engine --serve`.
- `--slots 1` (wide slots > 1 с vision запрещены); `B70_IDX_POOL_FP8=1` с vision;
  видео `V` не портировано; `B70_VIT_FAST_FP16` не автоматически в balanced/speed
  (exact ViT 15 ms и так быстр).
- GitHub CI `49585644247` — **success** (static 51s + G21 AOT build 6m21s);
  GitHub Release `49585644529` — **success** (tag/release **v0.25.0**,
  linux-x86_64 AOT tarball + GHCR). Прод `arc-engine` — `active`/healthy
  (`ctx 262144`, `q8_0`, `mtp 4`, `restarts 0`, 17 флагов; юнит/`/etc` не
  трогались).
