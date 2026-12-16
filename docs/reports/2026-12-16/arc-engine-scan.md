# Внешний скан xe/xe2/Arc B580 + улучшение arc-engine/arcserve (#747, итерация 1)

Дата: **2026-12-16** (окно свежести: с 2026-12-14/15, плюс актуальные открытые PR).
Хост: brainstation, 2× Intel Arc B580 12 GB (Xe2/Battlemage), XeBit3-native прод.
Прод на момент работы (проверено `GET :8092/health`): `status=ok`, arch `qwen4exp`,
ctx `262144`, kv `q8_0`, `balanced`, `mtp=4`, `tp=2`, `vision=true`, `restarts=0`.
Прод-дефолты, юнит, `/etc`, `docpipe.db` и чужие worktree не менялись; GPU-окно
не требовалось (инструментальный прогон движка не запускался).

Ограничения скана:
- **X.com**: прямой поиск без логина недоступен; использованы только
  индексированные результаты SearXNG (`google cse`, `site:x.com …`). Даты
  постов и полные тексты не отдаются — зафиксированы только URL/заголовки.
- GitHub: `gh api search` + commits API (`eSlider` token), точечные срезы
  llama.cpp / xe-serve / upstream lab / intel / vllm / sglang; rate-limit не
  исчерпан, но поиск не гарантирует исчерпывающий охват старых веток.
- HuggingFace: публичный `api/models`, `api/datasets`, `tree/main`, `raw/main`
  и range-запрос заголовка safetensors; веса не скачивались.
- Только Go/gh/curl/jq/SearXNG-скрипт (`bin/web/search.go`); Python-кода нет.
- Числа внешних проектов — их заявления, не наши замеры.

---

## 1. Внешний скан: источники, даты, находки

### 1.1 GitHub — свежие PR/issues/релизы

| источник / URL | дата (UTC) | суть | применимость к нам |
|---|---|---|---|
| llama.cpp **PR #34832** https://github.com/ggml-org/llama.cpp/pull/34832 | open, upd 2026-12-15 | `sycl: overlap K/V staging with compute in the DPAS decode FA kernel`: preload следующего K/V тайла в регистры до барьера, commit во время softmax/PV | идея для decode attention (QSA sparse decode / dense flash decode); не прямой порт |
| llama.cpp **PR #32486** | open, upd 2026-12-13/15 | SYCL Xe2 F16-KV и re-tiled Q8_0 decode arms для fattn-dpas; `Q8_0_KG=4`, у автора +9.8–10.5% tg128@131k, на B60 0% | референс к нашему Q8_0 KV decode/verify (`GqaFlashDecode256SplitKTiledKernel`); у нас >2K идёт QSA sparse, выигрыш только для dense/verify |
| llama.cpp **PR #34569** | open, 2026-12-16 | `sycl: support ggml_internal_top_k_rows` — групповой top-k строк | референс для QSA top-k блоков; наш top-k decode уже на scalar (`B70_QSA_IDX_DECODE_SCALAR=1`), малый потенциал |
| llama.cpp **PR #33154** | open, upd 2026-12-13/14 | SYCL ESIMD DMMV для reordered IQ3_S single-column decode (+44–59% MUL_MAT n=1 на A770) | только GSQ IQ-путь; у нас #746 закрыт negative/archived, прод XeBit3 — не трогаем |
| llama.cpp **PR #33717** | open, 2026-12-14 | SYCL Q2_0 MoE expert kernels для decode/verify, shared small-batch по эксперту | идея expert-stationary M=2..8 актуальна для verify, но формат Q2_0 не наш; watch |
| llama.cpp **PR #32733 / #32961 / #34401 / #34791 / #34046 / #34849** | 12-14…12-16 | XMX grouped_gemm core, SYCL MMQ Q4/Q8, Inkling2 fusions, fix Qwen4 DFlash vocab export, qwen35 inactive rows crop, mtmd window attn | #34791 — только экспорт DFlash-словаря в llama.cpp; остальное не про наш XeBit3/Qwen4 или другой формат/модель |
| llama.cpp **issue #34322** | open, 2026-12-16 | SYCL bf16 src0 не попадает в F16-only GEMV fast-path; Qwen4-A3B `ple_conv1d` до ~1300× медленнее | предупреждение: BF16 PLE/conv пути требуют своего быстрого ядра; наш PLE int8/отдельный, прямого эффекта нет |
| llama.cpp **issue #32324** | open, 2026-12-16 | MTP speculative decoding — net loss на Arc A770 SYCL (accept 40.1%, 9.05 vs 10.4 t/s) | подтверждает наш вывод: MTP окупается только с adaptive depth/tau; дефолт не менять |
| llama.cpp **PR #34246 / issue #30301** | open, 12-15 | Vulkan Intel `xe_fa_prefill` для quantized KV (q8_0 prefill +52% на B70); SYCL RMS_NORM unsupported на Arc Pro B60 | #34246 подтверждает принцип «prefill dequant-once → XMX FA», уже реализовано в нашем QSA XMX V2; #30301 к B580 напрямую не относится |
| **SergiioB/xe-serve v0.15.0** https://github.com/SergiioB/xe-serve/releases/tag/v0.15.0 | 2026-12-15 15:57 | EXL3 по 7 семействам, DeepSeek-V4.1-Flash, **Glimpse v1** (+8.7% к DFlash2 на 1×B70 EXL3), `max_model_len`/`compact_at_tokens`/`X-Compact-Recommended`, 0-spill kernel pack, `--penalty-last-n 64` (fix long-output drift), Qwen4 MTP QSA boundary fix | свежие идеи: (1) drafter Glimpse; (2) compaction/метадата модели; (3) penalties; QSA boundary у нас уже есть (`shared/xe2_ops.hpp:370`, commit `be64af3`), повторно не брать |
| xe-serve commits 12-14/15 | 2026-12-14/15 | `fix(sampling): default --penalty-last-n to 64`; `fix(qwen4): keep MTP verification on one side of QSA transition` (#152); `batched MTP drafting default-on`; `perf(dflash): ...propose_batch`; Glimpse/EXL3-специфика | QSA fix уже в нашем main; penalties — кандидат; батчинг MTP/DFlash — только для multi-slot/EXL3 |
| **steveseguin/b70-optimization-lab** (наш upstream) | 12-14…12-16 | Основной поток 12-15/16 — DeepSeek-V4.1-Flash-1214 (Q5_K shared expert, EP6 BCS, DSpark, MLA) — не про Qwen4/XeBit3. Qwen4-специфика: 12-14 Wave-20E калибровка `df2_tree_adapt` на 4×Qwen4-XeBit4+DFlash (+2.66%, 0-ULP), 12-14 Wave-20B GqaSplitK M-invariance fix, tokenizer segment memo #405 (+1.23× `E` на 30K) | для прода (MTP4 XeBit3) прямого выигрыша нет: 4×XeBit4/DFlash и GGUF/EXL3; `GqaSplitK` в нашем форке отсутствует; memo экономит ~3 мс из 15 с prefill |
| **intel/llvm / IGC / compute-runtime** | 12-14/15 | llvm: SYCL graph/UR/L0 event fixes; IGC: «Prefer SIMD16 when SLM leaves EUs idle», «Disallow L1 IAR on all LSC prefetches»; compute-runtime: sysman actual frequency, cache reservation | требуют обновления oneAPI/драйвера (системный слой, вне задачи); watch |
| **openvinotoolkit/openvino** | 12-15 | NPUW GQA ownership, GGUF frontend sync с llama.cpp, CPU/ONNX фиксы; `intel/openvino` на GitHub — 404 (репозиторий `openvinotoolkit`) | runtime OpenVINO не используем; новых DFlash/state-checkpoint идей в свежих коммитах нет |
| **vllm / sglang** | 12-15/16 | vllm XPU: #68941 HiSparse on XPU, #69044 FLEX_ATTENTION backend; остальное CUDA/ROCm/CI. SGLang: свежий поток не про Arc/Xe | XPU-направление общее (Intel GPU), в наш C++/SYCL движок не портируется в одну сессию; watch |
| новые проекты | 12-14…12-16 | `itstxl/arcangel` (12-15, 74★, B570/B580/B50/B60/B70 SYCL, Qwen4 ~118 tok/s на B580, 96K на 12 GB через expert offload), `urakozz/intel-arc-inference-server` (12-15, B70, Qwen4 380 tok/s 1 карта), `nxtlvlyt/b-line` (12-15, Xenithium fork B70), `mike1sa/arc-b70-qwen-recipe`, `Mo1sture/arc-infer` (B50), `solosunny211/qwen4-a770-zen5-opt` (12-14, A770 Vulkan/Strata) | другие карты/движки (B70/B50/A770) или агрегаторы конфигов; конкретного готового кода для нашего B580 XeBit3 нет; наш прод 60K prefill ~4.1–4.4k, decode ~178–217 tok/s — не хуже заявленных B580-цифр |

### 1.2 HuggingFace (модели, драфтеры, vision, datasets)

| репозиторий | дата (UTC) | что внутри | применимость |
|---|---|---|---|
| `SergiioB/Glimpse-Qwen4-35B-A3B` https://huggingface.co/SergiioB/Glimpse-Qwen4-35B-A3B | 12-14 06:52 | 799 MB `model.safetensors`, `model_type: xedraft`, `format_version 2`, block 8, target layers `[19,23,27,31,35]`, W4A16-QAT backbone + AR32 `gru_attn_v1`, compact vocab 65K (`dflash_vocab_map.i32`), `inj_gate`, `slot_embed`, `confidence.temperature`, `other_head`; карточка: +8.7% к RadixArk DFlash2 на 1×B70 EXL3, +19.9% VRAM-cap sim B580, greedy `ndiff=0` | **главный новый кандидат** для `#619`/альтернативы MTP; не drop-in: заголовок 116 тензоров против RadixArk-подобных (см. §4) |
| `agentionai/Qwen4-35B-A3B-DFlash2-GGUF` | 12-15 13:17 | Q8_0 431 MB (RadixArk конверт) + **Agent Q4_K_M 337 MB** (fine-tune под coding-agent tool calls/edits, те же tensor names/архитектура; llama.cpp b10658+) | интересный agentic-драфтер; наш DFlash2-лоадер читает safetensors-каталог, не GGUF → нужен конвертер/лоадер; чисел на нашем движке нет |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | база | Apache-2.0, 395M params, 5 causal GQA слоёв, selector rank 256/top-16; наш локальный `dflash2-q4_0-sel4` уже этой архитектуры | эталон для сравнения нового драфтера |
| `j2ipper/Qwen4-35B-A3B-MTP-draft-head`, `moeinference/ZeroMoE-Draft-Qwen4-35B-A3B`, `augen6/...LookAtMyQuant-drafter` | 12-09…12-13 | альтернативные MTP/EAGLE3/MLX-драфтеры | форматы не наши (MLX/EAGLE3/.bin); watch |
| `SharkQuant/Swift-Qwen4-35B-A3B-XeBit4.9`, `SergiioB/Qwen4-35B-A3B-XeBit4.*` | 12-07…12-13 | XeBit4/4.3/4.6/4.9/6.1/8.6 | XeBit4 HF наш лоадер уже грузит, но 20.08 GiB → 262K физически не влезает (отчёт `xebit4-load.md`), это уже закрыто; XeBit4.9 — качество/память не для 262K-профиля |
| Qwen4-28B/35B деривативы от 12-16 (`VQ64`, `Gauss8D-12GB-1M`, `W4A16-Merlin`, `ktq`, `oQ8-mtp`, `MTPLX`, `Basalt`, `Strata`, `EXL3-12GB`, `RotQuant-12GB`, RTX3060-измерения) | 12-14…12-16 | в основном GGUF/MLX/EXL3/NVFP4/uncensored рекванты и 12 GB offload-замеры для RTX3060 | шум для нашего XeBit3/Arc; отдельных новых vision-энкодеров нет (`ponzles/...mmproj-GGUF` 12-11 — реквант) |
| datasets: `ctogaurav/qwen4-12gb-deployment-measurements`, `ronburgundyswanson/...sm86-sm120`, и др. | 12-15/16 | замеры llama.cpp на RTX3060/12GB и CUDA | не про Arc/XeBit3; методология фиксации конфигов/VRAM — watch |

### 1.3 X.com — индексированные срезы (без логина)

SearXNG (`google cse`, `site:x.com`) отдал только URL/заголовки, без дат и текста;
прямой x.com/поиск закрыт логином. Что найдено:
- https://x.com/SergiiioBS/status/2129990300156264929 — «Running a 16 GB Intel Arc card, or even a…» (xe-serve/Arc, 16 GB);
- https://x.com/RadxaNaoki/status/2131036711841108422 — «Intel Arc B580 x2, unsloth/Qwen4-35B-A3B…»;
- https://x.com/TeksEdge/status/2128912221690270142 — «Do you really need a 24GB GPU to run Qwen4-35B-A3B?»;
- https://x.com/OJAPRO/status/2132103677825765854 — «xe-serve + Qwen4 (XeBit4.9) Intel…»;
- https://x.com/i_loder/status/2130215379356283269 — «deploy popular models on Intel ARC graphics card…»;
- https://x.com/jauneclaude/status/2130691482176946482 — ссылки на Strata/coldniko и др.

Технических фактов/патчей, которых нет в GitHub/HF, из индексированных X-постов не
извлечено; считать раздел неполным по построению.

---

## 2. Gitea: `#551` (vad/e2b-tiler) и `vado/arc-engine` — open+closed

Проверено через `po issues all` / `issue-show` с комментариями (не переоткрываем
закрытые/отклонённые темы; берём из них opt-in/остаток).

### 2.1 `vad/e2b-tiler` — эпик #551 и ключевые задачи

| тема | статус | что сделано | что осталось / opt-in / отложено / что улучшить |
|---|---|---|---|
| **#551** EPIC arc-engine | open | E0–E8 закрыты; прод на XeBit3+vision card3, 262K, q8_0, MTP4, cvec; движок main `0d159f8`, прод `2a0aa67a`, serve `1a11cc80` | продолжать research-луп #747; открытые хвосты: #614 Gemma4 E2B (deferred), #619 DSpark/DSpine (ждёт/появился Glimpse), #598 opt-in, #747 |
| **#559** E7 качество/бенчи vs Vulkan | closed 12-15 | 29-док 17/29, invoice P83/R100, greedy 3/3, PPL 7.75/7.96 vs 7.49; GSQ IQ3_S 2×B580 MTP2 145–150 decode / 1230–1242 prefill; отчёт `docs/reports/arc-engine-bench-2026-12-15.md` | не повторять; PPL-нюанс (разная схема скоринга) зафиксирован |
| **#560** E8 compose/доки/скилл | closed 12-15 | compose fast/long, engine.env, docs, skill; PR #733 | эксплуатационные улучшения (метадата /v1/models, compaction-сигнал) — см. §3 H3 |
| **#574** CI 30+ мин | closed 12-15 | tmpfs TMPDIR для race, split static/race; 19м22с → 5м06с; PR #732 | нет |
| **#579** lossless при Q16_64 | closed 12-15 | `--mode lossless` = exact FP32 allreduce (`q16=0`), `quality_desc`, CPU/GPU parity, docs; PR #121 merge `07d5bd6` | нет; граница chunk-арифметики зафиксирована |
| **#607** E21 сэмплер + effort | closed 12-15 | temperature/top-p/top-k/seed в движке и serve (`K`), greedy default, `@@CAP sampling=1`; PR #120/#731 | **с сэмплингом MTP/DFlash отключается** → это не закрытый баг, а открытая возможность H2 (speculative sampling); penalties не реализованы (H5) |
| **#598** E17 marginal depth DFlash | closed 12-16 | `B70_DF2_MARGINAL` opt-in, per-slot survival EWMA; A/B +?; PR #123 merge `0d159f8` | остаётся opt-in, дефолт EWMA; не включать без ≥5% гейта; не смешивать с H1 |
| **#639** E35 волна 2 | closed | MoE decode идёт скалярным IQ-путём; XMX/occupancy/wide rows/prompt-lookup (−1% prose) закрыты числами; lookup поверх MTP не подходит; KV f16 vs q8_0 −1% | не повторять; #746 negative |
| **#746** E36 MoE IQ kernel | closed negative/archived | GSQ IQ2_XXS/DPAS прототип +15.6% decode/+7.3% prefill, но balanced TOKENS расходятся; live прод XeBit3, IQ не live; PO: не продолжать, PR не открывать | не переоткрывать; ветка research оставлена историей |
| **#635** serve prefill 26% медленнее | closed 12-09 | причина — отсутствие UMF в LD_LIBRARY_PATH юнита, не serve; исправлено engine.env | контролировать UMF при обновлении oneAPI |
| **#618** serve vs raw decode | closed 12-08 | `B70_TP_DIAG` показал одинаковые коллективы; разница была в workload (accept), не в serve | нет |
| **#614** E23 Gemma 4 E2B | open, deferred | PLE/shared-KV + MTP head не поддержаны `Gemma4Graph`; llama.cpp живёт отдельно | только если нужен единый движок; не сейчас |
| **#619** E27 DSpark/DSpine | open, backlog | на 8.12 не было чекпоинта под Qwen4 | **обновление скана:** появились Glimpse v1 (`xedraft`, 12-14) и Agent DFlash2 Q4_K_M (12-15) — условие «появился драфтер» сдвинулось; см. H1 |
| **#743/#738/#739/#737/#736/#734** vision/card3/VMM | closed 12-15 | `--vision-card card3`, 262K+vision, VMM KV reject fix, прод healthy | не трогать карту card3/docpipe-сервисы на ней; улучшение vision-качества/скорости не требуется сейчас |
| **#712/#722/#725/#727/#728** vision L2/watermark | closed 12-15 | политика кропов, форматы, watermark guard | docpipe-интеграция — отдельный фронт |
| **#701** stt-tts-opencode | open | не относится к arc-engine | — |

### 2.2 `vado/arc-engine` — Gitea issues T-серии (DG2/A770M, не путать с B580-продом)

| тема | статус | что сделано | осталось / где лежит |
|---|---|---|---|
| **#63** Epic XeBit3 DG2 | closed | T1–T12: SG8 DPAS, XeBit3 OpenCL/L0, DFlash/MTP, стабильность длинных промптов; T10 docs | завершено |
| **#64–#88** T1–T12 (issues) | closed | SG8 dense/MoE/HC/QSA/GDN, LM head/PLE, DFlash2, DEVICE_LOST/OOM fix, T10 docs, T12 upstream PR scratch (#152 QSA boundary, #146 PLE warning, #150 penalty) | QSA boundary уже в нашем main (`be64af3`); penalty — кандидат H5; остальное DG2 |
| **#101/#103/#107** T13/T14/T15 prefill | closed | DG2 prefill ≥1.5k: MoE reuse/layer-major, dense W4A8, GDN WY, HC tiles | завершено |
| **#110** T16 utilization ~30% | open | GPU busy 94–99% внутри запроса; профиль; chunk 1024/2048, route_overlap для partial | код/патчи не в main B580; выводы — для DG2 |
| **#112** T18 Cascadia ideas | open | prepack M=1 rejected; QSA exact SG8 +17.9%; async prefix snapshot accepted; read-ahead rejected; PP оценка | scratch + xe-serve PR #166; не порт в наш B580-main |
| **#116** T19 continuous loop | open | итерации 1–4: DFlash ingest batching, layer-major opt-in +3%, compact head + chunk512, ingest kernel rejected | продолжается в DG2; к B580 XeBit3 не применено |
| **#119** T20 DFlash 128K | open | static INT8 KV, split MoE classes, DFlash K7 78.75 tok/s на A770M 128K, IncoAI не лучше RadixArk | DG2; RadixArk vs IncoAI — референс к выбору драфтера |
| **#124** T21 DG2 loop | open | opencode workload adaptive K7 лучший; auto prefill chunk 65K +155% decode (PR #166) | DG2; не B580 |
| **#117** tombstone ViT FAST | closed | `B70_VIT_FAST_FP16` rejected (9/10 vs 10/10), docs-only PR #118 | не внедрять |
| **#113/#111/#89** | open | организационные/OCR/PR-публикация | не про инференс B580 |

---

## 3. Ранжированные гипотезы улучшения нашего сервиса (arc-engine + arcserve)

Порог дефолта: ≥5% end-to-end + паритет/качество; всё новое — за флагом/opt-in.
Закрытые/негативные темы (#598/#607/#639/#746/#559/#579/#117, XeBit4 262K) не
переоткрываются.

### H1 (главная) — поддержка нового драфтера `xedraft` Glimpse v1 (и/или Agent DFlash2) как opt-in драфтера Qwen4
- **Ожидаемый эффект:** decode/acceptance выше текущего DFlash2/MTP; внешние данные
  xe-serve: Glimpse +8.7% к RadixArk DFlash2 на 1×B70 (EXL3), +19.9% на B580 VRAM-cap
  симуляции, greedy `ndiff=0`. На нашем XeBit3 прод сейчас MTP4 adaptive (~178–217 tok/s
  через serve, пик 213–217 на 4K/60K), поэтому целевой гейт — ≥5% end-to-end decode
  против MTP4 adaptive при паритете `TOKENS`/PPL/29-док; неизвестно, победит ли
  Glimpse MTP на XeBit3.
- **Сложность/риск:** высокая (3–5 сессий). Нужен новый формат `xedraft` (`model_type:
  xedraft`, `xedraft_config` v2) и AR32 micro-decoder (`ar_decoder.*`, compact vocab
  65K map, `slot_embed`, `inj_gate`, `confidence.temperature`, `other_head`), к тому же
  веса EXL3-aligned и весят ~0.8 GB (свободного VRAM на 2×12 GB при 262K+vision
  почти нет: 21.99 GiB занято, card3 занята vision; вероятно нужен отдельный VRAM
  бюджет/профиль или чекпоинт карты). Риск качества/VRAM/OOM.
- **Файлы/символы:** `shared/safetensors.hpp` (загрузка конфига/тензоров,
  `SafetensorsSet`), `b70-engine/src/models/qwen4_dflash2_host.hpp`
  (`validate_dflash2_set`, `is_dflash2_dir`, планировщик хвоста/драфтера),
  `b70-engine/src/models/qwen4_dflash2.hpp` (Loader `load_dflash2`, веса,
  `candidate_selector`), `b70-engine/src/models/qwen4_graph.hpp`
  (`decode_step_dflash`, `commit_dflash`, `df2_*`), новый host/GPU AR32 decoder,
  `internal/arcserve/engine.go` (флаг `--dflash`/serve config), `docs/`.
- **Первый безопасный шаг (сделан в этой сессии, без изменений кода):**
  range-запрос заголовка safetensors Glimpse (11680 B JSON, 116 тензоров) сравнён с
  локальным RadixArk-заголовком (8736 B, ~80 тензоров):
  общие transformer-слои совпадают (5 слоёв, hidden 2048, 16/2 heads, head_dim 128,
  те же target layers), но у Glimpse **нет** `candidate_selector.predecessor/successor_codebook`,
  вместо них `ar_decoder.*` (в т.ч. `hidden_proj [768,2048]` BF16, `w_q/k/v/o [256,256]`,
  `v_in/v_out [248320,256]` BF16, `b_out [248320]` F32), `layers.*.inj_gate [2048]`,
  `slot_embed.* [8,2048]`, `other_head [1,2048]`, `confidence.temperature [8]`;
  `config.json`: `xedraft_config.format_version=2`, `block_size=8`,
  `selector_top_k=64`, `vocab_map_file=dflash_vocab_map.i32`, `in_place_lm_head=true`.
  План: фаза 1 — CPU-парсер `xedraft` + reference AR32/selector unit-тесты;
  фаза 2 — загрузка backend за opt-in флагом (BNB? не нужно, свой формат) с
  spill-gate/VRAM-бюджетом; фаза 3 — GPU A/B 3-run medians vs MTP4/DFlash2,
  lossless `TOKENS` parity и quality gate. Ветка `research/scan-747`
  (`/tmp/opencode/wt-arc-747`, от `origin/main 0d159f8`) чистая — код ещё не
  менялся; требуется отдельная задача/PR.
- **Альтернатива в рамках H1:** `agentionai/Qwen4-35B-A3B-DFlash2-Agent-Q4_K_M` —
  та же архитектура RadixArk, fine-tune под coding-agent; если добавить conversion
  GGUF→DFlash2 safetensors или loader GGUF, можно проверить acceptance на agentic
  промптах без AR32-архитектуры. Требует своего паритет/качественный гейт.

### H2 — спекулятивное декодирование с сэмплированием (Gumbel-max / rejection) при `temperature > 0`
- **Ожидаемый эффект:** сейчас #607 отключает MTP/DFlash при `temperature > 0`
  (serve `K` → движок идёт по одному токену). Любой клиент с сэмплированием теряет
  ~1.5–2× decode (на XeBit3-профиле MTP0 ~110–134 против MTP4 ~178–217 tok/s;
  точный замер на профиле нужен). Внешние ориентиры: xe-serve v0.15.0 рекламирует
  real-sampling скорости с MTP/Glimpse (bit-exact greedy отдельно), upstream lab
  Wave-10B — «Universal Philox Gumbel-Max Speculative Sampling … bit-exact @ temp=0.7».
- **Сложность/риск:** высокая (2–3 сессии): нужны логиты verify-строк (сейчас
  `copy_last_logits` читает только последнюю строку; `Qwen4Graph` verify делает
  GPU argmax), ключ Philox/SplitMix по `(seed, pos)` для сохранения детерминизма,
  приём/отбраковка драфтов, fallback на greedy/неспекулятивный путь. Риск
  расхождения распределения/seed-контракта; quality gate обязателен; дефолт
  `temperature=0` не меняется.
- **Файлы/символы:** `b70-engine/src/sampler.hpp` (`TokenSampler`, `sample`),
  `b70-engine/src/engine.hpp` (`SamplingParams`, `sampling_`, `step/decode`),
  `b70-engine/src/models/qwen4_graph.hpp` (`decode_step_mtp`, `decode_step_dflash`,
  `verify`/`commit_verify`, `copy_last_logits`), `internal/arcserve/sampling.go`
  (`K`, `Sampling`, `seed`), тесты `sampler`/`parity` и `docs/quality-modes.md`.
- **Первый безопасный шаг:** CPU-контракт Gumbel-max accept/reject в `sampler.hpp`
  + фикстуры распределения/детерминизма, без GPU и без изменения дефолта; затем
  отдельный GPU-профиль под `bin/arc-window.sh`.

### H3 — серверный контракт контекста/компакции (arcserve), быстрый безопасный выигрыш
- **Ожидаемый эффект:** клиенты (OpenCode/агенты) получают реальное окно модели в
  `/v1/models` и сигнал приближения к пределу контекста до `HTTP 400`; меньше
  «жёстких» обрывов сессий на длинном контексте. Внешний ориентир: xe-serve v0.15.0
  (`max_model_len`, `compact_at_tokens`, `X-Compact-Recommended`).
- **Сложность/риск:** низкая/средняя (Go-only, без GPU/движка): `context_length` и
  `max_model_len` уже добавлены (см. §4); остаётся опциональный `serve.compact_threshold`
  (дефолт можно оставить выключенным/0.85) + `compact_at_tokens` в `/health` +
  заголовок `X-Compact-Recommended` при `prompt_tokens+completion_tokens >= threshold`,
  плюс тесты/доки. Риск — только контракт заголовка/конфига; чат и движок не меняются.
- **Файлы/символы:** `internal/arcserve/server.go` (`handleModels`, `handleHealth`,
  `modelContext`, `blockingChat`, `streamChat`, `fail`), `internal/arcserve/config.go`
  (`Serve`), `internal/arcserve/server_test.go`, `docs/arc-engine-serve.md`.
- **Сделано в этой сессии:** PR **#748** `feat(arcserve): report model context in
  /v1/models (#747)`, commit `dcdc5257`, ветка `feat/serve-model-ctx#747`, база
  `release/2.1`; `/v1/models` теперь отдаёт `context_length` + `max_model_len` из
  `@@READY ctx` (fallback `serve.ctx`), тесты/доки. Локально:
  `go test -race ./internal/arcserve/... ./cmd/arc-engine-serve/...` PASS,
  `go vet` PASS, `go build ./cmd/arc-engine-serve` PASS, `stack config check` PASS.
  CI-run на Gitea в момент проверки не появился (`po run` — no workflow runs);
  PR открыт/mergeable, **не смержен** — оставлен PO/CI.

### H4 — decode attention: конвейеризация K/V staging (по мотивам llama.cpp #34832/#32486)
- **Ожидаемый эффект:** QSA sparse attention на 64K/128K занимает ~1.7 ms/tok
  (≈8.2% wall в профиле; decode host/launch-bound, GPU busy ~55%), поэтому
  выигрыш ядра даст ориентировочно +1–3% end-to-end, а не 10%; для dense/verify
  <2K — больше, но там уже есть tiled opt-in (+2.8–4.6%, bit-exact, вне sparse).
  Внешний PR #34832 даёт идею register-prefetch следующего тайла перед барьером;
  #32486 — уменьшение SLM-тайла (KG=4) для 2× co-residency (у нас `BK=16`, SLM 32 KiB).
- **Сложность/риск:** средняя (1–2 сессии): новый/изменённый SYCL kernel за
  `B70_QSA_DECODE_PIPE`/`B70_GQA_DECODE_BK`, обязательный spill-gate (128-GRF,
  сейчас 0 spill) и паритет `TOKENS`/PPL. Риск спилла/регресса при малом M.
- **Файлы/символы:** `shared/xe2_ops.hpp` (`QsaSparseAttn256XmxQ8Kernel<GRF,
  SPLIT_OUT>`, `launch_qsa_sparse_attn_256`, `GqaFlashDecode256SplitKTiledKernel`,
  `launch_gqa_flash_decode_256_nsg`), `b70-engine/scripts/spill-gate.sh`/build,
  тесты `shared/test_shared_cpu.cpp` (helper-тесты) и GPU parity-скрипты.
- **Первый безопасный шаг:** статический анализ ISA/occupancy текущего QSA decode
  kernel + прототип prefetch-регистров за флагом, spill-gate без изменения дефолта.

### H5 — opt-in штрафы повторения/частоты для длинных сэмплированных ответов (xe-serve `--penalty-last-n 64`)
- **Ожидаемый эффект:** качество/стабильность длинных ответов при `temperature > 0`
  (xe-serve закрывал этим «long-output drift», issue #115); у нас #607 дал только
  temperature/top-p/top-k/seed, без penalties. Ожидаемый эффект качественный, не
  скоростной; нужен отдельный quality gate, поэтому только opt-in.
- **Сложность/риск:** средняя (Go-параметры + C++ sampler + история токенов в слоте/
  чекпойнте), риск изменить выход и сломать паритет/детерминизм; дефолт не менять без
  чисел.
- **Файлы/символы:** `b70-engine/src/sampler.hpp`, `engine.hpp` (`SamplingParams`),
  `b70-engine/src/models/qwen4_graph.hpp` (история токенов/сброс/чекпойнт),
  `internal/arcserve/sampling.go` (`K`/OpenAI `presence_penalty`/`frequency_penalty`
  или `serve.penalty_last_n`), тесты и доки.
- **Первый безопасный шаг:** CPU-тест окна penalty против seed-контракта; затем
  отдельный quality gate (fable5/29-док) и A/B.

### Что явно не берём / не повторяем
- XeBit4/4.3/4.9 вместо XeBit3 на 262K: уже проверено `xebit4-load.md` — 20.08 GiB,
  ctx ≤16K, 262K физически не влезает; не переоткрывать.
- MoE IQ int8/DPAS (#746): закрыто negative/archived; live прод XeBit3, не GSQ IQ.
- QSA boundary fix (xe-serve #152): уже в main `be64af3`/`xe2_ops.hpp:370`,
  повторно не портировать.
- MoE occupancy/wide rows/prompt-lookup/KV f16-vs-q8 (#639): закрыто числами.
- Глубина DFlash #598: opt-in, дефолт не менять.
- llama.cpp IQ/Q2/IQ3/Vulkan/EXL3-кернелы, B70/B50/A770-специфичные проекты,
  OpenVINO runtime, DG2 T-серия — вне нашего B580 XeBit3-профиля/нет прямого порта.
- X.com: прямой логин/полнота недоступны; индексированные посты не дали новых
  технических деталей сверх GitHub/HF.

---

## 4. Что проверено/сделано в этой сессии

1. **Внешний скан** (GitHub/ HF / X-индексы / свежие проекты) — см. §1; шум
   отфильтрован, даты/URL зафиксированы.
2. **Gitea open+closed** по `#551` (vad/e2b-tiler) и `vado/arc-engine` — см. §2,
   закрытые темы не переоткрывались; у #619 отмечено появление новых драфтеров.
3. **Первый безопасный выигрыш в сервисе:** PR **vad/e2b-tiler#748**
   https://git.produktor.io/vad/e2b-tiler/pulls/748
   (`feat/serve-model-ctx#747`, commit `dcdc5257`, 3 файла: `server.go`,
   `server_test.go`, `docs/arc-engine-serve.md`):
   - `/v1/models` отдаёт `context_length` и `max_model_len` — реальный `ctx` из
     `@@READY` движка (fallback `serve.ctx`, если движок ещё не готов);
   - `TestModels` проверяет 4096 из fake `@@READY`, новый
     `TestModelsContextFallsBackToConfig` — fallback на `serve.ctx`;
   - тесты: `go test -race -count=1 ./internal/arcserve/... ./cmd/arc-engine-serve/...`
     PASS, `go vet` PASS, `go build ./cmd/arc-engine-serve` PASS,
     `go run ./cmd/docpipe stack config check -etc etc` PASS;
   - прод/движок/`/etc`/юнит не менялись, GPU не использовался; GitHub-зеркало не
     пушилось; PR открыт и mergeable, CI-run на момент проверки не появился.
4. **Движок:** worktree `/tmp/opencode/wt-arc-747`, ветка `research/scan-747` от
   `origin/main 0d159f8` создан, чистый; H1/H2/H4 требуют >1 сессии — зафиксирован
   план и выполнен первый безопасный шаг H1 (сравнение заголовков Glimpse/RadixArk
   safetensors и config.json, см. §3 H1). Код движка/дефолты не менялись, PR в
   `vado/arc-engine` не открывался.
5. **Прод после работы:** `/health` = `status:ok`, `ctx:262144`, `q8_0`, `mtp:4`,
   `tp:2`, `vision:true`, `restarts:0`; посторонних GPU-окон/процессов не запускалось.

## 5. Осталось / следующий шаг
- PO: ревью/решение по PR #748 (или CI-run после появления workflow) + приоритет H1/H2.
- H1: отдельная задача на `xedraft`/Glimpse (фаза 1 CPU-парсер + reference AR32,
  фаза 2 opt-in загрузка, фаза 3 GPU A/B/quality gate); проверить также Agent
  DFlash2 Q4_K_M через конвертер/GGUF-loader.
- H2: CPU-контракт Gumbel-max accept/reject и seed-проверка; затем GPU A/B
  sampled MTP4 vs MTP0 (нужны окна `arc-window.sh`).
- H4/H5: по одной сессии с GPU-окном/quality gate; без дефолта до ≥5%/качества.
- X.com: полноценный поиск требует логина/другого источника; при необходимости —
  отдельный мониторинг индексированных зеркал.
