# #755 — research: arc-engine цикл 2 (внешний скан xe/xe2/B580 + улучшение инференса)

Дата: **2026-12-16 08:50–09:10 UTC**. База: `vado/arc-engine` `origin/main` `5272611`
(включает #749 sampled speculative, #750 opt-in QSA pipe, #754 opt-in xedraft).
Прод на момент работы: движок `arc-engine` active, `/health` `status=ok`, ctx 262144,
q8_0, balanced, mtp 4, tp 2, vision true, restarts 0. Прод-дефолты/юнит/`/etc`/
`docpipe.db`/чужие worktree не менялись; GPU-окна только через `bin/arc-window.sh`.
X.com напрямую без логина недоступен (см. §1.3). GitHub-зеркало не пушилось.

---

## 1. Внешний скан (свежее после 2026-12-16 02:00 UTC + открытые)

### 1.1 GitHub

| источник / URL | дата (UTC) | суть | применимость |
|---|---|---|---|
| llama.cpp **PR #32486** https://github.com/ggml-org/llama.cpp/pull/32486 | upd 12-16 03:41 | SYCL Xe2 fattn-dpas: F16-KV (env `GGML_SYCL_FA_DPAS_FP16_KG`) и re-tiled Q8_0 decode arms; автор: F16 KV на B-series стримит KV ~292 GB/s против ~519 GB/s GEMV, на 128K 8 GiB/token | только dense/f16 KV путь; у нас прод q8_0 sparse QSA + dense tiled уже opt-in; watch как референс, не порт |
| llama.cpp **PR #32058** https://github.com/ggml-org/llama.cpp/pull/32058 | upd 12-16 05:16 | `comm_exchange_fast()` V2 + stopgapp Intel oneAPI leak (level-zero #556) + nsm Xe2/B70 fix + fusion | идея TP-обмена close to our TP local reduce; прямой порт не нужен, leak-watch (наш прод restarts 0) |
| llama.cpp **issue #34326** | 12-16 03:08 | SYCL mid-prefill abort на 260096 токенах (127×ubatch): lightning-indexer launch превышает int id-query range | **релиабилити-чек для нашего ctx 262144**: проверить наши prefill-границы/indexer int32 на промптах ~256–260K (H4) |
| llama.cpp **issue #33941** | upd 12-16 06:47 | oneDNN BF16 GEMM недетерминирован между запусками; Qwen4-35B-A3B greedy self-KLD 0.008 | наша детерминированность — преимущество; не менять QA-контур на oneDNN |
| llama.cpp **PR #32733** (closed 03:16), #34145 (open 03:20), #30792 (CUDA 08:41), #34215 (closed 05:17) | 12-16 | XMX grouped_gemm_core merged; delay graph recording; CUDA native q8_0 KV FA; BF16 SSM_CONV/GDN | не про наш XeBit3/SYCL формат или CUDA-only |
| llama.cpp **issue #31195** (closed 00:53), #31369 (closed 00:53) | 12-16 | IQ codebook/XMX issue закрыт; SIGSEGV в oneAPI 2026.1 persistent device code cache | наш AOT G21 кэш не затронут; watch oneAPI |
| **SergiioB/xe-serve** | 02:00+ коммитов нет; v0.15.0 12-15 15:57 | без изменений после вчерашнего скана; Glimpse v1/EXL3/penalties уже учтены в #747/#754 | новых идей нет |
| **steveseguin/b70-optimization-lab** | 02:11–06:45 | Wave-21L/21M/21N/21O: DeepSeek-V4.1-Flash-1214 Q5_K prefill V6, lossless multi-hit MoE, MLA QTile, arcane-v2.1 release | всё про DeepSeek/EXL3/XeBit4/B70; Qwen4 XeBit3/MTP выигрыша нет |
| **intel/llvm** | 02:00+ коммитов нет | — | — |
| **intel/compute-runtime** | последний 12-15 19:30 (до окна) | ULLS copy engine LNL | системный слой, вне задачи |
| **openvinotoolkit/openvino** https://github.com/openvinotoolkit/openvino | 02:05–05:39 | Xe3p PA prefill/mixed tilings 512 GRF (#41074), mixed precision shared routed experts fusion (#40905), PagedAttention KV group sizes (#40965), fix per-channel KV misdetection at len=1 (#41140) | runtime не наш; идея mixed shared/routed expert fusion уже в нашем MoE; watch |
| **vllm XPU** | 02:28–08:41 | #74229 restore Triton top-k/top-p on XPU; #74887 Qwen3/3.5 MoE decode provider; #74518 MXFP4 W4A16; #74819 MXFP8 W8A16; #74892 XPU graph sleep; #74576 DeepSeek V4 | Python/Triton стек, не портируется в наш C++/SYCL; top-k/top-p идея у нас уже host sampler |
| **sglang XPU** | 03:03–08:29 | #52498 topk>1 speculative decoding с paged KV и XPU graphs; #53283 default MHA intel_xpu; #58110 consolidate XPU enablements; #56710 kv-canary | только общий ориентир; наш spec decode + QSA уже есть |
| новые проекты | 12-15/16 | `WelcomeToTheWeb/XeWay` (планы/конфиги для 2×B70, движок отдельно), `offbyonebit/arc-llama` (обёртка llama.cpp под Arc), `Danmoreng/xe-imagen`, `rakutuki/ArcHitecture` (Windows), `xigh/herbert-vk-q4` (Vulkan Arc/Gemma) | нет готового кода под наш XeBit3/Qwen4 B580; наш профиль не уступает заявленным B580-цифрам |

### 1.2 HuggingFace

| репозиторий | дата (UTC) | что внутри | применимость |
|---|---|---|---|
| `omkardamame/Qwen4-35B-A3B-DFlash2-v1` https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v1 | 12-16 07:51 | DFlash2 `block_size=8`, 5 слоёв, hidden 2048, 16/2 головы, head_dim 128, target layers `[19,23,27,31,35]`, mask 248077, BF16 754 MB; on-policy fine-tune под coding agents/tool calls; заявлено +8.7% к RadixArk (369.4 vs 339.8 tok/s на RTX 5070 Ti, accept 86%/5.1 на multi-tool) | **новый кандидат для #619/#554**: геометрия/`dflash_config` совпадают с нашим RadixArk-конвертом → вероятно совместим с DFlash2-лоадером; нужен A/B на нашем движке (ожидается качество/accept, не скорость vs MTP4) |
| `san-digital/Qwen4-35B-A3B-tokspur-DFlash2` | 12-16 02:27 | GGUF Q8_0 + safetensors DFlash2 (база Chris0105 Loop-Dflash2, Apple/Metal/llama.cpp) | GGUF-обёртка; наш лоадер читает safetensors; кандидат на сверку после v1 |
| `immanuelpeter/Qwen4-35B-A3B-Vision` | 12-16 08:09 | Tower+merger Qwen4 vision: 333 тензора, 27 слоёв, hidden 1152, merger 4608→2048 (2×2 grouping) | у нас vision уже нативным Qwen4 ViT/mmproj; новых улучшений качества/скорости не даёт |
| `GetAwen/...VQ64`, `aid-evgen/*GGUF`, `GCSA-AiLab/*Uncensored-MLX/GGUF`, `GazTrab/...Unbound-MLX-Q8-BF16-PLE-BF16-MTP`, `peterclift/...abliterated-Q6-Q8-vision-GGUF` и др. | 12-16 02:00–08:49 | рекванты/MLX/GGUF/uncensored/vision-мерджи | шум для XeBit3/Arc; отдельных новых XeBit3/xedraft/Glimpse после 02:00 нет (`SergiioB/Glimpse-Qwen4-35B-A3B` 12-14, уже в #754) |

### 1.3 X.com

Прямой поиск X требует логина; через локальный SearXNG (`site:x.com …`) после
02:00 релевантных новых постов не найдено (выдача — общие Arc/браузер/wikis).
Ограничение фиксируем: раздел неполный по построению; технических фактов сверх
GitHub/HF не извлечено.

---

## 2. Gitea open+closed — чтобы не повторять

Проверены `#755`, `#551`, `#747/#749/#750/#754`, закрытые/отклонённые
`#559/#560/#574/#579/#598/#607/#639/#746/#734–#743/#751/#753`, open
`#614/#619/#701` и `vado/arc-engine` (#63–#124).

| тема | статус | что сделано | что осталось / можно улучшить |
|---|---|---|---|
| #747 внешний скан цикл 1 | closed | скан + H1–H5 + `/v1/models` ctx (#748) | цикл 2 = #755 (этот отчёт) |
| #748 serve `/v1/models` ctx | closed | context_length/max_model_len | нет |
| #749 sampled speculative decode | closed | MTP sampled +29.1% vs base (143.49), DFlash +12.0%, lossless bit-exact | **остаток «skip argmax / early stop» реализован сейчас** (H1, +10.6%, PR #130) |
| #750 QSA decode pipe | closed (opt-in) | pipe kernel −4.6% qsa_attn, e2e +0.17–0.29%, default 0 | для +1% e2e нужно −32% qsa_attn; union ~22–25% + reduce ~12% + launch fusion — H3 |
| #754 xedraft/Glimpse | closed (opt-in negative) | loader+AR32+GPU runtime, 116.13 vs MTP 144.97, opt-in `--xedraft` | top-64/compact head/hints — research; дефолт не менять |
| #559/#560/#574/#579 | closed | качество/бенчи, compose/доки, CI, lossless q16 | не повторять |
| #598/#607/#639/#746 | closed | marginal depth opt-in, sampler, MoE волна 2, IQ negative/archived | penalties (H5) не реализованы; остальное закрыто числами/негативом |
| #734–#743 | closed | VMM KV fix, vision card3, 262K+vision | card3/docpipe не трогать |
| #614/#619/#701 | open | Gemma deferred; DSpark/DSpine ждёт драфтер; STT/TTS | #619: появился совместимый DFlash2-v1 (H2); #614/#701 не сейчас |
| vado/arc-engine #110/#112/#116/#119/#124, #63–#107 | DG2-серия/T-задачи, не B580 | open/closed DG2 | не порт в B580-прод; watch только как идеи |

---

## 3. Гипотезы для нашего сервиса (arc-engine + arcserve)

### H1 (сделано в этой сессии, принято) — sampled verify fast path (#749 remainder)
- **Суть:** в sampled-режиме verify не нужен GPU argmax (он считался + D2H + барьер,
  результат выбрасывался), а строки verify достаточно копировать/сэмплировать лениво
  по цепочке до первого отказа (после mismatch оставшиеся строки не нужны).
- **Реализация:** `B70_SPEC_VERIFY_FAST=1` (opt-in, default **0**):
  - `run_lm_head_logits_rank()` — только HC mix + LM-head GEMM, без argmax/D2H;
  - `sample_verify_chain_rank()` — row 0 всегда, row j+1 только если draft j+1 ещё
    проверяется; TP>1 — barьеры на строку, sampled токен вещается через
    `spec_sampled_host_`; счётчики сэмплера `pos0+row+1` сохранены → токены
    бит-в-бит как в #749;
  - MTP chain и DFlash chain; tree/DDTree и greedy не тронуты.
- **Эффект (замер):** MTP4 sampled median **144.29 → 159.51 tok/s (+10.6%)**;
  DFlash chain 109.95 → 111.96 (+1.8%). Паритет `tokens[]` 100% (см. §4).
- **Файлы:** `b70-engine/src/models/qwen4_graph.hpp` (+105/−8), `README.md`.
- **Статус:** PR **vado/arc-engine#130** смержен в `main` **`f764c50`**.

### H2 — новый DFlash2-драфтер `omkardamame/Qwen4-35B-A3B-DFlash2-v1` (для #619/#554)
- **Ожидаемый эффект:** выше acceptance/качество на coding-agent/tool-call сценариях
  (внешне +8.7% vs stock RadixArk на RTX; на нашем движке не проверено). Это не
  скорость против MTP4 (сейчас MTP4 159.5 vs DFlash 112), а качество/выбор
  драфтера для agentic-профиля и эксперимент #619.
- **Сложность/риск:** низкая–средняя (1 сессия): конфиг/тензоры совпадают с DFlash2
  (`block_size=8`, target layers `[19,23,27,31,35]`, hidden 2048, 16/2 heads, head_dim 128,
  mask 248077); нужен download в `/tmp`, `validate` нашим лоадером, GPU A/B
  (greedy+sampled, `TOKENS`/lossless parity, качество fable5/29-док).
- **Файлы:** `shared/safetensors.hpp`, `b70-engine/src/models/qwen4_dflash2*.hpp`,
  `internal/arcserve` (только если менять дефолт драфтера — не менять).

### H3 — QSA union builder + reduce + launch fusion (#750 остаток)
- **Ожидаемый эффект:** `qsa_attn` = 0.55–0.84 ms/step (2.8–4.4% wall); нужно
  −32% `qsa_attn` для +1% e2e. Union builder ~22–25% и reduce ~12% времени
  `qsa_attn`; слияние union в decode kernel / один reduce / объединение launch'ей
  может дать +0.3–0.8% e2e (и больше на 128K), без качества (bit-exact V1).
- **Сложность/риск:** средняя–высокая (2 сессии): новые/слитые SYCL kernels за
  флагом, spill-gate 0 новых, GPU unit bit-exact M=1..8.
- **Файлы:** `shared/xe2_qsa_v2_kernels.hpp`, `shared/xe2_ops.hpp`,
  `b70-engine/tests/qsa_sparse_attn_xmx_gpu_test.cpp`.
- **Когда:** если PO хочет следующий % e2e; выигрыш ограничен долей qsa_attn.

### H4 — prefill/indexer граница ~260K (релиабилити по мотивам llama.cpp #34326)
- **Ожидаемый эффект:** отсутствие abort/переполнения на длинных промптах у верхней
  границы 262K (у нас `max_ctx=262144`, ctx 262K + vision в проде); защита
  prefill chunk/indexer от int32 id-query range.
- **Сложность/риск:** низкая (проверка + тест + fail-closed guard/сообщение),
  средний риск только если реально есть переполнение.
- **Файлы:** `b70-engine/src/models/qwen4_graph.hpp` (prefill chunking),
  `shared/xe2_ops.hpp`/QSA indexer, тесты.
- **Первое:** CPU/статический анализ границ + GPU тест длинного промпта в окне.

### H5 — opt-in `penalty_last_n` (xe-serve `--penalty-last-n 64`, #607 остаток)
- **Ожидаемый эффект:** стабильность длинных sampled-ответов/агентских петель
  (штрафы повторения/частоты), качественный выигрыш; скорость не растёт.
- **Сложность/риск:** средняя: Go-конфиг/OpenAI-параметры + C++ sampler + история
  токенов слота/чекпойнта; меняет распределение → только opt-in + quality gate.
- **Файлы:** `b70-engine/src/sampler.hpp`, `engine.hpp` (`SamplingParams`),
  `b70-engine/src/models/qwen4_graph.hpp`, `internal/arcserve/sampling.go`.

---

## 4. Прототип: что проверено, числа, PR

Worktree `/tmp/opencode/wt-arc-755`, ветка `research/cycle2-755` от `origin/main`
`5272611`. Флаг `B70_SPEC_VERIFY_FAST` (default `0`), дефолты не менялись.

### GPU A/B (3-seed medians; окно `arc755-ab`, `bin/arc-window.sh`, 271 с)

XeBit3 ctx 262144 q8_0 balanced cvec TP2, MTP4 adaptive / DFlash spec7, sampled
T=1.0 top_p=0.95 top_k=20, seeds 1–3, nat+prose (512 gen; repeat исключён из медиан):

| плечо | nat tok/s | prose tok/s | all median | Δ vs base |
|---|---:|---:|---:|---:|
| MTP4 base (`FAST=0`) | 147.72 | 147.16 | **144.29** | — |
| MTP4 fast (`FAST=1`) | 161.93 | 163.87 | **159.51** | **+10.6%** |
| DFlash base (`FAST=0`) | 109.95 | 113.22 | 109.95 | — |
| DFlash fast (`FAST=1`) | 111.33 | 118.23 | 111.96 | +1.8% |

- Per-job MTP all→fast: nat_s1 142.61→157.03, nat_s2 136.27→153.19,
  nat_s3 152.82→166.82; prose_s1 148.37→165.75, prose_s2 145.96→161.99,
  prose_s3 123.58→142.05.
- **Паритет `tokens[]`:** `FAST=1` vs `FAST=0` бит-в-бит на **7/7** MTP-джобах
  (вкл. nat_s1_repeat) и **7/7** DFlash-джобах. В эталонном режиме lossless f16
  (ctx 8192, gen 128, nat_s1/nat_s1_repeat/nat_s2): `FAST=1` == `FAST=0` ==
  `B70_SPEC_SAMPLING=0` no-spec бит-в-бит **3/3** для MTP и **3/3** для DFlash.
  Качество/детерминизм: бит-идентичный поток токенов → паритет по построению.
- **AOT G21:** `scripts/build.sh` rc=0, `verify-aot: ... contains intel_gpu_bmg_g21 (AOT G21)`.
- **Spill-gate:** `18 images, 1874 kernels, 3 spilling, total spill 63488 B` — те же
  3 прежних (`GqaFlashAttn256Fa2Kernel` ×2 + `QsaSparseAttn256XmxQ8Kernel<128,false>`),
  **0 новых**. Новых GPU-ядер не добавлялось (только host-путь).
- **CPU-тесты:** `g++ -std=c++20 -O2 -ffp-contract=off -DB70_SHARED_HOST_ONLY
  shared/test_shared_cpu.cpp && ./test_shared_cpu` →
  `ALL SHARED CPU UNIT TESTS PASSED!` (с live-проверками).
- **Прод после окон:** `arc-engine` active, `/health` `status=ok`, ctx 262144,
  q8_0, mtp 4, tp 2, vision true, restarts 0. Прод-дефолты/юнит/`/etc` не менялись.
- **PR:** https://git.produktor.io/vado/arc-engine/pulls/130 →
  merged **`f764c50`** (commit `5ad3d77` + docs `7903a23`); `po scan` clean;
  CI workflow на ветке отсутствует (`po run`: no workflow runs); GitHub-зеркало не пушилось.

### Гейт/дефолт
+10.6% end-to-end при бит-идентичном паритете ≥5% → PR принят, но оставлен
**opt-in** (`B70_SPEC_VERIFY_FAST` default 0) — дефолт прод-профиля не меняем до
решения PO/следующего деплой-окна (включение в проде = `B70_SPEC_VERIFY_FAST=1` в
engine.env и штатный выкат движка).

---

## 5. Остаток / следующий шаг
- PO: решение о включении `B70_SPEC_VERIFY_FAST=1` в прод (выкат движка отдельным
  окном/задачей; сейчас прод на `87abae1d`, main `f764c50`); приоритет H2/H3/H4/H5.
- H2: скачать `omkardamame/...DFlash2-v1` в `/tmp`, проверить валидатором, GPU A/B
  против RadixArk DFlash2 + MTP4 (accept/качество), только затем думать о дефолте.
- H3: union/reduce fusion — 1–2 сессии, ожидаемый +0.3–0.8% e2e, качество bit-exact.
- H4: проверить верхнюю границу prefill ~260K (llama.cpp #34326).
- H5: penalties только с quality gate, opt-in.
- X.com: полноценный поиск требует логина; текущий срез неполный по построению.
- Артефакты: `/tmp/opencode/arc755/{build/b70_engine,logs/*,run-window.sh}`,
  `/tmp/opencode/arc755-ab/window.log`, `/tmp/opencode/arc755/pr-body.md`,
  `/tmp/opencode/wt-arc-755`.
