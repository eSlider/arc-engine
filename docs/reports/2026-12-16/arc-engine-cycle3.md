# #758 — research: arc-engine цикл 3 + проверка DFlash2-v1 (`omkardamame/Qwen4-35B-A3B-DFlash2-v1`)

Дата: **2026-12-16 10:06–10:25 UTC**. База: `vado/arc-engine` `origin/main`
`f764c50` (AOT G21, 18 флагов, `B70_SPEC_VERIFY_FAST=1` в проде). Работа в
`/tmp/opencode/wt-arc-758` (ветка `research/cycle3-758`, от `origin/main`,
чистая — код не менялся). Основной worktree не трогался. GPU-окно одно:
`arc-window.sh --tag arc758-ab` (367 с); после окна прод:
`arc-engine` active, `/health` `status=ok`, `ctx:262144`, `mtp:4`, `tp:2`,
`vision:true`, `restarts:0` (проверено 10:16:52Z). GitHub-зеркало не пушилось.

---

## 1. DFlash2-v1: скачивание, формат, совместимость с лоадером

### 1.1 Что скачано

| | DFlash2-v1 | RadixArk DFlash2 (наш текущий) |
|---|---|---|
| HF repo / dir | `omkardamame/Qwen4-35B-A3B-DFlash2-v1` → `/tmp/opencode/dflash2-v1-758/` | `/mnt/2TB/projects/models/qwen4-gsq/dflash2-q4_0-sel4` |
| HF `sha` | `ea628ae40ed0dc61395d3eff04c3fd308a0fc282` (lastModified 2026-12-16T07:51:36Z) | — |
| `model.safetensors` | 790,326,328 B, **safetensors**, BF16 | 790,326,312 B, safetensors, BF16 |
| sha256 weights | `eb888c58d532679e30c080e8deaf8eba8973100316753d2951bcdaa7d88eb12c` | `c2924f9b47ffdb9bba89953ee4c57d2c0250046ace4dd6ad4ce1a273d0c82952` |
| sha256 config | `a4c2da2f9d899b8c67761200f10ec2bd51e571e10bd1734207c6fa411cdc1288` | (свой config.json) |
| Тензоры | **81**, **395,158,784** params | 81, 395,158,784 params |
| Квант | BF16 (loader по умолчанию → `q4_0_p`, как RadixArk) | BF16 |

Конфиг v1 — та же геометрия Qwen4 DFlash2: 5 слоёв, hidden 2048, intermediate
6144, 16/2 головы, head_dim 128, sliding 2048, vocab 248320, `block_size=8`,
`target_layer_ids=[19,23,27,31,35]`, `mask_token_id=248077`, GQA, conv k=2/g=16,
selector rank 256/top-16, RoPE theta 1e7, `rms_norm_eps=1e-6`, `is_causal=true`.
Отличия конфига — только метаданные/лишние ключи: `draft_vocab_size=248320`,
`max_position_embeddings=1048576`, `layer_types` (5×sliding),
`rope_scaling`/`rope_parameters` (`rope_type=default`, `use_fope=false`),
`model_type=qwen3`, `specforge_artifact` (`format=sglang`), `num_target_layers=null`.

**Проверка нашим валидатором (C++, `shared/safetensors.hpp`):**
`is_dflash2_dir()` = true для обоих; `validate_dflash2_set()` PASS для обоих
(81 тензор, 395,158,784 params, точные имена/формы/BF16); сравнение тензоров:
`meta_diffs=0`, `name_diffs=0`; побитово совпал только `hidden_norm.weight`
(frozen по карточке), остальные 80 тензоров — новые веса (fine-tune).
**Конвертация не нужна; движок грузит каталог напрямую через `--dflash`.**

Лог загрузки v1 (окно, TP2, ctx 262144 q8_0 balanced cvec):
`81 tensors, 395158784 params, weights=q4_0_p, codebooks=q8_0 (rank 0),
taps=[19,23,27,31,35]+1, tap rows cap=2048, VRAM=0.49 GiB over 2 rank(s)`;
`Loaded ... mtp=0 spec=dflash2(k=7) | VRAM=18.48 GiB | 14.97s` (RadixArk: те же
0.49 GiB, 18.48 GiB, 15.44s; MTP4: 18.99 GiB). VRAM-проблем нет; DFlash-1
использует на 0.51 GiB меньше MTP4.

Карточка v1: on-policy BF16 distill Qwen4 (2.46M токенов coding-agent
транскриптов + rollouts), TIES warm-start; заявлено на RTX 5070 Ti:
multi-tool agent `407.9 tok/s` (86% accept / 5.1) vs Radix `303.5` (+34.4%),
6-workload mean `+8.7%`, BFCL `79.2%`. **На нашем профиле эти цифры не
воспроизвелись (см. §2).**

---

## 2. GPU A/B (XeBit3, ctx 262144, q8_0, balanced, cvec, TP2, одно окно `arc758-ab`)

Окружение как прод: 18 `B70_*` флагов + `B70_SPEC_VERIFY_FAST=1`,
`B70_SPEC_SAMPLING=1` для sampled, `B70_DF2_STATS=1` для accept-статистики
DFlash; движок `/tmp/opencode/arc755/build/b70_engine` (md5 совпадает с прод
`ec700d2d...`, `f764c50`). Промпты: nat/prose — `jobs_ab.json` (seeds 1..3,
gen 512, T=1.0/top_p=0.95/top_k=20); coding — 3 Go coding tasks
(`jobs_coding.json`, seeds 1..3 = 9 джобов, gen 512); greedy — 4 raw + 3 coding
tasks (`jobs_greedy_all.json`); lossless parity f16 ctx8192 gen128 (`jobs_diag`).
Драйвер `/tmp/opencode/dflash2-v1-758/enginedrv`; логи
`/tmp/opencode/dflash2-v1-758/logs/`, анализ
`/tmp/opencode/dflash2-v1-758/analysis.txt`.

> Важно: в #755 DFlash-плечо запускалось с `B70_SPEC_SAMPLING=0` (это
> single-step sampled, не DFlash spec), отсюда «DFlash ~112». Здесь для
> DFlash правильно `B70_SPEC_SAMPLING=1`; RadixArk sampled = 122.82 nat/prose
> (близко к #749 124.49), v1 = 135.94.

### 2.1 Sampled, nat/prose (6 jobs, medians)

| плечо | nat tok/s | prose tok/s | all tok/s | accept med | Δ vs MTP4 | Δ vs Radix |
|---|---:|---:|---:|---:|---:|---:|
| MTP4 adaptive (prod) | 152.13 | 153.23 | **152.68** | 56.1% | — | — |
| RadixArk DFlash2 | 142.14 | 119.40 | **122.82** | 33.7% | −19.6% | — |
| **DFlash2-v1** | 152.28 | 125.86 | **135.94** | 35.8% | **−11.0%** | **+10.7%** |

Per-job v1: nat_s1 140.87 (37.2% / AL2.37), nat_s2 152.28 (42.5% / 2.66),
nat_s3 161.18 (45.4% / 3.01), prose_s1 125.86 (31.7% / 1.78), prose_s2 131.02
(34.3% / 1.93), prose_s3 113.54 (28.9% / 1.71). Против #755 MTP 159.51 v1 =
−14.8%; в том же окне MTP 152.68 (обычный разброс).

### 2.2 Sampled, coding-agent (`jobs_coding.json`, 3 tasks × seeds 1..3 = 9)

| плечо | coding median tok/s | accept med | Δ vs MTP4 | Δ vs Radix |
|---|---:|---:|---:|---:|
| MTP4 adaptive | 195.08 | 68.4% | — | — |
| RadixArk DFlash2 | 247.10 | 67.5% | +26.7% | — |
| **DFlash2-v1** | **249.39** | **67.2%** | **+27.8%** | **+0.9%** |

По задачам (median seeds 1..3): task1 Radix 226.09 / v1 233.48 (+3.3%),
task2 282.29 / 285.26 (+1.1%), task3 219.64 / 220.00 (+0.2%); accept v1 vs
Radix: task1 63.2 vs 61.8, task2 77.9 vs 79.6, task3 58.8 vs 60.7 — паритет,
без заявленного скачка 86% vs 62%. **Заявленный на coding-agent выигрыш v1
над Radix не подтверждён (+0.9% median, <5% гейта).** Обе DFlash-версии
заметно быстрее MTP4 именно на coding задачах (AL ~5–6 против ~2.6 tok/step).

### 2.3 Greedy, prod profile (7 jobs; coding 3 + raw 4)

| плечо | coding greedy tok/s (3) | all greedy median (7) | accept med |
|---|---:|---:|---:|
| MTP4 adaptive | 244.34 (235.48/244.97/244.34) | 244.97 | 72.2% |
| RadixArk DFlash2 | 365.24 (309.67/365.24/425.57) | 425.57 | 81.2% |
| **DFlash2-v1** | **385.65** (333.52/385.65/406.34) | 406.34 | 79.7% |

Coding greedy: v1 vs Radix +7.7%/+5.6%/−4.5%, median **+5.6%**; overall median
ниже из-за 4 коротких raw-джобов (Radix 425.57 vs v1 406.34; v1 vs MTP4 +65.9%).
g_short/g_prose/g_rep упираются в ~507–518 tok/s (генерация 128).

### 2.4 Паритет / качество / VRAM

- **Greedy q8_0:** `radix == v1` **7/7** (включая coding tasks); `mtp == v1`
  4/7 (различия в g_nat prefix 27 и coding_gtask1/2 prefix 25/133 — тот же
  известный q8_0 M-batch эффект, что и у Radix).
- **Sampled q8_0 coding:** `radix == v1` **9/9**; nat/prose 3/6 (различия
  после ~370 токенов из-за разной adaptive глубины/q8 verify).
- **Lossless f16 sampled ctx 8192 gen128:** `nospec == mtp == radix == v1`
  **3/3** (nat_s1, nat_s1_repeat, nat_s2), длина 128/128; детерминизм
  repeat == seed1.
- **Качество fable5/код:** verify идёт целевой моделью, выход v1 bit-exact
  равен Radix на 9/9 coding sampled и 7/7 greedy; lossless f16 == no-spec
  3/3 → регрессии качества нет.
- **VRAM:** v1 18.48 GiB (drafter 0.49 GiB/2 ranks) = RadixArk 18.48 GiB,
  MTP4 18.99 GiB; та же cvec, `--slots 1` (arcserve всегда передаёт `--slots 1`;
  DFlash несовместим с `--mtp>0`/`--slots>1` по дизайну); `--vision-card card3`
  не затронут (код не менялся, путь VISION отдельный; DFlash экономит 0.51 GiB
  относительно MTP4). Fallback: убрать `dflash`/`spec` → дефолт MTP4.

### 2.5 Гейт / решение

- **Гейт ≥5% к прод-MTP4/RadixArk на coding-agent — НЕ ПРОЙДЕН:** v1 к Radix
  +0.9% sampled (coding), +5.6% greedy (coding) — ниже 5% на основном sampled
  профиле; к прод-MTP4 overall **−11.0%** (nat/prose), на coding +27.8%
  (но Radix даёт +26.7% — эффект DFlash-архитектуры, не v1).
- **Решение:** дефолт не менять (MTP4 adaptive). Код/PR не требуются: формат
  drop-in, `validate_dflash2_set`/`is_dflash2_dir` уже принимают v1; для
  opt-in DFlash-профиля (`serve.mtp 0`, `serve.dflash=/path`,
  `serve.spec 7`) v1 — предпочтительнее RadixArk на нашем профиле
  (+10.7% nat/prose, паритет coding/greedy, тот же VRAM, те же токены), но
  это отдельное решение PO, не дефолт. PR в `vado/arc-engine` не открывался
  (кода нет); ветка `research/cycle3-758` = `f764c50` (clean).

---

## 3. Свежий внешний скан цикла 3 (после 2026-12-16 08:00 UTC) + Gitea

### 3.1 GitHub (gh api search/issues, commits)

| источник | время UTC | суть | применимость |
|---|---|---|---|
| llama.cpp **#34791** | 09:04 | `convert: fix Qwen4 DFlash draft vocabulary export` (converter, super() в Qwen4 handler) | только экспорт конвертера, не runtime; наш safetensors-лоадер не затронут |
| llama.cpp **#34643** | 09:49 | SYCL: не записывать mul_mat с host-waiting gemm в SYCL graph (иначе abort) | у нас нет SYCL graph record; watch |
| llama.cpp **#34343** | 09:53 | SYCL dim-3 broadcast в `mul_mat` (+180 test-backend-ops, A770) | покрытие/тесты, не perf |
| llama.cpp **#34074** | 09:13 | `load_tensors`: отключать mmap prefetch на oversized моделях | наш XeBit3 грузится ~15 с; идея только для memory-pressure/больших шардов |
| llama.cpp **#34869** | 10:15 | `MADV_POPULATE_READ` на Linux (анти-thrash при mmap/Qwen4 на 24GB RAM) | PLE/mmap load — низкий приоритет, прод RAM хватает |
| llama.cpp **#31206** | 10:14 | `/v1/completions logprobs` недетерминированы на SYCL iGPU MoE, seed не фиксирует | подтверждает наше преимущество: наш sampler/seed детерминирован |
| llama.cpp **#33130** | 09:59 | `moe-cache`: дедуп физических expert banks для looped MoE | не про нашу 41-слойную Qwen4 MoE; watch |
| llama.cpp **#34886** | 09:12 | opt-in pinned host memory pool для prompt-cache state | идея для host checkpoint, не сейчас |
| llama.cpp **#32303** / #26460 / #32813 / #34428 | 08:39–09:44 | disk cache / KV FA disabled / HIP KV / Vulkan Apple | не наш профиль |
| repos: **sfumato-ai/seppia** (09:31), **Ninnix/q36** (10:15) | 09:31–10:15 | CUDA Qwen4/Inkling (seppia: code DFlash2 906 vs MTP 787 tok/s); Vulkan/Metal q36 adaptive 2–8 MTP | внешнее подтверждение: code-нагрузка любит DFlash2; не SYCL/Arc; кода для B580 нет |
| **SergiioB/xe-serve**, **b70-optimization-lab** | последние 15.12 16:52 / 16.12 06:45 | новых коммитов после 08:00 нет; v0.15.0 без изменений | новых идей нет |

### 3.2 HuggingFace (после 08:00 UTC)

- `omkardamame/Qwen4-35B-A3B-DFlash2-v1` — 07:51 (объект задачи), проверен §1–2.
- После 08:00 в поиске DFlash/MTP/XeBit — только кванты/чужие драфтеры:
  `VND3200/...DFlash2` (09:47, AMD/RDNA4), `nondescriptusername/...Loom-gfx1150`
  (10:15, AMD MTP), `aidevgen/*` GGUF (08:43, failed-quality-gate), uncensored
  MLX/EXL3/GGUF-поток; `immanuelpeter/Qwen4-35B-A3B-Vision` (08:09, известен).
  Новых XeBit3/Glimpse/Xe2-драфтеров/энкодеров под наш профиль нет.

### 3.3 X.com / Gitea

- X.com напрямую без логина недоступен; через SearXNG-сниппеты свежие посты:
  Strata 0.2.32 Qwen4-35B-A3B (206 tok/s 16GB; Arc Pro B70 198/114 tok/s),
  vLLM X-тред («Qwen4-35B-A3B flies on single Arc Pro B70 in llama.cpp»), поля
  про Arc/Strata — новых технических патчей/подходов для нашего B580 нет;
  раздел неполный по построению.
- Gitea `vad/e2b-tiler`: `#756` closed (выкат `f764c50` + `FAST=1`), `#758`
  open, `#619`/`#614`/`#551` open; `#757`/закрытые не переоткрываем.
  `vado/arc-engine`: #63–#124 без новых (DG2-серия; B580 не трогаем).

---

## 4. Гипотезы цикла 3 (3–5, с эффектом/риском/файлами)

### H3 — QSA union builder + reduce + launch fusion (#750 остаток)
- **Эффект:** `qsa_attn` 0.55–0.84 мс/шаг (2.8–4.4% wall); для +1% e2e нужно
  −32% `qsa_attn`; union kernel ~22–25% и reduce ~12% времени `qsa_attn`;
  слияние/один reduce может дать +0.3–0.8% e2e (больше на 128K), bit-exact V1.
- **Риск:** средний–высокий: новые/слитые SYCL kernels за флагом, spill-gate
  0 новых, GPU unit M=1..8.
- **Файлы:** `shared/xe2_qsa_v2_kernels.hpp`, `shared/xe2_ops.hpp`,
  `b70-engine/tests/qsa_sparse_attn_xmx_gpu_test.cpp`.

### H4 — ~260K prefill/indexer guard
- **Эффект:** надёжность на верхней границе 262K; в llama.cpp #34326 abort
  `-fsycl-id-queries-range=int` при `ubatch×depth` > 2^31. Наш статический
  расчёт: TP2 дефолт prefill_mb_cap=512, `max_blocks=262144/4+1=65537`,
  QSA score launch `M×scan_w×16 = 512×65536×16 ≈ 0.54B` work-items
  (≈4× запас до 2^31); TP1 default M=1024 → ~1.07B (≈2× запас). На прод-конфиге
  клиффа нет, но нет и fail-closed проверки при override
  `B70_TP_PREFILL_CHUNK`/ctx > 262K.
- **Риск:** низкий (host guard + тест; без изменения арифметики).
- **Файлы:** `b70-engine/src/models/qwen4_graph.hpp` (prefill chunk),
  `shared/xe2_ops.hpp` (launch helpers), тесты; следующий шаг — guard + опц.
  GPU-тест prefill ~260K.

### H5 — opt-in `penalty_last_n` (xe-serve `--penalty-last-n 64`, #607 остаток)
- **Эффект:** стабильность длинных sampled-агентских ответов, меньше
  повторений/дрейфа; скорость не растёт (качественный gate).
- **Риск:** средний: меняет распределение/детерминизм → только opt-in +
  quality gate (fable5/код/29-док), история токенов слота/checkpoint.
- **Файлы:** `b70-engine/src/sampler.hpp`, `engine.hpp` (`SamplingParams`),
  `b70-engine/src/models/qwen4_graph.hpp`, `internal/arcserve/sampling.go`,
  тесты/доки.

### H6 — opt-in coding-agent DFlash2-v1 профиль (новое, по итогам §2)
- **Эффект:** на coding-задачах DFlash2-v1 median 249.39 tok/s vs MTP4 195.08
  (+27.8%), токены 9/9 == Radix; на nat/prose v1 +10.7% к Radix, но −11.0% к
  MTP4. Дефолт MTP4 не менять; для `serve.dflash` opt-in v1 — лучший из
  проверенных DFlash2 (тот же формат/VRAM, без кода). Пример конфига:
  `serve.mtp 0`, `serve.dflash /path/to/DFlash2-v1`, `serve.spec 7`, fallback —
  вернуть `mtp 4` + пустой `dflash`.
- **Риск:** низкий (только конфиг/доки/решение PO); переключение требует
  рестарта и теряет MTP на общем чате.
- **Файлы:** `README.md`/`docs/` (arc-engine), конфиг/доки `arcserve` в
  `e2b-tiler` (не дефолт).

### H7 — load/PLE mmap prefetch под памятью (llama.cpp #34074/#34869)
- **Эффект:** в основном время загрузки/защита от thrash; наш load ~15 с,
  RAM хватает → низкий приоритет; watch.

---

## 5. Прототип / остаток

- **Код не менялся:** главный результат — DFlash2-v1 drop-in совместим,
  паритет/VRAM в норме, но гейт на дефолт не пройден; PR не нужен.
- **Артефакты:** `/tmp/opencode/dflash2-v1-758/` (модель 754 MiB BF16,
  `config.json`, `check.cpp/check`, `enginedrv`, `jobs/`, `logs/`,
  `analysis.txt`, `analyze/`), `/tmp/opencode/arc758-ab/window.log`,
  worktree `/tmp/opencode/wt-arc-758` (чистый, `research/cycle3-758`).
- **Остаток:** PO — решение по opt-in coding-agent профилю (H6: DFlash2-v1
  вместо MTP4 только для `serve.dflash`-плеча, не дефолт) и приоритету
  H3/H4/H5; H4 — добавить host guard/GPU-тест 260K; H5 — penalty last_n +
  quality gate; H3 — union/reduce fusion за флагом. `#619`/`#551` —
  краткие комментарии с результатами.
