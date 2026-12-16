# Fused QSA indexer + top-k + contiguous window expand — feasibility on 2× Arc B580

Issue: `vad/e2b-tiler#778` (epic #551). Research/feasibility; **no engine code,
no prod default/config change** (docs-only PR). Branch `research/qsa-fused-topk#778`
from `origin/main` `16ec20c`.

**Verdict: negative feasibility.** Точный fused `score+top-k` без score-buffer на
нашей XMX-раскладке (`k=512` блоков, 16 запросов/lane) не помещается в
регистры/SLM и не даёт ожидаемого ≥5 % e2e: на прод-профиле top-k — это
≈47–55 % `qsa_indexer`, т.е. **1.1 % / 2.1 % / 3.3 % / 5.1 % prefill wall** на
16K/33K/66K/133K prompt; даже теоретически «бесплатный» fused score+top-k даёт
≤4.75 % на 66K и требует почти нулевой стоимости top-k на 133K, чтобы достичь
5 %. Микробенч оптимизированного top-k (точный паритет `top_blocks`) даёт лишь
1.18–1.58× (e2e <1 %). EXPAND=12 не нужен качественно (#779 golden зелёный) и
стоит +20–30 % wall по attention. c0ven #326/#325 применим, но ceiling ≤1 % wall
на прод-профиле — не в #778. Прототип не строился, дефолт не менялся.

## 1. Аудит нашего QSA indexer/top-k пути

Модель Qwen4-35B-A3B XeBit3: `num_hidden_layers=40`, `full_attention_interval=4`
→ **10 QSA-слоёв**, `indexer_n_heads=4`, `indexer_head_dim=128`,
`indexer_kpool=4`, `indexer_budget/top_k=2048` токенов → `n_top_pool = top_k/kpool
= 512` пулов-блоков (блок = 4 токена). TP=2: каждый ранк считает свои
10 QSA-слоёв (rank0 профилируется, `prof_for_rank(r) r==0`,
`qwen4_graph.hpp:5370`).

Прод-флаги (`e2b-tiler/etc/arcserve/engine.env`): `B70_QSA_IDX_XMX=1`,
`B70_QSA_IDX_DECODE_SCALAR=1`, `B70_QSA_ATTN_XMX=1`, `B70_QSA_ATTN_XMX_V2=1`,
`B70_MTP_SHARE_QSA_INDEX` default on; `B70_QSA_SCORE_CHUNK=0` (single-shot),
`B70_IDX_POOL_FP8=0` (F16 pool).

### Где пишутся/читаются scores и top_blocks

- `qwen4_graph.hpp:324` `d_idx_scores` — `[prefill_mb_cap, score_w]` FP32;
  allocation `:3850`: `score_w = qsa_chunk.cap ? cap : max_blocks`.
  При ctx 262144 `max_blocks = 262144/4+1 = 65537`, `prefill_mb_cap=512`
  → **134.2 MiB/ранк** FP32 score-буфера (single-shot). `d_top_blocks`
  `[512, 512]` int32 (`:3851`), `n_top_pool=512`.
- Запись scores (prefill `M>=32`, prod XMX, non-tree, F16 pool, 4 heads):
  `qwen4_graph.hpp:5908-5918` → `launch_qsa_score_128_impl` →
  `launch_qsa_q_f16_convert` (two-plane F16 Q) + `QsaScore128XmxKernel`
  (`shared/xe2_ops.hpp:7774`, launch `:7994`). Скор =
  `1/sqrt(128) * Σ_h max(dot(q_h,k_b),0)`: 16 query-строк на 16 lane
  (lane = запрос), 8 SG/WG, SG = 4 tile ×8 блоков, WG = 256 блоков ×16
  query-строк; MatC DPAS 8×16, FP32; SLM-транспонирование 8.5 KiB, запись
  `scores[m*stride + g]` только для видимых `g < comp_rel`.
- Decode/verify `M<=8`: `launch_qsa_score_128_decode_scalar`
  (`shared/xe2_ops.hpp:8020`) — scalar IEEE-порядок по lane/head; XMX small-M
  tombstone (`:8105`), prod на scalar. Tree (DDTree verify) — отдельный scalar
  путь, в fast-профиле prefill не участвует.
- Чтение scores (single-shot): `launch_qsa_topk_blocks_impl`
  (`shared/xe2_ops.hpp:8393`, launch `:8453`) — 1 WG=256 потоков на строку,
  4 прохода 8-битного MSB-radix (256-bin SLM hist, atomic на каждый элемент)
  + финальный scatter-проход: **1 запись + 5 чтений** score-строки, точный
  tie-rule (наименьший block id) и ascending output. Для `M<=8` prod идёт в
  `launch_qsa_topk_blocks_decode_persg` (`:8293`, 512 потоков на строку,
  32 SG ×256-bin hist), но WG = M (1..8), т.е. сильная недогрузка Xe-ядер.
- E28 chunked путь (`B70_QSA_SCORE_CHUNK>0`): score по чанкам `cap`, кандидаты
  + `launch_qsa_merge` (`:8475-8609`, доказательство эквивалентности
  `qsa_topk_chunked_ref`), в prod `cap=0`.
- Потребитель: `run_qsa_block_rank` → `launch_qsa_sparse_attn_256<Q8>`
  (`qwen4_graph.hpp:6346/6354/6381/6389`). XMX prefill: `launch_qsa_tile8_union`
  (`shared/xe2_ops.hpp:9571`) собирает union 8 соседних query-строк, cap
  `qsa_tile8_union_cap = 8*n_top_pool = 4096` блоков (`:346`), затем
  `QsaSparseAttn256XmxQ8Kernel`/V2; scalar fallback читает `top_blocks`
  напрямую (`:8692/8934/9060`). `B70_MTP_SHARE_QSA_INDEX` default on уже
  переиспользует top-k шага 0 для draft j≥1 (`qwen4_graph.hpp:6068`, `:6103`).

### Почему точный fused top-k без score-buffer не проходит

- `n_top_pool=512`: XMX-score раскладывает 16 запросов по lane и 256 блоков
  на WG-grid-узел (`n_gx=ceil(stride/256)`). Глобальный top-512 требует
  cross-WG reduce; локальный top-k по 256 блокам ничего не отсеивает
  (`256 < 512`). Per-row состояние 512×(score+idx)=4 KiB ×16 строк = **64 KiB
  SLM** + K/Q/транспонирование; в регистрах (256 GRF/поток) 512 значений на
  строку при lane=строка невозможны. Streaming heap/bitonic на lane требует
  transpose в SLM и O(k log k) обновлений на каждый tile — дороже текущего
  memory-radix.
- Альтернатива без буфера — пересчёт scores в каждом radix-проходе — умножает
  XMX compute на 4–5× и тоже хуже.
- Реальный bottleneck — не запись/чтение как таковое, а сам top-k kernel:
  микробенч показывает **69–74 %** времени `score+topk` на top-k при
  136–190 ГБ/с против 334–432 ГБ/с у score; он ограничен throughput SLM
  atomics (одна atomic на каждый элемент ×4 прохода), а не только полосой.
  Поэтому «fusion» без изменения алгоритма выбора не убирает эту работу.

### Contiguous window EXPAND=12

У нас top-k уже выбирает **4-токенные блоки** (`kpool=4`). Окно 12 токенов
вокруг выбранного блока = ±1–2 блока → union растёт ~2–3× (до 12288 блоков
при `n_top_pool=512`), текущий `union_cap=4096`; при переполнении
`launch_qsa_tile8_union` **молча обрезает** запись по `union_cap`
(`shared/xe2_ops.hpp:9655`), т.е. ломается точность выбора. Нужны 3× буферы
`union_*` и рост `qsa_attn` (уже 14–16 % prefill wall) в ~2–3× → регресс
+20–30 % wall. Качественного дефицита нет: golden #779
(`/tmp/opencode/longctx-golden-779/summary.yaml`, 2026-12-16T23:06Z):
LLM-suite 8 кейсов, `exact_recall=1`, `decoy_rate=0`, `miss_cases=0`, включая
`twohop-contradiction` 64K, held-out NIAH 64K, NIAH 16K/128K/262K. EXPAND=12
не нужен и вреден по скорости.

### c0ven #326/#325 (reuse K-блоков между query-группами)

`QsaScore128XmxKernel` грузит K-пул на каждую 16-query группу
(`n_qb=ceil(M/16)` раз). По байтам HBM score-ядра K — ~80 % трафика
(Q-две-плоскости в основном L2-хиты), т.е. K-reuse структурно применим
(loop interchange / K-tile в SLM на 2 query-группы), но:
- нужен +64 KiB SLM на WG (сейчас 8.5 KiB) → occupancy падает; 16 MatC/поток
  (4 tile ×4 head) уже занимают регистры, бесплатно удвоить query-группы
  нельзя;
- при score-доле **0.60 / 0.92 / 1.45 / 2.21 % wall** (16K/33K/66K/133K)
  halving K-трафика даёт ceiling ≤0.3–0.9 % prefill wall; c0ven #326 на
  2×B60 сам дал −1.37 % TTFT, ниже гейта; #325 — host-селектор без замеров.
Вывод: в #778 не смешивать; отдельная future-задача только если score-доля
вырастет.

## 2. Профиль 16K/33K/66K/133K (prod flags)

Окно `arc-window.sh --tag qsa-778-prof-1` (353 s, rc=0). Бинарь
`/root/projects/arc-engine/build/b70_engine`, md5
`21b7eb4120ac17f0c4180ae61f836004` (AOT G21). Env — прод `engine.env` flags;
`b70-engine/scripts/prof-prefill.sh --cards 0,1 --ctx 262144 --kv q8_0 --mode
balanced --mtp 0 --model XeBit3 --ple ngram_int8_row128.bin` (без cvec/vision,
prefill-only). Промпты — doc-корпус, фактические токены из `@@IDS`:
16306 / 33136 / 65668 / 132694 (внутренние метки скрипта 4k/60k; не путать).

| prompt, tok | steps | wall ms/step | qsa_attn ms (%wall) | qsa_indexer ms (%wall) | launches/step |
|---|---:|---:|---:|---:|---:|
| 16 306 | 8 | 578.00 | 81.22 (14.05 %) | 16.83 (2.91 %) | 6079.9 |
| 33 136 | 17 | 588.85 | 86.99 (14.77 %) | 24.16 (4.10 %) | 5930.3 |
| 65 668 | 33 | 636.57 | 100.00 (15.71 %) | 39.05 (6.13 %) | 5976.0 |
| 132 694 | 65 | 765.81 | 120.29 (15.71 %) | 70.07 (9.15 %) | 6119.8 |

Микробенч (1×B580, те же kernels, `B70_QSA_IDX_XMX=1`,
`B70_QSA_IDX_DECODE_SCALAR=1`, JIT; M=256/512; stride=ctx/4 блоков):

| ctx (blocks) | M=256 score / topk ms | topk share | M=512 score / topk ms | topk share |
|---|---:|---:|---:|---:|
| 16K (4096) | 0.0627 / 0.1537 | 71.0 % | 0.1088 / 0.3087 | 73.9 % |
| 32K (8192) | 0.1091 / 0.2536 | 69.9 % | 0.2037 / 0.5152 | 71.7 % |
| 64K (16384) | 0.2042 / 0.4768 | 70.0 % | 0.3997 / 0.9070 | 69.4 % |
| 128K (32768) | 0.4012 / 0.9021 | 69.2 % | 0.7838 / 1.7638 | 69.2 % |
| 262K (65536) | 0.7885 / 2.0771 | 72.5 % | 1.5542 / 3.8420 | 71.2 % |

Топ-k BW 136–190 ГБ/с; score (K+scores) 334–432 ГБ/с.

Оценка доли top-k в реальном prefill-шаге (средний stride за prompt = L/8
блоков; 8 micro-batch×10 слоёв = 80 launches top-k/шаг; профиль даёт
~485–515 launches/step `qsa_indexer`, что согласуется; линейная
аппроксимация M=256: topk ≈ 0.045 + 2.65e-5·stride мс,
score ≈ 0.02 + 1.15e-5·stride мс):

| prompt, tok | avg stride | top-k ms/step | top-k %wall | top-k share indexer | score %wall | score+topk %wall |
|---|---:|---:|---:|---:|---:|---:|
| 16 306 | 2038 | 7.9 | 1.37 % | 47 % | 0.60 % | 1.97 % |
| 33 136 | 4142 | 12.4 | 2.11 % | 51 % | 0.92 % | 3.03 % |
| 65 668 | 8208 | 21.0 | 3.30 % | 54 % | 1.45 % | 4.75 % |
| 132 694 | 16587 | 38.8 | 5.07 % | 55 % | 2.21 % | 7.28 % |

Вывод по prefill: на прод-профиле 60K top-k — 3.3 % wall, даже идеальный
бесплатный fused score+top-k даёт 4.75 % < 5 %. На 128K top-k = 5.07 % wall,
но score-часть (K/Q чтения + DPAS) не исчезает (~2.2 % wall), так что
реальный fused ≤ ~5 % только у порога; на 16–33K потолок 2–3 %.

Decode/verify: микробенч 60K (stride 22381): M=8 score 0.0934 / topk 0.0561
ms/layer (topk 37.5 %); ранее измеренный M=5: score 0.0617 / topk 0.0582
(topk 48.5 %). `qsa_indexer` в prod decode ~1.1–1.37 мс/шаг при ~13.7–14 мс/шаг
(≈8–10 % wall) → top-k ≈3–4 % шага; полностью убрать top-k даёт <5 % на
типичном 60K. На 128K indexer ~2.0 мс/шаг — top-k ~4–5 % шага, но decode идёт
скалярным путём (`B70_QSA_IDX_DECODE_SCALAR=1`), prefill XMX-fusion его не
затрагивает.

## 3. Проверка альтернативы: быстрый top-k kernel (микробенч)

Как проверить нижнюю границу стоимости top-k без полного fused, реализован
standalone GPU-микробенч (не в движке): тот же 4×8-bit exact radix, но 16
реплик 256-bin SLM-гистограммы (снижение atomic contention) + unroll-4
чтений; `top_blocks` **бит-в-бит совпадает** с прод-kernel на random + tie
входах. Окно `arc-window.sh --tag qsa-778-fasttopk` (~30 s):

| ctx | M=256 old → new (ms) | speedup | M=512 old → new (ms) | speedup |
|---|---:|---:|---:|---:|
| 16K | 0.1562 → 0.1124 | 1.39× | 0.3142 → 0.1994 | 1.58× |
| 32K | 0.2581 → 0.2058 | 1.25× | 0.5331 → 0.3766 | 1.42× |
| 64K | 0.4951 → 0.4212 | 1.18× | 0.9631 → 0.7430 | 1.30× |
| 128K | 0.9662 → 0.7866 | 1.23× | 1.8901 → 1.4235 | 1.33× |

parity=OK во всех 8 случаях. Т.е. даже точный fast-top-k без fused даёт
e2e-выигрыш <1 % на 64–128K (при top-k доле 3–5 % wall); до гейта ≥5 %
не хватает. Полноценный fused-прототип на XMX/ESIMD требует другого
алгоритма выбора (streaming top-k с state в SLM/global) и не оправдан по
цене/выигрышу в рамках #778.

## 4. Вердикт, артефакты, остаток

- **Прототип движка не строился** (feasibility отрицательная по числам:
  точный fused top-k при `k=512` не помещается в XMX-раскладку; ceiling
  ≤4.75 % wall на 66K, ~5 % на 133K только при нулевой стоимости top-k;
  достижимый fast-topk даёт 1.2–1.4× ядра = <1 % e2e). AOT G21 /
  `verify-aot.sh` не запускались, т.к. кода движка нет; spill-gate не менялся.
  Прод-дефолты, `/etc`, `dist`, `docpipe` не тронуты.
- Артефакт: docs-отчёт `docs/qsa-fused-topk-778.md` в ветке
  `research/qsa-fused-topk#778` (от `origin/main` `16ec20c`), PR на ревью PO;
  `/tmp/opencode/qsa-fused-topk-778.md`. Raw scratch/логи окон удалены по
  cleanup-контракту.
- Качество: #779 golden (`longctx-golden-779/summary.yaml`) 8/8 LLM
  exact_recall, decoy 0, two-hop 64K/NIAH 16–262K — основание считать
  EXPAND=12 не нужным.
- Остаток/что изменит вердикт: (1) fused с иной структурой выбора (не radix
  по score-буферу, а потоковый top-k с состоянием в SLM/global и точным
  порогом) — большой kernel-проект, окупается только если top-k доля ≥~8–10 %
  wall (prompt >~200K или выше); (2) разделить/оптимизировать decode top-k
  (сейчас WG=M при M≤8) — отдельная мелкая задача, ceiling ~3–4 % decode;
  (3) c0ven key-reuse — отдельная задача с ceiling ≤1 % wall на текущем
  профиле; (4) при работе с 262K+ prefill можно вернуться к split/radix-11
  top-k, но после отдельного профиля и с гейтом.
