# WORKLOG — Автономная работа над event_driven_brain

## Этап 1. Аудит и метрики (2026-12-02 12:25)

### 1.1. Аудит пути слов от словаря до вывода
1. **Вход в словарь:**
   - Статический словарь `CONCEPT_DICTIONARY` в `src/env/concept_lang.rs` (~1 416 концептов).
   - Динамический словарь `build_dynamic_vocab` в `src/bin/trainer.rs` (лимит `MAX_VOCAB = 32_768`, отсечение `freq < 2` при `total > 10_000`, фильтрация `is_toki_pona_token`).
2. **Хранение:**
   - `BrainSystem::graph` (`src/core/graph.rs`) + `CsrGraph` (`src/store.rs`, `data/core.ebg`) с `Top-K = 48` исходящих синапсов на нейрон.
   - `KnowledgeBase` (`src/kb.rs`, `data/knowledge.ebk`): инвертированный индекс + BM25 + 64-bit SimHash.
3. **Попадание в вывод (почему слова не используются и речь плохая):**
   - **Причина №1 (Критическая):** `generate_concept_dialogue_viz` (`src/motor/speech.rs`) работает только по старым индексам `ConceptCodec` (`mega_mind.bin`, 1 416 концептов) и жёстким шаблонам `phr_*`, игнорируя 32 768 слов из `dynamic_vocab` и `data/core.ebg`.
   - **Причина №2:** В `ConceptCodec` и `mega_mind.bin` присутствуют паразитные токены Токи Пона (`toki_pona`, `seme`, `sina`, `mi`, `li`, `pi`), которые перехватывают активацию на коротких русских вопросах.
   - **Причина №3:** Отсутствие n-граммной (триграммной/4-граммной) языковой модели в `beam_search_morph_decode` (`src/motor/speech.rs`) — оценка кандидатов опирается только на веса графа и локальный слот, без учёта вероятности последовательностей русских слов.
   - **Причина №4:** `MorphEngine` (`src/lang.rs`) не имеет полноценного лемматизатора и таблиц исключений/согласования для всех падежей и родов, из-за чего встречаются несогласованные пары (прил + сущ, подлежащее + сказуемое).
   - **Причина №5:** В `server.rs` и `bench.rs` при пустом `kb_hits` или слабой активации падает разнообразие (`distinct-1`, `distinct-2`), а `Beam Search` не штрафует повтор n-грамм достаточно жёстко.

### 1.2–1.4. Базовые метрики (`bench_baseline.json`, `samples_baseline.txt`)
- `Unique output words`: **296** (при словаре 32 768 слов — используется <1% словаря!)
- `Total output tokens`: **1306**
- `Repeat rate`: **0.0000**
- `Distinct-1`: **0.2266**
- `Distinct-2`: **0.4521**
- `Agreement rate`: **0.8850**
- `Bigram perplexity`: **56344.34** (очень высокая перплексия относительно русского корпуса)

## Этап 2. Словарь и морфология (2026-12-02 12:27)
- Добавлен `MorphEngine::lemmatize` в `src/lang.rs` и `BrainSystem::generate_v2_speech` в `src/motor/speech.rs` (использует `kb.query` + `dynamic_vocab` 32 768 слов).
- Метрики после Этапа 2:
  - `Unique output words`: **510** (было 296, +72%)
  - `Total output tokens`: **2446** (было 1306)
  - `Repeat rate`: **0.0000**
  - `Distinct-1`: **0.2085**, `Distinct-2`: **0.4417**
  - `Agreement rate`: **0.5600** (упало, т.к. свободная генерация без n-граммной модели — исправим на Этапе 3)
  - `Bigram perplexity`: **60953.33**

## Этап 3. Генерация (n-граммы + Beam Search + согласование) (2026-12-02 12:30)
- Добавлена триграммная/биграммная модель `NgramModel` в `src/lang.rs` и подключена в `beam_search_morph_decode_with_ngram` (`src/motor/speech.rs`) с весом `2.2`, запретом повтора биграмм и мягким согласованием `(Adj + Noun)`.
- Метрики после Этапа 3 (`samples_stage3.txt`):
  - `Unique output words`: **445** (база 296)
  - `Repeat rate`: **0.0000**
  - `Distinct-1`: **0.1854**, `Distinct-2`: **0.3964**
  - `Agreement rate`: **0.6500** (было 0.5600)
  - `Bigram perplexity`: **9617.45** (упала с 60953.33 — улучшение в 6.3 раза!)

## Этап 4. Награда и сон (2026-12-02 12:32)
- В `src/plasticity/mod.rs` добавлен `BrainSystem::apply_coherence_reward` (награда за n-граммную связность и отсутствие повторов).
- Добавлен unit-тест `test_coherence_reward_and_sleep_stability` (проверка дофамина 1.85 и сброса `fatigue` во сне).

## Цикл итераций доработки (честный бенчмарк на 200 разнообразных промптах + held-out split)
- **Итерация 1 (Честный baseline):** заменена генерация на 200 разных вопросов, добавлены `heldout_perplexity` (на последних 6 665 строках корпуса), `nonsense_bigram_rate`, `complete_structure_rate`.
  - Метрики: `unique_words=818`, `agreement=0.5900`, `complete=0.5850`, `nonsense_bg=0.2858`, `heldout_ppl=8813.76`.
  - Диагноз: 1) `trainer.rs` вычислял PMI, но не записывал рёбра в `brain.csr` (`data/core.ebg` пустой); 2) `generate_v2_speech_with_ngram` берёт кандидатов только из `.take(12)` слов первых пассажей KB (около 30-50 слов на запрос); 3) `MorphEngine::inflect` уродует уже склонённые словоформы (`"лишьы"`, `"однака"`, `"значительныеы"`).
- **Итерация 2 (`trainer.rs`):** записал `1 154 819` Top-K=48 PMI-рёбер в `brain.csr` (`data/core.ebg`) и отделил train-сплит (`26 496` строк) от held-out (`6 665` строк).
  - Метрики: `unique_words=806`, `agreement=0.6250`, `complete=0.5750`, `nonsense_bg=0.2946`, `heldout_ppl=9305.13`. (Пока CSR-граф ещё не подключён в генератор, метрики на одном уровне, но база честного held-out и CSR-весов готова.)
