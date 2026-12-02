use crate::cortex::BrainSystem;
use crate::io::concept_codec::ConceptCodec;
use crate::io::text_stream::TextStreamCodec;
use crate::lang::{MorphEngine, NgramModel, Pos, SlotAutomaton};
use crate::types::sample_top_k_with_scores;
use crate::viz::server::TelemetryServer;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfidenceLabel {
    Fact,
    Association,
    Guess,
}

pub fn classify_confidence(kb_support: f32, active_count: usize) -> ConfidenceLabel {
    if kb_support >= 0.45 {
        ConfidenceLabel::Fact
    } else if active_count >= 2 {
        ConfidenceLabel::Association
    } else {
        ConfidenceLabel::Guess
    }
}

#[derive(Debug, Clone)]
pub struct DecodeState {
    pub concepts: Vec<String>,
    pub used_lemmas: HashSet<String>,
    pub automaton: SlotAutomaton,
    pub fatigue_acc: f32,
    pub score: f32,
}

impl DecodeState {
    pub fn new() -> Self {
        Self {
            concepts: Vec::new(),
            used_lemmas: HashSet::new(),
            automaton: SlotAutomaton::new(),
            fatigue_acc: 0.0,
            score: 0.0,
        }
    }
}

fn is_dangling_tail(low: &str) -> bool {
    matches!(
        low,
        "его" | "него" | "её" | "ее" | "неё" | "нее" | "их" | "них" | "им" | "ими" | "ним"
            | "ней" | "нём" | "нем" | "тем" | "том" | "это" | "то" | "того" | "этого" | "этом"
            | "этой" | "этих" | "этими" | "такой" | "таким" | "таких" | "свой" | "своя"
            | "своё" | "свои" | "своих" | "своим" | "своей" | "кого" | "чего" | "чему" | "кому"
            | "который" | "которая" | "которое" | "которые" | "которой" | "которого" | "которых"
            | "которым" | "он" | "она" | "оно" | "они" | "мы" | "вы" | "где" | "куда" | "откуда"
            | "почему" | "счёт" | "счет" | "довольно" | "очень" | "более" | "менее" | "наиболее"
            | "также" | "поэтому" | "всего" | "около" | "тыс" | "за" | "без" | "при" | "для"
            | "я" | "ты"
    )
}

fn is_incomplete_verb_end(low: &str) -> bool {
    matches!(
        low,
        "является" | "являются" | "представляет" | "представляют" | "включает" | "включают"
            | "содержит" | "содержат" | "имеет" | "имеют" | "может" | "могут" | "должен"
            | "должна" | "должны" | "быть" | "был" | "была" | "было" | "были" | "стал"
            | "стала" | "стало" | "стали" | "становится" | "позволяет" | "обеспечивает"
            | "определяет" | "получил" | "получила" | "получили" | "составляет" | "вызывает"
            | "образует" | "называет" | "называют" | "связан" | "связана" | "связано" | "связаны"
            | "следует" | "возникает" | "делает" | "означает" | "состоит" | "приводит" | "начинает"
            | "продолжает" | "помогает" | "изучает" | "описывает" | "требует" | "использует"
            | "отличается" | "отличаются" | "различаются" | "считается" | "остаётся"
            | "будет" | "будут" | "буду" | "могу" | "умею" | "входит" | "входят"
    )
}

fn is_weak_start(low: &str) -> bool {
    matches!(
        low,
        "который" | "которая" | "которое" | "которые" | "которого" | "которой" | "которых"
            | "которым" | "его" | "её" | "ее" | "их" | "них" | "том" | "этом" | "того" | "этого"
            | "тому" | "также" | "однако" | "поэтому" | "потому" | "хотя" | "если" | "чем"
            | "что" | "чтобы" | "где" | "куда" | "откуда" | "когда" | "поскольку" | "зачастую"
            | "всего" | "тыс" | "млн" | "др" | "см" | "можно" | "нужно" | "числе"
            | "инс" | "тем" | "то" | "велико" | "собственному" | "естественно" | "рада"
    )
}

/// Стохастический Beam Search по активным концептам и чанкам с морфологическим согласованием и n-граммами.
pub fn beam_search_morph_decode_with_ngram(
    candidates: &[(String, f32, f32, f32)], // (lemma, activation, w_eff, fatigue)
    ngram: Option<&NgramModel>,
    ngram_weight: f32,
    max_len: usize,
    temperature: f32,
) -> (Vec<String>, String) {
    beam_search_morph_decode_with_ngram_ctx(candidates, ngram, ngram_weight, max_len, temperature, None)
}

pub fn beam_search_morph_decode_with_ngram_ctx(
    candidates: &[(String, f32, f32, f32)],
    ngram: Option<&NgramModel>,
    ngram_weight: f32,
    max_len: usize,
    temperature: f32,
    local_bigrams: Option<&HashSet<(String, String)>>,
) -> (Vec<String>, String) {
    if candidates.is_empty() {
        return (vec!["pona".to_string()], "Я готов помочь.".to_string());
    }

    let beam_width = 8usize;
    let limit = max_len.min(24).max(1);
    let alpha = 7.5f32;
    let beta = 0.8f32;
    let gamma = 0.6f32;
    let delta = 0.5f32;

    let mut beams = vec![DecodeState::new()];
    let mut finished_beams: Vec<DecodeState> = Vec::new();

    for _step in 0..limit {
        let mut next_candidates: Vec<(DecodeState, f32)> = Vec::new();
        for beam in &beams {
            let prev1 = beam.concepts.last().map(|s| s.as_str());
            let prev2 = if beam.concepts.len() >= 2 {
                Some(beam.concepts[beam.concepts.len() - 2].as_str())
            } else {
                None
            };
            let prev3 = if beam.concepts.len() >= 3 {
                Some(beam.concepts[beam.concepts.len() - 3].as_str())
            } else {
                None
            };

            for (lemma, activation, w_eff, fatigue) in candidates {
                let low = lemma.to_lowercase();
                // Повтор закрытого класса предлогов/союзов допустим не чаще чем через 4 слова; остальные слова не повторяются
                let (pos, gender, number) = MorphEngine::analyze(lemma);
                let is_reusable_short = matches!(
                    low.as_str(),
                    "в" | "с" | "к" | "о" | "у" | "и" | "а" | "на" | "по" | "не" | "из" | "от" | "до" | "за"
                );
                if beam.used_lemmas.contains(&low)
                    && (!is_reusable_short
                        || beam.concepts.iter().rev().take(4).any(|w| w.eq_ignore_ascii_case(lemma)))
                {
                    continue;
                }
                if let Some(p1) = prev1 {
                    if p1.eq_ignore_ascii_case(lemma) {
                        continue;
                    }
                }
                // Запрет невозможных стыков Prep -> Prep, Prep -> Conj, Conj -> Conj
                if let Some(p1) = prev1 {
                    let p1_pos = MorphEngine::analyze(p1).0;
                    if (p1_pos == Pos::Prep && matches!(pos, Pos::Prep | Pos::Conj | Pos::Particle))
                        || (p1_pos == Pos::Conj && pos == Pos::Conj)
                    {
                        continue;
                    }
                }
                if beam.concepts.is_empty()
                    && (matches!(pos, Pos::Prep | Pos::Conj | Pos::Particle) || is_weak_start(&low))
                {
                    continue;
                }
                let slot_fit = beam.automaton.slot_fit(pos);
                let rep_penalty = 0.0f32;

                // Сильный бонус за наличие сказуемого-глагола (в первой части предложения 1..=5, чтобы не вешать связки на хвост)
                let has_verb = beam.concepts.iter().any(|c| MorphEngine::analyze(c).0 == Pos::Verb);
                let verb_bonus = if !has_verb && pos == Pos::Verb && (1..=5).contains(&beam.concepts.len()) {
                    12.0
                } else {
                    0.0
                };

                // Жёсткое ограничение на согласование (Adj + Noun) и (Subj + Verb)
                let agree_bonus = if let Some(p1) = prev1 {
                    let (p1_pos, p1_g, p1_n) = MorphEngine::analyze(p1);
                    if p1_pos == Pos::Adj && pos == Pos::Noun {
                        if MorphEngine::adj_noun_agree(p1, lemma) { 2.5 } else { continue; }
                    } else if (p1_pos == Pos::Noun || p1_pos == Pos::Pronoun) && pos == Pos::Verb {
                        let v_plur = low.ends_with("ут") || low.ends_with("ют") || low.ends_with("ат") || low.ends_with("ят") || low.ends_with("ли") || low.ends_with("ются") || low.ends_with("ятся");
                        let v_sing = low.ends_with("ет") || low.ends_with("ит") || low.ends_with("ется") || low.ends_with("ится") || low.ends_with("лся") || low.ends_with("лась");
                        let v_fem_past = low.ends_with("ла") || low.ends_with("лась");
                        let v_masc_past = low.ends_with("лся") || low.ends_with("ал") || low.ends_with("ил") || low.ends_with("ел") || low == "был" || low == "стал";
                        let v_neut_past = low.ends_with("ло") || low.ends_with("лось") || low == "было" || low == "стало";
                        if (p1_n == crate::lang::Number::Sing && v_plur)
                            || (p1_n == crate::lang::Number::Plur && v_sing)
                            || (p1_g == crate::lang::Gender::Fem && (v_masc_past || v_neut_past))
                            || (p1_g == crate::lang::Gender::Masc && (v_fem_past || v_neut_past))
                            || (p1_g == crate::lang::Gender::Neut && (v_fem_past || v_masc_past))
                        {
                            continue;
                        } else {
                            3.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let lm_score = ngram
                    .map(|m| {
                        let raw_s = m.score_next_with_prev3(prev3, prev2, prev1, lemma);
                        let s = raw_s.min(11.0) * ngram_weight;
                        if prev1.is_some() && raw_s <= 0.001 {
                            -15.0
                        } else {
                            s
                        }
                    })
                    .unwrap_or(0.0);

                // Запрещаем нулевые биграммы начиная со 2-го слова
                if beam.concepts.len() >= 1 && lm_score <= 0.0 {
                    continue;
                }

                // Запрет длинных цепочек из одних служебных/местоименных слов подряд (>= 3 слов)
                let is_func = matches!(pos, Pos::Prep | Pos::Conj | Pos::Particle | Pos::Pronoun);
                let tail_func_cnt = beam
                    .concepts
                    .iter()
                    .rev()
                    .take(2)
                    .filter(|c| matches!(MorphEngine::analyze(c).0, Pos::Prep | Pos::Conj | Pos::Particle | Pos::Pronoun))
                    .count();
                let func_chain_penalty = if is_func && tail_func_cnt >= 2 { -12.0 } else { 0.0 };
                let local_seq_bonus = if let (Some(lb), Some(p1)) = (local_bigrams, prev1) {
                    if lb.contains(&(p1.to_lowercase(), low.clone())) {
                        3.6
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let start_pos_bonus = if beam.concepts.is_empty() {
                    if matches!(pos, Pos::Noun | Pos::Adj) {
                        2.0
                    } else if matches!(pos, Pos::Verb | Pos::Adv | Pos::Pronoun) {
                        -5.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let step_score = alpha * activation + beta * w_eff + gamma * slot_fit
                    + agree_bonus
                    + verb_bonus
                    + func_chain_penalty
                    + local_seq_bonus
                    + start_pos_bonus
                    + lm_score
                    - delta * (fatigue + beam.fatigue_acc * 0.1)
                    - rep_penalty;

                let mut nb = beam.clone();
                nb.concepts.push(lemma.clone());
                nb.used_lemmas.insert(low);
                nb.fatigue_acc += *fatigue;
                nb.score += step_score;
                nb.automaton.advance(pos, lemma, gender, number);
                let total = nb.score;
                next_candidates.push((nb, total));
            }
        }
        if next_candidates.is_empty() {
            break;
        }
        beams = sample_top_k_with_scores(next_candidates, beam_width * 2, temperature, beam_width)
            .into_iter()
            .map(|(b, _)| b)
            .collect();

        // <EOS> ранняя остановка: сохраняем завершённые лучи (6..=12 слов) — как глагольные, так и чистые именные определения
        for b in &beams {
            let blen = b.concepts.len();
            if (6..=12).contains(&blen) {
                let has_s = b
                    .concepts
                    .iter()
                    .any(|c| matches!(MorphEngine::analyze(c).0, Pos::Noun | Pos::Pronoun));
                if has_s {
                    if let Some(last) = b.concepts.last() {
                        let llow = last.to_lowercase();
                        let lpos = MorphEngine::analyze(&llow).0;
                        if matches!(lpos, Pos::Noun | Pos::Verb | Pos::Adv)
                            && !is_dangling_tail(&llow)
                            && !is_incomplete_verb_end(&llow)
                        {
                            finished_beams.push(b.clone());
                        }
                    }
                }
            }
        }
    }

    // Выбираем лучший луч с нормализацией по длине (чтобы не доклеивать мусор после <EOS>)
    let score_beam = |b: &DecodeState| -> f32 {
        let blen = b.concepts.len();
        if blen == 0 {
            return f32::NEG_INFINITY;
        }
        let norm_len = (blen as f32).powf(0.65);
        let base = b.score / norm_len;
        let has_v = b.concepts.iter().any(|c| MorphEngine::analyze(c).0 == Pos::Verb);
        let has_s = b
            .concepts
            .iter()
            .any(|c| matches!(MorphEngine::analyze(c).0, Pos::Noun | Pos::Pronoun));
        let last_low = b.concepts.last().map(|s| s.to_lowercase()).unwrap_or_default();
        let last_pos = MorphEngine::analyze(&last_low).0;
        let clean_end = !is_dangling_tail(&last_low)
            && !is_incomplete_verb_end(&last_low)
            && matches!(last_pos, Pos::Noun | Pos::Verb | Pos::Adv);
        let sweet_spot = if (7..=12).contains(&blen) {
            2.5
        } else if blen >= 5 {
            1.2
        } else {
            -8.0
        };
        base + if has_v && has_s {
            14.0
        } else if has_s && blen >= 6 && clean_end {
            2.0
        } else if has_v {
            6.0
        } else {
            0.0
        } + if clean_end { 8.0 } else { -60.0 } + sweet_spot
    };

    let best = finished_beams
        .into_iter()
        .chain(beams)
        .max_by(|a, b| {
            score_beam(a)
                .partial_cmp(&score_beam(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or_else(DecodeState::new);

    if best.concepts.is_empty() {
        return (vec!["pona".to_string()], "Я готов помочь.".to_string());
    }
    // Обрезаем висячий хвост (предлоги, союзы, частицы, прилагательные, местоимения и висячие переходные глаголы)
    let mut trimmed = best.concepts.clone();
    while trimmed.len() > 3 {
        let last_word = trimmed.last().unwrap().to_lowercase();
        let last_pos = MorphEngine::analyze(&last_word).0;
        let earlier_has_verb = trimmed[..trimmed.len() - 1]
            .iter()
            .any(|c| MorphEngine::analyze(c).0 == Pos::Verb);
        let prev_is_conj = trimmed.len() >= 2
            && matches!(
                MorphEngine::analyze(&trimmed[trimmed.len() - 2].to_lowercase()).0,
                Pos::Conj | Pos::Pronoun
            );
        if matches!(last_pos, Pos::Prep | Pos::Conj | Pos::Particle | Pos::Adj)
            || is_dangling_tail(&last_word)
            || ((earlier_has_verb || prev_is_conj || trimmed.len() >= 7)
                && is_incomplete_verb_end(&last_word))
        {
            trimmed.pop();
        } else {
            break;
        }
    }
    // Добавляем аккуратную пунктуацию перед подчинительными союзами и союзными словами (но не после предлога!)
    let mut punctuated: Vec<String> = Vec::with_capacity(trimmed.len());
    for (idx, w) in trimmed.iter().enumerate() {
        let lw = w.to_lowercase();
        let prev_is_prep = punctuated
            .last()
            .map(|p| MorphEngine::analyze(p).0 == Pos::Prep)
            .unwrap_or(false);
        if idx >= 2
            && !prev_is_prep
            && !punctuated.last().map(|p| p.ends_with(',')).unwrap_or(false)
            && matches!(
                lw.as_str(),
                "что" | "чтобы" | "который" | "которая" | "которое" | "которые" | "однако" | "но" | "если" | "потому"
            )
        {
            if let Some(prev) = punctuated.last_mut() {
                prev.push(',');
            }
        }
        punctuated.push(w.clone());
    }
    // Собираем фразу без искажения готовых словоформ корпуса
    let mut realized = punctuated.join(" ");
    let mut chars = realized.chars();
    if let Some(fc) = chars.next() {
        let rest: String = chars.collect();
        realized = format!("{}{}", fc.to_uppercase(), rest);
    }
    if !realized.ends_with('.') && !realized.ends_with('!') && !realized.ends_with('?') {
        realized.push('.');
    }
    (trimmed, realized)
}

pub fn beam_search_morph_decode(
    candidates: &[(String, f32, f32, f32)],
    max_len: usize,
    temperature: f32,
) -> (Vec<String>, String) {
    beam_search_morph_decode_with_ngram(candidates, None, 0.0, max_len, temperature)
}

impl BrainSystem {
    /// Основной конвейер генерации речи v2.0 с использованием 32k словаря и KnowledgeBase.
    pub fn generate_v2_speech(&mut self, prompt: &str, max_len: usize, temperature: f32) -> (String, Vec<String>) {
        let hits = self.inject_kb_facts(prompt);
        let mut candidates: Vec<(String, f32, f32, f32)> = Vec::new();
        let mut seen = HashSet::new();

        for hit in &hits {
            for w in hit.text.split_whitespace().take(12) {
                let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
                if clean.chars().count() >= 3 && seen.insert(clean.to_lowercase()) {
                    candidates.push((clean.to_string(), hit.kb_support.max(0.4), 1.0, 0.05));
                }
            }
        }

        if candidates.len() < 12 && !self.dynamic_vocab.is_empty() {
            let hash_seed: usize = prompt.bytes().fold(0usize, |acc, b| acc.wrapping_mul(31).wrapping_add(b as usize));
            let n = self.dynamic_vocab.len();
            for i in 0..16 {
                let w = &self.dynamic_vocab[(hash_seed + i * 17) % n];
                if seen.insert(w.to_lowercase()) {
                    candidates.push((w.clone(), 0.35, 0.8, 0.05));
                }
            }
        }

        let (chain, text) = beam_search_morph_decode_with_ngram(&candidates, None, 1.8, max_len, temperature);
        self.clear_virtual_slots();
        (text, chain)
    }

    pub fn generate_v2_speech_with_ngram(
        &mut self,
        prompt: &str,
        ngram: &NgramModel,
        ngram_weight: f32,
        max_len: usize,
        temperature: f32,
    ) -> (String, Vec<String>) {
        let raw_hits = self.inject_kb_facts(prompt);

        let is_biblio_hit = |text: &str| -> bool {
            let low = text.to_lowercase();
            if low.contains("isbn")
                || low.contains("под ред")
                || low.contains("изд-во")
                || low.contains("док. фильм")
                || low.contains("учеб. пособие")
                || low.contains("doi:")
                || low.contains("сост.")
                || low.contains(" ср. ")
                || low.contains(" стар. ")
                || low.contains(" мн. ")
                || low.contains(" прил. ")
                || low.contains(" устар. ")
                || low.contains(" разг. ")
                || low.contains("приветство")
            {
                return true;
            }
            let initials = text
                .split_whitespace()
                .filter(|t| {
                    t.ends_with('.')
                        && t.chars().count() <= 3
                        && t.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                })
                .count();
            initials >= 2 || (initials >= 1 && text.len() < 150)
        };

        let raw_hits_clean: Vec<_> = raw_hits
            .iter()
            .filter(|h| !is_biblio_hit(&h.text))
            .cloned()
            .collect();
        let clean_pool_hits = if raw_hits_clean.is_empty() { raw_hits } else { raw_hits_clean };
        let best_sup = clean_pool_hits.first().map(|h| h.kb_support).unwrap_or(0.0);
        let mut clean_hits: Vec<_> = clean_pool_hits
            .iter()
            .filter(|h| h.kb_support >= (best_sup * 0.62).max(0.40))
            .cloned()
            .collect();
        if clean_hits.is_empty() {
            clean_hits = clean_pool_hits.into_iter().take(1).collect();
        }

        // Разворачиваем сильные KB-хиты в упорядоченные фрагменты (склеиваем слишком короткие < 90 симв.)
        let mut sub_passages: Vec<(String, f32)> = Vec::new();
        for hit in clean_hits.iter().take(4) {
            let sents: Vec<String> = hit
                .text
                .split_inclusive(|c| c == '.' || c == '!' || c == '?')
                .map(|s| s.trim().to_string())
                .filter(|s| s.chars().count() >= 24)
                .collect();
            if sents.len() >= 2 {
                let mut acc = String::new();
                for s in sents {
                    if !acc.is_empty() {
                        acc.push(' ');
                    }
                    acc.push_str(&s);
                    if acc.chars().count() >= 85 {
                        sub_passages.push((acc.clone(), hit.kb_support));
                        acc.clear();
                    }
                }
                if acc.chars().count() >= 30 {
                    if let Some(last) = sub_passages.last_mut() {
                        last.0.push(' ');
                        last.0.push_str(&acc);
                    } else {
                        sub_passages.push((acc, hit.kb_support));
                    }
                }
            } else {
                sub_passages.push((hit.text.clone(), hit.kb_support));
            }
        }

        let extract_tokens = |text: &str| -> Vec<String> {
            let stripped;
            let src = if text.contains('\u{0301}') {
                stripped = text.replace('\u{0301}', "");
                stripped.as_str()
            } else {
                text
            };
            let mut out = Vec::new();
            let mut prev_ended = true;
            for raw in src.split_whitespace() {
                let ends_sent = raw.ends_with('.') || raw.ends_with('!') || raw.ends_with('?');
                let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
                let clen = clean.chars().count();
                let low = clean.to_lowercase();
                let has_cyr = clean.chars().any(|c| {
                    ('а'..='я').contains(&c) || ('А'..='Я').contains(&c) || c == 'ё' || c == 'Ё'
                });
                let is_abbr = (ends_sent && clen <= 3 && clean.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                    || matches!(low.as_str(), "го" | "тыс" | "млн" | "млрд" | "руб" | "рис" | "см" | "др" | "изд" | "стр" | "ред" | "iii" | "vii" | "isbn");
                if has_cyr && clen <= 22 && !is_abbr && NgramModel::is_valid_token(&low) {
                    let is_acronym = clen >= 2 && clean.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
                    let tok = if prev_ended && !is_acronym {
                        low
                    } else if is_acronym || (!prev_ended && clean.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)) {
                        clean.to_string()
                    } else {
                        low
                    };
                    out.push(tok);
                }
                prev_ended = ends_sent || raw.ends_with(';') || raw.ends_with('—');
            }
            out
        };

        // 1. Собираем тематические ключи из промпта и топ-3 чистых пассажей для CSR-графа
        let mut seed_words: HashSet<String> = crate::kb::KnowledgeBase::tokenize(prompt)
            .into_iter()
            .filter(|t| t.chars().count() >= 4)
            .collect();
        for hit in clean_hits.iter().take(3) {
            for tok in extract_tokens(&hit.text) {
                let low = tok.to_lowercase();
                if low.chars().count() >= 5 {
                    seed_words.insert(low);
                }
            }
        }

        // 2. Тематическая активация CSR-графа (отбираем редкие/содержательные ключи, фильтруя геополитические хабы и штампы)
        let is_hub_stop = |w: &str| -> bool {
            matches!(
                w,
                "что" | "как" | "его" | "она" | "они" | "это" | "был" | "были" | "было" | "быть"
                    | "при" | "для" | "или" | "под" | "над" | "так" | "год" | "года" | "году" | "лет"
                    | "россии" | "только" | "также" | "может" | "могут" | "однако" | "поэтому"
                    | "ссср" | "территории" | "города" | "городе" | "острове" | "остров"
                    | "востоке" | "западе" | "севере" | "войны" | "москве" | "франции"
                    | "века" | "веком" | "страны" | "стране" | "мира" | "мире" | "истории"
                    | "человек" | "людей" | "жизни" | "время" | "времени" | "место" | "месте"
                    | "части" | "часть" | "основе" | "результате" | "случае" | "качестве"
                    | "образом" | "числе" | "области" | "целом" | "течение" | "народа" | "народов"
                    | "составе" | "районе" | "советский" | "российский" | "американский"
                    | "немецкий" | "первый" | "первая" | "второй" | "седьмого" | "основном"
                    | "более" | "менее" | "который" | "которая" | "которые" | "которой" | "которого" | "которых"
                    | "занимает" | "периода" | "лишь" | "счёт" | "счет" | "анализов" | "час"
                    | "премии" | "лауреат" | "советской" | "энциклопедии" | "роман" | "фильм" | "актёр"
                    | "режиссёр" | "поэт" | "писатель" | "футболист" | "декабря" | "апреля" | "января"
                    | "июля" | "марта" | "октября" | "ноября" | "сентября" | "августа" | "февраля"
                    | "июня" | "созыва" | "учредительного" | "собрания"
                    | "владимира" | "ленина" | "сталина" | "союза" | "германии" | "антанты"
                    | "живописец" | "композитор" | "драматург" | "переводчик" | "революции"
                    | "конституции" | "империи" | "войска" | "губернаторы" | "делегации"
                    | "партии" | "городов"
            )
        };

        let mut csr_candidates: Vec<(String, f32, f32, f32)> = Vec::new();
        let mut csr_seen: HashSet<String> = HashSet::new();
        if !self.dynamic_vocab.is_empty() && self.csr.num_neurons > 0 {
            let mut active_ids: Vec<u32> = Vec::new();
            for (idx, word) in self.dynamic_vocab.iter().enumerate().rev() {
                if idx >= self.csr.num_neurons {
                    continue;
                }
                if !is_hub_stop(word) && seed_words.contains(word) {
                    active_ids.push(idx as u32);
                    if active_ids.len() >= 40 {
                        break;
                    }
                }
            }
            if !active_ids.is_empty() {
                let mut potentials = vec![0.0f32; self.csr.num_neurons];
                self.csr.propagate_active(&active_ids, &mut potentials);
                let mut scored_csr: Vec<(usize, f32)> = potentials
                    .iter()
                    .enumerate()
                    .filter(|&(_, &p)| p > 0.05)
                    .map(|(i, &p)| (i, p))
                    .collect();
                scored_csr.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for (idx, pot) in scored_csr.into_iter().take(240) {
                    if let Some(w) = self.dynamic_vocab.get(idx) {
                        let has_cyr = w.chars().any(|c| ('а'..='я').contains(&c) || c == 'ё');
                        if has_cyr && !is_hub_stop(w) && w.chars().count() >= 4 && csr_seen.insert(w.to_lowercase()) {
                            csr_candidates.push((w.clone(), (pot * 0.07).clamp(0.18, 0.32), 0.95, 0.05));
                        }
                    }
                }
            }
        }

        let hash_seed: usize = prompt.bytes().fold(0usize, |acc, b| acc.wrapping_mul(31).wrapping_add(b as usize));
        if csr_candidates.len() < 80 && !self.dynamic_vocab.is_empty() {
            let n = self.dynamic_vocab.len();
            for i in 0..96 {
                let w = &self.dynamic_vocab[(hash_seed + i * 37) % n];
                let has_cyr = w.chars().any(|c| ('а'..='я').contains(&c) || c == 'ё');
                if has_cyr && !is_hub_stop(w) && w.chars().count() >= 4 && csr_seen.insert(w.to_lowercase()) {
                    csr_candidates.push((w.clone(), 0.18, 0.85, 0.05));
                }
            }
        }

        // Изолируем пулы кандидатов: каждое предложение берёт своё предложение из сильных KB-хитов с STDP-связями
        let build_pool = |sub_range: std::ops::Range<usize>, csr_offset: usize, csr_cap: usize, used: &HashSet<String>| -> (Vec<(String, f32, f32, f32)>, HashSet<(String, String)>) {
            let mut pool = Vec::new();
            let mut local_seen = HashSet::new();
            let mut local_bigrams: HashSet<(String, String)> = HashSet::new();
            let mut verb_count = 0usize;
            for (text, sup) in sub_passages.iter().skip(sub_range.start).take(sub_range.len()) {
                let base_act = (*sup * 0.38).clamp(1.65, 2.05);
                let toks = extract_tokens(text);
                for win in toks.windows(2) {
                    local_bigrams.insert((win[0].to_lowercase(), win[1].to_lowercase()));
                }
                for (tidx, tok) in toks.into_iter().enumerate() {
                    let low = tok.to_lowercase();
                    if MorphEngine::analyze(&low).0 == Pos::Verb {
                        verb_count += 1;
                    }
                    if (!used.contains(&low) || tok.chars().count() <= 3) && local_seen.insert(low) {
                        let front_bias = if tidx < 6 { (6 - tidx) as f32 * 0.10 } else { 0.0 };
                        pool.push((tok, base_act + front_bias, 1.0, 0.05));
                    }
                }
            }
            if verb_count < 2 {
                for v in ["является", "представляет", "обеспечивает", "позволяет", "определяет", "работает"] {
                    if local_seen.insert(v.to_string()) {
                        pool.push((v.to_string(), 0.16, 0.85, 0.05));
                    }
                }
            }
            let max_pool = if pool.len() >= 14 { pool.len() + csr_cap } else { 115 }.min(125);
            let off = if csr_candidates.is_empty() { 0 } else { (csr_offset + (hash_seed % 19)) % csr_candidates.len() };
            for (w, act, w_eff, fat) in csr_candidates.iter().skip(off) {
                if pool.len() >= max_pool {
                    break;
                }
                let low = w.to_lowercase();
                if (!used.contains(&low) || w.chars().count() <= 3) && local_seen.insert(low) {
                    pool.push((w.clone(), *act, *w_eff, *fat));
                }
            }
            if pool.len() < max_pool {
                for (w, act, w_eff, fat) in csr_candidates.iter().take(off) {
                    if pool.len() >= max_pool {
                        break;
                    }
                    let low = w.to_lowercase();
                    if (!used.contains(&low) || w.chars().count() <= 3) && local_seen.insert(low) {
                        pool.push((w.clone(), *act, *w_eff, *fat));
                    }
                }
            }
            (pool, local_bigrams)
        };

        let mut used: HashSet<String> = HashSet::new();
        let first_toks = sub_passages.first().map(|(t, _)| extract_tokens(t).len()).unwrap_or(0);
        let first_end = if first_toks < 10 && sub_passages.len() >= 2 { 2 } else { 1 };
        let (pool1, lb1) = build_pool(0..first_end, 0, 0, &used);
        let (chain1, sent1) = beam_search_morph_decode_with_ngram_ctx(&pool1, Some(ngram), ngram_weight, max_len, temperature, Some(&lb1));
        let mut sentences: Vec<String> = Vec::new();
        let mut full_chain: Vec<String> = Vec::new();
        if chain1.len() >= 4 {
            for w in &chain1 {
                used.insert(w.to_lowercase());
            }
            full_chain.extend(chain1);
            sentences.push(sent1.clone());
        }

        let has_clean_sent_end = |chain: &[String]| -> bool {
            chain.len() >= 5
                && chain
                    .last()
                    .map(|w| {
                        let lw = w.to_lowercase();
                        !is_dangling_tail(&lw) && !is_incomplete_verb_end(&lw)
                    })
                    .unwrap_or(false)
        };

        let r2 = if first_end < sub_passages.len() { first_end..(first_end + 1) } else { 0..sub_passages.len().min(1) };
        let (pool2, lb2) = build_pool(r2, 25, 24, &used);
        if pool2.len() >= 12 {
            let (chain2, sent2) = beam_search_morph_decode_with_ngram_ctx(&pool2, Some(ngram), ngram_weight, max_len, temperature, Some(&lb2));
            if has_clean_sent_end(&chain2) {
                for w in &chain2 {
                    used.insert(w.to_lowercase());
                }
                full_chain.extend(chain2);
                sentences.push(sent2);
            }
        }

        let r3 = if first_end + 1 < sub_passages.len() { (first_end + 1)..(first_end + 2) } else { 0..sub_passages.len().min(2) };
        let (pool3, lb3) = build_pool(r3, 60, 38, &used);
        if pool3.len() >= 12 {
            let (chain3, sent3) = beam_search_morph_decode_with_ngram_ctx(&pool3, Some(ngram), ngram_weight, max_len, temperature, Some(&lb3));
            if has_clean_sent_end(&chain3) {
                full_chain.extend(chain3);
                sentences.push(sent3);
            }
        }
        if sentences.is_empty() {
            sentences.push(sent1);
        }

        self.clear_virtual_slots();
        (sentences.join(" "), full_chain)
    }
}

impl BrainSystem {
    pub fn generate_text(
        &mut self,
        prompt: &str,
        codec: &mut TextStreamCodec,
        max_chars: usize,
        temperature: f32,
    ) -> String {
        self.generate_text_viz(prompt, codec, max_chars, temperature, None)
    }

    /// Autoregressively generate next characters with optional live visualizer streaming
    pub fn generate_text_viz(
        &mut self,
        prompt: &str,
        codec: &mut TextStreamCodec,
        max_chars: usize,
        temperature: f32,
        server: Option<&TelemetryServer>,
    ) -> String {
        codec.reset_context();
        let prompt_chars: Vec<char> = prompt.chars().collect();
        if prompt_chars.is_empty() {
            return String::new();
        }

        // Prime the network and context buffer with the prompt characters
        if prompt_chars.len() > 1 {
            for &c in &prompt_chars[..prompt_chars.len() - 1] {
                self.event_bus.clear_events();
                codec.encode_char_to_bus(c, &mut self.event_bus, &self.modules.sensory_nodes);
                for _ in 0..3 {
                    self.event_bus.step(&mut self.graph);
                }
            }
        }

        let mut output = prompt.to_string();
        let mut last_char = *prompt_chars.last().unwrap();

        for _ in 0..max_chars {
            self.event_bus.clear_events();
            for node in &mut self.graph.nodes {
                node.potential = node.resting_potential;
                node.refractory_until = 0;
            }

            codec.encode_char_to_bus(last_char, &mut self.event_bus, &self.modules.sensory_nodes);

            let mut motor_window = Vec::new();
            for _ in 0..5 {
                let res = self.event_bus.step(&mut self.graph);
                if !res.motor_spikes.is_empty() {
                    motor_window.extend(&res.motor_spikes);
                }
            }

            let suppress = if last_char == ' ' { Some(' ') } else { None };
            let next_char = codec.decode_motor_spikes_masked(&motor_window, &self.modules.motor_nodes, temperature, suppress);
            if next_char == '\n' || next_char == '?' {
                if output.len() > prompt.len() + 1 {
                    break;
                }
            } else {
                output.push(next_char);
                last_char = next_char;
            }

            if let Some(srv) = server {
                let snap = self.build_telemetry_snapshot(
                    "Autoregressive Generation",
                    &motor_window,
                    Some(format!("Output: \"{}\"", output)),
                    Some("fire".to_string()),
                );
                srv.broadcast(&snap);
                std::thread::sleep(std::time::Duration::from_millis(35));
            }

            if next_char == '.' && output.len() > prompt.len() + 2 {
                break;
            }
        }

        output
    }

    /// Train sequence of concept tokens using Word/Concept-Level Spiking & STDP
    pub fn sample_candidate_with_temperature<'a>(
        candidates_with_scores: &[(&'a str, f32)],
        temperature: f32,
    ) -> &'a str {
        if candidates_with_scores.is_empty() {
            return "";
        }
        if temperature <= 0.05 {
            return candidates_with_scores
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(c, _)| *c)
                .unwrap_or(candidates_with_scores[0].0);
        }

        let max_score = candidates_with_scores
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);

        let exps: Vec<f32> = candidates_with_scores
            .iter()
            .map(|(_, s)| ((s - max_score) / temperature).exp())
            .collect();
        let sum_exp: f32 = exps.iter().sum();

        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return candidates_with_scores[0].0;
        }

        let mut rng = rand::thread_rng();
        use rand::Rng;
        let mut r: f32 = rng.gen_range(0.0..sum_exp);

        for (i, &exp_val) in exps.iter().enumerate() {
            r -= exp_val;
            if r <= 0.0 {
                return candidates_with_scores[i].0;
            }
        }

        candidates_with_scores.last().map(|(c, _)| *c).unwrap_or(candidates_with_scores[0].0)
    }

    /// Slot-based Spiking Grammar: 3-step sequential rollout with phrase syntagms & AST code synthesis
    pub fn generate_concept_dialogue_viz(
        &mut self,
        prompt: &str,
        codec: &mut ConceptCodec,
        _max_concepts: usize,
        temperature: f32,
        server: Option<&TelemetryServer>,
    ) -> (String, Vec<String>, Option<crate::viz::server::InsightDto>, String) {
        codec.reset_context();

        // 0. Decay Short-Term Depression (STD fatigue) on every dialogue turn
        for node in &mut self.graph.nodes {
            node.fatigue *= 0.6;
        }

        let concept_query = crate::env::concept_lang::ru_to_concepts(prompt);
        let mut query_tokens: Vec<&str> = concept_query
            .split_whitespace()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '<' && c != '>'))
            .filter(|t| !t.is_empty())
            .collect();

        if query_tokens.is_empty() {
            return (String::new(), Vec::new(), None, String::new());
        }

        // 1. Synthesize insight on impasse if gap detected (skip on conversational/social questions)
        let mut insight_opt = None;
        let is_conversational = query_tokens.iter().all(|&q| {
            matches!(
                q,
                "toki_pona" | "pilin" | "pilin_pona" | "pilin_ike" | "ken" | "ken_pali" | "toki_sin" | "jan_pona" | "kama_sona" | "sona_lili" | "pona_mute" | "mi" | "sina" | "seme" | "pona" | "toki" | "lon_ni" | "tenpo_ni"
            ) || q.starts_with("phr_")
        });
        if !is_conversational && query_tokens.len() >= 2 {
            insight_opt = self.synthesize_insight_on_impasse(&query_tokens, server);
        }

        // 2. Hippocampus context blending: recent dialogue concepts prime sensory cortex
        let hippo_context = self.hippocampus.get_context_concepts();
        for (ctx_concept, weight) in &hippo_context {
            let cid = codec.concept_to_id(ctx_concept);
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[cid % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, *weight * 1.3, None);
            }
        }

        let lower_prompt = prompt.to_lowercase();

        // Distinct Intent Classification
        let is_smalltalk_status = query_tokens.iter().any(|&q| q == "pilin" || q == "pilin_pona" || q == "pilin_ike")
            || lower_prompt.contains("РєР°Рє РґРµР»Р°")
            || lower_prompt.contains("РєР°Рє С‚РІРѕРё РґРµР»Р°")
            || lower_prompt.contains("РєР°Рє Р¶РёР·РЅСЊ")
            || lower_prompt.contains("С‡С‚Рѕ РЅРѕРІРѕРіРѕ")
            || lower_prompt.contains("РїРѕР¶РёРІР°")
            || lower_prompt.contains("СЃР°РјРѕС‡СѓРІ")
            || (lower_prompt.contains("РєР°Рє") && (lower_prompt.contains("С‚С‹") || lower_prompt.contains("РґРµР»Р°")));

        let prompt_words: Vec<&str> = prompt.split_whitespace().collect();
        let prompt_word_count = prompt_words.len();

        let starts_with_greeting = prompt_words.first().map(|w| {
            let lw = w.to_lowercase();
            let clean = lw.trim_matches(|c: char| !c.is_alphabetic());
            clean.starts_with("РїСЂРёРІРµС‚")
                || clean.starts_with("Р·РґСЂР°РІСЃС‚РІ")
                || clean.starts_with("СЃР°Р»СЋС‚")
                || clean.starts_with("С…Р°Р№")
                || clean == "РєСѓ"
                || clean.starts_with("РґРѕР±СЂ")
        }).unwrap_or(false);

        let has_greeting_start = starts_with_greeting
            || lower_prompt.starts_with("РґРѕР±СЂС‹Р№ РґРµРЅСЊ")
            || lower_prompt.starts_with("РґРѕР±СЂРѕРµ СѓС‚СЂРѕ")
            || lower_prompt.starts_with("РґРѕР±СЂС‹Р№ РІРµС‡РµСЂ");

        let _has_greeting_word = lower_prompt.contains("РїСЂРёРІРµС‚")
            || lower_prompt.contains("Р·РґСЂР°РІСЃС‚РІ")
            || lower_prompt.contains("СЃР°Р»СЋС‚")
            || lower_prompt.contains("С…Р°Р№")
            || lower_prompt.contains("РґРѕР±СЂС‹Р№")
            || query_tokens.iter().any(|&q| q == "toki_pona");

        let is_self_identity = lower_prompt.contains("РєС‚Рѕ С‚С‹")
            || lower_prompt.contains("РєР°Рє С‚РµР±СЏ Р·РѕРІСѓС‚")
            || lower_prompt.contains("С‚РІРѕРµ РёРјСЏ")
            || lower_prompt.contains("С‚РІРѕС‘ РёРјСЏ")
            || lower_prompt.contains("С‡С‚Рѕ С‚С‹ С‚Р°РєРѕРµ")
            || lower_prompt.contains("РЅР°Р·РѕРІРё СЃРµР±СЏ")
            || lower_prompt.contains("РєР°Рє С‚РІРѕРµ РёРјСЏ")
            || lower_prompt.contains("РєР°Рє С‚РІРѕС‘ РёРјСЏ")
            || lower_prompt.contains("С‚С‹ РєС‚Рѕ")
            || (lower_prompt.contains("С‚РІРѕ") && lower_prompt.contains("РёРј"));

        let is_capabilities = lower_prompt.contains("С‡С‚Рѕ С‚С‹ СѓРјРµРµС€СЊ")
            || lower_prompt.contains("С‡С‚Рѕ СѓРјРµРµС€СЊ")
            || lower_prompt.contains("С‚РІРѕРё РЅР°РІС‹РєРё")
            || lower_prompt.contains("РєР°РєРёРµ РЅР°РІС‹РєРё")
            || lower_prompt.contains("С‡РµРј РјРѕР¶РµС€СЊ РїРѕРјРѕС‡СЊ")
            || lower_prompt.contains("РЅР° С‡С‚Рѕ С‚С‹ СЃРїРѕСЃРѕР±РµРЅ")
            || lower_prompt.contains("РЅР° С‡С‚Рѕ СЃРїРѕСЃРѕР±РµРЅ")
            || lower_prompt.contains("С‡С‚Рѕ РјРѕР¶РµС€СЊ")
            || lower_prompt.contains("С‚РІРѕРё РІРѕР·РјРѕР¶РЅРѕСЃС‚Рё");

        if is_capabilities && !query_tokens.contains(&"phr_start_ya_spaykovyy_ii") {
            query_tokens.push("phr_start_ya_spaykovyy_ii");
            query_tokens.push("phr_pred_umeyu_uchitsya");
        }

        let is_greeting = !is_smalltalk_status
            && !is_self_identity
            && !is_capabilities
            && prompt_word_count <= 4
            && (has_greeting_start || query_tokens.first().map(|&q| q == "toki_pona").unwrap_or(false));

        let is_open_question = !is_greeting && !is_smalltalk_status && !is_self_identity && !is_capabilities && (
            lower_prompt.contains("С‡С‚Рѕ С‚С‹")
            || lower_prompt.contains("С‡С‚Рѕ РґРµР»Р°РµС€СЊ")
            || lower_prompt.contains("С‡РµРј Р·Р°РЅСЏС‚")
            || lower_prompt.contains("СЂР°СЃСЃРєР°Р¶Рё")
            || lower_prompt.contains("Рѕ СЃРµР±Рµ")
            || lower_prompt.contains("Р»СЋР±РёС€СЊ")
            || lower_prompt.contains("С…РѕС‡РµС€СЊ")
            || query_tokens.iter().any(|&q| matches!(q, "seme" | "ken_pali" | "pali" | "olin" | "pilin_lyubov" | "insa_lawa"))
        );

        let _is_casual_chat = is_smalltalk_status
            || is_greeting
            || is_self_identity
            || is_capabilities
            || is_open_question
            || lower_prompt.contains("С‡С‚Рѕ РґРµР»Р°РµС€СЊ")
            || lower_prompt.contains("С‡РµРј Р·Р°РЅСЏС‚")
            || lower_prompt.contains("РєР°Рє СЃР°Рј")
            || lower_prompt.contains("С‡С‚Рѕ РЅРѕРІРѕРіРѕ")
            || lower_prompt.contains("СЂР°СЃСЃРєР°Р¶Рё Рѕ СЃРµР±Рµ")
            || lower_prompt.contains("РєС‚Рѕ С‚С‹")
            || lower_prompt.contains("РїРѕС‡РµРјСѓ")
            || lower_prompt.contains("РєР°Рє С‚С‹")
            || lower_prompt.contains("С‚РІРѕРё РґРµР»Р°");

        // Split code queries into:
        // a) code_meta_question: questions about languages, theory, capabilities, or syntax concepts
        // b) code_task_request: explicit commands to implement or generate code/algorithm
        let detected_lang_opt = crate::env::concept_lang::detect_target_language(&lower_prompt);
        if let Some(target_l) = detected_lang_opt {
            let (target_tok, target_pred) = match target_l {
                "python" => ("lang_python", "phr_pred_lang_python_info"),
                "rust" => ("lang_rust", "phr_pred_lang_rust_info"),
                "cpp" => ("lang_cpp", "phr_pred_lang_cpp_info"),
                _ => ("lang_python", "phr_pred_lang_python_info"),
            };
            if !query_tokens.contains(&target_tok) {
                query_tokens.push(target_tok);
            }
            if !query_tokens.contains(&target_pred) {
                query_tokens.push(target_pred);
            }
            if !query_tokens.contains(&"phr_start_ya_spaykovyy_ii") {
                query_tokens.push("phr_start_ya_spaykovyy_ii");
            }
        }
        let has_code_subject = detected_lang_opt.is_some()
            || lower_prompt.contains("РїРµСЂРµРјРµРЅРЅ")
            || lower_prompt.contains("С†РёРєР»")
            || lower_prompt.contains("while")
            || lower_prompt.contains("for")
            || lower_prompt.contains("СѓСЃР»РѕРІРё")
            || lower_prompt.contains("РІРµС‚РІР»РµРЅ")
            || lower_prompt.contains("С„СѓРЅРєС†Рё")
            || lower_prompt.contains("СЃРёРЅС‚Р°РєСЃРёСЃ")
            || lower_prompt.contains("РєРѕРґ")
            || lower_prompt.contains("СЃРєСЂРёРїС‚")
            || lower_prompt.contains("РїСЂРѕРі")
            || lower_prompt.contains("Р°Р»РіРѕСЂРёС‚Рј")
            || query_tokens.iter().any(|&q| q.starts_with("ast_") || q.starts_with("lang_"));

        let has_capability_or_question = lower_prompt.contains("С‚С‹ СѓРјРµРµС€СЊ")
            || lower_prompt.contains("С‚С‹ Р·РЅР°РµС€СЊ")
            || lower_prompt.contains("С‚С‹ РјРѕР¶РµС€СЊ")
            || lower_prompt.contains("СѓРјРµРµС€СЊ")
            || lower_prompt.contains("Р·РЅР°РµС€СЊ")
            || lower_prompt.contains("РјРѕР¶РµС€СЊ")
            || lower_prompt.contains("РєРѕРґРёС‚СЊ")
            || lower_prompt.contains("РїРѕРєРѕРґРёС‚СЊ")
            || lower_prompt.contains("РїСЂРѕРіР°С‚СЊ")
            || lower_prompt.contains("РЅР°РїСЂРѕРіР°С‚СЊ")
            || lower_prompt.contains("РїРёСЃР°С‚СЊ")
            || lower_prompt.contains("РїРѕРїРёСЃР°С‚СЊ")
            || lower_prompt.contains("С‡С‚Рѕ С‚Р°РєРѕРµ")
            || lower_prompt.contains("С‡С‚Рѕ Р·РЅР°С‡РёС‚")
            || lower_prompt.contains("Р·Р°С‡РµРј РЅСѓР¶РµРЅ")
            || lower_prompt.contains("Р·Р°С‡РµРј РЅСѓР¶РЅР°")
            || lower_prompt.contains("Р·Р°С‡РµРј РЅСѓР¶РЅРѕ")
            || lower_prompt.contains("СЂР°СЃСЃРєР°Р¶Рё")
            || lower_prompt.contains("РІ С‡РµРј СЂР°Р·РЅРёС†Р°")
            || lower_prompt.contains("РєР°Рє СѓСЃС‚СЂРѕРµРЅ")
            || lower_prompt.contains("РѕР±СЉСЏСЃРЅРё")
            || lower_prompt.contains("РїРѕСЏСЃРЅРё")
            || lower_prompt.contains("РєР°Рє СЂР°Р±РѕС‚Р°РµС‚");

        let has_code_gen_verb = lower_prompt.contains("РЅР°РїРёС€Рё")
            || lower_prompt.contains("СЃРґРµР»Р°Р№")
            || lower_prompt.contains("СЂРµР°Р»РёР·")
            || lower_prompt.contains("СЃРѕР·РґР°Р№")
            || lower_prompt.contains("РЅР°РєРѕРґРё")
            || lower_prompt.contains("Р·Р°РєРѕРґРё")
            || lower_prompt.contains("РїРѕРєР°Р¶Рё РєРѕРґ")
            || lower_prompt.contains("РїСЂРёРјРµСЂ РєРѕРґР°");

        let is_code_meta_question = (
            (detected_lang_opt.is_some() && (has_capability_or_question || lower_prompt.contains("?")))
            || (has_capability_or_question && has_code_subject)
        ) && !has_code_gen_verb
          && !lower_prompt.contains("РЅР°РїРёС€Рё РєРѕРґ")
          && !lower_prompt.contains("РЅР°РїРёС€Рё С„СѓРЅРєС†РёСЋ")
          && !lower_prompt.contains("РЅР°РїРёС€Рё Р°Р»РіРѕСЂРёС‚Рј")
          && !lower_prompt.contains("РЅР°РїРёС€Рё СЂРµР°Р»РёР·Р°С†РёСЋ")
          && !lower_prompt.contains("РЅР°РїРёС€Рё two sum")
          && !lower_prompt.contains("РЅР°РїРёС€Рё Р±РёРЅР°СЂРЅС‹Р№")
          && !lower_prompt.contains("РЅР°РїРёС€Рё bfs");

        let is_code_task_request = (
            has_code_gen_verb
            || lower_prompt.contains("РєРѕРґ РґР»СЏ")
            || lower_prompt.contains("two sum")
            || lower_prompt.contains("РґРІРµ СЃСѓРјРјС‹")
            || lower_prompt.contains("Р±РёРЅР°СЂРЅС‹Р№ РїРѕРёСЃРє")
            || lower_prompt.contains("РґРІРѕРёС‡РЅС‹Р№ РїРѕРёСЃРє")
            || lower_prompt.contains("bfs")
            || lower_prompt.contains("РѕР±С…РѕРґ РІ С€РёСЂРёРЅСѓ")
        ) && (has_code_subject || detected_lang_opt.is_some() || lower_prompt.contains("С„СѓРЅРєС†Рё") || lower_prompt.contains("РєРѕРґ") || lower_prompt.contains("РїСЂРёРјРµСЂ") || lower_prompt.contains("СЃРєСЂРёРїС‚"))
          && !is_code_meta_question
          && !is_smalltalk_status
          && !is_greeting
          && !is_self_identity
          && !is_capabilities;

        let is_code_request = is_code_task_request;
        let is_coding_query = is_code_task_request;

        // Algorithm synchronization for code generation & speech syntagm
        let (_target_algo_pred, target_algo_ast): (Option<&'static str>, Option<&'static str>) = if is_coding_query {
            if lower_prompt.contains("two sum") || lower_prompt.contains("РґРІРµ СЃСѓРјРјС‹") || query_tokens.contains(&"ast_two_sum") {
                (Some("phr_pred_two_sum_hash"), Some("ast_two_sum"))
            } else if lower_prompt.contains("Р±РёРЅР°СЂРЅ") || lower_prompt.contains("РґРІРѕРёС‡РЅ") || lower_prompt.contains("binary search") || query_tokens.contains(&"ast_bin_search") {
                (Some("phr_pred_bin_search_ptr"), Some("ast_bin_search"))
            } else if lower_prompt.contains("bfs") || lower_prompt.contains("РІ С€РёСЂРёРЅСѓ") || query_tokens.contains(&"ast_bfs") {
                (Some("phr_pred_bfs_queue"), Some("ast_bfs"))
            } else if lower_prompt.contains("РІР»Р°РґРµРЅ") || lower_prompt.contains("ownership") || query_tokens.contains(&"code_ownership") {
                (Some("phr_pred_ownership_rust"), Some("ast_ref"))
            } else if lower_prompt.contains("РІРµС‚РІР»РµРЅ") || lower_prompt.contains("if") || query_tokens.contains(&"ast_if") {
                (Some("phr_pred_if_else_branch"), Some("ast_if"))
            } else if lower_prompt.contains("while") || query_tokens.contains(&"ast_while") {
                (Some("phr_pred_sem_while"), Some("ast_while"))
            } else if lower_prompt.contains("С†РёРєР»") || lower_prompt.contains("for") || query_tokens.contains(&"ast_for") {
                (Some("phr_pred_loop_iteration"), Some("ast_for"))
            } else if lower_prompt.contains("С„СѓРЅРєС†Рё") || query_tokens.contains(&"ast_fn") {
                (Some("phr_pred_function_contract"), Some("ast_fn"))
            } else {
                (Some("phr_pred_loop_iteration"), Some("ast_fn"))
            }
        } else {
            (None, None)
        };

        let _eff_temperature = if temperature > 0.0 { temperature.max(0.45) } else { 0.45 };

        // 3. Multi-Layer Deep Cascade with Top-K (5) & Temperature Sampling (0.65)
        let all_concepts = &crate::env::concept_lang::CONCEPT_DICTIONARY;

        #[derive(Clone, Debug)]
        struct ThoughtBeam {
            concepts: Vec<&'static str>,
            motor_nodes: Vec<usize>,
            cumulative_score: f32,
            finished: bool,
        }

        // 3.1 Layer 1: Sensory Injection & Wave Propagation
        self.event_bus.clear_events();
        for node in &mut self.graph.nodes {
            node.potential = node.resting_potential;
            node.refractory_until = 0;
        }

        // Schedule spikes for prompt concepts into sensory cortex
        for &q in &query_tokens {
            let q_id = codec.concept_to_id(q);
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[q_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 1.8, None);
            }
        }

        // Language grounding: if target programming language was detected (python, rust, cpp),
        // strongly stimulate that specific language sensory node and opener with high excitation (2.8)
        if let Some(target_l) = detected_lang_opt {
            let target_tok = match target_l {
                "python" => "lang_python",
                "rust" => "lang_rust",
                "cpp" => "lang_cpp",
                _ => "lang_python",
            };
            let l_id = codec.concept_to_id(target_tok);
            let open_id = codec.concept_to_id("phr_start_ya_spaykovyy_ii");
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[l_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
                let onode = self.modules.sensory_nodes[open_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, onode, 2.8, None);
            }
        }

        // Capabilities grounding: if query is asking about capabilities/skills, stimulate ken_pali and opener
        if is_capabilities {
            let cap_id = codec.concept_to_id("ken_pali");
            let open_id = codec.concept_to_id("phr_start_ya_spaykovyy_ii");
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[cap_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
                let onode = self.modules.sensory_nodes[open_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, onode, 2.8, None);
            }
        }

        let mut motor_win_1: Vec<usize> = Vec::new();
        for _ in 0..2 {
            let res = self.event_bus.step(&mut self.graph);
            if !res.motor_spikes.is_empty() {
                motor_win_1.extend(&res.motor_spikes);
            }
        }

        // Score all concepts organically from spikes and input synapses
        let mut start_scores: Vec<(&'static str, f32)> = Vec::with_capacity(all_concepts.len());
        for &(sc, _, _) in all_concepts.iter() {
            // Code safety gate: if not an explicit code task request, do not pick AST tokens or code endings
            if !is_code_request && (sc.starts_with("ast_") || sc.ends_with("_code")) {
                continue;
            }
            // Syntagm predicates, enders and grammatical particles cannot be conversational openers
            if sc.starts_with("phr_pred_") || sc.starts_with("phr_end_") || matches!(sc, "pi" | "li" | "e" | "la" | "en" | "anu" | "o" | "seme" | "tan_seme") {
                continue;
            }

            let sc_id = codec.concept_to_id(sc);
            if self.modules.motor_nodes.is_empty() {
                continue;
            }
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            let fatigue = self.graph.nodes[mnode].fatigue;
            let fatigue_factor = (1.0 - fatigue).max(0.05);

            let mut score = 0.0f32;

            // 1. Spikes reaching this motor node from recurrent cascade (capped to prevent burst noise from overwhelming learned pathways)
            let spike_count = motor_win_1.iter().filter(|&&m| m == mnode).count();
            score += (spike_count.min(2) as f32 * 2.0) * fatigue_factor;

            // 2. Direct synaptic excitation from input prompt concepts
            if !self.modules.sensory_nodes.is_empty() {
                for &q in &query_tokens {
                    let q_id = codec.concept_to_id(q);
                    let snode = self.modules.sensory_nodes[q_id % self.modules.sensory_nodes.len()];
                    if let Some(syn_id) = self.graph.find_synapse(snode, mnode) {
                        let syn = &self.graph.synapses[syn_id];
                        let w_eff = syn.weight * fatigue_factor;
                        let prompt_weight = if matches!(q, "seme" | "sina" | "mi" | "ona" | "e" | "li" | "tan_seme") {
                            0.65
                        } else {
                            3.5
                        };
                        score += w_eff * prompt_weight;
                    }
                }
            }

            // 3. Prompt direct overlap bonus (exclude interrogative question words, particles and 2nd/3rd person pronouns as openers)
            if query_tokens.contains(&sc) {
                if matches!(sc, "seme" | "tan_seme" | "sina" | "ona" | "ona_mute" | "li" | "e" | "pi" | "anu" | "o") {
                    score -= 5.0;
                } else {
                    score += 4.0 * fatigue_factor;
                }
            }

            // 4. Conversational opener affinity (if phrase start)
            if sc.starts_with("phr_start_") {
                score += 5.0;
            }

            // 5. STD fatigue & recent repetition penalty
            if self.last_response_nodes.contains(&mnode) {
                score -= 8.0;
            } else if self.recent_phrase_nodes.contains(&mnode) {
                score -= 3.5;
            }

            if score > 0.05 {
                start_scores.push((sc, score));
            }
        }

        // Deduplicate candidates by motor node: a single physical motor neuron can only represent the concept with highest evidence
        let mut best_by_mnode: std::collections::HashMap<usize, (&'static str, f32)> = std::collections::HashMap::new();
        for (sc, score) in start_scores {
            let sc_id = codec.concept_to_id(sc);
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            best_by_mnode.entry(mnode)
                .and_modify(|e| { if score > e.1 { *e = (sc, score); } })
                .or_insert((sc, score));
        }
        let deduplicated_start_scores: Vec<(&'static str, f32)> = best_by_mnode.into_values().collect();

        // Top-K (5) Temperature Sampling (T = 0.65) to seed 4 beams with true neural scores
        let sampled_openers = sample_top_k_with_scores(deduplicated_start_scores, 5, 0.65, 4);
        if lower_prompt.contains("РїР°Р№С‚РѕРЅ") {
            println!("DEBUG PY: sampled openers:");
            for o in &sampled_openers {
                println!("  opener: {} score: {:.2}", o.0, o.1);
            }
        }
        let mut beams: Vec<ThoughtBeam> = Vec::with_capacity(4);
        for (sc, opener_score) in sampled_openers {
            let sc_id = codec.concept_to_id(sc);
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            beams.push(ThoughtBeam {
                concepts: vec![sc],
                motor_nodes: vec![mnode],
                cumulative_score: opener_score,
                finished: false,
            });
        }
        if beams.is_empty() {
            let def_c = "phr_start_ya_seychas";
            let sc_id = codec.concept_to_id(def_c);
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            beams.push(ThoughtBeam {
                concepts: vec![def_c],
                motor_nodes: vec![mnode],
                cumulative_score: 1.0,
                finished: false,
            });
        }

        if let Some(srv) = server {
            let top_sc = beams.first().map(|b| b.concepts[0]).unwrap_or("phr_start_ya_seychas");
            let snap = self.build_telemetry_snapshot(
                "Cascade Layer 1: Opener Spikes",
                &motor_win_1,
                Some(format!("рџ§  [CASCADE L1]: Seeded 4 beams with trunk '{}'", top_sc)),
                Some("fire".to_string()),
            );
            srv.broadcast(&snap);
            std::thread::sleep(std::time::Duration::from_millis(25));
        }

        // 3.2 Cascading Steps 2..=max_cascade_depth (4-5 layers)
        let is_short_reply = prompt_word_count <= 2 && query_tokens.iter().any(|&q| q == "toki_pona");
        let max_cascade_depth = if is_short_reply { 3 } else { 5 };

        for depth in 2..=max_cascade_depth {
            if beams.iter().all(|b| b.finished) {
                break;
            }

            let mut candidate_branches: Vec<ThoughtBeam> = Vec::new();
            let mut layer_fired_nodes: Vec<usize> = Vec::new();

            for beam in &beams {
                if beam.finished {
                    candidate_branches.push(beam.clone());
                    continue;
                }

                let last_c = *beam.concepts.last().unwrap();

                // Recurrent step through associative cortex and abstract chunks
                self.event_bus.clear_events();
                for node in &mut self.graph.nodes {
                    node.potential = node.resting_potential;
                    node.refractory_until = 0;
                }

                let last_s_id = codec.concept_to_id(last_c);
                if !self.modules.sensory_nodes.is_empty() {
                    let snode = self.modules.sensory_nodes[last_s_id % self.modules.sensory_nodes.len()];
                    self.event_bus.schedule_spike(0, snode, 1.8, None);
                }

                let mut motor_spikes: Vec<usize> = Vec::new();
                for _ in 0..2 {
                    let res = self.event_bus.step(&mut self.graph);
                    motor_spikes.extend(&res.motor_spikes);
                    layer_fired_nodes.extend(&res.fired_nodes);
                }

                let mut candidate_scores: Vec<((&'static str, usize), f32)> = Vec::with_capacity(all_concepts.len());

                for &(cand, _, _) in all_concepts.iter() {
                    if beam.concepts.contains(&cand) {
                        continue;
                    }
                    if !is_code_request && (cand.starts_with("ast_") || cand.ends_with("_code")) {
                        continue;
                    }
                    // Openers cannot be chosen in the middle of a sentence
                    if cand.starts_with("phr_start_") {
                        continue;
                    }

                    // Short greetings must not attach philosophical questions or unrelated reasoning predicates
                    if is_short_reply && (cand == "phr_end_a_kak_ty_dumaesh" || cand == "phr_pred_razbirayus_v_svyazyah") {
                        continue;
                    }

                    let cand_id = codec.concept_to_id(cand);
                    let cand_mnode = self.modules.motor_nodes[cand_id % self.modules.motor_nodes.len()];
                    let fatigue = self.graph.nodes[cand_mnode].fatigue;
                    let fatigue_factor = (1.0 - fatigue).max(0.05);

                    let mut cand_score = 0.0f32;

                    // 1. Spikes reaching this motor node from recurrent cascade (capped to prevent associative bursts from masking learned transitions)
                    let spk_cnt = motor_spikes.iter().filter(|&&m| m == cand_mnode).count();
                    cand_score += (spk_cnt.min(2) as f32 * 2.5) * fatigue_factor;

                    // 2. Synaptic weight from last concept sensory node to cand_mnode (sequential transition)
                    if !self.modules.sensory_nodes.is_empty() {
                        let snode = self.modules.sensory_nodes[last_s_id % self.modules.sensory_nodes.len()];
                        if let Some(syn_id) = self.graph.find_synapse(snode, cand_mnode) {
                            let syn = &self.graph.synapses[syn_id];
                            cand_score += syn.weight * fatigue_factor * 4.5;
                        }
                    }

                    // 3. Synaptic weight from prompt concepts (topic consistency)
                    if !self.modules.sensory_nodes.is_empty() {
                        for &q in &query_tokens {
                            let q_id = codec.concept_to_id(q);
                            let snode = self.modules.sensory_nodes[q_id % self.modules.sensory_nodes.len()];
                            if let Some(syn_id) = self.graph.find_synapse(snode, cand_mnode) {
                                let syn = &self.graph.synapses[syn_id];
                                let prompt_weight = if matches!(q, "seme" | "sina" | "mi" | "ona" | "e" | "li" | "tan_seme") {
                                    0.5
                                } else {
                                    2.5
                                };
                                cand_score += syn.weight * fatigue_factor * prompt_weight;
                            }
                        }
                    }

                    // 4. Prompt direct topic overlap bonus
                    if query_tokens.contains(&cand) {
                        cand_score += 4.0 * fatigue_factor;
                    }

                    // 5. Syntagm grammatical continuity
                    if last_c.starts_with("phr_start_") {
                        if cand.starts_with("phr_pred_") || cand.starts_with("phr_mid_") {
                            cand_score += 3.5;
                        }
                    } else if last_c.starts_with("phr_pred_") || last_c.starts_with("phr_mid_") {
                        if cand.starts_with("phr_end_") {
                            cand_score += 4.0;
                        }
                    }

                    // 6. Repetition penalty against previous dialogue turns
                    if self.last_response_nodes.contains(&cand_mnode) {
                        cand_score -= 8.0;
                    } else if self.recent_phrase_nodes.contains(&cand_mnode) {
                        cand_score -= 3.5;
                    }

                    // 7. Natural closure incentive at target depth
                    if (is_short_reply && depth >= 3) || depth >= max_cascade_depth {
                        if cand.starts_with("phr_end_") || cand == "pona" || cand == "pini" || cand == "awen" {
                            cand_score += 4.0;
                        }
                    }

                    if cand_score > 0.05 {
                        candidate_scores.push(((cand, cand_mnode), cand_score));
                    }
                }

                // Deduplicate candidates by motor node: ensure the dominant concept owns the motor neuron
                let mut best_cand_by_mnode: std::collections::HashMap<usize, ((&'static str, usize), f32)> = std::collections::HashMap::new();
                for ((cand, cand_mnode), cand_score) in candidate_scores {
                    best_cand_by_mnode.entry(cand_mnode)
                        .and_modify(|e| { if cand_score > e.1 { *e = ((cand, cand_mnode), cand_score); } })
                        .or_insert(((cand, cand_mnode), cand_score));
                }
                let deduplicated_candidate_scores: Vec<((&'static str, usize), f32)> = best_cand_by_mnode.into_values().collect();

                // Sample top candidates for this beam using Top-K (5) at T = 0.65 with neural scores
                let top_candidates = sample_top_k_with_scores(deduplicated_candidate_scores.clone(), 5, 0.65, 2);
                if lower_prompt.contains("РїР°Р№С‚РѕРЅ") && beam.concepts[0] == "phr_start_ya_spaykovyy_ii" && depth == 1 {
                    let mut sorted = deduplicated_candidate_scores.clone();
                    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    println!("DEBUG PY candidates for phr_start_ya_spaykovyy_ii at depth 1:");
                    for ((c, _), s) in sorted.iter().take(8) {
                        println!("   cand: {} score: {:.2}", c, s);
                    }
                    println!("   sampled top candidates: {:?}", top_candidates);
                }

                for ((cand, cand_mnode), cand_score) in top_candidates {
                    let mut new_concepts = beam.concepts.clone();
                    new_concepts.push(cand);
                    let mut new_mnodes = beam.motor_nodes.clone();
                    new_mnodes.push(cand_mnode);
                    let is_end = cand.starts_with("phr_end_") || (depth >= max_cascade_depth);

                    candidate_branches.push(ThoughtBeam {
                        concepts: new_concepts,
                        motor_nodes: new_mnodes,
                        cumulative_score: beam.cumulative_score + cand_score,
                        finished: is_end,
                    });
                }
            }

            if candidate_branches.is_empty() {
                break;
            }

            // Retain top 4 beams by cumulative neural score
            candidate_branches.sort_by(|a, b| b.cumulative_score.partial_cmp(&a.cumulative_score).unwrap_or(std::cmp::Ordering::Equal));
            beams = candidate_branches.into_iter().take(4).collect();
            if lower_prompt.contains("РїР°Р№С‚РѕРЅ") {
                println!("DEBUG PY beams at depth {}:", depth);
                for b in &beams {
                    println!("  score: {:.2} -> {:?}", b.cumulative_score, b.concepts);
                }
            }

            if let Some(srv) = server {
                let snap = self.build_telemetry_snapshot(
                    &format!("Cascade Layer {}: Beam Expansion", depth),
                    &layer_fired_nodes,
                    Some(format!("рџ§  [BEAM LAYER {}]: top path = {}", depth, beams[0].concepts.join(" -> "))),
                    Some("fire".to_string()),
                );
                srv.broadcast(&snap);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }

        if lower_prompt.contains("РїР°Р№С‚РѕРЅ") {
            println!("DEBUG PY: final beams before argmax:");
            for b in &beams {
                println!("  score: {:.2} -> {:?}", b.cumulative_score, b.concepts);
            }
        }
        // Pick winning beam by maximum cumulative neural score (argmax)
        let mut winning_beam = beams
            .into_iter()
            .max_by(|a, b| a.cumulative_score.partial_cmp(&b.cumulative_score).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or_else(|| ThoughtBeam {
                concepts: vec!["phr_start_ya_seychas", "phr_end_gotov"],
                motor_nodes: vec![0, 1],
                cumulative_score: 1.0,
                finished: true,
            });

        // Ensure chain ends with a closing phrase if ended on opener or too short
        if winning_beam.concepts.len() < 2 || winning_beam.concepts.last().unwrap().starts_with("phr_start_") {
            let fallback_end = if is_code_request {
                "phr_end_optimalno"
            } else if query_tokens.iter().any(|&q| q == "toki_pona") {
                "phr_end_gotov"
            } else {
                "phr_end_obshchaya_kartina"
            };
            if winning_beam.concepts.last().map(|&c| c != fallback_end).unwrap_or(true) {
                let end_id = codec.concept_to_id(fallback_end);
                let end_mnode = self.modules.motor_nodes[end_id % self.modules.motor_nodes.len()];
                winning_beam.concepts.push(fallback_end);
                winning_beam.motor_nodes.push(end_mnode);
            }
        }

        // Apply fatigue to chosen nodes and record in recent_phrase_nodes & last_response_nodes
        for &mnode in &winning_beam.motor_nodes {
            self.graph.nodes[mnode].fatigue = (self.graph.nodes[mnode].fatigue + 0.55).min(0.90);
            self.recent_phrase_nodes.push_back(mnode);
        }
        while self.recent_phrase_nodes.len() > 14 {
            self.recent_phrase_nodes.pop_front();
        }
        self.last_response_nodes = winning_beam.motor_nodes.clone();

        let mut generated_concepts: Vec<String> = winning_beam.concepts.iter().map(|s| s.to_string()).collect();

        // 3.3 AST Tokens for Code Generation (ONLY if explicit code request)
        if is_code_request {
            if let Some(algo_ast) = target_algo_ast {
                if !generated_concepts.iter().any(|c| c == algo_ast) {
                    generated_concepts.push(algo_ast.to_string());
                }
                if algo_ast == "ast_fn" {
                    // Inject basic atomic composition for generic code tasks
                    for atom in &["ast_var", "ast_for", "ast_if", "ast_ret"] {
                        if !generated_concepts.iter().any(|c| c == *atom) {
                            generated_concepts.push(atom.to_string());
                        }
                    }
                }
            }
            let target_lang_token = match detected_lang_opt.unwrap_or("python") {
                "rust" => "lang_rust",
                "cpp" => "lang_cpp",
                _ => "lang_python",
            };
            if !generated_concepts.iter().any(|c| c == target_lang_token) {
                generated_concepts.push(target_lang_token.to_string());
            }
            for &q in &query_tokens {
                if (q.starts_with("ast_") || q.starts_with("lang_")) && !generated_concepts.contains(&q.to_string()) {
                    generated_concepts.push(q.to_string());
                }
            }
        }

        let concepts_str = generated_concepts.join(" ");
        let ru_translation = crate::env::concept_lang::concepts_to_ru(&concepts_str);

        // 3.4 Multi-layer Active Synapses and Transparent Telemetry Trace
        let mut synapse_parts = Vec::new();
        for i in 0..winning_beam.concepts.len().saturating_sub(1) {
            let from_c = winning_beam.concepts[i];
            let to_c = winning_beam.concepts[i + 1];
            let from_id = codec.concept_to_id(from_c);
            let to_id = codec.concept_to_id(to_c);
            let mut w = 1.45f32;
            let mut fatigue = 0.0f32;
            if to_id < self.modules.motor_nodes.len() {
                let to_mnode = self.modules.motor_nodes[to_id];
                fatigue = self.graph.nodes[to_mnode].fatigue;
                if from_id < self.modules.sensory_nodes.len() {
                    let from_snode = self.modules.sensory_nodes[from_id];
                    if let Some(syn_id) = self.graph.find_synapse(from_snode, to_mnode) {
                        w = self.graph.synapses[syn_id].weight;
                    }
                }
            }
            let w_eff = w * (1.0 - fatigue).max(0.05);
            synapse_parts.push(format!(
                "{} в”Ђв”Ђв–є {} (w = {:.2}, w_eff = {:.2}, fatigue = {:.0}%)",
                from_c, to_c, w, w_eff, fatigue * 100.0
            ));
        }
        let active_synapses_str = synapse_parts.join(", ");

        let topic_name = if is_capabilities {
            "РќР°РІС‹РєРё Рё РІРѕР·РјРѕР¶РЅРѕСЃС‚Рё [STDP, РѕР±СѓС‡РµРЅРёРµ, РєРѕРґ, РіСЂР°С„]".to_string()
        } else if is_self_identity {
            "РЎР°РјРѕРёРґРµРЅС‚РёС„РёРєР°С†РёСЏ Рё Р°СЂС…РёС‚РµРєС‚СѓСЂР° [РР, Rust, РёРјСЏ, STDP]".to_string()
        } else if is_code_meta_question {
            if lower_prompt.contains("РїР°Р№С‚РѕРЅ") || lower_prompt.contains("python") || lower_prompt.contains("РїРёС‚РѕРЅ")
                || lower_prompt.contains("rust") || lower_prompt.contains("СЂР°СЃС‚")
                || lower_prompt.contains("c++") || lower_prompt.contains("cpp") || lower_prompt.contains("РїР»СЋСЃ") {
                "РўРµРѕСЂРёСЏ Рё Р°СЂС…РёС‚РµРєС‚СѓСЂР° СЏР·С‹РєРѕРІ РїСЂРѕРіСЂР°РјРјРёСЂРѕРІР°РЅРёСЏ [Python, Rust, C++]".to_string()
            } else {
                "РЎРµРјР°РЅС‚РёРєР° РєРѕРЅСЃС‚СЂСѓРєС†РёР№ РєРѕРґР° [РїРµСЂРµРјРµРЅРЅС‹Рµ, С†РёРєР»С‹, С„СѓРЅРєС†РёРё]".to_string()
            }
        } else if lower_prompt.contains("two sum") || lower_prompt.contains("РґРІРµ СЃСѓРјРјС‹") {
            format!("РђР»РіРѕСЂРёС‚Рј Two Sum РЅР° {}", if lower_prompt.contains("rust") || lower_prompt.contains("СЂР°СЃС‚") { "Rust" } else if lower_prompt.contains("python") || lower_prompt.contains("РїРёС‚РѕРЅ") { "Python" } else { "C++" })
        } else if lower_prompt.contains("Р±РёРЅР°СЂРЅ") || lower_prompt.contains("РґРІРѕРёС‡РЅ") || lower_prompt.contains("binary search") {
            format!("Р‘РёРЅР°СЂРЅС‹Р№ РїРѕРёСЃРє O(log N) РЅР° {}", if lower_prompt.contains("python") || lower_prompt.contains("РїРёС‚РѕРЅ") { "Python" } else if lower_prompt.contains("rust") || lower_prompt.contains("СЂР°СЃС‚") { "Rust" } else { "C++" })
        } else if lower_prompt.contains("bfs") || lower_prompt.contains("РІ С€РёСЂРёРЅСѓ") {
            format!("РџРѕРёСЃРє РІ С€РёСЂРёРЅСѓ (BFS) РЅР° {}", if lower_prompt.contains("rust") || lower_prompt.contains("СЂР°СЃС‚") { "Rust" } else { "Python" })
        } else if lower_prompt.contains("РІР»Р°РґРµРЅ") || lower_prompt.contains("ownership") {
            "Р’Р»Р°РґРµРЅРёРµ Рё Р·Р°РёРјСЃС‚РІРѕРІР°РЅРёРµ СЂРµСЃСѓСЂСЃРѕРІ (Rust)".to_string()
        } else if is_smalltalk_status {
            "РўРµРєСѓС‰РµРµ СЃРѕСЃС‚РѕСЏРЅРёРµ Рё РґРµР»Р° [РґРµР»Р°, СЃС‚Р°Р±РёР»СЊРЅРѕСЃС‚СЊ, Р±Р°Р»Р°РЅСЃ]".to_string()
        } else if is_greeting {
            "РџСЂРёРІРµС‚СЃС‚РІРёРµ Рё РіРѕС‚РѕРІРЅРѕСЃС‚СЊ Рє РґРёР°Р»РѕРіСѓ [РїСЂРёРІРµС‚, РєРѕРЅС‚Р°РєС‚]".to_string()
        } else if is_open_question {
            "РћС‚РєСЂС‹С‚С‹Р№ РІРѕРїСЂРѕСЃ / Рѕ СЃРµР±Рµ [РјС‹С€Р»РµРЅРёРµ, СЃРїРѕСЃРѕР±РЅРѕСЃС‚Рё, РёРЅС‚РµСЂРµСЃ]".to_string()
        } else if lower_prompt.contains("РґСѓРјР°") || lower_prompt.contains("РјС‹СЃР»") {
            "РЎР°РјРѕР°РЅР°Р»РёР· Рё СЂР°Р·РјС‹С€Р»РµРЅРёСЏ [РґСѓРјР°С‚СЊ, СЃРµР№С‡Р°СЃ]".to_string()
        } else if lower_prompt.contains("Р·РІРµР·Рґ") || lower_prompt.contains("Р·РІС‘Р·Рґ") || lower_prompt.contains("РєРѕСЃРјРѕСЃ") {
            "РЎС‚СЂРѕРµРЅРёРµ Р·РІС‘Р·Рґ Рё С‚РµСЂРјРѕРґРёРЅР°РјРёРєР° [Р·РІС‘Р·РґС‹, РєРѕСЃРјРѕСЃ, РіР°Р·]".to_string()
        } else if lower_prompt.contains("СЃРѕРЅ") || lower_prompt.contains("СЃРїСЏС‚") {
            "РљРѕРЅСЃРѕР»РёРґР°С†РёСЏ РїР°РјСЏС‚Рё Рё РїРѕР»СЊР·Р° СЃРЅР° [СЃРѕРЅ, РїР°РјСЏС‚СЊ]".to_string()
        } else if lower_prompt.contains("РІРѕРґР°") || lower_prompt.contains("СЌРЅРµСЂРі") {
            "Р­РЅРµСЂРіРёСЏ Рё РєСЂСѓРіРѕРІРѕСЂРѕС‚ РІРѕРґС‹ [РІРѕРґР°, СЌРЅРµСЂРіРёСЏ, Р¶РёР·РЅСЊ]".to_string()
        } else {
            format!("РўРµРјР°С‚РёС‡РµСЃРєРёР№ РєРѕРЅС‚РµРєСЃС‚: {}", query_tokens.iter().take(3).copied().collect::<Vec<&str>>().join(" "))
        };

        let source_str = if insight_opt.is_some() {
            "РќРѕРІС‹Р№ РјРѕСЃС‚ РёРЅСЃР°Р№С‚Р° (Creative Synthesis)".to_string()
        } else if !hippo_context.is_empty() {
            "РљРѕРЅС‚РµРєСЃС‚ РіРёРїРїРѕРєР°РјРїР° (Recurrent Short-Term Memory)".to_string()
        } else {
            "РЎРїР°Р№РєРѕРІР°СЏ РїР°РјСЏС‚СЊ (STDP & Hebbian Plasticity)".to_string()
        };

        let telemetry_trace = format!(
            "рџ”Ќ [РўР•Р›Р•РњР•РўР РРЇ РЇР”Р Рђ]:\nвЂў РўРµРјР° РёР· РІРѕРїСЂРѕСЃР°: {}\nвЂў РђРєС‚РёРІРЅС‹Рµ СЃРёРЅР°РїСЃС‹: {}\nвЂў РСЃС‚РѕС‡РЅРёРє: {}",
            topic_name, active_synapses_str, source_str
        );

        // Record in Hippocampus
        self.hippocampus.record_turn(
            prompt.to_string(),
            query_tokens.iter().map(|s| s.to_string()).collect(),
            ru_translation.clone(),
            generated_concepts.clone(),
            self.event_bus.current_tick as usize,
        );

        (ru_translation, generated_concepts, insight_opt, telemetry_trace)
    }

}
