use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const EBK_MAGIC: [u8; 4] = *b"EBK1";

#[derive(Debug, Clone, PartialEq)]
pub struct FactTriple {
    pub subject: u32,
    pub predicate: u16,
    pub object: u32,
    pub confidence: f32,
    pub source_id: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PassageChunk {
    pub id: u32,
    pub title_id: u32,
    pub text: String,
    pub simhash64: u64,
}

#[derive(Debug, Clone)]
pub struct KbHit {
    pub passage_id: u32,
    pub text: String,
    pub kb_support: f32,
    pub is_user_fact: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UserSegment {
    pub facts: Vec<FactTriple>,
    pub passages: Vec<PassageChunk>,
    pub provenance: String,
}

impl UserSegment {
    pub fn new(provenance: &str) -> Self {
        Self {
            facts: Vec::new(),
            passages: Vec::new(),
            provenance: provenance.to_string(),
        }
    }

    pub fn append_fact(&mut self, subject: u32, predicate: u16, object: u32, confidence: f32, text: String) {
        let id = 1_000_000 + self.passages.len() as u32;
        self.facts.push(FactTriple {
            subject,
            predicate,
            object,
            confidence,
            source_id: id,
        });
        let simhash64 = KnowledgeBase::compute_simhash(&text);
        self.passages.push(PassageChunk {
            id,
            title_id: subject,
            text,
            simhash64,
        });
    }
}

#[derive(Debug, Clone)]
pub struct KnowledgeBase {
    pub triples: Vec<FactTriple>,
    pub passages: Vec<PassageChunk>,
    pub inverted_index: HashMap<String, Vec<u32>>,
    pub title_index: HashMap<String, Vec<u32>>,
    pub doc_lengths: HashMap<u32, usize>,
    pub total_doc_len: usize,
    pub id_to_idx: HashMap<u32, usize>,
    pub triple_sources: HashSet<u32>,
    pub avg_doc_len: f32,
    pub user_segment: UserSegment,
}

impl Default for KnowledgeBase {
    fn default() -> Self {
        Self::new()
    }
}

impl KnowledgeBase {
    pub fn new() -> Self {
        Self {
            triples: Vec::new(),
            passages: Vec::new(),
            inverted_index: HashMap::new(),
            title_index: HashMap::new(),
            doc_lengths: HashMap::new(),
            total_doc_len: 0,
            id_to_idx: HashMap::new(),
            triple_sources: HashSet::new(),
            avg_doc_len: 1.0,
            user_segment: UserSegment::new("dialogue_user"),
        }
    }

    pub fn load_or_starter(path: &str) -> Self {
        if Path::new(path).exists() {
            if let Ok(kb) = Self::load_ebk(path) {
                return kb;
            }
        }
        Self::with_starter_pack()
    }

    pub fn with_starter_pack() -> Self {
        let mut kb = Self::new();
        let starter_passages = [
            "Rust — системный компилируемый язык со строгой типизацией и моделью владения (ownership), гарантирующий безопасность памяти без сборщика мусора.",
            "Python — интерпретируемый язык с динамической типизацией и чистым синтаксисом на отступах, удобный для скриптов и анализа данных.",
            "C++ — высокопроизводительный компилируемый язык с прямым управлением памятью, указателями и шаблонами.",
            "event_driven_brain — событийно-ориентированный спайковый когнитивный движок на Rust с 6 слоями, STD-усталостью, STDP-пластичностью и сном.",
            "STDP (Spike-Timing-Dependent Plasticity) усиливает синаптические веса при причинно-следственном совпадении спайков и ослабляет при обратном порядке.",
            "Консолидация во сне (Sleep) переносит устойчивые следы из гиппокампа и overlay в базовые веса коры и обрезает слабые синапсы.",
            "Two Sum решается за O(n) через хэш-таблицу: для каждого элемента проверяется наличие дополнения target - x.",
            "Бинарный поиск работает за O(log n) на отсортированном массиве, сужая границы left и right.",
            "Закон сохранения энергии утверждает, что полная энергия замкнутой системы остаётся постоянной во времени.",
            "Второй закон Ньютона связывает силу, массу и ускорение формулой F = m * a.",
            "Привет и приветствие — доброе обращение при начале диалога: система принимает текст, находит знания в памяти и даёт ясный ответ на русском языке.",
            "Дела и состояние системы — всё работает хорошо и стабильно: нейронная память и база знаний готовы к работе и отвечают на вопросы.",
            "Что ты умеешь — система умеет отвечать на научные и бытовые вопросы по-русски, объяснять явления природы и писать программы на Rust и Python.",
            "Кто ты и как ты думаешь — это интеллектуальная нейронная система на основе памяти, ассоциаций и логических связей без обратного обучения.",
        ];
        for (i, text) in starter_passages.iter().enumerate() {
            kb.add_passage(i as u32, i as u32, text);
            kb.add_triple(FactTriple {
                subject: i as u32,
                predicate: 1,
                object: (i as u32) + 100,
                confidence: 0.95,
                source_id: i as u32,
            });
        }
        kb
    }

    pub fn tokenize(text: &str) -> Vec<String> {
        let s: String = text
            .chars()
            .filter(|&c| c != '\u{0301}')
            .map(|c| match c {
                'ё' | 'Ё' => 'е',
                _ => c,
            })
            .collect();
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|tok| tok.chars().count() >= 2)
            .map(|tok| tok.to_string())
            .collect()
    }

    pub fn compute_simhash(text: &str) -> u64 {
        let mut v = [0i32; 64];
        for tok in Self::tokenize(text) {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in tok.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            for i in 0..64 {
                if (h >> i) & 1 == 1 {
                    v[i] += 1;
                } else {
                    v[i] -= 1;
                }
            }
        }
        let mut simhash = 0u64;
        for i in 0..64 {
            if v[i] > 0 {
                simhash |= 1u64 << i;
            }
        }
        simhash
    }

    pub fn add_triple(&mut self, triple: FactTriple) {
        self.triple_sources.insert(triple.source_id);
        self.triples.push(triple);
    }

    pub fn add_passage(&mut self, id: u32, title_id: u32, text: &str) {
        self.add_passage_internal(id, title_id, text, None);
    }

    fn add_passage_internal(&mut self, id: u32, title_id: u32, text: &str, precomputed_simhash: Option<u64>) {
        let tokens = Self::tokenize(text);
        let simhash64 = precomputed_simhash.unwrap_or_else(|| Self::compute_simhash_tokens(&tokens));
        let dlen = tokens.len().max(1);
        let prev = self.doc_lengths.insert(id, dlen).unwrap_or(0);
        self.total_doc_len = self.total_doc_len.saturating_sub(prev) + dlen;

        let mut seen = HashSet::with_capacity(tokens.len());
        for tok in tokens {
            if seen.insert(tok.clone()) {
                self.inverted_index.entry(tok).or_default().push(id);
            }
        }

        let idx = self.passages.len();
        self.id_to_idx.insert(id, idx);

        if text.chars().count() >= 85 {
            let clean_head_str: String = text.chars().filter(|&c| c != '\u{0301}').take(80).collect();
            let mut seen_t = HashSet::new();
            if let Some(pos) = clean_head_str.find(" — ").or_else(|| clean_head_str.find(" - ")) {
                for t in Self::tokenize(&clean_head_str[..pos]) {
                    if seen_t.insert(t.clone()) {
                        self.title_index.entry(t).or_default().push(id);
                    }
                }
            }
            if text.chars().count() >= 100 {
                for t in Self::tokenize(&clean_head_str).into_iter().take(2) {
                    if seen_t.insert(t.clone()) {
                        self.title_index.entry(t).or_default().push(id);
                    }
                }
            }
        }

        self.passages.push(PassageChunk {
            id,
            title_id,
            text: text.to_string(),
            simhash64,
        });

        self.avg_doc_len = (self.total_doc_len as f32 / self.doc_lengths.len().max(1) as f32).max(1.0);
    }

    fn compute_simhash_tokens(tokens: &[String]) -> u64 {
        let mut v = [0i32; 64];
        for tok in tokens {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in tok.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            for i in 0..64 {
                if (h >> i) & 1 == 1 {
                    v[i] += 1;
                } else {
                    v[i] -= 1;
                }
            }
        }
        let mut simhash = 0u64;
        for i in 0..64 {
            if v[i] > 0 {
                simhash |= 1u64 << i;
            }
        }
        simhash
    }

    /// Двухстадийный поиск: Стадия 1 (BM25 + SimHash top-128) -> Стадия 2 (реранк и top-K).
    pub fn query(&self, query: &str, top_k: usize) -> Vec<KbHit> {
        let q_tokens = Self::tokenize(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }
        let q_simhash = Self::compute_simhash(query);
        let n_docs = (self.passages.len() + self.user_segment.passages.len()).max(1) as f32;
        let k1 = 1.5f32;
        let b = 0.20f32;

        // Стадия 1: BM25 по инвертированному индексу (игнорируем частые стоп-слова в запросе)
        let stop_words: HashSet<&str> = [
            "что", "как", "это", "такое", "почему", "зачем", "где", "когда", "кто",
            "про", "для", "или", "при", "под", "над", "без", "между", "через",
            "расскажи", "объясни", "покажи", "привет", "дела", "быть", "может",
            "умеешь", "думаешь", "работает", "устроена", "устроен", "помогает",
            "важно", "нужна", "нужно", "ты", "вы", "мы", "ли", "очень",
        ]
        .into_iter()
        .collect();
        let mut filtered_q: Vec<&str> = q_tokens
            .iter()
            .map(|s| s.as_str())
            .filter(|t| !stop_words.contains(*t))
            .collect();
        if filtered_q.is_empty() {
            filtered_q = q_tokens.iter().map(|s| s.as_str()).collect();
        }

        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut tok_idfs: Vec<(String, String, f32)> = Vec::new();
        for tok in &filtered_q {
            let mut matched_idf = 1.0f32;
            let stem: String = tok.chars().take(5).collect();
            if let Some(doc_ids) = self.inverted_index.get(*tok) {
                let df = doc_ids.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
                matched_idf = idf;
                let weight_idf = idf.powf(1.6);
                for &doc_id in doc_ids {
                    let dl = (*self.doc_lengths.get(&doc_id).unwrap_or(&1) as f32).max(14.0);
                    let bm25 = weight_idf * (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * (dl / self.avg_doc_len)));
                    *scores.entry(doc_id).or_insert(0.0) += bm25;
                }
            } else if tok.chars().count() >= 5 {
                // Фоллбек по основе (>=5 симв.) для морфологических форм редких слов ("нейросеть" ~ "нейросет*")
                let mut total_hits = 0usize;
                for (k, doc_ids) in &self.inverted_index {
                    if k.starts_with(&stem) {
                        let df = (doc_ids.len() as f32).max(1.0);
                        let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
                        matched_idf = matched_idf.max(idf);
                        let weight_idf = idf.powf(1.3);
                        for &doc_id in doc_ids.iter().take(40) {
                            let dl = (*self.doc_lengths.get(&doc_id).unwrap_or(&1) as f32).max(14.0);
                            let bm25 = weight_idf * (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * (dl / self.avg_doc_len)));
                            *scores.entry(doc_id).or_insert(0.0) += bm25 * 0.8;
                        }
                        total_hits += 1;
                        if total_hits >= 16 {
                            break;
                        }
                    }
                }
            }
            tok_idfs.push(((*tok).to_string(), stem, matched_idf));
        }

        tok_idfs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let rarest_tok = tok_idfs.first().map(|x| x.0.as_str()).unwrap_or("");
        let rarest_stem = tok_idfs.first().map(|x| x.1.as_str()).unwrap_or("");

        // Заголовочный/определенческий буст (BM25F): точный + корневой поиск по всему title_index + мультисловные заголовки
        let mut title_hits: HashMap<u32, usize> = HashMap::new();
        for (tok, _, idf) in &tok_idfs {
            let mut seen_for_tok: HashSet<u32> = HashSet::new();
            if let Some(title_ids) = self.title_index.get(tok) {
                for &doc_id in title_ids.iter().take(64) {
                    if seen_for_tok.insert(doc_id) {
                        *scores.entry(doc_id).or_insert(0.0) += idf * 9.0;
                        *title_hits.entry(doc_id).or_insert(0) += 1;
                    }
                }
            }
            let tlen = tok.chars().count();
            if tlen >= 4 {
                let trim_n = if tlen >= 7 { tlen - 2 } else { tlen - 1 };
                let root: String = tok.chars().take(trim_n.max(3)).collect();
                for (k, title_ids) in &self.title_index {
                    let klen = k.chars().count();
                    if klen >= 3 && klen <= tlen + 2 && k.starts_with(root.as_str()) {
                        for &doc_id in title_ids.iter().take(24) {
                            if seen_for_tok.insert(doc_id) {
                                *scores.entry(doc_id).or_insert(0.0) += idf * 5.5;
                                *title_hits.entry(doc_id).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        for (doc_id, count) in title_hits {
            if count >= 2 {
                *scores.entry(doc_id).or_insert(0.0) += 22.0 * (count as f32);
            }
        }

        // Учитываем UserSegment (append-only факты из диалога)
        let mut user_hits: Vec<KbHit> = Vec::new();
        for up in &self.user_segment.passages {
            let hamming = (q_simhash ^ up.simhash64).count_ones();
            let sim_bonus = (64 - hamming) as f32 / 64.0;
            let overlap = q_tokens
                .iter()
                .filter(|t| up.text.to_lowercase().contains(t.as_str()))
                .count() as f32;
            if overlap > 0.0 || hamming <= 20 {
                user_hits.push(KbHit {
                    passage_id: up.id,
                    text: up.text.clone(),
                    kb_support: (overlap * 0.6 + sim_bonus * 0.4).min(2.0),
                    is_user_fact: true,
                });
            }
        }

        let mut stage1: Vec<(u32, f32)> = scores.into_iter().collect();
        stage1.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        stage1.truncate(128);

        // Стадия 2: Реранк без раннего насыщения (.min(2.0) убрано), с бонусом обзорных определений и анти-шумом
        let q_lower = query.to_lowercase();
        let mut hits: Vec<KbHit> = Vec::with_capacity(stage1.len() + user_hits.len());
        for (doc_id, bm25_score) in stage1 {
            if let Some(&idx) = self.id_to_idx.get(&doc_id) {
                let p = &self.passages[idx];
                let p_low = p.text.replace('\u{0301}', "").to_lowercase().replace('ё', "е");
                let hamming = (q_simhash ^ p.simhash64).count_ones();
                let sim_score = (64 - hamming) as f32 / 64.0;
                let covered_idf: f32 = tok_idfs
                    .iter()
                    .filter(|(t, st, _)| {
                        p_low.contains(t.as_str()) || (st.chars().count() >= 5 && p_low.contains(st.as_str()))
                    })
                    .map(|(_, _, idf)| idf * 0.12)
                    .sum();
                let exact_match_bonus = if filtered_q.len() >= 2 && filtered_q.iter().all(|t| p_low.contains(*t)) {
                    0.95
                } else {
                    0.0
                };
                let phrase_bonus = if filtered_q.len() >= 2 && p_low.contains(&filtered_q.join(" ")) {
                    0.75
                } else {
                    0.0
                };
                let lead_chars: String = p_low.chars().take(100).collect();
                let has_rarest_lead = !rarest_tok.is_empty()
                    && (lead_chars.contains(rarest_tok)
                        || (rarest_stem.chars().count() >= 5 && lead_chars.contains(rarest_stem)));
                let def_bonus = if p.text.chars().count() >= 110 && has_rarest_lead {
                    if p.text.contains(" — ") || p.text.contains(" - ") {
                        1.45
                    } else {
                        0.75
                    }
                } else {
                    0.0
                };
                let stub_penalty = if p.text.chars().count() < 65
                    || p_low.contains("малой советской энциклопедии")
                    || p_low.contains("значения)")
                    || (p_low.contains("футболист") && !q_lower.contains("футбол"))
                    || (p_low.contains("актер") && !q_lower.contains("актер") && !q_lower.contains("кино"))
                    || (p_low.contains("режиссер") && !q_lower.contains("кино"))
                    || ((p_low.contains("фильм") || p_low.contains("сериал")) && !q_lower.contains("фильм") && !q_lower.contains("кино"))
                    || ((p_low.contains("роман") || p_low.contains("повесть")) && !q_lower.contains("литератур") && !q_lower.contains("книг"))
                {
                    -4.50
                } else {
                    0.0
                };
                let triple_bonus = if self.triple_sources.contains(&doc_id) {
                    0.15
                } else {
                    0.0
                };
                let support = (bm25_score * 0.08 + sim_score * 0.4 + covered_idf + triple_bonus + exact_match_bonus + phrase_bonus + def_bonus + stub_penalty)
                    .clamp(0.05, 6.0);
                hits.push(KbHit {
                    passage_id: p.id,
                    text: p.text.clone(),
                    kb_support: support,
                    is_user_fact: false,
                });
            }
        }
        hits.extend(user_hits);
        hits.sort_by(|a, b| {
            b.kb_support
                .partial_cmp(&a.kb_support)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // Фильтруем нерелевантный шум, если найдены сильные попадания
        if let Some(best_sup) = hits.first().map(|h| h.kb_support) {
            let min_sup = (best_sup * 0.55).max(0.25);
            let filtered: Vec<KbHit> = hits.iter().filter(|h| h.kb_support >= min_sup).cloned().collect();
            if filtered.len() >= 3 {
                hits = filtered;
            }
        }
        hits.truncate(top_k);
        hits
    }

    pub fn save_ebk(&self, path: &str) -> std::io::Result<()> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(self.passages.len() as u32).to_le_bytes());
        for p in &self.passages {
            payload.extend_from_slice(&p.id.to_le_bytes());
            payload.extend_from_slice(&p.title_id.to_le_bytes());
            payload.extend_from_slice(&p.simhash64.to_le_bytes());
            let bytes = p.text.as_bytes();
            payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            payload.extend_from_slice(bytes);
        }
        payload.extend_from_slice(&(self.triples.len() as u32).to_le_bytes());
        for t in &self.triples {
            payload.extend_from_slice(&t.subject.to_le_bytes());
            payload.extend_from_slice(&t.predicate.to_le_bytes());
            payload.extend_from_slice(&t.object.to_le_bytes());
            payload.extend_from_slice(&t.confidence.to_le_bytes());
            payload.extend_from_slice(&t.source_id.to_le_bytes());
        }

        let crc = crc32_bytes(&payload);
        let mut f = File::create(path)?;
        f.write_all(&EBK_MAGIC)?;
        f.write_all(&crc.to_le_bytes())?;
        f.write_all(&payload)?;
        Ok(())
    }

    pub fn load_ebk(path: &str) -> std::io::Result<Self> {
        let mut f = File::open(path)?;
        let mut header = [0u8; 8];
        f.read_exact(&mut header)?;
        if header[0..4] != EBK_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid EBK1 magic",
            ));
        }
        let expected_crc = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let mut payload = Vec::new();
        f.read_to_end(&mut payload)?;
        if crc32_bytes(&payload) != expected_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "EBK1 CRC32 mismatch",
            ));
        }

        let mut kb = Self::new();
        let mut pos = 0usize;
        let p_count = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        kb.passages.reserve(p_count);
        kb.doc_lengths.reserve(p_count);
        kb.id_to_idx.reserve(p_count);
        for _ in 0..p_count {
            let id = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let title_id = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let simhash = u64::from_le_bytes(payload[pos..pos + 8].try_into().unwrap());
            pos += 8;
            let len = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let text = String::from_utf8_lossy(&payload[pos..pos + len]).to_string();
            pos += len;
            kb.add_passage_internal(id, title_id, &text, Some(simhash));
        }

        let t_count = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        kb.triples.reserve(t_count);
        for _ in 0..t_count {
            let subject = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let predicate = u16::from_le_bytes(payload[pos..pos + 2].try_into().unwrap());
            pos += 2;
            let object = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let confidence = f32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let source_id = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 4;
            kb.add_triple(FactTriple {
                subject,
                predicate,
                object,
                confidence,
                source_id,
            });
        }
        Ok(kb)
    }
}

fn crc32_bytes(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kb_bm25_and_simhash_query() {
        let kb = KnowledgeBase::with_starter_pack();
        let hits = kb.query("Rust ownership безопасность памяти", 16);
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("Rust"));
        assert!(hits[0].kb_support > 0.2);
    }

    #[test]
    fn test_user_segment_append_only() {
        let mut kb = KnowledgeBase::with_starter_pack();
        kb.user_segment.append_fact(42, 1, 99, 0.9, "Камиль разрабатывает спайковый движок на Rust".to_string());
        let hits = kb.query("Камиль спайковый движок", 8);
        assert!(hits.iter().any(|h| h.is_user_fact && h.text.contains("Камиль")));
    }

    #[test]
    fn test_ebk_save_and_load_roundtrip() {
        let kb = KnowledgeBase::with_starter_pack();
        let path = "golden/test_kb_roundtrip.ebk";
        std::fs::create_dir_all("golden").unwrap();
        kb.save_ebk(path).expect("save_ebk failed");
        let loaded = KnowledgeBase::load_ebk(path).expect("load_ebk failed");
        assert_eq!(loaded.passages.len(), kb.passages.len());
        assert_eq!(loaded.triples.len(), kb.triples.len());
        let _ = std::fs::remove_file(path);
    }
}
