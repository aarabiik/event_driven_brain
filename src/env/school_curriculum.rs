use std::path::Path;
use crate::env::concept_corpus::generate_natural_speech_corpus;
use crate::env::concept_lang::ru_to_concepts;

/// Structured curriculum entry for Stage 3 (School Curriculum: Rust, Python, C++, Algorithms)
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CurriculumItem {
    pub question: String,
    pub concepts: Vec<String>,
    pub answer: String,
    pub rust_code: Option<String>,
    pub python_code: Option<String>,
    pub cpp_code: Option<String>,
}

/// Parses `school_code_curriculum.md` into structured curriculum entries
pub fn load_school_curriculum<P: AsRef<Path>>(path: P) -> Result<Vec<CurriculumItem>, String> {
    let content = std::fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to read curriculum file: {}", e))?;

    let mut items = Vec::new();
    let mut current_q: Option<String> = None;
    let mut current_c: Vec<String> = Vec::new();
    let mut current_a: String = String::new();
    let mut current_rust: Vec<String> = Vec::new();
    let mut current_python: Vec<String> = Vec::new();
    let mut current_cpp: Vec<String> = Vec::new();

    enum ParseSection {
        None,
        Rust,
        Python,
        Cpp,
    }
    let mut section = ParseSection::None;

    let flush_item = |q: &mut Option<String>,
                      c: &mut Vec<String>,
                      a: &mut String,
                      r: &mut Vec<String>,
                      p: &mut Vec<String>,
                      cpp: &mut Vec<String>,
                      items: &mut Vec<CurriculumItem>| {
        if let Some(question) = q.take() {
            let rust_code = if r.is_empty() {
                None
            } else {
                Some(r.join("\n").trim().to_string())
            };
            let python_code = if p.is_empty() {
                None
            } else {
                Some(p.join("\n").trim().to_string())
            };
            let cpp_code = if cpp.is_empty() {
                None
            } else {
                Some(cpp.join("\n").trim().to_string())
            };

            items.push(CurriculumItem {
                question,
                concepts: std::mem::take(c),
                answer: a.trim().to_string(),
                rust_code,
                python_code,
                cpp_code,
            });
            a.clear();
            r.clear();
            p.clear();
            cpp.clear();
        }
    };

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("[Q]:") {
            flush_item(
                &mut current_q,
                &mut current_c,
                &mut current_a,
                &mut current_rust,
                &mut current_python,
                &mut current_cpp,
                &mut items,
            );
            current_q = Some(trimmed[4..].trim().to_string());
            section = ParseSection::None;
        } else if trimmed.starts_with("[C]:") {
            let raw = trimmed[4..].trim();
            current_c = raw
                .split("->")
                .map(|token| token.trim().to_string())
                .filter(|token| !token.is_empty())
                .collect();
            section = ParseSection::None;
        } else if trimmed.starts_with("[A]:") {
            current_a = trimmed[4..].trim().to_string();
            section = ParseSection::None;
        } else if trimmed.starts_with("[RUST]:") {
            section = ParseSection::Rust;
        } else if trimmed.starts_with("[PYTHON]:") {
            section = ParseSection::Python;
        } else if trimmed.starts_with("[CPP]:") {
            section = ParseSection::Cpp;
        } else if trimmed.starts_with("====")
            || (trimmed.starts_with('#') && matches!(section, ParseSection::None))
        {
            section = ParseSection::None;
        } else {
            match section {
                ParseSection::Rust => current_rust.push(line.to_string()),
                ParseSection::Python => current_python.push(line.to_string()),
                ParseSection::Cpp => current_cpp.push(line.to_string()),
                ParseSection::None => {
                    if !current_a.is_empty() && !trimmed.is_empty() {
                        current_a.push(' ');
                        current_a.push_str(trimmed);
                    }
                }
            }
        }
    }

    flush_item(
        &mut current_q,
        &mut current_c,
        &mut current_a,
        &mut current_rust,
        &mut current_python,
        &mut current_cpp,
        &mut items,
    );

    Ok(items)
}

/// Matches user query to curriculum item based on keyword tokens and semantic concepts
pub fn match_curriculum_item<'a>(
    prompt: &str,
    items: &'a [CurriculumItem],
) -> Option<&'a CurriculumItem> {
    let lower_prompt = prompt.to_lowercase();

    // Ignore pure social greetings and pleasantries
    if lower_prompt.contains("привет")
        || lower_prompt.contains("здравствуй")
        || lower_prompt.contains("как дела")
        || lower_prompt.contains("как пожива")
        || lower_prompt.contains("добрый")
        || lower_prompt.contains("доброе")
    {
        // Only allow code matching if explicit code keyword present
        if !lower_prompt.contains("код")
            && !lower_prompt.contains("rust")
            && !lower_prompt.contains("python")
            && !lower_prompt.contains("c++")
            && !lower_prompt.contains("алгоритм")
            && !lower_prompt.contains("поиск")
            && !lower_prompt.contains("граф")
        {
            return None;
        }
    }

    let stopwords = [
        "как", "что", "это", "где", "для", "или", "при", "чем", "так", "кто", "зачем", "она",
        "оно", "они", "ты", "мы", "вы", "же", "ли", "бы", "то", "на", "по", "из", "без", "нужна",
        "нужно", "сделать", "работает", "работают",
    ];

    let prompt_words: Vec<&str> = lower_prompt
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '&' && c != '+')
        .filter(|w| w.len() >= 2 && !stopwords.contains(w))
        .collect();

    let mut best_match: Option<(&'a CurriculumItem, usize)> = None;

    for item in items {
        let lower_q = item.question.to_lowercase();
        let q_words: Vec<&str> = lower_q
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '&' && c != '+')
            .filter(|w| w.len() >= 2 && !stopwords.contains(w))
            .collect();

        let mut matches = 0;
        for &pw in &prompt_words {
            if q_words.contains(&pw) {
                matches += 3;
            } else if lower_q.contains(pw) {
                matches += 1;
            }
        }

        // Direct key substring bonuses
        if (lower_prompt.contains("бинарный") && lower_q.contains("бинарный"))
            || (lower_prompt.contains("binary search") && lower_q.contains("binary search"))
            || (lower_prompt.contains("two sum") && lower_q.contains("two sum"))
            || (lower_prompt.contains("bfs") && lower_q.contains("bfs"))
            || (lower_prompt.contains("в ширин") && lower_q.contains("в ширин"))
            || (lower_prompt.contains("владени") && lower_q.contains("владени"))
            || (lower_prompt.contains("ownership") && lower_q.contains("ownership"))
            || (lower_prompt.contains("&mut") && lower_q.contains("&mut"))
            || (lower_prompt.contains("raii") && lower_q.contains("raii"))
            || (lower_prompt.contains("asyncio") && lower_q.contains("asyncio"))
            || (lower_prompt.contains("декоратор") && lower_q.contains("декоратор"))
            || (lower_prompt.contains("dataclass") && lower_q.contains("dataclass"))
            || (lower_prompt.contains("yield") && lower_q.contains("yield"))
            || (lower_prompt.contains("panic") && lower_q.contains("panic"))
            || (lower_prompt.contains("if else") && lower_q.contains("if else"))
            || (lower_prompt.contains("цикл") && lower_q.contains("цикл"))
            || (lower_prompt.contains("функци") && lower_q.contains("функци"))
            || (lower_prompt.contains("переменн") && lower_q.contains("переменн"))
            || (lower_prompt.contains("вектор") && lower_q.contains("vector"))
            || (lower_prompt.contains("шаблон") && lower_q.contains("шаблон"))
            || (lower_prompt.contains("jthread") && lower_q.contains("jthread"))
        {
            matches += 15;
        }

        if matches >= 3 {
            if let Some((_, best_score)) = best_match {
                if matches > best_score {
                    best_match = Some((item, matches));
                }
            } else {
                best_match = Some((item, matches));
            }
        }
    }

    best_match.map(|(it, _)| it)
}

/// Formats code snippets for display with markdown / visualizer code blocks
#[allow(dead_code)]
pub fn format_curriculum_code_blocks(item: &CurriculumItem) -> String {
    let mut out = String::new();
    if let Some(ref r) = item.rust_code {
        out.push_str("\n\n```rust\n");
        out.push_str(r);
        out.push_str("\n```");
    }
    if let Some(ref py) = item.python_code {
        out.push_str("\n\n```python\n");
        out.push_str(py);
        out.push_str("\n```");
    }
    if let Some(ref cpp) = item.cpp_code {
        out.push_str("\n\n```cpp\n");
        out.push_str(cpp);
        out.push_str("\n```");
    }
    out
}

/// Generates ~350,000+ char fine-tuning corpus:
/// 80% code curriculum items (question->concepts, concept chains, language associations)
/// + 20% conversational examples from `generate_natural_speech_corpus` to prevent catastrophic forgetting.
pub fn generate_school_training_corpus(items: &[CurriculumItem]) -> String {
    let mut corpus = String::with_capacity(400_000);

    // 1. Gather 20% conversational baseline from natural speech corpus
    let natural_corpus = generate_natural_speech_corpus();
    let natural_lines: Vec<&str> = natural_corpus
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();

    let mut nat_idx = 0;

    // Precompute concept representations once for speed
    let precomputed: Vec<(String, String)> = items
        .iter()
        .map(|it| (it.concepts.join(" "), ru_to_concepts(&it.question)))
        .collect();

    // 2. Repeat curriculum items with multi-turn variations
    // 25 items * 45 repetitions = 1,125 curriculum dialogue pairs
    for epoch in 0..45 {
        for (idx, item) in items.iter().enumerate() {
            let (ref c_seq, ref q_concepts) = precomputed[idx];

            // Pair A: Natural question in concepts -> answer concepts
            corpus.push_str(&format!(
                "jan toki: {} ilo_sona toki: {}\n",
                q_concepts, c_seq
            ));

            // Pair B: Declarative concept chain
            corpus.push_str(&format!("{}\n", c_seq));

            // Pair C: First concept question
            if let Some(first_c) = item.concepts.first() {
                corpus.push_str(&format!(
                    "jan toki: seme {}? ilo_sona toki: {}\n",
                    first_c, c_seq
                ));
            }

            // Pair D: Associative sub-chains (bi-gram wiring for smooth spiking rollout)
            for w in 0..item.concepts.len().saturating_sub(1) {
                corpus.push_str(&format!(
                    "{} li {} lon nasin ilo\n",
                    item.concepts[w],
                    item.concepts[w + 1]
                ));
            }

            // Pair E: Language associations
            if item.rust_code.is_some() {
                corpus.push_str(&format!(
                    "code_yazyk_rust li {} pali lon teh_pamyat_ram\n",
                    c_seq
                ));
            }
            if item.python_code.is_some() {
                corpus.push_str(&format!("code_yazyk_python li {} nasin\n", c_seq));
            }
            if item.cpp_code.is_some() {
                corpus.push_str(&format!("code_yazyk_cpp li {} speed synchro\n", c_seq));
            }

            // Interleave 20% conversational examples against forgetting
            if !natural_lines.is_empty() {
                for _ in 0..2 {
                    corpus.push_str(natural_lines[nat_idx % natural_lines.len()]);
                    corpus.push('\n');
                    nat_idx += 1;
                }
            }
        }

        // Add periodic reminder of identity and conversational empathy
        corpus.push_str(&format!(
            "tenpo_ni nanpa {} la jan toki: toki_pona, seme sina sona? ilo_sona toki: mi sona e toki_pona en pali ilo_linja pi Rust en Python en C++ jan_pona.\n",
            epoch + 1
        ));
    }

    corpus
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::concept_lang::CONCEPT_DICTIONARY;

    #[test]
    fn test_load_school_curriculum() {
        let items = load_school_curriculum("school_code_curriculum.md")
            .expect("school_code_curriculum.md must parse without error");

        assert_eq!(
            items.len(),
            25,
            "Curriculum must have exactly 25 items, got {}",
            items.len()
        );

        for (i, it) in items.iter().enumerate() {
            assert!(
                !it.question.is_empty(),
                "Item {} has empty question",
                i + 1
            );
            assert!(
                !it.concepts.is_empty(),
                "Item {} has empty concepts",
                i + 1
            );
            assert!(!it.answer.is_empty(), "Item {} has empty answer", i + 1);

            // Verify all concepts exist in dictionary
            for c in &it.concepts {
                let exists = CONCEPT_DICTIONARY.iter().any(|(slug, _, _)| slug == c);
                assert!(
                    exists,
                    "Concept '{}' in item {} does not exist in CONCEPT_DICTIONARY",
                    c,
                    i + 1
                );
            }
        }

        // Module 5 (algorithms) must have code in all 3 languages
        let bfs = items.iter().find(|it| it.question.contains("BFS")).unwrap();
        assert!(bfs.rust_code.is_some());
        assert!(bfs.python_code.is_some());
        assert!(bfs.cpp_code.is_some());

        let binary_search = items
            .iter()
            .find(|it| it.question.contains("бинарный"))
            .unwrap();
        assert!(binary_search.rust_code.is_some());
        assert!(binary_search.python_code.is_some());
        assert!(binary_search.cpp_code.is_some());

        let two_sum = items
            .iter()
            .find(|it| it.question.contains("Two Sum"))
            .unwrap();
        assert!(two_sum.rust_code.is_some());
        assert!(two_sum.python_code.is_some());
        assert!(two_sum.cpp_code.is_some());
    }

    #[test]
    fn test_curriculum_matching() {
        let items = load_school_curriculum("school_code_curriculum.md").unwrap();

        let m1 = match_curriculum_item("Как работает условие if else?", &items);
        assert!(m1.is_some());
        assert!(m1.unwrap().question.contains("if else"));

        let m2 = match_curriculum_item("Напиши бинарный поиск", &items);
        assert!(m2.is_some());
        assert!(m2.unwrap().question.contains("бинарный"));

        let m3 = match_curriculum_item("Как работает владение (Ownership) в Rust?", &items);
        assert!(m3.is_some());
        assert!(m3.unwrap().question.contains("владение"));

        let m_social = match_curriculum_item("Привет, как дела?", &items);
        assert!(m_social.is_none());
    }

    #[test]
    fn test_school_training_corpus_metrics() {
        let items = load_school_curriculum("school_code_curriculum.md").unwrap();
        let corpus = generate_school_training_corpus(&items);

        assert!(
            corpus.len() >= 300_000,
            "School corpus character length must be >= 300,000, got {}",
            corpus.len()
        );
        assert!(corpus.contains("code_var"));
        assert!(corpus.contains("code_yazyk_rust"));
        assert!(corpus.contains("toki_pona")); // Conversational preservation
        assert!(corpus.contains("jan_pona")); // Conversational preservation
    }
}
