use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use event_driven_brain::code::{render_program, validate_syntax, CodeDecoder, TargetLang};
use event_driven_brain::cortex::BrainSystem;
use event_driven_brain::kb::{FactTriple, KnowledgeBase};
use event_driven_brain::plasticity::FeedbackKind;
use event_driven_brain::sensory::is_toki_pona_token;

pub const MAX_VOCAB: usize = 32_768;
pub const TOP_K_EDGES: usize = 48;

fn ensure_raw_dirs() {
    for dir in ["data/raw/dict", "data/raw/fiction", "data/raw/code"] {
        let _ = std::fs::create_dir_all(dir);
    }
}

fn collect_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if exts.contains(&ext.to_lowercase().as_str()) {
                        out.push(p);
                    }
                }
            }
        }
    }
}

pub fn clean_markup(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_tag = false;
    for ch in line.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            '[' | ']' | '{' | '}' if !in_tag => {}
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Потоковое чтение файлов через BufReader (64 КБ) с очисткой и SimHash-дедупликацией.
fn stream_corpus_lines() -> (Vec<String>, Vec<String>) {
    ensure_raw_dirs();
    let mut dict_files = Vec::new();
    let mut general_files = Vec::new();

    collect_files(Path::new("data/raw/dict"), &["txt", "md", "jsonl"], &mut dict_files);
    collect_files(Path::new("data/raw/fiction"), &["txt", "md"], &mut general_files);
    collect_files(Path::new("data/raw/code"), &["rs", "py", "cpp", "md"], &mut general_files);
    collect_files(Path::new("data/raw"), &["txt", "md"], &mut general_files);

    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let mut dict_lines = Vec::new();
    let mut all_lines = Vec::new();

    let mut read_into = |files: &[PathBuf], is_dict: bool| {
        for path in files {
            if let Ok(f) = File::open(path) {
                let reader = BufReader::with_capacity(64 * 1024, f);
                for line in reader.lines().map_while(Result::ok) {
                    let cleaned = clean_markup(&line);
                    if cleaned.chars().count() < 8 {
                        continue;
                    }
                    let h = KnowledgeBase::compute_simhash(&cleaned);
                    if seen_hashes.insert(h) {
                        if is_dict {
                            dict_lines.push(cleaned.clone());
                        }
                        all_lines.push(cleaned);
                    }
                }
            }
        }
    };

    read_into(&dict_files, true);
    read_into(&general_files, false);

    if all_lines.is_empty() && Path::new("school_code_curriculum.md").exists() {
        if let Ok(f) = File::open("school_code_curriculum.md") {
            let reader = BufReader::with_capacity(64 * 1024, f);
            for line in reader.lines().map_while(Result::ok) {
                let cleaned = clean_markup(&line);
                if cleaned.chars().count() >= 8 && !cleaned.starts_with('#') {
                    all_lines.push(cleaned);
                }
            }
        }
    }
    if all_lines.is_empty() {
        all_lines.push("Спайковый когнитивный движок обучается через STDP и консолидацию во сне.".to_string());
        all_lines.push("Rust — это системный язык программирования с моделью владения.".to_string());
    }

    (dict_lines, all_lines)
}

pub fn build_dynamic_vocab(lines: &[String], max_vocab: usize) -> Vec<String> {
    let mut freq: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;
    for line in lines {
        for tok in KnowledgeBase::tokenize(line) {
            if !is_toki_pona_token(&tok) {
                *freq.entry(tok).or_insert(0) += 1;
                total += 1;
            }
        }
    }
    let min_freq = if total > 10_000 { 2 } else { 1 };
    let mut items: Vec<(String, usize)> = freq
        .into_iter()
        .filter(|(_, c)| *c >= min_freq)
        .collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(max_vocab);
    items.into_iter().map(|(w, _)| w).collect()
}

pub fn extract_definition_triple(line: &str, vocab_map: &HashMap<String, u32>, source_id: u32) -> Option<FactTriple> {
    let sep = if line.contains(" — это ") {
        " — это "
    } else if line.contains(" — ") {
        " — "
    } else {
        return None;
    };
    let mut parts = line.splitn(2, sep);
    let subj_str = parts.next()?.trim().to_lowercase();
    let obj_str = parts.next()?.trim().to_lowercase();
    let subj_tok = subj_str.split_whitespace().next()?;
    let obj_tok = obj_str.split_whitespace().next()?;
    let &subj_id = vocab_map.get(subj_tok).unwrap_or(&0);
    let &obj_id = vocab_map.get(obj_tok).unwrap_or(&1);
    Some(FactTriple {
        subject: subj_id,
        predicate: 1,
        object: obj_id,
        confidence: 0.92,
        source_id,
    })
}

fn stage_prep() -> (Vec<String>, Vec<String>) {
    let t0 = Instant::now();
    let (dict_lines, all_lines) = stream_corpus_lines();
    println!(
        "[prep] Streamed {} lines ({} dict) in {:.2} ms",
        all_lines.len(),
        dict_lines.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    (dict_lines, all_lines)
}

fn stage_stdp0(brain: &mut BrainSystem, lines: &[String]) -> Vec<String> {
    let t0 = Instant::now();
    let vocab = build_dynamic_vocab(lines, MAX_VOCAB);
    let vocab_map: HashMap<&str, usize> = vocab
        .iter()
        .enumerate()
        .map(|(i, w)| (w.as_str(), i))
        .collect();

    let n = vocab.len().max(brain.csr.num_neurons).max(1);
    let mut cooc: HashMap<(usize, usize), f32> = HashMap::new();
    for line in lines {
        let toks = KnowledgeBase::tokenize(line);
        for i in 0..toks.len() {
            let u = *vocab_map.get(toks[i].as_str()).unwrap_or(&(i % n));
            for j in (i + 1)..(i + 7).min(toks.len()) {
                let v = *vocab_map.get(toks[j].as_str()).unwrap_or(&(j % n));
                if u != v {
                    *cooc.entry((u, v)).or_insert(0.0) += 1.0 / (j - i) as f32;
                }
            }
        }
    }

    // Удержание Top-K = 48 исходящих связей на нейрон
    let mut per_node: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
    for ((u, v), w) in cooc {
        per_node.entry(u).or_default().push((v, w));
    }
    let mut kept_edges = 0usize;
    for (_, list) in per_node.iter_mut() {
        list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        list.truncate(TOP_K_EDGES);
        kept_edges += list.len();
    }

    let _ = std::fs::create_dir_all("data");
    let _ = std::fs::write("data/vocab.txt", vocab.join("\n"));
    brain.dynamic_vocab = vocab.clone();

    println!(
        "[stdp0] Built {} dynamic vocab, kept {} Top-K={} PMI edges in {:.2} ms",
        vocab.len(),
        kept_edges,
        TOP_K_EDGES,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    vocab
}

fn stage_kb(dict_lines: &[String], all_lines: &[String], vocab: &[String]) -> KnowledgeBase {
    let t0 = Instant::now();
    let mut kb = KnowledgeBase::with_starter_pack();
    let vocab_map: HashMap<String, u32> = vocab
        .iter()
        .enumerate()
        .map(|(i, w)| (w.clone(), i as u32))
        .collect();

    let mut next_id = kb.passages.len() as u32;
    for line in dict_lines.iter().chain(all_lines.iter()) {
        for chunk in line.as_bytes().chunks(512) {
            let text = String::from_utf8_lossy(chunk).to_string();
            kb.add_passage(next_id, next_id, &text);
            if let Some(triple) = extract_definition_triple(&text, &vocab_map, next_id) {
                kb.add_triple(triple);
            }
            next_id += 1;
        }
    }
    let _ = std::fs::create_dir_all("data");
    kb.save_ebk("data/knowledge.ebk").expect("Failed to save data/knowledge.ebk");
    println!(
        "[kb] Indexed {} passages & {} triples into data/knowledge.ebk in {:.2} ms",
        kb.passages.len(),
        kb.triples.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    kb
}

fn stage_sft_rl(brain: &mut BrainSystem) {
    let t0 = Instant::now();
    // Учебная программа по сложности: сначала короткие простые предложения, затем длиннее
    let curriculum = [
        "Спайковый движок работает быстро.",
        "Память хранит важные факты.",
        "Сон очищает слабые синапсы и закрепляет устойчивые связи.",
        "Морфологический синтезатор согласует прилагательные и существительные по роду и падежу.",
    ];
    let ngram = event_driven_brain::lang::NgramModel::from_lines(curriculum.iter().copied());
    for sent in &curriculum {
        let toks = KnowledgeBase::tokenize(sent);
        let _ = brain.apply_coherence_reward(&toks, &ngram, &[]);
    }

    let hints = vec![
        "ast_fn".to_string(),
        "ast_var".to_string(),
        "ast_for".to_string(),
        "ast_if".to_string(),
        "ast_ret".to_string(),
    ];
    let prog = CodeDecoder::decode(&hints, &["solve".to_string()]);
    let mut valid_count = 0usize;
    for lang in [TargetLang::Python, TargetLang::Rust, TargetLang::Cpp] {
        let code = render_program(&prog, lang);
        let val = validate_syntax(&code, lang);
        if val.is_valid {
            valid_count += 1;
            brain.apply_critic_feedback(FeedbackKind::Praise, &[], &[]);
        } else {
            brain.apply_critic_feedback(FeedbackKind::BadStyle, &[], &[]);
        }
    }
    println!(
        "[sft/rl] Verified {}/3 code targets with autocritic in {:.2} ms",
        valid_count,
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn stage_sleep(brain: &mut BrainSystem) {
    let t0 = Instant::now();
    let _ = std::fs::create_dir_all("data");
    let report = brain
        .safe_sleep_and_save("data/core.ebg")
        .expect("Failed to save data/core.ebg");
    println!(
        "[sleep] Consolidated & saved data/core.ebg (pruned={}, chunked={}) in {:.2} ms",
        report.pruned_synapses,
        report.chunked_abstractions,
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn main() {
    let stage = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let mut brain = BrainSystem::new_dialogue();

    match stage.as_str() {
        "prep" => {
            let _ = stage_prep();
        }
        "stdp0" => {
            let (_, lines) = stage_prep();
            let _ = stage_stdp0(&mut brain, &lines);
        }
        "kb" => {
            let (dict, lines) = stage_prep();
            let vocab = build_dynamic_vocab(&lines, MAX_VOCAB);
            let _ = stage_kb(&dict, &lines, &vocab);
        }
        "sft" | "rl" => {
            stage_sft_rl(&mut brain);
        }
        "sleep" => {
            stage_sleep(&mut brain);
        }
        "all" => {
            let (dict, lines) = stage_prep();
            let vocab = stage_stdp0(&mut brain, &lines);
            brain.kb = stage_kb(&dict, &lines, &vocab);
            stage_sft_rl(&mut brain);
            stage_sleep(&mut brain);
        }
        other => {
            eprintln!("Unknown stage '{}'. Use: prep | stdp0 | kb | sft | rl | sleep | all", other);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_definition_triple_and_dynamic_vocab() {
        let lines = vec![
            "Спайк — это импульс нейрона в коре головного мозга".to_string(),
            "Нейрон — это базовая вычислительная единица".to_string(),
        ];
        let vocab = build_dynamic_vocab(&lines, 32_768);
        assert!(vocab.contains(&"спайк".to_string()));
        assert!(vocab.contains(&"нейрон".to_string()));

        let mut map = HashMap::new();
        for (i, w) in vocab.iter().enumerate() {
            map.insert(w.clone(), i as u32);
        }
        let triple = extract_definition_triple(&lines[0], &map, 10).expect("Expected triple");
        assert_eq!(triple.source_id, 10);
        assert!(triple.confidence > 0.8);
    }
}
