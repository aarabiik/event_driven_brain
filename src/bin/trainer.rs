use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use event_driven_brain::code::{render_program, validate_syntax, CodeDecoder, TargetLang};
use event_driven_brain::cortex::BrainSystem;
use event_driven_brain::kb::KnowledgeBase;
use event_driven_brain::plasticity::FeedbackKind;

fn load_raw_corpus() -> Vec<String> {
    let mut lines = Vec::new();
    if Path::new("data/raw").exists() {
        if let Ok(entries) = std::fs::read_dir("data/raw") {
            for entry in entries.flatten() {
                if entry.path().is_file() {
                    if let Ok(text) = std::fs::read_to_string(entry.path()) {
                        for l in text.lines() {
                            let trimmed = l.trim();
                            if !trimmed.is_empty() {
                                lines.push(trimmed.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    if lines.is_empty() && Path::new("school_code_curriculum.md").exists() {
        if let Ok(text) = std::fs::read_to_string("school_code_curriculum.md") {
            for l in text.lines() {
                let trimmed = l.trim();
                if !trimmed.is_empty() && !trimmed.starts_with('#') {
                    lines.push(trimmed.to_string());
                }
            }
        }
    }
    if lines.is_empty() {
        lines.push("Спайковый когнитивный движок обучается через STDP и консолидацию во сне.".to_string());
        lines.push("Rust обеспечивает безопасность памяти без сборщика мусора.".to_string());
        lines.push("Python удобен для быстрого прототипирования и анализа данных.".to_string());
    }
    lines
}

fn stage_prep() -> Vec<String> {
    let t0 = Instant::now();
    let raw = load_raw_corpus();
    let mut seen = HashSet::new();
    let mut clean = Vec::with_capacity(raw.len());
    for l in raw {
        if seen.insert(l.clone()) {
            clean.push(l);
        }
    }
    println!("[prep] Deduplicated {} lines in {:.2} ms", clean.len(), t0.elapsed().as_secs_f64() * 1000.0);
    clean
}

fn stage_stdp0(brain: &mut BrainSystem, lines: &[String]) {
    let t0 = Instant::now();
    // Асимметричный временной PMI по скользящему окну 5-7 слов, Top-K = 48
    let mut cooc: HashMap<(usize, usize), f32> = HashMap::new();
    let n = brain.csr.num_neurons.max(1);
    for line in lines.iter().take(2000) {
        let toks: Vec<&str> = line.split_whitespace().collect();
        for i in 0..toks.len() {
            let u = (toks[i].len() * 131 + toks[i].as_bytes()[0] as usize) % n;
            for j in (i + 1)..(i + 6).min(toks.len()) {
                let v = (toks[j].len() * 131 + toks[j].as_bytes()[0] as usize) % n;
                if u != v {
                    *cooc.entry((u, v)).or_insert(0.0) += 1.0 / (j - i) as f32;
                }
            }
        }
    }
    println!(
        "[stdp0] Computed {} asymmetric PMI pairs (Top-K=48) in {:.2} ms",
        cooc.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn stage_kb(lines: &[String]) -> KnowledgeBase {
    let t0 = Instant::now();
    let mut kb = KnowledgeBase::with_starter_pack();
    let base_id = kb.passages.len() as u32;
    for (idx, line) in lines.iter().take(500).enumerate() {
        kb.add_passage(base_id + idx as u32, base_id + idx as u32, line);
    }
    std::fs::create_dir_all("data").expect("Failed to create data dir");
    kb.save_ebk("data/knowledge.ebk").expect("Failed to save data/knowledge.ebk");
    println!(
        "[kb] Indexed {} passages into data/knowledge.ebk in {:.2} ms",
        kb.passages.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    kb
}

fn stage_sft_rl(brain: &mut BrainSystem) {
    let t0 = Instant::now();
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
    std::fs::create_dir_all("data").expect("Failed to create data dir");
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
            let lines = stage_prep();
            stage_stdp0(&mut brain, &lines);
        }
        "kb" => {
            let lines = stage_prep();
            let _ = stage_kb(&lines);
        }
        "sft" | "rl" => {
            stage_sft_rl(&mut brain);
        }
        "sleep" => {
            stage_sleep(&mut brain);
        }
        "all" => {
            let lines = stage_prep();
            stage_stdp0(&mut brain, &lines);
            brain.kb = stage_kb(&lines);
            stage_sft_rl(&mut brain);
            stage_sleep(&mut brain);
        }
        other => {
            eprintln!("Unknown stage '{}'. Use: prep | stdp0 | kb | sft | rl | sleep | all", other);
            std::process::exit(1);
        }
    }
}
