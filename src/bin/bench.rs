use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use event_driven_brain::core::event_bus::EventBus;
use event_driven_brain::cortex::{BrainSystem, VIRTUAL_POOL_SIZE};
use event_driven_brain::io::concept_codec::ConceptCodec;
use event_driven_brain::io::loader::BrainSnapshot;
use event_driven_brain::kb::KnowledgeBase;
use event_driven_brain::lang::{MorphEngine, Pos};
use event_driven_brain::plasticity::awake::AwakePlasticityEngine;
use event_driven_brain::plasticity::hippocampus::Hippocampus;
use event_driven_brain::plasticity::sleep::SleepEngine;
use event_driven_brain::store::CsrGraph;

fn build_200_prompts() -> Vec<String> {
    let base = [
        "Привет",
        "как дела",
        "что ты умеешь",
        "кто ты и как ты думаешь",
        "почему сон помогает придумывать идеи",
        "что такое спайковая нейросеть",
        "объясни как работает память",
        "расскажи про физику света",
        "что такое гравитация",
        "почему небо голубое",
        "как устроен компьютер",
        "что такое алгоритм",
        "зачем нужна математика",
        "расскажи про космос",
        "что такое энергия",
        "как работает сердце человека",
        "почему вода замерзает",
        "что такое электричество",
        "как устроена клетка",
        "расскажи про историю России",
        "что такое литература",
        "почему важно читать книги",
        "как учиться быстрее",
        "что такое время",
        "зачем людям язык",
    ];
    let modifiers = [
        "",
        " простыми словами",
        " подробно",
        " с примером",
        " для новичка",
        " и почему это важно",
        " в современном мире",
        " с точки зрения науки",
    ];
    let mut prompts = Vec::with_capacity(200);
    for b in base {
        for m in modifiers {
            prompts.push(format!("{}{}", b, m));
            if prompts.len() >= 200 {
                return prompts;
            }
        }
    }
    prompts
}

fn load_corpus_bigrams(path: &str) -> (HashMap<(String, String), usize>, HashMap<String, usize>, usize) {
    let mut bigrams: HashMap<(String, String), usize> = HashMap::new();
    let mut unigrams: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;

    if let Ok(f) = File::open(path) {
        let reader = BufReader::with_capacity(64 * 1024, f);
        for line in reader.lines().map_while(Result::ok).take(10_000) {
            let toks = KnowledgeBase::tokenize(&line);
            for i in 0..toks.len() {
                *unigrams.entry(toks[i].clone()).or_insert(0) += 1;
                total += 1;
                if i + 1 < toks.len() {
                    *bigrams.entry((toks[i].clone(), toks[i + 1].clone())).or_insert(0) += 1;
                }
            }
        }
    }
    (bigrams, unigrams, total.max(1))
}

fn check_agreement(tokens: &[String]) -> bool {
    if tokens.len() < 2 {
        return false;
    }
    for w in tokens.windows(2) {
        let (p1, g1, n1) = MorphEngine::analyze(&w[0]);
        let (p2, g2, n2) = MorphEngine::analyze(&w[1]);
        if p1 == Pos::Adj && p2 == Pos::Noun && (g1 != g2 || n1 != n2) {
            return false;
        }
    }
    true
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let t_start = Instant::now();
    let (mut brain, mut codec) = if Path::new("mega_mind.bin").exists() {
        let snapshot = BrainSnapshot::load_from_file("mega_mind.bin")
            .expect("Failed to load mega_mind.bin");
        let csr = CsrGraph::from_brain_graph(&snapshot.graph);
        let b = BrainSystem {
            graph: snapshot.graph,
            csr,
            virtual_slots: vec![None; VIRTUAL_POOL_SIZE],
            kb: KnowledgeBase::load_or_starter("data/knowledge.ebk"),
            dynamic_vocab: Vec::new(),
            event_bus: EventBus::new(),
            modules: snapshot.modules,
            awake_engine: AwakePlasticityEngine::new(Default::default()),
            sleep_engine: SleepEngine::new(Default::default()),
            hippocampus: Hippocampus::new(),
            recent_phrase_nodes: std::collections::VecDeque::new(),
            last_response_nodes: Vec::new(),
            last_prompt_nodes: Vec::new(),
        };
        let c = snapshot.concept_codec.unwrap_or_else(ConceptCodec::new);
        (b, c)
    } else {
        (BrainSystem::new_dialogue(), ConceptCodec::new())
    };

    brain.load_v2_runtime("data/core.ebg", "data/knowledge.ebk", "data/vocab.txt");
    for &(concept, _, _) in event_driven_brain::env::concept_lang::CONCEPT_DICTIONARY {
        codec.register_token(concept);
    }
    for tok in &brain.dynamic_vocab {
        codec.register_token(tok);
    }
    brain.equalize_syntagm_weights(&codec);

    let (corpus_bigrams, corpus_unigrams, corpus_total) =
        load_corpus_bigrams("data/raw/dict/wiki_and_defs.txt");

    let prompts = build_200_prompts();
    let mut word_freq: HashMap<String, usize> = HashMap::new();
    let mut unique_words: HashSet<String> = HashSet::new();
    let mut unique_bigrams: HashSet<(String, String)> = HashSet::new();
    let mut total_tokens = 0usize;
    let mut total_bigrams = 0usize;
    let mut repeat_tokens = 0usize;
    let mut agreed_sentences = 0usize;
    let mut log_prob_sum = 0.0f64;
    let mut samples = Vec::new();

    let ngram_model = event_driven_brain::lang::NgramModel::from_lines(
        brain.kb.passages.iter().take(15_000).map(|p| p.text.as_str()),
    );

    for (idx, prompt) in prompts.iter().enumerate() {
        let (ru, _chain) = brain.generate_v2_speech_with_ngram(prompt, &ngram_model, 2.2, 12, 0.0);
        if idx < 20 {
            samples.push(format!("[{}] Q: {}\nA: {}\n", idx + 1, prompt, ru));
        }
        let toks = KnowledgeBase::tokenize(&ru);
        if check_agreement(&toks) {
            agreed_sentences += 1;
        }
        for i in 0..toks.len() {
            let w = &toks[i];
            unique_words.insert(w.clone());
            *word_freq.entry(w.clone()).or_insert(0) += 1;
            total_tokens += 1;

            if i > 0 && toks[i] == toks[i - 1] {
                repeat_tokens += 1;
            }
            if i + 1 < toks.len() {
                let bg = (toks[i].clone(), toks[i + 1].clone());
                unique_bigrams.insert(bg.clone());
                total_bigrams += 1;

                let bg_cnt = *corpus_bigrams.get(&bg).unwrap_or(&0) as f64;
                let u_cnt = *corpus_unigrams.get(&toks[i]).unwrap_or(&0) as f64;
                let p = (bg_cnt + 0.1) / (u_cnt + 0.1 * (corpus_unigrams.len().max(1) as f64));
                log_prob_sum += p.max(1e-12).ln();
            }
        }
        let _ = corpus_total;
    }

    let mut top50: Vec<(String, usize)> = word_freq.into_iter().collect();
    top50.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top50.truncate(50);

    let repeat_rate = repeat_tokens as f64 / total_tokens.max(1) as f64;
    let distinct_1 = unique_words.len() as f64 / total_tokens.max(1) as f64;
    let distinct_2 = unique_bigrams.len() as f64 / total_bigrams.max(1) as f64;
    let agreement_rate = agreed_sentences as f64 / prompts.len() as f64;
    let ppl = (-log_prob_sum / total_bigrams.max(1) as f64).exp();

    println!("=== BENCHMARK (200 prompts, {:.2}s) ===", t_start.elapsed().as_secs_f64());
    println!("Unique output words: {}", unique_words.len());
    println!("Total output tokens: {}", total_tokens);
    println!("Repeat rate:         {:.4}", repeat_rate);
    println!("Distinct-1:          {:.4}", distinct_1);
    println!("Distinct-2:          {:.4}", distinct_2);
    println!("Agreement rate:      {:.4}", agreement_rate);
    println!("Bigram perplexity:   {:.2}", ppl);

    let top50_json: Vec<String> = top50
        .iter()
        .map(|(w, c)| format!("{{\"word\": \"{}\", \"count\": {}}}", json_escape(w), c))
        .collect();
    let json = format!(
        "{{\n  \"unique_words\": {},\n  \"total_tokens\": {},\n  \"repeat_rate\": {:.4},\n  \"distinct_1\": {:.4},\n  \"distinct_2\": {:.4},\n  \"agreement_rate\": {:.4},\n  \"perplexity\": {:.2},\n  \"top_50\": [{}]\n}}\n",
        unique_words.len(),
        total_tokens,
        repeat_rate,
        distinct_1,
        distinct_2,
        agreement_rate,
        ppl,
        top50_json.join(", ")
    );
    std::fs::write("bench_baseline.json", json).expect("Failed to write bench_baseline.json");
    std::fs::write("samples_baseline.txt", samples.join("\n")).expect("Failed to write samples_baseline.txt");
}
