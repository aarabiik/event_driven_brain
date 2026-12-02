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
use event_driven_brain::lang::{MorphEngine, NgramModel, Pos};
use event_driven_brain::plasticity::awake::AwakePlasticityEngine;
use event_driven_brain::plasticity::hippocampus::Hippocampus;
use event_driven_brain::plasticity::sleep::SleepEngine;
use event_driven_brain::store::CsrGraph;

const TRAIN_SPLIT_LINES: usize = 26_500;

fn build_200_prompts() -> Vec<String> {
    let items: [&str; 200] = [
        "Привет", "как дела", "что ты умеешь", "кто ты и как ты думаешь", "почему сон помогает придумывать идеи",
        "что такое спайковая нейросеть", "объясни как работает память", "расскажи про физику света", "что такое гравитация", "почему небо голубое",
        "как устроен компьютер", "что такое алгоритм", "зачем нужна математика", "расскажи про космос", "что такое энергия",
        "как работает сердце человека", "почему вода замерзает", "что такое электричество", "как устроена клетка", "расскажи про историю России",
        "что такое литература", "почему важно читать книги", "как учиться быстрее", "что такое время", "зачем людям язык",
        "что такое квантовая механика", "как формируются звёзды", "что такое чёрная дыра", "почему дует ветер", "как работает фотосинтез",
        "что такое ДНК", "как возникает радуга", "что такое вулканы", "почему идут дожди", "что такое атмосфера Земли",
        "как работают транзисторы", "что такое операционная система", "зачем нужны базы данных", "как работает интернет", "что такое шифрование",
        "как устроен процессор", "что такое искусственный интеллект", "почему важна экология", "что такое климат", "как возникают землетрясения",
        "что такое атом", "как устроена молекула воды", "что такое химическая реакция", "почему железо ржавеет", "что такое катализатор",
        "как работают мышцы человека", "что такое иммунитет", "почему человек спит", "как работает мозг", "что такое синапс",
        "как появились первые города", "что такое эпоха Возрождения", "кто изобрёл книгопечатание", "как появилась письменность", "что такое античность",
        "что такое экономика", "как работает инфляция", "зачем нужны банки", "что такое налоги", "как формируется цена",
        "что такое философия", "как работает логика", "зачем нужна этика", "что такое сознание", "как люди принимают решения",
        "что такое симфония", "как появилась живопись", "что такое архитектура", "почему музыка влияет на эмоции", "что такое театр",
        "как работает двигатель внутреннего сгорания", "что такое турбина", "как летает самолёт", "почему корабли не тонут", "как работает ракета",
        "что такое магнитное поле", "почему стрелка компаса показывает на север", "что такое электромагнитная волна", "как работает радио", "что такое лазер",
        "как устроена солнечная система", "что такое астероид", "почему на Луне есть кратеры", "что такое галактика", "как измеряют расстояние до звёзд",
        "что такое эволюция", "как работает естественный отбор", "почему вымерли динозавры", "что такое экосистема", "зачем растениям корни",
        "как работают витамины", "что такое обмен веществ", "почему важно пить воду", "как человек воспринимает звук", "как работает зрение",
        "что такое геометрия", "зачем нужна теория вероятностей", "что такое производная", "как решают уравнения", "что такое простое число",
        "как работает язык программирования Rust", "чем отличается Python от C++", "что такое компилятор", "зачем нужна рекурсия", "как работает хэш-таблица",
        "что такое бинарный поиск", "как сортируют массивы", "что такое граф в информатике", "зачем нужна оперативная память", "как работает кэш процессора",
        "что такое океанские течения", "почему возникают приливы и отливы", "что такое ледники", "как образуются горы", "что такое пустыня",
        "как устроены грибы", "что такое бактерии", "чем вирус отличается от бактерии", "как работают антибиотики", "что такое вакцина",
        "что такое культура речи", "как строится предложение", "зачем нужна грамматика", "что такое метафора", "как появилась поэзия",
        "что такое психология", "как формируются привычки", "почему возникает стресс", "как улучшить концентрацию", "что такое мотивация",
        "как работает телескоп", "что такое микроскоп", "как измеряют температуру", "что такое давление", "почему лёд легче воды",
        "что такое звук", "почему возникает эхо", "как распространяется тепло", "что такое трение", "почему тела падают вниз",
        "как появилась фотография", "что такое кинематограф", "как работает телевидение", "что такое анимация", "как записывают звук",
        "что такое право", "зачем нужна конституция", "как работает суд", "что такое государство", "как устроены выборы",
        "что такое сельское хозяйство", "как выращивают пшеницу", "зачем нужна мелиорация", "что такое почва", "почему важны леса",
        "что такое металлургия", "как получают сталь", "что такое полимеры", "как делают стекло", "что такое керамика",
        "что такое астрономия", "как работают спутники связи", "что такое навигация GPS", "как устроен скафандр", "что такое невесомость",
        "что такое медицина", "как работает рентген", "что такое ультразвук", "как измеряют пульс", "что такое кровь",
        "что такое педагогика", "как развивается речь ребёнка", "зачем нужно образование", "как тренировать память", "что такое внимание",
        "что такое спорт", "как тренируется выносливость", "почему полезна ходьба", "что такое координация движений", "как работает дыхание",
        "что такое география", "какие бывают материки", "почему меняются времена года", "что такое экватор", "как образуется снег",
        "что такое транспорт", "как работает электропоезд", "что такое метрополитен", "как строят мосты", "зачем нужны туннели",
        "что такое энергетика", "как работает гидроэлектростанция", "что такое солнечная батарея", "как устроена ветряная турбина", "что такое ядерная энергия",
    ];
    items.iter().map(|s| s.to_string()).collect()
}

fn load_split_ngrams(
    path: &str,
) -> (Vec<String>, HashMap<(String, String), usize>, HashMap<String, usize>, usize) {
    let mut train_lines = Vec::new();
    let mut heldout_bigrams: HashMap<(String, String), usize> = HashMap::new();
    let mut heldout_unigrams: HashMap<String, usize> = HashMap::new();
    let mut heldout_total = 0usize;

    if let Ok(f) = File::open(path) {
        let reader = BufReader::with_capacity(64 * 1024, f);
        for (idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            if idx < TRAIN_SPLIT_LINES {
                train_lines.push(line);
            } else {
                let toks: Vec<String> = line
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .filter(|s| NgramModel::is_valid_token(s))
                    .map(|s| s.to_string())
                    .collect();
                for i in 0..toks.len() {
                    *heldout_unigrams.entry(toks[i].clone()).or_insert(0) += 1;
                    heldout_total += 1;
                    if i + 1 < toks.len() {
                        *heldout_bigrams
                            .entry((toks[i].clone(), toks[i + 1].clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
        }
    }
    if let Ok(f) = File::open("data/raw/dict/wiki_science_ru.txt") {
        let reader = BufReader::with_capacity(64 * 1024, f);
        for line in reader.lines().map_while(Result::ok) {
            train_lines.push(line);
        }
    }
    if let Ok(f) = File::open("data/raw/dict/wiki_extra_ru.txt") {
        let reader = BufReader::with_capacity(64 * 1024, f);
        for line in reader.lines().map_while(Result::ok).take(25_000) {
            train_lines.push(line);
        }
    }
    (train_lines, heldout_bigrams, heldout_unigrams, heldout_total.max(1))
}

fn check_agreement(tokens: &[String]) -> bool {
    if tokens.len() < 2 {
        return false;
    }
    for w in tokens.windows(2) {
        let (p1, g1, n1) = MorphEngine::analyze(&w[0]);
        let (p2, _, _) = MorphEngine::analyze(&w[1]);
        if p1 == Pos::Adj && p2 == Pos::Noun && !MorphEngine::adj_noun_agree(&w[0], &w[1]) {
            return false;
        }
        if (p1 == Pos::Noun || p1 == Pos::Pronoun) && p2 == Pos::Verb {
            let low = w[1].to_lowercase();
            let v_plur = low.ends_with("ут")
                || low.ends_with("ют")
                || low.ends_with("ат")
                || low.ends_with("ят")
                || low.ends_with("ли")
                || low.ends_with("ются")
                || low.ends_with("ятся");
            let v_sing = low.ends_with("ет")
                || low.ends_with("ит")
                || low.ends_with("ется")
                || low.ends_with("ится")
                || low.ends_with("лся")
                || low.ends_with("лась");
            let v_fem_past = low.ends_with("ла") || low.ends_with("лась");
            let v_masc_past = low.ends_with("лся") || low == "был" || low == "стал";
            let v_neut_past = low.ends_with("ло") || low.ends_with("лось") || low == "было" || low == "стало";
            if (n1 == event_driven_brain::lang::Number::Sing && v_plur)
                || (n1 == event_driven_brain::lang::Number::Plur && v_sing)
                || (g1 == event_driven_brain::lang::Gender::Fem && (v_masc_past || v_neut_past))
                || (g1 == event_driven_brain::lang::Gender::Masc && (v_fem_past || v_neut_past))
                || (g1 == event_driven_brain::lang::Gender::Neut && (v_fem_past || v_masc_past))
            {
                return false;
            }
        }
    }
    true
}

fn check_complete_structure(text: &str, tokens: &[String]) -> bool {
    let trimmed = text.trim();
    let has_end = trimmed.ends_with('.') || trimmed.ends_with('!') || trimmed.ends_with('?');
    if !has_end || tokens.len() < 4 {
        return false;
    }
    let mut has_subj = false;
    let mut has_verb = false;
    for t in tokens {
        let (pos, _, _) = MorphEngine::analyze(t);
        if matches!(pos, Pos::Noun | Pos::Pronoun) {
            has_subj = true;
        }
        if pos == Pos::Verb {
            has_verb = true;
        }
    }
    has_subj && has_verb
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

    let (train_lines, heldout_bigrams, heldout_unigrams, _heldout_total) =
        load_split_ngrams("data/raw/dict/wiki_and_defs.txt");

    let ngram_model = NgramModel::from_lines(train_lines.iter().map(|s| s.as_str()));

    let prompts = build_200_prompts();
    let mut word_freq: HashMap<String, usize> = HashMap::new();
    let mut unique_words: HashSet<String> = HashSet::new();
    let mut unique_bigrams: HashSet<(String, String)> = HashSet::new();
    let mut total_tokens = 0usize;
    let mut total_bigrams = 0usize;
    let mut repeat_tokens = 0usize;
    let mut nonsense_bigrams = 0usize;
    let mut agreed_sentences = 0usize;
    let mut complete_sentences = 0usize;
    let mut log_prob_sum = 0.0f64;
    let mut samples = Vec::new();

    for (idx, prompt) in prompts.iter().enumerate() {
        let (ru, _chain) = brain.generate_v2_speech_with_ngram(prompt, &ngram_model, 2.2, 14, 0.0);
        if idx < 30 {
            samples.push(format!("[{}] Q: {}\nA: {}\n", idx + 1, prompt, ru));
        }
        let toks: Vec<String> = ru
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| NgramModel::is_valid_token(s))
            .map(|s| s.to_string())
            .collect();
        if check_agreement(&toks) {
            agreed_sentences += 1;
        }
        if check_complete_structure(&ru, &toks) {
            complete_sentences += 1;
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

                let ho_bg_cnt = *heldout_bigrams.get(&bg).unwrap_or(&0) as f64;
                let ho_u_cnt = *heldout_unigrams.get(&toks[i]).unwrap_or(&0) as f64;
                let p = (ho_bg_cnt + 0.05) / (ho_u_cnt + 0.05 * (heldout_unigrams.len().max(1) as f64));
                log_prob_sum += p.max(1e-12).ln();

                // Доля биграмм, не встречавшихся в train-модели вообще (бессмысленные сочетания)
                if !ngram_model.bigrams.contains_key(&bg) {
                    nonsense_bigrams += 1;
                }
            }
        }
    }

    let mut top50: Vec<(String, usize)> = word_freq.into_iter().collect();
    top50.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top50.truncate(50);

    let repeat_rate = repeat_tokens as f64 / total_tokens.max(1) as f64;
    let distinct_1 = unique_words.len() as f64 / total_tokens.max(1) as f64;
    let distinct_2 = unique_bigrams.len() as f64 / total_bigrams.max(1) as f64;
    let agreement_rate = agreed_sentences as f64 / prompts.len() as f64;
    let complete_rate = complete_sentences as f64 / prompts.len() as f64;
    let nonsense_rate = nonsense_bigrams as f64 / total_bigrams.max(1) as f64;
    let heldout_ppl = (-log_prob_sum / total_bigrams.max(1) as f64).exp();

    println!("=== BENCHMARK (200 prompts, {:.2}s) ===", t_start.elapsed().as_secs_f64());
    println!("Unique output words:    {}", unique_words.len());
    println!("Total output tokens:    {}", total_tokens);
    println!("Repeat rate:            {:.4}", repeat_rate);
    println!("Distinct-1:             {:.4}", distinct_1);
    println!("Distinct-2:             {:.4}", distinct_2);
    println!("Agreement rate:         {:.4}", agreement_rate);
    println!("Complete structure:     {:.4}", complete_rate);
    println!("Nonsense bigram rate:   {:.4}", nonsense_rate);
    println!("Held-out perplexity:    {:.2}", heldout_ppl);

    let top50_json: Vec<String> = top50
        .iter()
        .map(|(w, c)| format!("{{\"word\": \"{}\", \"count\": {}}}", json_escape(w), c))
        .collect();
    let json = format!(
        "{{\n  \"unique_words\": {},\n  \"total_tokens\": {},\n  \"repeat_rate\": {:.4},\n  \"distinct_1\": {:.4},\n  \"distinct_2\": {:.4},\n  \"agreement_rate\": {:.4},\n  \"complete_structure_rate\": {:.4},\n  \"nonsense_bigram_rate\": {:.4},\n  \"heldout_perplexity\": {:.2},\n  \"top_50\": [{}]\n}}\n",
        unique_words.len(),
        total_tokens,
        repeat_rate,
        distinct_1,
        distinct_2,
        agreement_rate,
        complete_rate,
        nonsense_rate,
        heldout_ppl,
        top50_json.join(", ")
    );
    std::fs::write("bench_latest.json", json).expect("Failed to write bench_latest.json");
    std::fs::write("samples_latest.txt", samples.join("\n")).expect("Failed to write samples_latest.txt");
}
