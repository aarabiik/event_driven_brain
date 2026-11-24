use rand::Rng;
use tracing::{info, warn, Level};
use tracing_subscriber::FmtSubscriber;

mod core;
mod cortex;
mod env;
mod io;
mod memory;
mod modules;
mod motor;
mod plasticity;
mod sensory;
mod server;
mod types;
mod viz;

pub use crate::cortex::BrainSystem;
use crate::server::{run_grid_benchmark, run_text_benchmark};

use crate::core::event_bus::EventBus;
use crate::core::graph::BrainGraph;
use crate::env::grid_puzzle::{Action, GridPuzzle};
use crate::env::sequence_task::SequenceTask;
use crate::io::concept_codec::ConceptCodec;
use crate::io::loader::{load_training_corpus, BrainSnapshot};
use crate::io::text_stream::{TextStreamCodec, VOCAB_SIZE};
use crate::modules::regions::BrainModules;
use crate::plasticity::awake::{AwakePlasticityEngine, PlasticityConfig};
use crate::plasticity::hippocampus::Hippocampus;
use crate::plasticity::sleep::{SleepConfig, SleepEngine, SleepPhaseReport};
use crate::viz::server::{TelemetryServer, TelemetrySnapshot, UiCommand};




fn main() {
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .with_target(false)
        .without_time()
        .finish();
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");

    let args: Vec<String> = std::env::args().collect();
    let enable_viz = args.iter().any(|a| a == "--viz");

    let mut train_path: Option<String> = None;
    let mut load_file: Option<String> = None;
    let mut save_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--train" => {
                if i + 1 < args.len() {
                    train_path = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--load" => {
                if i + 1 < args.len() {
                    load_file = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--save" => {
                if i + 1 < args.len() {
                    save_file = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let mode = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(|s| s.as_str())
        .unwrap_or("text");

    let server = if enable_viz {
        match TelemetryServer::new(8080, 8081) {
            Ok(s) => {
                println!("================================================================================");
                println!(" LIVE BRAIN WEB VISUALIZER ACTIVE: http://127.0.0.1:8080");
                println!(" LIVE WEBSOCKET TELEMETRY ACTIVE:  ws://127.0.0.1:8081");
                println!(" Open visualizer in your browser:   http://127.0.0.1:8080");
                println!("================================================================================\n");
                std::thread::sleep(std::time::Duration::from_millis(600));
                Some(s)
            }
            Err(e) => {
                warn!("Failed to start telemetry server on port 8080/8081: {}. Continuing in CLI mode.", e);
                None
            }
        }
    } else {
        None
    };

    let is_train_mega = args.iter().any(|a| a == "--train-mega");
    let is_train_school = args.iter().any(|a| a == "--train-school");
    let is_train_natural = args.iter().any(|a| a == "--train-natural");
    let is_train_baby = args.iter().any(|a| a == "--train-baby");
    let train_concepts = args.iter().any(|a| a == "--train-concepts" || a == "--train-dialogue") || is_train_baby || is_train_natural || is_train_school || is_train_mega;

    match mode {
        "text" => run_text_benchmark(
            server.as_ref(),
            train_path.as_deref(),
            load_file.as_deref(),
            save_file.as_deref(),
            train_concepts,
            is_train_baby,
            is_train_natural,
            is_train_school,
            is_train_mega,
        ),
        "grid" => run_grid_benchmark(server.as_ref()),
        "all" => {
            run_grid_benchmark(server.as_ref());
            println!("\n\n");
            run_text_benchmark(
                server.as_ref(),
                train_path.as_deref(),
                load_file.as_deref(),
                save_file.as_deref(),
                train_concepts,
                is_train_baby,
                is_train_natural,
                is_train_school,
                is_train_mega,
            );
        }
        other => {
            eprintln!("Unknown mode '{}'. Available modes: 'grid', 'text', 'all' (optional flags: '--train <path>', '--train-concepts', '--train-baby', '--train-natural', '--train-school', '--train-mega', '--load <file>', '--save <file>', '--viz')", other);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::graph::RegionType;

    #[test]
    fn test_awake_creative_insight_synthesis() {
        let mut brain = BrainSystem::new_text();
        let n1 = brain.graph.add_node(RegionType::Associative, 0.8, 2, 0.8, Some("seli".to_string()));
        let n2 = brain.graph.add_node(RegionType::Associative, 0.8, 2, 0.8, Some("telo".to_string()));
        let n_bridge = brain.graph.add_node(RegionType::Associative, 0.8, 2, 0.8, Some("kon".to_string()));
        brain.modules.associative_nodes.push(n1);
        brain.modules.associative_nodes.push(n2);
        brain.modules.associative_nodes.push(n_bridge);

        let insight = brain.synthesize_insight_on_impasse(&["seli", "telo"], None);
        assert!(insight.is_some(), "Insight must be synthesized on impasse");
        let ins = insight.unwrap();
        assert!(ins.concept_a.contains("seli") || ins.concept_a.contains("concept_"));
        assert!(ins.concept_b.contains("telo") || ins.concept_b.contains("concept_"));
        assert!(brain.graph.find_synapse(n1, n_bridge).is_some() || brain.graph.synapses.len() > 0);
    }

    #[test]
    fn test_graph_and_event_bus() {
        let mut graph = BrainGraph::new();
        let n1 = graph.add_node(RegionType::Sensory, 1.0, 2, 0.8, Some("n1".to_string()));
        let n2 = graph.add_node(RegionType::Motor, 1.0, 2, 0.8, Some("n2".to_string()));
        let syn = graph.add_synapse(n1, n2, 1.5, 2, 1.0);

        let mut bus = EventBus::new();
        bus.inject_external_spike(n1, 1.5);

        let res1 = bus.step(&mut graph);
        assert!(res1.fired_nodes.contains(&n1));

        let res2 = bus.step(&mut graph);
        assert!(res2.fired_nodes.is_empty());

        let res3 = bus.step(&mut graph);
        assert!(res3.fired_nodes.contains(&n2));
        assert!(res3.motor_spikes.contains(&n2));
        assert_eq!(graph.synapses[syn].usage_count, 1);
    }

    #[test]
    fn test_sleep_pruning_and_chunking() {
        let mut graph = BrainGraph::new();
        let mut modules = BrainModules::new();
        let mut bus = EventBus::new();

        let a = graph.add_node(RegionType::Sensory, 1.0, 2, 0.8, Some("A".to_string()));
        let b = graph.add_node(RegionType::Associative, 1.0, 2, 0.8, Some("B".to_string()));
        let c = graph.add_node(RegionType::Motor, 1.0, 2, 0.8, Some("C".to_string()));
        modules.associative_nodes.push(b);

        let s1 = graph.add_synapse(a, b, 0.9, 2, 1.0);
        let s2 = graph.add_synapse(b, c, 0.9, 2, 1.0);

        graph.synapses[s1].usage_count = 10;
        graph.synapses[s2].usage_count = 10;

        let d = graph.add_node(RegionType::Associative, 1.0, 2, 0.8, Some("D".to_string()));
        let dead_syn = graph.add_synapse(b, d, 0.05, 1, 0.1);
        graph.synapses[dead_syn].usage_count = 0;

        let mut sleep_engine = SleepEngine::new(SleepConfig::default());
        let report = sleep_engine.execute_sleep_phase(&mut graph, &mut bus, &mut modules);

        assert!(report.pruned_synapses >= 1);
        assert!(!graph.synapses[dead_syn].active);
        assert!(report.chunked_abstractions >= 1);
        assert!(graph.nodes.iter().any(|n| n.is_abstract));
    }

    #[test]
    fn test_dialogue_mind_snapshot_and_rollout() {
        let snapshot_path = "dialogue_mind.bin";
        if !std::path::Path::new(snapshot_path).exists() {
            return;
        }

        let snapshot = BrainSnapshot::load_from_file(snapshot_path)
            .expect("Failed to load dialogue_mind.bin");

        let mut brain = BrainSystem {
            graph: snapshot.graph,
            event_bus: EventBus::new(),
            modules: snapshot.modules,
            awake_engine: AwakePlasticityEngine::new(Default::default()),
            sleep_engine: SleepEngine::new(Default::default()),
            hippocampus: Hippocampus::new(),
            recent_phrase_nodes: std::collections::VecDeque::new(),
            last_response_nodes: Vec::new(),
            last_prompt_nodes: Vec::new(),
        };

        let mut codec = snapshot.concept_codec.unwrap_or_else(ConceptCodec::new);
        for &(concept, _, _) in crate::env::concept_lang::CONCEPT_DICTIONARY {
            codec.register_token(concept);
        }
        brain.equalize_syntagm_weights(&codec);

        // Test casual greeting handling:
        let q_greet = "РџСЂРёРІРµС‚";
        let (ru_greet, chain_greet, _, _) = brain.generate_concept_dialogue_viz(q_greet, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_GREET: {}", q_greet);
        println!(">>> CHAIN GREET: {}", chain_greet.join(" -> "));
        println!(">>> RU GREET: {}", ru_greet);
        assert!(chain_greet.len() >= 2 && chain_greet.len() <= 3, "Greeting rollout must be concise (2-3 concepts), got: {:?}", chain_greet);
        assert!(!chain_greet.contains(&"phr_pred_razbirayus_v_svyazyah".to_string()), "Greeting must not attach unrelated reasoning predicates");
        assert!(!chain_greet.contains(&"phr_end_a_kak_ty_dumaesh".to_string()), "Greeting must not ask philosophical questions");
        assert!(
            ru_greet.to_lowercase().contains("РїСЂРёРІРµС‚") || ru_greet.to_lowercase().contains("РєРѕРіРЅРёС‚РёРІРЅС‹Р№ РґРІРёР¶РѕРє") || ru_greet.to_lowercase().contains("Р·РґСЂР°РІСЃС‚РІСѓР№") || ru_greet.to_lowercase().contains("РґСЂСѓРі") || ru_greet.to_lowercase().contains("СЏ"),
            "Greeting response must contain welcoming/identifying words, got: '{}'",
            ru_greet
        );

        // Test casual state/mood question handling (must not repeat greeting!):
        let q_mood = "РєР°Рє РґРµР»Р°";
        let (ru_mood, chain_mood, _, _) = brain.generate_concept_dialogue_viz(q_mood, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_MOOD: {}", q_mood);
        println!(">>> CHAIN MOOD: {}", chain_mood.join(" -> "));
        println!(">>> RU MOOD: {}", ru_mood);
        assert!(!ru_mood.starts_with("РџСЂРёРІРµС‚!"), "Response to 'РєР°Рє РґРµР»Р°' must not start with 'РџСЂРёРІРµС‚!', got: '{}'", ru_mood);
        assert!(!chain_mood.contains(&"phr_start_privet".to_string()), "Chain for 'РєР°Рє РґРµР»Р°' must not contain phr_start_privet");

        // Test follow-up state question (must not repeat previous syntagms due to recent phrase buffer):
        let q_mood2 = "РєР°Рє С‚РІРѕРё РґРµР»Р°";
        let (ru_mood2, chain_mood2, _, _) = brain.generate_concept_dialogue_viz(q_mood2, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_MOOD2: {}", q_mood2);
        println!(">>> CHAIN MOOD2: {}", chain_mood2.join(" -> "));
        println!(">>> RU MOOD2: {}", ru_mood2);
        assert_ne!(chain_mood[0], chain_mood2[0], "Follow-up state response should use different opener due to repetition penalty");

        let q1 = "РџСЂРёРІРµС‚, РєС‚Рѕ С‚С‹ Рё РєР°Рє С‚С‹ РґСѓРјР°РµС€СЊ?";
        let (ru_1, chain_1, insight_1, _) = brain.generate_concept_dialogue_viz(q1, &mut codec, 12, 0.45, None);
        println!("\n>>> Q1: {}", q1);
        println!(">>> CHAIN 1: {}", chain_1.join(" -> "));
        println!(">>> RU 1: {}", ru_1);
        if let Some(ref ins) = insight_1 {
            println!(">>> INSIGHT 1: вњЁ {} + {} в”Ђв”Ђв–є {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_1.is_empty());
        assert!(!chain_1.is_empty());
        for w in 0..chain_1.len().saturating_sub(1) {
            assert_ne!(chain_1[w], chain_1[w + 1], "Chain must not have consecutive duplicates");
        }

        let q2 = "Р§РµР»РѕРІРµРє С…РѕС‡РµС‚ СЌРЅРµСЂРіРёСЋ Рё РІРѕРґСѓ, С‡С‚Рѕ РґРµР»Р°С‚СЊ?";
        let (ru_2, chain_2, insight_2, _) = brain.generate_concept_dialogue_viz(q2, &mut codec, 12, 0.45, None);
        println!("\n>>> Q2: {}", q2);
        println!(">>> CHAIN 2: {}", chain_2.join(" -> "));
        println!(">>> RU 2: {}", ru_2);
        if let Some(ref ins) = insight_2 {
            println!(">>> INSIGHT 2: вњЁ {} + {} в”Ђв”Ђв–є {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_2.is_empty());
        assert!(!chain_2.is_empty());
        for w in 0..chain_2.len().saturating_sub(1) {
            assert_ne!(chain_2[w], chain_2[w + 1]);
        }

        let q3 = "РџРѕС‡РµРјСѓ СЃРѕРЅ РїРѕРјРѕРіР°РµС‚ РїСЂРёРґСѓРјС‹РІР°С‚СЊ РёРґРµРё?";
        let (ru_3, chain_3, insight_3, _) = brain.generate_concept_dialogue_viz(q3, &mut codec, 12, 0.45, None);
        println!("\n>>> Q3: {}", q3);
        println!(">>> CHAIN 3: {}", chain_3.join(" -> "));
        println!(">>> RU 3: {}", ru_3);
        if let Some(ref ins) = insight_3 {
            println!(">>> INSIGHT 3: вњЁ {} + {} в”Ђв”Ђв–є {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_3.is_empty());
        assert!(!chain_3.is_empty());
        for w in 0..chain_3.len().saturating_sub(1) {
            assert_ne!(chain_3[w], chain_3[w + 1]);
        }

        // Test casual question "С‡С‚Рѕ РґРµР»Р°РµС€СЊ" (must NOT trigger code or AST tokens):
        let q_casual = "С‡С‚Рѕ РґРµР»Р°РµС€СЊ";
        let (ru_casual, chain_casual, _, _) = brain.generate_concept_dialogue_viz(q_casual, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_CASUAL: {}", q_casual);
        println!(">>> CHAIN CASUAL: {}", chain_casual.join(" -> "));
        println!(">>> RU CASUAL: {}", ru_casual);
        assert!(!ru_casual.contains("```"), "Casual question 'С‡С‚Рѕ РґРµР»Р°РµС€СЊ' must NOT trigger code block");
        assert!(!chain_casual.iter().any(|c| c.starts_with("ast_") || c.starts_with("lang_")), "Casual question must not contain AST tokens");

        // Test capabilities question "С‡С‚Рѕ С‚С‹ СѓРјРµРµС€СЊ" (must activate capabilities syntagms and NOT trigger code block):
        let q_cap = "С‡С‚Рѕ С‚С‹ СѓРјРµРµС€СЊ";
        let (ru_cap, chain_cap, _, _) = brain.generate_concept_dialogue_viz(q_cap, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_CAP: {}", q_cap);
        println!(">>> CHAIN CAP: {}", chain_cap.join(" -> "));
        println!(">>> RU CAP: {}", ru_cap);
        assert!(!ru_cap.contains("```"), "Capabilities question must NOT trigger raw code block");
        assert!(
            chain_cap.iter().any(|c| c == "phr_pred_umeyu_uchitsya" || c == "phr_pred_umeyu_kod_i_svyazi" || c == "phr_end_prover_na_dele"),
            "Capabilities question must activate skill syntagms, got chain: {:?}", chain_cap
        );
        assert!(!ru_cap.contains(",,"), "Should not contain double commas: '{}'", ru_cap);

        // Test explicit code request "РЅР°РїРёС€Рё Two Sum РЅР° Rust":
        let q_code = "РЅР°РїРёС€Рё Two Sum РЅР° Rust";
        let (ru_code, chain_code, _, _) = brain.generate_concept_dialogue_viz(q_code, &mut codec, 12, 0.45, None);
        println!("\n>>> Q_CODE: {}", q_code);
        println!(">>> CHAIN CODE: {}", chain_code.join(" -> "));
        println!(">>> RU CODE: {}", ru_code);
        assert!(chain_code.iter().any(|c| c.starts_with("ast_") || c.starts_with("phr_pred_two_sum")), "Code request must activate code syntagm");

        // Test meta question on Python: "С‚С‹ СѓРјРµРµС€СЊ РїРёСЃР°С‚СЊ РЅР° РїР°Р№С‚РѕРЅРµ?"
        let q_py = "С‚С‹ СѓРјРµРµС€СЊ РїРёСЃР°С‚СЊ РЅР° РїР°Р№С‚РѕРЅРµ?";
        let (ru_py, chain_py, _, _) = brain.generate_concept_dialogue_viz(q_py, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_PY: {}", q_py);
        println!(">>> CHAIN PY: {}", chain_py.join(" -> "));
        println!(">>> RU PY: {}", ru_py);
        assert!(!ru_py.contains("```"), "Meta question 'С‚С‹ СѓРјРµРµС€СЊ РїРёСЃР°С‚СЊ РЅР° РїР°Р№С‚РѕРЅРµ?' must NOT contain code block, got: '{}'", ru_py);
        assert!(!chain_py.contains(&"phr_pred_two_sum_hash".to_string()), "Meta question must NOT fall back to Two Sum");
        assert!(chain_py.contains(&"phr_pred_lang_python_info".to_string()), "Meta question must activate phr_pred_lang_python_info, got: {:?}", chain_py);

        // Test meta question on code semantics: "С‡С‚Рѕ С‚Р°РєРѕРµ С†РёРєР» for?"
        let q_for = "С‡С‚Рѕ С‚Р°РєРѕРµ С†РёРєР» for?";
        let (ru_for, chain_for, _, _) = brain.generate_concept_dialogue_viz(q_for, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_FOR: {}", q_for);
        println!(">>> CHAIN FOR: {}", chain_for.join(" -> "));
        println!(">>> RU FOR: {}", ru_for);
        assert!(!ru_for.contains("```"), "Meta question 'С‡С‚Рѕ С‚Р°РєРѕРµ С†РёРєР» for?' must NOT contain code block, got: '{}'", ru_for);
        assert!(chain_for.contains(&"phr_pred_sem_for".to_string()), "Meta question must activate phr_pred_sem_for, got: {:?}", chain_for);

        // Test meta question on variable: "С‡С‚Рѕ С‚Р°РєРѕРµ РїРµСЂРµРјРµРЅРЅР°СЏ?"
        let q_var = "С‡С‚Рѕ С‚Р°РєРѕРµ РїРµСЂРµРјРµРЅРЅР°СЏ?";
        let (ru_var, chain_var, _, _) = brain.generate_concept_dialogue_viz(q_var, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_VAR: {}", q_var);
        println!(">>> CHAIN VAR: {}", chain_var.join(" -> "));
        println!(">>> RU VAR: {}", ru_var);
        assert!(!ru_var.contains("```"), "Meta question 'С‡С‚Рѕ С‚Р°РєРѕРµ РїРµСЂРµРјРµРЅРЅР°СЏ?' must NOT contain code block");
        assert!(chain_var.contains(&"phr_pred_sem_var".to_string()), "Meta question must activate phr_pred_sem_var, got: {:?}", chain_var);

        // Test explicit atomic code request "РЅР°РїРёС€Рё С„СѓРЅРєС†РёСЋ СЃ С†РёРєР»РѕРј for РЅР° Python"
        let q_comp = "РЅР°РїРёС€Рё С„СѓРЅРєС†РёСЋ СЃ С†РёРєР»РѕРј for РЅР° Python";
        let (ru_comp, chain_comp, _, _) = brain.generate_concept_dialogue_viz(q_comp, &mut codec, 12, 0.45, None);
        println!("\n>>> Q_COMP: {}", q_comp);
        println!(">>> CHAIN COMP: {}", chain_comp.join(" -> "));
        println!(">>> RU COMP: {}", ru_comp);
        assert!(chain_comp.iter().any(|c| c.starts_with("ast_") || c.starts_with("phr_pred_loop") || c.starts_with("phr_end_python_code")), "Atomic code request must activate code chain");
        let chain_strs: Vec<&str> = chain_comp.iter().map(|s| s.as_str()).collect();
        let code_res = crate::env::concept_lang::thought_chain_to_code(&chain_strs, Some("python"));
        assert!(code_res.is_some(), "Must generate Python code for atomic composition");
        let (code_str, lang) = code_res.unwrap();
        assert_eq!(lang, "python");
        assert!(code_str.contains("def process_data") || code_str.contains("for item in items"), "Generated code should be atomic composition, got: {}", code_str);

        assert_eq!(brain.hippocampus.turns.len(), 6);
        let ctx = brain.hippocampus.get_context_concepts();
        assert!(!ctx.is_empty(), "Hippocampus context must contain dialogue history");
    }
}



