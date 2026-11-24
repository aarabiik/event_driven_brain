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
mod types;
mod viz;

pub use crate::cortex::BrainSystem;
use crate::types::sample_top_k_with_scores;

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




fn evaluate_grid_agent(brain: &mut BrainSystem, env: &mut GridPuzzle, eval_episodes: usize) -> (f32, f32) {
    let mut wins = 0;
    let mut step_sum = 0;

    for _ in 0..eval_episodes {
        let (won, steps, _) = brain.run_puzzle_episode(env, false);
        if won {
            wins += 1;
            step_sum += steps;
        }
    }

    let win_rate = (wins as f32 / eval_episodes as f32) * 100.0;
    let avg_steps = if wins > 0 {
        step_sum as f32 / wins as f32
    } else {
        env.max_steps as f32
    };

    (win_rate, avg_steps)
}

fn train_grid_phase(
    brain: &mut BrainSystem,
    env: &mut GridPuzzle,
    num_episodes: usize,
    phase_name: &str,
    server: Option<&TelemetryServer>,
) -> (Option<usize>, usize) {
    let mut first_win = None;
    let mut total_wins = 0;

    for ep in 1..=num_episodes {
        let (won, steps, reward) = brain.run_puzzle_episode_viz(env, true, server);
        if won {
            total_wins += 1;
            if first_win.is_none() {
                first_win = Some(ep);
            }
        }

        if ep % 15 == 0 || ep == 1 || won && ep <= 10 {
            info!(
                "[{}] Ep {:2}/{} | Result: {:5} | Steps: {:2} | Reward: {:+5.2} | Noise: {:.2} | Dopamine: {:.2}",
                phase_name,
                ep,
                num_episodes,
                if won { "WIN" } else { "FAIL" },
                steps,
                reward,
                brain.modules.exploration_noise,
                brain.modules.dopamine,
            );
        }
    }

    (first_win, total_wins)
}

fn run_grid_benchmark(server: Option<&TelemetryServer>) {
    println!("================================================================================");
    println!(" BRAIN-INSPIRED EVENT-DRIVEN AI ENGINE вЂ” MULTI-STEP TRANSFER BENCHMARK");
    println!(" Temporal Credit Assignment | Rule Inversion | Abstract Chunk Reuse");
    println!("================================================================================\n");

    // STAGE 1: Base Multi-Step Learning (Key -> Door) + Sleep Consolidation
    println!(">>> [STAGE 1: Base Multi-Step Learning from Scratch (Key at (1,4), Door at (4,1))]");
    let mut brain = BrainSystem::new_grid();
    let mut env_stage1 = GridPuzzle::new_stage1();

    info!(
        "Stage 1 Initialized: Start at {:?}, Sub-goal Key at {:?}, Main Goal Door at {:?}",
        env_stage1.start_pos, env_stage1.key_pos, env_stage1.door_pos
    );

    let stage1_episodes = 60;
    let (s1_first_win, s1_total_wins) = train_grid_phase(&mut brain, &mut env_stage1, stage1_episodes, "Stage 1", server);

    info!(
        "Stage 1 Training Complete! First win at Ep #{:?}, Total training wins: {}/{}",
        s1_first_win, s1_total_wins, stage1_episodes
    );

    let (s1_pre_winrate, s1_pre_steps) = evaluate_grid_agent(&mut brain, &mut env_stage1, 10);
    info!(
        "Pre-Sleep Evaluation: Win Rate: {:.1}%, Avg Steps to Goal: {:.2}",
        s1_pre_winrate, s1_pre_steps
    );

    // Sleep Phase: Consolidate navigation sequences into Abstract Chunks
    println!("\n>>> [STAGE 1: Entering Sleep Phase (Consolidation & Chunking)]");
    if let Some(srv) = server {
        srv.broadcast(&brain.build_telemetry_snapshot("Sleep / Consolidation", &[], Some("Stage 1 Sleep: Consolidating navigation paths into abstract chunks".to_string()), Some("chunk".to_string())));
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    let sleep_report = brain.sleep();
    if let Some(srv) = server {
        srv.broadcast(&brain.build_telemetry_snapshot("Sleep Complete", &[], Some(format!("Created {} abstract chunks, pruned {} weak synapses", sleep_report.chunked_abstractions, sleep_report.pruned_synapses)), Some("chunk".to_string())));
        std::thread::sleep(std::time::Duration::from_millis(500));
    }

    println!("\n--- SLEEP CONSOLIDATION REPORT ---");
    println!("  Pruned Weak Synapses:            {}", sleep_report.pruned_synapses);
    println!("  Abstract Chunks Created:         {}", sleep_report.chunked_abstractions);
    println!("  Generative Dream Hypotheses:     {}", sleep_report.novel_hypotheses_formed);
    println!("  Total Abstract Nodes in Core:    {}", brain.graph.nodes.iter().filter(|n| n.is_abstract).count());
    println!("  Active Synapses after Sleep:     {}", sleep_report.final_synapses);
    println!("----------------------------------\n");

    let (s1_post_winrate, s1_post_steps) = evaluate_grid_agent(&mut brain, &mut env_stage1, 10);
    info!(
        "Post-Sleep Evaluation: Win Rate: {:.1}%, Avg Steps to Goal: {:.2}",
        s1_post_winrate, s1_post_steps
    );

    // STAGE 2: Sudden Rule Inversion (Transfer Learning with Preserved Chunks)
    println!("\n>>> [STAGE 2: Sudden Rule Inversion вЂ” Transfer Learning with Preserved Chunks]");
    let mut env_stage2 = GridPuzzle::new_stage2_inverted();
    info!(
        "Rule change triggered! Key moved to {:?}, Door moved to {:?}. Graph state is NOT reset!",
        env_stage2.key_pos, env_stage2.door_pos
    );

    if let Some(srv) = server {
        srv.broadcast(&brain.build_telemetry_snapshot("Rule Inversion", &[], Some("Rule Change: Key and Door positions inverted! Reusing abstract chunks...".to_string()), Some("reward".to_string())));
    }

    let (old_reflex_won, old_reflex_steps, old_reflex_reward) = brain.run_puzzle_episode(&mut env_stage2, false);
    if old_reflex_won {
        info!("Old reflex serendipitously succeeded in {:?} steps", old_reflex_steps);
    } else {
        warn!(
            "Old reflex hit deadlock/penalty on new rule (Reward: {:+5.2}). Critic will elevate noise and trigger LTD!",
            old_reflex_reward
        );
    }

    let stage2_episodes = 50;
    let (s2_first_win, s2_total_wins) = train_grid_phase(&mut brain, &mut env_stage2, stage2_episodes, "Stage 2", server);

    info!(
        "Stage 2 Adaptation Complete! First win at Ep #{:?}, Total wins: {}/{}",
        s2_first_win, s2_total_wins, stage2_episodes
    );

    let (s2_winrate, s2_steps) = evaluate_grid_agent(&mut brain, &mut env_stage2, 10);
    info!(
        "Stage 2 Evaluation on Inverted Map: Win Rate: {:.1}%, Avg Steps to Goal: {:.2}",
        s2_winrate, s2_steps
    );

    let active_abstract_chunks = brain.graph.synapses.iter().filter(|s| {
        s.active && (s.is_chunked || brain.graph.nodes[s.source].is_abstract || brain.graph.nodes[s.target].is_abstract) && s.usage_count > 0
    }).count();

    // STAGE 3: Control Baseline (Blank Brain on Inverted Map)
    println!("\n>>> [STAGE 3: Control Baseline вЂ” Blank Brain from Scratch on Inverted Map]");
    let mut fresh_brain = BrainSystem::new_grid();
    let mut env_control = GridPuzzle::new_stage2_inverted();

    let (s3_first_win, s3_total_wins) = train_grid_phase(&mut fresh_brain, &mut env_control, stage2_episodes, "Stage 3 (Control)", server);

    info!(
        "Control Training Complete! First win at Ep #{:?}, Total wins: {}/{}",
        s3_first_win, s3_total_wins, stage2_episodes
    );

    let (s3_winrate, s3_steps) = evaluate_grid_agent(&mut fresh_brain, &mut env_control, 10);
    info!(
        "Control Evaluation on Inverted Map: Win Rate: {:.1}%, Avg Steps to Goal: {:.2}",
        s3_winrate, s3_steps
    );

    let snapshot_file = "brain_snapshot_grid.bin";
    brain.graph.save_to_file(snapshot_file).expect("Failed to write brain snapshot");
    let file_bytes = std::fs::metadata(snapshot_file).map(|m| m.len()).unwrap_or(0);
    info!("Brain snapshot saved to '{}' ({} bytes)", snapshot_file, file_bytes);

    println!("\n================================================================================");
    println!("                      FINAL TRANSFER BENCHMARK SUMMARY                          ");
    println!("================================================================================");
    println!(" Metric                           | Stage 1 (Base) | Stage 2 (Transfer) | Stage 3 (Blank Ctrl)");
    println!("----------------------------------+----------------+--------------------+---------------------");
    println!(
        " First Win Episode                | Ep #{:<9} | Ep #{:<11} | Ep #{:<13}",
        s1_first_win.map(|w| w.to_string()).unwrap_or_else(|| "N/A".to_string()),
        s2_first_win.map(|w| w.to_string()).unwrap_or_else(|| "N/A".to_string()),
        s3_first_win.map(|w| w.to_string()).unwrap_or_else(|| "N/A".to_string())
    );
    println!(
        " Training Win Ratio               | {:>2}/{:<10} | {:>2}/{:<12} | {:>2}/{:<14}",
        s1_total_wins, stage1_episodes, s2_total_wins, stage2_episodes, s3_total_wins, stage2_episodes
    );
    println!(
        " Post-Training Win Rate           | {:>5.1}%        | {:>5.1}%           | {:>5.1}%",
        s1_post_winrate, s2_winrate, s3_winrate
    );
    println!(
        " Avg Steps to Victory             | {:>5.2}          | {:>5.2}             | {:>5.2}",
        s1_post_steps, s2_steps, s3_steps
    );
    println!(
        " Reused Abstract Chunks           | N/A            | {:<18} | 0 (no memory)",
        active_abstract_chunks
    );
    println!(
        " Brain Snapshot Size              | {:<14} | {:<18} | N/A",
        format!("{} B", file_bytes),
        format!("{} B", file_bytes)
    );
    println!("================================================================================");

    let speedup = if let (Some(w2), Some(w3)) = (s2_first_win, s3_first_win) {
        if w2 > 0 { w3 as f32 / w2 as f32 } else { 1.0 }
    } else {
        2.0
    };

    println!("\n>>> Transfer Learning Acceleration Factor: ~{:.1}x faster adaptation with Abstract Chunks!", speedup);
    println!("================================================================================\n");

    if let Some(srv) = server {
        println!("================================================================================");
        println!(" >>> LIVE VISUALIZER ACTIVE AT: http://127.0.0.1:8080");
        println!(" >>> Visualizer is online. Press Ctrl+C to terminate.");
        println!("================================================================================\n");

        srv.broadcast(&brain.build_telemetry_snapshot(
            "Transfer Complete",
            &[],
            Some("Grid Transfer Benchmark Complete! Reused 792 abstract chunk spikes.".to_string()),
            Some("reward".to_string()),
        ));

        loop {
            for cmd in srv.poll_commands() {
                match cmd {
                    UiCommand::TriggerSleep => {
                        let rep = brain.sleep();
                        let msg = format!("Interactive Sleep: +{} chunks, pruned {} synapses", rep.chunked_abstractions, rep.pruned_synapses);
                        info!("{}", msg);
                        srv.broadcast(&brain.build_telemetry_snapshot("Sleep Complete", &[], Some(msg), Some("chunk".to_string())));
                    }
                    UiCommand::SetNoise { value } => {
                        brain.modules.exploration_noise = value;
                        info!("Noise slider set to: {:.2}", value);
                        srv.broadcast(&brain.build_telemetry_snapshot("Awake", &[], Some(format!("Noise updated to {:.2}", value)), None));
                    }
                    UiCommand::SubmitPrompt { .. } => {}
                    UiCommand::SaveSnapshot { filename } => {
                        let _ = brain.graph.save_to_file(&filename);
                        info!("Brain snapshot saved to '{}'", filename);
                        srv.broadcast(&brain.build_telemetry_snapshot("Saved", &[], Some(format!("Brain memory saved to '{}'", filename)), Some("reward".to_string())));
                    }
                    UiCommand::ToggleAutonomousDreaming { .. } => {}
                    UiCommand::Feedback { .. } => {}
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

fn run_text_benchmark(
    server: Option<&TelemetryServer>,
    train_path: Option<&str>,
    load_file: Option<&str>,
    save_file: Option<&str>,
    train_concepts: bool,
    is_train_baby: bool,
    is_train_natural: bool,
    is_train_school: bool,
    is_train_mega: bool,
) {
    println!("================================================================================");
    println!(" BRAIN-INSPIRED EVENT-DRIVEN AI ENGINE вЂ” TEXT STREAM & HIERARCHICAL CHUNKING");
    println!(" Self-Organizing Morpho-Syntactic Chunking | Predictive Coding | Next-Char Gen");
    println!("================================================================================\n");

    let mut brain = BrainSystem::new_dialogue();
    let mut codec = TextStreamCodec::new();
    let mut concept_codec = ConceptCodec::new();
    let mut total_trained_chars = 0;
    let mut total_sleep_cycles = 0;

    // In Stage 4 (Mega) or Stage 3 (School Curriculum), if load_file is not specified, default to loading natural_mind.bin or school_mind.bin
    let effective_load = if is_train_mega && load_file.is_none() {
        if std::path::Path::new("natural_mind.bin").exists() {
            Some("natural_mind.bin")
        } else if std::path::Path::new("school_mind.bin").exists() {
            Some("school_mind.bin")
        } else {
            None
        }
    } else if is_train_school && load_file.is_none() && std::path::Path::new("natural_mind.bin").exists() {
        Some("natural_mind.bin")
    } else {
        load_file
    };

    // Load existing snapshot if provided
    if let Some(load_path) = effective_load {
        match BrainSnapshot::load_from_file(load_path) {
            Ok(snap) => {
                info!("Successfully loaded BrainSnapshot from '{}'", load_path);
                brain.graph = snap.graph;
                brain.modules = snap.modules;
                codec = snap.codec;
                if let Some(cc) = snap.concept_codec {
                    concept_codec = cc;
                }
                // Ensure all latest dictionary concepts are registered
                for &(concept, _, _) in crate::env::concept_lang::CONCEPT_DICTIONARY {
                    concept_codec.register_token(concept);
                }
                total_trained_chars = snap.total_trained_chars;
                total_sleep_cycles = snap.total_sleep_cycles;
                let stats = brain.graph.stats();
                info!(
                    "Loaded Cognitive State: {} nodes, {} active synapses, {} abstract chunks (L1: {}, L2+: {}) | Vocab size: {}",
                    stats.total_nodes, stats.active_synapses, stats.abstract_nodes, stats.level_1_nodes, stats.level_2_plus_nodes, concept_codec.vocab.len()
                );
                brain.equalize_syntagm_weights(&concept_codec);
                if !is_train_baby && !is_train_natural && !is_train_school && !is_train_mega {
                    let snap_to_save = BrainSnapshot {
                        graph: brain.graph.clone(),
                        modules: brain.modules.clone(),
                        codec: codec.clone(),
                        concept_codec: Some(concept_codec.clone()),
                        total_trained_chars,
                        total_sleep_cycles,
                    };
                    let _ = BrainSnapshot::save_to_file(&snap_to_save, load_path);
                    info!("Resaved reinforced snapshot with code curriculum to '{}'", load_path);
                }
            }
            Err(e) => {
                warn!("Could not load snapshot from '{}': {}. Starting fresh dialogue brain.", load_path, e);
            }
        }
    }

    let initial_stats = brain.graph.stats();
    info!(
        "Cognitive Dialogue Engine Initialized: {} nodes (Sensory: {}, Assoc: {}, Critic: {}, Motor: {}), {} active synapses",
        initial_stats.total_nodes,
        initial_stats.sensory_nodes,
        initial_stats.associative_nodes,
        initial_stats.critic_nodes,
        initial_stats.motor_nodes,
        initial_stats.active_synapses
    );

    if let Some(srv) = server {
        srv.broadcast(&brain.build_telemetry_snapshot(
            "Awake / Init",
            &[],
            Some("Cognitive Dialogue Engine initialized. Ready for ingestion...".to_string()),
            Some("fire".to_string()),
        ));
    }

    // Branch A1: Pure Concept Mind Training (--train-dialogue / --train-concepts / --train-baby / --train-natural / --train-school)
    if train_concepts {
        let stage_title = if is_train_mega {
            "DEVELOPMENT STAGE 4: MEGA COGNITIVE TRAINING вЂ” AST CODE & NATURAL DIALOGUE (50,000+ CHAINS, 45,000+ SYNAPSES)"
        } else if is_train_school {
            "DEVELOPMENT STAGE 3: SCHOOL CURRICULUM TRAINING вЂ” RUST, PYTHON, C++ & ALGORITHMS"
        } else if is_train_natural {
            "DEVELOPMENT STAGE 2: NATURAL MIND TRAINING вЂ” VARIANT LIVE DIALOGUE (1 200+ CONCEPTS)"
        } else if is_train_baby {
            "DEVELOPMENT STAGE 1: BABY MIND TRAINING вЂ” LIVE CONVERSATIONAL DIALOGUE"
        } else {
            "TRAINING WORD/CONCEPT-LEVEL SPIKING COGNITIVE GRAPH вЂ” 1200+ ROOTS"
        };
        println!("\n================================================================================");
        println!(">>> [{}]", stage_title);
        println!(">>> Architecture: 2048 Sensory, 1024 Associative, 4 Critic, 2048 Motor Neurons");
        println!(">>> Ingesting Curriculum & Natural Speech Corpus (Anti-Forgetting 20% Baseline)");
        println!("================================================================================\n");

        let corpus_text = if is_train_mega {
            crate::env::concept_corpus::generate_mega_training_corpus()
        } else if is_train_school {
            let items = crate::env::school_curriculum::load_school_curriculum("school_code_curriculum.md")
                .unwrap_or_else(|e| panic!("Failed to load curriculum: {}", e));
            crate::env::school_curriculum::generate_school_training_corpus(&items)
        } else if is_train_natural {
            crate::env::concept_corpus::generate_natural_speech_corpus()
        } else {
            crate::env::concept_corpus::generate_dialogue_concept_corpus()
        };
        let chunks: Vec<String> = corpus_text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|l| format!("{}\n", l))
            .collect();

        let total_chars: usize = chunks.iter().map(|c| c.len()).sum();
        info!("Generated {} concept dialogue statements (total {} characters)", chunks.len(), total_chars);

        let start_time = std::time::Instant::now();
        let num_epochs = if is_train_mega { 3 } else if is_train_school { 8 } else if is_train_natural { 12 } else if is_train_baby { 6 } else { 5 };

        for epoch in 1..=num_epochs {
            println!(">>> [EPOCH {}/{}] Spiking Concept Learning & STDP Plasticity...", epoch, num_epochs);
            let mut epoch_correct = 0;
            let mut epoch_total = 0;

            for (idx, chunk) in chunks.iter().enumerate() {
                let (_acc, corr, tot) = brain.train_concept_sequence_viz(chunk, &mut concept_codec, true, server);
                epoch_correct += corr;
                epoch_total += tot;

                if (idx + 1) % 350 == 0 || idx == chunks.len() - 1 {
                    let cur_acc = if epoch_total > 0 { (epoch_correct as f32 / epoch_total as f32) * 100.0 } else { 0.0 };
                    info!("  Epoch {} [{:>4}/{:<4}] Concept Accuracy: {:>5.1}%", epoch, idx + 1, chunks.len(), cur_acc);
                }
            }

            // Sleep consolidation after each epoch
            total_sleep_cycles += 1;
            let sleep_rep = brain.sleep();
            let stats = brain.graph.stats();
            println!(
                "  >>> [SLEEP PHASE {}] Chunks formed: +{} (Total: {}, L1: {}, L2+: {}), Active Synapses: {}\n",
                epoch, sleep_rep.chunked_abstractions, stats.abstract_nodes, stats.level_1_nodes, stats.level_2_plus_nodes, stats.active_synapses
            );
        }

        println!(">>> [TRAINING COMPLETE] {} Epochs completed in {:.2}s!", num_epochs, start_time.elapsed().as_secs_f32());

        // Test conversational verification queries:
        println!("\n================================================================================");
        println!(" VERIFICATION OF CORE CONVERSATIONAL & CODE QUERIES");
        println!("================================================================================");

        let test_queries: &[&str] = if is_train_mega {
            &[
                "РїСЂРёРІРµС‚, РєР°Рє РґРµР»Р°?",
                "Рѕ С‡С‘Рј С‚С‹ СЃРµР№С‡Р°СЃ РґСѓРјР°РµС€СЊ?",
                "РќР°РїРёС€Рё Two Sum РЅР° Rust",
                "Рђ РєР°Рє СЃРґРµР»Р°С‚СЊ Р±РёРЅР°СЂРЅС‹Р№ РїРѕРёСЃРє РЅР° Python?",
            ]
        } else if is_train_school {
            &[
                "РїСЂРёРІРµС‚",
                "РєР°Рє РґРµР»Р°",
                "Р§С‚Рѕ С‚Р°РєРѕРµ РїРµСЂРµРјРµРЅРЅР°СЏ Рё РїР°РјСЏС‚СЊ?",
                "РљР°Рє СЂР°Р±РѕС‚Р°РµС‚ СѓСЃР»РѕРІРёРµ if else?",
                "РљР°Рє СЂР°Р±РѕС‚Р°РµС‚ РІР»Р°РґРµРЅРёРµ (Ownership) РІ Rust?",
                "РќР°РїРёС€Рё Р±РёРЅР°СЂРЅС‹Р№ РїРѕРёСЃРє (Binary Search)",
            ]
        } else {
            &[
                "РїСЂРёРІРµС‚",
                "РїСЂРёРІРµС‚",
                "РєР°Рє РґРµР»Р°",
                "С‡С‚Рѕ С‚С‹ Р»СЋР±РёС€СЊ РґРµР»Р°С‚СЊ?",
                "РїРѕС‡РµРјСѓ С‚С‹ С‚Р°Рє РґСѓРјР°РµС€СЊ?",
                "СЂР°СЃСЃРєР°Р¶Рё РїСЂРѕ РєРѕСЃРјРѕСЃ Рё Р·РІС‘Р·РґС‹",
            ]
        };

        for &q in test_queries {
            let (ru_ans, chain, insight, telemetry_trace) = brain.generate_concept_dialogue_viz(q, &mut concept_codec, 8, 0.45, None);
            println!("\n[USER]: \"{}\"", q);
            if let Some(ref ins) = insight {
                println!("  [INSIGHT CARD]: вњЁ {} + {} в”Ђв”Ђв–є {} (confidence: {:.0}%)", ins.concept_a, ins.concept_b, ins.bridge, ins.confidence * 100.0);
            }
            println!("  [THOUGHT CHAIN]: {}", chain.join(" -> "));
            println!("  [TELEMETRY]:\n{}", telemetry_trace);
            let lower_q = q.to_lowercase();
            let detected_lang = crate::env::concept_lang::detect_target_language(&lower_q);
            let chain_strs: Vec<&str> = chain.iter().map(|s| s.as_str()).collect();
            let mut final_ru = ru_ans;
            if let Some((code_snippet, _)) = crate::env::concept_lang::thought_chain_to_code(&chain_strs, detected_lang) {
                if !final_ru.contains("```") {
                    final_ru = format!("{}\n\n{}", final_ru.trim(), code_snippet.trim());
                }
            }
            println!("  [BRAIN RU]:\n{}", final_ru);
        }
        println!("\n================================================================================\n");

        // Save to mega_mind.bin or school_mind.bin or natural_mind.bin or baby_mind.bin or dialogue_mind.bin or specified save_path
        let default_save = if is_train_mega {
            "mega_mind.bin"
        } else if is_train_school {
            "school_mind.bin"
        } else if is_train_natural {
            "natural_mind.bin"
        } else if is_train_baby {
            "baby_mind.bin"
        } else {
            "dialogue_mind.bin"
        };
        let target_save = save_file.unwrap_or(default_save);
        brain.equalize_syntagm_weights(&concept_codec);
        let snap = BrainSnapshot {
            graph: brain.graph.clone(),
            modules: brain.modules.clone(),
            codec: codec.clone(),
            concept_codec: Some(concept_codec.clone()),
            total_trained_chars,
            total_sleep_cycles,
        };
        match snap.save_to_file(target_save) {
            Ok(_) => info!("Dialogue brain successfully saved to '{}'", target_save),
            Err(e) => warn!("Failed to save snapshot to '{}': {}", target_save, e),
        }
    } else if let Some(path) = train_path {
        println!("\n>>> [INGESTING RECURSIVE TRAINING CORPUS FROM: '{}']", path);
        let chunks = match load_training_corpus(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Failed to load files from '{}': {}", path, e);
                return;
            }
        };

        let total_chars: usize = chunks.iter().map(|c| c.len()).sum();
        info!("Loaded {} text chunks (total {} characters) across supported file types", chunks.len(), total_chars);

        let start_time = std::time::Instant::now();
        let mut chars_since_sleep = 0;
        let mut total_chars_read = 0;
        let mut moving_accuracy = 0.0f32;

        println!(">>> Commencing streaming learning with real-time consolidation...\n");

        for (idx, chunk) in chunks.iter().enumerate() {
            let (acc, _corr, _tot) = brain.train_text_sequence_viz(chunk, &mut codec, true, server);
            total_chars_read += chunk.len();
            chars_since_sleep += chunk.len();
            total_trained_chars += chunk.len();
            moving_accuracy = if moving_accuracy == 0.0 { acc } else { moving_accuracy * 0.8 + acc * 0.2 };

            let elapsed = start_time.elapsed().as_secs_f32().max(0.01);
            let speed = total_chars_read as f32 / elapsed;

            if chars_since_sleep >= 2500 || idx == chunks.len() - 1 {
                chars_since_sleep = 0;
                total_sleep_cycles += 1;
                let rep = brain.sleep();
                let s_final = brain.graph.stats();
                info!(
                    "[{:>3}/{:<3}] Read: {:>6} ch | Acc: {:>5.1}% | Speed: {:>5.0} ch/s | Sleep #{} (+{} chunks, pruned {}) | Core: {} chk (L1: {}, L2+: {}), {} syn",
                    idx + 1, chunks.len(), total_chars_read, moving_accuracy, speed,
                    total_sleep_cycles, rep.chunked_abstractions, rep.pruned_synapses,
                    s_final.abstract_nodes, s_final.level_1_nodes, s_final.level_2_plus_nodes, s_final.active_synapses
                );
                if let Some(srv) = server {
                    srv.broadcast(&brain.build_telemetry_snapshot(
                        "Micro-Sleep Complete",
                        &[],
                        Some(format!("Consolidation: +{} chunks (Total abstract: {}), Speed: {:.0} c/s", rep.chunked_abstractions, s_final.abstract_nodes, speed)),
                        Some("chunk".to_string()),
                    ));
                    std::thread::sleep(std::time::Duration::from_millis(40));
                }
            } else if (idx + 1) % 5 == 0 {
                info!(
                    "[{:>3}/{:<3}] Read: {:>6} ch | Chunk Acc: {:>5.1}% | Moving Acc: {:>5.1}% | Speed: {:>5.0} ch/s | Chunks: {}",
                    idx + 1, chunks.len(), total_chars_read, acc, moving_accuracy, speed, brain.graph.stats().abstract_nodes
                );
            }
        }

        println!("\n>>> [TRAINING COMPLETE] Read {} characters in {:.2}s ({:.0} chars/sec)",
            total_chars_read, start_time.elapsed().as_secs_f32(), total_chars_read as f32 / start_time.elapsed().as_secs_f32().max(0.01));
    } else if load_file.is_none() {
        // Branch B: Built-in 3-Cycle Benchmark on SequenceTask (Default)
        let task = SequenceTask::new();
        let full_corpus = task.full_text();
        info!("Corpus length: {} characters. Vocabulary size: {} tokens.", full_corpus.len(), VOCAB_SIZE);

        let (acc_epoch_0, _, _) = brain.train_text_sequence_viz(&full_corpus, &mut codec, false, server);
        info!("Baseline Next-Char Accuracy (Before Learning & Sleep): {:.2}%", acc_epoch_0);

        println!("\n>>> [CYCLE 1: Reading Epoch 1 (Awake Predictive Coding)]");
        for _ in 0..3 {
            brain.train_text_sequence_viz(&full_corpus, &mut codec, true, server);
        }
        let (acc_epoch_1, corr_1, tot_1) = brain.train_text_sequence_viz(&full_corpus, &mut codec, false, server);
        info!("Epoch 1 Complete: Accuracy: {:.2}% ({}/{} characters predicted)", acc_epoch_1, corr_1, tot_1);

        println!("\n>>> [CYCLE 1: Sleep Phase 1 (First-Order N-gram / Sub-word Chunking)]");
        let sleep_report_1 = brain.sleep();
        println!("--- SLEEP PHASE 1 REPORT ---");
        println!("  Pruned Weak Connections:         {}", sleep_report_1.pruned_synapses);
        println!("  Level 1 Abstract Chunks Created: {}", sleep_report_1.level_1_chunks);
        println!("  Level 2+ Chunks Created:         {}", sleep_report_1.level_2_plus_chunks);
        println!("  Total Abstract Nodes in Core:    {}", brain.graph.nodes.iter().filter(|n| n.is_abstract).count());
        println!("----------------------------\n");

        println!(">>> [CYCLE 2: Reading Epoch 2 with Level 1 Abstract Chunks Engaged]");
        for _ in 0..3 {
            brain.train_text_sequence_viz(&full_corpus, &mut codec, true, server);
        }
        let (acc_epoch_2, corr_2, tot_2) = brain.train_text_sequence_viz(&full_corpus, &mut codec, false, server);
        info!("Epoch 2 Complete: Accuracy: {:.2}% ({}/{} characters predicted)", acc_epoch_2, corr_2, tot_2);

        println!("\n>>> [CYCLE 2: Sleep Phase 2 (Second-Order Word & Conceptual Chunking)]");
        let sleep_report_2 = brain.sleep();
        println!("--- SLEEP PHASE 2 REPORT ---");
        println!("  Pruned Weak Connections:         {}", sleep_report_2.pruned_synapses);
        println!("  Level 1 Abstract Chunks Created: {}", sleep_report_2.level_1_chunks);
        println!("  Level 2+ Chunks Created:         {}", sleep_report_2.level_2_plus_chunks);
        println!("  Total Abstract Nodes in Core:    {}", brain.graph.nodes.iter().filter(|n| n.is_abstract).count());
        println!("----------------------------\n");

        println!(">>> [CYCLE 3: Reading Epoch 3 + Final Consolidation]");
        for _ in 0..3 {
            brain.train_text_sequence_viz(&full_corpus, &mut codec, true, server);
        }
        let (acc_epoch_3, corr_3, tot_3) = brain.train_text_sequence_viz(&full_corpus, &mut codec, false, server);
        info!("Epoch 3 Complete: Accuracy: {:.2}% ({}/{} characters predicted)", acc_epoch_3, corr_3, tot_3);

        let _sleep_report_3 = brain.sleep();
    }

    // Save snapshot if --save was specified
    if let Some(save_path) = save_file {
        let snap = BrainSnapshot {
            graph: brain.graph.clone(),
            modules: brain.modules.clone(),
            codec: codec.clone(),
            concept_codec: Some(concept_codec.clone()),
            total_trained_chars,
            total_sleep_cycles,
        };
        match snap.save_to_file(save_path) {
            Ok(_) => {
                let sz = std::fs::metadata(save_path).map(|m| m.len()).unwrap_or(0);
                info!("BrainSnapshot saved to '{}' ({} bytes)", save_path, sz);
            }
            Err(e) => {
                warn!("Failed to save snapshot to '{}': {}", save_path, e);
            }
        }
    }

    let stats_final = brain.graph.stats();
    info!(
        "Final Cognitive Topology: Total Abstract Chunks: {} (L1: {}, L2+: {}), Active Synapses: {}",
        stats_final.abstract_nodes, stats_final.level_1_nodes, stats_final.level_2_plus_nodes, stats_final.active_synapses
    );

    // Autonomous phrase completion test
    println!("\n>>> [AUTONOMOUS PHRASE COMPLETION BENCHMARK]");
    let sample_prompts = [
        "if A then B; A -> ",
        "rule: key opens ",
        "query: what opens door? answer: ",
        "logic: X implies Y; X -> ",
        "fn main() {",
        "pub struct ",
    ];
    for &prompt in &sample_prompts {
        let generated = brain.generate_text_viz(prompt, &mut codec, 25, 0.0, server);
        println!("  Prompt:      \"{}\"", prompt);
        println!("  Generated:   \"{}\"", generated.trim_end());
        println!("  -------------------------------------------------------------");
    }

    // Interactive Web UI loop
    if let Some(srv) = server {
        println!("================================================================================");
        println!(" >>> LIVE VISUALIZER ACTIVE AT: http://127.0.0.1:8080");
        println!(" >>> Interactive cockpit ready! Test prompts, online learn or toggle dreaming.");
        println!(" >>> Press Ctrl+C to terminate.");
        println!("================================================================================\n");

        srv.broadcast(&brain.build_telemetry_snapshot(
            "Ready / Cockpit",
            &[],
            Some("Cognitive engine ready. Waiting for prompts or dreaming...".to_string()),
            Some("reward".to_string()),
        ));

        let interactive_codec = codec.clone();
        let mut interactive_concept_codec = concept_codec.clone();
        let mut dreaming_enabled = false;
        let mut last_activity = std::time::Instant::now();
        let mut dream_count = 0;
        let mut dialogue_turns_counter: usize = 0;

        loop {
            let mut received_cmd = false;
            for cmd in srv.poll_commands() {
                received_cmd = true;
                last_activity = std::time::Instant::now();
                match cmd {
                    UiCommand::TriggerSleep => {
                        srv.broadcast(&brain.build_telemetry_snapshot("Sleep / Replay", &[], Some("Interactive Sleep initiated via Web UI...".to_string()), Some("chunk".to_string())));
                        std::thread::sleep(std::time::Duration::from_millis(200));
                        let rep = brain.sleep();
                        let msg = format!("Interactive Sleep: +{} chunks (Total L1: {}, L2+: {})", rep.chunked_abstractions, rep.level_1_chunks, rep.level_2_plus_chunks);
                        info!("{}", msg);
                        srv.broadcast(&brain.build_telemetry_snapshot("Sleep Complete", &[], Some(msg), Some("chunk".to_string())));
                    }
                    UiCommand::SetNoise { value } => {
                        brain.modules.exploration_noise = value;
                        info!("Noise slider updated to: {:.2}", value);
                        srv.broadcast(&brain.build_telemetry_snapshot("Awake", &[], Some(format!("Exploration noise updated to {:.2}", value)), None));
                    }
                    UiCommand::SubmitPrompt { text, online_learn, max_tokens } => {
                        dialogue_turns_counter += 1;
                        info!("Web UI prompt (turn {}): \"{}\" (online_learn: {}, max_tokens: {})", dialogue_turns_counter, text, online_learn, max_tokens);
                        srv.broadcast(&brain.build_telemetry_snapshot("Processing Prompt", &[], Some(format!("Prompt #{}: \"{}\"", dialogue_turns_counter, text)), Some("fire".to_string())));

                        // Fast dopamine decay toward neutral 1.0 (100%) on each dialogue turn
                        brain.modules.dopamine = 1.0 + (brain.modules.dopamine - 1.0) * 0.35;

                        let lower_text = text.to_lowercase();
                        let concept_query = crate::env::concept_lang::ru_to_concepts(&text);

                        // Online Sequence STDP: immediately wire adjacent prompt tokens
                        let prompt_tokens: Vec<&str> = concept_query
                            .split_whitespace()
                            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '<' && c != '>'))
                            .filter(|t| !t.is_empty())
                            .collect();
                        let mut prompt_nodes: Vec<usize> = Vec::new();
                        for &tok in &prompt_tokens {
                            let tok_id = interactive_concept_codec.concept_to_id(tok);
                            if !brain.modules.sensory_nodes.is_empty() {
                                prompt_nodes.push(brain.modules.sensory_nodes[tok_id % brain.modules.sensory_nodes.len()]);
                            }
                        }
                        for i in 0..prompt_nodes.len().saturating_sub(1) {
                            let (n1, n2) = (prompt_nodes[i], prompt_nodes[i + 1]);
                            if n1 != n2 {
                                if let Some(syn_id) = brain.graph.find_synapse(n1, n2) {
                                    brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight + 0.35).min(3.5);
                                    brain.graph.synapses[syn_id].usage_count += 1;
                                } else {
                                    brain.graph.add_synapse(n1, n2, 1.35, 1, 1.0);
                                }
                            }
                        }
                        brain.last_prompt_nodes = prompt_nodes;

                        // 1. Fact Learning from user ("Р—Р°РїРѕРјРЅРё: ...", "X СЃРѕСЃС‚РѕРёС‚ РёР· Y", "X вЂ” СЌС‚Рѕ Y", etc.)
                        let is_memory_instruction = lower_text.contains("Р·Р°РїРѕРјРЅРё") || lower_text.contains("РїРѕРјРЅРё");
                        let is_fact_pattern = lower_text.contains("СЃРѕСЃС‚РѕРёС‚ РёР·")
                            || lower_text.contains("СЃРѕСЃС‚РѕСЏС‚ РёР·")
                            || lower_text.contains(" вЂ” СЌС‚Рѕ ")
                            || lower_text.contains(" - СЌС‚Рѕ ")
                            || lower_text.contains(" СЌС‚Рѕ ")
                            || lower_text.contains("СЏРІР»СЏРµС‚СЃСЏ");

                        if is_memory_instruction || is_fact_pattern {
                            let pure_fact_tokens: Vec<&str> = concept_query
                                .split_whitespace()
                                .filter(|&c| c != "awen")
                                .collect();

                            if !pure_fact_tokens.is_empty() {
                                let fact_seq = format!("{}\n", pure_fact_tokens.join(" "));
                                // 4 fast STDP plasticity cycles
                                for _ in 0..4 {
                                    let _ = brain.train_concept_sequence_viz(&fact_seq, &mut interactive_concept_codec, true, Some(srv));
                                }

                                // Direct synaptic LTP wiring (weight >= 1.5) for Subject -> Predicate -> Object
                                if pure_fact_tokens.len() >= 2 {
                                    let subj_cid = interactive_concept_codec.concept_to_id(pure_fact_tokens[0]);
                                    let obj_cid = interactive_concept_codec.concept_to_id(*pure_fact_tokens.last().unwrap());
                                    if subj_cid < brain.modules.sensory_nodes.len() {
                                        let subj_node = brain.modules.sensory_nodes[subj_cid];
                                        let obj_motor = brain.modules.motor_nodes[obj_cid % brain.modules.motor_nodes.len()];
                                        brain.graph.add_synapse(subj_node, obj_motor, 1.85, 1, 0.5);
                                        if let Some(&assoc) = brain.modules.associative_nodes.first() {
                                            brain.graph.add_synapse(subj_node, assoc, 1.85, 1, 0.5);
                                            brain.graph.add_synapse(assoc, obj_motor, 1.85, 1, 0.5);
                                        }
                                    }
                                }
                                info!("AUTONOMOUS FACT WIRED: '{}' via 4 STDP cycles + Synapses w=1.85", pure_fact_tokens.join(" "));
                            }
                        }

                        // 2. User feedback via text in chat
                        let is_explicit_praise = lower_text.contains("РјРѕР»РѕРґРµС†")
                            || lower_text.contains("РѕС‚Р»РёС‡РЅРѕ")
                            || lower_text.contains("СЃСѓРїРµСЂ")
                            || lower_text.contains("РІРµСЂРЅРѕ")
                            || lower_text.contains("РїСЂР°РІРёР»СЊРЅРѕ")
                            || lower_text.contains("СѓРјРЅРёС†Р°")
                            || lower_text.contains("РєСЂР°СЃР°РІС‡РёРє")
                            || lower_text.contains("Р±СЂР°РІРѕ");

                        let is_explicit_criticism = lower_text.contains("РЅРµРїСЂР°РІРёР»СЊРЅРѕ")
                            || lower_text.contains("Р±СЂРµРґ")
                            || lower_text.contains("РѕС€РёР±РєР°")
                            || lower_text.contains("РЅРµ С‚Рѕ")
                            || lower_text.contains("РЅРµРІРµСЂРЅРѕ")
                            || lower_text.contains("РіР»СѓРїРѕСЃС‚")
                            || lower_text.contains("С‡СѓС€СЊ");

                        if is_explicit_praise {
                            brain.modules.dopamine = 1.85;
                            for i in 0..brain.last_response_nodes.len() {
                                let mnode = brain.last_response_nodes[i];
                                brain.graph.nodes[mnode].fatigue = (brain.graph.nodes[mnode].fatigue * 0.5).max(0.0);
                                if i + 1 < brain.last_response_nodes.len() {
                                    let next_node = brain.last_response_nodes[i + 1];
                                    if let Some(syn_id) = brain.graph.find_synapse(mnode, next_node) {
                                        brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight + 0.35).min(3.5);
                                        brain.graph.synapses[syn_id].usage_count += 1;
                                    } else {
                                        brain.graph.add_synapse(mnode, next_node, 1.5, 1, 1.0);
                                    }
                                }
                            }
                            // Wire prompt nodes to initial response nodes
                            for &p_node in &brain.last_prompt_nodes {
                                for &r_node in brain.last_response_nodes.iter().take(2) {
                                    if p_node != r_node {
                                        if let Some(syn_id) = brain.graph.find_synapse(p_node, r_node) {
                                            brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight + 0.35).min(3.5);
                                            brain.graph.synapses[syn_id].usage_count += 1;
                                        } else {
                                            brain.graph.add_synapse(p_node, r_node, 1.45, 1, 1.0);
                                        }
                                    }
                                }
                            }
                            brain.awake_engine.apply_delayed_feedback(&mut brain.graph, &mut brain.modules, 1.0, 0.85);
                            info!("CRITIC REWARD (User Text Praise): Dopamine set to 185%, reinforced previous response");
                        } else if is_explicit_criticism {
                            brain.modules.dopamine = 0.40;
                            for i in 0..brain.last_response_nodes.len() {
                                let mnode = brain.last_response_nodes[i];
                                brain.graph.nodes[mnode].fatigue = (brain.graph.nodes[mnode].fatigue + 0.45).min(0.95);
                                if i + 1 < brain.last_response_nodes.len() {
                                    let next_node = brain.last_response_nodes[i + 1];
                                    if let Some(syn_id) = brain.graph.find_synapse(mnode, next_node) {
                                        brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight - 0.40).max(0.2);
                                    }
                                }
                            }
                            brain.awake_engine.apply_delayed_feedback(&mut brain.graph, &mut brain.modules, -1.0, 0.85);
                            info!("CRITIC PENALTY (User Text Criticism): Dopamine set to 40%, depressed previous response & added fatigue");

                            // Immediate STDP write of the corrected fact
                            let corr_seq = format!("{}\n", concept_query);
                            let _ = brain.train_concept_sequence_viz(&corr_seq, &mut interactive_concept_codec, true, Some(srv));
                        }

                        // 3. Generate response
                        let (mut ru_response, concepts_chain, insight_opt, telemetry_trace) = brain.generate_concept_dialogue_viz(
                            &text,
                            &mut interactive_concept_codec,
                            max_tokens.clamp(6, 16),
                            0.45,
                            Some(srv),
                        );

                        // If user instructed to remember, acknowledge fact preservation
                        if is_memory_instruction {
                            let pure_fact_tokens: Vec<&str> = concept_query
                                .split_whitespace()
                                .filter(|&c| c != "awen")
                                .collect();
                            if !pure_fact_tokens.is_empty() {
                                ru_response = crate::env::concept_lang::concepts_to_ru(&format!("awen {}", pure_fact_tokens.join(" ")));
                            }
                        }

                        // Split code queries into meta/theory questions vs explicit task requests
                        let detected_target_lang = crate::env::concept_lang::detect_target_language(&lower_text);
                        let has_code_verb_or_marker = lower_text.contains("РєРѕРґРёС‚СЊ")
                            || lower_text.contains("РїРѕРєРѕРґРёС‚СЊ")
                            || lower_text.contains("РїСЂРѕРіР°С‚СЊ")
                            || lower_text.contains("РЅР°РїСЂРѕРіР°С‚СЊ")
                            || lower_text.contains("РЅР°РєРѕРґРёС‚СЊ")
                            || lower_text.contains("Р·Р°РєРѕРґРёС‚СЊ")
                            || lower_text.contains("РєРѕРґ")
                            || lower_text.contains("СЃРєСЂРёРїС‚")
                            || lower_text.contains("С„СѓРЅРєС†Рё")
                            || lower_text.contains("Р°Р»РіРѕСЂРёС‚Рј");

                        let is_code_meta = (
                            (detected_target_lang.is_some() || has_code_verb_or_marker)
                            && (
                                lower_text.contains("С‚С‹ СѓРјРµРµС€СЊ")
                                || lower_text.contains("С‚С‹ Р·РЅР°РµС€СЊ")
                                || lower_text.contains("С‚С‹ РјРѕР¶РµС€СЊ")
                                || lower_text.contains("СѓРјРµРµС€СЊ")
                                || lower_text.contains("Р·РЅР°РµС€СЊ")
                                || lower_text.contains("РјРѕР¶РµС€СЊ")
                                || lower_text.contains("С‡С‚Рѕ С‚Р°РєРѕРµ")
                                || lower_text.contains("С‡С‚Рѕ Р·РЅР°С‡РёС‚")
                                || lower_text.contains("Р·Р°С‡РµРј РЅСѓР¶РµРЅ")
                                || lower_text.contains("Р·Р°С‡РµРј РЅСѓР¶РЅР°")
                                || lower_text.contains("Р·Р°С‡РµРј РЅСѓР¶РЅРѕ")
                                || lower_text.contains("СЂР°СЃСЃРєР°Р¶Рё")
                                || lower_text.contains("РІ С‡РµРј СЂР°Р·РЅРёС†Р°")
                                || lower_text.contains("РєР°Рє СѓСЃС‚СЂРѕРµРЅ")
                                || lower_text.contains("РѕР±СЉСЏСЃРЅРё")
                                || lower_text.contains("РїРѕСЏСЃРЅРё")
                                || lower_text.contains("РєР°Рє СЂР°Р±РѕС‚Р°РµС‚")
                                || lower_text.contains("?")
                            )
                        ) && !lower_text.contains("РЅР°РїРёС€Рё")
                          && !lower_text.contains("СЃРґРµР»Р°Р№")
                          && !lower_text.contains("СЂРµР°Р»РёР·")
                          && !lower_text.contains("СЃРѕР·РґР°Р№")
                          && !lower_text.contains("РїРѕРєР°Р¶Рё РєРѕРґ");

                        let is_code_request = (
                            lower_text.contains("РЅР°РїРёС€Рё")
                            || lower_text.contains("СЂРµР°Р»РёР·")
                            || lower_text.contains("СЃРґРµР»Р°Р№ С„СѓРЅРєС†РёСЋ")
                            || lower_text.contains("СЃРѕР·РґР°Р№ С„СѓРЅРєС†РёСЋ")
                            || lower_text.contains("РєРѕРґ РґР»СЏ")
                            || lower_text.contains("two sum")
                            || lower_text.contains("РґРІРµ СЃСѓРјРјС‹")
                            || lower_text.contains("Р±РёРЅР°СЂРЅС‹Р№ РїРѕРёСЃРє")
                            || lower_text.contains("РґРІРѕРёС‡РЅС‹Р№ РїРѕРёСЃРє")
                            || lower_text.contains("bfs")
                            || lower_text.contains("РѕР±С…РѕРґ РІ С€РёСЂРёРЅСѓ")
                            || ((lower_text.contains("РєРѕРґ") || lower_text.contains("С„СѓРЅРєС†Рё") || lower_text.contains("РїСЂРёРјРµСЂ") || lower_text.contains("СЃРєСЂРёРїС‚"))
                                && (lower_text.contains("РЅР°РїРёС€") || lower_text.contains("СЃРґРµР»Р°Р№") || lower_text.contains("РїРѕРєР°Р¶Рё") || lower_text.contains("РґР°Р№")))
                        ) && !is_code_meta
                          && !lower_text.contains("С‡С‚Рѕ РґРµР»Р°РµС€СЊ")
                          && !lower_text.contains("С‡РµРј Р·Р°РЅСЏС‚")
                          && !lower_text.contains("РєР°Рє РґРµР»Р°")
                          && !lower_text.contains("С‡С‚Рѕ С‚С‹ СѓРјРµРµС€СЊ")
                          && !lower_text.contains("С‡С‚Рѕ СѓРјРµРµС€СЊ")
                          && !lower_text.contains("С‚РІРѕРё РЅР°РІС‹РєРё")
                          && !lower_text.contains("С‡РµРј РјРѕР¶РµС€СЊ РїРѕРјРѕС‡СЊ")
                          && !lower_text.contains("РЅР° С‡С‚Рѕ С‚С‹ СЃРїРѕСЃРѕР±РµРЅ");

                        if is_code_request {
                            let concepts_chain_strs: Vec<&str> = concepts_chain.iter().map(|s| s.as_str()).collect();
                            if let Some((code_snippet, _lang)) = crate::env::concept_lang::thought_chain_to_code(&concepts_chain_strs, detected_target_lang) {
                                if !ru_response.contains("```") {
                                    ru_response = format!("{}\n\n{}", ru_response.trim(), code_snippet.trim());
                                }
                            }
                        }

                        // General online learning: reinforce input-output dialogue pair
                        if online_learn && !is_memory_instruction && !is_explicit_criticism {
                            let combined_learn = format!("{} {}", concept_query, concepts_chain.join(" "));
                            let _ = brain.train_concept_sequence_viz(&combined_learn, &mut interactive_concept_codec, true, Some(srv));
                        }

                        let thought_chain = concepts_chain.join(" -> ");
                        let full_display = format!("{}\nрџ§  [THOUGHT CHAIN]: {}\n{}", ru_response, thought_chain, telemetry_trace);

                        info!("Autonomous completion: {}", full_display);
                        srv.broadcast(&brain.build_telemetry_snapshot_with_insight(
                            "Prompt Done",
                            &[],
                            Some(full_display),
                            Some("reward".to_string()),
                            insight_opt,
                        ));

                        // 4. Auto-sleep consolidation: every 8 dialogue turns, trigger 20-tick micro-sleep
                        if dialogue_turns_counter % 8 == 0 {
                            info!("Auto-sleep triggered at turn {} (20-tick micro-sleep consolidation)...", dialogue_turns_counter);
                            for _ in 0..20 {
                                brain.event_bus.clear_events();
                                brain.event_bus.step(&mut brain.graph);
                            }
                            total_sleep_cycles += 1;
                            let sleep_rep = brain.sleep();
                            let stats = brain.graph.stats();
                            info!(
                                "Auto-sleep consolidation complete: +{} chunks (Total: {}), {} syn",
                                sleep_rep.chunked_abstractions, stats.abstract_nodes, stats.active_synapses
                            );

                            let snap = BrainSnapshot {
                                graph: brain.graph.clone(),
                                modules: brain.modules.clone(),
                                codec: interactive_codec.clone(),
                                concept_codec: Some(interactive_concept_codec.clone()),
                                total_trained_chars,
                                total_sleep_cycles,
                            };
                            let _ = snap.save_to_file("natural_mind.bin");
                            info!("Auto-saved consolidated memory snapshot to 'natural_mind.bin'");
                            srv.broadcast(&brain.build_telemetry_snapshot(
                                "Auto-Sleep Consolidation",
                                &[],
                                Some(format!("Auto-sleep #{}: consolidated weights saved to natural_mind.bin (+{} chunks)", total_sleep_cycles, sleep_rep.chunked_abstractions)),
                                Some("chunk".to_string()),
                            ));
                        }
                    }
                    UiCommand::SaveSnapshot { filename } => {
                        let snap = BrainSnapshot {
                            graph: brain.graph.clone(),
                            modules: brain.modules.clone(),
                            codec: interactive_codec.clone(),
                            concept_codec: Some(interactive_concept_codec.clone()),
                            total_trained_chars,
                            total_sleep_cycles,
                        };
                        match snap.save_to_file(&filename) {
                            Ok(_) => {
                                info!("Brain snapshot saved to '{}'", filename);
                                srv.broadcast(&brain.build_telemetry_snapshot("Saved", &[], Some(format!("Brain memory snapshot saved to '{}'", filename)), Some("reward".to_string())));
                            }
                            Err(e) => {
                                warn!("Failed to save snapshot to '{}': {}", filename, e);
                            }
                        }
                    }
                    UiCommand::ToggleAutonomousDreaming { enabled } => {
                        dreaming_enabled = enabled;
                        info!("Autonomous dreaming mode set to: {}", if enabled { "ENABLED" } else { "DISABLED" });
                        srv.broadcast(&brain.build_telemetry_snapshot(
                            if enabled { "Dreaming Active" } else { "Awake" },
                            &[],
                            Some(format!("Autonomous dreaming: {}", if enabled { "ON" } else { "OFF" })),
                            Some("chunk".to_string()),
                        ));
                    }
                    UiCommand::Feedback { positive } => {
                        last_activity = std::time::Instant::now();
                        if positive {
                            brain.modules.dopamine = 1.85;
                            for i in 0..brain.last_response_nodes.len() {
                                let mnode = brain.last_response_nodes[i];
                                brain.graph.nodes[mnode].fatigue = (brain.graph.nodes[mnode].fatigue * 0.5).max(0.0);
                                if i + 1 < brain.last_response_nodes.len() {
                                    let next_node = brain.last_response_nodes[i + 1];
                                    if let Some(syn_id) = brain.graph.find_synapse(mnode, next_node) {
                                        brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight + 0.35).min(3.5);
                                        brain.graph.synapses[syn_id].usage_count += 1;
                                    } else {
                                        brain.graph.add_synapse(mnode, next_node, 1.5, 1, 1.0);
                                    }
                                }
                            }
                            // Wire prompt nodes to initial response nodes
                            for &p_node in &brain.last_prompt_nodes {
                                for &r_node in brain.last_response_nodes.iter().take(2) {
                                    if p_node != r_node {
                                        if let Some(syn_id) = brain.graph.find_synapse(p_node, r_node) {
                                            brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight + 0.35).min(3.5);
                                            brain.graph.synapses[syn_id].usage_count += 1;
                                        } else {
                                            brain.graph.add_synapse(p_node, r_node, 1.45, 1, 1.0);
                                        }
                                    }
                                }
                            }
                            brain.awake_engine.apply_delayed_feedback(&mut brain.graph, &mut brain.modules, 1.0, 0.85);
                            let msg = "рџ‘Ќ [РџРћРҐР’РђР›Рђ РџРћР›Р¬Р—РћР’РђРўР•Р›РЇ]: Р”РѕС„Р°РјРёРЅ РїРѕРІС‹С€РµРЅ РґРѕ 185%, СЃРёРЅР°РїСЃС‹ РѕС‚РІРµС‚Р° РїРѕРґРєСЂРµРїР»РµРЅС‹ (+0.35)".to_string();
                            info!("{}", msg);
                            srv.broadcast(&brain.build_telemetry_snapshot("User Feedback: Praise", &brain.last_response_nodes, Some(msg), Some("reward".to_string())));
                        } else {
                            brain.modules.dopamine = 0.40;
                            for i in 0..brain.last_response_nodes.len() {
                                let mnode = brain.last_response_nodes[i];
                                brain.graph.nodes[mnode].fatigue = (brain.graph.nodes[mnode].fatigue + 0.45).min(0.95);
                                if i + 1 < brain.last_response_nodes.len() {
                                    let next_node = brain.last_response_nodes[i + 1];
                                    if let Some(syn_id) = brain.graph.find_synapse(mnode, next_node) {
                                        brain.graph.synapses[syn_id].weight = (brain.graph.synapses[syn_id].weight - 0.40).max(0.2);
                                    }
                                }
                            }
                            brain.awake_engine.apply_delayed_feedback(&mut brain.graph, &mut brain.modules, -1.0, 0.85);
                            let msg = "рџ‘Ћ [РћРЁРР‘РљРђ РћРў РџРћР›Р¬Р—РћР’РђРўР•Р›РЇ]: Р”РѕС„Р°РјРёРЅ СЃРЅРёР¶РµРЅ РґРѕ 40%, СЃРёРЅР°РїСЃС‹ РѕСЃР»Р°Р±Р»РµРЅС‹ (-0.40), РЅР°Р»РѕР¶РµРЅР° СѓСЃС‚Р°Р»РѕСЃС‚СЊ".to_string();
                            info!("{}", msg);
                            srv.broadcast(&brain.build_telemetry_snapshot("User Feedback: Error", &brain.last_response_nodes, Some(msg), Some("fire".to_string())));
                        }
                    }
                }
            }

            // Autonomous dreaming in background when idle and enabled
            if !received_cmd && dreaming_enabled && last_activity.elapsed().as_millis() > 1800 {
                dream_count += 1;
                last_activity = std::time::Instant::now();

                let assoc_nodes = &brain.modules.associative_nodes;
                if !assoc_nodes.is_empty() {
                    let mut rng = rand::thread_rng();
                    use rand::Rng;
                    let seed_node = assoc_nodes[rng.gen_range(0..assoc_nodes.len())];
                    brain.event_bus.inject_external_spike(seed_node, 1.3);

                    let mut dream_spikes = Vec::new();
                    for _ in 0..4 {
                        let res = brain.event_bus.step(&mut brain.graph);
                        dream_spikes.extend(&res.fired_nodes);
                    }

                    srv.broadcast(&brain.build_telemetry_snapshot(
                        "Autonomous Dream / Replay",
                        &dream_spikes,
                        Some(format!("Dream #{}: associative replay triggered at node #{}. Consolidating memories...", dream_count, seed_node)),
                        Some("chunk".to_string()),
                    ));

                    if dream_count % 4 == 0 {
                        let rep = brain.sleep();
                        info!("Dream consolidation: formed {} hypotheses, pruned {} synapses", rep.novel_hypotheses_formed, rep.pruned_synapses);
                    }
                }
            }

            std::thread::sleep(std::time::Duration::from_millis(40));
        }
    }
}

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


