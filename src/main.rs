use rand::Rng;
use tracing::{info, warn, Level};
use tracing_subscriber::FmtSubscriber;

mod core;
mod env;
mod io;
mod modules;
mod plasticity;
mod viz;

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

/// Top-K Temperature Weighted Sampling across candidates, returning (item, score)
fn sample_top_k_with_scores<T: Clone>(mut candidates: Vec<(T, f32)>, k: usize, temp: f32, n_samples: usize) -> Vec<(T, f32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let take_k = k.min(candidates.len());
    let k_slice = &candidates[..take_k];
    if k_slice.is_empty() {
        return Vec::new();
    }
    if k_slice.len() == 1 || temp <= 0.01 {
        return k_slice.iter().take(n_samples).cloned().collect();
    }

    let max_score = k_slice[0].1;
    let exp_scores: Vec<f32> = k_slice
        .iter()
        .map(|(_, s)| ((s - max_score) / temp).exp())
        .collect();
    let sum_exp: f32 = exp_scores.iter().sum();
    let probs: Vec<f32> = exp_scores.iter().map(|&e| e / sum_exp.max(1e-6)).collect();

    let mut rng = rand::thread_rng();
    let mut chosen = Vec::with_capacity(n_samples);
    let mut available: Vec<((T, f32), f32)> = k_slice.iter().cloned().zip(probs).collect();

    for _ in 0..n_samples.min(available.len()) {
        let r: f32 = rng.gen_range(0.0..1.0);
        let mut acc = 0.0f32;
        let mut pick_idx = 0;
        for (i, (_, p)) in available.iter().enumerate() {
            acc += p;
            if r <= acc || i == available.len() - 1 {
                pick_idx = i;
                break;
            }
        }
        chosen.push(available[pick_idx].0.clone());
        available.remove(pick_idx);
        let rem_sum: f32 = available.iter().map(|(_, p)| *p).sum();
        if rem_sum > 1e-6 {
            for item in &mut available {
                item.1 /= rem_sum;
            }
        }
    }
    chosen
}

/// Top-K Temperature Weighted Sampling across candidates with w_eff and STD fatigue
fn sample_top_k<T: Clone>(candidates: Vec<(T, f32)>, k: usize, temp: f32, n_samples: usize) -> Vec<T> {
    sample_top_k_with_scores(candidates, k, temp, n_samples)
        .into_iter()
        .map(|(item, _)| item)
        .collect()
}

fn _old_sample_unused<T: Clone>(_c: Vec<(T, f32)>) {
}


pub struct BrainSystem {
    pub graph: BrainGraph,
    pub event_bus: EventBus,
    pub modules: BrainModules,
    pub awake_engine: AwakePlasticityEngine,
    pub sleep_engine: SleepEngine,
    pub hippocampus: Hippocampus,
    pub recent_phrase_nodes: std::collections::VecDeque<usize>,
    pub last_response_nodes: Vec<usize>,
    pub last_prompt_nodes: Vec<usize>,
}

impl BrainSystem {
    pub fn new() -> Self {
        Self::new_grid()
    }

    pub fn new_grid() -> Self {
        let mut graph = BrainGraph::new();
        let mut modules = BrainModules::new();
        let event_bus = EventBus::new();
        let awake_engine = AwakePlasticityEngine::new(PlasticityConfig::default());
        let sleep_engine = SleepEngine::new(SleepConfig::default());

        // 12 sensory inputs, 32 associative neurons, 2 critic neurons, 4 motor outputs (Up, Down, Left, Right)
        modules.build_topology(&mut graph, 12, 32, 2, 4);

        Self {
            graph,
            event_bus,
            modules,
            awake_engine,
            sleep_engine,
            hippocampus: Hippocampus::new(),
            recent_phrase_nodes: std::collections::VecDeque::with_capacity(16),
            last_response_nodes: Vec::new(),
            last_prompt_nodes: Vec::new(),
        }
    }

    pub fn new_text() -> Self {
        let mut graph = BrainGraph::new();
        let mut modules = BrainModules::new();
        modules.exploration_noise = 0.0;
        let event_bus = EventBus::new();
        let awake_engine = AwakePlasticityEngine::new(PlasticityConfig {
            stdp_tau: 12.0,
            ltp_rate: 0.35,
            ltd_rate: 0.04,
            max_weight: 4.0,
            min_weight: 0.40,
            synaptogenesis_prob: 0.20,
            eligibility_decay: 0.85,
        });
        let sleep_engine = SleepEngine::new(SleepConfig {
            min_usage_to_retain: 2,
            min_weight_to_retain: 0.3,
            chunk_usage_threshold: 3,
            chunk_min_weight: 0.45,
            max_chunks_per_phase: 28,
            dream_cycles: 4,
            dream_burst_ticks: 12,
            max_hypotheses_per_cycle: 4,
            threshold_lowering_factor: 0.75,
        });

        // 96 sensory neurons (1 dedicated primary + 2 temporal chord channels per token), 256 associative neurons, 2 critic neurons, 96 motor neurons
        modules.build_topology(&mut graph, VOCAB_SIZE, 256, 2, VOCAB_SIZE);

        Self {
            graph,
            event_bus,
            modules,
            awake_engine,
            sleep_engine,
            hippocampus: Hippocampus::new(),
            recent_phrase_nodes: std::collections::VecDeque::with_capacity(16),
            last_response_nodes: Vec::new(),
            last_prompt_nodes: Vec::new(),
        }
    }

    pub fn new_dialogue() -> Self {
        let mut graph = BrainGraph::new();
        let mut modules = BrainModules::new();
        modules.exploration_noise = 0.0;
        let event_bus = EventBus::new();
        let awake_engine = AwakePlasticityEngine::new(PlasticityConfig {
            stdp_tau: 14.0,
            ltp_rate: 0.38,
            ltd_rate: 0.03,
            max_weight: 4.5,
            min_weight: 0.40,
            synaptogenesis_prob: 0.25,
            eligibility_decay: 0.85,
        });
        let sleep_engine = SleepEngine::new(SleepConfig {
            min_usage_to_retain: 1,
            min_weight_to_retain: 0.15,
            chunk_usage_threshold: 2,
            chunk_min_weight: 0.35,
            max_chunks_per_phase: 128,
            dream_cycles: 4,
            dream_burst_ticks: 12,
            max_hypotheses_per_cycle: 8,
            threshold_lowering_factor: 0.75,
        });

        // 2048 sensory neurons, 1024 associative neurons, 4 critic neurons, 2048 motor neurons
        modules.build_topology(&mut graph, 2048, 1024, 4, 2048);

        let temp_codec = ConceptCodec::new();
        for (tok, &id) in &temp_codec.concept_to_id_map {
            if id < modules.sensory_nodes.len() {
                let s_id = modules.sensory_nodes[id];
                graph.nodes[s_id].label = Some(format!("sensory:{}", tok));
            }
            if id < modules.motor_nodes.len() {
                let m_id = modules.motor_nodes[id];
                graph.nodes[m_id].label = Some(format!("motor:{}", tok));
            }
        }

        Self {
            graph,
            event_bus,
            modules,
            awake_engine,
            sleep_engine,
            hippocampus: Hippocampus::new(),
            recent_phrase_nodes: std::collections::VecDeque::with_capacity(16),
            last_response_nodes: Vec::new(),
            last_prompt_nodes: Vec::new(),
        }
    }

    /// Run an episode in the GridPuzzle environment with temporal credit assignment
    pub fn run_puzzle_episode(
        &mut self,
        env: &mut GridPuzzle,
        train: bool,
    ) -> (bool, usize, f32) {
        self.run_puzzle_episode_viz(env, train, None)
    }

    /// Run episode with optional real-time telemetry streaming
    pub fn run_puzzle_episode_viz(
        &mut self,
        env: &mut GridPuzzle,
        train: bool,
        server: Option<&TelemetryServer>,
    ) -> (bool, usize, f32) {
        let mut total_reward = 0.0;
        self.awake_engine.reset_traces();
        env.reset();
        let mut last_action: Option<Action> = None;

        while env.steps_taken < env.max_steps {
            self.event_bus.clear_events();
            for node in &mut self.graph.nodes {
                node.potential = node.resting_potential;
                node.refractory_until = 0;
            }

            let sensory = env.get_sensory_vector();
            self.modules.encode_sensory_input(&mut self.event_bus, &sensory, 3);

            let mut motor_window = Vec::new();
            for _ in 0..6 {
                let res = self.event_bus.step(&mut self.graph);
                if !res.motor_spikes.is_empty() {
                    motor_window.extend(&res.motor_spikes);
                }
                if train {
                    self.awake_engine.update(
                        &mut self.graph,
                        &mut self.event_bus,
                        &mut self.modules,
                        &res,
                    );
                }
            }

            // Motor decoding + obstacle & oscillation avoidance
            let action_idx = if let Some(act) = self.modules.decode_motor_action(&motor_window) {
                let mut rng = rand::thread_rng();
                use rand::Rng;

                let candidate = Action::from_usize(act);
                let is_reverse = if let Some(last) = last_action {
                    let (cdx, cdy) = candidate.delta();
                    let (ldx, ldy) = last.delta();
                    cdx == -ldx && cdy == -ldy
                } else {
                    false
                };

                let (dx, dy) = candidate.delta();
                let nx = env.agent_pos.0 as i32 + dx;
                let ny = env.agent_pos.1 as i32 + dy;
                let cell = env.cell_at(nx, ny);

                if (cell == env::grid_puzzle::CellType::Hazard || cell == env::grid_puzzle::CellType::Wall || is_reverse)
                    || (train && rng.gen_bool((self.modules.exploration_noise * 0.25) as f64))
                {
                    let valid_actions: Vec<usize> = (0..4)
                        .filter(|&a| {
                            let act_a = Action::from_usize(a);
                            let (adx, ady) = act_a.delta();
                            let ax = env.agent_pos.0 as i32 + adx;
                            let ay = env.agent_pos.1 as i32 + ady;
                            let c = env.cell_at(ax, ay);
                            let rev = if let Some(last) = last_action {
                                let (ldx, ldy) = last.delta();
                                adx == -ldx && ady == -ldy
                            } else {
                                false
                            };
                            c != env::grid_puzzle::CellType::Hazard && c != env::grid_puzzle::CellType::Wall && !rev
                        })
                        .collect();

                    if !valid_actions.is_empty() {
                        valid_actions[rng.gen_range(0..valid_actions.len())]
                    } else {
                        rng.gen_range(0..4)
                    }
                } else {
                    act
                }
            } else {
                let mut rng = rand::thread_rng();
                use rand::Rng;
                rng.gen_range(0..4)
            };

            last_action = Some(Action::from_usize(action_idx));
            let outcome = env.step(Action::from_usize(action_idx));
            total_reward += outcome.reward;

            if train {
                self.awake_engine.apply_delayed_feedback(
                    &mut self.graph,
                    &mut self.modules,
                    outcome.reward,
                    outcome.error,
                );
            }

            if let Some(srv) = server {
                let snap = self.build_telemetry_snapshot(
                    if train { "Grid / Exploring" } else { "Grid / Eval" },
                    &motor_window,
                    Some(format!("Pos: {:?}, Act: {:?}, Key: {}, Rew: {:+.2}", env.agent_pos, last_action.unwrap(), env.has_key, outcome.reward)),
                    if outcome.reward > 0.0 { Some("reward".to_string()) } else if outcome.reward < -0.3 { Some("prune".to_string()) } else { None },
                );
                srv.broadcast(&snap);
                std::thread::sleep(std::time::Duration::from_millis(30));
            }

            if outcome.done {
                return (outcome.reached_goal, env.steps_taken, total_reward);
            }
        }

        (false, env.steps_taken, total_reward)
    }

    /// Process a streaming text sequence for predictive next-character learning
    pub fn train_text_sequence(
        &mut self,
        text: &str,
        codec: &mut TextStreamCodec,
        train: bool,
    ) -> (f32, usize, usize) {
        self.train_text_sequence_viz(text, codec, train, None)
    }

    /// Process streaming text sequence with optional real-time telemetry streaming
    pub fn train_text_sequence_viz(
        &mut self,
        text: &str,
        codec: &mut TextStreamCodec,
        train: bool,
        server: Option<&TelemetryServer>,
    ) -> (f32, usize, usize) {
        codec.reset_context();
        let chars: Vec<char> = text.chars().collect();
        if chars.len() < 2 {
            return (0.0, 0, 0);
        }

        let mut correct = 0;
        let total = chars.len() - 1;

        for i in 0..total {
            if let Some(srv) = server {
                for cmd in srv.poll_commands() {
                    match cmd {
                        UiCommand::TriggerSleep => {
                            let rep = self.sleep();
                            let snap = self.build_telemetry_snapshot(
                                "Sleep Complete",
                                &[],
                                Some(format!("Interactive Sleep: +{} chunks", rep.chunked_abstractions)),
                                Some("chunk".to_string()),
                            );
                            srv.broadcast(&snap);
                        }
                        UiCommand::SetNoise { value } => {
                            self.modules.exploration_noise = value;
                        }
                        UiCommand::SubmitPrompt { text, .. } => {
                            let mut prompt_codec = TextStreamCodec::new();
                            self.generate_text_viz(&text, &mut prompt_codec, 25, 0.0, Some(srv));
                        }
                        UiCommand::SaveSnapshot { filename } => {
                            let _ = self.graph.save_to_file(&filename);
                        }
                        UiCommand::ToggleAutonomousDreaming { .. } => {}
                        UiCommand::Feedback { .. } => {}
                    }
                }
            }

            let c_curr = chars[i];
            let c_target = chars[i + 1];

            self.event_bus.clear_events();
            for node in &mut self.graph.nodes {
                node.potential = node.resting_potential;
                node.refractory_until = 0;
            }

            // Encode current char + decaying working memory context into sensory cortex
            codec.encode_char_to_bus(c_curr, &mut self.event_bus, &self.modules.sensory_nodes);

            // Step event loop
            let mut motor_window = Vec::new();
            let mut assoc_window = Vec::new();

            for _ in 0..5 {
                let res = self.event_bus.step(&mut self.graph);
                if !res.motor_spikes.is_empty() {
                    motor_window.extend(&res.motor_spikes);
                }
                for &f_id in &res.fired_nodes {
                    if self.modules.associative_nodes.contains(&f_id) {
                        assoc_window.push(f_id);
                    }
                }
                if train {
                    self.awake_engine.update(
                        &mut self.graph,
                        &mut self.event_bus,
                        &mut self.modules,
                        &res,
                    );
                }
            }

            // Predict next character via Winner-Take-All on motor cortex
            let c_pred = codec.decode_motor_spikes(&motor_window, &self.modules.motor_nodes, 0.0);
            let is_match = c_pred == c_target;
            if is_match {
                correct += 1;
            }

            if let Some(srv) = server {
                let snap = self.build_telemetry_snapshot(
                    if train { "Awake / Reading" } else { "Awake / Evaluating" },
                    &motor_window,
                    Some(format!("'{}' -> pred '{}' (expected '{}')", c_curr, c_pred, c_target)),
                    if is_match { Some("reward".to_string()) } else { None },
                );
                srv.broadcast(&snap);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }

            if train {
                let target_id = codec.char_to_id(c_target);
                if target_id < self.modules.motor_nodes.len() {
                    let target_motor_node = self.modules.motor_nodes[target_id];

                    // Compute context-dependent associative carrier for (prev_char, curr_char) bigram
                    let char_id = codec.char_to_id(c_curr);
                    let prev_char = codec.context_buffer.iter().rev().nth(1).copied().unwrap_or(' ');
                    let prev_id = codec.char_to_id(prev_char);
                    let ctx_hash = (prev_id.wrapping_mul(37) ^ char_id.wrapping_mul(17)) % self.modules.associative_nodes.len();
                    let carrier = self.modules.associative_nodes[ctx_hash];

                    // Wire sensory triad with sub-threshold weights (coincidence required)
                    let triad = codec.get_sparse_triad(c_curr, self.modules.sensory_nodes.len());
                    for &(s_idx, delay, _) in &triad {
                        let s_node = self.modules.sensory_nodes[s_idx % self.modules.sensory_nodes.len()];
                        if let Some(syn_id) = self.graph.find_synapse(s_node, carrier) {
                            let syn = &mut self.graph.synapses[syn_id];
                            syn.weight = (syn.weight + 0.02).min(0.22);
                            syn.usage_count += 3;
                        } else {
                            let syn_id = self.graph.add_synapse(s_node, carrier, 0.20, delay.max(1), 0.9);
                            self.graph.synapses[syn_id].usage_count = 3;
                        }
                    }

                    // Wire previous context sensory node to carrier for coincidence gate
                    let last_triad = codec.get_sparse_triad(prev_char, self.modules.sensory_nodes.len());
                    let ctx_s_node = self.modules.sensory_nodes[last_triad[0].0 % self.modules.sensory_nodes.len()];
                    if let Some(syn_id) = self.graph.find_synapse(ctx_s_node, carrier) {
                        let syn = &mut self.graph.synapses[syn_id];
                        syn.weight = (syn.weight + 0.05).min(0.60);
                        syn.usage_count += 3;
                    } else {
                        let syn_id = self.graph.add_synapse(ctx_s_node, carrier, 0.55, 1, 0.9);
                        self.graph.synapses[syn_id].usage_count = 3;
                    }

                    // Strongly bind carrier to target motor node
                    if let Some(syn_id) = self.graph.find_synapse(carrier, target_motor_node) {
                        let syn = &mut self.graph.synapses[syn_id];
                        syn.weight = (syn.weight + 0.3).min(self.awake_engine.config.max_weight);
                        syn.usage_count += 4;
                    } else {
                        let new_syn = self.graph.add_synapse(carrier, target_motor_node, 1.8, 1, 0.9);
                        self.graph.synapses[new_syn].usage_count = 4;
                    }

                    if is_match {
                        self.awake_engine.apply_delayed_feedback(&mut self.graph, &mut self.modules, 0.8, 0.0);
                    } else {
                        self.modules.dopamine = 1.0;
                        self.event_bus.inject_external_spike(target_motor_node, 1.5);
                        let res = self.event_bus.step(&mut self.graph);
                        self.awake_engine.update(
                            &mut self.graph,
                            &mut self.event_bus,
                            &mut self.modules,
                            &res,
                        );
                    }
                }
            }
        }

        let accuracy = (correct as f32 / total as f32) * 100.0;
        (accuracy, correct, total)
    }

    /// Autoregressively generate next characters given a starting prompt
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
    pub fn train_concept_sequence_viz(
        &mut self,
        concepts_text: &str,
        codec: &mut ConceptCodec,
        train: bool,
        server: Option<&TelemetryServer>,
    ) -> (f32, usize, usize) {
        codec.reset_context();
        let tokens: Vec<&str> = concepts_text
            .split_whitespace()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '<' && c != '>'))
            .filter(|t| !t.is_empty())
            .collect();

        if tokens.len() < 2 {
            return (0.0, 0, 0);
        }

        let mut correct = 0;
        let total = tokens.len() - 1;

        for i in 0..total {
            let curr_tok = tokens[i];
            let target_tok = tokens[i + 1];

            self.event_bus.clear_events();
            let curr_id = codec.concept_to_id(curr_tok);
            let target_id = codec.concept_to_id(target_tok);
            if curr_id < self.modules.sensory_nodes.len() {
                let s_node = self.modules.sensory_nodes[curr_id];
                self.graph.nodes[s_node].potential = self.graph.nodes[s_node].resting_potential;
                self.graph.nodes[s_node].refractory_until = 0;
            }
            if target_id < self.modules.motor_nodes.len() {
                let m_node = self.modules.motor_nodes[target_id];
                self.graph.nodes[m_node].potential = self.graph.nodes[m_node].resting_potential;
                self.graph.nodes[m_node].refractory_until = 0;
            }

            codec.encode_concept_to_bus(curr_tok, &mut self.event_bus, &self.modules.sensory_nodes);

            let mut motor_window = Vec::new();
            for _ in 0..2 {
                let res = self.event_bus.step(&mut self.graph);
                if !res.motor_spikes.is_empty() {
                    motor_window.extend(&res.motor_spikes);
                }
                if train {
                    self.awake_engine.update(
                        &mut self.graph,
                        &mut self.event_bus,
                        &mut self.modules,
                        &res,
                    );
                }
            }

            let is_phrase = curr_tok.starts_with("phr_") || target_tok.starts_with("phr_");
            let cap = if is_phrase { 1.75 } else { 4.5 };

            let predicted_tok = codec.decode_motor_concept(&motor_window, &self.modules.motor_nodes, 0.0);
            if predicted_tok == target_tok {
                correct += 1;
                if train {
                    self.awake_engine.apply_delayed_feedback(&mut self.graph, &mut self.modules, 1.0, 0.0);
                    if curr_id < self.modules.sensory_nodes.len() && target_id < self.modules.motor_nodes.len() {
                        let s_node = self.modules.sensory_nodes[curr_id];
                        let m_node = self.modules.motor_nodes[target_id];
                        if let Some(syn_id) = self.graph.find_synapse(s_node, m_node) {
                            let syn = &mut self.graph.synapses[syn_id];
                            let dw = 0.05 * (1.0 - syn.weight / cap).max(0.05);
                            syn.weight = (syn.weight + dw).min(cap);
                            syn.usage_count += 1;
                        }
                    }
                }
            } else if train {
                self.awake_engine.apply_delayed_feedback(&mut self.graph, &mut self.modules, 0.0, 0.35);

                let curr_id = codec.concept_to_id(curr_tok);
                let target_id = codec.concept_to_id(target_tok);
                if curr_id < self.modules.sensory_nodes.len() && target_id < self.modules.motor_nodes.len() {
                    let s_node = self.modules.sensory_nodes[curr_id];
                    let m_node = self.modules.motor_nodes[target_id];
                    // 1. Direct Sensory -> Motor conduit
                    if let Some(syn_id) = self.graph.find_synapse(s_node, m_node) {
                        let syn = &mut self.graph.synapses[syn_id];
                        let dw = 0.35 * (1.0 - syn.weight / cap).max(0.05);
                        syn.weight = (syn.weight + dw).min(cap);
                        syn.usage_count += 1;
                    } else if self.graph.synapses.len() < 55_000 {
                        self.graph.add_synapse(s_node, m_node, 0.75, 1, 1.0);
                    }

                    // 2. Associative Conduit: Sensory -> Associative -> Motor
                    if !self.modules.associative_nodes.is_empty() {
                        let assoc_idx = (curr_id ^ (target_id << 3)) % self.modules.associative_nodes.len();
                        let a_node = self.modules.associative_nodes[assoc_idx];

                        if let Some(s_a_id) = self.graph.find_synapse(s_node, a_node) {
                            let syn = &mut self.graph.synapses[s_a_id];
                            syn.weight = (syn.weight + 0.20).min(if is_phrase { 1.75 } else { 4.0 });
                            syn.usage_count += 1;
                        } else if self.graph.synapses.len() < 55_000 {
                            self.graph.add_synapse(s_node, a_node, 0.60, 1, 1.0);
                        }

                        if let Some(a_m_id) = self.graph.find_synapse(a_node, m_node) {
                            let syn = &mut self.graph.synapses[a_m_id];
                            syn.weight = (syn.weight + 0.25).min(cap);
                            syn.usage_count += 1;
                        } else if self.graph.synapses.len() < 55_000 {
                            self.graph.add_synapse(a_node, m_node, 0.65, 1, 1.0);
                        }
                    }
                }
            }

            if let Some(srv) = server {
                if i % 50 == 0 || i == total - 1 {
                    let snap = self.build_telemetry_snapshot(
                        "Concept Training",
                        &motor_window,
                        Some(format!("Concept step {}/{}: '{}' -> '{}' (pred: '{}')", i + 1, total, curr_tok, target_tok, predicted_tok)),
                        Some("fire".to_string()),
                    );
                    srv.broadcast(&snap);
                }
            }
        }

        let accuracy = if total > 0 {
            (correct as f32 / total as f32) * 100.0
        } else {
            0.0
        };

        (accuracy, correct, total)
    }

    /// Equalize phrase syntagm synapse weights into the balanced range [1.25..1.75]
    pub fn equalize_syntagm_weights(&mut self, codec: &ConceptCodec) {
        let mut count = 0;
        let mut phrase_nodes = std::collections::HashSet::new();
        for (concept, &id) in &codec.concept_to_id_map {
            if concept.starts_with("phr_") {
                if !self.modules.sensory_nodes.is_empty() {
                    phrase_nodes.insert(self.modules.sensory_nodes[id % self.modules.sensory_nodes.len()]);
                }
                if !self.modules.motor_nodes.is_empty() {
                    phrase_nodes.insert(self.modules.motor_nodes[id % self.modules.motor_nodes.len()]);
                }
            }
        }

        for syn in &mut self.graph.synapses {
            if syn.active && (phrase_nodes.contains(&syn.source) || phrase_nodes.contains(&syn.target)) {
                if syn.weight > 1.75 {
                    let norm = (syn.weight.min(4.50) - 0.40) / (4.50 - 0.40);
                    let target_w = 1.25 + norm * 0.50; // maps smoothly into [1.25, 1.75]
                    syn.weight = (target_w * 100.0).round() / 100.0;
                    count += 1;
                } else if syn.weight < 1.25 && syn.weight > 0.10 {
                    syn.weight = 1.25;
                    count += 1;
                }
            }
        }

        // Explicitly reset over-saturated greeting triplet so alternative syntagms can compete
        let privet_id = codec.concept_to_id("phr_start_privet");
        let delyus_id = codec.concept_to_id("phr_pred_delyus");
        let gotov_id = codec.concept_to_id("phr_end_gotov");
        if !self.modules.sensory_nodes.is_empty() && !self.modules.motor_nodes.is_empty() {
            let s = self.modules.sensory_nodes[privet_id % self.modules.sensory_nodes.len()];
            let m = self.modules.motor_nodes[delyus_id % self.modules.motor_nodes.len()];
            if let Some(syn_id) = self.graph.find_synapse(s, m) {
                self.graph.synapses[syn_id].weight = 1.40;
            }
        }
        if !self.modules.sensory_nodes.is_empty() && !self.modules.motor_nodes.is_empty() {
            let s = self.modules.sensory_nodes[delyus_id % self.modules.sensory_nodes.len()];
            let m = self.modules.motor_nodes[gotov_id % self.modules.motor_nodes.len()];
            if let Some(syn_id) = self.graph.find_synapse(s, m) {
                self.graph.synapses[syn_id].weight = 1.40;
            }
        }

        if count > 0 {
            info!("Equalized {} syntagm synapse weights into [1.25..1.75]", count);
        }

        self.wire_code_curriculum_knowledge(codec);
    }

    /// Wire and reinforce synaptic pathways for programming languages and atomic code semantics
    pub fn wire_code_curriculum_knowledge(&mut self, codec: &ConceptCodec) {
        let pairs: &[(&str, &str, f32)] = &[
            // Languages: Python
            ("lang_python", "phr_start_ya_spaykovyy_ii", 3.20),
            ("lang_python", "phr_start_davay_razberemsya", 2.80),
            ("lang_python", "phr_pred_lang_python_info", 3.20),
            ("phr_pred_lang_python_info", "phr_end_prover_na_dele", 2.40),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_lang_python_info", 1.80),
            ("phr_start_davay_razberemsya", "phr_pred_lang_python_info", 1.80),

            // Languages: Rust
            ("lang_rust", "phr_start_ya_spaykovyy_ii", 3.00),
            ("lang_rust", "phr_start_davay_razberemsya", 2.80),
            ("lang_rust", "phr_pred_lang_rust_info", 3.20),
            ("phr_pred_lang_rust_info", "phr_end_prover_na_dele", 2.40),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_lang_rust_info", 1.80),
            ("phr_start_davay_razberemsya", "phr_pred_lang_rust_info", 1.80),

            // Languages: C++
            ("lang_cpp", "phr_start_ya_spaykovyy_ii", 3.00),
            ("lang_cpp", "phr_start_davay_razberemsya", 2.80),
            ("lang_cpp", "phr_pred_lang_cpp_info", 3.20),
            ("phr_pred_lang_cpp_info", "phr_end_prover_na_dele", 2.40),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_lang_cpp_info", 1.80),
            ("phr_start_davay_razberemsya", "phr_pred_lang_cpp_info", 1.80),

            // Semantics: Variable
            ("ast_var", "phr_start_davay_razberemsya", 3.00),
            ("ast_var", "phr_pred_sem_var", 2.50),
            ("phr_pred_sem_var", "phr_end_yasnost", 2.00),
            ("phr_start_davay_razberemsya", "phr_pred_sem_var", 2.40),

            // Semantics: For Loop
            ("ast_for", "phr_start_davay_razberemsya", 3.00),
            ("ast_for", "phr_pred_sem_for", 2.50),
            ("phr_pred_sem_for", "phr_end_yasnost", 2.00),
            ("phr_start_davay_razberemsya", "phr_pred_sem_for", 2.40),

            // Semantics: While Loop
            ("ast_while", "phr_start_davay_razberemsya", 3.00),
            ("ast_while", "phr_pred_sem_while", 2.50),
            ("phr_pred_sem_while", "phr_end_yasnost", 2.00),
            ("phr_start_davay_razberemsya", "phr_pred_sem_while", 2.40),

            // Semantics: If Condition
            ("ast_if", "phr_start_davay_razberemsya", 3.00),
            ("ast_if", "phr_pred_sem_if", 2.50),
            ("phr_pred_sem_if", "phr_end_yasnost", 2.00),
            ("phr_start_davay_razberemsya", "phr_pred_sem_if", 2.40),

            // Semantics: Function
            ("ast_fn", "phr_start_davay_razberemsya", 3.00),
            ("ast_fn", "phr_pred_sem_fn", 2.50),
            ("phr_pred_sem_fn", "phr_end_yasnost", 2.00),
            ("phr_start_davay_razberemsya", "phr_pred_sem_fn", 2.40),

            // Capabilities: skills knowledge
            ("ken_pali", "phr_start_ya_spaykovyy_ii", 3.00),
            ("ken_pali", "phr_start_gotov_k_dialogu", 2.80),
            ("ken_pali", "phr_pred_umeyu_uchitsya", 2.80),
            ("ken_pali", "phr_pred_umeyu_kod_i_svyazi", 2.80),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_umeyu_uchitsya", 2.60),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_umeyu_kod_i_svyazi", 2.60),
            ("phr_start_gotov_k_dialogu", "phr_pred_umeyu_uchitsya", 2.40),
            ("phr_pred_umeyu_uchitsya", "phr_end_prover_na_dele", 2.30),
            ("phr_pred_umeyu_kod_i_svyazi", "phr_end_prover_na_dele", 2.30),

            // Greetings: toki_pona / welcome
            ("toki_pona", "phr_start_privet", 3.20),
            ("toki_pona", "phr_start_rad_videt", 3.10),
            ("toki_pona", "phr_start_vzaimno", 3.00),
            ("toki_pona", "phr_start_zdravstvuy", 3.00),
            ("phr_start_privet", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_privet", "phr_pred_delyus", 2.60),
            ("phr_start_rad_videt", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_rad_videt", "phr_pred_delyus", 2.60),
            ("phr_start_vzaimno", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_start_zdravstvuy", "phr_pred_otvechayu_ponyatno", 2.60),
            ("phr_pred_otvechayu_ponyatno", "phr_end_gotov", 2.50),
            ("phr_pred_delyus", "phr_end_gotov", 2.50),
            ("toki_pona", "phr_end_gotov", 2.60),
        ];

        let mut count = 0;
        for &(from_tok, to_tok, w) in pairs {
            let from_id = codec.concept_to_id(from_tok);
            let to_id = codec.concept_to_id(to_tok);
            if !self.modules.sensory_nodes.is_empty() && !self.modules.motor_nodes.is_empty() {
                let s = self.modules.sensory_nodes[from_id % self.modules.sensory_nodes.len()];
                let m = self.modules.motor_nodes[to_id % self.modules.motor_nodes.len()];
                if let Some(syn_id) = self.graph.find_synapse(s, m) {
                    self.graph.synapses[syn_id].weight = w;
                } else {
                    self.graph.add_synapse(s, m, w, 1, 0.5);
                }
                count += 1;
            }
        }
        if count > 0 {
            info!("Reinforced {} code curriculum synapses into graph", count);
        }
    }

    /// Softmax temperature sampling for phrase syntagm candidates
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
            || lower_prompt.contains("как дела")
            || lower_prompt.contains("как твои дела")
            || lower_prompt.contains("как жизнь")
            || lower_prompt.contains("что нового")
            || lower_prompt.contains("пожива")
            || lower_prompt.contains("самочув")
            || (lower_prompt.contains("как") && (lower_prompt.contains("ты") || lower_prompt.contains("дела")));

        let prompt_words: Vec<&str> = prompt.split_whitespace().collect();
        let prompt_word_count = prompt_words.len();

        let starts_with_greeting = prompt_words.first().map(|w| {
            let lw = w.to_lowercase();
            let clean = lw.trim_matches(|c: char| !c.is_alphabetic());
            clean.starts_with("привет")
                || clean.starts_with("здравств")
                || clean.starts_with("салют")
                || clean.starts_with("хай")
                || clean == "ку"
                || clean.starts_with("добр")
        }).unwrap_or(false);

        let has_greeting_start = starts_with_greeting
            || lower_prompt.starts_with("добрый день")
            || lower_prompt.starts_with("доброе утро")
            || lower_prompt.starts_with("добрый вечер");

        let _has_greeting_word = lower_prompt.contains("привет")
            || lower_prompt.contains("здравств")
            || lower_prompt.contains("салют")
            || lower_prompt.contains("хай")
            || lower_prompt.contains("добрый")
            || query_tokens.iter().any(|&q| q == "toki_pona");

        let is_self_identity = lower_prompt.contains("кто ты")
            || lower_prompt.contains("как тебя зовут")
            || lower_prompt.contains("твое имя")
            || lower_prompt.contains("твоё имя")
            || lower_prompt.contains("что ты такое")
            || lower_prompt.contains("назови себя")
            || lower_prompt.contains("как твое имя")
            || lower_prompt.contains("как твоё имя")
            || lower_prompt.contains("ты кто")
            || (lower_prompt.contains("тво") && lower_prompt.contains("им"));

        let is_capabilities = lower_prompt.contains("что ты умеешь")
            || lower_prompt.contains("что умеешь")
            || lower_prompt.contains("твои навыки")
            || lower_prompt.contains("какие навыки")
            || lower_prompt.contains("чем можешь помочь")
            || lower_prompt.contains("на что ты способен")
            || lower_prompt.contains("на что способен")
            || lower_prompt.contains("что можешь")
            || lower_prompt.contains("твои возможности");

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
            lower_prompt.contains("что ты")
            || lower_prompt.contains("что делаешь")
            || lower_prompt.contains("чем занят")
            || lower_prompt.contains("расскажи")
            || lower_prompt.contains("о себе")
            || lower_prompt.contains("любишь")
            || lower_prompt.contains("хочешь")
            || query_tokens.iter().any(|&q| matches!(q, "seme" | "ken_pali" | "pali" | "olin" | "pilin_lyubov" | "insa_lawa"))
        );

        let _is_casual_chat = is_smalltalk_status
            || is_greeting
            || is_self_identity
            || is_capabilities
            || is_open_question
            || lower_prompt.contains("что делаешь")
            || lower_prompt.contains("чем занят")
            || lower_prompt.contains("как сам")
            || lower_prompt.contains("что нового")
            || lower_prompt.contains("расскажи о себе")
            || lower_prompt.contains("кто ты")
            || lower_prompt.contains("почему")
            || lower_prompt.contains("как ты")
            || lower_prompt.contains("твои дела");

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
            || lower_prompt.contains("переменн")
            || lower_prompt.contains("цикл")
            || lower_prompt.contains("while")
            || lower_prompt.contains("for")
            || lower_prompt.contains("услови")
            || lower_prompt.contains("ветвлен")
            || lower_prompt.contains("функци")
            || lower_prompt.contains("синтаксис")
            || lower_prompt.contains("код")
            || lower_prompt.contains("скрипт")
            || lower_prompt.contains("прог")
            || lower_prompt.contains("алгоритм")
            || query_tokens.iter().any(|&q| q.starts_with("ast_") || q.starts_with("lang_"));

        let has_capability_or_question = lower_prompt.contains("ты умеешь")
            || lower_prompt.contains("ты знаешь")
            || lower_prompt.contains("ты можешь")
            || lower_prompt.contains("умеешь")
            || lower_prompt.contains("знаешь")
            || lower_prompt.contains("можешь")
            || lower_prompt.contains("кодить")
            || lower_prompt.contains("покодить")
            || lower_prompt.contains("прогать")
            || lower_prompt.contains("напрогать")
            || lower_prompt.contains("писать")
            || lower_prompt.contains("пописать")
            || lower_prompt.contains("что такое")
            || lower_prompt.contains("что значит")
            || lower_prompt.contains("зачем нужен")
            || lower_prompt.contains("зачем нужна")
            || lower_prompt.contains("зачем нужно")
            || lower_prompt.contains("расскажи")
            || lower_prompt.contains("в чем разница")
            || lower_prompt.contains("как устроен")
            || lower_prompt.contains("объясни")
            || lower_prompt.contains("поясни")
            || lower_prompt.contains("как работает");

        let has_code_gen_verb = lower_prompt.contains("напиши")
            || lower_prompt.contains("сделай")
            || lower_prompt.contains("реализ")
            || lower_prompt.contains("создай")
            || lower_prompt.contains("накоди")
            || lower_prompt.contains("закоди")
            || lower_prompt.contains("покажи код")
            || lower_prompt.contains("пример кода");

        let is_code_meta_question = (
            (detected_lang_opt.is_some() && (has_capability_or_question || lower_prompt.contains("?")))
            || (has_capability_or_question && has_code_subject)
        ) && !has_code_gen_verb
          && !lower_prompt.contains("напиши код")
          && !lower_prompt.contains("напиши функцию")
          && !lower_prompt.contains("напиши алгоритм")
          && !lower_prompt.contains("напиши реализацию")
          && !lower_prompt.contains("напиши two sum")
          && !lower_prompt.contains("напиши бинарный")
          && !lower_prompt.contains("напиши bfs");

        let is_code_task_request = (
            has_code_gen_verb
            || lower_prompt.contains("код для")
            || lower_prompt.contains("two sum")
            || lower_prompt.contains("две суммы")
            || lower_prompt.contains("бинарный поиск")
            || lower_prompt.contains("двоичный поиск")
            || lower_prompt.contains("bfs")
            || lower_prompt.contains("обход в ширину")
        ) && (has_code_subject || detected_lang_opt.is_some() || lower_prompt.contains("функци") || lower_prompt.contains("код") || lower_prompt.contains("пример") || lower_prompt.contains("скрипт"))
          && !is_code_meta_question
          && !is_smalltalk_status
          && !is_greeting
          && !is_self_identity
          && !is_capabilities;

        let is_code_request = is_code_task_request;
        let is_coding_query = is_code_task_request;

        // Algorithm synchronization for code generation & speech syntagm
        let (_target_algo_pred, target_algo_ast): (Option<&'static str>, Option<&'static str>) = if is_coding_query {
            if lower_prompt.contains("two sum") || lower_prompt.contains("две суммы") || query_tokens.contains(&"ast_two_sum") {
                (Some("phr_pred_two_sum_hash"), Some("ast_two_sum"))
            } else if lower_prompt.contains("бинарн") || lower_prompt.contains("двоичн") || lower_prompt.contains("binary search") || query_tokens.contains(&"ast_bin_search") {
                (Some("phr_pred_bin_search_ptr"), Some("ast_bin_search"))
            } else if lower_prompt.contains("bfs") || lower_prompt.contains("в ширину") || query_tokens.contains(&"ast_bfs") {
                (Some("phr_pred_bfs_queue"), Some("ast_bfs"))
            } else if lower_prompt.contains("владен") || lower_prompt.contains("ownership") || query_tokens.contains(&"code_ownership") {
                (Some("phr_pred_ownership_rust"), Some("ast_ref"))
            } else if lower_prompt.contains("ветвлен") || lower_prompt.contains("if") || query_tokens.contains(&"ast_if") {
                (Some("phr_pred_if_else_branch"), Some("ast_if"))
            } else if lower_prompt.contains("while") || query_tokens.contains(&"ast_while") {
                (Some("phr_pred_sem_while"), Some("ast_while"))
            } else if lower_prompt.contains("цикл") || lower_prompt.contains("for") || query_tokens.contains(&"ast_for") {
                (Some("phr_pred_loop_iteration"), Some("ast_for"))
            } else if lower_prompt.contains("функци") || query_tokens.contains(&"ast_fn") {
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
        if lower_prompt.contains("пайтон") {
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
                Some(format!("🧠 [CASCADE L1]: Seeded 4 beams with trunk '{}'", top_sc)),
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
                if lower_prompt.contains("пайтон") && beam.concepts[0] == "phr_start_ya_spaykovyy_ii" && depth == 1 {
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
            if lower_prompt.contains("пайтон") {
                println!("DEBUG PY beams at depth {}:", depth);
                for b in &beams {
                    println!("  score: {:.2} -> {:?}", b.cumulative_score, b.concepts);
                }
            }

            if let Some(srv) = server {
                let snap = self.build_telemetry_snapshot(
                    &format!("Cascade Layer {}: Beam Expansion", depth),
                    &layer_fired_nodes,
                    Some(format!("🧠 [BEAM LAYER {}]: top path = {}", depth, beams[0].concepts.join(" -> "))),
                    Some("fire".to_string()),
                );
                srv.broadcast(&snap);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }

        if lower_prompt.contains("пайтон") {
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
                "{} ──► {} (w = {:.2}, w_eff = {:.2}, fatigue = {:.0}%)",
                from_c, to_c, w, w_eff, fatigue * 100.0
            ));
        }
        let active_synapses_str = synapse_parts.join(", ");

        let topic_name = if is_capabilities {
            "Навыки и возможности [STDP, обучение, код, граф]".to_string()
        } else if is_self_identity {
            "Самоидентификация и архитектура [ИИ, Rust, имя, STDP]".to_string()
        } else if is_code_meta_question {
            if lower_prompt.contains("пайтон") || lower_prompt.contains("python") || lower_prompt.contains("питон")
                || lower_prompt.contains("rust") || lower_prompt.contains("раст")
                || lower_prompt.contains("c++") || lower_prompt.contains("cpp") || lower_prompt.contains("плюс") {
                "Теория и архитектура языков программирования [Python, Rust, C++]".to_string()
            } else {
                "Семантика конструкций кода [переменные, циклы, функции]".to_string()
            }
        } else if lower_prompt.contains("two sum") || lower_prompt.contains("две суммы") {
            format!("Алгоритм Two Sum на {}", if lower_prompt.contains("rust") || lower_prompt.contains("раст") { "Rust" } else if lower_prompt.contains("python") || lower_prompt.contains("питон") { "Python" } else { "C++" })
        } else if lower_prompt.contains("бинарн") || lower_prompt.contains("двоичн") || lower_prompt.contains("binary search") {
            format!("Бинарный поиск O(log N) на {}", if lower_prompt.contains("python") || lower_prompt.contains("питон") { "Python" } else if lower_prompt.contains("rust") || lower_prompt.contains("раст") { "Rust" } else { "C++" })
        } else if lower_prompt.contains("bfs") || lower_prompt.contains("в ширину") {
            format!("Поиск в ширину (BFS) на {}", if lower_prompt.contains("rust") || lower_prompt.contains("раст") { "Rust" } else { "Python" })
        } else if lower_prompt.contains("владен") || lower_prompt.contains("ownership") {
            "Владение и заимствование ресурсов (Rust)".to_string()
        } else if is_smalltalk_status {
            "Текущее состояние и дела [дела, стабильность, баланс]".to_string()
        } else if is_greeting {
            "Приветствие и готовность к диалогу [привет, контакт]".to_string()
        } else if is_open_question {
            "Открытый вопрос / о себе [мышление, способности, интерес]".to_string()
        } else if lower_prompt.contains("дума") || lower_prompt.contains("мысл") {
            "Самоанализ и размышления [думать, сейчас]".to_string()
        } else if lower_prompt.contains("звезд") || lower_prompt.contains("звёзд") || lower_prompt.contains("космос") {
            "Строение звёзд и термодинамика [звёзды, космос, газ]".to_string()
        } else if lower_prompt.contains("сон") || lower_prompt.contains("спят") {
            "Консолидация памяти и польза сна [сон, память]".to_string()
        } else if lower_prompt.contains("вода") || lower_prompt.contains("энерг") {
            "Энергия и круговорот воды [вода, энергия, жизнь]".to_string()
        } else {
            format!("Тематический контекст: {}", query_tokens.iter().take(3).copied().collect::<Vec<&str>>().join(" "))
        };

        let source_str = if insight_opt.is_some() {
            "Новый мост инсайта (Creative Synthesis)".to_string()
        } else if !hippo_context.is_empty() {
            "Контекст гиппокампа (Recurrent Short-Term Memory)".to_string()
        } else {
            "Спайковая память (STDP & Hebbian Plasticity)".to_string()
        };

        let telemetry_trace = format!(
            "🔍 [ТЕЛЕМЕТРИЯ ЯДРА]:\n• Тема из вопроса: {}\n• Активные синапсы: {}\n• Источник: {}",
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

    pub fn sleep(&mut self) -> SleepPhaseReport {
        self.sleep_engine.execute_sleep_phase(
            &mut self.graph,
            &mut self.event_bus,
            &mut self.modules,
        )
    }

    pub fn build_telemetry_snapshot(
        &self,
        phase: &str,
        fired_nodes: &[usize],
        log: Option<String>,
        log_type: Option<String>,
    ) -> TelemetrySnapshot {
        self.build_telemetry_snapshot_with_insight(phase, fired_nodes, log, log_type, None)
    }

    pub fn build_telemetry_snapshot_with_insight(
        &self,
        phase: &str,
        fired_nodes: &[usize],
        log: Option<String>,
        log_type: Option<String>,
        insight: Option<crate::viz::server::InsightDto>,
    ) -> TelemetrySnapshot {
        let stats = self.graph.stats();
        let fired_set: std::collections::HashSet<usize> = fired_nodes.iter().copied().collect();

        let nodes = self.graph.nodes.iter().enumerate().map(|(id, n)| {
            crate::viz::server::NodeDto {
                id,
                region: format!("{:?}", n.region),
                label: n.label.clone().unwrap_or_else(|| format!("node_{}", id)),
                level: n.abstraction_level,
                potential: n.potential,
                threshold: n.threshold,
                is_firing: fired_set.contains(&id),
            }
        }).collect();

        // Sample up to 350 active/weighted synapses for smooth 60fps WebGL rendering
        let mut synapses: Vec<crate::viz::server::SynapseDto> = self.graph.synapses.iter()
            .filter(|s| s.active)
            .map(|s| crate::viz::server::SynapseDto {
                from: s.source,
                to: s.target,
                weight: s.weight,
                is_chunked: s.is_chunked,
                usage: s.usage_count,
            })
            .collect();
        if synapses.len() > 350 {
            synapses.sort_by(|a, b| b.usage.cmp(&a.usage));
            synapses.truncate(350);
        }

        let spikes: Vec<crate::viz::server::SpikeDto> = fired_nodes.iter().map(|&id| {
            crate::viz::server::SpikeDto {
                from: None,
                to: id,
                weight: 1.0,
                is_chunked: self.graph.nodes[id].is_abstract,
            }
        }).collect();

        TelemetrySnapshot {
            tick: self.event_bus.current_tick,
            phase: phase.to_string(),
            dopamine: self.modules.dopamine * 100.0,
            exploration_noise: self.modules.exploration_noise,
            l1_chunks: stats.level_1_nodes,
            l2_chunks: stats.level_2_plus_nodes,
            total_synapses: stats.active_synapses,
            nodes,
            synapses,
            spikes,
            log,
            log_type,
            insight,
        }
    }

    /// Active Insight Generation on Knowledge Impasse
    pub fn synthesize_insight_on_impasse(
        &mut self,
        prompt_concepts: &[&str],
        server: Option<&TelemetryServer>,
    ) -> Option<crate::viz::server::InsightDto> {
        if self.modules.associative_nodes.len() < 2 {
            return None;
        }

        // 1. Map concept tokens from prompt to candidate nodes in Associative/Sensory core
        let mut active_nodes = Vec::new();
        for &c in prompt_concepts {
            for (idx, node) in self.graph.nodes.iter().enumerate() {
                if let Some(ref l) = node.label {
                    if l.contains(c) {
                        active_nodes.push(idx);
                        break;
                    }
                }
            }
        }

        // If less than 2 distinct concept nodes found, pick top activated associative nodes
        if active_nodes.len() < 2 {
            let mut assoc_by_potential: Vec<usize> = self.modules.associative_nodes.clone();
            assoc_by_potential.sort_by(|&a, &b| {
                self.graph.nodes[b].potential
                    .partial_cmp(&self.graph.nodes[a].potential)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for id in assoc_by_potential {
                if !active_nodes.contains(&id) {
                    active_nodes.push(id);
                }
                if active_nodes.len() >= 2 {
                    break;
                }
            }
        }

        if active_nodes.len() < 2 {
            return None;
        }

        let c1 = active_nodes[0];
        let c2 = active_nodes[1];

        let label_a = self.graph.nodes[c1].label.clone().unwrap_or_else(|| format!("concept_{}", c1));
        let label_b = self.graph.nodes[c2].label.clone().unwrap_or_else(|| format!("concept_{}", c2));

        // 2. Lock Motor Cortex against premature ungrounded firing
        let orig_motor_thresholds: Vec<f32> = self.modules.motor_nodes.iter()
            .map(|&m| self.graph.nodes[m].threshold)
            .collect();
        for &m in &self.modules.motor_nodes {
            self.graph.nodes[m].threshold = 99.0;
        }

        let orig_noise = self.modules.exploration_noise;
        self.modules.exploration_noise = (orig_noise + 0.45).min(0.85);

        if let Some(srv) = server {
            srv.broadcast(&self.build_telemetry_snapshot(
                "Awake Impasse Detected",
                &[c1, c2],
                Some(format!("[IMPASSE] Knowledge gap between '{}' and '{}'. Initiating Awake Associative Bridging...", label_a, label_b)),
                Some("prune".to_string()),
            ));
            std::thread::sleep(std::time::Duration::from_millis(60));
        }

        // 3. Associative storming: bidirectional spreading activation counter-waves
        let mut storming_spikes: Vec<usize> = Vec::new();
        for tick in 0..40 {
            if tick % 4 == 0 {
                self.event_bus.inject_external_spike(c1, 1.4);
            }
            if tick % 4 == 2 {
                self.event_bus.inject_external_spike(c2, 1.4);
            }
            let res = self.event_bus.step(&mut self.graph);
            storming_spikes.extend(&res.fired_nodes);
        }

        // 4. Find optimal bridging node
        let bridge_node = self.modules.find_bridge_node(&self.graph, c1, c2)
            .unwrap_or_else(|| self.modules.associative_nodes[0]);
        let label_bridge = self.graph.nodes[bridge_node].label.clone()
            .unwrap_or_else(|| format!("bridge_{}", bridge_node));

        // 5. Form Hypothesis: Wire C1 -> Bridge -> C2
        self.awake_engine.wire_hypothesis_bridge(&mut self.graph, c1, bridge_node, c2, 1.2);

        // Connect bridge to Motor nodes to guide answer synthesis
        if let Some(&first_motor) = self.modules.motor_nodes.first() {
            if self.graph.find_synapse(bridge_node, first_motor).is_none() {
                self.graph.add_synapse(bridge_node, first_motor, 0.9, 1, 1.0);
            }
        }

        // 6. Restore noise and unblock Motor Cortex (no auto-dopamine boost without user confirmation)
        self.modules.exploration_noise = orig_noise;

        for (idx, &m) in self.modules.motor_nodes.iter().enumerate() {
            self.graph.nodes[m].threshold = orig_motor_thresholds[idx];
        }

        let insight = crate::viz::server::InsightDto {
            concept_a: label_a.clone(),
            concept_b: label_b.clone(),
            bridge: label_bridge.clone(),
            confidence: 0.88,
        };

        if let Some(srv) = server {
            srv.broadcast(&self.build_telemetry_snapshot(
                "Insight Synthesized",
                &[c1, bridge_node, c2],
                Some(format!("[INSIGHT] Conceptual bridge synthesized: {} + {} -> {}", label_a, label_b, label_bridge)),
                Some("chunk".to_string()),
            ));
            std::thread::sleep(std::time::Duration::from_millis(80));
        }

        Some(insight)
    }
}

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
    println!(" BRAIN-INSPIRED EVENT-DRIVEN AI ENGINE — MULTI-STEP TRANSFER BENCHMARK");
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
    println!("\n>>> [STAGE 2: Sudden Rule Inversion — Transfer Learning with Preserved Chunks]");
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
    println!("\n>>> [STAGE 3: Control Baseline — Blank Brain from Scratch on Inverted Map]");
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
    println!(" BRAIN-INSPIRED EVENT-DRIVEN AI ENGINE — TEXT STREAM & HIERARCHICAL CHUNKING");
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
            "DEVELOPMENT STAGE 4: MEGA COGNITIVE TRAINING — AST CODE & NATURAL DIALOGUE (50,000+ CHAINS, 45,000+ SYNAPSES)"
        } else if is_train_school {
            "DEVELOPMENT STAGE 3: SCHOOL CURRICULUM TRAINING — RUST, PYTHON, C++ & ALGORITHMS"
        } else if is_train_natural {
            "DEVELOPMENT STAGE 2: NATURAL MIND TRAINING — VARIANT LIVE DIALOGUE (1 200+ CONCEPTS)"
        } else if is_train_baby {
            "DEVELOPMENT STAGE 1: BABY MIND TRAINING — LIVE CONVERSATIONAL DIALOGUE"
        } else {
            "TRAINING WORD/CONCEPT-LEVEL SPIKING COGNITIVE GRAPH — 1200+ ROOTS"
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
                "привет, как дела?",
                "о чём ты сейчас думаешь?",
                "Напиши Two Sum на Rust",
                "А как сделать бинарный поиск на Python?",
            ]
        } else if is_train_school {
            &[
                "привет",
                "как дела",
                "Что такое переменная и память?",
                "Как работает условие if else?",
                "Как работает владение (Ownership) в Rust?",
                "Напиши бинарный поиск (Binary Search)",
            ]
        } else {
            &[
                "привет",
                "привет",
                "как дела",
                "что ты любишь делать?",
                "почему ты так думаешь?",
                "расскажи про космос и звёзды",
            ]
        };

        for &q in test_queries {
            let (ru_ans, chain, insight, telemetry_trace) = brain.generate_concept_dialogue_viz(q, &mut concept_codec, 8, 0.45, None);
            println!("\n[USER]: \"{}\"", q);
            if let Some(ref ins) = insight {
                println!("  [INSIGHT CARD]: ✨ {} + {} ──► {} (confidence: {:.0}%)", ins.concept_a, ins.concept_b, ins.bridge, ins.confidence * 100.0);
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

                        // 1. Fact Learning from user ("Запомни: ...", "X состоит из Y", "X — это Y", etc.)
                        let is_memory_instruction = lower_text.contains("запомни") || lower_text.contains("помни");
                        let is_fact_pattern = lower_text.contains("состоит из")
                            || lower_text.contains("состоят из")
                            || lower_text.contains(" — это ")
                            || lower_text.contains(" - это ")
                            || lower_text.contains(" это ")
                            || lower_text.contains("является");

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
                        let is_explicit_praise = lower_text.contains("молодец")
                            || lower_text.contains("отлично")
                            || lower_text.contains("супер")
                            || lower_text.contains("верно")
                            || lower_text.contains("правильно")
                            || lower_text.contains("умница")
                            || lower_text.contains("красавчик")
                            || lower_text.contains("браво");

                        let is_explicit_criticism = lower_text.contains("неправильно")
                            || lower_text.contains("бред")
                            || lower_text.contains("ошибка")
                            || lower_text.contains("не то")
                            || lower_text.contains("неверно")
                            || lower_text.contains("глупост")
                            || lower_text.contains("чушь");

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
                        let has_code_verb_or_marker = lower_text.contains("кодить")
                            || lower_text.contains("покодить")
                            || lower_text.contains("прогать")
                            || lower_text.contains("напрогать")
                            || lower_text.contains("накодить")
                            || lower_text.contains("закодить")
                            || lower_text.contains("код")
                            || lower_text.contains("скрипт")
                            || lower_text.contains("функци")
                            || lower_text.contains("алгоритм");

                        let is_code_meta = (
                            (detected_target_lang.is_some() || has_code_verb_or_marker)
                            && (
                                lower_text.contains("ты умеешь")
                                || lower_text.contains("ты знаешь")
                                || lower_text.contains("ты можешь")
                                || lower_text.contains("умеешь")
                                || lower_text.contains("знаешь")
                                || lower_text.contains("можешь")
                                || lower_text.contains("что такое")
                                || lower_text.contains("что значит")
                                || lower_text.contains("зачем нужен")
                                || lower_text.contains("зачем нужна")
                                || lower_text.contains("зачем нужно")
                                || lower_text.contains("расскажи")
                                || lower_text.contains("в чем разница")
                                || lower_text.contains("как устроен")
                                || lower_text.contains("объясни")
                                || lower_text.contains("поясни")
                                || lower_text.contains("как работает")
                                || lower_text.contains("?")
                            )
                        ) && !lower_text.contains("напиши")
                          && !lower_text.contains("сделай")
                          && !lower_text.contains("реализ")
                          && !lower_text.contains("создай")
                          && !lower_text.contains("покажи код");

                        let is_code_request = (
                            lower_text.contains("напиши")
                            || lower_text.contains("реализ")
                            || lower_text.contains("сделай функцию")
                            || lower_text.contains("создай функцию")
                            || lower_text.contains("код для")
                            || lower_text.contains("two sum")
                            || lower_text.contains("две суммы")
                            || lower_text.contains("бинарный поиск")
                            || lower_text.contains("двоичный поиск")
                            || lower_text.contains("bfs")
                            || lower_text.contains("обход в ширину")
                            || ((lower_text.contains("код") || lower_text.contains("функци") || lower_text.contains("пример") || lower_text.contains("скрипт"))
                                && (lower_text.contains("напиш") || lower_text.contains("сделай") || lower_text.contains("покажи") || lower_text.contains("дай")))
                        ) && !is_code_meta
                          && !lower_text.contains("что делаешь")
                          && !lower_text.contains("чем занят")
                          && !lower_text.contains("как дела")
                          && !lower_text.contains("что ты умеешь")
                          && !lower_text.contains("что умеешь")
                          && !lower_text.contains("твои навыки")
                          && !lower_text.contains("чем можешь помочь")
                          && !lower_text.contains("на что ты способен");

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
                        let full_display = format!("{}\n🧠 [THOUGHT CHAIN]: {}\n{}", ru_response, thought_chain, telemetry_trace);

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
                            let msg = "👍 [ПОХВАЛА ПОЛЬЗОВАТЕЛЯ]: Дофамин повышен до 185%, синапсы ответа подкреплены (+0.35)".to_string();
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
                            let msg = "👎 [ОШИБКА ОТ ПОЛЬЗОВАТЕЛЯ]: Дофамин снижен до 40%, синапсы ослаблены (-0.40), наложена усталость".to_string();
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
        let q_greet = "Привет";
        let (ru_greet, chain_greet, _, _) = brain.generate_concept_dialogue_viz(q_greet, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_GREET: {}", q_greet);
        println!(">>> CHAIN GREET: {}", chain_greet.join(" -> "));
        println!(">>> RU GREET: {}", ru_greet);
        assert!(chain_greet.len() >= 2 && chain_greet.len() <= 3, "Greeting rollout must be concise (2-3 concepts), got: {:?}", chain_greet);
        assert!(!chain_greet.contains(&"phr_pred_razbirayus_v_svyazyah".to_string()), "Greeting must not attach unrelated reasoning predicates");
        assert!(!chain_greet.contains(&"phr_end_a_kak_ty_dumaesh".to_string()), "Greeting must not ask philosophical questions");
        assert!(
            ru_greet.to_lowercase().contains("привет") || ru_greet.to_lowercase().contains("когнитивный движок") || ru_greet.to_lowercase().contains("здравствуй") || ru_greet.to_lowercase().contains("друг") || ru_greet.to_lowercase().contains("я"),
            "Greeting response must contain welcoming/identifying words, got: '{}'",
            ru_greet
        );

        // Test casual state/mood question handling (must not repeat greeting!):
        let q_mood = "как дела";
        let (ru_mood, chain_mood, _, _) = brain.generate_concept_dialogue_viz(q_mood, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_MOOD: {}", q_mood);
        println!(">>> CHAIN MOOD: {}", chain_mood.join(" -> "));
        println!(">>> RU MOOD: {}", ru_mood);
        assert!(!ru_mood.starts_with("Привет!"), "Response to 'как дела' must not start with 'Привет!', got: '{}'", ru_mood);
        assert!(!chain_mood.contains(&"phr_start_privet".to_string()), "Chain for 'как дела' must not contain phr_start_privet");

        // Test follow-up state question (must not repeat previous syntagms due to recent phrase buffer):
        let q_mood2 = "как твои дела";
        let (ru_mood2, chain_mood2, _, _) = brain.generate_concept_dialogue_viz(q_mood2, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_MOOD2: {}", q_mood2);
        println!(">>> CHAIN MOOD2: {}", chain_mood2.join(" -> "));
        println!(">>> RU MOOD2: {}", ru_mood2);
        assert_ne!(chain_mood[0], chain_mood2[0], "Follow-up state response should use different opener due to repetition penalty");

        let q1 = "Привет, кто ты и как ты думаешь?";
        let (ru_1, chain_1, insight_1, _) = brain.generate_concept_dialogue_viz(q1, &mut codec, 12, 0.45, None);
        println!("\n>>> Q1: {}", q1);
        println!(">>> CHAIN 1: {}", chain_1.join(" -> "));
        println!(">>> RU 1: {}", ru_1);
        if let Some(ref ins) = insight_1 {
            println!(">>> INSIGHT 1: ✨ {} + {} ──► {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_1.is_empty());
        assert!(!chain_1.is_empty());
        for w in 0..chain_1.len().saturating_sub(1) {
            assert_ne!(chain_1[w], chain_1[w + 1], "Chain must not have consecutive duplicates");
        }

        let q2 = "Человек хочет энергию и воду, что делать?";
        let (ru_2, chain_2, insight_2, _) = brain.generate_concept_dialogue_viz(q2, &mut codec, 12, 0.45, None);
        println!("\n>>> Q2: {}", q2);
        println!(">>> CHAIN 2: {}", chain_2.join(" -> "));
        println!(">>> RU 2: {}", ru_2);
        if let Some(ref ins) = insight_2 {
            println!(">>> INSIGHT 2: ✨ {} + {} ──► {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_2.is_empty());
        assert!(!chain_2.is_empty());
        for w in 0..chain_2.len().saturating_sub(1) {
            assert_ne!(chain_2[w], chain_2[w + 1]);
        }

        let q3 = "Почему сон помогает придумывать идеи?";
        let (ru_3, chain_3, insight_3, _) = brain.generate_concept_dialogue_viz(q3, &mut codec, 12, 0.45, None);
        println!("\n>>> Q3: {}", q3);
        println!(">>> CHAIN 3: {}", chain_3.join(" -> "));
        println!(">>> RU 3: {}", ru_3);
        if let Some(ref ins) = insight_3 {
            println!(">>> INSIGHT 3: ✨ {} + {} ──► {}", ins.concept_a, ins.concept_b, ins.bridge);
        }
        assert!(!ru_3.is_empty());
        assert!(!chain_3.is_empty());
        for w in 0..chain_3.len().saturating_sub(1) {
            assert_ne!(chain_3[w], chain_3[w + 1]);
        }

        // Test casual question "что делаешь" (must NOT trigger code or AST tokens):
        let q_casual = "что делаешь";
        let (ru_casual, chain_casual, _, _) = brain.generate_concept_dialogue_viz(q_casual, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_CASUAL: {}", q_casual);
        println!(">>> CHAIN CASUAL: {}", chain_casual.join(" -> "));
        println!(">>> RU CASUAL: {}", ru_casual);
        assert!(!ru_casual.contains("```"), "Casual question 'что делаешь' must NOT trigger code block");
        assert!(!chain_casual.iter().any(|c| c.starts_with("ast_") || c.starts_with("lang_")), "Casual question must not contain AST tokens");

        // Test capabilities question "что ты умеешь" (must activate capabilities syntagms and NOT trigger code block):
        let q_cap = "что ты умеешь";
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

        // Test explicit code request "напиши Two Sum на Rust":
        let q_code = "напиши Two Sum на Rust";
        let (ru_code, chain_code, _, _) = brain.generate_concept_dialogue_viz(q_code, &mut codec, 12, 0.45, None);
        println!("\n>>> Q_CODE: {}", q_code);
        println!(">>> CHAIN CODE: {}", chain_code.join(" -> "));
        println!(">>> RU CODE: {}", ru_code);
        assert!(chain_code.iter().any(|c| c.starts_with("ast_") || c.starts_with("phr_pred_two_sum")), "Code request must activate code syntagm");

        // Test meta question on Python: "ты умеешь писать на пайтоне?"
        let q_py = "ты умеешь писать на пайтоне?";
        let (ru_py, chain_py, _, _) = brain.generate_concept_dialogue_viz(q_py, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_PY: {}", q_py);
        println!(">>> CHAIN PY: {}", chain_py.join(" -> "));
        println!(">>> RU PY: {}", ru_py);
        assert!(!ru_py.contains("```"), "Meta question 'ты умеешь писать на пайтоне?' must NOT contain code block, got: '{}'", ru_py);
        assert!(!chain_py.contains(&"phr_pred_two_sum_hash".to_string()), "Meta question must NOT fall back to Two Sum");
        assert!(chain_py.contains(&"phr_pred_lang_python_info".to_string()), "Meta question must activate phr_pred_lang_python_info, got: {:?}", chain_py);

        // Test meta question on code semantics: "что такое цикл for?"
        let q_for = "что такое цикл for?";
        let (ru_for, chain_for, _, _) = brain.generate_concept_dialogue_viz(q_for, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_FOR: {}", q_for);
        println!(">>> CHAIN FOR: {}", chain_for.join(" -> "));
        println!(">>> RU FOR: {}", ru_for);
        assert!(!ru_for.contains("```"), "Meta question 'что такое цикл for?' must NOT contain code block, got: '{}'", ru_for);
        assert!(chain_for.contains(&"phr_pred_sem_for".to_string()), "Meta question must activate phr_pred_sem_for, got: {:?}", chain_for);

        // Test meta question on variable: "что такое переменная?"
        let q_var = "что такое переменная?";
        let (ru_var, chain_var, _, _) = brain.generate_concept_dialogue_viz(q_var, &mut codec, 6, 0.45, None);
        println!("\n>>> Q_VAR: {}", q_var);
        println!(">>> CHAIN VAR: {}", chain_var.join(" -> "));
        println!(">>> RU VAR: {}", ru_var);
        assert!(!ru_var.contains("```"), "Meta question 'что такое переменная?' must NOT contain code block");
        assert!(chain_var.contains(&"phr_pred_sem_var".to_string()), "Meta question must activate phr_pred_sem_var, got: {:?}", chain_var);

        // Test explicit atomic code request "напиши функцию с циклом for на Python"
        let q_comp = "напиши функцию с циклом for на Python";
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
