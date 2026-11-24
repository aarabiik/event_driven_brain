use crate::code::TargetLang;
use crate::cortex::BrainSystem;
use crate::env;
use crate::env::grid_puzzle::{Action, GridPuzzle};
use crate::io::concept_codec::ConceptCodec;
use crate::io::text_stream::TextStreamCodec;
use crate::kb::KbHit;
use crate::viz::server::{TelemetryServer, UiCommand};
use tracing::info;

pub fn is_toki_pona_token(tok: &str) -> bool {
    let lower = tok.to_lowercase();
    matches!(
        lower.as_str(),
        "toki_pona"
            | "ken_pali"
            | "kalama_toki"
            | "seme"
            | "sina"
            | "mi"
            | "li"
            | "pi"
            | "la"
            | "en"
            | "tawa"
            | "pona"
            | "pali"
            | "ilo_sona"
            | "wawa"
            | "seli"
            | "lape"
            | "awen"
            | "alasa"
            | "sona"
            | "lon"
            | "insa"
            | "pini"
            | "sin"
    ) || lower.starts_with("toki_")
        || lower.starts_with("pali_")
        || lower.starts_with("jan_")
        || lower.starts_with("sijelo_")
        || lower.starts_with("geo_")
        || lower.starts_with("forma_")
        || lower.starts_with("tomo_")
        || lower.starts_with("priroda_")
}

#[derive(Debug, Clone)]
pub struct CodeIntent {
    pub is_code: bool,
    pub lang: TargetLang,
    pub ast_hints: Vec<String>,
    pub identifiers: Vec<String>,
}

impl BrainSystem {
    /// Code Intent Gate: определяет языковое намерение и AST-подсказки.
    pub fn detect_code_intent(&self, prompt: &str) -> CodeIntent {
        let lower = prompt.to_lowercase();
        let lang = if lower.contains("python") || lower.contains("пайтон") || lower.contains("питон") {
            TargetLang::Python
        } else if lower.contains("c++") || lower.contains("cpp") || lower.contains("си++") {
            TargetLang::Cpp
        } else {
            TargetLang::Rust
        };

        let is_code = lower.contains("напиши")
            || lower.contains("код")
            || lower.contains("функц")
            || lower.contains("алгоритм")
            || lower.contains("two sum")
            || lower.contains("поиск")
            || lower.contains("rust")
            || lower.contains("python")
            || lower.contains("c++");

        let mut ast_hints = vec!["ast_fn".to_string(), "ast_var".to_string()];
        if lower.contains("цикл") || lower.contains("for") || lower.contains("поиск") || lower.contains("sum") {
            ast_hints.push("ast_for".to_string());
        }
        if lower.contains("если") || lower.contains("if") || lower.contains("услов") {
            ast_hints.push("ast_if".to_string());
        }
        if lower.contains("while") || lower.contains("пока") {
            ast_hints.push("ast_while".to_string());
        }
        ast_hints.push("ast_ret".to_string());

        CodeIntent {
            is_code,
            lang,
            ast_hints,
            identifiers: vec!["solve".to_string()],
        }
    }

    /// Запрашивает top-16 релевантных фактов из KnowledgeBase и временно привязывает к virtual_slots.
    pub fn inject_kb_facts(&mut self, query: &str) -> Vec<KbHit> {
        self.clear_virtual_slots();
        let hits = self.kb.query(query, 16);
        for (i, hit) in hits.iter().enumerate() {
            if i < self.virtual_slots.len() {
                self.virtual_slots[i] = Some((hit.text.clone(), hit.kb_support));
            }
            if i < self.modules.associative_nodes.len() {
                let assoc_node = self.modules.associative_nodes[i];
                self.event_bus.inject_external_spike(assoc_node, hit.kb_support.max(0.3));
            }
        }
        hits
    }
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

}
