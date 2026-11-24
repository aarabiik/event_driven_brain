use std::collections::{HashMap, VecDeque};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::core::event_bus::EventBus;

pub const MAX_CONCEPT_VOCAB: usize = 2048;
pub const WORKING_MEMORY_LIMIT: usize = 8;
pub const INHIBITION_HISTORY_LIMIT: usize = 16;

pub const TOKEN_BOS: &str = "<BOS>";
pub const TOKEN_EOS: &str = "<EOS>";
pub const TOKEN_Q_MARK: &str = "<Q_MARK>";
pub const TOKEN_NEG: &str = "<NEG>";
pub const TOKEN_CAUSE: &str = "<CAUSE>";
pub const TOKEN_IF: &str = "<IF>";
pub const TOKEN_THEN: &str = "<THEN>";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptCodec {
    pub vocab: Vec<String>,
    pub concept_to_id_map: HashMap<String, usize>,
    pub id_to_concept_map: HashMap<usize, String>,
    pub working_memory: VecDeque<usize>,
    pub recent_outputs: VecDeque<usize>,
    pub context_decay: f32,
    pub refractory_penalty: f32,
}

impl Default for ConceptCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl ConceptCodec {
    pub fn new() -> Self {
        let mut codec = Self {
            vocab: Vec::with_capacity(MAX_CONCEPT_VOCAB),
            concept_to_id_map: HashMap::with_capacity(MAX_CONCEPT_VOCAB),
            id_to_concept_map: HashMap::with_capacity(MAX_CONCEPT_VOCAB),
            working_memory: VecDeque::with_capacity(WORKING_MEMORY_LIMIT + 2),
            recent_outputs: VecDeque::with_capacity(INHIBITION_HISTORY_LIMIT + 4),
            context_decay: 0.65,
            refractory_penalty: 1.5,
        };

        // 1. Register special control tokens (IDs 0..6)
        codec.register_token(TOKEN_BOS);
        codec.register_token(TOKEN_EOS);
        codec.register_token(TOKEN_Q_MARK);
        codec.register_token(TOKEN_NEG);
        codec.register_token(TOKEN_CAUSE);
        codec.register_token(TOKEN_IF);
        codec.register_token(TOKEN_THEN);

        // 2. Register all 350+ base concepts from concept dictionary
        for &(concept, _, _) in crate::env::concept_lang::CONCEPT_DICTIONARY {
            codec.register_token(concept);
        }

        codec
    }

    pub fn register_token(&mut self, token: &str) -> usize {
        let trimmed = token.trim();
        let tok = if trimmed.starts_with('<') && trimmed.ends_with('>') {
            trimmed.to_string()
        } else {
            trimmed.to_lowercase()
        };
        if let Some(&id) = self.concept_to_id_map.get(&tok) {
            return id;
        }
        let id = self.vocab.len();
        if id < MAX_CONCEPT_VOCAB {
            self.vocab.push(tok.clone());
            self.concept_to_id_map.insert(tok.clone(), id);
            self.id_to_concept_map.insert(id, tok);
            id
        } else {
            // Out of bounds fallback to EOS or unknown
            1
        }
    }

    #[inline]
    pub fn concept_to_id(&self, concept: &str) -> usize {
        let trimmed = concept.trim();
        let normalized = if trimmed.starts_with('<') && trimmed.ends_with('>') {
            trimmed.to_string()
        } else {
            trimmed.to_lowercase()
        };
        self.concept_to_id_map.get(&normalized).copied().unwrap_or(1) // Fallback to EOS
    }

    #[inline]
    pub fn id_to_concept(&self, id: usize) -> &str {
        if let Some(c) = self.id_to_concept_map.get(&id) {
            c.as_str()
        } else {
            TOKEN_EOS
        }
    }

    pub fn reset_context(&mut self) {
        self.working_memory.clear();
        self.recent_outputs.clear();
    }

    pub fn push_working_memory(&mut self, concept_id: usize) {
        self.working_memory.push_back(concept_id);
        if self.working_memory.len() > WORKING_MEMORY_LIMIT {
            self.working_memory.pop_front();
        }
    }

    pub fn push_recent_output(&mut self, concept_id: usize) {
        self.recent_outputs.push_back(concept_id);
        if self.recent_outputs.len() > INHIBITION_HISTORY_LIMIT {
            self.recent_outputs.pop_front();
        }
    }

    /// Encode a single concept into EventBus with working memory context
    pub fn encode_concept_to_bus(
        &mut self,
        concept: &str,
        event_bus: &mut EventBus,
        sensory_nodes: &[usize],
    ) {
        self.encode_sequence_to_bus(&[concept], event_bus, sensory_nodes, 1);
    }

    /// Encode a multi-concept thought sequence into the EventBus with working memory decay
    pub fn encode_sequence_to_bus(
        &mut self,
        concept_tokens: &[&str],
        event_bus: &mut EventBus,
        sensory_nodes: &[usize],
        step_ticks: u64,
    ) {
        let base_tick = event_bus.current_tick;
        let num_sensory = sensory_nodes.len().max(1);

        for (i, &tok) in concept_tokens.iter().enumerate() {
            let c_id = self.concept_to_id(tok);
            let s_node = sensory_nodes[c_id % num_sensory];

            // Primary spike for the concept token
            let tick = base_tick + (i as u64) * step_ticks;
            event_bus.schedule_spike(tick, s_node, 1.4, None);

            // Working memory echo: background decaying spikes from recent concepts
            let mut decay = self.context_decay;
            for (w_idx, &prev_c_id) in self.working_memory.iter().rev().enumerate() {
                let prev_s_node = sensory_nodes[prev_c_id % num_sensory];
                event_bus.schedule_spike(tick + (w_idx as u64) + 1, prev_s_node, 0.7 * decay, None);
                decay *= self.context_decay;
            }

            self.push_working_memory(c_id);
        }
    }

    /// Decode Motor Cortex activation with Inhibition of Return (prevents looping)
    /// Decode Motor Cortex activation with optional topic-retention motor boost factor
    pub fn decode_motor_concept_boosted(
        &mut self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
        boosted_nodes: &std::collections::HashSet<usize>,
        boost_factor: f32,
    ) -> String {
        let id = self.decode_motor_with_boost(motor_spikes, motor_nodes, temperature, boosted_nodes, boost_factor);
        self.id_to_concept(id).to_string()
    }

    pub fn decode_motor_with_boost(
        &mut self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
        boosted_nodes: &std::collections::HashSet<usize>,
        boost_factor: f32,
    ) -> usize {
        if motor_nodes.is_empty() {
            return self.concept_to_id(TOKEN_EOS);
        }

        let mut scores = vec![0.0f32; motor_nodes.len()];
        for &fired in motor_spikes {
            if let Some(pos) = motor_nodes.iter().position(|&m| m == fired) {
                scores[pos] += 1.0;
            }
        }

        // Apply topic retention boost factor (e.g. 1.85) to semantic topic nodes
        for (pos, &m_node) in motor_nodes.iter().enumerate() {
            if boosted_nodes.contains(&m_node) {
                scores[pos] *= boost_factor;
            }
        }

        // Apply strong Inhibition of Return penalty across entire response history
        for (dist, &recent_id) in self.recent_outputs.iter().rev().enumerate() {
            let m_idx = recent_id % motor_nodes.len();
            let penalty = self.refractory_penalty / (1.0 + (dist as f32) * 0.05);
            scores[m_idx] = (scores[m_idx] - penalty).max(0.0);
        }

        let sum: f32 = scores.iter().sum();
        let selected_id = if sum <= 0.05 {
            // If motor layer is silent, sample according to background temperature or fallback
            let mut rng = rand::thread_rng();
            let valid_limit = self.vocab.len().min(motor_nodes.len());
            rng.gen_range(2..valid_limit.max(3))
        } else if temperature <= 0.05 {
            // Winner-Take-All argmax
            let mut best_idx = 0;
            let mut best_val = -1.0;
            for (idx, &v) in scores.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            best_idx
        } else {
            // Softmax Boltzmann temperature sampling
            let max_val = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&v| ((v - max_val) / temperature).exp()).collect();
            let exp_sum: f32 = exps.iter().sum();

            let mut rng = rand::thread_rng();
            let mut sample_point = rng.gen_range(0.0..exp_sum);
            let mut chosen = 0;

            for (idx, &exp_v) in exps.iter().enumerate() {
                if sample_point <= exp_v {
                    chosen = idx;
                    break;
                }
                sample_point -= exp_v;
            }
            chosen
        };

        self.push_recent_output(selected_id);
        selected_id
    }

    /// Decode Motor Cortex activation directly into concept slug
    pub fn decode_motor_concept(
        &mut self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
    ) -> String {
        let empty_set = std::collections::HashSet::new();
        self.decode_motor_concept_boosted(motor_spikes, motor_nodes, temperature, &empty_set, 1.0)
    }

    pub fn decode_motor_with_inhibition(
        &mut self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
    ) -> usize {
        let empty_set = std::collections::HashSet::new();
        self.decode_motor_with_boost(motor_spikes, motor_nodes, temperature, &empty_set, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_concept_codec_vocabulary_and_special_tokens() {
        let codec = ConceptCodec::new();
        assert!(codec.vocab.len() >= 120, "Must have comprehensive vocabulary");
        assert_eq!(codec.concept_to_id(TOKEN_BOS), 0);
        assert_eq!(codec.concept_to_id(TOKEN_EOS), 1);
        assert_eq!(codec.id_to_concept(0), TOKEN_BOS);
        assert_eq!(codec.id_to_concept(1), TOKEN_EOS);

        let jan_id = codec.concept_to_id("jan");
        assert!(jan_id > 6);
        assert_eq!(codec.id_to_concept(jan_id), "jan");
    }

    #[test]
    fn test_inhibition_of_return() {
        let mut codec = ConceptCodec::new();
        codec.push_recent_output(10);
        codec.push_recent_output(15);

        assert!(codec.recent_outputs.contains(&10));
        assert!(codec.recent_outputs.contains(&15));

        // When decoding with equal spikes on node 10 and node 20, node 20 should win due to penalty on 10
        let motor_nodes: Vec<usize> = (0..50).collect();
        let motor_spikes = vec![10, 10, 20, 20];
        let winner = codec.decode_motor_with_inhibition(&motor_spikes, &motor_nodes, 0.0);
        assert_eq!(winner, 20, "Inhibition of return must penalize recently generated node 10");
    }

    #[test]
    fn test_working_memory_limit() {
        let mut codec = ConceptCodec::new();
        for i in 0..12 {
            codec.push_working_memory(i);
        }
        assert_eq!(codec.working_memory.len(), WORKING_MEMORY_LIMIT);
        assert_eq!(codec.working_memory.front().copied(), Some(4));
        assert_eq!(codec.working_memory.back().copied(), Some(11));
    }
}
