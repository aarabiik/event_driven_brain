use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::core::event_bus::EventBus;
use crate::core::graph::{BrainGraph, RegionType};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainModules {
    pub sensory_nodes: Vec<usize>,
    pub associative_nodes: Vec<usize>,
    pub critic_nodes: Vec<usize>,
    pub motor_nodes: Vec<usize>,
    pub dopamine: f32,
    pub basal_dopamine: f32,
    pub exploration_noise: f32,
    pub error_energy: f32,
}

impl BrainModules {
    pub fn new() -> Self {
        Self {
            sensory_nodes: Vec::new(),
            associative_nodes: Vec::new(),
            critic_nodes: Vec::new(),
            motor_nodes: Vec::new(),
            dopamine: 0.1,
            basal_dopamine: 0.1,
            exploration_noise: 0.05,
            error_energy: 0.0,
        }
    }

    /// Build brain regions in graph with initial sparse connectivity
    pub fn build_topology(
        &mut self,
        graph: &mut BrainGraph,
        num_sensory: usize,
        num_associative: usize,
        num_critic: usize,
        num_motor: usize,
    ) {
        let mut rng = rand::thread_rng();

        // 1. Sensory Nodes
        for i in 0..num_sensory {
            let id = graph.add_node(
                RegionType::Sensory,
                0.9, // threshold
                0,   // refractory (immediate transduction of streaming sensory spikes)
                0.7, // decay
                Some(format!("sensory_{}", i)),
            );
            self.sensory_nodes.push(id);
        }

        // 2. Associative Nodes (High plasticity core)
        let assoc_threshold = if num_motor > 10 { 0.75 } else { 0.85 };
        for i in 0..num_associative {
            let id = graph.add_node(
                RegionType::Associative,
                assoc_threshold,
                2,
                0.8,
                Some(format!("assoc_{}", i)),
            );
            self.associative_nodes.push(id);
        }

        // 3. Critic Nodes
        for i in 0..num_critic {
            let id = graph.add_node(
                RegionType::Critic,
                0.85,
                3,
                0.75,
                Some(format!("critic_{}", i)),
            );
            self.critic_nodes.push(id);
        }

        // 4. Motor Nodes
        for i in 0..num_motor {
            let threshold = if num_motor > 10 { 1.2 } else { 0.9 };
            let id = graph.add_node(
                RegionType::Motor,
                threshold,
                2,
                0.8,
                Some(format!("motor_{}", i)),
            );
            self.motor_nodes.push(id);
        }

        // Inter-region and intra-region connectivity:
        if num_motor <= 10 {
            // Low-dimensional motor / physical navigation mode (Grid Puzzle)
            // Connect directional sensory pathways if present (innate spatial orienting bias)
            if num_sensory >= 7 && num_motor >= 4 && num_associative >= 4 {
                for dir_idx in 0..4 {
                    let s_id = self.sensory_nodes[3 + dir_idx];
                    let a_id = self.associative_nodes[dir_idx];
                    let m_id = self.motor_nodes[dir_idx];
                    graph.add_synapse(s_id, a_id, 1.25, 1, 0.8);
                    graph.add_synapse(a_id, m_id, 1.25, 1, 0.8);
                }
            }

            // Connect sensory to subset of associative nodes
            for &s_id in &self.sensory_nodes {
                let connections = rng.gen_range(2..=4.min(self.associative_nodes.len()));
                for _ in 0..connections {
                    let target = self.associative_nodes[rng.gen_range(0..self.associative_nodes.len())];
                    let weight = rng.gen_range(0.6..1.1);
                    let delay = rng.gen_range(1..=2);
                    graph.add_synapse(s_id, target, weight, delay, 0.9);
                }
            }

            // Chaotic sparse internal recurrent connectivity inside Associative Core
            let n_assoc = self.associative_nodes.len();
            if n_assoc > 1 {
                for &a_id in &self.associative_nodes {
                    let conn_count = rng.gen_range(2..=4.min(n_assoc - 1));
                    for _ in 0..conn_count {
                        let target = self.associative_nodes[rng.gen_range(0..n_assoc)];
                        if target != a_id {
                            let weight = rng.gen_range(0.4..0.8);
                            let delay = rng.gen_range(1..=3);
                            graph.add_synapse(a_id, target, weight, delay, 0.8);
                        }
                    }
                }
            }

            // Connect associative nodes to Motor nodes
            for &m_id in &self.motor_nodes {
                let conn_count = rng.gen_range(2..=4.min(self.associative_nodes.len()));
                for _ in 0..conn_count {
                    let a_id = self.associative_nodes[rng.gen_range(0..self.associative_nodes.len())];
                    let weight = rng.gen_range(0.6..1.1);
                    let delay = rng.gen_range(1..=2);
                    graph.add_synapse(a_id, m_id, weight, delay, 0.9);
                }
            }
        }
        // In high-dimensional symbolic text mode (num_motor > 10),
        // associative pathways and motor projections are formed and sculpted via predictive Hebbian coding.

        // Connect Motor nodes to Critic nodes for self-monitoring
        for &m_id in &self.motor_nodes {
            for &c_id in &self.critic_nodes {
                let weight = 0.5;
                graph.add_synapse(m_id, c_id, weight, 1, 0.5);
            }
        }
    }

    /// Encode external input vector into timed spikes across sensory neurons (Temporal rate coding)
    pub fn encode_sensory_input(
        &self,
        event_bus: &mut EventBus,
        inputs: &[f32],
        burst_duration: u32,
    ) {
        let current_tick = event_bus.current_tick;
        for (i, &val) in inputs.iter().enumerate() {
            if i < self.sensory_nodes.len() && val > 0.01 {
                let target_node = self.sensory_nodes[i];
                let spike_count = (val.clamp(0.05, 1.0) * burst_duration as f32).ceil() as u64;
                for t in 0..spike_count {
                    event_bus.schedule_spike(current_tick + t, target_node, 1.3, None);
                }
            }
        }
    }

    /// Read motor outputs and determine the selected action (e.g. winner-take-all)
    pub fn decode_motor_action(&self, motor_spikes_window: &[usize]) -> Option<usize> {
        if motor_spikes_window.is_empty() {
            return None;
        }

        let mut counts = vec![0usize; self.motor_nodes.len()];
        for &fired in motor_spikes_window {
            if let Some(pos) = self.motor_nodes.iter().position(|&m| m == fired) {
                counts[pos] += 1;
            }
        }

        let (best_action, &max_count) = counts
            .iter()
            .enumerate()
            .max_by_key(|&(_, count)| count)?;

        if max_count > 0 {
            Some(best_action)
        } else {
            None
        }
    }

    /// Critic evaluates outcome, adjusts dopamine and error energy
    pub fn evaluate_feedback(&mut self, reward: f32, error: f32) {
        self.error_energy = 0.8 * self.error_energy + 0.2 * error;

        // Dopamine surge on positive reward, depression on negative or stagnation
        if reward > 0.0 {
            self.dopamine = (self.dopamine + reward * 0.9).clamp(0.0, 2.5);
            // Decrease noise when successful
            self.exploration_noise = (self.exploration_noise * 0.85).max(0.03);
        } else {
            self.dopamine = (self.dopamine - error * 0.6).max(0.01);
            // Rapidly increase noise / spontaneous exploration when failing or encountering rule change
            self.exploration_noise = (self.exploration_noise + 0.25 * (1.0 + error)).min(0.85);
        }
    }

    /// Decay neuromodulators towards basal level
    pub fn decay_neuromodulators(&mut self) {
        self.dopamine += (self.basal_dopamine - self.dopamine) * 0.05;
    }

    /// Find intermediate bridge node connecting concept_a and concept_b in Associative Core
    pub fn find_bridge_node(
        &self,
        graph: &BrainGraph,
        concept_a: usize,
        concept_b: usize,
    ) -> Option<usize> {
        if concept_a >= graph.nodes.len() || concept_b >= graph.nodes.len() {
            return None;
        }

        // 1. Direct shared neighbor intersection
        let mut neighbors_a = std::collections::HashSet::new();
        for &syn_id in &graph.out_edges[concept_a] {
            let syn = &graph.synapses[syn_id];
            if syn.active && syn.target != concept_a && syn.target != concept_b {
                neighbors_a.insert(syn.target);
            }
        }

        let mut best_shared = None;
        let mut best_weight = -1.0f32;

        for &syn_id in &graph.in_edges[concept_b] {
            let syn = &graph.synapses[syn_id];
            if syn.active && neighbors_a.contains(&syn.source) {
                let candidate = syn.source;
                let score = syn.weight + if graph.nodes[candidate].is_abstract { 1.5 } else { 0.0 };
                if score > best_weight {
                    best_weight = score;
                    best_shared = Some(candidate);
                }
            }
        }

        if let Some(shared) = best_shared {
            return Some(shared);
        }

        // 2. Search highest-degree or abstract chunk node in Associative Core
        let mut best_assoc = None;
        let mut max_degree = 0;
        for &node_id in &self.associative_nodes {
            if node_id != concept_a && node_id != concept_b {
                let deg = graph.in_edges[node_id].len() + graph.out_edges[node_id].len();
                let is_abs = graph.nodes[node_id].is_abstract;
                let score = deg + if is_abs { 20 } else { 0 };
                if score > max_degree {
                    max_degree = score;
                    best_assoc = Some(node_id);
                }
            }
        }

        best_assoc.or_else(|| self.associative_nodes.first().copied())
    }
}
