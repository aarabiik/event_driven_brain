use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::core::event_bus::{EventBus, StepResult};
use crate::core::graph::BrainGraph;
use crate::modules::regions::BrainModules;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlasticityConfig {
    pub stdp_tau: f32,
    pub ltp_rate: f32,
    pub ltd_rate: f32,
    pub max_weight: f32,
    pub min_weight: f32,
    pub synaptogenesis_prob: f32,
    pub eligibility_decay: f32,
}

impl Default for PlasticityConfig {
    fn default() -> Self {
        Self {
            stdp_tau: 12.0,
            ltp_rate: 0.25,
            ltd_rate: 0.05,
            max_weight: 3.5,
            min_weight: 0.50, // Homeostatic baseline: prevents network silence
            synaptogenesis_prob: 0.35,
            eligibility_decay: 0.88,
        }
    }
}

pub struct AwakePlasticityEngine {
    pub config: PlasticityConfig,
    pub eligibility_traces: Vec<f32>,
    pub new_synapses_formed: usize,
    pub total_reinforcements: usize,
}

impl AwakePlasticityEngine {
    pub fn new(config: PlasticityConfig) -> Self {
        Self {
            config,
            eligibility_traces: Vec::with_capacity(512),
            new_synapses_formed: 0,
            total_reinforcements: 0,
        }
    }

    fn ensure_trace_capacity(&mut self, synapse_count: usize) {
        if self.eligibility_traces.len() < synapse_count {
            self.eligibility_traces.resize(synapse_count, 0.0);
        }
    }

    pub fn reset_traces(&mut self) {
        for trace in &mut self.eligibility_traces {
            *trace = 0.0;
        }
    }

    /// Process STDP, eligibility deposition, and spontaneous plasticity for current tick
    pub fn update(
        &mut self,
        graph: &mut BrainGraph,
        event_bus: &mut EventBus,
        modules: &mut BrainModules,
        step_result: &StepResult,
    ) {
        let current_tick = step_result.current_tick;
        let dopamine = modules.dopamine;
        self.ensure_trace_capacity(graph.synapses.len());

        // 1. STDP and Eligibility Trace accumulation
        for &post_id in &step_result.fired_nodes {
            let in_edges = graph.in_edges[post_id].clone();
            for syn_id in in_edges {
                let syn = &graph.synapses[syn_id];
                if !syn.active {
                    continue;
                }

                let pre_id = syn.source;
                if let Some(pre_spike_tick) = graph.nodes[pre_id].last_spike_tick {
                    if pre_spike_tick <= current_tick {
                        let dt = (current_tick - pre_spike_tick) as f32;
                        if dt <= self.config.stdp_tau {
                            let ltp_factor = (-dt / self.config.stdp_tau).exp();

                            // Accumulate into eligibility trace for temporal credit assignment
                            self.eligibility_traces[syn_id] = (self.eligibility_traces[syn_id] + ltp_factor).min(5.0);

                            // Immediate STDP modulation
                            let dopamine_delta = dopamine - modules.basal_dopamine;
                            let syn_mut = &mut graph.synapses[syn_id];

                            if dopamine_delta > 0.0 {
                                let dw = self.config.ltp_rate * ltp_factor * dopamine_delta * syn_mut.novelty;
                                syn_mut.weight = (syn_mut.weight + dw).min(self.config.max_weight);
                                syn_mut.novelty = (syn_mut.novelty * 0.95).max(0.1);
                                self.total_reinforcements += 1;
                            } else if dopamine_delta < -0.05 {
                                let dw = self.config.ltd_rate * ltp_factor * 0.5;
                                syn_mut.weight = (syn_mut.weight - dw).max(self.config.min_weight);
                            }
                        }
                    }
                }
            }
        }

        // 2. Decay eligibility traces each step
        for trace in &mut self.eligibility_traces {
            *trace *= self.config.eligibility_decay;
        }

        // 3. Stochastic Spontaneous Exploration (Noise Injection)
        // Active during physical/spatial search (Grid Puzzle)
        let mut rng = rand::thread_rng();
        if modules.motor_nodes.len() <= 10 && modules.exploration_noise > 0.05 && !modules.associative_nodes.is_empty() {
            let noise_prob = modules.exploration_noise * 0.35;
            for &assoc_id in &modules.associative_nodes {
                if rng.gen_bool(noise_prob as f64) {
                    event_bus.schedule_spike(current_tick + 1, assoc_id, 1.3, None);
                }
            }

            // High noise exploration: inject into motor options
            if modules.exploration_noise > 0.25 {
                for &motor_id in &modules.motor_nodes {
                    if rng.gen_bool((modules.exploration_noise * 0.2) as f64) {
                        event_bus.schedule_spike(current_tick + 1, motor_id, 1.2, None);
                    }
                }
            }
        }

        // 4. Dynamic Synaptogenesis (Sprouting connections during spatial search)
        if modules.motor_nodes.len() <= 10 && modules.exploration_noise > 0.08 && step_result.fired_nodes.len() >= 2 {
            let fired = &step_result.fired_nodes;
            for i in 0..fired.len() {
                for j in (i + 1)..fired.len() {
                    let a = fired[i];
                    let b = fired[j];

                    // Dynamic synaptogenesis within associative core or sensory-to-associative
                    let valid_pair = (modules.associative_nodes.contains(&a) && modules.associative_nodes.contains(&b))
                        || (modules.sensory_nodes.contains(&a) && modules.associative_nodes.contains(&b));

                    if valid_pair && rng.gen_bool((self.config.synaptogenesis_prob * modules.exploration_noise) as f64) {
                        if graph.find_synapse(a, b).is_none() {
                            let delay = rng.gen_range(1..=3);
                            let initial_weight = rng.gen_range(0.4..0.8);
                            let new_id = graph.add_synapse(a, b, initial_weight, delay, 1.0);
                            self.new_synapses_formed += 1;
                            self.ensure_trace_capacity(new_id + 1);
                        }
                    }
                }
            }
        }

        modules.decay_neuromodulators();
    }

    /// Apply delayed multi-step feedback to all recently active pathways using Eligibility Traces
    pub fn apply_delayed_feedback(
        &mut self,
        graph: &mut BrainGraph,
        modules: &mut BrainModules,
        reward: f32,
        error: f32,
    ) {
        modules.evaluate_feedback(reward, error);
        self.ensure_trace_capacity(graph.synapses.len());

        let dopamine_delta = modules.dopamine - modules.basal_dopamine;

        for syn_id in 0..graph.synapses.len() {
            let trace = self.eligibility_traces[syn_id];
            if trace > 0.01 {
                let syn = &mut graph.synapses[syn_id];
                if !syn.active {
                    continue;
                }

                // Check if this connection touches an abstract/chunked node
                let touches_abstraction = syn.is_chunked
                    || graph.nodes[syn.source].is_abstract
                    || graph.nodes[syn.target].is_abstract;

                if dopamine_delta > 0.0 {
                    // Positive multi-step reward: reinforce the whole causal chain!
                    let dw = self.config.ltp_rate * dopamine_delta * trace * syn.novelty;
                    syn.weight = (syn.weight + dw).min(self.config.max_weight);
                    syn.usage_count += 1;
                    self.total_reinforcements += 1;
                } else if error > 0.15 {
                    // Punitive LTD: weaken pathways that led to error
                    if touches_abstraction {
                        // Protect consolidated abstract skills from catastrophic destruction
                        let dw = self.config.ltd_rate * 0.2 * error * trace;
                        syn.weight = (syn.weight - dw).max(0.70); // higher floor for abstractions
                    } else {
                        // Standard / transient connections undergo controlled depression
                        let dw = self.config.ltd_rate * 0.8 * error * trace;
                        syn.weight = (syn.weight - dw).max(self.config.min_weight);
                    }
                }
            }
        }
    }

    /// Dynamically wire or reinforce hypothesis bridge connecting concept_a -> bridge -> concept_b
    pub fn wire_hypothesis_bridge(
        &mut self,
        graph: &mut BrainGraph,
        concept_a: usize,
        bridge: usize,
        concept_b: usize,
        weight: f32,
    ) {
        if let Some(syn_id) = graph.find_synapse(concept_a, bridge) {
            let syn = &mut graph.synapses[syn_id];
            syn.weight = (syn.weight + weight).min(self.config.max_weight);
            syn.usage_count += 4;
            syn.active = true;
        } else {
            let syn_id = graph.add_synapse(concept_a, bridge, weight, 1, 1.0);
            graph.synapses[syn_id].usage_count = 4;
            graph.synapses[syn_id].is_chunked = true;
            self.ensure_trace_capacity(syn_id + 1);
        }

        if let Some(syn_id) = graph.find_synapse(bridge, concept_b) {
            let syn = &mut graph.synapses[syn_id];
            syn.weight = (syn.weight + weight).min(self.config.max_weight);
            syn.usage_count += 4;
            syn.active = true;
        } else {
            let syn_id = graph.add_synapse(bridge, concept_b, weight, 1, 1.0);
            graph.synapses[syn_id].usage_count = 4;
            graph.synapses[syn_id].is_chunked = true;
            self.ensure_trace_capacity(syn_id + 1);
        }
    }
}
