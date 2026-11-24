use rand::Rng;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::core::event_bus::EventBus;
use crate::core::graph::{BrainGraph, RegionType};
use crate::modules::regions::BrainModules;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepConfig {
    pub min_usage_to_retain: u64,
    pub min_weight_to_retain: f32,
    pub chunk_usage_threshold: u64,
    pub chunk_min_weight: f32,
    pub max_chunks_per_phase: usize,
    pub dream_cycles: usize,
    pub dream_burst_ticks: u32,
    pub max_hypotheses_per_cycle: usize,
    pub threshold_lowering_factor: f32,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            min_usage_to_retain: 1,
            min_weight_to_retain: 0.1,
            chunk_usage_threshold: 2,
            chunk_min_weight: 0.35,
            max_chunks_per_phase: 64,
            dream_cycles: 4,
            dream_burst_ticks: 12,
            max_hypotheses_per_cycle: 8,
            threshold_lowering_factor: 0.75,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepPhaseReport {
    pub initial_synapses: usize,
    pub pruned_synapses: usize,
    pub chunked_abstractions: usize,
    pub level_1_chunks: usize,
    pub level_2_plus_chunks: usize,
    pub dream_cycles_completed: usize,
    pub novel_hypotheses_formed: usize,
    pub final_nodes: usize,
    pub final_synapses: usize,
}

pub struct SleepEngine {
    pub config: SleepConfig,
}

impl SleepEngine {
    pub fn new(config: SleepConfig) -> Self {
        Self { config }
    }

    /// Execute the full sleep phase:
    /// 1. Synaptic Pruning
    /// 2. Pattern Chunking into Abstract Nodes
    /// 3. Generative Replay (Dreaming & Recombination)
    pub fn execute_sleep_phase(
        &mut self,
        graph: &mut BrainGraph,
        event_bus: &mut EventBus,
        modules: &mut BrainModules,
    ) -> SleepPhaseReport {
        let initial_synapses = graph.synapses.iter().filter(|s| s.active).count();
        info!("=== ENTERING SLEEP PHASE (Memory Consolidation & Rewiring) ===");

        // 1. Pruning
        let pruned = self.prune_weak_connections(graph);
        info!("1. Synaptic Pruning completed: removed {} weak/unused connections", pruned);

        // 2. Chunking
        let (chunked, lvl_1, lvl_2_plus) = self.compress_frequent_chains(graph, modules);
        info!(
            "2. Pattern Chunking completed: created {} abstract shortcut nodes (Level 1: {}, Level 2+: {})",
            chunked, lvl_1, lvl_2_plus
        );

        // 3. Generative Replay (Dreaming)
        let (dreams_run, hypotheses) = self.generative_replay(graph, event_bus, modules);
        info!(
            "3. Generative Replay completed: ran {} dream cycles, formed {} novel hypotheses",
            dreams_run, hypotheses
        );

        let final_active_synapses = graph.synapses.iter().filter(|s| s.active).count();

        // Reset node fatigue (Short-Term Depression recovery during sleep)
        for node in &mut graph.nodes {
            node.fatigue = 0.0;
        }

        // Reset sleep-ready neuromodulators
        modules.dopamine = modules.basal_dopamine;
        modules.exploration_noise = 0.05;
        modules.error_energy = 0.0;

        let report = SleepPhaseReport {
            initial_synapses,
            pruned_synapses: pruned,
            chunked_abstractions: chunked,
            level_1_chunks: lvl_1,
            level_2_plus_chunks: lvl_2_plus,
            dream_cycles_completed: dreams_run,
            novel_hypotheses_formed: hypotheses,
            final_nodes: graph.nodes.len(),
            final_synapses: final_active_synapses,
        };

        info!(
            "=== SLEEP PHASE COMPLETE: Nodes: {}, Active Synapses: {} (was {}) ===",
            report.final_nodes, report.final_synapses, report.initial_synapses
        );

        report
    }

    /// 1. Pruning: deactivates weak and unused noise synapses while preserving functional conduits.
    /// In mega mind mode, protects all functional connections up to 45,000 synapses.
    fn prune_weak_connections(&self, graph: &mut BrainGraph) -> usize {
        let active_count = graph.synapses.iter().filter(|s| s.active).count();
        // In full brain (>100 nodes), protect functional conduits up to 45,000 synapses
        if graph.nodes.len() > 100 && active_count <= 45_000 {
            return 0;
        }

        let mut pruned = 0;
        let min_usage = self.config.min_usage_to_retain;
        let min_weight = self.config.min_weight_to_retain;

        for syn in &mut graph.synapses {
            if syn.active {
                let is_essential = graph.nodes[syn.source].region == RegionType::Sensory
                    || (graph.nodes[syn.target].region == RegionType::Motor && syn.weight >= 0.3)
                    || syn.is_chunked;

                if !is_essential && (syn.usage_count < min_usage || syn.weight < min_weight) {
                    syn.active = false;
                    pruned += 1;
                    if graph.nodes.len() > 100 && active_count - pruned <= 45_000 {
                        break;
                    }
                }
            }
        }

        // Clean up adjacency lists
        for edges in &mut graph.out_edges {
            edges.retain(|&syn_id| graph.synapses[syn_id].active);
        }
        for edges in &mut graph.in_edges {
            edges.retain(|&syn_id| graph.synapses[syn_id].active);
        }

        pruned
    }

    /// 2. Chunking: detects frequently co-activated chains A -> B -> C and creates abstract node D
    fn compress_frequent_chains(
        &self,
        graph: &mut BrainGraph,
        modules: &mut BrainModules,
    ) -> (usize, usize, usize) {
        let mut candidate_chains = Vec::new();
        let chunk_thresh = self.config.chunk_usage_threshold;
        let min_w = self.config.chunk_min_weight;

        // Find candidate intermediate nodes B in associative core
        for &b_id in &modules.associative_nodes {
            let in_syns: Vec<usize> = graph.in_edges[b_id]
                .iter()
                .copied()
                .filter(|&id| {
                    let s = &graph.synapses[id];
                    s.active && s.usage_count >= chunk_thresh && s.weight >= min_w
                })
                .collect();

            let out_syns: Vec<usize> = graph.out_edges[b_id]
                .iter()
                .copied()
                .filter(|&id| {
                    let s = &graph.synapses[id];
                    s.active && s.usage_count >= chunk_thresh && s.weight >= min_w
                })
                .collect();

            for &in_id in &in_syns {
                let s_in = &graph.synapses[in_id];
                let a_id = s_in.source;

                for &out_id in &out_syns {
                    let s_out = &graph.synapses[out_id];
                    let c_id = s_out.target;

                    if a_id != c_id {
                        candidate_chains.push((a_id, b_id, c_id, s_in.weight, s_out.weight, s_in.delay + s_out.delay));
                    }
                }
            }
        }

        let mut chunks_formed = 0;
        let mut level_1_count = 0;
        let mut level_2_plus_count = 0;

        // Sort candidate chains: prioritize chains combining existing abstractions (hierarchical Level 2+) then synergistic weight
        candidate_chains.sort_by(|a, b| {
            let lvl_a = graph.nodes[a.0].abstraction_level.max(graph.nodes[a.1].abstraction_level).max(graph.nodes[a.2].abstraction_level);
            let lvl_b = graph.nodes[b.0].abstraction_level.max(graph.nodes[b.1].abstraction_level).max(graph.nodes[b.2].abstraction_level);
            if lvl_a != lvl_b {
                lvl_b.cmp(&lvl_a)
            } else {
                (b.3 * b.4).partial_cmp(&(a.3 * a.4)).unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        for (a_id, b_id, c_id, w_ab, w_bc, combined_delay) in candidate_chains {
            if chunks_formed >= self.config.max_chunks_per_phase {
                break;
            }

            // Check if there is already an abstract shortcut for A -> C
            let existing_shortcut = graph.out_edges[a_id].iter().any(|&syn_id| {
                let syn = &graph.synapses[syn_id];
                syn.active && syn.is_chunked && syn.target == c_id
            });

            if !existing_shortcut {
                let lvl_a = graph.nodes[a_id].abstraction_level;
                let lvl_b = graph.nodes[b_id].abstraction_level;
                let lvl_c = graph.nodes[c_id].abstraction_level;
                let chunk_level = (lvl_a.max(lvl_b).max(lvl_c) + 1).max(1);

                // Create an abstract node D
                let abstract_label = format!("abstract_chunk_L{}_{}_{}_{}", chunk_level, a_id, b_id, c_id);
                let d_id = graph.add_node(
                    RegionType::Associative,
                    0.80, // lower threshold for fast pass-through
                    1,    // low refractory
                    0.6,
                    Some(abstract_label),
                );
                graph.nodes[d_id].is_abstract = true;
                graph.nodes[d_id].abstraction_level = chunk_level;
                modules.associative_nodes.push(d_id);

                if chunk_level == 1 {
                    level_1_count += 1;
                } else {
                    level_2_plus_count += 1;
                }

                // Compressed delay: fast shortcut
                let shortcut_delay = (combined_delay / 2).max(1);
                // Compressed synergistic weight
                let combined_weight = (w_ab * w_bc).sqrt() * 1.4;

                // Wire A -> D and D -> C
                let w1 = if graph.nodes[a_id].region == RegionType::Sensory {
                    combined_weight.min(0.65)
                } else {
                    combined_weight
                };
                let s1 = graph.add_synapse(a_id, d_id, w1, 1, 0.2);
                let s2 = graph.add_synapse(d_id, c_id, combined_weight, shortcut_delay, 0.2);
                graph.synapses[s1].is_chunked = true;
                graph.synapses[s2].is_chunked = true;

                // Direct shortcut link A -> C (only for internal associative chains or spatial navigation)
                if graph.nodes[a_id].region != RegionType::Sensory || graph.nodes[c_id].region != RegionType::Motor {
                    let s_direct = graph.add_synapse(a_id, c_id, combined_weight * 1.1, shortcut_delay, 0.2);
                    graph.synapses[s_direct].is_chunked = true;
                }

                chunks_formed += 1;
            }
        }

        (chunks_formed, level_1_count, level_2_plus_count)
    }

    /// 3. Generative Replay: replays memory fragments at lower thresholds to stimulate resonant insights
    fn generative_replay(
        &self,
        graph: &mut BrainGraph,
        event_bus: &mut EventBus,
        modules: &BrainModules,
    ) -> (usize, usize) {
        let mut rng = rand::thread_rng();
        let dream_cycles = self.config.dream_cycles;
        let mut novel_hypotheses = 0;

        // Disconnect pending external events
        event_bus.clear_events();

        // Save original thresholds and temporarily lower them
        let orig_thresholds: Vec<f32> = graph.nodes.iter().map(|n| n.threshold).collect();
        for node in &mut graph.nodes {
            node.threshold *= self.config.threshold_lowering_factor;
        }

        let eligible_anchors: Vec<usize> = modules
            .associative_nodes
            .iter()
            .copied()
            .filter(|&id| graph.nodes[id].spike_count > 0)
            .collect();

        if eligible_anchors.is_empty() {
            // Restore thresholds
            for (node, &orig) in graph.nodes.iter_mut().zip(&orig_thresholds) {
                node.threshold = orig;
            }
            return (0, 0);
        }

        for _cycle in 0..dream_cycles {
            // Pick 1-2 memory anchors to replay
            let anchor1 = eligible_anchors[rng.gen_range(0..eligible_anchors.len())];
            event_bus.inject_external_spike(anchor1, 1.5);

            if eligible_anchors.len() > 1 && rng.gen_bool(0.5) {
                let anchor2 = eligible_anchors[rng.gen_range(0..eligible_anchors.len())];
                if anchor1 != anchor2 {
                    event_bus.inject_external_spike(anchor2, 1.5);
                }
            }

            // Run dream simulation burst
            let mut dream_spikes_log = Vec::new();
            for _ in 0..self.config.dream_burst_ticks {
                let res = event_bus.step(graph);
                for &fired in &res.fired_nodes {
                    if modules.associative_nodes.contains(&fired) {
                        dream_spikes_log.push((res.current_tick, fired));
                    }
                }
            }

            // Find resonant nodes that fired synchronously (within 1 tick) but had no connection
            let mut cycle_hypotheses = 0;
            if dream_spikes_log.len() >= 2 {
                for i in 0..dream_spikes_log.len() {
                    if cycle_hypotheses >= self.config.max_hypotheses_per_cycle {
                        break;
                    }
                    for j in (i + 1)..dream_spikes_log.len() {
                        if cycle_hypotheses >= self.config.max_hypotheses_per_cycle {
                            break;
                        }
                        let (t1, n1) = dream_spikes_log[i];
                        let (t2, n2) = dream_spikes_log[j];

                        if n1 != n2 && (t2 as i64 - t1 as i64).abs() <= 1 {
                            // Check if already connected
                            if graph.find_synapse(n1, n2).is_none() && graph.find_synapse(n2, n1).is_none() {
                                // Sprout experimental hypothesis connection!
                                let weight = rng.gen_range(0.35..0.6);
                                let delay = rng.gen_range(1..=2);
                                graph.add_synapse(n1, n2, weight, delay, 1.0);
                                novel_hypotheses += 1;
                                cycle_hypotheses += 1;
                            }
                        }
                    }
                }
            }
        }

        // Restore original thresholds
        for (node, &orig) in graph.nodes.iter_mut().zip(&orig_thresholds) {
            node.threshold = orig;
        }

        event_bus.clear_events();
        (dream_cycles, novel_hypotheses)
    }
}
