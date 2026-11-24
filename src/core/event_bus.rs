use std::cmp::Ordering;
use std::collections::BinaryHeap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::core::graph::{BrainGraph, RegionType};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpikeEvent {
    pub arrival_tick: u64,
    pub target: usize,
    pub weight: f32,
    pub synapse_id: Option<usize>,
}

impl Eq for SpikeEvent {}

impl Ord for SpikeEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap by arrival_tick
        other.arrival_tick.cmp(&self.arrival_tick)
    }
}

impl PartialOrd for SpikeEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepResult {
    pub current_tick: u64,
    pub events_processed: usize,
    pub fired_nodes: Vec<usize>,
    pub motor_spikes: Vec<usize>,
    #[allow(dead_code)]
    pub critic_spikes: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventBus {
    pub current_tick: u64,
    pub event_queue: BinaryHeap<SpikeEvent>,
    pub recent_spikes: Vec<(u64, usize)>, // (tick, node_id)
    pub max_history_ticks: u64,
}

impl EventBus {
    pub fn new() -> Self {
        Self {
            current_tick: 0,
            event_queue: BinaryHeap::new(),
            recent_spikes: Vec::with_capacity(1024),
            max_history_ticks: 100,
        }
    }

    pub fn schedule_spike(&mut self, arrival_tick: u64, target: usize, weight: f32, synapse_id: Option<usize>) {
        self.event_queue.push(SpikeEvent {
            arrival_tick,
            target,
            weight,
            synapse_id,
        });
    }

    pub fn inject_external_spike(&mut self, target: usize, weight: f32) {
        self.schedule_spike(self.current_tick, target, weight, None);
    }

    pub fn step(&mut self, graph: &mut BrainGraph) -> StepResult {
        self.current_tick += 1;
        let tick = self.current_tick;

        // 1. Parallel decay of resting potential on idle nodes using Rayon
        if graph.nodes.len() > 500 {
            graph.nodes.par_iter_mut().for_each(|node| {
                if !node.is_refractory(tick) {
                    node.apply_decay();
                }
            });
        } else {
            for node in &mut graph.nodes {
                if !node.is_refractory(tick) {
                    node.apply_decay();
                }
            }
        }

        // 2. Process all spikes arriving at or before this tick
        let mut events_processed = 0;
        let mut affected_nodes = Vec::new();

        while let Some(top) = self.event_queue.peek() {
            if top.arrival_tick <= tick {
                let spike = self.event_queue.pop().unwrap();
                events_processed += 1;

                if spike.target < graph.nodes.len() {
                    let target_node = &mut graph.nodes[spike.target];
                    if !target_node.is_refractory(tick) {
                        target_node.potential += spike.weight;
                        affected_nodes.push(spike.target);
                    }
                }

                if let Some(syn_id) = spike.synapse_id {
                    if syn_id < graph.synapses.len() {
                        let syn = &mut graph.synapses[syn_id];
                        syn.usage_count += 1;
                        syn.last_used_tick = Some(tick);
                    }
                }
            } else {
                break;
            }
        }

        // 3. Check for firing
        affected_nodes.sort_unstable();
        affected_nodes.dedup();

        let mut fired_nodes = Vec::new();
        let mut motor_spikes = Vec::new();
        let mut critic_spikes = Vec::new();

        for &node_id in &affected_nodes {
            let node = &mut graph.nodes[node_id];
            if !node.is_refractory(tick) && node.potential >= node.threshold {
                node.reset_after_spike(tick);
                fired_nodes.push(node_id);

                match node.region {
                    RegionType::Motor => motor_spikes.push(node_id),
                    RegionType::Critic => critic_spikes.push(node_id),
                    _ => {}
                }
            }
        }

        // 4. Propagate spikes to outgoing synapses
        for &source_id in &fired_nodes {
            let out_synapses = &graph.out_edges[source_id];
            for &syn_id in out_synapses {
                let syn = &graph.synapses[syn_id];
                if syn.active {
                    let arrival = tick + syn.delay as u64;
                    self.schedule_spike(arrival, syn.target, syn.weight, Some(syn_id));
                }
            }
        }

        // 5. Update spike history for STDP
        for &node_id in &fired_nodes {
            self.recent_spikes.push((tick, node_id));
        }

        // Prune old history
        if tick > self.max_history_ticks {
            let min_tick = tick - self.max_history_ticks;
            self.recent_spikes.retain(|(t, _)| *t >= min_tick);
        }

        StepResult {
            current_tick: tick,
            events_processed,
            fired_nodes,
            motor_spikes,
            critic_spikes,
        }
    }

    #[allow(dead_code)]
    pub fn pending_events_count(&self) -> usize {
        self.event_queue.len()
    }

    pub fn clear_events(&mut self) {
        self.event_queue.clear();
    }
}
