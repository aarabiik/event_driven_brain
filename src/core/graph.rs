use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegionType {
    Sensory,
    Associative,
    Critic,
    Motor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: usize,
    pub label: Option<String>,
    pub region: RegionType,
    pub threshold: f32,
    pub potential: f32,
    pub resting_potential: f32,
    pub refractory_ticks: u32,
    pub refractory_until: u64,
    pub last_spike_tick: Option<u64>,
    pub decay: f32,
    pub is_abstract: bool,
    pub abstraction_level: u8,
    pub spike_count: u64,
    #[serde(default)]
    pub fatigue: f32,
}

impl Node {
    pub fn new(
        id: usize,
        region: RegionType,
        threshold: f32,
        refractory_ticks: u32,
        decay: f32,
        label: Option<String>,
    ) -> Self {
        Self {
            id,
            label,
            region,
            threshold,
            potential: 0.0,
            resting_potential: 0.0,
            refractory_ticks,
            refractory_until: 0,
            last_spike_tick: None,
            decay,
            is_abstract: false,
            abstraction_level: 0,
            spike_count: 0,
            fatigue: 0.0,
        }
    }

    #[inline]
    pub fn is_refractory(&self, current_tick: u64) -> bool {
        current_tick < self.refractory_until
    }

    #[inline]
    pub fn reset_after_spike(&mut self, current_tick: u64) {
        self.potential = self.resting_potential;
        self.last_spike_tick = Some(current_tick);
        self.refractory_until = current_tick + self.refractory_ticks as u64;
        self.spike_count += 1;
    }

    #[inline]
    pub fn apply_decay(&mut self) {
        if (self.potential - self.resting_potential).abs() > 1e-5 {
            self.potential = self.resting_potential + (self.potential - self.resting_potential) * self.decay;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Synapse {
    pub id: usize,
    pub source: usize,
    pub target: usize,
    pub weight: f32,
    pub delay: u32,
    pub usage_count: u64,
    pub novelty: f32,
    pub last_used_tick: Option<u64>,
    pub is_chunked: bool,
    pub active: bool,
}

impl Synapse {
    pub fn new(id: usize, source: usize, target: usize, weight: f32, delay: u32, novelty: f32) -> Self {
        Self {
            id,
            source,
            target,
            weight,
            delay: delay.max(1),
            usage_count: 0,
            novelty,
            last_used_tick: None,
            is_chunked: false,
            active: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrainGraph {
    pub nodes: Vec<Node>,
    pub synapses: Vec<Synapse>,
    pub out_edges: Vec<Vec<usize>>,
    pub in_edges: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStats {
    pub total_nodes: usize,
    pub sensory_nodes: usize,
    pub associative_nodes: usize,
    pub critic_nodes: usize,
    pub motor_nodes: usize,
    pub abstract_nodes: usize,
    pub level_1_nodes: usize,
    pub level_2_plus_nodes: usize,
    pub total_synapses: usize,
    pub active_synapses: usize,
    pub chunked_synapses: usize,
    pub mean_weight: f32,
}

impl BrainGraph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(256),
            synapses: Vec::with_capacity(1024),
            out_edges: Vec::with_capacity(256),
            in_edges: Vec::with_capacity(256),
        }
    }

    pub fn add_node(
        &mut self,
        region: RegionType,
        threshold: f32,
        refractory_ticks: u32,
        decay: f32,
        label: Option<String>,
    ) -> usize {
        let id = self.nodes.len();
        let node = Node::new(id, region, threshold, refractory_ticks, decay, label);
        self.nodes.push(node);
        self.out_edges.push(Vec::new());
        self.in_edges.push(Vec::new());
        id
    }

    pub fn add_synapse(
        &mut self,
        source: usize,
        target: usize,
        weight: f32,
        delay: u32,
        novelty: f32,
    ) -> usize {
        // Prevent duplicate parallel active synapses if already exists, reinforce instead
        for &syn_id in &self.out_edges[source] {
            let syn = &mut self.synapses[syn_id];
            if syn.active && syn.target == target {
                syn.weight += weight * 0.5;
                syn.novelty = (syn.novelty + novelty) * 0.5;
                return syn_id;
            }
        }

        let syn_id = self.synapses.len();
        let synapse = Synapse::new(syn_id, source, target, weight, delay, novelty);
        self.synapses.push(synapse);
        self.out_edges[source].push(syn_id);
        self.in_edges[target].push(syn_id);
        syn_id
    }

    pub fn find_synapse(&self, source: usize, target: usize) -> Option<usize> {
        self.out_edges.get(source)?.iter().copied().find(|&syn_id| {
            let syn = &self.synapses[syn_id];
            syn.active && syn.target == target
        })
    }

    #[allow(dead_code)]
    pub fn nodes_in_region(&self, region: RegionType) -> Vec<usize> {
        self.nodes
            .iter()
            .filter(|n| n.region == region)
            .map(|n| n.id)
            .collect()
    }

    pub fn stats(&self) -> GraphStats {
        let mut sensory = 0;
        let mut associative = 0;
        let mut critic = 0;
        let mut motor = 0;
        let mut abstracts = 0;
        let mut level_1 = 0;
        let mut level_2_plus = 0;
        for n in &self.nodes {
            match n.region {
                RegionType::Sensory => sensory += 1,
                RegionType::Associative => associative += 1,
                RegionType::Critic => critic += 1,
                RegionType::Motor => motor += 1,
            }
            if n.is_abstract {
                abstracts += 1;
                if n.abstraction_level == 1 {
                    level_1 += 1;
                } else if n.abstraction_level >= 2 {
                    level_2_plus += 1;
                }
            }
        }

        let mut active_synapses = 0;
        let mut chunked = 0;
        let mut weight_sum = 0.0;
        for s in &self.synapses {
            if s.active {
                active_synapses += 1;
                weight_sum += s.weight;
                if s.is_chunked {
                    chunked += 1;
                }
            }
        }

        GraphStats {
            total_nodes: self.nodes.len(),
            sensory_nodes: sensory,
            associative_nodes: associative,
            critic_nodes: critic,
            motor_nodes: motor,
            abstract_nodes: abstracts,
            level_1_nodes: level_1,
            level_2_plus_nodes: level_2_plus,
            total_synapses: self.synapses.len(),
            active_synapses,
            chunked_synapses: chunked,
            mean_weight: if active_synapses > 0 {
                weight_sum / active_synapses as f32
            } else {
                0.0
            },
        }
    }

    pub fn save_to_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let bytes = bincode::serialize(self)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load_from_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        let graph: BrainGraph = bincode::deserialize(&bytes)?;
        Ok(graph)
    }
}
