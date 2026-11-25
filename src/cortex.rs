use crate::core::event_bus::EventBus;
use crate::core::graph::BrainGraph;
use crate::io::concept_codec::ConceptCodec;
use crate::io::text_stream::VOCAB_SIZE;
use crate::kb::KnowledgeBase;
use crate::modules::regions::BrainModules;
use crate::plasticity::awake::{AwakePlasticityEngine, PlasticityConfig};
use crate::plasticity::hippocampus::Hippocampus;
use crate::plasticity::sleep::{SleepConfig, SleepEngine};
use crate::store::CsrGraph;
use crate::viz::server::TelemetryServer;

pub const VIRTUAL_POOL_SIZE: usize = 2048;

pub struct BrainSystem {
    pub graph: BrainGraph,
    pub csr: CsrGraph,
    pub virtual_slots: Vec<Option<(String, f32)>>,
    pub kb: KnowledgeBase,
    pub dynamic_vocab: Vec<String>,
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

        let csr = CsrGraph::from_brain_graph(&graph);
        Self {
            graph,
            csr,
            virtual_slots: vec![None; VIRTUAL_POOL_SIZE],
            kb: KnowledgeBase::load_or_starter("data/knowledge.ebk"),
            dynamic_vocab: Vec::new(),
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

        let csr = CsrGraph::from_brain_graph(&graph);
        Self {
            graph,
            csr,
            virtual_slots: vec![None; VIRTUAL_POOL_SIZE],
            kb: KnowledgeBase::load_or_starter("data/knowledge.ebk"),
            dynamic_vocab: Vec::new(),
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
                graph.nodes[modules.sensory_nodes[id]].label = Some(format!("sensory:{}", tok));
            }
            if id < modules.motor_nodes.len() {
                graph.nodes[modules.motor_nodes[id]].label = Some(format!("motor:{}", tok));
            }
        }

        let csr = CsrGraph::from_brain_graph(&graph);
        Self {
            graph,
            csr,
            virtual_slots: vec![None; VIRTUAL_POOL_SIZE],
            kb: KnowledgeBase::load_or_starter("data/knowledge.ebk"),
            dynamic_vocab: Vec::new(),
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

    pub fn clear_virtual_slots(&mut self) {
        for slot in &mut self.virtual_slots {
            *slot = None;
        }
    }

    /// Загружает расширенный словарь (до 32 768+ слов), CSR-ядро core.ebg и базу знаний knowledge.ebk.
    pub fn load_v2_runtime(&mut self, core_path: &str, kb_path: &str, vocab_path: &str) {
        if std::path::Path::new(core_path).exists() {
            if let Ok(csr) = CsrGraph::load_ebg(core_path) {
                self.csr = csr;
            }
        }
        self.kb = KnowledgeBase::load_or_starter(kb_path);
        if std::path::Path::new(vocab_path).exists() {
            if let Ok(text) = std::fs::read_to_string(vocab_path) {
                self.dynamic_vocab = text
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();

                let existing: std::collections::HashSet<String> = self
                    .graph
                    .nodes
                    .iter()
                    .filter_map(|n| n.label.clone())
                    .collect();
                for word in &self.dynamic_vocab {
                    let label = format!("sensory:{}", word);
                    if !existing.contains(&label) {
                        self.graph.add_node(
                            crate::core::graph::RegionType::Sensory,
                            1.0,
                            1,
                            0.8,
                            Some(label),
                        );
                    }
                }
            }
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
                self.graph.nodes[b]
                    .potential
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

        let label_a = self.graph.nodes[c1]
            .label
            .clone()
            .unwrap_or_else(|| format!("concept_{}", c1));
        let label_b = self.graph.nodes[c2]
            .label
            .clone()
            .unwrap_or_else(|| format!("concept_{}", c2));

        // 2. Lock Motor Cortex against premature ungrounded firing
        let orig_motor_thresholds: Vec<f32> = self
            .modules
            .motor_nodes
            .iter()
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
                Some(format!(
                    "[IMPASSE] Knowledge gap between '{}' and '{}'. Initiating Awake Associative Bridging...",
                    label_a, label_b
                )),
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
        let bridge_node = self
            .modules
            .find_bridge_node(&self.graph, c1, c2)
            .unwrap_or_else(|| self.modules.associative_nodes[0]);
        let label_bridge = self.graph.nodes[bridge_node]
            .label
            .clone()
            .unwrap_or_else(|| format!("bridge_{}", bridge_node));

        // 5. Form Hypothesis: Wire C1 -> Bridge -> C2
        self.awake_engine
            .wire_hypothesis_bridge(&mut self.graph, c1, bridge_node, c2, 1.2);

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
                Some(format!(
                    "[INSIGHT] Conceptual bridge synthesized: {} + {} -> {}",
                    label_a, label_b, label_bridge
                )),
                Some("chunk".to_string()),
            ));
            std::thread::sleep(std::time::Duration::from_millis(80));
        }

        Some(insight)
    }
}
