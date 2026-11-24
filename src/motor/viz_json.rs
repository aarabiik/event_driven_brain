use crate::cortex::BrainSystem;
use crate::viz::server::TelemetrySnapshot;

impl BrainSystem {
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

        let nodes = self
            .graph
            .nodes
            .iter()
            .enumerate()
            .map(|(id, n)| crate::viz::server::NodeDto {
                id,
                region: format!("{:?}", n.region),
                label: n.label.clone().unwrap_or_else(|| format!("node_{}", id)),
                level: n.abstraction_level,
                potential: n.potential,
                threshold: n.threshold,
                is_firing: fired_set.contains(&id),
            })
            .collect();

        // Sample up to 350 active/weighted synapses for smooth 60fps WebGL rendering
        let mut synapses: Vec<crate::viz::server::SynapseDto> = self
            .graph
            .synapses
            .iter()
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

        let spikes: Vec<crate::viz::server::SpikeDto> = fired_nodes
            .iter()
            .map(|&id| crate::viz::server::SpikeDto {
                from: None,
                to: id,
                weight: 1.0,
                is_chunked: self.graph.nodes[id].is_abstract,
            })
            .collect();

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
}
