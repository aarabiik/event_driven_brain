pub mod awake;
pub mod hippocampus;
pub mod sleep;

use crate::cortex::BrainSystem;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedbackKind {
    Praise,
    BadStyle,
    BadFact,
}

impl BrainSystem {
    pub fn sleep(&mut self) -> sleep::SleepPhaseReport {
        let report = self.sleep_engine.execute_sleep_phase(
            &mut self.graph,
            &mut self.event_bus,
            &mut self.modules,
        );
        self.csr.consolidate_sleep();
        report
    }

    /// Online Sequence STDP: обновляет исключительно overlay_delta с ограничением |delta| <= 300.
    pub fn apply_online_stdp(&mut self, active_edges: &[usize], delta_q: i16) {
        for &e in active_edges {
            if e < self.csr.overlay_delta.len() {
                let updated = (self.csr.overlay_delta[e] as i32 + delta_q as i32).clamp(-300, 300);
                self.csr.overlay_delta[e] = updated as i16;
            }
        }
    }

    /// Раздельный Critic: Praise (185%), BadStyle (40% + fatigue стиля), BadFact (40% + штраф KB).
    pub fn apply_critic_feedback(
        &mut self,
        kind: FeedbackKind,
        active_edges: &[usize],
        response_nodes: &[usize],
    ) {
        match kind {
            FeedbackKind::Praise => {
                self.modules.dopamine = 1.85;
                self.apply_online_stdp(active_edges, 24);
            }
            FeedbackKind::BadStyle => {
                self.modules.dopamine = 0.40;
                self.apply_online_stdp(active_edges, -20);
                for &n in response_nodes {
                    if n < self.csr.fatigue.len() {
                        self.csr.fatigue[n] = 0.85;
                    }
                }
            }
            FeedbackKind::BadFact => {
                self.modules.dopamine = 0.40;
                self.apply_online_stdp(active_edges, -24);
                for &n in response_nodes {
                    if n < self.csr.fatigue.len() {
                        self.csr.fatigue[n] = 0.85;
                    }
                }
                self.kb.user_segment.append_fact(
                    0,
                    0,
                    0,
                    0.1,
                    "Negative feedback: fact rejected by user".to_string(),
                );
            }
        }
    }

    /// Безопасный Sleep с атомарной записью во временный файл .ebg.new.
    pub fn safe_sleep_and_save(&mut self, ebg_path: &str) -> std::io::Result<sleep::SleepPhaseReport> {
        let report = self.sleep();
        let tmp_path = format!("{}.new", ebg_path);
        if let Some(parent) = std::path::Path::new(&tmp_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        self.csr.save_ebg(&tmp_path)?;
        std::fs::rename(&tmp_path, ebg_path)?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_critic_bad_style_vs_bad_fact() {
        let mut brain = BrainSystem::new_grid();
        let before_facts = brain.kb.user_segment.passages.len();

        brain.apply_critic_feedback(FeedbackKind::BadStyle, &[], &[0]);
        assert!((brain.modules.dopamine - 0.40).abs() < 1e-5);
        assert!((brain.csr.fatigue[0] - 0.85).abs() < 1e-5);
        assert_eq!(brain.kb.user_segment.passages.len(), before_facts);

        brain.apply_critic_feedback(FeedbackKind::BadFact, &[], &[1]);
        assert!((brain.csr.fatigue[1] - 0.85).abs() < 1e-5);
        assert_eq!(brain.kb.user_segment.passages.len(), before_facts + 1);

        brain.apply_critic_feedback(FeedbackKind::Praise, &[], &[]);
        assert!((brain.modules.dopamine - 1.85).abs() < 1e-5);
    }
}
