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

    /// Дофаминовая обратная связь за связность: n-граммная оценка, отсутствие повторов и согласование.
    pub fn apply_coherence_reward(
        &mut self,
        tokens: &[String],
        ngram: &crate::lang::NgramModel,
        active_edges: &[usize],
    ) -> f32 {
        if tokens.is_empty() {
            return self.modules.dopamine;
        }
        let mut lm_sum = 0.0f32;
        let mut repeats = 0usize;
        for i in 0..tokens.len() {
            let p1 = if i >= 1 { Some(tokens[i - 1].as_str()) } else { None };
            let p2 = if i >= 2 { Some(tokens[i - 2].as_str()) } else { None };
            lm_sum += ngram.score_next(p2, p1, &tokens[i]);
            if i >= 1 && tokens[i] == tokens[i - 1] {
                repeats += 1;
            }
        }
        let avg_lm = lm_sum / tokens.len() as f32;
        let reward = if avg_lm > 0.5 && repeats == 0 {
            self.apply_critic_feedback(FeedbackKind::Praise, active_edges, &[]);
            1.85
        } else if repeats > 0 {
            self.apply_critic_feedback(FeedbackKind::BadStyle, active_edges, &[]);
            0.40
        } else {
            self.modules.dopamine = (self.modules.dopamine * 0.9 + 0.1).clamp(0.4, 1.85);
            self.modules.dopamine
        };
        reward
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

    #[test]
    fn test_coherence_reward_and_sleep_stability() {
        let mut brain = BrainSystem::new_grid();
        let ngram = crate::lang::NgramModel::from_lines(
            ["система работает хорошо", "система работает быстро"].into_iter(),
        );
        let good = vec!["система".to_string(), "работает".to_string(), "хорошо".to_string()];
        let dop = brain.apply_coherence_reward(&good, &ngram, &[]);
        assert!((dop - 1.85).abs() < 1e-5);

        let _report = brain.sleep();
        assert!(brain.csr.fatigue.iter().all(|&f| f == 0.0));
    }
}
