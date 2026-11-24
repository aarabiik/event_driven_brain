use std::collections::{HashSet, VecDeque};

use crate::lang::{Gender, MorphEngine, Number};
pub use crate::plasticity::hippocampus::Hippocampus;

#[derive(Debug, Clone)]
pub struct EpisodeTrace {
    pub turn: u32,
    pub concepts: Vec<u32>,
    pub active_edges: Vec<u32>,
    pub entities: Vec<String>,
    pub dopamine: f32,
    pub salience: f32,
}

#[derive(Debug, Clone)]
pub struct HippocampusMemory {
    pub capacity: usize,
    pub episodes: VecDeque<EpisodeTrace>,
}

impl Default for HippocampusMemory {
    fn default() -> Self {
        Self::new(32)
    }
}

impl HippocampusMemory {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            episodes: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn record_episode(&mut self, ep: EpisodeTrace) {
        if self.episodes.len() >= self.capacity {
            self.episodes.pop_front();
        }
        self.episodes.push_back(ep);
    }

    /// Находит топ-3 релевантных эпизода и даёт подпороговую деполяризацию (+0.15) связанным концептам.
    pub fn prime_cortex(&self, current_concepts: &[u32], potentials: &mut [f32]) {
        if current_concepts.is_empty() || self.episodes.is_empty() {
            return;
        }
        let cur_set: HashSet<u32> = current_concepts.iter().copied().collect();
        let mut scored: Vec<(usize, f32)> = self
            .episodes
            .iter()
            .enumerate()
            .filter_map(|(idx, ep)| {
                let overlap = ep.concepts.iter().filter(|c| cur_set.contains(c)).count();
                if overlap > 0 {
                    Some((idx, overlap as f32 * ep.salience.max(0.1)))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, _) in scored.into_iter().take(3) {
            for &c in &self.episodes[idx].concepts {
                let c_idx = c as usize;
                if c_idx < potentials.len() {
                    potentials[c_idx] += 0.15;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EntityTracker {
    pub recent_entities: VecDeque<(String, Gender, Number)>,
}

impl EntityTracker {
    pub fn new() -> Self {
        Self {
            recent_entities: VecDeque::with_capacity(16),
        }
    }

    pub fn observe(&mut self, word: &str) {
        let (pos, gender, number) = MorphEngine::analyze(word);
        if matches!(pos, crate::lang::Pos::Noun) && word.chars().count() >= 3 {
            if self.recent_entities.len() >= 16 {
                self.recent_entities.pop_front();
            }
            self.recent_entities.push_back((word.to_string(), gender, number));
        }
    }

    pub fn resolve_pronoun(&self, pronoun: &str) -> Option<&str> {
        let lower = pronoun.to_lowercase();
        let target = match lower.as_str() {
            "он" => Some((Gender::Masc, Number::Sing)),
            "она" => Some((Gender::Fem, Number::Sing)),
            "оно" | "это" => Some((Gender::Neut, Number::Sing)),
            "они" => None,
            _ => return None,
        };

        self.recent_entities
            .iter()
            .rev()
            .find(|(_, g, n)| match target {
                Some((tg, tn)) => *g == tg && *n == tn,
                None => *n == Number::Plur,
            })
            .map(|(w, _, _)| w.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hippocampus_memory_prime_cortex() {
        let mut mem = HippocampusMemory::new(32);
        mem.record_episode(EpisodeTrace {
            turn: 1,
            concepts: vec![10, 20, 30],
            active_edges: vec![1, 2],
            entities: vec!["система".to_string()],
            dopamine: 1.0,
            salience: 1.5,
        });

        let mut potentials = vec![0.0f32; 64];
        mem.prime_cortex(&[10], &mut potentials);
        assert!((potentials[20] - 0.15).abs() < 1e-5);
        assert!((potentials[30] - 0.15).abs() < 1e-5);
    }

    #[test]
    fn test_entity_tracker_pronoun_resolution() {
        let mut tracker = EntityTracker::new();
        tracker.observe("система");
        tracker.observe("алгоритм");
        assert_eq!(tracker.resolve_pronoun("она"), Some("система"));
        assert_eq!(tracker.resolve_pronoun("он"), Some("алгоритм"));
    }
}
