use std::collections::VecDeque;
use serde::{Deserialize, Serialize};

/// Represents a single conversational turn in working memory
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueTurn {
    pub user_query: String,
    pub user_concepts: Vec<String>,
    pub brain_response: String,
    pub brain_concepts: Vec<String>,
    pub timestamp_tick: usize,
}

/// Hippocampus working memory maintaining conversational continuity and context blending
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hippocampus {
    pub turns: VecDeque<DialogueTurn>,
    pub max_turns: usize,
    pub context_blend_weight: f32,
    pub decay_factor: f32,
}

impl Default for Hippocampus {
    fn default() -> Self {
        Self::new()
    }
}

impl Hippocampus {
    pub fn new() -> Self {
        Self {
            turns: VecDeque::with_capacity(8),
            max_turns: 6,
            context_blend_weight: 0.35,
            decay_factor: 0.70,
        }
    }

    /// Record a completed interaction into the episodic hippocampal buffer
    pub fn record_turn(
        &mut self,
        user_query: String,
        user_concepts: Vec<String>,
        brain_response: String,
        brain_concepts: Vec<String>,
        timestamp_tick: usize,
    ) {
        if self.turns.len() >= self.max_turns {
            self.turns.pop_front();
        }
        self.turns.push_back(DialogueTurn {
            user_query,
            user_concepts,
            brain_response,
            brain_concepts,
            timestamp_tick,
        });
    }

    /// Retrieve contextual concepts from recent dialogue turns with exponential recency weighting.
    /// Returns pairs of (concept_slug, injection_weight).
    pub fn get_context_concepts(&self) -> Vec<(String, f32)> {
        let mut result = Vec::new();
        let mut current_weight = self.context_blend_weight;

        // Traverse backwards from newest to oldest turn
        for turn in self.turns.iter().rev() {
            // Include both brain generated concepts and user concepts from recent turns
            for concept in &turn.brain_concepts {
                if !result.iter().any(|(c, _)| c == concept) && concept != "<EOS>" && concept != "<BOS>" {
                    result.push((concept.clone(), current_weight));
                }
            }
            for concept in &turn.user_concepts {
                if !result.iter().any(|(c, _)| c == concept) && concept != "<EOS>" && concept != "<BOS>" {
                    result.push((concept.clone(), current_weight * 0.85));
                }
            }
            current_weight *= self.decay_factor;
            if current_weight < 0.05 {
                break;
            }
        }

        result
    }

    pub fn clear(&mut self) {
        self.turns.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hippocampus_capacity_and_blending() {
        let mut hippo = Hippocampus::new();
        for i in 0..10 {
            hippo.record_turn(
                format!("query {}", i),
                vec![format!("c_{}", i)],
                format!("answer {}", i),
                vec![format!("ans_{}", i)],
                i,
            );
        }

        assert_eq!(hippo.turns.len(), 6);
        let ctx = hippo.get_context_concepts();
        assert!(!ctx.is_empty());
        // Most recent turn concepts must have weight close to 0.35
        assert_eq!(ctx[0].0, "ans_9");
        assert!((ctx[0].1 - 0.35).abs() < 1e-4);
    }
}
