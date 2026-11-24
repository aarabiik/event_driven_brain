use serde::{Deserialize, Serialize};

pub const TRAINING_CORPUS: &[&str] = &[
    "if A then B; if B then C; A -> B; B -> C; A -> C.\n",
    "rule: key opens door; door leads to goal.\n",
    "query: what opens door? answer: key.\n",
    "logic: X implies Y; Y implies Z; therefore X -> Z.\n",
    "pattern: alpha beta gamma; gamma follows beta.\n",
];

#[allow(dead_code)]
pub const TEST_PROMPTS: &[(&str, &str)] = &[
    ("if A then B; A -> ", "B; B -> C."),
    ("rule: key opens ", "door; door leads to goal."),
    ("query: what opens door? answer: ", "key."),
    ("logic: X implies Y; X -> ", "Y; therefore X -> Z."),
];

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceBenchmarkMetrics {
    pub accuracy_epoch_1: f32,
    pub accuracy_epoch_2: f32,
    pub accuracy_post_sleep: f32,
    pub level_1_chunks: usize,
    pub level_2_chunks: usize,
    pub completions: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct SequenceTask {
    pub corpus: Vec<String>,
}

impl SequenceTask {
    pub fn new() -> Self {
        Self {
            corpus: TRAINING_CORPUS.iter().map(|&s| s.to_string()).collect(),
        }
    }

    pub fn full_text(&self) -> String {
        self.corpus.join("")
    }
}
