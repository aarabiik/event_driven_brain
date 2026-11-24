use std::collections::{HashMap, VecDeque};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::core::event_bus::EventBus;

pub const VOCAB_SIZE: usize = 256;

#[inline]
pub fn fnv1a_hash_char(c: char, seed: u64) -> u64 {
    let mut hash = 0xcbf29ce484222325u64 ^ seed;
    let mut buf = [0u8; 4];
    let encoded = c.encode_utf8(&mut buf);
    for &byte in encoded.as_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextStreamCodec {
    pub char_to_id_map: HashMap<char, u32>,
    pub id_to_char_map: HashMap<u32, char>,
    pub vocab: Vec<char>,
    pub max_context_len: usize,
    pub context_decay: f32,
    pub context_buffer: VecDeque<char>,
}

impl Default for TextStreamCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl TextStreamCodec {
    pub fn new() -> Self {
        let mut codec = Self {
            char_to_id_map: HashMap::with_capacity(512),
            id_to_char_map: HashMap::with_capacity(512),
            vocab: Vec::with_capacity(512),
            max_context_len: 5,
            context_decay: 0.70,
            context_buffer: VecDeque::with_capacity(8),
        };

        // Pre-populate with standard ASCII control and printable chars
        codec.get_or_register_char('\n');
        codec.get_or_register_char(' ');
        for b in 33u8..=126u8 {
            codec.get_or_register_char(b as char);
        }

        codec
    }

    /// Dynamically register a character if not yet known
    pub fn get_or_register_char(&mut self, c: char) -> u32 {
        if let Some(&id) = self.char_to_id_map.get(&c) {
            return id;
        }
        let id = self.vocab.len() as u32;
        self.char_to_id_map.insert(c, id);
        self.id_to_char_map.insert(id, c);
        self.vocab.push(c);
        id
    }

    #[inline]
    pub fn char_to_id(&self, c: char) -> usize {
        self.char_to_id_map.get(&c).copied().unwrap_or(0) as usize
    }

    #[inline]
    pub fn id_to_char(&self, id: usize) -> char {
        self.id_to_char_map.get(&(id as u32)).copied().unwrap_or('?')
    }

    pub fn reset_context(&mut self) {
        self.context_buffer.clear();
    }

    /// Push a character to the short-term working memory context buffer
    pub fn push_context(&mut self, c: char) {
        self.get_or_register_char(c);
        self.context_buffer.push_back(c);
        if self.context_buffer.len() > self.max_context_len {
            self.context_buffer.pop_front();
        }
    }

    /// Deterministic Sparse Feature Hashing: any Unicode char -> 3 unique sensory neurons with delays 0, 1, 2
    pub fn get_sparse_triad(&self, c: char, num_sensory: usize) -> [(usize, u32, f32); 3] {
        let n_sensory = num_sensory.max(3);

        let h1 = (fnv1a_hash_char(c, 0x100000001b3) as usize) % n_sensory;

        let mut h2 = (fnv1a_hash_char(c, 0x811c9dc5) as usize) % n_sensory;
        if h2 == h1 {
            h2 = (h1 + 1) % n_sensory;
        }

        let mut h3 = (fnv1a_hash_char(c, 0xdeadbeefcafebabe) as usize) % n_sensory;
        if h3 == h1 || h3 == h2 {
            h3 = (h2 + 1) % n_sensory;
            if h3 == h1 {
                h3 = (h3 + 1) % n_sensory;
            }
        }

        [
            (h1, 0, 1.4), // Primary burst at delay 0
            (h2, 1, 1.1), // Secondary echo at delay 1
            (h3, 2, 0.9), // Tertiary chord at delay 2
        ]
    }

    /// Encode input character + fading working memory context into the event bus
    pub fn encode_char_to_bus(
        &mut self,
        c: char,
        event_bus: &mut EventBus,
        sensory_nodes: &[usize],
    ) {
        let current_tick = event_bus.current_tick;
        let num_sensory = sensory_nodes.len().max(1);

        // Register in dynamic vocabulary
        self.get_or_register_char(c);

        // 1. Primary character encoding (dominant signal)
        let triad = self.get_sparse_triad(c, num_sensory);
        for &(s_idx, delay, weight) in &triad {
            let target_node = sensory_nodes[s_idx % num_sensory];
            event_bus.schedule_spike(current_tick + delay as u64, target_node, weight, None);
        }

        // 2. Temporal Context Buffer encoding (decaying working memory background echoes)
        let mut decay = self.context_decay;
        for &ctx_char in self.context_buffer.iter().rev() {
            let ctx_triad = self.get_sparse_triad(ctx_char, num_sensory);
            for &(s_idx, delay, weight) in &ctx_triad {
                let target_node = sensory_nodes[s_idx % num_sensory];
                event_bus.schedule_spike(
                    current_tick + (delay as u64) + 1,
                    target_node,
                    weight * decay,
                    None,
                );
            }
            decay *= self.context_decay;
        }

        // Update short-term context
        self.push_context(c);
    }

    /// Decode Motor Cortex spike counts into predicted next character
    pub fn decode_motor_spikes(
        &self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
    ) -> char {
        self.decode_motor_spikes_masked(motor_spikes, motor_nodes, temperature, None)
    }

    /// Decode Motor Cortex spike counts with optional token suppression
    pub fn decode_motor_spikes_masked(
        &self,
        motor_spikes: &[usize],
        motor_nodes: &[usize],
        temperature: f32,
        suppress: Option<char>,
    ) -> char {
        if motor_nodes.is_empty() {
            return ' ';
        }

        let mut counts = vec![0.0f32; motor_nodes.len()];
        for &spike_node in motor_spikes {
            if let Some(pos) = motor_nodes.iter().position(|&m| m == spike_node) {
                counts[pos] += 1.0;
            }
        }

        if let Some(sup) = suppress {
            let sup_id = self.char_to_id(sup) % motor_nodes.len();
            counts[sup_id] = 0.0;
        }

        let sum: f32 = counts.iter().sum();
        if sum <= 0.0 {
            // Fallback: pick random known character from vocab
            let mut rng = rand::thread_rng();
            let limit = self.vocab.len().max(1);
            let rnd_idx = rng.gen_range(0..limit);
            return self.id_to_char(rnd_idx);
        }

        let selected_idx = if temperature <= 0.05 {
            // Greedy Winner-Take-All
            let mut best_idx = 0;
            let mut best_val = -1.0;
            for (idx, &v) in counts.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            best_idx
        } else {
            // Temperature / Softmax sampling
            let max_val = counts.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = counts.iter().map(|&v| ((v - max_val) / temperature).exp()).collect();
            let exp_sum: f32 = exps.iter().sum();

            let mut rng = rand::thread_rng();
            let mut sample_point = rng.gen_range(0.0..exp_sum);
            let mut chosen = 0;

            for (idx, &exp_v) in exps.iter().enumerate() {
                if sample_point <= exp_v {
                    chosen = idx;
                    break;
                }
                sample_point -= exp_v;
            }
            chosen
        };

        self.id_to_char(selected_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codec_reversibility() {
        let mut codec = TextStreamCodec::new();
        let test_chars = ['a', 'Z', '0', '!', '\n', ' ', '?', ';', '='];

        for &c in &test_chars {
            let id = codec.get_or_register_char(c) as usize;
            let reconstructed = codec.id_to_char(id);
            assert_eq!(c, reconstructed, "Character mapping must be reversible for '{}'", c);
        }
    }

    #[test]
    fn test_context_buffer_decay() {
        let mut codec = TextStreamCodec::new();
        codec.push_context('h');
        codec.push_context('e');
        codec.push_context('l');
        codec.push_context('l');
        codec.push_context('o');
        codec.push_context('!');

        // Max context length is 5, so 'h' should have been evicted
        assert_eq!(codec.context_buffer.len(), 5);
        assert_eq!(codec.context_buffer.front().copied(), Some('e'));
        assert_eq!(codec.context_buffer.back().copied(), Some('!'));

        codec.reset_context();
        assert_eq!(codec.context_buffer.len(), 0);
    }

    #[test]
    fn test_sparse_temporal_triad_distinctness() {
        let codec = TextStreamCodec::new();
        let triad_a = codec.get_sparse_triad('a', 256);
        let triad_b = codec.get_sparse_triad('b', 256);

        assert_ne!(triad_a, triad_b);
        assert_eq!(triad_a[0].1, 0); // delay 0
        assert_eq!(triad_a[1].1, 1); // delay 1
        assert_eq!(triad_a[2].1, 2); // delay 2

        // Verify all 3 sensory indices are distinct
        assert_ne!(triad_a[0].0, triad_a[1].0);
        assert_ne!(triad_a[1].0, triad_a[2].0);
        assert_ne!(triad_a[0].0, triad_a[2].0);
    }

    #[test]
    fn test_utf8_cyrillic_and_code_codec() {
        let mut codec = TextStreamCodec::new();
        let test_phrase = "Привет, мир! Rust + ИИ = 100% 🚀";

        for c in test_phrase.chars() {
            let id = codec.get_or_register_char(c) as usize;
            let decoded = codec.id_to_char(id);
            assert_eq!(c, decoded, "Failed reversible decoding for char '{}'", c);

            let triad = codec.get_sparse_triad(c, 256);
            assert_ne!(triad[0].0, triad[1].0);
            assert_ne!(triad[1].0, triad[2].0);
            assert_ne!(triad[0].0, triad[2].0);
            assert!(triad[0].0 < 256);
            assert!(triad[1].0 < 256);
            assert!(triad[2].0 < 256);
        }

        // Verify dictionary size expanded
        assert!(codec.vocab.len() > 100);
    }
}
