with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Update sample_top_k to have sample_top_k_with_scores
old_sample = """/// Top-K Temperature Weighted Sampling across candidates with w_eff and STD fatigue
fn sample_top_k<T: Clone>(mut candidates: Vec<(T, f32)>, k: usize, temp: f32, n_samples: usize) -> Vec<T> {"""

new_sample = """/// Top-K Temperature Weighted Sampling across candidates, returning (item, score)
fn sample_top_k_with_scores<T: Clone>(mut candidates: Vec<(T, f32)>, k: usize, temp: f32, n_samples: usize) -> Vec<(T, f32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let take_k = k.min(candidates.len());
    let k_slice = &candidates[..take_k];
    if k_slice.is_empty() {
        return Vec::new();
    }
    if k_slice.len() == 1 || temp <= 0.01 {
        return k_slice.iter().take(n_samples).cloned().collect();
    }

    let max_score = k_slice[0].1;
    let exp_scores: Vec<f32> = k_slice
        .iter()
        .map(|(_, s)| ((s - max_score) / temp).exp())
        .collect();
    let sum_exp: f32 = exp_scores.iter().sum();
    let probs: Vec<f32> = exp_scores.iter().map(|&e| e / sum_exp.max(1e-6)).collect();

    let mut rng = rand::thread_rng();
    let mut chosen = Vec::with_capacity(n_samples);
    let mut available: Vec<((T, f32), f32)> = k_slice.iter().cloned().zip(probs).collect();

    for _ in 0..n_samples.min(available.len()) {
        let r: f32 = rng.gen_range(0.0..1.0);
        let mut acc = 0.0f32;
        let mut pick_idx = 0;
        for (i, (_, p)) in available.iter().enumerate() {
            acc += p;
            if r <= acc || i == available.len() - 1 {
                pick_idx = i;
                break;
            }
        }
        chosen.push(available[pick_idx].0.clone());
        available.remove(pick_idx);
        let rem_sum: f32 = available.iter().map(|(_, p)| *p).sum();
        if rem_sum > 1e-6 {
            for item in &mut available {
                item.1 /= rem_sum;
            }
        }
    }
    chosen
}

/// Top-K Temperature Weighted Sampling across candidates with w_eff and STD fatigue
fn sample_top_k<T: Clone>(candidates: Vec<(T, f32)>, k: usize, temp: f32, n_samples: usize) -> Vec<T> {
    sample_top_k_with_scores(candidates, k, temp, n_samples)
        .into_iter()
        .map(|(item, _)| item)
        .collect()
}

fn _old_sample_unused<T: Clone>(_c: Vec<(T, f32)>) {"""

# Find the end of original sample_top_k
start_idx = text.find(old_sample)
assert start_idx != -1, "old_sample start not found"
end_marker = "chosen\n}"
end_idx = text.find(end_marker, start_idx) + len(end_marker)

text = text[:start_idx] + new_sample + "\n}\n" + text[end_idx:]

# 2. Update Layer 1 beam creation with true opener score
target_openers = """        // Top-K (5) Temperature Sampling (T = 0.65) to seed 4 beams
        let sampled_openers = sample_top_k(deduplicated_start_scores, 5, 0.65, 4);
        let mut beams: Vec<ThoughtBeam> = Vec::with_capacity(4);
        for sc in sampled_openers {
            let sc_id = codec.concept_to_id(sc);
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            beams.push(ThoughtBeam {
                concepts: vec![sc],
                motor_nodes: vec![mnode],
                cumulative_score: 1.0,
                finished: false,
            });
        }"""

replacement_openers = """        // Top-K (5) Temperature Sampling (T = 0.65) to seed 4 beams with true neural scores
        let sampled_openers = sample_top_k_with_scores(deduplicated_start_scores, 5, 0.65, 4);
        let mut beams: Vec<ThoughtBeam> = Vec::with_capacity(4);
        for (sc, opener_score) in sampled_openers {
            let sc_id = codec.concept_to_id(sc);
            let mnode = self.modules.motor_nodes[sc_id % self.modules.motor_nodes.len()];
            beams.push(ThoughtBeam {
                concepts: vec![sc],
                motor_nodes: vec![mnode],
                cumulative_score: opener_score,
                finished: false,
            });
        }"""

assert target_openers in text, "target_openers not found"
text = text.replace(target_openers, replacement_openers, 1)

# 3. Update Layer 2 candidate expansion with cand_score
target_layer2 = """                // Sample top candidates for this beam using Top-K (5) at T = 0.65
                let top_candidates = sample_top_k(deduplicated_candidate_scores, 5, 0.65, 2);

                for (cand, cand_mnode) in top_candidates {
                    let mut new_concepts = beam.concepts.clone();
                    new_concepts.push(cand);
                    let mut new_mnodes = beam.motor_nodes.clone();
                    new_mnodes.push(cand_mnode);
                    let is_end = cand.starts_with("phr_end_") || (depth >= max_cascade_depth);

                    candidate_branches.push(ThoughtBeam {
                        concepts: new_concepts,
                        motor_nodes: new_mnodes,
                        cumulative_score: beam.cumulative_score + 1.0,
                        finished: is_end,
                    });
                }"""

replacement_layer2 = """                // Sample top candidates for this beam using Top-K (5) at T = 0.65 with neural scores
                let top_candidates = sample_top_k_with_scores(deduplicated_candidate_scores, 5, 0.65, 2);

                for ((cand, cand_mnode), cand_score) in top_candidates {
                    let mut new_concepts = beam.concepts.clone();
                    new_concepts.push(cand);
                    let mut new_mnodes = beam.motor_nodes.clone();
                    new_mnodes.push(cand_mnode);
                    let is_end = cand.starts_with("phr_end_") || (depth >= max_cascade_depth);

                    candidate_branches.push(ThoughtBeam {
                        concepts: new_concepts,
                        motor_nodes: new_mnodes,
                        cumulative_score: beam.cumulative_score + cand_score,
                        finished: is_end,
                    });
                }"""

assert target_layer2 in text, "target_layer2 not found"
text = text.replace(target_layer2, replacement_layer2, 1)

with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated beam tracking to true neural cumulative scores!")
