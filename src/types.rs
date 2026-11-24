use rand::Rng;

/// Top-K Temperature Weighted Sampling across candidates, returning (item, score)
pub(crate) fn sample_top_k_with_scores<T: Clone>(
    mut candidates: Vec<(T, f32)>,
    k: usize,
    temp: f32,
    n_samples: usize,
) -> Vec<(T, f32)> {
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
#[allow(dead_code)]
pub(crate) fn sample_top_k<T: Clone>(
    candidates: Vec<(T, f32)>,
    k: usize,
    temp: f32,
    n_samples: usize,
) -> Vec<T> {
    sample_top_k_with_scores(candidates, k, temp, n_samples)
        .into_iter()
        .map(|(item, _)| item)
        .collect()
}

#[allow(dead_code)]
pub(crate) fn _old_sample_unused<T: Clone>(_c: Vec<(T, f32)>) {}
