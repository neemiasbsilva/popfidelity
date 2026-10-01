use crate::distance::{emd, js_divergence, total_variation, wasserstein};
use crate::random::Stream;
use crate::stats::mean;

/// OpinionQA alignment of one question: `1 - W1 / (x_K - x_1)` with options at `positions`.
pub fn wasserstein_alignment(reference: &[f64], compared: &[f64], positions: &[f64]) -> f64 {
    let span = positions[positions.len() - 1] - positions[0];
    1.0 - wasserstein(reference, compared, positions) / span
}

/// OpinionQA steerability of one question: the best alignment over the steered distributions.
pub fn steerability(reference: &[f64], steered: &[Vec<f64>], positions: &[f64]) -> f64 {
    steered
        .iter()
        .map(|candidate| wasserstein_alignment(reference, candidate, positions))
        .fold(f64::NAN, f64::max)
}

/// OpinionQA consistency: the share of topics whose best-aligned group is the overall best group.
pub fn consistency(alignment: &[Vec<f64>]) -> (usize, f64) {
    if alignment.is_empty() || alignment[0].is_empty() {
        return (0, f64::NAN);
    }
    let groups = alignment[0].len();
    let overall: Vec<f64> = (0..groups)
        .map(|group| mean(&alignment.iter().map(|row| row[group]).collect::<Vec<f64>>()))
        .collect();
    let best = first_max(&overall);
    let matching = alignment
        .iter()
        .filter(|row| first_max(row) == best)
        .count();
    (best, matching as f64 / alignment.len() as f64)
}

fn first_max(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

/// GlobalOpinionQA similarity of one question: `1 - JS distance` in the given log base.
pub fn js_similarity(reference: &[f64], compared: &[f64], base: f64) -> f64 {
    1.0 - js_divergence(reference, compared, base).sqrt()
}

/// Total variation from a distribution to the uniform one, the Meister and SimBench baseline.
pub fn uniform_baseline(reference: &[f64]) -> f64 {
    let share = 1.0 / reference.len() as f64;
    let uniform = vec![share; reference.len()];
    total_variation(reference, &uniform)
}

/// Total variation from a distribution to all mass on its modal answer, Meister's majority baseline.
pub fn majority_baseline(reference: &[f64]) -> f64 {
    let mut modal = vec![0.0; reference.len()];
    modal[crate::distance::argmax(reference)] = 1.0;
    total_variation(reference, &modal)
}

/// SimBench score `100 (1 - TVD / TVD_uniform)`, per item or against the dataset-mean uniform distance.
pub fn simbench_score(model_tvd: &[f64], uniform_tvd: &[f64], per_item: bool) -> f64 {
    if per_item {
        let scores: Vec<f64> = model_tvd
            .iter()
            .zip(uniform_tvd)
            .map(|(model, uniform)| 100.0 * (1.0 - model / uniform))
            .collect();
        return mean(&scores);
    }
    let denominator = mean(uniform_tvd);
    let scores: Vec<f64> = model_tvd
        .iter()
        .map(|model| 100.0 * (1.0 - model / denominator))
        .collect();
    mean(&scores)
}

/// SubPOP noise floor: the mean unnormalised EMD between a distribution and its multinomial resamples.
pub fn resampling_floor(reference: &[f64], respondents: usize, draws: usize, seed: u64) -> f64 {
    if respondents == 0 || draws == 0 {
        return f64::NAN;
    }
    let distances: Vec<f64> = (0..draws)
        .map(|draw| {
            let counts = Stream::new(seed, draw as u64).multinomial(reference, respondents);
            let shares: Vec<f64> = counts
                .iter()
                .map(|&count| count as f64 / respondents as f64)
                .collect();
            emd(reference, &shares)
        })
        .collect();
    mean(&distances)
}

/// Share of questions whose distance is at most each threshold, the WorldValuesBench curve.
pub fn threshold_curve(distances: &[f64], thresholds: &[f64]) -> Vec<f64> {
    thresholds
        .iter()
        .map(|threshold| {
            let within = distances
                .iter()
                .filter(|&&value| value <= *threshold)
                .count();
            within as f64 / distances.len() as f64
        })
        .collect()
}
