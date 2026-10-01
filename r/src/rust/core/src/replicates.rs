use crate::special::student_t_ppf;
use crate::stats::{mean, standard_deviation};

/// Half-widths of t intervals from one pooled run-to-run deviation, as the Population Fidelity replicates use.
pub fn pooled_t_interval(deviations: &[f64], runs: &[f64], confidence: f64) -> Vec<f64> {
    let freedom: Vec<f64> = deviations
        .iter()
        .zip(runs)
        .map(|(deviation, count)| {
            if deviation.is_nan() {
                0.0
            } else {
                (count - 1.0).max(0.0)
            }
        })
        .collect();
    let total: f64 = freedom.iter().sum();
    if total <= 0.0 {
        return vec![f64::NAN; deviations.len()];
    }
    let mut weighted = 0.0;
    for (deviation, df) in deviations.iter().zip(&freedom) {
        if *df > 0.0 {
            weighted += df * deviation * deviation;
        }
    }
    let pooled = (weighted / total).sqrt();
    let quantile = student_t_ppf((1.0 + confidence) / 2.0, total);
    runs.iter()
        .zip(&freedom)
        .map(|(count, df)| {
            if *df > 0.0 {
                quantile * pooled / count.sqrt()
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Mean and t-interval half-width of a few run values: `t(1 - a/2, n - 1) s / sqrt(n)`.
pub fn mean_interval(values: &[f64], confidence: f64) -> (f64, f64) {
    let finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let count = finite.len();
    let centre = mean(&finite);
    if count < 2 {
        return (centre, f64::NAN);
    }
    let quantile = student_t_ppf((1.0 + confidence) / 2.0, count as f64 - 1.0);
    (
        centre,
        quantile * standard_deviation(&finite, 1) / (count as f64).sqrt(),
    )
}
