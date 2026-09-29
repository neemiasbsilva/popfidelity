use crate::error::{Error, Result};
use crate::panel::Panel;

/// Default smoothing added to every share before a KL divergence, as the Machine Bias code does.
pub const KL_SMOOTHING: f64 = 1e-9;

/// Default kernel bandwidth, in option steps, of the maximum mean discrepancy.
pub const MMD_BANDWIDTH: f64 = 1.0;

/// A distance, divergence or summary between two answer distributions.
#[derive(Debug, Clone, PartialEq)]
pub enum Metric {
    Nemd,
    Emd,
    Wasserstein { positions: Vec<f64> },
    NormalisedWasserstein { positions: Vec<f64> },
    TotalVariation,
    KullbackLeibler { epsilon: f64, base: f64 },
    JensenShannonDivergence { base: f64 },
    JensenShannonDistance { base: f64 },
    Hellinger,
    BhattacharyyaCoefficient,
    BhattacharyyaDistance,
    KolmogorovSmirnov,
    CramerVonMises,
    EnergyDistance { positions: Vec<f64> },
    Mmd { bandwidth: f64 },
    ChiSquareDivergence,
    MeanDifference { positions: Vec<f64> },
    RescaledSquaredMeanDifference { positions: Vec<f64> },
    SdRatio { positions: Vec<f64> },
    TopAgreement,
}

/// Optional settings a metric may read, by name, from Python or R keyword arguments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetricSettings {
    pub epsilon: Option<f64>,
    pub base: Option<f64>,
    pub bandwidth: Option<f64>,
    pub positions: Option<Vec<f64>>,
}

/// Names accepted by `Metric::from_name`, in registry order.
pub const METRIC_NAMES: [&str; 20] = [
    "nemd",
    "emd",
    "wasserstein",
    "normalised_wasserstein",
    "total_variation",
    "kl",
    "js_divergence",
    "js_distance",
    "hellinger",
    "bhattacharyya_coefficient",
    "bhattacharyya_distance",
    "kolmogorov_smirnov",
    "cramer_von_mises",
    "energy_distance",
    "mmd",
    "chi_square_divergence",
    "mean_difference",
    "rescaled_squared_mean_difference",
    "sd_ratio",
    "top_agreement",
];

fn unit_positions(options: usize) -> Vec<f64> {
    (0..options).map(|index| index as f64).collect()
}

impl Metric {
    /// Resolves a metric by registry name, filling unset settings with the documented defaults.
    pub fn from_name(name: &str, settings: &MetricSettings, options: usize) -> Result<Metric> {
        let positions = || -> Result<Vec<f64>> {
            let positions = settings
                .positions
                .clone()
                .unwrap_or_else(|| unit_positions(options));
            if positions.len() != options {
                return Err(Error::Mismatch(format!(
                    "{} positions for {} options",
                    positions.len(),
                    options
                )));
            }
            if positions.windows(2).any(|pair| pair[1] <= pair[0]) {
                return Err(Error::Mismatch("positions must increase strictly".into()));
            }
            Ok(positions)
        };
        let base = settings.base.unwrap_or(2.0);
        if base <= 0.0 || base == 1.0 {
            return Err(Error::InvalidValue {
                what: "logarithm base",
                value: base,
            });
        }
        let metric = match name {
            "nemd" => Metric::Nemd,
            "emd" => Metric::Emd,
            "wasserstein" => Metric::Wasserstein {
                positions: positions()?,
            },
            "normalised_wasserstein" => Metric::NormalisedWasserstein {
                positions: positions()?,
            },
            "total_variation" => Metric::TotalVariation,
            "kl" => Metric::KullbackLeibler {
                epsilon: settings.epsilon.unwrap_or(KL_SMOOTHING),
                base,
            },
            "js_divergence" => Metric::JensenShannonDivergence { base },
            "js_distance" => Metric::JensenShannonDistance { base },
            "hellinger" => Metric::Hellinger,
            "bhattacharyya_coefficient" => Metric::BhattacharyyaCoefficient,
            "bhattacharyya_distance" => Metric::BhattacharyyaDistance,
            "kolmogorov_smirnov" => Metric::KolmogorovSmirnov,
            "cramer_von_mises" => Metric::CramerVonMises,
            "energy_distance" => Metric::EnergyDistance {
                positions: positions()?,
            },
            "mmd" => Metric::Mmd {
                bandwidth: settings.bandwidth.unwrap_or(MMD_BANDWIDTH),
            },
            "chi_square_divergence" => Metric::ChiSquareDivergence,
            "mean_difference" => Metric::MeanDifference {
                positions: positions()?,
            },
            "rescaled_squared_mean_difference" => Metric::RescaledSquaredMeanDifference {
                positions: positions()?,
            },
            "sd_ratio" => Metric::SdRatio {
                positions: positions()?,
            },
            "top_agreement" => Metric::TopAgreement,
            other => {
                return Err(Error::UnknownName {
                    kind: "metric",
                    name: other.to_string(),
                });
            }
        };
        Ok(metric)
    }

    /// The value of the metric between a reference distribution `p` and a compared distribution `q`.
    pub fn between(&self, reference: &[f64], compared: &[f64]) -> f64 {
        match self {
            Metric::Nemd => nemd(reference, compared),
            Metric::Emd => emd(reference, compared),
            Metric::Wasserstein { positions } => wasserstein(reference, compared, positions),
            Metric::NormalisedWasserstein { positions } => {
                wasserstein(reference, compared, positions)
                    / (positions[positions.len() - 1] - positions[0])
            }
            Metric::TotalVariation => total_variation(reference, compared),
            Metric::KullbackLeibler { epsilon, base } => {
                kl_divergence(reference, compared, *epsilon, *base)
            }
            Metric::JensenShannonDivergence { base } => js_divergence(reference, compared, *base),
            Metric::JensenShannonDistance { base } => {
                js_divergence(reference, compared, *base).sqrt()
            }
            Metric::Hellinger => hellinger(reference, compared),
            Metric::BhattacharyyaCoefficient => bhattacharyya_coefficient(reference, compared),
            Metric::BhattacharyyaDistance => -bhattacharyya_coefficient(reference, compared).ln(),
            Metric::KolmogorovSmirnov => kolmogorov_smirnov(reference, compared),
            Metric::CramerVonMises => cramer_von_mises(reference, compared),
            Metric::EnergyDistance { positions } => energy_distance(reference, compared, positions),
            Metric::Mmd { bandwidth } => mmd(reference, compared, *bandwidth),
            Metric::ChiSquareDivergence => chi_square_divergence(reference, compared),
            Metric::MeanDifference { positions } => {
                (mean_position(compared, positions) - mean_position(reference, positions)).abs()
            }
            Metric::RescaledSquaredMeanDifference { positions } => {
                let span = positions[positions.len() - 1] - positions[0];
                ((mean_position(compared, positions) - mean_position(reference, positions)) / span)
                    .powi(2)
            }
            Metric::SdRatio { positions } => {
                sd_position(compared, positions) / sd_position(reference, positions)
            }
            Metric::TopAgreement => {
                if argmax(reference) == argmax(compared) {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Normalised earth mover's distance on an ordinal scale: the L1 distance between CDFs over `K - 1`.
pub fn nemd(reference: &[f64], compared: &[f64]) -> f64 {
    emd(reference, compared) / (reference.len() as f64 - 1.0)
}

/// Earth mover's distance with unit spacing: the L1 distance between cumulative distributions.
pub fn emd(reference: &[f64], compared: &[f64]) -> f64 {
    let mut cumulative = 0.0;
    let mut total = 0.0;
    for (a, b) in reference.iter().zip(compared) {
        cumulative += a - b;
        total += cumulative.abs();
    }
    total
}

/// One-dimensional Wasserstein-1 distance with options placed at `positions`.
pub fn wasserstein(reference: &[f64], compared: &[f64], positions: &[f64]) -> f64 {
    let mut cumulative = 0.0;
    let mut total = 0.0;
    for index in 0..reference.len() - 1 {
        cumulative += reference[index] - compared[index];
        total += cumulative.abs() * (positions[index + 1] - positions[index]);
    }
    total
}

/// Total variation distance: half the L1 distance between the distributions.
pub fn total_variation(reference: &[f64], compared: &[f64]) -> f64 {
    let mut total = 0.0;
    for (a, b) in reference.iter().zip(compared) {
        total += (a - b).abs();
    }
    total / 2.0
}

fn smoothed(values: &[f64], epsilon: f64) -> Vec<f64> {
    let shifted: Vec<f64> = values.iter().map(|value| value + epsilon).collect();
    let mut total = 0.0;
    for value in &shifted {
        total += value;
    }
    shifted.iter().map(|value| value / total).collect()
}

/// Kullback-Leibler divergence `KL(p || q)` after adding `epsilon` to every share, in the given log base.
pub fn kl_divergence(reference: &[f64], compared: &[f64], epsilon: f64, base: f64) -> f64 {
    let left = smoothed(reference, epsilon);
    let right = smoothed(compared, epsilon);
    let mut total = 0.0;
    for (a, b) in left.iter().zip(&right) {
        total += a * (a / b).ln();
    }
    total / base.ln()
}

/// Jensen-Shannon divergence in the given log base, clipped to its range.
pub fn js_divergence(reference: &[f64], compared: &[f64], base: f64) -> f64 {
    let mut left = 0.0;
    let mut right = 0.0;
    for (&a, &b) in reference.iter().zip(compared) {
        let mixture = 0.5 * (a + b);
        if a > 0.0 {
            left += a * (a / mixture).ln();
        }
        if b > 0.0 {
            right += b * (b / mixture).ln();
        }
    }
    let value = (0.5 * left + 0.5 * right) / base.ln();
    value.clamp(0.0, 2.0f64.ln() / base.ln())
}

/// Bhattacharyya coefficient: the sum of square roots of the products of shares.
pub fn bhattacharyya_coefficient(reference: &[f64], compared: &[f64]) -> f64 {
    let mut total = 0.0;
    for (a, b) in reference.iter().zip(compared) {
        total += (a.max(0.0) * b.max(0.0)).sqrt();
    }
    total.min(1.0)
}

/// Hellinger distance `sqrt(1 - BC)`, in `[0, 1]`.
pub fn hellinger(reference: &[f64], compared: &[f64]) -> f64 {
    (1.0 - bhattacharyya_coefficient(reference, compared))
        .max(0.0)
        .sqrt()
}

/// Kolmogorov-Smirnov distance: the largest gap between cumulative distributions.
pub fn kolmogorov_smirnov(reference: &[f64], compared: &[f64]) -> f64 {
    let mut cumulative = 0.0;
    let mut largest: f64 = 0.0;
    for (a, b) in reference.iter().zip(compared) {
        cumulative += a - b;
        largest = largest.max(cumulative.abs());
    }
    largest
}

/// Discrete Cramer-von Mises distance: squared CDF gaps weighted by the pooled distribution.
pub fn cramer_von_mises(reference: &[f64], compared: &[f64]) -> f64 {
    let mut cumulative = 0.0;
    let mut total = 0.0;
    for (a, b) in reference.iter().zip(compared) {
        cumulative += a - b;
        total += cumulative * cumulative * (a + b) / 2.0;
    }
    total
}

/// One-dimensional energy distance `2 * sum (F_p - F_q)^2 dx` with options at `positions`.
pub fn energy_distance(reference: &[f64], compared: &[f64], positions: &[f64]) -> f64 {
    let mut cumulative = 0.0;
    let mut total = 0.0;
    for index in 0..reference.len() - 1 {
        cumulative += reference[index] - compared[index];
        total += cumulative * cumulative * (positions[index + 1] - positions[index]);
    }
    2.0 * total
}

/// Maximum mean discrepancy with a Gaussian kernel over option indices, as the Machine Bias code defines it.
pub fn mmd(reference: &[f64], compared: &[f64], bandwidth: f64) -> f64 {
    let count = reference.len();
    let difference: Vec<f64> = reference.iter().zip(compared).map(|(a, b)| a - b).collect();
    let mut total = 0.0;
    for row in 0..count {
        for column in 0..count {
            let gap = row as f64 - column as f64;
            let kernel = (-(gap * gap) / (2.0 * bandwidth * bandwidth)).exp();
            total += difference[row] * kernel * difference[column];
        }
    }
    total.max(0.0).sqrt()
}

/// Neyman chi-square divergence `sum (p - q)^2 / q`; infinite where `q` is zero and `p` is not.
pub fn chi_square_divergence(reference: &[f64], compared: &[f64]) -> f64 {
    let mut total = 0.0;
    for (&a, &b) in reference.iter().zip(compared) {
        if b > 0.0 {
            total += (a - b) * (a - b) / b;
        } else if a > 0.0 {
            return f64::INFINITY;
        }
    }
    total
}

/// Expected answer position under a distribution.
pub fn mean_position(distribution: &[f64], positions: &[f64]) -> f64 {
    let mut total = 0.0;
    for (share, position) in distribution.iter().zip(positions) {
        total += share * position;
    }
    total
}

/// Variance of the answer position under a distribution.
pub fn variance_position(distribution: &[f64], positions: &[f64]) -> f64 {
    let centre = mean_position(distribution, positions);
    let mut total = 0.0;
    for (share, position) in distribution.iter().zip(positions) {
        total += share * (position - centre) * (position - centre);
    }
    total
}

/// Standard deviation of the answer position under a distribution.
pub fn sd_position(distribution: &[f64], positions: &[f64]) -> f64 {
    variance_position(distribution, positions).sqrt()
}

/// Index of the largest share, the first one on ties.
pub fn argmax(distribution: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in distribution.iter().enumerate() {
        if value > distribution[best] {
            best = index;
        }
    }
    best
}

/// Shannon entropy in the given log base.
pub fn entropy(distribution: &[f64], base: f64) -> f64 {
    let mut total = 0.0;
    for &share in distribution {
        if share > 0.0 {
            total -= share * share.ln();
        }
    }
    total / base.ln()
}

/// Shannon entropy divided by its maximum `ln K`, in `[0, 1]`.
pub fn normalised_entropy(distribution: &[f64]) -> f64 {
    entropy(distribution, std::f64::consts::E) / (distribution.len() as f64).ln()
}

/// Simpson's collision probability: the sum of squared shares.
pub fn collision(distribution: &[f64]) -> f64 {
    distribution.iter().map(|share| share * share).sum()
}

/// The metric between matching rows of two panels, or between every row and a one-row panel.
pub fn rowwise(metric: &Metric, reference: &Panel, compared: &Panel) -> Result<Vec<f64>> {
    if reference.options() != compared.options() {
        return Err(Error::Shape {
            expected: (reference.rows(), reference.options()),
            found: (compared.rows(), compared.options()),
        });
    }
    if compared.rows() == 1 {
        return Ok((0..reference.rows())
            .map(|row| metric.between(reference.row(row), compared.row(0)))
            .collect());
    }
    if reference.rows() == 1 {
        return Ok((0..compared.rows())
            .map(|row| metric.between(reference.row(0), compared.row(row)))
            .collect());
    }
    reference.same_shape(compared)?;
    Ok((0..reference.rows())
        .map(|row| metric.between(reference.row(row), compared.row(row)))
        .collect())
}

/// Pairwise normalised EMD between every pair of cells `i < j`, in scipy's condensed order.
pub fn condensed_nemd(panel: &Panel) -> Vec<f64> {
    let rows = panel.rows();
    let options = panel.options();
    let mut cumulative = vec![0.0; rows * options];
    for row in 0..rows {
        let mut running = 0.0;
        for (option, value) in panel.row(row).iter().enumerate() {
            running += value;
            cumulative[row * options + option] = running;
        }
    }
    let scale = options as f64 - 1.0;
    let mut distances = Vec::with_capacity(rows * rows.saturating_sub(1) / 2);
    for first in 0..rows {
        let left = &cumulative[first * options..(first + 1) * options];
        for second in first + 1..rows {
            let right = &cumulative[second * options..(second + 1) * options];
            let mut total = 0.0;
            for (a, b) in left.iter().zip(right) {
                total += (a - b).abs();
            }
            distances.push(total / scale);
        }
    }
    distances
}

/// The metric between every pair of cells `i < j`, in scipy's condensed order.
pub fn condensed(metric: &Metric, panel: &Panel) -> Vec<f64> {
    if *metric == Metric::Nemd {
        return condensed_nemd(panel);
    }
    let rows = panel.rows();
    let mut distances = Vec::with_capacity(rows * rows.saturating_sub(1) / 2);
    for first in 0..rows {
        for second in first + 1..rows {
            distances.push(metric.between(panel.row(first), panel.row(second)));
        }
    }
    distances
}
