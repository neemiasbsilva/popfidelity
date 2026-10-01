use crate::error::{Error, Result};

/// Which intraclass correlation of McGraw and Wong: one-way, two-way consistency or two-way agreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IccModel {
    OneWay,
    Consistency,
    Agreement,
}

impl IccModel {
    /// Parses `oneway`, `consistency` or `agreement`.
    pub fn from_name(name: &str) -> Result<IccModel> {
        match name {
            "oneway" | "one_way" => Ok(IccModel::OneWay),
            "consistency" => Ok(IccModel::Consistency),
            "agreement" => Ok(IccModel::Agreement),
            other => Err(Error::UnknownName {
                kind: "ICC model",
                name: other.to_string(),
            }),
        }
    }
}

/// Intraclass correlation of a complete subjects-by-raters matrix, single or average measures.
pub fn icc(ratings: &[f64], subjects: usize, raters: usize, model: IccModel, average: bool) -> f64 {
    if subjects < 2 || raters < 2 || ratings.len() != subjects * raters {
        return f64::NAN;
    }
    if ratings.iter().any(|value| !value.is_finite()) {
        return f64::NAN;
    }
    let count = (subjects * raters) as f64;
    let grand = ratings.iter().sum::<f64>() / count;
    let row_means: Vec<f64> = (0..subjects)
        .map(|row| {
            ratings[row * raters..(row + 1) * raters]
                .iter()
                .sum::<f64>()
                / raters as f64
        })
        .collect();
    let column_means: Vec<f64> = (0..raters)
        .map(|column| {
            (0..subjects)
                .map(|row| ratings[row * raters + column])
                .sum::<f64>()
                / subjects as f64
        })
        .collect();
    let total: f64 = ratings.iter().map(|value| (value - grand).powi(2)).sum();
    let between_rows: f64 = raters as f64
        * row_means
            .iter()
            .map(|mean| (mean - grand).powi(2))
            .sum::<f64>();
    let between_columns: f64 = subjects as f64
        * column_means
            .iter()
            .map(|mean| (mean - grand).powi(2))
            .sum::<f64>();
    let rows = subjects as f64;
    let columns = raters as f64;
    let mean_rows = between_rows / (rows - 1.0);
    let mean_columns = between_columns / (columns - 1.0);
    let mean_error = (total - between_rows - between_columns) / ((rows - 1.0) * (columns - 1.0));
    let mean_within = (total - between_rows) / (rows * (columns - 1.0));
    match (model, average) {
        (IccModel::OneWay, false) => {
            (mean_rows - mean_within) / (mean_rows + (columns - 1.0) * mean_within)
        }
        (IccModel::OneWay, true) => (mean_rows - mean_within) / mean_rows,
        (IccModel::Consistency, false) => {
            (mean_rows - mean_error) / (mean_rows + (columns - 1.0) * mean_error)
        }
        (IccModel::Consistency, true) => (mean_rows - mean_error) / mean_rows,
        (IccModel::Agreement, false) => {
            (mean_rows - mean_error)
                / (mean_rows
                    + (columns - 1.0) * mean_error
                    + columns * (mean_columns - mean_error) / rows)
        }
        (IccModel::Agreement, true) => {
            (mean_rows - mean_error) / (mean_rows + (mean_columns - mean_error) / rows)
        }
    }
}

/// Cronbach's alpha of a complete respondents-by-items matrix.
pub fn cronbach_alpha(scores: &[f64], respondents: usize, items: usize) -> f64 {
    if respondents < 2 || items < 2 || scores.len() != respondents * items {
        return f64::NAN;
    }
    let variance = |values: &[f64]| {
        let centre = values.iter().sum::<f64>() / values.len() as f64;
        values
            .iter()
            .map(|value| (value - centre).powi(2))
            .sum::<f64>()
            / (values.len() - 1) as f64
    };
    let item_variances: f64 = (0..items)
        .map(|item| {
            variance(
                &(0..respondents)
                    .map(|row| scores[row * items + item])
                    .collect::<Vec<f64>>(),
            )
        })
        .sum();
    let totals: Vec<f64> = (0..respondents)
        .map(|row| scores[row * items..(row + 1) * items].iter().sum())
        .collect();
    let total_variance = variance(&totals);
    if total_variance == 0.0 {
        return f64::NAN;
    }
    items as f64 / (items as f64 - 1.0) * (1.0 - item_variances / total_variance)
}

/// Spearman-Brown prophecy: the reliability of a test `factor` times as long.
pub fn spearman_brown(reliability: f64, factor: f64) -> f64 {
    factor * reliability / (1.0 + (factor - 1.0) * reliability)
}

/// Level of measurement of Krippendorff's alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Nominal,
    Ordinal,
    Interval,
    Ratio,
}

impl Level {
    /// Parses `nominal`, `ordinal`, `interval` or `ratio`.
    pub fn from_name(name: &str) -> Result<Level> {
        match name {
            "nominal" => Ok(Level::Nominal),
            "ordinal" => Ok(Level::Ordinal),
            "interval" => Ok(Level::Interval),
            "ratio" => Ok(Level::Ratio),
            other => Err(Error::UnknownName {
                kind: "measurement level",
                name: other.to_string(),
            }),
        }
    }
}

/// Krippendorff's alpha of a units-by-coders matrix with NaN for missing codes.
pub fn krippendorff_alpha(data: &[f64], units: usize, coders: usize, level: Level) -> f64 {
    if data.len() != units * coders {
        return f64::NAN;
    }
    let mut values: Vec<f64> = data
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    let categories = values.len();
    if categories == 0 {
        return f64::NAN;
    }
    let index_of = |value: f64| {
        values
            .binary_search_by(|probe| probe.total_cmp(&value))
            .ok()
    };
    let mut coincidence = vec![0.0; categories * categories];
    for unit in 0..units {
        let codes: Vec<usize> = data[unit * coders..(unit + 1) * coders]
            .iter()
            .filter(|value| value.is_finite())
            .filter_map(|&value| index_of(value))
            .collect();
        let pairable = codes.len();
        if pairable < 2 {
            continue;
        }
        let weight = 1.0 / (pairable as f64 - 1.0);
        for (first, &a) in codes.iter().enumerate() {
            for (second, &b) in codes.iter().enumerate() {
                if first != second {
                    coincidence[a * categories + b] += weight;
                }
            }
        }
    }
    let marginals: Vec<f64> = (0..categories)
        .map(|row| {
            coincidence[row * categories..(row + 1) * categories]
                .iter()
                .sum()
        })
        .collect();
    let total: f64 = marginals.iter().sum();
    if total <= 1.0 {
        return f64::NAN;
    }
    let distance = |a: usize, b: usize| -> f64 {
        match level {
            Level::Nominal => {
                if a == b {
                    0.0
                } else {
                    1.0
                }
            }
            Level::Interval => (values[a] - values[b]).powi(2),
            Level::Ratio => {
                let sum = values[a] + values[b];
                if sum == 0.0 {
                    0.0
                } else {
                    ((values[a] - values[b]) / sum).powi(2)
                }
            }
            Level::Ordinal => {
                let (low, high) = if a <= b { (a, b) } else { (b, a) };
                let between: f64 = marginals[low..=high].iter().sum();
                (between - (marginals[low] + marginals[high]) / 2.0).powi(2)
            }
        }
    };
    let mut observed = 0.0;
    let mut expected = 0.0;
    for a in 0..categories {
        for b in 0..categories {
            let delta = distance(a, b);
            observed += coincidence[a * categories + b] * delta;
            expected += marginals[a] * marginals[b] * delta;
        }
    }
    if expected == 0.0 {
        return f64::NAN;
    }
    1.0 - (total - 1.0) * observed / expected
}

/// Fleiss' kappa from a subjects-by-categories table of rater counts with the same raters per subject.
pub fn fleiss_kappa(counts: &[f64], subjects: usize, categories: usize) -> f64 {
    if subjects == 0 || categories < 2 || counts.len() != subjects * categories {
        return f64::NAN;
    }
    let raters: f64 = counts[..categories].iter().sum();
    if raters < 2.0 {
        return f64::NAN;
    }
    let mut agreement = 0.0;
    let mut column_totals = vec![0.0; categories];
    for subject in 0..subjects {
        let row = &counts[subject * categories..(subject + 1) * categories];
        if (row.iter().sum::<f64>() - raters).abs() > 1e-9 {
            return f64::NAN;
        }
        let squares: f64 = row.iter().map(|count| count * count).sum();
        agreement += (squares - raters) / (raters * (raters - 1.0));
        for (total, count) in column_totals.iter_mut().zip(row) {
            *total += count;
        }
    }
    let observed = agreement / subjects as f64;
    let chance: f64 = column_totals
        .iter()
        .map(|total| (total / (subjects as f64 * raters)).powi(2))
        .sum();
    if chance == 1.0 {
        return f64::NAN;
    }
    (observed - chance) / (1.0 - chance)
}

/// Noise-to-signal ratio of Nguyen and Ahmad: `(sd_seed + sd_prompt) / sd_signal`.
pub fn noise_to_signal(seed_sd: f64, prompt_sd: f64, signal_sd: f64) -> f64 {
    if signal_sd <= 0.0 {
        return f64::NAN;
    }
    (seed_sd + prompt_sd) / signal_sd
}

/// Share of items whose two answers differ, the first-token versus text mismatch rate.
pub fn mismatch_rate(first: &[i64], second: &[i64]) -> f64 {
    let pairs: Vec<(i64, i64)> = first
        .iter()
        .zip(second)
        .filter(|(a, b)| **a >= 0 && **b >= 0)
        .map(|(a, b)| (*a, *b))
        .collect();
    if pairs.is_empty() {
        return f64::NAN;
    }
    pairs.iter().filter(|(a, b)| a != b).count() as f64 / pairs.len() as f64
}
