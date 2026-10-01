use crate::error::{Error, Result};
use crate::parallel::map_indexed;
use crate::pfs::Structure;
use crate::random::Stream;
use crate::rank::{average_ranks, kendall_tau_b};

/// Which tail of the permutation distribution counts as extreme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alternative {
    Greater,
    Less,
    TwoSided,
}

impl Alternative {
    /// Parses `greater`, `less` or `two-sided`.
    pub fn from_name(name: &str) -> Result<Alternative> {
        match name {
            "greater" => Ok(Alternative::Greater),
            "less" => Ok(Alternative::Less),
            "two-sided" | "two_sided" => Ok(Alternative::TwoSided),
            other => Err(Error::UnknownName {
                kind: "alternative",
                name: other.to_string(),
            }),
        }
    }
}

/// A Mantel test: the matrix correlation and its permutation distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct Mantel {
    pub statistic: f64,
    pub p_value: f64,
    pub permutations: usize,
    pub null_mean: f64,
    pub null_sd: f64,
}

fn condensed_index(cells: usize, first: usize, second: usize) -> usize {
    let (low, high) = if first < second {
        (first, second)
    } else {
        (second, first)
    };
    cells * low - low * (low + 1) / 2 + (high - low - 1)
}

fn cells_from_pairs(pairs: usize) -> Result<usize> {
    let cells = ((1.0 + (1.0 + 8.0 * pairs as f64).sqrt()) / 2.0).round() as usize;
    if cells * (cells.saturating_sub(1)) / 2 != pairs {
        return Err(Error::Mismatch(format!(
            "{pairs} values are not a condensed distance matrix"
        )));
    }
    Ok(cells)
}

fn centred(values: &[f64]) -> (Vec<f64>, f64) {
    let centre = values.iter().sum::<f64>() / values.len() as f64;
    let deviations: Vec<f64> = values.iter().map(|value| value - centre).collect();
    let norm = deviations
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    (deviations, norm)
}

fn permuted<'a>(
    values: &'a [f64],
    cells: usize,
    order: &'a [usize],
) -> impl Iterator<Item = f64> + 'a {
    (0..cells).flat_map(move |first| {
        (first + 1..cells)
            .map(move |second| values[condensed_index(cells, order[first], order[second])])
    })
}

/// Mantel test of two condensed distance matrices on the same cells, permuting the cells of the second.
pub fn mantel(
    first: &[f64],
    second: &[f64],
    method: Structure,
    permutations: usize,
    alternative: Alternative,
    seed: u64,
    threads: usize,
) -> Result<Mantel> {
    if first.len() != second.len() {
        return Err(Error::Mismatch(format!(
            "distance vectors of {} and {} pairs",
            first.len(),
            second.len()
        )));
    }
    let cells = cells_from_pairs(first.len())?;
    if cells < 3 {
        return Err(Error::Empty("three cells for a Mantel test"));
    }
    let (left, right) = match method {
        Structure::Spearman => (average_ranks(first), average_ranks(second)),
        _ => (first.to_vec(), second.to_vec()),
    };
    let (left_centred, left_norm) = centred(&left);
    let (right_centred, right_norm) = centred(&right);
    let statistic_for = |order: &[usize]| -> f64 {
        match method {
            Structure::Kendall => {
                let shuffled: Vec<f64> = permuted(second, cells, order).collect();
                kendall_tau_b(first, &shuffled)
            }
            _ => {
                if left_norm == 0.0 || right_norm == 0.0 {
                    return f64::NAN;
                }
                let mut cross = 0.0;
                for (a, b) in left_centred
                    .iter()
                    .zip(permuted(&right_centred, cells, order))
                {
                    cross += a * b;
                }
                (cross / (left_norm * right_norm)).clamp(-1.0, 1.0)
            }
        }
    };
    let identity: Vec<usize> = (0..cells).collect();
    let statistic = statistic_for(&identity);
    let null = map_indexed(permutations, threads, |draw| {
        let order = Stream::new(seed, draw as u64).permutation(cells);
        statistic_for(&order)
    });
    let extreme = null
        .iter()
        .filter(|&&value| match alternative {
            Alternative::Greater => value >= statistic,
            Alternative::Less => value <= statistic,
            Alternative::TwoSided => value.abs() >= statistic.abs(),
        })
        .count();
    let finite: Vec<f64> = null
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    Ok(Mantel {
        statistic,
        p_value: if statistic.is_nan() {
            f64::NAN
        } else {
            (extreme as f64 + 1.0) / (permutations as f64 + 1.0)
        },
        permutations,
        null_mean: crate::stats::mean(&finite),
        null_sd: crate::stats::standard_deviation(&finite, 1),
    })
}

/// Boelaert et al.'s labels for a cell's normalised EMD, right-closed at 0.05, 0.10, 0.15 and 0.30.
pub fn quality_band(error: f64) -> &'static str {
    if error.is_nan() {
        "undefined"
    } else if error <= 0.05 {
        "very good"
    } else if error <= 0.10 {
        "good"
    } else if error <= 0.15 {
        "mediocre"
    } else if error <= 0.30 {
        "bad"
    } else {
        "very bad"
    }
}

/// The quality labels in order from best to worst.
pub const QUALITY_BANDS: [&str; 5] = ["very good", "good", "mediocre", "bad", "very bad"];
