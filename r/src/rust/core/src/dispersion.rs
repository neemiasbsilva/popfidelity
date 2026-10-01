use crate::distance::{entropy, mean_position, variance_position};
use crate::panel::Panel;
use crate::special::chi_square_sf;

/// Answer variance divided by the squared scale range, Williams et al.'s normalised response variance.
pub fn normalised_variance(distribution: &[f64], positions: &[f64]) -> f64 {
    let span = positions[positions.len() - 1] - positions[0];
    variance_position(distribution, positions) / (span * span)
}

/// Largest minus smallest share of answers at or above option `from` across groups.
pub fn high_end_gap(groups: &[Vec<f64>], from: usize) -> f64 {
    let shares: Vec<f64> = groups
        .iter()
        .map(|distribution| distribution[from..].iter().sum())
        .collect();
    let high = shares.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let low = shares.iter().copied().fold(f64::INFINITY, f64::min);
    high - low
}

/// Gap-inflation factor: the model's between-group gap over the survey's.
pub fn gap_inflation(survey_groups: &[Vec<f64>], model_groups: &[Vec<f64>], from: usize) -> f64 {
    let survey = high_end_gap(survey_groups, from);
    if survey <= 0.0 {
        return f64::NAN;
    }
    high_end_gap(model_groups, from) / survey
}

/// Effective number of answer categories, `exp(H)` with natural logarithms.
pub fn effective_categories(distribution: &[f64]) -> f64 {
    entropy(distribution, std::f64::consts::E).exp()
}

/// Options the model never chooses and the survey share that falls on them.
pub fn support_collapse(reference: &[f64], compared: &[f64], threshold: f64) -> (usize, f64) {
    let mut options = 0;
    let mut prevalence = 0.0;
    for (survey, model) in reference.iter().zip(compared) {
        if *model <= threshold {
            options += 1;
            prevalence += survey;
        }
    }
    (options, prevalence)
}

/// Share of the most common answer.
pub fn modal_concentration(distribution: &[f64]) -> f64 {
    distribution.iter().copied().fold(0.0, f64::max)
}

/// Between-cell share of answer variance, eta squared, from cell distributions and respondent counts.
pub fn eta_squared(panel: &Panel, counts: &[f64], positions: &[f64]) -> f64 {
    let total: f64 = counts.iter().sum();
    if total <= 0.0 {
        return f64::NAN;
    }
    let centres: Vec<f64> = (0..panel.rows())
        .map(|row| mean_position(panel.row(row), positions))
        .collect();
    let mut grand = 0.0;
    for (centre, count) in centres.iter().zip(counts) {
        grand += centre * count;
    }
    grand /= total;
    let mut between = 0.0;
    let mut within = 0.0;
    for row in 0..panel.rows() {
        between += counts[row] * (centres[row] - grand).powi(2);
        within += counts[row] * variance_position(panel.row(row), positions);
    }
    if between + within == 0.0 {
        return f64::NAN;
    }
    between / (between + within)
}

/// Pearson's chi-square on the cells-by-options table, its p-value and Cramer's V.
pub fn association(panel: &Panel, counts: &[f64]) -> (f64, f64, f64) {
    let rows = panel.rows();
    let options = panel.options();
    let table: Vec<f64> = (0..rows)
        .flat_map(|row| panel.row(row).iter().map(move |share| share * counts[row]))
        .collect();
    let total: f64 = table.iter().sum();
    let row_totals: Vec<f64> = (0..rows)
        .map(|row| table[row * options..(row + 1) * options].iter().sum())
        .collect();
    let column_totals: Vec<f64> = (0..options)
        .map(|option| (0..rows).map(|row| table[row * options + option]).sum())
        .collect();
    let used_rows = row_totals.iter().filter(|&&value| value > 0.0).count();
    let used_columns = column_totals.iter().filter(|&&value| value > 0.0).count();
    let mut statistic = 0.0;
    for row in 0..rows {
        for option in 0..options {
            let expected = row_totals[row] * column_totals[option] / total;
            if expected > 0.0 {
                statistic += (table[row * options + option] - expected).powi(2) / expected;
            }
        }
    }
    let freedom = (used_rows.saturating_sub(1) * used_columns.saturating_sub(1)) as f64;
    let smaller = used_rows.min(used_columns).saturating_sub(1) as f64;
    let cramers_v = if smaller > 0.0 && total > 0.0 {
        (statistic / (total * smaller)).sqrt()
    } else {
        f64::NAN
    };
    (statistic, chi_square_sf(statistic, freedom), cramers_v)
}
