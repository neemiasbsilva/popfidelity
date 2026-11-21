use crate::distance::{condensed_nemd, nemd};
use crate::error::{Error, Result};
use crate::panel::Panel;
use crate::rank::{kendall_tau_b, pearson, spearman};
use crate::special::correlation_p_value;
use crate::stats::{
    arithmetic_mean, clip, geometric_mean, mean, median, pairwise_sum, ptp, quantiles,
    signed_geometric_mean,
};

/// Fewest cells for which between-group dispersion is defined.
pub const MIN_CELLS_FOR_DISPERSION: usize = 2;

/// Fewest cells for which the structure correlation is defined.
pub const MIN_CELLS_FOR_STRUCTURE: usize = 3;

/// Probabilities of the cell-error quantiles reported beside the mean error.
pub const ERROR_QUANTILES: [f64; 5] = [0.10, 0.25, 0.50, 0.75, 0.90];

macro_rules! named_choice {
    ($(#[$meta:meta])* $kind:ident, $label:literal, { $($variant:ident => $name:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum $kind {
            $($variant),+
        }

        impl $kind {
            /// The setting's name as Python, R and the tables spell it.
            pub fn name(self) -> &'static str {
                match self {
                    $($kind::$variant => $name),+
                }
            }

            /// Parses the setting from its name.
            pub fn from_name(name: &str) -> Result<$kind> {
                match name {
                    $($name => Ok($kind::$variant),)+
                    other => Err(Error::UnknownName { kind: $label, name: other.to_string() }),
                }
            }
        }
    };
}

named_choice!(
    /// How the typical between-cell distance is summarised.
    Dispersion, "dispersion", { Median => "median", Mean => "mean" }
);

named_choice!(
    /// How the adaptability ratio becomes a score: symmetric `min(A, 1/A)` or one-sided `min(A, 1)`.
    Adaptability, "adaptability", { Symmetric => "symmetric", OneSided => "one_sided" }
);

named_choice!(
    /// Which correlation compares the survey and model pairwise-distance vectors.
    Structure, "structure", { Spearman => "spearman", Pearson => "pearson", Kendall => "kendall" }
);

named_choice!(
    /// How the three components are combined into one score.
    Aggregate, "aggregate", { Geometric => "geometric", Arithmetic => "arithmetic" }
);

named_choice!(
    /// The component that limits the score: the smallest of accuracy, adaptability and structure.
    Component, "component", { Accuracy => "accuracy", Adaptability => "adaptability", Structure => "structure" }
);

/// One specification of the score; `Variant::default()` is the Population Fidelity Score.
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub name: String,
    pub dispersion: Dispersion,
    pub adaptability: Adaptability,
    pub structure: Structure,
    pub clipped: bool,
    pub aggregate: Aggregate,
    pub weighted: bool,
    pub round_pairs: Option<u32>,
}

impl Default for Variant {
    fn default() -> Variant {
        Variant {
            name: "default".to_string(),
            dispersion: Dispersion::Median,
            adaptability: Adaptability::Symmetric,
            structure: Structure::Spearman,
            clipped: true,
            aggregate: Aggregate::Geometric,
            weighted: false,
            round_pairs: None,
        }
    }
}

/// Names of the specifications in the PFS sensitivity analysis, in the paper's order.
pub const VARIANT_NAMES: [&str; 9] = [
    "default",
    "mean_dispersion",
    "one_sided_adaptability",
    "pearson_structure",
    "kendall_structure",
    "unclipped_structure",
    "arithmetic_mean",
    "weighted_cells",
    "combined",
];

impl Variant {
    /// A specification from the sensitivity analysis of the Population Fidelity paper, by name.
    pub fn named(name: &str) -> Result<Variant> {
        let base = Variant {
            name: name.to_string(),
            ..Variant::default()
        };
        let variant = match name {
            "default" => base,
            "mean_dispersion" => Variant {
                dispersion: Dispersion::Mean,
                ..base
            },
            "one_sided_adaptability" => Variant {
                adaptability: Adaptability::OneSided,
                ..base
            },
            "pearson_structure" => Variant {
                structure: Structure::Pearson,
                ..base
            },
            "kendall_structure" => Variant {
                structure: Structure::Kendall,
                ..base
            },
            "unclipped_structure" => Variant {
                clipped: false,
                ..base
            },
            "arithmetic_mean" => Variant {
                aggregate: Aggregate::Arithmetic,
                ..base
            },
            "weighted_cells" => Variant {
                weighted: true,
                ..base
            },
            "combined" => Variant {
                dispersion: Dispersion::Mean,
                structure: Structure::Pearson,
                clipped: false,
                weighted: true,
                ..base
            },
            other => {
                return Err(Error::UnknownName {
                    kind: "variant",
                    name: other.to_string(),
                });
            }
        };
        Ok(variant)
    }

    /// Every named specification of the sensitivity analysis.
    pub fn catalogue() -> Vec<Variant> {
        VARIANT_NAMES
            .iter()
            .map(|name| Variant::named(name).expect("catalogue names resolve"))
            .collect()
    }
}

/// Which correlation coefficients a reading must compute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Needs {
    pub spearman: bool,
    pub pearson: bool,
    pub kendall: bool,
}

impl Needs {
    /// The coefficients the given specifications read.
    pub fn of(variants: &[Variant]) -> Needs {
        let mut needs = Needs {
            spearman: true,
            ..Needs::default()
        };
        for variant in variants {
            match variant.structure {
                Structure::Spearman => needs.spearman = true,
                Structure::Pearson => needs.pearson = true,
                Structure::Kendall => needs.kendall = true,
            }
        }
        needs
    }

    /// Every coefficient.
    pub fn all() -> Needs {
        Needs {
            spearman: true,
            pearson: true,
            kendall: true,
        }
    }
}

/// Everything a specification can read off one set of cells, each pairwise vector taken once.
#[derive(Debug, Clone, PartialEq)]
pub struct Readings {
    pub n_cells: usize,
    pub n_pairs: usize,
    pub n_respondents: f64,
    pub model_flat: bool,
    pub e_mean: f64,
    pub e_mean_weighted: f64,
    pub e_quantiles: [f64; 5],
    pub d_survey_median: f64,
    pub d_model_median: f64,
    pub d_survey_mean: f64,
    pub d_model_mean: f64,
    pub rho_spearman: f64,
    pub rho_spearman_p_value: f64,
    pub r_pearson: f64,
    pub r_pearson_p_value: f64,
    pub tau_kendall: f64,
    pub orientation_spearman: f64,
    pub orientation_pearson: f64,
    pub orientation_kendall: f64,
    pub survey_ordered: bool,
    pub c_center: f64,
    pub c_center_weighted: f64,
}

/// The components, diagnostics and combined scores of one specification on one set of cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub e_mean: f64,
    pub c_center: f64,
    pub d_survey: f64,
    pub d_model: f64,
    pub adaptability_ratio: f64,
    pub structure_coefficient: f64,
    pub structure_p_value: f64,
    pub orientation_coefficient: f64,
    pub accuracy: f64,
    pub adaptability: f64,
    pub structure: f64,
    pub center: f64,
    pub pfs: f64,
    pub pfs_with_center: f64,
    pub binding: Option<Component>,
}

/// Normalised EMD between each cell's survey and model distributions.
pub fn cell_errors(survey: &Panel, model: &Panel) -> Result<Vec<f64>> {
    survey.same_shape(model)?;
    Ok((0..survey.rows())
        .map(|row| nemd(survey.row(row), model.row(row)))
        .collect())
}

/// Each cell's normalised mean answer: its nEMD to a distribution with every answer on the first option, summed in NumPy's order.
pub fn mean_answers(panel: &Panel) -> Vec<f64> {
    let scale = panel.options() as f64 - 1.0;
    (0..panel.rows())
        .map(|row| {
            let mut cumulative = 0.0;
            let gaps: Vec<f64> = panel
                .row(row)
                .iter()
                .enumerate()
                .map(|(option, share)| {
                    cumulative += share - if option == 0 { 1.0 } else { 0.0 };
                    f64::abs(cumulative)
                })
                .collect();
            pairwise_sum(&gaps) / scale
        })
        .collect()
}

fn rounded(values: Vec<f64>, decimals: Option<u32>) -> Vec<f64> {
    match decimals {
        None => values,
        Some(places) => {
            let scale = 10f64.powi(places as i32);
            values
                .into_iter()
                .map(|value| (value * scale).round() / scale)
                .collect()
        }
    }
}

fn check_weights(weights: &[f64], count: usize) -> Result<()> {
    if weights.len() != count {
        return Err(Error::Mismatch(format!(
            "{} respondent counts for {} cells",
            weights.len(),
            count
        )));
    }
    for &weight in weights {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(Error::InvalidValue {
                what: "respondent count",
                value: weight,
            });
        }
    }
    Ok(())
}

/// Reads one set of cells: per-cell error, both pairwise-distance summaries, the correlations over distances and over cell means, and the centres.
pub fn read(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    needs: Needs,
    round_pairs: Option<u32>,
) -> Result<Readings> {
    survey.same_shape(model)?;
    let count = survey.rows();
    if count == 0 {
        return Err(Error::Empty("cells"));
    }
    if let Some(values) = weights {
        check_weights(values, count)?;
    }
    let errors = cell_errors(survey, model)?;
    let paired = count >= MIN_CELLS_FOR_DISPERSION;
    let (survey_pairs, model_pairs) = if paired {
        (
            rounded(condensed_nemd(survey), round_pairs),
            rounded(condensed_nemd(model), round_pairs),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let flat = !model_pairs.is_empty() && ptp(&model_pairs) == 0.0;
    let defined = count >= MIN_CELLS_FOR_STRUCTURE && !flat && ptp(&survey_pairs) != 0.0;
    let pairs = survey_pairs.len();
    let rho = if defined && needs.spearman {
        spearman(&survey_pairs, &model_pairs)
    } else {
        f64::NAN
    };
    let r = if defined && needs.pearson {
        pearson(&survey_pairs, &model_pairs)
    } else {
        f64::NAN
    };
    let tau = if defined && needs.kendall {
        kendall_tau_b(&survey_pairs, &model_pairs)
    } else {
        f64::NAN
    };
    let survey_means = rounded(mean_answers(survey), round_pairs);
    let model_means = rounded(mean_answers(model), round_pairs);
    let survey_ordered = ptp(&survey_means) > 0.0;
    let ordered = count >= MIN_CELLS_FOR_STRUCTURE && survey_ordered && ptp(&model_means) != 0.0;
    let orientation_spearman = if ordered && needs.spearman {
        spearman(&survey_means, &model_means)
    } else {
        f64::NAN
    };
    let orientation_pearson = if ordered && needs.pearson {
        pearson(&survey_means, &model_means)
    } else {
        f64::NAN
    };
    let orientation_kendall = if ordered && needs.kendall {
        kendall_tau_b(&survey_means, &model_means)
    } else {
        f64::NAN
    };
    let quantile_values = quantiles(&errors, &ERROR_QUANTILES);
    let mut e_quantiles = [f64::NAN; 5];
    e_quantiles.copy_from_slice(&quantile_values);
    let (n_respondents, e_mean_weighted, c_center_weighted) = match weights {
        Some(values) => {
            let total: f64 = values.iter().sum();
            let shares: Vec<f64> = values.iter().map(|value| value / total).collect();
            let mut weighted_error = 0.0;
            for (error, share) in errors.iter().zip(&shares) {
                weighted_error += error * share;
            }
            let centre = nemd(
                &survey.weighted_mean_row(&shares),
                &model.weighted_mean_row(&shares),
            );
            (total, weighted_error, centre)
        }
        None => (f64::NAN, f64::NAN, f64::NAN),
    };
    let (d_survey_median, d_model_median, d_survey_mean, d_model_mean) = if paired {
        (
            median(&survey_pairs),
            median(&model_pairs),
            mean(&survey_pairs),
            mean(&model_pairs),
        )
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };
    Ok(Readings {
        n_cells: count,
        n_pairs: pairs,
        n_respondents,
        model_flat: flat,
        e_mean: mean(&errors),
        e_mean_weighted,
        e_quantiles,
        d_survey_median,
        d_model_median,
        d_survey_mean,
        d_model_mean,
        rho_spearman: rho,
        rho_spearman_p_value: correlation_p_value(rho, pairs),
        r_pearson: r,
        r_pearson_p_value: correlation_p_value(r, pairs),
        tau_kendall: tau,
        orientation_spearman,
        orientation_pearson,
        orientation_kendall,
        survey_ordered,
        c_center: nemd(&survey.mean_row(), &model.mean_row()),
        c_center_weighted,
    })
}

/// Closeness `1 - error`, clipped to `[0, 1]`.
pub fn closeness_score(error: f64) -> f64 {
    clip(1.0 - error, 0.0, 1.0)
}

/// Symmetric adaptability `min(A, 1/A)`: zero for no variation, NaN when undefined.
pub fn dispersion_score(ratio: f64) -> f64 {
    if !ratio.is_finite() {
        return f64::NAN;
    }
    if ratio <= 0.0 {
        return 0.0;
    }
    ratio.min(1.0 / ratio)
}

/// One-sided adaptability `min(A, 1)`, which forgives amplification.
pub fn one_sided_score(ratio: f64) -> f64 {
    if !ratio.is_finite() {
        return f64::NAN;
    }
    if ratio <= 0.0 {
        return 0.0;
    }
    ratio.min(1.0)
}

/// Credit for keeping the survey's ordering of cell means: 1 when the survey has none, else the correlation clipped to `[0, 1]`, zero when undefined.
pub fn orientation_credit(orientation: f64, survey_ordered: bool) -> f64 {
    if !survey_ordered {
        return 1.0;
    }
    if orientation.is_finite() {
        clip(orientation, 0.0, 1.0)
    } else {
        0.0
    }
}

/// Clipped structure: the smaller of the pairwise-distance correlation and the orientation credit.
pub fn oriented_structure(coefficient: f64, orientation: f64, survey_ordered: bool) -> f64 {
    let pairwise = clip(coefficient, 0.0, 1.0);
    if pairwise.is_nan() {
        return pairwise;
    }
    pairwise.min(orientation_credit(orientation, survey_ordered))
}

/// Unclipped structure: the smaller of the two correlations, keeping its sign.
pub fn signed_structure(coefficient: f64, orientation: f64, survey_ordered: bool) -> f64 {
    if coefficient.is_nan() || !survey_ordered {
        return coefficient;
    }
    coefficient.min(if orientation.is_finite() {
        orientation
    } else {
        0.0
    })
}

/// The smallest of the three components, skipping undefined ones; the first wins ties.
pub fn binding_component(accuracy: f64, adaptability: f64, structure: f64) -> Option<Component> {
    let mut best: Option<(Component, f64)> = None;
    for (component, value) in [
        (Component::Accuracy, accuracy),
        (Component::Adaptability, adaptability),
        (Component::Structure, structure),
    ] {
        if value.is_nan() {
            continue;
        }
        match best {
            Some((_, smallest)) if value >= smallest => {}
            _ => best = Some((component, value)),
        }
    }
    best.map(|(component, _)| component)
}

/// Scores one set of readings under one specification.
pub fn score(readings: &Readings, variant: &Variant) -> Result<Scores> {
    if variant.weighted && readings.n_respondents.is_nan() {
        return Err(Error::MissingWeights);
    }
    let (d_survey, d_model) = match variant.dispersion {
        Dispersion::Median => (readings.d_survey_median, readings.d_model_median),
        Dispersion::Mean => (readings.d_survey_mean, readings.d_model_mean),
    };
    let ratio = if d_survey > 0.0 {
        d_model / d_survey
    } else {
        f64::NAN
    };
    let (coefficient, p_value, orientation) = match variant.structure {
        Structure::Spearman => (
            readings.rho_spearman,
            readings.rho_spearman_p_value,
            readings.orientation_spearman,
        ),
        Structure::Pearson => (
            readings.r_pearson,
            readings.r_pearson_p_value,
            readings.orientation_pearson,
        ),
        Structure::Kendall => (readings.tau_kendall, f64::NAN, readings.orientation_kendall),
    };
    let (e_mean, c_center) = if variant.weighted {
        (readings.e_mean_weighted, readings.c_center_weighted)
    } else {
        (readings.e_mean, readings.c_center)
    };
    let accuracy = closeness_score(e_mean);
    let center = closeness_score(c_center);
    let adaptability = match variant.adaptability {
        Adaptability::Symmetric => dispersion_score(ratio),
        Adaptability::OneSided => one_sided_score(ratio),
    };
    let structure = if readings.model_flat {
        0.0
    } else if variant.clipped {
        oriented_structure(coefficient, orientation, readings.survey_ordered)
    } else {
        signed_structure(coefficient, orientation, readings.survey_ordered)
    };
    let (pfs, pfs_with_center) = match (variant.aggregate, variant.clipped) {
        (Aggregate::Arithmetic, _) => (
            arithmetic_mean(&[accuracy, adaptability, structure]),
            arithmetic_mean(&[accuracy, adaptability, structure, center]),
        ),
        (Aggregate::Geometric, true) => (
            geometric_mean(&[accuracy, adaptability, structure]),
            geometric_mean(&[accuracy, adaptability, structure, center]),
        ),
        (Aggregate::Geometric, false) => (
            signed_geometric_mean(&[accuracy, adaptability, structure]),
            signed_geometric_mean(&[accuracy, adaptability, center, structure]),
        ),
    };
    Ok(Scores {
        e_mean,
        c_center,
        d_survey,
        d_model,
        adaptability_ratio: ratio,
        structure_coefficient: coefficient,
        structure_p_value: p_value,
        orientation_coefficient: orientation,
        accuracy,
        adaptability,
        structure,
        center,
        pfs,
        pfs_with_center,
        binding: binding_component(accuracy, adaptability, structure),
    })
}

/// Reads and scores one set of cells under one specification.
pub fn evaluate(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    variant: &Variant,
) -> Result<(Readings, Scores)> {
    let readings = read(
        survey,
        model,
        weights,
        Needs::of(std::slice::from_ref(variant)),
        variant.round_pairs,
    )?;
    let scores = score(&readings, variant)?;
    Ok((readings, scores))
}
