use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use popfidelity::groups::{Evaluation, Facets, Family};
use popfidelity::pfs::{Adaptability, Aggregate, Dispersion, Structure, Variant};
use popfidelity::reliability::{IccModel, Level};
use popfidelity::structure::Alternative;
use popfidelity::{Metric, MetricSettings, Panel};

const NUMERIC_COLUMNS: [&str; 23] = [
    "n_cells",
    "n_pairs",
    "n_respondents",
    "e_mean_nemd",
    "e_q10_nemd",
    "e_q25_nemd",
    "e_median_nemd",
    "e_q75_nemd",
    "e_q90_nemd",
    "d_survey",
    "d_model",
    "adaptability_ratio",
    "rho_structure",
    "rho_structure_p_value",
    "rho_orientation",
    "model_flat",
    "c_center_nemd",
    "score_accuracy",
    "score_adaptability",
    "score_structure",
    "score_center",
    "pfs",
    "pfs_with_center",
];

fn failure(error: popfidelity::Error) -> Error {
    Error::Other(error.to_string())
}

fn panel(data: &[f64], rows: i32, options: i32) -> Result<Panel> {
    Panel::from_column_major(data, rows as usize, options as usize).map_err(failure)
}

fn row_major(data: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut values = vec![0.0; data.len()];
    for row in 0..rows {
        for column in 0..columns {
            values[row * columns + column] = data[column * rows + row];
        }
    }
    values
}

fn evaluation_values(evaluation: &Evaluation) -> [f64; 23] {
    let readings = &evaluation.readings;
    let scores = &evaluation.scores;
    let quantiles = readings.e_quantiles;
    [
        readings.n_cells as f64,
        readings.n_pairs as f64,
        readings.n_respondents,
        scores.e_mean,
        quantiles[0],
        quantiles[1],
        quantiles[2],
        quantiles[3],
        quantiles[4],
        scores.d_survey,
        scores.d_model,
        scores.adaptability_ratio,
        scores.structure_coefficient,
        scores.structure_p_value,
        scores.orientation_coefficient,
        if readings.model_flat { 1.0 } else { 0.0 },
        scores.c_center,
        scores.accuracy,
        scores.adaptability,
        scores.structure,
        scores.center,
        scores.pfs,
        scores.pfs_with_center,
    ]
}

fn binding(evaluation: &Evaluation) -> String {
    evaluation
        .scores
        .binding
        .map(|component| component.name().to_string())
        .unwrap_or_default()
}

struct Table {
    text_names: Vec<String>,
    text: Vec<Vec<String>>,
    number_names: Vec<String>,
    numbers: Vec<Vec<f64>>,
}

impl Table {
    fn new(text_names: &[&str], number_names: Vec<String>) -> Table {
        Table {
            text_names: text_names.iter().map(|name| name.to_string()).collect(),
            text: vec![Vec::new(); text_names.len()],
            numbers: vec![Vec::new(); number_names.len()],
            number_names,
        }
    }

    fn push(&mut self, text: Vec<String>, numbers: Vec<f64>) {
        for (column, value) in self.text.iter_mut().zip(text) {
            column.push(value);
        }
        for (column, value) in self.numbers.iter_mut().zip(numbers) {
            column.push(value);
        }
    }

    fn into_list(self) -> Result<List> {
        let mut names: Vec<String> = Vec::new();
        let mut values: Vec<Robj> = Vec::new();
        for (name, column) in self.text_names.into_iter().zip(self.text) {
            names.push(name);
            values.push(Robj::from(column));
        }
        for (name, column) in self.number_names.into_iter().zip(self.numbers) {
            names.push(name);
            values.push(Robj::from(column));
        }
        List::from_names_and_values(names, values)
    }
}

fn variants(
    names: Vec<String>,
    dispersion: Vec<String>,
    adaptability: Vec<String>,
    structure: Vec<String>,
    clipped: Vec<i32>,
    aggregate: Vec<String>,
    weighted: Vec<i32>,
    round_pairs: Vec<i32>,
) -> Result<Vec<Variant>> {
    let mut found = Vec::with_capacity(names.len());
    for index in 0..names.len() {
        found.push(Variant {
            name: names[index].clone(),
            dispersion: Dispersion::from_name(&dispersion[index]).map_err(failure)?,
            adaptability: Adaptability::from_name(&adaptability[index]).map_err(failure)?,
            structure: Structure::from_name(&structure[index]).map_err(failure)?,
            clipped: clipped[index] != 0,
            aggregate: Aggregate::from_name(&aggregate[index]).map_err(failure)?,
            weighted: weighted[index] != 0,
            round_pairs: if round_pairs[index] < 0 {
                None
            } else {
                Some(round_pairs[index] as u32)
            },
        });
    }
    Ok(found)
}

fn facets(names: Vec<String>, levels: List, codes: List) -> Result<Facets> {
    let mut families = Vec::with_capacity(names.len());
    for ((name, level), code) in names.into_iter().zip(levels.values()).zip(codes.values()) {
        let level_names: Vec<String> = level
            .as_string_vector()
            .ok_or_else(|| Error::Other("facet levels must be character".into()))?;
        let level_codes: Vec<i64> = code
            .as_integer_vector()
            .ok_or_else(|| Error::Other("facet codes must be integer".into()))?
            .into_iter()
            .map(i64::from)
            .collect();
        families.push(Family::new(name, level_names, level_codes).map_err(failure)?);
    }
    Ok(Facets { families })
}

fn weights(values: Nullable<Vec<f64>>) -> Option<Vec<f64>> {
    match values {
        Nullable::NotNull(found) => Some(found),
        Nullable::Null => None,
    }
}

#[extendr]
fn rs_score_groups(
    survey: Vec<f64>,
    model: Vec<f64>,
    rows: i32,
    options: i32,
    counts: Nullable<Vec<f64>>,
    family_names: Vec<String>,
    family_levels: List,
    family_codes: List,
    variant_names: Vec<String>,
    dispersion: Vec<String>,
    adaptability: Vec<String>,
    structure: Vec<String>,
    clipped: Vec<i32>,
    aggregate: Vec<String>,
    weighted: Vec<i32>,
    round_pairs: Vec<i32>,
    threads: i32,
) -> Result<List> {
    let survey = panel(&survey, rows, options)?;
    let model = panel(&model, rows, options)?;
    let counts = weights(counts);
    let facets = facets(family_names, family_levels, family_codes)?;
    let chosen = variants(
        variant_names,
        dispersion,
        adaptability,
        structure,
        clipped,
        aggregate,
        weighted,
        round_pairs,
    )?;
    let groups = popfidelity::groups::score_groups(
        &survey,
        &model,
        counts.as_deref(),
        &facets,
        &chosen,
        threads.max(0) as usize,
    )
    .map_err(failure)?;
    let mut table = Table::new(
        &["group", "level", "variant", "binding_component"],
        NUMERIC_COLUMNS
            .iter()
            .map(|name| name.to_string())
            .collect(),
    );
    for group in &groups {
        for (variant, evaluation) in chosen.iter().zip(&group.evaluations) {
            table.push(
                vec![
                    group.group.clone(),
                    group.level.clone(),
                    variant.name.clone(),
                    binding(evaluation),
                ],
                evaluation_values(evaluation).to_vec(),
            );
        }
    }
    table.into_list()
}

#[extendr]
fn rs_compare(
    survey: Vec<f64>,
    tuned: Vec<f64>,
    base: Vec<f64>,
    rows: i32,
    options: i32,
    counts: Nullable<Vec<f64>>,
    family_names: Vec<String>,
    family_levels: List,
    family_codes: List,
    variant_names: Vec<String>,
    dispersion: Vec<String>,
    adaptability: Vec<String>,
    structure: Vec<String>,
    clipped: Vec<i32>,
    aggregate: Vec<String>,
    weighted: Vec<i32>,
    round_pairs: Vec<i32>,
    threads: i32,
) -> Result<List> {
    let survey = panel(&survey, rows, options)?;
    let tuned = panel(&tuned, rows, options)?;
    let base = panel(&base, rows, options)?;
    let counts = weights(counts);
    let facets = facets(family_names, family_levels, family_codes)?;
    let chosen = variants(
        variant_names,
        dispersion,
        adaptability,
        structure,
        clipped,
        aggregate,
        weighted,
        round_pairs,
    )?;
    let pairs = popfidelity::groups::compare(
        &survey,
        &tuned,
        &base,
        counts.as_deref(),
        &facets,
        &chosen,
        threads.max(0) as usize,
    )
    .map_err(failure)?;
    let mut numbers: Vec<String> = NUMERIC_COLUMNS
        .iter()
        .map(|name| name.to_string())
        .collect();
    numbers.extend(NUMERIC_COLUMNS.iter().map(|name| format!("base_{name}")));
    let mut table = Table::new(
        &[
            "group",
            "level",
            "variant",
            "binding_component",
            "base_binding_component",
        ],
        numbers,
    );
    for pair in &pairs {
        for (index, variant) in chosen.iter().enumerate() {
            let mut values = evaluation_values(&pair.tuned[index]).to_vec();
            values.extend(evaluation_values(&pair.base[index]));
            table.push(
                vec![
                    pair.group.clone(),
                    pair.level.clone(),
                    variant.name.clone(),
                    binding(&pair.tuned[index]),
                    binding(&pair.base[index]),
                ],
                values,
            );
        }
    }
    table.into_list()
}

#[extendr]
fn rs_cell_errors(survey: Vec<f64>, model: Vec<f64>, rows: i32, options: i32) -> Result<Vec<f64>> {
    popfidelity::pfs::cell_errors(
        &panel(&survey, rows, options)?,
        &panel(&model, rows, options)?,
    )
    .map_err(failure)
}

#[extendr]
fn rs_quality_bands(errors: Vec<f64>) -> Vec<String> {
    errors
        .into_iter()
        .map(|error| popfidelity::structure::quality_band(error).to_string())
        .collect()
}

#[extendr]
fn rs_variant_catalogue() -> Result<List> {
    let mut table = Table::new(
        &[
            "name",
            "dispersion",
            "adaptability",
            "structure",
            "aggregate",
        ],
        vec!["clipped".to_string(), "weighted".to_string()],
    );
    for variant in Variant::catalogue() {
        table.push(
            vec![
                variant.name.clone(),
                variant.dispersion.name().to_string(),
                variant.adaptability.name().to_string(),
                variant.structure.name().to_string(),
                variant.aggregate.name().to_string(),
            ],
            vec![
                f64::from(u8::from(variant.clipped)),
                f64::from(u8::from(variant.weighted)),
            ],
        );
    }
    table.into_list()
}

fn metric(
    name: &str,
    options: usize,
    epsilon: Nullable<f64>,
    base: Nullable<f64>,
    bandwidth: Nullable<f64>,
    positions: Nullable<Vec<f64>>,
) -> Result<Metric> {
    let settings = MetricSettings {
        epsilon: epsilon.into_option(),
        base: base.into_option(),
        bandwidth: bandwidth.into_option(),
        positions: positions.into_option(),
    };
    Metric::from_name(name, &settings, options).map_err(failure)
}

#[extendr]
fn rs_distance(
    name: &str,
    reference: Vec<f64>,
    reference_rows: i32,
    compared: Vec<f64>,
    compared_rows: i32,
    options: i32,
    epsilon: Nullable<f64>,
    base: Nullable<f64>,
    bandwidth: Nullable<f64>,
    positions: Nullable<Vec<f64>>,
) -> Result<Vec<f64>> {
    let reference = panel(&reference, reference_rows, options)?;
    let compared = panel(&compared, compared_rows, options)?;
    let chosen = metric(name, options as usize, epsilon, base, bandwidth, positions)?;
    popfidelity::distance::rowwise(&chosen, &reference, &compared).map_err(failure)
}

#[extendr]
fn rs_pairwise(
    name: &str,
    cells: Vec<f64>,
    rows: i32,
    options: i32,
    epsilon: Nullable<f64>,
    base: Nullable<f64>,
    bandwidth: Nullable<f64>,
    positions: Nullable<Vec<f64>>,
) -> Result<Vec<f64>> {
    let cells = panel(&cells, rows, options)?;
    let chosen = metric(name, options as usize, epsilon, base, bandwidth, positions)?;
    Ok(popfidelity::distance::condensed(&chosen, &cells))
}

#[extendr]
fn rs_metric_names() -> Vec<String> {
    popfidelity::distance::METRIC_NAMES
        .iter()
        .map(|name| name.to_string())
        .collect()
}

#[extendr]
fn rs_rowwise_summary(
    summary: &str,
    cells: Vec<f64>,
    rows: i32,
    options: i32,
    base: f64,
) -> Result<Vec<f64>> {
    let cells = panel(&cells, rows, options)?;
    let values = (0..cells.rows())
        .map(|row| {
            let distribution = cells.row(row);
            match summary {
                "entropy" => Ok(popfidelity::distance::entropy(distribution, base)),
                "normalised_entropy" => Ok(popfidelity::distance::normalised_entropy(distribution)),
                "effective_categories" => {
                    Ok(popfidelity::dispersion::effective_categories(distribution))
                }
                "collision" => Ok(popfidelity::distance::collision(distribution)),
                "modal_concentration" => {
                    Ok(popfidelity::dispersion::modal_concentration(distribution))
                }
                other => Err(Error::Other(format!("unknown summary: {other}"))),
            }
        })
        .collect::<Result<Vec<f64>>>()?;
    Ok(values)
}

#[extendr]
fn rs_correlation(method: &str, first: Vec<f64>, second: Vec<f64>) -> Result<Vec<f64>> {
    let count = first.len();
    let statistic = match Structure::from_name(method).map_err(failure)? {
        Structure::Spearman => popfidelity::rank::spearman(&first, &second),
        Structure::Pearson => popfidelity::rank::pearson(&first, &second),
        Structure::Kendall => {
            return Ok(vec![
                popfidelity::rank::kendall_tau_b(&first, &second),
                f64::NAN,
            ]);
        }
    };
    Ok(vec![
        statistic,
        popfidelity::special::correlation_p_value(statistic, count),
    ])
}

#[extendr]
fn rs_student_t_ppf(probability: f64, freedom: f64) -> f64 {
    popfidelity::special::student_t_ppf(probability, freedom)
}

#[extendr]
fn rs_pooled_t_interval(deviations: Vec<f64>, runs: Vec<f64>, confidence: f64) -> Vec<f64> {
    popfidelity::replicates::pooled_t_interval(&deviations, &runs, confidence)
}

#[extendr]
fn rs_mean_interval(values: Vec<f64>, confidence: f64) -> Vec<f64> {
    let (centre, half) = popfidelity::replicates::mean_interval(&values, confidence);
    vec![centre, half]
}

#[extendr]
fn rs_baseline(
    kind: &str,
    cells: Vec<f64>,
    rows: i32,
    options: i32,
    seed: f64,
) -> Result<Vec<f64>> {
    let cells = panel(&cells, rows, options)?;
    let prediction = match kind {
        "survey_center" => popfidelity::baselines::survey_center(&cells),
        "leave_one_out" => popfidelity::baselines::leave_one_out(&cells).map_err(failure)?,
        "uniform" => {
            popfidelity::baselines::uniform(cells.rows(), cells.options()).map_err(failure)?
        }
        "majority" => popfidelity::baselines::majority(&cells),
        "permute_cells" => popfidelity::baselines::permute_cells(&cells, seed as u64),
        other => return Err(Error::Other(format!("unknown baseline: {other}"))),
    };
    let rows = prediction.rows();
    let columns = prediction.options();
    let mut column_major = vec![0.0; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            column_major[column * rows + row] = prediction.row(row)[column];
        }
    }
    Ok(column_major)
}

#[extendr]
fn rs_above_null(score: f64, null: f64) -> f64 {
    popfidelity::baselines::above_null(score, null)
}

#[extendr]
fn rs_steerability(reference: Vec<f64>, steered: Vec<f64>, rows: i32, positions: Vec<f64>) -> f64 {
    let columns = reference.len();
    let values = row_major(&steered, rows as usize, columns);
    let candidates: Vec<Vec<f64>> = (0..rows as usize)
        .map(|row| values[row * columns..(row + 1) * columns].to_vec())
        .collect();
    popfidelity::align::steerability(&reference, &candidates, &positions)
}

#[extendr]
fn rs_consistency(alignment: Vec<f64>, rows: i32, columns: i32) -> Vec<f64> {
    let (rows, columns) = (rows as usize, columns as usize);
    let values = row_major(&alignment, rows, columns);
    let table: Vec<Vec<f64>> = (0..rows)
        .map(|row| values[row * columns..(row + 1) * columns].to_vec())
        .collect();
    let (best, share) = popfidelity::align::consistency(&table);
    vec![best as f64, share]
}

#[extendr]
fn rs_reference_baseline(kind: &str, cells: Vec<f64>, rows: i32, options: i32) -> Result<Vec<f64>> {
    let cells = panel(&cells, rows, options)?;
    let function: fn(&[f64]) -> f64 = match kind {
        "uniform" => popfidelity::align::uniform_baseline,
        "majority" => popfidelity::align::majority_baseline,
        other => return Err(Error::Other(format!("unknown baseline: {other}"))),
    };
    Ok((0..cells.rows())
        .map(|row| function(cells.row(row)))
        .collect())
}

#[extendr]
fn rs_simbench_score(model_tvd: Vec<f64>, uniform_tvd: Vec<f64>, per_item: bool) -> f64 {
    popfidelity::align::simbench_score(&model_tvd, &uniform_tvd, per_item)
}

#[extendr]
fn rs_resampling_floor(reference: Vec<f64>, respondents: i32, draws: i32, seed: f64) -> f64 {
    popfidelity::align::resampling_floor(
        &reference,
        respondents.max(0) as usize,
        draws.max(0) as usize,
        seed as u64,
    )
}

#[extendr]
fn rs_threshold_curve(distances: Vec<f64>, thresholds: Vec<f64>) -> Vec<f64> {
    popfidelity::align::threshold_curve(&distances, &thresholds)
}

#[extendr]
fn rs_normalised_variance(
    cells: Vec<f64>,
    rows: i32,
    options: i32,
    positions: Vec<f64>,
) -> Result<Vec<f64>> {
    let cells = panel(&cells, rows, options)?;
    Ok((0..cells.rows())
        .map(|row| popfidelity::dispersion::normalised_variance(cells.row(row), &positions))
        .collect())
}

#[extendr]
fn rs_gap_inflation(
    survey: Vec<f64>,
    model: Vec<f64>,
    rows: i32,
    options: i32,
    from_option: i32,
) -> Result<Vec<f64>> {
    let survey = panel(&survey, rows, options)?;
    let model = panel(&model, rows, options)?;
    let split = |cells: &Panel| -> Vec<Vec<f64>> {
        (0..cells.rows())
            .map(|row| cells.row(row).to_vec())
            .collect()
    };
    let (survey_rows, model_rows) = (split(&survey), split(&model));
    let from = from_option.max(0) as usize;
    Ok(vec![
        popfidelity::dispersion::high_end_gap(&survey_rows, from),
        popfidelity::dispersion::high_end_gap(&model_rows, from),
        popfidelity::dispersion::gap_inflation(&survey_rows, &model_rows, from),
    ])
}

#[extendr]
fn rs_support_collapse(
    survey: Vec<f64>,
    model: Vec<f64>,
    rows: i32,
    options: i32,
    threshold: f64,
) -> Result<List> {
    let survey = panel(&survey, rows, options)?;
    let model = panel(&model, rows, options)?;
    let mut table = Table::new(
        &[],
        vec![
            "collapsed_options".to_string(),
            "unexpressed_prevalence".to_string(),
        ],
    );
    for row in 0..survey.rows() {
        let (count, share) =
            popfidelity::dispersion::support_collapse(survey.row(row), model.row(row), threshold);
        table.push(Vec::new(), vec![count as f64, share]);
    }
    table.into_list()
}

#[extendr]
fn rs_eta_squared(
    cells: Vec<f64>,
    rows: i32,
    options: i32,
    counts: Vec<f64>,
    positions: Vec<f64>,
) -> Result<f64> {
    Ok(popfidelity::dispersion::eta_squared(
        &panel(&cells, rows, options)?,
        &counts,
        &positions,
    ))
}

#[extendr]
fn rs_association(cells: Vec<f64>, rows: i32, options: i32, counts: Vec<f64>) -> Result<Vec<f64>> {
    let (statistic, p_value, cramers_v) =
        popfidelity::dispersion::association(&panel(&cells, rows, options)?, &counts);
    Ok(vec![statistic, p_value, cramers_v])
}

#[extendr]
fn rs_mantel(
    first: Vec<f64>,
    second: Vec<f64>,
    method: &str,
    permutations: i32,
    alternative: &str,
    seed: f64,
    threads: i32,
) -> Result<Vec<f64>> {
    let method = Structure::from_name(method).map_err(failure)?;
    let alternative = Alternative::from_name(alternative).map_err(failure)?;
    let result = popfidelity::structure::mantel(
        &first,
        &second,
        method,
        permutations.max(0) as usize,
        alternative,
        seed as u64,
        threads.max(0) as usize,
    )
    .map_err(failure)?;
    Ok(vec![
        result.statistic,
        result.p_value,
        result.permutations as f64,
        result.null_mean,
        result.null_sd,
    ])
}

#[extendr]
fn rs_resampled_scores(
    kind: &str,
    survey: Vec<f64>,
    model: Vec<f64>,
    rows: i32,
    options: i32,
    counts: Nullable<Vec<f64>>,
    variant_name: String,
    dispersion: String,
    adaptability: String,
    structure: String,
    clipped: i32,
    aggregate: String,
    weighted: i32,
    round_pairs: i32,
    draws: i32,
    seed: f64,
    threads: i32,
) -> Result<List> {
    let survey = panel(&survey, rows, options)?;
    let model = panel(&model, rows, options)?;
    let counts = weights(counts);
    let chosen = variants(
        vec![variant_name],
        vec![dispersion],
        vec![adaptability],
        vec![structure],
        vec![clipped],
        vec![aggregate],
        vec![weighted],
        vec![round_pairs],
    )?
    .remove(0);
    let function = match kind {
        "bootstrap" => popfidelity::uncertainty::bootstrap_cells,
        "permutation" => popfidelity::uncertainty::permutation_null,
        other => return Err(Error::Other(format!("unknown resampling: {other}"))),
    };
    let draws = function(
        &survey,
        &model,
        counts.as_deref(),
        &chosen,
        draws.max(0) as usize,
        seed as u64,
        threads.max(0) as usize,
    )
    .map_err(failure)?;
    let names = [
        "e_mean_nemd",
        "adaptability_ratio",
        "rho_structure",
        "rho_orientation",
        "c_center_nemd",
        "score_accuracy",
        "score_adaptability",
        "score_structure",
        "score_center",
        "pfs",
    ];
    let mut table = Table::new(&[], names.iter().map(|name| name.to_string()).collect());
    for scores in &draws {
        table.push(
            Vec::new(),
            vec![
                scores.e_mean,
                scores.adaptability_ratio,
                scores.structure_coefficient,
                scores.orientation_coefficient,
                scores.c_center,
                scores.accuracy,
                scores.adaptability,
                scores.structure,
                scores.center,
                scores.pfs,
            ],
        );
    }
    table.into_list()
}

#[extendr]
fn rs_icc(ratings: Vec<f64>, rows: i32, columns: i32, model: &str, average: bool) -> Result<f64> {
    let (rows, columns) = (rows as usize, columns as usize);
    let model = IccModel::from_name(model).map_err(failure)?;
    Ok(popfidelity::reliability::icc(
        &row_major(&ratings, rows, columns),
        rows,
        columns,
        model,
        average,
    ))
}

#[extendr]
fn rs_cronbach_alpha(scores: Vec<f64>, rows: i32, columns: i32) -> f64 {
    let (rows, columns) = (rows as usize, columns as usize);
    popfidelity::reliability::cronbach_alpha(&row_major(&scores, rows, columns), rows, columns)
}

#[extendr]
fn rs_spearman_brown(reliability: f64, factor: f64) -> f64 {
    popfidelity::reliability::spearman_brown(reliability, factor)
}

#[extendr]
fn rs_krippendorff_alpha(data: Vec<f64>, rows: i32, columns: i32, level: &str) -> Result<f64> {
    let (rows, columns) = (rows as usize, columns as usize);
    let level = Level::from_name(level).map_err(failure)?;
    Ok(popfidelity::reliability::krippendorff_alpha(
        &row_major(&data, rows, columns),
        rows,
        columns,
        level,
    ))
}

#[extendr]
fn rs_fleiss_kappa(counts: Vec<f64>, rows: i32, columns: i32) -> f64 {
    let (rows, columns) = (rows as usize, columns as usize);
    popfidelity::reliability::fleiss_kappa(&row_major(&counts, rows, columns), rows, columns)
}

#[extendr]
fn rs_noise_to_signal(seed_sd: f64, prompt_sd: f64, signal_sd: f64) -> f64 {
    popfidelity::reliability::noise_to_signal(seed_sd, prompt_sd, signal_sd)
}

#[extendr]
fn rs_mismatch_rate(first: Vec<i32>, second: Vec<i32>) -> f64 {
    let left: Vec<i64> = first.into_iter().map(i64::from).collect();
    let right: Vec<i64> = second.into_iter().map(i64::from).collect();
    popfidelity::reliability::mismatch_rate(&left, &right)
}

#[extendr]
fn rs_metric_registry() -> Result<List> {
    let mut table = Table::new(
        &[
            "id", "name", "family", "tier", "reads", "range", "better", "formula", "origin",
            "applied", "python", "r",
        ],
        Vec::new(),
    );
    for spec in popfidelity::registry::METRICS {
        table.push(
            vec![
                spec.id.to_string(),
                spec.name.to_string(),
                spec.family.to_string(),
                spec.tier.to_string(),
                spec.reads.to_string(),
                spec.range.to_string(),
                spec.better.to_string(),
                spec.formula.to_string(),
                spec.origin.join(", "),
                spec.applied.join(", "),
                spec.python.to_string(),
                spec.r.to_string(),
            ],
            Vec::new(),
        );
    }
    table.into_list()
}

#[extendr]
fn rs_benchmark_registry() -> Result<List> {
    let mut table = Table::new(&["id", "name", "score", "licence", "reference"], Vec::new());
    for spec in popfidelity::registry::BENCHMARKS {
        table.push(
            vec![
                spec.id.to_string(),
                spec.name.to_string(),
                spec.score.to_string(),
                spec.licence.to_string(),
                spec.reference.join(", "),
            ],
            Vec::new(),
        );
    }
    table.into_list()
}

#[extendr]
fn rs_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

extendr_module! {
    mod popfidelity;
    fn rs_score_groups;
    fn rs_compare;
    fn rs_cell_errors;
    fn rs_quality_bands;
    fn rs_variant_catalogue;
    fn rs_distance;
    fn rs_pairwise;
    fn rs_metric_names;
    fn rs_rowwise_summary;
    fn rs_correlation;
    fn rs_student_t_ppf;
    fn rs_pooled_t_interval;
    fn rs_mean_interval;
    fn rs_baseline;
    fn rs_above_null;
    fn rs_steerability;
    fn rs_consistency;
    fn rs_reference_baseline;
    fn rs_simbench_score;
    fn rs_resampling_floor;
    fn rs_threshold_curve;
    fn rs_normalised_variance;
    fn rs_gap_inflation;
    fn rs_support_collapse;
    fn rs_eta_squared;
    fn rs_association;
    fn rs_mantel;
    fn rs_resampled_scores;
    fn rs_icc;
    fn rs_cronbach_alpha;
    fn rs_spearman_brown;
    fn rs_krippendorff_alpha;
    fn rs_fleiss_kappa;
    fn rs_noise_to_signal;
    fn rs_mismatch_rate;
    fn rs_metric_registry;
    fn rs_benchmark_registry;
    fn rs_version;
}
