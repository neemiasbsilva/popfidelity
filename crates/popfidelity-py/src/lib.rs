use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use popfidelity::groups::{Evaluation, Facets, Family};
use popfidelity::pfs::{Adaptability, Aggregate, Dispersion, Structure, Variant};
use popfidelity::reliability::{IccModel, Level};
use popfidelity::structure::Alternative;
use popfidelity::{Metric, MetricSettings, Panel};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

create_exception!(_core, FidelityError, PyValueError);

type VariantSpec = (
    String,
    String,
    String,
    String,
    bool,
    String,
    bool,
    Option<u32>,
);

type FamilySpec<'py> = (String, Vec<String>, PyReadonlyArray1<'py, i64>);

fn failure(error: popfidelity::Error) -> PyErr {
    FidelityError::new_err(error.to_string())
}

fn row_major(array: &PyReadonlyArray2<'_, f64>) -> Vec<f64> {
    match array.as_slice() {
        Ok(values) if array.is_c_contiguous() => values.to_vec(),
        _ => array.as_array().iter().copied().collect(),
    }
}

fn panel(array: &PyReadonlyArray2<'_, f64>) -> PyResult<Panel> {
    let shape = array.shape();
    Panel::new(row_major(array), shape[0], shape[1]).map_err(failure)
}

fn vector(array: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    match array.as_slice() {
        Ok(values) => values.to_vec(),
        Err(_) => array.as_array().iter().copied().collect(),
    }
}

fn matrix(array: &PyReadonlyArray2<'_, f64>) -> (Vec<f64>, usize, usize) {
    let shape = array.shape();
    (row_major(array), shape[0], shape[1])
}

fn variant(spec: VariantSpec) -> PyResult<Variant> {
    let (name, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs) =
        spec;
    Ok(Variant {
        name,
        dispersion: Dispersion::from_name(&dispersion).map_err(failure)?,
        adaptability: Adaptability::from_name(&adaptability).map_err(failure)?,
        structure: Structure::from_name(&structure).map_err(failure)?,
        clipped,
        aggregate: Aggregate::from_name(&aggregate).map_err(failure)?,
        weighted,
        round_pairs,
    })
}

fn variants(specs: Vec<VariantSpec>) -> PyResult<Vec<Variant>> {
    specs.into_iter().map(variant).collect()
}

fn facets(specs: Vec<FamilySpec<'_>>) -> PyResult<Facets> {
    let mut families = Vec::with_capacity(specs.len());
    for (name, levels, codes) in specs {
        let codes: Vec<i64> = match codes.as_slice() {
            Ok(values) => values.to_vec(),
            Err(_) => codes.as_array().iter().copied().collect(),
        };
        families.push(Family::new(name, levels, codes).map_err(failure)?);
    }
    Ok(Facets { families })
}

fn settings(
    epsilon: Option<f64>,
    base: Option<f64>,
    bandwidth: Option<f64>,
    positions: Option<Vec<f64>>,
) -> MetricSettings {
    MetricSettings {
        epsilon,
        base,
        bandwidth,
        positions,
    }
}

fn fill_evaluation(row: &Bound<'_, PyDict>, prefix: &str, evaluation: &Evaluation) -> PyResult<()> {
    let readings = &evaluation.readings;
    let scores = &evaluation.scores;
    let names = [
        "e_q10_nemd",
        "e_q25_nemd",
        "e_median_nemd",
        "e_q75_nemd",
        "e_q90_nemd",
    ];
    let key = |name: &str| format!("{prefix}{name}");
    row.set_item(key("n_cells"), readings.n_cells)?;
    row.set_item(key("n_pairs"), readings.n_pairs)?;
    row.set_item(key("n_respondents"), readings.n_respondents)?;
    row.set_item(key("e_mean_nemd"), scores.e_mean)?;
    for (name, value) in names.iter().zip(readings.e_quantiles) {
        row.set_item(key(name), value)?;
    }
    row.set_item(key("d_survey"), scores.d_survey)?;
    row.set_item(key("d_model"), scores.d_model)?;
    row.set_item(key("adaptability_ratio"), scores.adaptability_ratio)?;
    row.set_item(key("rho_structure"), scores.structure_coefficient)?;
    row.set_item(key("rho_structure_p_value"), scores.structure_p_value)?;
    row.set_item(key("rho_orientation"), scores.orientation_coefficient)?;
    row.set_item(key("model_flat"), readings.model_flat)?;
    row.set_item(key("c_center_nemd"), scores.c_center)?;
    row.set_item(key("score_accuracy"), scores.accuracy)?;
    row.set_item(key("score_adaptability"), scores.adaptability)?;
    row.set_item(key("score_structure"), scores.structure)?;
    row.set_item(key("score_center"), scores.center)?;
    row.set_item(key("pfs"), scores.pfs)?;
    row.set_item(key("pfs_with_center"), scores.pfs_with_center)?;
    row.set_item(
        key("binding_component"),
        scores.binding.map(|component| component.name()),
    )?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (survey, model, weights, families, variant_specs, threads))]
fn score_groups<'py>(
    py: Python<'py>,
    survey: PyReadonlyArray2<'py, f64>,
    model: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    families: Vec<FamilySpec<'py>>,
    variant_specs: Vec<VariantSpec>,
    threads: usize,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let survey = panel(&survey)?;
    let model = panel(&model)?;
    let weights = weights.as_ref().map(vector);
    let facets = facets(families)?;
    let variants = variants(variant_specs)?;
    let groups = py
        .detach(|| {
            popfidelity::groups::score_groups(
                &survey,
                &model,
                weights.as_deref(),
                &facets,
                &variants,
                threads,
            )
        })
        .map_err(failure)?;
    let mut rows = Vec::new();
    for group in &groups {
        for (variant, evaluation) in variants.iter().zip(&group.evaluations) {
            let row = PyDict::new(py);
            row.set_item("group", &group.group)?;
            row.set_item("level", &group.level)?;
            row.set_item("variant", &variant.name)?;
            fill_evaluation(&row, "", evaluation)?;
            rows.push(row);
        }
    }
    Ok(rows)
}

#[pyfunction]
#[pyo3(signature = (survey, tuned, base, weights, families, variant_specs, threads))]
fn compare<'py>(
    py: Python<'py>,
    survey: PyReadonlyArray2<'py, f64>,
    tuned: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    families: Vec<FamilySpec<'py>>,
    variant_specs: Vec<VariantSpec>,
    threads: usize,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let survey = panel(&survey)?;
    let tuned = panel(&tuned)?;
    let base = panel(&base)?;
    let weights = weights.as_ref().map(vector);
    let facets = facets(families)?;
    let variants = variants(variant_specs)?;
    let pairs = py
        .detach(|| {
            popfidelity::groups::compare(
                &survey,
                &tuned,
                &base,
                weights.as_deref(),
                &facets,
                &variants,
                threads,
            )
        })
        .map_err(failure)?;
    let mut rows = Vec::new();
    for pair in &pairs {
        for (index, variant) in variants.iter().enumerate() {
            let row = PyDict::new(py);
            row.set_item("group", &pair.group)?;
            row.set_item("level", &pair.level)?;
            row.set_item("variant", &variant.name)?;
            fill_evaluation(&row, "", &pair.tuned[index])?;
            fill_evaluation(&row, "base_", &pair.base[index])?;
            rows.push(row);
        }
    }
    Ok(rows)
}

#[pyfunction]
fn cell_errors<'py>(
    py: Python<'py>,
    survey: PyReadonlyArray2<'py, f64>,
    model: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let errors =
        popfidelity::pfs::cell_errors(&panel(&survey)?, &panel(&model)?).map_err(failure)?;
    Ok(errors.into_pyarray(py))
}

#[pyfunction]
fn quality_bands(errors: PyReadonlyArray1<'_, f64>) -> Vec<&'static str> {
    vector(&errors)
        .into_iter()
        .map(popfidelity::structure::quality_band)
        .collect()
}

#[pyfunction]
fn variant_catalogue() -> Vec<VariantSpec> {
    Variant::catalogue()
        .into_iter()
        .map(|variant| {
            (
                variant.name,
                variant.dispersion.name().to_string(),
                variant.adaptability.name().to_string(),
                variant.structure.name().to_string(),
                variant.clipped,
                variant.aggregate.name().to_string(),
                variant.weighted,
                variant.round_pairs,
            )
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (metric, reference, compared, epsilon=None, base=None, bandwidth=None, positions=None))]
fn distance<'py>(
    py: Python<'py>,
    metric: &str,
    reference: PyReadonlyArray2<'py, f64>,
    compared: PyReadonlyArray2<'py, f64>,
    epsilon: Option<f64>,
    base: Option<f64>,
    bandwidth: Option<f64>,
    positions: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let reference = panel(&reference)?;
    let compared = panel(&compared)?;
    let metric = Metric::from_name(
        metric,
        &settings(epsilon, base, bandwidth, positions),
        reference.options(),
    )
    .map_err(failure)?;
    let values = popfidelity::distance::rowwise(&metric, &reference, &compared).map_err(failure)?;
    Ok(values.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (metric, cells, epsilon=None, base=None, bandwidth=None, positions=None))]
fn pairwise<'py>(
    py: Python<'py>,
    metric: &str,
    cells: PyReadonlyArray2<'py, f64>,
    epsilon: Option<f64>,
    base: Option<f64>,
    bandwidth: Option<f64>,
    positions: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cells = panel(&cells)?;
    let metric = Metric::from_name(
        metric,
        &settings(epsilon, base, bandwidth, positions),
        cells.options(),
    )
    .map_err(failure)?;
    let values = py.detach(|| popfidelity::distance::condensed(&metric, &cells));
    Ok(values.into_pyarray(py))
}

#[pyfunction]
fn metric_names() -> Vec<&'static str> {
    popfidelity::distance::METRIC_NAMES.to_vec()
}

#[pyfunction]
#[pyo3(signature = (cells, base=2.0))]
fn entropy<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray2<'py, f64>,
    base: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cells = panel(&cells)?;
    let values: Vec<f64> = (0..cells.rows())
        .map(|row| popfidelity::distance::entropy(cells.row(row), base))
        .collect();
    Ok(values.into_pyarray(py))
}

#[pyfunction]
fn rowwise_summary<'py>(
    py: Python<'py>,
    summary: &str,
    cells: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cells = panel(&cells)?;
    let function: fn(&[f64]) -> f64 = match summary {
        "normalised_entropy" => popfidelity::distance::normalised_entropy,
        "effective_categories" => popfidelity::dispersion::effective_categories,
        "collision" => popfidelity::distance::collision,
        "modal_concentration" => popfidelity::dispersion::modal_concentration,
        other => {
            return Err(FidelityError::new_err(format!("unknown summary: {other}")));
        }
    };
    let values: Vec<f64> = (0..cells.rows())
        .map(|row| function(cells.row(row)))
        .collect();
    Ok(values.into_pyarray(py))
}

#[pyfunction]
fn rank_average<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<f64>> {
    popfidelity::rank::average_ranks(&vector(&values)).into_pyarray(py)
}

#[pyfunction]
fn correlation(
    method: &str,
    first: PyReadonlyArray1<'_, f64>,
    second: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let first = vector(&first);
    let second = vector(&second);
    let count = first.len();
    let statistic = match Structure::from_name(method).map_err(failure)? {
        Structure::Spearman => popfidelity::rank::spearman(&first, &second),
        Structure::Pearson => popfidelity::rank::pearson(&first, &second),
        Structure::Kendall => {
            return Ok((popfidelity::rank::kendall_tau_b(&first, &second), f64::NAN));
        }
    };
    Ok((
        statistic,
        popfidelity::special::correlation_p_value(statistic, count),
    ))
}

#[pyfunction]
fn student_t_sf(statistic: f64, freedom: f64) -> f64 {
    popfidelity::special::student_t_sf(statistic, freedom)
}

#[pyfunction]
fn student_t_ppf(probability: f64, freedom: f64) -> f64 {
    popfidelity::special::student_t_ppf(probability, freedom)
}

#[pyfunction]
fn chi_square_sf(statistic: f64, freedom: f64) -> f64 {
    popfidelity::special::chi_square_sf(statistic, freedom)
}

#[pyfunction]
fn incomplete_beta(first: f64, second: f64, value: f64) -> f64 {
    popfidelity::special::incomplete_beta(first, second, value, 1.0 - value)
}

#[pyfunction]
fn pooled_t_interval<'py>(
    py: Python<'py>,
    deviations: PyReadonlyArray1<'py, f64>,
    runs: PyReadonlyArray1<'py, f64>,
    confidence: f64,
) -> Bound<'py, PyArray1<f64>> {
    popfidelity::replicates::pooled_t_interval(&vector(&deviations), &vector(&runs), confidence)
        .into_pyarray(py)
}

#[pyfunction]
fn mean_interval(values: PyReadonlyArray1<'_, f64>, confidence: f64) -> (f64, f64) {
    popfidelity::replicates::mean_interval(&vector(&values), confidence)
}

#[pyfunction]
#[pyo3(signature = (kind, cells, seed=0))]
fn baseline<'py>(
    py: Python<'py>,
    kind: &str,
    cells: PyReadonlyArray2<'py, f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cells = panel(&cells)?;
    let prediction = match kind {
        "survey_center" => popfidelity::baselines::survey_center(&cells),
        "leave_one_out" => popfidelity::baselines::leave_one_out(&cells).map_err(failure)?,
        "uniform" => {
            popfidelity::baselines::uniform(cells.rows(), cells.options()).map_err(failure)?
        }
        "majority" => popfidelity::baselines::majority(&cells),
        "permute_cells" => popfidelity::baselines::permute_cells(&cells, seed),
        other => return Err(FidelityError::new_err(format!("unknown baseline: {other}"))),
    };
    let array = PyArray1::from_vec(py, prediction.data().to_vec());
    array.reshape([prediction.rows(), prediction.options()])
}

#[pyfunction]
fn above_null(score: f64, null: f64) -> f64 {
    popfidelity::baselines::above_null(score, null)
}

#[pyfunction]
fn steerability(
    reference: PyReadonlyArray1<'_, f64>,
    steered: PyReadonlyArray2<'_, f64>,
    positions: Vec<f64>,
) -> f64 {
    let (data, rows, columns) = matrix(&steered);
    let candidates: Vec<Vec<f64>> = (0..rows)
        .map(|row| data[row * columns..(row + 1) * columns].to_vec())
        .collect();
    popfidelity::align::steerability(&vector(&reference), &candidates, &positions)
}

#[pyfunction]
fn consistency(alignment: PyReadonlyArray2<'_, f64>) -> (usize, f64) {
    let (data, rows, columns) = matrix(&alignment);
    let table: Vec<Vec<f64>> = (0..rows)
        .map(|row| data[row * columns..(row + 1) * columns].to_vec())
        .collect();
    popfidelity::align::consistency(&table)
}

#[pyfunction]
fn reference_baseline<'py>(
    py: Python<'py>,
    kind: &str,
    cells: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cells = panel(&cells)?;
    let function: fn(&[f64]) -> f64 = match kind {
        "uniform" => popfidelity::align::uniform_baseline,
        "majority" => popfidelity::align::majority_baseline,
        other => return Err(FidelityError::new_err(format!("unknown baseline: {other}"))),
    };
    let values: Vec<f64> = (0..cells.rows())
        .map(|row| function(cells.row(row)))
        .collect();
    Ok(values.into_pyarray(py))
}

#[pyfunction]
fn simbench_score(
    model_tvd: PyReadonlyArray1<'_, f64>,
    uniform_tvd: PyReadonlyArray1<'_, f64>,
    per_item: bool,
) -> f64 {
    popfidelity::align::simbench_score(&vector(&model_tvd), &vector(&uniform_tvd), per_item)
}

#[pyfunction]
fn resampling_floor(
    reference: PyReadonlyArray1<'_, f64>,
    respondents: usize,
    draws: usize,
    seed: u64,
) -> f64 {
    popfidelity::align::resampling_floor(&vector(&reference), respondents, draws, seed)
}

#[pyfunction]
fn threshold_curve<'py>(
    py: Python<'py>,
    distances: PyReadonlyArray1<'py, f64>,
    thresholds: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<f64>> {
    popfidelity::align::threshold_curve(&vector(&distances), &vector(&thresholds)).into_pyarray(py)
}

#[pyfunction]
fn normalised_variance<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray2<'py, f64>,
    positions: Vec<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cells = panel(&cells)?;
    let values: Vec<f64> = (0..cells.rows())
        .map(|row| popfidelity::dispersion::normalised_variance(cells.row(row), &positions))
        .collect();
    Ok(values.into_pyarray(py))
}

#[pyfunction]
fn gap_inflation(
    survey_groups: PyReadonlyArray2<'_, f64>,
    model_groups: PyReadonlyArray2<'_, f64>,
    from_option: usize,
) -> PyResult<(f64, f64, f64)> {
    let survey = panel(&survey_groups)?;
    let model = panel(&model_groups)?;
    let rows = |cells: &Panel| -> Vec<Vec<f64>> {
        (0..cells.rows())
            .map(|row| cells.row(row).to_vec())
            .collect()
    };
    let survey_rows = rows(&survey);
    let model_rows = rows(&model);
    Ok((
        popfidelity::dispersion::high_end_gap(&survey_rows, from_option),
        popfidelity::dispersion::high_end_gap(&model_rows, from_option),
        popfidelity::dispersion::gap_inflation(&survey_rows, &model_rows, from_option),
    ))
}

#[pyfunction]
fn support_collapse<'py>(
    py: Python<'py>,
    reference: PyReadonlyArray2<'py, f64>,
    compared: PyReadonlyArray2<'py, f64>,
    threshold: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let reference = panel(&reference)?;
    let compared = panel(&compared)?;
    let mut options = Vec::with_capacity(reference.rows());
    let mut prevalence = Vec::with_capacity(reference.rows());
    for row in 0..reference.rows() {
        let (count, share) = popfidelity::dispersion::support_collapse(
            reference.row(row),
            compared.row(row),
            threshold,
        );
        options.push(count as f64);
        prevalence.push(share);
    }
    Ok((options.into_pyarray(py), prevalence.into_pyarray(py)))
}

#[pyfunction]
fn eta_squared(
    cells: PyReadonlyArray2<'_, f64>,
    counts: PyReadonlyArray1<'_, f64>,
    positions: Vec<f64>,
) -> PyResult<f64> {
    Ok(popfidelity::dispersion::eta_squared(
        &panel(&cells)?,
        &vector(&counts),
        &positions,
    ))
}

#[pyfunction]
fn association(
    cells: PyReadonlyArray2<'_, f64>,
    counts: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64, f64)> {
    Ok(popfidelity::dispersion::association(
        &panel(&cells)?,
        &vector(&counts),
    ))
}

#[pyfunction]
#[pyo3(signature = (first, second, method, permutations, alternative, seed, threads))]
fn mantel<'py>(
    py: Python<'py>,
    first: PyReadonlyArray1<'py, f64>,
    second: PyReadonlyArray1<'py, f64>,
    method: &str,
    permutations: usize,
    alternative: &str,
    seed: u64,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let first = vector(&first);
    let second = vector(&second);
    let method = Structure::from_name(method).map_err(failure)?;
    let alternative = Alternative::from_name(alternative).map_err(failure)?;
    let result = py
        .detach(|| {
            popfidelity::structure::mantel(
                &first,
                &second,
                method,
                permutations,
                alternative,
                seed,
                threads,
            )
        })
        .map_err(failure)?;
    let row = PyDict::new(py);
    row.set_item("statistic", result.statistic)?;
    row.set_item("p_value", result.p_value)?;
    row.set_item("permutations", result.permutations)?;
    row.set_item("null_mean", result.null_mean)?;
    row.set_item("null_sd", result.null_sd)?;
    Ok(row)
}

fn draws_table<'py>(
    py: Python<'py>,
    draws: &[popfidelity::Scores],
) -> PyResult<Bound<'py, PyDict>> {
    let table = PyDict::new(py);
    let columns: [(&str, fn(&popfidelity::Scores) -> f64); 10] = [
        ("e_mean_nemd", |scores| scores.e_mean),
        ("adaptability_ratio", |scores| scores.adaptability_ratio),
        ("rho_structure", |scores| scores.structure_coefficient),
        ("rho_orientation", |scores| scores.orientation_coefficient),
        ("c_center_nemd", |scores| scores.c_center),
        ("score_accuracy", |scores| scores.accuracy),
        ("score_adaptability", |scores| scores.adaptability),
        ("score_structure", |scores| scores.structure),
        ("score_center", |scores| scores.center),
        ("pfs", |scores| scores.pfs),
    ];
    for (name, read) in columns {
        let values: Vec<f64> = draws.iter().map(read).collect();
        table.set_item(name, values.into_pyarray(py))?;
    }
    Ok(table)
}

#[pyfunction]
#[pyo3(signature = (kind, survey, model, weights, variant_spec, draws, seed, threads))]
fn resampled_scores<'py>(
    py: Python<'py>,
    kind: &str,
    survey: PyReadonlyArray2<'py, f64>,
    model: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    variant_spec: VariantSpec,
    draws: usize,
    seed: u64,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let survey = panel(&survey)?;
    let model = panel(&model)?;
    let weights = weights.as_ref().map(vector);
    let variant = variant(variant_spec)?;
    let function = match kind {
        "bootstrap" => popfidelity::uncertainty::bootstrap_cells,
        "permutation" => popfidelity::uncertainty::permutation_null,
        other => {
            return Err(FidelityError::new_err(format!(
                "unknown resampling: {other}"
            )));
        }
    };
    let scores = py
        .detach(|| {
            function(
                &survey,
                &model,
                weights.as_deref(),
                &variant,
                draws,
                seed,
                threads,
            )
        })
        .map_err(failure)?;
    draws_table(py, &scores)
}

#[pyfunction]
fn icc(ratings: PyReadonlyArray2<'_, f64>, model: &str, average: bool) -> PyResult<f64> {
    let (data, rows, columns) = matrix(&ratings);
    let model = IccModel::from_name(model).map_err(failure)?;
    Ok(popfidelity::reliability::icc(
        &data, rows, columns, model, average,
    ))
}

#[pyfunction]
fn cronbach_alpha(scores: PyReadonlyArray2<'_, f64>) -> f64 {
    let (data, rows, columns) = matrix(&scores);
    popfidelity::reliability::cronbach_alpha(&data, rows, columns)
}

#[pyfunction]
fn spearman_brown(reliability: f64, factor: f64) -> f64 {
    popfidelity::reliability::spearman_brown(reliability, factor)
}

#[pyfunction]
fn krippendorff_alpha(data: PyReadonlyArray2<'_, f64>, level: &str) -> PyResult<f64> {
    let (values, rows, columns) = matrix(&data);
    let level = Level::from_name(level).map_err(failure)?;
    Ok(popfidelity::reliability::krippendorff_alpha(
        &values, rows, columns, level,
    ))
}

#[pyfunction]
fn fleiss_kappa(counts: PyReadonlyArray2<'_, f64>) -> f64 {
    let (data, rows, columns) = matrix(&counts);
    popfidelity::reliability::fleiss_kappa(&data, rows, columns)
}

#[pyfunction]
fn noise_to_signal(seed_sd: f64, prompt_sd: f64, signal_sd: f64) -> f64 {
    popfidelity::reliability::noise_to_signal(seed_sd, prompt_sd, signal_sd)
}

#[pyfunction]
fn mismatch_rate(first: PyReadonlyArray1<'_, i64>, second: PyReadonlyArray1<'_, i64>) -> f64 {
    let left: Vec<i64> = first.as_array().iter().copied().collect();
    let right: Vec<i64> = second.as_array().iter().copied().collect();
    popfidelity::reliability::mismatch_rate(&left, &right)
}

#[pyfunction]
fn metric_registry<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    popfidelity::registry::METRICS
        .iter()
        .map(|spec| {
            let row = PyDict::new(py);
            row.set_item("id", spec.id)?;
            row.set_item("name", spec.name)?;
            row.set_item("family", spec.family)?;
            row.set_item("tier", spec.tier)?;
            row.set_item("reads", spec.reads)?;
            row.set_item("range", spec.range)?;
            row.set_item("better", spec.better)?;
            row.set_item("formula", spec.formula)?;
            row.set_item("origin", spec.origin.to_vec())?;
            row.set_item("applied", spec.applied.to_vec())?;
            row.set_item("python", spec.python)?;
            row.set_item("r", spec.r)?;
            Ok(row)
        })
        .collect()
}

#[pyfunction]
fn benchmark_registry<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    popfidelity::registry::BENCHMARKS
        .iter()
        .map(|spec| {
            let row = PyDict::new(py);
            row.set_item("id", spec.id)?;
            row.set_item("name", spec.name)?;
            row.set_item("score", spec.score)?;
            row.set_item("licence", spec.licence)?;
            row.set_item("reference", spec.reference.to_vec())?;
            Ok(row)
        })
        .collect()
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("FidelityError", module.py().get_type::<FidelityError>())?;
    module.add_function(wrap_pyfunction!(score_groups, module)?)?;
    module.add_function(wrap_pyfunction!(compare, module)?)?;
    module.add_function(wrap_pyfunction!(cell_errors, module)?)?;
    module.add_function(wrap_pyfunction!(quality_bands, module)?)?;
    module.add_function(wrap_pyfunction!(variant_catalogue, module)?)?;
    module.add_function(wrap_pyfunction!(distance, module)?)?;
    module.add_function(wrap_pyfunction!(pairwise, module)?)?;
    module.add_function(wrap_pyfunction!(metric_names, module)?)?;
    module.add_function(wrap_pyfunction!(entropy, module)?)?;
    module.add_function(wrap_pyfunction!(rowwise_summary, module)?)?;
    module.add_function(wrap_pyfunction!(rank_average, module)?)?;
    module.add_function(wrap_pyfunction!(correlation, module)?)?;
    module.add_function(wrap_pyfunction!(student_t_sf, module)?)?;
    module.add_function(wrap_pyfunction!(student_t_ppf, module)?)?;
    module.add_function(wrap_pyfunction!(chi_square_sf, module)?)?;
    module.add_function(wrap_pyfunction!(incomplete_beta, module)?)?;
    module.add_function(wrap_pyfunction!(pooled_t_interval, module)?)?;
    module.add_function(wrap_pyfunction!(mean_interval, module)?)?;
    module.add_function(wrap_pyfunction!(baseline, module)?)?;
    module.add_function(wrap_pyfunction!(above_null, module)?)?;
    module.add_function(wrap_pyfunction!(steerability, module)?)?;
    module.add_function(wrap_pyfunction!(consistency, module)?)?;
    module.add_function(wrap_pyfunction!(reference_baseline, module)?)?;
    module.add_function(wrap_pyfunction!(simbench_score, module)?)?;
    module.add_function(wrap_pyfunction!(resampling_floor, module)?)?;
    module.add_function(wrap_pyfunction!(threshold_curve, module)?)?;
    module.add_function(wrap_pyfunction!(normalised_variance, module)?)?;
    module.add_function(wrap_pyfunction!(gap_inflation, module)?)?;
    module.add_function(wrap_pyfunction!(support_collapse, module)?)?;
    module.add_function(wrap_pyfunction!(eta_squared, module)?)?;
    module.add_function(wrap_pyfunction!(association, module)?)?;
    module.add_function(wrap_pyfunction!(mantel, module)?)?;
    module.add_function(wrap_pyfunction!(resampled_scores, module)?)?;
    module.add_function(wrap_pyfunction!(icc, module)?)?;
    module.add_function(wrap_pyfunction!(cronbach_alpha, module)?)?;
    module.add_function(wrap_pyfunction!(spearman_brown, module)?)?;
    module.add_function(wrap_pyfunction!(krippendorff_alpha, module)?)?;
    module.add_function(wrap_pyfunction!(fleiss_kappa, module)?)?;
    module.add_function(wrap_pyfunction!(noise_to_signal, module)?)?;
    module.add_function(wrap_pyfunction!(mismatch_rate, module)?)?;
    module.add_function(wrap_pyfunction!(metric_registry, module)?)?;
    module.add_function(wrap_pyfunction!(benchmark_registry, module)?)?;
    module.add_function(wrap_pyfunction!(version, module)?)?;
    Ok(())
}
