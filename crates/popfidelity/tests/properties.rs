use popfidelity::distance::{METRIC_NAMES, Metric, MetricSettings, condensed_nemd, emd, nemd};
use popfidelity::pfs::{Variant, evaluate};
use popfidelity::random::Stream;
use popfidelity::reliability::{IccModel, Level, fleiss_kappa, icc, krippendorff_alpha};
use popfidelity::structure::{Alternative, mantel};
use popfidelity::uncertainty::bootstrap_cells;
use popfidelity::{Panel, Result};

const ASYMMETRIC: [&str; 5] = [
    "kl",
    "chi_square_divergence",
    "sd_ratio",
    "mean_difference",
    "top_agreement",
];

fn distribution(stream: &mut Stream, options: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..options).map(|_| 0.05 + stream.next_f64()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|value| value / total).collect()
}

fn panel(seed: u64, rows: usize, options: usize) -> Panel {
    let mut stream = Stream::new(seed, 0);
    let data: Vec<f64> = (0..rows)
        .flat_map(|_| distribution(&mut stream, options))
        .collect();
    Panel::new(data, rows, options).expect("random distributions")
}

fn shrunk(survey: &Panel, factor: f64) -> Panel {
    let centre = survey.mean_row();
    let data: Vec<f64> = (0..survey.rows())
        .flat_map(|row| {
            survey
                .row(row)
                .iter()
                .zip(&centre)
                .map(|(value, middle)| middle + factor * (value - middle))
                .collect::<Vec<f64>>()
        })
        .collect();
    Panel::new(data, survey.rows(), survey.options()).expect("shrunk distributions")
}

#[test]
fn every_metric_is_bounded_below_and_the_symmetric_ones_are_symmetric() -> Result<()> {
    let first = panel(1, 40, 5);
    let second = panel(2, 40, 5);
    for name in METRIC_NAMES {
        let metric = Metric::from_name(name, &MetricSettings::default(), 5)?;
        for row in 0..first.rows() {
            let forward = metric.between(first.row(row), second.row(row));
            assert!(forward.is_finite(), "{name} gave {forward}");
            if !name.contains("difference") {
                assert!(forward >= -1e-12, "{name} gave {forward}");
            }
            if !ASYMMETRIC.contains(&name) {
                let backward = metric.between(second.row(row), first.row(row));
                assert!(
                    (forward - backward).abs() < 1e-12,
                    "{name} is not symmetric"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nemd_is_emd_over_the_scale_length_and_vanishes_on_equal_rows() {
    let cells = panel(3, 30, 7);
    for row in 1..cells.rows() {
        let (left, right) = (cells.row(row - 1), cells.row(row));
        assert!((emd(left, right) - 6.0 * nemd(left, right)).abs() < 1e-12);
        assert!(nemd(left, left).abs() < 1e-15);
        assert!(nemd(left, right) <= 1.0);
    }
}

#[test]
fn shrinking_toward_the_centre_sets_adaptability_to_the_factor_and_keeps_structure() -> Result<()> {
    let survey = panel(4, 25, 5);
    for factor in [0.25, 0.5, 0.8] {
        let model = shrunk(&survey, factor);
        let (_, scores) = evaluate(&survey, &model, None, &Variant::default())?;
        assert!((scores.adaptability_ratio - factor).abs() < 1e-12);
        assert!((scores.structure_coefficient - 1.0).abs() < 1e-12);
        assert!((scores.center - 1.0).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn a_model_that_answers_every_cell_alike_has_no_structure() -> Result<()> {
    let survey = panel(5, 12, 4);
    let model = shrunk(&survey, 0.0);
    let (readings, scores) = evaluate(&survey, &model, None, &Variant::default())?;
    assert!(readings.model_flat);
    assert!(scores.structure_coefficient.is_nan());
    assert_eq!(scores.structure, 0.0);
    assert_eq!(scores.pfs, 0.0);
    Ok(())
}

fn reversed(survey: &Panel) -> Panel {
    let data: Vec<f64> = (0..survey.rows())
        .flat_map(|row| survey.row(row).iter().rev().copied().collect::<Vec<f64>>())
        .collect();
    Panel::new(data, survey.rows(), survey.options()).expect("reversed distributions")
}

fn one_mean_answer() -> Panel {
    let data = vec![
        0.5, 0.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.5, 0.25, 0.125, 0.75, 0.125,
    ];
    Panel::new(data, 4, 3).expect("distributions with one mean answer")
}

#[test]
fn reversing_the_answer_scale_keeps_every_distance_but_loses_structure() -> Result<()> {
    let survey = panel(9, 25, 5);
    let model = reversed(&survey);
    let (_, scores) = evaluate(&survey, &model, None, &Variant::default())?;
    assert!((scores.adaptability_ratio - 1.0).abs() < 1e-12);
    assert!((scores.structure_coefficient - 1.0).abs() < 1e-12);
    assert!((scores.orientation_coefficient + 1.0).abs() < 1e-12);
    assert_eq!(scores.structure, 0.0);
    assert_eq!(scores.pfs, 0.0);
    let unclipped = Variant::named("unclipped_structure")?;
    let (_, signed) = evaluate(&survey, &model, None, &unclipped)?;
    assert!((signed.structure + 1.0).abs() < 1e-12);
    assert!(signed.pfs < 0.0);
    Ok(())
}

#[test]
fn a_survey_whose_cells_share_one_mean_answer_asks_for_no_ordering() -> Result<()> {
    let survey = one_mean_answer();
    let (readings, scores) = evaluate(&survey, &survey, None, &Variant::default())?;
    assert!(!readings.survey_ordered);
    assert!(scores.orientation_coefficient.is_nan());
    assert!((scores.structure - 1.0).abs() < 1e-12);
    assert!((scores.pfs - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn a_model_whose_cells_share_one_mean_answer_earns_no_structure() -> Result<()> {
    let survey = panel(10, 4, 3);
    let model = one_mean_answer();
    let (readings, scores) = evaluate(&survey, &model, None, &Variant::default())?;
    assert!(readings.survey_ordered);
    assert!(!readings.model_flat);
    assert!(scores.structure_coefficient.is_finite());
    assert!(scores.orientation_coefficient.is_nan());
    assert_eq!(scores.structure, 0.0);
    assert_eq!(scores.pfs, 0.0);
    Ok(())
}

#[test]
fn reordering_the_cells_of_both_sides_leaves_every_score_unchanged() -> Result<()> {
    let survey = panel(6, 20, 4);
    let model = panel(7, 20, 4);
    let order = Stream::new(8, 0).permutation(20);
    let (_, original) = evaluate(&survey, &model, None, &Variant::default())?;
    let (_, reordered) = evaluate(
        &survey.subset(&order),
        &model.subset(&order),
        None,
        &Variant::default(),
    )?;
    for (first, second) in [
        (original.accuracy, reordered.accuracy),
        (original.adaptability, reordered.adaptability),
        (original.structure, reordered.structure),
        (original.pfs, reordered.pfs),
    ] {
        assert!((first - second).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn resampling_and_permutation_tests_do_not_depend_on_the_thread_count() -> Result<()> {
    let survey = panel(9, 30, 4);
    let model = panel(10, 30, 4);
    let one = bootstrap_cells(&survey, &model, None, &Variant::default(), 64, 3, 1)?;
    let many = bootstrap_cells(&survey, &model, None, &Variant::default(), 64, 3, 4)?;
    for (first, second) in one.iter().zip(&many) {
        assert_eq!(first.pfs.to_bits(), second.pfs.to_bits());
    }
    let pairs = condensed_nemd(&survey);
    let shuffled = condensed_nemd(&model);
    let single = mantel(
        &pairs,
        &shuffled,
        popfidelity::pfs::Structure::Spearman,
        199,
        Alternative::Greater,
        11,
        1,
    )?;
    let threaded = mantel(
        &pairs,
        &shuffled,
        popfidelity::pfs::Structure::Spearman,
        199,
        Alternative::Greater,
        11,
        4,
    )?;
    assert_eq!(single.p_value.to_bits(), threaded.p_value.to_bits());
    assert!(single.p_value > 0.0 && single.p_value <= 1.0);
    Ok(())
}

#[test]
fn reliability_statistics_match_their_reference_values() -> Result<()> {
    let coders = [
        [
            1.0,
            2.0,
            3.0,
            3.0,
            2.0,
            1.0,
            4.0,
            1.0,
            2.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        [
            1.0,
            2.0,
            3.0,
            3.0,
            2.0,
            2.0,
            4.0,
            1.0,
            2.0,
            5.0,
            f64::NAN,
            3.0,
        ],
        [
            f64::NAN,
            3.0,
            3.0,
            3.0,
            2.0,
            3.0,
            4.0,
            2.0,
            2.0,
            5.0,
            1.0,
            f64::NAN,
        ],
        [
            1.0,
            2.0,
            3.0,
            3.0,
            2.0,
            4.0,
            4.0,
            1.0,
            2.0,
            5.0,
            1.0,
            f64::NAN,
        ],
    ];
    let units: Vec<f64> = (0..12)
        .flat_map(|unit| coders.iter().map(move |coder| coder[unit]))
        .collect();
    let alpha = krippendorff_alpha(&units, 12, 4, Level::from_name("nominal")?);
    assert!((alpha - 0.743421052631579).abs() < 1e-12);
    let ratings = [
        9.0, 2.0, 5.0, 8.0, 6.0, 1.0, 3.0, 2.0, 8.0, 4.0, 6.0, 8.0, 7.0, 1.0, 2.0, 6.0, 10.0, 5.0,
        6.0, 9.0, 6.0, 2.0, 4.0, 7.0,
    ];
    let agreement = icc(&ratings, 6, 4, IccModel::Agreement, false);
    assert!((agreement - 0.28976377952755916).abs() < 1e-12);
    let counts = [
        0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 2.0, 6.0, 4.0, 2.0, 0.0, 0.0, 3.0, 5.0, 6.0, 0.0, 3.0, 9.0,
        2.0, 0.0, 2.0, 2.0, 8.0, 1.0, 1.0, 7.0, 7.0, 0.0, 0.0, 0.0, 3.0, 2.0, 6.0, 3.0, 0.0, 2.0,
        5.0, 3.0, 2.0, 2.0, 6.0, 5.0, 2.0, 1.0, 0.0, 0.0, 2.0, 2.0, 3.0, 7.0,
    ];
    assert!((fleiss_kappa(&counts, 10, 5) - 0.20993070442195522).abs() < 1e-12);
    Ok(())
}
