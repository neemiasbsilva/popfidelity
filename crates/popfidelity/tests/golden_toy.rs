use popfidelity::groups::{Facets, Family, POPULATION, score_groups};
use popfidelity::pfs::{Component, Variant, evaluate};
use popfidelity::{Panel, Result};

const SURVEY: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

fn binary(shares: &[f64]) -> Panel {
    let data: Vec<f64> = shares
        .iter()
        .flat_map(|&share| [share, 1.0 - share])
        .collect();
    Panel::new(data, shares.len(), 2).expect("binary distributions")
}

fn toy_variant() -> Variant {
    Variant {
        round_pairs: Some(10),
        ..Variant::default()
    }
}

fn close(found: f64, expected: f64) {
    assert!(
        (found - expected).abs() <= 1e-12,
        "found {found}, expected {expected}"
    );
}

#[test]
fn the_paper_toy_models_share_accuracy_and_centre_but_not_fidelity() -> Result<()> {
    let survey = binary(&SURVEY);
    let models = [
        (
            [0.15, 0.25, 0.35, 0.45],
            0.5,
            1.0,
            0.4f64.powf(1.0 / 3.0),
            Component::Adaptability,
        ),
        (
            [0.0, 0.2, 0.4, 0.6],
            1.0,
            1.0,
            0.8f64.powf(1.0 / 3.0),
            Component::Accuracy,
        ),
        ([0.0, 0.3, 0.6, 0.3], 1.0, 0.0, 0.0, Component::Structure),
    ];
    for (shares, adaptability, rho, pfs, binding) in models {
        let (_, scores) = evaluate(&survey, &binary(&shares), None, &toy_variant())?;
        close(scores.e_mean, 0.2);
        close(scores.accuracy, 0.8);
        close(scores.center, 0.8);
        close(scores.adaptability, adaptability);
        close(scores.structure_coefficient, rho);
        close(scores.pfs, pfs);
        assert_eq!(scores.binding, Some(binding));
    }
    Ok(())
}

#[test]
fn the_paper_toy_values_round_as_reported() -> Result<()> {
    let survey = binary(&SURVEY);
    let (_, first) = evaluate(
        &survey,
        &binary(&[0.15, 0.25, 0.35, 0.45]),
        None,
        &toy_variant(),
    )?;
    let (_, second) = evaluate(
        &survey,
        &binary(&[0.0, 0.2, 0.4, 0.6]),
        None,
        &toy_variant(),
    )?;
    assert_eq!(format!("{:.2}", first.pfs), "0.74");
    assert_eq!(format!("{:.2}", second.pfs), "0.93");
    Ok(())
}

#[test]
fn a_collapsed_model_is_flat_and_scores_zero() -> Result<()> {
    let survey = binary(&SURVEY);
    let (readings, scores) = evaluate(&survey, &binary(&[0.5; 4]), None, &Variant::default())?;
    assert!(readings.model_flat);
    assert!(readings.rho_spearman.is_nan());
    assert_eq!(scores.structure, 0.0);
    assert_eq!(scores.adaptability, 0.0);
    assert_eq!(scores.pfs, 0.0);
    Ok(())
}

#[test]
fn subgroups_follow_the_population_row_in_level_order() -> Result<()> {
    let survey = binary(&SURVEY);
    let model = binary(&[0.0, 0.2, 0.4, 0.6]);
    let facets = Facets {
        families: vec![Family::new(
            "half".to_string(),
            vec!["low".to_string(), "high".to_string(), "empty".to_string()],
            vec![0, 0, 1, -1],
        )?],
    };
    let groups = score_groups(&survey, &model, None, &facets, &[], 2)?;
    let labels: Vec<(&str, &str)> = groups
        .iter()
        .map(|row| (row.group.as_str(), row.level.as_str()))
        .collect();
    assert_eq!(
        labels,
        vec![(POPULATION, "all"), ("half", "low"), ("half", "high")]
    );
    assert_eq!(groups[1].evaluations[0].readings.n_cells, 2);
    assert!(groups[1].evaluations[0].readings.model_flat);
    assert_eq!(groups[2].evaluations[0].readings.n_cells, 1);
    assert!(groups[2].evaluations[0].scores.pfs.is_nan());
    Ok(())
}

#[test]
fn floating_noise_breaks_the_toy_ties_unless_pairs_are_rounded() -> Result<()> {
    let survey = binary(&SURVEY);
    let model = binary(&[0.0, 0.2, 0.4, 0.6]);
    let (_, raw) = evaluate(&survey, &model, None, &Variant::default())?;
    let (_, rounded) = evaluate(&survey, &model, None, &toy_variant())?;
    assert!(raw.structure_coefficient < 1.0);
    close(rounded.structure_coefficient, 1.0);
    Ok(())
}
