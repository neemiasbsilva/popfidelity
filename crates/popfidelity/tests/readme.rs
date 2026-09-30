use popfidelity::{Panel, Variant, evaluate};

#[test]
fn the_readme_example_scores_the_toy_model_m2() -> popfidelity::Result<()> {
    let survey = Panel::new(vec![0.2, 0.8, 0.4, 0.6, 0.6, 0.4, 0.8, 0.2], 4, 2)?;
    let model = Panel::new(vec![0.0, 1.0, 0.2, 0.8, 0.4, 0.6, 0.6, 0.4], 4, 2)?;
    let tied = Variant {
        round_pairs: Some(10),
        ..Variant::default()
    };
    let (_, scores) = evaluate(&survey, &model, None, &tied)?;
    assert!((scores.pfs - 0.8_f64.cbrt()).abs() < 1e-12);
    Ok(())
}
