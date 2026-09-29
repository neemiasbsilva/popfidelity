use crate::error::Result;
use crate::panel::Panel;
use crate::parallel::map_indexed;
use crate::pfs::{Needs, Scores, Variant, read, score};
use crate::random::Stream;

fn scores_on(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    variant: &Variant,
) -> Result<Scores> {
    let readings = read(
        survey,
        model,
        weights,
        Needs::of(std::slice::from_ref(variant)),
        variant.round_pairs,
    )?;
    score(&readings, variant)
}

/// Scores of `draws` resamples of the cells with replacement, each draw seeded independently.
pub fn bootstrap_cells(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    variant: &Variant,
    draws: usize,
    seed: u64,
    threads: usize,
) -> Result<Vec<Scores>> {
    survey.same_shape(model)?;
    let rows = survey.rows();
    map_indexed(draws, threads, |draw| {
        let picked = Stream::new(seed, draw as u64).resample(rows, rows);
        let picked_weights: Option<Vec<f64>> =
            weights.map(|values| picked.iter().map(|&index| values[index]).collect());
        scores_on(
            &survey.subset(&picked),
            &model.subset(&picked),
            picked_weights.as_deref(),
            variant,
        )
    })
    .into_iter()
    .collect()
}

/// Scores after shuffling which cell each model distribution belongs to, the null of no correspondence.
pub fn permutation_null(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    variant: &Variant,
    draws: usize,
    seed: u64,
    threads: usize,
) -> Result<Vec<Scores>> {
    survey.same_shape(model)?;
    let rows = survey.rows();
    map_indexed(draws, threads, |draw| {
        let order = Stream::new(seed, draw as u64).permutation(rows);
        scores_on(survey, &model.subset(&order), weights, variant)
    })
    .into_iter()
    .collect()
}
