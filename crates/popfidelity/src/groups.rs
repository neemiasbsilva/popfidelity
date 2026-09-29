use crate::error::{Error, Result};
use crate::panel::Panel;
use crate::parallel::map_indexed;
use crate::pfs::{Needs, Readings, Scores, Variant, read, score};

/// Group name of the row scored on every cell.
pub const POPULATION: &str = "population";

/// Level name of the row scored on every cell.
pub const EVERY_CELL: &str = "all";

/// One demographic family: its level names in reporting order and each cell's level (-1 when missing).
#[derive(Debug, Clone, PartialEq)]
pub struct Family {
    pub name: String,
    pub levels: Vec<String>,
    pub codes: Vec<i64>,
}

impl Family {
    /// Checks that every code names a level or is -1.
    pub fn new(name: String, levels: Vec<String>, codes: Vec<i64>) -> Result<Family> {
        let count = levels.len() as i64;
        if let Some(bad) = codes.iter().find(|&&code| code < -1 || code >= count) {
            return Err(Error::Mismatch(format!(
                "family {name} has level code {bad} but {count} levels"
            )));
        }
        Ok(Family {
            name,
            levels,
            codes,
        })
    }
}

/// The demographic families whose levels are scored as subgroups.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Facets {
    pub families: Vec<Family>,
}

/// A named subset of cells: the pooled population or one level of one family.
#[derive(Debug, Clone, PartialEq)]
pub struct CellSet {
    pub group: String,
    pub level: String,
    pub indices: Vec<usize>,
}

/// The pooled set of every cell followed by each present level of each family, in reporting order.
pub fn cell_sets(rows: usize, facets: &Facets) -> Result<Vec<CellSet>> {
    let mut sets = vec![CellSet {
        group: POPULATION.to_string(),
        level: EVERY_CELL.to_string(),
        indices: (0..rows).collect(),
    }];
    for family in &facets.families {
        if family.codes.len() != rows {
            return Err(Error::Mismatch(format!(
                "family {} assigns {} cells but there are {}",
                family.name,
                family.codes.len(),
                rows
            )));
        }
        for (code, level) in family.levels.iter().enumerate() {
            let indices: Vec<usize> = family
                .codes
                .iter()
                .enumerate()
                .filter(|(_, assigned)| **assigned == code as i64)
                .map(|(index, _)| index)
                .collect();
            if !indices.is_empty() {
                sets.push(CellSet {
                    group: family.name.clone(),
                    level: level.clone(),
                    indices,
                });
            }
        }
    }
    Ok(sets)
}

/// The readings and scores of one specification on one set of cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    pub readings: Readings,
    pub scores: Scores,
}

/// Every specification's evaluation of one subgroup.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupScores {
    pub group: String,
    pub level: String,
    pub evaluations: Vec<Evaluation>,
}

/// Both conditions of a paired comparison on the same subgroup cells.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedScores {
    pub group: String,
    pub level: String,
    pub tuned: Vec<Evaluation>,
    pub base: Vec<Evaluation>,
}

fn evaluations(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    variants: &[Variant],
) -> Result<Vec<Evaluation>> {
    let mut cache: Vec<(Option<u32>, Readings)> = Vec::new();
    let mut results = Vec::with_capacity(variants.len());
    for variant in variants {
        let position = cache
            .iter()
            .position(|(places, _)| *places == variant.round_pairs);
        let readings = match position {
            Some(found) => cache[found].1.clone(),
            None => {
                let sharing: Vec<Variant> = variants
                    .iter()
                    .filter(|other| other.round_pairs == variant.round_pairs)
                    .cloned()
                    .collect();
                let fresh = read(
                    survey,
                    model,
                    weights,
                    Needs::of(&sharing),
                    variant.round_pairs,
                )?;
                cache.push((variant.round_pairs, fresh.clone()));
                fresh
            }
        };
        let scores = score(&readings, variant)?;
        results.push(Evaluation { readings, scores });
    }
    Ok(results)
}

fn subset_weights(weights: Option<&[f64]>, indices: &[usize]) -> Option<Vec<f64>> {
    weights.map(|values| indices.iter().map(|&index| values[index]).collect())
}

fn default_variants(variants: &[Variant]) -> Vec<Variant> {
    if variants.is_empty() {
        vec![Variant::default()]
    } else {
        variants.to_vec()
    }
}

/// Scores the pooled population and every subgroup under each specification.
pub fn score_groups(
    survey: &Panel,
    model: &Panel,
    weights: Option<&[f64]>,
    facets: &Facets,
    variants: &[Variant],
    threads: usize,
) -> Result<Vec<GroupScores>> {
    survey.same_shape(model)?;
    let variants = default_variants(variants);
    let sets = cell_sets(survey.rows(), facets)?;
    let results = map_indexed(sets.len(), threads, |index| {
        let set = &sets[index];
        let weights = subset_weights(weights, &set.indices);
        evaluations(
            &survey.subset(&set.indices),
            &model.subset(&set.indices),
            weights.as_deref(),
            &variants,
        )
        .map(|evaluations| GroupScores {
            group: set.group.clone(),
            level: set.level.clone(),
            evaluations,
        })
    });
    results.into_iter().collect()
}

/// Scores a tuned and a base condition on the same cells, for the population and every subgroup.
pub fn compare(
    survey: &Panel,
    tuned: &Panel,
    base: &Panel,
    weights: Option<&[f64]>,
    facets: &Facets,
    variants: &[Variant],
    threads: usize,
) -> Result<Vec<PairedScores>> {
    survey.same_shape(tuned)?;
    survey.same_shape(base)?;
    let variants = default_variants(variants);
    let sets = cell_sets(survey.rows(), facets)?;
    let results = map_indexed(sets.len(), threads, |index| -> Result<PairedScores> {
        let set = &sets[index];
        let weights = subset_weights(weights, &set.indices);
        let reference = survey.subset(&set.indices);
        Ok(PairedScores {
            group: set.group.clone(),
            level: set.level.clone(),
            tuned: evaluations(
                &reference,
                &tuned.subset(&set.indices),
                weights.as_deref(),
                &variants,
            )?,
            base: evaluations(
                &reference,
                &base.subset(&set.indices),
                weights.as_deref(),
                &variants,
            )?,
        })
    });
    results.into_iter().collect()
}
