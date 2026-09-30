use crate::distance::argmax;
use crate::error::{Error, Result};
use crate::panel::Panel;
use crate::pfs::MIN_CELLS_FOR_DISPERSION;
use crate::random::Stream;

/// Predicts every cell with the equal-weight survey centre, the null PFS rejects.
pub fn survey_center(survey: &Panel) -> Panel {
    let centre = survey.mean_row();
    let mut data = Vec::with_capacity(survey.rows() * survey.options());
    for _ in 0..survey.rows() {
        data.extend_from_slice(&centre);
    }
    Panel::unchecked(data, survey.rows(), survey.options()).expect("same shape as the survey")
}

/// Predicts each cell with the mean of the other cells.
pub fn leave_one_out(survey: &Panel) -> Result<Panel> {
    let rows = survey.rows();
    if rows < MIN_CELLS_FOR_DISPERSION {
        return Err(Error::Empty("other cells to predict from"));
    }
    let options = survey.options();
    let mut total = vec![0.0; options];
    for row in 0..rows {
        for (accumulator, value) in total.iter_mut().zip(survey.row(row)) {
            *accumulator += value;
        }
    }
    let mut data = Vec::with_capacity(rows * options);
    for row in 0..rows {
        for (option, value) in survey.row(row).iter().enumerate() {
            data.push((total[option] - value) / (rows - 1) as f64);
        }
    }
    Panel::unchecked(data, rows, options)
}

/// Predicts every cell with the uniform distribution.
pub fn uniform(rows: usize, options: usize) -> Result<Panel> {
    Panel::unchecked(vec![1.0 / options as f64; rows * options], rows, options)
}

/// Predicts each cell with all mass on its own most common answer.
pub fn majority(panel: &Panel) -> Panel {
    let options = panel.options();
    let mut data = vec![0.0; panel.rows() * options];
    for row in 0..panel.rows() {
        data[row * options + argmax(panel.row(row))] = 1.0;
    }
    Panel::unchecked(data, panel.rows(), options).expect("same shape as the panel")
}

/// The panel with its cells shuffled, breaking the link between distributions and cells.
pub fn permute_cells(panel: &Panel, seed: u64) -> Panel {
    let order = Stream::new(seed, 0).permutation(panel.rows());
    panel.subset(&order)
}

/// Rescales a score so the null scores zero and a perfect prediction one: `(score - null) / (1 - null)`.
pub fn above_null(score: f64, null: f64) -> f64 {
    if !score.is_finite() || !null.is_finite() || null >= 1.0 {
        return f64::NAN;
    }
    (score - null) / (1.0 - null)
}
