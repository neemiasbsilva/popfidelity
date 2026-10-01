use crate::error::{Error, Result};

const SUM_TOLERANCE: f64 = 1e-6;

const NEGATIVE_TOLERANCE: f64 = -1e-9;

/// Response distributions stored row-major: one row per cell, one column per answer option.
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    rows: usize,
    options: usize,
    data: Vec<f64>,
}

impl Panel {
    /// Builds a panel from row-major values, checking the shape and that every row is a distribution.
    pub fn new(data: Vec<f64>, rows: usize, options: usize) -> Result<Panel> {
        let panel = Panel::unchecked(data, rows, options)?;
        panel.validate()?;
        Ok(panel)
    }

    /// Builds a panel from column-major values, as R stores matrices.
    pub fn from_column_major(data: &[f64], rows: usize, options: usize) -> Result<Panel> {
        if data.len() != rows * options {
            return Err(Error::Shape {
                expected: (rows, options),
                found: (data.len() / options.max(1), options),
            });
        }
        let mut row_major = vec![0.0; data.len()];
        for row in 0..rows {
            for option in 0..options {
                row_major[row * options + option] = data[option * rows + row];
            }
        }
        Panel::new(row_major, rows, options)
    }

    /// Builds a single-row panel from one distribution.
    pub fn single(row: &[f64]) -> Result<Panel> {
        Panel::new(row.to_vec(), 1, row.len())
    }

    pub(crate) fn unchecked(data: Vec<f64>, rows: usize, options: usize) -> Result<Panel> {
        if options < 2 {
            return Err(Error::TooFewOptions(options));
        }
        if data.len() != rows * options {
            return Err(Error::Shape {
                expected: (rows, options),
                found: (data.len() / options, options),
            });
        }
        Ok(Panel {
            rows,
            options,
            data,
        })
    }

    fn validate(&self) -> Result<()> {
        for row in 0..self.rows {
            let values = self.row(row);
            let mut total = 0.0;
            for &value in values {
                if !value.is_finite() || value < NEGATIVE_TOLERANCE {
                    return Err(Error::InvalidValue {
                        what: "share",
                        value,
                    });
                }
                total += value;
            }
            if (total - 1.0).abs() > SUM_TOLERANCE {
                return Err(Error::NotADistribution { row, sum: total });
            }
        }
        Ok(())
    }

    /// Number of cells.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of answer options.
    pub fn options(&self) -> usize {
        self.options
    }

    /// The row-major values.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// The distribution of one cell.
    pub fn row(&self, index: usize) -> &[f64] {
        &self.data[index * self.options..(index + 1) * self.options]
    }

    /// The panel restricted to the given cells, in the given order.
    pub fn subset(&self, indices: &[usize]) -> Panel {
        let mut data = Vec::with_capacity(indices.len() * self.options);
        for &index in indices {
            data.extend_from_slice(self.row(index));
        }
        Panel {
            rows: indices.len(),
            options: self.options,
            data,
        }
    }

    /// The equal-weight mean distribution over cells.
    pub fn mean_row(&self) -> Vec<f64> {
        let mut total = vec![0.0; self.options];
        for row in 0..self.rows {
            for (accumulator, value) in total.iter_mut().zip(self.row(row)) {
                *accumulator += value;
            }
        }
        let count = self.rows as f64;
        total.iter().map(|value| value / count).collect()
    }

    /// The mean distribution with each cell weighted by its share.
    pub fn weighted_mean_row(&self, shares: &[f64]) -> Vec<f64> {
        let mut total = vec![0.0; self.options];
        for row in 0..self.rows {
            for (accumulator, value) in total.iter_mut().zip(self.row(row)) {
                *accumulator += shares[row] * value;
            }
        }
        total
    }

    pub(crate) fn same_shape(&self, other: &Panel) -> Result<()> {
        if self.rows != other.rows || self.options != other.options {
            return Err(Error::Shape {
                expected: (self.rows, self.options),
                found: (other.rows, other.options),
            });
        }
        Ok(())
    }
}
