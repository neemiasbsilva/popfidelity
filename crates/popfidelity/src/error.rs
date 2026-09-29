use std::fmt;

/// Why a set of distributions, weights or settings cannot be scored.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Shape {
        expected: (usize, usize),
        found: (usize, usize),
    },
    TooFewOptions(usize),
    NotADistribution {
        row: usize,
        sum: f64,
    },
    InvalidValue {
        what: &'static str,
        value: f64,
    },
    UnknownName {
        kind: &'static str,
        name: String,
    },
    MissingWeights,
    Empty(&'static str),
    Mismatch(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape { expected, found } => write!(
                formatter,
                "expected a {}x{} matrix, found {}x{}",
                expected.0, expected.1, found.0, found.1
            ),
            Error::TooFewOptions(count) => {
                write!(
                    formatter,
                    "a distribution needs at least two options, found {count}"
                )
            }
            Error::NotADistribution { row, sum } => write!(
                formatter,
                "row {row} is not a probability distribution: it sums to {sum}"
            ),
            Error::InvalidValue { what, value } => write!(formatter, "invalid {what}: {value}"),
            Error::UnknownName { kind, name } => write!(formatter, "unknown {kind}: {name}"),
            Error::MissingWeights => {
                write!(
                    formatter,
                    "this reading needs respondent counts for every cell"
                )
            }
            Error::Empty(what) => write!(formatter, "no {what} to score"),
            Error::Mismatch(message) => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for Error {}

/// The result type of every fallible function in the crate.
pub type Result<T> = std::result::Result<T, Error>;
