#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod align;
pub mod baselines;
pub mod dispersion;
pub mod distance;
pub mod error;
pub mod groups;
pub mod panel;
pub mod parallel;
pub mod pfs;
pub mod random;
pub mod rank;
pub mod registry;
pub mod reliability;
pub mod replicates;
pub mod special;
pub mod stats;
pub mod structure;
pub mod uncertainty;

pub use distance::{Metric, MetricSettings};
pub use error::{Error, Result};
pub use groups::{Facets, Family, compare, score_groups};
pub use panel::Panel;
pub use pfs::{Readings, Scores, Variant, evaluate};
