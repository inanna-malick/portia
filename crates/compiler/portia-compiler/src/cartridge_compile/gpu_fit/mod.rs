//! Rust lowering and verification boundary for the synchronous numerical fitter.
mod fisher_geometry;
mod types;
pub use types::*;
impl FitEvidence {
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty() && self.paired_midpoints.is_empty()
    }
}
mod prepare;
pub use prepare::{prepare_fit, FitSource};
mod publish;
pub use publish::{publish_fit, write_json};
