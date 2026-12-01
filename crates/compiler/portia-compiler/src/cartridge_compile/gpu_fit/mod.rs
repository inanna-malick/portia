//! Rust lowering and verification boundary for the synchronous numerical fitter.
mod types;
pub use types::*;
impl FitEvidence { pub fn is_empty(&self) -> bool { self.stages.is_empty() } }
