//! Training interventions appended to an existing, physically seeded operational story.
mod operational;
mod receiving;
pub(super) use receiving::append as append_receipt_forks;
pub(super) use operational::append_access_forks;
pub use operational::append_operational_training_branches;
pub const DEFAULT_CALIBRATION_WORLD_COUNT: usize = 24;
