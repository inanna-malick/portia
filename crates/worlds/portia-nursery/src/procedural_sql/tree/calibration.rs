//! Training interventions appended to an existing, physically seeded operational story.
mod operational;
pub use operational::append_operational_training_branches;
pub const DEFAULT_CALIBRATION_V2_WORLD_COUNT: usize = 24;
