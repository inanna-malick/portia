//! Training interventions appended to an existing, physically seeded operational story.
mod operational;
mod receiving;
pub(super) use receiving::append as append_receipt_forks;
pub(super) use operational::append_access_forks;
pub use operational::append_operational_training_branches;
pub const DEFAULT_CALIBRATION_WORLD_COUNT: usize = 24;

/// Original portfolio indices for independent seeds on the two evidence folds.
struct CalibrationFoldPair {
    fit: usize,
    guard: usize,
}

/// Visit two families on opposite folds, then take their opposite-fold replicates.
/// The first four draws therefore include the full receiving intervention on both
/// folds. Keeping the original indices preserves the seed, pack and language of
/// every draw, including the existing one- and two-world microscope fixtures.
pub(super) fn seed_indices() -> impl Iterator<Item = usize> {
    const FAMILIES: usize = crate::procedural_sql::ArcTemplate::REPORTED.len();
    const { assert!(FAMILIES.is_multiple_of(2)); }
    (0..).step_by(2 * FAMILIES).flat_map(|block| {
        (0..FAMILIES).step_by(2).flat_map(move |family| {
            let first = block + family;
            let second = first + FAMILIES;
            [
                CalibrationFoldPair { fit: first, guard: first + 1 },
                CalibrationFoldPair { fit: second + 1, guard: second },
            ]
        })
    }).flat_map(|pair| [pair.fit, pair.guard])
}
