//! SplitMix64 sampling and physical database inventory.
use std::collections::BTreeSet;
pub use crate::partition::WorldPartition;

/// Deterministic splitmix64 hash mixer.
#[must_use]
pub const fn mix64(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Complete lowercased identifier and string-literal inventory extracted from a world for
/// empty-intersection verification (`Train ⊥ Eval ⊥ examples/*.sqlite`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorldIdentifierInventory {
    pub tables_lower: BTreeSet<String>,
    pub columns_lower: BTreeSet<String>,
    pub slugs_lower: BTreeSet<String>,
    /// Clock values from declared temporal columns, kept separately from domain vocabulary.
    pub temporal_values_lower: BTreeSet<String>,
}

impl WorldIdentifierInventory {
    #[must_use]
    pub fn all_identifiers_lower(&self) -> BTreeSet<String> {
        self.tables_lower
            .iter()
            .chain(self.columns_lower.iter())
            .cloned()
            .collect()
    }

    pub fn extend_from(&mut self, other: &Self) {
        self.tables_lower.extend(other.tables_lower.iter().cloned());
        self.columns_lower
            .extend(other.columns_lower.iter().cloned());
        self.slugs_lower.extend(other.slugs_lower.iter().cloned());
        self.temporal_values_lower.extend(other.temporal_values_lower.iter().cloned());
    }
}
