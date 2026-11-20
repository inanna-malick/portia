//! Stress lattice dimensions, range specifications, and 3-band (`65% / 25% / 10%`) samplers.

use std::fmt;
use std::ops::RangeInclusive;

use portia_core::domain::{
    BiasedScaleBand, NeedleDepth, BOSS_FLOOR_WEIGHT, DEEP_DUNGEON_WEIGHT, SWEET_SPOT_WEIGHT,
};
use proptest::prelude::{prop_oneof, BoxedStrategy, Just, Strategy};
use serde::{Deserialize, Serialize};

/// Shared `proptest` strategy builder applying the `13 : 5 : 2` (`65% / 25% / 10%`)
/// band weighting across any `(sweet_spot, deep_dungeon, boss_floor)` range triple.
pub fn arb_biased_three_band_range(
    sweet_spot: RangeInclusive<usize>,
    deep_dungeon: RangeInclusive<usize>,
    boss_floor: RangeInclusive<usize>,
) -> BoxedStrategy<usize> {
    prop_oneof![
        SWEET_SPOT_WEIGHT => sweet_spot,
        DEEP_DUNGEON_WEIGHT => deep_dungeon,
        BOSS_FLOOR_WEIGHT => boss_floor,
    ]
    .boxed()
}

/// Shared `proptest` strategy for [`NeedleDepth`].
pub fn arb_needle_depth() -> BoxedStrategy<NeedleDepth> {
    prop_oneof![
        Just(NeedleDepth::Top10Pct),
        Just(NeedleDepth::Mid50Pct),
        Just(NeedleDepth::Bot90Pct),
    ]
    .boxed()
}

/// Number of active continuous stress dimensions in the Roguelite Stress Lattice.
pub const NUM_ROGUELITE_DIMENSIONS: usize = 5;

/// Range specification for a single continuous stress dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimensionBandSpec {
    pub dimension: RogueliteDimension,
    pub absolute_min: usize,
    pub sweet_spot: (usize, usize),
    pub deep_dungeon: (usize, usize),
    pub boss_floor: (usize, usize),
}

impl DimensionBandSpec {
    /// Classify any integer value along this dimension into its [`BiasedScaleBand`].
    pub const fn classify(&self, value: usize) -> BiasedScaleBand {
        if value < self.sweet_spot.0 {
            BiasedScaleBand::SubSweetSpotFloor
        } else if value <= self.sweet_spot.1 {
            BiasedScaleBand::TacticalSweetSpot
        } else if value <= self.deep_dungeon.1 {
            BiasedScaleBand::DeepDungeon
        } else {
            BiasedScaleBand::ExtremeBossFloor
        }
    }

    /// Clamp a raw value into `[absolute_min, boss_floor.1]`.
    pub const fn clamp(&self, value: usize) -> usize {
        if value < self.absolute_min {
            self.absolute_min
        } else if value > self.boss_floor.1 {
            self.boss_floor.1
        } else {
            value
        }
    }

    /// Deterministic `65% / 25% / 10%` band sampler from a `[0..20)` ticket and a `u64` offset seed.
    pub const fn sample_from_ticket(&self, ticket_mod_20: u8, offset_seed: u64) -> usize {
        let (lo, hi) = if ticket_mod_20 < 13 {
            self.sweet_spot
        } else if ticket_mod_20 < 18 {
            self.deep_dungeon
        } else {
            self.boss_floor
        };
        let span = (hi - lo + 1) as u64;
        lo + (offset_seed % span) as usize
    }
}

/// The 5 live continuous stress dimensions of the Roguelite Stress Lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(usize)]
pub enum RogueliteDimension {
    /// Dimension 0: Total rows in table haystack (`1..=1000`; sweet `5..=50`, deep `51..=250`, boss `251..=1000`).
    RowHaystackSize = 0,
    /// Dimension 1: Number of Hamming-1 / Levenshtein-1 near-colliding entity slugs (`1..=250`; sweet `3..=25`, deep `26..=100`, boss `101..=250`).
    IdentifierSwarmCollision = 1,
    /// Dimension 2: Total columns in table (`4..=100`; sweet `6..=20`, deep `21..=50`, boss `51..=100`).
    ColumnWidthArity = 2,
    /// Dimension 3: Total tables in schema graph (`1..=30`; sweet `2..=6`, deep `7..=15`, boss `16..=30`).
    SchemaGraphTopology = 3,
    /// Dimension 4: Number of plausible SQL targets (`1..=6`; sweet `1..=2`, deep `3..=4`, boss `5..=6`).
    AmbiguityClusterCardinality = 4,
}

impl RogueliteDimension {
    pub const ALL: [RogueliteDimension; NUM_ROGUELITE_DIMENSIONS] = [
        Self::RowHaystackSize,
        Self::IdentifierSwarmCollision,
        Self::ColumnWidthArity,
        Self::SchemaGraphTopology,
        Self::AmbiguityClusterCardinality,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::RowHaystackSize => "row_haystack_size",
            Self::IdentifierSwarmCollision => "identifier_swarm_collision",
            Self::ColumnWidthArity => "column_width_arity",
            Self::SchemaGraphTopology => "schema_graph_topology",
            Self::AmbiguityClusterCardinality => "ambiguity_cluster_cardinality",
        }
    }

    /// Parse a CLI or shorthand dimension identifier (`"rows"`, `"swarm"`, `"cols"`, `"tables"`, `"ambiguity"`).
    pub fn from_cli_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "rows" | "row" | "row_haystack" | "row_haystack_size" | "haystack" => {
                Some(Self::RowHaystackSize)
            }
            "1" | "swarm" | "identifier_swarm" | "identifier_swarm_collision" | "slugs" => {
                Some(Self::IdentifierSwarmCollision)
            }
            "2" | "cols" | "columns" | "column_width" | "column_width_arity" => {
                Some(Self::ColumnWidthArity)
            }
            "3" | "tables" | "schema" | "schema_graph" | "schema_graph_topology" => {
                Some(Self::SchemaGraphTopology)
            }
            "4" | "6" | "ambiguity" | "cluster" | "ambiguity_cluster_cardinality" => {
                Some(Self::AmbiguityClusterCardinality)
            }
            _ => None,
        }
    }

    /// Band specification (`absolute_min`, `sweet_spot`, `deep_dungeon`, `boss_floor`).
    pub const fn band_spec(self) -> DimensionBandSpec {
        match self {
            Self::RowHaystackSize => DimensionBandSpec {
                dimension: self,
                absolute_min: 1,
                sweet_spot: (5, 50),
                deep_dungeon: (51, 250),
                boss_floor: (251, 1000),
            },
            Self::IdentifierSwarmCollision => DimensionBandSpec {
                dimension: self,
                absolute_min: 1,
                sweet_spot: (3, 25),
                deep_dungeon: (26, 100),
                boss_floor: (101, 250),
            },
            Self::ColumnWidthArity => DimensionBandSpec {
                dimension: self,
                absolute_min: 4,
                sweet_spot: (6, 20),
                deep_dungeon: (21, 50),
                boss_floor: (51, 100),
            },
            Self::SchemaGraphTopology => DimensionBandSpec {
                dimension: self,
                absolute_min: 1,
                sweet_spot: (2, 6),
                deep_dungeon: (7, 15),
                boss_floor: (16, 30),
            },
            Self::AmbiguityClusterCardinality => DimensionBandSpec {
                dimension: self,
                absolute_min: 1,
                sweet_spot: (1, 2),
                deep_dungeon: (3, 4),
                boss_floor: (5, 6),
            },
        }
    }
}

impl fmt::Display for RogueliteDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.short_name())
    }
}
