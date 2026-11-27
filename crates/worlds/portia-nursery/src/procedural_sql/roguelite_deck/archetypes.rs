//! Weighted 3-branch [`SchemaArchetype`] taxonomy (`25% CanonicalApp`, `40% NicheSoftwareOps`,
//! `35% WildGuildAndPhysical`) for procedural SQL world generation.

use std::fmt;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::{draw_strategy, seeded_test_runner};

/// High-level relational domain family balancing everyday CRUD schemas against operational
/// software tables and specialized guild/physical telemetry domains.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SchemaArchetype {
    CanonicalApp,
    #[default]
    NicheSoftwareOps,
    WildGuildAndPhysical,
}

impl SchemaArchetype {
    pub const ALL: [Self; 3] = [
        Self::CanonicalApp,
        Self::NicheSoftwareOps,
        Self::WildGuildAndPhysical,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::CanonicalApp => "canonical_app",
            Self::NicheSoftwareOps => "niche_software_ops",
            Self::WildGuildAndPhysical => "wild_guild_and_physical",
        }
    }

    /// Target curriculum mixture weight in percent (`25 + 40 + 35 == 100`).
    #[must_use]
    pub const fn weight_percent(self) -> u32 {
        match self {
            Self::CanonicalApp => 25,
            Self::NicheSoftwareOps => 40,
            Self::WildGuildAndPhysical => 35,
        }
    }
}

impl fmt::Display for SchemaArchetype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Weighted `proptest` strategy (`25% CanonicalApp`, `40% NicheSoftwareOps`, `35% WildGuildAndPhysical`).
pub fn arb_schema_archetype() -> impl Strategy<Value = SchemaArchetype> {
    prop_oneof![
        25 => Just(SchemaArchetype::CanonicalApp),
        40 => Just(SchemaArchetype::NicheSoftwareOps),
        35 => Just(SchemaArchetype::WildGuildAndPhysical),
    ]
}

/// Deterministic single-draw weighted archetype roll driven directly by [`arb_schema_archetype`].
#[must_use]
pub fn sample_schema_archetype(seed: u64) -> SchemaArchetype {
    let mut runner = seeded_test_runner(seed ^ 0xA4C8_E771);
    draw_strategy(&mut runner, arb_schema_archetype())
}

/// `proptest` combinator generating a shuffled `count`-element [`SchemaArchetype`] deck matching
/// the `25% CanonicalApp / 40% NicheSoftwareOps / 35% WildGuildAndPhysical` curriculum weights.
pub fn arb_stratified_archetype_deck(count: usize) -> BoxedStrategy<Vec<SchemaArchetype>> {
    if count == 0 {
        return Just(Vec::new()).boxed();
    }
    if count == 1 {
        return arb_schema_archetype().prop_map(|a| vec![a]).boxed();
    }

    let n_canonical = (count * 25 + 50) / 100;
    let n_niche = ((count * 40 + 50) / 100).min(count.saturating_sub(n_canonical));
    let n_wild = count.saturating_sub(n_canonical + n_niche);

    let mut raw = Vec::with_capacity(count);
    raw.extend(std::iter::repeat_n(SchemaArchetype::CanonicalApp, n_canonical));
    raw.extend(std::iter::repeat_n(SchemaArchetype::NicheSoftwareOps, n_niche));
    raw.extend(std::iter::repeat_n(
        SchemaArchetype::WildGuildAndPhysical,
        n_wild,
    ));

    Just(raw).prop_shuffle().boxed()
}

/// Deterministic `count`-world [`SchemaArchetype`] schedule drawn from [`arb_stratified_archetype_deck`].
#[must_use]
pub fn stratified_archetype_schedule(count: usize, seed: u64) -> Vec<SchemaArchetype> {
    let mut runner = seeded_test_runner(seed ^ 0x51A7_0000);
    draw_strategy(&mut runner, arb_stratified_archetype_deck(count))
}
