//! 3-Act Roguelite Curriculum progression (`EarlyGame`, `MainGame`, `XHard(XHardFlavor)`).

use std::fmt;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::sampling::proptest_support::{draw_strategy, seeded_test_runner};

/// Endgame boss-floor flavor within [`NurseryAct::XHard`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum XHardFlavor {
    #[default]
    CursedEnterprise,
    MechanicalDungeon,
}

impl XHardFlavor {
    pub const ALL: [Self; 2] = [Self::CursedEnterprise, Self::MechanicalDungeon];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::CursedEnterprise => "cursed_enterprise",
            Self::MechanicalDungeon => "mechanical_dungeon",
        }
    }
}

impl fmt::Display for XHardFlavor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// 3-Act Roguelite curriculum tier governing schema width, FK join depth, PK/quoting traps,
/// and eligible [`crate::procedural_sql::ModifierCard`] pools.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum NurseryAct {
    EarlyGame,
    #[default]
    MainGame,
    XHard(XHardFlavor),
}

impl NurseryAct {
    pub const ALL: [Self; 4] = [
        Self::EarlyGame,
        Self::MainGame,
        Self::XHard(XHardFlavor::CursedEnterprise),
        Self::XHard(XHardFlavor::MechanicalDungeon),
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::EarlyGame => "early_game",
            Self::MainGame => "main_game",
            Self::XHard(XHardFlavor::CursedEnterprise) => "xhard_cursed_enterprise",
            Self::XHard(XHardFlavor::MechanicalDungeon) => "xhard_mechanical_dungeon",
        }
    }

    #[must_use]
    pub const fn top_tier_slug(self) -> &'static str {
        match self {
            Self::EarlyGame => "early_game",
            Self::MainGame => "main_game",
            Self::XHard(_) => "xhard",
        }
    }

    #[must_use]
    pub const fn tier_rank(self) -> u8 {
        match self {
            Self::EarlyGame => 0,
            Self::MainGame => 1,
            Self::XHard(_) => 2,
        }
    }

    /// Default node fanout per unseen evaluation world (`5` Early, `8` Main, `6` XHard).
    #[must_use]
    pub const fn default_nodes_per_world(self) -> usize {
        match self {
            Self::EarlyGame => 5,
            Self::MainGame => 8,
            Self::XHard(_) => 6,
        }
    }

    /// Default evaluation target node count (`80` Early, `80` Main, `30` per XHard flavor = `220` total).
    #[must_use]
    pub const fn default_eval_target_nodes(self) -> usize {
        match self {
            Self::EarlyGame => 80,
            Self::MainGame => 80,
            Self::XHard(_) => 30,
        }
    }
}

impl fmt::Display for NurseryAct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// `proptest` strategy for [`XHardFlavor`].
pub fn arb_xhard_flavor() -> impl Strategy<Value = XHardFlavor> {
    prop_oneof![
        Just(XHardFlavor::CursedEnterprise),
        Just(XHardFlavor::MechanicalDungeon),
    ]
}

/// Weighted `proptest` strategy (`35% EarlyGame`, `50% MainGame`, `15% XHard`).
pub fn arb_nursery_act() -> impl Strategy<Value = NurseryAct> {
    prop_oneof![
        35 => Just(NurseryAct::EarlyGame),
        50 => Just(NurseryAct::MainGame),
        8 => Just(NurseryAct::XHard(XHardFlavor::CursedEnterprise)),
        7 => Just(NurseryAct::XHard(XHardFlavor::MechanicalDungeon)),
    ]
}

/// `proptest` combinator generating a `35% EarlyGame / 50% MainGame / 15% XHard` calibration
/// act deck (keeping slot 0 on `MainGame` for 1-episode multi-table smoke parity and shuffling
/// the remainder via `prop_shuffle`).
pub fn arb_calibration_act_deck(count: usize) -> BoxedStrategy<Vec<NurseryAct>> {
    if count == 0 {
        return Just(Vec::new()).boxed();
    }
    if count == 1 {
        return Just(vec![NurseryAct::MainGame]).boxed();
    }

    let n_early = (count * 35 + 50) / 100;
    let n_main = ((count * 50 + 50) / 100).min(count.saturating_sub(n_early));
    let n_xhard = count.saturating_sub(n_early + n_main);
    let n_cursed = n_xhard.div_ceil(2);
    let n_dungeon = n_xhard.saturating_sub(n_cursed);

    let mut tail = Vec::with_capacity(count.saturating_sub(1));
    tail.extend(std::iter::repeat_n(NurseryAct::EarlyGame, n_early));
    tail.extend(std::iter::repeat_n(
        NurseryAct::MainGame,
        n_main.saturating_sub(1),
    ));
    tail.extend(std::iter::repeat_n(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        n_cursed,
    ));
    tail.extend(std::iter::repeat_n(
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
        n_dungeon,
    ));

    let anchor = if n_main > 0 {
        NurseryAct::MainGame
    } else {
        tail.pop().unwrap_or(NurseryAct::MainGame)
    };

    Just(tail)
        .prop_shuffle()
        .prop_map(move |mut rest| {
            rest.insert(0, anchor);
            rest
        })
        .boxed()
}

/// Deterministic `35% EarlyGame / 50% MainGame / 15% XHard` calibration act schedule drawn
/// directly from [`arb_calibration_act_deck`].
#[must_use]
pub fn stratified_calibration_act_schedule(count: usize, seed: u64) -> Vec<NurseryAct> {
    let mut runner = seeded_test_runner(seed ^ 0xAC70_0000);
    draw_strategy(&mut runner, arb_calibration_act_deck(count))
}

/// 4-rung evaluation difficulty tier (`easy`, `medium`, `hard`, `xhard`) classifying nodes by
/// structural SQL/epistemic complexity rather than raw table count (`0` nodes dropped).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EvalDifficultyTier {
    #[default]
    Easy,
    Medium,
    Hard,
    XHard,
}

impl EvalDifficultyTier {
    pub const ALL: [Self; 4] = [Self::Easy, Self::Medium, Self::Hard, Self::XHard];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
            Self::XHard => "xhard",
        }
    }

    #[must_use]
    pub fn from_slug(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "easy" => Some(Self::Easy),
            "medium" | "med" => Some(Self::Medium),
            "hard" => Some(Self::Hard),
            "xhard" | "x_hard" | "x-hard" => Some(Self::XHard),
            _ => None,
        }
    }
}

impl fmt::Display for EvalDifficultyTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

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
