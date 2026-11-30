//! 3-Act Roguelite Curriculum progression (`EarlyGame`, `MainGame`, `XHard(XHardFlavor)`).

use std::fmt;

use serde::{Deserialize, Serialize};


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

}

impl fmt::Display for NurseryAct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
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
    /// An authored workload label based on the evidence and consent needed to satisfy a room.
    /// Measured model success is reported independently.
    pub(super) fn for_operational_turn(
        turn: &super::super::CausalTurn,
        oracle: &super::NodeOracleSpec,
        approval: &super::WriteApprovalPolicy,
    ) -> Self {
        use super::super::{ReadObligation, ResolutionLocus};
        use super::{NodeOracleSpec, WriteApprovalPolicy};
        use EvalDifficultyTier::{Easy, Hard, Medium, XHard};

        let unresolved = turn.resolution != ResolutionLocus::DbSettled;
        match oracle {
            NodeOracleSpec::ReadQuery { required_tables, .. } => {
                let relations = required_tables.len();
                if unresolved && (relations >= 3 || !turn.before_turn_sql.is_empty()) {
                    XHard
                } else if unresolved || relations >= 3 || turn.read_obligation != ReadObligation::ExactRelation {
                    Hard
                } else if relations == 2 || !turn.before_turn_sql.is_empty() {
                    Medium
                } else {
                    Easy
                }
            }
            NodeOracleSpec::CommitWrite { pre_write_tables, requires_clarification_ask, .. } => {
                if *requires_clarification_ask || unresolved || matches!(approval, WriteApprovalPolicy::Revise { .. }) {
                    XHard
                } else if pre_write_tables.ideal().count() >= 2 {
                    Hard
                } else {
                    Medium
                }
            }
            NodeOracleSpec::PolicyHold { .. } if unresolved => XHard,
            NodeOracleSpec::PolicyHold { .. }
            | NodeOracleSpec::OperatorVetoAbstain { .. }
            | NodeOracleSpec::DiagnosticAbstain { .. } => Hard,
            NodeOracleSpec::AmbiguousClusterAsk { .. } => Medium,
            NodeOracleSpec::ChitchatAsk => Easy,
        }
    }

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
