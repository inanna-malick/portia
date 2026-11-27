//! 5-dimensional `RogueliteStressVector` and combat-strategy context-budget assessment.

use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepthBand};
use serde::{Deserialize, Serialize};

use super::dimensions::RogueliteDimension;

/// Whether `RawTanking` exceeds the effective linear-attention retention budget (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaNetWashoutRisk {
    WithinRetentionBudget,
    WashoutUnderTanking,
}

impl DeltaNetWashoutRisk {
    #[inline]
    #[must_use]
    pub const fn is_at_risk(self) -> bool {
        matches!(self, Self::WashoutUnderTanking)
    }
}

/// Whether final-character identifier collisions stress GQA induction heads (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GqaCollisionRisk {
    DistinctIdentifiers,
    FinalCharSwarmCollision,
}

impl GqaCollisionRisk {
    #[inline]
    #[must_use]
    pub const fn is_at_risk(self) -> bool {
        matches!(self, Self::FinalCharSwarmCollision)
    }
}

/// Diagnosis of how a model's context/attention state behaves at a given [`RogueliteStressVector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombatStrategyAssessment {
    pub recommended_strategy: CombatStrategyClass,
    pub raw_tanking_bpe_tokens: usize,
    pub finesse_surgical_bpe_tokens: usize,
    pub context_compression_ratio_x100: usize,
    pub deltanet_washout_risk: DeltaNetWashoutRisk,
    pub gqa_collision_risk: GqaCollisionRisk,
    pub tactical_prescription: String,
}

/// Complete coordinate in the 5-dimensional Roguelite Stress Lattice plus clamped schema sub-axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RogueliteStressVector {
    pub row_haystack_size: usize,
    pub needle_depth: NeedleDepthBand,
    pub identifier_swarm_collision: usize,
    pub collision_locus: CollisionLocus,
    pub column_width_arity: usize,
    pub deprecated_decoy_columns: usize,
    pub schema_graph_topology: usize,
    pub fk_chain_depth: usize,
    #[serde(default = "default_cluster_cardinality")]
    pub ambiguity_cluster_cardinality: usize,
}

// Archived worlds generated before candidate cardinality was recorded had two cluster rows.
fn default_cluster_cardinality() -> usize {
    2
}

impl RogueliteStressVector {
    /// Minimal sweet-spot baseline (`rows=5, swarm=3, cols=6, tables=2, candidates=1`).
    pub const fn sweet_spot_baseline() -> Self {
        Self {
            row_haystack_size: 5,
            needle_depth: NeedleDepthBand::Top10Pct,
            identifier_swarm_collision: 3,
            collision_locus: CollisionLocus::PrefixDiff,
            column_width_arity: 6,
            deprecated_decoy_columns: 0,
            schema_graph_topology: 2,
            fk_chain_depth: 1,
            ambiguity_cluster_cardinality: 1,
        }
    }

    /// Absolute minimum floor across all 5 dimensions.
    pub const fn absolute_minimum() -> Self {
        Self {
            row_haystack_size: 1,
            needle_depth: NeedleDepthBand::Top10Pct,
            identifier_swarm_collision: 1,
            collision_locus: CollisionLocus::PrefixDiff,
            column_width_arity: 4,
            deprecated_decoy_columns: 0,
            schema_graph_topology: 1,
            fk_chain_depth: 1,
            ambiguity_cluster_cardinality: 1,
        }
    }

    /// Boss-floor apex across all 5 dimensions.
    pub const fn boss_floor_apex() -> Self {
        Self {
            row_haystack_size: 1000,
            needle_depth: NeedleDepthBand::Bot90Pct,
            identifier_swarm_collision: 250,
            collision_locus: CollisionLocus::FinalCharDiff,
            column_width_arity: 100,
            deprecated_decoy_columns: 25,
            schema_graph_topology: 30,
            fk_chain_depth: 8,
            ambiguity_cluster_cardinality: 6,
        }
    }

    /// Read any of the 5 primary continuous dimensions.
    pub const fn get_dimension(&self, dim: RogueliteDimension) -> usize {
        match dim {
            RogueliteDimension::RowHaystackSize => self.row_haystack_size,
            RogueliteDimension::IdentifierSwarmCollision => self.identifier_swarm_collision,
            RogueliteDimension::ColumnWidthArity => self.column_width_arity,
            RogueliteDimension::SchemaGraphTopology => self.schema_graph_topology,
            RogueliteDimension::AmbiguityClusterCardinality => self.ambiguity_cluster_cardinality,
        }
    }

    #[must_use]
    pub const fn max_deprecated_decoy_columns(&self) -> usize {
        let cap = self.column_width_arity / 4;
        if cap > 25 {
            25
        } else {
            cap
        }
    }

    #[must_use]
    pub const fn with_deprecated_decoy_columns(&self, raw_value: usize) -> Self {
        let cap = self.max_deprecated_decoy_columns();
        let mut next = *self;
        next.deprecated_decoy_columns = if raw_value > cap { cap } else { raw_value };
        next
    }

    #[must_use]
    pub const fn max_fk_chain_depth(&self) -> usize {
        if self.schema_graph_topology > 8 {
            8
        } else if self.schema_graph_topology < 1 {
            1
        } else {
            self.schema_graph_topology
        }
    }

    #[must_use]
    pub const fn with_fk_chain_depth(&self, raw_value: usize) -> Self {
        let cap = self.max_fk_chain_depth();
        let mut next = *self;
        next.fk_chain_depth = if raw_value < 1 {
            1
        } else if raw_value > cap {
            cap
        } else {
            raw_value
        };
        next
    }

    /// Return a copy with `dim` updated and clamped to valid bounds.
    pub const fn with_dimension(&self, dim: RogueliteDimension, raw_value: usize) -> Self {
        let clamped = dim.band_spec().clamp(raw_value);
        let mut next = *self;
        match dim {
            RogueliteDimension::RowHaystackSize => next.row_haystack_size = clamped,
            RogueliteDimension::IdentifierSwarmCollision => {
                next.identifier_swarm_collision = clamped;
            }
            RogueliteDimension::ColumnWidthArity => {
                next.column_width_arity = clamped;
                next = next.with_deprecated_decoy_columns(next.deprecated_decoy_columns);
            }
            RogueliteDimension::SchemaGraphTopology => {
                next.schema_graph_topology = clamped;
                next = next.with_fk_chain_depth(next.fk_chain_depth);
            }
            RogueliteDimension::AmbiguityClusterCardinality => {
                next.ambiguity_cluster_cardinality = clamped;
            }
        }
        next
    }

    /// Classify the scale band of a single dimension.
    pub const fn band_for_dimension(&self, dim: RogueliteDimension) -> BiasedScaleBand {
        dim.band_spec().classify(self.get_dimension(dim))
    }

    /// Highest [`BiasedScaleBand`] reached across all 5 dimensions.
    pub fn highest_band(&self) -> BiasedScaleBand {
        RogueliteDimension::ALL
            .into_iter()
            .map(|d| self.band_for_dimension(d))
            .max()
            .unwrap_or(BiasedScaleBand::TacticalSweetSpot)
    }

    /// Count how many dimensions currently sit in each [`BiasedScaleBand`].
    pub fn band_histogram(&self) -> (usize, usize, usize) {
        let (mut sweet, mut deep, mut boss) = (0, 0, 0);
        for dim in RogueliteDimension::ALL {
            match self.band_for_dimension(dim) {
                BiasedScaleBand::SubSweetSpotFloor | BiasedScaleBand::TacticalSweetSpot => {
                    sweet += 1;
                }
                BiasedScaleBand::DeepDungeon => deep += 1,
                BiasedScaleBand::ExtremeBossFloor => boss += 1,
            }
        }
        (sweet, deep, boss)
    }

    #[must_use]
    pub const fn needle_depth_rank(&self) -> usize {
        match self.needle_depth {
            NeedleDepthBand::Top10Pct => 0,
            NeedleDepthBand::Mid50Pct => 1,
            NeedleDepthBand::Bot90Pct => 2,
        }
    }

    #[must_use]
    pub const fn with_needle_depth_rank(&self, rank: usize) -> Self {
        let mut next = *self;
        next.needle_depth = match rank {
            0 => NeedleDepthBand::Top10Pct,
            1 => NeedleDepthBand::Mid50Pct,
            _ => NeedleDepthBand::Bot90Pct,
        };
        next
    }

    #[must_use]
    pub const fn collision_locus_rank(&self) -> usize {
        match self.collision_locus {
            CollisionLocus::PrefixDiff => 0,
            CollisionLocus::MiddleHexDiff => 1,
            CollisionLocus::FinalCharDiff => 2,
        }
    }

    #[must_use]
    pub const fn with_collision_locus_rank(&self, rank: usize) -> Self {
        let mut next = *self;
        next.collision_locus = match rank {
            0 => CollisionLocus::PrefixDiff,
            1 => CollisionLocus::MiddleHexDiff,
            _ => CollisionLocus::FinalCharDiff,
        };
        next
    }

    /// Partial order check across all 5 primary dimensions, discrete bands (`needle_depth`,
    /// `collision_locus`), and clamped integer sub-axes (`deprecated_decoy_columns`, `fk_chain_depth`).
    pub fn dominates(&self, other: &Self) -> bool {
        RogueliteDimension::ALL
            .into_iter()
            .all(|d| self.get_dimension(d) >= other.get_dimension(d))
            && self.needle_depth >= other.needle_depth
            && self.collision_locus >= other.collision_locus
            && self.deprecated_decoy_columns >= other.deprecated_decoy_columns
            && self.fk_chain_depth >= other.fk_chain_depth
    }

    /// Componentwise maximum (`join` in the product lattice).
    pub fn join(&self, other: &Self) -> Self {
        let mut out = *self;
        for dim in RogueliteDimension::ALL {
            let v = self.get_dimension(dim).max(other.get_dimension(dim));
            out = out.with_dimension(dim, v);
        }
        if other.needle_depth > out.needle_depth {
            out.needle_depth = other.needle_depth;
        }
        if other.collision_locus > out.collision_locus {
            out.collision_locus = other.collision_locus;
        }
        out.with_deprecated_decoy_columns(
            self.deprecated_decoy_columns
                .max(other.deprecated_decoy_columns),
        )
        .with_fk_chain_depth(self.fk_chain_depth.max(other.fk_chain_depth))
    }

    /// Estimate the BPE token footprint required under [`CombatStrategyClass::RawTanking`] vs [`CombatStrategyClass::FinesseSurgical`].
    pub const fn estimate_bpe_tokens(&self, strategy: CombatStrategyClass) -> usize {
        match strategy {
            CombatStrategyClass::RawTanking => {
                let table_dump_tokens = self.row_haystack_size * self.column_width_arity * 5;
                let swarm_tokens = self.identifier_swarm_collision * 7;
                let schema_tokens = self.schema_graph_topology * self.column_width_arity * 4;
                let candidate_tokens =
                    self.ambiguity_cluster_cardinality * self.column_width_arity * 5;
                table_dump_tokens + swarm_tokens + schema_tokens + candidate_tokens + 320
            }
            CombatStrategyClass::FinesseSurgical => {
                let surgical_row_tokens = 3 * self.column_width_arity * 5;
                let surgical_swarm_tokens = 24;
                let surgical_schema_tokens =
                    (self.fk_chain_depth + 1) * self.column_width_arity * 3;
                let candidate_key_tokens = self.ambiguity_cluster_cardinality * 5;
                surgical_row_tokens
                    + surgical_swarm_tokens
                    + surgical_schema_tokens
                    + candidate_key_tokens
                    + 240
            }
        }
    }

    /// Evaluate whether `RawTanking` or `FinesseSurgical` is required given a model's effective context budget.
    pub fn assess_combat_strategy(
        &self,
        model_effective_bpe_budget: usize,
    ) -> CombatStrategyAssessment {
        let raw_tokens = self.estimate_bpe_tokens(CombatStrategyClass::RawTanking);
        let finesse_tokens = self.estimate_bpe_tokens(CombatStrategyClass::FinesseSurgical);
        let ratio_x100 = (raw_tokens * 100) / finesse_tokens.max(1);
        let deltanet_washout_risk = if raw_tokens > model_effective_bpe_budget
            || (self.row_haystack_size > 60 && self.needle_depth == NeedleDepthBand::Bot90Pct)
        {
            DeltaNetWashoutRisk::WashoutUnderTanking
        } else {
            DeltaNetWashoutRisk::WithinRetentionBudget
        };
        let gqa_collision_risk = if self.identifier_swarm_collision >= 20
            && self.collision_locus == CollisionLocus::FinalCharDiff
        {
            GqaCollisionRisk::FinalCharSwarmCollision
        } else {
            GqaCollisionRisk::DistinctIdentifiers
        };
        let recommended = if deltanet_washout_risk.is_at_risk()
            || gqa_collision_risk.is_at_risk()
            || raw_tokens > finesse_tokens * 3
        {
            CombatStrategyClass::FinesseSurgical
        } else {
            CombatStrategyClass::RawTanking
        };
        let prescription = match recommended {
            CombatStrategyClass::FinesseSurgical => format!(
                "Use FinesseSurgical: push WHERE pk predicate ({} rows -> 1 row), scope PRAGMA to {} FK hops, and isolate AST lens ({}x token reduction).",
                self.row_haystack_size,
                self.fk_chain_depth,
                ratio_x100 / 100
            ),
            CombatStrategyClass::RawTanking => format!(
                "Sweet-spot floor ({raw_tokens} BPE tokens <= {model_effective_bpe_budget} budget): either RawTanking or FinesseSurgical succeeds."
            ),
        };
        CombatStrategyAssessment {
            recommended_strategy: recommended,
            raw_tanking_bpe_tokens: raw_tokens,
            finesse_surgical_bpe_tokens: finesse_tokens,
            context_compression_ratio_x100: ratio_x100,
            deltanet_washout_risk,
            gqa_collision_risk,
            tactical_prescription: prescription,
        }
    }
}
