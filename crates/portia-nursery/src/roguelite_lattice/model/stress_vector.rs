//! 7-dimensional `RogueliteStressVector` and combat-strategy BPE token estimation.

use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepthBand};
use serde::{Deserialize, Serialize};

pub use super::bpe_counter::{
    count_empirical_json_bpe_tokens, CombatStrategyAssessment, DeltaNetWashoutRisk,
    GqaCollisionRisk,
};
use super::dimensions::RogueliteDimension;

/// Complete coordinate in the 7-dimensional Roguelite Stress Lattice plus sub-axis modifiers.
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
    pub predicate_clause_arity: usize,
    pub episode_turn_horizon: usize,
    pub chitchat_carry_distance: usize,
    pub operator_review_rounds: usize,
    #[serde(default = "default_cluster_cardinality")]
    pub ambiguity_cluster_cardinality: usize,
}

// Archived worlds generated before candidate cardinality was recorded had two cluster rows.
fn default_cluster_cardinality() -> usize { 2 }

impl RogueliteStressVector {
    /// Minimal sweet-spot baseline (`rows=5, swarm=3, cols=6, tables=2, clauses=2, turns=3, candidates=1`).
    pub const fn sweet_spot_baseline() -> Self {
        Self {
            row_haystack_size: 5,
            needle_depth: NeedleDepthBand::Top10Pct,
            identifier_swarm_collision: 3,
            collision_locus: CollisionLocus::FinalCharDiff,
            column_width_arity: 6,
            deprecated_decoy_columns: 0,
            schema_graph_topology: 2,
            fk_chain_depth: 1,
            predicate_clause_arity: 2,
            episode_turn_horizon: 3,
            chitchat_carry_distance: 0,
            operator_review_rounds: 1,
            ambiguity_cluster_cardinality: 1,
        }
    }

    /// Absolute minimum floor across all 7 dimensions.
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
            predicate_clause_arity: 1,
            episode_turn_horizon: 1,
            chitchat_carry_distance: 0,
            operator_review_rounds: 1,
            ambiguity_cluster_cardinality: 1,
        }
    }

    /// Boss-floor apex across all 7 dimensions.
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
            predicate_clause_arity: 16,
            episode_turn_horizon: 50,
            chitchat_carry_distance: 25,
            operator_review_rounds: 8,
            ambiguity_cluster_cardinality: 6,
        }
    }

    /// Read any of the 7 primary continuous dimensions.
    pub const fn get_dimension(&self, dim: RogueliteDimension) -> usize {
        match dim {
            RogueliteDimension::RowHaystackSize => self.row_haystack_size,
            RogueliteDimension::IdentifierSwarmCollision => self.identifier_swarm_collision,
            RogueliteDimension::ColumnWidthArity => self.column_width_arity,
            RogueliteDimension::SchemaGraphTopology => self.schema_graph_topology,
            RogueliteDimension::PredicateClauseArity => self.predicate_clause_arity,
            RogueliteDimension::EpisodeTurnHorizon => self.episode_turn_horizon,
            RogueliteDimension::AmbiguityClusterCardinality => self.ambiguity_cluster_cardinality,
        }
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
                if next.deprecated_decoy_columns > clamped / 4 {
                    next.deprecated_decoy_columns = clamped / 4;
                }
            }
            RogueliteDimension::SchemaGraphTopology => {
                next.schema_graph_topology = clamped;
                if next.fk_chain_depth > clamped {
                    next.fk_chain_depth = if clamped > 8 { 8 } else { clamped };
                }
            }
            RogueliteDimension::PredicateClauseArity => next.predicate_clause_arity = clamped,
            RogueliteDimension::EpisodeTurnHorizon => {
                next.episode_turn_horizon = clamped;
                if next.chitchat_carry_distance > clamped / 2 {
                    next.chitchat_carry_distance = clamped / 2;
                }
            }
            RogueliteDimension::AmbiguityClusterCardinality => next.ambiguity_cluster_cardinality = clamped,
        }
        next
    }

    /// Classify the scale band of a single dimension.
    pub const fn band_for_dimension(&self, dim: RogueliteDimension) -> BiasedScaleBand {
        dim.band_spec().classify(self.get_dimension(dim))
    }

    /// Highest [`BiasedScaleBand`] reached across all 7 dimensions.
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

    /// Partial order check: `self` dominates `other` iff every primary dimension of `self` is `>= other`.
    pub fn dominates(&self, other: &Self) -> bool {
        RogueliteDimension::ALL
            .into_iter()
            .all(|d| self.get_dimension(d) >= other.get_dimension(d))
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
        out.deprecated_decoy_columns = out
            .deprecated_decoy_columns
            .max(other.deprecated_decoy_columns);
        out.fk_chain_depth = out.fk_chain_depth.max(other.fk_chain_depth);
        out.chitchat_carry_distance = out
            .chitchat_carry_distance
            .max(other.chitchat_carry_distance);
        out.operator_review_rounds = out
            .operator_review_rounds
            .max(other.operator_review_rounds);
        out
    }

    /// Estimate the BPE token footprint required under [`CombatStrategyClass::RawTanking`] vs [`CombatStrategyClass::FinesseSurgical`].
    pub const fn estimate_bpe_tokens(&self, strategy: CombatStrategyClass) -> usize {
        match strategy {
            CombatStrategyClass::RawTanking => {
                let table_dump_tokens = self.row_haystack_size * self.column_width_arity * 5;
                let swarm_tokens = self.identifier_swarm_collision * 7;
                let schema_tokens = self.schema_graph_topology * self.column_width_arity * 4;
                let clause_tokens = self.predicate_clause_arity * 18;
                let turn_tokens = (self.episode_turn_horizon + self.chitchat_carry_distance) * 95;
                let candidate_tokens = self.ambiguity_cluster_cardinality * self.column_width_arity * 5;
                table_dump_tokens + swarm_tokens + schema_tokens + clause_tokens + turn_tokens + candidate_tokens
            }
            CombatStrategyClass::FinesseSurgical => {
                let surgical_row_tokens = 3 * self.column_width_arity * 5;
                let surgical_swarm_tokens = 24;
                let surgical_schema_tokens =
                    (self.fk_chain_depth + 1) * self.column_width_arity * 3;
                let clause_tokens = self.predicate_clause_arity * 12;
                let turn_tokens =
                    (self.operator_review_rounds + 3) * 55 + self.chitchat_carry_distance * 15;
                let candidate_key_tokens = self.ambiguity_cluster_cardinality * 5;
                surgical_row_tokens
                    + surgical_swarm_tokens
                    + surgical_schema_tokens
                    + clause_tokens
                    + turn_tokens
                    + candidate_key_tokens
            }
        }
    }

    /// Evaluate whether `RawTanking` or `FinesseSurgical` is required given a model's effective context budget.
    pub fn assess_combat_strategy(&self, model_effective_bpe_budget: usize) -> CombatStrategyAssessment {
        let raw_tokens = self.estimate_bpe_tokens(CombatStrategyClass::RawTanking);
        let finesse_tokens = self.estimate_bpe_tokens(CombatStrategyClass::FinesseSurgical);
        self.build_assessment(raw_tokens, finesse_tokens, model_effective_bpe_budget, None)
    }

    /// Measure empirical Qwen3.5 BPE token counts directly from materialized `<tool_response>` JSON
    /// payloads using a default `4,096`-token context budget.
    pub fn measure_empirical_bpe_tokens(
        &self,
        raw_payload_json: &str,
        finesse_payload_json: &str,
    ) -> CombatStrategyAssessment {
        self.measure_empirical_bpe_tokens_with_budget(raw_payload_json, finesse_payload_json, 4_096)
    }

    /// Measure empirical Qwen3.5 BPE token counts from materialized `<tool_response>` JSON strings
    /// against an explicit `model_effective_bpe_budget`.
    pub fn measure_empirical_bpe_tokens_with_budget(
        &self,
        raw_payload_json: &str,
        finesse_payload_json: &str,
        model_effective_bpe_budget: usize,
    ) -> CombatStrategyAssessment {
        let raw_tokens = count_empirical_json_bpe_tokens(raw_payload_json).max(1);
        let finesse_tokens = count_empirical_json_bpe_tokens(finesse_payload_json).max(1);
        self.build_assessment(
            raw_tokens,
            finesse_tokens,
            model_effective_bpe_budget,
            Some((raw_payload_json.len(), finesse_payload_json.len())),
        )
    }

    fn build_assessment(
        &self,
        raw_tokens: usize,
        finesse_tokens: usize,
        model_effective_bpe_budget: usize,
        empirical_bytes: Option<(usize, usize)>,
    ) -> CombatStrategyAssessment {
        let ratio_x100 = (raw_tokens * 100) / finesse_tokens.max(1);
        let deltanet_washout_risk = if raw_tokens > model_effective_bpe_budget
            || (self.row_haystack_size > 60 && self.needle_depth == NeedleDepthBand::Bot90Pct)
            || self.chitchat_carry_distance >= 8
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
        let prescription = match (recommended, empirical_bytes) {
            (CombatStrategyClass::FinesseSurgical, Some((raw_b, fin_b))) => format!(
                "Empirical SQLite payload calibration: RawTanking emitted {raw_b} bytes ({raw_tokens} BPE tokens) vs FinesseSurgical {fin_b} bytes ({finesse_tokens} BPE tokens, {:.2}x compression); use FinesseSurgical to prevent DeltaNet washout.",
                (ratio_x100 as f64) / 100.0
            ),
            (CombatStrategyClass::RawTanking, Some((raw_b, fin_b))) => format!(
                "Empirical SQLite payload within budget: RawTanking emitted {raw_b} bytes ({raw_tokens} BPE tokens <= {model_effective_bpe_budget} budget) vs FinesseSurgical {fin_b} bytes ({finesse_tokens} BPE tokens)."
            ),
            (CombatStrategyClass::FinesseSurgical, None) => format!(
                "Use FinesseSurgical: push WHERE pk predicate ({} rows -> 1 row), scope PRAGMA to {} FK hops, and isolate AST lens ({}x token reduction).",
                self.row_haystack_size,
                self.fk_chain_depth,
                ratio_x100 / 100
            ),
            (CombatStrategyClass::RawTanking, None) => format!(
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
