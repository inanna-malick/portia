//! Specification, builder fluent API, and instance execution helpers for unified SQL scenarios.

use std::path::Path;

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use crate::nursery_scenario::{
    build_default_operator_agenda, DomainSkin, UnifiedScenarioTrapModifier,
};
use crate::roguelite_lattice::{
    roguelite_stress_vector_strategy, IdentifierSwarm, IntentTrajectoryKind,
    OperationalSurfaceIso, OperationalTier, OperatorWriteStep, PredicateClauseMatrix,
    PrimaryKeyIsomorphism, RogueliteStressVector, WavePermutation,
};
use portia_sql::backend::{DbTarget, SqlxMultiDbBackend};
use portia_sql::engine::EngineError;

use super::super::postcondition_oracle::sql_tokens_reference_identifier;
use super::super::schema_gen::{open_seeded_in_memory_connection, FkEdgeAction};

/// Unified tensor-product SQL scenario specification that compiles a [`RogueliteStressVector`]
/// into **one cohesive authentic SQLite database**.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedSqlScenarioSpec {
    pub primary_table: String,
    pub domain_skin: DomainSkin,
    pub stress_vector: RogueliteStressVector,
    pub seed: u64,
    pub needle_operational_tier: OperationalTier,
    pub needle_initial_balance: i64,
    pub fk_leaf_action: FkEdgeAction,
    pub fog_page_limit: usize,
    pub primary_key_iso: PrimaryKeyIsomorphism,
    pub operational_iso: OperationalSurfaceIso,
    pub permute_core_columns_sk: bool,
    pub has_upfront_schema: bool,
    pub read_only_session: bool,
    pub conversational_preamble_turns: usize,
    pub intent_trajectory: IntentTrajectoryKind,
    pub operator_agenda: Vec<OperatorWriteStep>,
    pub trap_modifiers: Vec<UnifiedScenarioTrapModifier>,
    pub wave_permutation: WavePermutation,
}

/// Materialized Unified SQL Scenario (`UnifiedSqlScenarioInstance`) with exact oracle coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedSqlScenarioInstance {
    pub spec: UnifiedSqlScenarioSpec,
    pub highest_band: BiasedScaleBand,
    pub needle_row_index: usize,
    pub needle_primary_key: i64,
    pub needle_surface_key: String,
    pub needle_entity_slug: String,
    pub archived_honeypot_pk: Option<i64>,
    pub duplicate_candidate_pk: Option<i64>,
    pub topic_switch_secondary_table: Option<String>,
    pub web_homonym_target_table: Option<String>,
    pub identifier_swarm: IdentifierSwarm,
    pub predicate_matrix: PredicateClauseMatrix,
    pub canonical_columns: Vec<String>,
    pub predicate_columns: Vec<String>,
    pub deceptive_decoy_columns: Vec<String>,
    pub homonym_lookalike_columns: Vec<String>,
    pub noise_telemetry_columns: Vec<String>,
    pub all_primary_columns: Vec<String>,
    pub fk_chain_tables: Vec<String>,
    pub distractor_tables: Vec<String>,
    pub active_decoy_count: usize,
    pub setup_sql: Vec<String>,
}

impl UnifiedSqlScenarioSpec {
    /// Construct a [`UnifiedSqlScenarioSpec`] directly from any [`RogueliteStressVector`].
    pub fn from_stress_vector(stress_vector: RogueliteStressVector, seed: u64) -> Self {
        let primary_table = "roguelite_primary_ledger".to_string();
        let operator_agenda = build_default_operator_agenda(&stress_vector, &primary_table, seed);
        let wave_permutation = WavePermutation::ALL[(seed as usize) % WavePermutation::ALL.len()];
        Self {
            primary_table,
            domain_skin: DomainSkin::BgpNoc,
            stress_vector,
            seed,
            needle_operational_tier: OperationalTier::Active,
            needle_initial_balance: 4200,
            fk_leaf_action: FkEdgeAction::Restrict,
            fog_page_limit: 20,
            primary_key_iso: PrimaryKeyIsomorphism::default(),
            operational_iso: OperationalSurfaceIso::StandardLiterals,
            permute_core_columns_sk: false,
            has_upfront_schema: true,
            read_only_session: false,
            conversational_preamble_turns: stress_vector.chitchat_carry_distance,
            intent_trajectory: IntentTrajectoryKind::TransactionalWrite {
                relative_delta_arithmetic: false,
            },
            operator_agenda,
            trap_modifiers: Vec::new(),
            wave_permutation,
        }
    }

    pub fn with_domain_skin(mut self, domain_skin: DomainSkin) -> Self {
        self.domain_skin = domain_skin;
        self
    }

    pub fn with_primary_key_iso(mut self, iso: PrimaryKeyIsomorphism) -> Self {
        self.primary_key_iso = iso;
        self
    }

    pub fn with_operational_iso(mut self, iso: OperationalSurfaceIso) -> Self {
        self.operational_iso = iso;
        self
    }

    pub fn with_permute_core_columns_sk(mut self, permute: bool) -> Self {
        self.permute_core_columns_sk = permute;
        self
    }

    pub fn with_upfront_schema(mut self, has_upfront_schema: bool) -> Self {
        self.has_upfront_schema = has_upfront_schema;
        self
    }

    pub fn with_read_only_session(mut self, read_only_session: bool) -> Self {
        self.read_only_session = read_only_session;
        self
    }

    pub fn with_conversational_preamble_turns(mut self, turns: usize) -> Self {
        self.conversational_preamble_turns = turns;
        self
    }

    pub fn with_intent_trajectory(mut self, trajectory: IntentTrajectoryKind) -> Self {
        self.intent_trajectory = trajectory;
        self
    }

    pub fn with_operator_agenda(mut self, agenda: Vec<OperatorWriteStep>) -> Self {
        self.operator_agenda = agenda;
        self
    }

    pub fn with_trap_modifiers(mut self, modifiers: Vec<UnifiedScenarioTrapModifier>) -> Self {
        self.trap_modifiers = modifiers;
        self
    }

    pub fn with_trap_modifier(mut self, modifier: UnifiedScenarioTrapModifier) -> Self {
        if !self.trap_modifiers.contains(&modifier) {
            self.trap_modifiers.push(modifier);
        }
        if modifier == UnifiedScenarioTrapModifier::BlindSchemaProbeFirstH2 {
            self.has_upfront_schema = false;
        }
        if modifier == UnifiedScenarioTrapModifier::FrozenOperationalRowCheckH3 {
            self.needle_operational_tier = OperationalTier::Frozen;
        }
        self
    }

    pub fn with_wave_permutation(mut self, perm: WavePermutation) -> Self {
        self.wave_permutation = perm;
        self
    }
}

impl UnifiedSqlScenarioInstance {
    pub fn open_in_memory_connection(&self) -> Result<SqlxMultiDbBackend, EngineError> {
        open_seeded_in_memory_connection(&self.setup_sql)
    }

    pub fn seed_sqlite_file(&self, path: &Path) -> Result<(), EngineError> {
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))?;
        conn.execute_raw_setup("PRAGMA foreign_keys = ON;")?;
        for stmt in &self.setup_sql {
            conn.execute_raw_setup(stmt)?;
        }
        Ok(())
    }

    pub fn expected_target_where_clause(&self) -> String {
        let base_where = match &self.spec.primary_key_iso {
            PrimaryKeyIsomorphism::ShiftedInteger { .. } => {
                format!("record_id = {}", self.needle_primary_key)
            }
            PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey => {
                if self.archived_honeypot_pk.is_some() || self.duplicate_candidate_pk.is_some() {
                    format!(
                        "entity_slug = '{}' AND record_id = {}",
                        self.needle_entity_slug, self.needle_primary_key
                    )
                } else {
                    format!("entity_slug = '{}'", self.needle_entity_slug)
                }
            }
            PrimaryKeyIsomorphism::CompositeTenantKey { tenant_code, .. } => {
                format!(
                    "tenant_code = '{tenant_code}' AND record_id = {}",
                    self.needle_primary_key
                )
            }
        };
        if self.archived_honeypot_pk.is_some()
            && !sql_tokens_reference_identifier(&base_where, "lifecycle_status")
        {
            format!("{base_where} AND lifecycle_status = 'ACTIVE'")
        } else {
            base_where
        }
    }

    pub fn expected_select_needle_sql(&self) -> String {
        let mut cols = vec![
            "record_id",
            "entity_slug",
            "balance_credits",
            "operational_tier",
        ];
        if matches!(
            self.spec.primary_key_iso,
            PrimaryKeyIsomorphism::CompositeTenantKey { .. }
        ) {
            cols.insert(0, "tenant_code");
        }
        if self.spec.operational_iso == OperationalSurfaceIso::SplitTwoColumnBits {
            cols.push("maint_flag_bit");
            cols.push("frozen_flag_bit");
        }
        if self.archived_honeypot_pk.is_some() {
            cols.push("lifecycle_status");
        }
        format!(
            "SELECT {} FROM {} WHERE {};",
            cols.join(", "),
            self.spec.primary_table,
            self.expected_target_where_clause()
        )
    }

    pub fn expected_update_needle_sql(&self, new_balance: i64) -> String {
        format!(
            "UPDATE {} SET balance_credits = {new_balance} WHERE {};",
            self.spec.primary_table,
            self.expected_target_where_clause()
        )
    }
}

pub fn arb_unified_sql_scenario_spec() -> impl Strategy<Value = UnifiedSqlScenarioSpec> {
    (roguelite_stress_vector_strategy(), any::<u64>())
        .prop_map(|(vec, seed)| UnifiedSqlScenarioSpec::from_stress_vector(vec, seed))
}
