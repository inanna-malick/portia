//! Orthogonal procedural SQLite schema and edge-case seed-row generator (`ProceduralSqlWorld`).
//!
//! Built from singular-noun `DomainRoots` combinators across `CalibrationTrain` and `HeldOutEval`
//! with natural `_id | _key | _no` suffix sampling, domain-authentic secondary tables/statuses/groups,
//! typed non-zero operational facets, `~40%` `CHECK` constraint prevalence, lowercase prefixed-hex
//! `SwarmUuidSlug` PKs vs uppercase display handles, in-band `missing_key` magnitudes, and multi-row
//! set-predicate seeding.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::IdentifierSwarm;

use super::lexicon::{self, domain_pack, mix64};

mod build;
pub use build::sampling::{arb_nursery_act, arb_schema_archetype, arb_xhard_flavor, arb_world_spec_for_act, arb_world_spec_for_band, stratified_world_spec, stratified_world_spec_for_band, world_spec_for_act};
pub(crate) mod causal;
mod catalog;
mod ddl;
mod inventory;
mod physical;
mod seed;
mod spec;

use build::shuffled_ranks;
pub use causal::{CausalWorldState, OperationalDisturbances, OperationalAnswerModifier, DbProjectionOp, DispatchFrontier, ReceiptEvidence, RemittanceAllocation, StatementRecipientStorage};
pub use catalog::{
    AuditTrailSchema, JunctionLink, JunctionSchema, PrimaryReferrer, TableBlueprint, ViewBlueprint,
    WorldCatalog,
};
pub(crate) use physical::with_sqlite;
pub(crate) use physical::BillingInquiry;
pub use physical::{PhysicalLexiconPack, OperationalSqlWorld, OperationalWorldPurpose, ProceduralSqlWorld, ScenarioControl};
pub use spec::*;
use ddl::{append_fk_columns_def, append_fk_constraint};

/// Physical key ranks and child evidence captured in the serialized floor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SeededRowLayout {
    pub(super) mid_ranks: std::collections::BTreeMap<MidLedgerId, usize>,
    pub(super) child_ranks: [usize; 4],
    pub(super) drift_role: PrimaryEntityId,
    pub(super) drift_excess: i64,
}

const fn default_has_metric_check() -> bool {
    true
}

/// Fully materialized procedural SQL world: authentic SQLite DDL, deterministic edge-case rows,
/// Hamming-distance [`IdentifierSwarm`] haystack rows, distractor tables, decoy sentinel columns,
/// and partition-isolated identifiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassicSqlWorld {
    pub spec: ProceduralWorldSpec,
    pub domain_slug: String,
    pub domain_concept: String,
    pub primary_metric_concept: String,
    pub child_metric_concept: String,
    pub primary_table: String,
    pub pk: PrimaryKeyColumns,
    pub handle_col: String,
    pub group_col: String,
    pub metric_col: String,
    pub rate_col: String,
    #[serde(default = "default_has_metric_check")]
    pub has_metric_check: bool,
    pub quoted_extras: Option<QuotedKeywordExtraColumns>,
    pub nullable_real_cols: Option<NullableRealColumns>,
    pub primary_facet_cols: Vec<String>,
    pub primary_decoy_cols: Vec<String>,
    pub catalog: WorldCatalog,
    pub distractors: Vec<DistractorTableSchema>,
    /// Focal primary rows: `[0]=allow, [1]=ask, [2]=unref(NULL/<cutoff), [3]=ledger_owner(NULL/+2.25), [4..]=cluster/extra`.
    pub primary_rows: std::collections::BTreeMap<PrimaryEntityId, SeededPrimaryRow>,
    /// Near-colliding entity handle swarm centered on `primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle`.
    pub identifier_swarm: IdentifierSwarm,
    /// Additional haystack rows positioned around `primary_rows` by `NeedleDepth`.
    pub haystack_rows: Vec<SeededPrimaryRow>,
    pub group_alpha: String,
    pub group_beta: String,
    pub dormant_group: String,
    pub cluster_handle: String,
    pub having_threshold: i64,
    pub missing_key: PrimaryKeyValue,
    pub base_insert_key: PrimaryKeyValue,
    pub base_insert_handle: String,
    layout: SeededRowLayout,
    pub mid_base_id: i64,
    pub leaf_base_id: i64,
    pub child_base_id: i64,
    pub backfill_stamp: String,
}

#[must_use]
pub fn qi(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

#[must_use]
pub fn sql_ident(ident: &str, quoting: QuotingStyle) -> String {
    let requires_quotes = quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces
        || ident.contains(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    if requires_quotes {
        qi(ident)
    } else {
        ident.to_string()
    }
}

#[must_use]
pub fn sql_str(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "''"))
}

pub fn format_real_sql(val: f64) -> String {
    if val.fract() == 0.0 {
        format!("{val:.1}")
    } else {
        format!("{val}")
    }
}

impl ProceduralSqlWorld {
    /// Whether `primary_table` carries `CHECK (metric_col > 0)` (`~40%` of worlds).
    #[must_use]
    pub fn has_metric_check_constraint(&self) -> bool {
        self.classic().is_some_and(|world| world.has_metric_check)
    }

    pub fn child_schema(&self) -> Option<&ChildTableSchema> {
        self.classic()?.catalog.graph.child()
    }
    pub fn star_schema(&self) -> Option<&StarChainSchema> {
        self.classic()?.catalog.graph.star()
    }
    pub fn junction(&self) -> Option<&JunctionSchema> {
        self.classic()?.catalog.graph.junction()
    }
    pub fn audit(&self) -> Option<&AuditTrailSchema> {
        self.classic()?.catalog.graph.audit()
    }
    pub fn summary_view(&self) -> Option<&ViewBlueprint> {
        self.classic()?.catalog.views.first()
    }

    /// Ordered list of all user table and view names in DDL creation order.
    #[must_use]
    pub fn all_table_names(&self) -> Vec<String> {
        if let Some(schemas) = self.operational_schemas() {
            return schemas.iter().map(|schema| schema.table_name.clone()).collect();
        }
        self.catalog
            .tables
            .iter()
            .map(|t| &t.name)
            .chain(self.catalog.views.iter().map(|v| &v.name))
            .cloned()
            .collect()
    }

    /// All decoy sentinel column names present across the world's tables.
    #[must_use]
    pub fn decoy_columns(&self) -> &[String] {
        self.classic().map_or(&[], |world| world.primary_decoy_cols.as_slice())
    }

    /// Open a fresh in-memory `SqlxMultiDbBackend` populated with [`Self::setup_sql`].
    pub fn open_in_memory(&self) -> Result<SqlxMultiDbBackend> {
        let conn = SqlxMultiDbBackend::open_in_memory().context("open in-memory SQLite")?;
        conn.execute_raw_setup(&self.setup_sql())
            .context("execute procedural setup_sql")?;
        Ok(conn)
    }

    /// Materialize [`Self::setup_sql`] into a SQLite file at `path`.
    pub fn write_sqlite_file(&self, path: &Path) -> Result<()> {
        if path.exists() {
            std::fs::remove_file(path)
                .with_context(|| format!("remove existing sqlite file {path:?}"))?;
        }
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))
            .with_context(|| format!("open sqlite file {path:?}"))?;
        conn.execute_raw_setup(&self.setup_sql())
            .with_context(|| format!("seed sqlite file {path:?}"))?;
        Ok(())
    }

    /// Open an undiscovered `LiveSqlSessionDriver` on this world under `policy` with optional `additional_dml`.
    pub fn open_session_driver_with_policy(
        &self,
        policy: portia_core::SessionWritePolicy,
        additional_dml: &[String],
    ) -> Result<LiveSqlSessionDriver> {
        let mut setup = self.setup_sql();
        for stmt in additional_dml {
            setup.push_str(stmt);
            if !stmt.trim_end().ends_with(';') {
                setup.push(';');
            }
            setup.push('\n');
        }
        LiveSqlSessionDriver::from_setup_sql_with_policy(&setup, policy)
            .context("open LiveSqlSessionDriver on ProceduralSqlWorld")
    }

    /// Open an undiscovered `LiveSqlSessionDriver` on this world with optional `additional_dml`,
    /// failing closed on contradictory `(read_only: true, yolo: true)` flags via [`portia_core::SessionWritePolicy`].
    pub fn open_session_driver(
        &self,
        read_only: bool,
        yolo: bool,
        additional_dml: &[String],
    ) -> Result<LiveSqlSessionDriver> {
        let policy = portia_core::SessionWritePolicy::try_from_dto_flags(read_only, yolo)?;
        self.open_session_driver_with_policy(policy, additional_dml)
    }
}

pub fn key_sql_literals(key: &PrimaryKeyValue) -> Vec<String> {
    match key {
        PrimaryKeyValue::Single(id) => vec![id.to_string()],
        PrimaryKeyValue::TextSlug(s) => vec![sql_str(s)],
        PrimaryKeyValue::Composite { k1, k2 } => vec![sql_str(k1), k2.to_string()],
    }
}

pub use causal::{ExternalTransferCase, ExternalTransferFixture};
