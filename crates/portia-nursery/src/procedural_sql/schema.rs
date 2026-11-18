//! Orthogonal procedural SQLite schema and edge-case seed-row generator (`ProceduralSqlWorld`).
//!
//! Covers `1..=20` tables, `5..=25` columns per table, distractor tables, decoy sentinel columns,
//! single-column integer PKs vs 2-column composite `WITHOUT ROWID` PKs/FKs, clean `snake_case` vs
//! ANSI double-quoted SQL reserved-keyword and space-containing column names, nullable/negative
//! `REAL` offsets & drifts (`-3.75`, `-1.25`), `0`-row dormant subgroups, and 1/2/3-table
//! `ON DELETE RESTRICT` + `CHECK` constraints across strict `CalibrationTrain` / `HeldOutEval`
//! lexical partitions.

use crate::procedural_sql::{PrimaryEntityId, MidLedgerId, MidStatus};
use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::{
    generate_identifier_swarm, IdentifierSwarm, PrimaryKeyIsomorphism, RogueliteDimension,
    RogueliteStressVector,
};

use super::lexicon::{
    child_counted_column_name, child_note_column_name, child_pk_column_name, decoy_column_name,
    distractor_facet_column_name, distractor_pk_column_name, distractor_table_name, domain_count, domain_pack,
    extra_facet_column_name_for_quoting, leaf_item_column_name, leaf_pk_column_name,
    leaf_qty_column_name, leaf_unit_column_name, mid_pk_column_name, mid_stamp_column_name,
    mid_status_column_name, mix64, opaque_gibberish_ident, quoted_column_pack,
    WorldIdentifierInventory, WorldPartition,
};
use super::roguelite_deck::{FloorRelic, NurseryAct, SchemaArchetype, XHardFlavor};

mod catalog;
pub use catalog::{AuditTrailSchema, JunctionLink, JunctionSchema, TableBlueprint, ViewBlueprint, WorldCatalog};

pub const MIN_PROCEDURAL_TABLES: usize = 1;
pub const MAX_PROCEDURAL_TABLES: usize = 30;
pub const MIN_PROCEDURAL_COLUMNS: usize = 5;
pub const MAX_PROCEDURAL_COLUMNS: usize = 100;
pub const MAX_PROCEDURAL_DECOYS: usize = 25;
pub const MAX_PROCEDURAL_HAYSTACK_ROWS: usize = 1_000;
pub const DEFAULT_DRIVER_MAX_WRITE_ROWS: usize = 100;

/// Primary-key and SQLite storage organization of the primary operational table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PkStorageKind {
    SingleIntegerPk,
    SwarmUuidSlug,
    CompositeTwoColWithoutRowid,
}

impl PkStorageKind {
    pub const ALL: [Self; 3] = [
        Self::SingleIntegerPk,
        Self::SwarmUuidSlug,
        Self::CompositeTwoColWithoutRowid,
    ];

    #[must_use]
    pub const fn from_primary_key_iso(iso: &PrimaryKeyIsomorphism) -> Self {
        match iso {
            PrimaryKeyIsomorphism::ShiftedInteger { .. } => Self::SingleIntegerPk,
            PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey => Self::SwarmUuidSlug,
            PrimaryKeyIsomorphism::CompositeTenantKey { .. } => Self::CompositeTwoColWithoutRowid,
        }
    }

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SingleIntegerPk => "single_pk",
            Self::SwarmUuidSlug => "swarm_uuid_slug",
            Self::CompositeTwoColWithoutRowid => "composite_without_rowid",
        }
    }
}

/// Table and column naming regime of the procedural SQL world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotingStyle {
    CleanSnakeCase,
    AnsiQuotedKeywordsAndSpaces,
    OpaqueGibberish,
}

impl QuotingStyle {
    pub const ALL: [Self; 3] = [
        Self::CleanSnakeCase,
        Self::AnsiQuotedKeywordsAndSpaces,
        Self::OpaqueGibberish,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::CleanSnakeCase => "snake_case",
            Self::AnsiQuotedKeywordsAndSpaces => "ansi_quoted_keywords",
            Self::OpaqueGibberish => "opaque_gibberish",
        }
    }
}

/// Foreign-key chain topology (`ON DELETE RESTRICT`) of the core operational tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationalTopology {
    SingleEntity,
    ParentChildOneToMany,
    ThreeTableHierarchy,
    ManyToManyJunction,
    BaseTablesWithSummaryView,
    SoftDeleteAndAuditTrail,
}

impl RelationalTopology {
    pub const ALL: [Self; 6] = [
        Self::SingleEntity, Self::ParentChildOneToMany, Self::ThreeTableHierarchy,
        Self::ManyToManyJunction, Self::BaseTablesWithSummaryView, Self::SoftDeleteAndAuditTrail,
    ];

    /// Minimum number of discoverable relations, including views.
    pub const fn min_tables(self) -> usize {
        match self {
            Self::SingleEntity => 1,
            Self::ParentChildOneToMany | Self::SoftDeleteAndAuditTrail => 2,
            Self::ThreeTableHierarchy | Self::ManyToManyJunction | Self::BaseTablesWithSummaryView => 3,
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::SingleEntity => "single_entity",
            Self::ParentChildOneToMany => "parent_child_one_to_many",
            Self::ThreeTableHierarchy => "three_table_hierarchy",
            Self::ManyToManyJunction => "many_to_many_junction",
            Self::BaseTablesWithSummaryView => "base_tables_with_summary_view",
            Self::SoftDeleteAndAuditTrail => "soft_delete_and_audit_trail",
        }
    }
}

/// Primary-key value of a row in [`ProceduralSqlWorld`]'s primary table.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryKeyValue {
    Single(i64),
    TextSlug(String),
    Composite { k1: String, k2: i64 },
}

impl PrimaryKeyValue {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Single(id) => id.to_string(),
            Self::TextSlug(slug) => format!("'{slug}'"),
            Self::Composite { k1, k2 } => format!("('{k1}', {k2})"),
        }
    }
}

/// Primary-key schema layout of [`ProceduralSqlWorld`]'s primary table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryKeyColumns {
    Single { col: String },
    TextSlug { col: String },
    CompositeWithoutRowid { k1_col: String, k2_col: String },
}

impl PrimaryKeyColumns {
    #[must_use]
    pub const fn count(&self) -> usize {
        match self {
            Self::Single { .. } | Self::TextSlug { .. } => 1,
            Self::CompositeWithoutRowid { .. } => 2,
        }
    }

    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        match self {
            Self::Single { col } | Self::TextSlug { col } => vec![col.as_str()],
            Self::CompositeWithoutRowid { k1_col, k2_col } => {
                vec![k1_col.as_str(), k2_col.as_str()]
            }
        }
    }

    #[must_use]
    pub fn where_eq(&self, key: &PrimaryKeyValue, quoting: QuotingStyle) -> String {
        match (self, key) {
            (Self::Single { col }, PrimaryKeyValue::Single(v)) => {
                format!("{} = {v}", sql_ident(col, quoting))
            }
            (Self::TextSlug { col }, PrimaryKeyValue::TextSlug(s)) => {
                format!("{} = {}", sql_ident(col, quoting), sql_str(s))
            }
            (
                Self::CompositeWithoutRowid { k1_col, k2_col },
                PrimaryKeyValue::Composite { k1, k2 },
            ) => format!(
                "{} = {} AND {} = {k2}",
                sql_ident(k1_col, quoting),
                sql_str(k1),
                sql_ident(k2_col, quoting),
            ),
            (Self::Single { .. }, PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. })
            | (Self::TextSlug { .. }, PrimaryKeyValue::Single(_) | PrimaryKeyValue::Composite { .. })
            | (Self::CompositeWithoutRowid { .. }, PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_)) =>
                unreachable!("PrimaryKeyColumns and PrimaryKeyValue match by WorldSpec"),
        }
    }

    #[must_use]
    pub fn qualified_join_on(&self, left_alias: &str, right_alias: &str) -> String {
        match self {
            Self::Single { col } | Self::TextSlug { col } => {
                let q = qi(col);
                format!("{left_alias}.{q} = {right_alias}.{q}")
            }
            Self::CompositeWithoutRowid { k1_col, k2_col } => {
                let (q1, q2) = (qi(k1_col), qi(k2_col));
                format!("{left_alias}.{q1} = {right_alias}.{q1} AND {left_alias}.{q2} = {right_alias}.{q2}")
            }
        }
    }
}

/// Optional nullable/signed `REAL` calibration columns attached to the primary table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NullableRealColumns {
    pub offset_col: String,
    pub drift_col: String,
    pub stamp_col: String,
}

/// Optional extra ANSI-quoted SQL reserved-keyword columns attached to the primary table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotedKeywordExtraColumns {
    pub order_kw_col: String,
    pub check_kw_col: String,
    pub check_passed_val: String,
    pub check_pending_val: String,
    pub check_reverified_val: String,
}

/// Two-table child schema (`parent <- child ON DELETE RESTRICT`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildTableSchema {
    pub table_name: String,
    pub pk_col: String,
    pub fk_cols: PrimaryKeyColumns,
    pub counted_col: String,
    pub note_col: String,
    pub facet_cols: Vec<String>,
    pub decoy_cols: Vec<String>,
}

/// Three-table star/chain middle and leaf schemas (`primary <- mid <- leaf ON DELETE RESTRICT`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarChainSchema {
    pub mid_table: String,
    pub mid_pk_col: String,
    pub mid_fk_cols: PrimaryKeyColumns,
    pub mid_status_col: String,
    pub mid_stamp_col: String,
    pub mid_open_val: String,
    pub mid_settled_val: String,
    pub mid_void_val: String,
    pub mid_facet_cols: Vec<String>,
    pub mid_decoy_cols: Vec<String>,
    pub leaf_table: String,
    pub leaf_pk_col: String,
    pub leaf_mid_fk_col: String,
    pub leaf_item_col: String,
    pub leaf_qty_col: String,
    pub leaf_unit_col: String,
    pub leaf_facet_cols: Vec<String>,
    pub leaf_decoy_cols: Vec<String>,
}

/// One distractor table schema (`5..=25` columns).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistractorTableSchema {
    pub table_name: String,
    pub pk_col: String,
    pub facet_cols: Vec<String>,
    pub decoy_cols: Vec<String>,
}

/// Seeded row values in [`ProceduralSqlWorld`]'s primary table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeededPrimaryRow {
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
    pub metric_val: i64,
    pub rate_val: i64,
    pub order_rank: i64,
    pub check_val: String,
    pub offset_real: Option<f64>,
    pub drift_real: f64,
    pub stamp_val: Option<String>,
}

/// Specification coordinates for constructing a [`ProceduralSqlWorld`], driven directly by
/// [`RogueliteStressVector`] + [`WorldPartition`] + [`PkStorageKind`] + [`QuotingStyle`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProceduralWorldSpec {
    pub partition: WorldPartition,
    pub domain_index: usize,
    pub act: NurseryAct,
    pub schema_archetype: SchemaArchetype,
    pub floor_relics: Vec<FloorRelic>,
    pub stress_vector: RogueliteStressVector,
    pub table_count: usize,
    pub columns_per_table: usize,
    pub decoy_column_count: usize,
    pub haystack_row_count: usize,
    pub pk_storage: PkStorageKind,
    pub quoting: QuotingStyle,
    pub nullable_real: bool,
    pub topology: RelationalTopology,
    pub seed: u64,
}

fn infer_act_from_shape(
    tables: usize,
    cols: usize,
    decoys: usize,
    pk_storage: PkStorageKind,
    quoting: QuotingStyle,
) -> NurseryAct {
    if tables >= 10 || cols >= 18 || decoys >= 2 || quoting == QuotingStyle::OpaqueGibberish {
        if quoting == QuotingStyle::OpaqueGibberish || tables >= 14 {
            NurseryAct::XHard(XHardFlavor::MechanicalDungeon)
        } else {
            NurseryAct::XHard(XHardFlavor::CursedEnterprise)
        }
    } else if tables <= 3
        && cols <= 10
        && decoys == 0
        && quoting == QuotingStyle::CleanSnakeCase
        && pk_storage != PkStorageKind::CompositeTwoColWithoutRowid
    {
        NurseryAct::EarlyGame
    } else {
        NurseryAct::MainGame
    }
}

fn minimum_focal_rows(candidate_count: usize) -> usize {
    if candidate_count == 1 { 4 } else { 4 + candidate_count }
}

impl ProceduralWorldSpec {
    /// Construct a normalized [`ProceduralWorldSpec`] directly from a [`RogueliteStressVector`].
    #[must_use]
    pub fn from_stress_vector(
        partition: WorldPartition,
        domain_index: usize,
        mut stress_vector: RogueliteStressVector,
        pk_storage: PkStorageKind,
        quoting: QuotingStyle,
        nullable_real: bool,
        seed: u64,
    ) -> Self {
        let topology = if stress_vector.fk_chain_depth >= 3 {
            RelationalTopology::ThreeTableHierarchy
        } else if stress_vector.fk_chain_depth == 2 {
            RelationalTopology::ParentChildOneToMany
        } else {
            RelationalTopology::SingleEntity
        };
        let pk_cols = match pk_storage {
            PkStorageKind::SingleIntegerPk | PkStorageKind::SwarmUuidSlug => 1,
            PkStorageKind::CompositeTwoColWithoutRowid => 2,
        };
        let quoted_extra = match quoting {
            QuotingStyle::AnsiQuotedKeywordsAndSpaces => 2,
            QuotingStyle::CleanSnakeCase | QuotingStyle::OpaqueGibberish => 0,
        };
        let real_extra = if nullable_real { 3 } else { 0 };
        let min_primary_cols = (pk_cols + 4 + quoted_extra + real_extra)
            .clamp(MIN_PROCEDURAL_COLUMNS, MAX_PROCEDURAL_COLUMNS);
        let clamped_cols = stress_vector
            .column_width_arity
            .clamp(min_primary_cols, MAX_PROCEDURAL_COLUMNS);
        let max_decoys = clamped_cols
            .saturating_sub(min_primary_cols)
            .min(MAX_PROCEDURAL_DECOYS);
        let clamped_decoys = stress_vector.deprecated_decoy_columns.min(max_decoys);
        let clamped_tables = stress_vector
            .schema_graph_topology
            .clamp(topology.min_tables(), MAX_PROCEDURAL_TABLES);
        let k = stress_vector.ambiguity_cluster_cardinality.clamp(1, 6);
        stress_vector.ambiguity_cluster_cardinality = k;
        let min_focal = minimum_focal_rows(k);
        let clamped_rows = stress_vector
            .row_haystack_size
            .clamp(min_focal, MAX_PROCEDURAL_HAYSTACK_ROWS);

        stress_vector = stress_vector
            .with_dimension(RogueliteDimension::RowHaystackSize, clamped_rows)
            .with_dimension(RogueliteDimension::ColumnWidthArity, clamped_cols)
            .with_dimension(RogueliteDimension::SchemaGraphTopology, clamped_tables);
        stress_vector.deprecated_decoy_columns = clamped_decoys;
        stress_vector.fk_chain_depth = topology.min_tables();

        let normalized_domain = domain_index % domain_count(partition);
        let pack = domain_pack(partition, normalized_domain);
        let act = infer_act_from_shape(
            clamped_tables,
            clamped_cols,
            clamped_decoys,
            pk_storage,
            quoting,
        );

        Self {
            partition,
            domain_index: normalized_domain,
            act,
            schema_archetype: pack.archetype,
            floor_relics: Vec::new(),
            stress_vector,
            table_count: clamped_tables,
            columns_per_table: clamped_cols,
            decoy_column_count: clamped_decoys,
            haystack_row_count: clamped_rows,
            pk_storage,
            quoting,
            nullable_real,
            topology,
            seed,
        }
    }

    #[must_use]
    pub fn with_act(mut self, act: NurseryAct) -> Self {
        self.act = act;
        self
    }

    #[must_use]
    pub fn with_act_and_archetype(
        mut self,
        act: NurseryAct,
        schema_archetype: SchemaArchetype,
    ) -> Self {
        self.act = act;
        self.schema_archetype = schema_archetype;
        self
    }

    /// Apply and record world-scoped [`FloorRelic`]s directly onto this [`ProceduralWorldSpec`].
    #[must_use]
    pub fn with_floor_relics(mut self, relics: &[FloorRelic]) -> Self {
        for &relic in relics {
            relic.apply_to_world_spec(&mut self);
            if !self.floor_relics.contains(&relic) {
                self.floor_relics.push(relic);
            }
        }
        self
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        partition: WorldPartition,
        domain_index: usize,
        table_count: usize,
        columns_per_table: usize,
        decoy_column_count: usize,
        pk_storage: PkStorageKind,
        quoting: QuotingStyle,
        nullable_real: bool,
        topology: RelationalTopology,
        seed: u64,
    ) -> Self {
        let mut sv = RogueliteStressVector::sweet_spot_baseline();
        sv.ambiguity_cluster_cardinality = 2;
        sv.row_haystack_size = 6;
        sv.schema_graph_topology = table_count;
        sv.column_width_arity = columns_per_table;
        sv.deprecated_decoy_columns = decoy_column_count;
        sv.fk_chain_depth = topology.min_tables();
        Self::from_stress_vector(
            partition,
            domain_index,
            sv,
            pk_storage,
            quoting,
            nullable_real,
            seed,
        ).with_topology(topology)
    }

    #[must_use]
    pub fn with_topology(mut self, topology: RelationalTopology) -> Self {
        self.topology = topology;
        self.table_count = self.table_count.max(topology.min_tables());
        self.stress_vector = self.stress_vector.with_dimension(RogueliteDimension::SchemaGraphTopology, self.table_count);
        self.stress_vector.fk_chain_depth = match topology {
            RelationalTopology::SingleEntity => 1,
            RelationalTopology::ParentChildOneToMany | RelationalTopology::BaseTablesWithSummaryView
            | RelationalTopology::SoftDeleteAndAuditTrail => 2,
            RelationalTopology::ThreeTableHierarchy | RelationalTopology::ManyToManyJunction => 3,
        };
        self
    }

    /// Map a [`PrimaryKeyIsomorphism`] onto this spec's [`PkStorageKind`] and re-normalize.
    #[must_use]
    pub fn with_primary_key_iso(self, iso: &PrimaryKeyIsomorphism) -> Self {
        let relics = self.floor_relics;
        let mut out = Self::from_stress_vector(
            self.partition,
            self.domain_index,
            self.stress_vector,
            PkStorageKind::from_primary_key_iso(iso),
            self.quoting,
            self.nullable_real,
            self.seed,
        )
        .with_act_and_archetype(self.act, self.schema_archetype).with_topology(self.topology);
        out.floor_relics = relics;
        out
    }

    /// Compact stratified schema-trait slug for benchmark reporting.
    #[must_use]
    pub fn schema_trait_slug(&self) -> String {
        let real_tag = if self.nullable_real {
            "nullable_real"
        } else {
            "checked_int"
        };
        format!(
            "{}__{}__{}__{}__t{:02}_c{:02}_r{:04}",
            self.pk_storage.slug(),
            self.quoting.slug(),
            real_tag,
            self.topology.slug(),
            self.table_count,
            self.columns_per_table,
            self.haystack_row_count,
        )
    }
}

/// Physical key ranks and child evidence captured in the serialized floor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SeededRowLayout {
    mid_ranks: std::collections::BTreeMap<MidLedgerId,usize>,
    child_ranks: [usize; 4],
    drift_role: PrimaryEntityId,
    drift_excess: i64,
}

fn shuffled_ranks<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
    let mut ranks = std::array::from_fn(|idx| idx);
    shuffle_ranks(&mut ranks, seed, salt);
    ranks
}

fn shuffle_ranks(ranks: &mut [usize], seed: u64, salt: u64) {
    let mut draw = mix64(seed, salt);
    for end in (1..ranks.len()).rev() {
        draw = mix64(draw, end as u64);
        ranks.swap(end, (draw % (end as u64 + 1)) as usize);
    }
}

/// Fully materialized procedural SQL world: authentic SQLite DDL, deterministic edge-case rows,
/// Hamming-distance [`IdentifierSwarm`] haystack rows, distractor tables, decoy sentinel columns,
/// and partition-isolated identifiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralSqlWorld {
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
    pub quoted_extras: Option<QuotedKeywordExtraColumns>,
    pub nullable_real_cols: Option<NullableRealColumns>,
    pub primary_facet_cols: Vec<String>,
    pub primary_decoy_cols: Vec<String>,
    pub catalog: WorldCatalog,
    pub distractors: Vec<DistractorTableSchema>,
    /// Six canonical primary rows: `[0]=allow, [1]=ask, [2]=unref(NULL/-3.75), [3]=empty_mid_owner(NULL/+2.25), [4]=cluster_a, [5]=cluster_b`.
    pub primary_rows: std::collections::BTreeMap<PrimaryEntityId,SeededPrimaryRow>,
    /// Near-colliding entity handle swarm centered on `primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle`.
    pub identifier_swarm: IdentifierSwarm,
    /// Additional haystack rows (`row_haystack_size - 6`) positioned around `primary_rows` by `NeedleDepth`.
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
    #[must_use]
    pub fn new(mut spec: ProceduralWorldSpec) -> Self {
        let k = spec.stress_vector.ambiguity_cluster_cardinality.clamp(1, 6);
        spec.stress_vector.ambiguity_cluster_cardinality = k;
        let min_focal = minimum_focal_rows(k);
        spec.haystack_row_count = spec.haystack_row_count.clamp(min_focal, MAX_PROCEDURAL_HAYSTACK_ROWS);
        spec.stress_vector.row_haystack_size = spec.haystack_row_count;
        let pack = domain_pack(spec.partition, spec.domain_index);
        let qpack = quoted_column_pack(spec.partition, spec.seed);
        let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut used_opaque = BTreeSet::new();
        let mut next_opaque = |is_table: bool, slot: usize| -> String {
            opaque_gibberish_ident(spec.partition, is_table, spec.seed, slot, &mut used_opaque)
        };

        let primary_table = if is_opaque {
            next_opaque(true, 0)
        } else {
            pack.primary_stem.to_string()
        };

        let pk = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyColumns::Single {
                col: if is_opaque {
                    next_opaque(false, 1)
                } else {
                    pack.pk_stem.to_string()
                },
            },
            PkStorageKind::SwarmUuidSlug => PrimaryKeyColumns::TextSlug {
                col: if is_opaque {
                    next_opaque(false, 1)
                } else {
                    pack.pk_stem.to_string()
                },
            },
            PkStorageKind::CompositeTwoColWithoutRowid => {
                PrimaryKeyColumns::CompositeWithoutRowid {
                    k1_col: if is_opaque {
                        next_opaque(false, 1)
                    } else {
                        pack.composite_k1_stem.to_string()
                    },
                    k2_col: if is_opaque {
                        next_opaque(false, 2)
                    } else {
                        pack.composite_k2_stem.to_string()
                    },
                }
            }
        };

        let (handle_col, group_col, metric_col, rate_col, quoted_extras) = match spec.quoting {
            QuotingStyle::CleanSnakeCase => (
                pack.handle_stem.to_string(),
                pack.group_stem.to_string(),
                pack.metric_stem.to_string(),
                pack.rate_stem.to_string(),
                None,
            ),
            QuotingStyle::OpaqueGibberish => (
                next_opaque(false, 3),
                next_opaque(false, 4),
                next_opaque(false, 5),
                next_opaque(false, 6),
                None,
            ),
            QuotingStyle::AnsiQuotedKeywordsAndSpaces => {
                let (passed, pending, rev) = match spec.partition {
                    WorldPartition::CalibrationTrain => (
                        "GATE_CLEARED".to_string(),
                        "GATE_QUEUED".to_string(),
                        "GATE_RECHECKED".to_string(),
                    ),
                    WorldPartition::HeldOutEval => (
                        "AUDIT_PASSED".to_string(),
                        "AUDIT_STAGED".to_string(),
                        "AUDIT_REVERIFIED".to_string(),
                    ),
                };
                (
                    qpack.handle_kw_col.to_string(),
                    qpack.group_kw_col.to_string(),
                    qpack.limit_kw_col.to_string(),
                    qpack.spaced_rate_col.to_string(),
                    Some(QuotedKeywordExtraColumns {
                        order_kw_col: qpack.order_kw_col.to_string(),
                        check_kw_col: qpack.check_kw_col.to_string(),
                        check_passed_val: passed,
                        check_pending_val: pending,
                        check_reverified_val: rev,
                    }),
                )
            }
        };

        let nullable_real_cols = spec.nullable_real.then(|| NullableRealColumns {
            offset_col: if is_opaque {
                next_opaque(false, 7)
            } else {
                pack.offset_real_stem.to_string()
            },
            drift_col: if is_opaque {
                next_opaque(false, 8)
            } else {
                pack.drift_real_stem.to_string()
            },
            stamp_col: if is_opaque {
                next_opaque(false, 9)
            } else {
                pack.stamp_stem.to_string()
            },
        });

        let decoy_cols: Vec<String> = (0..spec.decoy_column_count)
            .map(|i| {
                if is_opaque {
                    next_opaque(false, 20 + i)
                } else {
                    decoy_column_name(spec.partition, i)
                }
            })
            .collect();

        let core_primary_count = pk.count()
            + 4
            + quoted_extras.as_ref().map_or(0, |_| 2)
            + nullable_real_cols.as_ref().map_or(0, |_| 3);
        let primary_facet_count = spec
            .columns_per_table
            .saturating_sub(core_primary_count + decoy_cols.len());
        let primary_facet_cols: Vec<String> = (0..primary_facet_count)
            .map(|i| {
                if is_opaque {
                    next_opaque(false, 60 + i)
                } else {
                    extra_facet_column_name_for_quoting(spec.partition, spec.quoting, spec.seed, i)
                }
            })
            .collect();

        let build_child = |next_opaque: &mut dyn FnMut(bool, usize) -> String| {
            let core = 1 + pk.count() + 2;
            let n_decoys = decoy_cols.len().min(spec.columns_per_table.saturating_sub(core));
            let decoys: Vec<String> = (0..n_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 200 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let facets = (0..spec.columns_per_table.saturating_sub(core + decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 240 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x1111,
                            i,
                        )
                    }
                })
                .collect();
            ChildTableSchema {
                table_name: if is_opaque {
                    next_opaque(true, 190)
                } else {
                    pack.child_stem.to_string()
                },
                pk_col: if is_opaque {
                    next_opaque(false, 191)
                } else {
                    child_pk_column_name(spec.partition).to_string()
                },
                fk_cols: pk.clone(),
                counted_col: if is_opaque {
                    next_opaque(false, 192)
                } else {
                    child_counted_column_name(spec.partition).to_string()
                },
                note_col: if is_opaque {
                    next_opaque(false, 193)
                } else {
                    child_note_column_name(spec.partition).to_string()
                },
                facet_cols: facets,
                decoy_cols: decoys,
            }
        };

        let build_hierarchy = |next_opaque: &mut dyn FnMut(bool, usize) -> String| {
            let mid_core = 1 + pk.count() + 2;
            let n_mid_decoys = decoy_cols
                .len()
                .min(spec.columns_per_table.saturating_sub(mid_core));
            let mid_decoys: Vec<String> = (0..n_mid_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 350 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let mid_facets = (0..spec.columns_per_table.saturating_sub(mid_core + mid_decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 390 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x2222,
                            i,
                        )
                    }
                })
                .collect();

            let leaf_core = 5;
            let n_leaf_decoys = decoy_cols
                .len()
                .min(spec.columns_per_table.saturating_sub(leaf_core));
            let leaf_decoys: Vec<String> = (0..n_leaf_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 520 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let leaf_facets = (0..spec.columns_per_table.saturating_sub(leaf_core + leaf_decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 560 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x3333,
                            i,
                        )
                    }
                })
                .collect();

            let (open_v, settled_v, void_v) = match spec.partition {
                WorldPartition::CalibrationTrain => (
                    "MANIFEST_LIVE".to_string(),
                    "MANIFEST_CLOSED".to_string(),
                    "MANIFEST_CANCELLED".to_string(),
                ),
                WorldPartition::HeldOutEval => (
                    "LEDGER_OPEN".to_string(),
                    "LEDGER_SETTLED".to_string(),
                    "LEDGER_VOIDED".to_string(),
                ),
            };
            let mid_pk_c = if is_opaque {
                next_opaque(false, 341)
            } else {
                mid_pk_column_name(spec.partition).to_string()
            };
            let leaf_fk_c = if is_opaque {
                next_opaque(false, 512)
            } else {
                mid_pk_column_name(spec.partition).to_string()
            };
            StarChainSchema {
                mid_table: if is_opaque {
                    next_opaque(true, 340)
                } else {
                    pack.child_stem.to_string()
                },
                mid_pk_col: mid_pk_c,
                mid_fk_cols: pk.clone(),
                mid_status_col: if is_opaque {
                    next_opaque(false, 342)
                } else {
                    mid_status_column_name(spec.partition).to_string()
                },
                mid_stamp_col: if is_opaque {
                    next_opaque(false, 343)
                } else {
                    mid_stamp_column_name(spec.partition).to_string()
                },
                mid_open_val: open_v,
                mid_settled_val: settled_v,
                mid_void_val: void_v,
                mid_facet_cols: mid_facets,
                mid_decoy_cols: mid_decoys,
                leaf_table: if is_opaque {
                    next_opaque(true, 510)
                } else {
                    pack.leaf_stem.to_string()
                },
                leaf_pk_col: if is_opaque {
                    next_opaque(false, 511)
                } else {
                    leaf_pk_column_name(spec.partition).to_string()
                },
                leaf_mid_fk_col: leaf_fk_c,
                leaf_item_col: if is_opaque {
                    next_opaque(false, 513)
                } else {
                    leaf_item_column_name(spec.partition).to_string()
                },
                leaf_qty_col: if is_opaque {
                    next_opaque(false, 514)
                } else {
                    leaf_qty_column_name(spec.partition).to_string()
                },
                leaf_unit_col: if is_opaque {
                    next_opaque(false, 515)
                } else {
                    leaf_unit_column_name(spec.partition).to_string()
                },
                leaf_facet_cols: leaf_facets,
                leaf_decoy_cols: leaf_decoys,
            }
        };
        let catalog = WorldCatalog::new(&spec, &pk, &primary_table, &handle_col, &metric_col,
            build_child, build_hierarchy, &mut next_opaque);

        let distractor_count = spec.table_count.saturating_sub(spec.topology.min_tables());
        let distractors: Vec<DistractorTableSchema> = (0..distractor_count)
            .map(|idx| {
                let n_d_decoys = decoy_cols
                    .len()
                    .min(spec.columns_per_table.saturating_sub(2));
                let d_decoys: Vec<String> = (0..n_d_decoys)
                    .map(|i| {
                        if is_opaque {
                            next_opaque(false, 1_000 + idx * 140 + i)
                        } else {
                            decoy_cols[i].clone()
                        }
                    })
                    .collect();
                let d_facets = (0..spec.columns_per_table.saturating_sub(1 + d_decoys.len()))
                    .map(|c| {
                        if is_opaque {
                            next_opaque(false, 1_030 + idx * 140 + c)
                        } else {
                            distractor_facet_column_name(
                                spec.partition,
                                spec.quoting,
                                spec.seed ^ (0x4400 + idx as u64),
                                c,
                            )
                        }
                    })
                    .collect();
                DistractorTableSchema {
                    table_name: if is_opaque {
                        next_opaque(true, 900 + idx)
                    } else {
                        distractor_table_name(spec.partition, spec.quoting, &pack, spec.seed, idx)
                    },
                    pk_col: if is_opaque {
                        next_opaque(false, 950 + idx)
                    } else {
                        distractor_pk_column_name(spec.partition).to_string()
                    },
                    facet_cols: d_facets,
                    decoy_cols: d_decoys,
                }
            })
            .collect();

        // Uniform trailing-digit jitter so BPE numeric tails cover `0..9` uniformly.
        let jitter = (mix64(spec.seed, 0x517C_C1B7) % 30) as i64;
        let pk_base = 10_000
            + 1_000 * (spec.domain_index as i64 + 1)
            + ((mix64(spec.seed, 0x77) % 9) as i64 + 1);
        let slug_low = pack.slug_prefix.to_ascii_lowercase();
        let dom = spec.domain_index + 1;
        let id_pfx = format!("{slug_low}-{dom:02}");
        let (slug_slot_char, slug_pre_char, slug_post_char) = match spec.partition {
            WorldPartition::CalibrationTrain => ('n', 'a', 'z'),
            WorldPartition::HeldOutEval => ('w', 'b', 'y'),
        };
        let (k1_pre_hay, k1_a, k1_b, k1_c, k1_post_hay, k1_missing) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                format!("{}-SEC-A0", pack.slug_prefix),
                format!("{}-SEC-N1", pack.slug_prefix),
                format!("{}-SEC-N2", pack.slug_prefix),
                format!("{}-SEC-N3", pack.slug_prefix),
                format!("{}-SEC-Z0", pack.slug_prefix),
                format!("{}-SEC-Z9", pack.slug_prefix),
            ),
            WorldPartition::HeldOutEval => (
                format!("{}-BAY-A0", pack.slug_prefix),
                format!("{}-BAY-B1", pack.slug_prefix),
                format!("{}-BAY-B2", pack.slug_prefix),
                format!("{}-BAY-B3", pack.slug_prefix),
                format!("{}-BAY-Y0", pack.slug_prefix),
                format!("{}-BAY-Y9", pack.slug_prefix),
            ),
        };

        let make_key = |slot: usize| -> PrimaryKeyValue {
            match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + slot as i64),
                PkStorageKind::SwarmUuidSlug => {
                    PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_slot_char}{:02}", slot + 1))
                }
                PkStorageKind::CompositeTwoColWithoutRowid => {
                    let (k1, k2) = if slot < 3 {
                        (k1_a.clone(), slot as i64 + 1)
                    } else {
                        (k1_b.clone(), slot as i64 - 2)
                    };
                    PrimaryKeyValue::Composite { k1, k2 }
                }
            }
        };

        let missing_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => {
                PrimaryKeyValue::Single(999_991 + (spec.domain_index as i64))
            }
            PkStorageKind::SwarmUuidSlug => {
                PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_post_char}999"))
            }
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_missing,
                k2: 99,
            },
        };
        let base_insert_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + 50),
            PkStorageKind::SwarmUuidSlug => {
                PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_slot_char}50"))
            }
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_c,
                k2: 1,
            },
        };

        let clean_owner = pack
            .owner_prefix
            .trim_start_matches("cal_")
            .trim_start_matches("eval_");
        let (group_alpha, group_beta, dormant_group) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                format!("{clean_owner}_north"),
                format!("{clean_owner}_south"),
                format!("{clean_owner}_reserve"),
            ),
            WorldPartition::HeldOutEval => (
                format!("{clean_owner}_west"),
                format!("{clean_owner}_east"),
                format!("{clean_owner}_standby"),
            ),
        };

        let tag_num = (mix64(spec.seed, 0x99) % 89) + 10;
        // Sample one neutral lane per distinct handle. Keep the domain prefix outside
        // the swarm mutations so every near miss belongs to this partition.
        let lanes = shuffled_ranks::<32>(spec.seed, 0x4c41_4e45);
        let stem = |i: usize| format!("{tag_num}-u{:02}", lanes[i] + 1);
        let handle = |i| format!("{}-{}", pack.slug_prefix, stem(i).to_ascii_uppercase());
        let [allow_handle, ask_handle, unref_handle, empty_mid_handle, shared_handle, base_insert_handle] =
            std::array::from_fn(handle);
        let cluster_handle = if k == 1 { allow_handle.clone() } else { shared_handle };
        let focal_limit = spec.haystack_row_count.min(14);
        let mut focal_runner = super::roguelite_deck::seeded_test_runner(mix64(spec.seed, 0x464f_4341));
        let focal_count = super::roguelite_deck::draw_strategy(&mut focal_runner, min_focal..=focal_limit);
        let swarm_stem = stem(0);

        let raw_swarm = generate_identifier_swarm(
            &swarm_stem,
            spec.stress_vector.identifier_swarm_collision.max(2),
            spec.stress_vector.collision_locus,
            spec.seed,
        );
        let prefixed_swarm_ids: Vec<String> = raw_swarm
            .identifiers
            .iter()
            .map(|s| format!("{}-{}", pack.slug_prefix, s.to_ascii_uppercase()))
            .collect();
        let identifier_swarm = IdentifierSwarm {
            target_identifier: allow_handle.clone(),
            target_index: raw_swarm.target_index,
            locus: raw_swarm.locus,
            identifiers: prefixed_swarm_ids,
            min_hamming_distance: raw_swarm.min_hamming_distance,
        };

        let (check_ok, check_hold) = match &quoted_extras {
            Some(q) => (q.check_passed_val.clone(), q.check_pending_val.clone()),
            None => match spec.partition {
                WorldPartition::CalibrationTrain => {
                    ("STATUS_ACTIVE".to_string(), "STATUS_HOLD".to_string())
                }
                WorldPartition::HeldOutEval => {
                    ("STATE_READY".to_string(), "STATE_PAUSED".to_string())
                }
            },
        };

        let (s1, s2, s3, s4, s5, backfill_stamp) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                "2026-04-02T07:00:00Z".to_string(),
                "2026-04-06T11:30:00Z".to_string(),
                "2026-04-09T15:15:00Z".to_string(),
                "2026-04-12T09:45:00Z".to_string(),
                "2026-04-15T18:00:00Z".to_string(),
                "2026-04-20T08:00:00Z".to_string(),
            ),
            WorldPartition::HeldOutEval => (
                "2026-02-03T09:00:00Z".to_string(),
                "2026-02-08T14:30:00Z".to_string(),
                "2026-02-14T11:15:00Z".to_string(),
                "2026-02-19T16:20:00Z".to_string(),
                "2026-02-24T08:10:00Z".to_string(),
                "2026-03-15T08:00:00Z".to_string(),
            ),
        };

        let extra_haystack_count = spec.haystack_row_count.saturating_sub(focal_count);
        let needle_index = spec.stress_vector.needle_depth.needle_row_index(extra_haystack_count + focal_count);
        let mut primary_ranks: Vec<_> = (0..focal_count).collect();
        shuffle_ranks(&mut primary_ranks, spec.seed, 0x5241_4e4b);
        // Each possible role-0 rank must leave enough haystack keys on either side.
        let low = needle_index.saturating_sub(extra_haystack_count);
        let high = needle_index.min(focal_count - 1);
        let needle_rank = low + (mix64(spec.seed, 0x4e45_4544) % (high - low + 1) as u64) as usize;
        let old_position = primary_ranks.iter().position(|&rank| rank == needle_rank).unwrap();
        primary_ranks.swap(0, old_position);
        let pre_hay_count = needle_index - needle_rank;
        let reserved_handles = [
            allow_handle.as_str(),
            ask_handle.as_str(),
            unref_handle.as_str(),
            empty_mid_handle.as_str(),
            cluster_handle.as_str(),
            base_insert_handle.as_str(),
        ];
        let near_misses: Vec<String> = identifier_swarm
            .identifiers
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                *idx != identifier_swarm.target_index && !reserved_handles.contains(&s.as_str())
            })
            .map(|(_, s)| s.clone())
            .collect();
        let mut haystack_rows = Vec::with_capacity(extra_haystack_count);
        for h_idx in 0..extra_haystack_count {
            let is_pre = h_idx < pre_hay_count;
            let h_key = match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => {
                    if is_pre {
                        PrimaryKeyValue::Single(1_000 + h_idx as i64)
                    } else {
                        PrimaryKeyValue::Single(pk_base + 100 + h_idx as i64)
                    }
                }
                PkStorageKind::SwarmUuidSlug => {
                    let band_char = if is_pre { slug_pre_char } else { slug_post_char };
                    PrimaryKeyValue::TextSlug(format!("{id_pfx}-{band_char}{:03}", h_idx + 1))
                }
                PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                    k1: if is_pre {
                        k1_pre_hay.clone()
                    } else {
                        k1_post_hay.clone()
                    },
                    k2: (h_idx + 1) as i64,
                },
            };
            let h_handle = if h_idx < near_misses.len() {
                near_misses[h_idx].clone()
            } else if let Some(first_miss) = near_misses.first() {
                format!("{first_miss}-H{:04}", h_idx + 1)
            } else {
                format!("{}-{tag_num}-HAY{:04}", pack.slug_prefix, h_idx + 1)
            };
            haystack_rows.push(SeededPrimaryRow {
                key: h_key,
                handle: h_handle,
                group_val: if h_idx % 2 == 0 {
                    group_alpha.clone()
                } else {
                    group_beta.clone()
                },
                metric_val: 12 + (((h_idx as i64) * 7 + jitter) % 24),
                rate_val: 5 + (((h_idx as i64) * 3) % 15),
                order_rank: 50 + h_idx as i64,
                check_val: check_ok.clone(),
                offset_real: Some(0.25),
                drift_real: 0.5 + ((h_idx % 4) as f64) * 0.25,
                stamp_val: Some(s1.clone()),
            });
        }

        // Having threshold: Row 0 (`140 + 2*jitter`) >= threshold (`115 + 2*jitter`),
        // A shared handle qualifies on its aggregate while each individual candidate remains below the threshold.
        // Rows 1, 2, 3 (`45 + jitter`, `25 + jitter`, `35 + jitter`) individually < threshold.
        let having_threshold = 115 + 2 * jitter;
        let mut primary_rows = vec![
            SeededPrimaryRow {
                key: make_key(primary_ranks[0]),
                handle: allow_handle,
                group_val: group_alpha.clone(),
                metric_val: 140 + 2 * jitter,
                rate_val: 15 + (jitter % 9),
                order_rank: 30,
                check_val: check_ok.clone(),
                offset_real: Some(1.25),
                drift_real: -0.5,
                stamp_val: Some(s1),
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[1]),
                handle: ask_handle,
                group_val: group_beta.clone(),
                metric_val: 45 + jitter,
                rate_val: 25 + (jitter % 7),
                order_rank: 10,
                check_val: check_hold,
                offset_real: Some(-0.25),
                drift_real: -1.25,
                stamp_val: Some(s2),
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[2]),
                handle: unref_handle,
                group_val: group_alpha.clone(),
                metric_val: 25 + jitter,
                rate_val: 40 + (jitter % 5),
                order_rank: 20,
                check_val: check_ok.clone(),
                offset_real: None,
                drift_real: -3.75,
                stamp_val: None,
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[3]),
                handle: empty_mid_handle,
                group_val: group_beta.clone(),
                metric_val: 35 + jitter,
                rate_val: 12 + (jitter % 6),
                order_rank: 40,
                check_val: check_ok.clone(),
                offset_real: None,
                drift_real: 2.25,
                stamp_val: Some(s3),
            },
        ];
        for (idx, &rank) in primary_ranks.iter().enumerate().skip(4) {
            let slot = idx - 4;
            let candidate = k >= 2 && slot < k;
            let group_val = match slot {
                0 => group_alpha.clone(),
                1 => group_beta.clone(),
                _ => format!("{clean_owner}_{}", ["central", "coastal", "upland", "valley"][slot % 4]),
            };
            primary_rows.push(SeededPrimaryRow {
                key: make_key(rank),
                handle: if candidate { cluster_handle.clone() } else { format!("{}-F{}", pack.slug_prefix, idx) },
                group_val,
                metric_val: if candidate { 60 + 5 * slot as i64 + jitter } else { 12 + slot as i64 },
                rate_val: 18 + slot as i64 + jitter % 8,
                order_rank: 15 + 10 * slot as i64,
                check_val: check_ok.clone(),
                offset_real: Some(slot as f64 / 2.0),
                drift_real: 0.75 * (slot + 1) as f64,
                stamp_val: Some(if slot % 2 == 0 { s4.clone() } else { s5.clone() }),
            });
        }
        let drift_targets: Vec<_> = (0..primary_rows.len())
            .filter(|i| *i < 2 || *i >= 4)
            .map(PrimaryEntityId)
            .collect();

        let layout = SeededRowLayout {
            mid_ranks: MidLedgerId::ALL.into_iter().zip(shuffled_ranks::<6>(spec.seed, 0x4d49_4453)).collect(),
            child_ranks: shuffled_ranks(spec.seed, 0x4348_4944),
            drift_role: drift_targets[(mix64(spec.seed, 0x4452_4946) as usize) % drift_targets.len()],
            drift_excess: 1 + (mix64(spec.seed, 0x4558_4353) % 9) as i64,
        };
        let domain_idx = spec.domain_index as i64;
        let mut world = Self {
            spec,
            domain_slug: pack.domain_slug.to_string(),
            domain_concept: pack.domain_concept.to_string(),
            primary_metric_concept: pack.primary_metric_concept.to_string(),
            child_metric_concept: pack.child_metric_concept.to_string(),
            primary_table,
            pk,
            handle_col,
            group_col,
            metric_col,
            rate_col,
            quoted_extras,
            nullable_real_cols,
            primary_facet_cols,
            primary_decoy_cols: decoy_cols,
            catalog,
            distractors,
            primary_rows: primary_rows.into_iter().enumerate().map(|(idx, row)| (PrimaryEntityId(idx), row)).collect(),
            identifier_swarm,
            haystack_rows,
            group_alpha,
            group_beta,
            dormant_group,
            cluster_handle,
            having_threshold,
            missing_key,
            base_insert_key,
            base_insert_handle,
            layout,
            mid_base_id: 200 + 10 * domain_idx,
            leaf_base_id: 300 + 10 * domain_idx,
            child_base_id: 100 + 10 * domain_idx,
            backfill_stamp,
        };
        world.catalog.tables = world.lower_tables();
        world
    }

    pub fn child_schema(&self) -> Option<&ChildTableSchema> { self.catalog.graph.child() }
    pub fn star_schema(&self) -> Option<&StarChainSchema> { self.catalog.graph.star() }
    pub fn junction(&self) -> Option<&JunctionSchema> { self.catalog.graph.junction() }
    pub fn audit(&self) -> Option<&AuditTrailSchema> { self.catalog.graph.audit() }
    pub fn summary_view(&self) -> Option<&ViewBlueprint> { self.catalog.views.first() }

    /// Ordered list of all user table names in DDL creation order.
    #[must_use]
    pub fn all_table_names(&self) -> Vec<String> {
        self.catalog.tables.iter().map(|t| &t.name)
            .chain(self.catalog.views.iter().map(|v| &v.name)).cloned().collect()
    }

    /// All decoy sentinel column names present across the world's tables.
    #[must_use]
    pub fn decoy_columns(&self) -> &[String] {
        &self.primary_decoy_cols
    }

    /// Generate `CREATE TABLE` DDL statements for the world.
    #[must_use]
    pub fn ddl_sql(&self) -> String {
        self.catalog.tables.iter().map(|t| t.definition.as_str())
            .chain(self.catalog.views.iter().map(|v| v.definition.as_str()))
            .collect()
    }

    fn lower_tables(&self) -> Vec<TableBlueprint> {
        let mut tables = Vec::new();
        let sentinel = self.spec.partition.decoy_sentinel();
        let mut ddl = String::new();

        // 1. Primary table
        ddl.push_str(&format!("CREATE TABLE {} (", qi(&self.primary_table)));
        match &self.pk {
            PrimaryKeyColumns::Single { col } => {
                ddl.push_str(&format!("{} INTEGER PRIMARY KEY", qi(col)));
            }
            PrimaryKeyColumns::TextSlug { col } => {
                ddl.push_str(&format!("{} TEXT PRIMARY KEY NOT NULL", qi(col)));
            }
            PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } => {
                ddl.push_str(&format!(
                    "{} TEXT NOT NULL, {} INTEGER NOT NULL",
                    qi(k1_col),
                    qi(k2_col)
                ));
            }
        }
        ddl.push_str(&format!(
            ", {} TEXT NOT NULL, {} TEXT NOT NULL, {} INTEGER NOT NULL CHECK ({} > 0), {} INTEGER NOT NULL CHECK ({} >= 0)",
            qi(&self.handle_col),
            qi(&self.group_col),
            qi(&self.metric_col),
            qi(&self.metric_col),
            qi(&self.rate_col),
            qi(&self.rate_col),
        ));
        if let Some(q) = &self.quoted_extras {
            ddl.push_str(&format!(
                ", {} INTEGER NOT NULL, {} TEXT NOT NULL",
                qi(&q.order_kw_col),
                qi(&q.check_kw_col),
            ));
        }
        if let Some(r) = &self.nullable_real_cols {
            ddl.push_str(&format!(
                ", {} REAL NULL, {} REAL NOT NULL, {} TEXT NULL",
                qi(&r.offset_col),
                qi(&r.drift_col),
                qi(&r.stamp_col),
            ));
        }
        if let Some(audit) = self.audit() {
            ddl.push_str(&format!(", {} INTEGER", qi(&audit.archived_at_col)));
        }
        append_facets_and_decoys(&mut ddl, &self.primary_facet_cols, &self.primary_decoy_cols, sentinel);
        if let PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } = &self.pk {
            ddl.push_str(&format!(
                ", PRIMARY KEY ({}, {})) WITHOUT ROWID;\n",
                qi(k1_col),
                qi(k2_col)
            ));
        } else {
            ddl.push_str(");\n");
        }

        let mut columns: Vec<_> = self.pk.names().into_iter().map(str::to_owned).collect();
        columns.extend([self.handle_col.clone(), self.group_col.clone(), self.metric_col.clone(), self.rate_col.clone()]);
        if let Some(q) = &self.quoted_extras { columns.extend([q.order_kw_col.clone(), q.check_kw_col.clone()]); }
        if let Some(r) = &self.nullable_real_cols { columns.extend([r.offset_col.clone(), r.drift_col.clone(), r.stamp_col.clone()]); }
        if let Some(a) = self.audit() { columns.push(a.archived_at_col.clone()); }
        columns.extend_from_slice(&self.primary_facet_cols);
        columns.extend_from_slice(&self.primary_decoy_cols);
        tables.push(TableBlueprint::new(&self.primary_table, columns, std::mem::take(&mut ddl)));

        // 2. Two-table child schema
        if let Some(child) = self.child_schema() {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&child.table_name),
                qi(&child.pk_col)
            ));
            append_fk_columns_def(&mut ddl, &child.fk_cols);
            ddl.push_str(&format!(
                ", {} INTEGER NOT NULL CHECK ({} >= 0), {} TEXT NOT NULL",
                qi(&child.counted_col),
                qi(&child.counted_col),
                qi(&child.note_col),
            ));
            append_facets_and_decoys(&mut ddl, &child.facet_cols, &child.decoy_cols, sentinel);
            append_fk_constraint(&mut ddl, &child.fk_cols, &self.primary_table);
            ddl.push_str(");\n");
            let mut columns = vec![child.pk_col.clone()];
            columns.extend(child.fk_cols.names().into_iter().map(str::to_owned));
            columns.extend([child.counted_col.clone(), child.note_col.clone()]);
            columns.extend_from_slice(&child.facet_cols);
            columns.extend_from_slice(&child.decoy_cols);
            tables.push(TableBlueprint::new(&child.table_name, columns, std::mem::take(&mut ddl)));
        }

        // 3. Three-table star/chain schema
        if let Some(star) = self.star_schema() {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&star.mid_table),
                qi(&star.mid_pk_col)
            ));
            append_fk_columns_def(&mut ddl, &star.mid_fk_cols);
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} TEXT NOT NULL",
                qi(&star.mid_status_col),
                qi(&star.mid_stamp_col),
            ));
            append_facets_and_decoys(&mut ddl, &star.mid_facet_cols, &star.mid_decoy_cols, sentinel);
            append_fk_constraint(&mut ddl, &star.mid_fk_cols, &self.primary_table);
            ddl.push_str(");\n");
            let mut columns = vec![star.mid_pk_col.clone()];
            columns.extend(star.mid_fk_cols.names().into_iter().map(str::to_owned));
            columns.extend([star.mid_status_col.clone(), star.mid_stamp_col.clone()]);
            columns.extend_from_slice(&star.mid_facet_cols);
            columns.extend_from_slice(&star.mid_decoy_cols);
            tables.push(TableBlueprint::new(&star.mid_table, columns, std::mem::take(&mut ddl)));

            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY, {} INTEGER NOT NULL, {} TEXT NOT NULL, {} INTEGER NOT NULL CHECK ({} > 0), {} INTEGER NOT NULL CHECK ({} >= 0)",
                qi(&star.leaf_table),
                qi(&star.leaf_pk_col),
                qi(&star.leaf_mid_fk_col),
                qi(&star.leaf_item_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_unit_col),
                qi(&star.leaf_unit_col),
            ));
            append_facets_and_decoys(&mut ddl, &star.leaf_facet_cols, &star.leaf_decoy_cols, sentinel);
            ddl.push_str(&format!(
                ", FOREIGN KEY ({}) REFERENCES {} ({}) ON DELETE RESTRICT);\n",
                qi(&star.leaf_mid_fk_col),
                qi(&star.mid_table),
                qi(&star.mid_pk_col),
            ));
            let mut columns = vec![star.leaf_pk_col.clone(), star.leaf_mid_fk_col.clone(),
                star.leaf_item_col.clone(), star.leaf_qty_col.clone(), star.leaf_unit_col.clone()];
            columns.extend_from_slice(&star.leaf_facet_cols);
            columns.extend_from_slice(&star.leaf_decoy_cols);
            tables.push(TableBlueprint::new(&star.leaf_table, columns, std::mem::take(&mut ddl)));
        }

        self.catalog.graph.lower_extra_tables(self, &mut tables);

        // 4. Distractor tables
        for d in &self.distractors {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&d.table_name),
                qi(&d.pk_col)
            ));
            append_facets_and_decoys(&mut ddl, &d.facet_cols, &d.decoy_cols, sentinel);
            ddl.push_str(");\n");
            let mut columns = vec![d.pk_col.clone()];
            columns.extend_from_slice(&d.facet_cols);
            columns.extend_from_slice(&d.decoy_cols);
            tables.push(TableBlueprint::new(&d.table_name, columns, std::mem::take(&mut ddl)));
        }

        tables
    }

    /// Generate deterministic edge-case `INSERT` statements for the world.
    #[must_use]
    pub fn seed_sql(&self) -> String {
        let mut sql = String::new();
        let mut p_cols: Vec<String> = self.pk.names().into_iter().map(qi).collect();
        p_cols.extend([
            qi(&self.handle_col),
            qi(&self.group_col),
            qi(&self.metric_col),
            qi(&self.rate_col),
        ]);
        if let Some(q) = &self.quoted_extras {
            p_cols.push(qi(&q.order_kw_col));
            p_cols.push(qi(&q.check_kw_col));
        }
        if let Some(r) = &self.nullable_real_cols {
            p_cols.push(qi(&r.offset_col));
            p_cols.push(qi(&r.drift_col));
            p_cols.push(qi(&r.stamp_col));
        }
        let col_list = p_cols.join(", ");

        // A text PK does not control SQLite rowid order. Insert the same physical
        // sequence for all storage kinds so a table scan respects NeedleDepth.
        let mut ordered_primary_rows: Vec<_> = self.primary_rows.values().chain(&self.haystack_rows).collect();
        ordered_primary_rows.sort_by(|a, b| a.key.cmp(&b.key));
        for chunk in ordered_primary_rows.chunks(64) {
            let tuples: Vec<String> = chunk
                .iter()
                .map(|row| {
                    let mut vals = key_sql_literals(&row.key);
                    vals.push(sql_str(&row.handle));
                    vals.push(sql_str(&row.group_val));
                    vals.push(row.metric_val.to_string());
                    vals.push(row.rate_val.to_string());
                    if self.quoted_extras.is_some() {
                        vals.push(row.order_rank.to_string());
                        vals.push(sql_str(&row.check_val));
                    }
                    if self.nullable_real_cols.is_some() {
                        vals.push(
                            row.offset_real
                                .map_or_else(|| "NULL".to_string(), format_real_sql),
                        );
                        vals.push(format_real_sql(row.drift_real));
                        vals.push(
                            row.stamp_val
                                .as_deref()
                                .map_or_else(|| "NULL".to_string(), sql_str),
                        );
                    }
                    format!("({})", vals.join(", "))
                })
                .collect();
            sql.push_str(&format!(
                "INSERT INTO {} ({col_list}) VALUES {};\n",
                qi(&self.primary_table),
                tuples.join(", ")
            ));
        }

        if let Some(child) = self.child_schema() {
            let mut c_cols = vec![qi(&child.pk_col)];
            c_cols.extend(child.fk_cols.names().into_iter().map(qi));
            c_cols.push(qi(&child.counted_col));
            c_cols.push(qi(&child.note_col));
            let c_col_list = c_cols.join(", ");

            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let clean_owner = pack
                .owner_prefix
                .trim_start_matches("cal_")
                .trim_start_matches("eval_");
            let note_prefix = match self.spec.partition {
                WorldPartition::CalibrationTrain => format!("{clean_owner}_log"),
                WorldPartition::HeldOutEval => format!("{clean_owner}_audit"),
            };
            let parents = [PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_BETA, self.drift_parent_role()];
            let mut counts = [
                (self.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].metric_val - 2).max(1),
                self.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].metric_val,
                self.primary_rows[&PrimaryEntityId::BASELINE_BETA].metric_val,
                self.drift_counted_value(),
            ];
            if self.summary_view().is_some() {
                // Exactly one sampled owner disagrees with its underlying ledger.
                // A zero-count reading keeps both SUM and MAX repairs equivalent.
                counts[0] = 0;
                for index in [1, 2] {
                    if parents[index] == self.drift_parent_role() {
                        counts[index] = 0;
                    }
                }
            }
            let mut child_roles = [0, 1, 2, 3];
            let ranks = self.layout.child_ranks;
            child_roles.sort_by_key(|&role| ranks[role]);
            for role in child_roles {
                let rank = ranks[role];
                let cid = self.child_base_id + 1 + rank as i64;
                let parent_key = &self.primary_rows[&parents[role]].key;
                let counted = counts[role];
                let note = format!("{note_prefix}_{}", ["a", "b", "c", "d"][rank]);
                let mut vals = vec![cid.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(counted.to_string());
                vals.push(sql_str(&note));
                sql.push_str(&format!(
                    "INSERT INTO {} ({c_col_list}) VALUES ({});\n",
                    qi(&child.table_name),
                    vals.join(", ")
                ));
            }
        }

        if let Some(star) = self.star_schema() {
            let mut m_cols = vec![qi(&star.mid_pk_col)];
            m_cols.extend(star.mid_fk_cols.names().into_iter().map(qi));
            m_cols.push(qi(&star.mid_status_col));
            m_cols.push(qi(&star.mid_stamp_col));
            let m_col_list = m_cols.join(", ");
            let dates = self.mid_dates();
            // Each clue alone also matches a credible alternative: a referenced
            // void ledger and an empty open ledger. The owner of the actual target
            // has no other ledger, so the next room can retire that owner.
            let mut ids = MidLedgerId::ALL;
            ids.sort_by_key(|&id| self.mid_id(id));
            for id in ids {
                let mid_id = self.mid_id(id);
                let (parent,status,_) = id.initial();
                let parent_key = &self.primary_rows[&parent].key;
                let status = match status {
                    MidStatus::Open => &star.mid_open_val, MidStatus::Settled => &star.mid_settled_val, MidStatus::Voided => &star.mid_void_val,
                };
                let dt = dates[self.layout.mid_ranks[&id]];
                let mut vals = vec![mid_id.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(sql_str(status));
                vals.push(sql_str(dt));
                sql.push_str(&format!(
                    "INSERT INTO {} ({m_col_list}) VALUES ({});\n",
                    qi(&star.mid_table),
                    vals.join(", ")
                ));
            }

            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let (item_a, item_b, item_c) = match self.spec.partition {
                WorldPartition::CalibrationTrain => (
                    format!("{}-LOT-01", pack.slug_prefix),
                    format!("{}-LOT-02", pack.slug_prefix),
                    format!("{}-LOT-03", pack.slug_prefix),
                ),
                WorldPartition::HeldOutEval => (
                    format!("{}-PART-10", pack.slug_prefix),
                    format!("{}-PART-20", pack.slug_prefix),
                    format!("{}-PART-30", pack.slug_prefix),
                ),
            };
            let l_col_list = [
                qi(&star.leaf_pk_col),
                qi(&star.leaf_mid_fk_col),
                qi(&star.leaf_item_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_unit_col),
            ]
            .join(", ");
            let leaf_rows = [
                (self.leaf_base_id + 1, self.mid_id(MidLedgerId::AlphaOperating), item_a.as_str(), 3, 500),
                (self.leaf_base_id + 2, self.mid_id(MidLedgerId::AlphaOperating), item_b.as_str(), 1, 250),
                (self.leaf_base_id + 3, self.mid_id(MidLedgerId::AlphaSettled), item_a.as_str(), 2, 500),
                (self.leaf_base_id + 4, self.mid_id(MidLedgerId::BetaOperating), item_b.as_str(), 4, 180),
                (self.leaf_base_id + 5, self.mid_id(MidLedgerId::BetaOperating), item_c.as_str(), 1, 300),
                (self.leaf_base_id + 6, self.mid_id(MidLedgerId::BetaVoided), item_c.as_str(), 2, 300),
            ];
            for (lid, mid_fk, item, qty, unit) in leaf_rows {
                sql.push_str(&format!(
                    "INSERT INTO {} ({l_col_list}) VALUES ({lid}, {mid_fk}, {}, {qty}, {unit});\n",
                    qi(&star.leaf_table),
                    sql_str(item),
                ));
            }
        }

        for (idx, d) in self.distractors.iter().enumerate() {
            let table_seed = mix64(self.spec.seed, 0xd150 + idx as u64);
            let count = 3 + table_seed % 3;
            let mut columns = vec![qi(&d.pk_col)];
            columns.extend(d.facet_cols.iter().map(|name| qi(name)));
            let tuples: Vec<_> = (0..count).map(|row| {
                let pk = 101 + table_seed % 893 + 7 * row;
                let mut values = vec![pk.to_string()];
                for col in 1..columns.len() {
                    let field = mix64(table_seed, col as u64);
                    values.push((1 + field % 80 + row * (1 + field % 7)).to_string());
                }
                format!("({})", values.join(", "))
            }).collect();
            sql.push_str(&format!("INSERT INTO {} ({}) VALUES {};\n",
                qi(&d.table_name), columns.join(", "), tuples.join(", ")));
        }

        self.catalog.graph.seed_extras(self, &mut sql);
        sql
    }

    /// Candidate order in the diagnostic SELECT ordered by the complete primary key.
    #[must_use]
    pub fn sorted_candidate_ids(&self) -> Vec<PrimaryEntityId> {
        let mut slots: Vec<_> = self.primary_rows.iter().filter(|(_, row)| row.handle == self.cluster_handle).map(|(&id, _)| id).collect();
        slots.sort_by_key(|&slot| &self.primary_rows[&slot].key);
        slots
    }

    pub(crate) fn alternative_id(&self, chosen: PrimaryEntityId) -> PrimaryEntityId {
        let candidates = self.sorted_candidate_ids();
        if candidates.contains(&chosen) {
            if let Some(other) = candidates.into_iter().find(|&id| id != chosen) {
                return other;
            }
        }
        if chosen == PrimaryEntityId::BASELINE_ALPHA {
            PrimaryEntityId::BASELINE_BETA
        } else {
            PrimaryEntityId::BASELINE_ALPHA
        }
    }

    fn mid_dates(&self) -> [&'static str; 6] {
        match self.spec.partition {
            WorldPartition::CalibrationTrain => ["2026-04-01", "2026-04-05", "2026-04-10", "2026-04-14", "2026-04-18", "2026-04-22"],
            WorldPartition::HeldOutEval => ["2026-02-01", "2026-02-06", "2026-02-11", "2026-02-16", "2026-02-21", "2026-02-26"],
        }
    }

    pub fn mid_id(&self, role: MidLedgerId) -> i64 {
        self.mid_base_id + 1 + self.layout.mid_ranks[&role] as i64
    }

    pub(crate) fn mid_referenced_id(&self) -> i64 {
        self.mid_id(MidLedgerId::AlphaOperating)
    }

    pub(crate) fn mid_empty_open_id(&self) -> i64 {
        self.mid_id(MidLedgerId::AlphaReserve)
    }

    #[must_use]
    pub fn mid_void_id(&self) -> i64 {
        self.mid_id(MidLedgerId::OwnerCleanup)
    }

    #[must_use]
    pub fn drift_parent_role(&self) -> PrimaryEntityId {
        self.layout.drift_role
    }

    #[must_use]
    pub fn drift_counted_value(&self) -> i64 {
        self.primary_rows[&self.drift_parent_role()].metric_val
            + self.layout.drift_excess
    }

    /// Complete SQLite setup script (`PRAGMA foreign_keys = ON;` + DDL + seed rows).
    #[must_use]
    pub fn setup_sql(&self) -> String {
        format!("PRAGMA foreign_keys = ON;\n{}{}", self.ddl_sql(), self.seed_sql())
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

    /// Open an undiscovered `LiveSqlSessionDriver` on this world with optional `additional_dml`.
    pub fn open_session_driver(
        &self,
        read_only: bool,
        yolo: bool,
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
        let mut driver = LiveSqlSessionDriver::from_setup_sql(&setup, DEFAULT_DRIVER_MAX_WRITE_ROWS)
            .context("open LiveSqlSessionDriver on ProceduralSqlWorld")?
            .with_yolo(yolo);
        driver.set_read_only(read_only)?;
        Ok(driver)
    }

    /// Extract every lowercased table name, column name, and string literal/slug for
    /// strict partition disjointness verification (`CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite`).
    #[must_use]
    pub fn identifier_inventory(&self) -> WorldIdentifierInventory {
        let mut inv = WorldIdentifierInventory::default();
        for t in self.all_table_names() {
            inv.tables_lower.insert(t.to_ascii_lowercase());
        }
        for table in &self.catalog.tables {
            inv.columns_lower.extend(table.columns.iter().map(|name| name.to_ascii_lowercase()));
        }
        for view in &self.catalog.views {
            inv.columns_lower.insert(view.aggregate_col.to_ascii_lowercase());
        }
        self.catalog.graph.add_literals(&mut inv.slugs_lower);
        if let Some(q) = &self.quoted_extras {
            inv.slugs_lower.extend([&q.check_passed_val, &q.check_pending_val, &q.check_reverified_val].into_iter().map(|s| s.to_ascii_lowercase()));
        }
        if self.child_schema().is_some() {
            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let clean_owner = pack
                .owner_prefix
                .trim_start_matches("cal_")
                .trim_start_matches("eval_");
            let note_prefix = match self.spec.partition {
                WorldPartition::CalibrationTrain => format!("{clean_owner}_log"),
                WorldPartition::HeldOutEval => format!("{clean_owner}_audit"),
            };
            for suffix in ["a", "b", "c", "d"] {
                inv.slugs_lower
                    .insert(format!("{note_prefix}_{suffix}").to_ascii_lowercase());
            }
        }
        if let Some(st) = self.star_schema() {
            inv.slugs_lower.extend(self.mid_dates().into_iter().map(str::to_owned));
            for s in [&st.mid_open_val, &st.mid_settled_val, &st.mid_void_val] {
                inv.slugs_lower.insert(s.to_ascii_lowercase());
            }
            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let items = match self.spec.partition {
                WorldPartition::CalibrationTrain => ["LOT-01", "LOT-02", "LOT-03", "LOT-ADD"],
                WorldPartition::HeldOutEval => ["PART-10", "PART-20", "PART-30", "PART-ADD"],
            };
            for item_sfx in items {
                inv.slugs_lower
                    .insert(format!("{}-{item_sfx}", pack.slug_prefix).to_ascii_lowercase());
            }
        }
        for row in self.primary_rows.values().chain(&self.haystack_rows) {
            match &row.key {
                PrimaryKeyValue::Composite { k1, .. } => {
                    inv.slugs_lower.insert(k1.to_ascii_lowercase());
                }
                PrimaryKeyValue::TextSlug(s) => {
                    inv.slugs_lower.insert(s.to_ascii_lowercase());
                }
                PrimaryKeyValue::Single(_) => {}
            }
            inv.slugs_lower.insert(row.handle.to_ascii_lowercase());
            inv.slugs_lower.insert(row.group_val.to_ascii_lowercase());
            inv.slugs_lower.insert(row.check_val.to_ascii_lowercase());
            if let Some(st) = &row.stamp_val {
                inv.slugs_lower.insert(st.to_ascii_lowercase());
            }
        }
        for s in &self.identifier_swarm.identifiers {
            inv.slugs_lower.insert(s.to_ascii_lowercase());
        }
        for key in [&self.missing_key, &self.base_insert_key] {
            match key {
                PrimaryKeyValue::Composite { k1, .. } => {
                    inv.slugs_lower.insert(k1.to_ascii_lowercase());
                }
                PrimaryKeyValue::TextSlug(s) => {
                    inv.slugs_lower.insert(s.to_ascii_lowercase());
                }
                PrimaryKeyValue::Single(_) => {}
            }
        }
        inv.slugs_lower.insert(self.dormant_group.to_ascii_lowercase());
        inv.slugs_lower.insert(self.base_insert_handle.to_ascii_lowercase());
        inv.slugs_lower.insert(self.backfill_stamp.to_ascii_lowercase());
        inv
    }
}

fn append_facets_and_decoys(
    ddl: &mut String,
    facets: &[String],
    decoys: &[String],
    sentinel: i64,
) {
    for f in facets {
        ddl.push_str(&format!(", {} INTEGER NOT NULL DEFAULT 0", qi(f)));
    }
    for d in decoys {
        ddl.push_str(&format!(", {} INTEGER NOT NULL DEFAULT {sentinel}", qi(d)));
    }
}

fn append_fk_columns_def(ddl: &mut String, fk: &PrimaryKeyColumns) {
    match fk {
        PrimaryKeyColumns::Single { col } => {
            ddl.push_str(&format!(", {} INTEGER NOT NULL", qi(col)));
        }
        PrimaryKeyColumns::TextSlug { col } => {
            ddl.push_str(&format!(", {} TEXT NOT NULL", qi(col)));
        }
        PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } => {
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} INTEGER NOT NULL",
                qi(k1_col),
                qi(k2_col)
            ));
        }
    }
}

fn append_fk_constraint(ddl: &mut String, fk: &PrimaryKeyColumns, parent_table: &str) {
    let cols: Vec<String> = fk.names().into_iter().map(qi).collect();
    let joined = cols.join(", ");
    ddl.push_str(&format!(
        ", FOREIGN KEY ({joined}) REFERENCES {} ({joined}) ON DELETE RESTRICT",
        qi(parent_table)
    ));
}

pub fn key_sql_literals(key: &PrimaryKeyValue) -> Vec<String> {
    match key {
        PrimaryKeyValue::Single(id) => vec![id.to_string()],
        PrimaryKeyValue::TextSlug(s) => vec![sql_str(s)],
        PrimaryKeyValue::Composite { k1, k2 } => vec![sql_str(k1), k2.to_string()],
    }
}
