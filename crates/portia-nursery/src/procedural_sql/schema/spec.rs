//! Configuration specs, key storage kinds, quoting regimes, and relational topologies.

use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::{PrimaryKeyIsomorphism, RogueliteDimension, RogueliteStressVector};
use super::super::lexicon::{domain_count, domain_pack, WorldPartition};
use super::super::roguelite_deck::{FloorRelic, NurseryAct, SchemaArchetype, XHardFlavor};
use super::{qi, sql_ident, sql_str};

pub const MIN_PROCEDURAL_TABLES: usize = 1;
pub const MAX_PROCEDURAL_TABLES: usize = 30;
pub const MIN_PROCEDURAL_COLUMNS: usize = 5;
pub const MAX_PROCEDURAL_COLUMNS: usize = 100;
pub const MAX_PROCEDURAL_DECOYS: usize = 25;
pub const MAX_PROCEDURAL_HAYSTACK_ROWS: usize = 1_000;
pub const DEFAULT_DRIVER_MAX_WRITE_ROWS: usize = 100;

/// Seed-slot identifier for focal rows in [`super::ProceduralSqlWorld::primary_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrimaryEntityId(pub usize);

impl PrimaryEntityId {
    pub const BASELINE_ALPHA: Self = Self(0);
    pub const BASELINE_BETA: Self = Self(1);
    pub const UNREFERENCED_TARGET: Self = Self(2);
    pub const LEDGER_OWNER: Self = Self(3);
}

/// Seed-slot identifier for initial `mid_table` rows in `ThreeTableHierarchy` worlds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MidLedgerId {
    AlphaOperating,
    AlphaSettled,
    BetaOperating,
    OwnerCleanup,
    BetaVoided,
    AlphaReserve,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MidStatus {
    Open,
    Settled,
    Voided,
}

impl MidLedgerId {
    pub(crate) const ALL: [Self; 6] = [
        Self::AlphaOperating,
        Self::AlphaSettled,
        Self::BetaOperating,
        Self::OwnerCleanup,
        Self::BetaVoided,
        Self::AlphaReserve,
    ];

    pub(crate) const fn initial(self) -> (PrimaryEntityId, MidStatus, usize) {
        use MidStatus::*;
        match self {
            Self::AlphaOperating => (PrimaryEntityId::BASELINE_ALPHA, Open, 2),
            Self::AlphaSettled => (PrimaryEntityId::BASELINE_ALPHA, Settled, 1),
            Self::BetaOperating => (PrimaryEntityId::BASELINE_BETA, Open, 2),
            Self::OwnerCleanup => (PrimaryEntityId::LEDGER_OWNER, Voided, 0),
            Self::BetaVoided => (PrimaryEntityId::BASELINE_BETA, Voided, 1),
            Self::AlphaReserve => (PrimaryEntityId::BASELINE_ALPHA, Open, 0),
        }
    }
}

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

    /// Whether this topology seeds voided, inactive, or archived ("soft-deleted ghost") rows.
    #[must_use]
    pub const fn has_ghost_rows(self) -> bool {
        matches!(
            self,
            Self::ThreeTableHierarchy | Self::ManyToManyJunction | Self::SoftDeleteAndAuditTrail
        )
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
    } else if tables <= 2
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

pub(super) fn minimum_focal_rows(candidate_count: usize) -> usize {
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
        .with_act_and_archetype(self.act, self.schema_archetype)
        .with_topology(self.topology);
        out.floor_relics = relics;
        out
    }

    /// Replace this spec's [`QuotingStyle`] and re-normalize column/decoy bounds.
    #[must_use]
    pub fn with_quoting(self, quoting: QuotingStyle) -> Self {
        let relics = self.floor_relics;
        let mut out = Self::from_stress_vector(
            self.partition,
            self.domain_index,
            self.stress_vector,
            self.pk_storage,
            quoting,
            self.nullable_real,
            self.seed,
        )
        .with_act_and_archetype(self.act, self.schema_archetype)
        .with_topology(self.topology);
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

