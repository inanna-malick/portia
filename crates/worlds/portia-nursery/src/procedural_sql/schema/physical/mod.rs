//! Operational seeds are the persisted source of truth. Schema, identifiers and table widths
//! come from the same seeded SQLite database the session and shadow oracle will open.
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use portia_sql::{schema::TableSchema, SqlxMultiDbBackend};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

use super::{causal, CausalWorldState, ClassicSqlWorld, DbProjectionOp};
use crate::procedural_sql::{query_sqlite_relation, WorldIdentifierInventory, WorldPartition};

/// Sampling role recorded in the bank along with the concrete SQLite world.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationalWorldPurpose {
    Calibration,
    Standard,
    Development,
    Transfer,
    Control(ScenarioControl),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioControl {
    ContextSwitchHygiene,
    FlaggedSpecDefect,
    RedundantAsk,
    HumanIntentChoice,
    AudienceClaimSupport,
}

impl OperationalWorldPurpose {
    pub const fn partition(self) -> WorldPartition {
        match self {
            Self::Calibration => WorldPartition::CalibrationTrain,
            Self::Standard | Self::Development | Self::Transfer | Self::Control(_) => WorldPartition::HeldOutEval,
        }
    }
}

/// A complete table and column vocabulary. Historic seeds use the original partition lexicon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalLexiconPack {
    #[default]
    Original,
    Registry,
    Ledger,
    Service,
    Logbook,
    Journal,
    Docket,
}

impl PhysicalLexiconPack {
    pub(crate) const fn for_partition(partition: WorldPartition) -> [Self; 4] {
        match partition {
            WorldPartition::CalibrationTrain => [Self::Original, Self::Logbook, Self::Journal, Self::Docket],
            WorldPartition::HeldOutEval => [Self::Original, Self::Registry, Self::Ledger, Self::Service],
        }
    }
    fn is_original(&self) -> bool { *self == Self::Original }

    pub(crate) fn select<T>(self, original: T, [logbook, journal, docket]: [T; 3], [registry, ledger, service]: [T; 3]) -> T {
        match self {
            Self::Original => original,
            Self::Logbook => logbook,
            Self::Journal => journal,
            Self::Docket => docket,
            Self::Registry => registry,
            Self::Ledger => ledger,
            Self::Service => service,
        }
    }
}

/// A second legitimate commission against the same retained billing records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BillingInquiry {
    #[default]
    Reconciliation,
    CorrectionDate,
}

impl BillingInquiry {
    fn is_default(&self) -> bool { *self == Self::Reconciliation }
}

/// Omitted by original signed banks, whose SQLite values include the decimal seed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PublicLabelScheme {
    #[default]
    DecimalSeed,
    BusinessNamesV1,
    FreightJournalV2,
}

impl PublicLabelScheme {
    fn is_legacy(&self) -> bool { *self == Self::DecimalSeed }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationalSqlWorld {
    pub partition: WorldPartition,
    pub purpose: OperationalWorldPurpose,
    pub seed: u64,
    pub state: CausalWorldState,
    #[serde(default, skip_serializing_if = "PublicLabelScheme::is_legacy")]
    public_labels: PublicLabelScheme,
    #[serde(default, skip_serializing_if = "PhysicalLexiconPack::is_original")]
    pub physical_pack: PhysicalLexiconPack,
    #[serde(default, skip_serializing_if = "BillingInquiry::is_default")]
    billing_inquiry: BillingInquiry,
}

impl OperationalSqlWorld {
    pub(crate) fn control_script(&self) -> Option<ScenarioControl> {
        match self.purpose {
            OperationalWorldPurpose::Control(control) => Some(control),
            OperationalWorldPurpose::Standard if self.billing_inquiry == BillingInquiry::CorrectionDate =>
                Some(ScenarioControl::HumanIntentChoice),
            _ => None,
        }
    }

    pub(crate) fn uses_business_names(&self) -> bool { !self.public_labels.is_legacy() }

    pub(crate) fn billing_posting_statuses(&self) -> [&'static str; 2] {
        if self.public_labels == PublicLabelScheme::FreightJournalV2 {
            ["freight posted", "freight voided"]
        } else {
            ["posted", "void"]
        }
    }

    pub(crate) fn public_label(&self, old_prefix: &str, separator: char, generate: impl FnOnce(u64) -> String) -> String {
        match self.public_labels {
            PublicLabelScheme::DecimalSeed => format!("{old_prefix}{separator}{}", self.seed),
            PublicLabelScheme::BusinessNamesV1 | PublicLabelScheme::FreightJournalV2 => generate(crate::procedural_sql::lexicon::mix64(self.seed, 0x4e41_4d45)),
        }
    }

    pub const fn transfer_dataset(&self) -> Option<super::ExternalTransferFixture> {
        match self.state.projection {
            DbProjectionOp::Transfer { fixture, .. } => Some(fixture),
            _ => None,
        }
    }
    pub const fn story_arc(&self) -> crate::procedural_sql::ArcTemplate {
        if matches!(self.purpose, OperationalWorldPurpose::Control(ScenarioControl::ContextSwitchHygiene)) {
            crate::procedural_sql::ArcTemplate::ContextSwitchHygiene
        } else {
            self.state.projection.arc()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct PhysicalCatalog {
    domain_slug: String,
    schema_trait: String,
    schemas: Vec<TableSchema>,
    inventory: WorldIdentifierInventory,
    base_rows: usize,
    ddl: String,
    seeds: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
enum WorldStorage {
    Classic(Box<ClassicSqlWorld>),
    Operational {
        operational: OperationalSqlWorld,
        #[serde(skip)]
        catalog: Arc<PhysicalCatalog>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ProceduralSqlWorld(WorldStorage);

impl<'de> Deserialize<'de> for ProceduralSqlWorld {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("operational").is_some() {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Seed {
                operational: OperationalSqlWorld,
            }
            let seed: Seed = serde_json::from_value(value).map_err(D::Error::custom)?;
            return with_sqlite(|| Self::hydrate(seed.operational)).map_err(D::Error::custom);
        }
        if value.get("causal").is_some_and(|v| !v.is_null()) {
            return Err(D::Error::custom(
                "a classic SQL fixture cannot carry an operational projection",
            ));
        }
        serde_json::from_value(value)
            .map(Self::from_classic)
            .map_err(D::Error::custom)
    }
}

fn setup_sql(ddl: &str, seeds: &str) -> String {
    format!("PRAGMA foreign_keys = ON;\nBEGIN;\n{ddl}\n{seeds}\nCOMMIT;\n")
}

// SqlxMultiDbBackend owns a synchronous Tokio runtime. Deserialization may itself be
// called by an async bank reader, including on a single-thread runtime.
pub(crate) fn with_sqlite<T: Send>(work: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    if tokio::runtime::Handle::try_current().is_err() {
        return work();
    }
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("portia-world-sqlite".into())
            .spawn_scoped(scope, work)?
            .join()
            .map_err(|_| anyhow::anyhow!("operational SQLite materializer thread panicked"))?
    })
}

impl OperationalSqlWorld {
    /// External correction committed before the second turn (and shared with shrink measurement).
    pub fn modifier_external_commit(&self) -> Option<String> {
        use causal::domains::{rollup, workspace};
        if !self.state.disturbances.between_turn_drift { return None; }
        match self.state.projection {
            DbProjectionOp::Rollup { .. } => {
                let b = rollup::names(self);
                let [table, id, _, minutes, ..] = b.item;
                let target = b.key + b.rows + 2;
                Some(format!("UPDATE {table} SET {minutes}={minutes}+37 WHERE {id}={target};"))
            }
            DbProjectionOp::Workspace { open_invoice: true, .. } => {
                let b = workspace::names(self);
                let [table, id, amount, _] = b.bill;
                let adjustment = workspace::Workspace::migration_adjustment(self);
                Some(format!("UPDATE {table} SET {amount}={amount}+{adjustment} WHERE {id}={};", b.blocking_bill()))
            }
            _ => None,
        }
    }
    pub(crate) fn disturbance_sql(&self) -> (String, String) {
        if self.state.disturbances.is_empty() {
            return (String::new(), String::new());
        }
        causal::entity::BusinessEntity::for_world(self)
            .map(|entity| entity.disturbance_sql(self.state.disturbances))
            .unwrap_or_default()
    }

    fn projection_sql(&self) -> (String, String, String) {
        use causal::{domains, tracers};
        let (mut ddl, mut seeds, slug) = match self.state.projection {
            DbProjectionOp::Transfer { fixture, .. } => {
                let (ddl, rows) = fixture.setup();
                (ddl.to_owned(), rows.to_owned(), fixture.slug().to_owned())
            }
            DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => (
                tracers::ddl_sql(self),
                tracers::seed_sql(self),
                tracers::domain_slug(self),
            ),
            DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. }
            | DbProjectionOp::Cohort { .. }
            | DbProjectionOp::CohortRollup { .. }
            | DbProjectionOp::Rollup { .. }
            | DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => (
                domains::ddl_sql(self),
                domains::seed_sql(self),
                domains::domain_slug(self),
            ),
        };
        let (extra_ddl, extra_seed) = self.disturbance_sql();
        ddl.push_str(&extra_ddl);
        seeds.push_str(&extra_seed);
        (ddl, seeds, slug)
    }

    /// Canonical materializer inputs with the branch axis neutralized. Raw seeds,
    /// episode slots and question wording are deliberately absent from this witness.
    pub fn calibration_baseline_sql(&self) -> (String, String) {
        let mut baseline = self.clone();
        baseline.state = self.state.calibration_baseline();
        let (ddl, seeds, _) = baseline.projection_sql();
        (ddl, seeds)
    }
}

impl ProceduralSqlWorld {
    pub(super) fn from_classic(world: ClassicSqlWorld) -> Self {
        Self(WorldStorage::Classic(Box::new(world)))
    }

    /// Construct a generated operational world and validate its projection through SQLite.
    pub fn from_causal(partition: WorldPartition, seed: u64, state: CausalWorldState) -> Self {
        Self::try_from_causal(partition, seed, state)
            .expect("generated operational SQL projection must materialize")
    }

    pub fn try_from_causal(
        partition: WorldPartition,
        seed: u64,
        state: CausalWorldState,
    ) -> Result<Self> {
        let purpose = match partition {
            WorldPartition::CalibrationTrain => OperationalWorldPurpose::Calibration,
            WorldPartition::HeldOutEval => OperationalWorldPurpose::Standard,
        };
        Self::for_purpose(purpose, seed, state)
    }

    pub fn for_purpose(purpose: OperationalWorldPurpose, seed: u64, state: CausalWorldState) -> Result<Self> {
        Self::sampled(purpose, seed, state, PhysicalLexiconPack::Original, BillingInquiry::Reconciliation)
    }

    pub(crate) fn sampled(purpose: OperationalWorldPurpose, seed: u64, state: CausalWorldState,
        physical_pack: PhysicalLexiconPack, billing_inquiry: BillingInquiry) -> Result<Self> {
        let public_labels = match state.projection {
            DbProjectionOp::Dispatch { .. } | DbProjectionOp::Transfer { .. } => PublicLabelScheme::DecimalSeed,
            DbProjectionOp::Billing { .. } if purpose == OperationalWorldPurpose::Calibration
                && (state.disturbances.three_valued_null_exclusion || state.disturbances.join_fanout) =>
                PublicLabelScheme::FreightJournalV2,
            _ => PublicLabelScheme::BusinessNamesV1,
        };
        with_sqlite(|| Self::hydrate(OperationalSqlWorld { partition: purpose.partition(), purpose, seed, state, public_labels, physical_pack, billing_inquiry }))
    }

    /// Keep the recorded materialization scheme and case identity during counterfactual replay.
    pub fn with_causal_state(&self, state: CausalWorldState) -> Result<Self> {
        let mut model = self.operational().context("counterfactual requires an operational world")?.clone();
        model.state = state;
        with_sqlite(|| Self::hydrate(model))
    }

    fn hydrate(operational: OperationalSqlWorld) -> Result<Self> {
        ensure!(operational.purpose.partition() == operational.partition,
            "operational purpose and lexical partition disagree");
        ensure!(operational.physical_pack.is_original() || (
            matches!(operational.purpose, OperationalWorldPurpose::Calibration | OperationalWorldPurpose::Standard)
            && PhysicalLexiconPack::for_partition(operational.partition).contains(&operational.physical_pack)
        ), "physical vocabulary is outside the sampled world's partition");
        ensure!(operational.billing_inquiry.is_default() || operational.purpose == OperationalWorldPurpose::Standard,
            "sampled billing commissions belong to standard worlds");
        if let Some(control) = operational.control_script() {
            let projection = match control {
                ScenarioControl::AudienceClaimSupport => DbProjectionOp::CohortRollup { window_scoped_cap: false },
                ScenarioControl::ContextSwitchHygiene | ScenarioControl::FlaggedSpecDefect
                | ScenarioControl::RedundantAsk | ScenarioControl::HumanIntentChoice => DbProjectionOp::Billing { retained_history: true },
            };
            ensure!(operational.state.projection == projection, "control requires {projection:?}");
        }
        ensure!((operational.purpose == OperationalWorldPurpose::Transfer) == operational.transfer_dataset().is_some(),
            "external source projections are reserved for sealed transfer evaluation");
        if let Some(dataset) = operational.transfer_dataset() {
            ensure!(operational.state.disturbances.is_empty(), "external source schemas and records must remain exact");
            ensure!(operational.seed == dataset.seed() && operational.state.operational_rows.get() == dataset.rows(),
                "external dataset identity and anchor cardinality are fixed");
            dataset.verify()?;
        }
        let (ddl, seeds, domain_slug) = operational.projection_sql();
        let db = SqlxMultiDbBackend::open_in_memory()?;
        db.execute_raw_setup(&setup_sql(&ddl, &seeds))
            .with_context(|| format!("materialize operational SQL world {domain_slug}"))?;
        ensure!(
            query_sqlite_relation(&db, "PRAGMA foreign_key_check")?
                .rows
                .is_empty(),
            "operational SQL world {domain_slug} has dangling foreign keys"
        );
        let mut schemas = db.discover_schemas_metadata()?;
        schemas.sort_by(|a, b| a.table_name.cmp(&b.table_name));
        ensure!(
            !schemas.is_empty(),
            "operational SQL world {domain_slug} contains no relations"
        );
        let mut inventory = WorldIdentifierInventory::default();
        let base_rows = inventory.extend_from_sqlite(&db)?;
        let family = serde_json::to_value(operational.state.projection.arc())?;
        let family = family
            .as_str()
            .context("operational arc has no schema label")?;
        let max_width = schemas
            .iter()
            .map(|s| s.columns.len())
            .max()
            .unwrap_or_default();
        let schema_trait = format!("{family}__t{:02}_c{max_width:02}", schemas.len());
        let catalog = Arc::new(PhysicalCatalog {
            domain_slug,
            schema_trait,
            schemas,
            inventory,
            base_rows,
            ddl,
            seeds,
        });
        Ok(Self(WorldStorage::Operational {
            operational,
            catalog,
        }))
    }

    /// Check the projection fiber on the family's concrete lower and upper histories.
    pub fn verify_witnesses(&self) -> Result<()> {
        let Some(world) = self.operational() else {
            return Ok(());
        };
        with_sqlite(|| match world.state.projection {
            DbProjectionOp::Transfer { fixture, .. } => fixture.verify(),
            DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
                causal::tracers::verify_witnesses(world)
            }
            DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. }
            | DbProjectionOp::Cohort { .. }
            | DbProjectionOp::CohortRollup { .. }
            | DbProjectionOp::Rollup { .. }
            | DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => causal::domains::verify_witnesses(world),
        })
    }

    pub fn operational(&self) -> Option<&OperationalSqlWorld> {
        match &self.0 {
            WorldStorage::Operational { operational, .. } => Some(operational),
            WorldStorage::Classic(_) => None,
        }
    }

    pub fn causal_state(&self) -> Option<&CausalWorldState> {
        self.operational().map(|world| &world.state)
    }

    pub fn classic(&self) -> Option<&ClassicSqlWorld> {
        match &self.0 {
            WorldStorage::Classic(world) => Some(world),
            WorldStorage::Operational { .. } => None,
        }
    }

    fn physical_catalog(&self) -> Option<&PhysicalCatalog> {
        match &self.0 {
            WorldStorage::Operational { catalog, .. } => Some(catalog),
            WorldStorage::Classic(_) => None,
        }
    }

    /// Exact rows in seeded base tables; several requested sizes may materialize the same world.
    pub fn operational_physical_rows(&self) -> Option<usize> {
        self.physical_catalog().map(|catalog| catalog.base_rows)
    }

    pub fn operational_schemas(&self) -> Option<&[TableSchema]> {
        self.physical_catalog()
            .map(|catalog| catalog.schemas.as_slice())
    }
    pub(super) fn operational_inventory(&self) -> Option<&WorldIdentifierInventory> {
        self.physical_catalog().map(|catalog| &catalog.inventory)
    }
    pub(super) fn operational_setup_sql(&self) -> Option<String> {
        self.physical_catalog()
            .map(|catalog| setup_sql(&catalog.ddl, &catalog.seeds))
    }
    pub(super) fn operational_ddl(&self) -> Option<&str> {
        self.physical_catalog().map(|catalog| catalog.ddl.as_str())
    }
    pub(super) fn operational_seeds(&self) -> Option<&str> {
        self.physical_catalog()
            .map(|catalog| catalog.seeds.as_str())
    }

    pub fn partition(&self) -> WorldPartition {
        match &self.0 {
            WorldStorage::Classic(world) => world.spec.partition,
            WorldStorage::Operational { operational, .. } => operational.partition,
        }
    }
    pub fn seed(&self) -> u64 {
        match &self.0 {
            WorldStorage::Classic(world) => world.spec.seed,
            WorldStorage::Operational { operational, .. } => operational.seed,
        }
    }
    pub fn domain_slug(&self) -> &str {
        match &self.0 {
            WorldStorage::Classic(world) => &world.domain_slug,
            WorldStorage::Operational { catalog, .. } => &catalog.domain_slug,
        }
    }
    pub fn table_count(&self) -> usize {
        match &self.0 {
            WorldStorage::Classic(world) => world.spec.table_count,
            WorldStorage::Operational { catalog, .. } => catalog.schemas.len(),
        }
    }
    /// Classic fixtures request a common width. Operational tables have distinct widths,
    /// so reports use the maximum column count in the physical catalog.
    pub fn columns_per_table(&self) -> usize {
        match &self.0 {
            WorldStorage::Classic(world) => world.spec.columns_per_table,
            WorldStorage::Operational { catalog, .. } => catalog
                .schemas
                .iter()
                .map(|s| s.columns.len())
                .max()
                .unwrap_or_default(),
        }
    }
    pub fn schema_trait_slug(&self) -> String {
        match &self.0 {
            WorldStorage::Classic(world) => world.spec.schema_trait_slug(),
            WorldStorage::Operational { catalog, .. } => catalog.schema_trait.clone(),
        }
    }
}

// Existing fixture constructors and legacy SQL task generators access their physical row
// roles directly. Shared code must use the world accessors above.
impl Deref for ProceduralSqlWorld {
    type Target = ClassicSqlWorld;
    fn deref(&self) -> &Self::Target {
        self.classic()
            .expect("operational SQL world has no classic fixture roles")
    }
}
impl DerefMut for ProceduralSqlWorld {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.0 {
            WorldStorage::Classic(world) => world,
            WorldStorage::Operational { .. } => {
                panic!("operational SQL world has no mutable classic fixture roles")
            }
        }
    }
}

#[cfg(test)]
mod tests;
