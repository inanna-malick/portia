//! Operational seeds are the persisted source of truth. Schema, identifiers and table widths
//! come from the same seeded SQLite database the session and shadow oracle will open.
mod postgres;
mod reference_sql;

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use portia_sql::{schema::TableSchema, SqlxMultiDbBackend};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

use super::{causal, CausalWorldState, DbProjectionOp, EntityNameStyle};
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

    pub(crate) fn public_label(
        &self,
        old_prefix: &str,
        separator: char,
        anodyne_stem: &str,
        key_rot: u32,
        generate: impl FnOnce(u64) -> String,
    ) -> String {
        let key = crate::procedural_sql::lexicon::mix64(self.seed, 0x4e41_4d45).rotate_left(key_rot);
        match (self.public_labels, self.state.entity_names) {
            (PublicLabelScheme::DecimalSeed, _) => format!("{old_prefix}{separator}{}", self.seed),
            (_, EntityNameStyle::AnodyneFixture) => {
                const CONSONANTS: &[u8; 20] = b"bcdfghjklmnpqrstvwxz";
                let mut tag = String::with_capacity(4);
                let mut rem = key;
                for _ in 0..4 {
                    tag.push(CONSONANTS[(rem % 20) as usize] as char);
                    rem /= 20;
                }
                format!("{anodyne_stem}_{tag}")
            }
            (
                PublicLabelScheme::BusinessNamesV1 | PublicLabelScheme::FreightJournalV2,
                EntityNameStyle::RealisticCorporate,
            ) => generate(key),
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
pub struct ProceduralSqlWorld {
    operational: OperationalSqlWorld,
    #[serde(skip)]
    catalog: Arc<PhysicalCatalog>,
}

impl<'de> Deserialize<'de> for ProceduralSqlWorld {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Seed { operational: OperationalSqlWorld }
        let seed = Seed::deserialize(deserializer)?;
        with_sqlite(|| Self::hydrate(seed.operational)).map_err(D::Error::custom)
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

    #[must_use]
    pub fn uses_business_names(&self) -> bool {
        self.operational().uses_business_names()
    }

    /// Keep the recorded materialization scheme and case identity during counterfactual replay.
    pub fn with_causal_state(&self, state: CausalWorldState) -> Result<Self> {
        ensure!(
            self.uses_business_names() || state.entity_names == self.causal_state().entity_names,
            "decimal-seed worlds do not vary entity_names"
        );
        let mut model = self.operational().clone();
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
            ensure!(
                operational.state.disturbances.is_empty() && operational.state.entity_names.is_realistic(),
                "external source schemas and records must remain exact"
            );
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
        Ok(Self { operational, catalog })
    }

    /// Check the projection fiber on the family's concrete lower and upper histories.
    pub fn verify_witnesses(&self) -> Result<()> {
        let world = self.operational();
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

    pub fn operational(&self) -> &OperationalSqlWorld { &self.operational }
    pub fn causal_state(&self) -> &CausalWorldState { &self.operational.state }
    pub fn operational_physical_rows(&self) -> usize { self.catalog.base_rows }
    pub fn operational_schemas(&self) -> &[TableSchema] { &self.catalog.schemas }
    pub fn identifier_inventory(&self) -> WorldIdentifierInventory { self.catalog.inventory.clone() }
    pub fn ddl_sql(&self) -> String { self.catalog.ddl.clone() }
    pub fn seed_sql(&self) -> String { self.catalog.seeds.clone() }
    pub fn setup_sql(&self) -> String { setup_sql(&self.catalog.ddl, &self.catalog.seeds) }
    pub fn partition(&self) -> WorldPartition { self.operational.partition }
    pub fn seed(&self) -> u64 { self.operational.seed }
    pub fn domain_slug(&self) -> &str { &self.catalog.domain_slug }
    pub fn table_count(&self) -> usize { self.catalog.schemas.len() }
    pub fn columns_per_table(&self) -> usize {
        self.catalog.schemas.iter().map(|s| s.columns.len()).max().unwrap_or_default()
    }
    pub fn schema_trait_slug(&self) -> String { self.catalog.schema_trait.clone() }
    pub fn all_table_names(&self) -> Vec<String> {
        self.catalog.schemas.iter().map(|s| s.table_name.clone()).collect()
    }
}

#[cfg(test)]
mod tests;
