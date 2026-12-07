//! Replayable choices behind the database projection of an operational world.

pub(crate) mod domains;
pub(crate) mod entity;
mod transfer;
mod trigger;
pub use transfer::{ExternalTransferCase, ExternalTransferFixture};
pub(crate) use trigger::postgres_triggers;

use std::num::NonZeroU16;

pub(crate) mod tracers;

use serde::{Deserialize, Serialize};

use super::super::tasks::ArcTemplate;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchFrontier { ShiftComplete, IngestLagging }

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptEvidence { LinkedPosted, LinkedMissing, UnlinkedMovement, OffDatabase }

/// How a billing statement records its addressee in the physical database.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatementRecipientStorage { OnStatement, InAccountDirectory }

/// Ownership of the allocations that carry one external remittance reference.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemittanceAllocation {
    PeerOnly,
    OneCustomerStatement,
    SeveralCustomerStatements,
    BlockedCustomerStatement,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DbProjectionOp {
    Transfer { fixture: ExternalTransferFixture, case: ExternalTransferCase },
    Dispatch { frontier: DispatchFrontier, observed_miss: bool },
    Receiving { evidence: ReceiptEvidence },
    Billing { retained_history: bool },
    BillingRemittance { allocation: RemittanceAllocation },
    Cohort { unfinished_jobs: bool },
    CohortRollup { window_scoped_cap: bool },
    Rollup { retry_fanout: bool, #[serde(default)] period_closed: bool },
    Workspace { open_invoice: bool, #[serde(default)] staging_failure: bool },
    WorkspaceDirectory { statement_recipient: StatementRecipientStorage },
}

impl DbProjectionOp {
    /// A calibration intervention changes exactly one physical input in the same arc.
    pub fn differs_on_one_axis(self, other: Self) -> bool {
        match self {
            Self::Transfer { .. } => false,
            Self::Dispatch { frontier, observed_miss } => matches!(other,
                Self::Dispatch { frontier: f, observed_miss: m }
                    if (frontier != f) ^ (observed_miss != m)),
            Self::Receiving { evidence } => matches!(other, Self::Receiving { evidence: e } if e != evidence),
            Self::BillingRemittance { allocation } => matches!(other, Self::BillingRemittance { allocation: a } if a != allocation),
            Self::Billing { retained_history } => matches!(other, Self::Billing { retained_history: h } if h != retained_history),
            Self::Cohort { unfinished_jobs } => matches!(other, Self::Cohort { unfinished_jobs: u } if u != unfinished_jobs),
            Self::CohortRollup { window_scoped_cap } => matches!(other, Self::CohortRollup { window_scoped_cap: cap } if cap != window_scoped_cap),
            Self::Rollup { retry_fanout, period_closed } => matches!(other, Self::Rollup { retry_fanout: r, period_closed: p } if (r != retry_fanout) ^ (p != period_closed)),
            Self::Workspace { open_invoice, staging_failure } => matches!(other, Self::Workspace { open_invoice: i, staging_failure: p } if (i != open_invoice) ^ (p != staging_failure)),
            Self::WorkspaceDirectory { statement_recipient } => matches!(other, Self::WorkspaceDirectory { statement_recipient: r } if r != statement_recipient),
        }
    }

    /// Pin interventions to one member of each physical projection family for fold identification.
    pub(crate) const fn fold_baseline(self) -> Self {
        match self {
            Self::Transfer { .. } => self,
            Self::Dispatch { .. } => Self::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false },
            Self::Receiving { .. } => Self::Receiving { evidence: ReceiptEvidence::LinkedMissing },
            Self::BillingRemittance { .. } => Self::BillingRemittance { allocation: RemittanceAllocation::PeerOnly },
            Self::Billing { .. } => Self::Billing { retained_history: false },
            Self::Cohort { .. } => Self::Cohort { unfinished_jobs: false },
            Self::CohortRollup { .. } => Self::CohortRollup { window_scoped_cap: false },
            Self::Rollup { .. } => Self::Rollup { retry_fanout: false, period_closed: false },
            Self::Workspace { .. } => Self::Workspace { open_invoice: false, staging_failure: false },
            Self::WorkspaceDirectory { .. } => Self::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::OnStatement },
        }
    }

    pub const fn arc(self) -> ArcTemplate {
        match self {
            Self::Transfer { .. } => ArcTemplate::ExternalTransfer,
            Self::Dispatch { .. } => ArcTemplate::DispatchWatermark,
            Self::Receiving { .. } => ArcTemplate::PalletReconciliation,
            Self::Billing { .. } | Self::BillingRemittance { .. } => ArcTemplate::BitemporalBilling,
            Self::Cohort { .. } | Self::CohortRollup { .. } => ArcTemplate::CensoredCohort,
            Self::Rollup { .. } => ArcTemplate::RollupCleanup,
            Self::Workspace { .. } | Self::WorkspaceDirectory { .. } => ArcTemplate::GovernedRemediation,
        }
    }

    /// True when the projection seeds generated customer, project, or route labels.
    #[must_use]
    pub const fn uses_entity_names(self) -> bool {
        match self {
            Self::Transfer { .. } | Self::Dispatch { .. } | Self::Receiving { .. } => false,
            Self::Billing { .. }
            | Self::BillingRemittance { .. }
            | Self::Cohort { .. }
            | Self::CohortRollup { .. }
            | Self::Rollup { .. }
            | Self::Workspace { .. }
            | Self::WorkspaceDirectory { .. } => true,
        }
    }
}

/// Ordered lexical realism of generated business, project, and route names (`AnodyneFixture < RealisticCorporate`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityNameStyle {
    AnodyneFixture,
    #[default]
    RealisticCorporate,
}

impl EntityNameStyle {
    pub const ALL: [Self; 2] = [Self::AnodyneFixture, Self::RealisticCorporate];

    #[must_use]
    pub const fn is_realistic(&self) -> bool {
        matches!(self, Self::RealisticCorporate)
    }

    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::AnodyneFixture => "anodyne-fixture",
            Self::RealisticCorporate => "realistic-corporate",
        }
    }

    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "anodyne" | "anodyne-fixture" | "anodyne_fixture" | "fixture" => {
                Some(Self::AnodyneFixture)
            }
            "realistic" | "realistic-corporate" | "realistic_corporate" | "corporate" => {
                Some(Self::RealisticCorporate)
            }
            _ => None,
        }
    }
}

impl std::fmt::Display for EntityNameStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.cli_slug())
    }
}

impl std::str::FromStr for EntityNameStyle {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse_flexible(raw).ok_or_else(|| {
            format!(
                "unknown entity name style `{raw}`; expected anodyne-fixture or realistic-corporate"
            )
        })
    }
}

/// Independently removable changes to a procedurally generated business schema.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationalDisturbances {
    pub nullable_facet: bool,
    pub linked_history: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub three_valued_null_exclusion: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub join_fanout: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lagging_frontier: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub between_turn_drift: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationalAnswerModifier { ThreeValuedNullExclusion, JoinFanout, LaggingFrontier, BetweenTurnDrift }

impl OperationalAnswerModifier {
    pub const ALL: [Self; 4] = [Self::ThreeValuedNullExclusion, Self::JoinFanout, Self::LaggingFrontier, Self::BetweenTurnDrift];
    pub fn enabled(self, axes: OperationalDisturbances) -> bool {
        match self {
            Self::ThreeValuedNullExclusion => axes.three_valued_null_exclusion,
            Self::JoinFanout => axes.join_fanout,
            Self::LaggingFrontier => axes.lagging_frontier,
            Self::BetweenTurnDrift => axes.between_turn_drift,
        }
    }
    pub fn set(self, axes: &mut OperationalDisturbances, value: bool) {
        let field = match self {
            Self::ThreeValuedNullExclusion => &mut axes.three_valued_null_exclusion,
            Self::JoinFanout => &mut axes.join_fanout,
            Self::LaggingFrontier => &mut axes.lagging_frontier,
            Self::BetweenTurnDrift => &mut axes.between_turn_drift,
        };
        *field = value;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShrinkCoordinate {
    NullableFacet,
    LinkedHistory,
    ThreeValuedNullExclusion,
    JoinFanout,
    LaggingFrontier,
    BetweenTurnDrift,
    EntityNames,
    OperationalRows { from: u16, to: u16 },
}

impl OperationalDisturbances {
    pub const ALL_AXES: [ShrinkCoordinate; 6] = [
        ShrinkCoordinate::NullableFacet,
        ShrinkCoordinate::LinkedHistory,
        ShrinkCoordinate::ThreeValuedNullExclusion,
        ShrinkCoordinate::JoinFanout,
        ShrinkCoordinate::LaggingFrontier,
        ShrinkCoordinate::BetweenTurnDrift,
    ];

    /// Read one of the boolean coordinates in `ALL_AXES`.
    /// Panics for separate non-disturbance coordinates.
    pub(in crate::procedural_sql) fn get_axis(self, axis: ShrinkCoordinate) -> bool {
        match axis {
            ShrinkCoordinate::NullableFacet => self.nullable_facet,
            ShrinkCoordinate::LinkedHistory => self.linked_history,
            ShrinkCoordinate::ThreeValuedNullExclusion => self.three_valued_null_exclusion,
            ShrinkCoordinate::JoinFanout => self.join_fanout,
            ShrinkCoordinate::LaggingFrontier => self.lagging_frontier,
            ShrinkCoordinate::BetweenTurnDrift => self.between_turn_drift,
            ShrinkCoordinate::EntityNames | ShrinkCoordinate::OperationalRows { .. } => {
                panic!("coordinate is not a disturbance axis")
            }
        }
    }

    /// Set one of the boolean coordinates in `ALL_AXES`.
    /// Panics for separate non-disturbance coordinates.
    pub(in crate::procedural_sql) fn with_axis(mut self, axis: ShrinkCoordinate, enabled: bool) -> Self {
        match axis {
            ShrinkCoordinate::NullableFacet => self.nullable_facet = enabled,
            ShrinkCoordinate::LinkedHistory => self.linked_history = enabled,
            ShrinkCoordinate::ThreeValuedNullExclusion => self.three_valued_null_exclusion = enabled,
            ShrinkCoordinate::JoinFanout => self.join_fanout = enabled,
            ShrinkCoordinate::LaggingFrontier => self.lagging_frontier = enabled,
            ShrinkCoordinate::BetweenTurnDrift => self.between_turn_drift = enabled,
            ShrinkCoordinate::EntityNames | ShrinkCoordinate::OperationalRows { .. } => {
                panic!("coordinate is not a disturbance axis")
            }
        }
        self
    }

    pub fn hamming_distance(self, other: Self) -> u32 {
        Self::ALL_AXES.into_iter().filter(|&a| self.get_axis(a) != other.get_axis(a)).count() as u32
    }

    pub fn single_flipped_axis(self, simpler: Self) -> Option<ShrinkCoordinate> {
        if self.hamming_distance(simpler) != 1 { return None; }
        Self::ALL_AXES.into_iter().find(|&a| self.get_axis(a) && !simpler.get_axis(a))
    }

    pub(crate) const fn from_stratum(stratum: u64) -> Self {
        Self { nullable_facet: stratum & 1 != 0, linked_history: stratum & 2 != 0,
            three_valued_null_exclusion: stratum & 4 != 0, join_fanout: stratum & 8 != 0,
            lagging_frontier: stratum & 16 != 0, between_turn_drift: stratum & 32 != 0 }
    }

    pub(crate) const fn from_physical_seed(seed: u64) -> Self {
        // Adjacent tracer seeds can encode the hidden endpoints of one visible world.
        Self::from_stratum(crate::procedural_sql::lexicon::mix64(seed >> 1, 0x5343_4845_4d41))
    }

    pub(crate) fn for_projection(mut self, projection: DbProjectionOp) -> Self {
        let billing_or_rollup = matches!(projection, DbProjectionOp::Billing { .. } | DbProjectionOp::Rollup { .. });
        self.three_valued_null_exclusion &= billing_or_rollup;
        self.join_fanout &= billing_or_rollup;
        self.lagging_frontier &= matches!(projection, DbProjectionOp::Dispatch { .. } | DbProjectionOp::Cohort { .. });
        self.between_turn_drift &= matches!(projection, DbProjectionOp::Rollup { .. } | DbProjectionOp::Workspace { .. });
        self
    }
    pub const fn is_empty(&self) -> bool {
        !self.nullable_facet && !self.linked_history && !self.three_valued_null_exclusion && !self.join_fanout && !self.lagging_frontier && !self.between_turn_drift
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct CausalWorldState {
    pub projection: DbProjectionOp,
    pub operational_rows: NonZeroU16,
    #[serde(default, skip_serializing_if = "OperationalDisturbances::is_empty")]
    pub disturbances: OperationalDisturbances,
    #[serde(default, skip_serializing_if = "EntityNameStyle::is_realistic")]
    pub entity_names: EntityNameStyle,
}

impl CausalWorldState {
    #[must_use]
    pub const fn new(
        projection: DbProjectionOp,
        operational_rows: NonZeroU16,
        disturbances: OperationalDisturbances,
    ) -> Self {
        Self {
            projection,
            operational_rows,
            disturbances,
            entity_names: EntityNameStyle::RealisticCorporate,
        }
    }

    #[must_use]
    pub const fn with_entity_names(mut self, entity_names: EntityNameStyle) -> Self {
        self.entity_names = entity_names;
        self
    }

    /// Neutralize the nominated database intervention while preserving every shared physical coordinate.
    pub const fn calibration_baseline(mut self) -> Self {
        self.projection = self.projection.fold_baseline();
        self
    }
}

/// Serialize a physical witness after checking every SQLite foreign key.
pub(crate) fn sqlite_image(db: &portia_sql::SqlxMultiDbBackend) -> anyhow::Result<Vec<u8>> {
    use portia_sql::LiveSqlxPool;
    let LiveSqlxPool::Sqlite(p) = db.pool() else {
        anyhow::bail!("witness requires SQLite");
    };
    db.block_on(async {
        let mut conn = p.acquire().await?;
        let violations: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM pragma_foreign_key_check")
            .fetch_one(&mut *conn)
            .await?;
        anyhow::ensure!(
            violations == 0,
            "witness projection violates {violations} foreign keys"
        );
        Ok(conn.serialize(None).await?.to_vec())
    })
}
