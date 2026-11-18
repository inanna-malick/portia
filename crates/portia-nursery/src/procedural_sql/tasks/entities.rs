use super::ProceduralSqlWorld;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryEntityRole {
    BaselineAlpha,
    BaselineBeta,
    UnreferencedTarget,
    LedgerOwner,
    TwinFirst,
    TwinSecond,
    DynamicInsert(usize),
}

impl PrimaryEntityRole {
    pub const SEEDED: [Self; 6] = [
        Self::BaselineAlpha,
        Self::BaselineBeta,
        Self::UnreferencedTarget,
        Self::LedgerOwner,
        Self::TwinFirst,
        Self::TwinSecond,
    ];
    pub(crate) fn alternative(self) -> Self {
        match self {
            Self::TwinFirst => Self::TwinSecond,
            Self::TwinSecond => Self::TwinFirst,
            Self::BaselineAlpha => Self::BaselineBeta,
            _ => Self::BaselineAlpha,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OffsetState {
    Unavailable,
    Missing,
    Present,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimaryEntityState {
    Alive {
        metric: i64,
        offset_state: OffsetState,
    },
    Retired,
}

/// Stable record identity. Current status and child multiplicity live in the lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MidLedgerState {
    Present {
        status: MidStatus,
        leaf_count: usize,
    },
    Retired,
}

/// Evidence available to a room after observing a ledger and its dependent leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MidLedgerRole {
    ActiveWithLeaves,
    VoidedZeroLeaves,
    VoidedWithLeaves,
    OpenZeroLeaves,
}
impl MidLedgerState {
    pub fn role(self) -> Option<MidLedgerRole> {
        match self {
            Self::Retired => None,
            Self::Present {
                status: MidStatus::Voided,
                leaf_count: 0,
            } => Some(MidLedgerRole::VoidedZeroLeaves),
            Self::Present {
                status: MidStatus::Voided,
                ..
            } => Some(MidLedgerRole::VoidedWithLeaves),
            Self::Present { leaf_count: 0, .. } => Some(MidLedgerRole::OpenZeroLeaves),
            Self::Present { .. } => Some(MidLedgerRole::ActiveWithLeaves),
        }
    }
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
    pub(crate) fn initial(self) -> (PrimaryEntityRole, MidStatus, usize) {
        use MidStatus::*;
        use PrimaryEntityRole::*;
        match self {
            Self::AlphaOperating => (BaselineAlpha, Open, 2),
            Self::AlphaSettled => (BaselineAlpha, Settled, 1),
            Self::BetaOperating => (BaselineBeta, Open, 2),
            Self::OwnerCleanup => (LedgerOwner, Voided, 0),
            Self::BetaVoided => (BaselineBeta, Voided, 1),
            Self::AlphaReserve => (BaselineAlpha, Open, 0),
        }
    }
}

/// Persist identities alongside lifecycle states, including dynamically inserted records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldEntityGraph {
    primary: Vec<(PrimaryEntityRole, PrimaryEntityState)>,
    pub ledgers: BTreeMap<MidLedgerId, MidLedgerState>,
    pub inserted_child_count: usize,
    pub committed_dml_history: Vec<String>,
}
impl WorldEntityGraph {
    pub(super) fn initial(world: &ProceduralSqlWorld) -> Self {
        let primary = world
            .primary_rows
            .iter()
            .map(|(&role, row)| {
                (
                    role,
                    PrimaryEntityState::Alive {
                        metric: row.metric_val,
                        offset_state: if !world.spec.nullable_real {
                            OffsetState::Unavailable
                        } else if row.offset_real.is_some() {
                            OffsetState::Present
                        } else {
                            OffsetState::Missing
                        },
                    },
                )
            })
            .collect();
        let ledgers = MidLedgerId::ALL
            .into_iter()
            .filter(|_| world.star_schema.is_some())
            .map(|id| {
                let (_, status, leaf_count) = id.initial();
                (id, MidLedgerState::Present { status, leaf_count })
            })
            .collect();
        Self {
            primary,
            ledgers,
            inserted_child_count: 0,
            committed_dml_history: Vec::new(),
        }
    }
    pub fn state(&self, role: PrimaryEntityRole) -> Option<PrimaryEntityState> {
        self.primary
            .iter()
            .find(|(r, _)| *r == role)
            .map(|(_, s)| *s)
    }
    pub fn is_alive(&self, role: PrimaryEntityRole) -> bool {
        matches!(self.state(role), Some(PrimaryEntityState::Alive { .. }))
    }
    fn state_mut(&mut self, role: PrimaryEntityRole) -> &mut PrimaryEntityState {
        &mut self
            .primary
            .iter_mut()
            .find(|(r, _)| *r == role)
            .expect("existing primary record")
            .1
    }
    pub fn metric(&self, role: PrimaryEntityRole) -> i64 {
        let Some(PrimaryEntityState::Alive { metric, .. }) = self.state(role) else {
            panic!("missing live entity {role:?}")
        };
        metric
    }
    pub(crate) fn set_metric(&mut self, role: PrimaryEntityRole, value: i64) {
        let PrimaryEntityState::Alive { metric, .. } = self.state_mut(role) else {
            panic!("retired entity")
        };
        *metric = value;
    }
    pub(crate) fn backfill(&mut self, role: PrimaryEntityRole) {
        let PrimaryEntityState::Alive { offset_state, .. } = self.state_mut(role) else {
            panic!("retired entity")
        };
        *offset_state = OffsetState::Present;
    }
    pub(crate) fn retire(&mut self, role: PrimaryEntityRole) {
        *self.state_mut(role) = PrimaryEntityState::Retired;
    }
    pub(crate) fn inserted_primary_count(&self) -> usize {
        self.primary.len() - PrimaryEntityRole::SEEDED.len()
    }
    pub(crate) fn insert_primary(&mut self, metric: i64, offset_state: OffsetState) {
        self.primary.push((
            PrimaryEntityRole::DynamicInsert(self.inserted_primary_count() + 1),
            PrimaryEntityState::Alive {
                metric,
                offset_state,
            },
        ));
    }
    pub fn cleanup_available(&self) -> bool {
        self.ledgers
            .get(&MidLedgerId::OwnerCleanup)
            .and_then(|s| s.role())
            == Some(MidLedgerRole::VoidedZeroLeaves)
    }
    pub(crate) fn retire_cleanup(&mut self) {
        *self
            .ledgers
            .get_mut(&MidLedgerId::OwnerCleanup)
            .expect("cleanup ledger") = MidLedgerState::Retired;
    }
    pub(crate) fn insert_leaf(&mut self, id: MidLedgerId) {
        let Some(MidLedgerState::Present { leaf_count, .. }) = self.ledgers.get_mut(&id) else {
            panic!("leaf parent absent")
        };
        *leaf_count += 1;
        self.inserted_child_count += 1;
    }
}
