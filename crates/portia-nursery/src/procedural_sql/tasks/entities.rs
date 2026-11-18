use super::{PrimaryKeyValue, ProceduralSqlWorld};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrimaryEntityId(pub usize);

impl PrimaryEntityId {
    pub const BASELINE_ALPHA: Self = Self(0);
    pub const BASELINE_BETA: Self = Self(1);
    pub const UNREFERENCED_TARGET: Self = Self(2);
    pub const LEDGER_OWNER: Self = Self(3);

    pub(crate) fn alternative(self) -> Self {
        if self == Self::BASELINE_ALPHA {
            Self::BASELINE_BETA
        } else {
            Self::BASELINE_ALPHA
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
    pub(crate) fn initial(self) -> (PrimaryEntityId, MidStatus, usize) {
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

/// Physical identity and lifecycle of one seeded or subsequently inserted primary row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimaryEntity {
    pub id: PrimaryEntityId,
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
    pub state: PrimaryEntityState,
}

/// Persist identities alongside lifecycle states, including dynamically inserted records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldEntityGraph {
    primary: BTreeMap<PrimaryEntityId, PrimaryEntity>,
    seeded_count: usize,
    pub ledgers: BTreeMap<MidLedgerId, MidLedgerState>,
    pub inserted_child_count: usize,
    pub committed_dml_history: Vec<String>,
}
impl WorldEntityGraph {
    pub(super) fn initial(world: &ProceduralSqlWorld) -> Self {
        let primary = world
            .primary_rows
            .iter()
            .map(|(&id, row)| {
                (
                    id,
                    PrimaryEntity {
                        id,
                        key: row.key.clone(),
                        handle: row.handle.clone(),
                        group_val: row.group_val.clone(),
                        state: PrimaryEntityState::Alive {
                            metric: row.metric_val,
                            offset_state: if !world.spec.nullable_real {
                                OffsetState::Unavailable
                            } else if row.offset_real.is_some() {
                                OffsetState::Present
                            } else {
                                OffsetState::Missing
                            },
                        },
                    },
                )
            })
            .collect();
        let ledgers = MidLedgerId::ALL
            .into_iter()
            .filter(|_| world.star_schema().is_some())
            .map(|id| {
                let (_, status, leaf_count) = id.initial();
                (id, MidLedgerState::Present { status, leaf_count })
            })
            .collect();
        Self {
            seeded_count: world.primary_rows.len(),
            primary,
            ledgers,
            inserted_child_count: 0,
            committed_dml_history: Vec::new(),
        }
    }
    pub fn primary_entity(&self, role: PrimaryEntityId) -> Option<&PrimaryEntity> {
        self.primary.get(&role)
    }
    pub fn state(&self, role: PrimaryEntityId) -> Option<PrimaryEntityState> {
        Some(self.primary_entity(role)?.state)
    }
    pub fn is_alive(&self, role: PrimaryEntityId) -> bool {
        matches!(self.state(role), Some(PrimaryEntityState::Alive { .. }))
    }
    fn state_mut(&mut self, role: PrimaryEntityId) -> &mut PrimaryEntityState {
        &mut self
            .primary
            .get_mut(&role)
            .expect("existing primary record")
            .state
    }
    pub fn metric(&self, role: PrimaryEntityId) -> i64 {
        let Some(PrimaryEntityState::Alive { metric, .. }) = self.state(role) else {
            panic!("missing live entity {role:?}")
        };
        metric
    }
    pub fn set_metric(&mut self, role: PrimaryEntityId, value: i64) {
        let PrimaryEntityState::Alive { metric, .. } = self.state_mut(role) else {
            panic!("retired entity")
        };
        *metric = value;
    }
    pub(crate) fn backfill(&mut self, role: PrimaryEntityId) {
        let PrimaryEntityState::Alive { offset_state, .. } = self.state_mut(role) else {
            panic!("retired entity")
        };
        *offset_state = OffsetState::Present;
    }
    pub(crate) fn retire(&mut self, role: PrimaryEntityId) {
        *self.state_mut(role) = PrimaryEntityState::Retired;
    }
    pub(crate) fn inserted_primary_count(&self) -> usize {
        self.primary.len() - self.seeded_count
    }
    pub fn insert_primary(
        &mut self,
        key: PrimaryKeyValue,
        handle: String,
        group_val: String,
        metric: i64,
        offset_state: OffsetState,
    ) -> PrimaryEntityId {
        let role = PrimaryEntityId(self.primary.len());
        self.primary.insert(
            role,
            PrimaryEntity {
                id: role,
                key,
                handle,
                group_val,
                state: PrimaryEntityState::Alive {
                    metric,
                    offset_state,
                },
            },
        );
        role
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
