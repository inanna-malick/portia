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

/// Physical identity and lifecycle of one seeded or subsequently tracked/inserted primary row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimaryEntity {
    pub id: PrimaryEntityId,
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
    pub state: PrimaryEntityState,
    #[serde(default)]
    pub archived_at: Option<i64>,
}

/// Persist identities alongside lifecycle states and committed SQLite DML history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldEntityGraph {
    primary: BTreeMap<PrimaryEntityId, PrimaryEntity>,
    seeded_count: usize,
    #[serde(default)]
    pub junction_links: BTreeMap<PrimaryEntityId, BTreeMap<i64, i64>>,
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
                        archived_at: world
                            .audit()
                            .filter(|a| a.archived_owner == id)
                            .map(|a| a.archived_epoch),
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
        let mut junction_links: BTreeMap<_, BTreeMap<_, _>> = BTreeMap::new();
        if let Some(junction) = world.junction() {
            for link in &junction.links {
                junction_links
                    .entry(link.owner)
                    .or_default()
                    .insert(link.right_id, link.weight);
            }
        }
        Self {
            seeded_count: world.primary_rows.len(),
            primary,
            junction_links,
            ledgers,
            inserted_child_count: 0,
            committed_dml_history: Vec::new(),
        }
    }

    pub(crate) fn unreferenced_target_deletable(&self) -> bool {
        let target = PrimaryEntityId::UNREFERENCED_TARGET;
        self.is_alive(target)
            && self.primary[&target].archived_at.is_none()
            && self
                .junction_links
                .get(&target)
                .is_none_or(BTreeMap::is_empty)
    }

    pub(crate) fn other_metrics_with_key_prefix<'a>(
        &'a self,
        target: PrimaryEntityId,
        prefix: &'a str,
    ) -> impl Iterator<Item = i64> + 'a {
        self.primary.values().filter_map(move |entity| {
            let PrimaryKeyValue::Composite { k1, .. } = &entity.key else {
                return None;
            };
            let PrimaryEntityState::Alive { metric, .. } = entity.state else {
                return None;
            };
            (entity.id != target && k1 == prefix).then_some(metric)
        })
    }

    pub(crate) fn missing_offset_outside_group(&self, group: &str) -> bool {
        self.primary.values().any(|row| {
            row.group_val != group
                && matches!(
                    row.state,
                    PrimaryEntityState::Alive {
                        offset_state: OffsetState::Missing,
                        ..
                    }
                )
        })
    }

    /// Find an already-tracked primary entity by `key`, or register a newly focused haystack row
    /// so warm follow-ups (`AnaphoricUpdate`, `PostMutationVerifyRead`) can address it cleanly.
    pub(crate) fn ensure_tracked_entity(
        &mut self,
        key: PrimaryKeyValue,
        handle: String,
        group_val: String,
        metric: i64,
        offset_state: OffsetState,
    ) -> PrimaryEntityId {
        if let Some((&id, _)) = self.primary.iter().find(|(_, e)| e.key == key) {
            return id;
        }
        let role = PrimaryEntityId(self.primary.len());
        self.seeded_count += 1;
        self.primary.insert(
            role,
            PrimaryEntity {
                id: role,
                archived_at: None,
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

    pub fn link_weight(&self, owner: PrimaryEntityId, right_id: i64) -> Option<i64> {
        self.junction_links.get(&owner)?.get(&right_id).copied()
    }

    pub(crate) fn archive(&mut self, owner: PrimaryEntityId, epoch: i64) {
        self.primary
            .get_mut(&owner)
            .expect("inhabited archive target")
            .archived_at = Some(epoch);
    }

    pub(crate) fn set_active_group_metric(&mut self, group: &str, value: i64) {
        for entity in self.primary.values_mut() {
            if entity.archived_at.is_none() && entity.group_val == group {
                if let PrimaryEntityState::Alive { metric, .. } = &mut entity.state {
                    *metric = value;
                }
            }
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
        self.primary.len().saturating_sub(self.seeded_count)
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
                archived_at: None,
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
