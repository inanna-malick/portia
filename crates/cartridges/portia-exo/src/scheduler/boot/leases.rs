use super::*;

fn prefixes_overlap(left: &WorkspaceRelPath, right: &WorkspaceRelPath) -> Option<WorkspaceRelPath> {
    let l = left.as_str();
    let r = right.as_str();
    if l == "." {
        return Some(right.clone());
    }
    if r == "." {
        return Some(left.clone());
    }
    if l == r {
        return Some(left.clone());
    }
    if l.strip_prefix(r).is_some_and(|rest| rest.starts_with('/')) {
        return Some(left.clone());
    }
    if r.strip_prefix(l).is_some_and(|rest| rest.starts_with('/')) {
        return Some(right.clone());
    }
    None
}

/// Return `Some(witness_path)` if `left` and `right` permit concurrent writes to any shared path.
#[must_use]
pub fn find_overlapping_owned_path(left: &OwnedPathSet, right: &OwnedPathSet) -> Option<WorkspaceRelPath> {
    match (left, right) {
        (OwnedPathSet::Unrestricted, OwnedPathSet::Unrestricted) => Some(WorkspaceRelPath::root_dot()),
        (OwnedPathSet::Unrestricted, OwnedPathSet::Prefixes(set))
        | (OwnedPathSet::Prefixes(set), OwnedPathSet::Unrestricted) => set.iter().next().cloned(),
        (OwnedPathSet::Prefixes(l_set), OwnedPathSet::Prefixes(r_set)) => {
            for lp in l_set {
                for rp in r_set {
                    if let Some(witness) = prefixes_overlap(lp, rp) {
                        return Some(witness);
                    }
                }
            }
            None
        }
    }
}

/// Witness-carrying attenuated child [`WorkspaceLease`] enforcing monotonic write capability
/// inclusion (`child_owned ⊆ parent.owned_paths`, `!parent.read_only`) across `Fork` (`Subtasks`,
/// `Helper`, AND `Speculative`) and `MsgSubagent.grant_paths` (`R-5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttenuatedChildLease(WorkspaceLease);

impl AttenuatedChildLease {
    fn verify_monotonic_subset(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        child_id: &ActorNodeId,
        candidate_owned: &OwnedPathSet,
    ) -> Result<(), SchedulerError> {
        if !candidate_owned.has_any_writable_path() {
            return Ok(());
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot delegate writable paths to `{child_id}`"
                ),
            });
        }
        if let Err(witness) = candidate_owned.check_subset_of(&parent_lease.owned_paths) {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "requested path `{witness}` for `{child_id}` lies outside parent `{parent_id}` workspace lease"
                ),
            });
        }
        Ok(())
    }

    /// Construct a monotonically attenuated child lease for `ExoChannel::Fork` (`Subtasks`, `Helper`,
    /// or `Speculative`), coercing `ExoRoleStance::Reviewer` to `0` owned paths.
    pub fn for_fork_subtask(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        child_role: ExoRoleStance,
        requested_owned: &OwnedPathSet,
    ) -> Result<Self, SchedulerError> {
        if parent_posture.is_dirty() && child_role != ExoRoleStance::Reviewer {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if child_role == ExoRoleStance::Reviewer {
            return Ok(Self(WorkspaceLease {
                actor_id: child_id.actor_id().clone(),
                owned_paths: OwnedPathSet::Prefixes(std::collections::BTreeSet::new()),
                read_only: parent_lease.read_only,
            }));
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!("read-only parent `{parent_id}` cannot fork non-Reviewer child `{child_id}`"),
            });
        }
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, requested_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: requested_owned.clone(),
            read_only: false,
        }))
    }

    /// Construct a monotonically attenuated child lease when applying `MsgSubagent.grant_paths`,
    /// forbidding path grants on `ExoRoleStance::Reviewer`, when `parent_posture.is_dirty()`,
    /// when `parent_lease.read_only`, or outside `parent_lease.owned_paths`.
    pub fn for_subagent_grant(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        child_role: ExoRoleStance,
        current_child_lease: &WorkspaceLease,
        grant_paths: &[WorkspaceRelPath],
    ) -> Result<Self, SchedulerError> {
        if grant_paths.is_empty() {
            return Ok(Self(current_child_lease.clone()));
        }
        if parent_posture.is_dirty() {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if child_role == ExoRoleStance::Reviewer {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "`grant_paths` is forbidden on `Reviewer` subagent `{child_id}` (`0`-owned-path stance)"
                ),
            });
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!("read-only parent `{parent_id}` cannot grant writable paths to `{child_id}`"),
            });
        }
        let granted_set = if grant_paths.iter().any(|p| p.as_str() == ".") {
            OwnedPathSet::Unrestricted
        } else {
            OwnedPathSet::Prefixes(grant_paths.iter().cloned().collect())
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &granted_set)?;

        let next_owned = match (&current_child_lease.owned_paths, granted_set) {
            (OwnedPathSet::Unrestricted, _) | (_, OwnedPathSet::Unrestricted) => OwnedPathSet::Unrestricted,
            (OwnedPathSet::Prefixes(cur), OwnedPathSet::Prefixes(extra)) => {
                let mut merged = cur.clone();
                merged.extend(extra);
                OwnedPathSet::Prefixes(merged)
            }
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &next_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: next_owned,
            read_only: false,
        }))
    }

    /// Construct a capability-governed homogeneous hylo child lease for `ExoChannel::Fork`
    /// without rigid job-caste checks: zero-write-lease children (`!requested_owned.has_any_writable_path()`)
    /// may inspect even a dirty parent workspace, while writable children require a non-dirty,
    /// writable parent and `requested_owned ⊆ parent_lease.owned_paths`.
    pub fn for_hylo_subtask(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        requested_owned: &OwnedPathSet,
    ) -> Result<Self, SchedulerError> {
        if !requested_owned.has_any_writable_path() {
            return Ok(Self(WorkspaceLease {
                actor_id: child_id.actor_id().clone(),
                owned_paths: OwnedPathSet::Prefixes(std::collections::BTreeSet::new()),
                read_only: parent_lease.read_only,
            }));
        }
        if parent_posture.is_dirty() {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot fork writable child `{child_id}`"
                ),
            });
        }
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, requested_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: requested_owned.clone(),
            read_only: false,
        }))
    }

    /// Construct a capability-governed homogeneous hylo child lease when applying `MsgSubagent.grant_paths`
    /// without caste-based `Reviewer` blocks, enforcing `!parent_posture.is_dirty()`, `!parent_lease.read_only`,
    /// and `next_owned ⊆ parent_lease.owned_paths`.
    pub fn for_hylo_grant(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        current_child_lease: &WorkspaceLease,
        grant_paths: &[WorkspaceRelPath],
    ) -> Result<Self, SchedulerError> {
        if grant_paths.is_empty() {
            return Ok(Self(current_child_lease.clone()));
        }
        if parent_posture.is_dirty() {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot grant writable paths to `{child_id}`"
                ),
            });
        }
        let granted_set = if grant_paths.iter().any(|p| p.as_str() == ".") {
            OwnedPathSet::Unrestricted
        } else {
            OwnedPathSet::Prefixes(grant_paths.iter().cloned().collect())
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &granted_set)?;

        let next_owned = match (&current_child_lease.owned_paths, granted_set) {
            (OwnedPathSet::Unrestricted, _) | (_, OwnedPathSet::Unrestricted) => {
                OwnedPathSet::Unrestricted
            }
            (OwnedPathSet::Prefixes(cur), OwnedPathSet::Prefixes(extra)) => {
                let mut merged = cur.clone();
                merged.extend(extra);
                OwnedPathSet::Prefixes(merged)
            }
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &next_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: next_owned,
            read_only: false,
        }))
    }

    #[must_use]
    pub const fn as_lease(&self) -> &WorkspaceLease {
        &self.0
    }

    #[must_use]
    pub fn into_lease(self) -> WorkspaceLease {
        self.0
    }
}

/// Validate that all non-read-only `(ActorNodeId, WorkspaceLease)` entries have pairwise disjoint
/// [`OwnedPathSet`] write leases (`Speculative` forks bypass intra-batch sibling checks because losers are dropped).
pub fn validate_disjoint_sibling_leases(
    fork_kind: ExoForkKind,
    leases: &[(ActorNodeId, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    if fork_kind == ExoForkKind::Speculative {
        return Ok(());
    }
    for (idx, (left_id, left_lease)) in leases.iter().enumerate() {
        if !left_lease.has_writable_paths() {
            continue;
        }
        for (right_id, right_lease) in leases.iter().skip(idx + 1) {
            if !right_lease.has_writable_paths() {
                continue;
            }
            if let Some(path) = find_overlapping_owned_path(&left_lease.owned_paths, &right_lease.owned_paths)
            {
                return Err(SchedulerError::OverlappingOwnedPaths {
                    left: left_id.clone(),
                    right: right_id.clone(),
                    path,
                });
            }
        }
    }
    Ok(())
}

/// Validate disjoint sibling leases across both already-active children (`existing_leases`, checked
/// unconditionally even for `Speculative` forks!) and newly requested children (`new_leases`).
pub fn validate_disjoint_fork_leases(
    fork_kind: ExoForkKind,
    existing_leases: &[(ActorNodeId, WorkspaceLease)],
    new_leases: &[(ActorNodeId, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    for (ex_id, ex_lease) in existing_leases {
        if !ex_lease.has_writable_paths() {
            continue;
        }
        for (new_id, new_lease) in new_leases {
            if !new_lease.has_writable_paths() {
                continue;
            }
            if let Some(path) = find_overlapping_owned_path(&ex_lease.owned_paths, &new_lease.owned_paths) {
                return Err(SchedulerError::OverlappingOwnedPaths {
                    left: ex_id.clone(),
                    right: new_id.clone(),
                    path,
                });
            }
        }
    }
    validate_disjoint_sibling_leases(fork_kind, new_leases)
}

/// Validate pairwise disjointness across active sibling `(ActorNodeId, ExoForkKind, fork_batch_id, WorkspaceLease)`
/// tuples (`B8`), exempting ONLY co-spawned `Speculative` siblings that share the same non-zero `fork_batch_id`.
pub fn validate_disjoint_grouped_sibling_leases(
    leases: &[(ActorNodeId, ExoForkKind, u64, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    for (idx, (left_id, left_kind, left_batch, left_lease)) in leases.iter().enumerate() {
        if !left_lease.has_writable_paths() {
            continue;
        }
        for (right_id, right_kind, right_batch, right_lease) in leases.iter().skip(idx + 1) {
            if !right_lease.has_writable_paths() {
                continue;
            }
            let same_speculative_group = *left_kind == ExoForkKind::Speculative
                && *right_kind == ExoForkKind::Speculative
                && *left_batch != 0
                && *left_batch == *right_batch;
            if same_speculative_group {
                continue;
            }
            if let Some(path) = find_overlapping_owned_path(&left_lease.owned_paths, &right_lease.owned_paths)
            {
                return Err(SchedulerError::OverlappingOwnedPaths {
                    left: left_id.clone(),
                    right: right_id.clone(),
                    path,
                });
            }
        }
    }
    Ok(())
}
