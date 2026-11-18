//! Class-balanced on-cursor (positive) row selection, row->stratum labelling, and `OrientTrunk`
//! same-mode union vs. cross-mode suppression partitioning (`cartridge_compile::elaborate::on_cursor`).

use crate::cartridge_compile::input_specs::PipeSlotObligationSpec;
use crate::cartridge_compile::prepare::obligations::PreparedCompileSpec;
use crate::solvers::conic::scale::class_balanced_quotas;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

/// Stratum label for a positive row with no rule/mode identity available.
pub(crate) const STRATUM_POS_SELF: usize = 0;
/// Offset applied to `row_states` rule-binding indices when labelling positive sub-strata.
pub(crate) const STRATUM_POS_RULE_BASE: usize = 200;
/// Offset applied to `Mode` indices when labelling sibling-obligation strata (`100` = `None`, `101..=106` = `Some(Mode)`).
pub(crate) const STRATUM_SIBLING_MODE_BASE: usize = 100;

/// Exhaustive `Mode -> stratum index` map (`0..6`).
#[must_use]
pub(crate) const fn mode_stratum_index(mode: Mode) -> usize {
    match mode {
        Mode::Probe => 0,
        Mode::Read => 1,
        Mode::Ask => 2,
        Mode::Write => 3,
        Mode::Result => 4,
        Mode::Abstain => 5,
    }
}

#[must_use]
const fn optional_mode_stratum_class(mode: Option<Mode>) -> usize {
    match mode {
        Some(m) => STRATUM_SIBLING_MODE_BASE + 1 + mode_stratum_index(m),
        None => STRATUM_SIBLING_MODE_BASE,
    }
}

/// Partition of `OrientTrunk` positive rows by `(layer, Mode)` so co-mounted unimodal sub-cones
/// sharing `Some(my_mode)` reverse-bias (`w_gate <= -8.0`) on disjoint sibling sub-cones (solving
/// non-convex XOR parity mode regions without `SiLU` trough cancellation or double-firing), while
/// preserving unconditional `-8.0` suppression on all `expected_mode != Some(my_mode)` and background rows.
pub(crate) struct OrientTrunkModeSets {
    by_layer_mode: BTreeMap<(LayerIndex, Mode), BTreeSet<usize>>,
    by_layer_untyped: BTreeMap<LayerIndex, BTreeSet<usize>>,
}

impl OrientTrunkModeSets {
    #[must_use]
    pub(crate) fn from_obligations(obligations: &[PipeSlotObligationSpec]) -> Self {
        let mut by_layer_mode: BTreeMap<(LayerIndex, Mode), BTreeSet<usize>> = BTreeMap::new();
        let mut by_layer_untyped: BTreeMap<LayerIndex, BTreeSet<usize>> = BTreeMap::new();
        for ob in obligations {
            if ob.mount.policy() == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
                match ob.expected_mode {
                    Some(mode) => {
                        by_layer_mode
                            .entry((ob.layer, mode))
                            .or_default()
                            .extend(ob.positive_prompt_indices.iter().copied());
                    }
                    None => {
                        by_layer_untyped
                            .entry(ob.layer)
                            .or_default()
                            .extend(ob.positive_prompt_indices.iter().copied());
                    }
                }
            }
        }
        Self {
            by_layer_mode,
            by_layer_untyped,
        }
    }

    pub(crate) fn admissible_modes(&self, layer: LayerIndex, row: usize) -> BTreeSet<Mode> {
        Mode::ALL.into_iter().filter(|mode| self.by_layer_mode
            .get(&(layer, *mode)).is_some_and(|rows| rows.contains(&row))).collect()
    }

    /// Union of positive rows for `(OrientTrunk, layer, Some(my_mode))`, if applicable.
    #[must_use]
    pub(crate) fn same_mode_positive_rows(
        &self,
        mount_policy: MountPolicy,
        layer: LayerIndex,
        expected_mode: Option<Mode>,
    ) -> Option<&BTreeSet<usize>> {
        if mount_policy == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
            expected_mode.and_then(|m| self.by_layer_mode.get(&(layer, m)))
        } else {
            None
        }
    }

    /// Cross-mode (`expected_mode != Some(my_mode)`) sibling positive rows and stratum classes on
    /// `(OrientTrunk, layer)`, excluding any row in `(layer, my_mode)`'s same-mode union.
    #[must_use]
    pub(crate) fn cross_mode_positive_rows(
        &self,
        layer: LayerIndex,
        my_mode: Mode,
    ) -> Vec<(usize, usize)> {
        let same_mode = self.by_layer_mode.get(&(layer, my_mode));
        let mut out = Vec::new();
        for (&(ob_layer, mode), rows) in &self.by_layer_mode {
            if ob_layer == layer && mode != my_mode {
                let class = optional_mode_stratum_class(Some(mode));
                for &r in rows {
                    if !same_mode.is_some_and(|s| s.contains(&r)) {
                        out.push((r, class));
                    }
                }
            }
        }
        if let Some(untyped) = self.by_layer_untyped.get(&layer) {
            let class = optional_mode_stratum_class(None);
            for &r in untyped {
                if !same_mode.is_some_and(|s| s.contains(&r)) {
                    out.push((r, class));
                }
            }
        }
        out
    }

    /// Co-mounted same-mode sibling positive row indices (`same_mode_set \ pos_set`) on `OrientTrunk`.
    #[must_use]
    pub(crate) fn same_mode_sibling_indices(&self, spec: &PipeSlotObligationSpec) -> Vec<usize> {
        let Some(same_mode) =
            self.same_mode_positive_rows(spec.mount.policy(), spec.layer, spec.expected_mode)
        else {
            return Vec::new();
        };
        let pos_set: BTreeSet<usize> = spec.positive_prompt_indices.iter().copied().collect();
        same_mode
            .iter()
            .copied()
            .filter(|r| !pos_set.contains(r))
            .collect()
    }

    /// Resolve hard off-cursor negative + background row indices for `verify_wire_cartridge_bisimulation`.
    #[must_use]
    pub(crate) fn resolve_bisim_neg_indices(&self, spec: &PipeSlotObligationSpec) -> Vec<usize> {
        let mount_policy = spec.mount.policy();
        if let Some(same_mode) =
            self.same_mode_positive_rows(mount_policy, spec.layer, spec.expected_mode)
        {
            let my_mode = spec.expected_mode.expect("checked Some(mode)");
            let mut all_neg: Vec<usize> = spec
                .negative_prompt_indices
                .iter()
                .copied()
                .filter(|r| !same_mode.contains(r))
                .collect();
            for (cross_idx, _) in self.cross_mode_positive_rows(spec.layer, my_mode) {
                if !all_neg.contains(&cross_idx) {
                    all_neg.push(cross_idx);
                }
            }
            for &bg_idx in &spec.background_prompt_indices {
                if !same_mode.contains(&bg_idx) && !all_neg.contains(&bg_idx) {
                    all_neg.push(bg_idx);
                }
            }
            all_neg
        } else {
            let mut all_neg = spec.negative_prompt_indices.clone();
            for &bg_idx in &spec.background_prompt_indices {
                if !all_neg.contains(&bg_idx) {
                    all_neg.push(bg_idx);
                }
            }
            all_neg
        }
    }
}

/// `(MountPolicy, layer)`-scoped index of sibling positive rows mapped to their obligation stratum.
pub(crate) fn sibling_strata_by_mount_layer(
    prep: &PreparedCompileSpec,
) -> anyhow::Result<BTreeMap<(MountPolicy, LayerIndex), BTreeMap<usize, usize>>> {
    let mut out: BTreeMap<(MountPolicy, LayerIndex), BTreeMap<usize, usize>> = BTreeMap::new();
    for (ob_idx, ob) in prep.obligations.iter().enumerate() {
        let mp = ob.mount.policy();
        let class = if mp == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
            optional_mode_stratum_class(ob.expected_mode)
        } else {
            STRATUM_POS_RULE_BASE + 1000 + ob_idx
        };
        let slot = out.entry((mp, ob.layer)).or_default();
        for &idx in &ob.positive_prompt_indices {
            slot.entry(idx).or_insert(class);
        }
    }
    Ok(out)
}

/// Positive-row stratum labels for one `(MountPolicy, layer)` scope.
#[must_use]
pub(crate) fn positive_strata_for_scope(
    sibling_mode_strata: &BTreeMap<(MountPolicy, LayerIndex), BTreeMap<usize, usize>>,
    mount_policy: MountPolicy,
    layer: LayerIndex,
) -> BTreeMap<usize, usize> {
    sibling_mode_strata
        .get(&(mount_policy, layer))
        .cloned()
        .unwrap_or_default()
}

/// Deterministic even stride over `members` (capture order) that keeps both endpoints.
fn stratified_stride(members: &[usize], quota: usize) -> Vec<usize> {
    if quota == 0 || members.is_empty() {
        return Vec::new();
    }
    if members.len() <= quota {
        return members.to_vec();
    }
    let last = members.len() - 1;
    let mut kept: Vec<usize> = Vec::with_capacity(quota);
    for i in 0..quota {
        let pos = i * last / (quota - 1).max(1);
        if kept.last() != Some(&members[pos]) {
            kept.push(members[pos]);
        }
    }
    kept
}

/// Class-balanced, `d`-budgeted on-cursor row selection over one obligation's positive indices.
#[must_use]
pub(crate) fn select_on_cursor_rows(
    labels: &BTreeMap<usize, usize>,
    positive_prompt_indices: &[usize],
    budget: usize,
) -> Vec<usize> {
    let mut ordered: Vec<usize> = positive_prompt_indices.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    if ordered.is_empty() {
        return ordered;
    }
    let strata: Vec<usize> = ordered
        .iter()
        .map(|r| labels.get(r).copied().unwrap_or(STRATUM_POS_SELF))
        .collect();
    let mut kept: Vec<usize> = Vec::with_capacity(budget.min(ordered.len()));
    for (class, quota) in class_balanced_quotas(&strata, budget) {
        let members: Vec<usize> = ordered
            .iter()
            .zip(&strata)
            .filter(|(_, s)| **s == class)
            .map(|(r, _)| *r)
            .collect();
        kept.extend(stratified_stride(&members, quota));
    }
    kept.sort_unstable();
    kept.dedup();
    kept
}
