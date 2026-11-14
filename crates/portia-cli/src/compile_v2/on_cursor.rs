//! Class-balanced on-cursor (positive) row selection & row→stratum labelling
//! (`compile_v2::on_cursor`).
//!
//! Off-cursor rows are already reduced by `solvers::scale::class_balanced_quotas` with an explicit
//! rarity invariant (a `1x`-per-episode `Write` transition always keeps a prototype). On-cursor
//! rows used to be reduced by a *uniform* `step_by(stride)` over the positive index list, which is
//! blind to sub-strata: a merged `ModePayload:Probe` obligation (union of several rules' turns, or
//! an obligation whose positive list mixes a rare `Write` sub-rule into many wide-schema `Probe`
//! turns) silently drops the rare sub-stratum before the solver ever sees it.
//!
//! This module labels every positive row with the strongest available identity label —
//! (1) the captured turn's regime **rule** (`row_states` bindings), else
//! (2) the **obligation mode** class it was captured under, else
//! (3) a single self class —
//! then applies [`class_balanced_quotas`] to those labels and a deterministic, head/tail-preserving
//! stride *inside* each class. Every class present therefore keeps at least one on-cursor row.

use crate::compile_v2::obligations::PreparedV2CompileSpec;
use portia_compiler::solvers::scale::class_balanced_quotas;
use portia_core::{Mode, MountPolicy};
use std::collections::BTreeMap;

/// Stratum label for a positive row with no rule/mode identity available.
pub(crate) const STRATUM_POS_SELF: usize = 0;
/// Offset applied to `row_states` rule-binding indices when labelling positive sub-strata.
pub(crate) const STRATUM_POS_RULE_BASE: usize = 200;
/// Offset applied to `Mode` indices when labelling sibling-obligation strata.
pub(crate) const STRATUM_SIBLING_MODE_BASE: usize = 100;

/// Exhaustive `Mode -> stratum index` map.
///
/// Deliberately a `match`, not `Mode::ALL.iter().position(..).unwrap_or(0)`: a fallback index would
/// silently alias an unlisted mode onto stratum `0` (i.e. merge its inhibition class with the first
/// mode's), so adding a `Mode` variant must be a compile error here.
#[must_use]
pub(crate) fn mode_stratum_index(mode: Mode) -> usize {
    match mode {
        Mode::Probe => 0,
        Mode::Read => 1,
        Mode::Ask => 2,
        Mode::Write => 3,
        Mode::Result => 4,
        Mode::Abstain => 5,
    }
}

/// `(MountPolicy, layer)`-scoped index of sibling positive rows mapped to their obligation stratum,
/// so that inhibition rows stay class-labelled (`Probe` `vs` `Read`/`Ask`/`Write`/...) downstream.
pub(crate) fn sibling_strata_by_mount_layer(
    prep: &PreparedV2CompileSpec,
) -> anyhow::Result<BTreeMap<(MountPolicy, usize), BTreeMap<usize, usize>>> {
    let mut out: BTreeMap<(MountPolicy, usize), BTreeMap<usize, usize>> = BTreeMap::new();
    for ob in &prep.obligations {
        let mp = ob.mount.policy();
        let class = match ob.expected_mode {
            Some(mode) => STRATUM_SIBLING_MODE_BASE + mode_stratum_index(mode),
            None => STRATUM_SIBLING_MODE_BASE,
        };
        let slot = out.entry((mp, ob.layer)).or_default();
        for &idx in &ob.positive_prompt_indices {
            slot.entry(idx).or_insert(class);
        }
    }
    Ok(out)
}

/// Row → rule sub-stratum, from the `row_states` regime bindings (the captured turn's actual rule).
///
/// Bindings are iterated in their deterministic order, so a row claimed by an earlier rule keeps
/// that rule's label.
#[must_use]
pub(crate) fn rule_strata_by_row(prep: &PreparedV2CompileSpec) -> BTreeMap<usize, usize> {
    let mut out: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, binding) in prep.rule_state_bindings.iter().enumerate() {
        for &row in &binding.positive_prompt_indices {
            out.entry(row).or_insert(STRATUM_POS_RULE_BASE + idx);
        }
    }
    out
}

/// Positive-row stratum labels for one `(MountPolicy, layer)` scope.
///
/// Rule labels override mode labels for rows that carry them, so a merged multi-rule obligation is
/// sub-stratified by rule rather than collapsed into one mode class.
#[must_use]
pub(crate) fn positive_strata_for_scope(
    sibling_mode_strata: &BTreeMap<(MountPolicy, usize), BTreeMap<usize, usize>>,
    rule_strata: &BTreeMap<usize, usize>,
    mount_policy: MountPolicy,
    layer: usize,
) -> BTreeMap<usize, usize> {
    let mut out = sibling_mode_strata
        .get(&(mount_policy, layer))
        .cloned()
        .unwrap_or_default();
    for (row, &class) in rule_strata {
        if out.contains_key(row) {
            out.insert(*row, class);
        }
    }
    out
}

/// Deterministic even stride over `members` (capture order) that keeps both endpoints.
///
/// Keeping the head *and* the tail is what preserves the trajectory's whole intensity range; a plain
/// `step_by` truncates the tail of a long multi-table episode.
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
///
/// `labels` is the scope map from [`positive_strata_for_scope`]. Every class keeps at least one row
/// (the `class_balanced_quotas` rarity invariant), and the returned indices are in capture order.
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
