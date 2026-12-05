//! Preserve each independent world's mass across stochastic lanes. Fit a nuisance covariance
//! only when the same physical comparisons supplied both disjoint continuation means.
use super::{EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitSiblingPair};
use crate::discovery::sibling_cov::{build_weighted_centered_rows, centered_gram};
use crate::ir::lowered_plan::SidecarRowMatrices;
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

use crate::cartridge_compile::PipeSlotObligationSpec;
use portia_core::Mode;

const STRATUM_SIBLING_MODE_BASE: usize = 100;

const fn mode_stratum_index(mode: Mode) -> usize {
    match mode {
        Mode::Probe => 0,
        Mode::Read => 1,
        Mode::Ask => 2,
        Mode::Write => 3,
        Mode::Result => 4,
        Mode::Abstain => 5,
    }
}

const fn optional_mode_stratum_class(mode: Option<Mode>) -> usize {
    match mode {
        Some(m) => STRATUM_SIBLING_MODE_BASE + 1 + mode_stratum_index(m),
        None => STRATUM_SIBLING_MODE_BASE,
    }
}

/// Partition of `OrientTrunk` positive rows by `(layer, Mode)` so co-mounted unimodal sub-cones
/// sharing `Some(my_mode)` reverse-bias (`w_gate <= -8.0`) on disjoint sibling sub-cones while
/// preserving unconditional suppression on all `expected_mode != Some(my_mode)` and background rows.
#[derive(Default)]
pub(crate) struct OrientTrunkModeSets {
    by_layer_mode: BTreeMap<(LayerIndex, Mode), BTreeSet<usize>>,
    by_layer_untyped: BTreeMap<LayerIndex, BTreeSet<usize>>,
}

impl OrientTrunkModeSets {
    #[must_use]
    pub(crate) fn from_obligations(obligations: &[PipeSlotObligationSpec]) -> Self {
        let mut sets = Self::default();
        for spec in obligations {
            sets.record_positives(spec, spec.positive_prompt_indices.iter().copied());
        }
        sets
    }

    pub(crate) fn record_positives(
        &mut self,
        spec: &PipeSlotObligationSpec,
        rows: impl IntoIterator<Item = usize>,
    ) {
        if spec.mount.policy() == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
            match spec.expected_mode {
                Some(mode) => self.by_layer_mode.entry((spec.layer, mode)).or_default(),
                None => self.by_layer_untyped.entry(spec.layer).or_default(),
            }
            .extend(rows);
        }
    }

    pub(crate) fn admissible_modes(&self, layer: LayerIndex, row: usize) -> BTreeSet<Mode> {
        Mode::ALL
            .into_iter()
            .filter(|mode| {
                self.by_layer_mode
                    .get(&(layer, *mode))
                    .is_some_and(|rows| rows.contains(&row))
            })
            .collect()
    }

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

use crate::ir::capture_plan::CapturePlan;
use crate::lowering::bisimulation::{
    same_mode_gate_ceiling, RAW_NEGATIVE_GATE_CEILING, SAME_MODE_GATE_FLOOR,
};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};

/// Only positive training cursors re-forwarded with the same predecessor mount may
/// constrain a sibling. Held-out worlds stay available to the independent Rust audit.
#[derive(Default)]
pub(super) struct SameModeFitSupport {
    by_pass: BTreeMap<usize, OrientTrunkModeSets>,
    leaf_pass: BTreeMap<String, usize>,
}

impl SameModeFitSupport {
    pub(super) fn register(
        &mut self,
        schedule: &CapturePlan,
        group: usize,
        obligation: &PipeSlotObligationSpec,
        fit_positive: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        if obligation.mount.policy() == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)
            && obligation.expected_mode.is_some()
        {
            let pass = schedule
                .stages
                .iter()
                .find(|s| s.receiver_groups.contains(&group))
                .context("Fisher scope has no physical receiver pass")?
                .stage_index;
            self.by_pass
                .entry(pass)
                .or_default()
                .record_positives(obligation, fit_positive);
            self.leaf_pass
                .insert(obligation.obligation_id.clone(), pass);
        }
        Ok(())
    }

    pub(super) fn bind(
        &self,
        stages: &mut [super::FitStage],
        obligations: &BTreeMap<String, PipeSlotObligationSpec>,
        measured: &BTreeMap<LayerIndex, Vec<Vec<f64>>>,
        tensors: &mut SidecarRowMatrices,
    ) -> Result<()> {
        for stage in stages {
            let Some(ob) = obligations.get(&stage.key) else {
                continue;
            };
            let mut bind = |name: &str, values| {
                let address = format!("fit.{}.{name}", stage.key);
                tensors.insert(address.clone(), values);
                stage.inputs.insert(name.to_owned(), address);
            };
            bind(
                "physical_gate_band",
                vec![vec![
                    RAW_NEGATIVE_GATE_CEILING,
                    SAME_MODE_GATE_FLOOR,
                    same_mode_gate_ceiling(ob.gate_target),
                    ob.gate_target,
                    ob.gate_neg_target,
                ]],
            );
            if let Some(pass) = self.leaf_pass.get(&stage.key) {
                let indices = self.by_pass[pass].same_mode_sibling_indices(ob);
                if !indices.is_empty() {
                    let rows = measured
                        .get(&ob.layer)
                        .context("missing same-mode receiver layer")?;
                    let siblings = indices
                        .into_iter()
                        .map(|i| rows.get(i).cloned().context("missing same-mode fit cursor"))
                        .collect::<Result<_>>()?;
                    bind("same_mode_fit_siblings", siblings);
                }
            }
        }
        Ok(())
    }
}

pub(super) fn operands(
    key: &str,
    rows: &[EvidenceRow],
    evidence: &FitEvidence,
    source: &SidecarRowMatrices,
    width: usize,
) -> Result<SidecarRowMatrices> {
    let ids: BTreeMap<_, _> = rows
        .iter()
        .map(|r| &r.world_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let mut counts = BTreeMap::new();
    for r in rows {
        *counts
            .entry((&r.world_id, r.fold, r.role))
            .or_insert(0usize) += 1;
    }
    let mut output = SidecarRowMatrices::from([
        (
            "world_ids".into(),
            rows.iter().map(|r| vec![ids[&r.world_id] as f64]).collect(),
        ),
        (
            "row_weights".into(),
            rows.iter()
                .map(|r| vec![1.0 / counts[&(&r.world_id, r.fold, r.role)] as f64])
                .collect(),
        ),
    ]);
    let pairs = evidence
        .paired_midpoints
        .get(key)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let pos = source.get(&format!("{key}.post_positive_means"));
    let neg = source.get(&format!("{key}.post_negative_means"));
    if pairs.is_empty() {
        ensure!(
            pos.is_none() && neg.is_none(),
            "{key}: post-divergence matrices lack physical pair identities"
        );
    } else {
        let pos = pos.with_context(|| format!("{key}: missing positive post-divergence means"))?;
        let neg = neg.with_context(|| format!("{key}: missing negative post-divergence means"))?;
        output.insert("pair_gram".into(), pair_gram(pairs, rows, pos, neg, width)?);
    }
    Ok(output)
}

fn pair_gram(
    pairs: &[FitSiblingPair],
    rows: &[EvidenceRow],
    positive: &[Vec<f64>],
    negative: &[Vec<f64>],
    width: usize,
) -> Result<Vec<Vec<f64>>> {
    ensure!(
        width > 0 && positive.len() == pairs.len() && negative.len() == pairs.len(),
        "post-divergence row count disagrees with sibling-pair identity"
    );
    let lanes: BTreeMap<_, _> = rows.iter().map(|r| ((r.role, r.row), r)).collect();
    let mut seen_ids = BTreeSet::new();
    let mut seen_cursors = BTreeSet::new();
    let mut counts = BTreeMap::new();
    for p in pairs {
        ensure!(
            !p.pair_id.trim().is_empty()
                && seen_ids.insert(&p.pair_id)
                && seen_cursors.insert(p.gate_row),
            "duplicate or empty physical sibling comparison"
        );
        for role in [EvidenceRole::Positive, EvidenceRole::Negative] {
            let lane = lanes
                .get(&(role, p.gate_row))
                .context("sibling has no matched gate row")?;
            ensure!(
                lane.fold == EvidenceFold::Fit && p.world_id == lane.world_id,
                "sibling post-divergence mean crosses fit world or guard fold"
            );
        }
        *counts.entry(&p.world_id).or_insert(0usize) += 1;
    }
    let mut midpoints = Vec::with_capacity(pairs.len());
    for ((p, a), b) in pairs.iter().zip(positive).zip(negative) {
        ensure!(
            a.len() == width && b.len() == width && a.iter().chain(b).all(|v| v.is_finite()),
            "invalid measured sibling post-divergence feature"
        );
        let midpoint = a.iter().zip(b).map(|(&x, &y)| 0.5 * x + 0.5 * y).collect();
        midpoints.push((1.0 / counts[&p.world_id] as f64, midpoint));
    }
    let centered = build_weighted_centered_rows(&midpoints, width, counts.len() as f64, None)?;
    let matrix = centered_gram(&centered)?;
    Ok(matrix
        .as_slice()
        .chunks_exact(width)
        .map(<[f64]>::to_vec)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sibling_support_uses_only_matching_pass_mount_mode_layer_and_fit() -> Result<()> {
        use crate::cartridge_compile::gpu_fit::{FitKernel, FitSelectors, FitStage};
        use crate::ir::{HostSpan, Locus, Organ};
        use crate::numerics::sod::ChordalAngleRad;
        use serde_json::json;
        let orient = CartridgeBank::OrientTrunk;
        let leaf = |id: &str, layer, bank| {
            Locus::new()
                .drives(Organ::ResidualRotation {
                    layer: LayerIndex::new(layer),
                    target_dir: vec![1., 0.],
                    angle: ChordalAngleRad::new(0.07),
                })
                .named(id)
                .mounted_on(HostSpan::dynamic_bank(bank))
        };
        let circuit = leaf("a", 1, orient)
            .and(leaf("b", 1, orient))
            .and(leaf("read", 1, orient))
            .and(leaf("other_bank", 1, CartridgeBank::ThinkingStance))
            .and(leaf("other_layer", 2, orient))
            .and(leaf("earlier", 0, orient).then(leaf("after", 1, orient)));
        let plan = circuit.capture_plan()?;
        let allocation = crate::ir::regalloc::allocate_neural_registers(&circuit, 20)?;
        let mut support = SameModeFitSupport::default();
        let mut obligations = BTreeMap::new();
        let mut stages = Vec::new();
        let mut measured = BTreeMap::<_, Vec<_>>::new();
        for (i, w) in allocation.allocated_wires.iter().enumerate() {
            let layer = LayerIndex::new(w.host_mlp_layer);
            let rows = measured.entry(layer).or_default();
            let fit = rows.len();
            rows.extend([vec![i as f64], vec![-100.]]);
            let ob: PipeSlotObligationSpec = serde_json::from_value(json!({
                "obligation_id": w.label, "bank_name": w.wire_bank_key, "layer": layer,
                "slot_lo": 0, "slot_hi": 2, "positive_prompt_indices":[fit, fit+1],
                "negative_prompt_indices":[], "v_target":[1.,0.], "theta_rad":0.07,
                "gate_target":4.2,"gate_neg_target":-8.3,
                "expected_mode":if w.label=="read" {"Read"} else {"Probe"}
            }))?;
            support.register(&plan, w.coalesce_group_id, &ob, [fit])?;
            obligations.insert(w.label.clone(), ob);
            stages.push(FitStage {
                key: w.label.clone(),
                layer,
                kernel: FitKernel::FisherDiode {
                    slots: 2,
                    angle_rad: 0.07,
                    target_column: None,
                },
                inputs: Default::default(),
                selectors: FitSelectors::default(),
                outputs: Default::default(),
            });
        }
        let mut operands = BTreeMap::new();
        support.bind(&mut stages, &obligations, &measured, &mut operands)?;
        for (leaf, other) in [("a", "b"), ("b", "a")] {
            let i = allocation
                .allocated_wires
                .iter()
                .position(|w| w.label == other)
                .unwrap();
            assert_eq!(
                operands[&format!("fit.{leaf}.same_mode_fit_siblings")],
                [vec![i as f64]]
            );
        }
        assert_eq!(
            operands
                .keys()
                .filter(|s| s.ends_with(".same_mode_fit_siblings"))
                .count(),
            2
        );
        assert_eq!(
            operands["fit.read.physical_gate_band"],
            [vec![-6., -0.15, 4.75, 4.2, -8.3]]
        );
        Ok(())
    }

    #[test]
    fn repeated_siblings_split_one_world_vote_and_guard_cannot_enter_gram() {
        let rows = ["a", "a", "b", "c"]
            .into_iter()
            .enumerate()
            .flat_map(|(row, id)| {
                [EvidenceRole::Positive, EvidenceRole::Negative].map(|role| EvidenceRow {
                    world_id: id.into(),
                    pack: "closure".into(),
                    fold: if id == "c" {
                        EvidenceFold::Guard
                    } else {
                        EvidenceFold::Fit
                    },
                    role,
                    row,
                })
            })
            .collect::<Vec<_>>();
        let witnesses = ["a", "a", "b"]
            .into_iter()
            .enumerate()
            .map(|(i, id)| FitSiblingPair {
                pair_id: format!("cursor-{i}"),
                world_id: id.into(),
                gate_row: i,
            })
            .collect::<Vec<_>>();
        let mut evidence = FitEvidence::default();
        evidence.paired_midpoints.insert("gate".into(), witnesses);
        let mut mats = SidecarRowMatrices::from([
            (
                "gate.post_positive_means".into(),
                vec![vec![1.], vec![1.], vec![5.]],
            ),
            (
                "gate.post_negative_means".into(),
                vec![vec![-1.], vec![-1.], vec![3.]],
            ),
        ]);
        let ops = operands("gate", &rows, &evidence, &mats, 1).unwrap();
        assert_eq!(ops["world_ids"].concat(), [0., 0., 0., 0., 1., 1., 2., 2.]);
        assert_eq!(
            ops["row_weights"].concat(),
            [0.5, 0.5, 0.5, 0.5, 1., 1., 1., 1.]
        );
        assert!((ops["pair_gram"][0][0] - 4.).abs() < 1e-12);
        let mut crossed = evidence.clone();
        crossed.paired_midpoints.get_mut("gate").unwrap()[2].world_id = "a".into();
        assert!(operands("gate", &rows, &crossed, &mats, 1).is_err());
        let last = &mut evidence.paired_midpoints.get_mut("gate").unwrap()[2];
        last.gate_row = 3;
        last.world_id = "c".into();
        assert!(operands("gate", &rows, &evidence, &mats, 1).is_err());
        evidence.paired_midpoints.clear();
        assert!(operands("gate", &rows, &evidence, &mats, 1).is_err());
        mats.clear();
        assert!(!operands("gate", &rows, &evidence, &mats, 1)
            .unwrap()
            .contains_key("pair_gram"));
    }
}
