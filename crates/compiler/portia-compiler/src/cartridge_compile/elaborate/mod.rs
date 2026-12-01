//! Obligation-to-`Circuit` frontend elaboration & `ModelGeometryTables` assembly
//! (`cartridge_compile::elaborate`).

pub(crate) mod model_tables;
pub(crate) mod on_cursor;

use self::model_tables::populate_model_geometry_tables;
use self::on_cursor::{
    positive_strata_for_scope, select_on_cursor_rows, sibling_strata_by_mount_layer,
    OrientTrunkModeSets,
};
use crate::cartridge_compile::prepare::obligations::PreparedCompileSpec;
use crate::cartridge_compile::{ExplicitObligationOrgan, PipeSlotObligationSpec};
use crate::ir::{
    Circuit, DeltaNetActuation, DeltaNetWindow, GqaWindow, HeadPartition, HostSpan, Locus, Organ,
    PointerActuation,
};
use crate::lowering::{CaptureRegistry, LocusCapture, ModelGeometryTables};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::{normalize_unit_vec, StateMatrix};
use crate::solvers::conic::scale::{negative_row_budget, positive_row_budget};
use crate::solvers::{NullspacePolicy, V2SolverConfig};
use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

const STRATUM_EXPLICIT_NEG: usize = 1;
const STRATUM_BACKGROUND: usize = 2;

pub(crate) struct ElaboratedCircuitInputs {
    pub circuit: Circuit,
    pub registry: CaptureRegistry,
    #[cfg(test)]
    pub loci_by_rule: BTreeMap<String, (Locus, LayerIndex)>,
    pub geom: ModelGeometryTables,
    pub resolved_obligations_by_rule: BTreeMap<String, PipeSlotObligationSpec>,
}

pub(crate) fn elaborate_circuit_and_geometry(
    prep: &PreparedCompileSpec,
) -> Result<ElaboratedCircuitInputs> {
    let d = prep.hidden_dim;
    let geom = populate_model_geometry_tables(prep)?;
    let sibling_strata = sibling_strata_by_mount_layer(prep)?;
    let orient_modes = OrientTrunkModeSets::from_obligations(&prep.obligations);

    let all_layers: BTreeSet<LayerIndex> = prep.obligations.iter().map(|ob| ob.layer).collect();
    let mut used_names = BTreeSet::new();
    let mut wires_by_layer: BTreeMap<LayerIndex, Vec<Circuit>> = BTreeMap::new();
    let mut registry = CaptureRegistry::new();
    #[cfg(test)]
    let mut loci_by_rule = BTreeMap::new();
    let mut resolved_obligations_by_rule = BTreeMap::new();

    for (idx, ob) in prep.obligations.iter().enumerate() {
        let mut eff_ob = ob.clone();
        let mount_policy = eff_ob.mount.policy();
        let rule_name = if used_names.insert(eff_ob.obligation_id.clone()) {
            eff_ob.obligation_id.clone()
        } else {
            let disamb = format!("{}#{idx}", eff_ob.obligation_id);
            used_names.insert(disamb.clone());
            disamb
        };

        let host_layer = eff_ob.layer;
        let layer_acts = prep
            .capture
            .activations
            .get(&host_layer)
            .with_context(|| format!("missing layer {host_layer} in activations"))?;
        let pos_labels = positive_strata_for_scope(&sibling_strata, mount_policy, eff_ob.layer);
        let kept_pos = select_on_cursor_rows(
            &pos_labels,
            &eff_ob.positive_prompt_indices,
            positive_row_budget(d),
        );
        let pos_rows: Vec<Vec<f64>> = kept_pos
            .iter()
            .map(|&r| {
                layer_acts
                    .get(r)
                    .cloned()
                    .with_context(|| format!("pos row {r} out of bounds"))
            })
            .collect::<Result<_>>()?;
        let on_mat = StateMatrix::from_rows("on_cursor", &pos_rows)?;

        let res_layer = prep
            .capture
            .residuals
            .as_ref()
            .and_then(|m| m.get(&host_layer))
            .filter(|rows| !rows.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "compile requires observed pre-RMSNorm `residuals` at layer {host_layer}"
                )
            })?;
        let pos_res_rows: Vec<Vec<f64>> = kept_pos
            .iter()
            .map(|&r| {
                res_layer
                    .get(r)
                    .cloned()
                    .with_context(|| format!("res row {r} out of bounds"))
            })
            .collect::<Result<_>>()?;
        let pos_res_mat = StateMatrix::from_rows("pos_residuals", &pos_res_rows)?;

        let kept_set: BTreeSet<usize> = kept_pos.iter().copied().collect();
        let mut dedup_extra_pos: Vec<usize> = eff_ob
            .positive_prompt_indices
            .iter()
            .copied()
            .filter(|r| !kept_set.contains(r))
            .collect();
        dedup_extra_pos.sort_unstable();
        dedup_extra_pos.dedup();
        let extra_on_cursor_rows: Vec<Vec<f64>> = dedup_extra_pos
            .iter()
            .map(|&r| {
                layer_acts
                    .get(r)
                    .cloned()
                    .with_context(|| format!("extra pos row {r} out of bounds"))
            })
            .collect::<Result<_>>()?;

        let pos_set: BTreeSet<usize> = eff_ob.positive_prompt_indices.iter().copied().collect();
        let mut same_mode_sibling_rows: Vec<Vec<f64>> = Vec::new();
        if let Some(same_mode_set) = orient_modes.same_mode_positive_rows(
            mount_policy,
            eff_ob.layer,
            eff_ob.expected_mode,
        ) {
            eff_ob
                .negative_prompt_indices
                .retain(|r| !same_mode_set.contains(r));
            for &r in same_mode_set {
                if !pos_set.contains(&r) {
                    same_mode_sibling_rows.push(
                        layer_acts
                            .get(r)
                            .cloned()
                            .with_context(|| format!("same-mode pos row {r} out of bounds"))?,
                    );
                }
            }
        }
        let mut neg_class_by_row: BTreeMap<usize, usize> = BTreeMap::new();
        for &r in &eff_ob.negative_prompt_indices {
            if !pos_set.contains(&r) {
                neg_class_by_row.insert(r, STRATUM_EXPLICIT_NEG);
            }
        }
        for &r in &eff_ob.background_prompt_indices {
            if !pos_set.contains(&r) {
                neg_class_by_row.entry(r).or_insert(STRATUM_BACKGROUND);
            }
        }
        if let (MountPolicy::DynamicBank(CartridgeBank::OrientTrunk), Some(my_mode)) =
            (mount_policy, eff_ob.expected_mode)
        {
            for (s_idx, class) in orient_modes.cross_mode_positive_rows(eff_ob.layer, my_mode) {
                if !pos_set.contains(&s_idx) {
                    neg_class_by_row.entry(s_idx).or_insert(class);
                }
            }
        } else if let Some(sibs) = sibling_strata.get(&(mount_policy, eff_ob.layer)) {
            for (&s_idx, &class) in sibs {
                if !pos_set.contains(&s_idx) {
                    neg_class_by_row.entry(s_idx).or_insert(class);
                }
            }
        }
        let mut neg_rows: Vec<Vec<f64>> = Vec::with_capacity(neg_class_by_row.len());
        for &r in neg_class_by_row.keys() {
            neg_rows.push(
                layer_acts
                    .get(r)
                    .cloned()
                    .with_context(|| format!("neg row {r} out of bounds"))?,
            );
        }
        if let Some(ref bg_spec) = prep.background_activations {
            if let Some(extra) = bg_spec.rows_for_layer(host_layer) {
                neg_rows.extend(extra.iter().cloned());
            }
        }
        let off_mat = StateMatrix::from_rows("off_cursor", &neg_rows)?;

        let angle = ChordalAngleRad::try_new(if eff_ob.theta_rad == 0.0 {
            0.25
        } else {
            eff_ob.theta_rad
        })?;
        let organ_kind = eff_ob
            .organ
            .clone()
            .unwrap_or(ExplicitObligationOrgan::ResidualRotation);
        let locus = Locus::new();
        let organ = match organ_kind {
            ExplicitObligationOrgan::ProfiledMarginAssist{..} => bail!("margin-assist profile was not placed"),
            ExplicitObligationOrgan::MarginAssist {envelope,..} => {
                registry.bind_model_margin_assist(locus.into(),host_layer,*envelope,Some(&prep.model_family))?;
                Organ::MarginAssist{layer:host_layer,target_dir:eff_ob.v_target.clone(),angle}
            }
            ExplicitObligationOrgan::DeltaNetControl {
                target_deltanet_layer,
                flush_heads,
                lock_heads,
            } => {
                let dn = geom
                    .deltanet_layers
                    .get(&target_deltanet_layer)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "DeltaNetControl obligation {} missing geometry for target layer {}",
                            eff_ob.obligation_id,
                            target_deltanet_layer
                        )
                    })?;
                if flush_heads.is_empty() && lock_heads.is_empty() {
                    bail!(
                        "DeltaNetControl obligation {} must specify non-empty flush_heads or lock_heads",
                        eff_ob.obligation_id
                    );
                }
                if flush_heads
                    .iter()
                    .chain(&lock_heads)
                    .any(|&h| h >= dn.num_heads())
                {
                    bail!(
                        "DeltaNetControl obligation {} head index out of range for {} heads",
                        eff_ob.obligation_id,
                        dn.num_heads()
                    );
                }
                if flush_heads.iter().any(|h| lock_heads.contains(h)) {
                    bail!(
                        "DeltaNetControl obligation {} has overlapping flush_heads and lock_heads",
                        eff_ob.obligation_id
                    );
                }
                Organ::DeltaNetControl {
                    window: DeltaNetWindow::before_deltanet(LayerIndex::new(target_deltanet_layer))?,
                    actuation: DeltaNetActuation::DecayScrub {
                        flush_heads,
                        lock_heads,
                    },
                    angle,
                }
            }
            ExplicitObligationOrgan::SubmergedPointer {
                target_gqa_layer,
                pointer_heads,
                preserved_heads,
                passthrough_start,
                passthrough_end,
            } => {
                let gqa = geom.gqa_layers.get(&target_gqa_layer).ok_or_else(|| {
                    anyhow::anyhow!(
                        "SubmergedPointer obligation {} missing GQA geometry for target layer {}",
                        eff_ob.obligation_id,
                        target_gqa_layer
                    )
                })?;
                let pass_d = gqa.passthrough_dim();
                if passthrough_start >= passthrough_end || passthrough_end > pass_d {
                    bail!(
                        "SubmergedPointer obligation {} passthrough slice [{passthrough_start}..{passthrough_end}) invalid for passthrough_dim={pass_d}",
                        eff_ob.obligation_id
                    );
                }
                let scale = 1.0 / ((passthrough_end - passthrough_start) as f64).sqrt();
                let mut query_passthrough_delta = vec![0.0; pass_d];
                query_passthrough_delta[passthrough_start..passthrough_end].fill(scale);
                eff_ob.v_target.clear();
                let heads = HeadPartition::new(pointer_heads, preserved_heads, gqa.num_q_heads)?;
                Organ::SubmergedPointer {
                    window: GqaWindow::before_gqa(LayerIndex::new(target_gqa_layer))?,
                    actuation: PointerActuation::coupled_default(&heads, query_passthrough_delta)?,
                    angle,
                }
            }
            ExplicitObligationOrgan::ResidualRotation => {
                if eff_ob.v_target.is_empty() {
                    if let Some(geom) = prep.targets.geometry() {
                        if let Some(qk_spec) = geom.qk_layer_vectors.get(&host_layer) {
                            eff_ob.v_target = qk_spec.resolve_combined_direction_with_convention(
                                eff_ob.layer.get(),
                                d,
                                geom.rmsnorm_convention,
                            )?;
                        }
                    }
                }
                let unit_v = normalize_unit_vec(&eff_ob.v_target).ok_or_else(|| {
                    anyhow::anyhow!(
                        "ResidualRotation obligation {} at layer {} requires non-empty v_target or qk_layer_vectors[\"{host_layer}\"]",
                        eff_ob.obligation_id,
                        eff_ob.layer
                    )
                })?;
                eff_ob.v_target = unit_v.clone();
                Organ::ResidualRotation {
                    layer: host_layer,
                    target_dir: unit_v,
                    angle,
                }
            }
        };

        let nullspace_policy = match mount_policy {
            MountPolicy::PermanentStatic => NullspacePolicy::StrictZeroCone,
            MountPolicy::DynamicBank(_) => NullspacePolicy::BoundedSocSlack { max_l2_leak: 0.25 },
        };
        let eff_n_neg_for_scale =
            (off_mat.nrows() + same_mode_sibling_rows.len()).min(negative_row_budget(d) + 256);
        let base_gamma_within_cov = if mount_policy
            == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)
        {
            30.0
        } else {
            15.0
        };
        let solver_config = V2SolverConfig::scaled_with(
            &V2SolverConfig {
                g_pos_target: eff_ob.gate_target,
                g_pos_band: 0.22,
                g_neg_ceiling: eff_ob.gate_neg_target,
                bf16_neg_pad: 0.25,
                trust_radius: 42.0,
                gamma_within_cov: base_gamma_within_cov,
                extra_on_cursor_rows,
                same_mode_sibling_rows,
                nullspace_policy,
                ..V2SolverConfig::default()
            },
            d,
            on_mat.nrows(),
            eff_n_neg_for_scale,
        );

        let prior_layers: Vec<LayerIndex> = all_layers
            .iter()
            .copied()
            .filter(|&l| l < host_layer)
            .collect();
        let mut cap = LocusCapture::new(host_layer, on_mat, pos_res_mat, off_mat, solver_config);
        if let Some(ExplicitObligationOrgan::MarginAssist {captured_after_layers,..}) = &eff_ob.organ {
            if !prior_layers.iter().copied().eq(captured_after_layers.iter().copied()) {
                bail!("{} at {host_layer}: measured upstream layers {captured_after_layers:?} disagree with compiled predecessors {prior_layers:?}",eff_ob.obligation_id);
            }
        }
        if !prior_layers.is_empty() {
            cap = cap.after_upstream_layers(prior_layers);
        }
        registry.bind_locus(locus, cap);
        #[cfg(test)]
        loci_by_rule.insert(rule_name.clone(), (locus, host_layer));
        resolved_obligations_by_rule.insert(rule_name.clone(), eff_ob);

        let wire = locus
            .drives(organ)
            .mounted_on(HostSpan::new(mount_policy))
            .named(rule_name);
        wires_by_layer.entry(ob.layer).or_default().push(wire);
    }

    let mut stage_iter = wires_by_layer
        .into_values()
        .map(|ws| Circuit::try_all(ws).expect("non-empty layer stage"));
    let first_stage = stage_iter
        .next()
        .ok_or_else(|| anyhow::anyhow!("no obligations to compile"))?;
    let circuit = stage_iter.fold(first_stage, |acc, next| acc.then(next));

    Ok(ElaboratedCircuitInputs {
        circuit,
        registry,
        #[cfg(test)]
        loci_by_rule,
        geom,
        resolved_obligations_by_rule,
    })
}
