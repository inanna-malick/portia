//! `ModelGeometryTables` (`DownstreamSwigluBlock`, `GqaPointerLayer`, `DeltaNetGateLayer`,
//! `W_U_top`) and compositional `Circuit` (`Organ::SubmergedPointer`, `Organ::DeltaNetControl`,
//! `Organ::SignedTernaryFork`) lowering (`compile_v2::geometry`).

use crate::compile::{
    ExplicitObligationOrgan, PipeSlotObligationSpec, DEFAULT_RESIDUAL_RADIUS_SCALE,
};
use crate::compile_v2::obligations::PreparedV2CompileSpec;
use crate::compile_v2::on_cursor::{
    positive_strata_for_scope, rule_strata_by_row, select_on_cursor_rows,
    sibling_strata_by_mount_layer,
};
use anyhow::{bail, Context, Result};
use portia_compiler::discovery::discover_and_project_anti_echo;
use portia_compiler::ir::{
    Circuit, DeltaNetActuation, DeltaNetWindow, GqaWindow, HeadPartition, HostSpan, Locus, Organ,
    PointerActuation,
};
use portia_compiler::lowering::{CaptureRegistry, LocusCapture, ModelGeometryTables};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{normalize_unit_vec, StateMatrix};
use portia_compiler::solvers::scale::positive_row_budget;
use portia_compiler::solvers::{NullspacePolicy, V2SolverConfig};
use portia_core::{LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

const STRATUM_EXPLICIT_NEG: usize = 1;
const STRATUM_BACKGROUND: usize = 2;

pub(crate) struct LoweredV2ProgramInputs {
    pub circuit: Circuit,
    pub registry: CaptureRegistry,
    #[cfg(test)]
    pub loci_by_rule: BTreeMap<String, (Locus, LayerIndex)>,
    pub geom: ModelGeometryTables,
    pub resolved_obligations_by_rule: BTreeMap<String, PipeSlotObligationSpec>,
}

pub(crate) fn build_v2_intent_and_geometry(
    prep: &PreparedV2CompileSpec,
) -> Result<LoweredV2ProgramInputs> {
    let d = prep.hidden_dim;
    let geom = crate::compile_v2::model_tables::populate_model_geometry_tables(prep)?;
    let sibling_strata = sibling_strata_by_mount_layer(prep)?;
    let rule_strata = rule_strata_by_row(prep);

    let all_layers: BTreeSet<LayerIndex> = prep
        .obligations
        .iter()
        .map(|ob| LayerIndex::new(ob.layer))
        .collect();
    let mut used_names = BTreeSet::new();
    let mut wires_by_layer: BTreeMap<usize, Vec<Circuit>> = BTreeMap::new();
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

        let layer_key = eff_ob.layer.to_string();
        let layer_acts = prep
            .capture
            .activations
            .get(&layer_key)
            .with_context(|| format!("missing layer {layer_key} in activations"))?;
        let pos_labels = positive_strata_for_scope(
            &sibling_strata,
            &rule_strata,
            mount_policy,
            eff_ob.layer,
        );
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

        let pos_res_rows: Vec<Vec<f64>> = if let Some(res_layer) = prep
            .capture
            .residuals
            .as_ref()
            .and_then(|m| m.get(&layer_key))
            .filter(|rows| !rows.is_empty())
        {
            kept_pos
                .iter()
                .map(|&r| {
                    res_layer
                        .get(r)
                        .cloned()
                        .with_context(|| format!("res row {r} out of bounds"))
                })
                .collect::<Result<_>>()?
        } else if prep.allow_synthetic {
            pos_rows
                .iter()
                .map(|row| row.iter().map(|&v| v * DEFAULT_RESIDUAL_RADIUS_SCALE).collect())
                .collect()
        } else {
            bail!(
                "production compile requires observed pre-RMSNorm `residuals` at layer {layer_key} \
                 (refusing synthetic 7.25x fallback when allow_synthetic_fixture_targets=false)"
            );
        };
        let pos_res_mat = StateMatrix::from_rows("pos_residuals", &pos_res_rows)?;

        let pos_set: BTreeSet<usize> = eff_ob.positive_prompt_indices.iter().copied().collect();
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
        if let Some(sibs) = sibling_strata.get(&(mount_policy, eff_ob.layer)) {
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
            if let Some(extra) = bg_spec.rows_for_layer(eff_ob.layer) {
                neg_rows.extend(extra.iter().cloned());
            }
        }
        let off_mat = StateMatrix::from_rows("off_cursor", &neg_rows)?;

        let host_layer = LayerIndex::new(eff_ob.layer);
        let angle = ChordalAngleRad::try_new(if eff_ob.theta_rad == 0.0 {
            0.25
        } else {
            eff_ob.theta_rad
        })?;
        let organ_kind = eff_ob
            .organ
            .clone()
            .unwrap_or(ExplicitObligationOrgan::ResidualRotation);
        let organ = match organ_kind {
            ExplicitObligationOrgan::DeltaNetControl {
                target_deltanet_layer,
                flush_heads,
                lock_heads,
            } => {
                let dn = geom.deltanet_layers.get(&target_deltanet_layer).ok_or_else(|| {
                    anyhow::anyhow!(
                        "DeltaNetControl obligation {} missing geometry for target layer {}",
                        eff_ob.obligation_id,
                        target_deltanet_layer
                    )
                })?;
                if flush_heads.is_empty() && lock_heads.is_empty() {
                    bail!("DeltaNetControl obligation {} must specify non-empty flush_heads or lock_heads", eff_ob.obligation_id);
                }
                if flush_heads.iter().chain(&lock_heads).any(|&h| h >= dn.num_heads) {
                    bail!("DeltaNetControl obligation {} head index out of range for {} heads", eff_ob.obligation_id, dn.num_heads);
                }
                if flush_heads.iter().any(|h| lock_heads.contains(h)) {
                    bail!("DeltaNetControl obligation {} has overlapping flush_heads and lock_heads", eff_ob.obligation_id);
                }
                Organ::DeltaNetControl {
                    window: DeltaNetWindow::before_deltanet(LayerIndex::new(target_deltanet_layer))?,
                    actuation: DeltaNetActuation::DecayScrub { flush_heads, lock_heads },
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
                    anyhow::anyhow!("SubmergedPointer obligation {} missing GQA geometry for target layer {}", eff_ob.obligation_id, target_gqa_layer)
                })?;
                let pass_d = gqa.passthrough_dim();
                if passthrough_start >= passthrough_end || passthrough_end > pass_d {
                    bail!("SubmergedPointer obligation {} passthrough slice [{passthrough_start}..{passthrough_end}) invalid for passthrough_dim={pass_d}", eff_ob.obligation_id);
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
                    if let Some(qk_spec) = prep
                        .targets
                        .geometry()
                        .as_ref()
                        .and_then(|g| g.qk_layer_vectors.get(&layer_key))
                    {
                        eff_ob.v_target = qk_spec.resolve_combined_direction(eff_ob.layer, d)?;
                    }
                }
                let unit_v = normalize_unit_vec(&eff_ob.v_target).ok_or_else(|| {
                    anyhow::anyhow!(
                        "ResidualRotation obligation {} at layer {} requires non-empty v_target or qk_layer_vectors[\"{layer_key}\"]",
                        eff_ob.obligation_id,
                        eff_ob.layer
                    )
                })?;
                if let Some(ds_block) = geom.downstream_mlps.get(&(eff_ob.layer + 1)) {
                    let (u_safe, _, _) = discover_and_project_anti_echo(
                        &rule_name,
                        ds_block,
                        &pos_res_mat,
                        &unit_v,
                        0.20,
                        32,
                    )?;
                    eff_ob.v_target = u_safe;
                } else {
                    eff_ob.v_target = unit_v.clone();
                }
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
        let solver_config = V2SolverConfig::scaled_with(
            &V2SolverConfig {
                g_pos_target: eff_ob.gate_target,
                g_pos_band: 0.20,
                g_neg_ceiling: eff_ob.gate_neg_target,
                bf16_neg_pad: 0.35,
                trust_radius: 36.0,
                nullspace_policy,
                ..V2SolverConfig::default()
            },
            d,
            on_mat.nrows(),
            off_mat.nrows(),
        );

        let locus = Locus::new();
        let prior_layers: Vec<LayerIndex> = all_layers
            .iter()
            .copied()
            .filter(|&l| l < host_layer)
            .collect();
        let mut cap = LocusCapture::new(host_layer, on_mat, pos_res_mat, off_mat, solver_config);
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

    Ok(LoweredV2ProgramInputs {
        circuit,
        registry,
        #[cfg(test)]
        loci_by_rule,
        geom,
        resolved_obligations_by_rule,
    })
}
