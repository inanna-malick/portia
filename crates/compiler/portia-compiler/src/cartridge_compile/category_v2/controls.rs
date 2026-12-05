//! `sham_c1`, `slot_ablation`, and stratified `label_permuted` control synthesis & emission
//! (`cartridge_compile::category_v2::controls`).

use super::native_replace::HydratedNativeLayerBlock;
use super::slot_fit::{
    compile_one_category_slot_with_options, mean_deployed_bf16_firing_l2,
    merge_protection_subspaces, stack_state_matrices, CategorySlotSolverOptions,
    CompiledObligationRecord, NativeSlotDeltaNorm,
};
use super::spec::{CategoryCompileOptions, NativeControlArtifact};
use crate::cartridge_compile::MountTarget;
use crate::concolic::label_permuted::{
    build_stratified_label_permuted_fit_split, certify_label_permuted_control_receipt,
    LabelPermutedControlReceipt, LabelPermutedValidity, TwinFamilyFitGroup,
};
use crate::concolic::sham_c1::{
    compile_placement_matched_sham_c1, compile_vocab_patches_sham_c1, ShamC1ControlReceipt,
    ShamC1PlacementSpec,
};
use crate::error::V2CompilerError;
use crate::export_safetensors::{
    compute_native_base_triplet_sha256, WireNativeMlpReplaceSpecJson,
};
use crate::ir::lowered_plan::CIRCUIT_PLAN_V2_SCHEMA_VERSION;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use crate::wire::{CompiledSlotBf16, WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{Context, Result};
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Zero out the `slot_ordinal`-th slot entry inside a widened [`WireCartridgeManifestJson`].
pub fn ablate_manifest_slot(
    manifest: &WireCartridgeManifestJson,
    slot_ordinal: usize,
) -> Result<WireCartridgeManifestJson, V2CompilerError> {
    let mut out = manifest.clone();
    out.bisimulation_receipt = None;
    let mut cur = 0usize;
    for entries in out
        .permanent_static
        .values_mut()
        .chain(out.banks.values_mut().flat_map(|m| m.values_mut()))
    {
        for e in entries.iter_mut() {
            let span = e.slot_span();
            if slot_ordinal < cur + span {
                let s = slot_ordinal - cur;
                e.w_gate[s].fill(0.0);
                e.w_up[s].fill(0.0);
                for wd_row in &mut e.w_down {
                    wd_row[s] = 0.0;
                }
                out.verify_schema_integrity()?;
                return Ok(out);
            }
            cur += span;
        }
    }
    Err(V2CompilerError::InvalidConfig {
        context: "ablate_manifest_slot",
        reason: format!("slot_ordinal {slot_ordinal} out of range 0..{cur}"),
    })
}

pub(super) struct LabelPermutedEvalContext<'a> {
    pub hidden_dim: usize,
    pub seed: u64,
    pub pos0_mat: Option<&'a StateMatrix>,
    pub extra_off_mat: Option<&'a StateMatrix>,
    pub guard_mat: Option<&'a StateMatrix>,
    pub dev_neg_mat: Option<&'a StateMatrix>,
    pub unit_dir: &'a [f64],
    pub write_scale: f64,
    pub req_exact_zero: bool,
    pub q_protected: Option<&'a OrthonormalSubspace>,
    pub solver_opts: Option<&'a CategorySlotSolverOptions>,
    pub native_slot_base: Option<NativeSlotDeltaNorm<'a>>,
    pub real_edit_frob: f64,
    pub real_pos_firing_mean: f64,
}

/// Compile a stratified label-permuted control slot and receipt (`concolic::label_permuted`).
#[allow(clippy::too_many_arguments)]
pub fn compile_label_permuted_control(
    groups: &[TwinFamilyFitGroup],
    d: usize,
    seed: u64,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
    real_edit_frob: f64,
    real_pos_firing_mean: f64,
) -> Result<(Option<CompiledSlotBf16>, LabelPermutedControlReceipt), V2CompilerError> {
    let ctx = LabelPermutedEvalContext {
        hidden_dim: d,
        seed,
        pos0_mat: None,
        extra_off_mat: None,
        guard_mat,
        dev_neg_mat: None,
        unit_dir,
        write_scale,
        req_exact_zero,
        q_protected,
        solver_opts: None,
        native_slot_base: None,
        real_edit_frob,
        real_pos_firing_mean,
    };
    compile_label_permuted_control_with_context(groups, &ctx)
}

pub(super) fn compile_label_permuted_control_with_context(
    groups: &[TwinFamilyFitGroup],
    ctx: &LabelPermutedEvalContext<'_>,
) -> Result<(Option<CompiledSlotBf16>, LabelPermutedControlReceipt), V2CompilerError> {
    let d = ctx.hidden_dim;
    if ctx.unit_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_label_permuted_control(unit_dir)",
            expected: d,
            actual: ctx.unit_dir.len(),
        });
    }
    if let Some(base) = ctx.native_slot_base {
        base.validate_dim("compile_label_permuted_control(native_slot_base)", d)?;
    }
    if let Some(p0) = ctx.pos0_mat {
        if p0.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(pos0_mat)",
                expected: d,
                actual: p0.hidden_dim(),
            });
        }
    }
    if let Some(eo) = ctx.extra_off_mat {
        if eo.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(extra_off_mat)",
                expected: d,
                actual: eo.hidden_dim(),
            });
        }
    }
    if let Some(gm) = ctx.guard_mat {
        if gm.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(guard_mat)",
                expected: d,
                actual: gm.hidden_dim(),
            });
        }
    }
    if let Some(dnm) = ctx.dev_neg_mat {
        if dnm.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(dev_neg_mat)",
                expected: d,
                actual: dnm.hidden_dim(),
            });
        }
    }
    if let Some(qp) = ctx.q_protected {
        if qp.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "compile_label_permuted_control(q_protected)",
                expected: d,
                actual: qp.hidden_dim(),
            });
        }
    }

    let (perm_pos, perm_neg, reversed_ids) =
        build_stratified_label_permuted_fit_split(groups, d, ctx.seed)?;
    let perm_off = match ctx.extra_off_mat {
        Some(eo) => stack_state_matrices(
            "compile_label_permuted_control(perm_neg_union_extra_off)",
            &perm_neg,
            eo,
        )?,
        None => perm_neg,
    };
    let perm_on_cal = match ctx.pos0_mat {
        Some(p0) => stack_state_matrices(
            "compile_label_permuted_control(pos0_union_perm_pos)",
            p0,
            &perm_pos,
        )?,
        None => perm_pos.clone(),
    };
    let default_opts = CategorySlotSolverOptions::default();
    let eff_opts = ctx.solver_opts.unwrap_or(&default_opts);
    let attempt = compile_one_category_slot_with_options(
        "label_permuted_control",
        0,
        ctx.pos0_mat,
        &perm_pos,
        Some(&perm_off),
        ctx.guard_mat,
        ctx.dev_neg_mat,
        ctx.unit_dir,
        ctx.write_scale,
        ctx.req_exact_zero,
        ctx.q_protected,
        eff_opts,
    );
    match attempt {
        Ok((slot, ..)) => {
            let p_norm =
                NativeSlotDeltaNorm::deployed_bf16_edit_frobenius_norm(&slot, ctx.native_slot_base);
            let p_fire = mean_deployed_bf16_firing_l2(&perm_on_cal, &slot)?;
            let rcpt = certify_label_permuted_control_receipt(
                ctx.seed,
                groups.len(),
                reversed_ids,
                ctx.real_edit_frob,
                Some(p_norm),
                ctx.real_pos_firing_mean,
                p_fire,
            );
            Ok((Some(slot), rcpt))
        }
        Err(
            V2CompilerError::InfeasibleDiode { .. }
            | V2CompilerError::CarrierInfeasible { .. }
            | V2CompilerError::InfeasibleTernaryUp { .. }
            | V2CompilerError::SvdConvergence { .. }
            | V2CompilerError::InsufficientFreeFiberRadius { .. }
            | V2CompilerError::MandatoryForbiddenRankExceeded { .. },
        ) => {
            let rcpt = certify_label_permuted_control_receipt(
                ctx.seed,
                groups.len(),
                reversed_ids,
                ctx.real_edit_frob,
                None,
                ctx.real_pos_firing_mean,
                0.0,
            );
            Ok((None, rcpt))
        }
        Err(e) => Err(e),
    }
}

fn infeasible_control_receipt_path(lpo: &Path) -> PathBuf {
    let stem = lpo
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("label_permuted");
    lpo.with_file_name(format!("{stem}.infeasible_receipt.json"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_widened_sham_c1_manifest(
    manifest: &WireCartridgeManifestJson,
    widened_slots: usize,
    hidden_dim: usize,
    spec: &CategoryCompileOptions,
    is_qwen3_vocab: bool,
    q_protected: Option<&OrthonormalSubspace>,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    compiled: &[CompiledObligationRecord],
    sham_out: &Path,
) -> Result<NativeControlArtifact> {
    let mut ob_gate_bases: Vec<Option<&OrthonormalSubspace>> = compiled
        .iter()
        .map(|rec| rec.solver_opts.q_protected_gate.as_ref())
        .collect();
    ob_gate_bases.push(w_u_top_basis);
    let merged_q_prot = merge_protection_subspaces(hidden_dim, q_protected, &ob_gate_bases)?;
    let eff_q_prot = merged_q_prot.as_ref().or(q_protected);

    let mut slot_only_m = manifest.clone();
    slot_only_m.vocab_patches.clear();
    slot_only_m.bisimulation_receipt = None;
    let mut sham_rcpts = Vec::new();
    let mut sham_m = if widened_slots > 0
        && (!slot_only_m.permanent_static.is_empty() || !slot_only_m.banks.is_empty())
    {
        let (sm, _, sr) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::WidenedSwiglu {
                active_manifest: Box::new(slot_only_m),
            },
            eff_q_prot,
            spec.control_seed,
        )?;
        sham_rcpts.push(sr);
        sm.context("missing sham manifest")?
    } else {
        slot_only_m
    };
    if !spec.vocab_patches.is_empty() {
        let (sham_vp, vp_rcpt) = compile_vocab_patches_sham_c1(
            &spec.vocab_patches,
            &spec.base_vocab_rows,
            &spec.base_unembed_rows,
            is_qwen3_vocab,
            eff_q_prot,
            spec.control_seed,
        )?;
        sham_m.vocab_patches = sham_vp;
        sham_rcpts.push(vp_rcpt);
    }
    sham_m.verify_compiled_circuit_integrity()?;
    let combined_rcpt = ShamC1ControlReceipt {
        seed: spec.control_seed,
        placement_kind: if sham_rcpts.len() == 1 {
            sham_rcpts[0].placement_kind.clone()
        } else {
            "widened_swiglu_and_vocab".to_string()
        },
        target_frobenius_norm: sham_rcpts
            .iter()
            .map(|r| r.target_frobenius_norm.powi(2))
            .sum::<f64>()
            .sqrt(),
        emitted_frobenius_norm: sham_rcpts
            .iter()
            .map(|r| r.emitted_frobenius_norm.powi(2))
            .sum::<f64>()
            .sqrt(),
        max_cosine_with_active: sham_rcpts
            .iter()
            .map(|r| r.max_cosine_with_active)
            .fold(0.0, f64::max),
        protected_subspace_leak_l2: sham_rcpts
            .iter()
            .map(|r| r.protected_subspace_leak_l2.powi(2))
            .sum::<f64>()
            .sqrt(),
    };
    let mut sd = serde_json::to_value(&sham_m)?;
    sd["sham_c1_receipt"] = serde_json::to_value(&combined_rcpt)?;
    sd["sham_c1_receipts"] = serde_json::to_value(&sham_rcpts)?;
    sd["protected_subspace_rank"] = serde_json::json!(eff_q_prot.map_or(0, OrthonormalSubspace::rank));
    Ok(NativeControlArtifact::new(sham_out, sd))
}

pub(super) fn emit_widened_slot_ablations(
    manifest: &WireCartridgeManifestJson,
    compiled: &[CompiledObligationRecord],
    obligation_physical_slots: &[usize],
    ablations_dir: &Path,
) -> Result<Vec<NativeControlArtifact>> {
    let mut ab_outs = Vec::with_capacity(compiled.len());
    for (ord, rec) in compiled.iter().enumerate() {
        let layer_idx = rec.obligation.layer_idx;
        let physical_slot = *obligation_physical_slots.get(ord).ok_or_else(|| {
            anyhow::anyhow!("missing physical_slot for widened obligation {ord}")
        })?;
        let mut ab_m = manifest.clone();
        ab_m.bisimulation_receipt = None;
        let lk = LayerIndex::new(layer_idx);
        let entries_mut = match rec
            .obligation
            .mount
            .as_ref()
            .map_or(MountPolicy::PermanentStatic, MountTarget::policy)
        {
            MountPolicy::PermanentStatic => ab_m.permanent_static.get_mut(&lk),
            MountPolicy::DynamicBank(b) => ab_m
                .banks
                .get_mut(&WireBankKey(b))
                .and_then(|m| m.get_mut(&lk)),
        }
        .ok_or_else(|| {
            anyhow::anyhow!(
                "missing layer {layer_idx} entries in widened manifest for obligation {:?}",
                rec.obligation.obligation_id
            )
        })?;
        let mut zeroed = false;
        let ab_span = if rec.stance_sod_pair.is_some() { 2usize } else { 1usize };
        for e in entries_mut.iter_mut() {
            if physical_slot >= e.slot_lo && physical_slot + ab_span <= e.slot_hi {
                for s in (physical_slot - e.slot_lo)..(physical_slot - e.slot_lo + ab_span) {
                    e.w_gate[s].fill(0.0);
                    e.w_up[s].fill(0.0);
                    for wd_row in &mut e.w_down {
                        wd_row[s] = 0.0;
                    }
                }
                zeroed = true;
                break;
            }
        }
        anyhow::ensure!(
            zeroed,
            "failed locating physical_slot {physical_slot} at layer {layer_idx} for obligation {:?}",
            rec.obligation.obligation_id
        );
        ab_m.verify_schema_integrity()?;
        let mut ad = serde_json::to_value(&ab_m)?;
        ad["obligation_id"] = serde_json::json!(rec.obligation.obligation_id);
        ad["layer_idx"] = serde_json::json!(layer_idx);
        ad["physical_slot"] = serde_json::json!(physical_slot);
        ad["slot_ablation_metadata"] = serde_json::json!({
            "ablation_ordinal": ord,
            "obligation_id": rec.obligation.obligation_id,
            "layer_idx": layer_idx,
            "physical_slot": physical_slot,
        });
        let p = ablations_dir.join(format!("slot_ablation_{ord}.json"));
        ab_outs.push(NativeControlArtifact::new(p, ad));
    }
    Ok(ab_outs)
}

pub(super) struct LabelPermutedBundleParams<'a> {
    pub spec: &'a CategoryCompileOptions,
    pub stratum_filter: Option<&'a str>,
    pub hidden_dim: usize,
    pub base_inter: usize,
    pub is_native: bool,
    pub is_qwen3_vocab: bool,
    pub q_protected: Option<&'a OrthonormalSubspace>,
    pub real_mean_pos_firing: f64,
    pub compiled: &'a [CompiledObligationRecord],
    pub blocks: &'a BTreeMap<usize, HydratedNativeLayerBlock>,
    pub native_layer_slots: &'a BTreeMap<usize, Vec<usize>>,
    pub obligation_native_slot_indices: &'a [Option<usize>],
    pub active_manifest: &'a WireCartridgeManifestJson,
    pub lpo: &'a Path,
}

pub(super) fn emit_label_permuted_control_bundle(
    params: &LabelPermutedBundleParams<'_>,
) -> Result<NativeControlArtifact> {
    let _ = params.is_qwen3_vocab;
    let lpo = params.lpo;
    let spec = params.spec;
    let compiled = params.compiled;
    let d = params.hidden_dim;

    let mut perm_slots: Vec<Option<CompiledSlotBf16>> = Vec::with_capacity(compiled.len());
    let mut lp_rcpts: Vec<LabelPermutedControlReceipt> = Vec::with_capacity(compiled.len());

    for (ord, rec) in compiled.iter().enumerate() {
        let base_groups: Vec<TwinFamilyFitGroup> = spec
            .twin_groups_at(rec.obligation.layer_idx)
            .iter()
            .filter(|g| params.stratum_filter.is_none_or(|sf| g.stratum_key == sf))
            .cloned()
            .collect();
        let ob_groups: Vec<TwinFamilyFitGroup> = if let Some(ref ob_s) = rec.obligation.stratum {
            let scoped: Vec<TwinFamilyFitGroup> = base_groups
                .iter()
                .filter(|g| &g.stratum_key == ob_s)
                .cloned()
                .collect();
            if scoped.len() >= 2 {
                scoped
            } else {
                base_groups.clone()
            }
        } else {
            base_groups.clone()
        };
        let ob_seed = if ord == 0 {
            spec.control_seed
        } else {
            spec.control_seed ^ (ord as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        };
        let native_slot_base = if params.is_native {
            let sj = params.obligation_native_slot_indices[ord].ok_or_else(|| {
                anyhow::anyhow!("missing selected native slot index for obligation {ord}")
            })?;
            let layer_entry = params
                .blocks
                .get(&rec.obligation.layer_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing native_mlp_blocks for layer {}",
                        rec.obligation.layer_idx
                    )
                })?;
            Some(NativeSlotDeltaNorm::from_block_slot(&layer_entry.block, sj))
        } else {
            None
        };
        let ob_real_frob =
            NativeSlotDeltaNorm::deployed_bf16_edit_frobenius_norm(&rec.slot, native_slot_base);
        let eval_ctx = LabelPermutedEvalContext {
            hidden_dim: d,
            seed: ob_seed,
            pos0_mat: rec.pos0_opt_mat.as_ref(),
            extra_off_mat: rec.extra_off_mat.as_ref(),
            guard_mat: rec.guard_mat.as_ref(),
            dev_neg_mat: rec.dev_neg_mat.as_ref(),
            unit_dir: &rec.conditioned_dir,
            write_scale: rec.write_scale,
            req_exact_zero: rec.req_exact_zero,
            q_protected: params.q_protected,
            solver_opts: Some(&rec.solver_opts),
            native_slot_base,
            real_edit_frob: ob_real_frob,
            real_pos_firing_mean: rec.mean_pos_firing.max(params.real_mean_pos_firing * 1e-6),
        };
        let (ps_opt, rcpt) = compile_label_permuted_control_with_context(&ob_groups, &eval_ctx)?;
        perm_slots.push(ps_opt);
        lp_rcpts.push(rcpt);
    }

    let vocab_patches_disposition = if spec.vocab_patches.is_empty() {
        "none"
    } else {
        "preserved_active_for_single_axis_label_control"
    };
    let intervention_meta = serde_json::json!({
        "firing_audit_precision": "deployed_bf16",
        "edit_norm_precision": "deployed_bf16",
        "writer_direction_policy": "preserved_conditioned_readout",
        "vocab_patches_count": spec.vocab_patches.len(),
        "vocab_patches_preserved_verbatim": !spec.vocab_patches.is_empty(),
        "vocab_patches_disposition": vocab_patches_disposition,
        "base_vocab_rows_supplied": !spec.base_vocab_rows.is_empty(),
    });

    let non_deployable_count = perm_slots
        .iter()
        .zip(&lp_rcpts)
        .filter(|(ps_opt, rcpt)| {
            ps_opt.is_none() || rcpt.validity != LabelPermutedValidity::ActiveValidControl
        })
        .count();

    if perm_slots.is_empty() || non_deployable_count > 0 {
        let rcpt_path = infeasible_control_receipt_path(lpo);
        let infeasible_count = perm_slots.iter().filter(|s| s.is_none()).count();
        let infeasible_doc = serde_json::json!({
            "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
            "status": "infeasible_label_permuted_control",
            "deployable_manifest": false,
            "requested_out_json": lpo,
            "obligations_total": compiled.len(),
            "obligations_infeasible": infeasible_count,
            "obligations_non_deployable": non_deployable_count,
            "label_permuted_receipt": lp_rcpts.first(),
            "label_permuted_receipts": lp_rcpts,
            "label_permuted_intervention_metadata": intervention_meta,
        });
        return Ok(NativeControlArtifact { path: rcpt_path, document: infeasible_doc, superseded_path: Some(lpo.to_owned()) });
    }

    let stale_rcpt = infeasible_control_receipt_path(lpo);
    let resolved_perm: Vec<CompiledSlotBf16> = perm_slots
        .into_iter()
        .map(|s| s.expect("verified Some"))
        .collect();
    // Preserve `spec.vocab_patches` consistently across all label-permuted controls (never
    // silently dropping `vocab_patches` when `base_vocab_rows` is absent or confounding a second
    // intervention axis alongside label reversal).
    let active_m = params.active_manifest;
    let mut pm = WireCartridgeManifestJson {
        compilation: None,
        placement_study: active_m.placement_study,
        placement_profile: active_m.placement_profile.clone(),
        header: active_m.header.clone(),
        model_id: active_m.model_id.clone(),
        checkpoint_compatibility: active_m.checkpoint_compatibility.clone(),
        base_intermediate_size: active_m.base_intermediate_size,
        widened_slots: active_m.widened_slots,
        vocab_patches: spec.vocab_patches.clone(),
        ..Default::default()
    };
    let mut lpd = if params.is_native {
        let mut by_l: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, rec) in compiled.iter().enumerate() {
            by_l.entry(rec.obligation.layer_idx).or_default().push(i);
        }
        let mut lp_reps = Vec::with_capacity(by_l.len());
        for (l, idxs) in &by_l {
            let s_idxs = params
                .native_layer_slots
                .get(l)
                .cloned()
                .unwrap_or_else(|| (0..idxs.len()).collect());
            let k = idxs.len();
            let mut g_f = vec![0.0_f32; k * d];
            let mut u_f = vec![0.0_f32; k * d];
            let mut d_f = vec![0.0_f32; d * k];
            for (sp, &ci) in idxs.iter().enumerate() {
                let ps = &resolved_perm[ci];
                for c_idx in 0..d {
                    g_f[sp * d + c_idx] = ps.w_gate[c_idx].to_f32();
                    u_f[sp * d + c_idx] = ps.w_up[c_idx].to_f32();
                    d_f[c_idx * k + sp] = ps.w_down[c_idx].to_f32();
                }
            }
            let expected_base_triplet_sha256 = if let Some(layer_entry) = params.blocks.get(l) {
                let blk = &layer_entry.block;
                let mut bg = Vec::with_capacity(s_idxs.len());
                let mut bu = Vec::with_capacity(s_idxs.len());
                let mut bd = Vec::with_capacity(s_idxs.len());
                for &sj in &s_idxs {
                    bg.push(blk.w_gate.row(sj).to_vec());
                    bu.push(blk.w_up.row(sj).to_vec());
                    bd.push(blk.w_down_cols.row(sj).to_vec());
                }
                compute_native_base_triplet_sha256(*l, &s_idxs, d, &bg, &bu, &bd)?
            } else {
                String::new()
            };
            lp_reps.push(WireNativeMlpReplaceSpecJson {
                layer_index: *l,
                slot_indices: s_idxs,
                gate_rows: g_f,
                up_rows: u_f,
                down_cols: d_f,
                expected_base_triplet_sha256,
            });
        }
        let mut doc = serde_json::to_value(&pm)?;
        doc["native_slot_replacements"] = serde_json::to_value(&lp_reps)?;
        doc
    } else {
        let mut next_by_l = BTreeMap::new();
        for (ci, rec) in compiled.iter().enumerate() {
            let rel = {
                let e = next_by_l.entry(rec.obligation.layer_idx).or_insert(0usize);
                let v = *e;
                *e += 1;
                v
            };
            let mut ps = resolved_perm[ci].clone();
            ps.slot_offset = rel;
            let entry = WireSlotEntryJson::from_contiguous_slots(&[ps], params.base_inter)?;
            let lk = LayerIndex::new(rec.obligation.layer_idx);
            match rec
                .obligation
                .mount
                .as_ref()
                .map_or(MountPolicy::PermanentStatic, MountTarget::policy)
            {
                MountPolicy::PermanentStatic => {
                    pm.permanent_static.entry(lk).or_default().push(entry)
                }
                MountPolicy::DynamicBank(b) => pm
                    .banks
                    .entry(WireBankKey(b))
                    .or_default()
                    .entry(lk)
                    .or_default()
                    .push(entry),
            }
        }
        pm.verify_schema_integrity()?;
        serde_json::to_value(&pm)?
    };
    lpd["label_permuted_receipt"] = serde_json::to_value(&lp_rcpts[0])?;
    lpd["label_permuted_receipts"] = serde_json::to_value(&lp_rcpts)?;
    lpd["label_permuted_intervention_metadata"] = intervention_meta;
    Ok(NativeControlArtifact { path: lpo.to_owned(), document: lpd, superseded_path: Some(stale_rcpt) })
}
