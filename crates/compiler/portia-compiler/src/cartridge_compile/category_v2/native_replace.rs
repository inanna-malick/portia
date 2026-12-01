//! Zero-widening `StaticPlacementMode::NativeSlotReplace` dormancy/ablation certification,
//! active replacement serialization, and native-slot control emission
//! (`cartridge_compile::category_v2::native_replace`).

use super::slot_fit::{merge_protection_subspaces, CompiledObligationRecord, NativeSlotDeltaNorm};
use super::spec::{lookup_rows, CategoryCompileOptions, NativeControlArtifact};
use crate::concolic::sham_c1::{
    compile_native_slot_sham_replace_spec, compile_vocab_patches_sham_c1,
    verify_deployed_bf16_native_sham_spec,
};
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::export_safetensors::{
    compute_native_base_triplet_sha256, WireNativeMlpReplaceSpecJson,
};
use crate::ir::lowered_plan::{
    LoweredCircuitPlan, SidecarBindingReceipt, SidecarRowMatrices,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{
    dot_f64, effective_rmsnorm_scale, l2_norm, silu_f64, StateMatrix,
};
use crate::solvers::swiglu::slot_ablation::{
    certify_native_slot_ablation, NativeSlotAblationCertificate,
};
use crate::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireCartridgeManifestJson,
};
use anyhow::{bail, Result};
use portia_core::RmsNormWeightConvention;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct HydratedNativeLayerBlock {
    pub block: DownstreamSwigluBlock,
    pub max_allowed_ablation_delta_l2: f64,
}

pub(super) fn hydrate_native_blocks_and_base_inter(
    spec: &CategoryCompileOptions,
    sc_mats: Option<&SidecarRowMatrices>,
    hidden_dim: usize,
    convention: RmsNormWeightConvention,
) -> Result<(BTreeMap<usize, HydratedNativeLayerBlock>, usize)> {
    let mut blocks = BTreeMap::new();
    for b in &spec.native_mlp_blocks {
        let l = b.layer_idx;
        let wg = StateMatrix::from_rows(
            "wg",
            &lookup_rows(sc_mats, &b.w_gate, &[format!("native_mlp.{l}.w_gate")]),
        )?;
        let wu = StateMatrix::from_rows(
            "wu",
            &lookup_rows(sc_mats, &b.w_up, &[format!("native_mlp.{l}.w_up")]),
        )?;
        let ps = if b.post_attn_norm_weight.is_empty() {
            vec![1.0; hidden_dim]
        } else {
            effective_rmsnorm_scale(convention, &b.post_attn_norm_weight)
        };
        let wdc_r = lookup_rows(
            sc_mats,
            &b.w_down_cols,
            &[format!("native_mlp.{l}.w_down_cols")],
        );
        let block = if !wdc_r.is_empty() {
            DownstreamSwigluBlock::try_new(l, ps, wg, wu, StateMatrix::from_rows("wdc", &wdc_r)?)?
        } else {
            let wdr = StateMatrix::from_rows(
                "wdr",
                &lookup_rows(sc_mats, &b.w_down_raw, &[format!("native_mlp.{l}.w_down")]),
            )?;
            DownstreamSwigluBlock::from_raw_weights(l, ps, wg, wu, &wdr)?
        };
        blocks.insert(
            l,
            HydratedNativeLayerBlock {
                block,
                max_allowed_ablation_delta_l2: b.max_allowed_ablation_delta_l2,
            },
        );
    }

    let block_inter = if let Some(first_entry) = blocks.values().next() {
        let m0 = first_entry.block.intermediate_size;
        for entry in blocks.values() {
            if entry.block.intermediate_size != m0 {
                bail!(
                    "inconsistent native_mlp_blocks intermediate_size ({} vs {m0})",
                    entry.block.intermediate_size
                );
            }
        }
        Some(m0)
    } else {
        None
    };
    if let (Some(exp_m), Some(blk_m)) = (spec.base_intermediate_size, block_inter) {
        if exp_m != blk_m {
            bail!(
                "spec base_intermediate_size ({exp_m}) != native_mlp_blocks intermediate_size ({blk_m})"
            );
        }
    }
    let base_inter = spec
        .base_intermediate_size
        .filter(|&m| m > 0)
        .or(block_inter.filter(|&m| m > 0))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "category_v2 compile requires explicit non-zero `base_intermediate_size` (or `native_mlp_blocks` witness)"
            )
        })?;

    Ok((blocks, base_inter))
}

pub(super) fn resolve_exact_native_slot_ablation(
    blk: &DownstreamSwigluBlock,
    cal_mat: &StateMatrix,
    explicit_slots: &[Option<usize>],
    max_allowed_delta_l2: f64,
) -> Result<(Vec<usize>, NativeSlotAblationCertificate), V2CompilerError> {
    const CTX: &str = "resolve_exact_native_slot_ablation";
    let k = explicit_slots.len();
    let m = blk.intermediate_size;
    let d = blk.hidden_dim;
    if k == 0 || k > m {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!("num_slots ({k}) must be in 1..={m}"),
        });
    }

    let mut reserved = BTreeSet::new();
    for &exp_opt in explicit_slots {
        if let Some(sj) = exp_opt {
            if sj >= m {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "explicit_native_slot_index {sj} out of bounds for layer {} intermediate_size {m}",
                        blk.layer_idx
                    ),
                });
            }
            if !reserved.insert(sj) {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "duplicate explicit_native_slot_index {sj} at layer {}",
                        blk.layer_idx
                    ),
                });
            }
        }
    }

    let all_ranked = if explicit_slots.iter().any(Option::is_none) {
        Some(certify_native_slot_ablation(
            blk,
            cal_mat,
            m,
            max_allowed_delta_l2,
        )?)
    } else {
        None
    };

    let mut s_idxs = Vec::with_capacity(k);
    let mut auto_cursor = 0usize;
    for &exp_opt in explicit_slots {
        if let Some(sj) = exp_opt {
            s_idxs.push(sj);
        } else {
            let ranked = all_ranked.as_ref().expect("ranked present when None exists");
            let mut chosen = None;
            while auto_cursor < ranked.candidate_slot_indices.len() {
                let cand = ranked.candidate_slot_indices[auto_cursor];
                auto_cursor += 1;
                if reserved.insert(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let sj = chosen.ok_or_else(|| V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!("exhausted native MLP slots at layer {}", blk.layer_idx),
            })?;
            s_idxs.push(sj);
        }
    }

    let n_rows = cal_mat.nrows();
    let col_norms: Vec<f64> = (0..m).map(|j| l2_norm(blk.w_down_cols.row(j))).collect();
    let mut acts = vec![0.0_f64; n_rows * m];
    let mut slot_worst_write = vec![0.0_f64; m];
    for r in 0..n_rows {
        let xr = cal_mat.row(r);
        let row_acts = &mut acts[r * m..(r + 1) * m];
        for j in 0..m {
            let act_rj = silu_f64(dot_f64(blk.w_gate.row(j), xr)) * dot_f64(blk.w_up.row(j), xr);
            row_acts[j] = act_rj;
            let write_l2 = act_rj.abs() * col_norms[j];
            if write_l2 > slot_worst_write[j] {
                slot_worst_write[j] = write_l2;
            }
        }
    }

    let per_slot_max_write_l2: Vec<f64> = s_idxs.iter().map(|&sj| slot_worst_write[sj]).collect();
    let mut joint_ablation_max_delta_l2 = 0.0_f64;
    let mut sum_delta_sq = 0.0_f64;
    let mut sum_full_sq = 0.0_f64;
    let mut sum_state_sq = 0.0_f64;
    let mut delta_vec = vec![0.0_f64; d];
    let mut full_vec = vec![0.0_f64; d];

    for r in 0..n_rows {
        let row_acts = &acts[r * m..(r + 1) * m];
        delta_vec.fill(0.0);
        for &j in &s_idxs {
            let a = row_acts[j];
            if a != 0.0 {
                for (dst, &cv) in delta_vec.iter_mut().zip(blk.w_down_cols.row(j).iter()) {
                    *dst += a * cv;
                }
            }
        }
        full_vec.fill(0.0);
        for (j, &a) in row_acts.iter().enumerate() {
            if a != 0.0 {
                for (dst, &cv) in full_vec.iter_mut().zip(blk.w_down_cols.row(j).iter()) {
                    *dst += a * cv;
                }
            }
        }
        let delta_l2 = l2_norm(&delta_vec);
        let full_l2 = l2_norm(&full_vec);
        let state_l2 = l2_norm(cal_mat.row(r));
        joint_ablation_max_delta_l2 = joint_ablation_max_delta_l2.max(delta_l2);
        sum_delta_sq += delta_l2 * delta_l2;
        sum_full_sq += full_l2 * full_l2;
        sum_state_sq += state_l2 * state_l2;
    }

    let inv_n = 1.0 / (n_rows.max(1) as f64);
    let rms_delta = (sum_delta_sq * inv_n).sqrt();
    let rms_full = (sum_full_sq * inv_n).sqrt();
    let rms_state = (sum_state_sq * inv_n).sqrt();
    let joint_ablation_rms_ratio = if rms_delta <= 1e-15 {
        0.0
    } else if rms_full > 1e-15 {
        rms_delta / rms_full
    } else {
        rms_delta / rms_state.max(1e-15)
    };
    let feasible_for_native_replace = joint_ablation_max_delta_l2 <= max_allowed_delta_l2;

    Ok((
        s_idxs.clone(),
        NativeSlotAblationCertificate {
            layer_idx: blk.layer_idx,
            candidate_slot_indices: s_idxs,
            per_slot_max_write_l2,
            joint_ablation_max_delta_l2,
            joint_ablation_rms_ratio,
            max_allowed_delta_l2,
            feasible_for_native_replace,
        },
    ))
}

pub(super) struct NativeEmitParams<'a> {
    pub placement_profile: Option<&'a crate::ir::PlacementProfileReceipt>,
    pub spec: &'a CategoryCompileOptions,
    pub plan: &'a LoweredCircuitPlan,
    pub model_family: &'a Option<String>,
    pub sc_rcpt: Option<&'a SidecarBindingReceipt>,
    pub hidden_dim: usize,
    pub base_inter: usize,
    pub is_qwen3_vocab: bool,
    pub q_protected: Option<&'a OrthonormalSubspace>,
    pub bisim_opt: &'a Option<WireBisimulationReceipt>,
    pub dev_neg_summary: Option<(f64, f64, usize)>,
    pub blocks: &'a BTreeMap<usize, HydratedNativeLayerBlock>,
    pub compiled: &'a [CompiledObligationRecord],
}

pub(super) struct NativeEmitOutcome {
    pub manifest: WireCartridgeManifestJson,
    pub native_replaced_slots: usize,
    pub annotations: serde_json::Map<String, serde_json::Value>,
    pub sham_c1: Option<NativeControlArtifact>,
    pub slot_ablations: Vec<NativeControlArtifact>,
    pub layer_selected_slots: BTreeMap<usize, Vec<usize>>,
    pub obligation_native_slot_indices: Vec<Option<usize>>,
}

pub(super) fn emit_native_slot_replacement_bundle(
    params: &NativeEmitParams<'_>,
) -> Result<NativeEmitOutcome> {
    let d = params.hidden_dim;
    let spec = params.spec;
    let compiled = params.compiled;

    let mut by_l: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, rec) in compiled.iter().enumerate() {
        by_l.entry(rec.obligation.layer_idx).or_default().push(i);
    }

    let mut wire_reps = Vec::new();
    let mut sham_reps = Vec::new();
    let mut sham_rcpts = Vec::new();
    let mut deployed_sham_audits = Vec::new();
    let mut certs = Vec::new();
    let mut layer_selected_slots: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut obligation_native_slot_indices: Vec<Option<usize>> = vec![None; compiled.len()];
    let mut total_rep = 0usize;

    for (l, idxs) in &by_l {
        let layer_entry = params
            .blocks
            .get(l)
            .ok_or_else(|| anyhow::anyhow!("missing native_mlp_blocks for layer {l}"))?;
        let blk = &layer_entry.block;
        let max_dl2 = layer_entry.max_allowed_ablation_delta_l2;

        let mut cal_r = Vec::new();
        let mut guard_r = Vec::new();
        for &i in idxs {
            let rec = &compiled[i];
            cal_r.extend((0..rec.on_cal_mat.nrows()).map(|r| rec.on_cal_mat.row(r).to_vec()));
            if let Some(ref o) = rec.off_mat {
                cal_r.extend((0..o.nrows()).map(|r| o.row(r).to_vec()));
            }
            if let Some(ref gm) = rec.guard_mat {
                guard_r.extend((0..gm.nrows()).map(|r| gm.row(r).to_vec()));
            }
        }
        let k = idxs.len();
        let explicit_slots: Vec<Option<usize>> = idxs
            .iter()
            .map(|&i| compiled[i].obligation.explicit_native_slot_index)
            .collect();
        let cal_mat = StateMatrix::from_rows("cal", &cal_r)?;
        let (s_idxs, mut cert) =
            resolve_exact_native_slot_ablation(blk, &cal_mat, &explicit_slots, max_dl2)?;
        if !cert.feasible_for_native_replace {
            bail!(
                "native slot ablation infeasible at layer {l} on slots {s_idxs:?} (joint_delta_l2={:.4} > max_allowed={max_dl2:.4})",
                cert.joint_ablation_max_delta_l2
            );
        }
        if !guard_r.is_empty() {
            let guard_mat = StateMatrix::from_rows("native_guard", &guard_r)?;
            let locked_slots: Vec<Option<usize>> = s_idxs.iter().copied().map(Some).collect();
            let (_, guard_cert) =
                resolve_exact_native_slot_ablation(blk, &guard_mat, &locked_slots, max_dl2)?;
            if !guard_cert.feasible_for_native_replace
                || !guard_cert.joint_ablation_max_delta_l2.is_finite()
                || guard_cert
                    .per_slot_max_write_l2
                    .iter()
                    .any(|&w| !w.is_finite() || w > max_dl2)
            {
                bail!(
                    "held-out guard native slot ablation infeasible at layer {l} on slots {s_idxs:?} (guard_joint_delta_l2={:.4} > max_allowed={max_dl2:.4})",
                    guard_cert.joint_ablation_max_delta_l2
                );
            }
            cert.joint_ablation_max_delta_l2 = cert
                .joint_ablation_max_delta_l2
                .max(guard_cert.joint_ablation_max_delta_l2);
            for (dst, &gw) in cert
                .per_slot_max_write_l2
                .iter_mut()
                .zip(&guard_cert.per_slot_max_write_l2)
            {
                *dst = dst.max(gw);
            }
        }
        layer_selected_slots.insert(*l, s_idxs.clone());
        certs.push(cert);

        let mut bg = Vec::with_capacity(k);
        let mut bu = Vec::with_capacity(k);
        let mut bd = Vec::with_capacity(k);
        let mut dg = Vec::with_capacity(k);
        let mut du = Vec::with_capacity(k);
        let mut dd = Vec::with_capacity(k);
        let mut g_f = vec![0.0_f32; k * d];
        let mut u_f = vec![0.0_f32; k * d];
        let mut d_f = vec![0.0_f32; d * k];

        for (sp, (&sj, &ci)) in s_idxs.iter().zip(idxs).enumerate() {
            obligation_native_slot_indices[ci] = Some(sj);
            let s = &compiled[ci].slot;
            let base = NativeSlotDeltaNorm::from_block_slot(blk, sj);
            let (d_g, d_u, d_d) = base.delta_triplets(s);
            for c in 0..d {
                g_f[sp * d + c] = s.w_gate[c].to_f32();
                u_f[sp * d + c] = s.w_up[c].to_f32();
                d_f[c * k + sp] = s.w_down[c].to_f32();
            }
            bg.push(base.w_gate_orig.to_vec());
            bu.push(base.w_up_orig.to_vec());
            bd.push(base.w_down_col_orig.to_vec());
            dg.push(d_g);
            du.push(d_u);
            dd.push(d_d);
        }
        let expected_base_sha =
            compute_native_base_triplet_sha256(*l, &s_idxs, d, &bg, &bu, &bd)?;
        if spec.emit_sham_c1_out.is_some() {
            let layer_ob_bases: Vec<Option<&OrthonormalSubspace>> = idxs
                .iter()
                .map(|&ci| compiled[ci].solver_opts.q_protected_gate.as_ref())
                .collect();
            let merged_layer_q =
                merge_protection_subspaces(d, params.q_protected, &layer_ob_bases)?;
            let eff_layer_q = merged_layer_q.as_ref().or(params.q_protected);
            let (ss, sr) = compile_native_slot_sham_replace_spec(
                *l,
                &s_idxs,
                &bg,
                &bu,
                &bd,
                &dg,
                &du,
                &dd,
                d,
                eff_layer_q,
                spec.control_seed,
            )?;
            let dep_audit = verify_deployed_bf16_native_sham_spec(
                *l,
                &s_idxs,
                &bg,
                &bu,
                &bd,
                &dg,
                &du,
                &dd,
                &ss,
                eff_layer_q,
            )?;
            let mut sham_wire = WireNativeMlpReplaceSpecJson::from(&ss);
            sham_wire.expected_base_triplet_sha256 = expected_base_sha.clone();
            sham_reps.push(sham_wire);
            sham_rcpts.push(sr);
            deployed_sham_audits.push(dep_audit);
        }
        wire_reps.push(WireNativeMlpReplaceSpecJson {
            layer_index: *l,
            slot_indices: s_idxs,
            gate_rows: g_f,
            up_rows: u_f,
            down_cols: d_f,
            expected_base_triplet_sha256: expected_base_sha,
        });
        total_rep += k;
    }

    let manifest = WireCartridgeManifestJson {
        compilation: None,
        placement_study: params.spec.placement_study,
        placement_profile: params.placement_profile.cloned(),
        header: params.model_family.as_ref().map(|fam| WireCartridgeHeader {
            model_family: fam.clone(),
            checkpoint_revision: spec.checkpoint_revision.clone(),
            capture_sha256: params
                .sc_rcpt
                .as_ref()
                .map(|r| r.logical_capture_sha256.clone()),
        }),
        model_id: params.model_family.clone(),
        checkpoint_compatibility: params
            .plan
            .topology
            .as_ref()
            .map(|t| t.compatibility.clone()),
        base_intermediate_size: params.base_inter,
        widened_slots: 0,
        native_slot_replacements: wire_reps.clone(),
        vocab_patches: spec.vocab_patches.clone(),
        bisimulation_receipt: params.bisim_opt.clone(),
        ..Default::default()
    };
    let mut doc = serde_json::Map::new();
    doc.insert("native_slot_ablation_certificates".into(), serde_json::to_value(&certs)?);
    if let Some((dn_mg, dn_zf, dn_rows)) = params.dev_neg_summary {
        doc.insert("dev_neg_max_gate_bf16".into(), serde_json::json!(dn_mg));
        doc.insert("dev_neg_exact_zero_fraction".into(), serde_json::json!(dn_zf));
        doc.insert("dev_neg_rows_checked".into(), serde_json::json!(dn_rows));
    }
    manifest.verify_schema_integrity_allowing_identity()?;

    let sham_c1 = if let Some(ref so) = spec.emit_sham_c1_out {
        let all_ob_bases: Vec<Option<&OrthonormalSubspace>> = compiled
            .iter()
            .map(|rec| rec.solver_opts.q_protected_gate.as_ref())
            .collect();
        let merged_all_q = merge_protection_subspaces(d, params.q_protected, &all_ob_bases)?;
        let eff_all_q = merged_all_q.as_ref().or(params.q_protected);
        let mut sham_m = manifest.clone();
        sham_m.bisimulation_receipt = None;
        if !spec.vocab_patches.is_empty() {
            let (sham_vp, vp_rcpt) = compile_vocab_patches_sham_c1(
                &spec.vocab_patches,
                &spec.base_vocab_rows,
                &spec.base_unembed_rows,
                params.is_qwen3_vocab,
                eff_all_q,
                spec.control_seed,
            )?;
            sham_m.vocab_patches = sham_vp;
            sham_rcpts.push(vp_rcpt);
        }
        sham_m.native_slot_replacements = sham_reps;
        let mut sd = serde_json::to_value(&sham_m)?;
        sd["sham_c1_receipts"] = serde_json::to_value(&sham_rcpts)?;
        sd["deployed_bf16_sham_receipts"] = serde_json::to_value(&deployed_sham_audits)?;
        Some(NativeControlArtifact::new(so, sd))
    } else {
        None
    };

    let mut slot_ablations = Vec::new();
    if let Some(ref abd) = spec.emit_slot_ablations_dir {
        for (ord, rec) in compiled.iter().enumerate() {
            let layer_idx = rec.obligation.layer_idx;
            let sj = obligation_native_slot_indices[ord].ok_or_else(|| {
                anyhow::anyhow!("missing selected native slot index for obligation {ord}")
            })?;
            let blk = &params
                .blocks
                .get(&layer_idx)
                .ok_or_else(|| anyhow::anyhow!("missing native_mlp_blocks for layer {layer_idx}"))?
                .block;
            let mut ab_reps = wire_reps.clone();
            let target_rep = ab_reps
                .iter_mut()
                .find(|r| r.layer_index == layer_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!("missing wire_reps entry for layer {layer_idx}")
                })?;
            let k = target_rep.slot_indices.len();
            let k_idx = target_rep
                .slot_indices
                .iter()
                .position(|&cand| cand == sj)
                .ok_or_else(|| {
                    anyhow::anyhow!("missing physical slot {sj} in wire_reps for layer {layer_idx}")
                })?;
            for c in 0..d {
                target_rep.gate_rows[k_idx * d + c] = blk.w_gate.row(sj)[c] as f32;
                target_rep.up_rows[k_idx * d + c] = blk.w_up.row(sj)[c] as f32;
                target_rep.down_cols[c * k + k_idx] = blk.w_down_cols.row(sj)[c] as f32;
            }
            let p = abd.join(format!("slot_ablation_{ord}.json"));
            let mut ab_m = manifest.clone();
            ab_m.bisimulation_receipt = None;
            ab_m.native_slot_replacements = ab_reps;
            let mut ad = serde_json::to_value(&ab_m)?;
            ad["obligation_id"] = serde_json::json!(rec.obligation.obligation_id);
            ad["layer_idx"] = serde_json::json!(layer_idx);
            ad["physical_slot"] = serde_json::json!(sj);
            ad["slot_ablation_metadata"] = serde_json::json!({
                "ablation_ordinal": ord,
                "obligation_id": rec.obligation.obligation_id,
                "layer_idx": layer_idx,
                "physical_slot": sj,
            });
            slot_ablations.push(NativeControlArtifact::new(p, ad));
        }
    }

    Ok(NativeEmitOutcome {
        manifest,
        native_replaced_slots: total_rep,
        annotations: doc,
        sham_c1,
        slot_ablations,
        layer_selected_slots,
        obligation_native_slot_indices,
    })
}
