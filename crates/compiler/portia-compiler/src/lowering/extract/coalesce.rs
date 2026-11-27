//! Lie-algebra $\mathfrak{so}(d)$ generator coalescer (`lowering::coalesce`).
//!
//! Sums co-triggered, co-mounted, co-inhibited same-layer leaf generators in $T_{\mathbf{h}} S^{d-1}$,
//! deduplicates shared `(GqaWindow, head)` gate pullbacks idempotently (`max_m θ_m`), projects onto
//! the tiered intersection of all member nullspaces, emits **`0` slots** on exact cancellation
//! ($\|\Omega_{\text{raw}}\|_2 \le 10^{-12}$), fails closed on `> 1.40 rad` pileup, and lowers the
//! entire equivalence class into **one** 2-slot `SubmergedFiberFrame` Stiefel pair.

use crate::concolic::ConcolicDiodeLens;
use crate::error::V2CompilerError;
use crate::ir::regalloc::{AllocatedCoalescedGroup, AllocatedWireLeaf};
use crate::ir::GqaWindow;
use crate::lowering::audit::organ::{run_post_bf16_pending_audit, PendingOrganAudit};
use crate::lowering::extract::rule_worker::{
    extract_leaf_generator, CompiledGroupArtifact, PrebuiltBusCodebook,
};
use crate::lowering::tables::{CaptureRegistry, ModelGeometryTables};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{l2_norm, normalize_unit_vec, StateMatrix};
use crate::solvers::swiglu::ternary::compile_coupled_ternary_pair;
use crate::wire::WireSlotEntryJson;
use portia_core::LayerIndex;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

const LIE_EXACT_CANCELLATION_TOL: f64 = 1e-12;

/// Merge member forbidden subspaces into a tiered orthonormal basis, failing closed with
/// [`V2CompilerError::MandatoryForbiddenRankExceeded`] if mandatory `priority_cols` exceed
/// `hidden_dim - 4`, and returning `(q_union, truncated_optional_tail_cols)`.
pub fn build_union_forbidden_subspace(
    rule: &str,
    hidden_dim: usize,
    subspaces: &[OrthonormalSubspace],
) -> Result<(Option<OrthonormalSubspace>, usize), V2CompilerError> {
    if subspaces.is_empty() {
        return Ok((None, 0));
    }
    let hard_ceiling = hidden_dim.saturating_sub(4);
    let mut hi_parts: Vec<OrthonormalSubspace> = Vec::new();
    let mut tail_parts: Vec<OrthonormalSubspace> = Vec::new();
    let mut max_rank = 0usize;

    for q in subspaces {
        if q.rank() == 0 {
            continue;
        }
        if q.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "build_union_forbidden_subspace",
                expected: hidden_dim,
                actual: q.hidden_dim(),
            });
        }
        max_rank = max_rank.max(q.rank());
        let p_cols = q.priority_cols().min(q.rank());
        let svs = q.singular_values();
        if p_cols > 0 {
            let mut cm = Vec::with_capacity(p_cols * hidden_dim);
            for col in 0..p_cols {
                cm.extend_from_slice(q.basis_col(col));
            }
            hi_parts.push(OrthonormalSubspace::from_orthonormal_parts(
                hidden_dim,
                cm,
                svs[..p_cols].to_vec(),
                true,
            ));
        }
        if p_cols < q.rank() {
            let rem = q.rank() - p_cols;
            let mut cm = Vec::with_capacity(rem * hidden_dim);
            for col in p_cols..q.rank() {
                cm.extend_from_slice(q.basis_col(col));
            }
            tail_parts.push(OrthonormalSubspace::from_orthonormal_parts(
                hidden_dim,
                cm,
                svs[p_cols..].to_vec(),
                false,
            ));
        }
    }
    if hi_parts.is_empty() && tail_parts.is_empty() {
        return Ok((None, 0));
    }

    let hi_refs: Vec<&OrthonormalSubspace> = hi_parts.iter().collect();
    let q_hi =
        OrthonormalSubspace::union_bases("coalesce_mandatory_hi", hidden_dim, &hi_refs, hidden_dim)?;
    if q_hi.rank() > hard_ceiling {
        return Err(V2CompilerError::MandatoryForbiddenRankExceeded {
            rule: rule.to_string(),
            mandatory_rank: q_hi.rank(),
            max_rank: hard_ceiling,
        });
    }
    if tail_parts.is_empty() {
        return Ok((Some(q_hi), 0));
    }
    if subspaces.len() == 1 && q_hi.rank() == 0 && subspaces[0].rank() <= hard_ceiling {
        return Ok((Some(subspaces[0].clone()), 0));
    }

    let mut perp_rows = Vec::new();
    let mut kept_rows = 0usize;
    for t in &tail_parts {
        for c in 0..t.rank() {
            let p = q_hi.project_out(t.basis_col(c));
            if l2_norm(&p) > 1e-6 {
                perp_rows.extend_from_slice(&p);
                kept_rows += 1;
            }
        }
    }
    let raw_tail_rank = if kept_rows == 0 {
        0
    } else {
        let mat =
            StateMatrix::try_new("coalesce_optional_tail", kept_rows, hidden_dim, perp_rows)?;
        OrthonormalSubspace::from_row_space_svd("coalesce_optional_tail", &mat, 1e-5, hidden_dim)?
            .rank()
    };

    let tail_refs: Vec<&OrthonormalSubspace> = tail_parts.iter().collect();
    let budget = (hidden_dim.saturating_sub(24))
        .max(max_rank)
        .max(q_hi.rank())
        .min(hard_ceiling);
    let hi_slice: &[&OrthonormalSubspace] = if q_hi.rank() > 0 { &[&q_hi] } else { &[] };
    let q_union = OrthonormalSubspace::tiered_union(
        "coalesce_union_forbidden",
        hidden_dim,
        hi_slice,
        &[],
        &tail_refs,
        budget,
    )?;
    let kept_tail_rank = q_union.rank().saturating_sub(q_hi.rank());
    Ok((Some(q_union), raw_tail_rank.saturating_sub(kept_tail_rank)))
}

pub(crate) fn compile_coalesced_group(
    group: &AllocatedCoalescedGroup,
    all_wires: &[AllocatedWireLeaf],
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    bus_codebooks: &BTreeMap<NonZeroU64, PrebuiltBusCodebook>,
    build_concolic_lenses: bool,
) -> Result<CompiledGroupArtifact, V2CompilerError> {
    let host_layer = LayerIndex::new(group.host_mlp_layer);
    let cap = registry.resolve(group.trigger, host_layer)?;
    let d = cap.on_cursor_pre_mlp.hidden_dim();

    let mut neg_blocks: Vec<&StateMatrix> = vec![&cap.off_cursor_pre_mlp];
    for inh in &group.inhibited_by {
        let high_cap = registry.resolve(inh.trigger, inh.layer)?;
        neg_blocks.push(&high_cap.on_cursor_pre_mlp);
    }
    let merged_off = StateMatrix::vstack("coalesced_off_cursor", &neg_blocks)?.quantize_bf16();

    let mut member_labels = Vec::with_capacity(group.member_wire_indices.len());
    let mut mode_grammar_entries = Vec::new();
    let mut subspaces = Vec::new();
    let mut pending_audits = Vec::with_capacity(group.member_wire_indices.len());
    let mut omega_raw = vec![0.0_f64; d];
    let mut gate_dedup: BTreeMap<(GqaWindow, usize), (f64, f64, Vec<f64>)> = BTreeMap::new();

    for &w_idx in &group.member_wire_indices {
        let alloc = &all_wires[w_idx];
        let ext = extract_leaf_generator(alloc, cap, registry, geom, bus_codebooks)?;
        member_labels.push(ext.leaf_label);
        if let Some(mg) = ext.mode_grammar_entry {
            mode_grammar_entries.push(mg);
        }
        if let Some((dir, signed_theta)) = ext.additive_vec {
            if dir.len() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "compile_coalesced_group(additive_vec)",
                    expected: d,
                    actual: dir.len(),
                });
            }
            for (dst, &src) in omega_raw.iter_mut().zip(&dir) {
                *dst += signed_theta * src;
            }
        }
        for (key, sign, gate_theta, pb_vec) in ext.shared_gates {
            let signed_gate = sign * gate_theta;
            let entry = gate_dedup.entry(key).or_insert_with(|| (0.0, 0.0, pb_vec));
            if signed_gate > 0.0 {
                entry.0 = entry.0.max(signed_gate);
            } else if signed_gate < 0.0 {
                entry.1 = entry.1.min(signed_gate);
            }
        }
        if let Some(qf) = ext.q_forb {
            subspaces.push(qf);
        }
        pending_audits.push(ext.pending_audit);
    }

    let (q_union, _truncated_tail) =
        build_union_forbidden_subspace(&group.group_label, d, &subspaces)?;

    let mut gates_by_window: BTreeMap<GqaWindow, (f64, Vec<f64>)> = BTreeMap::new();
    for ((win, _head), (pos_max, neg_min, pb_vec)) in gate_dedup {
        let net_theta = pos_max + neg_min;
        if net_theta.abs() <= LIE_EXACT_CANCELLATION_TOL {
            continue;
        }
        let entry = gates_by_window.entry(win).or_insert_with(|| (0.0, vec![0.0_f64; d]));
        entry.0 = entry.0.max(net_theta.abs());
        for (dst, &src) in entry.1.iter_mut().zip(&pb_vec) {
            *dst += net_theta * src;
        }
    }
    for (_win, (win_theta, raw_gate_sum)) in gates_by_window {
        if l2_norm(&raw_gate_sum) <= LIE_EXACT_CANCELLATION_TOL {
            continue;
        }
        let proj = if let Some(q) = &q_union { q.project_out(&raw_gate_sum) } else { raw_gate_sum };
        let unit_gate = normalize_unit_vec(&proj).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: group.group_label.clone(), norm: l2_norm(&proj),
        })?;
        for (dst, &src) in omega_raw.iter_mut().zip(&unit_gate) {
            *dst += win_theta * src;
        }
    }

    let raw_norm = l2_norm(&omega_raw);
    if raw_norm <= LIE_EXACT_CANCELLATION_TOL {
        if pending_audits
            .iter()
            .any(|a| !matches!(a, PendingOrganAudit::None))
        {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: group.group_label.clone(),
                norm: raw_norm,
            });
        }
        return Ok(CompiledGroupArtifact {
            group_name: group.group_label.clone(),
            member_labels,
            trigger: group.trigger,
            mount_policy: group.mount_policy,
            host_mlp_layer: group.host_mlp_layer,
            mode_grammar_entries,
            lens: None,
            entry: None,
            pos_checked: cap.on_cursor_pre_mlp.nrows(),
            neg_checked: merged_off.nrows(),
            min_pos_gate: f64::INFINITY,
            max_neg_gate: f64::NEG_INFINITY,
            max_neg_leak_l2: 0.0,
            post_bf16_forbidden_leak_rad: 0.0,
            post_bf16_forbidden_leak_tan: 0.0,
            target_hat: vec![0.0; d],
            resolved_unit_omega: vec![0.0; d],
            deltanet_audits: Vec::new(),
            reflex_audits: Vec::new(),
            bus_post_bf16_wv_leaks: Vec::new(),
        });
    }

    let omega_perp = if let Some(q) = &q_union { q.project_out(&omega_raw) } else { omega_raw };
    let coalesced_rad = l2_norm(&omega_perp);
    let unit_omega = normalize_unit_vec(&omega_perp).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: group.group_label.clone(), norm: coalesced_rad,
    })?;

    if coalesced_rad > ChordalAngleRad::SAFE_GEODESIC_MAX_RAD {
        return Err(V2CompilerError::CoalescedAngleExceedsSafeGeodesic {
            rule: group.group_label.clone(),
            layer: group.host_mlp_layer,
            coalesced_rad,
            max_rad: ChordalAngleRad::SAFE_GEODESIC_MAX_RAD,
        });
    }
    let angle = ChordalAngleRad::try_new(coalesced_rad)?;

    let pair = compile_coupled_ternary_pair(
        &group.group_label, group.rel_slot_lo, group.rel_slot_lo + 1, &cap.on_cursor_pre_mlp,
        &cap.polarities, &cap.pos_residuals, &merged_off, &unit_omega, angle,
        cap.q_preserve_gate.as_ref(), q_union.as_ref(), &cap.solver_config,
    )?;
    let forb_ceiling = crate::wire::DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING
        * (d as f64 / 1024.0).sqrt().max(1.0);
    if !pair.post_bf16_forbidden_leak_rad.is_finite()
        || !pair.post_bf16_forbidden_leak_tan.is_finite()
        || pair.post_bf16_forbidden_leak_rad >= forb_ceiling
        || pair.post_bf16_forbidden_leak_tan >= forb_ceiling
    {
        return Err(V2CompilerError::WireIntegrity(format!(
            "coalesced group `{}` (layer {}) post-bf16 forbidden-subspace leak exceeded ceiling ({forb_ceiling:.6}): rad={:.6}, tan={:.6}",
            group.group_label,
            group.host_mlp_layer,
            pair.post_bf16_forbidden_leak_rad,
            pair.post_bf16_forbidden_leak_tan,
        )));
    }

    let mut deltanet_audits = Vec::new();
    let mut reflex_audits = Vec::new();
    let mut bus_post_bf16_wv_leaks = Vec::new();
    for aud in pending_audits {
        run_post_bf16_pending_audit(
            aud, &pair, cap, registry, geom,
            &mut deltanet_audits, &mut reflex_audits, &mut bus_post_bf16_wv_leaks,
        )?;
    }

    let compiled_slots = vec![pair.radial_slot, pair.tangential_slot];
    let mut max_neg_gate = pair.max_neg_gate_bf16;
    let mut max_neg_leak_l2 = 0.0_f64;
    for r in 0..merged_off.nrows() {
        let x = merged_off.row(r);
        let mut delta = vec![0.0_f64; d];
        for s in &compiled_slots {
            let (g, act) = s.eval_gate_and_act(x);
            max_neg_gate = max_neg_gate.max(g);
            for (di, &wd) in delta.iter_mut().zip(&s.w_down) {
                *di += act * wd.to_f64();
            }
        }
        max_neg_leak_l2 = max_neg_leak_l2.max(l2_norm(&delta));
    }

    let lens = if build_concolic_lenses {
        Some(ConcolicDiodeLens::build(
            group.group_label.clone(),
            group.host_mlp_layer,
            &compiled_slots[0].w_gate,
            geom.w_u_top_basis.as_ref(),
            &cap.on_cursor_pre_mlp,
            4,
        )?)
    } else {
        None
    };
    let entry =
        WireSlotEntryJson::from_contiguous_slots(&compiled_slots, geom.base_intermediate_size)?;

    Ok(CompiledGroupArtifact {
        group_name: group.group_label.clone(),
        member_labels,
        trigger: group.trigger,
        mount_policy: group.mount_policy,
        host_mlp_layer: group.host_mlp_layer,
        mode_grammar_entries,
        lens,
        entry: Some(entry),
        pos_checked: cap.on_cursor_pre_mlp.nrows(),
        neg_checked: merged_off.nrows(),
        min_pos_gate: pair.min_pos_gate_bf16,
        max_neg_gate,
        max_neg_leak_l2,
        post_bf16_forbidden_leak_rad: pair.post_bf16_forbidden_leak_rad,
        post_bf16_forbidden_leak_tan: pair.post_bf16_forbidden_leak_tan,
        target_hat: pair.frame.v_tangent_hat,
        resolved_unit_omega: unit_omega,
        deltanet_audits,
        reflex_audits,
        bus_post_bf16_wv_leaks,
    })
}
