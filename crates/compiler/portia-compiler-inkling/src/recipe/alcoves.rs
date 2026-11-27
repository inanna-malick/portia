use super::*;

/// Output of [`compile_quiet_alcoves_from_d1_bundle`] (`portia-cli inkling patch-alcoves --bundle-dir`).
#[derive(Debug, Clone)]
pub struct CompiledD1AlcoveBundleOutput {
    pub plan: InklingAlcovePatchPlan,
    pub layer_audits: Vec<Law7BiorthogonalLayerAudit>,
    pub l23_antitilt_receipt: Option<L23GeodesicAntitiltReceipt>,
    pub readout_certificate: D1ReadoutCertificate,
    pub skeleton_simulation: SkeletonSimulationReport,
}

/// Like [`compile_quiet_alcoves_from_d1_bundle`], additionally requiring measured per-anchor
/// `h_final` (`h_final_present`) and `final_input_alpha` reader weights (`B13.2`, `B13.4`).
pub fn compile_certified_quiet_alcoves_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    compile_quiet_alcoves_from_d1_bundle_inner(
        anchors,
        states,
        skeleton,
        requested_alcoves,
        enable_l23_geodesic_antitilt,
        habitat_policy,
        false,
    )
}

/// Compile zero-widening `UPSTREAM_QUIET_ALCOVES` (`L20.e33`, `L21.e8`, `L18.{e4, e78}`, `L22.e113`)
/// gated at post-CoT `cot_end_handoff` (+ optional `CW-2` `L23` geodesic copy-head anti-tilt) directly
/// from a `D1` capture bundle and [`HydratedInklingSkeleton`] (`0` hand-solved float arrays!).
pub fn compile_quiet_alcoves_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    compile_quiet_alcoves_from_d1_bundle_inner(
        anchors,
        states,
        skeleton,
        requested_alcoves,
        enable_l23_geodesic_antitilt,
        habitat_policy,
        true,
    )
}

fn compile_quiet_alcoves_from_d1_bundle_inner(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: &HydratedInklingSkeleton,
    requested_alcoves: Option<&[VerifiedQuietAlcove]>,
    enable_l23_geodesic_antitilt: bool,
    habitat_policy: AlcoveHabitatPolicy,
    allow_analytical_readout: bool,
) -> Result<CompiledD1AlcoveBundleOutput, InklingCompilerError> {
    if anchors.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle",
            reason: "D1 bundle requires at least 2 anchors for alcove compilation".to_string(),
        });
    }
    if states.n_anchors != anchors.len() || skeleton.config.hidden_size != states.hidden_size {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_quiet_alcoves_from_d1_bundle",
            expected: states.hidden_size,
            actual: skeleton.config.hidden_size,
        });
    }
    let d = states.hidden_size;

    // Prefer post-CoT `cot_end_handoff` passing anchors per Plate 38A; fall back to all `h0_pass == Some(true)`:
    let mut pos_cot_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| {
            a.effective_h0_pass() == Some(true)
                && a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff)
        })
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if pos_cot_ids.is_empty() {
        pos_cot_ids = anchors
            .iter()
            .filter(|a| a.effective_h0_pass() == Some(true))
            .map(|a| a.anchor_id.get() as usize)
            .collect();
    }
    let neg_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| a.effective_h0_pass() == Some(false))
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if pos_cot_ids.is_empty() || neg_ids.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle::contrast",
            reason: format!(
                "D1 bundle lacks positive/negative contrast for alcove surgery (pos={}, neg={})",
                pos_cot_ids.len(),
                neg_ids.len()
            ),
        });
    }
    let mut bg_ids: Vec<usize> = anchors
        .iter()
        .filter(|a| {
            a.effective_h0_pass().is_none()
                || a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink)
        })
        .map(|a| a.anchor_id.get() as usize)
        .collect();
    if bg_ids.is_empty() {
        bg_ids = neg_ids.clone();
    }

    let candidate_alcoves: &[VerifiedQuietAlcove] =
        requested_alcoves.unwrap_or(&UPSTREAM_QUIET_ALCOVES);
    let mut obligations = Vec::new();
    let mut x_green_by_layer = BTreeMap::new();
    let mut x_bg_by_layer = BTreeMap::new();
    let mut alcove_readout_cert: Option<D1ReadoutCertificate> = None;

    for &alcove in candidate_alcoves {
        let layer_idx = alcove.layer_index().get();
        if !(18..=23).contains(&layer_idx) {
            continue;
        }
        let visit_step = 42 + (layer_idx - 18);
        let Some(site_slot) = states.visit_slot(visit_step) else {
            continue;
        };
        let Some((base_rw, _)) = skeleton.routers.get(&layer_idx) else {
            continue;
        };
        if alcove.expert_index().as_usize() >= base_rw.nrows() {
            continue;
        }

        let mut xp_d = Vec::with_capacity(pos_cot_ids.len() * d);
        for &aid in &pos_cot_ids {
            xp_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        let mut xg_d = Vec::with_capacity(neg_ids.len() * d);
        for &aid in &neg_ids {
            xg_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        let mut xb_d = Vec::with_capacity(bg_ids.len() * d);
        for &aid in &bg_ids {
            xb_d.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }

        let xp = StateMatrix::try_new("d1_alcove_pos", pos_cot_ids.len(), d, xp_d)?;
        let site = LoopSiteCoord::from_layer(LayerIndex::new(layer_idx));
        let (w_down_preconv, cert) = compute_d1_obligation_readout_w_down(
            site,
            &pos_cot_ids,
            &neg_ids,
            states,
            site_slot,
            Some(skeleton),
            Some(&xp),
            12,
            0.5,
            false,
            allow_analytical_readout,
        )?;
        if alcove_readout_cert.is_none() || !cert.is_measured_final_reader() {
            alcove_readout_cert = Some(cert);
        }
        x_green_by_layer
            .entry(layer_idx)
            .or_insert(StateMatrix::try_new("d1_alcove_green", neg_ids.len(), d, xg_d)?);
        x_bg_by_layer
            .entry(layer_idx)
            .or_insert(StateMatrix::try_new("d1_alcove_bg", bg_ids.len(), d, xb_d)?);

        let mut qob = QuietAlcoveObligation::new(alcove, xp, w_down_preconv);
        qob.room.post_conv_calibrated = false;
        obligations.push(qob);

        // Default single-contrast bundle furnishes the primary quiet alcove cleanly unless multiple rooms requested:
        if requested_alcoves.is_none() {
            break;
        }
    }

    if obligations.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle",
            reason: format!(
                "none of candidate alcoves {candidate_alcoves:?} matched captured Coda site_visits {:?} and router bounds",
                states.site_visits
            ),
        });
    }

    let compiled_layers = compile_upstream_quiet_alcoves(
        skeleton.config.moe_intermediate_size,
        &obligations,
        &x_green_by_layer,
        &x_bg_by_layer,
        &skeleton.routers,
        Some(&skeleton.post_mlp_sconv),
        Some(&skeleton.reader_query_bank),
        habitat_policy,
    )?;

    let mut all_alcoves = Vec::new();
    let mut layer_audits = Vec::new();
    for cl in compiled_layers {
        if !cl.audit.law7_passed {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_quiet_alcoves_from_d1_bundle::law7_failed",
                reason: format!(
                    "layer {} failed Law-7 biorthogonal alcove audit",
                    cl.layer_index.get()
                ),
            });
        }
        all_alcoves.extend(cl.alcoves);
        layer_audits.push(cl.audit);
    }

    let (l23_attn_patch, l23_antitilt_receipt) = if enable_l23_geodesic_antitilt {
        if let (Some(ref sink_p), Some(ref gate_p), Some(slot47)) = (
            &skeleton.l23_sink_proj,
            &skeleton.l23_o_gate_proj,
            states.visit_slot(47),
        ) {
            let mut xt_d = Vec::with_capacity(neg_ids.len() * d);
            for &aid in &neg_ids {
                xt_d.extend_from_slice(states.mlp_in_row(aid, slot47)?);
            }
            let mut xb_d = Vec::with_capacity(bg_ids.len() * d);
            for &aid in &bg_ids {
                xb_d.extend_from_slice(states.mlp_in_row(aid, slot47)?);
            }
            let x_tilt = StateMatrix::try_new("d1_l23_tilt", neg_ids.len(), d, xt_d)?;
            let x_bg23 = StateMatrix::try_new("d1_l23_bg", bg_ids.len(), d, xb_d)?;
            let mut opts = L23CopyHeadAntitiltOptions::default();
            opts.copy_heads.retain(|&h| h < sink_p.nrows());
            if opts.copy_heads.is_empty() {
                opts.copy_heads.push(0);
            }
            let (patch, rec) =
                compile_l23_geodesic_copy_head_antitilt(sink_p, gate_p, &x_tilt, &x_bg23, &opts)?;
            (Some(patch), Some(rec))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let mut plan = build_inkling_alcove_patch_plan_with_l23_antitilt(
        d,
        all_alcoves.clone(),
        &[],
        l23_attn_patch,
    )?;
    plan.expected_moe_intermediate_size = Some(skeleton.config.moe_intermediate_size);

    let mut sim_spec = SkeletonSurgerySpec::from_dormant_alcoves(&all_alcoves, 1e-5)?;
    for item in &mut sim_spec.sites {
        let l = item.site.layer.get();
        if let Some(qob) = obligations.iter().find(|o| {
            o.alcove.layer_index().get() == l
                && Some(o.alcove.expert_index().as_usize()) == item.replaced_expert_index
        }) {
            item.x_pos_rows = Some(
                (0..qob.room.x_pos.nrows())
                    .map(|r| qob.room.x_pos.row(r).to_vec())
                    .collect(),
            );
        }
        if let Some(xb) = x_bg_by_layer.get(&l) {
            item.x_bg_rows = Some((0..xb.nrows()).map(|r| xb.row(r).to_vec()).collect());
        }
    }
    let skeleton_simulation = simulate_surgery_against_skeleton(skeleton, &sim_spec)?;
    if !skeleton_simulation.passed {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_quiet_alcoves_from_d1_bundle::simulate_surgery",
            reason: format!(
                "compiled alcoves failed skeleton surgery audit (max_causal_reader_abs_cos={:.3e})",
                skeleton_simulation.max_causal_reader_abs_cos
            ),
        });
    }

    Ok(CompiledD1AlcoveBundleOutput {
        plan,
        layer_audits,
        l23_antitilt_receipt,
        readout_certificate: alcove_readout_cert
            .unwrap_or(D1ReadoutCertificate::SiteResidualNoSkeleton),
        skeleton_simulation,
    })
}
