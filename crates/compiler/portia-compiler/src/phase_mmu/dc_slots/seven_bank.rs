use super::*;

/// Compile the complete 9-bank Phase-Multiplexed 4-Color `ASID` MMU (`Prefill:Schema`,
/// `Prefill:User`, `Prefill:ToolObs`, `ThinkingStance`, `OrientTrunk`, `ModePlan:Read`,
/// `ModePayload:Read`, `ModePlan:Result`, `ModePayload:Result`) time-multiplexed into **just 2 physical SwiGLU slots (`widened_slots = 2`)**!
pub fn compile_seven_bank_phase_asid_mmu(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    calibration_pre_mlp: &StateMatrix,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<(WireCartridgeManifestJson, JointKvPhaseMmuCodebook), V2CompilerError> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_dc_carrier_phase_slot(
            off,
            calibration_pre_mlp,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook))
}

/// Opt-in strict-carrier variant of [`compile_seven_bank_phase_asid_mmu`] certifying positive
/// `bf16` carrier margin across `pos0_pre_mlp ∪ calibration_pre_mlp` with `0` mean fallback.
#[allow(clippy::too_many_arguments)]
pub fn compile_seven_bank_phase_asid_mmu_strict(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    pos0_pre_mlp: &StateMatrix,
    calibration_pre_mlp: &StateMatrix,
    guard_pre_mlp: Option<&StateMatrix>,
    q_protected_gate: Option<&OrthonormalSubspace>,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<
    (
        WireCartridgeManifestJson,
        JointKvPhaseMmuCodebook,
        StrictCarrierCertificate,
    ),
    V2CompilerError,
> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu_strict".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;
    let cert = solve_universal_conic_carrier(
        "seven_bank_strict_dc_carrier",
        pos0_pre_mlp,
        calibration_pre_mlp,
        guard_pre_mlp,
        q_protected_gate,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_strict_dc_slot(
            "seven_bank_strict_dc_slot",
            off,
            pos0_pre_mlp,
            calibration_pre_mlp,
            guard_pre_mlp,
            q_protected_gate,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
        .map(|(slot, _)| slot)
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook, cert))
}

fn pack_seven_bank_manifest<F>(
    cfg: &PhaseMmuCompileConfig,
    codebook: &JointKvPhaseMmuCodebook,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mut mk_slot: F,
) -> Result<WireCartridgeManifestJson, V2CompilerError>
where
    F: FnMut(usize, &[f64], f64) -> Result<CompiledSlotBf16, V2CompilerError>,
{
    let lk = portia_core::LayerIndex::new(cfg.upstream_mlp_layer);
    let base_m = cfg.base_intermediate_size;
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();

    let mut insert_bank =
        |bank: CartridgeBank, slots: Vec<CompiledSlotBf16>| -> Result<(), V2CompilerError> {
            let entry = WireSlotEntryJson::from_contiguous_slots(&slots, base_m)?;
            banks
                .entry(WireBankKey(bank))
                .or_default()
                .insert(lk, vec![entry]);
            Ok(())
        };

    for (seg_pol, seg_id) in [
        (
            PrefillSegmentKind::Schema,
            PhaseMmuSegment::AuthoritativeSchema,
        ),
        (
            PrefillSegmentKind::User,
            PhaseMmuSegment::UserPresupposition,
        ),
        (
            PrefillSegmentKind::ToolObs,
            PhaseMmuSegment::VerifiedObservation,
        ),
    ] {
        insert_bank(
            CartridgeBank::PrefillSegment(seg_pol),
            vec![mk_slot(
                0,
                &codebook.write_key_tags[seg_id as usize],
                cfg.write_impulse_scale,
            )?],
        )?;
    }

    for bank in [CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk] {
        insert_bank(
            bank,
            vec![mk_slot(
                0,
                &codebook.write_key_tags[PhaseMmuSegment::EphemeralScratchpad as usize],
                cfg.write_impulse_scale,
            )?],
        )?;
    }

    for (mode, target_seg) in [
        (Mode::Read, PhaseMmuSegment::AuthoritativeSchema),
        (Mode::Result, PhaseMmuSegment::VerifiedObservation),
    ] {
        insert_bank(
            CartridgeBank::ModePlan(mode),
            vec![
                mk_slot(
                    0,
                    &codebook.write_key_tags[PhaseMmuSegment::EphemeralScratchpad as usize],
                    cfg.write_impulse_scale,
                )?,
                mk_slot(
                    1,
                    &codebook.read_query_selectors[target_seg as usize],
                    cfg.read_impulse_scale,
                )?,
            ],
        )?;
        insert_bank(
            CartridgeBank::ModePayload(mode),
            vec![mk_slot(
                0,
                &codebook.read_query_selectors[target_seg as usize],
                cfg.read_impulse_scale,
            )?],
        )?;
    }

    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: cfg.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(cfg.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        pin_intents: Vec::new(),
        native_slot_replacements: Vec::new(),
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: base_m,
        widened_slots: 2,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        bank_release: None,
        mode_grammars,
        inkling_brakes: None,
        bisimulation_receipt: None,
    };
    manifest.verify_schema_integrity()?;
    Ok(manifest)
}
