use super::*;

pub(super) fn installed_substrate(
    staged: &safetensors_surgeon::StagedCheckpointPublication,
) -> Result<Option<portia_arch::wire::deployment::InstalledSubstrate>> {
    if staged.stage_dir().join("tokenizer.json").try_exists()? {
        Ok(Some(portia_arch::wire::deployment::InstalledSubstrate::from_staged(
            staged.stage_dir(), staged.patch_receipt(),
        )?))
    } else {
        Ok(None)
    }
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// without requiring a cartridge manifest, verified and published atomically under `R2-16`.
pub fn export_zero_widen_checkpoint(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
) -> Result<ExportSafetensorsReceipt> {
    export_zero_widen_checkpoint_with_family(
        checkpoint_dir,
        out_dir,
        widened_slots,
        copy_unmodified_shards,
        None,
    )
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// with an optional explicit canonical `model_family` override for uncached local snapshots.
pub fn export_zero_widen_checkpoint_with_family(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
    explicit_family: Option<&str>,
) -> Result<ExportSafetensorsReceipt> {
    let hf = inspect_hf_config(checkpoint_dir)?;
    if hf.model_type.as_deref().is_some_and(is_inkling2_model_type) {
        bail!("export_zero_widen_checkpoint applies to 2D Qwen feed-forward checkpoints, not 3D MoE");
    }
    let is_tied_ckpt = !checkpoint_declares_untied_embeddings(checkpoint_dir);
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(checkpoint_dir)
            .context("pre-export tied vocabulary/head equality check failed")?;
    }
    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::ShareUnmodifiedShards
    };
    let plan = MlpWidenPlan::zero_widen_identity(
        hf.layer_prefix,
        hf.num_layers,
        hf.hidden_size,
        hf.intermediate_size,
        widened_slots,
        strategy,
    )
    .into_patch_plan()
    .context("MlpWidenPlan::zero_widen_identity validation failed")?;

    let source_compatibility = compute_snapshot_compatibility_key(
        checkpoint_dir,
        explicit_family,
        ComputeDtype::Bfloat16,
        None,
    )
    .ok();
    let prov = RuntimeProvenance {
        requested_model: checkpoint_dir.display().to_string(),
        resolved_model_family: source_compatibility
            .as_ref()
            .map(|k| portia_core::ModelFamily::parse_flexible(k.canonical_model_family()))
            .transpose()?,
        ..Default::default()
    };
    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(staged.stage_dir())
            .context("post-stage tied vocabulary/head equality check failed")?;
    }
    write_exported_model_provenance(staged.stage_dir(), &prov, widened_slots.get(), &[])?;
    let mut export_receipt = ExportSafetensorsReceipt {
        clipboard_slots: Vec::new(),
        placement_custody: None,
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "zero_widen_identity".to_string(),
        emitted_banks: Vec::new(),
        source_compatibility,
        patch_receipt: staged.patch_receipt().clone(),
        installed_substrate: installed_substrate(&staged)?,
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber checkpoint publication failed")?;
    Ok(export_receipt)
}

/// Stream-patch `checkpoint_dir` into `out_dir` with `< 12 MiB` bounded working memory.
pub fn export_cartridge_to_safetensors_dir(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_options(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        &ExportSafetensorsOptions::default(),
    )
}

/// Stream-patch `checkpoint_dir` into `out_dir` with explicit [`ExportSafetensorsOptions`].
pub fn export_cartridge_to_safetensors_dir_with_options(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_receipt(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        options,
    )
    .map(|r| r.patch_receipt)
}

fn load_partial_checkpoint_sconv_and_queries(
    checkpoint_dir: &Path,
    hidden_size: usize,
) -> Result<(BTreeMap<usize, ShortConvWeights>, BTreeMap<usize, StateMatrix>)> {
    let mut sconv_by_layer = BTreeMap::new();
    for l in 0..64usize {
        let cand_keys = [
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.language_model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
        ];
        if let Ok((_, vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &cand_keys) {
            if vals.len() == hidden_size * SCONV_KERNEL_SIZE {
                let kmat = StateMatrix::try_new(
                    "export::post_mlp_sconv",
                    hidden_size,
                    SCONV_KERNEL_SIZE,
                    vals,
                )?;
                sconv_by_layer.insert(l, ShortConvWeights::from_kernel_d_by_4(&kmat)?);
            }
        }
    }

    let mut prot_by_layer = BTreeMap::new();
    let fin_q_cands = [
        "model.final_input.query",
        "model.language_model.final_input.query",
        "model.llm.attn_res.output_query",
    ];
    if let Ok((_, q_vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &fin_q_cands) {
        if q_vals.len() == hidden_size {
            let q_mat = StateMatrix::try_new("export::final_q", 1, hidden_size, q_vals)?;
            for &l in sconv_by_layer.keys() {
                prot_by_layer.insert(l, q_mat.clone());
            }
        }
    }
    Ok((sconv_by_layer, prot_by_layer))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn export_inkling_3d_cartridge(
    checkpoint_dir: &Path,
    cart: &WireSiteCartridgeManifestJson,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
    hf: &HfMlpConfigSummary,
    prov: &RuntimeProvenance,
) -> Result<ExportSafetensorsReceipt> {
    let placement_custody = receipt::checked_placement_custody(cart, checkpoint_dir, prov, include_banks, options)?;
    if let Some(ref p) = options.placement {
        bail!(
            "QwenExportPlacement ({}) applies to 2D Qwen checkpoints, not 3D Inkling MoE",
            p.as_str()
        );
    }
    if !options.projected_dense_edits.is_empty() {
        bail!("projected_dense_edits are not supported on 3D Inkling MoE exports");
    }
    if !options.native_slot_edits.is_empty() {
        bail!("native_slot_edits apply to 2D Qwen checkpoints, not 3D Inkling MoE");
    }
    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let is_vocab_only = cart.widened_slots == 0
        && cart.banks.is_empty()
        && cart.permanent_static.is_empty()
        && !cart.vocab_patches.is_empty();
    if !is_vocab_only && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint moe_intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }
    validate_checkpoint_identity(cart, hf)?;

    let mut seen_inkling_vocab = std::collections::BTreeSet::new();
    for vp in &cart.vocab_patches {
        if !seen_inkling_vocab.insert(vp.token_id) {
            bail!(
                "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                vp.token_id,
                vp.label
            );
        }
    }

    if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
        let available: Vec<String> = cart
            .banks
            .keys()
            .map(|k| k.0.wire_key().to_string())
            .collect();
        bail!(
            "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
        );
    }

    let mut emitted_banks = Vec::new();
    if cart.permanent_static.values().any(|v| !v.is_empty()) {
        emitted_banks.push("permanent_static".to_string());
    }
    if !options.static_only {
        for raw_bank in include_banks {
            let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
                .map(portia_core::WireBankKey)
                .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
            let bank_map = cart.banks.get(&bank).ok_or_else(|| {
                anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
            })?;
            if bank_map.values().all(Vec::is_empty) {
                bail!("requested --include-bank {raw_bank:?} contains zero slot entries");
            }
            let canonical = bank.0.wire_key().to_string();
            if !emitted_banks.contains(&canonical) {
                emitted_banks.push(canonical);
            }
        }
    }
    if !cart.vocab_patches.is_empty() {
        emitted_banks.push("vocab_patches".to_string());
    }

    let include_filter = (!include_banks.is_empty()).then_some(include_banks);
    let any_post_conv = cart
        .permanent_static
        .values()
        .flatten()
        .chain(
            cart.banks
                .iter()
                .filter(|(bk, _)| {
                    !options.static_only
                        && include_filter
                            .is_none_or(|ibs| ibs.iter().any(|b| b == bk.0.wire_key()))
                })
                .flat_map(|(_, sm)| sm.values().flatten()),
        )
        .any(|e| e.post_conv_calibrated);

    let export_plan = if let Some(ref skel_path) = options.skeleton_safetensors {
        let skel = HydratedInklingSkeleton::from_safetensors_path(skel_path)
            .with_context(|| format!("failed hydrating skeleton {}", skel_path.display()))?;
        build_inkling_export_plan_from_skeleton(
            cart,
            &skel,
            include_filter,
            options.static_only,
            options.pad_experts_to_multiple,
        )
        .context("build_inkling_export_plan_from_skeleton failed")?
    } else if any_post_conv {
        let tmp_skel = ScopedTempFile::new("auto_skeleton");
        let full_skel_opt = extract_inkling_skeleton(checkpoint_dir, tmp_skel.path())
            .ok()
            .and_then(|_| HydratedInklingSkeleton::from_safetensors_path(tmp_skel.path()).ok());
        if let Some(skel) = full_skel_opt {
            build_inkling_export_plan_from_skeleton(
                cart,
                &skel,
                include_filter,
                options.static_only,
                options.pad_experts_to_multiple,
            )
            .context("build_inkling_export_plan_from_skeleton failed")?
        } else {
            let (sconv_map, prot_map) =
                load_partial_checkpoint_sconv_and_queries(checkpoint_dir, hf.hidden_size)?;
            build_inkling_export_plan_filtered_internal(
                cart,
                (!sconv_map.is_empty()).then_some(&sconv_map),
                (!prot_map.is_empty()).then_some(&prot_map),
                empirical_outlier_coords_for_dim(hf.hidden_size),
                options.pad_experts_to_multiple,
                include_filter,
                options.static_only,
                Some(hf.hidden_size),
            )
            .context("build_inkling_export_plan_with_shortconv failed")?
        }
    } else {
        build_inkling_export_plan_filtered_internal(
            cart,
            None,
            None,
            empirical_outlier_coords_for_dim(hf.hidden_size),
            options.pad_experts_to_multiple,
            include_filter,
            options.static_only,
            Some(hf.hidden_size),
        )
        .context("build_inkling_export_plan failed")?
    };

    let widen_plan = export_plan
        .to_surgeon_widen_plan(copy_unmodified_shards)
        .context("lowering InklingCheckpointExportPlan to InklingMoEWidenPlan failed")?;
    let added_experts = widen_plan.added_experts;
    let patch_plan = widen_plan
        .into_patch_plan(checkpoint_dir)
        .context("safetensors-surgeon InklingMoEWidenPlan::into_patch_plan failed")?;

    let physical_targets = collect_physical_targets(&patch_plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed on Inkling checkpoint")?;

    if options.patch_exo_tokenizer {
        let specs = canonical_exo_isa_tokenizer_rewrite_specs()
            .context("building canonical Exo ISA tokenizer rewrite specs failed")?;
        patch_inkling_tokenizer_dir(staged.stage_dir(), staged.stage_dir(), &specs)
            .context("patch_inkling_tokenizer_dir on staged Inkling checkpoint failed")?;
    }

    write_exported_model_provenance(staged.stage_dir(), prov, added_experts, &emitted_banks)?;
    let mut export_receipt = ExportSafetensorsReceipt {
        clipboard_slots: Vec::new(),
        placement_custody,
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "inkling_moe_3d".to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        installed_substrate: installed_substrate(&staged)?,
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed on Inkling checkpoint")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed on Inkling checkpoint")?;
    Ok(export_receipt)
}

fn describe_tensor_edit(edit: &TensorEdit) -> &'static str {
    match edit {
        TensorEdit::AddDense2D { .. } => "add_dense_2d",
        TensorEdit::AddProjectedDense2D { .. } => "add_projected_dense_2d",
        TensorEdit::ReplaceRows2D {
            append: Some(_), ..
        } => "replace_and_append_rows_2d",
        TensorEdit::ReplaceRows2D { .. } => "replace_rows_2d",
        TensorEdit::ReplaceCols2D {
            append: Some(_), ..
        } => "replace_and_append_cols_2d",
        TensorEdit::ReplaceCols2D { .. } => "replace_cols_2d",
        TensorEdit::ReplaceMatrix2D { .. } => "replace_matrix_2d",
        TensorEdit::ReplaceVec1D { .. } => "replace_vec_1d",
        TensorEdit::ReplaceExperts3D { .. } => "replace_experts_3d",
        TensorEdit::AppendRows2D { .. } => "append_rows_2d",
        TensorEdit::AppendCols2D { .. } => "append_cols_2d",
        TensorEdit::AppendVec1D { .. } => "append_vec_1d",
        TensorEdit::AppendExperts3D { .. } => "append_experts_3d",
        TensorEdit::SpliceAxis0Bands { .. } => "splice_axis_0_bands",
    }
}

pub(super) fn collect_physical_targets(plan: &CheckpointPatchPlan) -> Vec<EmittedTensorTargetReceipt> {
    plan.edits()
        .iter()
        .map(|(name, edit)| EmittedTensorTargetReceipt {
            tensor_name: name.clone(),
            edit_kind: describe_tensor_edit(edit).to_string(),
        })
        .collect()
}

pub(super) fn write_export_receipt_in_stage(
    stage_dir: &Path,
    receipt: &ExportSafetensorsReceipt,
) -> Result<()> {
    use std::io::Write;
    let path = stage_dir.join("portia_export_receipt.json");
    let payload = serde_json::to_vec_pretty(receipt)?;
    let mut file = std::fs::File::create(&path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    file.write_all(&payload)
        .with_context(|| format!("failed to write {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to fsync {}", path.display()))?;
    Ok(())
}
