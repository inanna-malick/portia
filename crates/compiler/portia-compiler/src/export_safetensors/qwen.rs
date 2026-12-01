mod certified;
use super::*;
use portia_arch::wire::deployment::{InstalledSubstrate, recurrent::NativeSourceCommitment};

/// Stream-patch `checkpoint_dir` into `out_dir` under `R2-16` staged no-clobber publication,
/// returning the full [`ExportSafetensorsReceipt`] persisted at `<out_dir>/portia_export_receipt.json`.
pub fn export_cartridge_to_safetensors_dir_with_receipt(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<ExportSafetensorsReceipt> {
    export_qwen_input(checkpoint_dir,ExportInput::Manifest(cartridge_json),out_dir,include_banks,copy_unmodified_shards,options)
}

enum ExportInput<'a>{
    Manifest(&'a Path),
    CheckedPin{manifest:&'a WireCartridgeManifestJson, evidence_dir:&'a Path},
}
impl ExportInput<'_>{
    fn native_source(
        &self,
        source: &InstalledSubstrate,
        cart: &WireCartridgeManifestJson,
        provenance: &RuntimeProvenance,
    ) -> Result<NativeSourceCommitment> {
        if matches!(self, Self::CheckedPin { .. }) {
            return Ok(NativeSourceCommitment::StageProjection {
                source_substrate_sha256: source.sha256.clone(),
            });
        }
        ensure!(cart.banks.is_empty(), "a published native source must contain its complete permanent executable");
        let compilation = cart.compilation.as_ref()
            .context("a marked native export requires its original compilation receipt")?;
        ensure!(compilation.executable_sha256 == cart.physical_executable_sha256()?,
            "original compilation covers a different executable");
        let mut duties = BTreeMap::new();
        for pin in &cart.pin_intents {
            if let portia_arch::wire::RailInitPolicy::FittedSemantic(controls) = &pin.rail_init {
                controls.validate_receipt(compilation)?;
                ensure!(controls.installed_substrate_sha256 == source.sha256,
                    "native duty was fit on a different checkpoint");
                for (slot, fitted) in &controls.slots {
                    ensure!(duties.insert(*slot, fitted.stage_key.clone()).is_none(),
                        "duplicate native duty");
                }
            }
        }
        let manifest_sha = provenance.cartridge_sha256.clone()
            .context("missing original published manifest SHA")?;
        Ok(NativeSourceCommitment::published(source.sha256.clone(), manifest_sha, compilation, &duties)?)
    }

    fn signed_file(&self)->Result<&Path>{match self{Self::Manifest(p)=>Ok(p),Self::CheckedPin{..}=>bail!("this export requires a published manifest")}}
    fn evidence_dir(&self)->Result<&Path>{match self{Self::Manifest(p)=>p.parent().context("missing manifest parent"),Self::CheckedPin{evidence_dir,..}=>Ok(evidence_dir)}}
}

/// Kept inside the compiler. Its only caller reconstructs and verifies each
/// native fit before it can construct a staged target.
pub(crate) fn export_checked_pin_rows(source:&Path,manifest:&WireCartridgeManifestJson,evidence_dir:&Path,output:&Path)->Result<()>{
    let options=ExportSafetensorsOptions{static_only:true,launch_options:WorkerLaunchOptions{model_family:manifest.model_id.clone(),..Default::default()},..Default::default()};
    export_qwen_input(source,ExportInput::CheckedPin{manifest,evidence_dir},output,&[],false,&options)?;
    Ok(())
}

fn export_qwen_input(checkpoint_dir:&Path,input:ExportInput<'_>,out_dir:&Path,include_banks:&[String],copy_unmodified_shards:bool,options:&ExportSafetensorsOptions)->Result<ExportSafetensorsReceipt>{
    let hf = inspect_hf_config(checkpoint_dir)?;
    let is_inkling_ckpt = hf.model_type.as_deref().is_some_and(is_inkling2_model_type);

    let ManifestEdits {
        manifest_projected_dense_edits,
        manifest_declares_zero_widen_identity,
        pre_inspected_native,
    } = match &input {
        ExportInput::Manifest(path)=>inspect_manifest_edits(checkpoint_dir,path,options,is_inkling_ckpt)?,
        ExportInput::CheckedPin{manifest,..}=>{
            ensure!(!is_inkling_ckpt && !manifest.pin_intents.is_empty() && manifest.vocab_patches.is_empty() && manifest.softcapped_swiglu.is_none(),"unsupported private native projection");
            let InspectedCartridge::UnpatchedBase{provenance}=inspect_cartridge(&checkpoint_dir.to_string_lossy(),None,&options.launch_options)? else {bail!("expected immutable unpatched source")};
            ManifestEdits{manifest_projected_dense_edits:Vec::new(),manifest_declares_zero_widen_identity:false,pre_inspected_native:Some((provenance,(*manifest).clone()))}
        }
    };

    let resolved_projected_dense_edits: Vec<ProjectedDenseEditSpec> =
        if !options.projected_dense_edits.is_empty() {
            options.projected_dense_edits.clone()
        } else {
            manifest_projected_dense_edits
        };

    if is_inkling_ckpt {
        if !resolved_projected_dense_edits.is_empty() {
            bail!("projected_dense_edits are not supported on 3D Inkling MoE exports");
        }
        let inspected = inspect_cartridge(
            &checkpoint_dir.to_string_lossy(),
            Some(input.signed_file()?),
            &options.launch_options,
        )
        .context(
            "checkpoint <-> cartridge provenance verification failed before safetensors export",
        )?;
        let (prov, site_cart) = match inspected {
            InspectedCartridge::UnpatchedBase { .. } => {
                bail!("export requires a cartridge manifest")
            }
            InspectedCartridge::Site {
                provenance,
                manifest,
            } => (provenance, *manifest),
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => (provenance, WireSiteCartridgeManifestJson::from(&*manifest)),
        };
        ensure!(
            !site_cart.has_physical_audit(),
            "physical headwind/margin export requires an audited dense BF16 checkpoint"
        );
        if !options.native_slot_edits.is_empty() || !site_cart.native_slot_replacements.is_empty() {
            bail!("native SwiGLU slot replacements require a dense Qwen checkpoint");
        }
        if !site_cart.pin_intents.is_empty() {
            bail!("PinIntent requires a Qwen3.5 DeltaNet checkpoint");
        }
        return export_inkling_3d_cartridge(
            checkpoint_dir,
            &site_cart,
            out_dir,
            include_banks,
            copy_unmodified_shards,
            options,
            &hf,
            &prov,
        );
    }

    let (prov, mut cart) = if let Some(pair) = pre_inspected_native {
        pair
    } else {
        let inspected = inspect_cartridge(
            &checkpoint_dir.to_string_lossy(),
            Some(input.signed_file()?),
            &options.launch_options,
        )
        .context(
            "checkpoint <-> cartridge provenance verification failed before safetensors export",
        )?;
        match inspected {
            InspectedCartridge::UnpatchedBase { .. } => {
                bail!("export requires a cartridge manifest")
            }
            InspectedCartridge::Site { .. } => {
                bail!(
                    "recurrent loop-visit WireSiteCartridgeManifestJson in {} cannot export onto a 2D feed-forward checkpoint",
                    input.signed_file()?.display()
                )
            }
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => (provenance, *manifest),
        }
    };

    validate_checkpoint_identity(&cart, &hf)?;
    let native_pin_digest = (!cart.pin_intents.is_empty()).then(|| cart.physical_executable_sha256()).transpose()?;
    let installs_shutters = cart.pin_intents.iter().any(|pin| {
        matches!(&pin.rail_init, portia_arch::wire::RailInitPolicy::FittedSemantic(controls)
            if controls.slots.values().any(|slot| !slot.phase_roles.is_empty()))
    });
    let original = if installs_shutters {
        ensure!(include_banks.is_empty() && options.native_slot_edits.is_empty()
                && resolved_projected_dense_edits.is_empty() && !options.launch_options.allow_cartridge_model_mismatch,
                "a marked native installation requires the original static manifest and exact checkpoint");
        let source = InstalledSubstrate::read(checkpoint_dir)?;
        ensure!(source.recurrent_host.is_none(), "a marked native program must start from its original checkpoint");
        let binding = input.native_source(&source, &cart, &prov)?;
        Some((source, binding))
    } else { None };
    let placement_custody = receipt::checked_placement_custody(
        &cart, checkpoint_dir, &prov, include_banks, options,
    )?;
    if cart.base_intermediate_size != 0 && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }

    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let mut validated_banks = Vec::with_capacity(include_banks.len());
    for raw_bank in include_banks {
        let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
            .map(portia_core::WireBankKey)
            .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
        let bank_map = cart.banks.get(&bank).ok_or_else(|| {
            anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
        })?;
        if bank_map.values().all(Vec::is_empty) {
            bail!("requested --include-bank {raw_bank:?} contains zero slot entries (R2-16)");
        }
        validated_banks.push((bank, bank_map));
    }

    // Preserve the original certified wires for independent verification after staging.
    let physical_audit = cart.has_physical_audit();
    let native_slot_edits = if cart.native_slot_replacements.is_empty() {
        options.native_slot_edits.clone()
    } else {
        verify_manifest_native_base_triplet_witnesses(
            checkpoint_dir,
            &hf,
            &cart.native_slot_replacements,
        )
        .context("verifying B11 pre-edit native slot triplet witnesses before export")?;
        let native = if physical_audit {
            cart.native_slot_replacements.clone()
        } else {
            std::mem::take(&mut cart.native_slot_replacements)
        };
        let declared: Vec<_> = native
            .into_iter()
            .map(LayerNativeMlpReplaceSpec::from)
            .collect();
        if !options.native_slot_edits.is_empty()
            && !same_native_slot_edits(&declared, &options.native_slot_edits)
        {
            bail!("explicit native_slot_edits differ from the manifest native_slot_replacements");
        }
        declared
    };
    let placement = options
        .placement
        .clone()
        .unwrap_or(if manifest_declares_zero_widen_identity {
            QwenExportPlacement::ZeroWidenIdentity {
                widened_slots: cart.widened_slots,
            }
        } else if cart.permanent_static.is_empty()
            && cart.banks.is_empty()
            && !native_slot_edits.is_empty()
        {
            QwenExportPlacement::NativeSlotReplace
        } else {
            QwenExportPlacement::ActiveWiden {
                widened_slots: cart.widened_slots,
            }
        });
    certified::check_selection(
        &cart,
        include_banks,
        &placement,
        options,
        !resolved_projected_dense_edits.is_empty(),
    )?;
    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::ShareUnmodifiedShards
    };

    let mut emitted_banks: Vec<String> = Vec::new();
    let mut by_layer: BTreeMap<usize, Vec<&WireSlotEntryJson>> = BTreeMap::new();
    if matches!(placement, QwenExportPlacement::ActiveWiden { .. }) {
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
        for (lk, entries) in &cart.permanent_static {
            if !entries.is_empty() {
                by_layer.entry(lk.get()).or_default().extend(entries.iter());
            }
        }
        if !by_layer.is_empty() {
            emitted_banks.push("permanent_static".to_string());
        }
        if !options.static_only {
            for (bank, bank_map) in validated_banks {
                for (lk, entries) in bank_map {
                    if !entries.is_empty() {
                        by_layer.entry(lk.get()).or_default().extend(entries.iter());
                    }
                }
                let canonical = bank.0.wire_key().to_string();
                if !emitted_banks.contains(&canonical) {
                    emitted_banks.push(canonical);
                }
            }
        }
    } else {
        if !include_banks.is_empty() {
            bail!(
                "--include-bank {:?} cannot be emitted under placement `{}`",
                include_banks,
                placement.as_str()
            );
        }
        if !cart.banks.is_empty() && !options.static_only {
            let available: Vec<String> = cart
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            bail!(
                "cartridge declares dynamic banks {available:?} which cannot be emitted under placement `{}`; set static_only=true or use ActiveWiden",
                placement.as_str()
            );
        }
        if cart.permanent_static.values().any(|v| !v.is_empty()) {
            bail!(
                "cartridge declares permanent_static widened slot entries which cannot be emitted under placement `{}`",
                placement.as_str()
            );
        }
    }

    let is_tied_ckpt = !checkpoint_declares_untied_embeddings(checkpoint_dir);
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(checkpoint_dir)
            .context("pre-export tied vocabulary/head equality check failed")?;
    }

    let has_aux_edits = !native_slot_edits.is_empty()
        || !resolved_projected_dense_edits.is_empty()
        || !cart.vocab_patches.is_empty()
        || !cart.pin_intents.is_empty();
    let (mut plan, exported_widened_slots) = match &placement {
        QwenExportPlacement::ZeroWidenIdentity { widened_slots } => {
            if !cart.pin_intents.is_empty() {
                bail!("ZeroWidenIdentity forbids active PinIntent heads");
            }
            if !cart.vocab_patches.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids vocab_patches ({} present); zero-widen identity control must have strictly 0 delta",
                    cart.vocab_patches.len()
                );
            }
            if !resolved_projected_dense_edits.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids projected_dense_edits ({} present); zero-widen identity control must have strictly 0 delta",
                    resolved_projected_dense_edits.len()
                );
            }
            if !native_slot_edits.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids native_slot_replacements; zero-widen identity control must have strictly 0 delta"
                );
            }
            let Some(added_nz) = NonZeroUsize::new(*widened_slots) else {
                bail!("ZeroWidenIdentity widened_slots must be > 0");
            };
            let p = MlpWidenPlan::zero_widen_identity(
                hf.layer_prefix.clone(),
                hf.num_layers,
                hf.hidden_size,
                hf.intermediate_size,
                added_nz,
                strategy,
            )
            .into_patch_plan()
            .context("safetensors-surgeon MlpWidenPlan::zero_widen_identity failed")?;
            (p, *widened_slots)
        }
        QwenExportPlacement::NativeSlotReplace => {
            if !has_aux_edits {
                bail!("NativeSlotReplace requires at least one physical edit");
            }
            (empty_physical_plan(strategy), 0usize)
        }
        QwenExportPlacement::ActiveWiden { widened_slots } => {
            let added_slots = *widened_slots;
            if added_slots == 0 {
                if !by_layer.is_empty() || !has_aux_edits {
                    bail!("cartridge widened_slots must be > 0 for ActiveWiden safetensors export");
                }
                (empty_physical_plan(strategy), 0usize)
            } else {
                if by_layer.is_empty() && !has_aux_edits {
                    bail!(
                        "no slot entries found in permanent_static or requested --include-bank set"
                    );
                }
                let mut target_layers = Vec::with_capacity(by_layer.len());
                for (layer_index, entries) in by_layer {
                    let len = added_slots * hf.hidden_size;
                    let mut bufs = LayerAppendBuffers {
                        occupied: vec![false; added_slots],
                        gate_rows: vec![0.0_f32; len],
                        up_rows: vec![0.0_f32; len],
                        down_cols: vec![0.0_f32; len],
                    };
                    for e in entries {
                        stamp_entry_into_layer_buffers(e, &hf, added_slots, &mut bufs)?;
                    }
                    target_layers.push(LayerMlpAppendSpec {
                        layer_index,
                        gate_rows: bufs.gate_rows,
                        up_rows: bufs.up_rows,
                        down_cols: bufs.down_cols,
                    });
                }
                let p = MlpWidenPlan {
                    layer_prefix: hf.layer_prefix.clone(),
                    num_layers: hf.num_layers,
                    hidden_size: hf.hidden_size,
                    base_intermediate_size: hf.intermediate_size,
                    added_slots,
                    target_layers,
                    layer_scope: safetensors_surgeon::MlpWideningScope::UniformAllLayers,
                    output_strategy: strategy,
                }
                .into_patch_plan()
                .context("safetensors-surgeon MlpWidenPlan validation failed")?;
                (p, added_slots)
            }
        }
    };

    if !native_slot_edits.is_empty() {
        let native = NativeMlpSlotReplacePlan {
            layer_prefix: hf.layer_prefix.clone(),
            num_layers: hf.num_layers,
            hidden_size: hf.hidden_size,
            base_intermediate_size: hf.intermediate_size,
            target_layers: native_slot_edits,
            output_strategy: strategy,
        };
        if exported_widened_slots == 0 {
            plan = native
                .into_patch_plan()
                .context("building native MLP replacements")?;
        } else {
            native
                .apply_before_widen(&mut plan)
                .context("composing native MLP replacements with widening")?;
        }
    }
    let mut clipboard_slots = Vec::new();
    if !cart.pin_intents.is_empty() {
        if cart.pin_intents.iter().any(|s|matches!(s.rail_init,portia_arch::wire::RailInitPolicy::CapturedToken0SwiGlu(_)|portia_arch::wire::RailInitPolicy::FittedSemantic(_))) {
            ensure!(cart.vocab_patches.is_empty() && resolved_projected_dense_edits.is_empty(),"transport witness requires a separately staged upstream checkpoint");
        }
        (plan,clipboard_slots) = pin_intent::lower(checkpoint_dir,input.evidence_dir()?, &cart.pin_intents, plan)?;
    }

    for proj in &resolved_projected_dense_edits {
        if proj.protected_input_subspace.hidden_dim() != proj.cols {
            bail!(
                "ProjectedDenseEditSpec on {:?}: protected_input_subspace dim ({}) != cols ({})",
                proj.tensor_name,
                proj.protected_input_subspace.hidden_dim(),
                proj.cols
            );
        }
        let (q_rank, basis_rows) = proj.basis_rows_flat();
        plan.expected_shapes
            .insert(proj.tensor_name.clone(), (proj.rows, proj.cols));
        plan.insert_edit(
            proj.tensor_name.clone(),
            TensorEdit::AddProjectedDense2D {
                rows: proj.rows,
                cols: proj.cols,
                source: proj.source.clone(),
                protected_input_basis_rows: basis_rows,
                q_rank,
            },
        )
        .with_context(|| format!("scheduling projected dense edit on {:?}", proj.tensor_name))?;
    }

    let dense_targets_vocab = resolved_projected_dense_edits
        .iter()
        .any(|p| is_vocab_or_head_tensor_name(&p.tensor_name));
    let is_qwen3_export = hf
        .model_type
        .as_deref()
        .is_some_and(crate::numerics::checkpoint::qwen_config::is_qwen3_dense_model_type);

    let mut qwen3_vocab_layout_and_fim_before = None;
    if !cart.vocab_patches.is_empty()
        || dense_targets_vocab
        || (is_qwen3_export && !resolved_projected_dense_edits.is_empty())
    {
        let qwen_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)
            .context("parsing Qwen config.json for vocab/FIM verification")?;
        let layout = resolve_checkpoint_layout(checkpoint_dir, &qwen_cfg)
            .context("resolving checkpoint head binding for vocab/FIM verification")?;

        if dense_targets_vocab && layout.output_head_binding == OutputHeadBinding::TiedToEmbed {
            let headers = load_checkpoint_headers(checkpoint_dir)
                .context("loading checkpoint headers for tied dense vocab edit verification")?;
            let embed_key = layout.embed_tensor_key.as_str();
            let embed_proj = resolved_projected_dense_edits
                .iter()
                .find(|p| p.tensor_name == embed_key);
            for p in &resolved_projected_dense_edits {
                if is_vocab_or_head_tensor_name(&p.tensor_name) && p.tensor_name != embed_key {
                    let Some(ep) = embed_proj else {
                        bail!(
                            "B2: tie_word_embeddings=true checkpoint forbids one-sided projected_dense_edits on {:?} without matching edit on `{embed_key}`",
                            p.tensor_name
                        );
                    };
                    if p.rows != ep.rows
                        || p.cols != ep.cols
                        || p.source != ep.source
                        || p.protected_input_subspace != ep.protected_input_subspace
                    {
                        bail!(
                            "B2: tie_word_embeddings=true checkpoint forbids divergent projected_dense_edits between `{embed_key}` and {:?}",
                            p.tensor_name
                        );
                    }
                }
            }
            if let Some(ep) = embed_proj {
                let (q_rank, basis_rows) = ep.basis_rows_flat();
                for dup_key in EMBED_TENSOR_CANDIDATES
                    .into_iter()
                    .chain(LM_HEAD_TENSOR_CANDIDATES)
                {
                    if dup_key != embed_key
                        && headers.contains_key(dup_key)
                        && !resolved_projected_dense_edits
                            .iter()
                            .any(|p| p.tensor_name == dup_key)
                    {
                        plan.expected_shapes
                            .insert(dup_key.to_string(), (ep.rows, ep.cols));
                        plan.insert_edit(
                            dup_key.to_string(),
                            TensorEdit::AddProjectedDense2D {
                                rows: ep.rows,
                                cols: ep.cols,
                                source: ep.source.clone(),
                                protected_input_basis_rows: basis_rows.clone(),
                                q_rank,
                            },
                        )
                        .with_context(|| {
                            format!(
                                "mirroring tied projected_dense_edits onto duplicate `{dup_key}`"
                            )
                        })?;
                    }
                }
            }
        }

        if qwen_cfg.is_qwen3_dense() {
            for vp in &cart.vocab_patches {
                if QWEN3_FIM_PROTECTED_IDS.contains(&vp.token_id) {
                    bail!(
                        "vocab_patches entry {:?} targets protected Qwen3 FIM token_id={} in 151659..=151664",
                        vp.label,
                        vp.token_id
                    );
                }
            }
            let fim_before = compute_qwen3_fim_rows_sha256(checkpoint_dir, &layout)
                .context("computing pre-export Qwen3 FIM rows SHA-256")?;
            qwen3_vocab_layout_and_fim_before = Some((layout.clone(), fim_before));
        }

        if !cart.vocab_patches.is_empty() {
            let headers = load_checkpoint_headers(checkpoint_dir)
                .context("loading checkpoint headers for vocab_patches export")?;
            let mut seen_patch_tokens = std::collections::BTreeSet::new();
            let mut embed_rows = BTreeMap::new();
            let mut untied_head_rows = BTreeMap::new();
            for vp in &cart.vocab_patches {
                if !seen_patch_tokens.insert(vp.token_id) {
                    bail!(
                        "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                        vp.token_id,
                        vp.label
                    );
                }
                let row_idx = vp.token_id as usize;
                match layout.output_head_binding {
                    OutputHeadBinding::TiedToEmbed => {
                        if let Some(ref u_row) = vp.unembed_row {
                            if u_row != &vp.embed_row {
                                bail!(
                                    "vocab_patches entry {:?} (token_id={}) specifies distinct embed_row vs unembed_row on a tie_word_embeddings=true checkpoint",
                                    vp.label,
                                    vp.token_id
                                );
                            }
                        }
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                    }
                    OutputHeadBinding::Untied => {
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                        let head_vec = vp
                            .unembed_row
                            .clone()
                            .unwrap_or_else(|| vp.embed_row.clone());
                        untied_head_rows.insert(row_idx, head_vec);
                    }
                }
            }

            plan.insert_edit(
                layout.embed_tensor_key.clone(),
                TensorEdit::ReplaceRows2D {
                    append: None,
                    rows_by_index: embed_rows.clone(),
                },
            )
            .context("scheduling embed_tokens vocab_patches")?;

            match layout.output_head_binding {
                OutputHeadBinding::TiedToEmbed => {
                    for dup_key in EMBED_TENSOR_CANDIDATES
                        .into_iter()
                        .chain(LM_HEAD_TENSOR_CANDIDATES)
                    {
                        if dup_key != layout.embed_tensor_key && headers.contains_key(dup_key) {
                            plan.insert_edit(
                                dup_key.to_string(),
                                TensorEdit::ReplaceRows2D {
                                    append: None,
                                    rows_by_index: embed_rows.clone(),
                                },
                            )
                            .context("mirroring tied vocab_patches onto duplicate tied tensor")?;
                        }
                    }
                }
                OutputHeadBinding::Untied => {
                    plan.insert_edit(
                        layout.output_head_tensor_key.clone(),
                        TensorEdit::ReplaceRows2D {
                            append: None,
                            rows_by_index: untied_head_rows,
                        },
                    )
                    .context("scheduling untied lm_head vocab_patches")?;
                }
            }
            emitted_banks.push("vocab_patches".to_string());
        }
    }

    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;

    certified::read_back(staged.stage_dir(), &hf, &cart, exported_widened_slots)?;
    pin_intent::verify_signals(checkpoint_dir, staged.stage_dir(), &cart.pin_intents)
        .context("verifying staged PinIntent control signals")?;
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(staged.stage_dir())
            .context("post-stage tied vocabulary/head equality check failed")?;
    }

    let (fim_before_opt, fim_after_opt) = if let Some((ref layout, ref fim_before)) =
        qwen3_vocab_layout_and_fim_before
    {
        let fim_after = compute_qwen3_fim_rows_sha256(staged.stage_dir(), layout)
            .context("computing post-stage Qwen3 FIM rows SHA-256")?;
        if &fim_after != fim_before {
            bail!(
                "R2-16 Qwen3 protected FIM rows (151659..=151664) mutated during export ({fim_before} -> {fim_after})"
            );
        }
        (Some(fim_before.clone()), Some(fim_after))
    } else {
        (None, None)
    };

    write_exported_model_provenance(
        staged.stage_dir(),
        &prov,
        exported_widened_slots,
        &emitted_banks,
    )?;
    if let Some(sha) = native_pin_digest {
        let mut binding = None;
        if let Some((source, origin)) = original {
            source.verify_at(checkpoint_dir)?;
            if let (ExportInput::Manifest(path), NativeSourceCommitment::Published {source_manifest_sha256, ..}) = (&input, &origin) {
                let current = format!("{:x}", Sha256::digest(std::fs::read(path)?));
                ensure!(current == *source_manifest_sha256, "original native manifest changed during export");
            }
            binding = Some(origin);
        }
        pin_intent::install_recurrent_marker(staged.stage_dir(), &cart.pin_intents, &clipboard_slots, &sha, binding)?;
    }
    let mut export_receipt = ExportSafetensorsReceipt {
        clipboard_slots,
        placement_custody,
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: placement.as_str().to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        installed_substrate: super::staging::installed_substrate(&staged)?,
        physical_targets,
        qwen3_fim_rows_sha256_before: fim_before_opt,
        qwen3_fim_rows_sha256_after: fim_after_opt,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed")?;
    Ok(export_receipt)
}

fn empty_physical_plan(strategy: OutputStrategy) -> CheckpointPatchPlan {
    let mut plan = CheckpointPatchPlan::default();
    plan.output_strategy = strategy;
    plan
}

fn same_native_slot_edits(
    a: &[LayerNativeMlpReplaceSpec],
    b: &[LayerNativeMlpReplaceSpec],
) -> bool {
    let same_bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|v| v.to_bits())
            .eq(b.iter().map(|v| v.to_bits()))
    };
    a.len() == b.len()
        && a.iter().zip(b).all(|(left, right)| {
            left.layer_index == right.layer_index
                && left.slot_indices == right.slot_indices
                && same_bits(&left.gate_rows, &right.gate_rows)
                && same_bits(&left.up_rows, &right.up_rows)
                && same_bits(&left.down_cols, &right.down_cols)
        })
}
