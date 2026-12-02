use super::*;

fn unwrap_manifest_json_obj(
    raw_doc: &serde_json::Value,
    cartridge_path: &Path,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let mut base_val = raw_doc.get("manifest").unwrap_or(raw_doc).clone();
    let obj = base_val.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!(
            "cartridge manifest in {} must be a JSON object",
            cartridge_path.display()
        )
    })?;
    for top_key in ["native_slot_replacements", "projected_dense_edits"] {
        if let Some(outer) = raw_doc.get(top_key) {
            if let Some(inner) = obj.get(top_key) {
                ensure!(inner == outer, "conflicting inner/outer {top_key} in {}", cartridge_path.display());
            } else {
                obj.insert(top_key.to_owned(), outer.clone());
            }
        }
    }
    Ok(obj.clone())
}

/// Durable edits are installed before the worker sees any switchable rows.
pub(in super::super) struct MixedGateMount {
    pub checkpoint: PathBuf,
    pub overlay: PathBuf,
    pub overlay_sha256: String,
    pub installed_sha256: String,
}

impl MixedGateMount {
    pub(in super::super) fn prepare(
        parsed: &ParsedGateManifest,
        cartridge: &Path,
        stock: &Path,
        dir: &Path,
        family: Option<&str>,
    ) -> Result<Self> {
        parsed.manifest.verify_schema_integrity()?;
        ensure!(parsed.manifest.bank_release.is_none() && parsed.manifest.compilation.is_none()
            && parsed.manifest.pin_intents.is_empty() && !parsed.manifest.has_physical_audit()
            && parsed.manifest.placement_study.is_none() && parsed.manifest.placement_profile.is_none(),
            "signed mixed programs require the verified native installation and its released overlay");
        let mut switched = unwrap_manifest_json_obj(&parsed.raw_doc, cartridge)?;
        let mut durable = switched.clone();
        durable.insert("widened_slots".into(), serde_json::json!(0));
        durable.insert("banks".into(), serde_json::json!({}));
        durable.remove("permanent_static");
        for field in [
            "native_slot_replacements",
            "projected_dense_edits",
            "vocab_patches",
        ] {
            switched.remove(field);
        }
        let durable_path = dir.join("native_stage.json");
        fs::write(&durable_path, serde_json::to_vec(&durable)?)?;
        let checkpoint = dir.join("native_stage_checkpoint");
        let installation = export_cartridge_to_safetensors_dir_with_receipt(
            stock,
            &durable_path,
            &checkpoint,
            &[],
            true,
            &ExportSafetensorsOptions {
                static_only: true,
                launch_options: WorkerLaunchOptions {
                    model_family: family.map(str::to_owned),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .with_context(|| format!("installing durable tensors from {}", cartridge.display()))?;
        let installed_sha256 = installation
            .installed_substrate
            .context("native worker checkpoint lacks an installed substrate receipt")?
            .sha256;
        let overlay = dir.join("switchable_stage.json");
        let bytes = serde_json::to_vec(&switched)?;
        let overlay_sha256 = hex::encode(Sha256::digest(&bytes));
        fs::write(&overlay, bytes)?;
        Ok(Self {
            checkpoint,
            overlay,
            overlay_sha256,
            installed_sha256,
        })
    }
}

pub(in super::super) struct StaticExportPhysicalGateInput<'a> {
    pub stock_ckpt_dir: &'a Path,
    pub explicit_exported_dir: Option<&'a Path>,
    pub mixed_mount: Option<&'a MixedGateMount>,
    pub cartridge_path: &'a Path,
    pub parsed: &'a ParsedGateManifest,
    pub model_family_hint: Option<&'a str>,
    pub prefix_token_batches: &'a [Vec<u32>],
    pub effective_layers: &'a [usize],
    pub stock_replies: &'a [InspectBf16ForwardReply],
    pub stock_sidecars: &'a [PathBuf],
    pub mounted_sidecars_by_bank: &'a BTreeMap<CartridgeBank, Vec<PathBuf>>,
    pub mounted_replies_by_bank: &'a BTreeMap<CartridgeBank, Vec<InspectBf16ForwardReply>>,
}

pub(in super::super) fn run_static_export_physical_gate_for_manifest(
    input: &StaticExportPhysicalGateInput<'_>,
    dtype_acc: &mut ReplyDtypeAccumulator,
) -> Result<BTreeMap<CartridgeBank, PhysicalGateWithSha>> {
    let export_tmp = tempfile::tempdir().context("failed creating bf16 physical export tempdir")?;
    let zw_dir = export_tmp.path().join("zero_widen_ref");
    let effective_family: Option<String> =
        input.model_family_hint.map(str::to_owned).or_else(|| {
            input
                .parsed
                .manifest
                .model_family()
                .ok()
                .flatten()
                .map(str::to_owned)
        });

    let zw_slots = NonZeroUsize::new(input.parsed.manifest.widened_slots.max(1)).expect("non-zero");
    export_zero_widen_checkpoint_with_family(
        input.stock_ckpt_dir,
        &zw_dir,
        zw_slots,
        true,
        effective_family.as_deref(),
    )
    .with_context(|| {
        format!(
            "failed exporting zero-widen reference checkpoint from {}",
            input.stock_ckpt_dir.display()
        )
    })?;

    let mut exports_by_bank = BTreeMap::new();
    let (primary_export_dir, primary_mounted_bank, mut phys_eval): (
        PathBuf,
        CartridgeBank,
        PhysicalGateWithSha,
    ) = if let Some(exp_dir) = input.explicit_exported_dir {
        let pe =
            run_bf16_physical_gate_with_sha_fraction(input.stock_ckpt_dir, &zw_dir, exp_dir, None)?;
        let bank = pe.export_bank(&input.parsed.swept_banks)?;
        (exp_dir.to_path_buf(), bank, pe)
    } else {
        let has_any_widened_entries = input
            .parsed
            .manifest
            .permanent_static
            .values()
            .any(|v| !v.is_empty())
            || input
                .parsed
                .manifest
                .banks
                .values()
                .any(|m| m.values().any(|v| !v.is_empty()));

        if !has_any_widened_entries {
            let effective_cart_json = if input.parsed.raw_doc.get("manifest").is_some() {
                let obj = unwrap_manifest_json_obj(&input.parsed.raw_doc, input.cartridge_path)?;
                let unwrapped_path = export_tmp.path().join("unwrapped_manifest.json");
                fs::write(
                    &unwrapped_path,
                    serde_json::to_vec(&serde_json::Value::Object(obj))?,
                )
                .context("failed writing unwrapped cartridge JSON")?;
                unwrapped_path
            } else {
                input.cartridge_path.to_path_buf()
            };
            let active_dir = export_tmp.path().join("active_static_export");
            let export_opts = ExportSafetensorsOptions {
                static_only: true,
                launch_options: WorkerLaunchOptions {
                    model_family: effective_family.clone(),
                    allow_cartridge_model_mismatch: false,
                    ..Default::default()
                },
                ..Default::default()
            };
            export_cartridge_to_safetensors_dir_with_receipt(
                input.stock_ckpt_dir,
                &effective_cart_json,
                &active_dir,
                &[],
                true,
                &export_opts,
            )
            .with_context(|| {
                format!(
                    "failed exporting static/native/vocab cartridge {} onto {}",
                    input.cartridge_path.display(),
                    input.stock_ckpt_dir.display()
                )
            })?;
            let pe = run_bf16_physical_gate_with_sha_fraction(
                input.stock_ckpt_dir,
                &zw_dir,
                &active_dir,
                None,
            )?;
            (active_dir, CartridgeBank::Base, pe)
        } else {
            let (base_for_widen, widened_cart_json) = if let Some(mixed) = input.mixed_mount {
                (mixed.checkpoint.clone(), mixed.overlay.clone())
            } else if input.parsed.raw_doc.get("manifest").is_some() {
                let full_obj =
                    unwrap_manifest_json_obj(&input.parsed.raw_doc, input.cartridge_path)?;
                let unwrapped_path = export_tmp.path().join("unwrapped_widened_manifest.json");
                fs::write(
                    &unwrapped_path,
                    serde_json::to_vec(&serde_json::Value::Object(full_obj))?,
                )
                .context("failed writing unwrapped widened cartridge JSON")?;
                (input.stock_ckpt_dir.to_path_buf(), unwrapped_path)
            } else {
                (
                    input.stock_ckpt_dir.to_path_buf(),
                    input.cartridge_path.to_path_buf(),
                )
            };

            let named_banks: Vec<CartridgeBank> = input
                .parsed
                .swept_banks
                .iter()
                .copied()
                .filter(|&b| b != CartridgeBank::Base)
                .collect();

            if named_banks.is_empty() {
                let active_dir = export_tmp.path().join("active_widened_export");
                export_cartridge_to_safetensors_dir_with_receipt(
                    &base_for_widen,
                    &widened_cart_json,
                    &active_dir,
                    &[],
                    true,
                    &ExportSafetensorsOptions {
                        static_only: false,
                        launch_options: WorkerLaunchOptions {
                            model_family: effective_family.clone(),
                            allow_cartridge_model_mismatch: false,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .with_context(|| {
                    format!(
                        "failed exporting full widened cartridge {} onto {}",
                        input.cartridge_path.display(),
                        base_for_widen.display()
                    )
                })?;
                let pe = run_bf16_physical_gate_with_sha_fraction(
                    input.stock_ckpt_dir,
                    &zw_dir,
                    &active_dir,
                    None,
                )?;
                (active_dir, CartridgeBank::Base, pe)
            } else {
                let mut first = None;
                for (b_ord, &bank) in named_banks.iter().enumerate() {
                    let bank_dir = export_tmp
                        .path()
                        .join(format!("active_widened_bank_{b_ord:02}"));
                    let inc = [bank.wire_key().to_string()];
                    export_cartridge_to_safetensors_dir_with_receipt(
                        &base_for_widen,
                        &widened_cart_json,
                        &bank_dir,
                        &inc,
                        true,
                        &ExportSafetensorsOptions {
                            static_only: false,
                            launch_options: WorkerLaunchOptions {
                                model_family: effective_family.clone(),
                                allow_cartridge_model_mismatch: false,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                    )
                    .with_context(|| {
                        format!(
                            "failed exporting full widened bank {} from {} onto {}",
                            bank.wire_key(),
                            input.cartridge_path.display(),
                            base_for_widen.display()
                        )
                    })?;
                    let bank_pe = run_bf16_physical_gate_with_sha_fraction(
                        input.stock_ckpt_dir,
                        &zw_dir,
                        &bank_dir,
                        None,
                    )?;
                    if first.is_none() {
                        first = Some((bank_dir, bank, bank_pe));
                    } else {
                        exports_by_bank.insert(bank, bank_pe);
                    }
                }
                first.expect("named_banks non-empty")
            }
        }
    };

    let active_model_str = primary_export_dir.to_string_lossy();
    let launch_opts = WorkerLaunchOptions {
        model_family: effective_family,
        ..Default::default()
    };
    let mut active_worker = StdioQwenWorkerClient::spawn_default_with_options(
        active_model_str.as_ref(),
        &portia_core::CartridgeRequestSpec::UnpatchedBase,
        &launch_opts,
    )
    .with_context(|| {
        format!(
            "failed spawning worker on exported checkpoint {}",
            primary_export_dir.display()
        )
    })?;
    active_worker.reset_session()?;
    let exp_vocab_width = super::super::live_worker_gate::sidecar_vocab_width(&mut active_worker)?;
    let mut exp_argmax_matches = 0usize;
    let mut exp_sha_matches = 0usize;
    let mut exp_max_logit_diff = 0.0_f64;
    let mounted_sidecars = input.mounted_sidecars_by_bank.get(&primary_mounted_bank);
    let mounted_replies = input.mounted_replies_by_bank.get(&primary_mounted_bank);
    let mut em_max_diff: Option<f64> = None;
    let mut em_all_bit_identical = true;

    for (idx, batch) in input.prefix_token_batches.iter().enumerate() {
        let exp_sc = export_tmp
            .path()
            .join(format!("exported_active_p{idx:04}.safetensors"));
        let exp_reply = WorkerTransport::inspect_bf16_forward(
            &mut active_worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: input.effective_layers.to_vec(),
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(exp_sc.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 16,
            },
        )
        .with_context(|| format!("exported active inspect_bf16_forward failed on prefix {idx}"))?;
        dtype_acc.observe(&exp_reply);
        verify_sidecar_logits_against_reply(&exp_sc, batch.len(), exp_vocab_width, &exp_reply)
            .with_context(|| {
            format!("exported active bf16 `logits` sidecar failed validation on prefix {idx}")
        })?;
        let diff = sidecar_bf16_max_abs_diff(
            &input.stock_sidecars[idx],
            &exp_sc,
            "logits",
            batch.len(),
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "exported active bf16 `logits` sidecar mismatch or non-finite values on prefix {idx}"
            )
        })?;
        let bytes_eq =
            sidecar_bf16_logits_bytes_equal(&input.stock_sidecars[idx], &exp_sc, batch.len())
                .unwrap_or(false);
        exp_max_logit_diff = exp_max_logit_diff.max(diff);
        if exp_reply.argmax_token_id == input.stock_replies[idx].argmax_token_id {
            exp_argmax_matches += 1;
        }
        if diff == 0.0
            && bytes_eq
            && !input.stock_replies[idx].full_logits_sha256.is_empty()
            && exp_reply.full_logits_sha256 == input.stock_replies[idx].full_logits_sha256
        {
            exp_sha_matches += 1;
        }

        if let (Some(m_scs), Some(m_reps)) = (mounted_sidecars, mounted_replies) {
            if let (Some(m_sc), Some(m_rep)) = (m_scs.get(idx), m_reps.get(idx)) {
                let m_diff = sidecar_bf16_max_abs_diff(m_sc, &exp_sc, "logits", batch.len())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "exported vs mounted bf16 `logits` sidecar mismatch on prefix {idx}"
                        )
                    })?;
                let m_bytes_eq =
                    sidecar_bf16_logits_bytes_equal(m_sc, &exp_sc, batch.len()).unwrap_or(false);
                em_max_diff = Some(em_max_diff.map_or(m_diff, |prev| prev.max(m_diff)));
                if m_diff != 0.0
                    || !m_bytes_eq
                    || m_rep.full_logits_sha256.is_empty()
                    || exp_reply.full_logits_sha256 != m_rep.full_logits_sha256
                {
                    em_all_bit_identical = false;
                }
            }
        }
    }
    let n_f64 = input.prefix_token_batches.len().max(1) as f64;
    let exp_argmax_frac = (exp_argmax_matches as f64) / n_f64;
    let exp_sha_frac = (exp_sha_matches as f64) / n_f64;
    let exp_bit_identical =
        exp_max_logit_diff == 0.0 && exp_sha_matches == input.prefix_token_batches.len();

    phys_eval
        .report
        .active_vs_zero_widen
        .max_abs_logit_diff_vs_control = phys_eval
        .report
        .active_vs_zero_widen
        .max_abs_logit_diff_vs_control
        .max(exp_max_logit_diff);
    phys_eval.report.active_vs_zero_widen.argmax_match_fraction = phys_eval
        .report
        .active_vs_zero_widen
        .argmax_match_fraction
        .min(exp_argmax_frac);
    phys_eval
        .report
        .active_vs_zero_widen
        .exact_logits_sha256_match_fraction = phys_eval
        .report
        .active_vs_zero_widen
        .exact_logits_sha256_match_fraction
        .min(exp_sha_frac);
    phys_eval
        .report
        .active_vs_zero_widen
        .bit_identical_all_positions &= exp_bit_identical;
    phys_eval.report.bit_identical_all_positions &= exp_bit_identical;

    if exp_max_logit_diff > ACTIVE_SILENT_MAX_LOGIT_TOL || exp_argmax_frac < 0.99 {
        phys_eval.report.active_vs_zero_widen.tolerance_gate_holds = false;
        phys_eval.report.tolerance_gate_holds = false;
        phys_eval.report.gate_holds = false;
    }
    phys_eval.exact_logits_sha256_match_fraction = phys_eval
        .exact_logits_sha256_match_fraction
        .min(exp_sha_frac);
    phys_eval.exported_vs_mounted_max_abs_logit_diff = em_max_diff;
    phys_eval.exported_vs_mounted_bit_identical = em_all_bit_identical;

    exports_by_bank.insert(primary_mounted_bank, phys_eval);
    Ok(exports_by_bank)
}
