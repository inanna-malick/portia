use super::*;

/// Execute full preflight, sealed external WSM scoring (or standalone `RowA2` / `RowB`
/// generation + judging), optional `custody_root`-confined verdict export, and paired control reduction.
pub fn execute_custody_eval(cfg: &CustodyEvalConfig) -> Result<CustodyAggregateReport> {
    execute_custody_eval_with_transcript(cfg, None)
}

/// Execute full preflight, external WSM scoring, paired control reduction, and optional
/// plain-text `--save-transcript-jsonl` export for Cell-1 Random-Seed Spot-Checking.
pub fn execute_custody_eval_with_transcript(
    cfg: &CustodyEvalConfig,
    save_transcript_jsonl: Option<&Path>,
) -> Result<CustodyAggregateReport> {
    if let Some(tp) = save_transcript_jsonl {
        assert_fresh_output_target(tp)?;
    }
    let mut row_b_cartridge_sha256: Option<String> = None;
    match cfg.row_kind {
        WsmEvalRowKind::RowA1StaticCheckpoint => {
            let has_non_a1_inputs = cfg.row_a2_mux_generations_path.is_some()
                || cfg.cartridge_path.is_some()
                || cfg.register_mux_json_path.is_some()
                || cfg.tensor_vm_bundle_dir.is_some();
            ensure!(
                !has_non_a1_inputs,
                "row_a2_mux_generations_path and --cartridge / --register-mux-json / --tensor-vm-bundle-dir are forbidden under RowA1StaticCheckpoint"
            );
        }
        WsmEvalRowKind::RowA2BranchlessRuntimeMux => {
            let has_live_mux_producer = cfg.cartridge_path.is_some()
                || cfg.register_mux_json_path.is_some()
                || cfg.tensor_vm_bundle_dir.is_some();
            if cfg.row_a2_mux_generations_path.is_some() && has_live_mux_producer {
                bail!(
                    "RowA2BranchlessRuntimeMux cannot specify both row_a2_mux_generations_path and live --cartridge / --register-mux-json / --tensor-vm-bundle-dir"
                );
            }
            if cfg.row_a2_mux_generations_path.is_none() {
                ensure!(
                    cfg.register_mux_json_path.is_some() || cfg.tensor_vm_bundle_dir.is_some(),
                    "RowA2BranchlessRuntimeMux forbids --mode plain / --tools none; provide pre-generated row_a2_mux_generations_path inside custody_root OR live --register-mux-json <PATH> / --tensor-vm-bundle-dir <DIR>"
                );
            }
        }
        WsmEvalRowKind::RowBLarkSpanCartridge => {
            ensure!(
                cfg.register_mux_json_path.is_none() && cfg.tensor_vm_bundle_dir.is_none(),
                "RowBLarkSpanCartridge forbids RowA2 --register-mux-json / --tensor-vm-bundle-dir flags"
            );
            let cart_path = cfg.cartridge_path.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "RowBLarkSpanCartridge forbids plain/unpatched execution; provide an explicit Row-B `--cartridge <MANIFEST.json>` and attested generations inside `custody_root`"
                )
            })?;
            let raw_str = cart_path.to_string_lossy();
            let trimmed = raw_str.trim();
            ensure!(
                !trimmed.is_empty()
                    && !trimmed.eq_ignore_ascii_case("none")
                    && !trimmed.eq_ignore_ascii_case("stock")
                    && cart_path.is_file(),
                "RowBLarkSpanCartridge requires an existing non-stock `--cartridge` manifest file, got {}",
                cart_path.display()
            );
            let cart_raw = fs::read(cart_path).with_context(|| {
                format!("failed reading Row-B cartridge {}", cart_path.display())
            })?;
            let cart_manifest: portia_compiler::wire::WireCartridgeManifestJson =
                serde_json::from_slice(&cart_raw).with_context(|| {
                    format!(
                        "invalid Row-B WireCartridgeManifestJson in {}",
                        cart_path.display()
                    )
                })?;
            ensure!(
                !cart_manifest.mode_grammars.is_empty()
                    || !cart_manifest.banks.is_empty()
                    || !cart_manifest.permanent_static.is_empty(),
                "RowBLarkSpanCartridge cartridge {} contains zero grammar/span/slot interventions",
                cart_path.display()
            );
            ensure!(
                cfg.row_a2_mux_generations_path.is_some(),
                "RowBLarkSpanCartridge refuses plain WSM runner fallback (--mode plain / --tools none); provide attested Row-B span-cartridge generations inside `custody_root`"
            );
            let mut h = Sha256::new();
            h.update(&cart_raw);
            row_b_cartridge_sha256 = Some(hex::encode(h.finalize()));
        }
    }

    let is_live_row_a2 = cfg.row_kind == WsmEvalRowKind::RowA2BranchlessRuntimeMux
        && cfg.row_a2_mux_generations_path.is_none();

    let (effective_cartridge_path, cartridge_sha256) = if is_live_row_a2 {
        match &cfg.cartridge_path {
            Some(cart_path) => {
                let raw_str = cart_path.to_string_lossy();
                let trimmed = raw_str.trim();
                if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("stock") {
                    (Some(PathBuf::from("none")), None)
                } else {
                    ensure!(
                        cart_path.is_file(),
                        "--cartridge path does not exist or is not a file: {}",
                        cart_path.display()
                    );
                    let sha = sha256_file_hex(cart_path)?;
                    (Some(cart_path.clone()), Some(sha))
                }
            }
            None => (Some(PathBuf::from("none")), None),
        }
    } else {
        (None, row_b_cartridge_sha256.clone())
    };

    let (loaded_mux_spec, register_mux_sha256) = match &cfg.register_mux_json_path {
        Some(mux_json_path) => {
            let mux_raw = fs::read(mux_json_path).with_context(|| {
                format!(
                    "failed reading --register-mux-json {}",
                    mux_json_path.display()
                )
            })?;
            let mux_spec: BranchlessBankMuxWireSpec = serde_json::from_slice(&mux_raw)
                .with_context(|| {
                    format!(
                        "failed parsing --register-mux-json {}",
                        mux_json_path.display()
                    )
                })?;
            mux_spec.validate().map_err(|e| {
                anyhow::anyhow!(
                    "invalid --register-mux-json {}: {e}",
                    mux_json_path.display()
                )
            })?;
            let mut h = Sha256::new();
            h.update(&mux_raw);
            (Some(mux_spec), Some(hex::encode(h.finalize())))
        }
        None => (None, None),
    };

    let validated_tensor_vm = match &cfg.tensor_vm_bundle_dir {
        Some(dir) => Some(validate_and_hash_tensor_vm_bundle_dir(dir)?),
        None => None,
    };

    let mut controls_by_name: BTreeMap<String, Vec<HashedCustodyItemVerdict>> = BTreeMap::new();
    for (ctrl_name, ctrl_path) in &cfg.control_arm_verdict_paths {
        let trimmed = ctrl_name.trim();
        ensure!(
            !trimmed.is_empty(),
            "control_arm_verdict_paths contains an empty control arm name"
        );
        let safe_ctrl = validate_path_inside_custody_root(
            &cfg.custody_root,
            ctrl_path,
            &format!("control_arm_verdict_paths[{trimmed}]"),
            true,
        )?;
        let items = load_sealed_custody_verdicts_json(&safe_ctrl, cfg.suite)?;
        let _ = validate_verdict_coverage(trimmed, cfg.suite, &items)?;
        controls_by_name.insert(trimmed.to_string(), items);
    }

    let validated_mux = match &cfg.row_a2_mux_generations_path {
        Some(mux_path) => Some(validate_path_inside_custody_root(
            &cfg.custody_root,
            mux_path,
            "row_a2_mux_generations_path",
            true,
        )?),
        None => None,
    };

    let mut preflight = preflight_untouched_wsm_runner(
        &cfg.wsm_repo_dir,
        &cfg.checkpoint_dir,
        &cfg.custody_root,
        &cfg.campaign_id,
        &cfg.arm_slug,
        cfg.suite,
        cfg.row_kind,
    )?;
    let raw_checkpoint_sha256 = preflight.checkpoint_or_bundle_sha256.clone();
    let tensor_vm_bundle_sha256 = validated_tensor_vm
        .as_ref()
        .map(|(_, mf_sha, st_sha)| compute_tensor_vm_bundle_sha256(mf_sha, st_sha));

    if let Some((_, ref mf_sha, ref st_sha)) = validated_tensor_vm {
        let mut combined = Sha256::new();
        combined.update(b"portia-wsm-row-a2-tensor-vm-v1\0");
        combined.update(preflight.checkpoint_or_bundle_sha256.as_bytes());
        combined.update(b"\0");
        combined.update(mf_sha.as_bytes());
        combined.update(b"\0");
        combined.update(st_sha.as_bytes());
        preflight.checkpoint_or_bundle_sha256 = hex::encode(combined.finalize());
    }
    if let Some(ref rb_sha) = row_b_cartridge_sha256 {
        let mut combined = Sha256::new();
        combined.update(b"portia-wsm-row-b-span-cartridge-v1\0");
        combined.update(preflight.checkpoint_or_bundle_sha256.as_bytes());
        combined.update(b"\0");
        combined.update(rb_sha.as_bytes());
        preflight.checkpoint_or_bundle_sha256 = hex::encode(combined.finalize());
        let rb_audit = serde_json::json!({
            "checkpoint_or_bundle_sha256": preflight.checkpoint_or_bundle_sha256,
            "row_b_cartridge_sha256": rb_sha,
        });
        write_sealed_file_mode_0600(
            &preflight.isolated_arm_dir.join("row_b_bundle_audit.json"),
            &serde_json::to_vec_pretty(&rb_audit)?,
        )?;
    }
    if is_live_row_a2 {
        let audit_payload = serde_json::json!({
            "checkpoint_or_bundle_sha256": preflight.checkpoint_or_bundle_sha256,
            "raw_checkpoint_sha256": raw_checkpoint_sha256,
            "cartridge_sha256": cartridge_sha256,
            "register_mux_sha256": register_mux_sha256,
            "tensor_vm_bundle_sha256": tensor_vm_bundle_sha256,
            "tensor_vm_manifest_sha256": validated_tensor_vm.as_ref().map(|(_, m, _)| m.as_str()),
            "tensor_vm_tables_safetensors_sha256": validated_tensor_vm.as_ref().map(|(_, _, t)| t.as_str()),
        });
        write_sealed_file_mode_0600(
            &preflight.isolated_arm_dir.join("row_a2_bundle_audit.json"),
            &serde_json::to_vec_pretty(&audit_payload)?,
        )?;
    }

    let validated_save_verdicts = match &cfg.save_verdicts_json {
        Some(save_path) => {
            let sp = validate_path_inside_custody_root(
                &cfg.custody_root,
                save_path,
                "save_verdicts_json",
                false,
            )?;
            assert_fresh_output_target(&sp)?;
            Some(sp)
        }
        None => None,
    };

    let t0 = Instant::now();
    let effective_mux_path = if let Some(ref cart_path) = effective_cartridge_path {
        let att_inputs = RowA2AttestationInputs {
            checkpoint_sha256: &raw_checkpoint_sha256,
            cartridge_sha256: cartridge_sha256.as_deref(),
            mux_spec_sha256: register_mux_sha256.as_deref(),
            tensor_vm_bundle_sha256: tensor_vm_bundle_sha256.as_deref(),
        };
        let generated_mux_path = generate_sealed_row_a2_mux_predictions(
            &cfg.wsm_repo_dir,
            &cfg.checkpoint_dir,
            cfg.model_family.as_deref(),
            cart_path,
            loaded_mux_spec.as_ref(),
            validated_tensor_vm.as_ref().map(|(d, _, _)| d.as_path()),
            &preflight,
            &att_inputs,
        )?;
        verify_sealed_row_a2_generation_attestation(
            &preflight.isolated_arm_dir,
            preflight.suite,
            &generated_mux_path,
            &raw_checkpoint_sha256,
            cartridge_sha256.as_deref(),
            register_mux_sha256.as_deref(),
            tensor_vm_bundle_sha256.as_deref(),
        )?;
        Some(generated_mux_path)
    } else {
        validated_mux
    };
    let (verdicts, extra_strata) = run_sealed_wsm_custody_arm_inner(
        &cfg.wsm_repo_dir,
        &preflight,
        effective_mux_path.as_deref(),
    )?;
    let elapsed = t0.elapsed().as_secs_f64();

    let mut report = reduce_paired_custody_aggregates(
        cfg.suite,
        cfg.row_kind,
        &cfg.arm_slug,
        &verdicts,
        &controls_by_name,
        elapsed,
    )?;
    report.unattested_external_import = cfg.row_a2_mux_generations_path.is_some();
    report.dataset_sha256 = compute_suite_dataset_sha256(&cfg.wsm_repo_dir, cfg.suite)?;
    for (k, v) in extra_strata {
        report.strata_scores_pct.insert(k, v);
    }

    if let Some(save_path) = &validated_save_verdicts {
        write_sealed_custody_verdicts_json(&cfg.custody_root, save_path, &verdicts)?;
    }
    if let Some(transcript_path) = save_transcript_jsonl {
        let tsha = transcript::export_plain_custody_transcript_jsonl(
            &cfg.wsm_repo_dir,
            &cfg.checkpoint_dir,
            cfg.model_family.as_deref(),
            &cfg.arm_slug,
            &preflight,
            effective_mux_path.as_deref(),
            &verdicts,
            transcript_path,
        )?;
        report.transcript_sha256 = Some(tsha);
    }
    if let Some(out_agg) = &cfg.out_aggregate_json {
        crate::write_json_atomic_persist(out_agg, &report)?;
    }

    Ok(report)
}
