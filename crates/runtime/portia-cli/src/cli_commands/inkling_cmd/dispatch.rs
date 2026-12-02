use super::*;

/// Dispatch `portia-cli inkling <sub-action>`.
pub fn inkling_subcommand(action: InklingSubcommand) -> Result<()> {
    match action {
        InklingSubcommand::FrameEffort { effort_milli } => {
            let effort = portia_core::TmlReasoningEffort::from_milli(effort_milli)
                .context("effort-milli must be in 0..1000")?;
            println!("{}", effort.system_wire());
            Ok(())
        }
        InklingSubcommand::VerifyIsa { unpadded_limit } => {
            let limit = unpadded_limit.unwrap_or(INKLING_UNPADDED_VOCAB_SIZE as u32);
            let report =
                verify_exo_isa_in_bounds_with_limit(limit).context("verify_exo_isa_in_bounds failed")?;
            let rewritten_count = report.cloned_channels.len() + report.cloned_roles.len();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "unpadded_vocab_limit": limit,
                    "native_channel": report.native_channel,
                    "cloned_channels": report.cloned_channels,
                    "cloned_roles": report.cloned_roles,
                    "rewritten_token_count": rewritten_count,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchTokenizer {
            input_dir,
            output_dir,
            specs_json,
        } => {
            let specs: Vec<SpecialTokenRewriteSpec> = match specs_json {
                Some(ref p) => {
                    let raw = std::fs::read_to_string(p)
                        .with_context(|| format!("failed reading {}", p.display()))?;
                    serde_json::from_str(&raw)
                        .with_context(|| format!("invalid SpecialTokenRewriteSpec JSON in {}", p.display()))?
                }
                None => canonical_exo_isa_rewrite_specs()?,
            };
            let rewritten = patch_inkling_tokenizer_dir(&input_dir, &output_dir, &specs)
                .context("patch_inkling_tokenizer_dir failed")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "output_dir": output_dir,
                    "rewritten_count": rewritten.len(),
                    "rewritten_tokens": rewritten,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchAlcoves {
            checkpoint_dir,
            spec_json,
            bundle_dir,
            skeleton_safetensors,
            l23_geodesic_antitilt,
            out_dir,
            copy_unmodified_shards,
            patch_exo_tokenizer,
        } => {
            let input_source =
                InklingCompileInputSource::try_from_cli_flags("patch-alcoves", spec_json, bundle_dir, false)?;
            match input_source {
                InklingCompileInputSource::SpecJson(s_path) => {
                    let outcome = run_inkling_patch_alcoves(
                        &checkpoint_dir,
                        &s_path,
                        &out_dir,
                        copy_unmodified_shards,
                        patch_exo_tokenizer,
                    )?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "ok": true,
                            "out_dir": out_dir,
                            "patch_receipt": outcome.patch,
                            "rewritten_tokens": outcome.tokenizer.rewritten_tokens(),
                        }))?
                    );
                }
                InklingCompileInputSource::D1BundleDir(b_dir) => {
                    let outcome = run_inkling_patch_alcoves_from_d1_bundle(
                        &checkpoint_dir,
                        &b_dir,
                        skeleton_safetensors.as_deref(),
                        l23_geodesic_antitilt,
                        &out_dir,
                        copy_unmodified_shards,
                        patch_exo_tokenizer,
                    )?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "ok": true,
                            "out_dir": out_dir,
                            "patch_receipt": outcome.patch.patch,
                            "rewritten_tokens": outcome.patch.tokenizer.rewritten_tokens(),
                            "layer_audits": outcome.compiled.layer_audits,
                            "l23_antitilt_receipt": outcome.compiled.l23_antitilt_receipt,
                            "readout_certificate": outcome.compiled.readout_certificate,
                            "skeleton_simulation_passed": outcome.compiled.skeleton_simulation.passed,
                        }))?
                    );
                }
            }
            Ok(())
        }
        InklingSubcommand::Compile(args) => staged::compile(args),
        InklingSubcommand::CompileManifest(args) => manifest::compile_manifest(args),
        InklingSubcommand::ExtractSkeleton {
            checkpoint_dir,
            out_safetensors,
        } => {
            let receipt = run_inkling_extract_skeleton(&checkpoint_dir, &out_safetensors)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "receipt": receipt,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::SimulateSkeleton {
            skeleton_safetensors,
            spec_json,
            out_json,
            nullspace_tol,
        } => {
            let report = run_inkling_simulate_skeleton(
                &skeleton_safetensors,
                &spec_json,
                nullspace_tol,
                out_json.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                bail!(
                    "skeleton surgery simulation failed closed (max_causal_reader_abs_cos={:.3e}, max_outlier={:.3e})",
                    report.max_causal_reader_abs_cos,
                    report.max_outlier_coord_abs
                );
            }
            Ok(())
        }
        InklingSubcommand::HippocraticPreflight {
            checkpoint_dir,
            worker_url,
            patch_safetensors,
            is_delta,
            cartridge_json,
            patched_checkpoint_dir,
            out_json,
            kl_budget_nats,
            prompts_per_habitat,
            max_new_tokens,
            effort,
            seed,
        } => {
            let backend = InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)?;
            let report = match backend {
                InklingLabBackend::ResidentWorkerHttp { url } => {
                    if patched_checkpoint_dir.is_some() {
                        bail!("`--patched-checkpoint-dir` cannot be combined with `--worker-url`; pass `--patch-safetensors` or `--cartridge-json` instead");
                    }
                    run_remote_hippocratic_preflight(
                        &url,
                        patch_safetensors.as_deref(),
                        is_delta,
                        cartridge_json.as_deref(),
                        out_json.as_deref(),
                        kl_budget_nats,
                        prompts_per_habitat,
                        max_new_tokens,
                        effort,
                        seed,
                    )?
                }
                InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
                    let mut py_args = vec![
                        "hippocratic".to_string(),
                        "--checkpoint-dir".to_string(),
                        ckpt.display().to_string(),
                        "--kl-budget-nats".to_string(),
                        kl_budget_nats.to_string(),
                        "--prompts-per-habitat".to_string(),
                        prompts_per_habitat.to_string(),
                        "--max-new-tokens".to_string(),
                        max_new_tokens.to_string(),
                        "--effort".to_string(),
                        effort.to_string(),
                        "--seed".to_string(),
                        seed.to_string(),
                    ];
                    if let Some(ref p) = patch_safetensors {
                        py_args.push("--patch-safetensors".to_string());
                        py_args.push(p.display().to_string());
                    }
                    if is_delta {
                        py_args.push("--is-delta".to_string());
                    }
                    if let Some(ref c) = cartridge_json {
                        py_args.push("--cartridge-json".to_string());
                        py_args.push(c.display().to_string());
                    }
                    if let Some(ref pcd) = patched_checkpoint_dir {
                        py_args.push("--patched-checkpoint-dir".to_string());
                        py_args.push(pcd.display().to_string());
                    }
                    if let Some(ref oj) = out_json {
                        py_args.push("--out-json".to_string());
                        py_args.push(oj.display().to_string());
                    }

                    let stdout = invoke_inkling_lab_python(&py_args)?;
                    serde_json::from_str(&stdout)
                        .context("invalid HippocraticPreflightReport JSON emitted by inkling_lab")?
                }
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                bail!(
                    "Hippocratic preflight failed closed (max_weighted_kl_nats={:.4e}, firewall_clean={})",
                    report.max_weighted_kl_nats,
                    report.deepswe_firewall_clean
                );
            }
            Ok(())
        }
        InklingSubcommand::LabCapture {
            checkpoint_dir,
            worker_url,
            spec_json,
            cartridge_json,
            out_dir,
            arm,
            run_id,
        } => match InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)? {
            InklingLabBackend::ResidentWorkerHttp { url } => {
                let (bundle_paths, worker_receipt) = run_remote_lab_capture(
                    &url,
                    &spec_json,
                    cartridge_json.as_deref(),
                    out_dir,
                    arm,
                    &run_id,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "bundle_paths": bundle_paths,
                        "worker_receipt": worker_receipt,
                    }))?
                );
                Ok(())
            }
            InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
                let raw_spec = std::fs::read_to_string(&spec_json)
                    .with_context(|| format!("failed reading {}", spec_json.display()))?;
                let parsed_spec: CaptureSpecManifest =
                    serde_json::from_str(&raw_spec).with_context(|| {
                        format!("invalid CaptureSpecManifest JSON in {}", spec_json.display())
                    })?;
                let target_out = out_dir.unwrap_or_else(|| parsed_spec.out_dir.clone());

                let py_args = build_local_lab_capture_py_args(
                    &ckpt,
                    &spec_json,
                    &target_out,
                    arm,
                    &run_id,
                    cartridge_json.as_deref(),
                );
                let stdout = invoke_inkling_lab_python(&py_args)?;
                let bundle_paths = verify_bundle_files_exist(&target_out)?;
                let py_json: serde_json::Value =
                    serde_json::from_str(&stdout).context("invalid JSON emitted by inkling_lab capture")?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "bundle_paths": bundle_paths,
                        "worker_receipt": py_json,
                    }))?
                );
                Ok(())
            }
        },
        InklingSubcommand::LabEvalPatch {
            checkpoint_dir,
            worker_url,
            spec_json,
            out_dir,
            run_id,
        } => match InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)? {
            InklingLabBackend::ResidentWorkerHttp { url } => {
                let remote_report = run_remote_lab_eval_patch(&url, &spec_json, out_dir, &run_id)?;
                println!("{}", serde_json::to_string_pretty(&remote_report)?);
                Ok(())
            }
            InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
                let raw_spec = std::fs::read_to_string(&spec_json)
                    .with_context(|| format!("failed reading {}", spec_json.display()))?;
                let parsed_spec: PatchEvalSpecManifest =
                    serde_json::from_str(&raw_spec).with_context(|| {
                        format!("invalid PatchEvalSpecManifest JSON in {}", spec_json.display())
                    })?;
                if matches!(parsed_spec.tasks_or_prompts, PatchEvalTargetSpec::GymTasks { .. }) {
                    bail!(
                        "standalone `portia-cli inkling lab-eval-patch` supports only `prompts` targets; run containerized `gym_tasks` evaluations via `portia-lab gym`"
                    );
                }
                let target_out = out_dir.or_else(|| parsed_spec.out_dir.clone());

                let mut py_args = vec![
                    "eval-patch".to_string(),
                    "--checkpoint-dir".to_string(),
                    ckpt.display().to_string(),
                    "--spec".to_string(),
                    spec_json.display().to_string(),
                    "--run-id".to_string(),
                    run_id,
                ];
                if let Some(ref td) = target_out {
                    py_args.push("--out-dir".to_string());
                    py_args.push(td.display().to_string());
                }
                let stdout = invoke_inkling_lab_python(&py_args)?;
                if let Some(ref td) = target_out {
                    let _ = verify_bundle_files_exist(td)?;
                }
                let py_json: serde_json::Value = serde_json::from_str(&stdout)
                    .context("invalid JSON emitted by inkling_lab eval-patch")?;
                println!("{}", serde_json::to_string_pretty(&py_json)?);
                Ok(())
            }
        },
    }
}
