use super::*;

fn resolve_scripts_dir() -> Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("PORTIA_HOME") {
        if !home.trim().is_empty() {
            candidates.push(PathBuf::from(home.trim()).join("scripts"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("scripts"));
        if let Some(p1) = cwd.parent() {
            candidates.push(p1.join("scripts"));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("scripts"));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(5) {
            candidates.push(anc.join("scripts"));
        }
    }
    if let Some(manifest_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        candidates.push(manifest_root.join("scripts"));
    }
    for cand in candidates {
        if cand.join("inkling_lab/__init__.py").is_file() {
            return Ok(cand);
        }
    }
    bail!("could not locate `scripts/inkling_lab/__init__.py` relative to workspace or PORTIA_HOME")
}

fn push_unique_ld(entries: &mut Vec<String>, cand: &str) {
    let trimmed = cand.trim();
    if !trimmed.is_empty() && !entries.iter().any(|e| e == trimmed) {
        entries.push(trimmed.to_owned());
    }
}

fn push_colon_env_ld(entries: &mut Vec<String>, var_name: &str) {
    if let Ok(val) = std::env::var(var_name) {
        for seg in val.split(':') {
            push_unique_ld(entries, seg);
        }
    }
}

fn build_python_ld_library_path(py_bin: &str) -> Option<String> {
    let mut entries: Vec<String> = Vec::new();
    push_colon_env_ld(&mut entries, "PORTIA_EXTRA_LD_LIBRARY_PATH");
    push_colon_env_ld(&mut entries, "NIX_LD_LIBRARY_PATH");

    for sys_dir in [
        "/run/opengl-driver/lib",
        "/run/opengl-driver-32/lib",
        "/run/current-system/sw/share/nix-ld/lib",
    ] {
        if Path::new(sys_dir).is_dir() {
            push_unique_ld(&mut entries, sys_dir);
        }
    }

    let raw_py = Path::new(py_bin);
    for candidate_py in [Some(raw_py.to_path_buf()), std::fs::canonicalize(raw_py).ok()]
        .into_iter()
        .flatten()
    {
        if let Some(prefix_dir) = candidate_py.parent().and_then(Path::parent) {
            let lib_dir = prefix_dir.join("lib");
            if lib_dir.is_dir() {
                push_unique_ld(&mut entries, &lib_dir.display().to_string());
            }
        }
    }

    push_colon_env_ld(&mut entries, "LD_LIBRARY_PATH");
    (!entries.is_empty()).then(|| entries.join(":"))
}

pub(super) fn invoke_inkling_lab_python(args: &[String]) -> Result<String> {
    let scripts_dir = resolve_scripts_dir()?;
    let worker_anchor = scripts_dir.join("portia_inkling_stdio_worker.py");
    let py_bin = resolve_default_worker_python(Some(&worker_anchor));

    let py_path = match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.trim().is_empty() => {
            format!("{}:{existing}", scripts_dir.display())
        }
        _ => scripts_dir.display().to_string(),
    };

    let mut cmd = Command::new(&py_bin);
    cmd.arg("-m")
        .arg("inkling_lab")
        .args(args)
        .env("PYTHONPATH", py_path)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1");
    if let Some(ld_path) = build_python_ld_library_path(&py_bin) {
        cmd.env("LD_LIBRARY_PATH", ld_path);
    }

    let output = cmd
        .output()
        .with_context(|| format!("failed spawning `{py_bin} -m inkling_lab`"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        bail!(
            "`python -m inkling_lab` exited with status {}:\nstdout:\n{}\nstderr:\n{}",
            output.status,
            stdout,
            stderr
        );
    }
    Ok(stdout)
}

/// Build the `python -m inkling_lab capture` CLI argv for local `--checkpoint-dir` execution,
/// forwarding `--cartridge-json <PATH>` whenever supplied.
#[must_use]
pub fn build_local_lab_capture_py_args(
    checkpoint_dir: &Path,
    spec_json: &Path,
    target_out: &Path,
    arm: D1ExperimentArm,
    run_id: &str,
    cartridge_json: Option<&Path>,
) -> Vec<String> {
    let mut py_args = vec![
        "capture".to_string(),
        "--checkpoint-dir".to_string(),
        checkpoint_dir.display().to_string(),
        "--spec".to_string(),
        spec_json.display().to_string(),
        "--out-dir".to_string(),
        target_out.display().to_string(),
        "--arm".to_string(),
        arm.as_str().to_string(),
        "--run-id".to_string(),
        run_id.to_string(),
    ];
    if let Some(cart_path) = cartridge_json {
        py_args.push("--cartridge-json".to_string());
        py_args.push(cart_path.display().to_string());
    }
    py_args
}

fn inspect_d1_bundle_and_mmap_states(
    bundle_dir: &Path,
) -> Result<(Vec<D1AnchorRecord>, HydratedLabStatesBundle, String)> {
    let report = validate_d1_bundle_dir(bundle_dir)
        .with_context(|| format!("failed validating D1 bundle {}", bundle_dir.display()))?;
    let mut comp_hasher = Sha256::new();
    if let Some(ref mf) = report.manifest {
        for (k, v) in &mf.files {
            comp_hasher.update(k.as_bytes());
            comp_hasher.update(b":");
            comp_hasher.update(v.as_bytes());
            comp_hasher.update(b"\n");
        }
    } else {
        for (name, p) in [
            (
                ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
                &report.paths.anchors_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
                &report.paths.attn_spans_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
                &report.paths.expert_fires_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::STATES_FILENAME,
                &report.paths.states_safetensors,
            ),
        ] {
            let sha = sha256_file_hex(p)?;
            comp_hasher.update(name.as_bytes());
            comp_hasher.update(b":");
            comp_hasher.update(sha.as_bytes());
            comp_hasher.update(b"\n");
        }
    }
    let capture_sha256 = hex::encode(comp_hasher.finalize());
    let (anchors, states) = load_hydrated_d1_bundle(bundle_dir)
        .with_context(|| format!("failed loading D1 bundle {}", bundle_dir.display()))?;
    if anchors.len() < 2 {
        bail!(
            "lab-capture bundle {} must contain at least 2 anchor rows for calibration (found {})",
            bundle_dir.display(),
            anchors.len()
        );
    }
    Ok((anchors, states, capture_sha256))
}

/// Compile a `D1` `lab-capture` bundle (`anchors.parquet` + `states.safetensors`) directly in pure Rust
/// via [`compile_inkling_from_d1_bundle`] (`0` `1e-3 * (mean_pos - mean_neg)` cutout, `0` JSON float ferry).
pub fn run_inkling_compile_d1_bundle(
    bundle_dir: &Path,
    skeleton_safetensors: Option<&Path>,
    target_bank: NonBaseCartridgeBank,
    target_visit_step: Option<VisitStepIndex>,
    compile_vocab_isa: bool,
    compile_role_obligations: bool,
    allow_unverified_gate1: bool,
) -> Result<CompiledD1BundleOutput> {
    let total_steps = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
    if let Some(step) = target_visit_step {
        if step.get() >= total_steps {
            bail!(
                "--target-visit-step {} out of range for Inkling-2-Mini (expected 0..{total_steps})",
                step.get()
            );
        }
    }
    let (anchors, states, capture_sha256) = inspect_d1_bundle_and_mmap_states(bundle_dir)?;
    let skeleton = match skeleton_safetensors {
        Some(skel_path) => Some(
            HydratedInklingSkeleton::from_safetensors_path(skel_path)
                .with_context(|| format!("failed loading skeleton {}", skel_path.display()))?,
        ),
        None => None,
    };
    let opts = D1BundleCompileOptions {
        target_bank: target_bank.as_cartridge_bank(),
        target_visit_step: target_visit_step.map(VisitStepIndex::get),
        compile_vocab_isa,
        compile_role_obligations,
        allow_unverified_gate1,
        capture_sha256: Some(capture_sha256),
        ..D1BundleCompileOptions::default()
    };
    compile_inkling_from_d1_bundle(&anchors, &states, skeleton.as_ref(), &opts).with_context(|| {
        format!(
            "compile_inkling_from_d1_bundle failed on {}",
            bundle_dir.display()
        )
    })
}

/// Compile zero-widening `UPSTREAM_QUIET_ALCOVES` (+ optional `CW-2` `L23` geodesic copy-head anti-tilt)
/// directly from a `D1` `lab-capture` bundle and stream-patch `checkpoint_dir -> out_dir` (`tensor_byte_delta == 0`).
pub fn run_inkling_patch_alcoves_from_d1_bundle(
    checkpoint_dir: &Path,
    bundle_dir: &Path,
    skeleton_safetensors: Option<&Path>,
    l23_geodesic_antitilt: bool,
    out_dir: &Path,
    copy_unmodified_shards: bool,
    patch_exo_tokenizer: bool,
) -> Result<D1AlcovePatchReceipt> {
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let (anchors, states, _capture_sha256) = inspect_d1_bundle_and_mmap_states(bundle_dir)?;

    let skeleton = if let Some(skel_path) = skeleton_safetensors {
        HydratedInklingSkeleton::from_safetensors_path(skel_path)
            .with_context(|| format!("failed loading skeleton {}", skel_path.display()))?
    } else {
        let tmp_path = std::env::temp_dir().join(format!(
            "portia_cli_alcove_skel_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let ext_res = extract_inkling_skeleton(checkpoint_dir, &tmp_path);
        let hyd_res = ext_res.and_then(|_| HydratedInklingSkeleton::from_safetensors_path(&tmp_path));
        let _ = std::fs::remove_file(&tmp_path);
        hyd_res.with_context(|| {
            format!(
                "failed auto-extracting skeleton from checkpoint {}",
                checkpoint_dir.display()
            )
        })?
    };

    let mut compiled = compile_quiet_alcoves_from_d1_bundle(
        &anchors,
        &states,
        &skeleton,
        None,
        l23_geodesic_antitilt,
        AlcoveHabitatPolicy::UpstreamQuietOnly,
    )
    .with_context(|| {
        format!(
            "compile_quiet_alcoves_from_d1_bundle failed on {}",
            bundle_dir.display()
        )
    })?;
    for audit in &compiled.layer_audits {
        if !audit.law7_passed {
            bail!(
                "Law-7 biorthogonal alcove audit failed closed on layer {} for {}",
                audit.layer_index.get(),
                bundle_dir.display()
            );
        }
    }
    compiled.plan.output_strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let patch_plan = compiled
        .plan
        .clone()
        .into_patch_plan(checkpoint_dir)
        .context("InklingAlcovePatchPlan::into_patch_plan failed")?;
    let patch = apply_checkpoint_patch(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    let tokenizer = if patch_exo_tokenizer {
        let specs = canonical_exo_isa_rewrite_specs()?;
        let rewritten = patch_inkling_tokenizer_dir(out_dir, out_dir, &specs)
            .context("patch_inkling_tokenizer_dir on exported checkpoint failed")?;
        TokenizerPatchOutcome::Rewritten(rewritten)
    } else {
        TokenizerPatchOutcome::Skipped
    };

    Ok(D1AlcovePatchReceipt {
        patch: AlcovePatchReceipt { patch, tokenizer },
        compiled,
    })
}

pub fn verify_bundle_files_exist(bundle_dir: &Path) -> Result<ParquetSafetensorsBundlePaths> {
    let paths = resolve_d1_bundle_read_paths(bundle_dir);
    for p in [
        &paths.anchors_parquet,
        &paths.expert_fires_parquet,
        &paths.attn_spans_parquet,
        &paths.states_safetensors,
    ] {
        if !p.is_file() {
            bail!(
                "expected bundle artifact missing after lab execution: {}",
                p.display()
            );
        }
    }
    Ok(paths)
}
