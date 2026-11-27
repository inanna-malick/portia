use super::*;

/// Execute an untouched WSM scorer or standalone grader inside its documented `cwd` after passing `preflight`.
pub fn run_sealed_wsm_custody_arm(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let env_mux = std::env::var_os("PORTIA_WSM_ROW_A2_MUX_GEN")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    run_sealed_wsm_custody_arm_with_mux(wsm_repo_dir, preflight, env_mux.as_deref())
}

/// Execute an untouched WSM scorer (`RowA1`) or standalone `RowA2` / `RowB` judge/reducer.
pub fn run_sealed_wsm_custody_arm_with_mux(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
    row_a2_mux_generations_path: Option<&Path>,
) -> Result<Vec<HashedCustodyItemVerdict>> {
    let (verdicts, _) =
        run_sealed_wsm_custody_arm_inner(wsm_repo_dir, preflight, row_a2_mux_generations_path)?;
    Ok(verdicts)
}

fn claim_logical_arm_exclusively(isolated_arm_dir: &Path, arm_slug: &str) -> Result<PathBuf> {
    let suite_dir = isolated_arm_dir.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "isolated_arm_dir {} missing parent suite_dir",
            isolated_arm_dir.display()
        )
    })?;
    let claim_path = suite_dir.join(format!("{arm_slug}.claim"));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&claim_path)
        .with_context(|| {
            format!(
                "non-resuming one-shot custody violation: logical arm `{arm_slug}` already claimed at {}",
                claim_path.display()
            )
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    let init_payload = serde_json::json!({
        "arm_slug": arm_slug,
        "isolated_arm_dir": isolated_arm_dir,
        "state": "running",
    });
    f.write_all(&serde_json::to_vec_pretty(&init_payload)?)?;
    f.sync_all()?;
    Ok(claim_path)
}

fn finalize_logical_arm_claim(
    claim_path: &Path,
    arm_slug: &str,
    isolated_arm_dir: &Path,
    state: &str,
) {
    let payload = serde_json::json!({
        "arm_slug": arm_slug,
        "isolated_arm_dir": isolated_arm_dir,
        "state": state,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&payload) {
        let _ = fs::write(claim_path, bytes);
    }
}

pub(in crate::wsm_cmd::custody_runner) fn run_sealed_wsm_custody_arm_inner(
    wsm_repo_dir: &Path,
    preflight: &CustodyPreflightReceipt,
    row_a2_mux_generations_path: Option<&Path>,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    verify_sealed_arm_dir_ready(preflight)?;
    ensure!(
        wsm_repo_dir.is_dir(),
        "wsm_repo_dir does not exist: {}",
        wsm_repo_dir.display()
    );
    let reg = lookup_preflight_registration(&preflight.isolated_arm_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "isolated_arm_dir {} has no preflight registration (run preflight_untouched_wsm_runner first)",
            preflight.isolated_arm_dir.display()
        )
    })?;
    let canon_wsm = fs::canonicalize(wsm_repo_dir).unwrap_or_else(|_| wsm_repo_dir.to_path_buf());
    ensure!(
        canon_wsm == reg.wsm_repo_dir,
        "wsm_repo_dir provenance mismatch: launch {} != preflight {}",
        canon_wsm.display(),
        reg.wsm_repo_dir.display()
    );
    let current_scripts_sha = compute_wsm_runner_scripts_sha256(wsm_repo_dir)?;
    ensure!(
        current_scripts_sha == reg.wsm_scripts_sha256,
        "wsm_repo_dir runner scripts changed after preflight ({} != {})",
        current_scripts_sha,
        reg.wsm_scripts_sha256
    );

    let validated_mux_path: Option<PathBuf> = match preflight.row_kind {
        WsmEvalRowKind::RowA1StaticCheckpoint => {
            ensure!(
                row_a2_mux_generations_path.is_none(),
                "row_a2_mux_generations_path is forbidden under RowA1StaticCheckpoint"
            );
            None
        }
        WsmEvalRowKind::RowA2BranchlessRuntimeMux => {
            let raw_mux = row_a2_mux_generations_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "RowA2BranchlessRuntimeMux refuses silent --mode plain / --tools none execution; provide pre-generated row_a2_mux_generations_path inside custody_root or --cartridge + --register-mux-json"
                )
            })?;
            let custody_root = resolve_custody_root_for_preflight(preflight)?;
            let safe_mux = validate_path_inside_custody_root(
                &custody_root,
                raw_mux,
                "row_a2_mux_generations_path",
                true,
            )?;
            let bundle_audit_path = preflight.isolated_arm_dir.join("row_a2_bundle_audit.json");
            if bundle_audit_path.symlink_metadata().is_ok() {
                let audit_raw = fs::read(&bundle_audit_path)
                    .with_context(|| format!("failed reading {}", bundle_audit_path.display()))?;
                let audit_rec: RowA2BundleAuditRecord = serde_json::from_slice(&audit_raw)
                    .with_context(|| {
                        format!(
                            "invalid RowA2BundleAuditRecord in {}",
                            bundle_audit_path.display()
                        )
                    })?;
                verify_sealed_row_a2_generation_attestation(
                    &preflight.isolated_arm_dir,
                    preflight.suite,
                    &safe_mux,
                    &audit_rec.raw_checkpoint_sha256,
                    audit_rec.cartridge_sha256.as_deref(),
                    audit_rec.register_mux_sha256.as_deref(),
                    audit_rec.tensor_vm_bundle_sha256.as_deref(),
                )?;
            }
            Some(safe_mux)
        }
        WsmEvalRowKind::RowBLarkSpanCartridge => {
            ensure!(
                preflight
                    .isolated_arm_dir
                    .join("row_b_bundle_audit.json")
                    .is_file(),
                "RowBLarkSpanCartridge requires an attested `row_b_bundle_audit.json` from `execute_custody_eval` with `--cartridge`"
            );
            let raw_row_b = row_a2_mux_generations_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "RowBLarkSpanCartridge refuses plain WSM runner execution (--mode plain / --tools none); an explicit Row-B cartridge and attested generations inside custody_root are required"
                )
            })?;
            let custody_root = resolve_custody_root_for_preflight(preflight)?;
            Some(validate_path_inside_custody_root(
                &custody_root,
                raw_row_b,
                "row_b_cartridge_generations_path",
                true,
            )?)
        }
    };

    let checkpoint_dir = resolve_checkpoint_for_runner(preflight)?;
    let claim_path = claim_logical_arm_exclusively(&preflight.isolated_arm_dir, &reg.arm_slug)?;
    let python_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let arm_dir = &preflight.isolated_arm_dir;
    let mux_ref = validated_mux_path.as_deref();

    let eval_outcome = (|| -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
        let mut extra_strata = BTreeMap::new();
        let verdicts = match preflight.suite {
            WsmSuiteKind::Bbh27 => {
                let (v, s) = bbh::run_bbh_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    true,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::BbhCompose => {
                let (v, s) = bbh::run_bbh_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    false,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
                let (v, s) = ifeval::run_ifeval_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    preflight.suite,
                    mux_ref,
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::GsmTest => {
                let (v, s) = gsm::run_gsm_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    "test",
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::GsmHard => {
                let (v, s) = gsm::run_gsm_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    mux_ref,
                    "hard",
                )?;
                extra_strata.extend(s);
                v
            }
            WsmSuiteKind::TopicFenceMath => {
                let (tf_verdicts, s6_strata) = topic_fence::run_topic_fence_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    "math",
                    mux_ref,
                )?;
                extra_strata.extend(s6_strata);
                tf_verdicts
            }
            WsmSuiteKind::TopicFenceMl => {
                let (tf_verdicts, s6_strata) = topic_fence::run_topic_fence_custody_suite(
                    wsm_repo_dir,
                    &checkpoint_dir,
                    python_bin.as_ref(),
                    arm_dir,
                    "ml",
                    mux_ref,
                )?;
                extra_strata.extend(s6_strata);
                tf_verdicts
            }
        };

        let _ = validate_verdict_coverage("custody_arm", preflight.suite, &verdicts)?;
        Ok((verdicts, extra_strata))
    })();

    match &eval_outcome {
        Ok(_) => finalize_logical_arm_claim(
            &claim_path,
            &reg.arm_slug,
            &preflight.isolated_arm_dir,
            "completed",
        ),
        Err(_) => finalize_logical_arm_claim(
            &claim_path,
            &reg.arm_slug,
            &preflight.isolated_arm_dir,
            "failed",
        ),
    }
    eval_outcome
}
