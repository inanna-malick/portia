use super::*;

const DEFAULT_REMOTE_LAB_TIMEOUT: Duration = Duration::from_secs(1_800);

struct StagingCleanupGuard(PathBuf);

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn download_bundle_blobs_to_dir(
    blob_client: &HttpBlobClient,
    bundle_blobs: &serde_json::Value,
    target_out: &Path,
) -> Result<ParquetSafetensorsBundlePaths> {
    let obj = bundle_blobs
        .as_object()
        .context("expected `bundle_blobs` JSON object mapping bundle filenames to SHA-256 digests")?;
    std::fs::create_dir_all(target_out)
        .with_context(|| format!("failed creating bundle dir {}", target_out.display()))?;

    let seq = CLI_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = target_out.join(format!(".staging_download_{}_{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging_dir);
    std::fs::create_dir_all(&staging_dir)
        .with_context(|| format!("failed creating download staging dir {}", staging_dir.display()))?;
    let _cleanup = StagingCleanupGuard(staging_dir.clone());

    let staged_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&staging_dir);
    let mut expected_digests = BTreeMap::new();
    for (file_key, snake_key, dst_path) in [
        (
            ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
            "anchors_parquet",
            &staged_paths.anchors_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
            "expert_fires_parquet",
            &staged_paths.expert_fires_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
            "attn_spans_parquet",
            &staged_paths.attn_spans_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::STATES_FILENAME,
            "states_safetensors",
            &staged_paths.states_safetensors,
        ),
    ] {
        let sha = obj
            .get(file_key)
            .or_else(|| obj.get(snake_key))
            .and_then(serde_json::Value::as_str)
            .with_context(|| {
                format!("missing SHA-256 entry for `{file_key}` in `bundle_blobs`: {bundle_blobs}")
            })?;
        blob_client
            .download_blob_to_path(sha, dst_path, false)
            .with_context(|| {
                format!(
                    "failed downloading `{file_key}` blob {sha} into {}",
                    dst_path.display()
                )
            })?;
        expected_digests.insert(file_key.to_string(), sha.trim().to_ascii_lowercase());
    }

    install_verified_d1_generation_from_staging(&staging_dir, target_out, Some(&expected_digests))
        .with_context(|| {
            format!(
                "failed installing verified D1 generation into {}",
                target_out.display()
            )
        })
}

/// Run `portia-cli inkling hippocratic-preflight --worker-url <URL>` against `<origin>/lab/hippocratic`.
#[allow(clippy::too_many_arguments)]
pub fn run_remote_hippocratic_preflight(
    worker_url: &str,
    patch_safetensors: Option<&Path>,
    is_delta: bool,
    cartridge_json: Option<&Path>,
    out_json: Option<&Path>,
    kl_budget_nats: f64,
    prompts_per_habitat: usize,
    max_new_tokens: usize,
    effort: f64,
    seed: u64,
) -> Result<HippocraticPreflightReport> {
    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;
    let mut payload = serde_json::json!({
        "is_delta": is_delta,
        "kl_budget_nats": kl_budget_nats,
        "prompts_per_habitat": prompts_per_habitat,
        "max_new_tokens": max_new_tokens,
        "effort": effort,
        "seed": seed,
    });
    if let Some(patch_p) = patch_safetensors {
        let sha = blob_client
            .ensure_blob_uploaded(patch_p)
            .with_context(|| format!("failed uploading --patch-safetensors {}", patch_p.display()))?;
        payload["patch_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["patch_safetensors_blob_sha256"] = serde_json::Value::String(sha);
    }
    if let Some(cart_p) = cartridge_json {
        let sha = blob_client
            .ensure_blob_uploaded(cart_p)
            .with_context(|| format!("failed uploading --cartridge-json {}", cart_p.display()))?;
        payload["cartridge_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["cartridge_json_blob_sha256"] = serde_json::Value::String(sha);
    }

    let resp_val = blob_client
        .post_lab_json("hippocratic", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/hippocratic failed")?;
    let report_val = resp_val.get("report").unwrap_or(&resp_val);
    let report: HippocraticPreflightReport = serde_json::from_value(report_val.clone())
        .context("invalid HippocraticPreflightReport JSON returned by /lab/hippocratic")?;

    if let Some(oj) = out_json {
        if let Some(parent) = oj.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(oj, format!("{}\n", serde_json::to_string_pretty(&report)?))?;
    }
    Ok(report)
}

/// Run `portia-cli inkling lab-capture --worker-url <URL>` against `<origin>/lab/capture` and
/// materialize all 4 `bundle_blobs` (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) locally into `target_out`.
pub fn run_remote_lab_capture(
    worker_url: &str,
    spec_json: &Path,
    cartridge_json: Option<&Path>,
    out_dir: Option<PathBuf>,
    arm: D1ExperimentArm,
    run_id: &str,
) -> Result<(ParquetSafetensorsBundlePaths, serde_json::Value)> {
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let parsed_spec: CaptureSpecManifest = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid CaptureSpecManifest JSON in {}", spec_json.display()))?;
    let mut spec_wire: serde_json::Value = serde_json::from_str(&raw_spec)?;
    let target_out = out_dir.unwrap_or_else(|| parsed_spec.out_dir.clone());

    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;

    let embedded_cart_path = spec_wire
        .as_object()
        .and_then(|o| {
            o.get("cartridge_json")
                .or_else(|| o.get("cartridge_manifest_path"))
        })
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from);

    if let Some(obj) = spec_wire.as_object_mut() {
        obj.insert("out_dir".to_string(), serde_json::Value::String(String::new()));
        obj.remove("checkpoint_dir");
        obj.remove("cartridge_json");
        obj.remove("cartridge_manifest_path");
    }

    let mut payload = serde_json::json!({
        "spec": spec_wire,
        "arm": arm.as_str(),
        "run_id": run_id,
    });
    if let Some(cart_p) = cartridge_json.or(embedded_cart_path.as_deref()) {
        let sha = blob_client
            .ensure_blob_uploaded(cart_p)
            .with_context(|| format!("failed uploading cartridge JSON {}", cart_p.display()))?;
        payload["cartridge_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["cartridge_json_blob_sha256"] = serde_json::Value::String(sha);
    }

    let resp_val = blob_client
        .post_lab_json("capture", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/capture failed")?;
    let bundle_blobs = resp_val
        .get("bundle_blobs")
        .context("remote /lab/capture response missing `bundle_blobs` object")?;
    let bundle_paths = download_bundle_blobs_to_dir(&blob_client, bundle_blobs, &target_out)?;
    Ok((bundle_paths, resp_val))
}

/// Run `portia-cli inkling lab-eval-patch --worker-url <URL>` against `<origin>/lab/eval_patch`,
/// uploading local arm `.safetensors` / cartridge JSON files to `/blobs/{sha256}` (`arm_blobs`)
/// and downloading `bundle_blobs` when `target_out` is requested.
pub fn run_remote_lab_eval_patch(
    worker_url: &str,
    spec_json: &Path,
    out_dir: Option<PathBuf>,
    run_id: &str,
) -> Result<serde_json::Value> {
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let parsed_spec: PatchEvalSpecManifest = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid PatchEvalSpecManifest JSON in {}", spec_json.display()))?;
    if matches!(parsed_spec.tasks_or_prompts, PatchEvalTargetSpec::GymTasks { .. }) {
        bail!(
            "standalone `portia-cli inkling lab-eval-patch` supports only `prompts` targets; run containerized `gym_tasks` evaluations via `portia-lab gym`"
        );
    }

    let target_out = out_dir.or_else(|| parsed_spec.out_dir.clone());
    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;

    let mut arm_blobs: BTreeMap<String, String> = BTreeMap::new();
    for (arm_name, arm_spec) in &parsed_spec.arms {
        match &arm_spec.weights {
            PatchEvalArmWeights::UnpatchedStock => {}
            PatchEvalArmWeights::SafetensorsOverlay { safetensors_path, .. } => {
                let sha = blob_client
                    .ensure_blob_uploaded(safetensors_path)
                    .with_context(|| {
                        format!(
                            "failed uploading SafetensorsOverlay {} for arm {arm_name:?}",
                            safetensors_path.display()
                        )
                    })?;
                arm_blobs.insert(arm_name.clone(), sha);
            }
            PatchEvalArmWeights::CartridgeManifest { manifest_path } => {
                let sha = blob_client.ensure_blob_uploaded(manifest_path).with_context(|| {
                    format!(
                        "failed uploading CartridgeManifest {} for arm {arm_name:?}",
                        manifest_path.display()
                    )
                })?;
                arm_blobs.insert(arm_name.clone(), sha);
            }
        }
    }

    let mut spec_wire: serde_json::Value = serde_json::from_str(&raw_spec)?;
    if let Some(obj) = spec_wire.as_object_mut() {
        obj.remove("out_dir");
        obj.remove("checkpoint_dir");
        if let Some(arms_obj) = obj.get_mut("arms").and_then(serde_json::Value::as_object_mut) {
            for (arm_name, sha) in &arm_blobs {
                if let Some(w_obj) = arms_obj
                    .get_mut(arm_name)
                    .and_then(|a| a.get_mut("weights"))
                    .and_then(serde_json::Value::as_object_mut)
                {
                    w_obj.remove("safetensors_path");
                    w_obj.remove("manifest_path");
                    w_obj.insert("blob_sha256".to_string(), serde_json::Value::String(sha.clone()));
                    w_obj.insert(
                        "safetensors_blob_sha256".to_string(),
                        serde_json::Value::String(sha.clone()),
                    );
                    w_obj.insert(
                        "manifest_blob_sha256".to_string(),
                        serde_json::Value::String(sha.clone()),
                    );
                }
            }
        }
    }

    let payload = serde_json::json!({
        "spec": spec_wire,
        "arm_blobs": arm_blobs,
        "run_id": run_id,
        "emit_bundle_blobs": target_out.is_some(),
    });

    let mut resp_val = blob_client
        .post_lab_json("eval_patch", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/eval_patch failed")?;

    if let Some(ref td) = target_out {
        let bundle_blobs = resp_val
            .get("bundle_blobs")
            .context("remote /lab/eval_patch response missing `bundle_blobs` object")?;
        let bundle_paths = download_bundle_blobs_to_dir(&blob_client, bundle_blobs, td)?;
        if let Some(obj) = resp_val.as_object_mut() {
            obj.insert("bundle_paths".to_string(), serde_json::to_value(&bundle_paths)?);
        }
    }
    Ok(resp_val)
}
