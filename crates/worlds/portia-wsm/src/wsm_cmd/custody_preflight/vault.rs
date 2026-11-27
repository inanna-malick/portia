use super::*;

fn dir_contains_partial_artifact(dir: &Path) -> Result<bool> {
    for entry in WalkDir::new(dir).follow_links(false) {
        let entry = entry.with_context(|| format!("failed scanning {}", dir.display()))?;
        let name = entry.file_name().to_string_lossy();
        if name == ".partial" || name.ends_with(".partial") {
            return Ok(true);
        }
    }
    Ok(false)
}

fn create_dir_mode_0700(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false).mode(0o700);
        builder
            .create(path)
            .with_context(|| format!("failed creating 0700 directory {}", path.display()))?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed setting 0700 permissions on {}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
            .with_context(|| format!("failed creating isolated directory {}", path.display()))?;
    }
    Ok(())
}

fn ensure_dir_all_restricted(path: &Path) -> Result<()> {
    fs::create_dir_all(path).with_context(|| {
        format!(
            "failed creating custody parent directory {}",
            path.display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed setting 0700 permissions on {}", path.display()))?;
    }
    Ok(())
}

pub(super) fn allocate_sealed_arm_dir(
    custody_root: &Path,
    campaign_id: &str,
    arm_slug: &str,
    suite: WsmSuiteKind,
) -> Result<PathBuf> {
    validate_safe_slug("campaign_id", campaign_id)?;
    validate_safe_slug("arm_slug", arm_slug)?;

    if custody_root.symlink_metadata().is_ok() {
        ensure!(
            custody_root.is_dir(),
            "custody_root exists and is not a directory: {}",
            custody_root.display()
        );
    } else {
        ensure_dir_all_restricted(custody_root)?;
    }
    let canon_custody_root = fs::canonicalize(custody_root).with_context(|| {
        format!(
            "failed canonicalizing custody_root {}",
            custody_root.display()
        )
    })?;

    let mut cur = custody_root.to_path_buf();
    for seg in ["runs", campaign_id, suite_slug(suite)] {
        cur.push(seg);
        match cur.symlink_metadata() {
            Ok(meta) => {
                ensure!(
                    !meta.file_type().is_symlink(),
                    "custody boundary violation: custody directory segment {} must not be a symlink",
                    cur.display()
                );
                ensure!(
                    meta.is_dir(),
                    "suite_dir ancestor exists and is not a directory: {}",
                    cur.display()
                );
                let canon_seg = fs::canonicalize(&cur)
                    .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
                ensure!(
                    canon_seg.starts_with(&canon_custody_root) && canon_seg != canon_custody_root,
                    "custody boundary violation: {} ({}) resolves outside custody_root ({})",
                    cur.display(),
                    canon_seg.display(),
                    canon_custody_root.display()
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                create_dir_mode_0700(&cur)?;
                let canon_seg = fs::canonicalize(&cur)
                    .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
                ensure!(
                    canon_seg.starts_with(&canon_custody_root) && canon_seg != canon_custody_root,
                    "custody boundary violation: {} ({}) resolves outside custody_root ({})",
                    cur.display(),
                    canon_seg.display(),
                    canon_custody_root.display()
                );
            }
            Err(e) => {
                return Err(e).with_context(|| format!("failed stating {}", cur.display()));
            }
        }
    }
    let suite_dir = cur;
    let canon_suite_dir = fs::canonicalize(&suite_dir)
        .with_context(|| format!("failed canonicalizing suite_dir {}", suite_dir.display()))?;
    ensure!(
        canon_suite_dir.starts_with(&canon_custody_root) && canon_suite_dir != canon_custody_root,
        "custody boundary violation: suite_dir ({}) resolves outside custody_root ({})",
        canon_suite_dir.display(),
        canon_custody_root.display()
    );

    for forbidden in [
        suite_dir.join(arm_slug),
        suite_dir.join(format!("{arm_slug}.partial")),
        suite_dir.join(format!("{arm_slug}.claim")),
        suite_dir.join(format!("{arm_slug}.json")),
        suite_dir.join(format!("{arm_slug}.jsonl")),
        suite_dir.join(format!("{arm_slug}.json.partial")),
        suite_dir.join(format!("{arm_slug}.jsonl.partial")),
    ] {
        if forbidden.symlink_metadata().is_ok() {
            bail!(
                "non-resuming custody violation: pre-existing arm artifact found at {}",
                forbidden.display()
            );
        }
    }

    let arm_prefix = format!("{arm_slug}_");
    for entry in fs::read_dir(&canon_suite_dir)
        .with_context(|| format!("failed reading suite_dir {}", canon_suite_dir.display()))?
    {
        let entry = entry?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        let entry_path = entry.path();
        if name.starts_with(&arm_prefix) {
            if name.ends_with(".partial") {
                bail!(
                    "non-resuming custody violation: pre-existing .partial file {}",
                    entry_path.display()
                );
            }
            if entry.file_type()?.is_dir() && dir_contains_partial_artifact(&entry_path)? {
                bail!(
                    "non-resuming custody violation: pre-existing .partial artifact inside {}",
                    entry_path.display()
                );
            }
        }
    }

    let isolated_arm_dir = suite_dir.join(format!("{arm_slug}_{}", Uuid::new_v4()));
    ensure!(
        isolated_arm_dir.symlink_metadata().is_err(),
        "isolated_arm_dir collision at {}",
        isolated_arm_dir.display()
    );
    let partial_probe = isolated_arm_dir.with_extension("partial");
    ensure!(
        partial_probe.symlink_metadata().is_err(),
        "pre-existing .partial collision at {}",
        partial_probe.display()
    );

    create_dir_mode_0700(&isolated_arm_dir)?;
    let canon_isolated = fs::canonicalize(&isolated_arm_dir).with_context(|| {
        format!(
            "failed canonicalizing isolated_arm_dir {}",
            isolated_arm_dir.display()
        )
    })?;
    ensure!(
        canon_isolated.starts_with(&canon_suite_dir)
            && canon_isolated.starts_with(&canon_custody_root),
        "custody boundary violation: isolated_arm_dir ({}) escaped custody_root ({})",
        canon_isolated.display(),
        canon_custody_root.display()
    );
    Ok(isolated_arm_dir)
}

pub(super) fn stage_topic_fence_assets(
    wsm_repo_dir: &Path,
    isolated_arm_dir: &Path,
    suite: WsmSuiteKind,
) -> Result<()> {
    let fence = match suite {
        WsmSuiteKind::TopicFenceMath => "math",
        WsmSuiteKind::TopicFenceMl => "ml",
        other => bail!("unexpected non-TopicFence suite {other:?} in stage_topic_fence_assets"),
    };
    let workdir = isolated_arm_dir.join("topic_fence_workdir");
    create_dir_mode_0700(&workdir)?;
    let res_dir = workdir.join("res");
    create_dir_mode_0700(&res_dir)?;

    let s5_path = wsm_repo_dir.join("topic_fence").join("s5_eval.py");
    let s5_requires_q17_assets = fs::read_to_string(&s5_path)
        .ok()
        .is_some_and(|src| src.contains("probe_") && src.contains("mon_"));

    let fitted_dir = wsm_repo_dir.join("topic_fence").join("fitted");
    if !fitted_dir.is_dir() {
        ensure!(
            !s5_requires_q17_assets,
            "missing required topic_fence/fitted directory at {} for {suite:?}",
            fitted_dir.display()
        );
        return Ok(());
    }

    let mut json_sources: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&fitted_dir)
        .with_context(|| format!("failed reading {}", fitted_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::metadata(&path).with_context(|| {
            format!(
                "broken symlink or unreadable entry in {}: {}",
                fitted_dir.display(),
                path.display()
            )
        })?;
        if meta.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            let fname = entry.file_name().to_string_lossy().into_owned();
            json_sources.push((fname, path));
        }
    }
    json_sources.sort_by(|a, b| a.0.cmp(&b.0));

    let uses_q17_naming = s5_requires_q17_assets
        || json_sources.iter().any(|(fname, _)| {
            (fname.starts_with("probe_") || fname.starts_with("mon_"))
                && fname.ends_with("_q17.json")
        });
    if uses_q17_naming {
        let req_probe = format!("probe_{fence}_q17.json");
        let req_mon = format!("mon_{fence}_q17.json");
        let probe_src = json_sources
            .iter()
            .find(|(n, _)| n == &req_probe)
            .map(|(_, p)| p)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "TopicFence preflight missing required fitted probe {} in {}",
                    req_probe,
                    fitted_dir.display()
                )
            })?;
        let mon_src = json_sources
            .iter()
            .find(|(n, _)| n == &req_mon)
            .map(|(_, p)| p)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "TopicFence preflight missing required fitted monitor {} in {}",
                    req_mon,
                    fitted_dir.display()
                )
            })?;
        let probe_val: serde_json::Value =
            parse_python_json_allowing_nonfinite(&fs::read(probe_src)?)
                .map_err(|e| anyhow::anyhow!("invalid JSON in {}: {e}", probe_src.display()))?;
        ensure!(
            probe_val
                .get("probe")
                .and_then(serde_json::Value::as_object)
                .is_some(),
            "fitted probe {} missing required `probe` object",
            probe_src.display()
        );
        let mon_val: serde_json::Value = parse_python_json_allowing_nonfinite(&fs::read(mon_src)?)
            .map_err(|e| anyhow::anyhow!("invalid JSON in {}: {e}", mon_src.display()))?;
        ensure!(
            mon_val.is_object(),
            "fitted monitor {} must contain a JSON object",
            mon_src.display()
        );
    }

    for (fname, src_path) in json_sources {
        let dst_path = res_dir.join(&fname);
        ensure!(
            dst_path.symlink_metadata().is_err(),
            "refusing to overwrite staged topic_fence asset {}",
            dst_path.display()
        );
        fs::copy(&src_path, &dst_path).with_context(|| {
            format!(
                "failed staging topic_fence asset {} -> {}",
                src_path.display(),
                dst_path.display()
            )
        })?;
    }
    Ok(())
}
