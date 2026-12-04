use super::*;

pub(super) fn normalize_launch_options_family(
    options: &WorkerLaunchOptions,
) -> WorkerLaunchOptions {
    let mut normalized = options.clone();
    if let Some(ref raw_fam) = options.model_family {
        if let Ok(parsed) = ModelFamily::parse_flexible(raw_fam) {
            normalized.model_family = Some(parsed.canonical_id());
        }
    }
    normalized
}

fn run_uv_sync_redirecting_stdout_to_stderr(root: &Path, locked: bool) -> bool {
    let mut cmd = Command::new("uv");
    cmd.arg("sync");
    if locked {
        cmd.arg("--locked");
    }
    cmd.current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(std::io::stderr()))
        .stderr(Stdio::inherit());
    cmd.status().is_ok_and(|s| s.success())
}

pub(super) fn ensure_pinned_worker_venv_if_needed() {
    if std::env::var("PORTIA_PYTHON")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return;
    }
    let Some(root) = candidate_asset_roots()
        .into_iter()
        .find(|r| r.join("pyproject.toml").is_file() && r.join("uv.lock").is_file())
    else {
        return;
    };
    let venv_py = root.join(".venv/bin/python");
    let has_transformers_v5 = venv_py.is_file() && {
        let mut cmd = Command::new(&venv_py);
        cmd.arg("-c")
            .arg("import transformers; assert int(transformers.__version__.split('.')[0]) >= 5")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_runtime_ld_library_path(&mut cmd);
        cmd.status().is_ok_and(|st| st.success())
    };
    if !has_transformers_v5 {
        eprintln!(
            "[portia-cli] syncing pinned Python environment (.venv) from {:?}/uv.lock via `uv sync --locked`...",
            root
        );
        if !run_uv_sync_redirecting_stdout_to_stderr(&root, true)
            && !run_uv_sync_redirecting_stdout_to_stderr(&root, false)
        {
            eprintln!(
                "[portia-cli] warning: `uv sync` failed in {:?}; set PORTIA_PYTHON explicitly if worker startup fails",
                root
            );
        }
    }
}

fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.contains(&candidate) {
        roots.push(candidate);
    }
}

pub(super) fn candidate_asset_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(env_home) = std::env::var("PORTIA_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            push_unique_root(&mut roots, PathBuf::from(trimmed));
        }
    }
    push_unique_root(
        &mut roots,
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    );
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            push_unique_root(&mut roots, ancestor.to_path_buf());
        }
        if let Ok(canon) = std::fs::canonicalize(&exe)
            .ok()
            .filter(|c| c != &exe)
            .ok_or(())
        {
            for ancestor in canon.ancestors().skip(1) {
                push_unique_root(&mut roots, ancestor.to_path_buf());
            }
        }
    }
    if let Some(ws) = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) {
        push_unique_root(&mut roots, ws.to_path_buf());
    }
    roots
}

#[must_use]
pub fn resolve_explicit_cartridge_against_roots(explicit: &Path) -> PathBuf {
    if explicit.is_file() || explicit.is_absolute() {
        return explicit.to_path_buf();
    }
    candidate_asset_roots()
        .into_iter()
        .map(|r| r.join(explicit))
        .find(|p| p.is_file())
        .unwrap_or_else(|| explicit.to_path_buf())
}

pub(super) fn is_local_inkling_checkpoint_dir(path: &Path) -> bool {
    let cfg_path = path.join("config.json");
    let Ok(bytes) = std::fs::read(cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    if val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mt| mt.trim().to_ascii_lowercase().starts_with("inkling"))
    {
        return true;
    }
    val.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                item.as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("inkling"))
            })
        })
}

/// Locate an installed worker cartridge using the same overrides and asset roots as launch.
pub fn find_worker_cartridge_path(
    model: &str,
    request: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<Option<PathBuf>> {
    match resolve_worker_cartridge_path_from_spec(
        &candidate_asset_roots(), model, &resolve_effective_cartridge_request_spec(request), options,
    ) {
        Err(RuntimeError::ModelIdentity(ModelIdentityError::MissingCartridge { .. })) => Ok(None),
        found => found,
    }
}

// The three byte-frozen Base artifacts are provenance inputs, not automatic mounts.
fn auto_sql_cartridge_lookup(family: &ModelFamily) -> SqlCartridgeLookup {
    use portia_core::{QwenScaleBand, QwenTuningVariant};
    match family {
        ModelFamily::Qwen3_5 {
            scale: QwenScaleBand::B0_8 | QwenScaleBand::B2 | QwenScaleBand::B4,
            variant: QwenTuningVariant::Base,
        } => SqlCartridgeLookup::ShippedOnly,
        _ => SqlCartridgeLookup::IncludeUserInstalled,
    }
}

pub(super) fn resolve_worker_cartridge_path_from_spec(
    roots: &[PathBuf],
    model: &str,
    effective_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<Option<PathBuf>> {
    let normalized_model = normalize_model_identifier(model);
    let norm_opts = normalize_launch_options_family(options);
    let family = resolve_model_family(&normalized_model, norm_opts.model_family.as_deref())
        .map_err(RuntimeError::from_env_error)?;
    match effective_spec {
        CartridgeRequestSpec::UnpatchedBase => Ok(None),
        CartridgeRequestSpec::ExplicitFile(exp) => {
            if exp.is_file() {
                return Ok(Some(std::path::absolute(exp)?));
            }
            if exp.is_relative() {
                if let Some(found) = roots.iter().map(|r| r.join(exp)).find(|p| p.is_file()) {
                    return Ok(Some(found));
                }
            }
            Err(ModelIdentityError::missing_cartridge(
                normalized_model,
                family.as_ref(),
                Some(exp),
            )
            .into())
        }
        CartridgeRequestSpec::AutoDefaultForModel => {
            if let Some(filename) = family.as_ref().and_then(|f| {
                f.default_sql_cartridge_filename(auto_sql_cartridge_lookup(f))
            }) {
                if let Some(found) = roots.iter()
                    .map(|root| root.join("artifacts").join(filename))
                    .find(|path| path.is_file())
                {
                    return Ok(Some(found));
                }
            }
            if family.as_ref().is_some_and(|f| auto_sql_cartridge_lookup(f) == SqlCartridgeLookup::ShippedOnly)
                || is_inkling_model_identifier(&normalized_model)
                || family.as_ref().is_some_and(ModelFamily::is_inkling)
                || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
            {
                return Ok(None);
            }
            Err(
                ModelIdentityError::missing_cartridge(normalized_model, family.as_ref(), None)
                    .into(),
            )
        }
    }
}

#[must_use]
pub fn resolve_default_cartridge_label_for_model(model: &str, cartridge: &CartridgeRequestSpec) -> String {
    match cartridge {
        CartridgeRequestSpec::UnpatchedBase => return "none (Base W_0)".to_string(),
        CartridgeRequestSpec::ExplicitFile(p) => return p.display().to_string(),
        CartridgeRequestSpec::AutoDefaultForModel => {}
    }
    if let Ok(env_cart) = std::env::var("PORTIA_CARTRIDGE_JSON") {
        let trimmed = env_cart.trim();
        if !trimmed.is_empty() {
            if CartridgeRequestSpec::is_unpatched_sentinel(trimmed) {
                return "none (Base W_0, env)".to_string();
            }
            return format!("{trimmed} (env)");
        }
    }
    let normalized = normalize_model_identifier(model);
    let family = resolve_model_family(&normalized, None).ok().flatten();
    if let Some(default_file) = family.as_ref().and_then(|f| {
        f.default_sql_cartridge_filename(auto_sql_cartridge_lookup(f))
    }) {
        format!("{default_file} (default)")
    } else if family.as_ref().is_some_and(|f| auto_sql_cartridge_lookup(f) == SqlCartridgeLookup::ShippedOnly)
        || is_inkling_model_identifier(&normalized)
        || family.as_ref().is_some_and(ModelFamily::is_inkling)
    {
        "none (Base W_0, default)".to_string()
    } else {
        "unconfigured (pass --cartridge)".to_string()
    }
}

#[must_use]
pub fn resolve_default_cartridge_label(cartridge: &CartridgeRequestSpec) -> String {
    resolve_default_cartridge_label_for_model("Qwen/Qwen3.5-0.8B-Base", cartridge)
}

pub fn resolve_default_worker_argv(
    model: &str,
    cartridge: &CartridgeRequestSpec,
) -> Result<(String, Vec<String>)> {
    resolve_worker_argv_with_options(model, cartridge, &WorkerLaunchOptions::default())
}

pub(super) fn build_worker_argv_with_resolved(
    roots: &[PathBuf],
    normalized_model: String,
    resolved_family: Option<&ModelFamily>,
    resolved_cart: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> (String, Vec<String>) {
    let python_bin = std::env::var("PORTIA_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join(".venv/bin/python"))
                .find(|p| p.is_file())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .or_else(|| {
            std::env::var("VIRTUAL_ENV")
                .ok()
                .map(|v| PathBuf::from(v.trim()).join("bin/python"))
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "python3".to_string());
    let default_script_rel = if is_inkling_model_identifier(&normalized_model)
        || options
            .model_family
            .as_deref()
            .is_some_and(is_inkling_model_identifier)
        || resolved_family.is_some_and(ModelFamily::is_inkling)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
    {
        "scripts/portia_inkling_stdio_worker.py"
    } else {
        "scripts/portia_qwen_stdio_worker.py"
    };
    let worker_script = std::env::var("PORTIA_WORKER_SCRIPT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join(default_script_rel))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| PathBuf::from(default_script_rel));
    let mut args = vec![
        worker_script.to_string_lossy().into_owned(),
        "--model-path".into(),
        normalized_model,
        "--cartridge-json".into(),
        resolved_cart.map_or_else(|| "none".to_string(), |p| p.to_string_lossy().into_owned()),
    ];
    if let Some(family) = &options.model_family {
        args.extend(["--model-family".into(), normalize_model_identifier(family)]);
    }
    if options.allow_cartridge_model_mismatch {
        args.push("--allow-cartridge-model-mismatch".into());
    }
    (python_bin, args)
}

pub(super) fn resolve_worker_argv_with_options(
    model: &str,
    cartridge: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<(String, Vec<String>)> {
    let roots = candidate_asset_roots();
    let normalized_model = normalize_model_identifier(model);
    let norm_opts = normalize_launch_options_family(options);
    let resolved_family =
        resolve_model_family(&normalized_model, norm_opts.model_family.as_deref())
            .map_err(RuntimeError::from_env_error)?;
    let resolved_cart =
        resolve_worker_cartridge_path_from_spec(&roots, model, &resolve_effective_cartridge_request_spec(cartridge), &norm_opts)?;
    Ok(build_worker_argv_with_resolved(
        &roots,
        normalized_model,
        resolved_family.as_ref(),
        resolved_cart.as_deref(),
        &norm_opts,
    ))
}

pub fn resolve_default_worker_command(model: &str, cartridge: &CartridgeRequestSpec) -> Result<String> {
    let (python_bin, args) = resolve_default_worker_argv(model, cartridge)?;
    let mut parts = vec![python_bin];
    for a in args {
        parts.push(if a.starts_with("--") {
            a
        } else {
            format!("{a:?}")
        });
    }
    Ok(parts.join(" "))
}
