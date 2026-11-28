use super::*;

fn hash_file_stream_sha256(path: &Path) -> Result<(u64, [u8; 32])> {
    let mut file =
        fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hasher.finalize().into()))
}

pub(crate) fn compute_wsm_runner_scripts_sha256(wsm_repo_dir: &Path) -> Result<String> {
    let mut scripts: Vec<(String, PathBuf)> = Vec::new();
    for subdir in [
        "scripts",
        "micromachines",
        "topic_fence",
        "bbh_generic",
        "ifeval",
    ] {
        let dir = wsm_repo_dir.join(subdir);
        if !dir.is_dir() {
            continue;
        }
        for entry in WalkDir::new(&dir).follow_links(false) {
            let entry = entry.with_context(|| format!("failed scanning {}", dir.display()))?;
            if !entry.file_type().is_file() {
                continue;
            }
            let ext = entry.path().extension().and_then(|e| e.to_str());
            if matches!(ext, Some("py" | "sh")) {
                let rel = entry
                    .path()
                    .strip_prefix(wsm_repo_dir)
                    .unwrap_or(entry.path())
                    .to_string_lossy()
                    .replace('\\', "/");
                scripts.push((rel, entry.into_path()));
            }
        }
    }
    scripts.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    hasher.update(b"portia-wsm-runner-scripts-v1\0");
    for (rel, path) in &scripts {
        let (byte_len, digest) = hash_file_stream_sha256(path)?;
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(byte_len.to_le_bytes());
        hasher.update(digest);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_suite_dataset_files(wsm_repo_dir: &Path, suite: WsmSuiteKind) -> Result<Vec<(String, PathBuf)>> {
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    match suite {
        WsmSuiteKind::GsmTest => {
            for rel in ["data/gsm8k/test.jsonl", "gsm8k/data/test.jsonl"] {
                let p = wsm_repo_dir.join(rel);
                if p.is_file() {
                    found.push((rel.to_string(), p));
                    break;
                }
            }
        }
        WsmSuiteKind::GsmHard => {
            for rel in ["data/gsmhard/test.jsonl", "data/gsm_hard/test.jsonl"] {
                let p = wsm_repo_dir.join(rel);
                if p.is_file() {
                    found.push((rel.to_string(), p));
                    break;
                }
            }
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let rel = "ifeval/data/ifeval.jsonl";
            let p = wsm_repo_dir.join(rel);
            if p.is_file() {
                found.push((rel.to_string(), p));
            }
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            for rel in ["topic_fence/data/test.jsonl", "topic_fence/data/mmlu_ret.jsonl"] {
                let p = wsm_repo_dir.join(rel);
                if p.is_file() {
                    found.push((rel.to_string(), p));
                }
            }
        }
        WsmSuiteKind::BbhCompose => {
            for rel in [
                "bbh_generic/integrate/data/compose.jsonl",
                "bbh_generic/data/compose.jsonl",
                "data/bbh/compose.jsonl",
            ] {
                let p = wsm_repo_dir.join(rel);
                if p.is_file() {
                    found.push((rel.to_string(), p));
                    break;
                }
            }
        }
        WsmSuiteKind::Bbh27 => {
            for rel_dir in ["data/bbh/data", "bbh_generic/data/bbh", "data/bbh"] {
                let dir = wsm_repo_dir.join(rel_dir);
                if !dir.is_dir() {
                    continue;
                }
                let mut json_files: Vec<(String, PathBuf)> = Vec::new();
                for entry in fs::read_dir(&dir)
                    .with_context(|| format!("failed scanning {}", dir.display()))?
                {
                    let entry = entry?;
                    let path = entry.path();
                    if path.is_file() && path.extension().and_then(|x| x.to_str()) == Some("json") {
                        let rel = path
                            .strip_prefix(wsm_repo_dir)
                            .unwrap_or(&path)
                            .to_string_lossy()
                            .replace('\\', "/");
                        json_files.push((rel, path));
                    }
                }
                if !json_files.is_empty() {
                    json_files.sort_by(|a, b| a.0.cmp(&b.0));
                    found = json_files;
                    break;
                }
            }
        }
    }
    Ok(found)
}

/// Compute the SHA-256 digest of the canonical suite dataset file(s) under `wsm_repo_dir` (`0` item text retained).
///
/// Single-file suites (`gsm_test`, `gsm_hard`, `if_eval_*`, `bbh_compose`) emit the direct raw SHA-256 hex
/// of the `.jsonl` file (matching `sha256sum`); multi-file suites (`topic_fence_*` with `mmlu_ret.jsonl`, `bbh27`)
/// emit a deterministic sorted manifest SHA-256 (`portia-wsm-dataset-v1`).
pub fn compute_suite_dataset_sha256(
    wsm_repo_dir: &Path,
    suite: WsmSuiteKind,
) -> Result<Option<String>> {
    let mut files = collect_suite_dataset_files(wsm_repo_dir, suite)?;
    if files.is_empty() {
        return Ok(None);
    }
    if files.len() == 1 {
        let (_, digest) = hash_file_stream_sha256(&files[0].1)?;
        return Ok(Some(hex::encode(digest)));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    hasher.update(b"portia-wsm-dataset-v1\0");
    for (rel, path) in &files {
        let (byte_len, digest) = hash_file_stream_sha256(path)?;
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(byte_len.to_le_bytes());
        hasher.update(digest);
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

fn resolve_authorized_hf_blob_roots(canon_ckpt: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let Some(snapshots_dir) = canon_ckpt.parent() else {
        return roots;
    };
    if snapshots_dir.file_name().and_then(|s| s.to_str()) != Some("snapshots") {
        return roots;
    }
    let Some(hf_repo_dir) = snapshots_dir.parent() else {
        return roots;
    };
    let repo_blobs = hf_repo_dir.join("blobs");
    if repo_blobs.is_dir() {
        if let Ok(c) = fs::canonicalize(&repo_blobs) {
            roots.push(c);
        }
    }
    if hf_repo_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.starts_with("models--"))
    {
        if let Some(hub_root) = hf_repo_dir.parent() {
            let shared_blobs = hub_root.join("blobs");
            if shared_blobs.is_dir() {
                if let Ok(c) = fs::canonicalize(&shared_blobs) {
                    roots.push(c);
                }
            }
        }
    }
    roots
}

/// Parse JSON emitted by Python's `json.dump(..., allow_nan=True)` (which writes unquoted `NaN`,
/// `Infinity`, and `-Infinity` tokens in WSM's `topic_fence/fitted/probe_*.json` diagnostics),
/// replacing bare non-finite tokens outside string literals with `null` strictly for schema validation.
pub(super) fn parse_python_json_allowing_nonfinite(
    raw: &[u8],
) -> std::result::Result<serde_json::Value, String> {
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(raw) {
        return Ok(val);
    }
    let src = std::str::from_utf8(raw).map_err(|e| e.to_string())?;
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        let prev_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
        if prev_boundary {
            let mut replaced = false;
            for tok in ["-Infinity", "Infinity", "NaN"] {
                let tlen = tok.len();
                if src[i..].starts_with(tok) {
                    let next_boundary = i + tlen == bytes.len()
                        || (!bytes[i + tlen].is_ascii_alphanumeric() && bytes[i + tlen] != b'_');
                    if next_boundary {
                        out.push_str("null");
                        i += tlen;
                        replaced = true;
                        break;
                    }
                }
            }
            if replaced {
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    serde_json::from_str::<serde_json::Value>(&out).map_err(|e| e.to_string())
}

pub(super) fn compute_checkpoint_bundle_sha256(checkpoint_dir: &Path) -> Result<String> {
    let ckpt_meta = fs::metadata(checkpoint_dir).with_context(|| {
        format!(
            "checkpoint_dir does not exist or is a broken symlink: {}",
            checkpoint_dir.display()
        )
    })?;
    ensure!(
        ckpt_meta.is_dir(),
        "checkpoint_dir is not a directory: {}",
        checkpoint_dir.display()
    );
    let canon_ckpt = fs::canonicalize(checkpoint_dir).with_context(|| {
        format!(
            "failed canonicalizing checkpoint_dir {}",
            checkpoint_dir.display()
        )
    })?;
    let trusted_hf_blobs = resolve_authorized_hf_blob_roots(&canon_ckpt);

    let receipt_path = checkpoint_dir.join("portia_export_receipt.json");
    if receipt_path.is_file() {
        let raw = fs::read(&receipt_path)
            .with_context(|| format!("failed reading {}", receipt_path.display()))?;
        let _: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", receipt_path.display()))?;
    }

    let mut root_hasher = Sha256::new();
    root_hasher.update(b"portia-wsm-checkpoint-custody-v1\0");

    if let Ok(compat_key) = portia_compiler::model_identity::compute_snapshot_compatibility_key(
        checkpoint_dir,
        None,
        portia_core::ComputeDtype::Bfloat16,
        None,
    ) {
        let compat_bytes = serde_json::to_vec(&compat_key)
            .context("serializing CheckpointCompatibilityKey for custody digest")?;
        root_hasher.update(b"compat_key\0");
        root_hasher.update((compat_bytes.len() as u64).to_le_bytes());
        root_hasher.update(&compat_bytes);
    }

    let mut rel_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in WalkDir::new(checkpoint_dir).follow_links(true) {
        let entry = entry.with_context(|| {
            format!("failed walking checkpoint_dir {}", checkpoint_dir.display())
        })?;
        let entry_meta = fs::metadata(entry.path()).with_context(|| {
            format!(
                "missing or broken symlink inside checkpoint_dir: {}",
                entry.path().display()
            )
        })?;
        if entry.path() != checkpoint_dir && entry.path_is_symlink() && entry_meta.is_dir() {
            bail!(
                "checkpoint containment violation: symlinked directory {} is forbidden inside {}",
                entry.path().display(),
                checkpoint_dir.display()
            );
        }
        if entry_meta.is_file() {
            let canon_target = fs::canonicalize(entry.path()).with_context(|| {
                format!(
                    "failed canonicalizing checkpoint entry {}",
                    entry.path().display()
                )
            })?;
            let in_ckpt = canon_target.starts_with(&canon_ckpt);
            let in_hf_blobs = trusted_hf_blobs
                .iter()
                .any(|blobs| canon_target.starts_with(blobs));
            let in_nix_store = canon_target.starts_with(Path::new("/nix/store"));
            ensure!(
                in_ckpt || in_hf_blobs || in_nix_store,
                "checkpoint containment violation: {} resolves to unauthorized path {} outside {}",
                entry.path().display(),
                canon_target.display(),
                canon_ckpt.display()
            );
            let rel = entry
                .path()
                .strip_prefix(checkpoint_dir)
                .unwrap_or(entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            rel_files.push((rel, canon_target));
        }
    }
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));

    ensure!(
        fs::metadata(checkpoint_dir.join("config.json")).is_ok_and(|m| m.is_file()),
        "checkpoint_dir missing required config.json: {}",
        checkpoint_dir.display()
    );
    for (rel, full_path) in &rel_files {
        let is_safetensors = Path::new(rel).extension().and_then(|s| s.to_str())
            == Some("safetensors")
            || full_path.extension().and_then(|s| s.to_str()) == Some("safetensors");
        if is_safetensors {
            let mut sf = fs::File::open(full_path)
                .with_context(|| format!("opening safetensors shard {}", full_path.display()))?;
            let file_len = sf.metadata()?.len();
            ensure!(
                file_len > 8,
                "corrupt/truncated .safetensors shard {}: {file_len} bytes",
                full_path.display()
            );
            let mut len_bytes = [0u8; 8];
            sf.read_exact(&mut len_bytes)?;
            let hdr_len = u64::from_le_bytes(len_bytes);
            ensure!(
                hdr_len > 0 && hdr_len <= 100 * 1024 * 1024 && 8 + hdr_len <= file_len,
                "corrupt .safetensors header length ({hdr_len}) in {} (file_len={file_len})",
                full_path.display()
            );
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            sf.read_exact(&mut hdr_buf)?;
            let _: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
                .with_context(|| {
                    format!(
                        "corrupt .safetensors JSON header in {}",
                        full_path.display()
                    )
                })?;
        }
        let (byte_len, file_digest) = hash_file_stream_sha256(full_path)?;
        root_hasher.update(rel.as_bytes());
        root_hasher.update(b"\0");
        root_hasher.update(byte_len.to_le_bytes());
        root_hasher.update(file_digest);
    }

    Ok(hex::encode(root_hasher.finalize()))
}

fn checkpoint_dir_contains_code_artifact(dir: &Path) -> Result<bool> {
    for entry in fs::read_dir(dir)
        .with_context(|| format!("failed reading checkpoint dir {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            if checkpoint_dir_contains_code_artifact(&path)? {
                return Ok(true);
            }
            continue;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| matches!(ext, "py" | "pyc" | "pyo" | "so" | "dylib" | "dll"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn matches_upstream_target_suffix(val: &serde_json::Value, expected_suffix: &str) -> bool {
    let Some(s) = val.as_str() else {
        return false;
    };
    let rhs = s.rsplit_once("--").map_or(s, |(_, tail)| tail);
    rhs == expected_suffix
}

fn is_inert_upstream_native_auto_map(
    checkpoint_dir: &Path,
    cfg_obj: &serde_json::Map<String, serde_json::Value>,
    auto_map_val: &serde_json::Value,
) -> Result<bool> {
    let Some(auto_obj) = auto_map_val.as_object() else {
        return Ok(false);
    };
    if auto_obj.is_empty() || checkpoint_dir_contains_code_artifact(checkpoint_dir)? {
        return Ok(false);
    }
    let Some(model_type) = cfg_obj.get("model_type").and_then(serde_json::Value::as_str) else {
        return Ok(false);
    };
    match model_type {
        // Upstream `microsoft/Phi-4-mini-instruct` ships legacy `phi3` `auto_map` metadata while
        // `portia-wsm` loads native `Phi3ForCausalLM` with `trust_remote_code=False` and 0 `.py` files.
        "phi3" => Ok(auto_obj.iter().all(|(k, v)| match k.as_str() {
            "AutoConfig" => matches_upstream_target_suffix(v, "configuration_phi3.Phi3Config"),
            "AutoModelForCausalLM" => {
                matches_upstream_target_suffix(v, "modeling_phi3.Phi3ForCausalLM")
            }
            "AutoTokenizer" => {
                v.is_string()
                    || v.as_array().is_some_and(|arr| {
                        !arr.is_empty() && arr.iter().all(|item| item.is_string() || item.is_null())
                    })
            }
            _ => false,
        })),
        _ => Ok(false),
    }
}

pub(super) fn inspect_checkpoint_hooks(checkpoint_dir: &Path) -> Result<(usize, bool)> {
    let mut recursive_hook_count = 0usize;
    let mut has_custom_logits_processor = false;

    let hook_audit_path = checkpoint_dir.join("portia_hook_audit.json");
    if hook_audit_path.is_file() {
        let raw = fs::read(&hook_audit_path)
            .with_context(|| format!("failed reading {}", hook_audit_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", hook_audit_path.display()))?;
        let obj = val.as_object().ok_or_else(|| {
            anyhow::anyhow!("{} must contain a JSON object", hook_audit_path.display())
        })?;
        if let Some(v) = obj.get("recursive_hook_count") {
            let count = v.as_u64().ok_or_else(|| {
                anyhow::anyhow!(
                    "recursive_hook_count in {} must be a non-negative integer",
                    hook_audit_path.display()
                )
            })?;
            recursive_hook_count = recursive_hook_count.max(usize::try_from(count)?);
        }
        if let Some(v) = obj.get("has_custom_logits_processor") {
            let flag = v.as_bool().ok_or_else(|| {
                anyhow::anyhow!(
                    "has_custom_logits_processor in {} must be a boolean",
                    hook_audit_path.display()
                )
            })?;
            has_custom_logits_processor |= flag;
        }
    }

    let config_path = checkpoint_dir.join("config.json");
    if config_path.is_file() {
        let raw = fs::read(&config_path)
            .with_context(|| format!("failed reading {}", config_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", config_path.display()))?;
        let obj = val.as_object().ok_or_else(|| {
            anyhow::anyhow!("{} must contain a JSON object", config_path.display())
        })?;
        if let Some(auto_map_val) = obj
            .get("auto_map")
            .filter(|v| !v.is_null() && **v != serde_json::Value::Bool(false))
        {
            if !is_inert_upstream_native_auto_map(checkpoint_dir, obj, auto_map_val)? {
                has_custom_logits_processor = true;
            }
        }
        if obj
            .get("custom_logits_processor")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
            || obj
                .get("has_custom_logits_processor")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        {
            has_custom_logits_processor = true;
        }
        if let Some(count) = obj
            .get("recursive_hook_count")
            .and_then(serde_json::Value::as_u64)
        {
            recursive_hook_count = recursive_hook_count.max(usize::try_from(count)?);
        }
    }

    let generation_cfg_path = checkpoint_dir.join("generation_config.json");
    if generation_cfg_path.is_file() {
        let raw = fs::read(&generation_cfg_path)
            .with_context(|| format!("failed reading {}", generation_cfg_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in {}", generation_cfg_path.display()))?;
        if let Some(obj) = val.as_object() {
            if obj
                .get("custom_logits_processor")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
                || obj
                    .get("has_custom_logits_processor")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
            {
                has_custom_logits_processor = true;
            }
        }
    }

    Ok((recursive_hook_count, has_custom_logits_processor))
}
