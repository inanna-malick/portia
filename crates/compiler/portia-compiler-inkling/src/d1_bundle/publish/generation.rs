use super::*;

pub(super) enum GenerationPayload<'a> {
    Fresh {
        ef_batch: &'a RecordBatch,
        as_batch: &'a RecordBatch,
        states: &'a D1StatesTensors,
    },
    ReuseExisting(&'a ParquetSafetensorsBundlePaths),
}

pub(super) fn publish_d1_generation_unlocked(
    root_dir: &Path,
    anchors: &[D1AnchorRecord],
    anchors_batch: &RecordBatch,
    payload: GenerationPayload<'_>,
    committed_attempts: BTreeMap<String, D1CommittedAttemptSpan>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let gen_uuid = generate_generation_uuid_hex();
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    let gen_dir_name = format!("gen_{gen_uuid}");
    let gen_dir = gens_root.join(&gen_dir_name);
    std::fs::create_dir_all(&gen_dir).map_err(|e| bundle_io_err(&gen_dir, e.to_string()))?;

    let gen_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&gen_dir);
    write_parquet_batch_atomic(anchors_batch, &gen_paths.anchors_parquet)?;

    match payload {
        GenerationPayload::Fresh {
            ef_batch,
            as_batch,
            states,
        } => {
            write_parquet_batch_atomic(ef_batch, &gen_paths.expert_fires_parquet)?;
            write_parquet_batch_atomic(as_batch, &gen_paths.attn_spans_parquet)?;
            write_states_safetensors_atomic(states, &gen_paths.states_safetensors)?;
        }
        GenerationPayload::ReuseExisting(reuse) => {
            hardlink_or_copy_atomic(&reuse.expert_fires_parquet, &gen_paths.expert_fires_parquet)?;
            hardlink_or_copy_atomic(&reuse.attn_spans_parquet, &gen_paths.attn_spans_parquet)?;
            hardlink_or_copy_atomic(&reuse.states_safetensors, &gen_paths.states_safetensors)?;
        }
    }

    let mut files = BTreeMap::new();
    files.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.anchors_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.expert_fires_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.attn_spans_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.states_safetensors)?,
    );

    let manifest = D1GenerationManifest {
        schema_version: D1_BUNDLE_SCHEMA_VERSION.to_string(),
        generation_uuid: gen_uuid.clone(),
        n_anchors: anchors.len(),
        capture_provenance: D1GenerationManifest::captured_sources(anchors),
        files,
        committed_attempts,
    };
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let manifest_tmp = sibling_tmp_path(&manifest_path);
    {
        let mut mf =
            File::create(&manifest_tmp).map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        let raw_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.write_all(format!("{raw_json}\n").as_bytes())
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.sync_all()
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
    }
    std::fs::rename(&manifest_tmp, &manifest_path)
        .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
    fsync_dir_best_effort(&gen_dir);
    fsync_dir_best_effort(&gens_root);

    let current_link = root_dir.join(D1_CURRENT_SYMLINK_NAME);
    let tmp_link = root_dir.join(format!(
        ".{D1_CURRENT_SYMLINK_NAME}.tmp.{}.{}",
        std::process::id(),
        &gen_uuid[..8]
    ));
    let _ = std::fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        let rel_target = Path::new(D1_GENERATIONS_DIRNAME).join(&gen_dir_name);
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| bundle_io_err(&tmp_link, format!("creating current symlink: {e}")))?;
    }
    std::fs::rename(&tmp_link, &current_link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_link);
        bundle_io_err(&current_link, format!("swapping current symlink: {e}"))
    })?;
    fsync_dir_best_effort(root_dir);

    let top_paths = refresh_top_level_compat_links(&gen_paths, root_dir)?;

    // Age+count-gated cleanup: retains at least 4 newest generations AND any generation < 60s old
    // so concurrent lock-free readers that resolved `current` right before the swap never see ENOENT.
    prune_stale_d1_generations(root_dir, &gen_dir_name);

    Ok(top_paths)
}

/// Atomically verify a 4-member staging directory (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) against optional `expected_digests`, seal
/// `generation_manifest.json`, install `<root_dir>/generations/gen_<uuid>`, atomically flip
/// `<root_dir>/current`, refresh top-level compatibility hardlinks, and return the immutable
/// generation paths (`B11`).
pub fn install_verified_d1_generation_from_staging(
    staging_dir: &Path,
    root_dir: &Path,
    expected_digests: Option<&BTreeMap<String, String>>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let staged_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(staging_dir);
    let (anchors_file, anchors_sha) = open_and_sha256_file_64k(&staged_paths.anchors_parquet)?;
    let (fires_file, fires_sha) = open_and_sha256_file_64k(&staged_paths.expert_fires_parquet)?;
    let (spans_file, spans_sha) = open_and_sha256_file_64k(&staged_paths.attn_spans_parquet)?;
    let (states_file, states_sha) = open_and_sha256_file_64k(&staged_paths.states_safetensors)?;

    let mut actual_files = BTreeMap::new();
    actual_files.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        anchors_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        fires_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        spans_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        states_sha,
    );

    if let Some(expected_map) = expected_digests {
        let diag_path = staging_dir.join(D1_GENERATION_MANIFEST_FILENAME);
        for (member, actual_sha) in &actual_files {
            let Some(exp_raw) = expected_map.get(member) else {
                return Err(D1ManifestVerifyError::MissingMemberEntry {
                    manifest_path: diag_path,
                    member: member.clone(),
                }
                .into());
            };
            let exp_norm = exp_raw.trim().to_ascii_lowercase();
            if &exp_norm != actual_sha {
                return Err(D1ManifestVerifyError::MemberDigestMismatch {
                    manifest_path: diag_path,
                    member: member.clone(),
                    expected_sha256: exp_norm,
                    actual_sha256: actual_sha.clone(),
                }
                .into());
            }
        }
    }

    let anchors = read_d1_anchors_parquet_from_file(anchors_file, &staged_paths.anchors_parquet)?;
    let fires =
        read_d1_expert_fires_parquet_from_file(fires_file, &staged_paths.expert_fires_parquet)?;
    let spans = read_d1_attn_spans_parquet_from_file(spans_file, &staged_paths.attn_spans_parquet)?;
    let states =
        D1StatesTensors::read_from_safetensors_file(&states_file, &staged_paths.states_safetensors)?;

    let n_anchors = anchors.len();
    if states.n_anchors != n_anchors {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "install_verified_d1_generation_from_staging::anchor_count",
            expected: n_anchors,
            actual: states.n_anchors,
        });
    }
    for ef in &fires {
        if (ef.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &staged_paths.expert_fires_parquet,
                format!(
                    "expert_fires anchor_id={} >= n_anchors={n_anchors}",
                    ef.anchor_id
                ),
            ));
        }
    }
    for sp in &spans {
        if (sp.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &staged_paths.attn_spans_parquet,
                format!(
                    "attn_spans anchor_id={} >= n_anchors={n_anchors}",
                    sp.anchor_id
                ),
            ));
        }
    }

    let _guard = acquire_d1_bundle_lock(root_dir)?;
    let gen_uuid = generate_generation_uuid_hex();
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    std::fs::create_dir_all(&gens_root).map_err(|e| bundle_io_err(&gens_root, e.to_string()))?;
    let gen_dir_name = format!("gen_{gen_uuid}");
    let gen_dir = gens_root.join(&gen_dir_name);
    std::fs::create_dir_all(&gen_dir).map_err(|e| bundle_io_err(&gen_dir, e.to_string()))?;

    let gen_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&gen_dir);
    hardlink_or_copy_atomic(&staged_paths.anchors_parquet, &gen_paths.anchors_parquet)?;
    hardlink_or_copy_atomic(
        &staged_paths.expert_fires_parquet,
        &gen_paths.expert_fires_parquet,
    )?;
    hardlink_or_copy_atomic(&staged_paths.attn_spans_parquet, &gen_paths.attn_spans_parquet)?;
    hardlink_or_copy_atomic(
        &staged_paths.states_safetensors,
        &gen_paths.states_safetensors,
    )?;

    let manifest = D1GenerationManifest {
        schema_version: D1_BUNDLE_SCHEMA_VERSION.to_string(),
        generation_uuid: gen_uuid.clone(),
        n_anchors: anchors.len(),
        capture_provenance: D1GenerationManifest::captured_sources(&anchors),
        files: actual_files,
        committed_attempts: BTreeMap::new(),
    };
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let manifest_tmp = sibling_tmp_path(&manifest_path);
    {
        let mut mf =
            File::create(&manifest_tmp).map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        let raw_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.write_all(format!("{raw_json}\n").as_bytes())
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.sync_all()
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
    }
    std::fs::rename(&manifest_tmp, &manifest_path)
        .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
    fsync_dir_best_effort(&gen_dir);
    fsync_dir_best_effort(&gens_root);

    let current_link = root_dir.join(D1_CURRENT_SYMLINK_NAME);
    let tmp_link = root_dir.join(format!(
        ".{D1_CURRENT_SYMLINK_NAME}.tmp.{}.{}",
        std::process::id(),
        &gen_uuid[..8]
    ));
    let _ = std::fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        let rel_target = Path::new(D1_GENERATIONS_DIRNAME).join(&gen_dir_name);
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| bundle_io_err(&tmp_link, format!("creating current symlink: {e}")))?;
    }
    std::fs::rename(&tmp_link, &current_link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_link);
        bundle_io_err(&current_link, format!("swapping current symlink: {e}"))
    })?;
    fsync_dir_best_effort(root_dir);

    let _ = refresh_top_level_compat_links(&gen_paths, root_dir)?;
    prune_stale_d1_generations(root_dir, &gen_dir_name);

    Ok(ParquetSafetensorsBundlePaths {
        bundle_dir: root_dir.to_path_buf(),
        anchors_parquet: gen_paths.anchors_parquet,
        expert_fires_parquet: gen_paths.expert_fires_parquet,
        attn_spans_parquet: gen_paths.attn_spans_parquet,
        states_safetensors: gen_paths.states_safetensors,
    })
}

pub(super) fn write_d1_bundle_unlocked_with_commits(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
    committed_attempts: BTreeMap<String, D1CommittedAttemptSpan>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    if states.n_anchors != anchors.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_d1_bundle::n_anchors",
            expected: anchors.len(),
            actual: states.n_anchors,
        });
    }
    let anchors_batch = build_anchors_record_batch(anchors)?;
    let ef_batch = build_expert_fires_record_batch(expert_fires, anchors.len())?;
    let as_batch = build_attn_spans_record_batch(attn_spans, anchors.len())?;

    publish_d1_generation_unlocked(
        bundle_dir,
        anchors,
        &anchors_batch,
        GenerationPayload::Fresh {
            ef_batch: &ef_batch,
            as_batch: &as_batch,
            states,
        },
        committed_attempts,
    )
}

fn write_d1_bundle_unlocked(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    write_d1_bundle_unlocked_with_commits(
        bundle_dir,
        anchors,
        states,
        expert_fires,
        attn_spans,
        BTreeMap::new(),
    )
}

/// Atomically write all 4 `D1` bundle files (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) + `generation_manifest.json` inside
/// `<bundle_dir>/generations/gen_<uuid>/`, `fsync`, swap `<bundle_dir>/current`, and refresh
/// top-level hardlinks under `.d1.lock` (`R-8`, `[R2-15]`).
pub fn write_d1_bundle(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    write_d1_bundle_unlocked(bundle_dir, anchors, states, expert_fires, attn_spans)
}
