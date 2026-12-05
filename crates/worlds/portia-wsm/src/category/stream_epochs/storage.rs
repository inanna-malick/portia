use super::*;

fn parse_epoch_dir_index(dir_name: &str) -> Option<usize> {
    let rest = dir_name.strip_prefix("epoch_")?;
    let digits = rest.split('_').next()?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

fn decode_object<T: serde::de::DeserializeOwned>(raw: &[u8]) -> serde_json::Result<T> {
    struct ObjectVisitor<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for ObjectVisitor<T> {
        type Value = T;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> Result<T, M::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    let mut parser = serde_json::Deserializer::from_slice(raw);
    let value =
        serde::Deserializer::deserialize_map(&mut parser, ObjectVisitor(std::marker::PhantomData))?;
    parser.end()?;
    Ok(value)
}

fn visit_epoch_rows<T: serde::de::DeserializeOwned>(
    path: &Path,
    mut visit: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let location = || format!("{}: line {}", path.display(), index + 1);
        let line = line.with_context(location)?;
        visit(decode_object(line.as_bytes()).with_context(location)?).with_context(location)?;
    }
    Ok(())
}

pub(super) struct EpochWriterLock(File);

impl Drop for EpochWriterLock {
    fn drop(&mut self) {
        // A concurrent worker fork can briefly inherit the open file description.
        // Release the flock at the end of this writer's critical section.
        let _ = self.0.unlock();
    }
}

pub(super) fn reserve_epoch_writer(epochs_dir: &Path) -> Result<EpochWriterLock> {
    let lock = File::open(epochs_dir)?;
    lock.try_lock()
        .with_context(|| format!("epoch directory {} is busy", epochs_dir.display()))?;
    Ok(EpochWriterLock(lock))
}

pub(super) fn list_epoch_dirs(epochs_dir: &Path) -> Result<(usize, Vec<(usize, PathBuf)>)> {
    let mut epoch_dirs: Vec<(usize, PathBuf)> = Vec::new();
    let mut next_epoch_index = 0;
    for entry in fs::read_dir(epochs_dir)
        .with_context(|| format!("failed reading {}", epochs_dir.display()))?
    {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let index = entry.file_name().to_str().and_then(parse_epoch_dir_index);
        if let Some(idx) = index {
            next_epoch_index =
                next_epoch_index.max(idx.checked_add(1).context("epoch index exhausted")?);
        }
        let manifest = entry.path().join("epoch_manifest.json");
        match fs::symlink_metadata(&manifest) {
            Ok(_) => {
                let idx = index.with_context(|| format!("invalid epoch directory for {}", manifest.display()))?;
                epoch_dirs.push((idx, entry.path()));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("failed inspecting {}", manifest.display()))
            }
        }
    }
    epoch_dirs.sort();
    for pair in epoch_dirs.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0,
            "duplicate committed epoch index {}: {} and {}",
            pair[0].0,
            pair[0].1.display(),
            pair[1].1.display()
        );
    }

    Ok((next_epoch_index, epoch_dirs))
}

pub(super) fn scan_existing_epochs(
    epochs_dir: &Path,
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
) -> Result<ResumeScanState> {
    let _lock = reserve_epoch_writer(epochs_dir)?;
    let (next_epoch_index, epoch_dirs) = list_epoch_dirs(epochs_dir)?;
    let expected_renderer_id = active_renderer_id_for_source(config, world_source);
    let mut next_pair_idx = 0usize;
    let mut parent_epoch_index = None;
    let mut parent_anchors = Vec::new();
    for (idx, dir_path) in &epoch_dirs {
        let manifest_path = dir_path.join("epoch_manifest.json");
        let raw_manifest = fs::read(&manifest_path)
            .with_context(|| format!("failed reading {}", manifest_path.display()))?;
        let prior_manifest: EpochManifest = decode_object(&raw_manifest)
            .with_context(|| format!("invalid JSON in {}", manifest_path.display()))?;
        ensure!(
            prior_manifest.epoch_index == *idx,
            "epoch_index mismatch in {}: expected {idx}, found {}",
            manifest_path.display(),
            prior_manifest.epoch_index
        );
        ensure!(
            dir_path.file_name() == Some(std::ffi::OsStr::new(&prior_manifest.epoch_dir_name)),
            "epoch_dir_name mismatch in {}: found {:?}",
            manifest_path.display(),
            prior_manifest.epoch_dir_name
        );
        ensure!(
            prior_manifest.evidence_tier == config.evidence_tier(),
            "evidence tier mismatch in {}", manifest_path.display()
        );
        let snapshot = dir_path.join("cartridge_snapshot.json");
        let suffix = match &prior_manifest.cartridge_sha256 {
            Some(digest) => {
                let (_, actual) = read_sha256(&snapshot)?;
                ensure!(actual == *digest, "cartridge snapshot digest mismatch in {}", snapshot.display());
                &digest[..8]
            }
            None => {
                ensure!(!snapshot.try_exists()?, "stock epoch has a cartridge snapshot");
                "stock000"
            }
        };
        ensure!(prior_manifest.epoch_dir_name == format!("epoch_{idx:04}_{suffix}"),
            "epoch directory name does not match its cartridge identity");
        if let Some(prior_seed) = prior_manifest.seed {
            if prior_seed != config.seed {
                bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has seed={prior_seed}, requested seed={}",
                        manifest_path.display(),
                        config.seed
                    );
            }
        }
        if let Some(prior_partition) = prior_manifest.partition {
            if prior_partition != config.partition {
                bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has partition={prior_partition}, requested partition={}",
                        manifest_path.display(),
                        config.partition
                    );
            }
        }
        if let Some(ref prior_renderer) = prior_manifest.renderer_id {
            if prior_renderer != expected_renderer_id {
                bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has renderer_id={prior_renderer:?}, requested renderer_id={expected_renderer_id:?}",
                        manifest_path.display()
                    );
            }
        }
        match world_source {
            WsmWorldSource::Category => ensure!(
                prior_manifest.domain_selection == Some(config.domain_selection()),
                "resume mismatch on {}: missing or mismatched Category domain_selection (requested {:?})",
                manifest_path.display(), config.domain_selection()
            ),
            WsmWorldSource::Quantitative => {
                if let Some(domains) = &prior_manifest.quantitative_domains {
                    ensure!(domains == QuantitativeDomain::inventory(config.partition),
                        "quantitative resume requires the original domain inventory");
                }
                ensure!(
                    prior_manifest.renderer_id.as_deref() == Some(expected_renderer_id)
                        && prior_manifest.seed == Some(config.seed)
                        && prior_manifest.partition == Some(config.partition),
                    "quantitative resume requires the recorded renderer_id, seed, and partition"
                );
                ensure!(
                    prior_manifest.magnitude_band == Some(magnitude_band),
                    "resume mismatch on {}: missing or mismatched quantitative magnitude_band (requested {magnitude_band})",
                    manifest_path.display()
                );
            }
        }

        ensure!(
            prior_manifest.parent_epoch_index == parent_epoch_index,
            "parent_epoch_index mismatch in {}",
            manifest_path.display()
        );
        let parent_outcomes: BTreeMap<_, _> = parent_anchors.drain(..).collect();
        visit_epoch_rows(
            &dir_path.join("results.jsonl"),
            |rec: StreamedTwinResultRecord| {
                ensure!(
                    rec.pair_idx == next_pair_idx,
                    "expected fresh pair {next_pair_idx}, found {}",
                    rec.pair_idx
                );
                ensure!(
                    rec.epoch_index == *idx
                        && rec.seed == config.seed
                        && rec.partition == config.partition,
                    "result epoch, seed or partition mismatch"
                );
                ensure!(
                    rec.renderer_id == expected_renderer_id
                        && rec.evidence_tier == prior_manifest.evidence_tier,
                    "result renderer or evidence tier mismatch"
                );
                ensure!(
                    rec.domain
                        == twins::domain_and_recipe_step(config, world_source, rec.pair_idx).0,
                    "result domain mismatch"
                );
                ensure!(
                    rec.held_constant_digest.len() == 64
                        && rec
                            .held_constant_digest
                            .bytes()
                            .all(|digit| digit.is_ascii_hexdigit() && !digit.is_ascii_uppercase()),
                    "invalid held_constant_digest"
                );
                ensure!(
                    rec.outcome_class == rec.verdict.outcome_class,
                    "result verdict mismatch"
                );
                parent_anchors.push((rec.pair_idx, rec.outcome_class));
                next_pair_idx = next_pair_idx
                    .checked_add(1)
                    .context("pair index exhausted")?;
                Ok(())
            },
        )?;
        let mut replayed = BTreeSet::new();
        let mut delta = EpochAnchorDeltaSummary::default();
        visit_epoch_rows(
            &dir_path.join("anchor_replay.jsonl"),
            |rec: AnchorReplayRecord| {
                ensure!(
                    rec.epoch_index == *idx
                        && Some(rec.parent_epoch_index) == parent_epoch_index
                        && rec.seed == config.seed,
                    "anchor epoch, parent or seed mismatch"
                );
                ensure!(
                    parent_outcomes.get(&rec.pair_idx) == Some(&rec.parent_outcome),
                    "anchor pair {} has no matching parent evaluation",
                    rec.pair_idx
                );
                ensure!(
                    replayed.insert(rec.pair_idx),
                    "duplicate anchor pair {}",
                    rec.pair_idx
                );
                ensure!(
                    rec.new_outcome == rec.verdict.outcome_class
                        && rec.transition
                            == delta.record_transition(rec.parent_outcome, rec.new_outcome),
                    "anchor verdict or transition mismatch"
                );
                parent_anchors.push((rec.pair_idx, rec.new_outcome));
                Ok(())
            },
        )?;
        ensure!(
            prior_manifest.anchor_delta.clone().unwrap_or_default() == delta,
            "anchor replay summary mismatch in {}",
            manifest_path.display()
        );
        parent_epoch_index = Some(*idx);
    }

    Ok(ResumeScanState {
        next_epoch_index,
        parent_epoch_index,
        parent_anchors,
        next_pair_idx,
    })
}

pub(super) fn read_sha256(path: &Path) -> Result<(Vec<u8>, String)> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read watched cartridge {}", path.display()))?;
    let sha = hex::encode(Sha256::digest(&bytes));
    Ok((bytes, sha))
}

pub(super) fn extract_lowered_plan_sha256(raw_bytes: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(raw_bytes).ok()?;
    val.get("lowered_plan_sha256")
        .or_else(|| val.get("plan_sha256"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn read_git_ref_oid(git_dir: &Path, common_dir: &Path, name: &str) -> Option<String> {
    if !name.starts_with("refs/")
        || !Path::new(name)
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
    {
        return None;
    }
    if let Ok(raw) = fs::read_to_string(git_dir.join(name)) {
        return Some(raw);
    }
    if git_dir != common_dir {
        if let Ok(raw) = fs::read_to_string(common_dir.join(name)) {
            return Some(raw);
        }
    }
    let packed = fs::read_to_string(common_dir.join("packed-refs")).ok()?;
    let mut lines = packed.lines();
    while let Some(line) = lines.next() {
        if let Some((hex, packed_name)) = line.split_once(' ') {
            if packed_name == name {
                let candidate = lines
                    .next()
                    .and_then(|next| next.strip_prefix('^'))
                    .unwrap_or(hex);
                return Some(candidate.to_owned());
            }
        }
    }
    None
}

fn resolve_gitdir_head_oid(git_dir: &Path) -> Option<String> {
    let mut value = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let common_dir = fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map_or_else(|| git_dir.to_path_buf(), |rel| git_dir.join(rel.trim()));
    for _ in 0..8 {
        let Some(name) = value.trim().strip_prefix("ref:") else {
            let hex = value.trim();
            return (matches!(hex.len(), 40 | 64) && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| hex.to_ascii_lowercase());
        };
        value = read_git_ref_oid(git_dir, &common_dir, name.trim())?;
    }
    None
}

pub(super) fn resolve_head_git_sha(start_dir: &Path) -> Option<String> {
    let absolute_dir = start_dir.canonicalize().ok()?;
    let root = absolute_dir
        .ancestors()
        .find(|path| path.join(".git").exists())?;
    let dot_git = root.join(".git");
    if dot_git.is_dir() {
        return resolve_gitdir_head_oid(&dot_git);
    }
    let raw = fs::read_to_string(&dot_git).ok()?;
    let target = raw.trim().strip_prefix("gitdir:")?.trim();
    let target_path = Path::new(target);
    let resolved = if target_path.is_absolute() {
        target_path.to_path_buf()
    } else {
        root.join(target_path)
    };
    resolve_gitdir_head_oid(&resolved)
}

pub(super) fn format_now_utc_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3_600;
    let mm = (rem % 3_600) / 60;
    let ss = rem % 60;
    // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian UTC):
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

pub(super) fn append_jsonl_unbuffered<T: Serialize>(
    file: &mut File,
    record: &T,
    label: &str,
) -> Result<()> {
    let line = serde_json::to_string(record)
        .with_context(|| format!("failed to serialize {label} JSONL line"))?;
    writeln!(file, "{line}").with_context(|| format!("failed to write {label} JSONL line"))?;
    file.flush()
        .with_context(|| format!("failed to flush {label} JSONL line"))?;
    Ok(())
}

pub(super) fn append_jsonl_synced<T: Serialize>(
    file: &mut File,
    record: &T,
    label: &str,
) -> Result<()> {
    append_jsonl_unbuffered(file, record, label)?;
    file.sync_all()
        .with_context(|| format!("failed to fsync {label} JSONL line"))?;
    Ok(())
}

pub(super) fn write_epoch_manifest_atomic(
    epoch_dir: &Path,
    manifest: &EpochManifest,
) -> Result<()> {
    let manifest_path = epoch_dir.join("epoch_manifest.json");
    let tmp_path = epoch_dir.join(format!(".epoch_manifest.json.tmp.{}", std::process::id()));
    let manifest_bytes = serde_json::to_vec_pretty(manifest)?;
    let mut manifest_file = File::create(&tmp_path)
        .with_context(|| format!("failed to create {}", tmp_path.display()))?;
    manifest_file
        .write_all(&manifest_bytes)
        .with_context(|| format!("failed to write {}", tmp_path.display()))?;
    manifest_file
        .sync_all()
        .with_context(|| format!("failed to fsync {}", tmp_path.display()))?;
    drop(manifest_file);
    fs::rename(&tmp_path, &manifest_path).with_context(|| {
        format!(
            "failed to persist {} -> {}",
            tmp_path.display(),
            manifest_path.display()
        )
    })?;
    Ok(())
}

pub(super) fn flip_current(run_dir: &Path, epoch_dir_name: &str, epoch_index: usize) -> Result<()> {
    let rel_target = Path::new("epochs").join(epoch_dir_name);
    let tmp_link = run_dir.join(format!(".current.tmp.{}.{epoch_index}", std::process::id()));
    if tmp_link.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&tmp_link);
    }
    std::os::unix::fs::symlink(&rel_target, &tmp_link)
        .with_context(|| format!("failed to stage temp symlink {}", tmp_link.display()))?;
    let current_link = run_dir.join("current");
    fs::rename(&tmp_link, &current_link).with_context(|| {
        format!(
            "failed to atomically flip {} -> {}",
            tmp_link.display(),
            current_link.display()
        )
    })?;
    Ok(())
}
