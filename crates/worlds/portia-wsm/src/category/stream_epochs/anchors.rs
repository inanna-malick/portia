use super::*;

fn select_balanced_parent_anchors(
    parent_anchors: &[(usize, TwinOutcomeClass)],
    budget: usize,
) -> Vec<(usize, TwinOutcomeClass)> {
    if budget == 0 || parent_anchors.is_empty() {
        return Vec::new();
    }
    let failed: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| {
            !matches!(
                *c,
                TwinOutcomeClass::BothCorrect | TwinOutcomeClass::CensoredOrUnscored
            )
        })
        .collect();
    let passed: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c == TwinOutcomeClass::BothCorrect)
        .collect();
    let censored: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c == TwinOutcomeClass::CensoredOrUnscored)
        .collect();

    let fail_quota = budget.div_ceil(2);
    let pass_quota = budget / 2;
    let take_fail = failed.len().min(fail_quota);
    let take_pass = passed.len().min(pass_quota);

    let mut chosen = Vec::with_capacity(budget.min(parent_anchors.len()));
    chosen.extend_from_slice(&failed[..take_fail]);
    chosen.extend_from_slice(&passed[..take_pass]);

    let mut rem = budget.saturating_sub(chosen.len());
    if rem > 0 && take_fail < failed.len() {
        let extra = rem.min(failed.len() - take_fail);
        chosen.extend_from_slice(&failed[take_fail..take_fail + extra]);
        rem -= extra;
    }
    if rem > 0 && take_pass < passed.len() {
        let extra = rem.min(passed.len() - take_pass);
        chosen.extend_from_slice(&passed[take_pass..take_pass + extra]);
        rem -= extra;
    }
    if rem > 0 && !censored.is_empty() {
        let extra = rem.min(censored.len());
        chosen.extend_from_slice(&censored[..extra]);
    }
    chosen.sort_by_key(|(pair_idx, _)| *pair_idx);
    chosen
}

impl EpochAnchorDeltaSummary {
    pub(super) fn record_transition(
        &mut self,
        parent_outcome: TwinOutcomeClass,
        new_outcome: TwinOutcomeClass,
    ) -> &'static str {
        self.replayed_anchors += 1;
        if parent_outcome == TwinOutcomeClass::CensoredOrUnscored
            || new_outcome == TwinOutcomeClass::CensoredOrUnscored
        {
            self.censored_or_unscored_count += 1;
            "censored_or_unscored"
        } else {
            let was_pass = parent_outcome == TwinOutcomeClass::BothCorrect;
            let now_pass = new_outcome == TwinOutcomeClass::BothCorrect;
            match (was_pass, now_pass) {
                (false, true) => {
                    self.fail_to_pass += 1;
                    "fail_to_pass"
                }
                (true, false) => {
                    self.pass_to_fail_regressions += 1;
                    "pass_to_fail"
                }
                (true, true) => {
                    self.pass_to_pass += 1;
                    "pass_to_pass"
                }
                (false, false) => {
                    self.fail_to_fail += 1;
                    "fail_to_fail"
                }
            }
        }
    }
}

fn replay_anchors<E: LiveTwinEpochExecutor>(
    executor: &mut E,
    driver: &mut EpochStreamDriver,
    epoch_index: usize,
    parent_epoch_index: usize,
    parent_anchors: &[(usize, TwinOutcomeClass)],
    budget: usize,
    anchor_file: &mut File,
) -> Result<(EpochAnchorDeltaSummary, Vec<(usize, TwinOutcomeClass)>)> {
    let selected = select_balanced_parent_anchors(parent_anchors, budget);
    let mut summary = EpochAnchorDeltaSummary::default();
    let mut replayed_outcomes = Vec::with_capacity(selected.len());

    for (pair_idx, parent_outcome) in selected {
        let twin = driver.pair_cache.get_or_generate_with_source(
            &driver.config,
            driver.world_source,
            driver.magnitude_band,
            pair_idx,
        )?;
        let verdict = executor.evaluate_twin(twin)?.verdict;
        let new_outcome = verdict.outcome_class;
        let transition = summary.record_transition(parent_outcome, new_outcome);
        let row = AnchorReplayRecord {
            epoch_index,
            parent_epoch_index,
            seed: driver.config.seed,
            pair_idx,
            parent_outcome,
            new_outcome,
            transition: transition.to_owned(),
            verdict,
        };
        append_jsonl_unbuffered(anchor_file, &row, "anchor_replay")?;
        replayed_outcomes.push((pair_idx, new_outcome));
    }

    Ok((summary, replayed_outcomes))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn open_epoch<E: LiveTwinEpochExecutor>(
    driver: &mut EpochStreamDriver,
    executor: &mut E,
    epoch_index: usize,
    parent_epoch_index: Option<usize>,
    parent_anchors: &[(usize, TwinOutcomeClass)],
    cartridge_payload: Option<(Vec<u8>, String)>,
) -> Result<ActiveEpochCapsule> {
    let (epoch_dir_name, cartridge_sha256, lowered_plan_sha256, snapshot_bytes) =
        match cartridge_payload {
            Some((raw_bytes, sha256)) => {
                let dir_name = format!("epoch_{epoch_index:04}_{}", &sha256[..8]);
                let plan_sha = extract_lowered_plan_sha256(&raw_bytes);
                (dir_name, Some(sha256), plan_sha, Some(raw_bytes))
            }
            None => (format!("epoch_{epoch_index:04}_stock000"), None, None, None),
        };

    let epoch_dir = driver.config.run_dir.join("epochs").join(&epoch_dir_name);
    fs::create_dir(&epoch_dir)
        .with_context(|| format!("failed to reserve epoch {}", epoch_dir.display()))?;

    let mut published = false;
    let init_res = (|| -> Result<ActiveEpochCapsule> {
        fs::create_dir(epoch_dir.join("xrays"))?;
        if let (Some(bytes), Some(ref sha)) = (snapshot_bytes, &cartridge_sha256) {
            let snapshot_path = epoch_dir.join("cartridge_snapshot.json");
            let mut snap_file = File::create(&snapshot_path)
                .with_context(|| format!("failed to create {}", snapshot_path.display()))?;
            snap_file
                .write_all(&bytes)
                .with_context(|| format!("failed to write {}", snapshot_path.display()))?;
            snap_file
                .sync_all()
                .with_context(|| format!("failed to fsync {}", snapshot_path.display()))?;
            match &driver.config.cartridge {
                StreamCartridge::Pinned(_) => ensure!(
                    executor.mounted_cartridge_sha256() == Some(sha.as_str()),
                    "pinned epoch digest differs from the worker's loaded cartridge"
                ),
                StreamCartridge::Watch(_) => executor.hot_mount_cartridge(&snapshot_path, sha)?,
                StreamCartridge::Stock => bail!("stock epoch received cartridge bytes"),
            }
        } else {
            ensure!(executor.mounted_cartridge_sha256().is_none(), "stock epoch has a mounted cartridge");
        }

        let mut anchor_file = File::create(epoch_dir.join("anchor_replay.jsonl"))?;
        let results_file = File::create(epoch_dir.join("results.jsonl"))?;
        let failures_file = File::create(epoch_dir.join("failures.jsonl"))?;

        let effective_anchor_budget = driver.config.effective_max_anchor_replays();
        let (anchor_delta, replayed_outcomes) =
            if driver.config.partition == CategoryPartition::InternalFresh {
                (None, Vec::new())
            } else if let Some(parent_idx) = parent_epoch_index {
                let (summary, replayed) = replay_anchors(
                    executor,
                    driver,
                    epoch_index,
                    parent_idx,
                    parent_anchors,
                    effective_anchor_budget,
                    &mut anchor_file,
                )?;
                (Some(summary), replayed)
            } else {
                (None, Vec::new())
            };

        let anchor_censored = anchor_delta
            .as_ref()
            .map_or(0, |d| d.censored_or_unscored_count);
        let manifest = EpochManifest {
            schema_version: EPOCH_MANIFEST_SCHEMA_VERSION.to_owned(),
            epoch_index,
            epoch_dir_name: epoch_dir_name.clone(),
            seed: Some(driver.config.seed),
            partition: Some(driver.config.partition),
            renderer_id: Some(
                active_renderer_id_for_source(&driver.config, driver.world_source).to_owned(),
            ),
            magnitude_band: (driver.world_source == WsmWorldSource::Quantitative)
                .then_some(driver.magnitude_band),
            quantitative_domains: match driver.world_source {
                WsmWorldSource::Quantitative => Some(*QuantitativeDomain::inventory(driver.config.partition)),
                WsmWorldSource::Category => None,
            },
            domain_selection: (driver.world_source == WsmWorldSource::Category)
                .then(|| driver.config.domain_selection()),
            evidence_tier: driver.config.evidence_tier().to_owned(),
            cartridge_sha256: cartridge_sha256.clone(),
            lowered_plan_sha256,
            model_compatibility_family: executor.model_family_id().to_owned(),
            git_sha: driver.git_sha.clone(),
            parent_epoch_index,
            started_at_utc: format_now_utc_rfc3339(),
            anchor_delta: anchor_delta.clone(),
            censored_or_unscored_count: anchor_censored,
        };
        write_epoch_manifest_atomic(&epoch_dir, &manifest)?;
        published = true;

        // Flip `<run_dir>/current` strictly AFTER `hot_mount_cartridge`, `replay_anchors`, and
        // `epoch_manifest.json` succeed so `current` never targets a failed or half-initialized epoch.
        flip_current(&driver.config.run_dir, &epoch_dir_name, epoch_index)?;

        Ok(ActiveEpochCapsule {
            epoch_dir: epoch_dir.clone(),
            manifest,
            epoch_index,
            epoch_dir_name,
            cartridge_sha256,
            anchor_delta,
            results_file,
            failures_file,
            fresh_twins_evaluated: 0,
            fresh_both_correct: 0,
            censored_or_unscored_count: 0,
            fresh_outcomes: Vec::new(),
            replayed_outcomes,
        })
    })();

    if init_res.is_err() && !published {
        let _ = fs::remove_dir_all(&epoch_dir);
    }
    init_res
}
