use super::*;

/// Execute a full containerized `DeepSWE` task episode (`docker run -d --label portia.gym=1 ... sleep infinity` ->
/// `ContainerGuestClient` -> `JjSandbox` -> `ActorScheduler` -> shielded `GymEpisodeFinalizer` ->
/// `run_separate_verifier_container` -> optional `D1` `anchors.parquet` bundle) over any
/// [`WorkerTransport`] with single-owner container teardown and RAII `kv_slot` prefix cleanup.
#[allow(clippy::too_many_arguments)]
pub async fn run_single_gym_task_with_worker<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    task: DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    tokenizer_harness: Option<&TokenizerHarness>,
    bins_dir: Option<&Path>,
    artifacts_root: &Path,
    trace_deck: Option<&GymTraceDeck>,
    kv_slot_prefix: Option<String>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    let verified_bins = bins_dir.ok_or_else(|| GymError::InvalidStaticBinsBundle {
        path: "<None>".to_string(),
        detail: "run_single_gym_task requires a verified static-musl /opt/exo/bin directory"
            .to_string(),
    })?;
    verify_exo_static_bins_dir(verified_bins)?;

    let (agent_spec, verifier_spec) = task.split_agent_and_verifier();
    drop(task);

    let seq = GYM_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = agent_spec
        .task_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(36)
        .collect();
    let container_id = format!("portia-exo-task-{slug}-{}-{seq}", std::process::id());
    let episode_id = format!("{}-{}", agent_spec.task_id, Uuid::new_v4());
    // B12: Key exported patch & replay archive by `episode_id` so multi-attempt retries never
    // overwrite or cross-pair artifacts across attempts (mirroring latest to `<task_id>/` below).
    let patch_path = artifacts_root.join(&episode_id).join("model.patch");
    let task_compat_dir = artifacts_root.join(&agent_spec.task_id);
    let episode_staging_dir = cfg
        .capture_bundle_dir
        .as_deref()
        .map(|root| episode_staging_bundle_dir(root, &episode_id));
    let cpus_str = agent_spec.cpus.max(1).to_string();
    let mem_str = format!("{}m", agent_spec.memory_mb.max(256));
    let eff_sweep_id = cfg
        .sweep_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("pid-{}", std::process::id()));

    let mut run_cmd = Command::new("docker");
    run_cmd.args([
        "run",
        "-d",
        "--name",
        &container_id,
        "--label",
        "portia.gym=1",
        "--label",
    ]);
    run_cmd.arg(format!("portia.sweep_id={eff_sweep_id}"));
    run_cmd.args([
        "--network",
        "none",
        "--cpus",
        &cpus_str,
        "--memory",
        &mem_str,
        "--tmpfs",
        "/tests:ro,size=64k",
        "--tmpfs",
        "/solution:ro,size=64k",
        "--tmpfs",
        "/logs:ro,size=64k",
        "-w",
        &agent_spec.workdir,
        "-v",
    ]);
    run_cmd.arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()));
    run_cmd
        .arg(&agent_spec.agent_image)
        .args(["sleep", "infinity"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&launch_out.stderr);
        return Err(GymVerifierError::ContainerExec {
            task_id: agent_spec.task_id.clone(),
            detail: format!(
                "failed launching task container {container_id}: {}",
                stderr_txt.trim()
            ),
        }
        .into());
    }

    let initial_base_rev = agent_spec.base_commit.clone().unwrap_or_default();
    let mut finalizer = Some(
        GymEpisodeFinalizer::new(
            &agent_spec.task_id,
            &container_id,
            &initial_base_rev,
            &patch_path,
        )
        .with_workdir(&agent_spec.workdir),
    );

    let is_http = cfg
        .worker_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || cfg.worker_cmd.as_deref().is_some_and(is_http_worker_url);
    let is_remote_stdio = !is_http && is_remote_worker_target(cfg.worker_cmd.as_deref(), None);

    let eff_timeout_secs = cfg
        .agent_timeout_secs_override
        .filter(|&s| s > 0)
        .unwrap_or(agent_spec.agent_timeout_secs)
        .max(1);
    let timeout_dur = Duration::from_secs(eff_timeout_secs);
    let hard_cancel_grace = Duration::from_secs(8);
    let episode_deadline = Instant::now() + timeout_dur + hard_cancel_grace;
    let episode_cancel_token = CancellationToken::new();
    worker.set_cancellation_token(episode_cancel_token.clone());
    worker.set_episode_deadline(Some(episode_deadline));

    let cancel_for_timer = episode_cancel_token.clone();
    let timer_join = tokio::spawn(async move {
        tokio::time::sleep(timeout_dur + hard_cancel_grace).await;
        cancel_for_timer.cancel();
    });
    let timer_abort = timer_join.abort_handle();

    let recorded_turns_for_cleanup: Arc<Mutex<Vec<ActorTurnStreamRecord>>> =
        Arc::new(Mutex::new(Vec::new()));
    let turns_for_guard = Arc::clone(&recorded_turns_for_cleanup);
    let prefix_for_guard = kv_slot_prefix.clone();
    let cancel_for_guard = episode_cancel_token.clone();
    let mut worker_lease = scopeguard::guard(worker, move |w| {
        timer_join.abort();
        let timed_out = cancel_for_guard.is_cancelled() || Instant::now() >= episode_deadline;
        cancel_for_guard.cancel();
        w.set_episode_deadline(None);
        w.set_cancellation_token(CancellationToken::new());
        if timed_out {
            if let Some(ref pfx) = prefix_for_guard
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let pfx_sep = if pfx.ends_with('_') {
                    (*pfx).to_string()
                } else {
                    format!("{pfx}_")
                };
                w.cancel_slot_or_prefix(&pfx_sep);
            }
        }
        let turns_snapshot = turns_for_guard
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        cleanup_episode_kv_slots(w, prefix_for_guard.as_deref(), &turns_snapshot);
    });

    struct EpisodeBodyOutcome {
        patch_receipt: FinalizedPatchReceipt,
        receipt: SchedulerRunReceipt,
        sibling_mining: Option<SiblingMiningReceipt>,
        visit48_sidecar_path: Option<PathBuf>,
        pre_computed_verifier: Option<(GymVerifierReceipt, String)>,
    }

    let episode_body_res: Result<EpisodeBodyOutcome, GymError> = async {
        let _resolved_base = finalizer::reset_container_workspace_to_base_rev(
            &container_id,
            &agent_spec.workdir,
            &initial_base_rev,
        )
        .await?;
        let guest_bin = Path::new("/opt/exo/bin/portia-exo-guest");
        let guest_client = ContainerGuestClient::connect_docker_exec(
            &container_id,
            &agent_spec.workdir,
            guest_bin,
        )
        .await?;
        let sandbox = JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;
        if let Some(ref mut fin) = finalizer {
            fin.set_base_git_rev(sandbox.base_git_rev());
        }

        let (mut sb, receipt) = run_actor_scheduler_gym_episode_with_options(
            &mut **worker_lease,
            sandbox,
            &episode_id,
            &agent_spec,
            cfg,
            Arc::clone(&bpe_encoder),
            trace_deck,
            GymEpisodeExecOptions {
                kv_slot_prefix: kv_slot_prefix.clone(),
                agent_timeout: Some(timeout_dur),
                drop_slots_on_exit: false,
                defer_staged_bundle_merge: true,
            },
        )
        .await?;

        timer_abort.abort();
        worker_lease.set_episode_deadline(None);
        worker_lease.set_cancellation_token(CancellationToken::new());

        if let Ok(mut guard) = recorded_turns_for_cleanup.lock() {
            *guard = receipt.turn_records.clone();
        }

        let mut visit48_sidecar_path: Option<PathBuf> = None;
        if let Some(ref sidecar_dir) = cfg.visit48_sidecar_dir {
            std::fs::create_dir_all(sidecar_dir)?;
            let sidecar_target =
                sidecar_dir.join(format!("{}.visit48.safetensors", agent_spec.task_id));
            let all_visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
            let flattened = flatten_token_tape(&receipt.final_root_context_tree);
            let root_slot = ActorSchedulerConfig {
                kv_slot_prefix: kv_slot_prefix.clone(),
                ..ActorSchedulerConfig::default()
            }
            .resolve_actor_kv_slot(&ActorNodeId::root());
            // P3 §1.3 Fix: Select an isolated reset-clean capture slot so `flattened.spans` runs
            // strictly at `position_ids = 0..L` rather than appending `[Episode]+[Episode]` at `L..2L`!
            let cap_slot = format!("{root_slot}__v48cap");
            worker_lease.select_kv_slot(&cap_slot);
            let _ = worker_lease.reset_session();
            let sidecar_res = worker_lease.capture_visit48_sidecar(
                sidecar_target,
                all_visits,
                flattened.spans,
                16,
            );
            let _ = worker_lease.drop_kv_slot(&cap_slot);
            let sidecar_out = sidecar_res?;
            visit48_sidecar_path = Some(sidecar_out.output_safetensors_path);
        }

        let mut sibling_mining: Option<SiblingMiningReceipt> = None;
        let mut pre_computed_verifier: Option<(GymVerifierReceipt, String)> = None;

        if cfg.mine_siblings_k > 0 && receipt.aborted_attempts.is_empty() {
            let _ =
                tokio::time::timeout(Duration::from_secs(20), sb.extract_git_patch_against_base())
                    .await;
            let pre_exported = finalizer::export_clean_container_patch(
                &container_id,
                &agent_spec.workdir,
                sb.base_git_rev(),
            )
            .await?;
            if let Some(parent) = patch_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pre_patch_sha256 = hex::encode(Sha256::digest(&pre_exported.unified_diff));
            std::fs::write(&patch_path, &pre_exported.unified_diff)?;

            let ver_rec = run_separate_verifier_container_with_tasks_dir(
                &verifier_spec,
                &patch_path,
                cfg.deepswe_tasks_dir.as_deref(),
            )
            .await?;
            let verifier_failed = ver_rec.verdict != GymVerifierVerdict::Passed;
            pre_computed_verifier = Some((ver_rec, pre_patch_sha256));

            if verifier_failed {
                if let (Some(last_turn), Some(pre_state)) = (
                    receipt.turn_records.last(),
                    receipt.last_turn_pre_state.as_ref(),
                ) {
                    if is_turn_kv_slot_live_for_mining(last_turn)
                        && sb.select_actor(&last_turn.actor_id).is_ok()
                    {
                        let slot_cfg = ActorSchedulerConfig {
                            kv_slot_prefix: kv_slot_prefix.clone(),
                            ..ActorSchedulerConfig::default()
                        };
                        let slot = slot_cfg
                            .resolve_actor_kv_slot(&ActorNodeId(last_turn.actor_id.clone()));
                        worker_lease.select_kv_slot(slot.as_str());
                        let pre_snap_id =
                            SnapshotId::new(format!("{slot}_pre_t{}", last_turn.turn_id.0));
                        let prefix_unchanged_tokens =
                            flatten_token_tape(&pre_state.context_tree).total_tokens;
                        let baseline_turn_spans: Vec<ReplaySuffixSpan> = if last_turn.actor_id
                            == ActorId::root()
                        {
                            receipt
                                .final_root_context_tree
                                .children
                                .iter()
                                .find_map(|c| match &c.label {
                                    ContextNode::TurnRecord(tr)
                                        if tr.turn_id == last_turn.turn_id =>
                                    {
                                        if tr.action_spans.is_empty() {
                                            Some(vec![ReplaySuffixSpan {
                                                bank: tr.action_bank,
                                                pen: tr.action_pen,
                                                token_ids: tr.action_tokens.as_slice().to_vec(),
                                            }])
                                        } else {
                                            Some(
                                                tr.action_spans
                                                    .iter()
                                                    .map(|rs| ReplaySuffixSpan {
                                                        bank: rs.bank,
                                                        pen: rs.pen,
                                                        token_ids: rs.token_ids.as_slice().to_vec(),
                                                    })
                                                    .collect(),
                                            )
                                        }
                                    }
                                    _ => None,
                                })
                                .unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        let pre_epistemic = pre_state.epistemic.clone();
                        let vault_opt = (!is_remote_stdio).then_some(artifacts_root);
                        match mine_visit41_siblings_at_turn(
                            &mut sb,
                            &mut **worker_lease,
                            SiblingMiningRequest {
                                state_at_t_minus_1: pre_state,
                                turn_id: last_turn.turn_id,
                                pre_turn_jj_op_id: &last_turn.pre_turn_jj_op_id,
                                pre_turn_snapshot_id: &pre_snap_id,
                                prefix_unchanged_tokens,
                                baseline_fail_tokens: &receipt.last_turn_tokens,
                                baseline_turn_spans,
                                k_siblings: cfg.mine_siblings_k,
                                base_seed: cfg.seed,
                                discovery: SiblingDiscovery::Require(InklingDiscoveryArm::Deflated),
                                whitening: &Visit41WhiteningSpec::default(),
                                tokenizer_harness,
                                deflation_vault_dir: vault_opt,
                            },
                            async |_sb, _idx, _ch, call_opt, _payload, outcome_opt| {
                                Ok(is_verified_nonempty_diff_sibling_outcome(
                                    &pre_epistemic,
                                    call_opt.as_ref(),
                                    outcome_opt.as_ref(),
                                ))
                            },
                        )
                        .await
                        {
                            Ok(mut mined) => {
                                mined.baseline_held_out_h0_pass = Some(false);
                                sibling_mining = Some(mined);
                            }
                            Err(err)
                                if is_evicted_subagent_slot_error(&last_turn.actor_id, &err) =>
                            {
                                sibling_mining = None;
                            }
                            Err(err) => {
                                let _ = sb.select_actor(&ActorId::root());
                                return Err(err);
                            }
                        }
                        let _ = sb.select_actor(&ActorId::root());
                    }
                }
            }
        }

        let fin = finalizer
            .take()
            .expect("finalizer must remain armed until episode completion")
            .with_sandbox(Arc::new(sb));
        let patch_receipt = fin.finalize_shielded().await?;
        Ok(EpisodeBodyOutcome {
            patch_receipt,
            receipt,
            sibling_mining,
            visit48_sidecar_path,
            pre_computed_verifier,
        })
    }
    .await;

    // Unconditionally trigger `scopeguard` slot-prefix cleanup & deadline/token reset now!
    drop(worker_lease);

    let EpisodeBodyOutcome {
        patch_receipt,
        mut receipt,
        sibling_mining,
        visit48_sidecar_path,
        pre_computed_verifier,
    } = match episode_body_res {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Some(fin) = finalizer.take() {
                let _ = fin.finalize_shielded().await;
            }
            return Err(err);
        }
    };

    // Mirror latest completed attempt artifacts into `<artifacts_root>/<task_id>/` while preserving
    // immutable attempt-keyed `<artifacts_root>/<episode_id>/` paths in `patch_receipt` (`B12`).
    if patch_receipt.patch_path.is_file() {
        let _ = std::fs::create_dir_all(&task_compat_dir);
        let _ = std::fs::copy(
            &patch_receipt.patch_path,
            task_compat_dir.join("model.patch"),
        );
        if let Some(ref arch) = patch_receipt.jj_replay_archive_path {
            if arch.is_file() {
                let _ = std::fs::copy(arch, task_compat_dir.join(JJ_REPLAY_ARCHIVE_FILENAME));
            }
        }
    }

    // B9: Reuse `pre_computed_verifier` ONLY when the finalized `patch_receipt.patch_path` bytes
    // match the SHA-256 of the preliminary patch that was graded before sibling mining!
    let final_patch_sha256 = std::fs::read(&patch_receipt.patch_path)
        .ok()
        .map(|bytes| hex::encode(Sha256::digest(&bytes)));
    let verifier_receipt = match pre_computed_verifier {
        Some((vr, pre_sha)) if final_patch_sha256.as_deref() == Some(pre_sha.as_str()) => Some(vr),
        _ => Some(
            run_separate_verifier_container_with_tasks_dir(
                &verifier_spec,
                &patch_receipt.patch_path,
                cfg.deepswe_tasks_dir.as_deref(),
            )
            .await?,
        ),
    };

    let episode_passed = verifier_receipt
        .as_ref()
        .map(|vr| vr.verdict == GymVerifierVerdict::Passed);

    if let Some(deck) = trace_deck {
        let (reward_opt, verdict_str) = match &verifier_receipt {
            Some(vr) => (
                Some(vr.reward),
                Some(match vr.verdict {
                    GymVerifierVerdict::Passed => "passed",
                    GymVerifierVerdict::Failed => "failed",
                }),
            ),
            None => (None, None),
        };
        deck.finish_episode(
            &episode_id,
            receipt.total_turns_executed,
            receipt.final_root_epistemic.posture,
            reward_opt,
            verdict_str,
        )
        .await?;
    }

    if let (Some(stage_dir), Some(bundle_dir)) = (
        episode_staging_dir.as_deref(),
        cfg.capture_bundle_dir.as_deref(),
    ) {
        let (_merged_paths, id_remap) = finalize_and_merge_staged_episode_d1_bundle(
            stage_dir,
            bundle_dir,
            &episode_id,
            &agent_spec.task_id,
            cfg.arm,
            cfg.wire_profile.default_capture_anchor_kinds(),
            &mut receipt.turn_records,
            episode_passed,
        )?;
        if let Some(deck) = trace_deck {
            deck.remap_episode_visit41_anchor_ids(&episode_id, &id_remap)
                .await?;
        }
    }

    let mut packet = build_gym_forensic_packet(
        &agent_spec.task_id,
        receipt.total_turns_executed,
        receipt.final_root_epistemic,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
    );
    packet.episode_id = Some(episode_id);
    packet.initial_root_episode_state = Some(receipt.initial_root_episode_state);
    packet.episode_replay_tapes = receipt.episode_replay_tapes;
    packet.record_attempts(receipt.turn_records, receipt.aborted_attempts);
    packet.sibling_mining = sibling_mining;
    Ok(packet)
}
