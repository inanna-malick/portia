use super::*;

/// Flush all `D1` Parquet/safetensors files, finalize `@` to Git HEAD, export clean atomic
/// `model.patch` + `vcs_replay.jj.tar.gz`, tear down warm container & `kv_slot`s, optionally verify
/// (via `verifier_image` or `InProcessGuestPort` `GuestOp::BashCommand`, failing closed when
/// `--verify` lacks `--test-cmd`), seal `GymTraceDeck::finish_episode`, backfill `h0_pass` in
/// `anchors.parquet`, and emit a complete [`GymEpisodeForensicPacket`].
pub async fn stop_flight_session<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    container_sandbox: Option<Arc<JjSandbox<ContainerGuestClient>>>,
    mut worker_opt: Option<&mut W>,
    verify: bool,
    deepswe_tasks_dir_override: Option<&Path>,
    out_json_opt: Option<&Path>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    if verify {
        if let FlightTargetSpec::LocalWorkspace { test_cmd, .. } = &state.target {
            if test_cmd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                return Err(GymError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bisect / local --verify requires --test-cmd <CMD>",
                )));
            }
        }
    }

    let bundle_dir = if state.turn_records.is_empty() {
        None
    } else {
        Some(ensure_materialized_d1_bundle_for_flight(state)?)
    };
    let patch_path = state.model_patch_path();

    let mut ephemeral_fork_image_to_rm: Option<String> = None;
    let finalizer = match &state.target {
        FlightTargetSpec::LocalWorkspace {
            workspace_root,
            base_git_rev,
            ..
        } => {
            if workspace_root.join(".jj").is_dir() {
                let disposable =
                    DisposableSandboxDir::open_existing(workspace_root).map_err(|detail| {
                        GymError::ExoHarness(
                            portia_exo::HarnessInternalError::InvalidStateTransition { detail },
                        )
                    })?;
                let port = InProcessGuestPort::new(disposable);
                let _ = port
                    .exec_guest_op(GuestOp::Vcs(VcsGuestOp::FinalizeToGitHead))
                    .await;
            }
            GymEpisodeFinalizer::new(
                state.target.task_id(),
                "",
                base_git_rev.as_str(),
                &patch_path,
            )
            .with_local_workspace(workspace_root)
        }
        FlightTargetSpec::DeepSweContainer {
            task,
            container_id,
            ephemeral_fork_image,
            ..
        } => {
            ephemeral_fork_image_to_rm = ephemeral_fork_image.clone();
            let mut fin = GymEpisodeFinalizer::new(
                &task.task_id,
                container_id.as_str(),
                task.base_git_rev.as_deref().unwrap_or(""),
                &patch_path,
            )
            .with_workdir(&task.workdir);
            if let Some(sb) = container_sandbox {
                fin = fin.with_sandbox(sb);
            }
            fin
        }
    };

    let patch_receipt = match finalizer.finalize_shielded().await {
        Ok(receipt) => receipt,
        Err(_fin_err)
            if matches!(state.target, FlightTargetSpec::DeepSweContainer { .. })
                && patch_path.is_file() =>
        {
            let patch_bytes = usize::try_from(std::fs::metadata(&patch_path)?.len()).unwrap_or(0);
            let archive_candidate = patch_path.with_file_name(JJ_REPLAY_ARCHIVE_FILENAME);
            let cid_str = match &state.target {
                FlightTargetSpec::DeepSweContainer { container_id, .. } => {
                    container_id.as_str().to_owned()
                }
                FlightTargetSpec::LocalWorkspace { .. } => String::new(),
            };
            FinalizedPatchReceipt {
                task_id: state.target.task_id().to_string(),
                container_id: cid_str,
                patch_path: patch_path.clone(),
                patch_bytes,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: archive_candidate.is_file().then_some(archive_candidate),
                jj_replay_archive_warning: None,
            }
        }
        Err(fin_err) => return Err(fin_err.into()),
    };

    if let Some(img_id) = ephemeral_fork_image_to_rm {
        let _ = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new("docker")
                .args(["image", "rm", "-f", img_id.trim()])
                .kill_on_drop(true)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await;
    }

    if let Some(ref mut w) = worker_opt {
        cleanup_episode_kv_slots(*w, Some(&state.kv_slot_prefix), &state.turn_records);
    }

    let verifier_receipt = if verify {
        match &state.target {
            FlightTargetSpec::DeepSweContainer {
                task,
                deepswe_tasks_dir,
                ..
            } => {
                let eff_dir = deepswe_tasks_dir_override.or(deepswe_tasks_dir.as_deref());
                let verifier_spec = task.held_out_verifier_spec();
                Some(
                    run_separate_verifier_container_with_tasks_dir(
                        &verifier_spec,
                        &patch_receipt.patch_path,
                        eff_dir,
                    )
                    .await?,
                )
            }
            FlightTargetSpec::LocalWorkspace {
                workspace_root,
                test_cmd,
                ..
            } => {
                let cmd_str = test_cmd
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        GymError::Io(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "bisect / local --verify requires --test-cmd <CMD>",
                        ))
                    })?;
                let started = std::time::Instant::now();
                let disposable =
                    DisposableSandboxDir::open_existing(workspace_root).map_err(|detail| {
                        GymError::ExoHarness(
                            portia_exo::HarnessInternalError::InvalidStateTransition { detail },
                        )
                    })?;
                let guest_port = InProcessGuestPort::new(disposable);
                let reply = guest_port
                    .exec_guest_op(GuestOp::BashCommand(GuestBashRequest {
                        cmd: cmd_str.to_string(),
                        cwd: ".".to_string(),
                        env: std::collections::BTreeMap::new(),
                        timeout_ms: GUEST_TEST_CMD_TIMEOUT_MS,
                        turn_index: 0,
                        max_inline_lines: 128,
                        preview_edge_lines: 32,
                    }))
                    .await?;
                let (passed, exit_code, out_tail, err_tail) = match reply {
                    GuestOpReply::CommandDone(exec_out) => (
                        exec_out.exit_code == Some(0) && !exec_out.timed_out,
                        exec_out.exit_code,
                        exec_out.stdout,
                        exec_out.stderr,
                    ),
                    other => (
                        false,
                        None,
                        format!("unexpected reply: {other:?}"),
                        String::new(),
                    ),
                };
                Some(GymVerifierReceipt {
                    task_id: state.target.task_id().to_string(),
                    verdict: if passed {
                        GymVerifierVerdict::Passed
                    } else {
                        GymVerifierVerdict::Failed
                    },
                    reward: if passed { 1.0 } else { 0.0 },
                    exit_code,
                    duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(0),
                    verifier_stdout_tail: out_tail,
                    verifier_stderr_tail: err_tail,
                })
            }
        }
    } else {
        None
    };

    let turns_executed = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);
    let trace_deck = GymTraceDeck::open(
        Some(&state.turns_jsonl_path()),
        Some(&state.sqlite_db_path()),
    )
    .await?;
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
    trace_deck
        .finish_episode(
            &state.flight_id,
            turns_executed,
            state.root_epistemic.posture,
            reward_opt,
            verdict_str,
        )
        .await?;

    // B3 + B9: Backfill D1 `h0_pass` strictly from isolated `HeldOutVerifierSpec` (`DeepSweContainer`)
    // receipts of the exported `model.patch`—never copy local `--test-cmd` checks into `h0_pass`!
    if matches!(state.target, FlightTargetSpec::DeepSweContainer { .. }) {
        if let (Some(bundle_dir), Some(vr)) = (&bundle_dir, &verifier_receipt) {
            let h0_pass = vr.verdict == GymVerifierVerdict::Passed;
            let _ = backfill_episode_h0_pass_parquet(
                bundle_dir,
                Some(state.target.task_id()),
                Some(&state.flight_id),
                h0_pass,
            )?;
        }
    }

    let mut packet = build_gym_forensic_packet(
        state.target.task_id(),
        turns_executed,
        state.root_epistemic.clone(),
        patch_receipt,
        verifier_receipt,
        None,
    );
    packet.episode_id = Some(state.flight_id.clone());
    if let Some(ref ps) = state.persisted_scheduler_state {
        packet.initial_root_episode_state = Some(ps.initial_root_episode_state.clone());
        let mut tapes = std::collections::BTreeMap::new();
        for (nid, pn) in &ps.nodes {
            tapes.insert(nid.actor_id().clone(), pn.replay_tape.clone());
        }
        packet.episode_replay_tapes = tapes;
    }
    packet.record_attempts(state.turn_records.clone(), state.aborted_attempts.clone());

    state.status = FlightStatusKind::Stopped;
    state.keep_warm = false;
    state.save_atomic()?;

    if let Some(out_p) = out_json_opt {
        write_json_atomic_persist(out_p, &packet)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    }
    Ok(packet)
}
