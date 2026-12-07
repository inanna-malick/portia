use super::*;

pub(super) fn truncate_context_tree_before_turn(
    tree: &ContextTree,
    target_turn: TurnId,
) -> ContextTree {
    let mut cloned = tree.clone();
    cloned.children.retain(|c| match &c.label {
        ContextNode::TurnRecord(tr) => tr.turn_id.0 < target_turn.0,
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => true,
    });
    cloned
}

pub(super) fn extract_single_turn_tokens_from_tree(
    tree: &ContextTree,
    target_turn: TurnId,
) -> Option<(Vec<PenSpanRecord>, Vec<u32>)> {
    for child in &tree.children {
        if let ContextNode::TurnRecord(tr) = &child.label {
            if tr.turn_id == target_turn {
                let toks = tr.action_tokens.as_slice().to_vec();
                let spans = if tr.action_spans.is_empty() {
                    vec![PenSpanRecord {
                        thinking_budget_forced: false,
                        step_index: 0,
                        phase: RelayPhase::TurnComplete,
                        pen: tr.action_pen,
                        producer_bank: Some(tr.action_bank),
                        consumer_bank: tr.action_bank,
                        text: tr.action_wire_text.clone(),
                        token_ids: toks.clone(),
                    }]
                } else {
                    tr.action_spans
                        .iter()
                        .enumerate()
                        .map(|(i, rs)| PenSpanRecord {
                            thinking_budget_forced: false,
                            step_index: i,
                            phase: if i + 1 == tr.action_spans.len() {
                                RelayPhase::TurnComplete
                            } else {
                                RelayPhase::PayloadBody
                            },
                            pen: rs.pen,
                            producer_bank: Some(rs.bank),
                            consumer_bank: rs.bank,
                            text: String::new(),
                            token_ids: rs.token_ids.as_slice().to_vec(),
                        })
                        .collect()
                };
                return Some((spans, toks));
            }
        }
    }
    None
}

async fn fork_deepswe_container_at_op(
    task: &crate::gym_cmd::DeepSweTaskSpec,
    parent_cid: &ContainerId,
    branch_id: &str,
    pre_turn_jj_op_id: &JjOpId,
) -> Result<(ContainerId, String, ContainerDropGuard), GymError> {
    let verified_bins = resolve_and_verify_exo_static_bins_dir()?;

    // Commit anonymous image snapshot (`sha256:...`, `0` permanent repo tags polluted!).
    let commit_out = tokio::process::Command::new("docker")
        .args(["commit", parent_cid.as_str()])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await?;
    if !commit_out.status.success() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "`docker commit {}` failed: {}",
                parent_cid,
                String::from_utf8_lossy(&commit_out.stderr).trim()
            ),
        }
        .into());
    }
    let committed_image = String::from_utf8_lossy(&commit_out.stdout)
        .trim()
        .to_string();
    if committed_image.is_empty() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: "`docker commit` returned empty image ID".to_string(),
        }
        .into());
    }

    let seq = FORK_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = branch_id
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
    let child_cid = ContainerId::try_new(format!(
        "portia-exo-flight-fork-{slug}-{}-{seq}",
        std::process::id()
    ))
    .map_err(|e| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            e.to_string(),
        ))
    })?;

    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));
    let mut run_cmd = tokio::process::Command::new("docker");
    run_cmd
        .args([
            "run",
            "-d",
            "--name",
            child_cid.as_str(),
            "--label",
            "portia.gym=1",
            "--label",
            "portia.flight=1",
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
            &task.workdir,
            "-v",
        ])
        .arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()))
        .arg(&committed_image)
        .args(["sleep", "infinity"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let _ = tokio::process::Command::new("docker")
            .args(["image", "rm", "-f", &committed_image])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "failed launching forked child container {child_cid}: {}",
                String::from_utf8_lossy(&launch_out.stderr).trim()
            ),
        }
        .into());
    }

    let guard =
        ContainerDropGuard::new(child_cid.clone()).with_ephemeral_image(committed_image.clone());
    let guest = ContainerGuestClient::connect_docker_exec(
        child_cid.as_str(),
        &task.workdir,
        Path::new("/opt/exo/bin/portia-exo-guest"),
    )
    .await?;
    let mut child_sb = JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
    child_sb.rewind_to_op(pre_turn_jj_op_id.as_str()).await?;
    let _ = tokio::time::timeout(Duration::from_secs(5), child_sb.port().shutdown()).await;

    Ok((child_cid, committed_image, guard))
}

/// Clone `pre_tN` KV snapshot + `jj` commit into an isolated non-destructive child flight branch
/// (`portia-lab flight fork --at <selector>`), isolating both local workspaces and `DeepSWE`
/// containers (`docker commit` -> isolated child container -> `rewind_to_op`, `0` shared `container_id`).
pub async fn fork_flight_branch_at_turn<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    selector: &FlightTurnSelector,
    branch_name_opt: Option<&str>,
    branch_dir_opt: Option<&Path>,
    mut worker_opt: Option<&mut W>,
) -> Result<FlightBranchRecord, GymError> {
    let rec = resolve_flight_turn_selector(state, selector)?.clone();
    ensure_root_turn_for_flight_action("fork", &rec)?;
    let target_step = GlobalStep::new(rec.global_step);

    let ckpt_opt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == target_step)
        .cloned();

    let truncated_tree = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.as_ref())
        .map(|ep| ep.context_tree.clone())
        .unwrap_or_else(|| {
            truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id)
        });
    let restored_ep_state = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.clone())
        .unwrap_or_else(|| state.root_episode_with_tree(truncated_tree.clone()));

    // B7: Reject historical fork boundaries that have live or suspended child subagents BEFORE
    // reserving `branch_run_dir`, cloning KV slots, or committing Docker containers!
    if restored_ep_state.epistemic.active_children > 0
        || restored_ep_state.epistemic.has_suspended_children
    {
        return Err(GymError::ExoHarness(
            portia_exo::HarnessInternalError::InvalidStateTransition {
                detail: format!(
                    "cannot fork flight branch at step {} while child subagents are live (active_children={}, has_suspended_children={}, B7)",
                    rec.global_step,
                    restored_ep_state.epistemic.active_children,
                    restored_ep_state.epistemic.has_suspended_children,
                ),
            },
        ));
    }

    let coordinate = state.pre_turn_coordinate(&rec);
    let target_op = coordinate.rewind_target(rec.turn_id)?;

    let branch_idx = state.branches.len() + 1;
    let branch_id = branch_name_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-b{branch_idx}-t{}", state.flight_id, rec.global_step));
    let branch_run_dir = branch_dir_opt.map_or_else(
        || state.run_dir.join("branches").join(&branch_id),
        Path::to_path_buf,
    );
    if let Some(parent) = branch_run_dir.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(&branch_run_dir).map_err(|err| {
        std::io::Error::new(
            err.kind(),
            format!(
                "cannot create flight branch at {}: {err}",
                branch_run_dir.display()
            ),
        )
    })?;
    let branch_dir_guard = scopeguard::guard(branch_run_dir.clone(), |owned| {
        let _ = std::fs::remove_dir_all(owned);
    });

    let parent_root_slot = state.root_kv_slot();
    let child_kv_prefix = SweepLeaseId::from_seed_or_random(None).flight_slot_prefix();
    let child_root_slot = format!("{child_kv_prefix}_root");

    let prefix_tokens = flatten_token_tape(&restored_ep_state.context_tree).total_tokens;
    let pre_snap = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_snapshot_id.clone())
        .unwrap_or_else(|| SnapshotId::new(format!("{parent_root_slot}_pre_t{}", rec.turn_id.0)));

    let mut container_guard_opt: Option<ContainerDropGuard> = None;
    let mut forked_container_id: Option<ContainerId> = None;

    let child_target = match &state.target {
        FlightTargetSpec::LocalWorkspace {
            workspace_root,
            prompt,
            base_git_rev,
            test_cmd,
        } => {
            let child_ws = branch_run_dir.join("workspace");
            let child_disposable =
                DisposableSandboxDir::fork_from_sandbox(workspace_root, &child_ws)
                    .map_err(|e| GymError::Io(std::io::Error::other(e)))?;
            let child_ws_path = child_disposable.into_path_buf();
            restore_local_jj_op_and_checkout(&child_ws_path, target_op)
                .map_err(|detail| portia_exo::SandboxError::JjFailure {
                    op: "restore_local_jj_op_and_checkout".into(), detail,
                })?;
            FlightTargetSpec::LocalWorkspace {
                workspace_root: child_ws_path,
                prompt: prompt.clone(),
                base_git_rev: base_git_rev.clone(),
                test_cmd: test_cmd.clone(),
            }
        }
        FlightTargetSpec::DeepSweContainer {
            manifest_json,
            task,
            container_id,
            deepswe_tasks_dir,
            test_cmd,
            ..
        } => {
            let (child_cid, committed_img, guard) = fork_deepswe_container_at_op(
                task,
                container_id,
                &branch_id,
                target_op,
            )
            .await?;
            forked_container_id = Some(child_cid.clone());
            container_guard_opt = Some(guard);
            FlightTargetSpec::DeepSweContainer {
                manifest_json: manifest_json.clone(),
                task: task.clone(),
                container_id: child_cid,
                deepswe_tasks_dir: deepswe_tasks_dir.clone(),
                test_cmd: test_cmd.clone(),
                ephemeral_fork_image: Some(committed_img),
            }
        }
    };

    let mut child_state = state.clone();
    child_state.aborted_attempts.clear();
    child_state.flight_id.clone_from(&branch_id);
    child_state.run_dir.clone_from(&branch_run_dir);
    child_state.kv_slot_prefix = child_kv_prefix;
    child_state.target = child_target;
    child_state.status = FlightStatusKind::Paused;
    child_state.last_pause_reason = None;
    child_state.root_epistemic = restored_ep_state.epistemic.clone();
    child_state.root_context_tree = restored_ep_state.context_tree.clone();
    child_state.persisted_root_state = Some(restored_ep_state);
    child_state.persisted_scheduler_state = None;
    child_state
        .persisted_jj_checkpoints
        .retain(|&t, _| t.0 < rec.turn_id.0);
    child_state
        .turn_records
        .retain(|r| r.global_step < rec.global_step);
    child_state
        .turn_checkpoints
        .retain(|c| c.global_step < target_step);
    child_state.branches.clear();
    let child_deck = GymTraceDeck::open(
        Some(&child_state.turns_jsonl_path()),
        Some(&child_state.sqlite_db_path()),
    )
    .await?;
    let started_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));
    child_deck
        .begin_episode(&ExoEpisodeRow {
            episode_id: child_state.flight_id.clone(),
            task_id: child_state.target.task_id().to_string(),
            model: child_state.model.clone(),
            suite: child_state.arm.as_str().to_string(),
            base_git_rev: child_state.target.base_git_rev().to_string(),
            base_seed: child_state.seed,
            started_unix_ms,
            turns_executed: u32::try_from(child_state.turn_records.len()).unwrap_or(0),
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    for inherited_rec in &child_state.turn_records {
        child_deck
            .record_turn(&child_state.flight_id, inherited_rec)
            .await?;
    }
    if !child_state.turn_records.is_empty() {
        let parent_read =
            portia_compiler_inkling::resolve_d1_bundle_read_paths(&state.bundle_dir());
        if parent_read.states_safetensors.is_file() {
            let child_bdir = child_state.bundle_dir();
            std::fs::create_dir_all(&child_bdir)?;
            let child_st = child_bdir.join("states.safetensors");
            std::fs::copy(&parent_read.states_safetensors, &child_st)?;
            let expected_inherited_anchors =
                crate::gym_cmd::trace_deck::expected_d1_anchor_count_for_turn_records(
                    &child_state.turn_records,
                    child_state.wire_profile.default_capture_anchor_kinds(),
                );
            let _ = portia_compiler_inkling::d1_bundle::truncate_d1_states_safetensors_to_anchors(
                &child_st,
                expected_inherited_anchors,
            );
        }
        ensure_materialized_d1_bundle_for_flight(&child_state)?;
    }
    child_state.save_atomic()?;

    if let Some(ref mut w) = worker_opt {
        let cloned_ok = w
            .clone_kv_slot(parent_root_slot.as_str(), &child_root_slot)
            .is_ok();
        w.select_kv_slot(&child_root_slot);
        let replay_ok = if cloned_ok
            && !portia_exo::scheduler::engine::tree_has_any_deflated_turn(
                &child_state.root_context_tree,
            ) {
            let bank_policy = w.bank_resolution_policy();
            let expected_sha = portia_exo::compute_resolved_token_tape_prefix_sha256(
                &child_state.root_context_tree,
                &bank_policy,
                prefix_tokens,
            );
            w.replay_from_snapshot_with_sha(
                pre_snap,
                prefix_tokens,
                Some(expected_sha),
                Vec::new(),
                None,
            )
            .is_ok()
        } else {
            false
        };
        if !replay_ok {
            if let Err(error) = prefill_context_tree_spans(*w, &child_state.root_context_tree) {
                let _ = w.drop_kv_slot(&child_root_slot);
                return Err(error);
            }
        }
    }

    let branch_rec = FlightBranchRecord {
        branch_id,
        forked_at_turn: target_step,
        restored_jj_op_id: coordinate,
        child_kv_slot: child_root_slot,
        branch_run_dir,
        child_container_id: forked_container_id,
    };
    state.branches.push(branch_rec.clone());
    if let Err(err) = state.save_atomic() {
        state.branches.pop();
        if let Some(w) = worker_opt {
            let _ = w.drop_kv_slot(&branch_rec.child_kv_slot);
        }
        return Err(err);
    }
    if let Some(mut guard) = container_guard_opt {
        guard.disarm();
    }
    scopeguard::ScopeGuard::into_inner(branch_dir_guard);
    Ok(branch_rec)
}
