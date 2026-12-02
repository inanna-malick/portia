use super::*;

/// An absent implicit tokenizer permits offline report inspection. An explicit override must exist.
pub(crate) fn read_gym_tokenizer(
    model: &str,
    explicit_tokenizer_json: Option<&Path>,
) -> Result<Option<(PathBuf, Vec<u8>)>, GymError> {
    let tok_path = if let Some(explicit) =
        explicit_tokenizer_json.filter(|p| !p.as_os_str().is_empty())
    {
        let candidate = if explicit.is_dir() {
            explicit.join("tokenizer.json")
        } else {
            explicit.to_path_buf()
        };
        if !candidate.is_file() {
            return Err(GymError::TokenizerResolution {
                model: model.to_string(),
                detail: format!(
                    "explicit `--tokenizer-json` path {} does not exist or is not a regular file",
                    candidate.display()
                ),
            });
        }
        Some(candidate)
    } else {
        resolve_tokenizer_json_for_model(model)
            .or_else(|| find_latest_hf_snapshot(model).map(|dir| dir.join("tokenizer.json")))
            .filter(|p| p.is_file())
    };
    tok_path
        .map(|path| {
            let bytes = std::fs::read(&path).map_err(|err| GymError::TokenizerResolution {
                model: model.to_string(),
                detail: format!("{}: {err}", path.display()),
            })?;
            Ok((path, bytes))
        })
        .transpose()
}

/// Load the BPE and grammar encoders from one snapshot of the selected tokenizer.
pub fn resolve_plain_bpe_encoder(
    model: &str,
    explicit_tokenizer_json: Option<&Path>,
) -> Result<(Arc<dyn PlainBpeEncoder>, TokenizerHarness, PathBuf), GymError> {
    resolve_bound_plain_bpe_encoder(model, explicit_tokenizer_json, None)
}

pub(super) fn resolve_bound_plain_bpe_encoder(
    model: &str,
    explicit_tokenizer_json: Option<&Path>,
    binding: Option<&crate::flight_cmd::PatchEvalArmBinding>,
) -> Result<(Arc<dyn PlainBpeEncoder>, TokenizerHarness, PathBuf), GymError> {
    let (tok_path, bytes) = read_gym_tokenizer(model, explicit_tokenizer_json)?
        .ok_or_else(|| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: "no tokenizer.json found in local path or HuggingFace Hub cache (pass `--tokenizer-json <PATH>`)".to_string(),
        })?;
    if let Some(binding) = binding {
        let digest = hex::encode(Sha256::digest(&bytes));
        if binding.tokenizer_sha256.as_ref() != Some(&digest) {
            return Err(GymError::TokenizerResolution {
                model: model.to_string(),
                detail: format!(
                    "{} differs from the tokenizer in the gym run binding",
                    tok_path.display()
                ),
            });
        }
    }
    let encoder =
        HfPlainBpeEncoder::from_json_bytes(&bytes).map_err(|err| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: format!("{}: {err}", tok_path.display()),
        })?;
    let harness = TokenizerHarness::from_hf_tokenizer_json_bytes(&bytes).map_err(|err| {
        GymError::TokenizerResolution {
            model: model.to_string(),
            detail: format!(
                "TokenizerHarness::from_hf_tokenizer_json({}) failed: {err}",
                tok_path.display()
            ),
        }
    })?;
    Ok((Arc::new(encoder), harness, tok_path))
}

/// Resolve `tokenizer.json` for `model` from a local file/checkpoint directory or HuggingFace Hub
/// cache and load [`HfPlainBpeEncoder`], failing closed with [`GymError::TokenizerResolution`] if
/// `tokenizer.json` cannot be found or parsed.
pub fn resolve_plain_bpe_encoder_for_model(
    model: &str,
) -> Result<(Arc<dyn PlainBpeEncoder>, PathBuf), GymError> {
    let (encoder, _harness, tok_path) = resolve_plain_bpe_encoder(model, None)?;
    Ok((encoder, tok_path))
}

/// Check whether `last_turn`'s actor `kv_slot` remains live on the worker at episode termination
/// (`ActorScheduler` drops non-root child `kv_slot`s immediately upon `Respond` or `Escalate`).
#[must_use]
pub fn is_turn_kv_slot_live_for_mining(last_turn: &ActorTurnStreamRecord) -> bool {
    last_turn.actor_id == ActorId::root()
        || !matches!(
            last_turn.channel,
            portia_core::exo::ExoChannel::Respond | portia_core::exo::ExoChannel::Escalate
        )
}

pub(in crate::gym_cmd) fn is_evicted_subagent_slot_error(
    actor_id: &ActorId,
    err: &GymError,
) -> bool {
    if actor_id == &ActorId::root() {
        return false;
    }
    let GymError::Runtime(rt_err) = err else {
        return false;
    };
    let msg = rt_err.to_string().to_ascii_lowercase();
    msg.contains("keyerror")
        || msg.contains("unknown snapshot")
        || msg.contains("snapshot") && msg.contains("not found")
        || msg.contains("kv_slot") && msg.contains("not found")
}

#[allow(dead_code)]
fn encode_plain_gym(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<InklingPlainBpeTokens, GymError> {
    bpe_encoder.encode_plain(text).map_err(|err| {
        GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        })
    })
}

/// Strictly grade a `t - 1` counterfactual sibling turn as `passed` ONLY when it executes a
/// verification-bearing opcode (`Commit`, explicit-verification `Bash`/`Python`, `Rewind`, or
/// `Respond` — NEVER a plain `Read`, `Rg`, `Edit`, `Fold`, or exploratory `Bash`/`Python` command)
/// and transitions `pre_epistemic` to [`WorktreePosture::VerifiedDiff`] on a non-empty tracked diff
/// (`Spec 02 §3.2`).
#[must_use]
pub fn is_verified_nonempty_diff_sibling_outcome(
    pre_epistemic: &ExoEpistemicState,
    call: Option<&ExoToolCall>,
    outcome: Option<&ExoToolOutcome>,
) -> bool {
    let (Some(call_val), Some(out_val)) = (call, outcome) else {
        return false;
    };
    if !matches!(
        call_val,
        ExoToolCall::Commit(_)
            | ExoToolCall::Bash(_)
            | ExoToolCall::Python(_)
            | ExoToolCall::Rewind(_)
            | ExoToolCall::Respond(_)
    ) {
        return false;
    }
    let ExoToolOutcome::Ok {
        tracked_diff_nonempty_vs_base: true,
        ..
    } = out_val
    else {
        return false;
    };
    let eff_sealed = if matches!(call_val, ExoToolCall::Commit(_)) {
        pre_epistemic
            .sealed_checkpoints_available
            .saturating_add(1)
            .max(1)
    } else {
        pre_epistemic.sealed_checkpoints_available
    };
    let event = outcome_to_transition_event(
        Some(call_val),
        out_val,
        eff_sealed,
        pre_epistemic.collapsible_turns,
    );
    advance(pre_epistemic.clone(), &event)
        .is_ok_and(|next| next.posture == WorktreePosture::VerifiedDiff)
}

fn current_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Execution options for [`run_actor_scheduler_gym_episode_with_options`].
#[derive(Debug, Clone, Default)]
pub struct GymEpisodeExecOptions {
    pub kv_slot_prefix: Option<String>,
    pub agent_timeout: Option<Duration>,
    pub drop_slots_on_exit: bool,
    /// When `true` (set by [`run_single_gym_task_with_worker`]), leaves the per-episode `D1`
    /// bundle staged in `<root>/.episodes_staging/<episode_id>` until external verifier `h0_pass`
    /// completes so the caller merges `(anchors, states, expert_fires, attn_spans)` once with
    /// final `h0_pass` populated.
    pub defer_staged_bundle_merge: bool,
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] with an optional internal
/// `agent_timeout` deadline (preserving partial `turn_records` & `turns_executed` on timeout and
/// always calling `deck.finish_episode`), `job{slot}_{actor}` `kv_slot` isolation, remote SSH/HTTP
/// inline deflation safety, and `scheduler.run_receipt()`.
#[allow(clippy::too_many_arguments)]
pub async fn run_actor_scheduler_gym_episode_with_options<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &AgentVisibleTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
    exec_opts: GymEpisodeExecOptions,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let base_rev = sandbox.base_git_rev().to_string();

    let episode_staging_dir = if let Some(root) = &cfg.capture_bundle_dir {
        let stage = episode_staging_bundle_dir(root, episode_id);
        let parent = root.join(".episodes_staging");
        loop {
            std::fs::create_dir_all(&parent)?;
            match std::fs::create_dir(&stage) {
                Ok(()) => break,
                // The last concurrent merge may have removed the empty parent.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(std::io::Error::new(
                        err.kind(),
                        format!("cannot acquire episode capture {}: {err}", stage.display()),
                    )
                    .into());
                }
            }
        }
        Some(stage)
    } else {
        None
    };

    if let Some(deck) = trace_deck {
        deck.begin_episode(&ExoEpisodeRow {
            episode_id: episode_id.to_string(),
            task_id: task.task_id.clone(),
            model: cfg.model.clone(),
            suite: cfg.suite.label(),
            base_git_rev: base_rev,
            base_seed: cfg.seed,
            started_unix_ms: current_unix_ms(),
            turns_executed: 0,
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    }

    let sched_cfg = ActorSchedulerConfig {
        kv_slot_prefix: exec_opts.kv_slot_prefix.clone(),
        capture_bundle_dir: episode_staging_dir.clone(),
        capture_anchor_kinds: if episode_staging_dir.is_some() {
            vec![ExoAnchorKind::CotEndHandoff]
        } else {
            Vec::new()
        },
        ..cfg.scheduler_config()
    };

    let deadline = exec_opts
        .agent_timeout
        .map(|d| tokio::time::Instant::now() + d.max(Duration::from_millis(1)));

    let mut scheduler = match ActorScheduler::boot_root(
        worker,
        sandbox,
        &task.user_prompt,
        cfg.effort,
        sched_cfg.clone(),
        cfg.seed,
        bpe_encoder,
    )
    .await
    {
        Ok(s) => s,
        Err(boot_err) => {
            if let Some(deck) = trace_deck {
                let _ = deck
                    .finish_episode(episode_id, 0, WorktreePosture::Clean, None, None)
                    .await;
            }
            return Err(boot_err.into());
        }
    };

    let is_http = cfg
        .worker_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || cfg.worker_cmd.as_deref().is_some_and(is_http_worker_url);
    let is_remote_stdio = !is_http && is_remote_worker_target(cfg.worker_cmd.as_deref(), None);
    if !is_remote_stdio {
        if let Some(vault_parent) = cfg
            .turns_stream_jsonl
            .as_deref()
            .and_then(Path::parent)
            .map(|p| {
                if p.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    p
                }
            })
            .or_else(|| {
                cfg.out_json.as_deref().and_then(Path::parent).map(|p| {
                    if p.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        p
                    }
                })
            })
        {
            scheduler = scheduler.with_deflation_vault_dir(vault_parent);
        }
    }

    let non_pausing_policy = portia_core::exo::FlightBreakpointPolicy {
        pause_every_turns: 0,
        break_on_rut: false,
        break_on_clause_drop: false,
        break_on_truncated: false,
        break_before_respond: false,
        catastrophe_max_turns: sched_cfg.max_total_turns,
        ..portia_core::exo::FlightBreakpointPolicy::default()
    };

    let slice_res = crate::flight_cmd::step_scheduler_with_flight_policy(
        &mut scheduler,
        worker,
        episode_id,
        &task.task_id,
        cfg.arm,
        &non_pausing_policy,
        None,
        deadline,
        trace_deck,
        episode_staging_dir.as_deref(),
    )
    .await;

    let (mut receipt, step_err) = match slice_res {
        Ok(slice) => (slice.receipt, None),
        Err(err) => (scheduler.run_receipt()?, Some(err)),
    };
    if let Some(deck) = trace_deck {
        let finish_res = deck
            .finish_episode(
                episode_id,
                receipt.total_turns_executed,
                receipt.final_root_epistemic.posture,
                None,
                None,
            )
            .await;
        if step_err.is_none() {
            finish_res?;
        }
    }

    if exec_opts.drop_slots_on_exit || step_err.is_some() || !receipt.aborted_attempts.is_empty() {
        scheduler.drop_all_kv_slots(worker);
    }

    if let Some(err) = step_err {
        return Err(err);
    }

    if let (Some(stage_dir), Some(root_bdir)) = (
        episode_staging_dir
            .as_deref()
            .filter(|_| !exec_opts.defer_staged_bundle_merge),
        cfg.capture_bundle_dir.as_deref(),
    ) {
        let (_merged_paths, id_remap) = finalize_and_merge_staged_episode_d1_bundle(
            stage_dir,
            root_bdir,
            episode_id,
            &task.task_id,
            cfg.arm,
            &[ExoAnchorKind::CotEndHandoff],
            &mut receipt.turn_records,
            None,
        )?;
        if let Some(deck) = trace_deck {
            deck.remap_episode_visit41_anchor_ids(episode_id, &id_remap)
                .await?;
        }
    }

    Ok((scheduler.into_sandbox(), receipt))
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] over any [`GuestExecPort`] and
/// [`WorkerTransport`], passing the task prompt verbatim and streaming every turn to
/// `turns_stream.jsonl` + SQLite (`exo_episodes`, `exo_turns`).
pub async fn run_actor_scheduler_gym_episode<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &AgentVisibleTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    run_actor_scheduler_gym_episode_with_options(
        worker,
        sandbox,
        episode_id,
        task,
        cfg,
        bpe_encoder,
        trace_deck,
        GymEpisodeExecOptions::default(),
    )
    .await
}

pub fn cleanup_episode_kv_slots<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    kv_slot_prefix: Option<&str>,
    turn_records: &[ActorTurnStreamRecord],
) {
    let mut already_dropped = std::collections::BTreeSet::new();
    if let Some(raw_prefix) = kv_slot_prefix.map(str::trim).filter(|s| !s.is_empty()) {
        let prefix_with_sep = if raw_prefix.ends_with('_') {
            raw_prefix.to_string()
        } else {
            format!("{raw_prefix}_")
        };
        if let Ok(dropped_by_prefix) = worker.drop_kv_slots_prefix(&prefix_with_sep) {
            already_dropped.extend(dropped_by_prefix);
        }
    }

    let resolve_slot = |actor: &ActorId| -> String {
        let node = ActorNodeId(actor.clone());
        let base = node.default_kv_slot_id();
        match kv_slot_prefix.map(str::trim) {
            Some(prefix) if !prefix.is_empty() => format!("{prefix}_{base}"),
            _ => base.to_string(),
        }
    };
    let mut slots = std::collections::BTreeSet::new();
    slots.insert(resolve_slot(&ActorId::root()));
    for rec in turn_records {
        slots.insert(resolve_slot(&rec.actor_id));
    }
    for slot in slots {
        if !already_dropped.contains(&slot) {
            let _ = worker.drop_kv_slot(&slot);
        }
    }
}
