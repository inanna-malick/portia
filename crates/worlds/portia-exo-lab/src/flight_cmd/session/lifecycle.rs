use super::*;

/// In-memory surgical `FlightSession` controller parameterized over any [`GuestExecPort`],
/// persisting `<run_dir>/flight_state.json`, `turns_stream.jsonl`, `trace.sqlite`, and live `D1`
/// `bundle/` rows on every step.
pub struct FlightSession<P: GuestExecPort> {
    pub state: FlightSessionState,
    pub scheduler: ActorScheduler<P>,
    pub trace_deck: GymTraceDeck,
}

impl<P: GuestExecPort> FlightSession<P> {
    /// Boot a new [`FlightSession`] over `sandbox` and `worker`, writing initial `flight_state.json`.
    #[allow(clippy::too_many_arguments)]
    pub async fn boot<W: WorkerTransport + ?Sized>(
        run_dir: impl Into<PathBuf>,
        flight_id: impl Into<String>,
        target: FlightTargetSpec,
        goal_markdown: &str,
        model: impl Into<String>,
        cartridge: CartridgeRequestSpec,
        skeleton_path: Option<PathBuf>,
        effort: TmlReasoningEffort,
        wire_profile: portia_core::exo::ExoWireProfile,
        sampling: portia_core::ExoSamplingParams,
        seed: Option<u64>,
        mut resource_profile: RunResourceProfile,
        keep_warm: bool,
        explicit_arm: Option<D1ExperimentArm>,
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, GymError> {
        if wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools
            && resource_profile.max_orient_thinking_tokens
                == portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS
        {
            resource_profile.max_orient_thinking_tokens =
                portia_core::exo::DEFAULT_EXO_MAX_TURN_TOKENS;
        }
        resource_profile.validate().map_err(|e| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                e.to_string(),
            ))
        })?;

        let cartridge = FlightSessionState::start_cartridge(explicit_arm, cartridge)?;
        let cartridge_source = flight_cartridge_source(worker, &cartridge)?;
        let resolved_arm = explicit_arm.unwrap_or(match &cartridge {
            CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase => D1ExperimentArm::Stock,
            CartridgeRequestSpec::ExplicitFile(_) => D1ExperimentArm::Patch,
        });

        let run_dir_buf = run_dir.into();
        std::fs::create_dir_all(&run_dir_buf)?;
        std::fs::create_dir_all(run_dir_buf.join("bundle"))?;

        sandbox.set_configured_verification_argv(target.verification_argv());
        let fid = flight_id.into();
        let kv_prefix = SweepLeaseId::from_seed_or_random(None).flight_slot_prefix();
        let max_turns = resource_profile.breakpoints.catastrophe_max_turns.max(1);
        let sched_cfg = ActorSchedulerConfig {
            max_total_turns: max_turns,
            wire_profile,
            sampling: sampling.clone(),
            kv_slot_prefix: Some(kv_prefix.clone()),
            capture_bundle_dir: Some(run_dir_buf.join("bundle")),
            capture_anchor_kinds: wire_profile.default_capture_anchor_kinds().to_vec(),
            ..ActorSchedulerConfig::from_resource_profile(resource_profile.clone())
        };

        let eff_seed = seed.unwrap_or(DEFAULT_VAULT_SPLIT_SEED);
        let turns_path = run_dir_buf.join("turns_stream.jsonl");
        let sqlite_path = run_dir_buf.join("trace.sqlite");
        let trace_deck = GymTraceDeck::open(Some(&turns_path), Some(&sqlite_path)).await?;
        let model_str = model.into();
        let started_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));

        trace_deck
            .begin_episode(&ExoEpisodeRow {
                episode_id: fid.clone(),
                task_id: target.task_id().to_string(),
                model: model_str.clone(),
                suite: resolved_arm.as_str().to_string(),
                base_git_rev: sandbox.base_git_rev().to_string(),
                base_seed: eff_seed,
                started_unix_ms,
                turns_executed: 0,
                final_posture: None,
                reward: None,
                verdict: None,
            })
            .await?;

        let scheduler = ActorScheduler::boot_root(
            worker,
            sandbox,
            goal_markdown,
            effort,
            sched_cfg,
            eff_seed,
            bpe_encoder,
        )
        .await?
        .with_deflation_vault_dir(&run_dir_buf);

        let init_receipt = scheduler.run_receipt()?;
        let persisted_root_state = scheduler
            .node(&ActorNodeId::root())
            .map(|n| n.episode.clone());
        let persisted_scheduler_state = Some(scheduler.export_persisted_state());
        let persisted_jj_checkpoints = scheduler.sandbox().checkpoints().clone();

        let state = FlightSessionState {
            cartridge_source: Some(cartridge_source),
            schema_version: FLIGHT_SESSION_SCHEMA_VERSION.to_string(),
            flight_id: fid,
            run_dir: run_dir_buf,
            status: FlightStatusKind::Paused,
            last_pause_reason: None,
            model: model_str,
            arm: resolved_arm,
            cartridge,
            skeleton_path,
            worker_url: None,
            worker_cmd: None,
            tokenizer_json: None,
            effort,
            wire_profile,
            sampling,
            seed: eff_seed,
            max_turns,
            kv_slot_prefix: kv_prefix,
            keep_warm,
            resource_profile,
            target,
            root_epistemic: init_receipt.final_root_epistemic,
            root_context_tree: init_receipt.final_root_context_tree,
            persisted_root_state,
            persisted_scheduler_state,
            persisted_jj_checkpoints,
            turn_records: Vec::new(),
            aborted_attempts: Vec::new(),
            turn_checkpoints: Vec::new(),
            branches: Vec::new(),
            pending_operator_directive: None,
        };
        state.save_atomic()?;

        Ok(Self {
            state,
            scheduler,
            trace_deck,
        })
    }

    /// Rehydrate a [`FlightSession`] from persisted [`FlightSessionState`] via
    /// [`JjSandbox::restore_checkpoints`] + [`ActorScheduler::resume_persisted_root`].
    pub async fn resume<W: WorkerTransport + ?Sized>(
        mut state: FlightSessionState,
        mut sandbox: JjSandbox<P>,
        worker: &mut W,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, GymError> {
        if !state.aborted_attempts.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "budget-aborted flight has no resumable current turn").into());
        }
        if let Some(expected) = &state.cartridge_source {
            let actual = flight_cartridge_source(worker, &state.cartridge)?;
            if actual.digest_marker() != expected.digest_marker() {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "worker cartridge differs from recorded flight digest").into());
            }
        }
        state.resource_profile.validate().map_err(|e| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                e.to_string(),
            ))
        })?;
        std::fs::create_dir_all(&state.run_dir)?;
        std::fs::create_dir_all(state.bundle_dir())?;

        sandbox.set_configured_verification_argv(state.target.verification_argv());
        sandbox.restore_checkpoints(state.persisted_jj_checkpoints.clone());

        let mut ep_state = state.persisted_root_state.clone()
            .unwrap_or_else(|| state.root_episode_with_tree(state.root_context_tree.clone()));
        if ep_state.effort != state.effort || ep_state.wire_profile != state.wire_profile
            || ep_state.sampling != state.sampling || ep_state.thinking_budget_policy != state.resource_profile.thinking_budget_policy {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "flight generation settings differ from persisted root").into());
        }
        ep_state.apply_resource_profile(&state.resource_profile);

        // B7: Establish & cryptographically verify the live warm prefix BEFORE appending any
        // pending operator `--directive` so a missing or shortened `root_slot` (e.g. after a
        // historical `flight deflate`) never skips prior tokens or double-applies the directive!
        let root_slot = state.root_kv_slot();
        let has_intervention = portia_exo::scheduler::engine::tree_has_any_deflated_turn;
        let mut slot_is_warm = warm_kv_already_live
            && !has_intervention(&ep_state.context_tree)
            && !state
                .persisted_scheduler_state
                .as_ref()
                .and_then(|scheduler| scheduler.nodes.get(&scheduler.root_id))
                .is_some_and(|root| has_intervention(&root.episode.context_tree));
        if slot_is_warm {
            let bank_policy = worker.bank_resolution_policy();
            worker.select_kv_slot(root_slot.as_str());
            let pre_dir_toks = flatten_token_tape(&ep_state.context_tree).total_tokens;
            let raw_pre_dir_sha = portia_exo::compute_resolved_token_tape_prefix_sha256(
                &ep_state.context_tree,
                &bank_policy,
                pre_dir_toks,
            );
            if let Some(post_snap) = state
                .turn_checkpoints
                .iter()
                .rev()
                .find(|c| c.actor_id == "root")
                .and_then(|c| c.post_turn_snapshot_id.clone())
            {
                match worker.replay_from_snapshot_with_sha(
                    post_snap,
                    pre_dir_toks,
                    Some(raw_pre_dir_sha),
                    Vec::new(),
                    None,
                ) {
                    Ok(_) => {}
                    Err(err)
                        if err.downcast_ref::<WorkerFatalError>().is_some_and(|wfe| {
                            matches!(wfe, WorkerFatalError::UnsupportedSpanRpc { .. })
                        }) => {}
                    Err(_) => {
                        slot_is_warm = false;
                    }
                }
            }
            if slot_is_warm {
                let expected_resolved_sha = portia_exo::compute_resolved_token_tape_prefix_sha256(
                    &ep_state.context_tree,
                    &bank_policy,
                    pre_dir_toks,
                );
                match worker.clone_kv_slot_with_role(
                    root_slot.as_str(),
                    root_slot.as_str(),
                    None,
                    Vec::new(),
                ) {
                    Ok(probe)
                        if probe.existed
                            && probe.seq_len == pre_dir_toks
                            && probe.prefix_sha256.as_deref()
                                == Some(expected_resolved_sha.as_str()) => {}
                    Ok(_) | Err(_) => {
                        slot_is_warm = false;
                    }
                }
            }
        }

        // Inject optional operator `--directive` ONCE as a clean `<|message_user|>` `ContextNode::UserGoal`
        // (`0` synthetic `## Prior Flight Turns` prompt stuffing! `ActorScheduler::resume_persisted_*`
        // prefills the tail span once when `slot_is_warm`, or cold-replays the full tree once otherwise):
        if let Some(raw_directive) = state.pending_operator_directive.take() {
            let cleaned = normalize_exo_wire_body(raw_directive.trim());
            if !cleaned.is_empty() {
                let dir_bpe = bpe_encoder.encode_plain(&cleaned).map_err(|e| {
                    GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
                        detail: e.to_string(),
                    })
                })?;
                let dir_tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &dir_bpe);
                let dir_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
                let goal_node = RoseTree {
                    label: ContextNode::UserGoal {
                        wire_text: cleaned,
                        tokens: dir_tokens.clone(),
                        bank: dir_bank,
                        post_goal_snapshot: None,
                    },
                    children: Vec::new(),
                };
                ep_state.context_tree.children.push(goal_node.clone());
                if let Some(ref mut ps) = state.persisted_scheduler_state {
                    let root_id = ps.root_id.clone();
                    if let Some(root_pn) = ps.nodes.get_mut(&root_id) {
                        root_pn
                            .episode
                            .context_tree
                            .children
                            .push(goal_node.clone());
                        let has_turn_exec = root_pn
                            .replay_tape
                            .0
                            .iter()
                            .any(|e| matches!(e, RecordedEffectReply::ExecAction { .. }));
                        if !has_turn_exec {
                            ps.initial_root_episode_state
                                .context_tree
                                .children
                                .push(goal_node);
                            if let Some(RecordedEffectReply::Prefill(first_pf)) =
                                root_pn.replay_tape.0.first_mut()
                            {
                                first_pf.token_ids.extend_from_slice(dir_tokens.as_slice());
                            } else {
                                root_pn.replay_tape.0.push(RecordedEffectReply::Prefill(
                                    PrefillReply {
                                        token_ids: dir_tokens.as_slice().to_vec(),
                                        ..PrefillReply::default()
                                    },
                                ));
                            }
                        } else {
                            if let Some(last_env) =
                                root_pn
                                    .replay_tape
                                    .0
                                    .iter_mut()
                                    .rev()
                                    .find_map(|e| match e {
                                        RecordedEffectReply::ExecAction { env_state, .. } => {
                                            Some(env_state)
                                        }
                                        RecordedEffectReply::Prefill(_)
                                        | RecordedEffectReply::SqlPrefill { .. }
                                        | RecordedEffectReply::SampleToken(_)
                                        | RecordedEffectReply::ConsumeToken(_)
                                        | RecordedEffectReply::GenerateSpan(_)
                                        | RecordedEffectReply::BoundGenerateSpan { .. }
                                        | RecordedEffectReply::ReplayFromSnapshot(_)
                                        | RecordedEffectReply::SpliceKvSlot(_)
                                        | RecordedEffectReply::SuspendedAsk { .. }
                                        | RecordedEffectReply::Interrupt(_) => None,
                                    })
                            {
                                last_env.context_tree.children.push(goal_node);
                            }
                            if let Some(RecordedEffectReply::Prefill(tail_pf)) =
                                root_pn.replay_tape.0.last_mut()
                            {
                                tail_pf.token_ids.extend_from_slice(dir_tokens.as_slice());
                            }
                        }
                    }
                }
            }
        }

        let sched_cfg = state.scheduler_config();
        let prior_turns_executed = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);

        let turns_jl = state.turns_jsonl_path();
        let sqlite_db = state.sqlite_db_path();
        let trace_deck = GymTraceDeck::open(Some(&turns_jl), Some(&sqlite_db)).await?;
        let started_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));
        trace_deck
            .begin_episode(&ExoEpisodeRow {
                episode_id: state.flight_id.clone(),
                task_id: state.target.task_id().to_string(),
                model: state.model.clone(),
                suite: state.arm.as_str().to_string(),
                base_git_rev: state.target.base_git_rev().to_string(),
                base_seed: state.seed,
                started_unix_ms,
                turns_executed: prior_turns_executed,
                final_posture: None,
                reward: None,
                verdict: None,
            })
            .await?;

        let scheduler = if let Some(mut persisted_tree) = state.persisted_scheduler_state.take() {
            persisted_tree.total_turns_executed = persisted_tree
                .total_turns_executed
                .max(prior_turns_executed);
            if persisted_tree.nodes.values().any(|node| {
                node.episode.effort != state.effort || node.episode.wire_profile != state.wire_profile
                    || node.episode.sampling != state.sampling
                    || node.episode.thinking_budget_policy != state.resource_profile.thinking_budget_policy
            }) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
                    "persisted actor generation settings differ from flight settings").into());
            }
            ActorScheduler::resume_persisted_tree(
                worker,
                sandbox,
                persisted_tree,
                sched_cfg,
                state.seed,
                bpe_encoder,
                slot_is_warm,
            )
            .await?
            .with_deflation_vault_dir(&state.run_dir)
        } else {
            ActorScheduler::resume_persisted_root(
                worker,
                sandbox,
                ep_state,
                prior_turns_executed,
                sched_cfg,
                state.seed,
                bpe_encoder,
                slot_is_warm,
            )
            .await?
            .with_deflation_vault_dir(&state.run_dir)
        };

        if let Some(root_node) = scheduler.node(&ActorNodeId::root()) {
            state.root_epistemic = root_node.episode.epistemic.clone();
            state.root_context_tree = root_node.episode.context_tree.clone();
            state.persisted_root_state = Some(root_node.episode.clone());
        }
        state.persisted_scheduler_state = Some(scheduler.export_persisted_state());
        state.persisted_jj_checkpoints = scheduler.sandbox().checkpoints().clone();
        state.status = FlightStatusKind::Paused;
        state.save_atomic()?;

        Ok(Self {
            state,
            scheduler,
            trace_deck,
        })
    }

    /// Advance the flight until a [`FlightBreakpointPolicy`] trigger fires, `step_limit` turns
    /// execute, or the root actor finishes.
    pub async fn step_until_pause<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        step_limit: Option<u32>,
    ) -> Result<FlightPauseReason, GymError> {
        if let Some(attempt) = self.state.aborted_attempts.first() {
            return Ok(FlightPauseReason::ThinkingBudgetAborted { global_step: GlobalStep::new(attempt.global_step) });
        }
        self.state.status = FlightStatusKind::Running;
        let bundle_dir = self.state.bundle_dir();
        let flight_id = self.state.flight_id.clone();
        let task_id = self.state.target.task_id().to_string();
        let arm = self.state.arm;
        let breakpoints = self.state.resource_profile.breakpoints.clone();
        let prev_sched_turns = self.scheduler.turn_records().len();
        let pre_scheduler_history_len = self
            .state
            .turn_records
            .len()
            .saturating_sub(prev_sched_turns);
        let prior_history: Vec<ActorTurnStreamRecord> =
            self.state.turn_records[..pre_scheduler_history_len].to_vec();

        let mut committed_sched_turns = prev_sched_turns;
        let mut committed_slice_checkpoints = 0usize;
        let state_ref = &mut self.state;
        let slice = super::execute_flight_slice(
            &mut self.scheduler,
            worker,
            &flight_id,
            &task_id,
            arm,
            &breakpoints,
            step_limit,
            None,
            Some(&self.trace_deck),
            Some(&bundle_dir),
            &prior_history,
            |sched, new_ckpts| {
                let cur_turns = sched.turn_records();
                if cur_turns.len() > committed_sched_turns {
                    state_ref
                        .turn_records
                        .extend_from_slice(&cur_turns[committed_sched_turns..]);
                    committed_sched_turns = cur_turns.len();
                }
                state_ref.turn_checkpoints.extend_from_slice(new_ckpts);
                committed_slice_checkpoints += new_ckpts.len();
                if let Some(root_node) = sched.node(&ActorNodeId::root()) {
                    state_ref.root_epistemic = root_node.episode.epistemic.clone();
                    state_ref.root_context_tree = root_node.episode.context_tree.clone();
                    state_ref.persisted_root_state = Some(root_node.episode.clone());
                }
                state_ref.persisted_scheduler_state = Some(sched.export_persisted_state());
                state_ref.persisted_jj_checkpoints = sched.sandbox().checkpoints().clone();
                state_ref.save_atomic()?;
                Ok(())
            },
        )
        .await;
        let slice = slice?;
        let aborted = !slice.receipt.aborted_attempts.is_empty();
        self.state.aborted_attempts.extend(slice.receipt.aborted_attempts.iter().cloned());
        if slice.receipt.turn_records.len() > committed_sched_turns {
            self.state
                .turn_records
                .extend_from_slice(&slice.receipt.turn_records[committed_sched_turns..]);
        }
        if slice.newly_recorded_checkpoints.len() > committed_slice_checkpoints {
            self.state.turn_checkpoints.extend_from_slice(
                &slice.newly_recorded_checkpoints[committed_slice_checkpoints..],
            );
        }
        self.state.root_epistemic = slice.receipt.final_root_epistemic;
        self.state.root_context_tree = slice.receipt.final_root_context_tree;
        self.state.persisted_root_state = self
            .scheduler
            .node(&ActorNodeId::root())
            .map(|n| n.episode.clone());
        self.state.persisted_scheduler_state = Some(self.scheduler.export_persisted_state());
        self.state.persisted_jj_checkpoints = self.scheduler.sandbox().checkpoints().clone();
        self.state.last_pause_reason = Some(slice.pause_reason.clone());
        self.state.status = if aborted || (self.scheduler.is_root_terminal() && !self.state.keep_warm) {
            FlightStatusKind::Stopped
        } else {
            FlightStatusKind::Paused
        };
        self.state.save_atomic()?;
        Ok(slice.pause_reason)
    }
}

/// Advisory lockfile name acquired across mutating `flight` subcommands.
pub const FLIGHT_LOCK_FILENAME: &str = "flight.lock";

/// Non-blocking advisory `flock(LOCK_EX | LOCK_NB)` guard on `<run_dir>/flight.lock`.
#[derive(Debug)]
pub struct FlightLockGuard {
    _file: std::fs::File,
    lock_path: PathBuf,
}

impl FlightLockGuard {
    /// Acquire a non-blocking exclusive advisory lock on `<run_dir>/flight.lock`, optionally
    /// creating `run_dir` first (for `flight start` / new branch directories).
    pub fn try_acquire(run_dir: &Path, create_run_dir: bool) -> Result<Self, GymError> {
        if create_run_dir {
            std::fs::create_dir_all(run_dir)?;
        } else if !run_dir.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("flight directory {} does not exist", run_dir.display()),
            )
            .into());
        }
        let lock_path = run_dir.join(FLIGHT_LOCK_FILENAME);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        file.try_lock().map_err(|err| {
            std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                format!(
                    "cannot acquire exclusive flight.lock on {} (another mutating flight command is active): {err}",
                    lock_path.display()
                ),
            )
        })?;
        Ok(Self {
            _file: file,
            lock_path,
        })
    }

    #[must_use]
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }
}

/// Parse a CLI `--profile` name (`h200`, `a100`, `workstation`, `test`) into [`HardwareProfilePreset`].
pub fn parse_hardware_profile_preset(raw: &str) -> Result<HardwareProfilePreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "h200" | "h200_sxm_141gb" | "h200-141gb" => Ok(HardwareProfilePreset::H200Sxm141Gb),
        "a100" | "a100_sxm_80gb" | "a100-80gb" => Ok(HardwareProfilePreset::A100Sxm80Gb),
        "workstation" | "workstation_24gb" | "24gb" => Ok(HardwareProfilePreset::Workstation24Gb),
        "test" | "deterministic_test" | "ci" => Ok(HardwareProfilePreset::DeterministicTest),
        other => Err(format!(
            "unsupported hardware profile {other:?}; expected h200|a100|workstation|test"
        )),
    }
}

fn flight_cartridge_source<W: WorkerTransport + ?Sized>(
    worker: &W, request: &CartridgeRequestSpec,
) -> Result<portia_core::exo::lab_bridge::CaptureCartridgeSource, GymError> {
    use portia_core::exo::lab_bridge::CaptureCartridgeSource;
    use sha2::{Digest, Sha256};
    let source = worker.provenance();
    let invalid = |message| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
    let path = match request {
        CartridgeRequestSpec::ExplicitFile(path) => Some(std::fs::canonicalize(path)?),
        CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase =>
            source.cartridge_path.map(PathBuf::from),
    };
    let recorded = CaptureCartridgeSource::from_worker(path, source.cartridge_sha256, source.cartridge_mounted)
        .map_err(portia_exo::HarnessInternalError::CoreProtocol)?;
    match request {
        CartridgeRequestSpec::ExplicitFile(path) if hex::encode(Sha256::digest(std::fs::read(path)?)) != recorded.digest_marker() =>
            Err(invalid("worker cartridge differs from requested flight manifest").into()),
        CartridgeRequestSpec::UnpatchedBase if !matches!(recorded, CaptureCartridgeSource::Stock) =>
            Err(invalid("worker has a cartridge on a stock flight").into()),
        CartridgeRequestSpec::ExplicitFile(_) | CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase =>
            Ok(recorded),
    }
}
