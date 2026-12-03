use super::*;

async fn run_guest_test_cmd<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    cmd_str: &str,
) -> Result<bool, GymError> {
    let reply = sandbox
        .exec_active_guest_op(GuestOp::BashCommand(GuestBashRequest {
            cmd: cmd_str.to_string(),
            cwd: ".".to_string(),
            env: sandbox.active_wired_env(),
            timeout_ms: GUEST_TEST_CMD_TIMEOUT_MS,
            turn_index: 0,
            max_inline_lines: 32,
            preview_edge_lines: 16,
        }))
        .await?;
    Ok(matches!(
        reply,
        GuestOpReply::CommandDone(out) if out.exit_code == Some(0) && !out.timed_out
    ))
}

/// Receipt returned by `portia-lab flight deflate --at <selector|bisect> --k <4>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightDeflateReceipt {
    pub target_turn: GlobalStep,
    pub resolution: DeflateTurnResolution,
    pub bisected_hops: Option<usize>,
    pub mining: SiblingMiningReceipt,
    pub vault_anchors_parquet: PathBuf,
}

/// Run `O(log_2 M)` `jj` milestone bisect (when `selector == DeflateSelector::MilestoneBisect`) +
/// `Visit-41` QR-deflated sibling mining (`k` siblings, `stem_tokens = 32`, real `Visit41WhiteningSpec`)
/// inside the active guest workspace/container (`0` host `/app` shell!), and append
/// `(Sibling_Pass ⊥ Sibling_Fail)` `k_div` rows into `vault_dir` (`Phenomenon Vault`).
#[allow(clippy::too_many_arguments)]
pub async fn deflate_flight_at_turn_or_bisect<P, W>(
    state: &mut FlightSessionState,
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    selector: &DeflateSelector,
    k_siblings: usize,
    workspace_test_cmd: Option<&str>,
    vault_dir_override: Option<&Path>,
    phenomenon_tag: Option<&str>,
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Result<FlightDeflateReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let eff_test_cmd = workspace_test_cmd
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| state.target.test_cmd().map(str::to_owned));

    let (target_rec, resolution) = match selector {
        DeflateSelector::MilestoneBisect => {
            let Some(ref cmd_for_bisect) = eff_test_cmd else {
                return Err(GymError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bisect / local --verify requires --test-cmd <CMD>",
                )));
            };
            let milestones = extract_jj_milestones_from_turns(&state.turn_records);
            let res = if milestones.is_empty() {
                let last_step =
                    GlobalStep::new(state.turn_records.last().map_or(0, |r| r.global_step));
                DeflateTurnResolution::BisectedTailFallback {
                    step: last_step,
                    probes_executed: 0,
                }
            } else {
                let bisect_cmd = cmd_for_bisect.clone();
                let bisect_out = bisect_jj_milestones(sandbox, &milestones, async |sb, _node| {
                    run_guest_test_cmd(sb, &bisect_cmd).await
                })
                .await?;
                match bisect_out.first_failing_milestone {
                    Some(m) => DeflateTurnResolution::BisectedFirstFailure {
                        step: GlobalStep::new(m.global_step),
                        probes_executed: bisect_out.probes_executed,
                    },
                    None => DeflateTurnResolution::BisectedTailFallback {
                        step: GlobalStep::new(milestones.last().map_or(0, |m| m.global_step)),
                        probes_executed: bisect_out.probes_executed,
                    },
                }
            };
            let rec =
                resolve_flight_turn_selector(state, &FlightTurnSelector::GlobalStep(res.step()))?
                    .clone();
            (rec, res)
        }
        DeflateSelector::ExplicitTurn(turn_sel) => {
            let rec = resolve_flight_turn_selector(state, turn_sel)?.clone();
            let res = DeflateTurnResolution::ExplicitTurn {
                step: GlobalStep::new(rec.global_step),
            };
            (rec, res)
        }
    };
    ensure_root_turn_for_flight_action("deflate", &target_rec)?;

    let coordinate = state.pre_turn_coordinate(&target_rec);
    let target_op = coordinate.rewind_target(target_rec.turn_id)?;

    let target_step = GlobalStep::new(target_rec.global_step);
    let ckpt_opt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == target_step)
        .cloned();

    let pre_tree = truncate_context_tree_before_turn(&state.root_context_tree, target_rec.turn_id);
    let pre_state = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.clone())
        .unwrap_or_else(|| state.root_episode_with_tree(pre_tree.clone()));

    let tree_turn_extract =
        extract_single_turn_tokens_from_tree(&state.root_context_tree, target_rec.turn_id);
    let baseline_turn_spans = tree_turn_extract
        .as_ref()
        .map_or_else(Vec::new, |(spans, _)| pen_spans_to_replay_spans(spans));
    let baseline_tokens = ckpt_opt
        .as_ref()
        .map(|c| c.emitted_tokens.clone())
        .filter(|v| !v.is_empty())
        .or_else(|| tree_turn_extract.map(|(_, toks)| toks))
        .unwrap_or_default();

    let root_slot = state.root_kv_slot();
    worker.select_kv_slot(root_slot.as_str());
    let pre_snap = ckpt_opt
        .and_then(|c| c.pre_turn_snapshot_id)
        .unwrap_or_else(|| SnapshotId::new(format!("{root_slot}_pre_t{}", target_rec.turn_id.0)));
    let prefix_tokens = flatten_token_tape(&pre_state.context_tree).total_tokens;

    if vault_dir_override.is_none() && !state.turn_records.is_empty() {
        let _ = ensure_materialized_d1_bundle_for_flight(state)?;
    }
    let vault_dir = vault_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| state.bundle_dir());
    std::fs::create_dir_all(&vault_dir)?;

    let pre_epistemic = pre_state.epistemic.clone();
    let test_cmd_owned = eff_test_cmd;
    let mining = mine_visit41_siblings_at_turn(
        sandbox,
        worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &pre_state,
            turn_id: target_rec.turn_id,
            pre_turn_jj_op_id: target_op.as_str(),
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_tokens,
            baseline_turn_spans,
            k_siblings: k_siblings.max(1),
            base_seed: state.seed,
            discovery: SiblingDiscovery::Require(InklingDiscoveryArm::Deflated),
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness,
            deflation_vault_dir: Some(&vault_dir),
        },
        async |sb, _sib_idx, _ch, call_opt, _payload, outcome_opt| {
            if let Some(ref cmd_str) = test_cmd_owned {
                return run_guest_test_cmd(sb, cmd_str).await;
            }
            Ok(is_verified_nonempty_diff_sibling_outcome(
                &pre_epistemic,
                call_opt.as_ref(),
                outcome_opt.as_ref(),
            ))
        },
    )
    .await?;

    // B2: Resolve exact `parent_anchor_id` against `vault_dir` when appending to an existing vault
    // (`0` substituting `global_step` when `visit41_anchor_id` is absent!).
    let vault_read = portia_compiler::inkling::resolve_d1_bundle_read_paths(&vault_dir);
    let vault_has_existing_states = vault_read.states_safetensors.is_file()
        && std::fs::metadata(&vault_read.states_safetensors).is_ok_and(|m| m.len() > 0);
    let parent_aid = if vault_has_existing_states {
        let hydrated_parent = portia_compiler::inkling::load_hydrated_d1_bundle(&vault_dir)
            .ok()
            .and_then(|(anchors, _)| {
                let target_seq = target_rec.turn_id.0;
                anchors
                    .iter()
                    .rev()
                    .find(|a| {
                        a.run_id == state.flight_id
                            && a.actor_id == "root"
                            && a.turn_seq == target_seq
                            && a.trajectory_role == TrajectoryRole::PrimaryEpisode
                    })
                    .and_then(|a| i64::try_from(a.anchor_id.get()).ok())
            });
        hydrated_parent.or(target_rec.visit41_anchor_id)
    } else {
        None
    };

    let bundle_paths = append_mined_siblings_to_phenomenon_vault(
        &vault_dir,
        &state.flight_id,
        state.target.task_id(),
        state.arm,
        parent_aid,
        phenomenon_tag,
        &mining,
    )?;

    Ok(FlightDeflateReceipt {
        target_turn: target_step,
        resolution,
        bisected_hops: resolution.bisected_probes(),
        mining,
        vault_anchors_parquet: bundle_paths.anchors_parquet,
    })
}
