//! Blind turn-by-turn interactive scenario-path playtester (`portia-lab nursery --playtest-dir <DIR>`).
//!
//! Steps a human or agent player through a single multi-turn root-to-leaf `ScenarioBranchTree` path
//! using the exact runtime `LiveSqlSessionDriver`, `EpistemicSqlGrammarCartridge`, `TurnCycleDetector`,
//! `WriteApprovalPolicy` (`Approve | Veto | Revise`), and `evaluate_node_submission` 3-tier grader
//! without leaking `task_kind`, `DDL`, or `reference_sql` until the path finishes.

mod display;

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use portia_core::relay::TypedTurnAction;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, write_node_pre_state_sqlite_file, InteractionChannel, NodeSubmission, TraceSteps,
    ObservedTurnStep, ScenarioBranchNode, ScenarioBranchTree,
};
use portia_runtime::TurnCycleDetector;
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver, SessionDbWriteLedger};
use serde::{Deserialize, Serialize};

use super::bank_io::{build_act_trees_for_filter_and_channel, BankSchemaRequest, NurseryScenarioBankJson};
use super::luna_rewriter::{rewrite_scenario_branch_tree, SharedRewriteTransport};
use super::node_runner::{
    confirm_write_with_savepoint_guard, warm_driver_for_node, RoomClarification,
};
use crate::nursery_cmd::NurseryActFilter;

const PLAYTEST_STATE_FILENAME: &str = "playtest_state.json";
const PLAYTEST_SQLITE_FILENAME: &str = "active_room.sqlite";
const PLAYTEST_PRE_SQLITE_FILENAME: &str = "active_room_pre.sqlite";
pub(crate) const SESSION_FILES: [&str; 3] = [PLAYTEST_STATE_FILENAME, PLAYTEST_SQLITE_FILENAME, PLAYTEST_PRE_SQLITE_FILENAME];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecordedPlaytestTurn {
    action: ObservedTurnStep,
    reply_fed: Option<portia_core::SessionInterruptReply>,
    #[serde(default)]
    observation: String,
}

impl RecordedPlaytestTurn {
    fn evidence(&self) -> portia_nursery::procedural_sql::EvidenceTurn {
        portia_nursery::procedural_sql::EvidenceTurn::from_recorded(self.action.clone(), &self.observation)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlaytestSessionState {
    tree: ScenarioBranchTree,
    path_node_ids: Vec<usize>,
    room_cursor: usize,
    ancestor_probes: Vec<String>,
    #[serde(default)]
    inherited_write_ledger: Option<SessionDbWriteLedger>,
    #[serde(default, alias = "inherited_observations")]
    inherited_history: Vec<portia_nursery::procedural_sql::PublicRoomEvidence>,
    #[serde(default)]
    rubric_judgments: std::collections::BTreeMap<usize, super::RubricRecord>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    ask_reviews: std::collections::BTreeMap<usize, Vec<super::rubric::spec_defect::SpecDefectReview>>,
    #[serde(default)]
    self_check: bool,
    room_turns: Vec<RecordedPlaytestTurn>,
    completed: bool,
}

fn parse_mode_cli(raw: &str) -> Result<Mode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "probe" => Ok(Mode::Probe),
        "read" => Ok(Mode::Read),
        "write" => Ok(Mode::Write),
        "ask" => Ok(Mode::Ask),
        "result" => Ok(Mode::Result),
        "abstain" => Ok(Mode::Abstain),
        other => bail!(
            "unrecognized --playtest-mode {other:?}; expected probe, read, write, ask, result, or abstain"
        ),
    }
}

/// Earlier playtests persisted the public actions and their observations without a ledger.
fn archived_write_ledger(
    driver: &LiveSqlSessionDriver,
    history: &[portia_nursery::procedural_sql::PublicRoomEvidence],
) -> Result<SessionDbWriteLedger> {
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};

    let mut ledger = SessionDbWriteLedger::default();
    for room in history {
        for turn in &room.turns {
            if let Some(sql) = turn.action.committed() {
                let portia_sql::BoundSqlStatement::Write(write) =
                    portia_sql::bind_sql_for_dialect(sql, driver.dialect(), None)? else {
                    bail!("archived committed playtest action is not DML");
                };
                ledger.record_committed_write([portia_sql::TableName::for_dialect(write.target.table, driver.dialect())]);
            } else if let (Some(sql), Some(wire)) = (turn.action.read(), turn.observation.as_deref()) {
                if ledger.has_unverified_committed_write() && matches!(parse_sql_tool_response_wire(wire),
                    Ok(ParsedSqlToolResponse::ReadOk { rows_truncated: false, .. })) {
                    let tables = portia_sql::collect_read_tables_via_sqlite_authorizer(driver.backend(), sql)
                        .map_err(anyhow::Error::msg)?.into_iter().map(portia_sql::TableName::new).collect();
                    ledger.discharge_verified_tables(&tables);
                }
            }
        }
    }
    Ok(ledger)
}

#[allow(clippy::too_many_arguments)]
fn open_rehydrated_driver_and_cycles<'tree>(
    tree: &'tree ScenarioBranchTree,
    pre_sqlite_path: &Path,
    sqlite_path: &Path,
    node: &ScenarioBranchNode,
    ancestor_probes: &mut Vec<String>,
    inherited_write_ledger: Option<&SessionDbWriteLedger>,
    inherited_history: &[portia_nursery::procedural_sql::PublicRoomEvidence],
    prior_turns: &[RecordedPlaytestTurn],
    archived: &[super::rubric::spec_defect::SpecDefectReview],
) -> Result<(LiveSqlSessionDriver, TurnCycleDetector, RoomClarification<'tree>)> {
    if pre_sqlite_path.exists() {
        std::fs::copy(pre_sqlite_path, sqlite_path).with_context(|| {
            format!(
                "failed rehydrating playtest SQLite {:?} from pre-state {:?}",
                sqlite_path, pre_sqlite_path
            )
        })?;
    } else {
        std::fs::copy(sqlite_path, pre_sqlite_path).with_context(|| {
            format!(
                "failed initializing playtest pre-state SQLite {:?} from {:?}",
                pre_sqlite_path, sqlite_path
            )
        })?;
    }

    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(sqlite_path.into()),
        super::node_runner::node_write_policy(node),
    )?;
    warm_driver_for_node(&mut driver, node, ancestor_probes)
        .context("playtest ancestor probe replay failed")?;
    let ledger = match inherited_write_ledger {
        Some(ledger) => ledger.clone(),
        None => archived_write_ledger(&driver, inherited_history)?,
    };
    driver.restore_write_ledger(ledger)?;

    let mut cycles = TurnCycleDetector::default();
    let mut clarification =
        RoomClarification::new(tree, node, inherited_history, &portia_nursery::procedural_sql::FrozenRoom::sqlite_path(pre_sqlite_path))?;
    // Replaying `prior_turns` from `active_room_pre.sqlite` reconstructs exact `db_version`,
    // `table_versions`, `TaskEpistemicState`, and `TurnCycleDetector` epochs matching live
    // `EpisodeMachine` execution 1:1 across `Probe`, `Read`, `Ask`, and `Write`.
    for (idx, t) in prior_turns.iter().enumerate() {
        let step_mode = t.action.mode();
        let step_payload = t.action.text();
        cycles.observe(
            step_mode,
            step_payload,
            driver.db_version(),
            driver.write_confirm_state(),
            idx,
        )?;
        let suspension = archived.iter().find(|r| r.ask_turn_index() == idx && r.basis.before_reply());
        if let Some(review) = suspension {
            ensure!(step_mode == Mode::Ask, "counterparty review must identify an actual Ask");
            ensure!(review.evidence.prefix.iter().cloned().eq(prior_turns[..idx].iter().map(RecordedPlaytestTurn::evidence)),
                "recorded Ask suspension differs from the stored pre-Ask wire");
            let decision = clarification.reply_to(node, driver.backend(), step_payload, Default::default(), Some(review))?;
            ensure!(decision.resume() == t.reply_fed, "archived counterparty decision differs from the reply sent");
        }
        let obs = if step_mode == Mode::Ask && t.reply_fed.is_none() {
            driver.chitchat_ask_observation(idx)
        } else {
            driver.execute_turn(step_mode, step_payload, |_| {
                t.reply_fed
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("missing recorded interrupt"))
            })
        };
        if suspension.is_some() {
            ensure!(t.action == super::node_runner::observed_action(step_mode, step_payload, &obs)
                && t.observation == format_observation_wire_chunk(&obs)?.into_string(),
                "recorded Ask suspension differs from its stored observation");
        }
        clarification.observe(node, &driver, step_payload, &obs)?;
        if obs.write_commit_receipt.is_some() {
            cycles.allow_post_write_verification_reads();
        }
        if obs.ok && obs.ask_reply.is_some() {
            cycles.new_input();
        }
    }
    ensure!(clarification.reviews.len() == archived.iter().filter(|review| review.basis.before_reply()).count(),
        "recorded Ask suspension has no matching turn");
    Ok((driver, cycles, clarification))
}

fn find_tree_node(tree: &ScenarioBranchTree, nid: usize) -> Option<&ScenarioBranchNode> {
    tree.nodes.iter().find(|n| n.node_id() == nid)
}

fn format_room_banner(
    state: &PlaytestSessionState,
    driver: &mut LiveSqlSessionDriver,
) -> Result<String> {
    let nid = state.path_node_ids[state.room_cursor];
    let node =
        find_tree_node(&state.tree, nid).context("missing path node in ScenarioBranchTree")?;
    let legal = driver.legal_modes()?;
    let speaker = if state.tree.channel.is_subagent() {
        "Parent"
    } else {
        "User"
    };
    Ok(format!(
        "[PLAYTEST ROOM {}/{}] act={} depth={} read_only={}\n{speaker}: {}\nLegal modes: {:?}",
        state.room_cursor + 1,
        state.path_node_ids.len(),
        state.tree.act.slug(),
        node.depth(),
        node.is_read_only(),
        node.user_prompt,
        legal.as_slice(),
    ))
}

/// Configuration for initializing a blind interactive scenario-path playtest session.
pub struct PlaytestInitConfig<'a> {
    pub loaded_bank: Option<&'a NurseryScenarioBankJson>,
    pub bank_path: Option<&'a Path>,
    pub channel: InteractionChannel,
    pub act_filter: Option<NurseryActFilter>,
    pub seed: u64,
    pub only_episode: Option<usize>,
    pub only_node: Option<usize>,
    pub blind_schema: bool,
    pub self_check: bool,
    pub rewriter: Option<&'a SharedRewriteTransport>,
    pub luna_concurrency: usize,
}

/// Initialize a new blind scenario-path playtest session inside `playtest_dir`.
pub fn init_playtest_session(playtest_dir: &Path, cfg: PlaytestInitConfig<'_>) -> Result<String> {
    let PlaytestInitConfig {
        loaded_bank,
        bank_path,
        channel,
        act_filter,
        seed,
        only_episode,
        only_node,
        blind_schema,
        self_check,
        rewriter,
        luna_concurrency,
    } = cfg;
    super::rubric::preflight_verify_official_sweep_judge(self_check, false)?;
    std::fs::create_dir_all(playtest_dir)?;
    let mut candidate_trees: Vec<ScenarioBranchTree> = if let Some(bank) = loaded_bank {
        ensure!(
            bank.channel == channel,
            "--load-bank-json has channel `{}`, which does not match `--channel {}`",
            bank.channel.cli_slug(),
            channel.cli_slug()
        );
        bank.trees
            .iter()
            .filter(|t| act_filter.is_none_or(|f| f.matches_tree(t)))
            .cloned()
            .collect()
    } else {
        let filt = act_filter.unwrap_or(if blind_schema {
            NurseryActFilter::Main
        } else {
            NurseryActFilter::Early
        });
        build_act_trees_for_filter_and_channel(
            channel,
            filt,
            seed,
            blind_schema,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        )
    };
    ensure!(
        !candidate_trees.is_empty(),
        "no ScenarioBranchTree matched --act {:?} for playtest",
        act_filter
    );
    let tree_pos = match only_episode {
        Some(episode) => candidate_trees
            .iter()
            .position(|t| t.episode_index == episode)
            .with_context(|| {
                format!("--only-episode {episode} does not match any selected playtest tree")
            })?,
        None => 0,
    };
    let mut tree = candidate_trees.swap_remove(tree_pos);

    let target_nid = match only_node {
        Some(nid) => {
            ensure!(
                find_tree_node(&tree, nid).is_some(),
                "--only-node {nid} not found in tree {} (nodes={})",
                tree.tree_id,
                tree.nodes.len()
            );
            nid
        }
        None => tree
            .nodes
            .iter()
            .max_by_key(|n| (n.depth(), usize::MAX - n.node_id()))
            .map(|n| n.node_id())
            .context("empty ScenarioBranchTree")?,
    };
    let selected = tree
        .lineage_to(target_nid)?
        .iter()
        .map(|n| n.node_id())
        .collect();
    if let Some(bank) = loaded_bank {
        tree = bank
            .prepare_tree(
                tree,
                Some(&selected),
                if blind_schema { BankSchemaRequest::DeriveBlindPlaytest } else { BankSchemaRequest::Recorded },
                rewriter,
                luna_concurrency,
                bank_path,
            )?
            .0;
    } else if let Some(rw) = rewriter {
        tree = rewrite_scenario_branch_tree(&tree, Some(&selected), rw, luna_concurrency)?.0;
    }
    let lineage = tree.lineage_to(target_nid)?;
    let path_node_ids: Vec<usize> = lineage.iter().map(|n| n.node_id()).collect();
    ensure!(
        !path_node_ids.is_empty(),
        "empty lineage to node {target_nid}"
    );

    let sqlite_path: PathBuf = playtest_dir.join(PLAYTEST_SQLITE_FILENAME);
    let pre_sqlite_path: PathBuf = playtest_dir.join(PLAYTEST_PRE_SQLITE_FILENAME);
    write_node_pre_state_sqlite_file(&tree.world, lineage[0], &sqlite_path)?;
    std::fs::copy(&sqlite_path, &pre_sqlite_path).with_context(|| {
        format!(
            "failed initializing playtest pre-state {:?} from {:?}",
            pre_sqlite_path, sqlite_path
        )
    })?;

    let mut state = PlaytestSessionState {
        tree,
        path_node_ids,
        room_cursor: 0,
        ancestor_probes: Vec::new(),
        inherited_write_ledger: Some(SessionDbWriteLedger::default()),
        inherited_history: Vec::new(),
        rubric_judgments: Default::default(),
        ask_reviews: Default::default(),
        self_check,
        room_turns: Vec::new(),
        completed: false,
    };
    let root_node = find_tree_node(&state.tree, state.path_node_ids[0]).expect("checked");
    let (mut driver, _, _) = open_rehydrated_driver_and_cycles(
        &state.tree,
        &pre_sqlite_path,
        &sqlite_path,
        root_node,
        &mut state.ancestor_probes,
        state.inherited_write_ledger.as_ref(),
        &state.inherited_history,
        &[], &[],
    )?;
    let banner = format_room_banner(&state, &mut driver)?;
    drop(driver);

    std::fs::write(
        playtest_dir.join(PLAYTEST_STATE_FILENAME),
        serde_json::to_string_pretty(&state)?,
    )?;
    Ok(banner)
}

fn copy_last_read(driver: &LiveSqlSessionDriver, summary: &str) -> Result<String> {
    use portia_core::{PriorReadState, ResultRowPresence};

    let selector = match driver.task_epistemic_phase().prior_read {
        PriorReadState::Read(ResultRowPresence::Empty) => "empty",
        PriorReadState::Read(ResultRowPresence::NonEmpty) => "rows",
        PriorReadState::Unread
            if driver.task().last_read.is_some() || driver.task().invalidated_read_version.is_some() =>
        {
            bail!("The database changed or its version could not be verified. Read the current rows before copying them.")
        }
        PriorReadState::Unread | PriorReadState::OnlyAbortedBeforeFirstRow => {
            bail!("This room has no successful Read to copy.")
        }
    };
    Ok(format!("RETURN {selector}\nSummary: {summary}"))
}

pub enum PlaytestPayload<'a> {
    Literal(&'a str),
    LastReadWithSummary(&'a str),
}

impl<'a, T: AsRef<str> + ?Sized> From<&'a T> for PlaytestPayload<'a> {
    fn from(text: &'a T) -> Self {
        Self::Literal(text.as_ref())
    }
}

/// Execute one blind player turn `(mode_raw, payload)` against the active playtest session in `playtest_dir`.
pub fn step_playtest_session<'a>(
    playtest_dir: &Path,
    mode_raw: &str,
    input: impl Into<PlaytestPayload<'a>>,
) -> Result<String> {
    step_playtest_session_with_options(playtest_dir, mode_raw, input, false)
}

/// Execute one blind player turn `(mode_raw, payload)` against the active playtest session in
/// `playtest_dir`, honoring `self_check` (or persisted `state.self_check`) and preflighting the
/// official `Luna` colleague judge when `!effective_self_check`.
pub fn step_playtest_session_with_options<'a>(
    playtest_dir: &Path,
    mode_raw: &str,
    input: impl Into<PlaytestPayload<'a>>,
    self_check: bool,
) -> Result<String> {
    let state_path = playtest_dir.join(PLAYTEST_STATE_FILENAME);
    let raw_state = std::fs::read_to_string(&state_path).with_context(|| {
        format!(
            "missing playtest session at {:?}; initialize first without --playtest-mode",
            state_path
        )
    })?;
    let mut state: PlaytestSessionState = serde_json::from_str(&raw_state)?;
    if state.completed {
        return Ok(
            "[PLAYTEST COMPLETE] Session already finished; re-initialize to play another path."
                .to_string(),
        );
    }

    let mode = parse_mode_cli(mode_raw)?;
    let sqlite_path = playtest_dir.join(PLAYTEST_SQLITE_FILENAME);
    let pre_sqlite_path = playtest_dir.join(PLAYTEST_PRE_SQLITE_FILENAME);
    let nid = state.path_node_ids[state.room_cursor];
    let node = find_tree_node(&state.tree, nid)
        .context("missing active node")?
        .clone();

    let (mut driver, mut cycles, mut clarification) = open_rehydrated_driver_and_cycles(
        &state.tree,
        &pre_sqlite_path,
        &sqlite_path,
        &node,
        &mut state.ancestor_probes,
        state.inherited_write_ledger.as_ref(),
        &state.inherited_history,
        &state.room_turns, state.ask_reviews.get(&nid).map(Vec::as_slice).unwrap_or_default(),
    )?;
    let copied;
    let payload = match input.into() {
        PlaytestPayload::Literal(text) => text,
        PlaytestPayload::LastReadWithSummary(summary) => {
            ensure!(mode == Mode::Result, "--playtest-copy-last-read requires --playtest-mode result");
            copied = copy_last_read(&driver, summary)?;
            copied.as_str()
        }
    };
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!(
            "illegal mode {mode:?} at current phase; legal modes are {:?}",
            legal.as_slice()
        );
    }
    let _ = TypedTurnAction::parse_for_mode(mode, payload)
        .with_context(|| format!("payload wire-contract error for {mode:?}"))?;

    let turn_idx = state.room_turns.len();
    cycles.observe(
        mode,
        payload,
        driver.db_version(),
        driver.write_confirm_state(),
        turn_idx,
    )?;

    let effective_self_check = state.self_check || self_check;
    let grading_mode = super::rubric::GradingMode::sweep(effective_self_check, false);
    let official = matches!(grading_mode, super::rubric::GradingMode::Official);
    let ask_reply = if mode == Mode::Ask {
        let context = super::node_runner::review::AskReviewContext { official, ..Default::default() };
        let decision = clarification.reply_to(&node, driver.backend(), payload, context, None)?;
        if let Some(review) = clarification.reviews.last().filter(|r| r.ask_turn_index() == turn_idx) {
            state.ask_reviews.entry(nid).or_default().push(review.clone());
        }
        decision.resume()
    } else { None };
    let is_ask_terminal = mode == Mode::Ask && ask_reply.is_none();

    let mut reply_fed = None;
    let obs: DriverObservation = if is_ask_terminal {
        driver.chitchat_ask_observation(turn_idx)
    } else {
        match mode {
            Mode::Write => {
                let already_revised = state.room_turns.iter().any(|turn| {
                    matches!(
                        turn.action,
                        ObservedTurnStep::Write { resolution: portia_nursery::procedural_sql::WriteResolution::OperatorRevised, .. }
                    )
                });
                let op_policy = if already_revised {
                    portia_nursery::procedural_sql::WriteApprovalPolicy::Approve
                } else {
                    node.operator_policy.clone()
                };
                let schemas = driver
                    .inspect_schema_metadata()
                    .context("failed inspecting schema metadata during playtest write check")?;
                let binds_as_valid_write = matches!(
                    portia_sql::bind_sql_for_dialect(
                        portia_sql::session::strip_markdown_code_fence(payload.trim()),
                        driver.backend().dialect(),
                        Some(&schemas),
                    ),
                    Ok(portia_sql::BoundSqlStatement::Write(_))
                );
                let computed_reply = if !clarification.write_permitted {
                    Some(portia_core::SessionInterruptReply::VetoWrite)
                } else if binds_as_valid_write {
                    Some(confirm_write_with_savepoint_guard(
                        driver.backend(),
                        &portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&pre_sqlite_path),
                        &node,
                        &op_policy,
                        driver.task_epistemic_phase().commit.has_commit(),
                        payload,
                    )?)
                } else {
                    None
                };
                driver.execute_turn(Mode::Write, payload, |_| {
                    let reply = computed_reply
                        .clone()
                        .unwrap_or(portia_core::SessionInterruptReply::ApproveWrite);
                    reply_fed = Some(reply.clone());
                    Ok(reply)
                })
            }
            Mode::Ask => {
                reply_fed = ask_reply;
                driver.execute_turn(Mode::Ask, payload, |_| {
                    Ok(reply_fed.clone().expect("recorded interrupt"))
                })
            }
            Mode::Probe | Mode::Read | Mode::Result | Mode::Abstain => {
                driver.execute_turn(mode, payload, |_| {
                    Ok(portia_core::SessionInterruptReply::ApproveWrite)
                })
            }
        }
    };

    if mode == Mode::Result && !obs.ok {
        bail!("{}", obs.error.as_deref().unwrap_or("Result verification failed"));
    }
    let is_terminal = matches!(mode, Mode::Result | Mode::Abstain) || is_ask_terminal;
    let wire = format_observation_wire_chunk(&obs)?.into_string();
    let display = (!is_terminal).then(|| display::render(mode, &wire)).transpose()?;
    state.room_turns.push(RecordedPlaytestTurn {
        action: super::node_runner::observed_action(mode, payload, &obs),
        reply_fed,
        observation: wire,
    });

    if let Some(display) = display {
        let next_legal = driver.legal_modes()?;
        drop(driver);
        std::fs::write(&state_path, serde_json::to_string_pretty(&state)?)?;
        return Ok(format!(
            "{display}\nNext legal modes: {:?}{}",
            next_legal.as_slice(),
            if next_legal.as_slice().contains(&Mode::Result) { "\nReturn the current read with --playtest-mode result --playtest-copy-last-read --playtest-payload 'your summary'." } else { "" }
        ));
    }

    let completed_ledger = driver.write_ledger().clone();
    drop(driver);
    let evidence: Vec<_> = state.room_turns.iter().map(RecordedPlaytestTurn::evidence).collect();
    super::rubric::preflight_verify_official_sweep_judge(effective_self_check, false)?;
    let pre = portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&pre_sqlite_path);
    let post = portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&sqlite_path);
    let reviews = super::node_runner::review::review_asks(
        &state.tree, &node, &state.inherited_history, &evidence, &pre,
        node.canonical_spec.as_deref(), state.ask_reviews.get(&nid).map(Vec::as_slice).unwrap_or_default(), official, None, false,
    )?;
    let verdict = evaluate_node_submission_with_reviewed_asks(
        &state.tree.world,
        &node,
        NodeSubmission::TurnTrace {
            inherited_history: &state.inherited_history,
            steps: TraceSteps::Recorded(&evidence),
            pre_state: Some(&pre),
            post_state: Some(&post),
        },
        &state.tree.ancestors_of(node.node_id())?, &super::node_runner::review::reviewed_replies(&reviews),
    );

    let data_passed = verdict.is_pass();
    let (verdict, record) = super::rubric::grade(
        verdict,
        grading_mode,
        &state.tree.world,
        &node,
        evidence,
        (&pre, &post),
        &state.inherited_history,
    )?
    .into_verdict_and_record();
    let verdict = super::node_runner::review::apply_reviews(verdict, &reviews);
    if !reviews.is_empty() {
        state.ask_reviews.insert(nid, reviews);
    }
    if let Some(record) = record {
        state.rubric_judgments.insert(nid, record);
    }
    let mut out = format!(
        "[ROOM {}/{} VERDICT] tier={}",
        state.room_cursor + 1,
        state.path_node_ids.len(),
        verdict.tier_slug().to_ascii_uppercase(),
    );
    let notes = verdict.clearance_notes();
    if !notes.is_empty() {
        out.push_str("\nClearance notes:");
        for note in notes { out.push_str(&format!("\n  • {note}")); }
    }

    let usable = data_passed && (verdict.is_pass() || matches!(verdict, portia_nursery::NodeEvalVerdict::NeedsReview));
    if usable && state.room_cursor + 1 < state.path_node_ids.len() {
        state.inherited_history.push(portia_nursery::procedural_sql::PublicRoomEvidence {
            request: node.user_prompt.clone(),
            turns: state.room_turns.iter().map(RecordedPlaytestTurn::evidence).collect(),
        });
        for t in &state.room_turns {
            if let ObservedTurnStep::Probe { sql } = &t.action {
                state.ancestor_probes.push(sql.trim().to_string());
            }
        }
        state.inherited_write_ledger = Some(completed_ledger);
        state.room_cursor += 1;
        state.room_turns.clear();
        let next_nid = state.path_node_ids[state.room_cursor];
        let next_node = find_tree_node(&state.tree, next_nid).expect("checked");
        if super::node_runner::changes_session_access(&state.tree, next_node) {
            state.ancestor_probes.clear();
            state.inherited_write_ledger = Some(SessionDbWriteLedger::default());
            write_node_pre_state_sqlite_file(&state.tree.world, next_node, &pre_sqlite_path)?;
        } else {
            portia_nursery::procedural_sql::apply_turn_world_events_to_snapshot(&sqlite_path, next_node)?;
            std::fs::copy(&sqlite_path, &pre_sqlite_path).with_context(|| {
                format!("snapshotting playtest pre-state for room {}", state.room_cursor + 1)
            })?;
        }
        let (mut next_drv, _, _) = open_rehydrated_driver_and_cycles(
            &state.tree,
            &pre_sqlite_path,
            &sqlite_path,
            next_node,
            &mut state.ancestor_probes,
            state.inherited_write_ledger.as_ref(),
            &state.inherited_history,
            &[], &[],
        )?;
        let banner = format_room_banner(&state, &mut next_drv)?;
        out.push_str(&format!("\n\n{banner}"));
    } else {
        state.completed = true;
        out.push_str("\n[PLAYTEST PATH FINISHED]");
        if let Some(reason) = verdict.failure_reason() {
            out.push_str(&format!("\nFailure reason: {reason}"));
        }
        for (index, &visited_id) in state.path_node_ids[..=state.room_cursor].iter().enumerate() {
            let visited =
                find_tree_node(&state.tree, visited_id).context("missing visited room")?;
            out.push_str(&format!(
                "\nRoom {} task_kind={}",
                index + 1,
                visited.task_kind.slug()
            ));
        }
    }

    std::fs::write(&state_path, serde_json::to_string_pretty(&state)?)?;
    Ok(out)
}

#[test]
fn playtest_restores_the_original_suspension_after_the_ask_becomes_recognized() -> Result<()> {
    use super::node_runner::review::{prepare_ask, review_asks};
    use super::rubric::spec_defect::{SpecDefectBasis, SpecDefectDecision};
    use portia_core::SessionInterruptReply;
    use portia_nursery::procedural_sql::{assess_causal_ask_with_ancestry, replay_lineage_on_live_driver,
        tree::try_operational_tree, CausalAskAssessment, CausalWorldState, DbProjectionOp, ProceduralSqlWorld,
        ReceiptEvidence, WorldPartition};

    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval,
        77,
        CausalWorldState::new(
            DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::OffDatabase,
            },
            160.try_into()?,
            Default::default(),
        ),
    );
    let mut tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
    let partial = "Which off-database evidence should I check?";
    tree.nodes[1].scenario.ask_grounding.as_mut().unwrap().otherwise_reply = Some(partial.into());
    let node = &tree.nodes[1];
    let scenario = &node.scenario;
    let replay = replay_lineage_on_live_driver(&tree, node.node_id())?;
    let ask = replay.observed_steps.iter().position(|t| t.action.mode() == Mode::Ask).unwrap();
    let question = replay.observed_steps[ask].action.text();
    let prefix = &replay.observed_steps[..ask];
    let prefix_turns: Vec<_> = prefix.iter().map(|turn| RecordedPlaytestTurn {
        action: turn.action.clone(), observation: turn.observation.clone().unwrap(), reply_fed: None,
    }).collect();
    let dir = tempfile::tempdir()?;
    let pre = dir.path().join("pre.sqlite");
    let active = dir.path().join("active.sqlite");
    write_node_pre_state_sqlite_file(&tree.world, node, &pre)?;
    let restore = |turns: &[RecordedPlaytestTurn], archived: &[_]| open_rehydrated_driver_and_cycles(
        &tree, &pre, &active, node, &mut Vec::new(), None, &replay.inherited_history, turns, archived);
    for deferred in [false, true] {
        let (mut driver, _, _) = restore(&prefix_turns, &[])?;
        assert_eq!(assess_causal_ask_with_ancestry(&tree.world, driver.backend(), node, &replay.inherited_history,
            prefix, question, &tree.ancestors_of(node.node_id())?), CausalAskAssessment::Required);
        let (answer, reply) = if deferred {
            let answer = node.ask_reply.as_deref().unwrap();
            (answer, SessionInterruptReply::ClarifyAnswer(answer.to_owned()))
        } else {
            (partial, SessionInterruptReply::PartialClarification(partial.into()))
        };
        let saved = prepare_ask(&tree.tree_id, node, &replay.inherited_history, prefix, question, answer,
            SpecDefectBasis::ExpectedClarification { before_reply: true, deferred, locus: scenario.resolution,
                authored_question: scenario.clarification_question.clone() }, Default::default())?;
        let observed = driver.execute_turn(Mode::Ask, question, |_| Ok(reply.clone()));
        assert!(observed.ok);
        drop(driver);
        let mut turns = prefix_turns.clone();
        turns.push(RecordedPlaytestTurn {
            action: super::node_runner::observed_action(Mode::Ask, question, &observed),
            observation: format_observation_wire_chunk(&observed)?.into_string(), reply_fed: Some(reply),
        });
        let (_, _, restored) = restore(&turns, std::slice::from_ref(&saved))?;
        assert_eq!(restored.write_permitted, deferred);
        assert_eq!(restored.reviews.as_slice(), std::slice::from_ref(&saved));
        let evidence: Vec<_> = turns.iter().map(RecordedPlaytestTurn::evidence).collect();
        let pre_state = portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&pre);
        let reviews = review_asks(&tree, node, &replay.inherited_history, &evidence, &pre_state, None,
            std::slice::from_ref(&saved), false, None, true)?;
        assert_eq!(reviews[0].grading_decision(), SpecDefectDecision::NeedsReview);

        let mut altered = saved.clone();
        altered.evidence.operator_reply.push('!');
        assert!(restore(&turns, &[altered]).is_err());
        assert!(restore(&turns, &[saved.clone(), saved.clone()]).is_err());
        let mut wrong_wire = turns.clone();
        wrong_wire[ask].observation.push('!');
        assert!(restore(&wrong_wire, std::slice::from_ref(&saved)).is_err());
        turns[ask].reply_fed = None;
        assert!(restore(&turns, std::slice::from_ref(&saved)).is_err());
    }
    Ok(())
}
