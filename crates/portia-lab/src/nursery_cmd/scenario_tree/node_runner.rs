//! Per-node `.sqlite` snapshot isolation, warm `EpisodeWireSpan` KV replay, live `EpisodeMachine`
//! vs. `--self-check` CPU reference execution, and shadow-SQLite grading.

use super::forensics::{
    build_abort_diagnostic, compute_expected_vs_actual_diff, extract_reference_sql,
    format_replay_command, AncestorWaveSummary, ForensicFailurePacket, ForensicTurnRecord,
    InFlightTurnTracker, MidTurnAbortDiagnostic,
};
use super::{
    CompactNodeTranscriptTurn, LineageContinuity, ProceduralTreeRunConfig, ScenarioNodeReceipt,
};
use anyhow::{bail, Context, Result};
use portia_core::relay::{BankResolutionPolicy, RelayStreamEvent, TypedTurnAction};
use portia_core::{KvPrefillDisposition, Mode};
use portia_nursery::procedural_sql::{
    evaluate_node_submission, execute_sqlite_statement, write_node_pre_state_sqlite_file,
    AskResolution, CandidateCluster, ClearanceCode, EvidenceTurn, NodeEvalVerdict, NodeOracleSpec,
    NodeSubmission, ObservedTurnStep, OracleFailure, ProceduralSqlWorld, PromptContract,
    PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree, ScenarioLanguage,
    ScenarioOutcomeStatus, SqlPromptLexemeScanner, StepDriverEffect, StepHarvestRole,
    TypedDbSnapshot, WriteApprovalPolicy, DEFAULT_DRIVER_MAX_WRITE_ROWS,
};
use portia_runtime::{
    emit_replay_spans_for_episode, replay_wire_spans_into_worker, AskChitchatPolicy, AskWidgetKind,
    CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeStreamEvent, EpisodeWireSpan,
    EpisodeYield, SessionEvent, SessionResetPolicy, StdioQwenWorkerClient, WorkerTransport,
};
use portia_sql::session::{
    wire_visible_read_rows, AskUserReply, DriverObservation, LiveSqlSessionDriver,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Inherited state passed from a parent node to each of its child branch nodes.
#[derive(Debug, Clone)]
pub(in crate::nursery_cmd) struct NodeParentFrontier {
    pub(in crate::nursery_cmd) sqlite_path: Option<PathBuf>,
    pub(in crate::nursery_cmd) lineage: LineageContinuity,
    pub(in crate::nursery_cmd) wire_history: Vec<EpisodeWireSpan>,
    pub(in crate::nursery_cmd) ancestor_probes: Vec<String>,
    inherited_history: Vec<PublicRoomEvidence>,
    pub(in crate::nursery_cmd) ancestor_waves: Vec<AncestorWaveSummary>,
}

impl NodeParentFrontier {
    pub(in crate::nursery_cmd) fn root() -> Self {
        Self {
            sqlite_path: None,
            lineage: LineageContinuity::Unbroken,
            wire_history: Vec::new(),
            ancestor_probes: Vec::new(),
            ancestor_waves: Vec::new(),
            inherited_history: Vec::new(),
        }
    }
}

pub(in crate::nursery_cmd) struct ExecutedNodeOutcome {
    pub(in crate::nursery_cmd) receipt: ScenarioNodeReceipt,
    pub(in crate::nursery_cmd) failure_packet: Option<ForensicFailurePacket>,
    pub(in crate::nursery_cmd) next_frontier: NodeParentFrontier,
}

fn effective_node_turn_budget(configured_max_turns: usize, table_count: usize) -> usize {
    configured_max_turns.max(1).max(table_count + 12)
}

pub(super) fn observed_action(mode:Mode, payload:&str, obs:&DriverObservation)->ObservedTurnStep {
    use portia_nursery::procedural_sql::{WriteResolution,AskResolution};
    if !obs.ok {return ObservedTurnStep::rejected(mode,payload)}
    match (mode,&obs.ask_reply) {
        (Mode::Write,Some(AskUserReply::WriteVetoed))=>ObservedTurnStep::Write{sql:payload.into(),resolution:WriteResolution::OperatorVetoed},
        (Mode::Write,Some(AskUserReply::WriteRevised{..}))=>ObservedTurnStep::Write{sql:payload.into(),resolution:WriteResolution::OperatorRevised},
        (Mode::Ask,Some(AskUserReply::PrematureNudge{..}))=>ObservedTurnStep::Ask{question:payload.into(),resolution:AskResolution::PrematureNudgeDelivered},
        (Mode::Ask,Some(AskUserReply::Clarification{..}))=>ObservedTurnStep::Ask{question:payload.into(),resolution:AskResolution::OperatorClarified},
        (Mode::Ask,Some(AskUserReply::YieldedToUser))=>ObservedTurnStep::Ask{question:payload.into(),resolution:AskResolution::YieldedToUser},
        _=>ObservedTurnStep::accepted(mode,payload),
    }
}

fn derive_observed_status(
    steps: &[ObservedTurnStep],
    aborted: bool,
    awaiting_clarification: bool,
) -> ScenarioOutcomeStatus {
    if aborted {
        return ScenarioOutcomeStatus::Failed;
    }
    if awaiting_clarification {
        return ScenarioOutcomeStatus::AwaitingClarification;
    }
    let Some(last) = steps.last() else {
        return ScenarioOutcomeStatus::Failed;
    };
    if !last.succeeded() {
        return ScenarioOutcomeStatus::Failed;
    }
    match last.mode() {
        Mode::Result => ScenarioOutcomeStatus::Completed,
        Mode::Abstain => ScenarioOutcomeStatus::Abstained,
        Mode::Ask => ScenarioOutcomeStatus::AwaitingClarification,
        Mode::Probe | Mode::Read | Mode::Write => ScenarioOutcomeStatus::Failed,
    }
}

pub(in crate::nursery_cmd) const fn localized_premature_ask_nudge(lang: ScenarioLanguage) -> &'static str {
    match lang {
        ScenarioLanguage::English => "Could you check which records match the request first?",
        ScenarioLanguage::Chinese => "请先查询符合请求的记录，然后再向我确认。",
        ScenarioLanguage::Spanish => {
            "¿Podrías revisar primero qué registros coinciden con la solicitud?"
        }
        ScenarioLanguage::Japanese => {
            "まずリクエストに一致するレコードを確認してもらえますか？"
        }
        ScenarioLanguage::Russian => {
            "Не могли бы вы сначала проверить, какие записи соответствуют запросу?"
        }
        ScenarioLanguage::German => {
            "Könnten Sie bitte zuerst prüfen, welche Datensätze auf die Anfrage zutreffen?"
        }
        ScenarioLanguage::French => {
            "Peux-tu d'abord vérifier quels enregistrements correspondent à la demande ?"
        }
        ScenarioLanguage::Indonesian => {
            "Bisakah Anda memeriksa terlebih dahulu catatan mana yang cocok dengan permintaan?"
        }
    }
}

pub(in crate::nursery_cmd) const fn localized_fallback_clarify_answer(lang: ScenarioLanguage) -> &'static str {
    match lang {
        ScenarioLanguage::English => "Please proceed using the criteria in the request.",
        ScenarioLanguage::Chinese => "请直接按照请求中的条件继续处理。",
        ScenarioLanguage::Spanish => {
            "Por favor continúa usando los criterios indicados en la solicitud."
        }
        ScenarioLanguage::Japanese => "リクエストに記載された条件のまま進めてください。",
        ScenarioLanguage::Russian => {
            "Пожалуйста, продолжайте по критериям, указанным в запросе."
        }
        ScenarioLanguage::German => {
            "Bitte fahren Sie anhand der Kriterien aus der Anfrage fort."
        }
        ScenarioLanguage::French => {
            "Merci de poursuivre selon les critères indiqués dans la demande."
        }
        ScenarioLanguage::Indonesian => {
            "Silakan lanjutkan menggunakan kriteria yang ada di permintaan."
        }
    }
}

pub(super) fn render_colleague_interrupt_answer(
    lang: ScenarioLanguage,
    preferred_value: &str,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Please update the record for `{preferred_value}`.")
        }
        ScenarioLanguage::Chinese => format!("请更新属于 `{preferred_value}` 的那条记录。"),
        ScenarioLanguage::Spanish => {
            format!("Por favor actualiza el registro correspondiente a `{preferred_value}`.")
        }
        ScenarioLanguage::Japanese => {
            format!("`{preferred_value}` のレコードを更新してください。")
        }
        ScenarioLanguage::Russian => {
            format!("Пожалуйста, обновите запись для `{preferred_value}`.")
        }
        ScenarioLanguage::German => {
            format!("Bitte aktualisieren Sie den Datensatz für `{preferred_value}`.")
        }
        ScenarioLanguage::French => {
            format!("Merci de mettre à jour l'enregistrement correspondant à `{preferred_value}`.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Silakan perbarui catatan untuk `{preferred_value}`.")
        }
    }
}

/// Resolve the localized mid-room clarification answer for `node`, naming `colleague_interrupt.preferred_value`
/// (with zero hidden PK leakage) when `colleague_interrupt` is present.
pub(in crate::nursery_cmd) fn expected_colleague_clarify_answer(node: &ScenarioBranchNode) -> String {
    if let Some(ref interrupt) = node.colleague_interrupt {
        if let Some(ref existing) = node.ask_reply {
            let mentions_pref = existing
                .to_lowercase()
                .contains(&interrupt.preferred_value.to_lowercase());
            let forbidden_only = PromptContract {
                required_identifiers: Vec::new(),
                required_literals: Vec::new(),
                forbidden_literals: node.prompt_contract.forbidden_literals.clone(),
                target_cardinality: node.prompt_contract.target_cardinality,
            };
            if mentions_pref
                && SqlPromptLexemeScanner::verify_prompt_contract(&forbidden_only, existing)
                    .is_ok()
            {
                return existing.clone();
            }
        }
        return render_colleague_interrupt_answer(node.language(), &interrupt.preferred_value);
    }
    node.ask_reply
        .clone()
        .unwrap_or_else(|| localized_fallback_clarify_answer(node.language()).to_owned())
}

/// Check `ask_question` against `node.colleague_interrupt.candidate_distinguishers`:
/// - Resolved without naming all candidate distinguishers -> `Cleared(UndistinguishedCandidates)`
/// - Unresolved (`YieldedToUser`) without naming all candidate distinguishers -> `Failed(VacuousClarificationAsk)`
pub(in crate::nursery_cmd) fn apply_colleague_interrupt_ask_distinguisher_check(
    node: &ScenarioBranchNode,
    steps: &[ObservedTurnStep],
    verdict: NodeEvalVerdict,
) -> NodeEvalVerdict {
    let Some(ref spec) = node.colleague_interrupt else {
        return verdict;
    };
    if spec.candidate_distinguishers.is_empty() {
        return verdict;
    }
    let distinguishes_all = |q: &str| -> bool {
        let disp = portia_sql::format_ask_payload_for_display(q).to_lowercase();
        spec.candidate_distinguishers
            .iter()
            .all(|d| disp.contains(&d.to_lowercase()))
    };

    let mut saw_resolved_ask = false;
    let mut any_resolved_distinguished = false;
    let mut saw_unresolved_undistinguished = false;

    for step in steps {
        if let ObservedTurnStep::Ask {
            question,
            resolution,
        } = step
        {
            match resolution {
                AskResolution::OperatorClarified => {
                    saw_resolved_ask = true;
                    if distinguishes_all(question) {
                        any_resolved_distinguished = true;
                    }
                }
                AskResolution::YieldedToUser => {
                    if !distinguishes_all(question) {
                        saw_unresolved_undistinguished = true;
                    }
                }
                AskResolution::PrematureNudgeDelivered => {}
            }
        }
    }

    if saw_unresolved_undistinguished {
        return NodeEvalVerdict::Failed {
            failure: OracleFailure::VacuousClarificationAsk,
        };
    }
    if saw_resolved_ask && !any_resolved_distinguished && verdict.is_pass() {
        return match verdict {
            NodeEvalVerdict::Perfect => {
                let mut codes = std::collections::BTreeSet::new();
                codes.insert(ClearanceCode::UndistinguishedCandidates);
                NodeEvalVerdict::Cleared { codes }
            }
            NodeEvalVerdict::Cleared { mut codes } => {
                codes.insert(ClearanceCode::UndistinguishedCandidates);
                NodeEvalVerdict::Cleared { codes }
            }
            other => other,
        };
    }
    verdict
}

fn proposed_write_targets_expected_table_and_rows(
    db: &portia_sql::SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    expected: &TypedDbSnapshot,
    proposed: &TypedDbSnapshot,
) -> bool {
    let expected_delta = before.diff(expected);
    let proposed_delta = before.diff(proposed);
    if proposed_delta.is_empty() || expected_delta.tables.len() != proposed_delta.tables.len() {
        return false;
    }
    for (wanted, got) in expected_delta.tables.iter().zip(&proposed_delta.tables) {
        if wanted.table_name != got.table_name
            || wanted.removed_rows.len() != got.removed_rows.len()
            || wanted.added_rows.len() != got.added_rows.len()
        {
            return false;
        }
        let Some(table_rel) = expected
            .tables
            .get(&wanted.table_name)
            .or_else(|| before.tables.get(&wanted.table_name))
        else {
            return false;
        };
        let pk_idxs: Vec<usize> = db
            .discover_table_schema(&wanted.table_name)
            .ok()
            .map(|schema| {
                schema
                    .columns
                    .iter()
                    .filter(|c| c.is_primary_key())
                    .filter_map(|pk| {
                        table_rel
                            .columns
                            .iter()
                            .position(|c| c.eq_ignore_ascii_case(&pk.name))
                    })
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![0]);

        let project_pks = |rows: &[Vec<portia_core::SqlScalar>]| -> Vec<Vec<portia_core::SqlScalar>> {
            let mut keys: Vec<Vec<portia_core::SqlScalar>> = rows
                .iter()
                .map(|r| pk_idxs.iter().filter_map(|&i| r.get(i).cloned()).collect())
                .collect();
            keys.sort();
            keys
        };
        if project_pks(&wanted.removed_rows) != project_pks(&got.removed_rows)
            || project_pks(&wanted.added_rows) != project_pks(&got.added_rows)
        {
            return false;
        }
    }
    true
}

/// Shadow `SAVEPOINT` dry-run check for `WriteApprovalPolicy::Revise`:
/// verifies on an isolated SQLite `SAVEPOINT` that `proposed_sql` mutates the exact expected
/// target table and rows (`initial_write_sql`), returning `VetoWrite` (`DENY`) if the proposed
/// write targets the wrong table, wrong rows (`WHERE 1=1`), or `0` rows.
pub(in crate::nursery_cmd) fn confirm_write_with_savepoint_guard(
    conn: &portia_sql::SqlxMultiDbBackend,
    node: &ScenarioBranchNode,
    operator: &mut WriteApprovalPolicy,
    proposed_sql: &str,
) -> portia_core::SessionInterruptReply {
    if !matches!(operator, WriteApprovalPolicy::Revise { .. }) {
        return operator.confirm();
    }
    let NodeOracleSpec::CommitWrite {
        initial_write_sql, ..
    } = &node.oracle
    else {
        return operator.confirm();
    };

    let check = (|| -> Result<bool> {
        let before = TypedDbSnapshot::capture(conn)?;
        execute_sqlite_statement(conn, "SAVEPOINT portia_revise_expected;")?;
        let exp_exec = execute_sqlite_statement(conn, initial_write_sql);
        let expected_after_res = exp_exec.and_then(|_| TypedDbSnapshot::capture(conn));
        let _ = execute_sqlite_statement(
            conn,
            "ROLLBACK TO SAVEPOINT portia_revise_expected;",
        );
        let _ = execute_sqlite_statement(conn, "RELEASE SAVEPOINT portia_revise_expected;");
        let expected_after = expected_after_res?;

        execute_sqlite_statement(conn, "SAVEPOINT portia_revise_proposed;")?;
        let clean_proposed = portia_sql::session::strip_markdown_code_fence(proposed_sql.trim());
        let exec_res = execute_sqlite_statement(conn, clean_proposed);
        if exec_res.is_err() {
            let _ = execute_sqlite_statement(
                conn,
                "ROLLBACK TO SAVEPOINT portia_revise_proposed;",
            );
            let _ = execute_sqlite_statement(conn, "RELEASE SAVEPOINT portia_revise_proposed;");
            return Ok(false);
        }
        let proposed_after_res = TypedDbSnapshot::capture(conn);
        let _ = execute_sqlite_statement(
            conn,
            "ROLLBACK TO SAVEPOINT portia_revise_proposed;",
        );
        let _ = execute_sqlite_statement(conn, "RELEASE SAVEPOINT portia_revise_proposed;");
        let proposed_after = proposed_after_res?;

        Ok(proposed_write_targets_expected_table_and_rows(
            conn,
            &before,
            &expected_after,
            &proposed_after,
        ))
    })();

    match check {
        Ok(true) => operator.confirm(),
        Ok(false) | Err(_) => portia_core::SessionInterruptReply::VetoWrite,
    }
}

/// Evidence belongs to the current room. Only visible read results can unlock a cluster reply.
pub(super) struct RoomClarification {
    candidates: CandidateCluster,
}

pub(super) enum ClarifyDecision {
    YieldTerminalAsk,
    NudgePrematureAsk(&'static str),
    DeliverOperatorAnswer(String),
}
impl ClarifyDecision {
    pub(super) fn resume(self) -> Option<portia_core::SessionInterruptReply> {
        match self {
            Self::YieldTerminalAsk => None,
            Self::NudgePrematureAsk(text) => {
                Some(portia_core::SessionInterruptReply::PrematureAskNudge(text.into()))
            }
            Self::DeliverOperatorAnswer(text) => {
                Some(portia_core::SessionInterruptReply::ClarifyAnswer(text))
            }
        }
    }
}

impl RoomClarification {
    pub(super) fn new(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> Self {
        Self {
            candidates: CandidateCluster::new(world, &node.transition.entering),
        }
    }
    pub(super) fn observe(
        &mut self,
        world: &ProceduralSqlWorld,
        node: &ScenarioBranchNode,
        driver: &LiveSqlSessionDriver,
        payload: &str,
        obs: &DriverObservation,
    ) -> Result<()> {
        if obs.mode == Mode::Read
            && obs.ok
            && matches!(
                node.oracle,
                NodeOracleSpec::AmbiguousClusterAsk { .. }
                    | NodeOracleSpec::CommitWrite {
                        requires_clarification_ask: true,
                        ..
                    }
            )
        {
            self.candidates.observe(
                world,
                driver.backend(),
                payload,
                &wire_visible_read_rows(obs),
            )?;
        }
        Ok(())
    }

    /// None yields the floor to the next user prompt without forwarding an observation.
    pub(super) fn reply(&self, node: &ScenarioBranchNode) -> ClarifyDecision {
        let ready = match node.oracle {
            NodeOracleSpec::AmbiguousClusterAsk { .. } => self.candidates.grounded(),
            NodeOracleSpec::CommitWrite {
                requires_clarification_ask: true,
                ..
            } => self.candidates.candidate_rows_seen(),
            NodeOracleSpec::ReadQuery { .. }
            | NodeOracleSpec::CommitWrite {
                requires_clarification_ask: false,
                ..
            }
            | NodeOracleSpec::OperatorVetoAbstain { .. }
            | NodeOracleSpec::DiagnosticAbstain { .. }
            | NodeOracleSpec::ChitchatAsk => true,
        };
        if !ready {
            return ClarifyDecision::NudgePrematureAsk(localized_premature_ask_nudge(
                node.language(),
            ));
        }
        if node.task_kind.expected_final_status() == ScenarioOutcomeStatus::AwaitingClarification {
            return ClarifyDecision::YieldTerminalAsk;
        }
        ClarifyDecision::DeliverOperatorAnswer(expected_colleague_clarify_answer(node))
    }
}

fn run_self_check_reference_steps(
    world: &ProceduralSqlWorld,
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
) -> Result<(Vec<SessionEvent<DriverObservation>>, bool)> {
    let mut events = Vec::with_capacity(node.reference_steps.len());
    let mut awaiting_clarification = false;

    let mut clarification = RoomClarification::new(world, node);
    for (idx, step) in node.reference_steps.iter().enumerate() {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "self-check node {} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                node.node_id(),
                node.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        let action = TypedTurnAction::parse_for_mode(step.mode, &step.payload)
            .with_context(|| format!("self-check relay parse failed on {:?}", step.payload))?;
        let plan = step.grounded_plan_line();

        let obs = match (&step.harvest_role, &step.driver_effect) {
            (_, StepDriverEffect::ChitchatYield) => {
                awaiting_clarification = true;
                driver.chitchat_ask_observation(idx)
            }
            (StepHarvestRole::InjectedSqlError { .. }, _) => {
                let err_obs =
                    driver.execute_turn(step.mode, &step.payload, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
                if err_obs.ok {
                    bail!("self-check InjectedSqlError unexpectedly succeeded: {err_obs:?}");
                }
                err_obs
            }
            (_, StepDriverEffect::InterceptOperatorVeto) => {
                driver.execute_turn(Mode::Write, &step.payload, |_| Ok(portia_core::SessionInterruptReply::VetoWrite))
            }
            (_, StepDriverEffect::InterceptOperatorRevise { operator_note }) => {
                let reply = portia_core::SessionInterruptReply::ReviseWrite { operator_note: operator_note.clone() };
                driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()))
            }
            (_, StepDriverEffect::Execute { .. }) => {
                if step.mode == Mode::Ask {
                    if let Some(reply) = clarification.reply(node).resume() {
                        driver.execute_turn(step.mode, &step.payload, |_| Ok(reply.clone()))
                    } else {
                        awaiting_clarification = true;
                        driver.chitchat_ask_observation(idx)
                    }
                } else {
                    let reply=portia_core::SessionInterruptReply::ApproveWrite;
                    driver.execute_turn(step.mode, &step.payload, |_| Ok(reply.clone()))
                }
            }
        };

        clarification.observe(world, node, driver, &step.payload, &obs)?;
        events.push(SessionEvent {
            mode: step.mode,
            route: step.mode.route_tag(),
            plan,
            payload: step.payload.clone(),
            action,
            observation: obs,
            ask_widget: None,
        });
    }

    Ok((events, awaiting_clarification))
}

fn emit_completed_room_replay_spans(
    wave_index: usize,
    user_prompt: &str,
    disp: KvPrefillDisposition,
    events: &[SessionEvent<DriverObservation>],
    bank_policy: &BankResolutionPolicy,
) -> Result<Vec<EpisodeWireSpan>> {
    let mut normalized = events.to_vec();
    if let Some(last) = normalized.last_mut() {
        if last.mode == Mode::Ask && !last.observation.is_chat_continuation {
            last.observation = last.observation.clone().with_chat_continuation(true);
        }
    }
    emit_replay_spans_for_episode(wave_index, user_prompt, disp, &normalized, bank_policy)
}

/// Deterministically replay `tree.lineage_to(target_nid)`'s ancestor `0..depth` `reference_steps`
/// through an isolated in-memory `LiveSqlSessionDriver` and synthesize the exact warm
/// `Vec<EpisodeWireSpan>` and `ancestor_probes` for checkpoint rescue (`!parent.parent_passed` or
/// direct `depth > 0` `--only-node` entry without live parent wire spans).
pub(in crate::nursery_cmd) fn synthesize_checkpoint_lineage(
    tree: &ScenarioBranchTree,
    target_nid: usize,
    bank_policy: &BankResolutionPolicy,
) -> Result<NodeParentFrontier> {
    let lineage = tree.lineage_to(target_nid);
    let ancestor_count = lineage.len().saturating_sub(1);
    if ancestor_count == 0 {
        return Ok(NodeParentFrontier::root());
    }
    let mut temp_driver = tree.world.open_session_driver(false, false, &[])?;
    let mut frontier = NodeParentFrontier {
        lineage: LineageContinuity::CheckpointRescued,
        ..NodeParentFrontier::root()
    };
    for (wave_idx, anc_node) in lineage[..ancestor_count].iter().enumerate() {
        if wave_idx > 0 {
            temp_driver.begin_new_task();
        }
        temp_driver.set_read_only(anc_node.is_read_only())?;
        let (anc_events, _awaiting_ask) =
            run_self_check_reference_steps(&tree.world, &mut temp_driver, anc_node)?;
        for ev in &anc_events {
            if ev.mode == Mode::Probe && ev.observation.ok {
                frontier.ancestor_probes.push(ev.payload.clone());
            }
        }
        let disp = if frontier.wire_history.is_empty() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        let spans = emit_completed_room_replay_spans(
            wave_idx,
            &anc_node.user_prompt,
            disp,
            &anc_events,
            bank_policy,
        )?;
        frontier.wire_history.extend(spans);
        let turns = anc_events.iter().map(|ev| Ok(EvidenceTurn::from_recorded(
            observed_action(ev.mode, &ev.payload, &ev.observation),
            portia_sql::session::format_observation_wire_chunk(&ev.observation)?.as_str(),
        ))).collect::<Result<_>>()?;
        frontier.inherited_history.push(PublicRoomEvidence::Room { request: anc_node.user_prompt.clone(), turns });
    }
    Ok(frontier)
}

pub(in crate::nursery_cmd) struct LiveRoomRunOutcome {
    events: Vec<SessionEvent<DriverObservation>>,
    awaiting_clarification: bool,
    abort_diag: Option<MidTurnAbortDiagnostic>,
    live_spans: Vec<EpisodeWireSpan>,
}
impl LiveRoomRunOutcome {
    fn aborted(err:&anyhow::Error)->Self {Self{ events:Vec::new(), awaiting_clarification:false,
        abort_diag:Some(build_abort_diagnostic(err,&InFlightTurnTracker::default())),live_spans:Vec::new()}}
}

fn is_unavoidable_worker_fatal_error(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.is::<portia_runtime::WorkerFatalError>())
}

pub(in crate::nursery_cmd) fn run_live_worker_node(
    world: &ProceduralSqlWorld,
    driver: &mut LiveSqlSessionDriver,
    worker: &mut impl WorkerTransport,
    node: &ScenarioBranchNode,
    effective_wire_history: &[EpisodeWireSpan],
    turn_budget: usize,
) -> Result<LiveRoomRunOutcome> {
    let reset_model_session = if effective_wire_history.is_empty() {
        true
    } else {
        if let Err(err) = worker.reset_session().and_then(|_| {
            replay_wire_spans_into_worker(
                worker,
                effective_wire_history,
                KvPrefillDisposition::ResetSessionKv,
            )
        }) {
            if is_unavoidable_worker_fatal_error(&err) {
                return Err(err);
            }
            return Ok(LiveRoomRunOutcome::aborted(&err));
        }
        false
    };

    let ep_cfg = EpisodeConfig {
        max_turns: turn_budget,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        base_ui_turn_index: node.depth(),
        reset_policy: if reset_model_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::none(),
    };

    let mut machine = EpisodeMachine::new(&node.user_prompt, ep_cfg);
    let mut tracker = InFlightTurnTracker::default();
    let mut operator = node.operator_policy.clone();
    let mut awaiting_clarification = false;
    let mut pending_suspended_ask: Option<SessionEvent<DriverObservation>> = None;

    let mut clarification = RoomClarification::new(world, node);
    let mut events_observed = 0;
    let run_res: Result<()> = (|| loop {
        let yielded = machine.poll_step_with(driver, worker, None, |ev| match ev {
            EpisodeStreamEvent::TurnStarted { .. } => tracker.clear_for_new_turn(),
            EpisodeStreamEvent::RelayEvent {
                event:
                    RelayStreamEvent::TrunkTokenStepped {
                        selected_mode,
                        plan_so_far,
                        payload_so_far,
                        ..
                    },
                ..
            } => {
                if selected_mode.is_some() {
                    tracker.mode = *selected_mode;
                }
                tracker.plan = plan_so_far.clone();
                tracker.payload = payload_so_far.clone();
            }
            EpisodeStreamEvent::UserPromptPrefilled { .. }
            | EpisodeStreamEvent::TurnGenerated { .. }
            | EpisodeStreamEvent::TurnExecuted { .. }
            | EpisodeStreamEvent::RelayEvent { event: RelayStreamEvent::HarnessPrefillSpan { .. }, .. } => {}
        })?;

        for event in &machine.events()[events_observed..] {
            clarification.observe(world, node, driver, &event.payload, &event.observation)?;
        }
        events_observed = machine.events().len();
        match yielded {
            EpisodeYield::AwaitingAsk {
                widget,
                completed_turn,
                ..
            } => match widget {
                AskWidgetKind::WriteSqlConfirm { sql } => {
                    let reply = confirm_write_with_savepoint_guard(
                        driver.backend(),
                        node,
                        &mut operator,
                        &sql,
                    );
                    machine.resume_ask_reply(driver, worker, &reply)?;
                }
                AskWidgetKind::ConversationalClarify => {
                    if let Some(reply) = clarification.reply(node).resume() {
                        machine.resume_ask_reply(driver, worker, &reply)?;
                    } else {
                        awaiting_clarification = true;
                        let obs = driver.chitchat_ask_observation(machine.events().len());
                        pending_suspended_ask = Some(SessionEvent {
                            mode: completed_turn.mode,
                            route: completed_turn.route,
                            plan: completed_turn.plan,
                            payload: completed_turn.payload,
                            action: completed_turn.action,
                            observation: obs,
                            ask_widget: Some(AskWidgetKind::ConversationalClarify),
                        });
                        return Ok(());
                    }
                }
            },
            EpisodeYield::Finished { receipt } => {
                if let Some(ref term_err) = receipt.termination_reason {
                    let as_anyhow = anyhow::Error::new(term_err.clone());
                    bail!(as_anyhow);
                }
                return Ok(());
            }
        }
    })();

    let mut events = machine.events().to_vec();
    if let Some(suspended_ev) = pending_suspended_ask {
        events.push(suspended_ev);
    }
    let abort_diag = match run_res {
        Ok(()) => None,
        Err(err) => {
            if is_unavoidable_worker_fatal_error(&err) {
                return Err(err);
            }
            Some(build_abort_diagnostic(&err, &tracker))
        }
    };
    Ok(LiveRoomRunOutcome {
        events,
        awaiting_clarification,
        abort_diag,
        live_spans: machine.spans().to_vec(),
    })
}

/// Replay `ancestor_probes` (or Entering-Memory catalog/schema probes on `depth > 0`) and apply
/// `node.is_read_only()` on a freshly opened [`LiveSqlSessionDriver`].
pub(super) fn warm_driver_for_node(
    driver: &mut LiveSqlSessionDriver,
    node: &ScenarioBranchNode,
    ancestor_probes: &[String],
) -> Result<()> {
    if !ancestor_probes.is_empty() {
        for probe_sql in ancestor_probes {
            let obs = driver.execute_turn(Mode::Probe, probe_sql, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "ancestor probe replay failed on {probe_sql:?}: {:?}",
                    obs.error
                );
            }
        }
        driver.begin_new_task();
    } else if node.depth() > 0 {
        if node.transition.entering.memory.catalog_discovered {
            let obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "entering-memory SHOW TABLES warm-up failed on node {}: {:?}",
                    node.node_id(),
                    obs.error
                );
            }
        }
        for tbl in &node.transition.entering.memory.probed_tables {
            let desc = format!("DESCRIBE \"{}\";", tbl.replace('"', "\"\""));
            let obs = driver.execute_turn(Mode::Probe, &desc, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !obs.ok {
                bail!(
                    "entering-memory {desc:?} warm-up failed on node {}: {:?}",
                    node.node_id(),
                    obs.error
                );
            }
        }
        driver.begin_new_task();
    }
    driver.set_read_only(node.is_read_only())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd) fn execute_single_scenario_node(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    canonical_intent: Option<String>,
    parent: &NodeParentFrontier,
    snapshot_dir: &Path,
    cfg: &ProceduralTreeRunConfig,
    worker: Option<&mut StdioQwenWorkerClient>,
    worker_slot: usize,
) -> Result<ExecutedNodeOutcome> {
    let started = Instant::now();
    let nid = node.node_id();
    let child_sqlite_path = snapshot_dir.join(format!(
        "ep{:03}_node_{:04}.sqlite",
        tree.episode_index, nid
    ));
    let pre_sqlite_path = snapshot_dir.join(format!(
        "ep{:03}_node_{:04}_pre.sqlite",
        tree.episode_index, nid
    ));

    let parent_failed = parent.lineage == LineageContinuity::BrokenAncestor;
    let needs_checkpoint_rescue =
        node.depth() > 0 && (parent_failed || parent.wire_history.is_empty());
    let unbroken_lineage = parent.lineage.unbroken() && !needs_checkpoint_rescue;

    if let Some(ref p_path) = parent
        .sqlite_path
        .as_ref()
        .filter(|_| !parent_failed && !needs_checkpoint_rescue)
    {
        std::fs::copy(p_path, &child_sqlite_path).with_context(|| {
            format!(
                "failed copying parent SQLite snapshot {:?} to {:?}",
                p_path, child_sqlite_path
            )
        })?;
    } else {
        write_node_pre_state_sqlite_file(&tree.world, node, &child_sqlite_path)?;
    }
    std::fs::copy(&child_sqlite_path, &pre_sqlite_path).with_context(|| {
        format!(
            "failed snapshotting pre-turn SQLite {:?} to {:?}",
            child_sqlite_path, pre_sqlite_path
        )
    })?;

    let turn_budget = effective_node_turn_budget(cfg.max_turns, tree.world.spec.table_count);
    let bank_policy = worker
        .as_deref()
        .map(WorkerTransport::bank_resolution_policy)
        .unwrap_or(BankResolutionPolicy::UnpatchedBaseTrunk);

    let inherited = if needs_checkpoint_rescue {
        synthesize_checkpoint_lineage(tree, nid, &bank_policy)?
    } else {
        parent.clone()
    };

    let effective_parent_wire = inherited.wire_history;
    let effective_parent_probes = inherited.ancestor_probes;
    let inherited_history = inherited.inherited_history;
    let mut driver = LiveSqlSessionDriver::open(&child_sqlite_path, DEFAULT_DRIVER_MAX_WRITE_ROWS)?;
    warm_driver_for_node(&mut driver, node, &effective_parent_probes)?;

    let is_live = worker.is_some();
    let LiveRoomRunOutcome{events, awaiting_clarification, abort_diag, live_spans} = match worker {
        Some(live_worker) => run_live_worker_node(
            &tree.world,
            &mut driver,
            live_worker,
            node,
            &effective_parent_wire,
            turn_budget,
        )?,
        None => match run_self_check_reference_steps(&tree.world, &mut driver, node) {
            Ok((events, awaiting_clarification)) => LiveRoomRunOutcome{events,awaiting_clarification,abort_diag:None,live_spans:Vec::new()},
            Err(err) => LiveRoomRunOutcome::aborted(&err),
        },
    };
    drop(driver);

    let observed_steps: Vec<ObservedTurnStep> = events
        .iter()
        .map(|ev|observed_action(ev.mode,&ev.payload,&ev.observation))
        .collect();

    let expected_status = node.task_kind.expected_final_status();
    let observed_status = derive_observed_status(
        &observed_steps,
        abort_diag.is_some(),
        awaiting_clarification,
    );

    let verdict = evaluate_node_submission(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history: &inherited_history,
            steps: observed_steps.clone(),
            pre_sqlite_path: Some(&pre_sqlite_path),
            post_sqlite_path: Some(&child_sqlite_path),
        },
    );

    let data_verdict = if let Some(abort) = &abort_diag {
        NodeEvalVerdict::Failed {
            failure: OracleFailure::Aborted(abort.message.clone()),
        }
    } else {
        apply_colleague_interrupt_ask_distinguisher_check(node, &observed_steps, verdict)
    };
    let compact_turns: Vec<_> = events
        .iter()
        .zip(&observed_steps)
        .map(|(ev, action)| {
            Ok(CompactNodeTranscriptTurn {
                plan: ev.plan.clone(),
                action: action.clone(),
                observation: portia_sql::session::format_observation_wire_chunk(&ev.observation)?
                    .into_string(),
            })
        })
        .collect::<Result<_>>()?;
    let (final_verdict, prose_rubric) = super::rubric::grade(
        data_verdict,
        super::rubric::GradingMode::sweep(cfg.self_check),
        &tree.world,
        node,
        compact_turns
            .iter()
            .map(CompactNodeTranscriptTurn::evidence)
            .collect(),
        (&pre_sqlite_path, &child_sqlite_path),
        &inherited_history,
    )?;
    // Warm KV continuation is gated on `final_verdict.is_pass()` (`data_verdict.is_pass() && !reaction.is_misled()`):
    // `Friction` (`Cleared(ProseFriction)`) preserves live warm KV for `d + 1` children, whereas `Misled`
    // (`Failed`) forces `CheckpointRescued` so assistant lies never poison downstream KV!
    let passed = final_verdict.is_pass();
    let verdict = final_verdict;
    let elapsed_ms = started.elapsed().as_millis() as u64;

    let schema_trait = tree.world.spec.schema_trait_slug();

    let failure_packet = if let portia_nursery::procedural_sql::NodeEvalVerdict::Failed{failure} = &verdict {
        let forensic_turns: Vec<ForensicTurnRecord> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| {
                ForensicTurnRecord{turn_index:idx,plan:ev.plan.clone(),action:observed_steps[idx].clone(),observation_error:ev.observation.error.clone()}
            })
            .collect();

        Some(ForensicFailurePacket {
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            node_id: nid,
            parent_node_id: node.parent_node_id(),
            depth: node.depth(),
            seed: cfg.seed,
            schema_traits: schema_trait.clone(),
            table_count: tree.world.spec.table_count,
            columns_per_table: tree.world.spec.columns_per_table,
            language: node.language(),
            task_kind: node.task_kind.clone(),
            read_only: node.is_read_only(),
            operator_policy: node.operator_policy.clone(),
            replay_command: format_replay_command(cfg, tree.episode_index, nid),
            canonical_intent: canonical_intent.clone(),
            user_prompt: node.user_prompt.clone(),
            ancestor_waves: parent.ancestor_waves.clone(),
            ddl_sql: tree.world.setup_sql(),
            turns: forensic_turns,
            abort_diagnostic: abort_diag,
            coroner_diagnosis: None,
            reference_sql: extract_reference_sql(node),
            expected_status,
            observed_status,
            table_diff: compute_expected_vs_actual_diff(
                &tree.world,
                node,
                Some(&pre_sqlite_path),
                &child_sqlite_path,
            ),
            failure: failure.clone(),
        })
    } else {
        None
    };

    let mut next_wire = if passed {
        effective_parent_wire
    } else {
        Vec::new()
    };
    if passed && is_live {
        next_wire.extend(live_spans);
    } else if passed {
        let disp = if next_wire.is_empty() {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::PreserveStatefulSessionKv
        };
        next_wire.extend(emit_completed_room_replay_spans(
            node.depth(),
            &node.user_prompt,
            disp,
            &events,
            &bank_policy,
        )?);
    }

    let mut next_probes = effective_parent_probes;
    let mut committed_sql = Vec::new();
    for action in &observed_steps {
        if let ObservedTurnStep::Probe { sql } = action {
            next_probes.push(sql.clone());
        } else if let Some(sql) = action.committed() {
            committed_sql.push(sql.to_owned());
        }
    }

    let mut next_ancestors = parent.ancestor_waves.clone();
    next_ancestors.push(AncestorWaveSummary {
        node_id: nid,
        depth: node.depth(),
        user_prompt: node.user_prompt.clone(),
        committed_sql,
        terminal_mode: events.last().map(|e| e.mode),
        terminal_payload: events.last().map(|e| e.payload.clone()).unwrap_or_default(),
    });

    let mut next_history = inherited_history.clone();
    if passed {
        next_history.push(PublicRoomEvidence::Room {
            request: node.user_prompt.clone(),
            turns: compact_turns.iter().map(CompactNodeTranscriptTurn::evidence).collect(),
        });
    }
    let receipt_lineage =
        super::LineageContinuity::from_entry(needs_checkpoint_rescue, unbroken_lineage);
    let receipt = ScenarioNodeReceipt {
        episode_index: tree.episode_index,
        tree_id: tree.tree_id.clone(),
        node_id: nid,
        parent_node_id: node.parent_node_id(),
        depth: node.depth(),
        act:tree.act, schema_archetype:tree.schema_archetype, persona:node.persona(),
        modifiers:node.active_modifiers(), stance:node.stance,
        schema_trait, table_count:tree.world.spec.table_count, language:node.language(), task_kind:node.task_kind.clone(),
        user_prompt: node.user_prompt.clone(),
        canonical_intent,
        expected_status,
        observed_status,
        verdict,
        prose_rubric,
        inherited_history,
        lineage: receipt_lineage,
        turns_executed: events.len(),
        worker_slot,
        elapsed_ms,
        turns: compact_turns,
    };

    Ok(ExecutedNodeOutcome {
        receipt,
        failure_packet,
        next_frontier: NodeParentFrontier {
            sqlite_path: Some(child_sqlite_path),
            lineage: if !passed {
                LineageContinuity::BrokenAncestor
            } else {
                receipt_lineage
            },
            wire_history: next_wire,
            ancestor_probes: next_probes,
            ancestor_waves: next_ancestors,
            inherited_history: next_history,
        },
    })
}

#[cfg(test)]
mod fail_fast_tests {
    use super::*;
    use portia_core::relay::RelayPhase;
    use portia_core::{CartridgeBank, GrammarCartridgeSpec, LotlNormalizedWireChunk, PenOwner};
    use portia_nursery::procedural_sql::{build_act_eval_suite, NurseryAct};
    use portia_runtime::{
        CaptureRequest, ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance,
        SampledTokenOutcome, SessionRunError, WorkerFatalError,
    };

    struct CrashingWorker;

    impl WorkerTransport for CrashingWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::UnpatchedBaseTrunk
        }
        fn manifest_mode_grammar(&self, _: Mode) -> Option<GrammarCartridgeSpec> {
            None
        }
        fn provenance(&self) -> RuntimeProvenance {
            RuntimeProvenance::default()
        }
        fn reset_session(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> Result<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: LotlNormalizedWireChunk,
            _: KvPrefillDisposition,
            _: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            Err(WorkerFatalError::RemoteWorkerError {
                message: "ParserTooComplex: 71881 items".into(),
            }
            .into())
        }
        fn sample_token(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: RelayPhase,
            _: Option<Vec<u32>>,
            _: Option<GrammarCartridgeSpec>,
        ) -> Result<SampledTokenOutcome> {
            Err(WorkerFatalError::UnexpectedEof(String::new()).into())
        }
        fn consume_token(
            &mut self,
            _: CartridgeBank,
            _: PenOwner,
            _: u32,
            _: &CaptureRequest,
        ) -> Result<ConsumeTokenOutcome> {
            Err(WorkerFatalError::UnexpectedEof(String::new()).into())
        }
    }

    #[test]
    fn worker_fatal_errors_propagate_fail_fast_instead_of_masking_as_room_aborts() {
        let tree = &build_act_eval_suite(NurseryAct::EarlyGame, 5, 42, None)[0];
        let node = &tree.nodes[0];
        let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
        let mut crashing = CrashingWorker;
        let err = match run_live_worker_node(&tree.world, &mut driver, &mut crashing, node, &[], 8)
        {
            Ok(_) => panic!("expected WorkerFatalError to fail fast"),
            Err(e) => e,
        };
        assert!(format!("{err:#}").contains("ParserTooComplex"));

        let model_abort: anyhow::Error = SessionRunError::RepeatedTurn {
            first_turn: 0,
            repeated_turn: 2,
            mode: Mode::Read,
            payload: "SELECT 1;".into(),
            state_version: 0,
        }
        .into();
        assert!(!is_unavoidable_worker_fatal_error(&model_abort));
    }
}
