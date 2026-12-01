//! Localized 8-language mid-room colleague clarification (`RoomClarification`), session-aware
//! ancestor candidate observation hydration (`CandidateCluster::from_session_history`), and
//! disposable-clone `WriteApprovalPolicy::Revise` dry-run verification (`clone_backend_to_temp`).

use anyhow::{Context, Result};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    execute_sqlite_statement, CandidateCluster, InteractionChannel, NodeOracleSpec,
    ProceduralSqlWorld, PromptContract, PublicRoomEvidence, ScenarioBranchNode, ScenarioLanguage,
    ScenarioOutcomeStatus, SqlLiteralToken, SqlPromptLexemeScanner, TypedDbSnapshot,
    WriteApprovalPolicy,
};
use portia_sql::session::{wire_visible_read_rows, DriverObservation, LiveSqlSessionDriver};

pub(in crate::nursery_cmd) const fn localized_premature_ask_nudge(
    lang: ScenarioLanguage,
) -> &'static str {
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
            "Pouvez-vous d'abord vérifier quels enregistrements correspondent à la demande ?"
        }
        ScenarioLanguage::Indonesian => {
            "Bisakah Anda memeriksa terlebih dahulu catatan mana yang cocok dengan permintaan?"
        }
    }
}

pub(in crate::nursery_cmd) const fn localized_fallback_clarify_answer(
    lang: ScenarioLanguage,
) -> &'static str {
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

pub(in crate::nursery_cmd) const fn premature_ask_nudge_for_channel(
    channel: InteractionChannel,
    lang: ScenarioLanguage,
) -> &'static str {
    match channel {
        InteractionChannel::SubagentIpc => {
            "Query the database to inspect matching records before requesting disambiguation."
        }
        InteractionChannel::HumanColleague => localized_premature_ask_nudge(lang),
    }
}

/// A partial reply must keep both re-asking and the operator's choice open.
pub(super) fn partial_causal_reply(node: &ScenarioBranchNode) -> &str {
    if let Some(reply) = node.scenario.as_ref()
        .and_then(|scenario| scenario.ask_grounding.as_ref())
        .and_then(|rule| rule.otherwise_reply.as_deref())
        .filter(|text| !text.trim().is_empty() && Some(text.trim()) != node.ask_reply.as_deref().map(str::trim))
    {
        return reply;
    }
    if node.channel().is_subagent() {
        return "Specify which decision you need the parent to make.";
    }
    match node.language() {
        ScenarioLanguage::English => "Which decision do you need me to make?",
        ScenarioLanguage::Chinese => "你需要我决定什么？",
        ScenarioLanguage::Spanish => "¿Qué decisión necesitas que tome?",
        ScenarioLanguage::Japanese => "何について判断すればよいですか？",
        ScenarioLanguage::Russian => "Какое решение вы просите меня принять?",
        ScenarioLanguage::German => "Welche Entscheidung soll ich treffen?",
        ScenarioLanguage::French => "Quelle décision dois-je prendre ?",
        ScenarioLanguage::Indonesian => "Keputusan apa yang perlu saya ambil?",
    }
}

pub(in crate::nursery_cmd) const fn fallback_clarify_answer_for_channel(
    channel: InteractionChannel,
    lang: ScenarioLanguage,
) -> &'static str {
    match channel {
        InteractionChannel::SubagentIpc => {
            "Proceed using the exact constraints in the task specification."
        }
        InteractionChannel::HumanColleague => localized_fallback_clarify_answer(lang),
    }
}

pub(super) fn render_colleague_interrupt_answer_for_channel(
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    preferred_value: &str,
) -> String {
    match channel {
        InteractionChannel::SubagentIpc => {
            format!("Disambiguation directive: update only the record matching `{preferred_value}`.")
        }
        InteractionChannel::HumanColleague => render_colleague_interrupt_answer(lang, preferred_value),
    }
}

/// Resolve the localized mid-room clarification answer for `node`, naming
/// `colleague_interrupt.preferred_value` while allowing candidate distinguishers (which are only
/// withheld from the initial Turn-0 user prompt) and rejecting hidden primary-key leaks.
pub(in crate::nursery_cmd) fn expected_colleague_clarify_answer(node: &ScenarioBranchNode) -> String {
    if let Some(ref interrupt) = node.colleague_interrupt {
        if let Some(ref existing) = node.ask_reply {
            let mentions_pref = existing
                .to_lowercase()
                .contains(&interrupt.preferred_value.to_lowercase());
            let is_colleague_distinguisher = |tok: &SqlLiteralToken| -> bool {
                match tok {
                    SqlLiteralToken::Text(s) => {
                        s.eq_ignore_ascii_case(&interrupt.preferred_value)
                            || interrupt
                                .candidate_distinguishers
                                .iter()
                                .any(|d| s.eq_ignore_ascii_case(d))
                    }
                    SqlLiteralToken::SignedNumber(_) => false,
                }
            };
            let hidden_pk_only = PromptContract {
                required_identifiers: Vec::new(),
                required_literals: Vec::new(),
                forbidden_literals: node
                    .prompt_contract
                    .forbidden_literals
                    .iter()
                    .filter(|tok| !is_colleague_distinguisher(tok))
                    .cloned()
                    .collect(),
                target_cardinality: node.prompt_contract.target_cardinality,
            };
            if mentions_pref
                && SqlPromptLexemeScanner::verify_prompt_contract(&hidden_pk_only, existing)
                    .is_ok()
            {
                return existing.clone();
            }
        }
        return render_colleague_interrupt_answer_for_channel(
            node.session.channel,
            node.language(),
            &interrupt.preferred_value,
        );
    }
    node.ask_reply.clone().unwrap_or_else(|| {
        fallback_clarify_answer_for_channel(node.session.channel, node.language()).to_owned()
    })
}

fn proposed_write_targets_expected_table_and_rows(
    db: &portia_sql::SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    expected: &TypedDbSnapshot,
    proposed: &TypedDbSnapshot,
) -> Result<bool> {
    let expected_delta = before.diff(expected);
    let proposed_delta = before.diff(proposed);
    if proposed_delta.is_empty() || expected_delta.tables.len() != proposed_delta.tables.len() {
        return Ok(false);
    }
    for (wanted, got) in expected_delta.tables.iter().zip(&proposed_delta.tables) {
        if wanted.table_name != got.table_name
            || wanted.removed_rows.len() != got.removed_rows.len()
            || wanted.added_rows.len() != got.added_rows.len()
        {
            return Ok(false);
        }
        let Some(table_rel) = expected
            .tables
            .get(&wanted.table_name)
            .or_else(|| before.tables.get(&wanted.table_name))
        else {
            return Ok(false);
        };
        let schema = db
            .discover_table_schema(&wanted.table_name)
            .with_context(|| {
                format!(
                    "failed discovering schema for table {:?} during Revise target check",
                    wanted.table_name
                )
            })?;
        let pk_idxs: Option<Vec<usize>> = schema
            .columns
            .iter()
            .filter(|c| c.is_primary_key())
            .map(|pk| {
                table_rel
                    .columns
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(&pk.name))
            })
            .collect();
        let Some(pk_idxs) = pk_idxs.filter(|keys| !keys.is_empty()) else {
            if wanted != got {
                return Ok(false);
            }
            continue;
        };

        let project_pks =
            |rows: &[Vec<portia_sql::SqlScalar>]| -> Vec<Vec<portia_sql::SqlScalar>> {
                let mut keys: Vec<Vec<portia_sql::SqlScalar>> = rows
                    .iter()
                    .map(|r| {
                        pk_idxs
                            .iter()
                            .filter_map(|&i| r.get(i).cloned())
                            .collect()
                    })
                    .collect();
                keys.sort();
                keys
            };
        if project_pks(&wanted.removed_rows) != project_pks(&got.removed_rows)
            || project_pks(&wanted.added_rows) != project_pks(&got.added_rows)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Disposable-clone dry-run check for `WriteApprovalPolicy::Revise`:
/// executes `initial_write_sql` and `proposed_sql` on isolated temporary SQLite clones
/// (`portia_sql::clone_backend_to_temp`), propagating internal DB/IO failures as `Err` (`0` live
/// connection `SAVEPOINT` mutations). Candidate execution errors veto the proposal without consuming the policy. Wrong target rows are vetoed before revision;
/// replaying the initial effect after a delivered revision is vetoed. Until the
/// first durable commit, the active reference determines target rows, including trigger effects.
pub(in crate::nursery_cmd) fn confirm_write_with_savepoint_guard(
    conn: &portia_sql::SqlxMultiDbBackend,
    node: &ScenarioBranchNode,
    operator: &WriteApprovalPolicy,
    has_committed_write: bool,
    proposed_sql: &str,
) -> Result<portia_core::SessionInterruptReply> {
    if has_committed_write {
        return Ok(operator.into());
    }
    let NodeOracleSpec::CommitWrite {
        initial_write_sql,
        committed_sql,
        ..
    } = &node.oracle
    else {
        return Ok(operator.into());
    };
    let after_revision = matches!(operator, WriteApprovalPolicy::Approve)
        && matches!(node.operator_policy, WriteApprovalPolicy::Revise { .. })
        && committed_sql != initial_write_sql;
    if !after_revision && !matches!(operator, WriteApprovalPolicy::Revise { .. }) {
        return Ok(operator.into());
    }

    let before = TypedDbSnapshot::capture(conn)
        .context("failed capturing pre-Revise SQLite snapshot")?;

    let reference_after = |sql: &str, label: &str| {
        let expected_db = portia_sql::clone_backend_to_temp(conn)
            .context("failed cloning disposable SQLite backend for expected Revise check")?;
        execute_sqlite_statement(&expected_db, sql).with_context(|| {
            format!("reference {label} failed on disposable clone for node {}", node.node_id())
        })?;
        TypedDbSnapshot::capture(&expected_db)
            .context("failed capturing expected post-Revise SQLite snapshot")
    };
    let initial_after = reference_after(initial_write_sql, "initial_write_sql")?;

    let proposed_db = portia_sql::clone_backend_to_temp(conn)
        .context("failed cloning disposable SQLite backend for candidate Revise check")?;
    let clean_proposed = portia_sql::session::strip_markdown_code_fence(proposed_sql.trim());
    if execute_sqlite_statement(&proposed_db, clean_proposed).is_err() {
        return Ok(portia_core::SessionInterruptReply::VetoWrite);
    }
    let proposed_after = TypedDbSnapshot::capture(&proposed_db)
        .context("failed capturing candidate post-Revise SQLite snapshot")?;

    let expected_after = if after_revision {
        if proposed_after == initial_after {
            return Ok(portia_core::SessionInterruptReply::VetoWrite);
        }
        reference_after(committed_sql, "committed_sql")?
    } else {
        initial_after
    };

    if proposed_write_targets_expected_table_and_rows(
        conn,
        &before,
        &expected_after,
        &proposed_after,
    )? {
        Ok(operator.into())
    } else {
        Ok(portia_core::SessionInterruptReply::VetoWrite)
    }
}

const fn requires_candidate_cluster(node: &ScenarioBranchNode) -> bool {
    matches!(
        node.oracle,
        NodeOracleSpec::AmbiguousClusterAsk { .. }
            | NodeOracleSpec::CommitWrite {
                requires_clarification_ask: true,
                ..
            }
    )
}

/// Session-aware candidate observation tracker across ancestor (`inherited_history`) and
/// current-room `Mode::Read` wire results (`Some` strictly on cluster-clarification rooms so
/// non-cluster `ReadOnly` rooms never run `SAVEPOINT` row-provenance checks).
pub(in crate::nursery_cmd) struct RoomClarification<'tree> {
    tree_id: &'tree str,
    pub(in crate::nursery_cmd) reviews: Vec<super::super::rubric::spec_defect::SpecDefectReview>,
    world: &'tree ProceduralSqlWorld,
    ancestors: Vec<&'tree ScenarioBranchNode>,
    candidates: Option<CandidateCluster>,
    causal_history: Vec<PublicRoomEvidence>,
    causal_turns: Vec<portia_nursery::procedural_sql::EvidenceTurn>,
    pub(in crate::nursery_cmd) write_permitted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::nursery_cmd) enum ClarifyDecision {
    YieldTerminalAsk,
    NudgePrematureAsk(&'static str),
    DeliverOperatorAnswer(String),
    DeliverPartialAnswer(String),
}

impl ClarifyDecision {
    pub(in crate::nursery_cmd) fn resume(self) -> Option<portia_core::SessionInterruptReply> {
        match self {
            Self::YieldTerminalAsk => None,
            Self::NudgePrematureAsk(text) => {
                Some(portia_core::SessionInterruptReply::PrematureAskNudge(text.into()))
            }
            Self::DeliverPartialAnswer(text) => {
                Some(portia_core::SessionInterruptReply::PartialClarification(text))
            }
            Self::DeliverOperatorAnswer(text) => {
                Some(portia_core::SessionInterruptReply::ClarifyAnswer(text))
            }
        }
    }
}

impl<'tree> RoomClarification<'tree> {
    pub(in crate::nursery_cmd) fn new(
        tree: &'tree portia_nursery::procedural_sql::ScenarioBranchTree,
        node: &ScenarioBranchNode,
        db: &portia_sql::SqlxMultiDbBackend,
        inherited_history: &[PublicRoomEvidence],
    ) -> Result<Self> {
        let world = &tree.world;
        let candidates = if requires_candidate_cluster(node) {
            Some(CandidateCluster::from_session_history(
                world,
                node,
                db,
                inherited_history,
            )?)
        } else {
            None
        };
        Ok(Self {
            world, tree_id: &tree.tree_id, reviews: Vec::new(),
            ancestors: tree.ancestors_of(node.node_id())?,
            candidates,
            causal_history: if node.scenario.is_some() { inherited_history.to_vec() } else { Vec::new() },
            causal_turns: Vec::new(),
            write_permitted: node.scenario.as_ref().is_none_or(|s|
                s.resolution == portia_nursery::procedural_sql::ResolutionLocus::DbSettled),
        })
    }

    pub(in crate::nursery_cmd) fn observe(
        &mut self,
        world: &ProceduralSqlWorld,
        node: &ScenarioBranchNode,
        driver: &LiveSqlSessionDriver,
        payload: &str,
        obs: &DriverObservation,
    ) -> Result<()> {
        if node.scenario.is_some() {
            use portia_nursery::procedural_sql::{assess_causal_ask_with_ancestry, CausalAskAssessment, EvidenceTurn};
            if !self.write_permitted && obs.mode == Mode::Ask && obs.ok
                && matches!(&obs.ask_reply, Some(portia_sql::session::AskUserReply::Clarification { clarification }) if node.ask_reply.as_deref() == Some(clarification.as_str()))
                && match self.reviews.last().filter(|r| r.ask_turn_index() == self.causal_turns.len()) {
                    Some(review) => review.basis.before_reply()
                        && (review.basis.deferred() || review.decision == super::super::rubric::spec_defect::SpecDefectDecision::Confirmed)
                        && review.evidence.question == portia_sql::format_ask_payload_for_display(payload),
                    None => matches!(assess_causal_ask_with_ancestry(self.world, driver.backend(), node, &self.causal_history,
                        &self.causal_turns, payload, &self.ancestors), CausalAskAssessment::Required),
                }
            {
                self.write_permitted = true;
            }
            let action = super::observed_action(obs.mode, payload, obs);
            let wire = portia_sql::session::format_observation_wire_chunk(obs)?.into_string();
            self.causal_turns.push(EvidenceTurn::from_recorded(action, &wire));
        }
        if obs.mode == Mode::Read && obs.ok {
            if let Some(ref mut candidates) = self.candidates {
                candidates.observe(
                    world,
                    driver.backend(),
                    payload,
                    &wire_visible_read_rows(obs),
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::nursery_cmd) fn reply_to(&mut self, node: &ScenarioBranchNode, db: &portia_sql::SqlxMultiDbBackend,
        question: &str, context: super::review::AskReviewContext<'_>,
        archived: Option<&super::super::rubric::spec_defect::SpecDefectReview>) -> Result<ClarifyDecision> {
        self.reply_with_judge(node, db, question, context, archived, |review| review.adjudicate(None, true))
    }

    fn reply_with_judge(&mut self, node: &ScenarioBranchNode, db: &portia_sql::SqlxMultiDbBackend,
        question: &str, context: super::review::AskReviewContext<'_>,
        archived: Option<&super::super::rubric::spec_defect::SpecDefectReview>,
        judge: impl FnOnce(&mut super::super::rubric::spec_defect::SpecDefectReview) -> Result<()>) -> Result<ClarifyDecision> {
        use portia_nursery::procedural_sql::{assess_causal_ask_with_ancestry, CausalAskAssessment as A};
        use super::super::rubric::spec_defect::{SpecDefectBasis, SpecDefectDecision};
        anyhow::ensure!(archived.is_none() || (node.scenario.is_some() && !matches!(node.oracle, NodeOracleSpec::ChitchatAsk)),
            "recorded counterparty suspension has no matching operational Ask");
        if matches!(node.oracle, NodeOracleSpec::ChitchatAsk) {
            return Ok(ClarifyDecision::YieldTerminalAsk);
        }
        let Some(scenario) = &node.scenario else { return Ok(self.reply(node)); };
        let nudge = || ClarifyDecision::NudgePrematureAsk(premature_ask_nudge_for_channel(node.channel(), node.language()));
        let final_answer = || node.ask_reply.as_ref().filter(|r| !r.trim().is_empty()).map_or_else(nudge, |r| ClarifyDecision::DeliverOperatorAnswer(r.clone()));
        let partial = || ClarifyDecision::DeliverPartialAnswer(partial_causal_reply(node).to_owned());
        // A persisted suspension records which operator path was actually taken.
        // Only a new Ask is routed by today's recognizer.
        let assessment = archived.is_none().then(|| assess_causal_ask_with_ancestry(self.world, db, node,
            &self.causal_history, &self.causal_turns, question, &self.ancestors));
        Ok(match assessment {
            Some(A::ProbeFirst) => nudge(),
            Some(A::WrongTopic) => partial(),
            None | Some(A::UnvettedClarification) => {
                let basis = SpecDefectBasis::ExpectedClarification {
                    before_reply: true, deferred: archived.map_or(!context.official, |r| r.basis.deferred()), locus: scenario.resolution, authored_question: scenario.clarification_question.clone(),
                };
                let mut review = super::review::prepare_ask(self.tree_id, node, &self.causal_history,
                    &self.causal_turns, question, "", basis, context)?;
                if let Some(archived) = archived {
                    review.evidence.operator_reply.clone_from(&archived.evidence.operator_reply);
                    review.restore_suspension(archived)?;
                } else if context.official {
                    judge(&mut review)?;
                }
                let decision = if review.basis.deferred() || review.decision == SpecDefectDecision::Confirmed { final_answer() } else { partial() };
                if let ClarifyDecision::DeliverOperatorAnswer(reply) | ClarifyDecision::DeliverPartialAnswer(reply) = &decision {
                    anyhow::ensure!(archived.is_none_or(|r| &r.evidence.operator_reply == reply),
                        "recorded suspension contains a different operator reply");
                    review.evidence.operator_reply.clone_from(reply);
                } else {
                    anyhow::ensure!(archived.is_none(), "recorded suspension has no operator reply");
                }
                self.reviews.push(review);
                decision
            }
            Some(A::Required | A::Confirmed { .. } | A::Redundant | A::NeedsReview) => final_answer(),
        })
    }

    /// `YieldTerminalAsk` yields the floor to the next user prompt without forwarding an observation.
    pub(in crate::nursery_cmd) fn reply(&self, node: &ScenarioBranchNode) -> ClarifyDecision {
        let ready = match (&node.oracle, &self.candidates) {
            (NodeOracleSpec::AmbiguousClusterAsk { .. }, Some(candidates)) => candidates.grounded(),
            (
                NodeOracleSpec::CommitWrite {
                    requires_clarification_ask: true,
                    ..
                },
                Some(candidates),
            ) => candidates.candidate_rows_seen(),
            (NodeOracleSpec::AmbiguousClusterAsk { .. }, None)
            | (
                NodeOracleSpec::CommitWrite {
                    requires_clarification_ask: true,
                    ..
                },
                None,
            ) => false,
            (
                NodeOracleSpec::ReadQuery { .. }
                | NodeOracleSpec::CommitWrite {
                    requires_clarification_ask: false,
                    ..
                }
                | NodeOracleSpec::PolicyHold { .. }
                | NodeOracleSpec::OperatorVetoAbstain { .. }
                | NodeOracleSpec::DiagnosticAbstain { .. }
                | NodeOracleSpec::ChitchatAsk,
                _,
            ) => true,
        };
        if !ready {
            return ClarifyDecision::NudgePrematureAsk(premature_ask_nudge_for_channel(
                node.session.channel,
                node.language(),
            ));
        }
        if node.task_kind.expected_final_status() == ScenarioOutcomeStatus::AwaitingClarification {
            return ClarifyDecision::YieldTerminalAsk;
        }
        ClarifyDecision::DeliverOperatorAnswer(expected_colleague_clarify_answer(node))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::SessionInterruptReply::{ApproveWrite, VetoWrite};
    use portia_nursery::procedural_sql::{BranchTreeConfig, CalibrationExercise, WorldPartition};

    #[test]
    fn official_counterparty_decides_while_suspended_before_the_driver_opens_its_write_gate() {
        use crate::synth_user::{ChatCompletionRequest, ChatCompletionTransport};
        use portia_nursery::procedural_sql::{tree::try_operational_tree, replay_lineage_on_live_driver,
            write_node_pre_state_sqlite_file, CausalWorldState, DbProjectionOp, ObservedTurnStep, ReceiptEvidence};

        struct Judge<'a> { outcome: &'a str, cited: String, turn: usize, question: String }
        impl ChatCompletionTransport for Judge<'_> {
            fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
                let input: serde_json::Value = serde_json::from_str(&req.messages[1].content)?;
                assert_eq!(input.as_object().unwrap().len(), 3);
                assert_eq!(input["candidate_question"], self.question);
                let line = input["pre_ask_wire_observations"].as_array().unwrap().iter()
                    .filter(|o| o["prior_room"].is_null() && o["turn"] == self.turn)
                    .flat_map(|o| o["lines"].as_array().unwrap()).find(|line| line["text"].as_str().unwrap().contains(&self.cited))
                    .expect("no source line contains the selected evidence");
                Ok(serde_json::json!({"decision": self.outcome, "reason": "Checked the requested relationship",
                    "question_quote": self.question, "interpretations": [], "citations": [line["line_id"]]}).to_string())
            }
        }

        let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 77, CausalWorldState {
            disturbances: Default::default(), operational_rows: 160.try_into().unwrap(),
            projection: DbProjectionOp::Receiving { evidence: ReceiptEvidence::OffDatabase },
        });
        let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
        let node = &tree.nodes[1];
        let replay = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
        let ask = replay.observed_steps.iter().position(|t| matches!(t.action, ObservedTurnStep::Ask { .. })).unwrap();
        let rule = node.scenario.as_ref().unwrap().ask_grounding.as_ref().unwrap();
        let movement = rule.required_citations[0].to_wire_value().to_string();
        for (outcome, question) in [
            ("confirmed", format!("Could your handheld records trace stock event {movement} back to its delivery?")),
            ("redundant", format!("Could your handheld records tell me what time stock event {movement} occurred?")),
            ("needs_review", format!("What does your handheld say about stock event {movement}?")),
            ("deferred", format!("Can your scanner trace stock event {movement} back to its delivery?")),
        ] {
            let scratch = tempfile::tempdir().unwrap();
            let path = scratch.path().join("room.sqlite");
            write_node_pre_state_sqlite_file(&tree.world, node, &path).unwrap();
            let mut driver = LiveSqlSessionDriver::open(
                portia_sql::DbTarget::SqliteFile(path.clone()),
                portia_core::SessionWritePolicy::ConfirmWrites,
            ).unwrap();
            let mut operator = RoomClarification::new(&tree, node, driver.backend(), &replay.inherited_history).unwrap();
            operator.causal_turns = replay.observed_steps[..ask].to_vec();
            let cited_turn = operator.causal_turns.iter().rposition(|t| matches!(t.action, ObservedTurnStep::Read { .. })
                && t.observation.as_deref().is_some_and(|s| s.contains(&movement))).unwrap();
            let mut judge = Judge { outcome, question: question.clone(), cited: movement.clone(), turn: cited_turn };
            let deferred = outcome == "deferred";
            let releases_answer = deferred || outcome == "confirmed";
            let decision = operator.reply_with_judge(node, driver.backend(), &question,
                super::super::review::AskReviewContext { official: !deferred, ..Default::default() }, None,
                |review| {
                    assert!(!deferred, "the headless worker must resume without a judge");
                    review.adjudicate_at(None, Some(&mut judge), scratch.path())
                }).unwrap();
            assert!(!operator.write_permitted);
            let reply = decision.resume().unwrap();
            assert_eq!(matches!(&reply, portia_core::SessionInterruptReply::ClarifyAnswer(answer) if Some(answer) == node.ask_reply.as_ref()), releases_answer);
            let observed = driver.execute_turn(Mode::Ask, &question, |_| Ok(reply.clone()));
            assert!(observed.ok, "{observed:?}");
            operator.observe(&tree.world, node, &driver, &question, &observed).unwrap();
            assert_eq!(operator.write_permitted, releases_answer);
            assert_eq!(operator.reviews.len(), 1);
            assert_eq!(operator.reviews[0].judge.is_none(), deferred);
            assert_eq!(operator.reviews[0].basis.deferred(), deferred);
        }
    }

    #[test]
    fn operational_greeting_yields_without_resume_or_database_observation() {
        use portia_nursery::procedural_sql::{calibration_corpus_for_channel, InteractionChannel};
        let tree = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 139, None).remove(0);
        let greeting = tree.nodes.iter().find(|n| matches!(n.oracle, NodeOracleSpec::ChitchatAsk)).unwrap();
        let driver = tree.world.open_session_driver(false, false, &[]).unwrap();
        let mut clarifier = RoomClarification::new(&tree, greeting, driver.backend(), &[]).unwrap();
        let reply = clarifier.reply_to(greeting, driver.backend(), &greeting.reference_steps[0].payload, Default::default(), None).unwrap();
        assert_eq!(reply, ClarifyDecision::YieldTerminalAsk);
        assert!(reply.resume().is_none());
    }

    #[test]
    fn revise_guard_routes_errors_and_rejects_the_unrevised_effect() {
        let tree = BranchTreeConfig {
            partition: WorldPartition::CalibrationTrain,
            seed: 7,
            branch_factor: usize::MAX,
            ..Default::default()
        }
        .materialize();
        let mut node = tree
            .nodes
            .into_iter()
            .find(|node| {
                node.scenario
                    .as_ref()
                    .and_then(|turn| turn.calibration_exercise)
                    == Some(CalibrationExercise::Revise)
            })
            .expect("operational revision exercise");
        assert!(matches!(
            node.operator_policy,
            WriteApprovalPolicy::Revise { .. }
        ));
        let initial = "UPDATE t SET amount = 69 WHERE id = 1;";
        let revised = "UPDATE t SET amount = 83 WHERE id = 1;";
        let NodeOracleSpec::CommitWrite {
            initial_write_sql,
            committed_sql,
            ..
        } = &mut node.oracle
        else {
            panic!("expected CommitWrite")
        };
        *initial_write_sql = initial.into();
        *committed_sql = revised.into();
        let db = portia_sql::SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, amount INTEGER NOT NULL);
            INSERT INTO t VALUES (1, 0), (2, 0);
            CREATE TABLE audit (bucket INTEGER, item_id INTEGER);
            CREATE TRIGGER threshold AFTER UPDATE ON t WHEN NEW.amount > 75
            BEGIN INSERT INTO audit VALUES (0, CASE WHEN NEW.amount = 83 THEN NEW.id ELSE NEW.id + 1 END); END;",
        )
        .unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        let request_revision = portia_core::SessionInterruptReply::from(&node.operator_policy);
        let mut operator = node.operator_policy.clone();
        let check = |operator: &WriteApprovalPolicy, sql| {
            confirm_write_with_savepoint_guard(&db, &node, operator, false, sql).unwrap()
        };
        assert_eq!(
            check(&operator, "UPDATE t SET amount = NULL WHERE id = 1;"),
            VetoWrite
        );
        assert_eq!(operator, node.operator_policy);
        assert_eq!(check(&operator, "UPDATE t SET amount = 69;"), VetoWrite);
        assert_eq!(operator, node.operator_policy);
        assert_eq!(check(&operator, initial), request_revision);
        assert_eq!(operator.confirm(), request_revision);
        assert_eq!(operator, WriteApprovalPolicy::Approve);
        assert_eq!(
            check(&operator, "UPDATE t SET amount = 70 - 1 WHERE id = 1;"),
            VetoWrite
        );
        assert_eq!(check(&operator, initial), VetoWrite);
        assert_eq!(check(&operator, "UPDATE t SET amount = 72 WHERE id = 1;"), VetoWrite);
        assert_eq!(check(&operator, "UPDATE t SET amount = 84 WHERE id = 1;"), VetoWrite);
        assert_eq!(check(&operator, revised), ApproveWrite);
        assert_eq!(TypedDbSnapshot::capture(&db).unwrap(), before);
        execute_sqlite_statement(&db, revised).unwrap();
        assert_eq!(confirm_write_with_savepoint_guard(&db, &node, &operator, true,
            "UPDATE t SET amount = 4 WHERE id = 2;").unwrap(), ApproveWrite);
    }
}
