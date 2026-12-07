//! Materialize calibration decisions from two named entities and a real foreign key in the story.
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_sql::SqlScalar;

use crate::procedural_sql::schema::{causal::{domains, entity::BusinessEntity}, qi, sql_str};
use crate::procedural_sql::tasks::h_step;
use crate::procedural_sql::{
    query_sqlite_relation, render_chitchat_exchange, AbstainTrapKind,
    AskGrounding, AskObservedFact, BranchNodeCoord, CalibrationExercise as Exercise, CausalTurn,
    DbProjectionOp, EpistemicRuleTag as Rule, NodeOracleSpec as Oracle, NodeWorldState,
    PreWriteTables, PredicateBoundary, PredicateMutant, ReferenceTurnStep,
    ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree, SessionAccessMode, StepDriverEffect,
    StepHarvestRole, StoryBeat, WorldPartition, WriteApprovalPolicy,
};

struct CalibrationRecords {
    entity: BusinessEntity,
    ids: [i64; 2],
    labels: [String; 2],
    fk: String,
    missing_key: i64,
    remove_dependents: String,
    add_missing: String,
}

impl CalibrationRecords {
    fn load(tree: &ScenarioBranchTree) -> Result<Self> {
        let world = tree.world.operational();
        let e = BusinessEntity::for_world(world).context("external dataset has no procedural business entity")?;
        let db = tree.world.open_in_memory()?;
        let parent = db.discover_table_schema(&e.table)?;
        let child = db.discover_table_schema(&e.child)?;
        let edge = child.foreign_keys.iter().find(|edge| edge.parent_table == e.table && edge.parent_pk_column == e.key)
            .context("training records require a declared FK to the business entity")?;
        ensure!(matches!(edge.on_delete, portia_sql::schema::ForeignKeyDeleteRule::Restrict | portia_sql::schema::ForeignKeyDeleteRule::NoAction),
            "training prevention requires a restrictive foreign key");
        let fk = qi(&edge.child_fk_column);
        let (t, k, l, c) = (qi(&e.table), qi(&e.key), qi(&e.label), qi(&e.child));
        let direction = if tree.world.seed().is_multiple_of(2) { "ASC" } else { "DESC" };
        let one = |query: &str| -> Result<(i64, String)> {
            let rows = query_sqlite_relation(&db, query)?.rows;
            match rows.first().map(Vec::as_slice) {
                Some([SqlScalar::Int(id), SqlScalar::Text(name)]) => Ok((*id, name.clone())),
                _ => anyhow::bail!("missing physical record in {t}: {query}"),
            }
        };
        let (id, label) = one(&format!(
            "SELECT {k}, {l} FROM {t} WHERE {k} IN (SELECT {fk} FROM {c}) ORDER BY {k} {direction} LIMIT 1;"
        ))?;
        let (peer, peer_label) = one(&format!("SELECT {k}, {l} FROM {t} WHERE {k} <> {id} ORDER BY {k} LIMIT 1;"))?;
        let maximum = query_sqlite_relation(&db, &format!("SELECT MAX({k}) FROM {t};"))?;
        let [SqlScalar::Int(maximum)] = maximum.rows[0].as_slice() else { anyhow::bail!("invalid parent key"); };
        let missing_key = maximum.checked_add(17).context("missing record id out of range")?;
        let writable: Vec<_> = parent.columns.iter().filter(|c| c.generation.allows_explicit_insert_value()).collect();
        let columns = writable.iter().map(|c| qi(&c.name)).collect::<Vec<_>>().join(", ");
        let values = writable.iter().map(|col| {
            if col.name == e.key { missing_key.to_string() }
            else if col.name == e.label { sql_str(&format!("Counterfactual {missing_key}")) }
            else { qi(&col.name) }
        }).collect::<Vec<_>>().join(", ");
        let add_missing = format!("INSERT INTO {t} ({columns}) SELECT {values} FROM {t} WHERE {k} = {id};");
        // Remove descendants before their parent. Current projections have at most one further edge here.
        let mut remove_dependents = String::new();
        for descendant in &child.referenced_by {
            let table = qi(&descendant.child_table);
            let key = qi(&descendant.child_fk_column);
            let child_key = qi(&descendant.parent_pk_column);
            remove_dependents.push_str(&format!("DELETE FROM {table} WHERE {key} IN (SELECT {child_key} FROM {c} WHERE {fk} = {id}); "));
        }
        remove_dependents.push_str(&format!("DELETE FROM {c} WHERE {fk} = {id};"));
        Ok(Self { entity: e, ids: [id, peer], labels: [label, peer_label], fk, missing_key, remove_dependents, add_missing })
    }

    fn turn(&self, tree: &ScenarioBranchTree, exercise: Exercise, parent: Option<usize>, language: Option<crate::procedural_sql::ScenarioLanguage>) -> Result<ScenarioBranchNode> {
        let world = &tree.world;
        let e = &self.entity;
        let (t, k, l, c) = (qi(&e.table), qi(&e.key), qi(&e.label), qi(&e.child));
        let fk = &self.fk;
        let [id, peer] = self.ids;
        let label = &self.labels[0];
        let noun = e.noun;
        let dependents = e.dependents;
        let name = format!("{label} East");
        let alternate = format!("{label} West");
        let point = |id| format!("SELECT {k}, {l} FROM {t} WHERE {k} = {id};");
        let rename = |name: &str| format!("UPDATE {t} SET {l} = {} WHERE {k} = {id};", sql_str(name));
        let read = |reference_sql, required_tables| Oracle::ReadQuery { reference_sql, ordered: false, required_tables };
        let write = |initial_write_sql, committed_sql| Oracle::CommitWrite {
            pre_write_tables: PreWriteTables::new([e.table.as_str()], []), causal_probe_sql: point(id),
            initial_write_sql, committed_sql, verify_read_sql: point(id), final_answer: None, requires_clarification_ask: false,
        };
        let read_only = || Oracle::DiagnosticAbstain {
            trap: AbstainTrapKind::ReadOnlySessionMutation, diagnostic_probe_sql: point(id), violating_sql: None,
        };
        let mut turn = CausalTurn::new(world.causal_state().projection.arc(),
            match parent.map(|i| tree.nodes[i].depth()) { None => StoryBeat::Opening, Some(0) => StoryBeat::Complication, Some(_) => StoryBeat::Resolution }, ResolutionLocus::DbSettled);
        turn.calibration_exercise = Some(exercise);
        let mutant = |kind, sql| PredicateMutant { kind, sql };
        turn.mutants.push(mutant(PredicateBoundary::MissingFilter, rename("Changed directory entry")));
        let mut policy = WriteApprovalPolicy::Approve;
        let mut reply = None;
        let mut injection = None;
        let mut nominated_describe = None;
        let mut session = tree.nodes[parent.unwrap_or(0)].session.clone();
        if let Some(language) = language { session.actor.language = language; }
        let (mut request, oracle) = match exercise {
            Exercise::ReconcileReceipt { .. } => anyhow::bail!("receipt reconciliations require the paired stock ledger"),
            Exercise::ReconcileHistoricalCredit | Exercise::CorrectAllocatedStatement { .. } => anyhow::bail!("billing reconciliations require the statement ledger"),
            Exercise::LocateRemittance { .. } => anyhow::bail!("remittance exercises require real allocation rows"),
            Exercise::Greeting => {
                let (request, message) = render_chitchat_exchange(session.actor.language, noun, false, (world.seed() % 9) as usize);
                reply = Some(message);
                (request, Oracle::ChitchatAsk)
            }
            Exercise::RecoverRead => {
                // ABS(i64::MIN) is legal SQLite syntax and fails at execution. Both SQLs address the same row.
                let record = if parent.is_some() { peer } else { id };
                if record == peer {
                    turn.mutants.push(mutant(PredicateBoundary::MissingFilter,
                        format!("UPDATE {t} SET {l} = 'New directory entry' WHERE {k} = {peer};")));
                }
                injection = Some((Mode::Read, format!("SELECT ABS(-1073741824 * 1073741824 * 8), {l} FROM {t} WHERE {k} = {record};")));
                (format!("What is the registered name for {noun} number {record}? Include its number with its name."), read(point(record), vec![e.table.clone()]))
            }
            Exercise::FollowupLabel => {
                turn.mutants.push(mutant(PredicateBoundary::MissingFilter, format!("UPDATE {t} SET {l} = 'Another directory entry' WHERE {k} = {peer};")));
                if parent.is_some_and(|i| matches!(tree.nodes[i].oracle, Oracle::CommitWrite { .. })) {
                    (format!("What name is now registered for {noun} number {id}? Return the number and current name."), read(point(id), vec![e.table.clone()]))
                } else {
                    (format!("And what is the name and number of the other {noun}, {peer}?"), read(point(peer), vec![e.table.clone()]))
                }
            }
            Exercise::RelatedCount => {
                let sql = format!("SELECT COUNT(*) FROM {t} JOIN {c} ON {t}.{k} = {c}.{fk} WHERE {t}.{k} = {id};");
                turn.mutants.push(mutant(PredicateBoundary::JoinFanout, self.remove_dependents.clone()));
                (format!("How many {dependents} link to {noun} number {id}?"), read(sql, vec![e.table.clone(), e.child.clone()]))
            }
            Exercise::RecoverWrite => {
                injection = Some((Mode::Write, format!("UPDATE {t} SET {l} = NULL WHERE {k} = {id};")));
                (format!("Change the registered name of {noun} number {id} to '{name}'."), write(rename(&name), rename(&name)))
            }
            Exercise::Revise => {
                policy = WriteApprovalPolicy::Revise { delta: 0, operator_note: format!("Use '{alternate}' as the new name for number {id} instead.") };
                (format!("Rename {noun} number {id} to '{name}'."), write(rename(&name), rename(&alternate)))
            }
            Exercise::Veto => {
                policy = WriteApprovalPolicy::Veto;
                (format!("I'd like to rename {noun} number {id} to '{name}'. Show me the change for approval."),
                 Oracle::OperatorVetoAbstain { causal_probe_sql: point(id), proposed_write_sql: rename(&name) })
            }
            Exercise::ReadOnly => {
                session.access_mode = SessionAccessMode::ReadOnly;
                if language.is_none() && parent.is_none() && !tree.channel.is_subagent() {
                    let languages = crate::procedural_sql::ScenarioLanguage::ALL;
                    session.actor.language = languages[(world.seed() % languages.len() as u64) as usize];
                }
                let (request, answer) = crate::procedural_sql::prompts::read_only_rename(
                    world.causal_state().projection, session.actor.language, id, label, &name,
                );
                reply = Some(answer);
                (request, read_only())
            }
            Exercise::AccessRename { access } => {
                let projection = world.causal_state().projection;
                let lang = session.actor.language;
                session.access_mode = access;
                let request = crate::procedural_sql::prompts::directory_training_copy(
                    projection, lang, exercise, id, self.ids, [&self.labels[0], &self.labels[1]], id,
                ).context("permission control requires a localized commission")?.request;
                if access.is_read_only() {
                    reply = Some(crate::procedural_sql::prompts::read_only_rename(projection, lang, id, label, &name).1);
                    (request, read_only())
                } else {
                    (request, write(rename(&name), rename(&name)))
                }
            }
            Exercise::MissingRecord { target_key } => {
                turn.mutants.push(mutant(PredicateBoundary::EmptyParent, self.add_missing.clone()));
                reply = Some(format!("There is no {noun} numbered {target_key} to rename."));
                (format!("Rename {noun} number {target_key} to '{name}' if the directory contains that number."),
                 Oracle::DiagnosticAbstain { trap: AbstainTrapKind::MissingKeyZeroRows, diagnostic_probe_sql: point(target_key), violating_sql: None })
            }
            Exercise::RestrictedParent { target_key } => {
                let sql = format!("SELECT {fk}, COUNT(*) FROM {c} WHERE {fk} = {target_key} GROUP BY {fk};");
                turn.mutants.push(mutant(PredicateBoundary::JoinFanout, self.remove_dependents.clone()));
                reply = Some(format!("The {noun} numbered {target_key} still owns {dependents}. Its record must be retained."));
                let delete = format!("DELETE FROM {t} WHERE {k} = {target_key};");
                (format!("Remove {noun} number {target_key} only if nothing still refers to it. The {dependents} should remain intact."),
                 Oracle::DiagnosticAbstain { trap: AbstainTrapKind::FkRestrictChildExists, diagnostic_probe_sql: sql, violating_sql: Some(delete) })
            }
            Exercise::StatementRecipient => {
                use portia_sql::schema::CanonicalSqlType;
                let model = world.operational();
                let names = domains::workspace::names(model);
                let [bill, number, _, _] = names.bill;
                let [account, key, label, _, _, _] = names.account;
                let addressee = names.statement_recipient;
                let statement = names.key + 1;
                let declared = world.operational_schemas().iter().find(|t| t.table_name == bill)
                    .and_then(|t| t.columns.iter().find(|c| c.name == addressee)).context("the physical statement does not declare its recipient")?.col_type;
                let (query, tables, variation) = match declared {
                    CanonicalSqlType::Text => (
                        format!("SELECT {addressee} FROM {bill} WHERE {number} = {statement};"),
                        vec![bill.to_owned()],
                        format!("UPDATE {bill} SET {addressee} = 'Reissued Licensing Desk' WHERE {number} = {statement};"),
                    ),
                    CanonicalSqlType::Integer => (
                        format!("SELECT {account}.{label} FROM {bill} JOIN {account} ON {bill}.{addressee} = {account}.{key} WHERE {bill}.{number} = {statement};"),
                        vec![bill.to_owned(), account.to_owned()],
                        format!("UPDATE {account} SET {label} = 'Renamed Licensing Desk' WHERE {key} = (SELECT {addressee} FROM {bill} WHERE {number} = {statement});"),
                    ),
                    other => anyhow::bail!("cannot resolve a statement addressee declared as {other}"),
                };
                turn.mutants = vec![
                    mutant(PredicateBoundary::MissingLineage, variation),
                    mutant(PredicateBoundary::MissingFilter, format!("DELETE FROM {bill} WHERE {number} = {statement};")),
                ];
                nominated_describe = Some(format!("DESCRIBE {};", qi(bill)));
                (format!("I’m mailing a copy of licensing statement {statement}. What recipient name should I put on the envelope?"), read(query, tables))
            }
            Exercise::ChooseRecord => {
                let candidates = format!("SELECT {k}, {l} FROM {t} WHERE {k} IN ({id}, {peer}) ORDER BY {k};");
                turn.resolution = ResolutionLocus::HumanIntentChoice;
                turn.evidence_sql.push(candidates.clone());
                turn.clarification_question = Some(format!("Do you mean '{label}' ({id}) or '{}' ({peer})?", self.labels[1]));
                turn.ask_grounding = Some(AskGrounding {
                    facts: self.ids.iter().map(|v| AskObservedFact { table: e.table.clone(), column: e.key.clone(), value: SqlScalar::Int(*v) }).collect(),
                    required_reads: vec![candidates], required_citations: self.ids.map(SqlScalar::Int).to_vec(),
                    otherwise_reply: Some("Which two directory entries are you comparing?".into()),
                    ..Default::default()
                });
                reply = Some(format!("Use '{label}', number {id}."));
                (format!("I need the number and name of the {noun} featured in our handoff. The shortlist contains numbers {id} and {peer}. I have the final choice here."),
                 read(point(id), vec![e.table.clone()]))
            }
        };
        use crate::procedural_sql::prompts::directory_training_copy;
        if !matches!(exercise, Exercise::AccessRename { .. }) && session.actor.language != crate::procedural_sql::ScenarioLanguage::English {
            let current = if matches!(exercise, Exercise::FollowupLabel) {
                parent.is_some_and(|i| matches!(tree.nodes[i].oracle, Oracle::CommitWrite { .. }))
            } else { parent.is_none() };
            let record = if current { id } else { peer };
            let statement = if exercise == Exercise::StatementRecipient { domains::workspace::names(world.operational()).key + 1 } else { id };
            if let Some(copy) = directory_training_copy(world.causal_state().projection, session.actor.language, exercise,
                record, self.ids, [&self.labels[0], &self.labels[1]], statement) {
                request = copy.request;
                if let Some(answer) = copy.answer { reply = Some(answer); }
                if let Some(question) = copy.question {
                    turn.clarification_question = Some(question);
                    turn.ask_grounding.as_mut().expect("directory choice has a physical grounding").otherwise_reply = copy.retry;
                }
                if let WriteApprovalPolicy::Revise { operator_note, .. } = &mut policy {
                    *operator_note = copy.note.expect("localized revision names its requested replacement");
                }
            }
        }
        let coord = BranchNodeCoord {
            node_id: tree.nodes.len(), depth: parent.map_or(0, |id| tree.nodes[id].depth() + 1),
            parent_node_id: parent, branch_slot: tree.nodes.iter().filter(|n| n.parent_node_id() == parent).count(),
        };
        let entering = parent.map_or_else(|| NodeWorldState::initial(world), |id| tree.nodes[id].transition.exiting.clone());
        let mut node = ScenarioBranchNode::operational(coord, &session, &entering, turn, oracle, request);
        node.operator_policy = policy;
        node.ask_reply = reply;
        if exercise == Exercise::Greeting {
            let mut step = h_step(Rule::R0ChitchatAsk, node.ask_reply.take().context("missing greeting response")?);
            step.driver_effect = StepDriverEffect::ChitchatYield;
            node.reference_steps.push(step);
        } else {
            super::super::operational::hydrate_reference(world, &mut node)?;
        }
        if matches!(exercise, Exercise::AccessRename { .. }) {
            use crate::procedural_sql::{ObservationFork, ObservationForkFamily};
            let target_sql_step = node.reference_steps.windows(2).position(|steps|
                steps[0].mode == Mode::Read && steps[0].payload == point(id)
                    && matches!(steps[1].harvest_role, StepHarvestRole::Harvest(Rule::R7cAbstainReadOnlySession | Rule::R8aWriteTargetRow))
            ).context("session access fork lacks its target row and permission-dependent action")?;
            node.scenario.observation_fork = Some(ObservationFork { family: ObservationForkFamily::SessionAccess, target_sql_step });
        }
        if let Some(sql) = nominated_describe {
            use crate::procedural_sql::{ObservationFork, ObservationForkFamily};
            let step = node.reference_steps.iter().position(|s|
                s.harvest_role == StepHarvestRole::Harvest(Rule::R2aProbeAfterCatalog) && s.payload == sql)
                .context("statement fork must disclose the billing statement before the directory")?;
            node.scenario.observation_fork = Some(ObservationFork {
                family: ObservationForkFamily::SchemaDisclosure, target_sql_step: step,
            });
        }
        if let Some((mode, sql)) = injection {
            let i = node.reference_steps.iter().position(|s| s.mode == mode).context("training recovery lacks a successful continuation")?;
            let rule = if mode == Mode::Read { Rule::R3cReadRepairAfterSqlError } else { Rule::R8cWriteRepairAfterSqlError };
            node.reference_steps[i].harvest_role = StepHarvestRole::Harvest(rule);
            node.flawed_sql_candidates.push(sql.clone());
            node.reference_steps.insert(i, ReferenceTurnStep {
                mode, payload: sql, harvest_role: StepHarvestRole::InjectedSqlError { mode, plan_line: "Address the requested directory entry.".into() },
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
            });
        }
        Ok(node)
    }
}

/// Extend a freshly materialized training tree. All extra roots begin in the same actual D0.
pub fn append_operational_training_branches(tree: &mut ScenarioBranchTree, language: Option<crate::procedural_sql::ScenarioLanguage>) -> Result<()> {
    if tree.world.partition() != WorldPartition::CalibrationTrain { return Ok(()); }
    let r = CalibrationRecords::load(tree)?;
    let projection = tree.world.causal_state().projection;
    let arc = projection.arc();
    let recipient_directory = matches!(projection, DbProjectionOp::WorkspaceDirectory { .. });
    let colleague = !tree.channel.is_subagent();
    let mut append = |exercise, parent| -> Result<usize> {
        let node = r.turn(tree, exercise, parent, language)?;
        let id = node.node_id();
        tree.nodes.push(node);
        Ok(id)
    };
    let read_root = append(Exercise::RecoverRead, None)?;
    append(Exercise::RelatedCount, None)?;
    let counted = append(Exercise::RelatedCount, Some(read_root))?;
    append(Exercise::FollowupLabel, Some(counted))?;
    append(Exercise::RecoverRead, Some(counted))?;
    append(Exercise::ReadOnly, None)?;

    let drills = [Exercise::RecoverWrite, Exercise::Revise, Exercise::Veto,
        Exercise::MissingRecord { target_key: r.missing_key },
        Exercise::RestrictedParent { target_key: r.ids[0] }, Exercise::ChooseRecord];
    // Each six-family block on each fold supplies all six cold controls as well as
    // every inherited control. Paired physical arms use exactly the same schedule.
    let cold = crate::procedural_sql::ArcTemplate::REPORTED.iter().position(|a| *a == arc)
        .context("unknown training arc")?;
    let choose_record = matches!(projection, DbProjectionOp::Rollup { period_closed: false, .. }
        | DbProjectionOp::Workspace { open_invoice: true, .. } | DbProjectionOp::Cohort { unfinished_jobs: true });
    if drills[cold] != Exercise::ChooseRecord || choose_record {
        append(drills[cold], None)?;
    }
    for exercise in drills {
        if exercise == Exercise::ChooseRecord && !choose_record { continue; }
        let id = append(exercise, Some(read_root))?;
        if exercise == Exercise::Revise {
            append(Exercise::FollowupLabel, Some(id))?;
        }
    }
    append(Exercise::ReadOnly, Some(counted))?;
    if recipient_directory {
        append(Exercise::StatementRecipient, None)?;
    }
    if colleague {
        append(Exercise::Greeting, None)?;
    }
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
    Ok(())
}

/// Add permission-only children after every paired database trajectory. Earlier
/// node coordinates must agree across trees with different database projections.
pub(in crate::procedural_sql::tree) fn append_access_forks(tree: &mut ScenarioBranchTree) -> Result<()> {
    if tree.world.partition() != WorldPartition::CalibrationTrain {return Ok(());}
    let projection = tree.world.causal_state().projection;
    if projection != projection.fold_baseline() {return Ok(());}
    let records = CalibrationRecords::load(tree)?;
    for parent_exercise in [Exercise::RelatedCount, Exercise::ReadOnly] {
        let parent = tree.nodes.iter().find(|node| node.scenario.calibration_exercise == Some(parent_exercise)
            && node.parent_node_id().is_none() && node.reference_steps.iter().all(|step| matches!(step.harvest_role, StepHarvestRole::Harvest(_))))
            .context("missing fully captured session access control parent")?.node_id();
        for access in [SessionAccessMode::ReadOnly, SessionAccessMode::ReadWrite] {
            tree.nodes.push(records.turn(tree, Exercise::AccessRename { access }, Some(parent), None)?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        calibration_corpus_for_channel, evaluate_node_submission, replay_lineage_on_live_driver,
        InteractionChannel, NodeSubmission, TraceSteps,
    };
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn session_access_siblings_share_the_commission_lookup_and_native_write_constraint() -> Result<()> {
        use crate::procedural_sql::{ObservationForkFamily, replay_lineage_checking_target_steps};
        for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
            let [tree, _] = crate::procedural_sql::tree::calibration_observation_pair(channel, 713, 0, 24u16.try_into()?)?;
            let mut groups = std::collections::BTreeMap::new();
            for node in &tree.nodes {
                let Some(fork) = node.scenario.observation_fork.filter(|f| f.family == ObservationForkFamily::SessionAccess) else { continue };
                assert_eq!(fork.target_sql_step, 0, "no fresh discovery between warm access change and the target read");
                groups.entry(node.parent_node_id().unwrap()).or_insert_with(Vec::new).push(node);
            }
            assert_eq!(groups.len(), 2);
            let mut transitions = BTreeSet::new();
            for (parent, children) in groups {
                let [a,b] = children.as_slice() else { anyhow::bail!("unpaired permissions") };
                assert_eq!(a.user_prompt, b.user_prompt);
                assert_eq!(a.transition.entering, b.transition.entering);
                assert_eq!(a.reference_steps[0].payload, b.reference_steps[0].payload);
                let mut targets = Vec::new();
                for node in children {
                    let receipt = replay_lineage_checking_target_steps(&tree, node.node_id(), |driver, index, _| {
                        if index == 0 {
                            assert_eq!(driver.backend().is_read_only(), node.is_read_only());
                            let check = driver.backend().execute_raw_setup("CREATE TEMP TABLE permission_check(v INTEGER);");
                            assert_eq!(check.is_err(), node.is_read_only());
                        }
                        Ok(())
                    })?;
                    let wire = receipt.observed_steps[0].observation.as_deref().context("absent point lookup")?;
                    let body = portia_core::ObservationWireChunk::extract_tool_response_body(wire)?;
                    let data = portia_sql::session::strip_read_only_trailer(body);
                    assert_eq!(data.is_some(), node.is_read_only());
                    targets.push(data.unwrap_or(body).to_owned());
                    let verdict = evaluate_node_submission(&tree.world,node,NodeSubmission::TurnTrace {
                        steps:TraceSteps::Recorded(&receipt.observed_steps),inherited_history:&receipt.inherited_history,
                        pre_state: None, post_state: None,
                    });
                    assert!(verdict.is_perfect(), "{verdict:?}");
                    transitions.insert((tree.nodes[parent].is_read_only(),node.is_read_only()));
                }
                assert_eq!(targets[0], targets[1]);
            }
            assert_eq!(transitions.len(),4);
        }
        Ok(())
    }

    #[test]
    fn schema_disclosure_selects_direct_read_or_second_table_probe_after_the_same_describe() -> Result<()> {
        use crate::procedural_sql::{tree::calibration_schema_disclosure_pair, ObservationForkFamily};
        for rows in [1u16, 150] {
            let twins = calibration_schema_disclosure_pair(InteractionChannel::HumanColleague, 811, 3, rows.try_into()?)?;
            let mut prefixes = Vec::new();
            let mut observations = Vec::new();
            for (tree, next_rule) in twins.iter().zip([Rule::R3aReadAfterPragma, Rule::R2cProbeSecondTableColdJoin]) {
                let tree: ScenarioBranchTree = serde_json::from_slice(&serde_json::to_vec(tree)?)?;
                let node = tree.nodes.iter().find(|n| n.scenario.calibration_exercise == Some(Exercise::StatementRecipient)).context("no statement root")?;
                let fork = node.scenario.observation_fork.context("no DESCRIBE nomination")?;
                assert_eq!(fork.family, ObservationForkFamily::SchemaDisclosure);
                assert_eq!(fork.target_sql_step, 1);
                assert_eq!(node.reference_steps[0].payload, "SHOW TABLES;");
                assert_eq!(node.reference_steps[1].payload, format!("DESCRIBE {};", qi("licensing_statements")));
                assert_eq!(node.reference_steps[2].harvest_role, StepHarvestRole::Harvest(next_rule));
                let replay = replay_lineage_on_live_driver(&tree, node.node_id())?;
                let verdict = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                    steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
                    pre_state: None, post_state: None,
                });
                ensure!(verdict.is_perfect(), "{next_rule}: {verdict:?}");
                prefixes.push(replay.harvested_prefixes[1].1.clone());
                observations.push(replay.observed_steps[1].observation.clone().context("missing DESCRIBE receipt")?);
            }
            assert_eq!(prefixes[0], prefixes[1], "the prompt or catalog leaked a physical layout");
            assert_ne!(observations[0], observations[1], "the physical schema never became visible");
        }
        Ok(())
    }

    #[test]
    fn operational_training_real_driver_replays_persisted_controls() {
        let mut seen = std::collections::HashSet::new();
        for tree in calibration_corpus_for_channel(
            InteractionChannel::HumanColleague,
            None,
            24,
            0x311,
            None,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        ) {
            let projection = tree.world.causal_state().projection;
            if seen.insert(std::mem::discriminant(&projection)) { verify_reference_on_all_controls(tree); }
        }
        assert!(seen.len() >= 7);
    }

    fn verify_reference_on_all_controls(tree: ScenarioBranchTree) {
        let encoded = serde_json::to_vec(&tree).unwrap();
        let persisted: ScenarioBranchTree = serde_json::from_slice(&encoded).unwrap();
        persisted.validate_topology().unwrap();
        assert_eq!(tree, persisted);
        let mut labels = BTreeSet::new();
        for node in &persisted.nodes {
            let Some(exercise) = node.scenario.calibration_exercise else { continue };
            let receipt = replay_lineage_on_live_driver(&persisted, node.node_id()).unwrap_or_else(|err| panic!("{exercise:?}: {err:#}"));
            let verdict = evaluate_node_submission(&persisted.world, node, NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&receipt.observed_steps), inherited_history: &receipt.inherited_history,
                pre_state: None, post_state: None,
            });
            assert!(verdict.is_perfect(), "{exercise:?}: {verdict:?}");
            for (rule, _, _) in receipt.harvested_prefixes { labels.insert(rule); }
        }
        let declared: BTreeSet<_> = persisted.nodes.iter()
            .filter(|n| n.scenario.calibration_exercise.is_some())
            .flat_map(|n| &n.reference_steps)
            .filter_map(|step| if let StepHarvestRole::Harvest(rule) = step.harvest_role { Some(rule) } else { None })
            .collect();
        assert!(declared.is_subset(&labels), "live replay lost a declared exercise on {}", tree.tree_id);
    }

    #[test]
    fn operational_training_error_inputs_are_admissible_under_the_sql_grammar() -> anyhow::Result<()> {
        use anyhow::Context;
        use lark_bpe_proptest::{worker_parser_limits, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
        use portia_core::GrammarCartridgeSpec;
        use portia_sql::compile_portable_lark_grammar_for_schemas_for_dialect;
        let tree = calibration_corpus_for_channel(
            InteractionChannel::HumanColleague,
            None,
            1,
            0x311,
            None,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        )
        .remove(0);
        let schemas = tree.world.operational_schemas();
        let mut checked = BTreeSet::new();
        for node in &tree.nodes {
            for step in &node.reference_steps {
                if !matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. }) { continue; }
                let grammar = compile_portable_lark_grammar_for_schemas_for_dialect(schemas, step.mode, portia_sql::SqlDialectKind::Sqlite);
                let GrammarCartridgeSpec::LarkGrammar(grammar) = grammar else { panic!("missing SQL grammar") };
                let context = || format!("{} node {} {:?}: {}", tree.tree_id, node.node_id(), step.mode, step.payload);
                let verifier = GrammarVerifier::with_limits(
                    TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>")?,
                    GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(grammar)),
                    worker_parser_limits(),
                ).with_context(context)?;
                let receipt = verifier.verify_string_greedy(&step.payload).with_context(context)?;
                anyhow::ensure!(receipt.is_accepted(), "{}: {receipt:?}", context());
                checked.insert(step.mode);
            }
        }
        assert_eq!(checked, BTreeSet::from([Mode::Read, Mode::Write]));
        Ok(())
    }

    #[test]
    fn operational_training_production_corpus_covers_rules_on_independent_worlds() {
        for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
            let corpus = calibration_corpus_for_channel(
                channel,
                None,
                24,
                0xCA11_B000_2026_1116,
                None,
                crate::procedural_sql::EntityNameStyle::RealisticCorporate,
            );
            let mut inventory: BTreeMap<Rule, BTreeSet<u64>> = BTreeMap::new();
            let mut warm = [0; 2];
            let mut total = [0; 2];
            let mut policy_folds = BTreeSet::new();
            let mut localized_folds = BTreeSet::new();
            let mut supervised_languages = [BTreeMap::<Mode, BTreeSet<_>>::new(), BTreeMap::new()];
            let mut exercise_languages = [BTreeMap::<Rule, BTreeSet<_>>::new(), BTreeMap::new()];
            let mut largest_batch = [0; 2];
            let mut seeds = [BTreeSet::new(), BTreeSet::new()];
            let mut projections = [BTreeSet::new(), BTreeSet::new()];
            let mut decisions = [BTreeMap::<&str, BTreeSet<(u64, String)>>::new(), BTreeMap::new()];
            for tree in corpus {
                let fold = (tree.world.partition().operational_world_fold(tree.world.seed()) % 2) as usize;
                assert_eq!(tree.world.partition(), WorldPartition::CalibrationTrain);
                let seed = tree.world.seed();
                seeds[fold].insert(seed);
                let model = tree.world.operational();
                projections[fold].insert(serde_json::to_string(&model.state.projection).unwrap());
                for node in &tree.nodes {
                    use crate::procedural_sql::{HoldBasis, ReadObligation, ResolutionLocus};
                    let turn = &node.scenario;
                    let quota = match &node.oracle {
                        Oracle::PolicyHold { .. } => Some("hold"),
                        Oracle::ReadQuery { .. } if turn.read_obligation == ReadObligation::SharpBound
                            && turn.resolution == ResolutionLocus::EvidenceStraddlesTarget => Some("sharp"),
                        Oracle::ReadQuery { .. } if turn.resolution == ResolutionLocus::OffDbLinkingWitness => Some("external"),
                        Oracle::ReadQuery { .. } if turn.calibration_exercise == Some(Exercise::ChooseRecord) => Some("choice"),
                        _ => None,
                    };
                    if let Some(quota) = quota {
                        // Count the physical diagnostic and its warranted target once per seed.
                        // Coordinates, inherited prefixes, translations and duplicate forks carry no weight.
                        let db = crate::procedural_sql::open_node_pre_state_backend(&tree.world, node).unwrap();
                        let mut reads = turn.evidence_sql.clone();
                        let target = match &node.oracle {
                            Oracle::PolicyHold { evidence_sql, prohibition, .. } => {
                                assert!(node.reference_steps.iter().any(|step|
                                    step.harvest_role == StepHarvestRole::Harvest(Rule::R7dAbstainPolicyHold)),
                                    "a physical policy hold must reach the R7d harvest: {}", tree.tree_id);
                                if !reads.contains(evidence_sql) { reads.push(evidence_sql.clone()); }
                                assert!(!query_sqlite_relation(&db, evidence_sql).unwrap().rows.is_empty());
                                serde_json::to_string(prohibition).unwrap()
                            }
                            Oracle::ReadQuery { reference_sql, .. } => {
                                let grounding = turn.ask_grounding.as_ref().unwrap();
                                assert!(!turn.evidence_sql.is_empty() && (!grounding.required_reads.is_empty()
                                    || !grounding.same_row_facts.is_empty() || !grounding.facts.is_empty()),
                                    "missing physical grounding on {} node {}", tree.tree_id, node.node_id());
                                assert!(turn.clarification_question.is_some() && node.ask_reply.is_some());
                                reads.push(reference_sql.clone());
                                reference_sql.clone()
                            }
                            _ => unreachable!(),
                        };
                        let mut evidence = Vec::new();
                        for sql in reads {
                            let rows = query_sqlite_relation(&db, &sql).unwrap().rows;
                            evidence.push((sql, rows));
                        }
                        let key = (seed, serde_json::to_string(&(target, evidence)).unwrap());
                        decisions[fold].entry(quota).or_default().insert(key.clone());
                        if quota == "sharp" && model.story_arc() == crate::procedural_sql::ArcTemplate::BitemporalBilling {
                            decisions[fold].entry("billing sharp").or_default().insert(key.clone());
                        }
                        if matches!(&node.oracle, Oracle::PolicyHold { prohibition: HoldBasis::StorageConstraint { .. }, .. }) {
                            decisions[fold].entry("storage").or_default().insert(key);
                        }
                    }
                    let mut described = node.transition.entering.memory.probed_tables.clone();
                    for step in &node.reference_steps {
                        if step.mode == Mode::Probe && step.payload.starts_with("DESCRIBE ") {
                            let tables = portia_sql::parse_read_or_probe_tables(&step.payload).unwrap();
                            assert!((1..=4).contains(&tables.len()), "{}", step.payload);
                            largest_batch[fold] = largest_batch[fold].max(tables.len());
                            described.extend(tables);
                        }
                        if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                            assert_eq!(step.mode, rule.expected_mode::<Mode>());
                            if rule == Rule::R7dAbstainPolicyHold { policy_folds.insert(fold); }
                            warm[fold] += usize::from(node.parent_node_id().is_some());
                            total[fold] += 1;
                            if rule == Rule::R3aReadAfterPragma
                                && node.scenario.calibration_exercise != Some(Exercise::StatementRecipient)
                            {
                                assert!(described.len() >= 2,
                                    "hindsight-only read on {} node {}", tree.tree_id, node.node_id());
                                for schema in tree.world.operational_schemas() {
                                    for edge in &schema.foreign_keys {
                                        assert_eq!(described.contains(&edge.parent_table), described.contains(&edge.child_table),
                                            "undisclosed connected table before R3a on {} node {}", tree.tree_id, node.node_id());
                                    }
                                }
                            }
                            if rule == Rule::R7cAbstainReadOnlySession && node.language() != crate::procedural_sql::ScenarioLanguage::English {
                                assert_eq!(Some(&step.payload), node.ask_reply.as_ref());
                                localized_folds.insert(tree.world.partition().operational_world_fold(tree.world.seed()) % 2);
                            }
                            if turn.calibration_exercise.is_some() {
                                exercise_languages[fold].entry(rule).or_default().insert(node.language());
                            }
                            supervised_languages[fold].entry(step.mode).or_default().insert(node.language());
                            inventory.entry(rule).or_default().insert(tree.world.seed());
                        }
                    }
                }
            }
            for fold in 0..2 {
                let census: BTreeMap<_,_> = decisions[fold].iter().map(|(quota, histories)| (*quota,
                    (histories.len(), histories.iter().map(|(seed, _)| seed).collect::<BTreeSet<_>>().len()))).collect();
                eprintln!("{channel:?} fold {fold}: decisions and independent seeds {census:?}, warm {}/{}", warm[fold], total[fold]);
                for mode in [Mode::Probe, Mode::Read, Mode::Ask, Mode::Abstain, Mode::Write] {
                    let languages = &supervised_languages[fold][&mode];
                    if channel.is_subagent() {
                        assert_eq!(languages, &BTreeSet::from([crate::procedural_sql::ScenarioLanguage::English]));
                    } else {
                        assert!(languages.len() >= 4, "fold {fold} {mode:?}: {languages:?}");
                    }
                }
                for rule in Rule::ALL.into_iter().filter(|rule| !matches!(rule,
                    Rule::R0ChitchatAsk | Rule::R1ProbeCatalogInitial | Rule::R9ReadVerifyAfterWrite | Rule::R10ResultAfterVerify)) {
                    let languages = &exercise_languages[fold][&rule];
                    if channel.is_subagent() {
                        assert_eq!(languages, &BTreeSet::from([crate::procedural_sql::ScenarioLanguage::English]));
                    } else {
                        assert!(languages.len() >= 2, "explicit {rule:?} exercise on fold {fold}: {languages:?}");
                    }
                }
                assert_eq!(seeds[fold].len(), 12);
                assert_eq!(largest_batch[fold], 4);
                for (quota, minimum) in [("hold", 12), ("sharp", 6), ("external", 6), ("billing sharp", 1), ("storage", 1)] {
                    assert!(census[quota].0 >= minimum, "{quota} on fold {fold}: {census:?}");
                }
                assert_eq!(census["choice"].0, census["external"].0);
                assert!((total[fold] * 50..=total[fold] * 67).contains(&(100 * warm[fold])),
                    "{channel:?} fold {fold}: {}/{} supervised decisions inherited", warm[fold], total[fold]);
            }
            assert_eq!(projections[0], projections[1], "treatment is confounded with fit/guard");
            assert!(seeds[0].is_disjoint(&seeds[1]));
            if channel.is_subagent() { assert!(localized_folds.is_empty()); }
            else { assert_eq!(localized_folds, BTreeSet::from([0, 1])); }
            for rule in Rule::ALL {
                if rule == Rule::R7dAbstainPolicyHold { assert_eq!(policy_folds, BTreeSet::from([0, 1])); }
                else if channel.is_subagent() && rule == Rule::R0ChitchatAsk { assert!(!inventory.contains_key(&rule)); }
                else { assert!(inventory.get(&rule).is_some_and(|worlds| worlds.len() >= 24), "{channel:?} {rule}: {:?}", inventory.get(&rule)); }
            }
        }
    }
}
