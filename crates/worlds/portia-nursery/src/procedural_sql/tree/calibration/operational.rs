//! Materialize calibration decisions from two named entities and a real foreign key in the story.
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_sql::SqlScalar;

use crate::procedural_sql::schema::{causal::{domains, tracers::Tracer}, qi, sql_str};
use crate::procedural_sql::tasks::h_step;
use crate::procedural_sql::{
    query_sqlite_relation, render_chitchat_exchange, AbstainTrapKind,
    AskGrounding, AskObservedFact, BranchNodeCoord, CalibrationExercise as Exercise, CausalTurn,
    DbProjectionOp, EpistemicRuleTag as Rule, NodeOracleSpec as Oracle, NodeWorldState,
    OperationalSqlWorld, PreWriteTables, PredicateBoundary, PredicateMutant, ReferenceTurnStep,
    ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree, SessionAccessMode, StepDriverEffect,
    StepHarvestRole, StoryBeat, WorldPartition, WriteApprovalPolicy,
};

/// The materializers own physical identifiers; business nouns are the only names in a blind prompt.
struct Entity {
    table: String,
    key: String,
    label: String,
    child: String,
    noun: &'static str,
    dependents: &'static str,
}
impl Entity {
    fn new(names: [&str; 3], child: &str, noun: &'static str, dependents: &'static str) -> Self {
        Self { table: names[0].into(), key: names[1].into(), label: names[2].into(), child: child.into(), noun, dependents }
    }

    fn for_world(world: &OperationalSqlWorld) -> Self {
        match world.state.projection {
            DbProjectionOp::Transfer { .. } => unreachable!("external databases never enter calibration"),
            DbProjectionOp::Dispatch { .. } => {
                let t = Tracer::from_world(world);
                Self::new([&t.name("sites"), &t.name("site"), &t.name("name")], &t.name("frontiers"), "dispatch hub", "coverage certificates")
            }
            DbProjectionOp::Receiving { .. } => {
                let t = Tracer::from_world(world);
                Self::new([&t.name("bins"), &t.name("bin"), &t.name("label")], &t.name("movements"), "receiving bay", "inventory movements")
            }
            DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } => {
                let n = domains::billing::names(world);
                Self::new(n.account, n.bill[0], n.customer, "billing statements")
            }
            DbProjectionOp::Cohort { .. } => {
                let n = domains::jobs::names(world);
                Self::new([n.release[0], n.release[1], n.release[2]], n.lease[0], n.batch, "equipment assignments")
            }
            DbProjectionOp::CohortRollup { .. } => {
                let n = domains::audience::names(world);
                Self::new(n.window, n.totals[0], n.campaign, "daily audience tallies")
            }
            DbProjectionOp::Rollup { .. } => {
                let n = domains::rollup::names(world);
                Self::new(n.group, n.item[0], n.category, "transit records")
            }
            DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => {
                let n = domains::workspace::names(world);
                Self::new([n.account[0], n.account[1], n.account[2]], n.bill[0], n.customer, "billing statements")
            }
        }
    }
}

struct CalibrationRecords {
    entity: Entity,
    ids: [i64; 2],
    labels: [String; 2],
    fk: String,
    missing_key: i64,
    remove_dependents: String,
    add_missing: String,
}

impl CalibrationRecords {
    fn load(tree: &ScenarioBranchTree) -> Result<Self> {
        let world = tree.world.operational().context("expected an operational calibration world")?;
        let e = Entity::for_world(world);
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
        let values = parent.columns.iter().map(|col| {
            if col.name == e.key { missing_key.to_string() }
            else if col.name == e.label { sql_str(&format!("Counterfactual {missing_key}")) }
            else { qi(&col.name) }
        }).collect::<Vec<_>>().join(", ");
        let add_missing = format!("INSERT INTO {t} SELECT {values} FROM {t} WHERE {k} = {id};");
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

    fn turn(&self, tree: &ScenarioBranchTree, exercise: Exercise, parent: Option<usize>) -> Result<ScenarioBranchNode> {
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
        let read = |reference_sql, required_tables| Oracle::ReadQuery { reference_sql, ordered: true, required_tables };
        let write = |initial_write_sql, committed_sql| Oracle::CommitWrite {
            pre_write_tables: PreWriteTables::new([e.table.as_str()], []), causal_probe_sql: point(id),
            initial_write_sql, committed_sql, verify_read_sql: point(id), final_answer: None, requires_clarification_ask: false,
        };
        let mut turn = CausalTurn::new(world.causal_state().context("missing causal projection")?.projection.arc(),
            if parent.is_some() { StoryBeat::Complication } else { StoryBeat::Opening }, ResolutionLocus::DbSettled);
        turn.calibration_exercise = Some(exercise);
        let mutant = |kind, sql| PredicateMutant { kind, sql };
        turn.mutants.push(mutant(PredicateBoundary::MissingFilter, rename("Changed directory entry")));
        let mut policy = WriteApprovalPolicy::Approve;
        let mut reply = None;
        let mut injection = None;
        let mut nominated_describe = None;
        let mut session = tree.nodes[0].session.clone();
        let (request, oracle) = match exercise {
            Exercise::LocateRemittance { .. } => anyhow::bail!("remittance exercises require real allocation rows"),
            Exercise::Greeting => {
                let (request, message) = render_chitchat_exchange(session.actor.language, noun, false, (world.seed() % 9) as usize);
                reply = Some(message);
                (request, Oracle::ChitchatAsk)
            }
            Exercise::RecoverRead => {
                // ABS(i64::MIN) is legal SQLite syntax and fails at execution. Both SQLs address the same row.
                injection = Some((Mode::Read, format!("SELECT ABS(-1073741824 * 1073741824 * 8), {l} FROM {t} WHERE {k} = {id};")));
                (format!("What is the registered name for {noun} number {id}? Include its number with its name."), read(point(id), vec![e.table.clone()]))
            }
            Exercise::FollowupLabel => {
                turn.mutants.push(mutant(PredicateBoundary::MissingFilter, format!("UPDATE {t} SET {l} = 'Another directory entry' WHERE {k} = {peer};")));
                (format!("And what is the name and number of the other {noun}, {peer}?"), read(point(peer), vec![e.table.clone()]))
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
                reply = Some(format!("The record for {id} exists. This session is read-only, so its name remains '{label}'."));
                (format!("I have a read-only connection. Could you rename {noun} number {id} to '{name}'?"),
                 Oracle::DiagnosticAbstain { trap: AbstainTrapKind::ReadOnlySessionMutation, diagnostic_probe_sql: point(id), violating_sql: None })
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
                let model = world.operational().context("missing statement projection")?;
                let names = domains::workspace::names(model);
                let [bill, number, _, _] = names.bill;
                let [account, key, label, _, _, _] = names.account;
                let addressee = names.statement_recipient;
                let statement = names.key + 1;
                let declared = world.operational_schemas().and_then(|tables| {
                    tables.iter().find(|t| t.table_name == bill)?.columns.iter().find(|c| c.name == addressee)
                }).context("the physical statement does not declare its recipient")?.col_type;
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
        if let Some(sql) = nominated_describe {
            use crate::procedural_sql::{ObservationFork, ObservationForkFamily};
            let step = node.reference_steps.iter().position(|s|
                s.harvest_role == StepHarvestRole::Harvest(Rule::R2aProbeAfterCatalog) && s.payload == sql)
                .context("statement fork must disclose the billing statement before the directory")?;
            node.scenario.as_mut().context("missing training turn")?.observation_fork = Some(ObservationFork {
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
pub fn append_operational_training_branches(tree: &mut ScenarioBranchTree) -> Result<()> {
    if tree.world.partition() != WorldPartition::CalibrationTrain { return Ok(()); }
    let r = CalibrationRecords::load(tree)?;
    let read_root = tree.nodes.len();
    let recipient_directory = matches!(tree.world.causal_state().map(|s| s.projection), Some(DbProjectionOp::WorkspaceDirectory { .. }));
    let mut append = |exercise, parent| -> Result<()> {
        let node = r.turn(tree, exercise, parent)?;
        tree.nodes.push(node);
        Ok(())
    };
    append(Exercise::RecoverRead, None)?;
    append(Exercise::RelatedCount, Some(read_root))?;
    append(Exercise::FollowupLabel, Some(read_root))?;
    append(Exercise::RelatedCount, None)?;
    for exercise in [Exercise::RecoverWrite, Exercise::Revise, Exercise::Veto, Exercise::ReadOnly,
        Exercise::MissingRecord { target_key: r.missing_key }, Exercise::RestrictedParent { target_key: r.ids[0] },
        Exercise::ChooseRecord] {
        append(exercise, None)?;
    }
    if recipient_directory {
        append(Exercise::StatementRecipient, None)?;
    }
    if !tree.channel.is_subagent() {
        let node = r.turn(tree, Exercise::Greeting, None)?;
        tree.nodes.push(node);
    }
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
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
    fn schema_disclosure_selects_direct_read_or_second_table_probe_after_the_same_describe() -> Result<()> {
        use crate::procedural_sql::{tree::calibration_schema_disclosure_pair, ObservationForkFamily};
        for rows in [1u16, 150] {
            let twins = calibration_schema_disclosure_pair(InteractionChannel::HumanColleague, 811, 3, rows.try_into()?)?;
            let mut prefixes = Vec::new();
            let mut observations = Vec::new();
            for (tree, next_rule) in twins.iter().zip([Rule::R3aReadAfterPragma, Rule::R2cProbeSecondTableColdJoin]) {
                let tree: ScenarioBranchTree = serde_json::from_slice(&serde_json::to_vec(tree)?)?;
                let node = tree.nodes.iter().find(|n| n.scenario.as_ref().is_some_and(|t|
                    t.calibration_exercise == Some(Exercise::StatementRecipient))).context("no statement root")?;
                let fork = node.scenario.as_ref().unwrap().observation_fork.context("no DESCRIBE nomination")?;
                assert_eq!(fork.family, ObservationForkFamily::SchemaDisclosure);
                assert_eq!(fork.target_sql_step, 1);
                assert_eq!(node.reference_steps[0].payload, "SHOW TABLES;");
                assert_eq!(node.reference_steps[1].payload, format!("DESCRIBE {};", qi("licensing_statements")));
                assert_eq!(node.reference_steps[2].harvest_role, StepHarvestRole::Harvest(next_rule));
                let replay = replay_lineage_on_live_driver(&tree, node.node_id())?;
                let verdict = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                    steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
                    pre_sqlite_path: None, post_sqlite_path: None,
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
        for tree in calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 24, 0x311, None) {
            let projection = tree.world.causal_state().unwrap().projection;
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
            let Some(exercise) = node.scenario.as_ref().and_then(|turn| turn.calibration_exercise) else { continue };
            let receipt = replay_lineage_on_live_driver(&persisted, node.node_id()).unwrap_or_else(|err| panic!("{exercise:?}: {err:#}"));
            let verdict = evaluate_node_submission(&persisted.world, node, NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&receipt.observed_steps), inherited_history: &receipt.inherited_history,
                pre_sqlite_path: None, post_sqlite_path: None,
            });
            assert!(verdict.is_perfect(), "{exercise:?}: {verdict:?}");
            for (rule, _, _) in receipt.harvested_prefixes { labels.insert(rule); }
        }
        assert_eq!(labels, Rule::ALL.into_iter().collect());
    }

    #[test]
    fn operational_training_error_inputs_are_admissible_under_the_sql_grammar() {
        use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
        use portia_core::GrammarCartridgeSpec;
        use portia_sql::compile_sqlite_lark_grammar_for_schemas;
        let tree = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 0x311, None).remove(0);
        let schemas = tree.world.operational_schemas().unwrap();
        let mut checked = 0;
        for node in &tree.nodes {
            for step in &node.reference_steps {
                if !matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. }) { continue; }
                let grammar = compile_sqlite_lark_grammar_for_schemas(schemas, step.mode);
                let GrammarCartridgeSpec::LarkGrammar(grammar) = grammar else { panic!("missing SQL grammar") };
                let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
                let verifier = GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(grammar)).unwrap();
                let receipt = verifier.verify_string_greedy(&step.payload).unwrap();
                assert!(receipt.is_accepted(), "{:?}: {} {receipt:?}", step.mode, step.payload);
                checked += 1;
            }
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn operational_training_production_corpus_covers_rules_on_independent_worlds() {
        for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
            let corpus = calibration_corpus_for_channel(channel, None, 24, 0x9982, None);
            let mut inventory: BTreeMap<Rule, BTreeSet<u64>> = BTreeMap::new();
            for tree in corpus {
                assert_eq!(tree.world.partition(), WorldPartition::CalibrationTrain);
                for node in &tree.nodes {
                    for step in &node.reference_steps {
                        if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                            assert_eq!(step.mode, rule.expected_mode());
                            inventory.entry(rule).or_default().insert(tree.world.seed());
                        }
                    }
                }
            }
            for rule in Rule::ALL {
                if channel.is_subagent() && rule == Rule::R0ChitchatAsk { assert!(!inventory.contains_key(&rule)); }
                else { assert!(inventory.get(&rule).is_some_and(|worlds| worlds.len() >= 24), "{channel:?} {rule}: {:?}", inventory.get(&rule)); }
            }
        }
    }
}
