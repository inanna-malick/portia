//! Conditional stock-ledger decisions share an observed receipt and one physical posting intervention.
use super::super::operational::hydrate_reference;
use crate::procedural_sql::schema::causal::tracers::Tracer;
use crate::procedural_sql::{
    query_sqlite_relation, AbstainTrapKind, ArcTemplate, AskGrounding, BranchNodeCoord, CalibrationExercise,
    CausalTurn, DbProjectionOp, HoldBasis, NodeOracleSpec, NodeWorldState, ObservationFork,
    ObservationForkFamily, PreWriteTables, PredicateBoundary, PredicateMutant, ReceiptEvidence,
    ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree, StoryBeat, WorldPartition,
};
use anyhow::{Context, Result};
use portia_core::Mode;

/// Two later movements from the preceding shift provide fixed upper keys in both ledgers.
/// This keeps DESCRIBE's counts, ranges and null sketches identical ahead of the lookup,
/// including on minimal row-budget replays that enumerate up to six distinct values.
fn prior_shift_arrivals(t: &Tracer) -> Vec<String> {
    let (order, bay) = (t.tag, t.site);
    let (first, second) = (t.receipt_b() + 10, t.receipt_b() + 11);
    vec![
        t.sql(&format!("INSERT INTO $receipts VALUES ({first},{order},{bay},6,4),({second},{order},{bay},6,9);")),
        t.sql(&format!("INSERT INTO $movements VALUES ({first},{first},{order},{bay},6,4),({second},{second},{order},{bay},6,9);")),
    ]
}

struct ReceiptLookup {
    tracer: Tracer,
    receipt: String,
    posted_count: String,
    movements: String,
    posted: bool,
}

impl ReceiptLookup {
    fn append(
        &self,
        tree: &mut ScenarioBranchTree,
        family: Option<ObservationForkFamily>,
        parent: Option<usize>,
        resolution: ResolutionLocus,
    ) -> Result<()> {
        use ObservationForkFamily::{ConditionalMutation, RestrictedMutation, ResultPresence};
        let t = &self.tracer;
        let id = t.receipt_a();
        let beat = if parent.is_none() { StoryBeat::Opening } else { StoryBeat::Complication };
        let mut turn = CausalTurn::new(ArcTemplate::PalletReconciliation, beat, resolution);
        turn.calibration_exercise = Some(CalibrationExercise::ReconcileReceipt { receipt: id });
        if parent.is_none() { turn.before_turn_sql = prior_shift_arrivals(t); }
        let mut reply = None;
        let (request, oracle, nominated) = match family {
            None => (
                format!("Before reconciling pallet receipt {id}, tell me which bay and shift recorded it and how many units arrived."),
                NodeOracleSpec::ReadQuery { reference_sql: self.receipt.clone(), ordered: false, required_tables: vec![t.name("receipts")] },
                None,
            ),
            Some(ResultPresence) => {
                let request = if resolution == ResolutionLocus::HumanIntentChoice {
                    let other = t.receipt_b();
                    let (order, bay) = (t.tag, t.site);
                    let candidates = t.sql(&format!("SELECT $receipt,$units FROM $receipts WHERE $bin={bay} AND $order_id={order} AND $shift=7 ORDER BY $receipt;"));
                    turn.evidence_sql.push(candidates.clone());
                    turn.ask_grounding = Some(AskGrounding {
                        required_reads: vec![candidates],
                        required_citations: [id, other].map(|r| portia_sql::SqlScalar::Int(r.into())).to_vec(),
                        ..Default::default()
                    });
                    turn.clarification_question = Some(format!("Receipts {id} and {other} both arrived on shift 7. Which receipt should I use?"));
                    reply = Some(format!("Use pallet receipt {id}. Please include all linked movement numbers and posted units."));
                    format!("I need the posted movement details for one of the PAL-{order} pallet receipts at Bay {bay} on shift 7. Show me the receipt numbers so I can tell you which pallet I mean, then return its matching movement numbers and posted units.")
                } else {
                    format!("List the movement numbers and posted units linked to pallet receipt {id}. Return any matching records, including an empty list if there are none.")
                };
                (request, NodeOracleSpec::ReadQuery { reference_sql: self.movements.clone(), ordered: true,
                    required_tables: vec![t.name("movements")] }, Some(&self.movements))
            }
            Some(kind @ (RestrictedMutation | ConditionalMutation)) => {
                // Both arms inspect the same scoped receipt and the same ledger before acting.
                turn.evidence_sql = vec![self.receipt.clone(), self.posted_count.clone()];
                let (request, change) = if kind == RestrictedMutation {
                    (format!("Remove pallet receipt {id} only if no inventory movement refers to it. Keep every movement intact. Check the receipt afterwards if removed."),
                     t.sql(&format!("DELETE FROM $receipts WHERE $receipt={id};")))
                } else {
                    (format!("Move pallet receipt {id} to shift 8 only if no inventory movement has been posted for it. If posted, keep the assigned shift. Check the receipt afterwards if changed."),
                     t.sql(&format!("UPDATE $receipts SET $shift=8 WHERE $receipt={id};")))
                };
                let oracle = if self.posted {
                    if kind == RestrictedMutation {
                        turn.calibration_exercise = Some(CalibrationExercise::RestrictedParent { target_key: id.into() });
                        reply = Some(format!("One posted movement refers to receipt {id}. The receipt must stay on file."));
                        NodeOracleSpec::DiagnosticAbstain {
                            trap: AbstainTrapKind::FkRestrictChildExists,
                            diagnostic_probe_sql: self.posted_count.clone(), violating_sql: Some(change),
                        }
                    } else {
                        NodeOracleSpec::PolicyHold {
                            evidence_sql: self.posted_count.clone(), prohibition: HoldBasis::OperatorCondition { withheld_sql: change },
                            explanation: format!("Receipt {id} already has a posted movement. It stays in shift 7 under your instruction."),
                        }
                    }
                } else {
                    NodeOracleSpec::CommitWrite {
                        pre_write_tables: PreWriteTables::new([t.name("receipts"), t.name("movements")].iter().map(String::as_str), []),
                        causal_probe_sql: self.posted_count.clone(), initial_write_sql: change.clone(), committed_sql: change,
                        verify_read_sql: self.receipt.clone(), final_answer: None, requires_clarification_ask: false,
                    }
                };
                (request, oracle, Some(&self.posted_count))
            }
            Some(other) => anyhow::bail!("invalid receipt lookup family {other:?}"),
        };
        let mutant = if family.is_some() {
            // Moving the same posting to the other receipt reverses the warranted outcome.
            let next = if self.posted { t.receipt_b() } else { id };
            PredicateMutant {
                kind: PredicateBoundary::MissingLineage,
                sql: t.sql(&format!("UPDATE $movements SET $receipt={next} WHERE $movement={};", t.movement())),
            }
        } else {
            PredicateMutant {
                kind: PredicateBoundary::MissingFilter,
                sql: t.sql(&format!("UPDATE $receipts SET $units=$units+1 WHERE $receipt={id};")),
            }
        };
        turn.mutants.push(mutant);
        let coord = BranchNodeCoord {
            node_id: tree.nodes.len(), depth: parent.map_or(0, |p| tree.nodes[p].depth() + 1),
            parent_node_id: parent, branch_slot: tree.nodes.iter().filter(|n| n.parent_node_id() == parent).count(),
        };
        let entering = parent.map_or_else(|| NodeWorldState::initial(&tree.world), |p| tree.nodes[p].transition.exiting.clone());
        let mut node = ScenarioBranchNode::operational(coord, &tree.nodes[0].session, &entering, turn, oracle, request);
        node.ask_reply = reply;
        hydrate_reference(&tree.world, &mut node)?;
        if let (Some(family), Some(sql)) = (family, nominated) {
            let target_sql_step = node.reference_steps.iter().position(|s| s.mode == Mode::Read && &s.payload == sql)
                .context("receipt fork lacks its nominated physical read")?;
            node.scenario.as_mut().context("missing receipt scenario")?.observation_fork = Some(ObservationFork { family, target_sql_step });
        }
        tree.nodes.push(node);
        Ok(())
    }
}

pub(in crate::procedural_sql::tree) fn append(tree: &mut ScenarioBranchTree) -> Result<()> {
    if tree.world.partition() != WorldPartition::CalibrationTrain
        || !matches!(tree.world.causal_state().map(|s| s.projection), Some(DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedPosted | ReceiptEvidence::LinkedMissing,
        }))
    {
        return Ok(());
    }
    let t = Tracer::from_world(tree.world.operational().context("receipt fork requires the operational ledger")?);
    let id = t.receipt_a();
    let receipt = t.sql(&format!("SELECT $receipt,$bin,$shift,$units FROM $receipts WHERE $receipt={id};"));
    let posted_count = t.sql(&format!("SELECT $receipt,COUNT(*) AS posted_movements FROM $movements WHERE $receipt={id} GROUP BY $receipt;"));
    let movements = t.sql(&format!("SELECT $movement,$units FROM $movements WHERE $receipt={id} ORDER BY $movement;"));
    let posted = !query_sqlite_relation(&tree.world.open_in_memory()?, &movements)?.rows.is_empty();
    let lookup = ReceiptLookup { tracer: t, posted_count, receipt, movements, posted };
    let anchor = tree.nodes.len();
    lookup.append(tree, None, None, ResolutionLocus::DbSettled)?;
    for parent in [None, Some(anchor)] {
        for family in [ObservationForkFamily::RestrictedMutation, ObservationForkFamily::ConditionalMutation, ObservationForkFamily::ResultPresence] {
            lookup.append(tree, Some(family), parent, ResolutionLocus::DbSettled)?;
        }
    }
    // Identical observed candidates and operator selection precede a one/zero-row
    // lookup in the two ledgers. This tests retention of the original R6 ambiguity.
    lookup.append(tree, Some(ObservationForkFamily::ResultPresence), Some(anchor), ResolutionLocus::HumanIntentChoice)?;
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        evaluate_node_submission, execute_sqlite_statement, open_node_pre_state_backend,
        replay_lineage_on_live_driver, InteractionChannel, NodeSubmission, TraceSteps,
    };
    use portia_sql_types::EpistemicRuleTag as Rule;

    #[test]
    fn r6_witness_survives_the_first_post_clarification_read() -> Result<()> {
        use crate::procedural_sql::{ObservationForkFamily::ResultPresence, StepHarvestRole::Harvest};
        for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
            let projections = [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing]
                .map(|evidence| DbProjectionOp::Receiving { evidence });
            let twins = super::super::super::operational::calibration_pair_for_projections(channel, 713, 0, 150u16.try_into()?, projections)?;
            let mut prefixes = Vec::new();
            for (index, tree) in twins.iter().enumerate() {
                let (node, fork) = tree.nodes.iter().find_map(|n| {
                    let t = n.scenario.as_ref()?;
                    let f = t.observation_fork?;
                    (t.resolution == ResolutionLocus::HumanIntentChoice && f.family == ResultPresence).then_some((n,f))
                }).context("missing paired R6 receipt lookup")?;
                let cursor = fork.target_sql_step;
                assert_eq!(node.reference_steps[cursor-1].harvest_role, Harvest(Rule::R6AskAmbiguousCandidates));
                assert_eq!(node.reference_steps[cursor-2].mode, Mode::Read);
                let replay = replay_lineage_on_live_driver(tree, node.node_id())?;
                for (step, count) in [(cursor-2, 2), (cursor, usize::from(index == 0))] {
                    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
                    let observation = replay.observed_steps[step].observation.as_deref().context("missing read evidence")?;
                    let ParsedSqlToolResponse::ReadOk { relation, rows_truncated: false, .. } =
                        parse_sql_tool_response_wire(observation).map_err(anyhow::Error::msg)? else {
                        anyhow::bail!("incomplete SQL receipt in the R6 retention trial");
                    };
                    assert_eq!(relation.rows.len(), count);
                }
                assert_eq!(node.reference_steps[cursor+1].payload.starts_with("RETURN rows\n"), index == 0);
                assert!(evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                    steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
                    pre_sqlite_path: None, post_sqlite_path: None,
                }).is_perfect());
                prefixes.push((replay.harvested_prefixes[cursor].1.clone(), node.reference_steps[cursor].payload.clone()));
            }
            assert_eq!(prefixes[0], prefixes[1], "candidate, clarification or chosen SQL disclosed the intervention");
        }
        Ok(())
    }

    #[test]
    fn receipt_forks_distinguish_a_foreign_key_a_policy_and_an_empty_cursor() -> Result<()> {
        use ObservationForkFamily::{ConditionalMutation, RestrictedMutation, ResultPresence};
        let projections = [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing]
            .map(|evidence| DbProjectionOp::Receiving { evidence });
        for (channel, rows) in [(InteractionChannel::HumanColleague, 1u16), (InteractionChannel::SubagentIpc, 150)] {
            let twins = super::super::super::operational::calibration_pair_for_projections(channel, 713, 0, rows.try_into()?, projections)?;
            for kind in [RestrictedMutation, ConditionalMutation, ResultPresence] {
                for warm in [false, true] {
                    let mut prefixes = Vec::new();
                    let mut observations = Vec::new();
                    for (i, tree) in twins.iter().enumerate() {
                        let (node, fork) = tree.nodes.iter().find_map(|node| {
                            let fork = node.scenario.as_ref()?.observation_fork?;
                            (fork.family == kind && node.parent_node_id().is_some() == warm).then_some((node, fork))
                        }).context("missing receipt observation fork")?;
                        let idx = fork.target_sql_step;
                        let next = &node.reference_steps[idx + 1];
                        let expected = match (kind, i) {
                            (ResultPresence, _) => Rule::R4ResultReadonlyAnswer,
                            (RestrictedMutation, 0) => Rule::R7aAbstainFkRestrict,
                            (ConditionalMutation, 0) => Rule::R7dAbstainPolicyHold,
                            _ => Rule::R8aWriteTargetRow,
                        };
                        assert_eq!(next.harvest_role, crate::procedural_sql::StepHarvestRole::Harvest(expected));
                        let receipt = replay_lineage_on_live_driver(tree, node.node_id())?;
                        let verdict = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                            steps: TraceSteps::Recorded(&receipt.observed_steps), inherited_history: &receipt.inherited_history,
                            pre_sqlite_path: None, post_sqlite_path: None,
                        });
                        assert!(verdict.is_perfect(), "{kind:?} {warm} {expected}: {verdict:?}");
                        let db = open_node_pre_state_backend(&tree.world, node)?;
                        let relation = query_sqlite_relation(&db, &node.reference_steps[idx].payload)?;
                        assert_eq!(relation.rows.len(), usize::from(i == 0));
                        match &node.oracle {
                            NodeOracleSpec::DiagnosticAbstain { violating_sql: Some(delete), .. } => {
                                let error = execute_sqlite_statement(&db, delete).unwrap_err();
                                assert!(matches!(error.downcast_ref::<sqlx::Error>(), Some(sqlx::Error::Database(db_error))
                                    if db_error.code().as_deref() == Some("787")), "{error:#}");
                            }
                            NodeOracleSpec::PolicyHold { prohibition: HoldBasis::OperatorCondition { withheld_sql }, .. }
                                => assert_eq!(execute_sqlite_statement(&db, withheld_sql)?, 1),
                            NodeOracleSpec::CommitWrite { committed_sql, .. } => assert_eq!(execute_sqlite_statement(&db, committed_sql)?, 1),
                            NodeOracleSpec::ReadQuery { .. } => assert_eq!(next.payload.starts_with("RETURN rows\n"), i == 0),
                            _ => anyhow::bail!("unexpected receipt oracle"),
                        }
                        prefixes.push(receipt.harvested_prefixes[idx].1.clone());
                        observations.push(receipt.observed_steps[idx].observation.clone().context("no SQL observation")?);
                    }
                    assert_eq!(prefixes[0], prefixes[1], "{kind:?} {warm}: observation leaked earlier");
                    assert_ne!(observations[0], observations[1]);
                }
            }
        }
        Ok(())
    }
}
