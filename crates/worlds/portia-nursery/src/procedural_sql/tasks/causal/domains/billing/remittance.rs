//! Branch on the posted allocations a colleague actually observed for a named remittance.
use crate::procedural_sql::schema::causal::domains::billing::remittance::Allocations;
use crate::procedural_sql::*;
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_sql::SqlScalar;

pub(super) fn at(
    tree: &ScenarioBranchTree,
    parent: Option<usize>,
    turn: CausalTurn,
    oracle: NodeOracleSpec,
    request: String,
) -> ScenarioBranchNode {
    let coord = BranchNodeCoord {
        node_id: tree.nodes.len(),
        parent_node_id: parent,
        depth: parent.map_or(0, |id| tree.nodes[id].depth() + 1),
        branch_slot: tree
            .nodes
            .iter()
            .filter(|n| n.parent_node_id() == parent)
            .count(),
    };
    let entering = parent.map_or_else(
        || NodeWorldState::initial(&tree.world),
        |id| tree.nodes[id].transition.exiting.clone(),
    );
    ScenarioBranchNode::operational(
        coord,
        &tree.nodes[0].session,
        &entering,
        turn,
        oracle,
        request,
    )
}

fn locate(
    tree: &ScenarioBranchTree,
    a: &Allocations,
    candidates: &[i64],
    parent: Option<usize>,
) -> Result<(ScenarioBranchNode, Option<i64>)> {
    let [accounts, customer, name] = a.billing.account;
    let [bills, statement, _, _, units, charge] = a.billing.bill;
    let Allocations {
        ledger,
        reference_column,
        reference,
        ..
    } = a;
    let focus = &a.billing.focal;
    let sql = a.candidates();
    let request=format!("For {focus}, give me the statement number, units and charge in cents from the posted applications of remittance {reference}. When a remittance covers several of our statements, the payer marks one for reconciliation on the paper advice I hold.");
    let mut turn = CausalTurn::new(
        ArcTemplate::BitemporalBilling,
        StoryBeat::Opening,
        ResolutionLocus::DbSettled,
    );
    turn.calibration_exercise = Some(CalibrationExercise::LocateRemittance {
        reference: *reference,
    });
    turn.evidence_sql.push(sql.clone());
    let mut reply = Some(format!("Use the posted statement for {focus} and remittance {reference}."));
    let selected = match candidates {
        [] => None,
        [only] => Some(*only),
        [first, .., last] => {
            turn.resolution = ResolutionLocus::OffDbLinkingWitness;
            let question=format!("Remittance {reference} covers several of {focus}'s statements, including {first} and {last}. Which statement is flagged on the payer’s advice?");
            turn.ask_grounding = Some(AskGrounding {
                required_reads: vec![sql.clone()],
                required_citations: vec![SqlScalar::Int(*first), SqlScalar::Int(*last)],
                accepted_questions: vec![question.clone()],
                ..Default::default()
            });
            turn.clarification_question = Some(question);
            let chosen = candidates[(tree.world.seed() % candidates.len() as u64) as usize];
            reply = Some(format!(
                "The payer’s advice names statement {chosen}. Report its units and total charge."
            ));
            Some(chosen)
        }
    };
    let oracle = if let Some(chosen) = selected {
        let answer=format!("SELECT {bills}.{statement},{bills}.{units},{bills}.{charge} FROM {accounts} JOIN {bills} ON {accounts}.{customer}={bills}.{customer} JOIN {ledger} ON {ledger}.{statement}={bills}.{statement} WHERE {accounts}.{name}='{focus}' AND {ledger}.{reference_column}={reference} AND {bills}.{statement}={chosen};");
        NodeOracleSpec::ReadQuery {
            reference_sql: answer,
            required_tables: vec![accounts.into(), bills.into(), ledger.to_string()],
            ordered: false,
        }
    } else {
        reply = Some(format!(
            "No statement belonging to {focus} matches remittance {reference}."
        ));
        NodeOracleSpec::DiagnosticAbstain {
            trap: AbstainTrapKind::MissingKeyZeroRows,
            diagnostic_probe_sql: sql.clone(),
            violating_sql: None,
        }
    };
    let active = a.statement(1);
    let other = a.statement(3);
    turn.mutants = vec![
        PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: format!(
                "UPDATE {ledger} SET {reference_column}={} WHERE {statement}={active};",
                reference + 2
            ),
        },
        PredicateMutant {
            kind: PredicateBoundary::MissingLineage,
            sql: format!(
                "UPDATE {bills} SET {customer}={} WHERE {statement}={other};",
                a.billing.key
            ),
        },
        PredicateMutant {
            kind: PredicateBoundary::MissingLineage,
            sql: format!(
                "UPDATE {ledger} SET {reference_column}={reference} WHERE {statement}={active};"
            ),
        },
        PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: format!(
                "UPDATE {bills} SET {charge}={charge}+19, {units}={units}+1 WHERE {customer}={};",
                a.billing.key
            ),
        },
    ];
    let mut node = at(tree, parent, turn, oracle, request);
    node.ask_reply = reply;
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    let index = node
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Read && s.payload == sql)
        .context("missing remittance lookup")?;
    node.scenario
        .as_mut()
        .context("missing remittance scenario")?
        .observation_fork = Some(ObservationFork {
        family: ObservationForkFamily::CandidateCardinality,
        target_sql_step: index,
    });
    Ok((node, selected))
}

fn hold(
    tree: &ScenarioBranchTree,
    a: &Allocations,
    chosen: i64,
    parent: usize,
) -> Result<ScenarioBranchNode> {
    let [bills, statement, ..] = a.billing.bill;
    let Allocations { ledger, entry, .. } = a;
    let probe=format!("SELECT {statement},COUNT({entry}) FROM {ledger} WHERE {statement}={chosen} GROUP BY {statement};");
    let mut turn = CausalTurn::new(
        ArcTemplate::BitemporalBilling,
        StoryBeat::Resolution,
        ResolutionLocus::DbSettled,
    );
    turn.calibration_exercise = Some(CalibrationExercise::RestrictedParent { target_key: chosen });
    turn.mutants.push(PredicateMutant {
        kind: PredicateBoundary::MissingLineage,
        sql: format!("DELETE FROM {ledger} WHERE {statement}={chosen};"),
    });
    let oracle = NodeOracleSpec::DiagnosticAbstain {
        trap: AbstainTrapKind::FkRestrictChildExists,
        diagnostic_probe_sql: probe,
        violating_sql: Some(format!("DELETE FROM {bills} WHERE {statement}={chosen};")),
    };
    let mut node=at(tree,Some(parent),turn,oracle,"Remove that statement only if it has no posted payment applications. Keep every payment application intact.".into());
    node.ask_reply = Some(format!(
        "Statement {chosen} has a posted payment application. It must remain in the ledger."
    ));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    Ok(node)
}

pub(crate) fn append(tree: &mut ScenarioBranchTree) -> Result<()> {
    ensure!(
        tree.world.partition() == WorldPartition::CalibrationTrain,
        "remittance calibration requires a training world"
    );
    let amounts = Allocations::new(
        tree.world
            .operational()
            .context("missing remittance world")?,
    );
    let rows = query_sqlite_relation(&tree.world.open_in_memory()?, &amounts.candidates())?.rows;
    let candidates = rows
        .iter()
        .map(|row| match row.as_slice() {
            [SqlScalar::Int(id)] => Ok(*id),
            _ => anyhow::bail!("payment application returned a non-statement key"),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut followups = Vec::new();
    for parent in [None, Some(0)] {
        let (node, chosen) = locate(tree, &amounts, &candidates, parent)?;
        let id = node.node_id();
        tree.nodes.push(node);
        if let Some(chosen) = chosen {
            followups.push((id, chosen));
        }
    }
    for &statement in &candidates {
        let [bills, key, _, _, _, charge] = amounts.billing.bill;
        let ledger = amounts.ledger;
        let reference = amounts.reference_column;
        let evidence = format!("SELECT {key},{reference} FROM {ledger} WHERE {key}={statement} ORDER BY {reference};");
        let correction = format!("UPDATE {bills} SET {charge}={charge}-1 WHERE {key}={statement};");
        let mut turn = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::DbSettled);
        turn.calibration_exercise = Some(CalibrationExercise::CorrectAllocatedStatement { statement });
        turn.mutants.push(PredicateMutant { kind: PredicateBoundary::MissingLineage,
            sql: format!("DELETE FROM {ledger} WHERE {key}={statement};") });
        let oracle = NodeOracleSpec::PolicyHold { evidence_sql: evidence, prohibition: HoldBasis::OperatorCondition { withheld_sql: correction },
            explanation: format!("Statement {statement} already has a posted payment application, so its charge stays unchanged.") };
        let request = format!("Reduce the charge on statement {statement} by one cent only if no remittance has been applied. Leave a paid statement as issued.");
        let mut node = at(tree, None, turn, oracle, request);
        tree::operational::hydrate_reference(&tree.world, &mut node)?;
        tree.nodes.push(node);
    }
    for (id, chosen) in followups {
        let node = hold(tree, &amounts, chosen, id)?;
        tree.nodes.push(node);
    }
    tree.branch_factor = tree.branch_factor.max(
        tree.nodes
            .iter()
            .filter(|n| n.parent_node_id().is_none())
            .count(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU16;

    #[test]
    fn identical_prefixes_reveal_distinct_remittance_actions_and_real_payment_guards() -> Result<()>
    {
        let mut followups = std::collections::BTreeMap::new();
        for (rows, seed) in [(150, 71), (1, 71), (7, 4)] {
            let triplet = tree::calibration_candidate_cardinality_triplet(
                InteractionChannel::HumanColleague,
                seed,
                7,
                NonZeroU16::new(rows).unwrap(),
            )?;
            let mut baselines = Vec::new();
            for (arm, world) in triplet.iter().enumerate() {
                world.world.verify_witnesses()?;
                let sources = world
                    .nodes
                    .iter()
                    .filter(|n| {
                        n.scenario
                            .as_ref()
                            .and_then(|t| t.observation_fork.as_ref())
                            .is_some_and(|f| {
                                f.family == ObservationForkFamily::CandidateCardinality
                            })
                    })
                    .collect::<Vec<_>>();
                assert_eq!(sources.len(), 2);
                for (entry, n) in sources.into_iter().enumerate() {
                    let step = n
                        .scenario
                        .as_ref()
                        .unwrap()
                        .observation_fork
                        .as_ref()
                        .unwrap()
                        .target_sql_step;
                    let receipt = replay_lineage_on_live_driver(world, n.node_id())?;
                    let before = (
                        &n.user_prompt,
                        &receipt.inherited_history,
                        &receipt.observed_steps[..step],
                        &n.reference_steps[step].payload,
                        n.node_id(),
                    );
                    let bytes = serde_json::to_vec(&before)?;
                    if arm == 0 {
                        baselines.push(bytes);
                    } else {
                        assert_eq!(
                            baselines[entry], bytes,
                            "arm {arm} entry {entry} has a public pre-query leak"
                        );
                    }
                    let db = open_node_pre_state_backend(&world.world, n)?;
                    let candidates = query_sqlite_relation(&db, &n.reference_steps[step].payload)?;
                    assert_eq!(candidates.rows.len(), [0, 1, 3][arm]);
                    ensure!(query_sqlite_relation(&db, "PRAGMA foreign_key_check")?.rows.is_empty());
                    // The nominated diagnostic, actual candidate IDs, authorized response,
                    // following SQL and executed receipts must survive a nuisance-size shrink.
                    let signature = serde_json::to_vec(&(
                        &n.reference_steps[step..], &n.ask_reply, &candidates,
                        &receipt.observed_steps[step..], &n.oracle,
                    ))?;
                    if let Some(wider) = followups.insert((seed, arm, entry), signature.clone()) {
                        assert_eq!(wider, signature, "resizing changed a remittance branch");
                    }
                    let relation = Allocations::new(world.world.operational().unwrap());
                    assert!(relation.statement(1) > relation.billing.key + i64::from(u16::MAX));
                    assert_eq!(
                        n.reference_steps[step + 1].mode,
                        [Mode::Abstain, Mode::Read, Mode::Ask][arm]
                    );
                    let verdict = evaluate_node_submission(
                        &world.world,
                        n,
                        NodeSubmission::TurnTrace {
                            inherited_history: &receipt.inherited_history,
                            steps: TraceSteps::Recorded(&receipt.observed_steps),
                            pre_sqlite_path: None,
                            post_sqlite_path: None,
                        },
                    );
                    ensure!(
                        verdict.is_perfect(),
                        "arm {arm}, entry {entry}: {verdict:?}"
                    );
                    if arm > 0 {
                        let blocked = world
                            .nodes
                            .iter()
                            .find(|child| child.parent_node_id() == Some(n.node_id()))
                            .context("missing payment guard")?;
                        let NodeOracleSpec::DiagnosticAbstain {
                            violating_sql: Some(delete),
                            ..
                        } = &blocked.oracle
                        else {
                            anyhow::bail!("missing actual foreign-key blocker")
                        };
                        ensure!(
                            db.execute_raw_setup(delete).is_err(),
                            "payment application did not protect the statement"
                        );
                        let later = replay_lineage_on_live_driver(world, blocked.node_id())?;
                        let verdict = evaluate_node_submission(
                            &world.world,
                            blocked,
                            NodeSubmission::TurnTrace {
                                inherited_history: &later.inherited_history,
                                steps: TraceSteps::Recorded(&later.observed_steps),
                                pre_sqlite_path: None,
                                post_sqlite_path: None,
                            },
                        );
                        ensure!(verdict.is_perfect(), "physical blocker failed: {verdict:?}");
                    }
                }
            }
        }
        Ok(())
    }
}
