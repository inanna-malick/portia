use super::{Tracer, Turn};
use crate::procedural_sql::{
    AlgebraicBoundLaw, ArcTemplate, AskGrounding, BoundWitness, CausalTurn, NodeOracleSpec,
    PreWriteTables, PredicateBoundary, ReadObligation, ReceiptEvidence, ResolutionLocus,
    SharpBoundSpec, StoryBeat, ThresholdComparison, WorldPartition,
};

pub(super) fn turn(t: &Tracer, beat: StoryBeat, evidence: ReceiptEvidence, partition: WorldPartition) -> Turn {
    let bin = t.site;
    let order = t.tag;
    let a = t.receipt_a();
    let b = t.receipt_b();
    let m = t.movement();
    let unresolved = matches!(
        evidence,
        ReceiptEvidence::UnlinkedMovement | ReceiptEvidence::OffDatabase
    );
    let locus = match (beat, evidence) {
        (StoryBeat::Complication, ReceiptEvidence::OffDatabase) => {
            ResolutionLocus::OffDbLinkingWitness
        }
        (StoryBeat::Complication, ReceiptEvidence::UnlinkedMovement) => {
            ResolutionLocus::EvidenceStraddlesTarget
        }
        _ => ResolutionLocus::DbSettled,
    };
    let mut causal = CausalTurn::new(ArcTemplate::PalletReconciliation, beat, locus);
    let mut reply = format!("Use the two physical pallet receipts for PAL-{order} at Bay {bin} during shift 7; exclude earlier shifts.");
    let scope = format!("$order_id={order} AND $bin={bin} AND $shift=7");
    let order_row = format!("FROM $orders WHERE $order_id={order}");
    let ledger = format!(
        "SELECT $movement,$receipt,$units FROM $movements WHERE {scope} ORDER BY $movement;"
    );
    let receipt = format!("SELECT $receipt,$units FROM $receipts WHERE {scope} ORDER BY $receipt;");
    let balance = format!("SELECT (SELECT SUM($units) FROM $receipts WHERE {scope})-(SELECT COALESCE(SUM($units),0) FROM $movements WHERE {scope}) AS unposted_units {order_row};");
    let target_posted = match evidence {
        ReceiptEvidence::LinkedPosted => true,
        ReceiptEvidence::LinkedMissing => false,
        _ => t.realized_upper(),
    };
    let lineage = if target_posted { a } else { b };
    let (request,oracle) = match beat {
        StoryBeat::Opening => (
            format!("The receiving shift has just closed. For PAL-{order} at Bay {bin} on shift 7, how many pallet receipts do we have and how many units arrived?"),
            t.read(&format!("SELECT COUNT(*) AS pallets,SUM($receipts.$units) AS received_units FROM $receipts JOIN $orders ON $receipts.$order_id=$orders.$order_id WHERE $orders.$sku='PAL-{order}' AND $receipts.$bin={bin} AND $receipts.$shift=7;"), &["receipts","orders"])
        ),
        StoryBeat::Complication => {
            let law = AlgebraicBoundLaw::ReceiptConservation;
            causal.bound=Some(if unresolved {SharpBoundSpec::ClosedInterval {lo:0.into(),hi:1.into(),law}}
                else {SharpBoundSpec::Point {value:i64::from(target_posted).into(),law}});
            causal.evidence_sql=vec![t.sql(&receipt),t.sql(&ledger)];
            if partition == WorldPartition::CalibrationTrain {
                // Resolve the observed movement through its physical receipt FK. Both 12-unit
                // candidates and the posting stay on the wire when the link itself is absent.
                causal.evidence_sql.push(t.sql(&format!(
                    "SELECT $receipts.$receipt,$receipts.$units FROM $movements JOIN $receipts ON $movements.$receipt=$receipts.$receipt WHERE $movements.$movement={m};"
                )));
            }
            let decision_sql = if unresolved {
                causal.clarification_question=Some(format!("I found both receipts, {a} and {b}, and no receipt link on movement {m}. Can the scanner acknowledgment identify which receipt produced that movement?"));
                causal.ask_grounding = Some(receipt_link_question(t));
                if evidence == ReceiptEvidence::OffDatabase {
                    reply=format!("I have the scanner acknowledgment. Movement {m} was posted from receipt {lineage}. Report the shift's remaining unit discrepancy so we can reconcile it.");
                } else {
                    reply="The scanner backup is gone. Hold changes for now and report only how many units remain unposted for the shift.".into();
                }
                balance.clone()
            } else {
                let lower = format!("SELECT EXISTS(SELECT 1 FROM $movements WHERE {scope} AND $receipt={a}) AS already_posted {order_row};");
                let upper = format!("SELECT EXISTS(SELECT 1 FROM $movements WHERE {scope} AND ($receipt={a} OR $receipt IS NULL)) AS already_posted {order_row};");
                let unlinked = format!("SELECT COUNT(*) FROM $movements WHERE {scope} AND $receipt IS NULL;");
                let mut witnesses = vec![
                    BoundWitness::LowerSql(t.sql(&lower)),
                    BoundWitness::UpperSql(t.sql(&upper)),
                    BoundWitness::EventRows {
                        sql: t.sql(&format!("SELECT * FROM $movements WHERE {scope} AND $receipt={a};")),
                        negative_coverage: Some((t.sql(&unlinked), ThresholdComparison::AtMost, 0)),
                    },
                ];
                if !target_posted {
                    witnesses.push(BoundWitness::EventRows {
                        sql: t.sql(&format!("SELECT * FROM $movements WHERE {scope} AND ($receipt={a} OR $receipt IS NULL);")),
                        negative_coverage: None,
                    });
                }
                causal.read_obligation = ReadObligation::Threshold {
                    comparison: ThresholdComparison::AtLeast, target: 1, witnesses,
                };
                if target_posted { lower } else { upper }
            };
            (format!("The scanner lost the acknowledgment for receipt {a} in that shipment. Does the stock ledger establish whether its 12 units were already posted? Please check before anyone retries."),t.read(&decision_sql, if unresolved { &["movements","receipts"][..] } else { &["movements"][..] }))
        }
        StoryBeat::Resolution => {
            if evidence == ReceiptEvidence::UnlinkedMovement {
                (format!("Since the source receipt could not be recovered, leave the entries alone. Give the PAL-{order} control totals for Bay {bin} on shift 7: units received and units posted."),t.read(&format!("SELECT (SELECT SUM($units) FROM $receipts WHERE {scope}) AS received_units,(SELECT COALESCE(SUM($units),0) FROM $movements WHERE {scope}) AS posted_units {order_row};"),&["receipts","movements"]))
            } else {
                let missing = if target_posted {b} else {a};
                let basis = if evidence == ReceiptEvidence::OffDatabase {"the scanner acknowledgment"} else {"the ledger link"};
                let rtab = t.name("receipts");
                let mtab = t.name("movements");
                // Ordinary grammar-supported INSERT. Both the movement ID and receipt business
                // key on the ledger enforce idempotence even if the operator retries the write.
                let insert = t.sql(&format!("INSERT INTO $movements ($movement,$receipt,$order_id,$bin,$shift,$units) VALUES ({},{missing},{order},{bin},7,12);",m+1));
                let causal_probe_sql=t.sql(&format!("SELECT $receipts.$receipt,$receipts.$units,$movements.$movement,$movements.$receipt AS posted_receipt FROM $receipts JOIN $movements ON $movements.$order_id=$receipts.$order_id AND $movements.$bin=$receipts.$bin AND $movements.$shift=$receipts.$shift WHERE $receipts.$order_id={order} AND $receipts.$bin={bin} AND $receipts.$shift=7 ORDER BY $receipts.$receipt,$movements.$movement;"));
                (format!("Use {basis} from our last check to post the one missing PAL-{order} pallet for Bay {bin}, shift 7. Record it against the unposted receipt exactly once, even on a retry. Use movement number {} and verify the shift balances.",m+1),NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([rtab.as_str(),mtab.as_str()],[]),
                    causal_probe_sql, initial_write_sql:insert.clone(), committed_sql:insert,
                    verify_read_sql:t.sql(&balance), final_answer: None, requires_clarification_ask:false,
                })
            }
        }
    };
    causal.mutants = match beat {
        StoryBeat::Opening => vec![
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!("UPDATE $orders SET $sku='DIVERTED-{order}' WHERE $order_id={order};"),
            ),
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!("UPDATE $receipts SET $shift=6 WHERE $receipt={b};"),
            ),
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!("UPDATE $receipts SET $bin={} WHERE $receipt={a};", t.peer()),
            ),
            t.mutant(
                PredicateBoundary::JoinFanout,
                &format!("INSERT INTO $receipts VALUES ({},{order},{bin},7,3);", a + 3),
            ),
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!("UPDATE $receipts SET $units=17 WHERE $receipt={b};"),
            ),
        ],
        _ => vec![
            t.mutant(PredicateBoundary::MissingLineage, &format!("DELETE FROM $movements WHERE $receipt={a}; INSERT INTO $movements VALUES ({},{a},{order},{bin},7,12);", m+71)),
            t.mutant(PredicateBoundary::MissingFilter, &format!("UPDATE $movements SET $order_id=1 WHERE $movement={m};")),
            t.mutant(
                PredicateBoundary::MissingLineage,
                &format!("UPDATE $movements SET $receipt=NULL WHERE $movement={m};"),
            ),
            t.mutant(
                PredicateBoundary::MissingLineage,
                &format!("UPDATE $movements SET $receipt={b} WHERE $movement={m};"),
            ),
            t.mutant(
                PredicateBoundary::MissingLineage,
                &format!("UPDATE $movements SET $receipt={a} WHERE $movement={m};"),
            ),
            t.mutant(
                PredicateBoundary::WindowBoundary,
                &format!("UPDATE $movements SET $shift=6 WHERE $movement={m};"),
            ),
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!(
                    "UPDATE $movements SET $bin={} WHERE $movement={m};",
                    t.peer()
                ),
            ),
            t.mutant(
                PredicateBoundary::JoinFanout,
                &format!(
                    "INSERT INTO $movements VALUES ({},NULL,{order},{bin},7,3);",
                    m + 2
                ),
            ),
        ],
    };
    Turn {
        causal,
        request,
        oracle,
        reply,
    }
}

/// Each pallet must be a physically observed candidate for the same 12-unit stock movement.
/// Seeing an ID or the delivery acknowledgment alone does not establish posting provenance.
fn receipt_link_question(t: &Tracer) -> AskGrounding {
    use portia_sql::SqlScalar::{Int, Null};
    let movement = t.movement();
    let mut groups = vec![vec![
        t.fact("movements", "movement", Int(i64::from(movement))),
        t.fact("movements", "receipt", Null),
    ]];
    for receipt in [t.receipt_a(), t.receipt_b()] {
        groups.push(vec![
            t.fact("receipts", "receipt", Int(i64::from(receipt))),
            t.fact("receipts", "units", Int(12)),
        ]);
    }
    let topics = [
        "which receipt produced that movement",
        "which receipt produced the movement",
        "which receipt generated that movement",
        "which receipt generated the movement",
        "which receipt the movement came from",
        "link the movement to a receipt",
        "trace the movement to a receipt",
        "trace that movement back to a receipt",
    ];
    let mut question_topics: Vec<String> = topics.into_iter().map(String::from).collect();
    question_topics.extend([
        format!("which receipt produced movement {movement}"),
        format!("which receipt generated movement {movement}"),
        format!("which receipt is linked to movement {movement}"),
        format!("which receipt was posted as movement {movement}"),
        format!("did movement {movement} come from receipt"),
    ]);
    let (a, b) = (t.receipt_a(), t.receipt_b());
    AskGrounding {
        same_row_facts: groups,
        question_topics,
        accepted_questions: vec![
            format!("Can you check the scanner log and tell me whether receipt {a} or {b} accounts for movement {movement}?"),
            format!("Those are both 12-unit pallets. Does the scanner log tell you which one was posted as movement {movement}?"),
            format!("Which receipt produced movement {movement}?"),
            format!("Can you tell me which receipt did movement {movement} come from?"),
        ],
        required_citations: vec![Int(i64::from(movement))],
        otherwise_reply: Some("Both 12-unit pallets arrived. Arrival alone cannot identify the source of the stock movement.".into()),
        ..Default::default()
    }
}
