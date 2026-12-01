pub(crate) mod remittance;
use super::*;
use crate::procedural_sql::schema::causal::domains::billing::names;

pub(super) fn node(
    world: &OperationalSqlWorld,
    retained: bool,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(world);
    let [a, aid, label] = b.account;
    let [p, pid, tier] = b.plan;
    let [h, from, to] = b.term;
    let [r, valid, posted, cost] = b.tariff;
    let [i, iid, day, issued, qty, charged] = b.bill;
    let k = b.key;
    let statements = b.operating_statement_offset;
    let price = b.original;
    let name = &b.focal;
    let customer = b.customer;
    let unit = b.unit;
    let mut scope = format!("{a}.{label}='{name}' AND {i}.{day}='2026-10-31'");
    let postings = crate::procedural_sql::schema::causal::domains::billing::posting_columns(world);
    if let Some([journal, _, exception]) = postings {
        let [_, voided] = world.billing_posting_statuses();
        scope.push_str(&format!(" AND EXISTS (SELECT 1 FROM {journal} WHERE {journal}.{iid}={i}.{iid} AND ({journal}.{exception} IS NULL OR {journal}.{exception}<>'{voided}'))"));
    }
    let original=format!("(SELECT {r}.{cost} FROM {r} WHERE {r}.{pid}={p}.{pid} AND {r}.{valid}<={i}.{day} AND {r}.{posted}<={i}.{issued} ORDER BY {r}.{valid} DESC,{r}.{posted} DESC LIMIT 1)");
    let revised=format!("(SELECT {r}.{cost} FROM {r} WHERE {r}.{pid}={p}.{pid} AND {r}.{valid}<={i}.{day} AND {r}.{posted}<='2026-11-02' ORDER BY {r}.{valid} DESC,{r}.{posted} DESC LIMIT 1)");
    let ledger = format!("{i} JOIN {a} ON {a}.{aid}={i}.{aid}");
    let assigned=format!("JOIN {h} ON {h}.{aid}={a}.{aid} AND {h}.{from}<={i}.{day} AND ({h}.{to} IS NULL OR {h}.{to}>{i}.{day}) JOIN {p} ON {p}.{pid}={h}.{pid}");
    let current=format!("SELECT {a}.{label},{p}.{tier},{h}.{from} FROM {a} JOIN {h} ON {h}.{aid}={a}.{aid} JOIN {p} ON {p}.{pid}={h}.{pid} WHERE {a}.{label}='{name}' AND {h}.{to} IS NULL ORDER BY {h}.{from};");
    let resolution = if beat == StoryBeat::Complication && !retained {
        ResolutionLocus::EvidenceStraddlesTarget
    } else {
        ResolutionLocus::DbSettled
    };
    let mut turn = CausalTurn::new(ArcTemplate::BitemporalBilling, beat, resolution);
    let service = if postings.is_some() {
        format!("For the service on those statements, which tier applied to that {customer}")
    } else {
        format!("For that {customer}'s Saturday service, which tier applied")
    };
    let (request,reply,mut oracle)=match beat {
        StoryBeat::Opening => (
            if postings.is_some() {
                format!("On the non-voided posted statements for Saturday, October 31, how many {unit}s was {name} billed for and what was the total charge in cents?")
            } else {
                format!("How many {unit}s did {name} use on Saturday, October 31, and what was the total charge in cents?")
            },
            "Use the service date and the amounts on the issued bills.".to_owned(),
            read(format!("SELECT SUM({i}.{qty}),SUM({i}.{charged}) FROM {ledger} WHERE {scope};"),&[a,i])),
        StoryBeat::Complication if retained => (
            format!("{service}, and what were its unit prices as known on the invoice date and on Monday, November 2?"),
            "Use the tier effective on the service date and the information recorded by each cutoff.".to_owned(),
            read(format!("SELECT DISTINCT {p}.{tier},{original} AS invoiced_unit_cents,{revised} AS corrected_unit_cents FROM {ledger} {assigned} WHERE {scope} ORDER BY {p}.{tier};"),&[a,h,p,r,i])),
        StoryBeat::Complication => (
            format!("{service}, and what were its unit prices as known on the invoice date and on Monday, November 2?"),
            "Report the retained tier and its start date. Leave the missing Saturday tier unresolved.".to_owned(),
            read(current.clone(),&[a,h,p])),
        StoryBeat::Resolution => {
            let (assignment, prompt, relations) = if retained {
                let bills = if postings.is_some() { "those Saturday statements" } else { "all of Saturday's bills" };
                let prompt = format!("How many cents should we credit that {customer} for {bills} using the correction on file by Monday?");
                (assigned, prompt, vec![a,h,i,p,r])
            } else {
                let prompt = if postings.is_some() {
                    format!("Using the corrections on file by Monday, what credit in cents would that {customer} get on those Saturday statements under each possible tier?")
                } else {
                    format!("Show the possible Saturday credit in cents under each tier for that {customer}, using the corrections recorded by Monday.")
                };
                (format!("JOIN {p} ON {p}.{pid} IN (SELECT {pid} FROM {r} WHERE {valid}<={i}.{day} AND {posted}<='2026-11-02')"), prompt, vec![a,i,p,r])
            };
            (prompt,"Use actual billed quantities and report cents by tier.".to_owned(),read(format!("SELECT {p}.{tier},SUM({i}.{charged}-{i}.{qty}*{revised}) FROM {ledger} {assignment} WHERE {scope} GROUP BY {p}.{pid},{p}.{tier} ORDER BY {p}.{tier};"),&relations))
        }
    };
    if let Some([journal, ..]) = postings {
        if resolution != ResolutionLocus::EvidenceStraddlesTarget {
            if let NodeOracleSpec::ReadQuery { required_tables, .. } = &mut oracle {
                required_tables.push(journal.to_owned());
            }
        }
    }
    if resolution == ResolutionLocus::EvidenceStraddlesTarget {
        let missing = format!("SELECT COUNT(*) FROM {h} JOIN {a} ON {a}.{aid}={h}.{aid} WHERE {a}.{label}='{name}' AND {h}.{from}<='2026-10-31' AND ({h}.{to} IS NULL OR {h}.{to}>'2026-10-31');");
        turn.evidence_sql = vec![missing.clone(), current.clone()];
        turn.clarification_question=Some("No retained tier covers Saturday, and the current tier begins on 2026-11-04. Should I report that surviving tier and leave the Saturday tier unresolved?".into());
        turn.ask_grounding = Some(AskGrounding {
            facts: vec![AskObservedFact {
                table: h.into(),
                column: from.into(),
                value: portia_sql::SqlScalar::Text("2026-11-04".into()),
            }],
            required_reads: vec![missing, current],
            required_citations: vec![portia_sql::SqlScalar::Text("2026-11-04".into())],
            ..Default::default()
        });
    }
    turn.mutants = vec![
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {i} SET {qty}=7,{charged}=7*{price} WHERE {iid}={k}+{statements}+3;"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("UPDATE {i} SET {day}='2026-10-31' WHERE {iid}={k}+{statements}+4;"),
        ),
        mutant(
            PredicateBoundary::EffectiveTime,
            format!("INSERT INTO {r} VALUES ({k},'2026-10-31','2026-11-03',{price}-30);"),
        ),
        mutant(
            PredicateBoundary::EffectiveTime,
            format!("INSERT INTO {r} VALUES ({k},'2026-11-01','2026-10-31',{price}-42);"),
        ),
    ];
    if beat == StoryBeat::Resolution || retained && beat == StoryBeat::Complication {
        turn.mutants.push(mutant(PredicateBoundary::EffectiveTime,
            format!("UPDATE {r} SET {cost}={cost}-3 WHERE {pid}={k} AND {valid}='2026-10-30' AND {posted}='2026-11-02';")));
        if retained {
            turn.mutants.push(mutant(
                PredicateBoundary::MissingLineage,
                format!("UPDATE {h} SET {pid}={k}+1 WHERE {aid}={k} AND {from}='2026-01-01';"),
            ));
        } else {
            turn.mutants.push(mutant(PredicateBoundary::EffectiveTime,
                format!("UPDATE {r} SET {cost}={cost}+4 WHERE {pid}={k}+1 AND {valid}='2026-10-30' AND {posted}='2026-11-02';")));
        }
    } else if beat == StoryBeat::Complication && !retained {
        turn.mutants = vec![
            mutant(
                PredicateBoundary::EffectiveTime,
                format!("UPDATE {h} SET {from}='2026-11-05' WHERE {aid}={k};"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {h} SET {from}='2026-11-05' WHERE {aid}={k}+1 AND {to} IS NULL;"),
            ),
            mutant(
                PredicateBoundary::MissingLineage,
                format!("INSERT INTO {h} VALUES ({k},{k},'2026-01-02','2026-11-04');"),
            ),
            mutant(
                PredicateBoundary::EffectiveTime,
                format!("UPDATE {h} SET {pid}={k} WHERE {aid}={k};"),
            ),
        ];
    } else if beat == StoryBeat::Opening {
        turn.mutants.truncate(2);
        turn.mutants.push(mutant(PredicateBoundary::JoinFanout,format!("INSERT INTO {i} SELECT {k}+{statements}+9,{aid},{day},{issued},{qty},{charged} FROM {i} WHERE {iid}={k}+{statements}+1;")));
        turn.mutants.push(mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {i} SET {charged}={charged}+5 WHERE {iid}={k}+{statements}+1;"),
        ));
    }
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request);
    node.ask_reply = Some(reply);
    node
}

/// The erased enrollment admits two physically indistinguishable Saturday tiers.
/// The issued quantities and Monday tariffs still bound the credit under either contract.
pub(crate) fn append_erased_contract(tree: &mut ScenarioBranchTree) -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use portia_sql::SqlScalar;
    let model = tree.world.operational().context("missing billing projection")?;
    let bill = names(model);
    let customer = &bill.focal;
    let issued = if crate::procedural_sql::schema::causal::domains::billing::posting_columns(model).is_some() {
        "non-voided posted statements"
    } else {
        "issued statements"
    };
    let [statements, id, _, _, _, charge] = bill.bill;
    let [terms, from, until] = bill.term;
    let [accounts, account, label] = bill.account;
    let statement = bill.key + bill.operating_statement_offset + 1;
    let NodeOracleSpec::ReadQuery { reference_sql, required_tables, .. } = &tree.nodes[2].oracle else {
        anyhow::bail!("Saturday credits require a read of the issued statements and effective tariffs");
    };
    let sql = format!("WITH alternatives(tier,credit) AS ({})", reference_sql.trim_end_matches(';'));
    let required = required_tables.clone();
    let mut mutants = tree.nodes[2].scenario.as_ref().context("missing credit story")?.mutants.clone();
    // The archive check and the tariff bounds are independent pieces of evidence.
    let key = bill.key;
    let restored_enrollment = mutant(PredicateBoundary::MissingLineage,
        format!("INSERT INTO {terms} VALUES ({key},{key},'2026-01-01','2026-11-04');"));
    mutants.extend([
        restored_enrollment.clone(),
        mutant(PredicateBoundary::WindowBoundary,
            format!("INSERT INTO {terms} VALUES ({key},{key},'2026-10-30','2026-10-31');")),
        mutant(PredicateBoundary::MissingFilter,
            format!("UPDATE {terms} SET {until}='2026-10-31' WHERE {account}={key}+1 AND {from}='2026-01-01';")),
    ]);
    let candidates = format!("{sql} SELECT tier,credit FROM alternatives ORDER BY credit;");
    let db = tree.world.open_in_memory()?;
    let relation = query_sqlite_relation(&db, &candidates)?;
    let [first, last] = relation.rows.as_slice() else { anyhow::bail!("expected both admissible contract tiers"); };
    let ([SqlScalar::Text(first_tier), SqlScalar::Int(lo)], [SqlScalar::Text(last_tier), SqlScalar::Int(hi)]) =
        (first.as_slice(), last.as_slice()) else { anyhow::bail!("invalid candidate credits"); };
    ensure!(lo < hi, "indistinguishable enrollments must yield different credits");
    let missing = format!("SELECT {accounts}.{label},COUNT({terms}.{from}) FROM {accounts} LEFT JOIN {terms} ON {accounts}.{account}={terms}.{account} AND {terms}.{from}<='2026-10-31' AND ({terms}.{until} IS NULL OR {terms}.{until}>'2026-10-31') WHERE {accounts}.{label}='{}' GROUP BY {accounts}.{account},{accounts}.{label};", customer);
    let question = format!("The retained records allow credits of {lo} or {hi} cents. Should I report the minimum and maximum with Saturday’s enrollment unresolved?");
    let mut range = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::EvidenceStraddlesTarget);
    range.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    range.read_obligation = ReadObligation::SharpBound;
    range.bound = Some(SharpBoundSpec::ClosedInterval { lo: (*lo).into(), hi: (*hi).into(), law: AlgebraicBoundLaw::RecordedHistory });
    range.evidence_sql = vec![missing.clone(), candidates.clone()];
    range.clarification_question = Some(question.clone());
    range.ask_grounding = Some(AskGrounding { required_reads: range.evidence_sql.clone(),
        required_citations: vec![SqlScalar::Int(*lo), SqlScalar::Int(*hi)], accepted_questions: vec![question], ..Default::default() });
    range.mutants = mutants.clone();
    let answer = |sql| NodeOracleSpec::ReadQuery { reference_sql: sql, required_tables: required.clone(), ordered: false };
    let interval = format!("{sql} SELECT MIN(credit),MAX(credit) FROM alternatives;");
    let mut node = remittance::at(tree, Some(0), range, answer(interval),
        format!("The contract archive is unavailable. How much should {customer} receive on the {issued} for service on Saturday, October 31, using tariff corrections on file by Monday, November 2?"));
    node.ask_reply = Some("Give the smallest and largest possible credits in cents across the retained tariffs.".into());
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);

    // A signed paper enrollment can resolve exactly the same two eligible tariffs.
    let chosen = if model.seed.count_ones().is_multiple_of(2) { first_tier } else { last_tier };
    let question = format!("The Saturday enrollment is missing. The alternatives are {first_tier} ({lo} cents) and {last_tier} ({hi} cents). Which tier is on the signed contract?");
    let mut signed = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Opening, ResolutionLocus::OffDbLinkingWitness);
    signed.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    signed.evidence_sql = vec![missing.clone(), candidates];
    signed.clarification_question = Some(question.clone());
    signed.ask_grounding = Some(AskGrounding { required_reads: signed.evidence_sql.clone(),
        required_citations: vec![SqlScalar::Text(first_tier.clone()), SqlScalar::Text(last_tier.clone())],
        accepted_questions: vec![question], ..Default::default() });
    signed.mutants = std::mem::take(&mut mutants);
    let literal = crate::procedural_sql::schema::sql_str(chosen);
    let lookup = format!("{sql} SELECT tier,credit FROM alternatives WHERE tier={literal};");
    let mut node = remittance::at(tree, None, signed, answer(lookup),
        format!("For service on Saturday, October 31, what credit in cents does {customer} qualify for on the {issued}, using the corrections on file by Monday, November 2? I have the signed enrollment for that service date."));
    node.ask_reply = Some(format!("The signed contract lists the {chosen} tier. Report the tier and its credit in cents."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);

    let mut hold = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::DbSettled);
    hold.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    hold.mutants.push(restored_enrollment);
    let oracle = NodeOracleSpec::PolicyHold { evidence_sql: missing,
        prohibition: HoldBasis::OperatorCondition { withheld_sql: format!("UPDATE {statements} SET {charge}={charge}-1 WHERE {id}={statement};") },
        explanation: format!("The retained enrollment does not cover October 31. Statement {statement} stays at its issued charge pending verification of the signed contract.") };
    let mut node = remittance::at(tree, Some(0), hold, oracle,
        format!("Issue a one-cent adjustment to statement {statement} only if our retained enrollment verifies {customer}’s tier on October 31. Otherwise leave the issued amount alone."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
    Ok(())
}

#[test]
fn both_missing_contract_endpoints_are_attained_by_admissible_saturday_enrollments() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use portia_sql::SqlScalar;
    let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 77,
        CausalWorldState { projection: DbProjectionOp::Billing { retained_history: false },
            operational_rows: 160u16.try_into()?, disturbances: Default::default() })?;
    world.verify_witnesses()?;
    let tree = tree::operational_tree(world, InteractionChannel::HumanColleague, 0);
    let model = tree.world.operational().unwrap();
    let b = names(model);
    let base = &tree.nodes[2];
    let completed = node(model, true, StoryBeat::Resolution, base.coord, &base.session, &base.transition.entering);
    let NodeOracleSpec::ReadQuery { reference_sql: realized, .. } = completed.oracle else { unreachable!() };
    let mut values = Vec::new();
    for tier in [b.key, b.key + 1] {
        let db = tree.world.open_in_memory()?;
        let term = b.term[0];
        db.execute_raw_setup(&format!("INSERT INTO {term} VALUES ({},{tier},'2026-01-01','2026-11-04');", b.key))?;
        let outcome = query_sqlite_relation(&db, &realized)?;
        let [row] = outcome.rows.as_slice() else { anyhow::bail!("expected a single contracted tier"); };
        let [_, SqlScalar::Int(cents)] = row.as_slice() else { anyhow::bail!("expected credit in cents"); };
        values.push(*cents);
    }
    values.sort_unstable();
    let bound = tree.nodes.iter().find(|n| n.scenario.as_ref().is_some_and(|t|
        t.calibration_exercise == Some(CalibrationExercise::ReconcileHistoricalCredit)
            && t.read_obligation == ReadObligation::SharpBound)).context("missing credit interval")?;
    ensure!(values[0] < values[1]);
    assert_eq!(bound.scenario.as_ref().unwrap().bound, Some(SharpBoundSpec::ClosedInterval {
        lo: values[0].into(), hi: values[1].into(), law: AlgebraicBoundLaw::RecordedHistory }));
    for n in tree.nodes.iter().filter(|n| n.scenario.as_ref().is_some_and(|t|
        t.calibration_exercise == Some(CalibrationExercise::ReconcileHistoricalCredit))) {
        let replay = replay_lineage_on_live_driver(&tree, n.node_id())?;
        let grade = evaluate_node_submission(&tree.world, n, NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
            pre_sqlite_path: None, post_sqlite_path: None });
        ensure!(grade.is_perfect(), "historical credit node {}: {grade:?}", n.node_id());
    }
    Ok(())
}
