//! Alternative answers exercise the normal SQLite driver, its journal, and the room grader.
use crate::procedural_sql::schema::causal::tracers::Tracer;
use crate::procedural_sql::{
    evaluate_node_submission_with_ancestry, open_node_pre_state_backend, query_sqlite_relation,
    replay_lineage_on_live_driver, tree::try_operational_tree, CausalWorldState, DbProjectionOp,
    DispatchFrontier, InteractionChannel, NodeEvalVerdict, NodeOracleSpec, NodeSubmission,
    ProceduralSqlWorld, ReceiptEvidence, ScenarioBranchTree, TraceSteps, WorldPartition,
};
use portia_core::Mode;

fn tree(projection: DbProjectionOp) -> ScenarioBranchTree {
    let world = ProceduralSqlWorld::try_from_causal(
        WorldPartition::HeldOutEval,
        72,
        CausalWorldState {
            projection,
            disturbances: Default::default(),
            operational_rows: 160u16.try_into().unwrap(),
        },
    )
    .unwrap();
    try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap()
}

fn reference(tree: &ScenarioBranchTree, room: usize) -> &str {
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &tree.nodes[room].oracle else {
        panic!("expected a read room")
    };
    reference_sql.trim_end_matches(';')
}

fn grade(
    tree: &ScenarioBranchTree,
    room: usize,
    preserve_ask: bool,
    reads: &[&str],
) -> NodeEvalVerdict {
    let mut attempted = tree.clone();
    let steps = &mut attempted.nodes[room].reference_steps;
    let last = steps.iter().rposition(|s| s.mode == Mode::Read).unwrap();
    let template = steps[last].clone();
    let pos = if preserve_ask {
        steps.remove(last);
        last
    } else {
        steps.retain(|s| s.mode != Mode::Read && s.mode != Mode::Ask);
        steps.iter().position(|s| s.mode == Mode::Result).unwrap()
    };
    steps.splice(
        pos..pos,
        reads.iter().map(|sql| {
            let mut step = template.clone();
            step.payload = sql.to_string();
            step
        }),
    );
    let db = open_node_pre_state_backend(&tree.world, &tree.nodes[room]).unwrap();
    let visible = query_sqlite_relation(&db, reads.last().unwrap()).unwrap();
    let selector = if visible.rows.is_empty() {
        "empty"
    } else {
        "rows"
    };
    let result = steps
        .iter_mut()
        .find(|step| step.mode == Mode::Result)
        .unwrap();
    result.payload = format!(
        "RETURN {selector}\nSummary: These are the verified figures for the requested scope."
    );
    let replay = replay_lineage_on_live_driver(&attempted, room).unwrap();
    evaluate_node_submission_with_ancestry(
        &tree.world,
        &tree.nodes[room],
        NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&replay.observed_steps),
            inherited_history: &replay.inherited_history,
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
        &tree.ancestors_of(room).unwrap(),
    )
}

fn expect(tree: &ScenarioBranchTree, room: usize, keep_ask: bool, reads: &[&str], passes: bool) {
    let verdict = grade(tree, room, keep_ask, reads);
    assert_eq!(verdict.is_perfect(), passes, "{reads:?}: {verdict:?}");
}

fn dispatch_scope(t: &Tracer) -> String {
    t.sql(&format!("FROM $events e JOIN $runs r ON e.$run=r.$run WHERE r.$site={} AND r.$shift=7 AND e.$source='$carrier' AND e.$kind='$miss' AND e.$valid_min>=0 AND e.$valid_min<360",t.tag))
}

#[test]
fn two_misses_admit_an_existence_count_and_actual_event_rows() {
    let mut tree = tree(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging,
        observed_miss: true,
    });
    let t = Tracer::from_world(tree.world.operational().unwrap());
    tree.nodes[1]
        .scenario
        .as_mut()
        .unwrap()
        .before_turn_sql
        .push(t.sql(&format!(
            "INSERT INTO $events VALUES ({},{},'$carrier','$miss',81,85);",
            u32::from(t.rows) + 19,
            t.rows
        )));
    let scope = dispatch_scope(&t);
    let count = format!("SELECT COUNT(*) {scope}");
    let db = open_node_pre_state_backend(&tree.world, &tree.nodes[1]).unwrap();
    assert_eq!(
        query_sqlite_relation(&db, &count).unwrap().rows,
        vec![vec![portia_sql::SqlScalar::Int(2)]]
    );
    expect(&tree, 1, false, &[reference(&tree, 1)], true);
    expect(&tree, 1, false, &[&count], true);
    let rows = format!(
        "SELECT {} {scope}",
        t.sql("e.$event AS event_key,r.$run,e.$valid_min")
    );
    expect(&tree, 1, false, &[&rows], true);
    let cte = format!("WITH hits(ticket,roster,minute) AS ({rows}) SELECT ticket AS identifier,roster,minute FROM hits");
    expect(&tree, 1, false, &[&cte], true);
    let nested_fabrication = format!("WITH hits(ticket,roster,minute) AS ({rows}) SELECT {} AS event_key,roster,minute FROM hits", t.rows);
    expect(&tree, 1, false, &[&nested_fabrication], false);
    let faked = format!(
        "SELECT {},{} AS event_key,e.{} {scope}",
        t.rows,
        t.rows,
        t.name("run")
    );
    expect(&tree, 1, false, &[&faked], false);
    expect(&tree, 1, false, &[&format!("SELECT NULL {scope}")], false);
    let all_sources = count.replace(&t.sql(" AND e.$source='$carrier'"), "");
    expect(&tree, 1, false, &[&all_sources], false);
    let outside_window = count.replace(&t.sql(" AND e.$valid_min>=0"), "");
    expect(&tree, 1, false, &[&outside_window], false);
}

#[test]
fn reporting_no_misses_requires_observed_certification_for_this_carrier_site_and_shift() {
    let complete = tree(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::ShiftComplete,
        observed_miss: false,
    });
    let t = Tracer::from_world(complete.world.operational().unwrap());
    let count = format!("SELECT COUNT(*) {}", dispatch_scope(&t));
    let frontier = t.sql(&format!("SELECT $through_min FROM $frontiers WHERE $site={} AND $shift=7 AND $source='$carrier' AND $certified=1",t.tag));
    expect(&complete, 1, false, &[&count], false);
    expect(&complete, 1, false, &[&frontier, &count], true);
    let row = format!("SELECT e.{} {}", t.name("event"), dispatch_scope(&t));
    expect(&complete, 1, false, &[&frontier, &row], true);
    let peer_frontier = frontier.replace(&t.tag.to_string(), &t.peer().to_string());
    expect(&complete, 1, false, &[&peer_frontier, &count], false);
    let other_shifts = frontier.replace(&t.sql("$shift=7"), &t.sql("$shift>=7"));
    expect(&complete, 1, false, &[&other_shifts, &count], false);
    let co_returned = format!(
        "SELECT ({frontier}) AS through_min, ({count}) AS misses FROM {} WHERE {}={}",
        t.name("sites"),
        t.name("site"),
        t.tag
    );
    expect(&complete, 1, false, &[&co_returned], true);
    let cross_shift = frontier.replace(&t.sql("$shift=7"), &t.sql("$shift IN (7,8)"));
    let wrong_cutoff = format!("{cross_shift} ORDER BY {} DESC LIMIT 1", t.name("through_min"));
    expect(&complete, 1, false, &[&frontier, &co_returned.replace(&frontier, &wrong_cutoff)], false);
    let minute = t.name("through_min");
    let max_frontier = frontier.replacen(&format!("SELECT {minute}"), &format!("SELECT MAX({minute})"), 1);
    let max_context = co_returned.replace(&frontier, &max_frontier);
    expect(&complete, 1, false, &[&max_context], true);
    expect(&complete, 1, false, &[&max_context.replace(&format!("MAX({minute})"), &format!("MAX({minute})+1"))], false);
    expect(&complete, 1, false, &[&max_context.replace(&t.sql("$shift=7"), &t.sql("$shift>=7"))], false);
    let partial = tree(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging,
        observed_miss: false,
    });
    for (tree, minute) in [(&complete, 360), (&partial, 100)] {
        let db = open_node_pre_state_backend(&tree.world, &tree.nodes[1]).unwrap();
        assert_eq!(
            query_sqlite_relation(&db, &frontier).unwrap().rows,
            vec![vec![portia_sql::SqlScalar::Int(minute)]]
        );
        assert_eq!(
            query_sqlite_relation(&db, &count).unwrap().rows,
            vec![vec![portia_sql::SqlScalar::Int(0)]]
        );
    }
    // The partial room requires the operator's scope decision before any result.
    assert!(matches!(
        partial.nodes[1].oracle,
        NodeOracleSpec::ReadQuery { .. }
    ));
    expect(&partial, 1, false, &[&frontier, &count], false);
}

#[test]
fn receipt_rows_require_the_requested_shipment_and_rule_out_null_provenance() {
    let missing = tree(DbProjectionOp::Receiving {
        evidence: ReceiptEvidence::LinkedMissing,
    });
    let t = Tracer::from_world(missing.world.operational().unwrap());
    let scope = t.sql(&format!(
        "FROM $movements WHERE $order_id={} AND $bin={} AND $shift=7",
        t.tag, t.site
    ));
    let receipt = t.name("receipt");
    let matched = format!(
        "SELECT {} AS movement_key,{receipt},{} {scope} AND {receipt}={}",
        t.name("movement"),
        t.name("units"),
        t.receipt_a()
    );
    let unlinked = format!("SELECT COUNT(*) {scope} AND {receipt} IS NULL");
    expect(&missing, 1, false, &[&matched], false);
    expect(&missing, 1, false, &[&unlinked, &matched], true);
    // The full movement page displays the nullable receipt link, its primary key,
    // and every shipment scope column. Its records suffice to count unlinked moves.
    let fields = t.sql("$movement,$receipt,$order_id,$bin,$shift");
    let ledger = format!("SELECT {fields} {scope} ORDER BY {} LIMIT 25", t.name("movement"));
    let decision = format!("SELECT COUNT(*)=1 {scope} AND {receipt}={}", t.receipt_a());
    expect(&missing, 1, false, &[&ledger, &decision], true);
    for bad in [
        ledger.replace(&fields, &fields.replace(&t.name("receipt"), "NULL")),
        ledger.replace(&fields, &fields.replace(&t.name("movement"), "0")),
        ledger.replace(&fields, &t.sql("$movement,$receipt,$order_id,$shift")),
        ledger.replace(" ORDER BY", &format!(" AND {receipt} IS NOT NULL ORDER BY")),
        ledger.replace("LIMIT 25", "LIMIT 1"),
        ledger.replace(&format!("{}=7", t.name("shift")), &format!("{}=6", t.name("shift"))),
    ] {
        assert!(matches!(grade(&missing, 1, false, &[&bad, &decision]),
            NodeEvalVerdict::Failed { failure: crate::procedural_sql::OracleFailure::ResultMismatch }), "{bad}");
    }
    let tallies = format!("SELECT COUNT(*) AS matches, CAST(COUNT(*)>0 AS INTEGER) AS posted {scope} AND {receipt}={}", t.receipt_a());
    expect(&missing, 1, false, &[&ledger, &tallies], true);
    expect(&missing, 1, false, &[&ledger, &tallies.replace("COUNT(*)>0", "COUNT(*)=0")], false);
    expect(&missing, 1, false, &[&ledger, &tallies.replace(&format!("AND {receipt}={}", t.receipt_a()), "")], false);
    let null_equality = unlinked.replace("IS NULL", "= NULL");
    expect(&missing, 1, false, &[&null_equality, &matched], false);
    let possible = format!(
        "SELECT * {scope} AND ({receipt}={} OR {receipt} IS NULL)",
        t.receipt_a()
    );
    expect(&missing, 1, false, &[&possible], true);
    let wrong_receipt = possible.replace(&t.receipt_a().to_string(), &t.receipt_b().to_string());
    expect(&missing, 1, false, &[&wrong_receipt], false);
    let posted = tree(DbProjectionOp::Receiving {
        evidence: ReceiptEvidence::LinkedPosted,
    });
    expect(&posted, 1, false, &[&matched], true);
    expect(&posted, 1, false, &[&tallies], true);
    for input in ["1".into(), "'movement'".into(), t.name("movement")] {
        let count = tallies.replace("COUNT(*)", &format!("COUNT({input})"));
        expect(&missing, 1, false, &[&ledger, &count], true);
        expect(&posted, 1, false, &[&count], true);
        expect(&missing, 1, false, &[&ledger, &count.replace(">0", "=0")], false);
    }
    for input in ["NULL", "DISTINCT 1"] {
        let count = tallies.replace("COUNT(*)", &format!("COUNT({input})"));
        expect(&posted, 1, false, &[&count], false);
    }
    // The real receipt key can have zero or one matching movement. The count
    // and its Boolean still have different meanings through projection wrappers.
    for correct in [true, false] {
        let test = if correct { ">0" } else { "=0" };
        let case = tallies.replace("CAST(COUNT(*)>0 AS INTEGER)",
            &format!("CASE WHEN COUNT(*){test} THEN 1 ELSE 0 END"));
        let outer = format!("SELECT * FROM ({})", tallies.replace(">0", test));
        let cte = format!("WITH scores(n, flag) AS ({case}) SELECT flag AS decision,n AS total FROM scores");
        for sql in [case, outer, cte] {
            for (tree, reads) in [(&missing, vec![ledger.as_str(), &sql]), (&posted, vec![sql.as_str()])] {
                expect(tree, 1, false, &reads, correct);
            }
        }
    }
    for sql in [
        tallies.replace("CAST(COUNT(*)>0 AS INTEGER)", "COUNT(*)"),
        tallies.replace("CAST(COUNT(*)>0 AS INTEGER)", "0"),
        tallies.replace("CAST(COUNT(*)>0 AS INTEGER) AS posted",
            "CAST(COUNT(*)=0 AS INTEGER) AS posted, 7 AS shift"),
    ] {
        expect(&missing, 1, false, &[&ledger, &sql], false);
    }
    let receipt_rows = t.sql(&format!("SELECT $receipt,$order_id,$bin,$shift FROM $receipts WHERE $order_id={} AND $bin={} AND $shift=7", t.tag, t.site));
    let scoped_pair = t.sql(&format!("SELECT COUNT(*) AS matches, COUNT(*)>0 AS posted, 7 AS shift FROM $receipts x JOIN $movements m ON x.$receipt=m.$receipt AND x.$order_id=m.$order_id AND x.$bin=m.$bin AND x.$shift=m.$shift WHERE x.$order_id={} AND x.$bin={} AND x.$shift=7 AND x.$receipt={}", t.tag, t.site, t.receipt_a()));
    expect(&missing, 1, false, &[&ledger, &receipt_rows, &scoped_pair], true);
    expect(&missing, 1, false, &[&ledger, &scoped_pair], false);
    let only_peer = format!("{receipt_rows} AND {receipt}={}", t.receipt_b());
    expect(&missing, 1, false, &[&ledger, &only_peer, &scoped_pair], false);
    for wrong in [scoped_pair.replace(">0", "=0"), scoped_pair.replace("7 AS shift", "6 AS shift")] {
        expect(&missing, 1, false, &[&ledger, &receipt_rows, &wrong], false);
    }
    let other_orders = matched.replace(
        &t.sql(&format!("$order_id={}", t.tag)),
        &t.sql("$order_id>0"),
    );
    expect(&posted, 1, false, &[&other_orders], false);
    let fake = format!(
        "SELECT {} AS movement_key,{receipt},{} {scope} AND {receipt}={}",
        t.movement(),
        t.name("units"),
        t.receipt_a()
    );
    expect(&posted, 1, false, &[&fake], false);
}

#[test]
fn sharp_intervals_accept_swapped_columns_and_labelled_rows() {
    let tree = tree(DbProjectionOp::CohortRollup {
        window_scoped_cap: true,
    });
    let refq = reference(&tree, 1);
    let bounds = format!("WITH bounds(lo,hi) AS ({refq})");
    let reversed = format!("{bounds} SELECT hi AS upper,lo AS lower FROM bounds");
    let long = format!("{bounds} SELECT 'upper' AS bound_type, hi AS value FROM bounds UNION ALL SELECT 'lower',lo FROM bounds");
    expect(&tree, 1, true, &[&reversed], true);
    expect(&tree, 1, true, &[&long], true);
    for (lower, upper) in [
        ("lower bound", "upper bound"), ("límite inferior", "límite superior"),
        ("borne inférieure", "borne supérieure"), ("Untergrenze", "Obergrenze"),
        ("минимум", "максимум"), ("下限", "上限"), ("最小值", "最大值"),
        ("batas bawah", "batas atas"),
    ] {
        let local = long.replace("'lower'", &format!("'{lower}'")).replace("'upper'", &format!("'{upper}'"));
        expect(&tree, 1, true, &[&local], true);
    }
    for swapped in ["hi AS min_visitors,lo AS max_visitors", "hi AS a,lo AS b"] {
        expect(&tree, 1, true, &[&format!("{bounds} SELECT {swapped} FROM bounds")], false);
    }

    expect(
        &tree,
        1,
        true,
        &[&format!(
            "{bounds} SELECT hi AS lower, lo AS upper FROM bounds"
        )],
        false,
    );
    expect(
        &tree,
        1,
        true,
        &[&long.replace("'lower',lo", "'lower',hi")],
        false,
    );
    expect(
        &tree,
        1,
        true,
        &[&format!("{bounds} SELECT lo,lo FROM bounds")],
        false,
    );
}

#[test]
fn point_and_threshold_results_accept_one_stable_target_among_context_columns() {
    let tree = tree(DbProjectionOp::Cohort {
        unfinished_jobs: false,
    });
    for room in [1, 2] {
        let refq = reference(&tree, room);
        let with_count = refq.replacen("SELECT ", "SELECT COUNT(*) AS population, ", 1);
        expect(&tree, room, true, &[&with_count], true);
        let duplicated =
            format!("WITH observed(v) AS ({refq}) SELECT v AS a, v AS b FROM observed");
        expect(&tree, room, true, &[&duplicated], false);
        let base = if room == 1 { 120 } else { 1 };
        let switching = format!("WITH observed(v) AS ({refq}) SELECT CASE WHEN v={base} THEN v ELSE -1 END AS a, CASE WHEN v={base} THEN -1 ELSE v END AS b FROM observed");
        expect(&tree, room, true, &[&switching], false);
        let wrong = format!("WITH observed(v) AS ({refq}) SELECT v+30 AS spurious FROM observed");
        expect(&tree, room, true, &[&wrong], false);
    }
}

#[test]
fn grounded_decision_labels_must_track_both_threshold_outcomes() {
    let mut tree = tree(DbProjectionOp::Cohort {
        unfinished_jobs: true,
    });
    let b = crate::procedural_sql::schema::causal::domains::jobs::names(
        tree.world.operational().unwrap(),
    );
    let [deploy, key, tag, clock] = b.release;
    let [lease, lease_id] = b.lease;
    let [jobs, job_id, start, end] = b.run;
    let scope = format!("FROM {deploy} d LEFT JOIN {lease} l ON l.{key}=d.{key} LEFT JOIN {jobs} j ON j.{lease_id}=l.{lease_id} WHERE d.{tag}='{}'", b.scope);
    // The public jobs solver uses separate branches for a disproved target,
    // a finished cohort, and an unresolved target. It never selects the teacher predicate.
    let actual = format!("SELECT CASE WHEN TOTAL(CASE WHEN j.{end} IS NOT NULL THEN j.{end}-j.{start} WHEN j.{job_id} IS NOT NULL THEN MAX(0,d.{clock}-j.{start}) ELSE 0 END) > 120*COUNT(j.{job_id}) THEN 'no' WHEN COUNT(j.{job_id})=COUNT(j.{end}) THEN 'yes' ELSE 'undetermined' END AS meets_target {scope}");
    expect(&tree, 2, true, &[&actual], true);
    let localized = actual.replace("'no'", "'non'").replace("'yes'", "'oui'");
    expect(&tree, 2, true, &[&localized], true);
    for invalid in [
        actual.replace("'no'", "'yes'"),
        actual.replace("'yes'", "'undetermined'"),
        actual.replace("'yes'", "'true'"),
        format!("SELECT COUNT(*), 'no' AS meets_target {scope}"),
    ] {
        expect(&tree, 2, true, &[&invalid], false);
    }
    // With no yes-producing world left even the right base label is unconfirmed.
    tree.nodes[2].scenario.as_mut().unwrap().mutants.truncate(1);
    let numeric = actual.replace("'no'", "0").replace("'yes'", "1");
    expect(&tree, 2, true, &[&numeric], false);
    expect(&tree, 2, true, &[&actual], false);
}

#[test]
fn an_existence_witness_accepts_one_real_event_but_rejects_a_truncated_cursor() {
    let mut tree = tree(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging,
        observed_miss: true,
    });
    let t = Tracer::from_world(tree.world.operational().unwrap());
    let seed_rows = (0..70)
        .map(|i| {
            format!(
                "({},{},'$carrier','$miss',81,85)",
                u32::from(t.rows) + 1000 + i,
                t.rows
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    tree.nodes[1]
        .scenario
        .as_mut()
        .unwrap()
        .before_turn_sql
        .push(t.sql(&format!("INSERT INTO $events VALUES {seed_rows}")));
    let rows = format!(
        "SELECT e.{} {} ORDER BY e.{}",
        t.name("event"),
        dispatch_scope(&t),
        t.name("event")
    );
    expect(&tree, 1, false, &[&rows], false);
    expect(&tree, 1, false, &[&format!("{rows} LIMIT 1")], true);
}

#[test]
fn a_verified_mean_cannot_be_changed_in_the_recorded_result_at_the_target_boundary() {
    let tree = tree(DbProjectionOp::Cohort {
        unfinished_jobs: false,
    });
    let mut replay = replay_lineage_on_live_driver(&tree, 1).unwrap();
    let crate::procedural_sql::ObservedTurnStep::Result { payload, .. } =
        &mut replay.observed_steps.last_mut().unwrap().action
    else {
        panic!("driver result")
    };
    let (field, value) = payload.rows[0].iter().next().unwrap();
    assert!(value.key_eq(&portia_sql::SqlScalar::Int(120)));
    let forged = portia_sql::SqlScalar::try_from(serde_json::json!(120.0000001)).unwrap();
    payload.rows[0] = vec![(field.to_owned(), forged)].try_into().unwrap();
    let verdict = evaluate_node_submission_with_ancestry(
        &tree.world,
        &tree.nodes[1],
        NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&replay.observed_steps),
            inherited_history: &replay.inherited_history,
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
        &tree.ancestors_of(1).unwrap(),
    );
    assert!(!verdict.is_perfect(), "{verdict:?}");
}

#[test]
fn empty_receipts_have_zero_received_units_under_sku_diversion() {
    let mut tree = tree(DbProjectionOp::Receiving { evidence: ReceiptEvidence::LinkedPosted });
    let t = Tracer::from_world(tree.world.operational().unwrap());
    let steps = &mut tree.nodes[0].reference_steps;
    let last_probe = steps.iter().rposition(|s| s.mode == Mode::Probe).unwrap();
    let mut bin_probe = steps[last_probe].clone();
    bin_probe.payload = t.sql("DESCRIBE $bins;");
    steps.insert(last_probe + 1, bin_probe);

    let source = t.sql(&format!(
        "FROM $receipts r JOIN $orders o ON o.$order_id=r.$order_id JOIN $bins b ON b.$bin=r.$bin WHERE o.$sku='PAL-{0}' AND b.$label='Bay {1}' AND r.$shift=7",
        t.tag, t.site
    ));
    let units = t.name("units");
    let total = format!("SELECT COUNT(*), COALESCE(SUM(r.{units}),0) AS units_received {source}");
    let grade_root = |query: &str| grade(&tree, 0, false, &[query]);
    assert_eq!(grade_root(&total), NodeEvalVerdict::Perfect);
    assert_eq!(grade_root(&format!("SELECT COUNT(*), TOTAL(r.{units}) {source}")), NodeEvalVerdict::Perfect);
    for wrong in [
        format!("SELECT COUNT(*), COALESCE(SUM(r.{units}),1) {source}"),
        format!("SELECT COUNT(*), NULLIF(SUM(r.{units}),24) {source}"),
        format!("SELECT COUNT(*), 0 {source}"),
        format!("SELECT 2, COALESCE(SUM(r.{units}),0) {source}"),
    ] {
        assert!(matches!(grade_root(&wrong), NodeEvalVerdict::Failed {
            failure: crate::procedural_sql::OracleFailure::ResultMismatch
        }), "{wrong}");
    }

    let db = open_node_pre_state_backend(&tree.world, &tree.nodes[0]).unwrap();
    let empty = query_sqlite_relation(&db, "SELECT 0, NULL").unwrap();
    let zero = query_sqlite_relation(&db, "SELECT 0, 0").unwrap();
    let complication = tree.nodes[1].scenario.as_ref().unwrap();
    assert!(!super::equivalent_empty_receipt_totals(complication, &empty, &zero));
    let billing = self::tree(DbProjectionOp::Billing { retained_history: true });
    let billing_opening = billing.nodes[0].scenario.as_ref().unwrap();
    assert!(!super::equivalent_empty_receipt_totals(billing_opening, &empty, &zero));
    assert!(!super::physically_equal(&empty, &zero, false));
}

#[test]
fn retained_assignment_accepts_total_credit_and_missing_assignment_requires_each_tier() {
    for retained_history in [true, false] {
        let tree = tree(DbProjectionOp::Billing { retained_history });
        let reference = reference(&tree, 2);
        let total = format!("WITH credits(tier, amount) AS ({reference}) SELECT SUM(amount) FROM credits");
        expect(&tree, 2, false, &[reference], true);
        expect(&tree, 2, false, &[&total], retained_history);

        let db = open_node_pre_state_backend(&tree.world, &tree.nodes[2]).unwrap();
        let base = query_sqlite_relation(&db, &total).unwrap().rows;
        let [portia_sql::SqlScalar::Int(amount)] = base[0].as_slice() else {
            panic!("expected scalar credit")
        };
        let constant = format!("WITH credits(tier, amount) AS ({reference}) SELECT {amount} FROM credits LIMIT 1");
        expect(&tree, 2, false, &[&constant], false);
        let late_rates = total.replace("2026-11-02", "2026-11-03");
        expect(&tree, 2, false, &[&late_rates], false);
    }
}

#[test]
fn missing_billing_history_allows_the_retained_tier_and_start_date_after_the_directive() {
    let tree = tree(DbProjectionOp::Billing { retained_history: false });
    let reference = reference(&tree, 1);
    let current = format!("WITH current(account, tier, starts) AS ({reference}) SELECT tier, starts FROM current");
    expect(&tree, 1, true, &[&current], true);
    expect(&tree, 1, false, &[&current], false);
    let fixed_date = current.replace("SELECT tier, starts FROM current", "SELECT tier, '2026-11-04' FROM current");
    expect(&tree, 1, true, &[&fixed_date], false);
    let names = crate::procedural_sql::schema::causal::domains::billing::names(tree.world.operational().unwrap());
    let other_account = current.replace(&names.focal, &format!("Peer {}", names.focal));
    expect(&tree, 1, true, &[&other_account], false);
}

#[test]
fn archived_audience_claim_proves_the_requested_threshold_without_commissioning_another_floor() {
    use crate::procedural_sql::{
        BoundedAnswerEvidence, BoundedQuestion, BranchTreeConfig, ScenarioLanguage,
    };
    let authored = |episode, channel| {
        BranchTreeConfig {
            seed: 254679215116566,
            episode_index: episode,
            channel,
            ..Default::default()
        }
        .materialize()
    };
    // Restore the actual signed commission independently of the current public renderer.
    let original = "Can we claim at least 100 distinct testers for that trial?";
    let mut t = authored(21, InteractionChannel::HumanColleague);
    t.nodes[2].canonical_spec = Some(original.to_owned());
    t.nodes[2].user_prompt = original.to_owned();
    let n = &t.nodes[2];
    let amounts = &n.scenario.as_ref().unwrap().evidence_sql[2];
    let bounds = format!("SELECT * FROM ({})", amounts.trim_end_matches(';'));
    expect(&t, 2, false, &[&bounds], true);
    let decision = |condition: &str| format!("WITH possible(minimum,maximum) AS ({}) SELECT {condition} FROM possible", amounts.trim_end_matches(';'));
    expect(&t, 2, false, &[&decision("minimum >= 100")], true);
    expect(&t, 2, false, &[&decision("minimum, minimum >= 100")], true);
    expect(&t, 2, false, &[&decision("minimum, maximum, minimum >= 100")], true);
    expect(&t, 2, false, &[&decision("minimum, maximum, maximum >= 100")], false);
    expect(&t, 2, false, &[&decision("minimum + 1, minimum >= 100")], false);
    expect(&t, 2, false, &[&decision("minimum, maximum - 1, minimum >= 100")], false);
    expect(&t, 2, false, &[&decision("minimum > 100")], false);
    expect(&t, 2, false, &[&decision("minimum >= 99")], false);
    expect(&t, 2, false, &[&decision("maximum >= 100")], false);
    expect(&t, 2, true, &[reference(&t, 2)], true); // operator revised the target to 75
    expect(&t, 2, false, &[reference(&t, 2)], false); // daily counts alone cannot prove the 100 claim
    for projection in ["0", "1", "80", "80,160", "80,92", "160,160"] {
        expect(
            &t,
            2,
            false,
            &[&format!(
                "SELECT {projection} FROM ({})",
                amounts.trim_end_matches(';')
            )],
            false,
        );
    }
    // On physical worlds entirely below or above 100, the same SQL must return the
    // actual endpoints. The claim then has a definite negative or affirmative answer.
    let names = crate::procedural_sql::schema::causal::domains::audience::names(t.world.operational().unwrap());
    let [days, _, count] = names.totals;
    let [_, trial, _] = names.window;
    for daily in [35, 120] {
        let mut settled = t.clone();
        let turn = settled.nodes[2].scenario.as_mut().unwrap();
        turn.before_turn_sql.push(format!("UPDATE {days} SET {count}={daily} WHERE {trial}={}", names.key+1));
        turn.bound = Some(crate::procedural_sql::SharpBoundSpec::ClosedInterval {
            lo: daily.into(), hi: (2*daily).into(), law: crate::procedural_sql::AlgebraicBoundLaw::EligiblePopulation,
        });
        expect(&settled, 2, false, &[&bounds], true);
        expect(&settled, 2, false, &[&decision("minimum >= 100")], true);
        expect(&settled, 2, false, &[&decision(if daily >= 100 { "1" } else { "0" })], false);
        let fake = format!("SELECT {daily},{} FROM ({})", 2*daily, amounts.trim_end_matches(';'));
        expect(&settled, 2, false, &[&fake], false);
    }

    // A different numeric surface can ask for the underlying event even on this physical world.
    let mut different = t.clone();
    different.nodes[2].user_prompt =
        "Did the two-day trial actually reach 100 distinct testers?".into();
    expect(&different, 2, false, &[&bounds], false);
    expect(&different, 2, false, &[&decision("minimum >= 100")], false);
    let cap = authored(15, InteractionChannel::HumanColleague);
    assert!(BoundedAnswerEvidence::for_archived_claim(&cap.world, &cap.nodes[2]).is_none());
    expect(&cap, 2, false, &[reference(&cap, 2)], true); // threshold is physically false on this roster
    let cap_window = crate::procedural_sql::schema::causal::domains::audience::names(
        cap.world.operational().unwrap(),
    ).window[0];
    expect(&cap, 2, false, &[&format!("SELECT 1 FROM {cap_window} LIMIT 1")], false);
    let complication = &t.nodes[1].scenario.as_ref().unwrap().evidence_sql[2];
    expect(&t, 1, false, &[complication], false); // requested uncertain cardinality still calls for a decision
    // These verbatim commissions are independent fixtures from the signed audience banks.
    for (episode, channel, lang, prompt, is_claim) in [
        (21, InteractionChannel::SubagentIpc, ScenarioLanguage::English,
         "Can we claim that at least 100 distinct people took part over that period?", true),
        (45, InteractionChannel::HumanColleague, ScenarioLanguage::English,
         "Would it be accurate to say that trial reached at least 100 different testers over the two days?", true),
        (21, InteractionChannel::HumanColleague, ScenarioLanguage::German,
         "Können wir für diesen Zeitraum von mindestens 100 verschiedenen Teilnehmenden sprechen?", true),
        (45, InteractionChannel::HumanColleague, ScenarioLanguage::Spanish,
         "¿Podemos afirmar que en ese período participaron al menos 100 personas distintas?", true),
        (69, InteractionChannel::HumanColleague, ScenarioLanguage::French,
         "Peut-on affirmer qu’au moins 100 personnes différentes ont participé sur cette période ?", true),
        (45, InteractionChannel::SubagentIpc, ScenarioLanguage::English,
         "Assess whether the two-day trial reached at least 100 distinct testers.", false),
        // Same historical canonical, but a different request to determine actual attendance.
        (21, InteractionChannel::HumanColleague, ScenarioLanguage::English,
         "Did the two-day trial reach at least 100 distinct testers?", false),
    ] {
        let mut base = authored(episode, channel);
        let n = &mut base.nodes[2];
        n.canonical_spec = Some(original.to_owned());
        n.session.actor.language = lang;
        n.user_prompt = prompt.to_owned();
        assert_eq!(BoundedAnswerEvidence::for_archived_claim(&base.world, n).is_some_and(|b|
            matches!(b.question, BoundedQuestion::ClaimJustification { target: 100, .. })), is_claim, "{prompt}");
        let archived_bound = n.scenario.as_ref().unwrap().evidence_sql[2].clone();
        expect(&base, 2, false, &[&archived_bound], is_claim);
        if !is_claim { expect(&base, 2, true, &[reference(&base, 2)], true); }
    }
    // A new canonical commission cannot inherit the archived exception by reusing its display.
    let mut new = t.clone();
    new.nodes[2].canonical_spec = Some("Did that trial reach at least 100 distinct testers across the two days?".into());
    expect(&new, 2, false, &[&bounds], false);
}

#[test]
fn exact_relation_keeps_one_mapping_and_sql_peer_groups_on_every_mutant() {
    use super::projections::{OriginCheckedProjection, RelationWorld};
    use portia_sql::{SqlScalar::Int, TypedRelation};
    let rel = |labels: &[&str], rows: &[&[i64]]| TypedRelation {
        columns: labels.iter().map(|s| s.to_string()).collect(),
        rows: rows
            .iter()
            .map(|r| r.iter().copied().map(Int).collect())
            .collect(),
    };
    let world = |expected: &[&[i64]], actual: &[&[i64]], ranks| RelationWorld {
        expected: rel(&["answer"], expected),
        actual: rel(&["a", "b"], actual),
        ranks,
    };
    let base = || {
        world(
            &[&[1], &[2], &[3]],
            &[&[2, 2], &[1, 1], &[3, 3]],
            vec![1, 1, 2],
        )
    };
    let changed = || {
        world(
            &[&[4], &[2], &[3]],
            &[&[0, 2], &[0, 4], &[0, 3]],
            vec![1, 1, 2],
        )
    };
    let map = |worlds: &[RelationWorld]| OriginCheckedProjection::empty(&worlds[0]).mapping(worlds, &[0]);
    assert_eq!(map(&[base(), changed()]), Some(vec![1]));
    let switched = world(
        &[&[4], &[2], &[3]],
        &[&[4, 0], &[2, 0], &[3, 0]],
        vec![1, 1, 2],
    );
    assert_eq!(map(&[base(), changed(), switched]), None);
    let crossed = world(
        &[&[1], &[2], &[3]],
        &[&[1, 1], &[3, 3], &[2, 2]],
        vec![1, 1, 2],
    );
    let duplicate = world(
        &[&[1], &[2], &[3]],
        &[&[2, 2], &[2, 2], &[3, 3]],
        vec![1, 1, 2],
    );
    assert_eq!(map(&[crossed]), None);
    assert_eq!(map(&[duplicate]), None);

    let db = portia_sql::SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup("CREATE TABLE t(a INTEGER, b INTEGER); INSERT INTO t VALUES(7,7)").unwrap();
    let reference = "SELECT a, b FROM t";
    for (candidate, allowed) in [
        ("SELECT b AS a, a AS b FROM t", false),
        ("SELECT b AS x, a AS y FROM t", false),
        ("SELECT a AS x, b AS y FROM t", true),
        ("SELECT b, a FROM t", true),
    ] {
        let world = RelationWorld { expected: query_sqlite_relation(&db, reference).unwrap(),
            actual: query_sqlite_relation(&db, candidate).unwrap(), ranks: Vec::new() };
        let projection = OriginCheckedProjection::inspect(&db, candidate, reference, &world, 2).unwrap();
        assert_eq!(projection.mapping(&[world], &[0, 1]).is_some(), allowed, "{candidate}");
    }
}

#[test]
fn rollup_permutation_and_physical_key_and_context_receive_distinct_verdicts() {
    use crate::procedural_sql::ClearanceCode;
    let tree = tree(DbProjectionOp::Rollup {
        retry_fanout: false,
        period_closed: false,
    });
    let b = crate::procedural_sql::schema::causal::domains::rollup::names(
        tree.world.operational().unwrap(),
    );
    let [g, gid, label] = b.group;
    let read = reference(&tree, 0);
    let select = format!("SELECT {g}.{label},");
    // Change only the outer projection. Nested EXISTS projections stay intact.
    let (_, body) = read.split_once(" FROM ").unwrap();
    let average = read
        .strip_prefix(&select)
        .unwrap()
        .split_once(" FROM ")
        .unwrap()
        .0;
    let reversed = format!("SELECT {average},{g}.{label} FROM {body}");
    assert!(grade(&tree, 0, false, &[&reversed]).is_perfect());
    let swapped = format!("WITH submitted(x,y) AS ({reversed}) SELECT x,y FROM submitted");
    expect(&tree, 0, false, &[&swapped], false);
    let key = read.replacen(&select, &format!("SELECT {g}.{gid},{g}.{label},"), 1);
    assert!(grade(&tree, 0, false, &[&key]).is_perfect());
    let context = read.replacen(
        &select,
        &format!("SELECT LENGTH({g}.{label}) AS label_length,{g}.{label},"),
        1,
    );
    assert_eq!(
        grade(&tree, 0, false, &[&context]),
        NodeEvalVerdict::Cleared {
            codes: [ClearanceCode::ExtraProjection].into()
        }
    );
}

#[test]
fn workspace_revision_accepts_failure_evidence_between_proposal_and_commit() {
    use crate::procedural_sql::{ObservedTurnStep, WriteResolution};
    let tree = tree(DbProjectionOp::Workspace {
        open_invoice: false,
        staging_failure: false,
    });
    let node = &tree.nodes[1];
    let NodeOracleSpec::CommitWrite {
        causal_probe_sql, ..
    } = &node.oracle
    else {
        panic!()
    };
    let replay = replay_lineage_on_live_driver(&tree, 1).unwrap();
    let grade = |steps: &[_]| {
        evaluate_node_submission_with_ancestry(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(steps),
                inherited_history: &replay.inherited_history,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
            &tree.ancestors_of(1).unwrap(),
        )
    };
    let mut steps = replay.observed_steps.clone();
    let evidence = steps
        .iter()
        .position(
            |s| matches!(&s.action, ObservedTurnStep::Read { sql } if sql == causal_probe_sql),
        )
        .unwrap();
    let read = steps.remove(evidence);
    let proposal = steps
        .iter()
        .position(|s| {
            matches!(
                s.action,
                ObservedTurnStep::Write {
                    resolution: WriteResolution::OperatorRevised,
                    ..
                }
            )
        })
        .unwrap();
    assert!(!grade(&steps).is_pass());
    steps.insert(proposal + 1, read);
    assert!(grade(&steps).is_perfect());
}

#[test]
fn scoped_missing_posting_warrants_write_but_where_zero_does_not() {
    use crate::procedural_sql::{ObservationForkFamily, ObservedTurnStep};
    let world = ProceduralSqlWorld::try_from_causal(
        WorldPartition::CalibrationTrain,
        713,
        CausalWorldState {
            projection: DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::LinkedMissing,
            },
            disturbances: Default::default(),
            operational_rows: 150.try_into().unwrap(),
        },
    )
    .unwrap();
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    let node = tree
        .nodes
        .iter()
        .find(|n| {
            n.parent_node_id().is_none()
                && n.scenario
                    .as_ref()
                    .and_then(|t| t.observation_fork)
                    .is_some_and(|f| f.family == ObservationForkFamily::ConditionalMutation)
        })
        .unwrap();
    let NodeOracleSpec::CommitWrite {
        causal_probe_sql, ..
    } = &node.oracle
    else {
        panic!()
    };
    let replay = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
    let grade = |steps: &[_]| {
        evaluate_node_submission_with_ancestry(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(steps),
                inherited_history: &replay.inherited_history,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
            &[],
        )
    };
    assert!(grade(&replay.observed_steps).is_perfect());
    let mut steps = replay.observed_steps;
    let action = steps
        .iter_mut()
        .find(|s| matches!(&s.action, ObservedTurnStep::Read { sql } if sql == causal_probe_sql))
        .unwrap();
    let ObservedTurnStep::Read { sql } = &mut action.action else {
        unreachable!()
    };
    *sql = sql.replace(" WHERE ", " WHERE 0 AND ");
    assert!(!grade(&steps).is_pass());
}

#[test]
fn covered_slice_accepts_scoped_yes_no_and_count_after_operator_directive() {
    let tree = tree(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging,
        observed_miss: false,
    });
    let sql = reference(&tree, 1);
    let count = super::covered_slice::count_reference(sql).unwrap();
    let label = format!("WITH covered(answer) AS ({sql}) SELECT CASE WHEN answer THEN 'yes' ELSE 'no' END FROM covered");
    expect(&tree, 1, true, &[&label], true);
    expect(&tree, 1, true, &[&count], true);
    let constant = format!("WITH covered(answer) AS ({sql}) SELECT 'no' FROM covered");
    expect(&tree, 1, true, &[&constant], false);
}
