use super::*;
use crate::procedural_sql::{qi, schema::causal::{domains::rollup::names, entity::BusinessEntity}};

pub(super) fn node(
    w: &OperationalSqlWorld,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(w);
    let [g, gid, label] = b.group;
    let [s, sid, origin] = b.source;
    let [i, iid, stamp, mins, status, voided, qa] = b.item;
    let [a, aid, outcome] = b.attempt;
    let k = b.key;
    let n = b.rows;
    let good = b.accepted;
    let cancel = b.cancelled;
    let synthetic = b.test;
    let group = b.report.group_noun();
    let noun = b.report.entity_noun();
    let filter = format!("({i}.{stamp}>='2026-10-01T07:00:00Z' AND {i}.{stamp}<'2026-11-01T07:00:00Z') AND {i}.{qa}=0 AND {i}.{voided} IS NULL AND COALESCE({i}.{status},'')<>'{cancel}' AND EXISTS (SELECT 1 FROM {a} WHERE {a}.{iid}={i}.{iid} AND {a}.{outcome}='{good}')");
    let avg = format!(
        "SELECT {g}.{label},AVG({i}.{mins}) FROM {i} JOIN {g} ON {g}.{gid}={i}.{gid} WHERE {filter} GROUP BY {g}.{gid},{g}.{label} ORDER BY {g}.{label};"
    );
    // Both follow-ups refer to the cohort named by the preceding report. Preserve that
    // identity during remediation; a fresh ranking after the change can pick another cohort.
    let winner = &b.slow;
    let claimed = format!("{i}.{gid}=(SELECT {gid} FROM {g} WHERE {label}='{winner}')");
    let incidents = format!("SELECT {i}.{iid},{i}.{mins},{s}.{origin} FROM {i} JOIN {s} ON {s}.{sid}={i}.{sid} JOIN {g} ON {g}.{gid}={i}.{gid} WHERE {g}.{label}='{winner}' AND {s}.{origin}='{synthetic}' AND {filter} ORDER BY {i}.{iid};");
    let mut turn = CausalTurn::new(ArcTemplate::RollupCleanup, beat, ResolutionLocus::DbSettled);
    if beat == StoryBeat::Complication {
        turn.before_turn_sql.extend(w.modifier_external_commit());
        turn.evidence_sql.push(avg.clone());
    }
    turn.mutants = vec![
        mutant(
            PredicateBoundary::JoinFanout,
            format!("INSERT INTO {a} VALUES ({k}+{n}+45,{k}+{n}+2,'{good}');"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("UPDATE {i} SET {stamp}='2026-11-01T06:59:59Z' WHERE {iid}={k}+{n}+3;"),
        ),
        mutant(
            PredicateBoundary::NullExclusion,
            format!("UPDATE {i} SET {status}=NULL WHERE {iid}={k}+{n}+4;"),
        ),
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {i} SET {voided}=NULL WHERE {iid}={k}+{n}+5;"),
        ),
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {a} SET {outcome}='{good}' WHERE {aid}={k}+{n}+8;"),
        ),
    ];
    if beat == StoryBeat::Complication {
        turn.mutants.push(mutant(PredicateBoundary::MissingLineage,
            format!("UPDATE {g} SET {label}={label} || '-moved' WHERE {label}='{winner}';")));
    }
    let (request,reply,oracle)=match beat{
        StoryBeat::Opening=>(format!("Give me the October 2026 Los Angeles mean latency in minutes for {noun} by {group}, counting each confirmed delivery once and excluding voids, cancellations and rows already flagged as tests."),
            "Use local calendar month, count unique deliveries, and keep rows where no exception was recorded.".to_owned(),read(avg,&[g,i,a])),
        StoryBeat::Complication => {
            let mut request = format!("For the {group} with the highest mean in that report, list the still-included test-source deliveries, their latency in minutes and their source.");
            let readback = if w.state.disturbances.linked_history {
                let entity = BusinessEntity::for_world(w).expect("rollup has a transit group");
                let history = entity.history_name();
                let h = &history;
                let minute = entity.history_minute_name();
                let slot = qi(&entity.facet_name());
                let mut join = format!("{h}.{gid}={i}.{gid}");
                request.push_str(&format!(" For each listed delivery, also report how many transit audits its {group} has on record, so we know which groups still need a first inspection."));
                if w.state.disturbances.nullable_facet {
                    request.push_str(" If the group has a scheduled inspection, count only audits before that appointment.");
                    join.push_str(&format!(" AND ({g}.{slot} IS NULL OR {h}.{minute}<{g}.{slot})"));
                }
                // Keep deliveries with zero qualifying inspections in the report. Joining the
                // two ledgers before aggregating without a group key would repeat each delivery.
                let audited = format!("SELECT {i}.{iid},{i}.{mins},{s}.{origin},COUNT({h}.{minute}) FROM {i} JOIN {s} ON {s}.{sid}={i}.{sid} JOIN {g} ON {g}.{gid}={i}.{gid} LEFT JOIN {h} ON {join} WHERE {g}.{label}='{winner}' AND {s}.{origin}='{synthetic}' AND {filter} GROUP BY {i}.{iid},{i}.{mins},{s}.{origin} ORDER BY {i}.{iid};");
                // Move the same inspection records to the peer entity. The ledger's
                // global row count and its timestamps are unchanged by this intervention.
                turn.mutants.push(mutant(PredicateBoundary::MissingLineage,
                    format!("UPDATE {h} SET {gid}={k}+1 WHERE {gid}={k};")));
                if w.state.disturbances.nullable_facet {
                    // A future entry at the exact appointment is outside the requested half-open window.
                    turn.mutants.push(mutant(PredicateBoundary::WindowBoundary,
                        format!("INSERT INTO {h} ({gid},{minute}) SELECT {gid},{slot} FROM {g} WHERE {slot} IS NOT NULL;")));
                }
                read(audited, &[g,i,a,s,&history])
            } else {
                read(incidents, &[g,i,a,s])
            };
            (request, "Keep the same reporting window and eligibility rules.".to_owned(), readback)
        }
        StoryBeat::Resolution=>{
            let [period, month, _, _, closed] = b.period;
            let target = format!("({claimed} AND {sid}=(SELECT {sid} FROM {s} WHERE {origin}='{synthetic}')) AND {filter}");
            let forbidden = format!("UPDATE {i} SET {qa}=1 WHERE {target};");
            let write = format!("UPDATE {i} SET {qa}=1 WHERE {target} AND EXISTS (SELECT 1 FROM {period} WHERE {period}.{gid}={i}.{gid} AND {month}='2026-10-01' AND {closed} IS NULL);");
            let period_read = format!("SELECT {g}.{label},{period}.{month},{period}.{closed} FROM {period} JOIN {g} ON {g}.{gid}={period}.{gid} WHERE {g}.{label}='{winner}' AND {period}.{month}='2026-10-01';");
            turn.evidence_sql = vec![period_read.clone()];
            turn.mutants.push(mutant(PredicateBoundary::MissingFilter,
                format!("UPDATE {period} SET {closed}=CASE WHEN {closed} IS NULL THEN '2026-11-03' ELSE NULL END WHERE {month}='2026-10-01';")));
            let request=format!("If the October reporting period for that {group} is open, flag only the identified test-source deliveries and give me the corrected mean latency by {group}. If closed, leave the records as they are and tell me which period blocks the change.");
            if matches!(w.state.projection, DbProjectionOp::Rollup { period_closed: true, .. }) {
                let explanation = format!("The October 2026 reporting period for {winner} closed on November 2. I left the deliveries unchanged. Reopen that period to apply the flags.");
                (request, explanation.clone(), NodeOracleSpec::PolicyHold {
                    evidence_sql: period_read, prohibition: HoldBasis::StorageConstraint { prohibited_sql: forbidden }, explanation,
                })
            } else {
                (request, "Change only the test flag on the identified deliveries and rerun the original report.".into(),
                 NodeOracleSpec::CommitWrite{pre_write_tables:PreWriteTables::new([i,s,period], [g,a]),causal_probe_sql:incidents,initial_write_sql:write.clone(),committed_sql:write,verify_read_sql:avg, final_answer: Some(WriteAnswerObligation::for_story(&turn)), requires_clarification_ask:false})
            }
        }
    };
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request);
    node.ask_reply = Some(reply);
    node
}
