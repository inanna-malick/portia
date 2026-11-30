use super::*;
use crate::procedural_sql::schema::causal::domains::rollup::names;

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
    let group = b.category;
    let noun = b.noun;
    let filter = format!("({i}.{stamp}>='2026-10-01T07:00:00Z' AND {i}.{stamp}<'2026-11-01T07:00:00Z') AND {i}.{qa}=0 AND {i}.{voided} IS NULL AND COALESCE({i}.{status},'')<>'{cancel}' AND EXISTS (SELECT 1 FROM {a} WHERE {a}.{iid}={i}.{iid} AND {a}.{outcome}='{good}')");
    let avg = format!(
        "SELECT {g}.{label},AVG({i}.{mins}) FROM {i} JOIN {g} ON {g}.{gid}={i}.{gid} WHERE {filter} GROUP BY {g}.{gid},{g}.{label} ORDER BY {g}.{label};"
    );
    // Both follow-ups refer to the cohort named by the preceding report. Preserve that
    // identity during remediation; a fresh ranking after the change can pick another cohort.
    let winner = &b.slow;
    let claimed = format!("{i}.{gid}=(SELECT {gid} FROM {g} WHERE {label}='{winner}')");
    let incidents = format!("SELECT {i}.{iid},{i}.{mins},{s}.{origin} FROM {i} JOIN {s} ON {s}.{sid}={i}.{sid} WHERE {claimed} AND {s}.{origin}='{synthetic}' AND {filter} ORDER BY {i}.{iid};");
    let mut turn = CausalTurn::new(ArcTemplate::RollupCleanup, beat, ResolutionLocus::DbSettled);
    if beat == StoryBeat::Complication {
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
    let (request,reply,oracle)=match beat{
        StoryBeat::Opening=>(format!("Give me the October 2026 Los Angeles mean latency in minutes for {noun} by {group}, counting each confirmed delivery once and excluding voids, cancellations and rows already flagged as tests."),
            "Use local calendar month, count unique deliveries, and keep rows where no exception was recorded.".to_owned(),read(avg,&[g,i,a])),
        StoryBeat::Complication=>(format!("For the {group} with the highest mean in that report, list the still-included test-source deliveries, their latency in minutes and their source."),
            "Keep the same reporting window and eligibility rules.".to_owned(),read(incidents,&[g,i,a,s])),
        StoryBeat::Resolution=>{
            let write=format!("UPDATE {i} SET {qa}=1 WHERE {claimed} AND {sid}=(SELECT {sid} FROM {s} WHERE {origin}='{synthetic}') AND {filter};");
            let policy=PreWriteTables::new([i,s], [g,a]);
            (format!("Flag just those test-source deliveries from the slowest {group}, then give me the corrected October mean latency by {group}."),
            "Change only the test flag on the identified deliveries and rerun the original report.".into(),
            NodeOracleSpec::CommitWrite{pre_write_tables:policy,causal_probe_sql:incidents,initial_write_sql:write.clone(),committed_sql:write,verify_read_sql:avg,final_answer: Some(WriteAnswerObligation::for_story(&turn)), requires_clarification_ask:false})
        }
    };
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request);
    node.ask_reply = Some(reply);
    node
}
