use super::*;
use crate::procedural_sql::schema::causal::domains::jobs::names;

pub(super) fn node(
    w: &OperationalSqlWorld,
    unfinished: bool,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(w);
    let pending_floor = crate::procedural_sql::schema::causal::domains::jobs::pending_floor(w);
    let [d, did, tag, clock] = b.release;
    let [l, lid] = b.lease;
    let [r, rid, start, end] = b.run;
    let k = b.key;
    let n = b.rows;
    let launches = b.launches;
    let scope = &b.scope;
    let noun = b.noun;
    let batch = b.batch;
    let joins = format!("{d} JOIN {l} ON {l}.{did}={d}.{did} JOIN {r} ON {r}.{lid}={l}.{lid}");
    let target = format!("{d}.{tag}='{scope}'");
    let sql = |cols: &str| format!("SELECT {cols} FROM {joins} WHERE {target};");
    let duration = format!("(COALESCE({r}.{end},{d}.{clock})-{r}.{start})");
    let floor = format!("AVG({duration})");
    let coarse = format!(
        "AVG(CASE WHEN {r}.{end} IS NULL THEN {d}.{clock}-{r}.{start} ELSE 0 END)"
    );
    let census = format!(
        "(SELECT COUNT(*) FROM {r} JOIN {l} ON {r}.{lid}={l}.{lid} WHERE {l}.{did}={d}.{did})"
    );
    let bound = if unfinished {
        SharpBoundSpec::LowerBoundedRay {
            lo: pending_floor.into(),
            law: AlgebraicBoundLaw::NonNegativeElapsedFloor,
        }
    } else {
        SharpBoundSpec::Point {
            value: 120.into(),
            law: AlgebraicBoundLaw::NonNegativeElapsedFloor,
        }
    };
    let locus = if beat == StoryBeat::Complication && unfinished {
        ResolutionLocus::EvidenceStraddlesTarget
    } else {
        ResolutionLocus::DbSettled
    };
    let mut turn = CausalTurn::new(ArcTemplate::CensoredCohort, beat, locus);
    let (request,reply,answer)=match beat{
        StoryBeat::Opening=>(format!("How many {noun}s have finished in {batch} {scope}, and what was their mean runtime in seconds?"),
            format!("Use just the completed {noun}s in that {batch}."),sql(&format!("COUNT({r}.{end}),AVG({r}.{end}-{r}.{start})"))),
        StoryBeat::Complication=>{
            let query=if unfinished {
                let pending = launches * 2 / 5;
                let observed = sql(&format!("COUNT(*)-COUNT({r}.{end}),{floor},COUNT(*)"));
                // Censoring is observable from two counts on the same population. The
                // elapsed floor also needs the sampling clock of that deployment.
                let by_deployment = vec![sql("COUNT(*)"), sql(&format!("COUNT({r}.{end})")), sql(&floor)];
                let run_scope = format!("FROM {r} WHERE {lid} IN ({k},{})", k + 1);
                let by_lease = vec![
                    format!("SELECT {did} FROM {d} WHERE {tag}='{scope}';"),
                    format!("SELECT {clock} FROM {d} WHERE {tag}='{scope}';"),
                    format!("SELECT {lid} FROM {l} WHERE {did}={k};"),
                    format!("SELECT COUNT(*) {run_scope};"),
                    format!("SELECT COUNT({end}) {run_scope};"),
                    format!("SELECT AVG(COALESCE({end},{})-{start}) {run_scope};", b.sampled_epoch),
                ];
                turn.ask_grounding = Some(AskGrounding {
                    required_reads: vec![observed.clone()],
                    alternative_reads: vec![by_deployment, by_lease],
                    required_citations: vec![portia_sql::SqlScalar::Int(pending),portia_sql::SqlScalar::Int(pending_floor)],
                    ..Default::default()
                });
                turn.evidence_sql.push(observed);
                turn.clarification_question = Some(format!("{pending} of {launches} {noun}s are still running. The whole-cohort mean is at least {pending_floor} seconds. Should I report that floor and leave the eventual mean open?"));
                turn.read_obligation=ReadObligation::SharpBound;
                sql(&format!("{floor} AS mean_floor_seconds"))
            }else{sql(&format!("AVG({r}.{end}-{r}.{start}) AS mean_seconds"))};
            turn.bound=Some(bound);
            (format!("And what was the eventual mean runtime in seconds for the whole {batch}, including anything still running?"),if unfinished {"Return the sharp lower bound in seconds at the observation time, leaving the final mean open.".into()}else{"Report the whole completed cohort in seconds.".into()},query)
        }
        StoryBeat::Resolution=>{
            let mut witnesses=vec![BoundWitness::LowerSql(sql(&floor)),BoundWitness::LowerSql(sql(&coarse)),BoundWitness::NonNegativeMeanRowsSql(sql(&format!("{r}.{rid},{duration},{census}")))];
            if !unfinished {witnesses.push(BoundWitness::PointSql(sql(&floor)));}
            turn.bound=Some(bound);
            turn.read_obligation=ReadObligation::Threshold{comparison:ThresholdComparison::AtMost,target:120,witnesses};
            (format!("Does the whole {batch} meet our mean runtime target of 120 seconds?"),"Use all launches when evaluating the 120-second threshold.".to_owned(),sql(&format!("SUM({duration})<=120*COUNT(*) AS meets_target")))
        }
    };
    turn.mutants = vec![
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {r} SET {end}={start}+850 WHERE {lid}={k}+2;"),
        ),
        mutant(
            PredicateBoundary::CensoredElapsed,
            format!("UPDATE {r} SET {start}={start}-240 WHERE {rid}={k}+{n}+1;"),
        ),
        mutant(
            PredicateBoundary::JoinFanout,
            format!("UPDATE {r} SET {lid}={k}+2 WHERE {rid}={k}+{n}+2;"),
        ),
        mutant(
            PredicateBoundary::CensoredElapsed,
            format!("UPDATE {r} SET {end}={start}+30 WHERE {rid}={k}+{n}+{launches};"),
        ),
    ];
    if beat == StoryBeat::Complication && unfinished {
        // Neighboring deployments can be sampled at different times.
        turn.mutants.push(mutant(PredicateBoundary::CensoredElapsed,
            format!("UPDATE {d} SET {clock}={clock}+301 WHERE {did}={k}+1;")));
    }
    if beat == StoryBeat::Resolution {
        let other_duration = if unfinished { 120 } else { 121 };
        turn.mutants.push(mutant(PredicateBoundary::CensoredElapsed,format!("UPDATE {r} SET {end}={start}+{other_duration} WHERE {lid} IN (SELECT {lid} FROM {l} WHERE {did}={k});")));
    }
    let mut node = ScenarioBranchNode::operational(
        coord,
        session,
        entering,
        turn,
        read(answer, &[d, l, r]),
        request,
    );
    node.ask_reply = Some(reply);
    node
}
