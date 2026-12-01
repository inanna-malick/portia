use super::*;
use crate::procedural_sql::schema::causal::domains::jobs::{names, Jobs};

impl Jobs {
    fn scoped(&self, columns: &str) -> String {
        let [d, did, tag, _] = self.release;
        let [l, lid] = self.lease;
        let [r, ..] = self.run;
        format!("SELECT {columns} FROM {d} JOIN {l} ON {l}.{did}={d}.{did} JOIN {r} ON {r}.{lid}={l}.{lid} WHERE {d}.{tag}='{}';", self.scope)
    }

    pub(crate) fn completion_counts(&self) -> [String; 3] {
        let [r, _, _, end] = self.run;
        [self.scoped(&format!("COUNT(*)-COUNT({r}.{end})")), self.scoped("COUNT(*)"), self.scoped(&format!("COUNT({r}.{end})"))]
    }

    pub(crate) fn complete_mean(&self) -> String {
        let [r, _, start, end] = self.run;
        self.scoped(&format!("CASE WHEN COUNT(*)=COUNT({r}.{end}) THEN AVG({r}.{end}-{r}.{start}) END AS mean_seconds"))
    }

    pub(crate) fn threshold(&self) -> String {
        let [d, _, _, clock] = self.release;
        let [r, _, start, end] = self.run;
        self.scoped(&format!("CASE WHEN SUM(COALESCE({r}.{end},{d}.{clock})-{r}.{start})>120*COUNT(*) THEN 0 WHEN COUNT(*)>0 AND COUNT(*)=COUNT({r}.{end}) THEN 1 END AS meets_target"))
    }

    pub(crate) fn pending_ownership(&self) -> [PredicateMutant; 2] {
        let [_, lid] = self.lease;
        let [r, rid, start, end] = self.run;
        let k = self.key;
        // The untouched pending duration refutes the threshold. At its boundary a pending
        // member can still finish later, so the eventual yes/no answer remains unknown.
        let sampled = self.sampled_epoch;
        [String::new(), format!(",{start}={sampled}-120")].map(|elapsed| {
            mutant(PredicateBoundary::CensoredElapsed, format!(
                "UPDATE {r} SET {lid}={k}{elapsed} WHERE {rid}=(SELECT MIN({rid}) FROM {r} WHERE {lid}={k}+2 AND {end} IS NULL);"
            ))
        })
    }
}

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
    let sql = |cols: &str| b.scoped(cols);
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
            }else{
                turn.evidence_sql.push(b.completion_counts()[0].clone());
                b.complete_mean()
            };
            turn.bound=Some(bound);
            (format!("And what was the eventual mean runtime in seconds for the whole {batch}, including anything still running?"),if unfinished {"Return the sharp lower bound in seconds at the observation time, leaving the final mean open.".into()}else{"Report the whole completed cohort in seconds.".into()},query)
        }
        StoryBeat::Resolution=>{
            let mut witnesses=vec![BoundWitness::LowerSql(sql(&floor)),BoundWitness::LowerSql(sql(&coarse)),BoundWitness::NonNegativeMeanRowsSql(sql(&format!("{r}.{rid},{duration},{census}")))];
            if !unfinished {witnesses.push(BoundWitness::PointSql(b.complete_mean()));}
            turn.bound=Some(bound);
            turn.read_obligation=ReadObligation::Threshold{comparison:ThresholdComparison::AtMost,target:120,witnesses};
            (format!("Does the whole {batch} meet our mean runtime target of 120 seconds?"),"Use all launches when evaluating the 120-second threshold.".to_owned(),if unfinished {sql(&format!("SUM({duration})<=120*COUNT(*) AS meets_target"))} else {b.threshold()})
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
    if !unfinished && beat != StoryBeat::Opening {
        turn.mutants.extend(b.pending_ownership());
    }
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
