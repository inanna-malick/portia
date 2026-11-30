use super::*;
use crate::procedural_sql::schema::causal::domains::audience::names;

pub(super) fn node(
    w: &OperationalSqlWorld,
    window_cap: bool,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(w);
    let [e, eid, tag] = b.window;
    let [d, day, count] = b.totals;
    let [c, cid, basis] = b.register;
    let [r, _] = b.roster;
    let k = b.key;
    let name = &b.scope;
    let noun = b.noun;
    let campaign = b.campaign;
    let n = b.rows;
    let observed=format!("SELECT d.{day},d.{count} FROM {d} d JOIN {e} e ON e.{eid}=d.{eid} WHERE e.{tag}='{name}' AND d.{day} BETWEEN '2026-10-30' AND '2026-10-31' ORDER BY d.{day};");
    let registry = format!(
        "SELECT c.{basis} FROM {c} c JOIN {e} e ON c.{eid}=e.{eid} WHERE e.{tag}='{name}';"
    );
    let cap =
        format!("(SELECT COUNT(*) FROM {r} a JOIN {c} c ON c.{cid}=a.{cid} WHERE c.{eid}=e.{eid})");
    let law = AlgebraicBoundLaw::EligiblePopulation;
    let upper = if window_cap {
        format!("CASE WHEN SUM(d.{count}) < {cap} THEN SUM(d.{count}) ELSE {cap} END")
    } else {
        format!("SUM(d.{count})")
    };
    let totals = |expr: &str| {
        format!("SELECT {expr} FROM {d} d JOIN {e} e ON e.{eid}=d.{eid} WHERE e.{tag}='{name}' AND d.{day} BETWEEN '2026-10-30' AND '2026-10-31' GROUP BY e.{eid};")
    };
    let low = format!("MAX(d.{count})");
    let lo_sql = totals(&low);
    let hi_sql = totals(&upper);
    let census = totals(&format!("{low},{upper}"));
    let resolution =
        if beat == StoryBeat::Complication || beat == StoryBeat::Resolution && !window_cap {
            ResolutionLocus::EvidenceStraddlesTarget
        } else {
            ResolutionLocus::DbSettled
        };
    let mut turn = CausalTurn::new(ArcTemplate::CensoredCohort, beat, resolution);
    let mut tables = vec![e, d];
    if window_cap && beat != StoryBeat::Opening {
        tables.extend([c, r]);
    }
    let bound = SharpBoundSpec::ClosedInterval {
        lo: 80,
        hi: if window_cap { 92 } else { 160 },
        law,
    };
    let (request,reply,answer)=match beat{
        StoryBeat::Opening=>(format!("How many distinct {noun} were counted on each day of {campaign} {name}, October 30 and 31?"),"Report the two dated counts in chronological order.".to_owned(),observed.clone()),
        StoryBeat::Complication=>{
            turn.bound=Some(bound); turn.read_obligation=ReadObligation::SharpBound;
            (format!("How many different {noun} did those two days reach altogether?"),"Report the tight inclusive minimum and maximum using the two daily totals and the applicable roster.".to_owned(),census.clone())
        }
        StoryBeat::Resolution if window_cap=>{
            turn.bound=Some(bound);turn.read_obligation=ReadObligation::Threshold{comparison:ThresholdComparison::AtLeast,target:100,witnesses:vec![BoundWitness::LowerSql(lo_sql),BoundWitness::UpperSql(hi_sql)]};
            (format!("Can we claim at least 100 distinct {noun} for that {campaign}?"),"Use the roster covering that two-day window.".to_owned(),totals(&format!("({upper})>=100")))
        }
        StoryBeat::Resolution=>{
            turn.bound=Some(bound);
            (format!("Can we claim at least 100 distinct {noun} for that {campaign}?"),"Use 75 as the reporting floor instead. Return the two daily counts to support it.".to_owned(),observed.clone())
        }
    };
    if resolution == ResolutionLocus::EvidenceStraddlesTarget {
        turn.evidence_sql = vec![observed, registry];
        turn.clarification_question=Some(format!("The two daily totals do not identify overlap. Should I report what the recorded counts and roster prove about distinct {noun}?"));
        turn.ask_grounding = Some(AskGrounding {
            facts: vec![AskObservedFact {
                table: c.into(),
                column: basis.into(),
                value: portia_sql::SqlScalar::Text(
                    if window_cap { b.scoped } else { b.current }.into(),
                ),
            }],
            question_topics: vec!["overlap".into(), "count".into()],
            ..Default::default()
        });
    }
    turn.mutants = vec![
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {d} SET {count}=100 WHERE {eid}={k};"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("INSERT INTO {d} VALUES ({k}+1,'2026-11-01',105);"),
        ),
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {d} SET {count}=76 WHERE {eid}={k}+1 AND {day}='2026-10-30';"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("INSERT INTO {r} VALUES ({k}+1,{k}+{n}+101);"),
        ),
    ];
    if beat == StoryBeat::Resolution && window_cap {
        turn.mutants.push(mutant(PredicateBoundary::WindowBoundary,format!("WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<20) INSERT INTO {r} SELECT {k}+1,{k}+{n}+150+x FROM seq; UPDATE {d} SET {count}=105 WHERE {eid}={k}+1 AND {day}='2026-10-31';")));
    }
    let mut node = ScenarioBranchNode::operational(
        coord,
        session,
        entering,
        turn,
        read(answer, &tables),
        request,
    );
    node.ask_reply = Some(reply);
    node
}
