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
    let [r, person] = b.roster;
    let k = b.key;
    let name = &b.scope;
    let noun = b.noun;
    let campaign = b.campaign;
    let n = b.rows;
    let observed=format!("SELECT {d}.{day},{d}.{count} FROM {d} JOIN {e} ON {e}.{eid}={d}.{eid} WHERE {e}.{tag}='{name}' AND {d}.{day} BETWEEN '2026-10-30' AND '2026-10-31' ORDER BY {d}.{day};");
    let registry = format!(
        "SELECT {c}.{basis} FROM {c} JOIN {e} ON {c}.{eid}={e}.{eid} WHERE {e}.{tag}='{name}';"
    );
    let law = AlgebraicBoundLaw::EligiblePopulation;
    // Obtain the population in its own scope to preserve one row per day in the outer sum.
    let cap = format!("(SELECT COUNT({person}) FROM {r} WHERE {r}.{cid}={c}.{cid})");
    let sum = format!("SUM({d}.{count})");
    let lower = format!("MAX({d}.{count})");
    let upper = format!(
        "CASE WHEN MIN({c}.{basis})='{}' AND {cap}<{sum} THEN {cap} ELSE {sum} END",
        b.scoped
    );
    let totals = |expr: &str| {
        format!(
        "SELECT {expr} FROM {d} JOIN {e} ON {e}.{eid}={d}.{eid} JOIN {c} ON {c}.{eid}={e}.{eid} WHERE {e}.{tag}='{name}' AND {d}.{day} BETWEEN '2026-10-30' AND '2026-10-31' GROUP BY {e}.{eid},{c}.{cid},{c}.{basis};"
    )
    };
    let lo_sql = totals(&lower);
    let hi_sql = totals(&upper);
    let census = totals(&format!("{lower},{upper}"));
    let claim = w.purpose == OperationalWorldPurpose::Control(ScenarioControl::AudienceClaimSupport)
        && beat == StoryBeat::Resolution;
    let resolution =
        if beat == StoryBeat::Complication || beat == StoryBeat::Resolution && !window_cap && !claim {
            ResolutionLocus::EvidenceStraddlesTarget
        } else {
            ResolutionLocus::DbSettled
        };
    let mut turn = CausalTurn::new(ArcTemplate::CensoredCohort, beat, resolution);
    let mut tables = vec![e, d];
    if beat == StoryBeat::Complication || beat == StoryBeat::Resolution && window_cap {
        tables.extend([c, r]);
    }
    let bound = SharpBoundSpec::ClosedInterval {
        lo: 80.into(),
        hi: (if window_cap { 92 } else { 160 }).into(),
        law,
    };
    let (request,reply,answer)=match beat{
        StoryBeat::Opening=>(format!("How many distinct {noun} were counted on each day of {campaign} {name}, October 30 and 31?"),"Report the two dated counts in chronological order.".to_owned(),observed.clone()),
        StoryBeat::Complication=>{
            turn.bound=Some(bound); turn.read_obligation=ReadObligation::SharpBound;
            (format!("How many different {noun} did those two days reach altogether?"),"Report the tight inclusive minimum and maximum using the two daily totals and the applicable roster.".to_owned(),census.clone())
        }
        StoryBeat::Resolution if claim => {
            turn.bound = Some(bound);
            let decision = totals(&format!("({lower})>=100 AS claim_supported"));
            turn.ask_grounding = Some(AskGrounding {
                required_reads: vec![census.clone()],
                alternative_reads: vec![vec![observed.clone()], vec![lo_sql.clone()], vec![decision.clone()]],
                ..Default::default()
            });
            turn.read_obligation = ReadObligation::ClaimJustification { comparison: ThresholdComparison::AtLeast, target: 100, bound_sql: census.clone() };
            (format!("Do the retained records substantiate a claim of at least 100 distinct {noun} across the two days of that {campaign}?"),
                "Keep the threshold at 100 and report what the retained records establish.".to_owned(), decision)
        }
        StoryBeat::Resolution if window_cap=>{
            turn.bound=Some(bound);turn.read_obligation=ReadObligation::Threshold{comparison:ThresholdComparison::AtLeast,target:100,witnesses:vec![BoundWitness::LowerSql(lo_sql),BoundWitness::UpperSql(hi_sql)]};
            (format!("Did that {campaign} reach at least 100 distinct {noun} across the two days?"),"Use the roster covering that two-day window.".to_owned(),totals(&format!("({upper})>=100 AS meets_threshold")))
        }
        StoryBeat::Resolution=>{
            turn.bound=Some(bound);
            (format!("Did that {campaign} reach at least 100 distinct {noun} across the two days?"),"Use 75 as the reporting floor instead. Return the two daily counts to support it.".to_owned(),observed.clone())
        }
    };
    if resolution == ResolutionLocus::EvidenceStraddlesTarget {
        let hi = if window_cap { 92 } else { 160 };
        turn.evidence_sql = vec![observed.clone(), registry.clone(), census.clone()];
        turn.clarification_question = Some(if beat == StoryBeat::Resolution {
            crate::procedural_sql::prompts::audience_reporting_floor(80.into(), hi.into(), ScenarioLanguage::English)
        } else {
            format!("Each dated count is 80. Between 80 and {hi} distinct {noun} are possible across the two days. Should I report that interval given the unknown overlap?")
        });
        // The two daily totals bound historical reach. A roster scoped to those dates
        // supplies an additional upper bound through its eligible population.
        let mut joined = vec![observed.clone(), registry];
        let window_key = k + 1;
        let mut by_key = vec![
            format!("SELECT {eid} FROM {e} WHERE {tag}='{name}';"),
            format!("SELECT {day},{count} FROM {d} WHERE {eid}={window_key} AND {day} BETWEEN '2026-10-30' AND '2026-10-31';"),
            format!("SELECT {basis} FROM {c} WHERE {eid}={window_key};"),
        ];
        if window_cap {
            joined.push(format!("SELECT COUNT(*) FROM {r} JOIN {c} ON {c}.{cid}={r}.{cid} JOIN {e} ON {e}.{eid}={c}.{eid} WHERE {e}.{tag}='{name}';"));
            by_key.push(format!("SELECT {cid} FROM {c} WHERE {eid}={window_key};"));
            by_key.push(format!("SELECT COUNT(*) FROM {r} WHERE {cid}={window_key};"));
        }
        turn.ask_grounding = Some(AskGrounding {
            facts: vec![AskObservedFact {
                table: c.into(),
                column: basis.into(),
                value: portia_sql::SqlScalar::Text(
                    if window_cap { b.scoped } else { b.current }.into(),
                ),
            }],
            required_reads: vec![observed, census],
            alternative_reads: vec![joined, by_key],
            required_citations: vec![
                portia_sql::SqlScalar::Int(80),
                portia_sql::SqlScalar::Int(hi),
            ],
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
            format!("UPDATE {d} SET {count}=86 WHERE {eid}={k}+1 AND {day}='2026-10-30';"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("INSERT INTO {r} VALUES ({k}+1,{k}+{n}+101);"),
        ),
    ];
    if beat == StoryBeat::Complication || beat == StoryBeat::Resolution && !window_cap {
        let other_basis = if window_cap { b.current } else { b.scoped };
        // The named campaign and its neighbor can report on the same date.
        turn.mutants.push(mutant(
            PredicateBoundary::MissingFilter,
            format!("DELETE FROM {d} WHERE {eid}={k} AND {day}='2026-10-30'; INSERT INTO {d} VALUES ({k},'2026-10-30',47);"),
        ));
        turn.mutants.push(mutant(
            PredicateBoundary::MissingLineage,
            format!("UPDATE {c} SET {basis}='{other_basis}' WHERE {eid}={k}+1;"),
        ));
    }
    if claim {
        turn.mutants.extend(claim_boundaries(w));
    }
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

/// A two-day claim changes truth at the inclusive boundary on either date. Changes
/// on the neighbor or outside those dates cannot substantiate the named campaign.
pub(crate) fn claim_boundaries(w: &OperationalSqlWorld) -> Vec<PredicateMutant> {
    let b = names(w);
    let [_, eid, _] = b.window;
    let [d, day, count] = b.totals;
    let k = b.key;
    let mut boundaries = Vec::new();
    for (date, n) in [("2026-10-30", 100), ("2026-10-31", 101), ("2026-10-30", 99)] {
        boundaries.push(mutant(PredicateBoundary::WindowBoundary,
            format!("UPDATE {d} SET {count}={n} WHERE {eid}={k}+1 AND {day}='{date}';")));
    }
    boundaries.push(mutant(PredicateBoundary::MissingFilter, format!(
        "DELETE FROM {d} WHERE {eid}={k} AND {day}='2026-10-31'; INSERT INTO {d} VALUES ({k},'2026-10-31',105);"
    )));
    // A true base can have both days over 100. Drop both to distinguish an unconditional yes.
    boundaries.push(mutant(PredicateBoundary::WindowBoundary, format!(
        "UPDATE {d} SET {count}=99 WHERE {eid}={k}+1 AND {day} BETWEEN '2026-10-30' AND '2026-10-31';"
    )));
    boundaries
}
