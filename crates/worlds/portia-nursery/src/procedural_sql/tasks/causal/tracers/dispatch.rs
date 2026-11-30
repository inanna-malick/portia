use crate::procedural_sql::schema::causal::tracers::DispatchReportPolicy;
use super::{Tracer, Turn};
use crate::procedural_sql::{
    AlgebraicBoundLaw, ArcTemplate, BoundWitness, CausalTurn, DispatchFrontier, PredicateBoundary,
    HoldBasis, NodeOracleSpec, ReadObligation, ResolutionLocus, SharpBoundSpec, StoryBeat, ThresholdComparison,
};

pub(super) fn turn(
    t: &Tracer,
    beat: StoryBeat,
    frontier: DispatchFrontier,
    observed: bool,
) -> Turn {
    let site = t.tag;
    let n = t.rows;
    let late_empty = frontier == DispatchFrontier::IngestLagging && !observed;
    let locus = if beat == StoryBeat::Complication && late_empty {
        ResolutionLocus::EvidenceStraddlesTarget
    } else {
        ResolutionLocus::DbSettled
    };
    let mut causal = CausalTurn::new(ArcTemplate::DispatchWatermark, beat, locus);
    let mut reply = format!(
        "Use the carrier's certified feed for Hub {site}, shift 7, from midnight to 06:00."
    );
    let filter = format!("($runs.$site={site} AND $runs.$shift=7) AND ($events.$source='$carrier' AND $events.$kind='$miss') AND ($events.$valid_min>=0 AND $events.$valid_min<360)");
    let matching_events = format!("FROM $events JOIN $runs ON $events.$run=$runs.$run WHERE {filter}");
    let observed_miss = format!("EXISTS (SELECT 1 {matching_events})");
    let coverage_filter = |qualifier: &str| {
        format!("{qualifier}$site={site} AND {qualifier}$shift=7 AND {qualifier}$source='$carrier' AND {qualifier}$certified=1")
    };
    let horizon = coverage_filter("");
    let frontier_scope = coverage_filter("$frontiers.");
    let evidence = format!("SELECT $frontiers.$through_min, {observed_miss} AS any_missed FROM $frontiers JOIN $sites USING ($site) WHERE {frontier_scope} ORDER BY $frontiers.$batch DESC LIMIT 1;");
    let site_row = format!("FROM $sites WHERE $site={site}");
    let observed_sql = format!("SELECT {observed_miss} AS any_missed {site_row};");
    let certified_complete = format!("EXISTS (SELECT 1 FROM $frontiers WHERE ({horizon}) AND $through_min>=360)");
    let upper_sql = format!("SELECT {observed_miss} OR NOT {certified_complete} AS any_missed {site_row};");
    let (request, oracle) = match beat {
        StoryBeat::Opening => (
            format!("I'm handing off the carrier desk at Hub {site}. How many dispatches were on our shift 7 roster?"),
            t.read(&format!("SELECT COUNT(*) AS scheduled_runs FROM $runs WHERE $site={site} AND $shift=7;"), &["runs"]),
        ),
        StoryBeat::Complication => {
            causal.evidence_sql.push(t.sql(&evidence));
            let lo = i64::from(t.dispatch_completion(false).any_miss());
            let hi = i64::from(t.dispatch_completion(true).any_miss());
            let law = AlgebraicBoundLaw::CertifiedAppendOnlyCoverage;
            causal.bound = Some(if lo == hi { SharpBoundSpec::Point {value:lo.into(),law} }
                else { SharpBoundSpec::ClosedInterval {lo:lo.into(),hi:hi.into(),law} });
            let oracle = if late_empty {
                let cutoff = t.partial_cutoff();
                let time = t.partial_cutoff_clock();
                causal.ask_grounding = Some(t.grounding(("frontiers","through_min",cutoff),
                    &["covered","cutoff","wait","partial","scope",time,"certified slice"],"The log is append-only. Which reporting horizon do you mean?"));
                let grounding = causal.ask_grounding.as_mut().expect("partial feed question");
                grounding.required_citations.push(portia_sql::SqlScalar::Int(cutoff));
                grounding.accepted_questions.push(format!("The feed is certified through {time}. Should I report the covered slice or wait for 06:00?"));
                causal.clarification_question = Some(format!("The carrier feed is certified only through minute {cutoff} ({time}). Should I report the covered slice or wait for the rest of shift 7?"));
                if t.dispatch_policy == DispatchReportPolicy::AwaitClosingBatch {
                    reply = "Wait for the closing batch. I need a decision for the whole shift; hold the report until the carrier certifies coverage through 06:00.".into();
                    NodeOracleSpec::PolicyHold {
                        evidence_sql: t.sql(&evidence),
                        prohibition: HoldBasis::PendingCoverage,
                        explanation: format!("I'll hold the shift 7 report. The certified carrier feed ends at {time}, so I can't sign off the full shift through 06:00 yet."),
                    }
                } else {
                    reply = format!("Report whether any dispatch missed in the covered slice only, from midnight up to minute {cutoff}; do not sign off the whole shift.");
                    t.read(&format!("SELECT EXISTS (SELECT 1 {matching_events} AND $events.$valid_min<$frontiers.$through_min) AS any_missed FROM $frontiers JOIN $sites USING ($site) WHERE {frontier_scope} ORDER BY $frontiers.$through_min DESC LIMIT 1;"), &["runs","events","frontiers"])
                }
            } else {
                causal.read_obligation = ReadObligation::Threshold {
                    comparison: ThresholdComparison::AtLeast, target:1,
                    witnesses: vec![BoundWitness::LowerSql(t.sql(&observed_sql)),BoundWitness::UpperSql(t.sql(&upper_sql))],
                };
                // An observed miss is decisive even on the incomplete feed; a negative needs the horizon.
                if observed { t.read(&observed_sql, &["runs", "events"]) } else { t.read(&upper_sql, &["runs", "events", "frontiers"]) }
            };
            (format!("At Hub {site}, can we tell whether any carrier dispatch on the shift 7 roster missed between midnight and 06:00? Test-scanner events don't count."),oracle)
        }
        StoryBeat::Resolution => {
            // The new carrier batch and its certification are applied together before this turn.
            let closing = t.dispatch_completion(t.realized_upper());
            let arrived = if closing.late_miss.is_some() { "$miss" } else { "$scan" };
            causal.before_turn_sql.push(t.sql(&format!("INSERT INTO $events VALUES ({},{n},'$carrier','{arrived}',240,410);",u32::from(n)+1)));
            causal.before_turn_sql.push(t.sql(&format!("UPDATE $frontiers SET $through_min=360 WHERE {horizon};")));
            let request = if late_empty && t.dispatch_policy == DispatchReportPolicy::AwaitClosingBatch { format!("We held the whole Hub {site} report until the carrier certified coverage. The closing batch is in. How many distinct runs from shift 7 need a missed-dispatch follow-up?") }
                else if late_empty { format!("We held the rest of the Hub {site} handoff. The carrier's closing batch has now landed. How many distinct runs from shift 7 need a missed-dispatch follow-up?") }
                else if observed { format!("Our earlier check found a missed departure at Hub {site}. With the closing batch now posted, how many distinct runs from shift 7 need a callback?") }
                else { format!("We signed off Hub {site} as clear. Recheck the closing batch: how many distinct runs from shift 7 need a missed-dispatch follow-up?") };
            (request,t.read(&format!("SELECT COUNT(DISTINCT $runs.$run) AS callbacks FROM $events JOIN $runs ON $events.$run=$runs.$run WHERE {filter};"),&["events","runs"]))
        }
    };
    causal.mutants = if beat == StoryBeat::Opening {
        vec![
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!("UPDATE $runs SET $site={} WHERE $run={n};", t.peer()),
            ),
            t.mutant(
                PredicateBoundary::WindowBoundary,
                &format!("UPDATE $runs SET $shift=8 WHERE $run={n};"),
            ),
            t.mutant(
                PredicateBoundary::EmptyParent,
                &format!("UPDATE $runs SET $shift=6 WHERE $site={site} AND $shift=7;"),
            ),
            t.mutant(
                PredicateBoundary::MissingFilter,
                &format!(
                    "INSERT INTO $runs VALUES ({},{site},7,360);",
                    u32::from(n) + 11
                ),
            ),
        ]
    } else {
        vec![
            // Remove only completeness. On an empty stream bare EXISTS still returns false.
            t.mutant(PredicateBoundary::WindowBoundary, &format!("UPDATE $frontiers SET $through_min=100 WHERE {horizon};")),
            t.mutant(PredicateBoundary::MissingFilter,&format!("UPDATE $events SET $kind='$miss',$source='$test' WHERE $run={n};")),
            t.mutant(PredicateBoundary::WindowBoundary,&format!("UPDATE $events SET $kind='$miss',$valid_min=360 WHERE $run={n};")),
            t.mutant(PredicateBoundary::MissingFilter,&format!("UPDATE $events SET $kind='$miss',$source='$carrier',$valid_min=75 WHERE $event={n}; UPDATE $runs SET $site={} WHERE $run={n};",t.peer())),
            t.mutant(PredicateBoundary::MissingFilter,&format!("UPDATE $events SET $kind='$miss',$source='$carrier',$valid_min=75 WHERE $event={n};")),
            t.mutant(PredicateBoundary::JoinFanout,&format!("INSERT INTO $events VALUES ({},{n},'$carrier','$miss',75,80);",u32::from(n)+2)),
            t.mutant(PredicateBoundary::WindowBoundary,&format!("UPDATE $frontiers SET $through_min=50 WHERE {horizon}; UPDATE $events SET $kind='$miss',$source='$carrier',$valid_min=75 WHERE $event={n};")),
        ]
    };
    Turn {
        causal,
        request,
        oracle,
        reply,
    }
}
