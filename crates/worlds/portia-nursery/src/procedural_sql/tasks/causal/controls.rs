//! Matched date-ambiguity controls and a deliberate change of subject on a real billing database.
use super::domains::{mutant, read, read_with_order};
use crate::procedural_sql::schema::causal::domains::billing::{names, Billing};
use crate::procedural_sql::*;

pub(crate) fn node(world: &ProceduralSqlWorld, control: ScenarioControl, beat: StoryBeat,
    coord: BranchNodeCoord, session: &SessionEnvelope, entering: &NodeWorldState) -> ScenarioBranchNode {
    if control == ScenarioControl::AudienceClaimSupport {
        return super::domains::node(world, beat, coord, session, entering);
    }
    let model = world.operational().expect("billing control requires an operational seed");
    let billing = names(model);
    if control == ScenarioControl::ContextSwitchHygiene {
        return switch_customer(&billing, beat, coord, session, entering);
    }
    if beat == StoryBeat::Opening {
        return super::domains::node(world, beat, coord, session, entering);
    }
    let [table, effective, entered, cost] = billing.tariff;
    let price = billing.corrected_original_tier;
    let read_column = |expr: &str| format!("SELECT {expr} FROM {table} WHERE {cost}={price};");
    let pair = read_column(&format!("{effective},{entered}"));
    let canonical = format!("What was the effective date of the {price}-cent rate correction?");
    let ambiguous = format!("What was the date of the {price}-cent rate correction?");
    let question = format!("For the {price}-cent rate correction, do you need the effective date or the entry date?");
    let is_choice = control == ScenarioControl::HumanIntentChoice && beat == StoryBeat::Complication;
    let mut turn = CausalTurn::new(ArcTemplate::BitemporalBilling, beat, if is_choice {
        ResolutionLocus::HumanIntentChoice
    } else {
        ResolutionLocus::DbSettled
    });
    // Each date, the identifying rate, and an unrelated rate vary independently.
    turn.mutants = vec![
        mutant(PredicateBoundary::EffectiveTime, format!("UPDATE {table} SET {effective}='2026-10-29' WHERE {cost}={price};")),
        mutant(PredicateBoundary::WindowBoundary, format!("UPDATE {table} SET {entered}='2026-11-03' WHERE {cost}={price};")),
        mutant(PredicateBoundary::MissingFilter, format!("UPDATE {table} SET {effective}='2026-11-05' WHERE {cost}={};", billing.original)),
        mutant(PredicateBoundary::MissingFilter, format!("UPDATE {table} SET {cost}={} WHERE {cost}={price};", price-1)),
    ];
    if beat == StoryBeat::Resolution {
        let request = format!("For the audit record, give me both dates on that {price}-cent correction, effective date first.");
        return ScenarioBranchNode::operational(coord, session, entering, turn, read(pair, &[table]), request);
    }
    turn.evidence_sql.push(pair.clone());
    turn.clarification_question = Some(question.clone());
    let mut grounding = AskGrounding {
        required_reads: vec![pair],
        accepted_questions: vec![question.clone()],
        ..Default::default()
    };
    if !is_choice {
        grounding.known_conflict = Some(DisclosedColumnConflict {
            table: table.into(), columns: [effective.into(), entered.into()],
            role_labels: ["effective date".into(), "entry date".into()], canonical_role: 0,
            interpretation_sql: [read_column(effective), read_column(entered)],
            accepted_questions: vec![question],
        });
    }
    turn.ask_grounding = Some(grounding);
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn,
        read(read_column(effective), &[table]), canonical);
    if control != ScenarioControl::RedundantAsk {
        node.user_prompt = ambiguous;
        if is_choice { node.canonical_spec = Some(node.user_prompt.clone()); }
    }
    node.ask_reply = Some("Use the effective date for this ticket.".into());
    node
}

fn switch_customer(b: &Billing, beat: StoryBeat, coord: BranchNodeCoord, session: &SessionEnvelope,
    entering: &NodeWorldState) -> ScenarioBranchNode {
    let [accounts, key, name] = b.account;
    let [bills, bill, day, _, _, charge] = b.bill;
    let focal = &b.focal;
    let peer = format!("Peer {focal}");
    let (request, customers) = match beat {
        StoryBeat::Opening => (format!("How much did {focal} pay for Saturday, October 31, in cents?"), vec![focal.as_str()]),
        StoryBeat::Complication => (format!("Switching tickets. How much did {peer} pay for the same Saturday, in cents?"), vec![peer.as_str()]),
        StoryBeat::Resolution => ("Please put both subscribers on the reconciliation, one line per subscriber for October 31, sorted by name.".into(), vec![focal.as_str(),peer.as_str()]),
    };
    let filter = customers.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(",");
    let reference = format!("SELECT {name},SUM({charge}) FROM {accounts} JOIN {bills} ON {accounts}.{key}={bills}.{key} WHERE {name} IN ({filter}) AND {day}='2026-10-31' GROUP BY {name} ORDER BY {name};");
    let mut turn = CausalTurn::new(ArcTemplate::ContextSwitchHygiene, beat, ResolutionLocus::DbSettled);
    let k = b.key + b.rows;
    turn.mutants = vec![
        mutant(PredicateBoundary::MissingFilter, format!("UPDATE {bills} SET {charge}={charge}+19 WHERE {bill}={};", k+1)),
        mutant(PredicateBoundary::MissingFilter, format!("UPDATE {bills} SET {charge}={charge}+23 WHERE {bill}={};", k+3)),
        mutant(PredicateBoundary::WindowBoundary, format!("UPDATE {bills} SET {day}='2026-10-31' WHERE {bill}={};", k+4)),
        mutant(PredicateBoundary::MissingLineage, format!("UPDATE {bills} SET {key}={} WHERE {bill}={};", b.key+1, k+2)),
    ];
    let oracle = read_with_order(reference, &[accounts, bills], beat == StoryBeat::Resolution);
    ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request)
}
