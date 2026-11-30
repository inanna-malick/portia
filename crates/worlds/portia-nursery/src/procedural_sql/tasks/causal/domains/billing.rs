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
        scope.push_str(&format!(" AND EXISTS (SELECT 1 FROM {journal} WHERE {journal}.{iid}={i}.{iid} AND ({journal}.{exception} IS NULL OR {journal}.{exception}<>'void'))"));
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
