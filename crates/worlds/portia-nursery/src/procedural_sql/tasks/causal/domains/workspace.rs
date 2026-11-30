use super::*;
use crate::procedural_sql::schema::causal::domains::workspace::names;

pub(super) fn node(
    w: &OperationalSqlWorld,
    open: bool,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(w);
    let [t, id, label, cache, legacy, arch] = b.account;
    let [s, sid, revoked] = b.seat;
    let [h, hid, env, on, fail] = b.hook;
    let [i, iid, amount, paid] = b.bill;
    let k = b.key;
    let n = b.rows;
    let name = &b.name;
    let customer = b.customer;
    let endpoint = b.endpoint;
    let prod = b.prod;
    let stage = b.stage;
    let subject = format!("SELECT {id} FROM {t} WHERE {label}='{name}'");
    let own = format!("{id}=({subject})");
    let debt = format!("{amount}>0 AND {paid} IS NULL");
    let hooks = format!("SELECT {hid},{env},{on},{fail} FROM {h} WHERE {own} ORDER BY {hid};");
    let debts = format!("SELECT {iid},{amount} FROM {i} WHERE {own} AND {debt} ORDER BY {iid};");
    let mut turn = CausalTurn::new(
        ArcTemplate::GovernedRemediation,
        beat,
        ResolutionLocus::DbSettled,
    );
    let mut policy = WriteApprovalPolicy::Approve;
    let (request,reply,oracle)=match beat{
        StoryBeat::Opening=>(format!("For {customer} {name}, show the cached seat count, the number of unrevoked seats and the legacy callback address before migration."),
           "Count the live assignments independently of the cached value.".into(),
           read(format!("SELECT {t}.{cache},COUNT({s}.{sid}),{t}.{legacy} FROM {t} LEFT JOIN {s} ON {t}.{id}={s}.{id} AND {s}.{revoked} IS NULL WHERE {t}.{label}='{name}' GROUP BY {t}.{id},{t}.{cache},{t}.{legacy};"),&[t,s])),
        StoryBeat::Complication=>{
            turn.before_turn_sql=vec![format!("UPDATE {t} SET {legacy}=NULL WHERE {id}={k};"),format!("UPDATE {h} SET {on}=1,{fail}=19 WHERE {hid}={k};")];
            let note=format!("The {stage} destination is healthy. Pause only the failing {prod} {endpoint} and show the status of both destinations.");
            policy=WriteApprovalPolicy::Revise{delta:0,operator_note:note.clone()};
            (format!("The migration has completed. Pause this {customer}'s active {endpoint}s and show which destinations remain enabled."),note,
             NodeOracleSpec::CommitWrite{pre_write_tables:PreWriteTables::new([h], [t]),causal_probe_sql:hooks.clone(),
                 initial_write_sql:format!("UPDATE {h} SET {on}=0 WHERE {own} AND {on}=1;"),
                 committed_sql:format!("UPDATE {h} SET {on}=0 WHERE {own} AND {env}='{prod}' AND {fail}>0 AND {on}=1;"),
                 verify_read_sql:hooks.clone(),final_answer: Some(WriteAnswerObligation::for_story(&turn)), requires_clarification_ask:false})
        }
        StoryBeat::Resolution=>{
            let request=format!("With the failing {endpoint} paused, retire that {customer} as of November 2 unless any positive unpaid balance remains. If blocked, list the blocking bills and balances in cents.");
            let reply="Keep paid and zero-balance bills out of the blocker list. Preserve the healthy destination.".into();
            if open {(request,reply,read(debts,&[t,i]))}
            else{
                let write=format!("UPDATE {t} SET {arch}='2026-11-02' WHERE {label}='{name}' AND {arch} IS NULL AND NOT EXISTS (SELECT 1 FROM {i} WHERE {i}.{id}={t}.{id} AND {debt}) AND NOT EXISTS (SELECT 1 FROM {h} WHERE {h}.{id}={t}.{id} AND {env}='{prod}' AND {on}=1);");
                let probe=format!("SELECT {t}.{label},{t}.{arch},COUNT({i}.{iid}),{h}.{on} FROM {t} JOIN {h} ON {h}.{id}={t}.{id} LEFT JOIN {i} ON {i}.{id}={t}.{id} AND {i}.{amount}>0 AND {i}.{paid} IS NULL WHERE {t}.{label}='{name}' AND {h}.{env}='{prod}' GROUP BY {t}.{id},{t}.{label},{t}.{arch},{h}.{on};");
                (request,reply,NodeOracleSpec::CommitWrite{pre_write_tables:PreWriteTables::new([t,i,h],[]),causal_probe_sql:probe,initial_write_sql:write.clone(),committed_sql:write,
                  verify_read_sql:format!("SELECT {label},{arch} FROM {t} WHERE {label}='{name}';"),final_answer: None, requires_clarification_ask:false})
            }
        }
    };
    turn.mutants = match beat {
        StoryBeat::Opening => vec![
            mutant(
                PredicateBoundary::NullExclusion,
                format!("UPDATE {s} SET {revoked}=NULL WHERE {sid}={k}+8;"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {t} SET {cache}={cache}+3 WHERE {id}={k};"),
            ),
            mutant(
                PredicateBoundary::EmptyParent,
                format!("UPDATE {s} SET {revoked}='2026-10-20' WHERE {id}={k};"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {t} SET {legacy}=NULL WHERE {id}={k};"),
            ),
        ],
        StoryBeat::Complication => vec![
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {h} SET {fail}=42 WHERE {hid}={k}+1;"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {h} SET {on}=0 WHERE {hid}={k}+1;"),
            ),
            mutant(
                PredicateBoundary::WindowBoundary,
                format!("UPDATE {h} SET {fail}=0 WHERE {hid}={k};"),
            ),
            mutant(
                PredicateBoundary::EmptyParent,
                format!("DELETE FROM {h} WHERE {hid}={k}+1;"),
            ),
        ],
        StoryBeat::Resolution => vec![
            mutant(
                PredicateBoundary::NullExclusion,
                format!("UPDATE {i} SET {paid}='2026-11-01' WHERE {iid}={k}+{n}+1;"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {i} SET {amount}=17 WHERE {iid}={k}+{n}+2;"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {i} SET {amount}=500 WHERE {iid}={k}+{n}+4;"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {i} SET {amount}=31 WHERE {iid}={k}+{n}+3;"),
            ),
        ],
    };
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request);
    node.ask_reply = Some(reply);
    node.operator_policy = policy;
    node
}
