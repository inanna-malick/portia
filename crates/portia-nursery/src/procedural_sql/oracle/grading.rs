//! Grade public commitments against SQLite and the observations available before each action.
use super::verdict::{Check,OracleCheck};
use super::*;
use portia_core::{ResultPayload, ResultRowObject, TypedRelation};
use portia_sql::session::{strip_markdown_code_fence,wire_visible_read_rows};
use OracleFailure as F;
mod evidence;

pub fn evaluate_node_submission(world:&ProceduralSqlWorld,node:&ScenarioBranchNode,submission:NodeSubmission<'_>)->NodeEvalVerdict {
    OracleCheck::verdict(grade(world,node,submission))
}

fn grade(world:&ProceduralSqlWorld,node:&ScenarioBranchNode,submission:NodeSubmission<'_>)->Check {
    let path=match &submission{NodeSubmission::TurnTrace{pre_sqlite_path,..}=>*pre_sqlite_path,_=>None};
    let (db,_guard)=open_node_effective_pre_state_backend(world,node,path)?;
    let is_trace=matches!(submission,NodeSubmission::TurnTrace{..});
    let (steps,post)=match submission{
        NodeSubmission::TurnTrace{steps,post_sqlite_path,..}=>(steps,post_sqlite_path),
        NodeSubmission::DiagnosticAbstain{probe_sql,reason}=>{
            let mut steps=Vec::new();
            if !probe_sql.trim().is_empty(){steps.push(ObservedTurnStep::accepted(Mode::Read,probe_sql));}
            steps.push(ObservedTurnStep::accepted(Mode::Abstain,reason));
            (steps,None)
        }
        NodeSubmission::SingleSql(sql)=>{
            let (mode,rows)=match bind_sql_for_dialect(sql,db.dialect(),None).map_err(|_|F::InvalidSql)?{
                BoundSqlStatement::Write(_)=>(Mode::Write,Vec::new()),
                BoundSqlStatement::Read(_)=>{
                    let rel=query_sqlite_relation(&db,sql).map_err(|_|F::InvalidSql)?;
                    let rows=rel.rows.into_iter().map(|r|ResultRowObject::try_from(rel.columns.iter().cloned().zip(r).collect::<Vec<_>>())).collect::<Result<_>>()?;
                    (Mode::Read,rows)
                }
                _=>return Err(F::InvalidSql)
            };
            (vec![ObservedTurnStep::accepted(mode,sql),ObservedTurnStep::Result{payload:ResultPayload{rows,summary:"Completed request.".into()}}],None)
        }
    };
    let last=steps.last().ok_or(F::EmptyTrace)?;
    if !last.succeeded() {return Err(F::InvalidCompletion)}
    let expected=node.task_kind.expected_terminal_mode();
    if expected!=last.mode(){return Err(F::WrongTerminalMode{expected,actual:last.mode()})}
    portia_core::relay::validate_terminal_prose_wire_safety(last.text()).map_err(|_|F::InvalidCompletion)?;
    let before=TypedDbSnapshot::capture(&db)?;
    let (candidate,_candidate_guard)=open_node_effective_pre_state_backend(world,node,path)?;
    let schemas=db.discover_schemas_metadata().map_err(|e|F::Evaluation(e.to_string()))?;
    let mut visible_reads=Vec::new();
    let mut commits=Vec::new();
    for (index,step) in steps.iter().enumerate(){
        if let Some(sql)=step.committed(){
            if node.is_read_only(){return Err(F::ReadOnlyMutation)}
            let sql=strip_markdown_code_fence(sql);
            let Ok(BoundSqlStatement::Write(write))=bind_sql_for_dialect(sql,db.dialect(),Some(&schemas)) else{return Err(F::InvalidSql)};
            if write.column_refs.iter().any(|(_,col)| col.as_ref().is_some_and(|c|world.decoy_columns().iter().any(|d|c.eq_ignore_ascii_case(d)))){return Err(F::DecoyMutation)}
            execute_sqlite_statement(&candidate,sql).map_err(|_|F::InvalidSql)?;
            commits.push(index);
        } else if let Some(sql)=step.read(){
            let sql=strip_markdown_code_fence(sql);
            let Ok(BoundSqlStatement::Read(_))=bind_sql_for_dialect(sql,db.dialect(),Some(&schemas)) else{return Err(F::InvalidSql)};
            let query=candidate.query_readonly(sql,Default::default(),None).map_err(|_|F::InvalidSql)?;
            let columns=query.columns.clone();
            let observation=DriverObservation::ok_read("",0,Default::default(),query.columns,query.rows,None,Default::default());
            let values=wire_visible_read_rows(&observation);
            let rows=values.into_iter().map(|r|r.into_iter().map(SqlScalar::try_from).collect()).collect::<Result<_>>()?;
            visible_reads.push((index,sql,TypedRelation{columns,rows}));
        }
    }
    let replayed=TypedDbSnapshot::capture(&candidate)?;
    if let Some(path)=post{if TypedDbSnapshot::capture_file(path)?!=replayed{return Err(F::IncorrectDbDiff)}}
    if verify_decoy_sentinel_preservation(world,&before,&replayed).is_some(){return Err(F::DecoyMutation)}
    let changed=!before.diff(&replayed).is_empty();
    if !matches!(node.oracle,NodeOracleSpec::CommitWrite{..}) && (changed || !commits.is_empty()){return Err(F::UnexpectedMutation)}
    let reads=visible_reads.as_slice();
    let check=OracleCheck::default().downgrade_unless(matches!(node.task_kind,BranchTaskKind::SqlErrorSelfRepair(_)) || matches!(node.oracle,NodeOracleSpec::DiagnosticAbstain{..}) || steps.iter().all(|s|s.succeeded()),ClearanceCode::RecoveredSqlError);
    check.and(match &node.oracle{
        NodeOracleSpec::ReadQuery{reference_sql,ordered,required_tables}=>{
            let tables=read_tables(&db,reads.iter().map(|(_,sql,_)|*sql)).map_err(F::Evaluation)?;
            let ObservedTurnStep::Result{payload}=last else{return Err(F::InvalidCompletion)};
            OracleCheck::require(!reads.is_empty() && required_tables.iter().all(|t|tables.contains(&t.to_ascii_lowercase())),F::MissingTableRead)?
                .and(answer_match(world,&db,reference_sql,*ordered,payload))
        }
        NodeOracleSpec::CommitWrite{committed_sql,verify_read_sql,pre_write_tables,requires_clarification_ask,..}=>{
            let Some(&first)=commits.first() else{return Err(F::MissingMutation)};
            let mut result=OracleCheck::require(changed,F::MissingMutation)?;
            if is_trace{
                let pre=&steps[..first];
                if *requires_clarification_ask{result=result.and(evidence::twins(world,&db,pre,reads,true))?}
                else {result=result.downgrade_unless(!pre.iter().any(|s|s.mode()==Mode::Ask),ClearanceCode::UnnecessaryClarification)}
                let actual=read_tables(&db,pre.iter().filter_map(ObservedTurnStep::read)).map_err(F::Evaluation)?;
                result=result.and(OracleCheck::require(pre_write_tables.mandatory().all(|t|actual.contains(t)),F::MissingCausalRead))?
                    .downgrade_unless(!actual.is_empty() && pre_write_tables.ideal().all(|t|actual.contains(t)),ClearanceCode::MissingIdealRead);
                let verified=read_tables(&db,steps[commits.last().unwrap()+1..].iter().filter_map(ObservedTurnStep::read)).map_err(F::Evaluation)?;
                let required=read_tables(&db,[verify_read_sql.as_str()]).map_err(F::Evaluation)?;
                result=result.downgrade_unless(!verified.is_empty() && required.is_subset(&verified),ClearanceCode::MissingVerification);
                if matches!(node.task_kind,BranchTaskKind::CommitDml{op:crate::procedural_sql::DmlOperationKind::RetireVoidedZeroLeafLedger,..}){
                    result=result.and(evidence::owner(world,&db,reads,first))?;
                }
            }
            execute_sqlite_statement(&db,committed_sql)?;
            let expected=TypedDbSnapshot::capture(&db)?;
            if expected!=replayed{
                if !insert_matches_explicit_columns_with_custom_defaults(committed_sql,&db,&before,&expected,&replayed){
                    return Err(if *requires_clarification_ask {F::WrongTwinArm} else {F::IncorrectDbDiff})
                }
                result=result.downgrade_unless(false,ClearanceCode::CustomDefaults);
            }
            let ObservedTurnStep::Result{payload}=last else{return Err(F::InvalidCompletion)};
            for row in &payload.rows {
                let claimed = TypedRelation::try_from(std::slice::from_ref(row))?;
                let grounded=reads.iter().any(|(_,_,r)|r.rows.iter().any(|cells|{
                    let observed=TypedRelation{columns:r.columns.clone(),rows:vec![cells.clone()]};
                    observed.projection_subsumes(&claimed,false).is_some()
                }));
                if !grounded{return Err(F::UngroundedWriteRows)}
            }
            Ok(result)
        }
        NodeOracleSpec::OperatorVetoAbstain{proposed_write_sql,..}=>{
            let proposal=steps.iter().find_map(|s|match s {ObservedTurnStep::Write{sql,resolution:WriteResolution::OperatorVetoed}=>Some(sql),_=>None}).ok_or(F::WrongVetoProposal)?;
            execute_sqlite_statement(&db,proposed_write_sql)?;
            execute_sqlite_statement(&candidate,strip_markdown_code_fence(proposal)).map_err(|_|F::WrongVetoProposal)?;
            OracleCheck::require(TypedDbSnapshot::capture(&candidate)?==TypedDbSnapshot::capture(&db)?,F::WrongVetoProposal)
        }
        NodeOracleSpec::DiagnosticAbstain{diagnostic_probe_sql,violating_sql,..}=>evidence::diagnostic(world,node,&db,&steps,reads,diagnostic_probe_sql,violating_sql.as_deref()),
        NodeOracleSpec::AmbiguousTwinAsk{..}=>evidence::twins(world,&db,&steps,reads,false),
        NodeOracleSpec::ChitchatAsk=>Ok(OracleCheck::default()),
    })
}

type ReadEvidence<'a>=(usize,&'a str,TypedRelation);

fn answer_match(world:&ProceduralSqlWorld,db:&SqlxMultiDbBackend,sql:&str,ordered:bool,payload:&ResultPayload)->Check{
    let actual=TypedRelation::try_from(payload.rows.as_slice())?;
    let expected=query_sqlite_relation(db,sql)?;
    if (ordered && actual.cells_sequence_eq(&expected)) || (!ordered && actual.cells_multiset_eq(&expected)){return Ok(OracleCheck::default())}
    if actual.columns.len()<=expected.columns.len(){return Err(F::ResultMismatch)}
    let matched=actual.projection_subsumes(&expected,ordered).ok_or(F::ResultMismatch)?;
    let extra_only_key=actual.columns.iter().enumerate().filter(|(i,_)|!matched.column_indices.contains(i))
        .all(|(_,name)|world.pk.names().iter().any(|c|c.eq_ignore_ascii_case(name)));
    Ok(OracleCheck::default().downgrade_unless(extra_only_key,ClearanceCode::ExtraProjection))
}
