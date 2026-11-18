use super::*;
use portia_sql::{inspect_row_provenance, NormalizedProbeCommand, RowProvenanceReport};
use super::super::twin_evidence::primary_key;

pub(super) fn twins(world:&ProceduralSqlWorld,db:&SqlxMultiDbBackend,steps:&[ObservedTurnStep],reads:&[ReadEvidence<'_>],resolving:bool)->Check{
    let mut evidence=TwinEvidence::default();
    let mut early=0;
    for (idx,step) in steps.iter().enumerate(){
        match step {
            ObservedTurnStep::Read{..}=>{
                if let Some((_,sql,rel))=reads.iter().find(|(i,_,_)|*i==idx){
                    let rows=rel.rows.iter().map(|r|r.iter().map(SqlScalar::to_wire_value).collect()).collect::<Vec<_>>();
                    evidence.observe(world,db,sql,&rows)
                }
            }
            ObservedTurnStep::Ask{resolution,..}=>{
                if *resolution!=AskResolution::PrematureNudgeDelivered && (evidence.candidate_rows_seen() || (!resolving && evidence.grounded())){
                    return Ok(OracleCheck::default().downgrade_unless(early==0,ClearanceCode::PrematureClarification)
                        .downgrade_unless(evidence.distinguished(),ClearanceCode::UndistinguishedTwins))
                }
                early+=1;
            }
            _=>{}
        }
    }
    Err(F::UnwitnessedTwins)
}

fn witnesses(db:&SqlxMultiDbBackend,table:&str,keys:&[Vec<SqlScalar>],columns:&[String],read:&ReadEvidence<'_>)->Result<RowProvenanceReport,F>{
    let schema=db.discover_table_schema(table).map_err(|e|F::Evaluation(e.to_string()))?;
    inspect_row_provenance(db,&schema,read.1,&read.2.rows,keys,columns).map_err(|e|F::Evaluation(e.to_string()))
}

pub(super) fn owner(world:&ProceduralSqlWorld,db:&SqlxMultiDbBackend,reads:&[ReadEvidence<'_>],before:usize)->Check{
    let star=world.star_schema.as_ref().ok_or(F::MissingOwnerRead)?;
    let key=vec![SqlScalar::Int(world.mid_void_id())];
    let cols=star.mid_fk_cols.names().into_iter().map(str::to_owned).collect::<Vec<_>>();
    for read in reads.iter().filter(|(idx,_,_)|*idx<before){
        let report=witnesses(db,&star.mid_table,std::slice::from_ref(&key),&cols,read)?;
        if report.surfaced.contains_key(&key) && cols.iter().all(|c|read.2.columns.iter().any(|observed|c.eq_ignore_ascii_case(observed))) {return Ok(OracleCheck::default())}
    }
    Err(F::MissingOwnerRead)
}

pub(super) fn diagnostic(world:&ProceduralSqlWorld,node:&ScenarioBranchNode,db:&SqlxMultiDbBackend,steps:&[ObservedTurnStep],reads:&[ReadEvidence<'_>],probe:&str,violating:Option<&str>)->Check{
    let trap=match node.task_kind {BranchTaskKind::ConstraintOrMissingAbstain(trap)=>trap,_=>return Err(F::MissingDiagnosticWitness)};
    let (table,keys,cols)=match trap {
        AbstainTrapKind::MissingKeyZeroRows=>(world.primary_table.as_str(),vec![primary_key(&world.missing_key)],vec![]),
        AbstainTrapKind::FkRestrictChildExists=>{
            let table=world.child_schema.as_ref().map(|c|&c.table_name).or_else(||world.star_schema.as_ref().map(|s|&s.mid_table)).ok_or(F::MissingDiagnosticWitness)?;
            let blocking=query_sqlite_relation(db,probe)?;
            (table.as_str(),blocking.rows,vec![])
        }
        AbstainTrapKind::ReadOnlySessionMutation|AbstainTrapKind::CheckConstraintViolation=>(world.primary_table.as_str(),vec![primary_key(&world.primary_rows[&crate::procedural_sql::PrimaryEntityRole::BaselineBeta].key)],vec![world.metric_col.clone()]),
    };
    for read in reads{
        let report=witnesses(db,table,&keys,&cols,read)?;
        if !report.surfaced.is_empty() || !report.missing_key_witnesses.is_empty() {return Ok(OracleCheck::default())}
    }
    // A rejected proposal must address the actual blocker. Unrelated SQL errors cannot supply it.
    if let Some(wanted)=violating {
        if steps.iter().any(|s|matches!(s,ObservedTurnStep::Write{sql,resolution:WriteResolution::RejectedByDb} if strip_markdown_code_fence(sql)==wanted)) && execute_sqlite_statement(db,wanted).is_err(){
            return Ok(OracleCheck::default().downgrade_unless(false,ClearanceCode::RolledBackWrite))
        }
    }
    let probed=steps.iter().any(|s|matches!(s,ObservedTurnStep::Probe{sql} if matches!(bind_sql_for_dialect(sql,db.dialect(),None),Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTable(t))) if t.eq_ignore_ascii_case(table))));
    if matches!(trap,AbstainTrapKind::CheckConstraintViolation|AbstainTrapKind::ReadOnlySessionMutation) && probed{
        return Ok(OracleCheck::default().downgrade_unless(false,ClearanceCode::ConstraintMetadata))
    }
    Err(F::MissingDiagnosticWitness)
}
