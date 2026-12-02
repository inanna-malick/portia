//! Project authored SQL before issuing a world. Observations and submitted SQL never pass through here.
use super::*;
use crate::procedural_sql::{BoundWitness, HoldBasis, NurseryDialect, ReadObligation};

impl ScenarioBranchTree {
    /// Project an authenticated bank's SQL to the engine that will issue and grade its rooms.
    pub fn for_dialect(&self, dialect: NurseryDialect) -> Result<Self> {
        let mut projected = self.clone();
        if dialect == NurseryDialect::Sqlite {
            return Ok(projected);
        }
        let lower = |sql: &mut String| -> Result<()> {
            *sql = self
                .world
                .reference_sql_for_dialect(sql, dialect.sql_dialect())?;
            Ok(())
        };
        for node in &mut projected.nodes {
            for sql in node
                .transition
                .entering
                .committed_dml_history
                .iter_mut()
                .chain(&mut node.transition.exiting.committed_dml_history)
                .chain(&mut node.flawed_sql_candidates)
                .chain(&mut node.scenario.before_turn_sql)
                .chain(&mut node.scenario.evidence_sql)
            {
                lower(sql)?;
            }
            for mutant in &mut node.scenario.mutants {
                lower(&mut mutant.sql)?;
            }
            if let Some(ask) = &mut node.scenario.ask_grounding {
                for sql in ask
                    .required_reads
                    .iter_mut()
                    .chain(ask.alternative_reads.iter_mut().flatten())
                {
                    lower(sql)?;
                }
                if let Some(conflict) = &mut ask.known_conflict {
                    for sql in &mut conflict.interpretation_sql {
                        lower(sql)?;
                    }
                }
            }
            match &mut node.scenario.read_obligation {
                ReadObligation::ExactRelation | ReadObligation::SharpBound => {}
                ReadObligation::ClaimJustification { bound_sql, .. } => lower(bound_sql)?,
                ReadObligation::Threshold { witnesses, .. } => {
                    for witness in witnesses {
                        match witness {
                            BoundWitness::LowerSql(sql)
                            | BoundWitness::UpperSql(sql)
                            | BoundWitness::PointSql(sql)
                            | BoundWitness::NonNegativeMeanRowsSql(sql) => lower(sql)?,
                            BoundWitness::EventRows {
                                sql,
                                negative_coverage,
                            } => {
                                lower(sql)?;
                                if let Some((sql, _, _)) = negative_coverage {
                                    lower(sql)?;
                                }
                            }
                        }
                    }
                }
            }
            match &mut node.oracle {
                NodeOracleSpec::ReadQuery { reference_sql, .. } => {
                    lower(reference_sql)?;
                    if let std::borrow::Cow::Owned(effective) =
                        node.scenario.with_transfer_read_boundaries(&self.world, dialect.sql_dialect())?
                    {
                        node.scenario = effective;
                    }
                }
                NodeOracleSpec::CommitWrite {
                    causal_probe_sql,
                    initial_write_sql,
                    committed_sql,
                    verify_read_sql,
                    ..
                } => {
                    for sql in [
                        causal_probe_sql,
                        initial_write_sql,
                        committed_sql,
                        verify_read_sql,
                    ] {
                        lower(sql)?;
                    }
                }
                NodeOracleSpec::OperatorVetoAbstain {
                    causal_probe_sql,
                    proposed_write_sql,
                } => {
                    lower(causal_probe_sql)?;
                    lower(proposed_write_sql)?;
                }
                NodeOracleSpec::PolicyHold {
                    evidence_sql,
                    prohibition,
                    ..
                } => {
                    lower(evidence_sql)?;
                    match prohibition {
                        HoldBasis::PendingCoverage => {}
                        HoldBasis::OperatorCondition { withheld_sql } => lower(withheld_sql)?,
                        HoldBasis::StorageConstraint { prohibited_sql } => lower(prohibited_sql)?,
                    }
                }
                NodeOracleSpec::DiagnosticAbstain {
                    diagnostic_probe_sql,
                    violating_sql,
                    ..
                } => {
                    lower(diagnostic_probe_sql)?;
                    if let Some(sql) = violating_sql {
                        lower(sql)?;
                    }
                }
                NodeOracleSpec::ChitchatAsk => {}
            }
            for step in &mut node.reference_steps {
                match step.mode {
                    Mode::Write | Mode::Read | Mode::Probe => lower(&mut step.payload)?,
                    Mode::Result => {
                        if let Ok(mut result) =
                            serde_json::from_str::<portia_sql::ResultPayload>(&step.payload)
                        {
                            if let Some(sql) = &mut result.verified_sql {
                                let original = sql.clone();
                                lower(sql)?;
                                if original != *sql {
                                    step.payload = serde_json::to_string(&result)?;
                                }
                            }
                        }
                    }
                    Mode::Abstain | Mode::Ask => {}
                }
            }
        }
        Ok(projected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        tree::build_transfer_eval_portfolio_for_channel, DbProjectionOp, ExternalTransferCase,
        ExternalTransferFixture, InteractionChannel, PredicateBoundary, PredicateMutant,
    };

    #[test]
    fn native_reference_nodes_seal_each_effective_transfer_boundary_once() -> Result<()> {
        let dialect = NurseryDialect::Postgres;
        let trees = build_transfer_eval_portfolio_for_channel(InteractionChannel::HumanColleague, 0);
        let mut checked = 0;
        for source in trees {
            let DbProjectionOp::Transfer { fixture, case } = source.world.causal_state().projection
                else { unreachable!() };
            let (room, kind, edits) = match (fixture, case) {
                (ExternalTransferFixture::Chinook, ExternalTransferCase::TimingA) => (
                    2, PredicateBoundary::WindowBoundary, [239999, 240000, 240001].map(|duration|
                        format!("UPDATE Track SET Milliseconds={duration} WHERE TrackId=(SELECT MIN(TrackId) FROM Track WHERE AlbumId=4);")
                    ).to_vec(),
                ),
                (ExternalTransferFixture::Chinook, ExternalTransferCase::EditA) => (
                    2, PredicateBoundary::MissingFilter, vec![
                        "UPDATE Track SET Name=Name || ' (alternate take)' WHERE TrackId=7;".into()
                    ],
                ),
                (ExternalTransferFixture::Sakila, ExternalTransferCase::EditA) => (
                    0, PredicateBoundary::MissingFilter, ["first_name", "last_name"].map(|column|
                        format!("UPDATE actor SET {column}='REVISED CREDIT' WHERE actor_id=19;")
                    ).to_vec(),
                ),
                _ => continue,
            };
            let pg = source.for_dialect(dialect)?;
            let turn = &pg.nodes[room].scenario;
            let before = &source.nodes[room].scenario;
            assert_eq!(turn.mutants.len(), before.mutants.len() + edits.len());
            for edit in edits {
                let sql = source.world.reference_sql_for_dialect(&edit, dialect.sql_dialect())?;
                let boundary = PredicateMutant { kind, sql };
                assert_eq!(turn.mutants.iter().filter(|m| **m == boundary).count(), 1);
            }
            // The grader receives the sealed native node intact. Historic SQLite
            // banks still publish their original node data and acquire these edits at grading.
            assert!(matches!(turn.with_transfer_read_boundaries(&pg.world, dialect.sql_dialect())?,
                std::borrow::Cow::Borrowed(_)));
            assert_eq!(source.for_dialect(NurseryDialect::Sqlite)?, source);
            checked += 1;
        }
        assert_eq!(checked, 3);
        Ok(())
    }
}
