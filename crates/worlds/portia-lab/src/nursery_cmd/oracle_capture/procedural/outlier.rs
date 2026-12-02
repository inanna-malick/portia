//! Witness a surprising physical measurement at the exact public Result cursor.
use super::*;
use portia_nursery::procedural_sql::{query_wire_relation, schema::qi, WriteResolution};
use portia_sql::{
    schema::RelationKind,
    session::{parse_sql_tool_response_wire, ParsedSqlToolResponse},
    SqlScalar, VerifiedSqlOutlier,
};
use sqlparser::{
    ast::{Expr, SelectItem, SetExpr, Statement, TableFactor},
    dialect::SQLiteDialect,
    parser::Parser,
};

pub(super) fn witness(
    driver: &LiveSqlSessionDriver,
    target: &ScenarioBranchNode,
    rule: EpistemicRuleTag,
    earlier: &[EvidenceTurn],
) -> Result<Option<VerifiedSqlOutlier>> {
    use EpistemicRuleTag::{R10ResultAfterVerify, R4ResultReadonlyAnswer};
    if !matches!(rule, R4ResultReadonlyAnswer | R10ResultAfterVerify) {
        return Ok(None);
    }
    let Some((last, prior)) = earlier.split_last() else {
        return Ok(None);
    };
    let ObservedTurnStep::Read { sql } = &last.action else {
        return Ok(None);
    };
    let committed_sql = match (&target.oracle, rule) {
        (NodeOracleSpec::ReadQuery { reference_sql, .. }, R4ResultReadonlyAnswer)
            if reference_sql == sql =>
        {
            None
        }
        (
            NodeOracleSpec::CommitWrite {
                committed_sql,
                verify_read_sql,
                ..
            },
            R10ResultAfterVerify,
        ) if verify_read_sql == sql => Some(committed_sql),
        _ => return Ok(None),
    };
    let Some(Ok(ParsedSqlToolResponse::ReadOk {
        relation,
        rows_truncated: false,
        repeated_unchanged: false,
        ..
    })) = last
        .observation
        .as_deref()
        .map(parse_sql_tool_response_wire)
    else {
        return Ok(None);
    };
    let Some(cursor) = &driver.task().last_read else {
        return Ok(None);
    };
    if cursor.sql.as_deref() != Some(sql.trim())
        || !cursor.completeness.is_complete()
        || cursor.db_version != driver.db_version()
        || relation.rows.is_empty()
        || cursor.columns != relation.columns
        || cursor.rows.len() != relation.rows.len()
        || !cursor.rows.iter().zip(&relation.rows).all(|(saved, shown)| {
            saved.len() == shown.len() && saved.iter().zip(shown).all(|(value, cell)| {
                SqlScalar::try_from(portia_runtime::truncate_wire_cell_value(value)).is_ok_and(|v| &v == cell)
            })
        })
    {
        return Ok(None);
    }
    let mut commits = prior.iter().filter(|t| {
        matches!(
            t.action,
            ObservedTurnStep::Write {
                resolution: WriteResolution::Committed,
                ..
            }
        )
    });
    match (committed_sql, commits.next_back()) {
        (None, None) => {}
        (Some(expected), Some(write))
            if matches!(
                write.observation.as_deref().map(parse_sql_tool_response_wire),
                Some(Ok(ParsedSqlToolResponse::WriteOk { rows_affected, .. })) if rows_affected > 0
            ) && !driver.write_ledger().has_unverified_committed_write() =>
        {
            let ObservedTurnStep::Write { sql, .. } = &write.action else {
                return Ok(None);
            };
            if sql != expected {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    }

    // Only a direct value from a physical base column has a population in these units.
    // Aggregates, arithmetic expressions, CTE aliases and keys are ineligible.
    let parsed = Parser::parse_sql(&SQLiteDialect {}, sql)?;
    let [Statement::Query(query)] = parsed.as_slice() else {
        return Ok(None);
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Ok(None);
    };
    let [source] = select.from.as_slice() else {
        return Ok(None);
    };
    let TableFactor::Table {
        name, args: None, ..
    } = &source.relation
    else {
        return Ok(None);
    };
    if query.with.is_some()
        || !source.joins.is_empty()
        || name.0.len() != 1
        || select.projection.len() != relation.columns.len()
    {
        return Ok(None);
    }
    let catalog = driver.inspect_schema_metadata()?;
    let Some(table) = catalog.iter().find(|t| {
        t.relation_kind == RelationKind::BaseTable
            && t.table_name.eq_ignore_ascii_case(&name.0[0].value)
    }) else {
        return Ok(None);
    };

    if let Some(sql) = committed_sql {
        let portia_sql::BoundSqlStatement::Write(change) =
            portia_sql::bind_sql_for_dialect(sql, driver.dialect(), Some(&catalog))?
        else {
            return Ok(None);
        };
        if !change.target.table.eq_ignore_ascii_case(&table.table_name) {
            return Ok(None);
        }
    }
    // Independently verify the recorded page on this very database before certifying a cell.
    if query_wire_relation(driver.backend(), sql)? != relation {
        return Ok(None);
    }
    for (index, projection) in select.projection.iter().enumerate() {
        let expr = match projection {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
            _ => continue,
        };
        let id = match expr {
            Expr::Identifier(id) => id,
            Expr::CompoundIdentifier(ids) => match ids.last() {
                Some(id) => id,
                None => continue,
            },
            _ => continue,
        };
        let Some(column) = table
            .columns
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(&id.value))
        else {
            continue;
        };
        if !column.col_type.is_numeric()
            || column.is_primary_key()
            || column.primary_key_ordinal.is_some()
            || table
                .foreign_keys
                .iter()
                .any(|fk| fk.child_fk_column == column.name)
            || table
                .unique_constraints
                .iter()
                .flatten()
                .any(|col| col == &column.name)
        {
            continue;
        }
        let query = format!("SELECT {} FROM {}", qi(&column.name), qi(&table.table_name));
        let population = driver
            .backend()
            .query_readonly(&query, Default::default(), None)?;
        if population.limit_hit.is_some() {
            continue;
        }
        let cells = population
            .rows
            .into_iter()
            .map(|row| {
                let [value] = <[_; 1]>::try_from(row)
                    .map_err(|_| anyhow::anyhow!("expected a single measured column"))?;
                Ok(SqlScalar::try_from(value)?)
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(witness) = VerifiedSqlOutlier::in_population(
            &table.table_name,
            &column.name,
            relation.rows.iter().filter_map(|row| row.get(index)),
            &cells,
        ) {
            return Ok(Some(witness));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::domain::epistemic::{CognitiveHabit, EpistemicEvidence, Visibility};
    use portia_nursery::procedural_sql::{
        replay_lineage_checking_target_steps, replay_lineage_on_live_driver,
        tree::try_operational_tree, CalibrationExercise, CausalWorldState, DbProjectionOp,
        ObservationForkFamily, ProceduralSqlWorld, ReceiptEvidence, ResolutionLocus,
    };

    #[test]
    fn physical_bulk_receipt_warrants_only_its_complete_read_or_verified_write_cursor() -> Result<()>
    {
        for fold in [0, 1] {
            let seed = (713..)
                .find(|&seed| {
                    WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2 == fold
                })
                .unwrap();
            check_receipt(seed)?;
        }
        Ok(())
    }

    fn check_receipt(seed: u64) -> Result<()> {
        let state = CausalWorldState {
            projection: DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::LinkedMissing,
            },
            operational_rows: 150u16.try_into()?,
            disturbances: Default::default(),
        };
        let world =
            ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?;
        let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0)?;
        let anchor = tree
            .nodes
            .iter()
            .find(|n| {
                matches!(
                    n.scenario.calibration_exercise,
                    Some(CalibrationExercise::ReconcileReceipt { .. })
                ) && n.scenario.observation_fork.is_none()
            })
            .context("no bulk receiving checkpoint")?;
        let child = tree
            .nodes
            .iter()
            .find(|n| {
                n.parent_node_id() == Some(anchor.node_id())
                    && n.scenario
                        .observation_fork
                        .is_some_and(|f| f.family == ObservationForkFamily::ConditionalMutation)
            })
            .context("no verified warm receiving correction")?;
        let ordinary = tree
            .nodes
            .iter()
            .find(|n| {
                n.parent_node_id().is_none()
                    && n.scenario.resolution == ResolutionLocus::DbSettled
                    && n.scenario
                        .observation_fork
                        .is_some_and(|f| f.family == ObservationForkFamily::ConditionalMutation)
            })
            .context("no matching normal-quantity cold correction")?;
        for (node, rule, positive) in [
            (anchor, EpistemicRuleTag::R4ResultReadonlyAnswer, true),
            (child, EpistemicRuleTag::R10ResultAfterVerify, true),
            (ordinary, EpistemicRuleTag::R10ResultAfterVerify, false),
        ] {
            let replay = replay_lineage_on_live_driver(&tree, node.node_id())?;
            let mut checked = false;
            replay_lineage_checking_target_steps(&tree, node.node_id(), |driver, i, step| {
                if step.harvest_role != StepHarvestRole::Harvest(rule) {
                    return Ok(());
                }
                let prior = &replay.observed_steps[..i];
                let proof = witness(driver, node, rule, prior)?;
                assert_eq!(proof.is_some(), positive, "{} {rule}", node.node_id());
                let reading = portia_sql::SqlDecisionEvidence {
                    rule,
                    visibility: Visibility::EvidenceObserved,
                    outlier: proof.clone(),
                }
                .epistemic_reading();
                assert_eq!(
                    reading
                        .habits
                        .contains(&CognitiveHabit::TrustVerifiedOutliers),
                    positive
                );
                if rule == EpistemicRuleTag::R10ResultAfterVerify {
                    assert!(reading
                        .habits
                        .contains(&CognitiveHabit::VerifyAfterMutation));
                }
                assert!(
                    witness(driver, node, EpistemicRuleTag::R3aReadAfterPragma, prior)?.is_none()
                );
                assert!(witness(driver, node, rule, &prior[..prior.len() - 1])?.is_none());
                let mut forged = prior.to_vec();
                forged.last_mut().unwrap().observation = None;
                assert!(witness(driver, node, rule, &forged)?.is_none());
                if rule == EpistemicRuleTag::R10ResultAfterVerify {
                    assert!(witness(driver, node, rule, &prior[i - 1..])?.is_none());
                    let mut unrelated = prior.to_vec();
                    for turn in &mut unrelated {
                        if let ObservedTurnStep::Write { sql, .. } = &mut turn.action {
                            sql.push_str(" /* different write */");
                        }
                    }
                    assert!(witness(driver, node, rule, &unrelated)?.is_none());
                }
                let mut clipped = prior.to_vec();
                let wire = clipped.last_mut().unwrap().observation.as_mut().unwrap();
                assert!(wire.contains("(1 row)"));
                *wire = wire.replace("(1 row)", "(showing 1 of 2 rows, truncated)");
                assert!(witness(driver, node, rule, &clipped)?.is_none());
                if let Some(w) = proof {
                    let serialized = serde_json::to_value(w)?;
                    let measured = serialized["value"].as_f64().unwrap();
                    assert!(measured >= 480.0, "{serialized}");
                    let mut edited = prior.to_vec();
                    let wire = edited.last_mut().unwrap().observation.as_mut().unwrap();
                    assert!(wire.contains(&measured.to_string()));
                    *wire = wire.replace(&measured.to_string(), &(measured + 1.0).to_string());
                    assert!(witness(driver, node, rule, &edited)?.is_none());
                }
                checked = true;
                Ok(())
            })?;
            assert!(checked, "{rule}");
        }
        Ok(())
    }
}
