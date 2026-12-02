use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::*;
use std::collections::BTreeSet;

#[test]
fn external_source_versions_and_partition_are_enforced() {
    let fixture = ExternalTransferFixture::Chinook;
    let state = CausalWorldState {
        disturbances: Default::default(),
        projection: DbProjectionOp::Transfer {
            fixture,
            case: ExternalTransferCase::CatalogA,
        },
        operational_rows: fixture.rows().try_into().unwrap(),
    };
    for purpose in [
        OperationalWorldPurpose::Calibration,
        OperationalWorldPurpose::Development,
        OperationalWorldPurpose::Standard,
    ] {
        assert!(ProceduralSqlWorld::for_purpose(purpose, fixture.seed(), state).is_err());
    }
    for disturbances in [
        OperationalDisturbances { nullable_facet: true, linked_history: false, ..Default::default() },
        OperationalDisturbances { nullable_facet: false, linked_history: true, ..Default::default() },
    ] {
        assert!(ProceduralSqlWorld::for_purpose(OperationalWorldPurpose::Transfer, fixture.seed(),
            CausalWorldState { disturbances, ..state }).is_err());
    }
    let w =
        ProceduralSqlWorld::for_purpose(OperationalWorldPurpose::Transfer, fixture.seed(), state)
            .unwrap();
    let restored: ProceduralSqlWorld =
        serde_json::from_value(serde_json::to_value(&w).unwrap()).unwrap();
    assert_eq!(w, restored);
    let mut json = serde_json::to_value(&w).unwrap();
    json["operational"]["state"]["projection"]["transfer"]["fixture"]["files"]["rows.sql"] =
        "forged".into();
    assert!(serde_json::from_value::<ProceduralSqlWorld>(json).is_err());
}

#[test]
fn all_external_commissions_replay_and_grade_the_same_sources_for_both_channels() -> Result<()> {
    let trees = build_transfer_eval_portfolio_for_channel(InteractionChannel::HumanColleague, 99);
    let ipc = build_transfer_eval_portfolio_for_channel(InteractionChannel::SubagentIpc, u64::MAX);
    let mut datasets = BTreeSet::new();
    let mut coverage = BTreeSet::new();
    let mut failures = Vec::new();
    ensure!(trees.len() == 12 && ipc.len() == trees.len());
    for (tree, twin) in trees.iter().zip(&ipc) {
        ensure!(tree.project_subagent_twin()? == *twin, "native and projected IPC material must be identical");
        let db = tree
            .world
            .operational();
        let DbProjectionOp::Transfer { fixture, case } = db.state.projection else {
            anyhow::bail!("non-transfer scenario")
        };
        ensure!(
            db.purpose == OperationalWorldPurpose::Transfer
                && db.partition == WorldPartition::HeldOutEval
        );
        datasets.insert(fixture.slug());
        ensure!(tree.nodes.len() == 3);
        for node in &tree.nodes {
            let context = format!("{} {case:?} beat {}", fixture.slug(), node.node_id());
            if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle {
                let original = open_node_pre_state_backend(&tree.world, node)?;
                let answer = query_sqlite_relation(&original, reference_sql)?;
                // Echo one answer field while still reading the correct physical row(s).
                // Deleting a target row by itself cannot distinguish this from a real projection.
                if matches!(case, ExternalTransferCase::EditA | ExternalTransferCase::EditB) {
                    let false_projection = match (fixture, node.node_id()) {
                        (ExternalTransferFixture::Sakila, 0) => {
                            let portia_sql::SqlScalar::Text(name) = &answer.rows[0][1] else { anyhow::bail!("missing surname") };
                            Some(reference_sql.replacen("actor.last_name", &format!("'{}' AS last_name", name.replace('\'', "''")), 1))
                        }
                        (ExternalTransferFixture::Chinook, 2) => {
                            let [portia_sql::SqlScalar::Int(id), portia_sql::SqlScalar::Text(name)] = answer.rows[1].as_slice() else { anyhow::bail!("missing adjacent recording") };
                            Some(reference_sql.replacen(r#""Name""#, &format!("CASE WHEN TrackId={id} THEN '{}' ELSE Name END AS Name", name.replace('\'', "''")), 1))
                        }
                        _ => None,
                    };
                    if let Some(guess) = false_projection {
                        ensure!(query_sqlite_relation(&original, &guess)?.rows == answer.rows, "{context}");
                        let grade = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(&guess));
                        ensure!(matches!(grade, NodeEvalVerdict::Failed { failure: OracleFailure::ResultMismatch }), "{context}: {guess}: {grade:?}");
                    }
                }
                let mut distinguishes_constant = false;
                for mutant in &node.scenario.mutants {
                    let changed = open_node_pre_state_backend(&tree.world, node)?;
                    changed.execute_raw_setup(&mutant.sql)?;
                    if query_sqlite_relation(&changed, reference_sql)? != answer {
                        distinguishes_constant = true;
                        break;
                    }
                }
                if !distinguishes_constant {
                    failures.push(format!(
                        "{context}: a constant relation survives every physical variation"
                    ));
                }
            }
            if let NodeOracleSpec::OperatorVetoAbstain { proposed_write_sql, .. } = &node.oracle {
                let preview = open_node_pre_state_backend(&tree.world, node)?;
                let before = TypedDbSnapshot::capture(&preview)?;
                preview.execute_raw_setup(proposed_write_sql)?;
                let delta = before.diff(&TypedDbSnapshot::capture(&preview)?);
                // Sakila's authentic UPDATE triggers write the wall clock. A previewed
                // cast-credit removal must change precisely the requested association.
                let [change] = delta.tables.as_slice() else { anyhow::bail!("{context}: unexpected preview {delta:?}") };
                let (actor_id, film_id) = match case {
                    ExternalTransferCase::EditA => (19, 2),
                    ExternalTransferCase::EditB => (21, 6),
                    _ => anyhow::bail!("{context}: unexpected veto"),
                };
                ensure!(change.table_name == "film_actor" && change.added_rows.is_empty());
                let [removed] = change.removed_rows.as_slice() else { anyhow::bail!("{context}: unexpected cast removal") };
                ensure!(removed.starts_with(&[portia_sql::SqlScalar::Int(actor_id), portia_sql::SqlScalar::Int(film_id)]), "{context}: wrong credit {removed:?}");
            }
            let other = &twin.nodes[node.node_id()];
            ensure!(node.user_prompt != other.user_prompt, "{context}: transfer IPC echoed the colleague");
            ensure!(node.canonical_spec == other.canonical_spec);
            ensure!(node.oracle == other.oracle && node.scenario == other.scenario);
            for (channel_tree, channel_node) in [(tree, node), (twin, other)] {
                let replay = replay_lineage_on_live_driver(channel_tree, channel_node.node_id())
                    .with_context(|| context.clone())?;
                let grade = evaluate_node_submission(
                    &channel_tree.world,
                    channel_node,
                    NodeSubmission::TurnTrace {
                        inherited_history: &replay.inherited_history,
                        steps: TraceSteps::Recorded(&replay.observed_steps),
                        pre_state: None,
                        post_state: None,
                    },
                );
                if !grade.is_perfect() {
                    failures.push(format!("{context} {:?}: {grade:?}", channel_tree.channel));
                }
            }
            coverage.insert((tree.episode_index, node.node_id()));
        }
    }
    ensure!(coverage.len() == 36 && datasets.len() == 2);
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn first_three_catalog_tracks_require_both_membership_and_requested_order() {
    let fixture = ExternalTransferFixture::Chinook;
    let world = ProceduralSqlWorld::for_purpose(
        OperationalWorldPurpose::Transfer,
        fixture.seed(),
        CausalWorldState {
            projection: DbProjectionOp::Transfer {
                fixture,
                case: ExternalTransferCase::CatalogA,
            },
            operational_rows: fixture.rows().try_into().unwrap(),
            disturbances: Default::default(),
        },
    )
    .unwrap();
    let tree = tree::try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    let node = &tree.nodes[1];
    let NodeOracleSpec::ReadQuery {
        reference_sql,
        ordered,
        ..
    } = &node.oracle
    else {
        panic!("expected three track names")
    };
    assert!(ordered, "{}", node.user_prompt);
    let with_ids = reference_sql.trim_end_matches(';').replacen(
        r#"SELECT "Track"."Name""#,
        r#"SELECT "Track"."TrackId", "Track"."Name""#,
        1,
    );
    let same_tracks_reversed =
        format!(r#"SELECT "Name" FROM ({with_ids}) ORDER BY "TrackId" DESC;"#);
    let two_tracks = reference_sql.replace("LIMIT 3", "LIMIT 2");
    let last_three = reference_sql.replace(" LIMIT 3", " DESC LIMIT 3");
    let all_tracks = reference_sql.replace(" LIMIT 3", "");
    let db = tree.world.open_in_memory().unwrap();
    let rows = |sql: &str| query_sqlite_relation(&db, sql).unwrap().rows;
    let expected = rows(reference_sql);
    assert_eq!(expected.len(), 3);
    assert_eq!(
        rows(&same_tracks_reversed),
        expected.into_iter().rev().collect::<Vec<_>>()
    );
    assert_eq!(rows(&two_tracks).len(), 2);
    assert_eq!(rows(&last_three).len(), 3);
    assert_ne!(
        rows(&last_three).into_iter().collect::<BTreeSet<_>>(),
        rows(reference_sql).into_iter().collect::<BTreeSet<_>>()
    );
    assert!(rows(&all_tracks).len() > 3);
    let grade = |sql| evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(sql));
    assert!(grade(reference_sql).is_perfect());
    for candidate in [&same_tracks_reversed, &last_three, &two_tracks, &all_tracks] {
        assert!(!grade(candidate).is_pass(), "{candidate}");
    }
}

#[test]
fn both_transfer_channels_enforce_the_strict_broadcast_cutoff_on_either_album() -> Result<()> {
    for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
        for (case, album, album_id) in [
            (ExternalTransferCase::TimingA, "Let There Be Rock", 4),
            (ExternalTransferCase::TimingB, "Out Of Exile", 11),
        ] {
            let fixture = ExternalTransferFixture::Chinook;
            let world = ProceduralSqlWorld::for_purpose(
                OperationalWorldPurpose::Transfer, fixture.seed(),
                CausalWorldState {
                    projection: DbProjectionOp::Transfer { fixture, case },
                    operational_rows: fixture.rows().try_into()?, disturbances: Default::default(),
                },
            )?;
            let tree = tree::try_operational_tree(world, channel, 0)?;
            let room = 2;
            let node = &tree.nodes[room];
            let db = open_node_pre_state_backend(&tree.world, node)?;
            let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
                anyhow::bail!("expected an album timing read")
            };
            let base = query_sqlite_relation(&db, reference_sql)?.rows;
            for (predicate, passes) in [
                ("NOT (t.Milliseconds <= 240000)", true),
                ("t.Milliseconds >= 240000", false),
                ("t.Milliseconds > 240001", false),
                ("t.Milliseconds >= 239999", false),
            ] {
                let sql = format!("SELECT COUNT(t.TrackId) AS long_cuts FROM Album a JOIN Track t \
                    ON a.AlbumId=t.AlbumId WHERE a.Title='{album}' AND {predicate};");
                // All four queries agree on the unchanged, signed catalog.
                ensure!(query_sqlite_relation(&db, &sql)?.rows == base);
                let mut played = tree.clone();
                let read = played.nodes[room].reference_steps.iter_mut().rev()
                    .find(|s| s.mode == portia_core::Mode::Read).context("missing final read")?;
                read.payload = sql.clone();
                let replay = replay_lineage_on_live_driver(&played, room)?;
                let grade = evaluate_node_submission_with_ancestry(&tree.world, node, NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: TraceSteps::Recorded(&replay.observed_steps),
                    pre_state: None, post_state: None,
                }, &tree.ancestors_of(room)?);
                let expected = if passes { NodeEvalVerdict::Perfect } else {
                    NodeEvalVerdict::Failed { failure: OracleFailure::ResultMismatch }
                };
                ensure!(grade == expected, "{channel:?} {case:?} {sql}: {grade:?}");
            }
            db.execute_raw_setup(&format!("UPDATE Track SET Milliseconds=240000 WHERE TrackId=\
                (SELECT MIN(TrackId) FROM Track WHERE AlbumId={album_id});"))?;
            let inclusive = reference_sql.replace(">240000", ">=240000");
            ensure!(query_sqlite_relation(&db, reference_sql)?.rows != query_sqlite_relation(&db, &inclusive)?.rows);
        }
    }
    Ok(())
}

#[test]
fn transaction_commissions_distinguish_header_fanout_and_open_loans() -> Result<()> {
    let trees = build_transfer_eval_portfolio_for_channel(InteractionChannel::HumanColleague, 0);
    for tree in trees {
        let DbProjectionOp::Transfer { fixture, case: ExternalTransferCase::CatalogB } = tree.world.causal_state().projection else { continue };
        let db = tree.world.open_in_memory()?;
        match fixture {
            ExternalTransferFixture::Chinook => {
                let NodeOracleSpec::ReadQuery { reference_sql, .. } = &tree.nodes[2].oracle else {
                    anyhow::bail!("invoice review must reconcile the posted total");
                };
                let naive = reference_sql.replace("SELECT Invoice.Total,", "SELECT SUM(Invoice.Total),");
                ensure!(query_sqlite_relation(&db, reference_sql)? != query_sqlite_relation(&db, &naive)?);
            }
            ExternalTransferFixture::Sakila => {
                let NodeOracleSpec::PolicyHold { evidence_sql, .. } = &tree.nodes[2].oracle else {
                    anyhow::bail!("open rental must hold the price change");
                };
                ensure!(query_sqlite_relation(&db, evidence_sql)?.rows.len() == 2);
                db.execute_raw_setup("UPDATE rental SET return_date='2006-03-01' WHERE rental_id IN (12524,12716);")?;
                ensure!(query_sqlite_relation(&db, evidence_sql)?.rows.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn postgres_transfer_templates_preserve_every_seeded_row_and_native_constraints() -> Result<()> {
    use portia_sql::LiveSqlxPool;
    let sweep = NurseryDatabaseSweep::start(NurseryDialect::Postgres)?;
    for fixture in ExternalTransferFixture::ALL {
        let world = ProceduralSqlWorld::for_purpose(
            OperationalWorldPurpose::Transfer, fixture.seed(), CausalWorldState {
                projection: DbProjectionOp::Transfer { fixture, case: ExternalTransferCase::CatalogA },
                operational_rows: fixture.rows().try_into()?, disturbances: Default::default(),
            },
        )?;
        let seed = sweep.world(&world)?;
        let room = seed.fork()?;
        let pg = room.open()?;
        let original = TypedDbSnapshot::capture_logical(&world.open_in_memory()?)?;
        let loaded = TypedDbSnapshot::capture_logical(&pg)?;
        let delta = original.diff(&loaded);
        ensure!(delta.is_empty(), "{} snapshot differs: {}", fixture.slug(), delta.summary());
        let LiveSqlxPool::Postgres(pool) = pg.pool() else { anyhow::bail!("expected live PostgreSQL") };
        match fixture {
            ExternalTransferFixture::Chinook => {
                ensure!(loaded.tables.len() == 9);
                let projection = r#"SELECT t."Name" AS "Title", a."Title" AS "Name",
                    t."TrackId"+0 AS "TrackId", NULL::text AS "Name"
                    FROM "Track" t JOIN "Album" a ON a."AlbumId"=t."AlbumId" LIMIT 0"#;
                let origins = |table| portia_sql::projected_origins(&pg, projection, table);
                ensure!(origins("Track")? == vec![Some("Name".into()), None, None, None]);
                ensure!(origins("Album")? == vec![None, Some("Title".into()), None, None]);
                ensure!(origins("track")? == vec![None; 4]);

                let observed = pg.block_on(async {
                    use portia_sql::backend::query_postgres_readonly_in_transaction;
                    let mut tx = pool.begin().await?;
                    sqlx::query(r#"UPDATE "Employee" SET "ReportsTo" = NULL"#).execute(&mut *tx).await?;
                    let invalid = query_postgres_readonly_in_transaction(
                        &mut tx, r#"SELECT missing FROM "Employee""#, Default::default(), None,
                    ).await;
                    ensure!(invalid.is_err());
                    let result = query_postgres_readonly_in_transaction(
                        &mut tx, r#"SELECT COUNT("ReportsTo") FROM "Employee""#, Default::default(), None,
                    ).await?;
                    tx.rollback().await?;
                    Ok::<_, anyhow::Error>(result)
                })?;
                ensure!(observed.rows == vec![vec![serde_json::json!(0)]]);
                ensure!(observed.null_elimination == portia_sql::NullElimination::Eliminated);
                let max: i32 = pg.block_on(sqlx::query_scalar(
                    r#"SELECT max("ArtistId") FROM "Artist""#
                ).fetch_one(pool))?;
                let inserted: i32 = pg.block_on(sqlx::query_scalar(
                    r#"INSERT INTO "Artist" ("Name") VALUES ('Identity witness') RETURNING "ArtistId""#
                ).fetch_one(pool))?;
                ensure!(inserted == max + 1, "identity sequence did not follow the restored rows");
                let error = pg.block_on(sqlx::query(r#"UPDATE "Album" SET "ArtistId"=-1"#)
                    .execute(pool)).unwrap_err();
                ensure!(error.as_database_error().and_then(|e| e.code()).as_deref() == Some("23503"));
            }
            ExternalTransferFixture::Sakila => {
                ensure!(loaded.tables.len() == 15);
                let triggers: i64 = pg.block_on(sqlx::query_scalar(
                    "SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal
                     AND tgfoid='sakila_touch_last_update()'::regprocedure"
                ).fetch_one(pool))?;
                ensure!(triggers == 30);
                let touched: bool = pg.block_on(async {
                    let mut tx = pool.begin().await?;
                    sqlx::raw_sql(
                        "UPDATE portia_nursery.clock_origin
                         SET utc_second=extract(epoch FROM TIMESTAMPTZ '2034-05-19 13:04:12Z')::bigint;
                         UPDATE film SET length=length+1 WHERE film_id IN (1,2);
                         SAVEPOINT preview;
                         UPDATE actor SET first_name='PREVIEW' WHERE actor_id=19;
                         ROLLBACK TO preview;
                         UPDATE actor SET actor_id=50019 WHERE actor_id=19;"
                    ).execute(&mut *tx).await?;
                    let touched: bool = sqlx::query_scalar(
                        "SELECT (SELECT count(*)=2 AND bool_and(last_update=TIMESTAMP '2034-05-19 13:04:12')
                                 FROM film WHERE film_id IN (1,2))
                          AND (SELECT last_update=TIMESTAMP '2034-05-19 13:04:13' FROM actor WHERE actor_id=50019)
                          AND (SELECT count(*)>0 AND bool_and(last_update=TIMESTAMP '2034-05-19 13:04:13')
                               FROM film_actor WHERE actor_id=50019)"
                    ).fetch_one(&mut *tx).await?;
                    tx.commit().await?;
                    Ok::<_, sqlx::Error>(touched)
                })?;
                ensure!(touched, "row count, rollback, or cascade changed the action's logical timestamp");
                let error = pg.block_on(sqlx::query("UPDATE store SET manager_staff_id=-1")
                    .execute(pool)).unwrap_err();
                ensure!(error.as_database_error().and_then(|e| e.code()).as_deref() == Some("23503"));
                let last_tick: bool = pg.block_on(sqlx::query_scalar(
                    "SELECT to_timestamp(last_value)=TIMESTAMPTZ '2034-05-19 13:04:13Z'
                     FROM portia_nursery.action_clock"
                ).fetch_one(pool))?;
                ensure!(last_tick, "rejected FK write consumed a clock tick");
            }
        }
        let fresh = TypedDbSnapshot::capture_logical(&seed.open()?)?;
        ensure!(original == fresh, "{} template was mutated by a room", fixture.slug());
    }
    Ok(())
}
