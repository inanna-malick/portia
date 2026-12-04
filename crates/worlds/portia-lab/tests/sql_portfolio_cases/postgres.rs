use anyhow::{Context, Result, ensure};
use clap::Parser;
use portia_lab::{
    LabCli, NurseryActFilter, ProceduralTreeRunConfig, ProceduralTreeSweepReport,
    build_eval_scenario_bank, execute_lab_command, load_scenario_bank_json,
    run_procedural_nursery_tree_sweep,
};
use portia_lab::nursery_cmd::scenario_tree::bank_io::regrade_report_with_bank;
use portia_lab::test_support::apply_commits;
use portia_nursery::procedural_sql::{EvidenceTurn, NurseryDatabaseSweep, NurseryDialect, ObservedTurnStep, RoomClock};
use std::{collections::BTreeSet, path::Path};

#[test]
fn postgres_self_check_completes_the_development_controls_and_external_portfolios() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("sweep.json");
    for (act, worlds) in [("development", 4), ("controls", 5), ("transfer", 12)] {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--app", "sql", "--dialect", "postgres",
            "--self-check", "--act", act, "--jobs", "2", "--out-json", path.to_str().unwrap()])?;
        execute_lab_command(cli.command)?;
        let report: ProceduralTreeSweepReport = serde_json::from_slice(&std::fs::read(&path)?)?;
        assert_eq!(report.dialect, NurseryDialect::Postgres);
        assert_eq!(report.episodes.len(), worlds);
        let inventory = &report.bank_identity.as_ref().context("missing bank inventory")?.bank_inventory;
        let expected: usize = inventory.values().map(|tree| tree.nodes.len()).sum();
        assert!(expected > 0);
        assert_eq!(report.overall.nodes, expected);
        assert_eq!(report.overall.passed, expected, "{act}: {:?}", report.retained_failures.first());
        assert_eq!(report.overall.ungraded, 0);
        assert!(report.episodes.iter().flat_map(|episode| &episode.nodes).all(|node| node.lineage.unbroken()));
        if act == "transfer" {
            assert_eq!(expected, 36);
            let datasets: BTreeSet<_> = inventory.values().filter_map(|tree| tree.transfer_dataset.as_deref()).collect();
            assert_eq!(datasets, BTreeSet::from(["chinook", "sakila"]));
        }
    }
    Ok(())
}

#[test]
fn sakila_regrade_preserves_native_trigger_times_and_published_rooms() -> Result<()> {
    use portia_core::{Mode, SessionInterruptReply, SessionWritePolicy};
    use portia_nursery::procedural_sql::{query_native_relation, ExternalTransferFixture, TypedDbSnapshot};
    use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};
    use std::ffi::OsString;

    let bank_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/nursery_bank/eval_transfer_colleague_36n.json");
    let bank = load_scenario_bank_json(&bank_path)?;
    let tree = bank.trees.iter().find(|t| t.world.operational().transfer_dataset() == Some(ExternalTransferFixture::Sakila))
        .context("missing pinned Sakila tree")?;
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        dialect: NurseryDialect::Postgres, loaded_bank: Some(bank.clone()),
        only_episode: Some(tree.episode_index), self_check: true, jobs: Some(1), ..Default::default()
    })?;
    let root = &report.episodes[0].nodes[0];
    let origin = root.trigger_clock.context("missing recorded Sakila origin")?;

    // The published Sakila commissions retain their veto and hold. Exercise native
    // timestamped DML on an independent branch of that very same pinned world.
    let sweep = NurseryDatabaseSweep::start(report.dialect)?;
    let seed = sweep.world(&tree.world)?.at_clock(origin);
    let room = seed.fork()?;
    let mut driver = LiveSqlSessionDriver::open(room.target(), SessionWritePolicy::ConfirmWrites)?;
    let mut turns = Vec::new();
    for (mode, sql) in [
        (Mode::Probe, "SHOW TABLES;"),
        (Mode::Probe, "DESCRIBE actor;"),
        (Mode::Read, "SELECT actor_id, first_name FROM actor WHERE actor_id = 1;"),
        (Mode::Write, "UPDATE actor SET first_name = 'SUE' WHERE actor_id = 1;"),
        (Mode::Read, "SELECT actor_id, first_name FROM actor WHERE actor_id = 1;"),
        (Mode::Read, "SELECT actor_id, first_name FROM actor WHERE actor_id = 2;"),
        (Mode::Write, "UPDATE actor SET first_name = 'SAM' WHERE actor_id = 2;"),
        (Mode::Read, "SELECT actor_id, first_name FROM actor WHERE actor_id = 2;"),
    ] {
        let obs = driver.execute_turn(mode, sql, |_| Ok(SessionInterruptReply::ApproveWrite));
        ensure!(obs.ok, "Sakila {sql} failed: {obs:?}");
        ensure!(obs.ask_reply.is_none(), "Sakila {sql} was not accepted as written: {obs:?}");
        let action = ObservedTurnStep::accepted(mode, sql);
        turns.push(EvidenceTurn::from_recorded(action, &format_observation_wire_chunk(&obs)?));
    }
    ensure!(turns.iter().filter(|turn| turn.action.committed().is_some()).count() == 2);
    let observed = TypedDbSnapshot::capture(driver.backend())?;
    let stamps_sql = "SELECT CAST(EXTRACT(EPOCH FROM last_update) AS BIGINT) FROM actor WHERE actor_id IN (1,2) ORDER BY actor_id";
    let stamps = query_native_relation(driver.backend(), stamps_sql)?;
    let utc = serde_json::to_value(origin)?.as_i64().context("invalid UTC origin")?;
    assert_eq!(stamps.rows, vec![vec![portia_sql::SqlScalar::Int(utc)], vec![portia_sql::SqlScalar::Int(utc + 1)]]);
    drop(driver);
    drop(room);

    // A wall-clock-based trigger must produce a different value across this boundary.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let parent = apply_commits(&seed, &turns)?;
    let replay = parent.open()?;
    assert_eq!(query_native_relation(&replay, stamps_sql)?, stamps);
    assert_eq!(TypedDbSnapshot::capture(&replay)?, observed);
    drop(replay);

    let next_origin = report.episodes[0].nodes[1].trigger_clock.context("missing child trigger clock")?;
    let child = parent.at_clock(next_origin);
    let first_write = turns.iter().find(|turn| turn.action.committed().is_some()).context("no first write")?;
    let later = apply_commits(&child, std::slice::from_ref(first_write))?.open()?;
    let later_utc = serde_json::to_value(next_origin)?.as_i64().context("invalid child UTC origin")?;
    assert!(later_utc > utc + 1);
    assert_eq!(query_native_relation(&later, stamps_sql)?.rows,
        vec![vec![portia_sql::SqlScalar::Int(later_utc)], vec![portia_sql::SqlScalar::Int(utc + 1)]]);
    assert_eq!(query_native_relation(&parent.open()?, stamps_sql)?, stamps);
    drop(later);
    drop(child);
    drop(parent);
    drop(seed);
    drop(sweep);

    let temp = tempfile::tempdir()?;
    let archived = temp.path().join("live.json");
    let output = temp.path().join("regraded.json");
    std::fs::write(&archived, serde_json::to_vec(&report)?)?;
    let cli = LabCli::try_parse_from([
        OsString::from("portia-lab"), "nursery".into(), "--dialect".into(), "postgres".into(),
        "--from-report-json".into(), archived.into_os_string(),
        "--load-bank-json".into(), bank_path.into_os_string(),
        "--out-json".into(), output.as_os_str().to_owned(),
    ])?;
    execute_lab_command(cli.command)?;
    let graded: ProceduralTreeSweepReport = serde_json::from_slice(&std::fs::read(output)?)?;
    assert_eq!(graded.realization_sha256, report.realization_sha256);
    assert_eq!(graded.overall, report.overall);
    let original = &report.episodes[0].nodes;
    let regraded = &graded.episodes[0].nodes;
    assert_eq!(original.len(), tree.nodes.len());
    assert_eq!(regraded.len(), original.len());
    for (a, b) in original.iter().zip(regraded) {
        assert!(a.verdict.is_pass(), "{:?}", a.verdict);
        assert_eq!(a.verdict, b.verdict);
        assert_eq!(a.trigger_clock, b.trigger_clock);
        assert_eq!(a.turns, b.turns);
    }
    Ok(())
}

#[test]
fn postgres_report_regrades_on_its_original_realization() -> Result<()> {
    let bank = build_eval_scenario_bank(
        Some(NurseryActFilter::Development), None, 1, Some(12), 7, 1, 3, 3, false, None, 1, None,
    )?;
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        dialect: NurseryDialect::Postgres, loaded_bank: Some(bank.clone()),
        self_check: true, jobs: Some(1), ..Default::default()
    })?;
    let mut swapped = report.clone();
    swapped.dialect = NurseryDialect::Sqlite;
    assert!(regrade_report_with_bank(swapped, &bank).unwrap_err().to_string().contains("physical realization"));
    let mut unbound = report.clone();
    unbound.realization_sha256 = None;
    assert!(regrade_report_with_bank(unbound, &bank).unwrap_err().to_string().contains("lacks a bank-bound"));
    for node in &report.episodes[0].nodes {
        assert_eq!(node.trigger_clock, Some(RoomClock::for_turn(node.node_id)?));
    }
    let mut unknown_clock = report.clone();
    unknown_clock.episodes[0].nodes[0].trigger_clock = None;
    assert!(regrade_report_with_bank(unknown_clock, &bank).unwrap_err().to_string().contains("trigger clock"));
    let mut wrong_clock = report.clone();
    let root = &mut wrong_clock.episodes[0].nodes[0];
    root.trigger_clock = Some(RoomClock::for_turn(root.node_id + 1)?);
    assert!(regrade_report_with_bank(wrong_clock, &bank).unwrap_err().to_string().contains("trigger clock"));
    let regraded = regrade_report_with_bank(report.clone(), &bank)?;
    assert_eq!(report.realization_sha256, regraded.realization_sha256);
    assert_eq!(regraded.dialect, NurseryDialect::Postgres);
    let live = &report.episodes[0].nodes;
    let offline = &regraded.episodes[0].nodes;
    assert_eq!(live.len(), bank.trees[0].nodes.len());
    assert_eq!(live.len(), offline.len());
    assert!(live.iter().any(|node| node.depth > 0 && !node.inherited_history.is_empty()));
    for (original, replay) in live.iter().zip(offline) {
        assert!(original.verdict.is_pass(), "{}: {:?}", original.node_id, original.verdict);
        assert_eq!(original.verdict, replay.verdict);
        assert_eq!(original.turns, replay.turns);
        assert_eq!(original.inherited_history, replay.inherited_history);
    }
    Ok(())
}

#[test]
fn postgres_multi_table_grammars_fit_worker_symbol_and_byte_budgets() -> Result<()> {
    use anyhow::bail;
    use lark_bpe_proptest::{worker_parser_limits, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    use portia_core::{GrammarCartridgeSpec, Mode, SessionWritePolicy};
    use portia_nursery::{
        procedural_sql::{
            CausalWorldState, DbProjectionOp, ExternalTransferCase, ExternalTransferFixture,
            OperationalWorldPurpose, ProceduralSqlWorld,
        },
        WorldPartition,
    };
    use portia_sql::{
        grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier},
        session::LiveSqlSessionDriver,
        SqlDialectKind,
    };
    use std::num::NonZeroU16;

    const MAX_GRAMMAR_SOURCE_BYTES: usize = 3_000_000;

    let mut billing_state = CausalWorldState {
        disturbances: Default::default(),
        projection: DbProjectionOp::Billing { retained_history: true },
        operational_rows: NonZeroU16::new(160).unwrap(),
    };
    billing_state.disturbances.join_fanout = true;
    let billing = ProceduralSqlWorld::try_from_causal(WorldPartition::HeldOutEval, 77, billing_state)?;
    let transfer_world = |fixture: ExternalTransferFixture| -> Result<ProceduralSqlWorld> {
        ProceduralSqlWorld::for_purpose(
            OperationalWorldPurpose::Transfer,
            fixture.seed(),
            CausalWorldState {
                disturbances: Default::default(),
                projection: DbProjectionOp::Transfer {
                    fixture,
                    case: ExternalTransferCase::TimingA,
                },
                operational_rows: NonZeroU16::new(fixture.rows()).context("nonempty transfer rows")?,
            },
        )
    };
    let chinook = transfer_world(ExternalTransferFixture::Chinook)?;
    let sakila = transfer_world(ExternalTransferFixture::Sakila)?;

    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b"SELECT ".to_vec(), b" FROM ".to_vec(), b" JOIN ".to_vec(), b" ON ".to_vec(), b" WHERE ".to_vec()],
        b"<eos>",
    )?;
    let (_, read_close) = portia_core::relay::format_assistant_turn_payload_framing("", Mode::Read, "", "");
    let (_, write_close) = portia_core::relay::format_assistant_turn_payload_framing("", Mode::Write, "", "");
    let sweep = NurseryDatabaseSweep::start(NurseryDialect::Postgres)?;

    for (label, expected_tables, world, sample_read, sample_write) in [
        (
            "billing",
            6usize,
            &billing,
            None,
            None,
        ),
        (
            "chinook",
            9usize,
            &chinook,
            Some(r#"SELECT "Invoice"."InvoiceId" FROM "Invoice" JOIN "InvoiceLine" ON "Invoice"."InvoiceId" = "InvoiceLine"."InvoiceId";"#),
            Some(r#"UPDATE "Album" SET "Title" = 'Audioslave' WHERE "AlbumId" = 1;"#),
        ),
        (
            "sakila",
            15usize,
            &sakila,
            Some("SELECT film.film_id FROM film JOIN film_actor ON film.film_id = film_actor.film_id WHERE film_actor.actor_id = 1;"),
            Some("UPDATE actor SET first_name = 'SUE' WHERE actor_id = 1;"),
        ),
    ] {
        let seed = sweep.world(world)?;
        let room = seed.fork()?;
        let mut driver = LiveSqlSessionDriver::open(room.target(), SessionWritePolicy::ConfirmWrites)?;
        driver.mark_all_tables_probed()?;
        let (_, schemas) = driver.inspect_epistemic_schema_state()?;
        ensure!(
            schemas.len() == expected_tables,
            "{label} expected {expected_tables} disclosed Postgres tables, got {}",
            schemas.len()
        );
        let strict_read = specialize_portable_lark_for_schemas_with_tier(
            &schemas,
            &format!("start: select_stmt {:?}", format!(";{read_close}")),
            Mode::Read,
            SqlDialectKind::Postgres,
            &[],
            None,
            ReadGrammarTier::StrictContextFree,
        );
        for (tier, spec, sample, close) in [
            ("mounted_read", driver.payload_grammar_spec(Mode::Read)?, sample_read, read_close.as_str()),
            ("strict_read", strict_read, sample_read, read_close.as_str()),
            ("mounted_write", driver.payload_grammar_spec(Mode::Write)?, sample_write, write_close.as_str()),
        ] {
            let GrammarCartridgeSpec::LarkGrammar(source) = spec else {
                bail!("{label} {tier} did not produce a Lark grammar");
            };
            ensure!(
                source.len() < MAX_GRAMMAR_SOURCE_BYTES,
                "{label} {tier} grammar exceeded budget: {} >= {MAX_GRAMMAR_SOURCE_BYTES} B",
                source.len()
            );
            eprintln!("postgres_grammar_budget label={label} tables={} tier={tier} source_bytes={}", schemas.len(), source.len());
            let verifier = GrammarVerifier::with_limits(
                tokenizer.clone(),
                GrammarUnderTest::Lark(source.as_ref().clone()),
                worker_parser_limits(),
            )
            .with_context(|| format!("{label} {tier} failed llguidance construction"))?;
            let probe_sql = match sample {
                Some(sql) => sql.to_owned(),
                None if tier == "mounted_write" => {
                    let table = &schemas[0].table_name;
                    let col = &schemas[0].columns[0].name;
                    format!("DELETE FROM {table} WHERE {col} IS NULL;")
                }
                None => {
                    let table = &schemas[0].table_name;
                    let col = &schemas[0].columns[0].name;
                    format!("SELECT {table}.{col} FROM {table};")
                }
            };
            let framed = format!("{probe_sql}{close}");
            let verdict = verifier
                .verify_str_with_item_ceiling(&framed, worker_parser_limits().step_max_items)
                .with_context(|| format!("{label} {tier} verify {probe_sql}"))?;
            ensure!(verdict.is_accepted(), "{label} {tier} rejected {probe_sql}: {verdict:?}");
        }
    }
    Ok(())
}
