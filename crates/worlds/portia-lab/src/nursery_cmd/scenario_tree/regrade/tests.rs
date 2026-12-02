use super::*;
use crate::nursery_cmd::scenario_tree::{
    build_eval_scenario_bank, run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig,
};
use crate::nursery_cmd::NurseryActFilter;

#[test]
fn missing_legacy_dialect_and_realization_regrade_as_sqlite() -> Result<()> {
    let bank = build_eval_scenario_bank(
        Some(NurseryActFilter::Development), None, 1, Some(12), 7, 1, 3, 3, false, None, 1, None,
    )?;
    let original = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        only_node: Some(0), loaded_bank: Some(bank.clone()), self_check: true, jobs: 1, ..Default::default()
    })?;
    let mut archive = serde_json::to_value(&original)?;
    let fields = archive.as_object_mut().context("missing JSON report")?;
    fields.remove("dialect");
    fields.remove("realization_sha256");
    let legacy = regrade_report_with_bank(serde_json::from_value(archive)?, &bank)?;
    assert_eq!(legacy.dialect, NurseryDialect::Sqlite);
    assert_eq!(legacy.episodes[0].nodes[0].verdict, original.episodes[0].nodes[0].verdict);
    Ok(())
}

#[test]
fn sakila_regrade_preserves_native_trigger_times_and_published_rooms() -> Result<()> {
    use crate::nursery_cmd::scenario_tree::{load_scenario_bank_json, ProceduralTreeSweepReport};
    use crate::{execute_lab_command, LabCli};
    use clap::Parser;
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
        only_episode: Some(tree.episode_index), self_check: true, jobs: 1, ..Default::default()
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
        let action = super::super::node_runner::observed_action(mode, sql, &obs);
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
        self_check: true, jobs: 1, ..Default::default()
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
