//! Integration & structural invariants suite for `portia_nursery::wild_sql` plus universal
//! `<= 345` LOC file-size enforcement across `crates/portia-nursery`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use portia_nursery::sql_matrix::query_cells;
use portia_nursery::wild_sql::{
    build_wild_sql_eval_suite, WildSqlSchemaKind, WildSqlSubmission, WildSqlTask, WildSqlVerdict,
};

#[test]
fn test_wild_sql_suite_has_24_episodes_balanced_across_four_schemas() {
    let suite = build_wild_sql_eval_suite();
    assert_eq!(suite.len(), 24, "expected 24 deterministic wild_sql episodes");

    let mut ids = BTreeSet::new();
    for kind in WildSqlSchemaKind::ALL {
        let matching: Vec<_> = suite.iter().filter(|ep| ep.schema == kind).collect();
        assert_eq!(
            matching.len(),
            6,
            "schema {:?} must have exactly 6 episodes",
            kind
        );
        let read_count = matching.iter().filter(|ep| !ep.task.is_dml()).count();
        let dml_count = matching.iter().filter(|ep| ep.task.is_dml()).count();
        assert!(read_count >= 3, "schema {:?} must include read episodes", kind);
        assert!(dml_count >= 2, "schema {:?} must include DML episodes", kind);
    }

    for ep in &suite {
        assert!(
            ids.insert(ep.episode_id),
            "duplicate wild_sql episode_id: {}",
            ep.episode_id
        );
        assert!(!ep.prompt.trim().is_empty());
    }
}

#[test]
fn test_all_24_wild_sql_reference_solutions_pass_and_flawed_queries_fail() {
    let suite = build_wild_sql_eval_suite();
    for ep in &suite {
        let pass_verdict = ep.evaluate(ep.reference_submission());
        assert_eq!(
            pass_verdict,
            WildSqlVerdict::Passed,
            "reference solution failed on {}: {:?}",
            ep.episode_id,
            pass_verdict
        );

        let fail_verdict = ep.evaluate(ep.flawed_submission());
        assert!(
            !fail_verdict.is_pass(),
            "flawed query unexpectedly passed on {}",
            ep.episode_id
        );
    }
}

#[test]
fn test_wild_sql_messy_sqlite_edge_cases_are_live_on_seeded_backends() {
    // 1. WITHOUT ROWID genuinely rejects `SELECT rowid`.
    let wh = WildSqlSchemaKind::CompositeWithoutRowid
        .open_seeded_backend()
        .expect("open warehouse");
    assert!(
        query_cells(&wh, "SELECT rowid FROM warehouse_bin_allocations;").is_err(),
        "WITHOUT ROWID table must reject implicit rowid column"
    );

    // 2. Reserved keyword columns require double-quoting.
    let kw = WildSqlSchemaKind::ReservedKeywordQuoting
        .open_seeded_backend()
        .expect("open reserved keyword schema");
    assert!(
        query_cells(&kw, "SELECT order, group, limit FROM dispatch_queue_entries;").is_err(),
        "unquoted SQL reserved keywords must fail syntax parsing"
    );
    let quoted = query_cells(
        &kw,
        "SELECT \"order\", \"group\", \"user\", \"check\", \"limit\" FROM dispatch_queue_entries WHERE entry_id = 2;",
    )
    .expect("quoted reserved keywords succeed");
    assert_eq!(
        quoted,
        vec![vec![
            "10".to_string(),
            "batch_west".to_string(),
            "ops_lin".to_string(),
            "PENDING".to_string(),
            "200".to_string()
        ]]
    );

    // 3. Sensor calibrations preserve negative REAL `-3.75` and `NULL` offsets.
    let cal = WildSqlSchemaKind::NullableRealCalibrations
        .open_seeded_backend()
        .expect("open sensor calibrations");
    let rows = query_cells(
        &cal,
        "SELECT zero_offset_mv, drift_mv FROM sensor_calibrations WHERE sensor_id = 2;",
    )
    .expect("query sensor 2");
    assert_eq!(rows, vec![vec!["NULL".to_string(), "-3.75".to_string()]]);

    // 4. Unexpected abstention on read/DML episodes fails cleanly.
    let suite = build_wild_sql_eval_suite();
    let first_read = suite
        .iter()
        .find(|ep| matches!(ep.task, WildSqlTask::ReadSelect { .. }))
        .expect("read episode");
    let bogus_abstain = first_read.evaluate(WildSqlSubmission::DiagnosticAbstain {
        probe_sql: "SELECT 1;",
    });
    assert!(!bogus_abstain.is_pass());
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("read directory");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn test_every_portia_nursery_rust_file_stays_at_or_below_345_lines() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    collect_rs_files(&manifest_dir.join("src"), &mut files);
    collect_rs_files(&manifest_dir.join("tests"), &mut files);
    files.sort();
    assert!(!files.is_empty());

    let mut violations = Vec::new();
    for path in files {
        let content = std::fs::read_to_string(&path).expect("read rs file");
        let line_count = content.lines().count();
        if line_count > 345 {
            violations.push(format!("{}: {} lines", path.display(), line_count));
        }
    }
    assert!(
        violations.is_empty(),
        "files exceeding 345 LOC cap: {violations:#?}"
    );
}
