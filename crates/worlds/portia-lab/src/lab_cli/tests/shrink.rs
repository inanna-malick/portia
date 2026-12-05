use super::*;
use crate::{execute_lab_command, NurseryCommandMode, WorkerSharing};
use portia_nursery::procedural_sql::{NurseryDialect, RowShrinkPolicy};
use std::num::NonZeroU16;

const SHRINK: &[&str] = &[
    "--shrink-failures-from",
    "report.json",
    "--load-bank-json",
    "bank.json",
    "--out-bank-json",
    "twins.json",
];

fn parse(args: &[&str]) -> Result<LabCli, clap::Error> {
    LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(args.iter().copied()))
}

fn lower(args: &[&str]) -> anyhow::Result<NurseryCommandMode> {
    NurseryCommandMode::try_from_cli(parse(args)?.command)
}

#[test]
fn cli_shrink_failures_validates_flags_and_handles_floor_or_transfer_cleanly() -> anyhow::Result<()> {
    // Default-valued shrink flags must not accidentally opt a normal sweep into shrink mode.
    assert!(matches!(lower(&[])?, NurseryCommandMode::EvalSweep { .. }));
    assert!(matches!(lower(SHRINK)?, NurseryCommandMode::ShrinkFailures {
        row_policy: RowShrinkPolicy::PreserveRows, max_evals, dialect_override: None, ..
    } if max_evals.get() == 24));

    let args = [SHRINK, &[
        "--shrink-rows", "--max-shrink-evals", "7", "--structural-only", "--only-episode", "12",
        "--only-node", "4", "--worker-cmd", "scripted-worker", "--worker-sharing", "frontier-batch",
        "--max-batch-size", "2", "--dialect", "postgres", "--out-shrink-report-json", "pairs.json",
        "--out-json", "summary.json",
    ]].concat();
    let NurseryCommandMode::ShrinkFailures {
        config, row_policy, max_evals, dialect_override, report_path, source_bank_path,
        out_bank_path, out_report_path, out_json, ..
    } = lower(&args)? else {
        panic!("expected dedicated shrink mode");
    };
    assert_eq!(max_evals.get(), 7);
    assert!(matches!(row_policy, RowShrinkPolicy::BinarySearchToFloor { floor } if floor == NonZeroU16::MIN));
    assert_eq!(dialect_override, Some(NurseryDialect::Postgres));
    assert_eq!((config.only_episode, config.only_node), (Some(12), Some(4)));
    assert!(config.structural_only);
    assert_eq!(config.worker_endpoint, portia_core::WorkerEndpointSpec::CustomShellStdio("scripted-worker".into()));
    assert_eq!(config.worker_sharing, WorkerSharing::FrontierBatch);
    assert_eq!(config.max_batch_size, Some(2));
    assert_eq!(report_path, Path::new("report.json"));
    assert_eq!(source_bank_path, Path::new("bank.json"));
    assert_eq!(out_bank_path, Path::new("twins.json"));
    assert_eq!(out_report_path.as_deref(), Some(Path::new("pairs.json")));
    assert_eq!(out_json.as_deref(), Some(Path::new("summary.json")));

    let url = "http://127.0.0.1:18880";
    assert!(matches!(lower(&[SHRINK, &["--worker-url", url, "--jobs", "1"]].concat())?,
        NurseryCommandMode::ShrinkFailures { config, .. }
        if config.worker_endpoint == portia_core::WorkerEndpointSpec::ResidentHttp(url.into())));
    for args in [
        &["--out-bank-json", "twins.json"][..],
        &["--out-shrink-report-json", "pairs.json"],
        &["--max-shrink-evals", "24"],
        &["--shrink-rows"],
        &SHRINK[..4],
        &[&SHRINK[..2], &SHRINK[4..]].concat(),
    ] {
        assert!(parse(args).is_err(), "{args:?}");
    }
    for flags in [
        &["--bank-only"][..],
        &["--build-calibration-bank"],
        &["--oracle-capture-out", "capture.json"],
        &["--playtest-dir", "playtest"],
        &["--playtest-mode", "read"],
        &["--target-layer", "1"],
        &["--from-report-json", "archived.json"],
        &["--self-check"],
        &["--record-calibration-rollout", "--out-json", "rollout.json"],
        &["--max-shrink-evals", "0"],
        &["--difficulty-tier", "hard"],
        &["--act", "standard"],
        &["--progress-file", "progress.json"],
        &["--app", "rust-ast"],
        &["--app", "all"],
        &["--synth-user", "oracle"],
        &["--synth-user", "luna"],
        &["--jobs", "2"],
        &["--worker-url", url, "--worker-cmd", "scripted-worker"],
        &["--worker-url", url, "--worker-sharing", "process-per-job"],
        &["--out-shrink-report-json", "./bank.json"],
        &["--out-json", "subdir/../report.json"],
        &["--trace-jsonl", "./twins.json"],
    ] {
        assert!(lower(&[SHRINK, flags].concat()).is_err(), "{flags:?}");
    }
    Ok(())
}

#[test]
fn shrink_dispatch_rejects_a_mismatched_recorded_dialect_before_loading_the_bank() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let report = dir.path().join("source-report.json");
    std::fs::write(&report, r#"{"schema_version":"portia-nursery-report-v3","dialect":"postgres"}"#)?;
    let bank = dir.path().join("no-source-bank.json");
    let twins = dir.path().join("no-twins.json");
    let command = parse(&[
        "--shrink-failures-from", report.to_str().unwrap(),
        "--load-bank-json", bank.to_str().unwrap(),
        "--out-bank-json", twins.to_str().unwrap(),
        "--dialect", "sqlite",
    ])?.command;
    let err = execute_lab_command(command).unwrap_err();
    assert!(err.to_string().contains("dialect differs"), "{err:#}");
    assert!(!twins.exists());
    Ok(())
}

#[cfg(unix)]
#[test]
fn shrink_rejects_trace_destination_hardlinked_to_the_source_report() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let report = dir.path().join("source-report.json");
    let trace = dir.path().join("trace.jsonl");
    std::fs::write(&report, b"example source report")?;
    std::fs::hard_link(&report, &trace)?;
    let err = lower(&[
        "--shrink-failures-from", report.to_str().unwrap(),
        "--load-bank-json", "bank.json",
        "--out-bank-json", "twins.json",
        "--trace-jsonl", trace.to_str().unwrap(),
    ]).unwrap_err();
    assert!(err.to_string().contains("--trace-jsonl conflicts"), "{err:#}");
    Ok(())
}


#[test]
fn cli_diagnose_failures_validates_flags_and_resident_worker_url() -> anyhow::Result<()> {
    let NurseryCommandMode::EvalSweep {
        diagnose_failures, ..
    } = lower(&["--diagnose-failures"])?
    else {
        panic!("expected live sweep with --diagnose-failures");
    };
    assert!(diagnose_failures);

    let url = "http://127.0.0.1:18880";
    let NurseryCommandMode::DiagnoseFailures {
        config,
        report_path,
        source_bank_path,
        out_diagnosis_path,
        dialect_override,
        ..
    } = lower(&[
        "--diagnose-failures-from",
        "report.json",
        "--load-bank-json",
        "bank.json",
        "--worker-url",
        url,
        "--only-episode",
        "3",
        "--only-node",
        "7",
        "--out-diagnosis-json",
        "claim_c.json",
        "--dialect",
        "postgres",
    ])?
    else {
        panic!("expected dedicated DiagnoseFailures mode");
    };
    assert_eq!(report_path, Path::new("report.json"));
    assert_eq!(source_bank_path.as_deref(), Some(Path::new("bank.json")));
    assert_eq!(out_diagnosis_path.as_deref(), Some(Path::new("claim_c.json")));
    assert_eq!(dialect_override, Some(NurseryDialect::Postgres));
    assert_eq!((config.only_episode, config.only_node), (Some(3), Some(7)));
    assert_eq!(
        config.worker_endpoint,
        portia_core::WorkerEndpointSpec::ResidentHttp(url.into())
    );
    assert!(parse(&["--out-diagnosis-json", "claim_c.json"]).is_err());
    assert!(lower(&[
        "--diagnose-failures-from",
        "report.json",
        "--out-diagnosis-json",
        "./report.json",
    ])
    .is_err());
    Ok(())
}
