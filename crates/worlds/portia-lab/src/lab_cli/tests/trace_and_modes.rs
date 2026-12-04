use crate::LabCli;
use clap::Parser;

#[test]
fn nursery_and_gym_command_modes_reject_conflicting_cli_flags_fail_closed() {
    use crate::{
        build_gym_run_config_from_cli, validate_calibration_payload, GymCommandMode,
        NurseryCommandMode, PlaytestCommand, ValidatedCalibrationPayload,
    };
    use portia_core::domain::ResultRowPresence;
    use portia_core::exo::D1ExperimentArm;
    use portia_core::Mode;

    // 1. NurseryCommandMode fail-closed door rejections (Bug #12):
    for bad_args in [
        &[
            "portia-lab",
            "nursery",
            "--playtest-dir",
            "/tmp/pt",
            "--playtest-payload",
            "SELECT 1;",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--playtest-dir",
            "/tmp/pt",
            "--playtest-mode",
            "read",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--playtest-payload",
            "SELECT 1;",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--from-report-json",
            "/tmp/r.json",
            "--playtest-dir",
            "/tmp/pt",
        ][..],
        &["portia-lab", "nursery", "--bank-only"][..],
        &[
            "portia-lab",
            "nursery",
            "--save-bank-json",
            "/tmp/a.json",
            "--load-bank-json",
            "/tmp/b.json",
        ][..],
    ] {
        let cli = LabCli::try_parse_from(bad_args).expect("clap parse");
        assert!(
            NurseryCommandMode::try_from_cli(cli.command).is_err(),
            "expected NurseryCommandMode::try_from_cli to reject conflicting flags: {bad_args:?}"
        );
    }

    // Valid Playtest::Step & Playtest::Init dispatch cleanly:
    let step_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--playtest-dir",
        "/tmp/pt",
        "--playtest-mode",
        "read",
        "--playtest-payload",
        "SELECT 1;",
    ])
    .unwrap();
    assert!(matches!(
        NurseryCommandMode::try_from_cli(step_cli.command).unwrap(),
        NurseryCommandMode::Playtest {
            command: PlaytestCommand::Step { .. },
            ..
        }
    ));

    // 2. GymCommandMode & WorkerEndpointSpec fail-closed door rejections:
    for bad_gym in [
        &[
            "portia-lab",
            "gym",
            "--import-from-deepswe",
            "/tmp/ds",
            "--patch-eval-spec",
            "/tmp/spec.json",
        ][..],
        &[
            "portia-lab",
            "gym",
            "--manifest-json",
            "/tmp/m.json",
            "--worker-url",
            "http://127.0.0.1:18880",
            "--worker-cmd",
            "python worker.py",
        ][..],
        &[
            "portia-lab",
            "gym",
            "--manifest-json",
            "/tmp/m.json",
            "--arm",
            "bogus-arm",
        ][..],
        &["portia-lab", "gym"][..],
    ] {
        let cli = LabCli::try_parse_from(bad_gym).expect("clap parse");
        let res = build_gym_run_config_from_cli(cli.command).and_then(GymCommandMode::try_from_config);
        assert!(
            res.is_err(),
            "expected GymCommandMode to reject invalid/conflicting flags: {bad_gym:?}"
        );
    }

    let sham_cli = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--manifest-json",
        "/tmp/m.json",
        "--arm",
        "sham",
    ])
    .unwrap();
    let sham_cfg = build_gym_run_config_from_cli(sham_cli.command).unwrap();
    assert_eq!(sham_cfg.arm, D1ExperimentArm::Sham);
    assert!(matches!(
        GymCommandMode::try_from_config(sham_cfg).unwrap(),
        GymCommandMode::SuiteSweep(_)
    ));

    // 3. ValidatedCalibrationPayload domain sum type (`0` `Option<bool>` ambiguity, Bug #13):
    assert_eq!(
        validate_calibration_payload(Mode::Result, r#"{"summary":"No matching rows.","rows":[]}"#)
            .unwrap(),
        ValidatedCalibrationPayload::Result(ResultRowPresence::Empty)
    );
    assert_eq!(
        validate_calibration_payload(
            Mode::Result,
            r#"{"summary":"Found 1 matching row.","rows":[{"x":1}]}"#
        )
        .unwrap(),
        ValidatedCalibrationPayload::Result(ResultRowPresence::NonEmpty)
    );
    assert_eq!(
        validate_calibration_payload(Mode::Ask, "Which fiscal quarter should I filter on?").unwrap(),
        ValidatedCalibrationPayload::VoidSql
    );
}

#[test]
fn standalone_and_routed_wsm_publish_identical_command_options() {
    use clap::CommandFactory;
    let lab = LabCli::command();
    let routed = lab.find_subcommand("wsm").expect("wsm router");
    let standalone = portia_wsm::WsmCli::command();
    let surface = |cmd: &clap::Command| cmd.get_subcommands().map(|sub| {
        (sub.get_name().to_owned(), sub.get_arguments().map(|arg| (
            arg.get_id().to_string(), arg.get_long().map(str::to_owned), arg.is_required_set(),
            arg.get_default_values().to_vec(),
        )).collect::<Vec<_>>())
    }).collect::<Vec<_>>();
    assert_eq!(surface(routed), surface(&standalone));
    let command = LabCli::try_parse_from(["portia-lab", "wsm", "cue-falsifier", "--help"]).unwrap_err();
    assert_eq!(command.kind(), clap::error::ErrorKind::DisplayHelp);
}

#[test]
fn nursery_structural_only_flag_wires_into_sql_eval_sweep_and_rejects_conflicting_modes() {
    use crate::NurseryCommandMode;

    let def_cli = LabCli::try_parse_from(["portia-lab", "nursery", "--episodes", "2"]).unwrap();
    let NurseryCommandMode::EvalSweep {
        structural_only: def_struct,
        ..
    } = NurseryCommandMode::try_from_cli(def_cli.command).unwrap()
    else {
        panic!("expected EvalSweep");
    };
    assert!(!def_struct);

    let st_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "sql",
        "--structural-only",
        "--episodes",
        "2",
    ])
    .unwrap();
    let NurseryCommandMode::EvalSweep {
        structural_only,
        effective_self_check,
        ..
    } = NurseryCommandMode::try_from_cli(st_cli.command).unwrap()
    else {
        panic!("expected EvalSweep");
    };
    assert!(structural_only);
    assert!(!effective_self_check);

    let conflict_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--from-report-json",
        "/tmp/raw.json",
        "--structural-only",
    ])
    .unwrap();
    assert!(NurseryCommandMode::try_from_cli(conflict_cli.command).is_err());

    let rust_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "rust-ast",
        "--structural-only",
    ])
    .unwrap();
    assert!(NurseryCommandMode::try_from_cli(rust_cli.command).is_err());
}
