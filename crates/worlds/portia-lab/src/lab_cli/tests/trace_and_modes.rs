use crate::{LabCli, LabCommands};
use clap::Parser;

#[test]
fn trace_d1_canonical_bundle_failures_jsonl_relative_drop_sandbox_html_and_bisect_verify() {
    use crate::{
        archive_local_jj_replay, backfill_episode_h0_pass_parquet, render_trace_subcommand,
        write_episode_anchors_parquet, FinalizedPatchReceipt, GymEpisodeForensicPacket,
        GymVerifierReceipt, GymVerifierVerdict, MAX_TRACE_CLI_TOKENS,
    };
    use portia_core::exo::ExoAnchorKind;
    use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
    use portia_exo::scheduler::{estimate_charter_tokens, ActorTurnStreamRecord};
    use portia_exo::{
        ActorId, CommitRequest, ExoChannel, ExoEpistemicState, ExoRoleStance, NonEmptyVec, TurnId,
        WorkspaceLease, WorktreePosture,
    };

    const {
        assert!(MAX_TRACE_CLI_TOKENS <= 198);
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let d1_dir = tmp.path().join("d1_canonical");

    // 1. Canonical 4-file D1 bundle via `write_episode_anchors_parquet` + `backfill_episode_h0_pass_parquet`
    //    using real worker-measured per-head `ExoWireAttnSpanRow` telemetry (`B4`: `0` fabricated Visit-47/head-0 rows!):
    let mk_attn_tel = |aid: i64, mass: f32| {
        portia_exo::scheduler::ExoTurnAnchorTelemetry {
            discovery_arm: None,
            lane_basis_sha256: None,
            opcode_margin_logits: None,
            visit41_valid: Some(true),
            captured_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
            anchor_valid_mask: vec![true],
            anchor_mask: std::collections::BTreeMap::from([(ExoAnchorKind::CotEndHandoff, true)]),
            anchor_ids_by_kind: std::collections::BTreeMap::from([(
                ExoAnchorKind::CotEndHandoff,
                aid,
            )]),
            anchor_token_indices: std::collections::BTreeMap::new(),
            anchor_emitted_token_ids: std::collections::BTreeMap::new(),
            anchor_opcode_margins: std::collections::BTreeMap::new(),
            top8_expert_fires: Vec::new(),
            attn_spans: vec![portia_core::relay::protocol::inkling_exo_isa::ExoWireAttnSpanRow {
                anchor_id: aid,
                anchor_kind: ExoAnchorKind::CotEndHandoff,
                visit_idx: 47,
                head_id: 3,
                span_kind: "goal_clause_0".to_string(),
                attn_mass: mass,
            }],
        }
    };
    let turn0 = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::new("root<script>alert(1)</script>").unwrap_or_else(|_| ActorId::root()),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Edit,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op1".to_string(),
        jj_commit_id: "c1".to_string(),
        rng_seed: 7,
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(0),
        v41_whitened_max_lag4_cos: Some(0.32),
        l23_clause_attn_mass: vec![0.40],
        opcode_logits_13: Default::default(),
        anchor_telemetry: Some(mk_attn_tel(0, 0.40)),
    };
    let turn1 = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 1,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(1),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Fold,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op1".to_string(),
        jj_op_id: "op2".to_string(),
        jj_commit_id: "c2".to_string(),
        rng_seed: 8,
        // Relative clause-attention drop (`0.40 -> 0.16`: >= 0.05 floor, but drop = 0.24 >= 0.15 and <= 0.45 * 0.40)
        // Anchor metadata alone does not establish a change in verification posture.
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(1),
        v41_whitened_max_lag4_cos: Some(0.991),
        l23_clause_attn_mass: vec![0.16],
        opcode_logits_13: Default::default(),
        anchor_telemetry: Some(mk_attn_tel(1, 0.16)),
    };

    let anchors_pq = write_episode_anchors_parquet(
        &d1_dir,
        "ep-d1",
        "task-d1",
        portia_core::exo::D1ExperimentArm::Stock,
        &[ExoAnchorKind::CotEndHandoff],
        &[turn0.clone(), turn1.clone()],
        None,
    )
    .expect("write D1 bundle");
    assert!(anchors_pq.is_file());
    assert!(d1_dir.join("expert_fires.parquet").is_file());
    assert!(d1_dir.join("attn_spans.parquet").is_file());
    assert!(d1_dir.join("states.safetensors").is_file());

    let updated = backfill_episode_h0_pass_parquet(&d1_dir, Some("task-d1"), Some("ep-d1"), false)
        .expect("backfill h0_pass=false");
    assert_eq!(updated, 2);

    // 2. Verify relative `l23_drop` and absence of inferred merge state + `phenomena` + read-only `sql` sandbox + XSS-safe `html`:
    let LabCommands::Trace { action: flares_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--dir",
        d1_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let flares_md = render_trace_subcommand(&flares_act).expect("flares");
    assert!(
        flares_md.contains("v41_rut=1")
            && flares_md.contains("l23_drop=1")
            && flares_md.contains("unverified_merge=0"),
        "expected relative drop and no inferred merge in:\n{flares_md}"
    );
    assert!(estimate_charter_tokens(&flares_md) <= MAX_TRACE_CLI_TOKENS);

    let LabCommands::Trace { action: phen_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "phenomena",
        "--dir",
        d1_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let phen_md = render_trace_subcommand(&phen_act).expect("phenomena");
    assert!(phen_md.contains("v41_rut") && phen_md.contains("l23_clause_drop"));
    assert!(estimate_charter_tokens(&phen_md) <= MAX_TRACE_CLI_TOKENS);

    // Sandbox must reject mutating / file-export SQL in `trace sql`:
    for forbidden_sql in [
        "DROP VIEW turns_v",
        "COPY anchors TO '/tmp/pwn.parquet'",
        "SELECT * FROM anchors; DROP VIEW turns_v",
        "ATTACH '/tmp/evil.db' AS evil",
    ] {
        let LabCommands::Trace { action: bad_sql } = LabCli::try_parse_from([
            "portia-lab",
            "trace",
            "sql",
            forbidden_sql,
            "--dir",
            d1_dir.to_str().unwrap(),
        ])
        .unwrap()
        .command
        else {
            panic!("expected Trace");
        };
        assert!(
            render_trace_subcommand(&bad_sql).is_err(),
            "sandbox failed to reject: {forbidden_sql}"
        );
    }

    // XSS-safe `trace html`:
    let html_out = tmp.path().join("timeline.html");
    let LabCommands::Trace { action: html_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "html",
        "--dir",
        d1_dir.to_str().unwrap(),
        "--out",
        html_out.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let html_md = render_trace_subcommand(&html_act).expect("render html");
    assert!(estimate_charter_tokens(&html_md) <= MAX_TRACE_CLI_TOKENS);
    let html_doc = std::fs::read_to_string(&html_out).expect("read html");
    assert!(html_doc.contains("<svg") && !html_doc.contains("<script>alert(1)</script>"));

    // 3. Verify `failures.jsonl` auto-discovery reports `0.0%` passed (`0` 100% pass hallucination!):
    let fail_dir = tmp.path().join("gym_fail_dir");
    std::fs::create_dir_all(&fail_dir).unwrap();
    let fail_pkt = GymEpisodeForensicPacket {
        episode_id: None,
        task_id: "task-xss-<script>".to_string(),
        turns_executed: 2,
        final_epistemic_state: ExoEpistemicState::default(),
        patch_receipt: FinalizedPatchReceipt {
            task_id: "task-xss-<script>".to_string(),
            container_id: "c-1".to_string(),
            patch_path: fail_dir.join("model.patch"),
            patch_bytes: 0,
            salvaged_via_fallback: false,
            container_removed: true,
            jj_replay_archive_path: None,
            jj_replay_archive_warning: None,
        },
        verifier_receipt: Some(GymVerifierReceipt {
            task_id: "task-xss-<script>".to_string(),
            verdict: GymVerifierVerdict::Failed,
            reward: 0.0,
            exit_code: Some(1),
            duration_ms: 100,
            verifier_stdout_tail: String::new(),
            verifier_stderr_tail: String::new(),
        }),
        visit48_sidecar_path: None,
        initial_root_episode_state: None,
        episode_replay_tapes: Default::default(),
        termination_counts: Default::default(),
        aborted_attempts: vec![],
        actor_turn_records: vec![turn0, turn1],
        sibling_mining: None,
    };
    std::fs::write(
        fail_dir.join("failures.jsonl"),
        format!("{}\n", serde_json::to_string(&fail_pkt).unwrap()),
    )
    .unwrap();

    let LabCommands::Trace { action: fail_status } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        fail_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let fail_status_md = render_trace_subcommand(&fail_status).expect("fail status");
    assert!(
        fail_status_md.contains("| gym | 1 | 0 | 0.000 |")
            || fail_status_md.contains("| gym | 1 | 0 | 0.0 |"),
        "failures.jsonl must report 0 passed (0.0%), got:\n{fail_status_md}"
    );

    let xss_html = tmp.path().join("xss_check.html");
    let LabCommands::Trace { action: xss_html_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "html",
        "--dir",
        fail_dir.to_str().unwrap(),
        "--out",
        xss_html.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    render_trace_subcommand(&xss_html_act).expect("render xss html");
    let xss_doc = std::fs::read_to_string(&xss_html).unwrap();
    assert!(xss_doc.contains("task-xss-&lt;script&gt;") && !xss_doc.contains("task-xss-<script>"));

    // 4. Verify `portia-lab trace bisect` over `vcs_replay.jj.tar.gz` (`O(log_2 M)` hops):
    let repo = tmp.path().join("bisect_repo");
    std::fs::create_dir_all(&repo).unwrap();
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "exo@portia.local"][..],
        &["config", "user.name", "Exo"][..],
    ] {
        assert!(std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .unwrap()
            .success());
    }
    std::fs::write(repo.join("val.txt"), "ok\n").unwrap();
    std::fs::write(
        repo.join("test_marker.py"),
        "from pathlib import Path\nimport unittest\nclass Marker(unittest.TestCase):\n    def test_record_format(self):\n        status, step = Path('val.txt').read_text().splitlines()\n        self.assertIn(status, ('ok', 'broken'))\n        self.assertTrue(step.isdecimal())\n",
    )
    .unwrap();
    assert!(std::process::Command::new("git")
        .args(["add", "val.txt", "test_marker.py"])
        .current_dir(&repo)
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new("git")
        .args(["commit", "-q", "-m", "init"])
        .current_dir(&repo)
        .status()
        .unwrap()
        .success());

    let bisect_dir = tmp.path().join("bisect_run");
    std::fs::create_dir_all(&bisect_dir).unwrap();
    let archive_path = bisect_dir.join("vcs_replay.jj.tar.gz");
    let jl_turns = bisect_dir.join("turns_stream.jsonl");

    crate::worker_pool::run_on_lab_runtime(async {
        let disposable_repo = portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo)?;
        let mut sb = JjSandbox::init_or_attach(
            InProcessGuestPort::new(disposable_repo),
            WorkspaceLease::default(),
        )
        .await?;
        let mut recs = Vec::new();
        for step in 0..4u32 {
            let pre_op = sb.tracked_tree_digest().await?.jj_op_id;
            let status = if step >= 2 { "broken" } else { "ok" };
            std::fs::write(repo.join("val.txt"), format!("{status}\n{step}\n"))?;
            exec_commit(
                &mut sb,
                TurnId(step),
                &CommitRequest {
                    message: format!("step {step}"),
                    verify_cmd: NonEmptyVec::from_head_tail(
                        "python3".into(),
                        ["-m", "unittest", "test_marker"].map(str::to_owned),
                    ),
                },
            )
            .await?
            .expect("commit");
            let _ = sb.finalize_to_git_head().await?;
            let dig = sb.tracked_tree_digest().await?;
            recs.push(ActorTurnStreamRecord {
                thinking_budget_forced: false,
                termination: portia_core::exo::ExoTurnTerminationKind::Clean,
                wire_profile: Default::default(),
                capture_provenance: None,
                global_step: step,
                actor_id: ActorId::root(),
                parent_actor_id: None,
                turn_id: TurnId(step),
                role_stance: ExoRoleStance::Implementer,
                channel: ExoChannel::Commit,
                bank_spans: Vec::new(),
                pre_turn_jj_op_id: pre_op,
                jj_op_id: dig.jj_op_id,
                jj_commit_id: dig.jj_commit_id,
                rng_seed: u64::from(step),
                posture_after: WorktreePosture::Clean,
                outcome_ok: true,
                deflation_spec_sha16: None,
                visit41_anchor_id: None,
                v41_whitened_max_lag4_cos: None,
                l23_clause_attn_mass: Vec::new(),
                opcode_logits_13: Default::default(),
                anchor_telemetry: None,
            });
        }
        let lines: String = recs
            .iter()
            .map(|r| {
                format!(
                    "{}\n",
                    serde_json::to_string(&serde_json::json!({
                        "episode_id": "ep-bisect",
                        "global_step": r.global_step,
                        "actor_id": r.actor_id,
                        "parent_actor_id": r.parent_actor_id,
                        "turn_id": r.turn_id,
                        "role_stance": r.role_stance,
                        "channel": r.channel,
                        "bank_spans": r.bank_spans,
                        "pre_turn_jj_op_id": r.pre_turn_jj_op_id,
                        "jj_op_id": r.jj_op_id,
                        "jj_commit_id": r.jj_commit_id,
                        "rng_seed": r.rng_seed,
                        "posture_after": r.posture_after,
                        "outcome_ok": r.outcome_ok
                    }))
                    .unwrap()
                )
            })
            .collect();
        std::fs::write(&jl_turns, lines)?;
        archive_local_jj_replay(&repo, &archive_path)?;
        Ok(())
    })
    .expect("setup bisect archive");

    let LabCommands::Trace { action: bisect_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        bisect_dir.to_str().unwrap(),
        "--check-cmd",
        "grep -qx ok val.txt",
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let bisect_md = render_trace_subcommand(&bisect_act).expect("run trace bisect");
    assert!(
        bisect_md.contains("| 4 |") && bisect_md.contains("| 1 | 2 | root | 2 |"),
        "expected first failing milestone at step 2, got:\n{bisect_md}"
    );
    assert!(estimate_charter_tokens(&bisect_md) <= MAX_TRACE_CLI_TOKENS);
}

#[test]
fn trace_cli_resolves_and_queries_multiple_jsonl_files_inside_colon_paths() {
    use crate::gym_cmd::{
        build_gym_forensic_packet, FinalizedPatchReceipt, GymVerifierReceipt, GymVerifierVerdict,
    };
    use crate::lab_cli::trace_cli::{render_trace_subcommand, TraceDataSources};
    use portia_exo::scheduler::ActorTurnStreamRecord;
    use portia_exo::{ActorId, ExoChannel, ExoEpistemicState, ExoRoleStance, TurnId, WorktreePosture};

    let tmp = tempfile::tempdir().expect("tempdir");
    // Directory name intentionally embeds ISO-timestamp colons + `ExoPayload:edit` colon syntax (Bug #4):
    let colon_dir = tmp
        .path()
        .join("run_2026-11-24T20:00:00Z_ExoPayload:edit");
    std::fs::create_dir_all(&colon_dir).expect("mkdir colon_dir");

    let rec = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Edit,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "aa00".to_string(),
        jj_op_id: "bb11".to_string(),
        jj_commit_id: "0123456".to_string(),
        rng_seed: 42,
        posture_after: WorktreePosture::DirtyUnverified,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: None,
        v41_whitened_max_lag4_cos: Some(0.21),
        l23_clause_attn_mass: vec![0.45],
        opcode_logits_13: Default::default(),
        anchor_telemetry: None,
    };
    let stream_line = serde_json::json!({
        "episode_id": "ep-colon-1",
        "global_step": rec.global_step,
        "actor_id": rec.actor_id,
        "parent_actor_id": rec.parent_actor_id,
        "turn_id": rec.turn_id,
        "role_stance": rec.role_stance,
        "channel": rec.channel,
        "bank_spans": rec.bank_spans,
        "pre_turn_jj_op_id": rec.pre_turn_jj_op_id,
        "jj_op_id": rec.jj_op_id,
        "jj_commit_id": rec.jj_commit_id,
        "rng_seed": rec.rng_seed,
        "posture_after": rec.posture_after,
        "outcome_ok": rec.outcome_ok,
    });
    std::fs::write(
        colon_dir.join("turns_stream.jsonl"),
        format!("{}\n", serde_json::to_string(&stream_line).unwrap()),
    )
    .expect("write turns_stream.jsonl");

    let pkt = build_gym_forensic_packet(
        "task:colon:1",
        1,
        ExoEpistemicState::default(),
        FinalizedPatchReceipt {
            task_id: "task:colon:1".to_string(),
            container_id: "cid-colon".to_string(),
            patch_path: colon_dir.join("model.patch"),
            patch_bytes: 16,
            salvaged_via_fallback: false,
            container_removed: true,
            jj_replay_archive_path: None,
            jj_replay_archive_warning: None,
        },
        Some(GymVerifierReceipt {
            task_id: "task:colon:1".to_string(),
            verdict: GymVerifierVerdict::Passed,
            reward: 1.0,
            exit_code: Some(0),
            duration_ms: 12,
            verifier_stdout_tail: String::new(),
            verifier_stderr_tail: String::new(),
        }),
        None,
    );
    std::fs::write(
        colon_dir.join("failures.jsonl"),
        format!("{}\n", serde_json::to_string(&pkt).unwrap()),
    )
    .expect("write failures.jsonl");

    let sources = TraceDataSources::resolve(Some(&colon_dir), None, None)
        .expect("resolve colon_dir trace sources");
    assert_eq!(
        sources.jsonl_files.len(),
        2,
        "both turns_stream.jsonl and failures.jsonl inside colon_dir must be preserved"
    );

    let LabCommands::Trace { action } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        colon_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let status_md = render_trace_subcommand(&action)
        .expect("trace_queries.py must load JSON-encoded Vec<PathBuf> with colons without splitting on `:`");
    assert!(status_md.contains('|'), "expected markdown status table: {status_md}");
}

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
