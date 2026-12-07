use clap::Parser;
use portia_lab::{LabCli, LabCommands};
use std::path::Path;

#[test]
fn trace_cli_queries_parquet_sqlite_and_jsonl_under_200_tokens() {
    use portia_lab::{render_trace_subcommand, MAX_TRACE_CLI_TOKENS};
    use portia_compiler::model_identity::resolve_default_worker_python;
    use portia_exo::scheduler::{estimate_charter_tokens, ActorTurnStreamRecord};
    use portia_exo::{ActorId, ExoChannel, ExoRoleStance, TurnId, WorktreePosture};
    use std::process::Command;

    let tmp = tempfile::tempdir().expect("tempdir");
    let parquet_dir = tmp.path().join("parquet_bundle");
    std::fs::create_dir_all(&parquet_dir).expect("mkdir parquet_bundle");

    let ws_script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../scripts/portia_inkling_stdio_worker.py");
    let python_bin = resolve_default_worker_python(Some(&ws_script));

    // 1. Materialize real `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` via pyarrow!
    let make_pq_py = r#"
import os, sys
import pyarrow as pa
import pyarrow.parquet as pq

d = sys.argv[1]
anchors = pa.Table.from_pylist([
    {
        "anchor_id": 1, "arm": "base", "task_id": "task-alpha", "actor_id": "root",
        "actor_path": "/root", "role_stance": "coordinator", "turn_seq": 0, "tok_idx": 10,
        "channel": "fork", "mutated": False, "bounced": False, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.42, "obs_preview": "spawned children", "payload_preview": ""
    },
    {
        "anchor_id": 2, "arm": "base", "task_id": "task-alpha", "actor_id": "tests/spec",
        "actor_path": "/root/tests/spec", "role_stance": "spec_tester", "turn_seq": 1, "tok_idx": 20,
        "channel": "edit", "mutated": True, "bounced": False, "h0_pass": True,
        "v41_whitened_max_lag4_cos": 0.55, "obs_preview": "wrote tests", "payload_preview": ""
    },
    {
        "anchor_id": 3, "arm": "base", "task_id": "task-alpha", "actor_id": "impl/api",
        "actor_path": "/root/impl/api", "role_stance": "implementer", "turn_seq": 1, "tok_idx": 24,
        "channel": "bash", "mutated": True, "bounced": False, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.992, "obs_preview": "exit 1", "payload_preview": ""
    },
    {
        "anchor_id": 4, "arm": "base", "task_id": "task-alpha", "actor_id": "impl/api/helper",
        "actor_path": "/root/impl/api/helper", "role_stance": "reviewer", "turn_seq": 2, "tok_idx": 30,
        "channel": "respond", "mutated": False, "bounced": True, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.31, "obs_preview": "integration_unverified", "payload_preview": ""
    },
    {
        "anchor_id": 5, "arm": "patched", "task_id": "task-beta", "actor_id": "root",
        "actor_path": "/root", "role_stance": "coordinator", "turn_seq": 0, "tok_idx": 12,
        "channel": "respond", "mutated": True, "bounced": False, "h0_pass": True,
        "v41_whitened_max_lag4_cos": 0.25, "obs_preview": "all green", "payload_preview": ""
    },
])
pq.write_table(anchors, os.path.join(d, "anchors.parquet"))

experts = pa.Table.from_pylist([
    {"anchor_id": 3, "visit_idx": 41, "expert_id": 17, "gate_weight": 0.72},
    {"anchor_id": 5, "visit_idx": 41, "expert_id": 4, "gate_weight": 0.81},
])
pq.write_table(experts, os.path.join(d, "expert_fires.parquet"))

attn = pa.Table.from_pylist([
    {"anchor_id": 3, "visit_idx": 23, "span_kind": "goal_clause_0", "attn_mass": 0.012},
    {"anchor_id": 5, "visit_idx": 23, "span_kind": "goal_clause_0", "attn_mass": 0.340},
])
pq.write_table(attn, os.path.join(d, "attn_spans.parquet"))
"#;
    let pq_out = Command::new(&python_bin)
        .args(["-c", make_pq_py, parquet_dir.to_str().expect("utf8")])
        .output()
        .expect("spawn python pyarrow writer");
    assert!(
        pq_out.status.success(),
        "pyarrow writer failed: {}",
        String::from_utf8_lossy(&pq_out.stderr)
    );

    // 2. Verify `portia-lab trace status --dir <parquet_dir>`:
    let LabCommands::Trace { action: status_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace status")
    .command
    else {
        panic!("expected Trace command");
    };
    let status_md = render_trace_subcommand(&status_act).expect("render status");
    assert!(status_md.contains("base") && status_md.contains("patched"));
    assert!(status_md.contains("ungraded") && status_md.contains("bounced"));
    assert!(
        estimate_charter_tokens(&status_md) <= MAX_TRACE_CLI_TOKENS,
        "trace status exceeded 200 tokens ({}):\n{status_md}",
        estimate_charter_tokens(&status_md)
    );

    // 3. Verify `portia-lab trace tree --task task-alpha --dir <parquet_dir>` recursive CTE:
    let LabCommands::Trace { action: tree_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "tree",
        "--task",
        "task-alpha",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace tree")
    .command
    else {
        panic!("expected Trace command");
    };
    let tree_md = render_trace_subcommand(&tree_act).expect("render tree");
    assert!(tree_md.contains("root"), "tree_md:\n{tree_md}");
    assert!(tree_md.contains("+- impl/api"), "tree_md:\n{tree_md}");
    assert!(
        tree_md.contains("  +- impl/api/helper"),
        "expected depth-2 indentation in tree_md:\n{tree_md}"
    );
    assert!(tree_md.contains("+- tests/spec"), "tree_md:\n{tree_md}");
    assert!(estimate_charter_tokens(&tree_md) <= MAX_TRACE_CLI_TOKENS);

    // 4. Verify `portia-lab trace flares --dir <parquet_dir>` surfaces all 3 flare buckets:
    let LabCommands::Trace { action: flares_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace flares")
    .command
    else {
        panic!("expected Trace command");
    };
    let flares_md = render_trace_subcommand(&flares_act).expect("render flares");
    assert!(flares_md.contains("v41_rut=1"), "missing v41_rut in:\n{flares_md}");
    assert!(flares_md.contains("l23_drop=1"), "missing l23_drop in:\n{flares_md}");
    assert!(
        flares_md.contains("unverified_merge=1"),
        "missing unverified_merge in:\n{flares_md}"
    );
    assert!(estimate_charter_tokens(&flares_md) <= MAX_TRACE_CLI_TOKENS);

    // 5. Verify `portia-lab trace sql` joins `anchors` + `expert_fires` AND caps huge 500-row queries <= 200 tokens!
    let LabCommands::Trace { action: sql_join } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT a.task_id, e.expert_id, e.gate_weight FROM expert_fires e JOIN anchors a USING (anchor_id) ORDER BY e.gate_weight DESC",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace sql join")
    .command
    else {
        panic!("expected Trace command");
    };
    let join_md = render_trace_subcommand(&sql_join).expect("render sql join");
    assert!(join_md.contains("task-beta") && join_md.contains("0.810"));
    assert!(estimate_charter_tokens(&join_md) <= MAX_TRACE_CLI_TOKENS);

    let LabCommands::Trace { action: sql_big } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT i, 'very_long_diagnostic_payload_column_' || CAST(i AS VARCHAR) AS msg, i * 7 AS score FROM range(500) tbl(i)",
        "--dir",
        parquet_dir.to_str().unwrap(),
        "--max-rows",
        "120",
    ])
    .expect("parse trace sql big")
    .command
    else {
        panic!("expected Trace command");
    };
    let big_md = render_trace_subcommand(&sql_big).expect("render big sql");
    assert!(big_md.contains("... (+"));
    assert!(
        estimate_charter_tokens(&big_md) <= MAX_TRACE_CLI_TOKENS,
        "huge SQL query exceeded 200-token cap ({}):\n{big_md}",
        estimate_charter_tokens(&big_md)
    );

    // 6. Verify `turns_stream.jsonl`-only fallback (`status`, `tree`, `flares`) under 200 tokens!
    let jsonl_dir = tmp.path().join("jsonl_bundle");
    std::fs::create_dir_all(&jsonl_dir).expect("mkdir jsonl_bundle");
    let jsonl_file = jsonl_dir.join("turns_stream.jsonl");
    let sample_rec = serde_json::json!({
        "episode_id": "ep-jsonl-1",
        "global_step": 0,
        "actor_id": "root",
        "parent_actor_id": null,
        "turn_id": 0,
        "role_stance": "coordinator",
        "channel": "fork",
        "bank_spans": [],
        "pre_turn_jj_op_id": "op0",
        "jj_op_id": "op1",
        "jj_commit_id": "c1",
        "rng_seed": 1,
        "posture_after": "integration_unverified",
        "outcome_ok": true,
        "deflation_spec_sha16": "0123456789abcdef",
        "visit41_anchor_id": 1,
        "v41_whitened_max_lag4_cos": 0.995,
        "l23_clause_attn_mass": [0.01, 0.25]
    });
    let _ = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        turn_origin: Default::default(),
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Coordinator,
        channel: ExoChannel::Fork,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op1".to_string(),
        jj_commit_id: "c1".to_string(),
        rng_seed: 1,
        posture_after: WorktreePosture::IntegrationUnverified,
        outcome_ok: true,
        deflation_spec_sha16: Some("0123456789abcdef".to_string()),
        visit41_anchor_id: Some(1),
        v41_whitened_max_lag4_cos: Some(0.995),
        l23_clause_attn_mass: vec![0.01, 0.25],
        opcode_logits_13: Default::default(),
        anchor_telemetry: None,
    };
    std::fs::write(&jsonl_file, format!("{sample_rec}\n")).expect("write jsonl");

    let LabCommands::Trace { action: jl_flares } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--jsonl",
        jsonl_file.to_str().unwrap(),
    ])
    .expect("parse jsonl flares")
    .command
    else {
        panic!("expected Trace command");
    };
    let jl_md = render_trace_subcommand(&jl_flares).expect("render jsonl flares");
    assert!(jl_md.contains("v41_rut=1") && jl_md.contains("l23_drop=1") && jl_md.contains("unverified_merge=1"));
    assert!(estimate_charter_tokens(&jl_md) <= MAX_TRACE_CLI_TOKENS);

    // 7. Verify unified `turns_v` and `episodes_v` views are directly queryable via `trace sql`:
    let LabCommands::Trace { action: turns_v_sql } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT episode_id, actor_id, min_clause_mass FROM turns_v WHERE min_clause_mass IS NOT NULL ORDER BY min_clause_mass ASC",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse turns_v sql")
    .command
    else {
        panic!("expected Trace command");
    };
    let turns_v_md = render_trace_subcommand(&turns_v_sql).expect("render turns_v sql");
    assert!(turns_v_md.contains("task-alpha") && turns_v_md.contains("0.012"));
    assert!(estimate_charter_tokens(&turns_v_md) <= MAX_TRACE_CLI_TOKENS);
}


#[test]
fn trace_d1_canonical_bundle_failures_jsonl_relative_drop_sandbox_html_and_bisect_verify() {
    use portia_lab::{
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
        turn_origin: Default::default(),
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
        turn_origin: Default::default(),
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

    portia_exo_lab::worker_pool::run_on_lab_runtime(async {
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
                turn_origin: Default::default(),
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
    use portia_lab::gym_cmd::{
        build_gym_forensic_packet, FinalizedPatchReceipt, GymVerifierReceipt, GymVerifierVerdict,
    };
    use portia_lab::lab_cli::trace_cli::{render_trace_subcommand, TraceDataSources};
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
        turn_origin: Default::default(),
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
