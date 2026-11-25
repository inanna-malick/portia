//! Offline `< 2s` `proptest` & contract suite for `portia-lab gym` (`ADR-04`):
//! - `parse_verifier_reward_strict` (`reward.txt = -1` crash sentinel, `0`-byte `reward.json`,
//!   `apply_failed`, fractional vs. binary rewards) & `extract_ctrf_failed_tests`,
//! - `DeepSweTaskManifest` offline import, `FROZEN_DEEPSWE_DEV30_SHA256`, `resolve_deepswe_task_tests_dir`
//!   (`<root>` vs `<root>/tasks`), recursive `compute_tests_dir_sha16`, and Episode-0 preflight
//!   failing closed before worker spawn,
//! - CLI `portia-lab gym` defaults (`--effort xhigh`, `--max-turns 200`, `--agent-timeout-secs`,
//!   `--deepswe-tasks-dir`, `--tokenizer-json`) & fail-closed `TokenizerHarness` loading,
//! - `GymEpisodeFinalizer` dirty-`HEAD` reset to `base_git_rev`, `2 MiB` binary exclusion,
//!   unmerged `.exo_workspaces/*` child salvage at timeout, and post-snapshot `vcs_replay.jj.tar.gz`.

use clap::Parser;
use portia_core::exo::ExoChannel;
use portia_core::TmlReasoningEffort;
use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    ActorId, CommitRequest, ExoEpistemicState, ExoRoleStance, NonEmptyVec, TurnId, WorkspaceLease,
    WorktreePosture,
};
use portia_lab::{
    build_gym_forensic_packet, build_gym_run_config_from_cli, cleanup_episode_kv_slots,
    compute_dev_split_sha256, compute_tests_dir_sha16, episodes_jsonl_path_for_out_json,
    execute_fault_isolated_gym_tasks, extract_ctrf_failed_tests, import_deepswe_manifest,
    is_turn_kv_slot_live_for_mining, load_gym_manifest_json, load_resumable_completed_episodes,
    parse_verifier_reward_strict, preflight_gym_containers, reset_local_git_workspace_to_base_rev,
    resolve_and_verify_exo_static_bins_dir_with_env, resolve_deepswe_task_tests_dir,
    resolve_plain_bpe_encoder, restore_jj_replay_archive, run_gym_command,
    stage_static_exo_bins_dir, verify_exo_static_bins_dir, verify_static_elf_binary,
    DeepSweTaskManifest, DeepSweTaskSpec, FinalizedPatchReceipt, GymEpisodeFinalizer,
    GymEpisodeLedgerRecord, GymError, GymManifestError, GymRunConfig, GymSuiteFilter,
    GymSweepReport, GymVerifierError, GymVerifierReceipt, GymVerifierVerdict, LabCli,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, DEFAULT_GYM_MAX_TURNS,
    FROZEN_DEEPSWE_DEV30_SHA256, REQUIRED_EXO_STATIC_BINS,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

const DEV_30_TASK_IDS: [&str; 30] = [
    "abs-module-cache-flags",
    "abs-stepped-slices",
    "aiomonitor-task-snapshots-diff",
    "bandit-incremental-cache-control",
    "bandit-interprocedural-taint-checks",
    "bandit-structured-nosec-directives",
    "boa-hierarchical-evaluation-cancellation",
    "cliffy-config-file-parsing",
    "dateutil-rfc5545-timezone-interop",
    "etree-xml-diff-patch",
    "fd-deterministic-multi-key-sorting",
    "geo-shapeindex-serialization",
    "go-critic-doc-link-checker",
    "ipython-session-bundle-replay",
    "katex-multicolumn-array-spans",
    "langchain-request-coalescing",
    "mashumaro-flattened-dataclass-fields",
    "oxvg-structural-selector-preservation",
    "participle-grammar-conflict-analysis",
    "pest-character-class-coalescing",
    "query-persist-restored-query-state",
    "skrub-duration-encoding",
    "sqlfmt-create-table-ddl-formatting",
    "sqlite-utils-safe-import-checkpoints",
    "superjson-error-stack-serialization",
    "true-myth-iterable-collection-combinators",
    "updo-policy-alerting",
    "valibot-recursive-schema-composition",
    "wasmi-trap-coredumps",
    "wazero-multi-module-snapshots",
];

fn write_synthetic_deepswe_tree(
    root: &Path,
    agent_network_mode: &str,
    workdir_override: Option<&str>,
) {
    let splits = serde_json::json!({
        "benchmark": "deepswe-v1.1",
        "seed": 42,
        "dev_task_ids": DEV_30_TASK_IDS,
    });
    std::fs::write(
        root.join("splits.json"),
        serde_json::to_string_pretty(&splits).expect("splits json"),
    )
    .expect("write splits.json");

    let tasks_dir = root.join("tasks");
    for (idx, task_id) in DEV_30_TASK_IDS.iter().enumerate() {
        let t_dir = tasks_dir.join(task_id);
        let tests_dir = t_dir.join("tests");
        std::fs::create_dir_all(&tests_dir).expect("mkdir tests");

        let workdir_line = match workdir_override {
            Some(w) => format!("workdir = {w:?}\n"),
            None => String::new(),
        };
        let toml_body = format!(
            r#"schema_version = "1.3"
artifacts = ["/logs/artifacts/model.patch"]
[metadata]
task_id = "{task_id}"
base_commit_hash = "{idx:040x}"
[verifier]
network_mode = "no-network"
timeout_sec = 1800.0
[agent]
network_mode = "{agent_network_mode}"
timeout_sec = 3600.0
[environment]
docker_image = "public.ecr.aws/deepswe/{task_id}:v1.1"
cpus = 2
memory_mb = 8192
{workdir_line}"#
        );
        std::fs::write(t_dir.join("task.toml"), toml_body).expect("write task.toml");
        std::fs::write(
            t_dir.join("instruction.md"),
            format!("# Task `{task_id}`\nImplement the specification cleanly.\n"),
        )
        .expect("write instruction.md");
        std::fs::write(
            tests_dir.join("test.sh"),
            "#!/bin/bash\nset -euo pipefail\necho '{\"reward\": 1}' > /logs/verifier/reward.json\n",
        )
        .expect("write test.sh");
        std::fs::write(tests_dir.join("grader.py"), "# grader\n").expect("write grader.py");
    }
}

fn run_git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "Exo")
        .env("GIT_AUTHOR_EMAIL", "exo@local")
        .env("GIT_COMMITTER_NAME", "Exo")
        .env("GIT_COMMITTER_EMAIL", "exo@local")
        .output()
        .expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed in {}: {}",
        dir.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn verifier_reward_strict_rejects_crash_sentinel_zero_byte_and_apply_failed() {
    for neg in ["-1", "-1\n", " -1.0 ", "-2"] {
        let err = parse_verifier_reward_strict("boa-task", None, Some(neg), "pytest segfault")
            .expect_err("crash sentinel must fail closed");
        assert!(matches!(err, GymVerifierError::CrashSentinel { .. }));
    }
    assert!(matches!(
        parse_verifier_reward_strict("boa-task", Some(""), Some("-1\n"), "abort trap"),
        Err(GymVerifierError::CrashSentinel { .. })
    ));
    assert!(matches!(
        parse_verifier_reward_strict("boa-task", Some(r#"{"reward": -1}"#), None, "runner crash"),
        Err(GymVerifierError::CrashSentinel { .. })
    ));

    for bad_json in [
        "",
        "   \n\t ",
        "{}",
        r#"{"f2p": 1.0}"#,
        "{not json",
        r#"{"reward": 1.5}"#,
    ] {
        assert!(matches!(
            parse_verifier_reward_strict("bandit-task", Some(bad_json), None, ""),
            Err(GymVerifierError::MalformedReward { .. })
        ));
    }
    assert!(matches!(
        parse_verifier_reward_strict("bandit-task", None, None, ""),
        Err(GymVerifierError::MalformedReward { .. })
    ));

    assert_eq!(
        parse_verifier_reward_strict(
            "mashumaro-task",
            Some(r#"{"reward": 0, "apply_failed": 1, "f2p_total": 12, "f2p_passed": 0}"#),
            None,
            ""
        )
        .expect("apply_failed=1"),
        (GymVerifierVerdict::Failed, 0.0)
    );
    assert_eq!(
        parse_verifier_reward_strict(
            "mashumaro-task",
            Some(r#"{"reward": 0.0, "apply_failed": true}"#),
            None,
            ""
        )
        .expect("apply_failed=true"),
        (GymVerifierVerdict::Failed, 0.0)
    );
    assert!(matches!(
        parse_verifier_reward_strict(
            "mashumaro-task",
            Some(r#"{"reward": 1, "apply_failed": 1}"#),
            None,
            ""
        ),
        Err(GymVerifierError::MalformedReward { .. })
    ));
    assert_eq!(
        parse_verifier_reward_strict(
            "etree-task",
            Some(r#"{"reward": 1, "f2p": 1.0, "p2p": 1.0}"#),
            None,
            ""
        )
        .expect("reward=1"),
        (GymVerifierVerdict::Passed, 1.0)
    );
    assert_eq!(
        parse_verifier_reward_strict("etree-task", None, Some("1\n"), "").expect("txt=1"),
        (GymVerifierVerdict::Passed, 1.0)
    );
}

#[test]
fn ctrf_json_extracts_failed_and_skipped_tests_accurately() {
    let ctrf = r#"{
      "reportFormat": "CTRF",
      "specVersion": "1.0.0",
      "results": {
        "tool": { "name": "pytest" },
        "summary": { "tests": 4, "passed": 2, "failed": 1, "skipped": 1 },
        "tests": [
          { "name": "[p2p] tests.test_ok_1", "status": "passed" },
          { "name": "[f2p] tests.test_eviction", "status": "failed", "message": "AssertionError: expected 3" },
          { "name": "[p2p] tests.test_ok_2", "status": "passed" },
          { "name": "[f2p] tests.test_skipped_case", "status": "skipped" }
        ]
      }
    }"#;

    let failed = extract_ctrf_failed_tests(ctrf).expect("extract ctrf");
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].name, "[f2p] tests.test_eviction");
    assert_eq!(failed[0].status, "failed");
    assert_eq!(
        failed[0].message.as_deref(),
        Some("AssertionError: expected 3")
    );
    assert_eq!(failed[1].name, "[f2p] tests.test_skipped_case");
    assert_eq!(failed[1].status, "skipped");
    assert!(failed[1].message.is_none());
    assert!(extract_ctrf_failed_tests("").is_err());
    assert!(extract_ctrf_failed_tests("{}").is_err());
}

#[test]
fn deepswe_manifest_importer_verifies_frozen_sha256_contracts_and_canary5_filter() {
    let ids_vec: Vec<String> = DEV_30_TASK_IDS.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(compute_dev_split_sha256(&ids_vec), FROZEN_DEEPSWE_DEV30_SHA256);

    let tmp = tempfile::tempdir().expect("tempdir");
    write_synthetic_deepswe_tree(tmp.path(), "no-network", None);

    let manifest_out = tmp.path().join("exported_dev30.json");
    let cfg = GymRunConfig {
        manifest_json: Some(manifest_out.clone()),
        import_from_deepswe: Some(tmp.path().to_path_buf()),
        suite: GymSuiteFilter::Canary5,
        ..GymRunConfig::default()
    };

    let report = run_gym_command(&cfg).expect("offline --import-from-deepswe");
    assert_eq!(report.total_tasks, 5);

    let reloaded = load_gym_manifest_json(&manifest_out).expect("load_gym_manifest_json");
    assert_eq!(reloaded.split_sha256, FROZEN_DEEPSWE_DEV30_SHA256);
    assert_eq!(reloaded.tasks.len(), 30);
    assert!(reloaded.tasks.iter().all(|t| {
        t.workdir == "/app"
            && t.verifier_image
                .as_deref()
                .is_some_and(|img| img.starts_with("portia-deepswe-verifier:"))
    }));

    let canary5 = reloaded
        .select_tasks(&GymSuiteFilter::Canary5)
        .expect("select Canary5");
    let canary_ids: Vec<&str> = canary5.iter().map(|t| t.task_id.as_str()).collect();
    assert_eq!(canary_ids, CANARY_5_TASK_IDS);
    assert!(matches!(
        reloaded.select_tasks(&GymSuiteFilter::SingleTask("nonexistent-task".to_string())),
        Err(GymManifestError::EmptySuiteSelection { .. })
    ));

    let bad_split = tmp.path().join("bad_splits.json");
    std::fs::write(
        &bad_split,
        r#"{"dev_task_ids": ["bandit-incremental-cache-control"]}"#,
    )
    .expect("write bad splits");
    assert!(matches!(
        import_deepswe_manifest(tmp.path(), Some(&bad_split)),
        Err(GymManifestError::Dev30SplitDigestMismatch { .. })
    ));

    let bad_net_dir = tempfile::tempdir().expect("bad_net_dir");
    write_synthetic_deepswe_tree(bad_net_dir.path(), "bridge", None);
    assert!(matches!(
        import_deepswe_manifest(bad_net_dir.path(), None),
        Err(GymManifestError::InvalidTaskContract { .. })
    ));

    let bad_wd_dir = tempfile::tempdir().expect("bad_wd_dir");
    write_synthetic_deepswe_tree(bad_wd_dir.path(), "no-network", Some("/workspace"));
    assert!(matches!(
        import_deepswe_manifest(bad_wd_dir.path(), None),
        Err(GymManifestError::InvalidTaskContract { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn verifier_reward_proptest_partition_across_negative_fractional_and_unit_values(
        neg_mag in 0.001f64..1000.0f64,
        frac in 0.0f64..0.999_999f64,
    ) {
        let neg_json = format!(r#"{{"reward": {}}}"#, -neg_mag);
        let is_sentinel = matches!(
            parse_verifier_reward_strict("t", Some(&neg_json), None, "crash"),
            Err(GymVerifierError::CrashSentinel { .. })
        );
        prop_assert!(is_sentinel, "expected CrashSentinel for negative reward");

        let frac_json = format!(r#"{{"reward": {frac}, "partial": {frac}}}"#);
        let (verdict, parsed) =
            parse_verifier_reward_strict("t", Some(&frac_json), None, "").expect("valid fractional");
        prop_assert_eq!(verdict, GymVerifierVerdict::Failed);
        prop_assert!((parsed - frac).abs() < 1e-12);
    }
}

#[cfg(unix)]
#[test]
fn static_elf_bundle_verifier_accepts_static_bins_and_rejects_symlinks_and_pt_interp() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().expect("tempdir");
    let host_dyn_exe = std::env::current_exe().expect("current_exe");
    let dyn_err = verify_static_elf_binary(&host_dyn_exe)
        .expect_err("dynamically linked host binary must fail static ELF verification");
    assert!(
        matches!(dyn_err, GymError::InvalidStaticBinsBundle { ref detail, .. } if detail.contains("PT_INTERP"))
    );

    let mut min_static_elf = vec![0u8; 128];
    min_static_elf[0..4].copy_from_slice(b"\x7FELF");
    min_static_elf[4] = 2;
    min_static_elf[5] = 1;
    min_static_elf[6] = 1;
    min_static_elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    min_static_elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    min_static_elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    min_static_elf[64..68].copy_from_slice(&1u32.to_le_bytes());

    let src_tools = tmp.path().join("src_tools");
    std::fs::create_dir_all(&src_tools).expect("mkdir src_tools");
    for name in ["jj", "rg", "fd"] {
        let p = src_tools.join(name);
        std::fs::write(&p, &min_static_elf).expect("write tool");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    let guest_src = tmp.path().join("portia-exo-guest");
    std::fs::write(&guest_src, &min_static_elf).expect("write guest");
    std::fs::set_permissions(&guest_src, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let staged_dir = tmp.path().join("staged_bundle");
    stage_static_exo_bins_dir(&src_tools, &guest_src, &staged_dir).expect("stage static bundle");
    verify_exo_static_bins_dir(&staged_dir).expect("verify staged_dir");
    for bin_name in REQUIRED_EXO_STATIC_BINS {
        let meta = std::fs::symlink_metadata(staged_dir.join(bin_name)).expect("stat");
        assert!(!meta.file_type().is_symlink() && meta.file_type().is_file());
    }

    let jj_staged = staged_dir.join("jj");
    std::fs::remove_file(&jj_staged).expect("rm jj");
    std::os::unix::fs::symlink(&guest_src, &jj_staged).expect("symlink jj");
    let sym_err = verify_exo_static_bins_dir(&staged_dir).expect_err("symlink must fail closed");
    assert!(
        matches!(sym_err, GymError::InvalidStaticBinsBundle { ref detail, .. } if detail.contains("symlink"))
    );
}

#[tokio::test]
async fn fault_isolated_gym_sweep_persists_incremental_jsonl_and_resumes_skipping_completed_tasks() {
    use anyhow::anyhow;

    let tmp = tempfile::tempdir().expect("tempdir");
    let out_json = tmp.path().join("sweep_report.json");
    let ledger_jsonl = episodes_jsonl_path_for_out_json(&out_json);
    let failures_jsonl = tmp.path().join("failures.jsonl");

    let all_tasks: Vec<DeepSweTaskSpec> = (0..5)
        .map(|i| DeepSweTaskSpec {
            task_id: format!("task-{i}"),
            task_image: "alpine:latest".to_string(),
            verifier_image: None,
            workdir: "/app".to_string(),
            base_git_rev: Some("deadbeef".to_string()),
            instruction_markdown: format!("Fix issue {i}"),
            agent_timeout_secs: 60,
            verifier_timeout_secs: 60,
            cpus: 1,
            memory_mb: 512,
        })
        .collect();
    let ordered_ids: Vec<String> = all_tasks.iter().map(|t| t.task_id.clone()).collect();

    let tmp_root = tmp.path().to_path_buf();
    let mk_packet = move |tid: &str, passed: bool| {
        build_gym_forensic_packet(
            tid,
            2,
            ExoEpistemicState::default(),
            FinalizedPatchReceipt {
                task_id: tid.to_string(),
                container_id: format!("cid-{tid}"),
                patch_path: tmp_root.join(format!("{tid}.patch")),
                patch_bytes: 42,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: None,
                jj_replay_archive_warning: None,
            },
            Some(GymVerifierReceipt {
                task_id: tid.to_string(),
                verdict: if passed {
                    GymVerifierVerdict::Passed
                } else {
                    GymVerifierVerdict::Failed
                },
                reward: if passed { 1.0 } else { 0.0 },
                exit_code: Some(0),
                duration_ms: 15,
                verifier_stdout_tail: String::new(),
                verifier_stderr_tail: String::new(),
            }),
            None,
        )
    };

    let workers = vec![(0usize, ()), (1usize, ())];
    let mk_p1 = mk_packet.clone();
    let (report_pass1, returned_workers) = execute_fault_isolated_gym_tasks(
        workers,
        ordered_ids.clone(),
        BTreeMap::new(),
        all_tasks.clone(),
        "thinkingmachines/Inkling-2-Mini".to_string(),
        GymSuiteFilter::Canary5,
        Some(out_json.clone()),
        Some(failures_jsonl.clone()),
        false,
        move |_w, _slot, task| {
            if task.task_id == "task-2" {
                return Err(anyhow!("simulated container daemon disconnect on task-2"));
            }
            Ok(mk_p1(&task.task_id, task.task_id != "task-3"))
        },
    )
    .await
    .expect("fault-isolated sweep must return Ok even when 1 task errors");

    assert_eq!(report_pass1.total_tasks, 5);
    assert_eq!(report_pass1.episodes.len(), 4);
    assert_eq!(report_pass1.passed_tasks, 3);
    assert_eq!(report_pass1.errored_tasks.len(), 1);
    assert_eq!(report_pass1.errored_tasks[0].task_id, "task-2");

    let persisted_p1: GymSweepReport =
        serde_json::from_str(&std::fs::read_to_string(&out_json).expect("read out_json"))
            .expect("parse out_json");
    assert_eq!(persisted_p1, report_pass1);

    let ledger_lines: Vec<GymEpisodeLedgerRecord> = std::fs::read_to_string(&ledger_jsonl)
        .expect("read ledger jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse ledger line"))
        .collect();
    assert_eq!(ledger_lines.len(), 5);

    let completed_from_ledger =
        load_resumable_completed_episodes(&ledger_jsonl).expect("load resumable ledger");
    assert_eq!(completed_from_ledger.len(), 4);
    let pending_resume: Vec<DeepSweTaskSpec> = all_tasks
        .into_iter()
        .filter(|t| !completed_from_ledger.contains_key(&t.task_id))
        .collect();
    assert_eq!(pending_resume.len(), 1);
    assert_eq!(pending_resume[0].task_id, "task-2");

    let executed_on_resume: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let exec_log = Arc::clone(&executed_on_resume);
    let (report_pass2, _) = execute_fault_isolated_gym_tasks(
        returned_workers,
        ordered_ids.clone(),
        completed_from_ledger,
        pending_resume,
        "thinkingmachines/Inkling-2-Mini".to_string(),
        GymSuiteFilter::Canary5,
        Some(out_json),
        Some(failures_jsonl),
        true,
        move |_w, _slot, task| {
            exec_log.lock().unwrap().push(task.task_id.clone());
            Ok(mk_packet(&task.task_id, true))
        },
    )
    .await
    .expect("resumed sweep");

    assert_eq!(
        executed_on_resume.lock().unwrap().as_slice(),
        &["task-2".to_string()]
    );
    assert_eq!(report_pass2.passed_tasks, 4);
    assert!(report_pass2.errored_tasks.is_empty());
}

#[test]
fn cleanup_episode_kv_slots_prefix_lease_is_disjoint_and_falls_back_cleanly() {
    use portia_core::relay::{BankResolutionPolicy, GrammarCartridgeSpec, RelayPhase};
    use portia_core::{
        CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner,
    };
    use portia_runtime::{
        CaptureRequest, ConsumeTokenOutcome, PrefillOutcome, Result as RuntimeResult,
        SampledTokenOutcome, WorkerTransport,
    };

    struct PrefixMockWorker {
        live_slots: BTreeSet<String>,
        support_prefix_rpc: bool,
        prefix_calls: Vec<String>,
        single_drop_calls: Vec<String>,
    }

    impl WorkerTransport for PrefixMockWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::AllRequestedMounted
        }
        fn reset_session(&mut self) -> RuntimeResult<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> RuntimeResult<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            _b: CartridgeBank,
            _p: PenOwner,
            _c: LotlNormalizedWireChunk,
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> RuntimeResult<PrefillOutcome> {
            Ok(PrefillOutcome::default())
        }
        fn sample_token(
            &mut self,
            _b: CartridgeBank,
            _p: PenOwner,
            _ph: RelayPhase,
            _a: Option<Vec<u32>>,
            _g: Option<GrammarCartridgeSpec>,
        ) -> RuntimeResult<SampledTokenOutcome> {
            unreachable!()
        }
        fn consume_token(
            &mut self,
            _b: CartridgeBank,
            _p: PenOwner,
            _t: u32,
            _c: &CaptureRequest,
        ) -> RuntimeResult<ConsumeTokenOutcome> {
            unreachable!()
        }
        fn drop_kv_slot(&mut self, slot: &str) -> RuntimeResult<bool> {
            self.single_drop_calls.push(slot.to_string());
            Ok(self.live_slots.remove(slot))
        }
        fn drop_kv_slots_prefix(&mut self, prefix: &str) -> RuntimeResult<Vec<String>> {
            self.prefix_calls.push(prefix.to_string());
            if !self.support_prefix_rpc {
                return Ok(Vec::new());
            }
            let matching: Vec<String> = self
                .live_slots
                .iter()
                .filter(|s| s.starts_with(prefix))
                .cloned()
                .collect();
            for m in &matching {
                self.live_slots.remove(m);
            }
            Ok(matching)
        }
    }

    let turn_records = vec![ActorTurnStreamRecord {
        global_step: 0,
        actor_id: ActorId::new("impl/probe").expect("child actor"),
        parent_actor_id: Some(ActorId::root()),
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Rg,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op0".to_string(),
        jj_commit_id: "c0".to_string(),
        rng_seed: 1,
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: None,
        v41_whitened_max_lag4_cos: None,
        l23_clause_attn_mass: Vec::new(),
        opcode_logits_13: Default::default(),
    }];

    let mut w_prefix = PrefixMockWorker {
        live_slots: BTreeSet::from([
            "job1_root".to_string(),
            "job1_impl+probe".to_string(),
            "job1_orphan_fork".to_string(),
            "job10_root".to_string(),
        ]),
        support_prefix_rpc: true,
        prefix_calls: Vec::new(),
        single_drop_calls: Vec::new(),
    };
    cleanup_episode_kv_slots(&mut w_prefix, Some("job1"), &turn_records);
    assert_eq!(w_prefix.prefix_calls, vec!["job1_"]);
    assert!(w_prefix.single_drop_calls.is_empty());
    assert_eq!(w_prefix.live_slots, BTreeSet::from(["job10_root".to_string()]));

    let mut w_fallback = PrefixMockWorker {
        live_slots: BTreeSet::from([
            "job1_root".to_string(),
            "job1_impl+probe".to_string(),
            "job10_root".to_string(),
        ]),
        support_prefix_rpc: false,
        prefix_calls: Vec::new(),
        single_drop_calls: Vec::new(),
    };
    cleanup_episode_kv_slots(&mut w_fallback, Some("job1"), &turn_records);
    assert_eq!(w_fallback.live_slots, BTreeSet::from(["job10_root".to_string()]));
    assert_eq!(w_fallback.single_drop_calls.len(), 2);
}

#[tokio::test]
async fn deepswe_tests_dir_resolver_recursive_sha16_and_episode0_preflight_fail_closed_before_worker_spawn()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    write_synthetic_deepswe_tree(tmp.path(), "no-network", None);

    let tid = "bandit-incremental-cache-control";
    let expected_tests_dir = tmp.path().join("tasks").join(tid).join("tests");

    // 1. Canonical resolver accepts BOTH `<deepswe_root>` AND `<deepswe_root>/tasks`:
    assert_eq!(
        resolve_deepswe_task_tests_dir(tmp.path(), tid).as_deref(),
        Some(expected_tests_dir.as_path())
    );
    assert_eq!(
        resolve_deepswe_task_tests_dir(&tmp.path().join("tasks"), tid).as_deref(),
        Some(expected_tests_dir.as_path())
    );
    assert!(resolve_deepswe_task_tests_dir(tmp.path(), "../etc").is_none());
    assert!(resolve_deepswe_task_tests_dir(tmp.path(), "nonexistent-id").is_none());

    // 2. Recursive `compute_tests_dir_sha16` hashes nested files deterministically:
    let base_sha = compute_tests_dir_sha16(&expected_tests_dir).expect("base sha16");
    let nested_dir = expected_tests_dir.join("fixtures").join("deep");
    std::fs::create_dir_all(&nested_dir).expect("mkdir nested");
    let nested_file = nested_dir.join("golden_output.json");
    std::fs::write(&nested_file, br#"{"expected": 1}"#).expect("write nested v1");
    let nested_sha_v1 = compute_tests_dir_sha16(&expected_tests_dir).expect("nested sha v1");
    assert_ne!(
        base_sha, nested_sha_v1,
        "adding nested subdirectory files inside tests/ MUST change compute_tests_dir_sha16"
    );

    std::fs::write(&nested_file, br#"{"expected": 2}"#).expect("write nested v2");
    let nested_sha_v2 = compute_tests_dir_sha16(&expected_tests_dir).expect("nested sha v2");
    assert_ne!(
        nested_sha_v1, nested_sha_v2,
        "mutating a nested file inside tests/fixtures/deep/ MUST change compute_tests_dir_sha16"
    );

    // 3. Episode-0 preflight fails closed BEFORE spawning `--worker-cmd` when task/verifier image & tasks dir are missing:
    let manifest_path = tmp.path().join("dev30_manifest.json");
    let missing_spec = DeepSweTaskSpec {
        task_id: tid.to_string(),
        task_image: "portia-nonexistent-task-image:missing-v0".to_string(),
        verifier_image: Some("portia-deepswe-verifier:missing-0000000000000000".to_string()),
        workdir: "/app".to_string(),
        base_git_rev: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
        instruction_markdown: "Fix cache control.".to_string(),
        agent_timeout_secs: 120,
        verifier_timeout_secs: 120,
        cpus: 1,
        memory_mb: 512,
    };
    let manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: vec![missing_spec.clone()],
    };
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("manifest json"),
    )
    .expect("write manifest");

    let preflight_err = preflight_gym_containers(std::slice::from_ref(&missing_spec), None)
        .await
        .expect_err("Episode-0 preflight must fail closed on missing image & tasks dir");
    assert!(
        matches!(preflight_err, GymError::Verifier(GymVerifierError::ContainerExec { ref detail, .. }) if detail.contains("Episode-0 preflight failed")),
        "unexpected preflight error: {preflight_err:?}"
    );

    let worker_spawn_sentinel = tmp.path().join("worker_must_never_spawn.sentinel");
    let run_cfg = GymRunConfig {
        manifest_json: Some(manifest_path),
        suite: GymSuiteFilter::SingleTask(tid.to_string()),
        worker_cmd: Some(format!("sh -c 'touch {}'", worker_spawn_sentinel.display())),
        ..GymRunConfig::default()
    };
    let cmd_err = tokio::task::spawn_blocking(move || run_gym_command(&run_cfg))
        .await
        .expect("join spawn_blocking")
        .expect_err("run_gym_command must fail closed at Episode-0 preflight before spawning worker");
    assert!(matches!(cmd_err, GymError::Verifier(_)));
    assert!(
        !worker_spawn_sentinel.exists(),
        "worker_cmd was spawned before Episode-0 container/verifier preflight completed!"
    );
}

#[test]
fn gym_cli_defaults_to_xhigh_200_turns_and_wires_timeout_tasks_dir_and_explicit_tokenizer_json() {
    assert_eq!(DEFAULT_GYM_MAX_TURNS, 200);
    assert_eq!(GymRunConfig::default().effort, TmlReasoningEffort::XHigh099);
    assert_eq!(GymRunConfig::default().max_turns, 200);

    // 1. Default `portia-lab gym` CLI flags (`effort == XHigh099`, `max_turns == 200`):
    let default_cli = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--manifest-json",
        "/tmp/dev30.json",
    ])
    .expect("parse default gym CLI");
    let default_cfg =
        build_gym_run_config_from_cli(default_cli.command).expect("lower default gym config");
    assert_eq!(default_cfg.effort, TmlReasoningEffort::XHigh099);
    assert_eq!(default_cfg.max_turns, 200);
    assert!(default_cfg.agent_timeout_secs_override.is_none());
    assert!(default_cfg.tokenizer_json.is_none());
    assert!(default_cfg.deepswe_tasks_dir.is_none());

    // 2. Explicit `--agent-timeout-secs`, `--tokenizer-json`, and `--deepswe-tasks-dir`:
    let explicit_cli = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--manifest-json",
        "/tmp/dev30.json",
        "--deepswe-tasks-dir",
        "/tmp/deepswe-root",
        "--agent-timeout-secs",
        "900",
        "--tokenizer-json",
        "/tmp/inkling_tokenizer.json",
    ])
    .expect("parse explicit gym CLI flags");
    let explicit_cfg =
        build_gym_run_config_from_cli(explicit_cli.command).expect("lower explicit gym config");
    assert_eq!(explicit_cfg.agent_timeout_secs_override, Some(900));
    assert_eq!(
        explicit_cfg.tokenizer_json.as_deref(),
        Some(Path::new("/tmp/inkling_tokenizer.json"))
    );
    assert_eq!(
        explicit_cfg.deepswe_tasks_dir.as_deref(),
        Some(Path::new("/tmp/deepswe-root"))
    );

    // `--agent-timeout-secs 0` must fail closed:
    let zero_timeout = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--manifest-json",
        "/tmp/dev30.json",
        "--agent-timeout-secs",
        "0",
    ])
    .expect("parse zero timeout");
    assert!(build_gym_run_config_from_cli(zero_timeout.command).is_err());

    // 3. Explicit `--tokenizer-json` resolution & fail-closed `TokenizerHarness` validation:
    let tmp = tempfile::tempdir().expect("tempdir");
    let missing_tok = tmp.path().join("missing_tokenizer.json");
    assert!(matches!(
        resolve_plain_bpe_encoder("thinkingmachines/Inkling-2-Mini", Some(&missing_tok)),
        Err(GymError::TokenizerResolution { .. })
    ));

    let corrupt_tok = tmp.path().join("corrupt_tokenizer.json");
    std::fs::write(&corrupt_tok, "{not valid hf tokenizer json").expect("write corrupt");
    assert!(matches!(
        resolve_plain_bpe_encoder("thinkingmachines/Inkling-2-Mini", Some(&corrupt_tok)),
        Err(GymError::TokenizerResolution { .. })
    ));

    let valid_tok = tmp.path().join("valid_tokenizer.json");
    let minimal_hf_tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {"<eos>": 0, "a": 1, "b": 2, "c": 3},
            "merges": []
        }
    });
    std::fs::write(&valid_tok, minimal_hf_tok.to_string()).expect("write valid tokenizer");
    let (enc, _harness, resolved_path) =
        resolve_plain_bpe_encoder("remote-worker-model", Some(&valid_tok))
            .expect("explicit --tokenizer-json must load both PlainBpeEncoder and TokenizerHarness");
    assert_eq!(resolved_path, valid_tok);
    assert!(!enc.encode_plain("abc").expect("encode abc").as_slice().is_empty());

    // When `thinkingmachines/Inkling-2-Mini` is cached locally, verify `resolve_plain_bpe_encoder`
    // loads BOTH `HfPlainBpeEncoder` and `TokenizerHarness` (`eos == 199_999`) with zero `.ok()` masking:
    if let Some(home) = std::env::var_os("HOME") {
        let inkling_snaps = Path::new(&home)
            .join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        if inkling_snaps.is_dir() {
            let (ink_enc, ink_harness, _ink_path) =
                resolve_plain_bpe_encoder("thinkingmachines/Inkling-2-Mini", None)
                    .expect("real Inkling-2-Mini tokenizer.json must load without error");
            assert_eq!(ink_harness.tok_env().eos_token(), 199_999);
            assert!(!ink_enc
                .encode_plain("def solve(x): return x")
                .expect("encode")
                .as_slice()
                .is_empty());
        }
    }
}

#[tokio::test]
async fn finalizer_resets_dirty_head_strips_2mib_binaries_salvages_unmerged_child_and_applies_cleanly_to_base_rev()
{
    let tmp = tempfile::tempdir().expect("tempdir");

    // ── Case (a) & (b): Dirty pre-existing `HEAD` above `base_git_rev` + `2 MiB` binary + legitimate edit ──
    let repo = tmp.path().join("dirty_repo");
    std::fs::create_dir_all(repo.join("src")).expect("mkdir src");
    std::fs::write(
        repo.join("src/lib.rs"),
        "pub fn compute_quota(x: i32) -> i32 {\n    x\n}\n",
    )
    .expect("write base lib.rs");
    std::fs::write(repo.join("README.rst"), "Title\n=======\nBase docs.\n")
        .expect("write README.rst");
    run_git(&repo, &["init", "-q"]);
    run_git(&repo, &["add", "."]);
    run_git(&repo, &["commit", "-q", "-m", "base commit"]);
    let base_git_rev = run_git(&repo, &["rev-parse", "HEAD"]);

    // Simulate dirty `DeepSWE` image build leaving an extra commit + dirty tracked/untracked noise above `base_git_rev`:
    std::fs::write(repo.join("image_build_noise.txt"), "docker build residue\n")
        .expect("write noise");
    std::fs::write(
        repo.join("src/lib.rs"),
        "pub fn compute_quota(x: i32) -> i32 {\n    x - 999\n}\n",
    )
    .expect("dirty tracked");
    run_git(&repo, &["add", "."]);
    run_git(&repo, &["commit", "-q", "-m", "dirty image build commit"]);
    let dirty_head = run_git(&repo, &["rev-parse", "HEAD"]);
    assert_ne!(dirty_head, base_git_rev);
    std::fs::write(repo.join("untracked_build.tmp"), "untracked noise\n").expect("untracked");

    // Pre-init reset brings workspace back to exact `base_git_rev` so Turn 0 starts clean (`non_empty_vs_base == false`):
    let disposable_repo = portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo)
        .expect("disposable sandbox in tempdir");
    let reset_rev = reset_local_git_workspace_to_base_rev(&disposable_repo, &base_git_rev)
        .expect("reset dirty HEAD to base_git_rev");
    assert_eq!(reset_rev, base_git_rev);
    assert!(!repo.join("image_build_noise.txt").exists());
    assert!(!repo.join("untracked_build.tmp").exists());

    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disposable_repo),
        WorkspaceLease::default(),
    )
    .await
    .expect("init colocated JjSandbox");
    assert_eq!(sandbox.base_git_rev(), base_git_rev);
    let turn0_digest = sandbox.tracked_tree_digest().await.expect("turn 0 digest");
    assert!(
        !turn0_digest.non_empty_vs_base,
        "Turn 0 MUST start with non_empty_vs_base == false after base_git_rev reset"
    );
    let jj_cfg = std::fs::read_to_string(repo.join(".jj/repo/config.toml")).expect("read jj cfg");
    assert!(jj_cfg.contains("max-new-file-size = \"64MiB\""));
    drop(sandbox);

    // Apply legitimate source edit (left uncommitted in `@` working copy to verify archive ordering!) +
    // a `2 MiB` compiled ELF binary + conflicted scratch file:
    std::fs::write(
        repo.join("src/lib.rs"),
        "pub fn compute_quota(x: i32) -> i32 {\n    x * 2 + 1\n}\n",
    )
    .expect("write fix");
    std::fs::write(
        repo.join("README.rst"),
        "Title\n=======\nUpdated docs preserving 7-eq RST underline.\n",
    )
    .expect("update README.rst");
    let mut two_mib_elf = vec![0x7Fu8; 2 * 1024 * 1024];
    two_mib_elf[0..4].copy_from_slice(b"\x7FELF");
    std::fs::write(repo.join("compiled_daemon_bin"), &two_mib_elf).expect("write 2 MiB binary");
    std::fs::write(
        repo.join("src/conflicted_leftover.rs"),
        "<<<<<<< Side #1\npub fn bad() {}\n>>>>>>> Side #2\n",
    )
    .expect("write conflict file");

    let patch_a = tmp.path().join("out_a").join("model.patch");
    let receipt_a = GymEpisodeFinalizer::new("task-binary-filter", "", &base_git_rev, &patch_a)
        .with_local_workspace(&repo)
        .finalize_shielded()
        .await
        .expect("finalize_shielded case a+b");

    assert!(receipt_a.patch_bytes > 0 && receipt_a.patch_bytes < 4_096);
    let patch_a_txt = std::fs::read_to_string(&patch_a).expect("read patch_a");
    assert!(patch_a_txt.contains("src/lib.rs"));
    assert!(patch_a_txt.contains("README.rst"));
    assert!(!patch_a_txt.contains("compiled_daemon_bin"));
    assert!(!patch_a_txt.contains("GIT binary patch"));
    assert!(!patch_a_txt.contains("Binary files"));
    assert!(!patch_a_txt.contains("conflicted_leftover.rs"));
    assert!(!patch_a_txt.contains("image_build_noise.txt"));

    // Verify `git apply --check` + `git apply` onto a clean `base_git_rev` checkout:
    let clean_check_a = tmp.path().join("clean_apply_a");
    run_git(
        tmp.path(),
        &[
            "clone",
            "--quiet",
            repo.to_str().unwrap(),
            clean_check_a.to_str().unwrap(),
        ],
    );
    run_git(&clean_check_a, &["checkout", "-f", &base_git_rev]);
    run_git(&clean_check_a, &["clean", "-fdx"]);
    run_git(&clean_check_a, &["apply", "--check", patch_a.to_str().unwrap()]);
    run_git(&clean_check_a, &["apply", patch_a.to_str().unwrap()]);
    assert_eq!(
        std::fs::read_to_string(clean_check_a.join("src/lib.rs")).expect("applied lib.rs"),
        "pub fn compute_quota(x: i32) -> i32 {\n    x * 2 + 1\n}\n"
    );

    // Verify `vcs_replay.jj.tar.gz` was archived AFTER `@` working-copy snapshot:
    let replay_archive = receipt_a
        .jj_replay_archive_path
        .expect("vcs_replay.jj.tar.gz must be emitted");
    let restored_a = tmp.path().join("restored_uncommitted_at");
    restore_jj_replay_archive(&replay_archive, &restored_a)
        .expect("restore_jj_replay_archive must materialize final uncommitted @ edit");
    assert_eq!(
        std::fs::read_to_string(restored_a.join("src/lib.rs")).expect("restored @ lib.rs"),
        "pub fn compute_quota(x: i32) -> i32 {\n    x * 2 + 1\n}\n"
    );

    // ── Case (c): Unmerged `.exo_workspaces/<child_slug>` commit at timeout (`root` diff == 0 bytes) ──
    let child_repo = tmp.path().join("child_timeout_repo");
    std::fs::create_dir_all(child_repo.join("src")).expect("mkdir child_repo");
    std::fs::write(
        child_repo.join("src/lib.rs"),
        "pub fn parse_port(raw: &str) -> Option<u16> {\n    None\n}\n",
    )
    .expect("write base parse_port");
    run_git(&child_repo, &["init", "-q"]);
    run_git(&child_repo, &["add", "."]);
    run_git(&child_repo, &["commit", "-q", "-m", "base"]);
    let child_base_rev = run_git(&child_repo, &["rev-parse", "HEAD"]);

    let mut child_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &child_repo)
                .expect("disposable child_repo"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init child_sb");
    let child_actor = ActorId::new("impl/parser").expect("child actor");
    let spawned = child_sb
        .spawn_child_workspace(&ActorId::root(), &child_actor, WorkspaceLease::default())
        .await
        .expect("spawn_child_workspace");
    child_sb.select_actor(&child_actor).expect("select child");
    std::fs::write(
        child_repo.join(&spawned.workspace_rel_dir).join("src/lib.rs"),
        "pub fn parse_port(raw: &str) -> Option<u16> {\n    raw.trim().parse().ok()\n}\n",
    )
    .expect("write child fix");
    exec_commit(
        &mut child_sb,
        TurnId(1),
        &CommitRequest {
            message: "@impl parse_port".to_string(),
            verify_cmd: NonEmptyVec::singleton("true".to_string()),
        },
    )
    .await
    .expect("child commit io")
    .expect("child commit ok");
    child_sb.select_actor(&ActorId::root()).expect("select root");
    assert!(
        !child_sb
            .tracked_tree_digest()
            .await
            .expect("root digest")
            .non_empty_vs_base,
        "root has 0 edits before OctoMerge when timeout fires"
    );
    drop(child_sb);

    let patch_c = tmp.path().join("out_c").join("model.patch");
    let receipt_c = GymEpisodeFinalizer::new("task-child-salvage", "", &child_base_rev, &patch_c)
        .with_local_workspace(&child_repo)
        .finalize_shielded()
        .await
        .expect("finalize_shielded unmerged child salvage");
    assert!(receipt_c.salvaged_via_fallback);
    assert!(receipt_c.patch_bytes > 0);

    let clean_check_c = tmp.path().join("clean_apply_c");
    run_git(
        tmp.path(),
        &[
            "clone",
            "--quiet",
            child_repo.to_str().unwrap(),
            clean_check_c.to_str().unwrap(),
        ],
    );
    run_git(&clean_check_c, &["checkout", "-f", &child_base_rev]);
    run_git(&clean_check_c, &["clean", "-fdx"]);
    run_git(&clean_check_c, &["apply", "--check", patch_c.to_str().unwrap()]);
    run_git(&clean_check_c, &["apply", patch_c.to_str().unwrap()]);
    assert_eq!(
        std::fs::read_to_string(clean_check_c.join("src/lib.rs")).expect("salvaged lib.rs"),
        "pub fn parse_port(raw: &str) -> Option<u16> {\n    raw.trim().parse().ok()\n}\n"
    );

    // ── Case (d): Post-verifier `--mine-siblings` subagent `kv_slot` guard ──
    let mk_turn = |actor_id: ActorId, channel: ExoChannel| ActorTurnStreamRecord {
        global_step: 4,
        actor_id,
        parent_actor_id: None,
        turn_id: TurnId(2),
        role_stance: ExoRoleStance::Implementer,
        channel,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op1".to_string(),
        jj_op_id: "op2".to_string(),
        jj_commit_id: "c2".to_string(),
        rng_seed: 9,
        posture_after: WorktreePosture::VerifiedDiff,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: None,
        v41_whitened_max_lag4_cos: None,
        l23_clause_attn_mass: Vec::new(),
        opcode_logits_13: Default::default(),
    };
    assert!(is_turn_kv_slot_live_for_mining(&mk_turn(
        ActorId::root(),
        ExoChannel::Respond
    )));
    assert!(is_turn_kv_slot_live_for_mining(&mk_turn(
        child_actor.clone(),
        ExoChannel::Bash
    )));
    assert!(!is_turn_kv_slot_live_for_mining(&mk_turn(
        child_actor.clone(),
        ExoChannel::Respond
    )));
    assert!(!is_turn_kv_slot_live_for_mining(&mk_turn(
        child_actor,
        ExoChannel::Escalate
    )));
}

#[test]
fn static_bins_resolver_honors_cargo_target_dir_and_refreshes_rebuilt_musl_guest() {
    // Build a minimal valid 64-bit static ELF (`0` PT_INTERP program headers):
    fn minimal_static_elf(extra_payload: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; 64 + 56];
        buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
        buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize = 64
        buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
        buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
        // Single PT_LOAD (p_type = 1 != PT_INTERP):
        buf[64..68].copy_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(extra_payload);
        buf
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let custom_target = tmp.path().join("shared_cargo_target");
    let musl_rel_dir = custom_target.join("x86_64-unknown-linux-musl/release");
    let static_tools = tmp.path().join("nix_static_tools");
    std::fs::create_dir_all(&musl_rel_dir).expect("mkdir musl release");
    std::fs::create_dir_all(&static_tools).expect("mkdir static tools");

    for tool in ["jj", "rg", "fd"] {
        std::fs::write(static_tools.join(tool), minimal_static_elf(tool.as_bytes()))
            .expect("write static tool");
    }
    let musl_guest = musl_rel_dir.join("portia-exo-guest");
    let guest_v1 = minimal_static_elf(b"guest-v1");
    std::fs::write(&musl_guest, &guest_v1).expect("write guest v1");

    // 1. Initial staging into `<CARGO_TARGET_DIR>/exo-static-bins`:
    let resolved = resolve_and_verify_exo_static_bins_dir_with_env(
        Some(&custom_target),
        None,
        &[static_tools.as_path()],
    )
    .expect("stage static bins under custom CARGO_TARGET_DIR");
    assert_eq!(resolved, custom_target.join("exo-static-bins"));
    assert_eq!(
        std::fs::read(resolved.join("portia-exo-guest")).expect("read staged guest v1"),
        guest_v1
    );

    // 2. Rebuild `portia-exo-guest` (`guest_v2`, larger payload): resolver MUST re-copy into `exo-static-bins`
    //    even when `exo-static-bins` already passes `verify_exo_static_bins_dir`!
    let guest_v2 = minimal_static_elf(b"guest-v2-with-preinit-and-export-subcommands");
    std::fs::write(&musl_guest, &guest_v2).expect("write guest v2");
    let refreshed = resolve_and_verify_exo_static_bins_dir_with_env(
        Some(&custom_target),
        None,
        &[static_tools.as_path()],
    )
    .expect("refresh rebuilt musl guest");
    assert_eq!(refreshed, custom_target.join("exo-static-bins"));
    assert_eq!(
        std::fs::read(refreshed.join("portia-exo-guest")).expect("read refreshed guest v2"),
        guest_v2,
        "stale staged `exo-static-bins/portia-exo-guest` must be refreshed when musl binary changes"
    );
}

#[test]
fn task_spec_split_separates_agent_visible_spec_from_held_out_verifier_spec() {
    let task = DeepSweTaskSpec {
        task_id: "bandit-incremental-cache-control".to_string(),
        task_image: "public.ecr.aws/deepswe/bandit-incremental-cache-control:v1.1".to_string(),
        verifier_image: Some(
            "portia-deepswe-verifier:bandit-incremental-cache-control-0123456789abcdef".to_string(),
        ),
        workdir: "/app".to_string(),
        base_git_rev: Some("deadbeef01234567".to_string()),
        instruction_markdown: "Fix incremental cache invalidation in bandit.".to_string(),
        agent_timeout_secs: 3600,
        verifier_timeout_secs: 900,
        cpus: 2,
        memory_mb: 8192,
    };

    let (agent_spec, verifier_spec) = task.split_agent_and_verifier();
    assert_eq!(agent_spec.task_id, task.task_id);
    assert_eq!(agent_spec.repo, "bandit");
    assert_eq!(agent_spec.base_commit.as_deref(), Some("deadbeef01234567"));
    assert_eq!(agent_spec.agent_image, task.task_image);
    assert_eq!(agent_spec.user_prompt, task.instruction_markdown);

    let agent_json = serde_json::to_value(&agent_spec).expect("serialize AgentVisibleTaskSpec");
    let agent_obj = agent_json.as_object().expect("JSON object");
    for forbidden_key in [
        "verifier_image",
        "tests_dir_sha16",
        "verifier_timeout_secs",
        "fail_to_pass",
        "pass_to_pass",
    ] {
        assert!(
            !agent_obj.contains_key(forbidden_key),
            "AgentVisibleTaskSpec must omit held-out verifier key {forbidden_key:?}: {agent_json}"
        );
    }

    assert_eq!(verifier_spec.task_id, task.task_id);
    assert_eq!(verifier_spec.base_task_image, task.task_image);
    assert_eq!(
        verifier_spec.verifier_image.as_deref(),
        Some("portia-deepswe-verifier:bandit-incremental-cache-control-0123456789abcdef")
    );
    assert_eq!(
        verifier_spec.tests_dir_sha16.as_deref(),
        Some("0123456789abcdef")
    );
    assert_eq!(verifier_spec.verifier_timeout_secs, 900);
    let verifier_json =
        serde_json::to_value(&verifier_spec).expect("serialize HeldOutVerifierSpec");
    assert!(
        !verifier_json
            .as_object()
            .expect("JSON object")
            .contains_key("user_prompt"),
        "HeldOutVerifierSpec must omit user_prompt: {verifier_json}"
    );
}

#[tokio::test]
async fn vault_dev30_parity_forged_manifest_rejection_verifier_boundary_archive_warning_and_sweep_lease_hold()
{
    use portia_lab::{
        canonical_deepswe_113_vault, extract_repo_slug, run_separate_verifier_container_with_tasks_dir,
        SweepLeaseId, ALL_DEEPSWE_113_TASK_IDS,
    };

    // 1. `M-1`: `DEV_30_TASK_IDS` & `FROZEN_DEEPSWE_DEV30_SHA256` match `canonical_deepswe_113_vault()` 30/30 (`0` repo leak):
    let vault = canonical_deepswe_113_vault();
    assert!(vault.has_zero_repo_leakage());
    assert_eq!(vault.dev_task_ids.len(), 30);
    assert_eq!(vault.blind_vault_task_ids.len(), 83);
    assert_eq!(
        vault.dev_task_ids,
        DEV_30_TASK_IDS
            .iter()
            .map(|s| (*s).to_string())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        compute_dev_split_sha256(&vault.dev_task_ids),
        FROZEN_DEEPSWE_DEV30_SHA256
    );
    for tid in ALL_DEEPSWE_113_TASK_IDS {
        assert_eq!(
            extract_repo_slug(tid),
            portia_core::RepoSlug::infer_from_task_id(tid).as_str()
        );
    }

    // 2. Full 113-task directory import & forged 30-task manifest rejection (`M-1`):
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_113_dir = tmp.path().join("deepswe_113");
    std::fs::create_dir_all(&full_113_dir).unwrap();
    for tid in ALL_DEEPSWE_113_TASK_IDS {
        let tdir = full_113_dir.join("tasks").join(tid);
        std::fs::create_dir_all(tdir.join("tests")).unwrap();
        std::fs::write(
            tdir.join("task.toml"),
            format!(
                "[metadata]\ntask_id = \"{tid}\"\n[agent]\nnetwork_mode = \"no-network\"\n[environment]\ndocker_image = \"img:{tid}\"\nworkdir = \"/app\"\n"
            ),
        )
        .unwrap();
        std::fs::write(tdir.join("instruction.md"), format!("Fix {tid}.\n")).unwrap();
        std::fs::write(tdir.join("tests/test.sh"), "#!/bin/bash\nexit 0\n").unwrap();
    }
    let imported_113 =
        import_deepswe_manifest(&full_113_dir, None).expect("import full 113 directory");
    assert_eq!(imported_113.tasks.len(), 113);
    assert_eq!(
        imported_113
            .select_tasks(&GymSuiteFilter::Dev30)
            .expect("select Dev30")
            .len(),
        30
    );
    assert!(matches!(
        imported_113.select_tasks(&GymSuiteFilter::Blind83),
        Err(GymManifestError::BlindVaultSealed { .. })
    ));
    assert_eq!(
        imported_113
            .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
            .expect("unseal Blind83")
            .len(),
        83
    );

    // Forged 30-task manifest keeping `split_sha256 = FROZEN_DEEPSWE_DEV30_SHA256` while swapping 1 task for a Blind-83 task:
    let dev30_only = imported_113
        .select_tasks(&GymSuiteFilter::Dev30)
        .expect("dev30");
    let blind_sample = imported_113
        .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
        .expect("blind83")[0]
        .clone();
    let mut forged_tasks = dev30_only;
    forged_tasks[0] = blind_sample.clone();
    let forged_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: forged_tasks,
    };
    let forged_path = tmp.path().join("forged_dev30.json");
    std::fs::write(
        &forged_path,
        serde_json::to_string(&forged_manifest).unwrap(),
    )
    .unwrap();
    assert!(
        matches!(
            load_gym_manifest_json(&forged_path),
            Err(GymManifestError::Dev30SplitDigestMismatch { .. })
        ),
        "load_gym_manifest_json must recompute 30-task digest and reject forged headers"
    );

    // Focused 1-task manifest containing a `Blind-83` task must still require `unseal_blind_83 = true`:
    let single_blind_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: vec![blind_sample.clone()],
    };
    assert!(
        matches!(
            single_blind_manifest.select_tasks_with_vault_guard(
                &GymSuiteFilter::SingleTask(blind_sample.task_id.clone()),
                false,
            ),
            Err(GymManifestError::BlindVaultSealed { .. })
        ),
        "SingleTask on <=30 manifest must never bypass check_blind_vault_guard"
    );

    // 3. `R-6`: `verifier_image: None` without resolved `<task>/tests/` fails closed in BOTH preflight & runner:
    let mut no_ver_task = blind_sample;
    no_ver_task.task_id = "bandit-incremental-cache-control".to_string();
    no_ver_task.verifier_image = None;
    let preflight_none_err = preflight_gym_containers(std::slice::from_ref(&no_ver_task), None)
        .await
        .expect_err("preflight must reject verifier_image: None without tests/");
    assert!(preflight_none_err
        .to_string()
        .contains("refusing to fall back to agent task_image"));

    let empty_patch = tmp.path().join("empty.patch");
    std::fs::write(&empty_patch, b"").unwrap();
    let run_none_err = run_separate_verifier_container_with_tasks_dir(
        &no_ver_task.held_out_verifier_spec(),
        &empty_patch,
        None,
    )
    .await
    .expect_err("verifier runner must reject verifier_image: None without tests/");
    assert!(run_none_err
        .to_string()
        .contains("refusing to fall back to agent base_task_image"));

    // 4. `R-7`: `model.patch` is persisted atomically BEFORE `vcs_replay.jj.tar.gz` archiving so
    //    missing/corrupt `.jj` degrades to `jj_replay_archive_warning` without losing `model.patch`!
    let git_only_ws = tmp.path().join("git_only_ws");
    std::fs::create_dir_all(git_only_ws.join("src")).unwrap();
    std::fs::write(git_only_ws.join("src/app.py"), "X = 1\n").unwrap();
    run_git(&git_only_ws, &["init", "-q"]);
    run_git(&git_only_ws, &["add", "."]);
    run_git(&git_only_ws, &["commit", "-q", "-m", "base"]);
    let base_sha = run_git(&git_only_ws, &["rev-parse", "HEAD"]);
    std::fs::write(git_only_ws.join("src/app.py"), "X = 2\n").unwrap();

    let survived_patch = tmp.path().join("survived_out/model.patch");
    let fin_receipt = GymEpisodeFinalizer::new("task-r7", "", &base_sha, &survived_patch)
        .with_local_workspace(&git_only_ws)
        .finalize_shielded()
        .await
        .expect("finalize_shielded must succeed even when .jj archive fails");
    assert!(survived_patch.is_file() && fin_receipt.patch_bytes > 0);
    assert!(fin_receipt.jj_replay_archive_path.is_none());
    assert!(
        fin_receipt.jj_replay_archive_warning.is_some(),
        "archive failure must surface in jj_replay_archive_warning"
    );

    // 5. `R-9a` & `R-4a`: `InvalidStaticBinsBundle` includes `cargo build --release --target x86_64-unknown-linux-musl`
    //    and `SweepLeaseId` is strictly underscore-free:
    let missing_bins_err = resolve_and_verify_exo_static_bins_dir_with_env(
        Some(&tmp.path().join("empty_target")),
        None,
        &[],
    )
    .expect_err("missing static bins must fail");
    assert!(missing_bins_err
        .to_string()
        .contains("cargo build --release --target x86_64-unknown-linux-musl -p portia-exo --bin portia-exo-guest"));

    for seed in [None, Some("sweep_with_underscores_01"), Some("deadbeef")] {
        let lease = SweepLeaseId::from_seed_or_random(seed);
        assert_eq!(lease.as_hex8().len(), 8);
        assert!(!lease.gym_job_slot_prefix(0).contains('_'));
        assert!(!lease.flight_slot_prefix().contains('_'));
        assert_eq!(
            lease.gym_job_root_slot(3),
            format!("{}_root", lease.gym_job_slot_prefix(3))
        );
    }

    // 6. `[P1-4 · M-1 & R-6]`: Verify `< 30`-task (`1..=29`) manifests in `load_gym_manifest_json`
    //    AND verify `--tmpfs /solution:ro,size=64k` + `--tmpfs /logs:ro,size=64k` across all 3 launch sites:
    let canary_tasks = imported_113
        .select_tasks(&GymSuiteFilter::Canary5)
        .expect("Canary5");
    assert_eq!(canary_tasks.len(), 5);

    // 6a. 5-task pure `Dev-30` manifest with `FROZEN_DEEPSWE_DEV30_SHA256` passes:
    let canary_dev_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: canary_tasks.clone(),
    };
    let canary_dev_path = tmp.path().join("canary5_dev.json");
    std::fs::write(
        &canary_dev_path,
        serde_json::to_string(&canary_dev_manifest).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_gym_manifest_json(&canary_dev_path)
            .expect("pure Dev-30 <30 subset with FROZEN header must load")
            .tasks
            .len(),
        5
    );

    // 6b. [witness M-1]: 5-task manifest sneaking a `Blind-83` task under `FROZEN_DEEPSWE_DEV30_SHA256` MUST fail closed!
    let blind_task_for_sub30 = imported_113
        .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
        .expect("blind83")[0]
        .clone();
    let blind_task_sub30_id = blind_task_for_sub30.task_id.clone();
    let mut snuck_tasks = canary_tasks.clone();
    snuck_tasks[4] = blind_task_for_sub30;
    let snuck_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: snuck_tasks.clone(),
    };
    let snuck_path = tmp.path().join("snuck_blind_sub30.json");
    std::fs::write(&snuck_path, serde_json::to_string(&snuck_manifest).unwrap()).unwrap();
    assert!(
        matches!(
            load_gym_manifest_json(&snuck_path),
            Err(GymManifestError::Dev30SplitDigestMismatch { .. })
        ),
        "<30 task manifest sneaking a Blind-83 task under FROZEN_DEEPSWE_DEV30_SHA256 must be rejected"
    );

    // 6c. [control M-1]: `< 30` manifest stamped with exact SHA-256 computed over `manifest.tasks` loads cleanly
    //     (while `select_tasks_with_vault_guard(..., false)` still seals `Blind-83`):
    let exact_ids: Vec<String> = snuck_tasks.iter().map(|t| t.task_id.clone()).collect();
    let exact_sub30_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: compute_dev_split_sha256(&exact_ids),
        tasks: snuck_tasks,
    };
    let exact_sub30_path = tmp.path().join("exact_sub30.json");
    std::fs::write(
        &exact_sub30_path,
        serde_json::to_string(&exact_sub30_manifest).unwrap(),
    )
    .unwrap();
    let loaded_sub30 = load_gym_manifest_json(&exact_sub30_path)
        .expect("<30 manifest with exact tasks SHA-256 must load");
    assert!(matches!(
        loaded_sub30.select_tasks_with_vault_guard(
            &GymSuiteFilter::SingleTask(blind_task_sub30_id),
            false
        ),
        Err(GymManifestError::BlindVaultSealed { .. })
    ));

    // 6d. [witness M-1]: `< 30` manifest containing a non-DeepSWE-113 `task_id` fails closed even with matching `split_sha256`:
    let mut rogue_task = canary_tasks[0].clone();
    rogue_task.task_id = "rogue-not-in-deepswe-113".to_string();
    let rogue_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: compute_dev_split_sha256(std::slice::from_ref(&rogue_task.task_id)),
        tasks: vec![rogue_task],
    };
    let rogue_path = tmp.path().join("rogue_1task.json");
    std::fs::write(&rogue_path, serde_json::to_string(&rogue_manifest).unwrap()).unwrap();
    assert!(matches!(
        load_gym_manifest_json(&rogue_path),
        Err(GymManifestError::InvalidTaskContract { .. })
    ));

    // 6e. [witness R-6]: All 3 agent container launch sites mount `/tests:ro`, `/solution:ro`, and `/logs:ro`:
    let lab_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for rel in [
        "gym_cmd/mod.rs",
        "lab_cli/flight_cli.rs",
        "flight_cmd/actions.rs",
    ] {
        let src_txt = std::fs::read_to_string(lab_src.join(rel)).expect("read launch source");
        for req_mount in [
            "/tests:ro,size=64k",
            "/solution:ro,size=64k",
            "/logs:ro,size=64k",
        ] {
            assert!(
                src_txt.contains(req_mount),
                "{rel} must mount `--tmpfs {req_mount}` on agent container launch"
            );
        }
    }
}
