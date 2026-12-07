//! Offline `< 2s` `proptest` & contract suite for `portia-lab gym` (`ADR-04`):
//! - `parse_verifier_reward_strict` (`reward.txt = -1` crash sentinel, `0`-byte `reward.json`,
//!   `apply_failed`, fractional vs. binary rewards) & `extract_ctrf_failed_tests`,
//! - `DeepSweTaskManifest` offline import, `frozen_deepswe_dev30_sha256()`, `resolve_deepswe_task_tests_dir`
//!   (`<root>` vs `<root>/tasks`), recursive `compute_tests_dir_sha16`, and Episode-0 preflight
//!   failing closed before worker spawn,
//! - CLI `portia-lab gym` defaults (`--effort xhigh`, `--max-turns 200`, `--agent-timeout-secs`,
//!   `--deepswe-tasks-dir`, `--tokenizer-json`) & fail-closed `TokenizerHarness` loading,
//! - `GymEpisodeFinalizer` dirty-`HEAD` reset to `base_git_rev`, `2 MiB` binary exclusion,
//!   unmerged child isolation at timeout, and post-snapshot `vcs_replay.jj.tar.gz`.

use clap::Parser;
use portia_core::exo::ExoChannel;
use portia_core::TmlReasoningEffort;
use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    ActorId, CommitRequest, ExoEpistemicState, ExoRoleStance, NonEmptyVec, TurnId, WorkspaceLease,
    WorktreePosture,
};
use portia_lab::{build_gym_run_config_from_cli, LabCli};
use portia_exo_lab::{
    build_gym_forensic_packet, cleanup_episode_kv_slots,
    compute_dev_split_sha256, compute_tests_dir_sha16, episodes_jsonl_path_for_out_json,
    execute_fault_isolated_gym_tasks, extract_ctrf_failed_tests, import_deepswe_manifest,
    is_turn_kv_slot_live_for_mining, load_gym_manifest_json, load_resumable_completed_episodes,
    parse_verifier_reward_strict, preflight_gym_containers, reset_local_git_workspace_to_base_rev,
    resolve_and_verify_exo_static_bins_dir_with_env, resolve_deepswe_task_tests_dir,
    resolve_plain_bpe_encoder, restore_jj_replay_archive, run_gym_command,
    stage_static_exo_bins_dir, verify_exo_static_bins_dir, verify_static_elf_binary,
    DeepSweTaskManifest, DeepSweTaskSpec, FinalizedPatchReceipt, GymEpisodeFinalizer,
    GymEpisodeLedgerRecord, GymError, GymManifestError, GymRunConfig, GymSuiteFilter,
    GymSweepReport, GymVerifierError, GymVerifierReceipt, GymVerifierVerdict, canary_5_task_ids, DEEPSWE_MANIFEST_SCHEMA_VERSION, DEFAULT_GYM_MAX_TURNS,
    frozen_deepswe_dev30_sha256, REQUIRED_EXO_STATIC_BINS,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

fn write_synthetic_deepswe_tree(
    root: &Path,
    agent_network_mode: &str,
    workdir_override: Option<&str>,
) {
    let dev = portia_exo_lab::canonical_deepswe_113_vault().dev_task_ids;
    let splits = serde_json::json!({
        "benchmark": "deepswe-v1.1",
        "seed": 42,
        "dev_task_ids": dev,
    });
    std::fs::write(
        root.join("splits.json"),
        serde_json::to_string_pretty(&splits).expect("splits json"),
    )
    .expect("write splits.json");

    let tasks_dir = root.join("tasks");
    for (idx, task_id) in dev.iter().enumerate() {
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
fn persisted_gym_cartridge_reads_legacy_forms_and_preserves_explicit_sentinel_files() {
    use portia_core::CartridgeRequestSpec;

    let mut config = serde_json::to_value(GymRunConfig::default()).unwrap();
    for (wire, expected) in [
        (serde_json::Value::Null, CartridgeRequestSpec::AutoDefaultForModel),
        (serde_json::json!("none"), CartridgeRequestSpec::UnpatchedBase),
        (serde_json::json!("old.json"), CartridgeRequestSpec::ExplicitFile("old.json".into())),
        (serde_json::json!({"kind":"explicit_file","path":"stock"}), CartridgeRequestSpec::ExplicitFile("stock".into())),
    ] {
        config["cartridge"] = wire;
        let parsed: GymRunConfig = serde_json::from_value(config.clone()).unwrap();
        assert_eq!(parsed.cartridge, expected);
        let encoded = serde_json::to_value(parsed).unwrap();
        assert_eq!(encoded["cartridge"], serde_json::to_value(expected).unwrap());
    }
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
    let ids_vec: Vec<String> = portia_exo_lab::canonical_deepswe_113_vault().dev_task_ids;
    assert_eq!(compute_dev_split_sha256(&ids_vec), frozen_deepswe_dev30_sha256());
    assert_eq!(frozen_deepswe_dev30_sha256(), "02bbdc756141b29f1f2e86cbd8aa86b8e67bdda47f258c28f7a63e6b25641497");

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
    assert_eq!(reloaded.split_sha256, frozen_deepswe_dev30_sha256());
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
    assert_eq!(canary_ids, canary_5_task_ids());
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

fn checkpoint_packet(
    root: &Path,
    tid: &str,
    passed: bool,
) -> portia_exo_lab::GymEpisodeForensicPacket {
    build_gym_forensic_packet(
        tid,
        2,
        ExoEpistemicState::default(),
        FinalizedPatchReceipt {
            task_id: tid.to_string(),
            container_id: format!("cid-{tid}"),
            patch_path: root.join(format!("{tid}.patch")),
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
}

#[test]
fn ledger_rejects_conflicting_identities_and_preserves_legacy_attempts() {
    let tmp = tempfile::tempdir().unwrap();
    let ledger = tmp.path().join("episodes.jsonl");
    let original = serde_json::json!({
        "status": "completed", "task_id": "task-1", "episode": checkpoint_packet(tmp.path(), "task-1", true)
    });
    for alias in ["attempt_id", "episode_id", "run_id"] {
        let mut legacy = original.clone();
        legacy[alias] = "first-attempt".into();
        std::fs::write(&ledger, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let loaded = load_resumable_completed_episodes(&ledger).unwrap();
        assert_eq!(
            loaded["task-1"].episode_id.as_deref(),
            Some("first-attempt")
        );

        for inner_alias in ["episode_id", "attempt_id", "run_id"] {
            let mut conflict = legacy.clone();
            conflict["episode"][inner_alias] = "different-attempt".into();
            std::fs::write(&ledger, serde_json::to_vec(&conflict).unwrap()).unwrap();
            assert!(
                load_resumable_completed_episodes(&ledger).is_err(),
                "{alias} vs {inner_alias}"
            );
        }
    }

    let mut agreeing = original.clone();
    agreeing["episode"]["episode_id"] = "first-attempt".into();
    agreeing["episode"]["attempt_id"] = "first-attempt".into();
    agreeing["run_id"] = "first-attempt".into();
    agreeing["attempt_id"] = "first-attempt".into();
    std::fs::write(&ledger, serde_json::to_vec(&agreeing).unwrap()).unwrap();
    assert_eq!(
        load_resumable_completed_episodes(&ledger).unwrap()["task-1"]
            .episode_id
            .as_deref(),
        Some("first-attempt")
    );

    let other = serde_json::json!({
        "status": "completed", "task_id": "task-2", "run_id": "first-attempt",
        "episode": checkpoint_packet(tmp.path(), "task-2", true)
    });
    std::fs::write(&ledger, format!("{agreeing}\n{other}\n")).unwrap();
    let loaded = load_resumable_completed_episodes(&ledger).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded["task-2"].episode_id, loaded["task-1"].episode_id);

    for receipt in ["patch_receipt", "verifier_receipt"] {
        let mut conflict = original.clone();
        conflict["episode"][receipt]["task_id"] = "other-task".into();
        std::fs::write(&ledger, conflict.to_string()).unwrap();
        assert!(load_resumable_completed_episodes(&ledger).is_err(), "{receipt}");
    }

    let mut conflicting_task = original.clone();
    conflicting_task["task_id"] = "other-task".into();
    let mut conflicting_outer = original.clone();
    conflicting_outer["attempt_id"] = "first".into();
    conflicting_outer["episode_id"] = "second".into();
    let mut conflicting_inner = original;
    conflicting_inner["episode"]["episode_id"] = "first".into();
    conflicting_inner["episode"]["run_id"] = "second".into();
    for row in [conflicting_task, conflicting_outer, conflicting_inner] {
        std::fs::write(&ledger, serde_json::to_vec(&row).unwrap()).unwrap();
        assert!(load_resumable_completed_episodes(&ledger).is_err());
    }
}

#[test]
fn single_task_gym_resume_validates_identity_before_skipping_a_completed_episode() {
    let tmp = tempfile::tempdir().unwrap();
    let tid = canary_5_task_ids()[0];
    let manifest_path = tmp.path().join("manifest.json");
    let manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_owned(),
        split_sha256: frozen_deepswe_dev30_sha256().to_owned(),
        tasks: vec![DeepSweTaskSpec {
            task_id: tid.to_owned(),
            task_image: "task:fixture".into(),
            verifier_image: None,
            workdir: "/app".into(),
            base_git_rev: None,
            instruction_markdown: "Fix the issue.".into(),
            agent_timeout_secs: 60,
            verifier_timeout_secs: 60,
            cpus: 1,
            memory_mb: 512,
        }],
    };
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let report_path = tmp.path().join("report.json");
    let checkpoint = tmp.path().join("inkling-checkpoint");
    std::fs::create_dir(&checkpoint).unwrap();
    let tokenizer = checkpoint.join("tokenizer.json");
    std::fs::write(&tokenizer, b"{}").unwrap();
    let cfg = GymRunConfig {
        manifest_json: Some(manifest_path.clone()),
        suite: GymSuiteFilter::SingleTask(tid.to_owned()),
        model: checkpoint.to_str().unwrap().to_owned(),
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        out_json: Some(report_path.clone()),
        resume: true,
        ..GymRunConfig::default()
    };
    let row = GymEpisodeLedgerRecord::Completed {
        task_id: tid.to_owned(),
        episode: Box::new(checkpoint_packet(tmp.path(), tid, true)),
    };
    let ledger = episodes_jsonl_path_for_out_json(&report_path);
    let ledger_bytes = serde_json::to_vec(&row).unwrap();
    std::fs::write(&ledger, &ledger_bytes).unwrap();
    let binding_path = tmp.path().join("report.json.run_binding.json");
    assert!(run_gym_command(&cfg).is_err());
    let fresh = GymRunConfig {
        resume: false,
        ..cfg.clone()
    };
    assert!(run_gym_command(&fresh).is_err());
    assert_eq!(std::fs::read(&ledger).unwrap(), ledger_bytes);
    assert!(!binding_path.exists());
    assert!(!report_path.exists());

    assert!(portia_exo_lab::PatchEvalArmBinding::from_config(&cfg, Some("")).is_err());
    let binding = portia_exo_lab::PatchEvalArmBinding::from_config(&cfg, None).unwrap();
    assert!(serde_json::to_value(&binding).unwrap().get("arm_name").is_none());
    assert!(binding.tokenizer_sha256.is_some());
    let binding_bytes = serde_json::to_vec(&binding).unwrap();
    std::fs::write(&binding_path, &binding_bytes).unwrap();
    let report =
        run_gym_command(&cfg).expect("matching settings reuse the completed task without a worker");
    assert_eq!(report.passed_tasks, 1);
    assert_eq!(report.episodes[0].task_id, tid);
    let original_report = std::fs::read(&report_path).unwrap();
    let original_binding = std::fs::read(&binding_path).unwrap();
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .open(tmp.path().join("report.json.run.lock"))
        .unwrap();
    lock.try_lock().unwrap();
    assert!(run_gym_command(&cfg).is_err(), "concurrent writer");
    drop(lock);

    std::fs::write(&tokenizer, b"{}\n").unwrap();
    assert!(run_gym_command(&cfg).is_err(), "changed model-local tokenizer");
    assert_eq!(std::fs::read(&binding_path).unwrap(), original_binding);
    std::fs::rename(&tokenizer, checkpoint.join("uncached.json")).unwrap();
    assert_eq!(
        run_gym_command(&cfg).unwrap().passed_tasks, 1,
        "offline completed result"
    );
    assert_eq!(std::fs::read(&binding_path).unwrap(), original_binding);
    std::fs::write(&tokenizer, b"{}").unwrap();
    let changed = [
        GymRunConfig {
            wire_profile: portia_core::exo::ExoWireProfile::NativeSympathetic,
            ..cfg.clone()
        },
        GymRunConfig {
            sampling: portia_core::ExoSamplingParams { temperature: 0.3, ..cfg.sampling.clone() },
            ..cfg.clone()
        },
        GymRunConfig {
            thinking_budget_policy: portia_core::ThinkingBudgetPolicy::AbortOnBudget,
            ..cfg.clone()
        },
        GymRunConfig {
            seed: cfg.seed + 1,
            resume: false,
            ..cfg.clone()
        },
        GymRunConfig {
            seed: cfg.seed + 1,
            ..cfg.clone()
        },
        GymRunConfig {
            effort: TmlReasoningEffort::MEDIUM,
            ..cfg.clone()
        },
        GymRunConfig {
            max_turns: cfg.max_turns + 1,
            ..cfg.clone()
        },
        GymRunConfig {
            agent_timeout_secs_override: Some(300),
            ..cfg.clone()
        },
        GymRunConfig {
            model: "different-checkpoint".into(),
            ..cfg.clone()
        },
    ];
    for candidate in changed {
        assert!(run_gym_command(&candidate).is_err());
        assert_eq!(std::fs::read(&binding_path).unwrap(), original_binding);
        assert_eq!(std::fs::read(&report_path).unwrap(), original_report);
    }
    for budget in [
        "max_orient_thinking_tokens",
        "max_plan_gear_tokens",
        "max_tool_payload_tokens",
        "soft_fold_context_tokens",
        "hard_fold_context_tokens",
        "catastrophe_max_turns",
        "doorway_charter_max_tokens",
    ] {
        let mut historical: serde_json::Value = serde_json::from_slice(&original_binding).unwrap();
        historical[budget] = (historical[budget].as_u64().unwrap() + 1).into();
        let historical_bytes = serde_json::to_vec(&historical).unwrap();
        std::fs::write(&binding_path, &historical_bytes).unwrap();
        assert!(run_gym_command(&cfg).is_err(), "{budget}");
        assert_eq!(std::fs::read(&binding_path).unwrap(), historical_bytes);
        assert_eq!(std::fs::read(&report_path).unwrap(), original_report);
    }
    std::fs::write(&binding_path, &original_binding).unwrap();
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    assert!(run_gym_command(&cfg).is_err(), "changed manifest digest");
    assert_eq!(std::fs::read(ledger).unwrap(), ledger_bytes);
    assert_eq!(std::fs::read(binding_path).unwrap(), original_binding);
    assert_eq!(std::fs::read(report_path).unwrap(), original_report);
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
    let mk_packet = move |tid: &str, passed: bool| checkpoint_packet(&tmp_root, tid, passed);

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
        CartridgeBank, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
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
            _c: NormalizedWireChunk,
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
            _sampling: Option<portia_runtime::ThinkingSampling>,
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
        thinking_budget_forced: false,
        turn_origin: Default::default(),
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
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
        anchor_telemetry: None,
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
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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
async fn finalizer_exports_only_root_changes_against_base_and_skips_binary_files()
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
        "<<<<<<< Side #1\npub fn bad() {}\n=======\npub fn other() {}\n>>>>>>> Side #2\n",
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
    std::fs::write(
        child_repo.join("test_parse.py"),
        "import unittest\nfrom pathlib import Path\nclass ParseTest(unittest.TestCase):\n    def test_parse(self):\n        self.assertIn('raw.trim().parse()', Path('src/lib.rs').read_text())\n",
    ).unwrap();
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
            verify_cmd: NonEmptyVec::from_head_tail("python3".to_string(), ["-m", "unittest", "test_parse"].map(String::from)),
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
        .expect("finalize untouched root");
    assert_eq!(receipt_c.patch_bytes, 0);
    assert!(std::fs::read(&patch_c).expect("read root patch").is_empty());

    // ── Case (d): Post-verifier `--mine-siblings` subagent `kv_slot` guard ──
    let mk_turn = |actor_id: ActorId, channel: ExoChannel| ActorTurnStreamRecord {
        thinking_budget_forced: false,
        turn_origin: Default::default(),
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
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
        anchor_telemetry: None,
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
    use portia_exo_lab::{
        canonical_deepswe_113_vault, extract_repo_slug, run_separate_verifier_container_with_tasks_dir,
        SweepLeaseId, all_deepswe_113_task_ids,
    };

    // 1. `M-1`: `frozen_deepswe_dev30_sha256()` match `canonical_deepswe_113_vault()` 30/30 (`0` repo leak):
    let vault = canonical_deepswe_113_vault();
    assert!(vault.has_zero_repo_leakage());
    assert_eq!(vault.dev_task_ids.len(), 30);
    assert_eq!(vault.blind_vault_task_ids.len(), 83);
    assert_eq!(
        compute_dev_split_sha256(&vault.dev_task_ids),
        frozen_deepswe_dev30_sha256()
    );
    for tid in all_deepswe_113_task_ids() {
        assert_eq!(
            extract_repo_slug(tid),
            portia_core::RepoSlug::infer_from_task_id(tid).as_str()
        );
    }

    // 2. Full 113-task directory import & forged 30-task manifest rejection (`M-1`):
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_113_dir = tmp.path().join("deepswe_113");
    std::fs::create_dir_all(&full_113_dir).unwrap();
    for tid in all_deepswe_113_task_ids() {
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
    let imported_sealed =
        import_deepswe_manifest(&full_113_dir, None).expect("sealed default import from 113 dir");
    assert_eq!(
        imported_sealed.tasks.len(),
        30,
        "default sealed import must skip all 83 Blind-83 tasks"
    );
    assert!(imported_sealed
        .tasks
        .iter()
        .all(|t| vault.dev_task_ids.contains(&t.task_id)));

    let imported_113 = portia_exo_lab::gym_cmd::manifest::import_deepswe_manifest_with_vault_guard(
        &full_113_dir,
        None,
        true,
    )
    .expect("explicit unsealed import full 113 directory");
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

    // Forged 30-task manifest keeping `split_sha256 = frozen_deepswe_dev30_sha256()` while swapping 1 task for a Blind-83 task:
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
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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
        .contains("cargo build --release --target x86_64-unknown-linux-musl -p portia-sandbox --bin portia-exo-guest"));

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

    // 6a. 5-task pure `Dev-30` manifest with `frozen_deepswe_dev30_sha256()` passes:
    let canary_dev_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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

    // 6b. [witness M-1]: 5-task manifest sneaking a `Blind-83` task under `frozen_deepswe_dev30_sha256()` MUST fail closed!
    let blind_task_for_sub30 = imported_113
        .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
        .expect("blind83")[0]
        .clone();
    let blind_task_sub30_id = blind_task_for_sub30.task_id.clone();
    let mut snuck_tasks = canary_tasks.clone();
    snuck_tasks[4] = blind_task_for_sub30;
    let snuck_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
        tasks: snuck_tasks.clone(),
    };
    let snuck_path = tmp.path().join("snuck_blind_sub30.json");
    std::fs::write(&snuck_path, serde_json::to_string(&snuck_manifest).unwrap()).unwrap();
    assert!(
        matches!(
            load_gym_manifest_json(&snuck_path),
            Err(GymManifestError::Dev30SplitDigestMismatch { .. })
        ),
        "<30 task manifest sneaking a Blind-83 task under frozen_deepswe_dev30_sha256() must be rejected"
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
        "gym_cmd/execution/task.rs",
        "lab_cli/flight_cli.rs",
        "flight_cmd/actions/fork.rs",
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

#[test]
fn b9_bullet1_import_seals_blind83_before_opening_files_and_enforces_named_suite_completeness() {
    use portia_exo_lab::gym_cmd::manifest::import_deepswe_manifest_with_vault_guard;
    use portia_exo_lab::lab_cli::gym_cli::extract_attempt_id_from_error_text;
    use portia_exo_lab::{
        all_deepswe_113_task_ids, assemble_gym_sweep_report, canonical_deepswe_113_vault,
        execute_gym_command_mode, GymCommandMode,
    };

    let vault = canonical_deepswe_113_vault();
    let tmp = tempfile::tempdir().expect("tempdir");
    let checkout_dir = tmp.path().join("deepswe_sealed_tripwire");
    std::fs::create_dir_all(&checkout_dir).expect("mkdir checkout");

    // Populate explicit `splits.json` listing BOTH `dev_task_ids` AND `blind_vault_task_ids`:
    let splits = serde_json::json!({
        "dev_task_ids": vault.dev_task_ids,
        "blind_vault_task_ids": vault.blind_vault_task_ids,
    });
    std::fs::write(
        checkout_dir.join("splits.json"),
        serde_json::to_string_pretty(&splits).expect("splits json"),
    )
    .expect("write splits.json");

    for tid in &vault.dev_task_ids {
        let tdir = checkout_dir.join("tasks").join(tid);
        std::fs::create_dir_all(tdir.join("tests")).expect("mkdir dev tests");
        std::fs::write(
            tdir.join("task.toml"),
            format!(
                "[metadata]\ntask_id = \"{tid}\"\n[agent]\nnetwork_mode = \"no-network\"\n[environment]\ndocker_image = \"img:{tid}:v1\"\nworkdir = \"/app\"\n"
            ),
        )
        .expect("write dev task.toml");
        std::fs::write(tdir.join("instruction.md"), format!("Dev prompt {tid}.\n"))
            .expect("write dev instruction");
        std::fs::write(tdir.join("tests/test.sh"), "#!/bin/bash\nexit 0\n")
            .expect("write dev test.sh");
    }

    // Plant tripwire `Blind-83` directories WITHOUT `instruction.md` or `tests/test.sh` (and mode 0000 on a sample prompt):
    for (idx, bid) in vault.blind_vault_task_ids.iter().enumerate() {
        let bdir = checkout_dir.join("tasks").join(bid);
        std::fs::create_dir_all(&bdir).expect("mkdir blind dir");
        // Corrupt TOML + missing instruction.md/test.sh so ANY attempt to open/parse/hash fails!
        std::fs::write(bdir.join("task.toml"), "<<<SEALED_TRIPWIRE_DO_NOT_OPEN>>>")
            .expect("write tripwire toml");
        if idx == 0 {
            let secret_prompt = bdir.join("instruction.md");
            std::fs::write(&secret_prompt, "SEALED_BLIND_SECRET_PROMPT").expect("write secret");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&secret_prompt, std::fs::Permissions::from_mode(0o000));
            }
        }
    }

    // 1. [witness B9.1]: Routine `Dev-30` / `Canary-5` import (`!unseal_blind_83`) NEVER opens/reads/hashes
    //    any `Blind-83` file and writes ONLY the 30 `Dev-30` tasks into `manifest_out`:
    let routine_manifest_out = tmp.path().join("routine_dev30_manifest.json");
    let routine_report_out = tmp.path().join("routine_report.json");
    execute_gym_command_mode(GymCommandMode::ImportDeepSwe {
        import_from_deepswe: checkout_dir.clone(),
        deepswe_split_json: None,
        manifest_out: Some(routine_manifest_out.clone()),
        suite: GymSuiteFilter::Dev30,
        unseal_blind_83: false,
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        out_json: Some(routine_report_out),
    })
    .expect("routine Dev-30 import must succeed without touching Blind-83 tripwire files");

    let exported_raw = std::fs::read_to_string(&routine_manifest_out).expect("read exported manifest");
    assert!(
        !exported_raw.contains("SEALED_BLIND_SECRET_PROMPT"),
        "sealed Blind-83 prompt leaked into exported manifest!"
    );
    let exported_manifest = load_gym_manifest_json(&routine_manifest_out).expect("load exported");
    assert_eq!(exported_manifest.tasks.len(), 30);
    for bid in &vault.blind_vault_task_ids {
        assert!(!exported_raw.contains(bid), "Blind-83 task_id {bid} leaked into routine manifest");
    }

    // Restore permissions on tripwire before tempdir drop:
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let first_secret = checkout_dir
            .join("tasks")
            .join(&vault.blind_vault_task_ids[0])
            .join("instruction.md");
        let _ = std::fs::set_permissions(&first_secret, std::fs::Permissions::from_mode(0o644));
    }

    // 2. [witness B9.1]: Requesting `--suite blind83` or `--suite <blind_task_id>` during `--import-from-deepswe`
    //    without `--unseal-blind-83` fails closed BEFORE opening files or writing `manifest_out`:
    let blocked_manifest_out = tmp.path().join("must_never_be_written.json");
    let blocked_err = execute_gym_command_mode(GymCommandMode::ImportDeepSwe {
        import_from_deepswe: checkout_dir.clone(),
        deepswe_split_json: None,
        manifest_out: Some(blocked_manifest_out.clone()),
        suite: GymSuiteFilter::Blind83,
        unseal_blind_83: false,
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        out_json: None,
    })
    .expect_err("sealed --suite blind83 import must fail closed");
    assert!(blocked_err.to_string().contains("Blind-83 holdout vault is sealed"));
    assert!(
        !blocked_manifest_out.exists(),
        "manifest_out must NOT be written when --suite blind83 is sealed"
    );

    let blocked_single_err = execute_gym_command_mode(GymCommandMode::ImportDeepSwe {
        import_from_deepswe: checkout_dir.clone(),
        deepswe_split_json: None,
        manifest_out: Some(blocked_manifest_out.clone()),
        suite: GymSuiteFilter::SingleTask(vault.blind_vault_task_ids[0].clone()),
        unseal_blind_83: false,
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        out_json: None,
    })
    .expect_err("sealed SingleTask(blind) import must fail closed");
    assert!(blocked_single_err.to_string().contains("Blind-83 holdout vault is sealed"));
    assert!(!blocked_manifest_out.exists());

    // Conversely, if `--unseal-blind-83` IS passed against the tripwire directory, it now reaches the tripwire TOML:
    assert!(import_deepswe_manifest_with_vault_guard(&checkout_dir, None, true).is_err());

    // 3. [witness & control B9.1]: Named suite completeness (`Dev-30` requires 30, `Canary-5` requires 5):
    let canary_5_specs = exported_manifest
        .select_tasks(&GymSuiteFilter::Canary5)
        .expect("Canary-5 on 30-task manifest");
    assert_eq!(canary_5_specs.len(), 5);

    let one_task_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
        tasks: vec![canary_5_specs[0].clone()],
    };
    // [control]: Explicit single-task selection on a 1-task manifest is valid:
    assert_eq!(
        one_task_manifest
            .select_tasks(&GymSuiteFilter::SingleTask(canary_5_specs[0].task_id.clone()))
            .expect("SingleTask on 1-task manifest")
            .len(),
        1
    );
    // [witness]: Presenting a 1-task shard under full `Dev-30`, `Canary-5`, or `LeaveRepoOutFold` MUST fail closed!
    assert!(matches!(
        one_task_manifest.select_tasks(&GymSuiteFilter::Dev30),
        Err(GymManifestError::InvalidTaskContract { ref detail, .. }) if detail.contains("requires all 30")
    ));
    assert!(matches!(
        one_task_manifest.select_tasks(&GymSuiteFilter::Canary5),
        Err(GymManifestError::InvalidTaskContract { ref detail, .. }) if detail.contains("requires all 5")
    ));

    // 5-task `Canary-5` manifest succeeds on `Canary5` (5/5) and rejects `Dev30` (5/30):
    let five_task_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
        tasks: canary_5_specs,
    };
    assert_eq!(
        five_task_manifest
            .select_tasks(&GymSuiteFilter::Canary5)
            .expect("Canary5 on 5/5 Canary-5 manifest")
            .len(),
        5
    );
    assert!(matches!(
        five_task_manifest.select_tasks(&GymSuiteFilter::Dev30),
        Err(GymManifestError::InvalidTaskContract { ref detail, .. }) if detail.contains("5/30")
    ));

    // Partial `Blind-83` manifest (`1/83`) under `--suite blind83 --unseal-blind-83` MUST also fail closed:
    let one_blind_spec = DeepSweTaskSpec {
        task_id: vault.blind_vault_task_ids[0].clone(),
        task_image: "img:blind:v1".to_string(),
        verifier_image: None,
        workdir: "/app".to_string(),
        base_git_rev: None,
        instruction_markdown: "Prompt.".to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 1,
        memory_mb: 512,
    };
    let partial_blind_manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: compute_dev_split_sha256(std::slice::from_ref(&one_blind_spec.task_id)),
        tasks: vec![one_blind_spec],
    };
    assert!(matches!(
        partial_blind_manifest.select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true),
        Err(GymManifestError::InvalidTaskContract { ref detail, .. }) if detail.contains("requires all 83")
    ));

    // Mid-sweep `assemble_gym_sweep_report` (1 completed of 30) retains full 30-task denominator:
    let mut one_done = BTreeMap::new();
    let sample_tid = vault.dev_task_ids[0].clone();
    one_done.insert(
        sample_tid.clone(),
        build_gym_forensic_packet(
            sample_tid.clone(),
            1,
            ExoEpistemicState::default(),
            FinalizedPatchReceipt {
                task_id: sample_tid,
                container_id: "c".to_string(),
                patch_path: tmp.path().join("p.patch"),
                patch_bytes: 1,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: None,
                jj_replay_archive_warning: None,
            },
            Some(GymVerifierReceipt {
                task_id: vault.dev_task_ids[0].clone(),
                verdict: GymVerifierVerdict::Passed,
                reward: 1.0,
                exit_code: Some(0),
                duration_ms: 5,
                verifier_stdout_tail: String::new(),
                verifier_stderr_tail: String::new(),
            }),
            None,
        ),
    );
    let mid_rep = assemble_gym_sweep_report(
        "thinkingmachines/Inkling-2-Mini",
        &GymSuiteFilter::Dev30,
        &vault.dev_task_ids,
        &one_done,
        &BTreeMap::new(),
    );
    assert_eq!(mid_rep.total_tasks, 30);
    assert_eq!(mid_rep.passed_tasks, 1);
    assert!((mid_rep.pass_rate - (1.0 / 30.0)).abs() < 1e-12);
    assert_eq!(all_deepswe_113_task_ids().len(), 113);

    // Quick sanity check on `extract_attempt_id_from_error_text`:
    let sample_uuid = "550e8400-e29b-41d4-a716-446655440000";
    assert_eq!(
        extract_attempt_id_from_error_text(
            "bandit-incremental-cache-control",
            &format!("staging error at /tmp/.episodes_staging/bandit-incremental-cache-control-{sample_uuid}: EEXIST")
        )
        .as_deref(),
        Some("bandit-incremental-cache-control-550e8400-e29b-41d4-a716-446655440000")
    );
    assert_eq!(
        extract_attempt_id_from_error_text(
            "bandit-incremental-cache-control",
            "attempt_id=bandit-incremental-cache-control-123e4567-e89b-12d3-a456-426614174000: verifier timed out"
        )
        .as_deref(),
        Some("bandit-incremental-cache-control-123e4567-e89b-12d3-a456-426614174000")
    );
    assert!(extract_attempt_id_from_error_text("task-2", "daemon unreachable before launch").is_none());
}

#[tokio::test]
async fn b9_bullet4_and_b12_verifier_digest_base_image_tag_missing_patch_and_ledger_attempt_uuid_hold()
{
    use anyhow::anyhow;
    use portia_exo_lab::gym_cmd::manifest::{
        format_cached_verifier_image_tag, parse_synthesized_verifier_image_digests,
    };
    use portia_exo_lab::gym_cmd::verifier::verifier_image_cache_tag_for_tests_dir;
    use portia_exo_lab::run_separate_verifier_container_with_tasks_dir;

    let tmp = tempfile::tempdir().expect("tempdir");
    let tid = "bandit-incremental-cache-control";
    let tasks_root = tmp.path().join("deepswe_tasks");
    let tests_dir = tasks_root.join("tasks").join(tid).join("tests");
    std::fs::create_dir_all(&tests_dir).expect("mkdir tests");
    std::fs::write(tests_dir.join("test.sh"), "#!/bin/bash\nexit 0\n").expect("write test.sh");
    std::fs::write(tests_dir.join("grader.py"), "EXPECTED = 1\n").expect("write grader.py");

    // 1. [B9.4]: Base-image identity is bound into the synthesized verifier image cache tag:
    let sha_v1 = compute_tests_dir_sha16(&tests_dir).expect("sha v1");
    let tag_img_a =
        verifier_image_cache_tag_for_tests_dir(tid, "public.ecr.aws/deepswe/bandit:v1.0", &tests_dir)
            .expect("tag img a");
    let tag_img_b =
        verifier_image_cache_tag_for_tests_dir(tid, "public.ecr.aws/deepswe/bandit:v1.1", &tests_dir)
            .expect("tag img b");
    assert_ne!(
        tag_img_a, tag_img_b,
        "changing base_task_image MUST change the verifier image cache tag even when tests/ is identical"
    );
    assert_eq!(
        tag_img_a,
        format_cached_verifier_image_tag(tid, "public.ecr.aws/deepswe/bandit:v1.0", &sha_v1)
    );
    assert!(tag_img_a.len() <= 128 && tag_img_b.len() <= 128);
    let (parsed_tests_sha, parsed_base_sha) =
        parse_synthesized_verifier_image_digests(tid, &tag_img_a).expect("parse synthesized tag");
    assert_eq!(parsed_tests_sha, sha_v1);
    assert!(parsed_base_sha.is_some());

    // 2. [witness B9.4]: Missing or non-file `patch_path` MUST fail closed as infrastructure error
    //    (`GymVerifierError::ContainerExec`) rather than silently substituting an empty patch!
    let task_spec = DeepSweTaskSpec {
        task_id: tid.to_string(),
        task_image: "public.ecr.aws/deepswe/bandit:v1.0".to_string(),
        verifier_image: Some(tag_img_a.clone()),
        workdir: "/app".to_string(),
        base_git_rev: Some("deadbeef".to_string()),
        instruction_markdown: "Fix cache.".to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 1,
        memory_mb: 512,
    };
    let verifier_spec = task_spec.held_out_verifier_spec();
    assert_eq!(verifier_spec.tests_dir_sha16.as_deref(), Some(sha_v1.as_str()));

    let missing_patch = tmp.path().join("nonexistent_model.patch");
    let missing_patch_err = run_separate_verifier_container_with_tasks_dir(
        &verifier_spec,
        &missing_patch,
        Some(&tasks_root),
    )
    .await
    .expect_err("non-existent patch_path must fail closed");
    assert!(
        matches!(missing_patch_err, GymVerifierError::ContainerExec { ref detail, .. } if detail.contains("refusing to substitute empty patch")),
        "unexpected error on missing patch: {missing_patch_err:?}"
    );

    let dir_as_patch = tmp.path().join("patch_is_a_dir");
    std::fs::create_dir_all(&dir_as_patch).expect("mkdir patch_is_a_dir");
    let dir_patch_err = run_separate_verifier_container_with_tasks_dir(
        &verifier_spec,
        &dir_as_patch,
        Some(&tasks_root),
    )
    .await
    .expect_err("directory patch_path must fail closed");
    assert!(
        matches!(dir_patch_err, GymVerifierError::ContainerExec { ref detail, .. } if detail.contains("not a regular file")),
        "unexpected error on dir patch: {dir_patch_err:?}"
    );

    // 3. [witness B9.4]: Mutating host `tests/` after manifest import MUST fail closed against
    //    `verifier_spec.tests_dir_sha16` in BOTH `preflight_gym_containers` AND `run_separate_verifier_container_with_tasks_dir`!
    std::fs::write(tests_dir.join("grader.py"), "EXPECTED = 999  # tampered!\n")
        .expect("mutate grader.py");
    let valid_patch = tmp.path().join("submitted.patch");
    std::fs::write(&valid_patch, b"diff --git a/x.py b/x.py\n").expect("write valid_patch");

    let preflight_tamper_err =
        preflight_gym_containers(std::slice::from_ref(&task_spec), Some(&tasks_root))
            .await
            .expect_err("preflight must reject drifted host tests/ directory");
    assert!(
        preflight_tamper_err.to_string().contains("digest mismatch"),
        "expected digest mismatch in preflight error: {preflight_tamper_err}"
    );

    let verifier_tamper_err = run_separate_verifier_container_with_tasks_dir(
        &verifier_spec,
        &valid_patch,
        Some(&tasks_root),
    )
    .await
    .expect_err("verifier must reject drifted host tests/ directory");
    assert!(
        matches!(verifier_tamper_err, GymVerifierError::ContainerExec { ref detail, .. } if detail.contains("digest mismatch")),
        "expected digest mismatch in verifier error: {verifier_tamper_err:?}"
    );

    // Also reject synthesized `verifier_image` whose base-image digest disagrees with `base_task_image`:
    let mut mismatched_base_spec = verifier_spec.clone();
    mismatched_base_spec.base_task_image = "public.ecr.aws/deepswe/bandit:v2.0-different".to_string();
    let base_mismatch_err = run_separate_verifier_container_with_tasks_dir(
        &mismatched_base_spec,
        &valid_patch,
        None,
    )
    .await
    .expect_err("verifier must reject synthesized verifier_image with mismatched base_task_image");
    assert!(base_mismatch_err.to_string().contains("base-image digest"));

    // 4. [B12]: `execute_fault_isolated_gym_tasks` preserves `attempt_id` UUID on BOTH `Completed`
    //    and `Errored` ledger rows across `<out_json>.episodes.jsonl` and `failures.jsonl`!
    let out_json = tmp.path().join("b12_report.json");
    let failures_jsonl = tmp.path().join("b12_failures.jsonl");
    let ledger_jsonl = episodes_jsonl_path_for_out_json(&out_json);

    let single_spec = vec![task_spec];
    let completed_uuid = "11111111-2222-4333-8444-555555555555";
    let errored_uuid = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
    let errored_attempt = format!("{tid}-{errored_uuid}");

    // Pass A: Task errors mid-attempt with `attempt_id` UUID -> preserved in `.episodes.jsonl` and `failures.jsonl`:
    let (_rep_err, workers_back) = execute_fault_isolated_gym_tasks(
        vec![(0usize, ())],
        vec![tid.to_string()],
        BTreeMap::new(),
        single_spec.clone(),
        "thinkingmachines/Inkling-2-Mini".to_string(),
        GymSuiteFilter::SingleTask(tid.to_string()),
        Some(out_json.clone()),
        Some(failures_jsonl.clone()),
        false,
        {
            let errored_attempt = errored_attempt.clone();
            move |_w, _slot, _t| {
                Err(anyhow!(
                    "attempt_id={errored_attempt}: verifier container timed out after 60 s"
                ))
            }
        },
    )
    .await
    .expect("fault-isolated error sweep");

    let ledger_raw_a = std::fs::read_to_string(&ledger_jsonl).expect("read ledger_a");
    let rec_a: GymEpisodeLedgerRecord = serde_json::from_str(ledger_raw_a.trim()).expect("parse rec_a");
    assert_eq!(rec_a.attempt_id(), Some(errored_attempt.as_str()));
    let fail_raw_a = std::fs::read_to_string(&failures_jsonl).expect("read failures_a");
    let fail_rec_a: GymEpisodeLedgerRecord =
        serde_json::from_str(fail_raw_a.trim()).expect("parse fail_rec_a");
    assert_eq!(fail_rec_a.attempt_id(), Some(errored_attempt.as_str()));

    // Pass B (`--resume`): Retries under a fresh `completed_attempt` UUID and preserves BOTH attempts in `.episodes.jsonl`:
    let completed_attempt = format!("{tid}-{completed_uuid}");
    let patch_for_pkt = valid_patch.clone();
    let (_rep_ok, _) = execute_fault_isolated_gym_tasks(
        workers_back,
        vec![tid.to_string()],
        BTreeMap::new(),
        single_spec,
        "thinkingmachines/Inkling-2-Mini".to_string(),
        GymSuiteFilter::SingleTask(tid.to_string()),
        Some(out_json),
        Some(failures_jsonl.clone()),
        true,
        {
            let completed_attempt = completed_attempt.clone();
            move |_w, _slot, t| {
                let mut pkt = build_gym_forensic_packet(
                    t.task_id.clone(),
                    2,
                    ExoEpistemicState::default(),
                    FinalizedPatchReceipt {
                        task_id: t.task_id.clone(),
                        container_id: "c-2".to_string(),
                        patch_path: patch_for_pkt.clone(),
                        patch_bytes: 10,
                        salvaged_via_fallback: false,
                        container_removed: true,
                        jj_replay_archive_path: None,
                        jj_replay_archive_warning: None,
                    },
                    Some(GymVerifierReceipt {
                        task_id: t.task_id,
                        verdict: GymVerifierVerdict::Failed,
                        reward: 0.0,
                        exit_code: Some(1),
                        duration_ms: 10,
                        verifier_stdout_tail: String::new(),
                        verifier_stderr_tail: String::new(),
                    }),
                    None,
                );
                pkt.episode_id = Some(completed_attempt.clone());
                Ok(pkt)
            }
        },
    )
    .await
    .expect("resumed sweep");

    let all_ledger: Vec<GymEpisodeLedgerRecord> = std::fs::read_to_string(&ledger_jsonl)
        .expect("read resumed ledger")
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse ledger line"))
        .collect();
    assert_eq!(all_ledger.len(), 2);
    assert_eq!(all_ledger[0].attempt_id(), Some(errored_attempt.as_str()));
    assert_eq!(all_ledger[1].attempt_id(), Some(completed_attempt.as_str()));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn proptest_verifier_cache_tag_binds_base_image_and_tests_sha16_without_collision(
        slug in "[a-z][a-z0-9-]{2,40}",
        img_a in "[a-z0-9./:-]{4,48}",
        img_b in "[a-z0-9./:-]{4,48}",
        sha16 in "[0-9a-f]{16}",
    ) {
        use portia_exo_lab::gym_cmd::manifest::{
            format_cached_verifier_image_tag, parse_synthesized_verifier_image_digests,
        };

        let tag_a = format_cached_verifier_image_tag(&slug, &img_a, &sha16);
        let tag_b = format_cached_verifier_image_tag(&slug, &img_b, &sha16);
        let tag_part = tag_a.strip_prefix("portia-deepswe-verifier:").expect("prefix");
        prop_assert!(tag_part.len() <= 128);
        if img_a.trim() != img_b.trim() {
            prop_assert_ne!(&tag_a, &tag_b);
        } else {
            prop_assert_eq!(&tag_a, &tag_b);
        }
        let (parsed_tests, parsed_base) =
            parse_synthesized_verifier_image_digests(&slug, &tag_a).expect("roundtrip parse");
        prop_assert_eq!(parsed_tests, sha16);
        prop_assert!(parsed_base.is_some());
    }
}
