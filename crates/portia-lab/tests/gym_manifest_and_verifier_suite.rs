//! Offline `< 2s` `proptest` & unit suite for `portia-lab gym` (`ADR-04`):
//! - `parse_verifier_reward_strict` (`reward.txt = -1` crash sentinel, `0`-byte `reward.json`,
//!   `apply_failed`, fractional vs. binary rewards),
//! - `extract_ctrf_failed_tests` (`ctrf.json` failed/skipped test extraction),
//! - `DeepSweTaskManifest` offline import, `FROZEN_DEEPSWE_DEV30_SHA256` verification, contract
//!   guards (`/app` workdir, `--network none`), and `Canary-5` / `Dev-30` selection,
//! - `#[ignore]` `canary_container_smoke` ready for live Docker verification.

use portia_core::TmlReasoningEffort;
use portia_exo::{ExoEpistemicState, WorkspaceLease};
use portia_lab::{
    compute_dev_split_sha256, ensure_cached_verifier_image, extract_ctrf_failed_tests,
    import_deepswe_manifest, load_gym_manifest_json, parse_verifier_reward_strict,
    run_gym_command, run_separate_verifier_container, DeepSweTaskSpec, FinalizedPatchReceipt,
    GymEpisodeFinalizer, GymManifestError, GymRunConfig, GymSuiteFilter, GymVerifierError,
    GymVerifierVerdict, CANARY_5_TASK_IDS, FROZEN_DEEPSWE_DEV30_SHA256,
};
use proptest::prelude::*;
use std::path::{Path, PathBuf};

const DEV_30_TASK_IDS: [&str; 30] = [
    "aiomonitor-task-snapshots-diff",
    "bandit-incremental-cache-control",
    "boa-hierarchical-evaluation-cancellation",
    "cattrs-partial-structuring-recovery",
    "claude-code-by-agents-recursive-delegation",
    "etree-xml-diff-patch",
    "expr-try-catch-errors",
    "goreleaser-retry-publish-auditing",
    "happy-dom-abort-pending-body-reads",
    "katex-multicolumn-array-spans",
    "kea-atomic-signal-selectors",
    "kgateway-consistent-hash-policy",
    "kombu-virtual-queue-dead-lettering",
    "koota-pair-relation-tracking",
    "kysely-window-grouping-helpers",
    "mashumaro-flattened-dataclass-fields",
    "meriyah-explicit-resource-declarations",
    "onedump-dump-encryption-pipeline",
    "opa-template-string-reconstruction",
    "optique-conditional-option-dependencies",
    "prometheus-typed-label-sorting",
    "psd-tools-blend-range-api",
    "skrub-duration-encoding",
    "tengo-destructuring-bindings",
    "textual-richlog-follow-state",
    "true-myth-iterable-collection-combinators",
    "valibot-recursive-schema-composition",
    "vulture-persistent-analysis-cache",
    "yaegi-go-embed-directives",
    "yjs-map-conflict-detection",
];

fn write_synthetic_deepswe_tree(root: &Path, agent_network_mode: &str, workdir_override: Option<&str>) {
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

#[test]
fn verifier_reward_strict_rejects_crash_sentinel_zero_byte_and_apply_failed() {
    // 1. `reward.txt = -1` crash sentinel MUST fail closed with `CrashSentinel` (never `Failed`).
    for neg in ["-1", "-1\n", " -1.0 ", "-2"] {
        let err = parse_verifier_reward_strict("boa-task", None, Some(neg), "pytest segfault")
            .expect_err("crash sentinel must fail closed");
        assert!(
            matches!(err, GymVerifierError::CrashSentinel { .. }),
            "expected CrashSentinel for {neg:?}, got {err:?}"
        );
    }
    // Even if a 0-byte `reward.json` coexists alongside `reward.txt = -1`, `CrashSentinel` wins.
    let err_both =
        parse_verifier_reward_strict("boa-task", Some(""), Some("-1\n"), "abort trap")
            .expect_err("crash sentinel takes precedence");
    assert!(matches!(err_both, GymVerifierError::CrashSentinel { .. }));

    // Negative reward inside `reward.json` also triggers `CrashSentinel`.
    let err_json_neg =
        parse_verifier_reward_strict("boa-task", Some(r#"{"reward": -1}"#), None, "runner crash")
            .expect_err("negative json reward");
    assert!(matches!(err_json_neg, GymVerifierError::CrashSentinel { .. }));

    // 2. `0`-byte `reward.json`, missing artifacts, or invalid JSON -> `MalformedReward`.
    for bad_json in ["", "   \n\t ", "{}", r#"{"f2p": 1.0}"#, "{not json", r#"{"reward": 1.5}"#] {
        let err = parse_verifier_reward_strict("bandit-task", Some(bad_json), None, "")
            .expect_err("malformed reward.json must fail closed");
        assert!(
            matches!(err, GymVerifierError::MalformedReward { .. }),
            "expected MalformedReward for {bad_json:?}, got {err:?}"
        );
    }
    assert!(matches!(
        parse_verifier_reward_strict("bandit-task", None, None, ""),
        Err(GymVerifierError::MalformedReward { .. })
    ));

    // 3. `apply_failed` (`1` or `true`) with `reward == 0` -> `(Failed, 0.0)`; contradictory `reward > 0` -> `MalformedReward`.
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

    // 4. Clean pass (`reward = 1`) and clean fail (`reward = 0`).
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
        effort: TmlReasoningEffort::HIGH,
        ..GymRunConfig::default()
    };

    let report = run_gym_command(&cfg).expect("offline --import-from-deepswe");
    assert_eq!(report.total_tasks, 5);

    let reloaded = load_gym_manifest_json(&manifest_out).expect("load_gym_manifest_json");
    assert_eq!(reloaded.split_sha256, FROZEN_DEEPSWE_DEV30_SHA256);
    assert_eq!(reloaded.tasks.len(), 30);
    assert!(reloaded
        .tasks
        .iter()
        .all(|t| t.workdir == "/app" && t.verifier_image.as_deref().is_some_and(|img| img.starts_with("portia-deepswe-verifier:"))));

    let canary5 = reloaded
        .select_tasks(&GymSuiteFilter::Canary5)
        .expect("select Canary5");
    let canary_ids: Vec<&str> = canary5.iter().map(|t| t.task_id.as_str()).collect();
    assert_eq!(canary_ids, CANARY_5_TASK_IDS);

    assert!(matches!(
        reloaded.select_tasks(&GymSuiteFilter::SingleTask("nonexistent-task".to_string())),
        Err(GymManifestError::EmptySuiteSelection { .. })
    ));

    // Tampered split digest -> `Dev30SplitDigestMismatch`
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

    // Non-airgapped `agent.network_mode = "bridge"` -> `InvalidTaskContract`
    let bad_net_dir = tempfile::tempdir().expect("bad_net_dir");
    write_synthetic_deepswe_tree(bad_net_dir.path(), "bridge", None);
    assert!(matches!(
        import_deepswe_manifest(bad_net_dir.path(), None),
        Err(GymManifestError::InvalidTaskContract { .. })
    ));

    // Invalid `workdir = "/workspace"` -> `InvalidTaskContract`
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
        let neg = -neg_mag;
        let neg_json = format!(r#"{{"reward": {neg}}}"#);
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

#[test]
fn forensic_packet_roundtrips_json_cleanly() {
    let pkt = portia_lab::build_gym_forensic_packet(
        "bandit-incremental-cache-control",
        7,
        ExoEpistemicState::default(),
        FinalizedPatchReceipt {
            task_id: "bandit-incremental-cache-control".to_string(),
            container_id: "cid-123".to_string(),
            patch_path: PathBuf::from("/tmp/model.patch"),
            patch_bytes: 512,
            salvaged_via_fallback: false,
            container_removed: true,
            jj_replay_archive_path: None,
        },
        None,
        None,
    );
    let ser = serde_json::to_string(&pkt).expect("serialize forensic packet");
    let de: portia_lab::GymEpisodeForensicPacket =
        serde_json::from_str(&ser).expect("deserialize forensic packet");
    assert_eq!(de, pkt);
}

#[cfg(unix)]
#[test]
fn static_elf_bundle_verifier_accepts_static_bins_and_rejects_symlinks_and_pt_interp() {
    use portia_lab::{
        stage_static_exo_bins_dir, verify_exo_static_bins_dir, verify_static_elf_binary, GymError,
        REQUIRED_EXO_STATIC_BINS,
    };
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Dynamically linked host test runner executable contains `PT_INTERP` and MUST fail closed!
    let host_dyn_exe = std::env::current_exe().expect("current_exe");
    let dyn_err = verify_static_elf_binary(&host_dyn_exe)
        .expect_err("dynamically linked host binary must fail static ELF verification");
    assert!(
        matches!(dyn_err, GymError::InvalidStaticBinsBundle { ref detail, .. } if detail.contains("PT_INTERP")),
        "expected PT_INTERP rejection, got {dyn_err:?}"
    );

    // 2. Construct a minimal synthetic 64-bit little-endian static ELF (`e_phnum = 1`, `PT_LOAD = 1`, `0` `PT_INTERP`)
    //    to verify pure-Rust ELF header parsing offline, AND also verify `target/exo-static-bins` if built.
    let mut min_static_elf = vec![0u8; 128];
    min_static_elf[0..4].copy_from_slice(b"\x7FELF");
    min_static_elf[4] = 2; // ELFCLASS64
    min_static_elf[5] = 1; // ELFDATA2LSB
    min_static_elf[6] = 1; // EV_CURRENT
    min_static_elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
    min_static_elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
    min_static_elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    min_static_elf[64..68].copy_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD (1 != PT_INTERP=3)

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
    stage_static_exo_bins_dir(&src_tools, &guest_src, &staged_dir)
        .expect("stage_static_exo_bins_dir must succeed on 0-PT_INTERP static ELFs");
    verify_exo_static_bins_dir(&staged_dir).expect("verify staged_dir");
    for bin_name in REQUIRED_EXO_STATIC_BINS {
        let meta = std::fs::symlink_metadata(staged_dir.join(bin_name)).expect("stat");
        assert!(!meta.file_type().is_symlink());
        assert!(meta.file_type().is_file());
    }

    // 3. Replacing any entry with a symlink MUST fail closed (`Alpha P0-1`):
    let jj_staged = staged_dir.join("jj");
    std::fs::remove_file(&jj_staged).expect("rm jj");
    std::os::unix::fs::symlink(&guest_src, &jj_staged).expect("symlink jj");
    let sym_err = verify_exo_static_bins_dir(&staged_dir)
        .expect_err("symlink inside /opt/exo/bin bundle must fail closed");
    assert!(
        matches!(sym_err, GymError::InvalidStaticBinsBundle { ref detail, .. } if detail.contains("symlink")),
        "expected symlink rejection, got {sym_err:?}"
    );

    // 4. Verify real workspace `target/exo-static-bins` when staged:
    let ws_bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/exo-static-bins");
    if ws_bundle.is_dir() {
        verify_exo_static_bins_dir(&ws_bundle)
            .expect("workspace target/exo-static-bins must contain 4 static-musl binaries with 0 PT_INTERP");
    }
}

#[tokio::test]
#[ignore = "requires local Docker daemon and base alpine/git container image"]
async fn canary_container_smoke() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base_img = std::env::var("PORTIA_SMOKE_BASE_IMAGE")
        .unwrap_or_else(|_| "alpine/git:latest".to_string());

    let cid = format!("portia-canary-smoke-{}", std::process::id());
    let launch = tokio::process::Command::new("docker")
        .args([
            "run",
            "-d",
            "--name",
            &cid,
            "--network",
            "none",
            "--entrypoint",
            "sh",
            &base_img,
            "-c",
            "mkdir -p /app && cd /app && git init -q && git config user.name exo && git config user.email exo@local && echo v0 > app.txt && git add . && git commit -q -m base && echo v1 > app.txt && sleep 120",
        ])
        .output()
        .await
        .expect("docker run");
    assert!(launch.status.success(), "docker run failed");

    let rev_out = tokio::process::Command::new("docker")
        .args(["exec", "-w", "/app", &cid, "git", "rev-parse", "HEAD"])
        .output()
        .await
        .expect("git rev-parse");
    let base_rev = String::from_utf8_lossy(&rev_out.stdout).trim().to_string();

    let patch_path = tmp.path().join("model.patch");
    let finalizer = GymEpisodeFinalizer::new("canary-smoke", &cid, &base_rev, &patch_path);
    let receipt = finalizer
        .finalize_shielded()
        .await
        .expect("finalize_shielded salvage");
    assert!(receipt.patch_bytes > 0);
    assert!(receipt.container_removed);

    let tests_dir = tmp.path().join("tests");
    std::fs::create_dir_all(&tests_dir).expect("mkdir tests");
    std::fs::write(
        tests_dir.join("test.sh"),
        "#!/bin/sh\nset -eu\ntest -s /logs/artifacts/model.patch\necho '{\"reward\": 1}' > /logs/verifier/reward.json\n",
    )
    .expect("write test.sh");

    let verifier_img = ensure_cached_verifier_image("canary-smoke", &base_img, &tests_dir)
        .await
        .expect("build verifier image");
    let spec = DeepSweTaskSpec {
        task_id: "canary-smoke".to_string(),
        task_image: base_img,
        verifier_image: Some(verifier_img),
        workdir: "/app".to_string(),
        base_git_rev: Some(base_rev),
        instruction_markdown: "Smoke test".to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 2,
        memory_mb: 1024,
    };
    let ver = run_separate_verifier_container(&spec, &patch_path)
        .await
        .expect("run_separate_verifier_container");
    assert_eq!(ver.verdict, GymVerifierVerdict::Passed);
    let _ = WorkspaceLease::default();
}
