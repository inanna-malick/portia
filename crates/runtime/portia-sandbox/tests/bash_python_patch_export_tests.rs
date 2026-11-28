//! Non-mocked `InProcessGuestPort` + `portia-exo-guest` CLI integration tests verifying that
//! source and test files created via `Bash` or `PythonRepl` are tracked inside `seal_checkpoint`,
//! `rewind_workspace`, `finalize_to_git_head`, `extract_git_patch_against_base`, and
//! `export_clean_workspace_patch` (`extract_root_jj_changes`) while `.pytest_cache`,
//! `__pycache__`, `.coverage*`, `.gitignore` patterns, binary blobs, out-of-lease paths, and
//! unmerged `exo/*` child bookmarks remain excluded (`ADR-02`, `ADR-04`, `ADR-07`).

use portia_sandbox::combinators::{
    exec_bash, exec_commit, exec_python, exec_rewind, workspace_report,
};
use portia_sandbox::sandbox::{
    copy_dir_recursive_preserving_symlinks, exo_control_root_for_repo,
    export_clean_workspace_patch, InProcessGuestPort, JjSandbox,
};
use portia_sandbox::{
    ActorId, BashRequest, CommitRequest, ExportedWorkspacePatch, NonEmptyVec, OwnedPathSet,
    PatchExportOrigin, PythonRequest, RewindRequest, TurnId, WorkspaceLease, WorkspaceRelPath,
    WorkspaceReportRequest,
};
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

fn run_git(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(repo)
        .env("GIT_AUTHOR_NAME", "Test")
        .env("GIT_AUTHOR_EMAIL", "test@portia.local")
        .env("GIT_COMMITTER_NAME", "Test")
        .env("GIT_COMMITTER_EMAIL", "test@portia.local")
        .output()
        .expect("git command");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn init_sample_git_repo(root: &Path) -> String {
    run_git(root, &["init", "-b", "main"]);
    std::fs::create_dir_all(root.join("src")).expect("mkdir src");
    std::fs::write(
        root.join(".gitignore"),
        "target/\n*.egg-info/\nnode_modules/\n.venv/\n",
    )
    .expect("write .gitignore");
    std::fs::write(root.join("src/__init__.py"), "").expect("write src/__init__.py");
    std::fs::write(root.join("src/a.py"), "def calc_a():\n    return 1\n").expect("write a.py");
    std::fs::write(root.join("src/b.py"), "def calc_b():\n    return 2\n").expect("write b.py");
    std::fs::write(root.join("README.md"), "# Sample Repo\n").expect("write README");
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-m", "initial commit"]);
    run_git(root, &["rev-parse", "HEAD"])
}

#[tokio::test]
async fn bash_and_python_created_files_seal_and_export_while_caches_preserve_verified_diff() {
    let guest_bin = env!("CARGO_BIN_EXE_portia-exo-guest");
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("work_repo");
    std::fs::create_dir_all(&repo).unwrap();
    let base_sha = init_sample_git_repo(&repo);

    let verifier_repo = tmp.path().join("verifier_repo");
    copy_dir_recursive_preserving_symlinks(&repo, &verifier_repo).unwrap();

    let repo_sb = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox");
    let mut sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(repo_sb),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .expect("init colocated jj sandbox");

    // 1. Create new `.py` + `.rs` + empty `__init__.py` files ONLY via `Bash` and `PythonRepl`
    //    (zero `exec_edit` calls!), alongside `.pytest_cache`, `__pycache__`, `.coverage*`, and an
    //    ELF binary blob that must never be tracked.
    let bash_out = exec_bash(
        &mut sb,
        &BashRequest {
            cmd: concat!(
                "mkdir -p src/subpkg .pytest_cache/v/cache src/__pycache__ && ",
                "umask 077 && ",
                "printf 'def compute_bonus(x: int) -> int:\\n    return x + 41\\n' > src/new_helper.py && ",
                ": > src/subpkg/__init__.py && ",
                "printf 'pub fn bridge_magic() -> u32 { 42 }\\n' > src/subpkg/rust_bridge.rs && ",
                "printf '{}' > .pytest_cache/v/cache/nodeids && ",
                "printf 'pyc' > src/__pycache__/new_helper.cpython-312.pyc && ",
                "printf 'cov' > .coverage && ",
                "printf 'covw' > .coverage.worker1 && ",
                "printf 'covout' > coverage.out && ",
                "python3 -c \"open('repro_elf.bin', 'wb').write(b'\\\\x7fELF\\\\x00\\\\x01\\\\x02')\""
            )
            .to_string(),
            timeout_ms: Some(15_000),
        },
    )
    .await
    .expect("bash io")
    .expect("bash ok");
    assert_eq!(bash_out.exit_code, Some(0));

    let py_out = exec_python(
        &mut sb,
        &PythonRequest {
            source: concat!(
                "from pathlib import Path\n",
                "Path('tests').mkdir(exist_ok=True)\n",
                "Path('tests/test_new_helper.py').write_text(\n",
                "    'import unittest\\n'\n",
                "    'from pathlib import Path\\n'\n",
                "    'from src.a import calc_a\\n'\n",
                "    'from src.new_helper import compute_bonus\\n\\n'\n",
                "    'class HelperSuite(unittest.TestCase):\\n'\n",
                "    '    def test_bonus_and_rust_bridge(self):\\n'\n",
                "    '        self.assertEqual(compute_bonus(calc_a()), 42)\\n'\n",
                "    '        self.assertTrue(Path(\"src/subpkg/__init__.py\").is_file())\\n'\n",
                "    '        self.assertIn(\"bridge_magic\", Path(\"src/subpkg/rust_bridge.rs\").read_text())\\n'\n",
                ")\n",
            )
            .to_string(),
            timeout_ms: Some(15_000),
        },
    )
    .await
    .expect("python io")
    .expect("python ok");
    assert_eq!(
        py_out.exit_code,
        Some(0),
        "python stderr: {}",
        py_out.rendered_wire_body
    );

    // 2. `seal_checkpoint` (`exec_commit`) tracks the new `Bash` & `PythonRepl` source/test files
    //    before computing `tracked_tree_digest` and seals `VerifiedDiff`, while excluding caches!
    let verify_cmd = NonEmptyVec::from_head_tail(
        "python3".to_string(),
        ["-m", "unittest", "discover", "-s", "tests"].map(String::from),
    );
    let commit_obs = exec_commit(
        &mut sb,
        TurnId(1),
        &CommitRequest {
            message: "add new_helper.py, rust_bridge.rs, and test_new_helper.py".to_string(),
            verify_cmd,
        },
    )
    .await
    .expect("commit io")
    .expect("commit verified");
    assert!(commit_obs.verification_passed);
    assert!(commit_obs.tracked_diff_nonempty_vs_base);

    let tracked_changed = sb
        .changed_paths_vs_comparison_base(&ActorId::root())
        .await
        .expect("changed_paths_vs_comparison_base");
    let expected_changed: Vec<WorkspaceRelPath> = [
        "src/new_helper.py",
        "src/subpkg/__init__.py",
        "src/subpkg/rust_bridge.rs",
        "tests/test_new_helper.py",
    ]
    .into_iter()
    .map(|p| WorkspaceRelPath::new(p).unwrap())
    .collect();
    assert_eq!(tracked_changed, expected_changed);

    // 3. Subsequent test runs creating/updating `.pytest_cache` / `__pycache__` / `.coverage` are
    //    NOT tracked and do NOT invalidate `VerifiedDiff` (`has_verification_for` & `workspace_report`).
    let post_verify_test_run = exec_bash(
        &mut sb,
        &BashRequest {
            cmd: concat!(
                "PYTHONDONTWRITEBYTECODE=0 python3 -m unittest discover -s tests && ",
                "mkdir -p .pytest_cache/v/cache __pycache__ && ",
                "printf '[\"tests/test_new_helper.py\"]' > .pytest_cache/v/cache/stepwise && ",
                "printf 'pyc2' > __pycache__/conftest.cpython-312.pyc && ",
                "printf 'cov_after' > .coverage && ",
                "printf 'cov_after_sub' > .coverage.after"
            )
            .to_string(),
            timeout_ms: Some(15_000),
        },
    )
    .await
    .expect("post-commit bash io")
    .expect("post-commit bash ok");
    assert_eq!(post_verify_test_run.exit_code, Some(0));
    assert!(
        !post_verify_test_run.tracked_tree_mutated,
        "cache files created during post-commit test runs must not mutate tracked tree"
    );
    assert!(post_verify_test_run.tracked_diff_nonempty_vs_base);
    assert!(
        !post_verify_test_run
            .rendered_wire_body
            .contains("[untracked new files:"),
        "cache files must not appear in untracked new files note: {}",
        post_verify_test_run.rendered_wire_body
    );

    let post_digest = sb.tracked_tree_digest().await.expect("post_digest");
    assert!(
        sb.has_verification_for(&post_digest),
        "VerifiedDiff receipt must remain valid after .pytest_cache / __pycache__ / .coverage writes"
    );
    let report_obs = workspace_report(
        &sb,
        &WorkspaceReportRequest {
            summary: "implemented helper and rust bridge".to_string(),
            changed_paths: expected_changed,
        },
    )
    .await
    .expect("workspace_report io")
    .expect("workspace_report ok");
    assert!(report_obs.verification_passed);

    // 4. `finalize_to_git_head` + `export_clean_workspace_patch` + `portia-exo-guest export-clean-patch`
    //    export all new `.py`/`.rs` files into `model.patch` while excluding caches and binaries,
    //    and `git apply` + `unittest` passes cleanly in an isolated verifier checkout!
    let finalized_head = sb.finalize_to_git_head().await.expect("finalize_to_git_head");
    assert_ne!(finalized_head, base_sha);

    let exported =
        export_clean_workspace_patch(&repo, Some(&base_sha)).expect("export_clean_workspace_patch");
    assert_eq!(exported.origin, PatchExportOrigin::FinalizedRootCommit);
    let diff_text = String::from_utf8(exported.unified_diff.clone()).expect("utf8 patch");
    for expected_file in [
        "b/src/new_helper.py",
        "b/src/subpkg/__init__.py",
        "b/src/subpkg/rust_bridge.rs",
        "b/tests/test_new_helper.py",
    ] {
        assert!(
            diff_text.contains(expected_file),
            "missing {expected_file} in exported model.patch:\n{diff_text}"
        );
    }
    for forbidden in [
        ".pytest_cache",
        "__pycache__",
        ".coverage",
        "coverage.out",
        "repro_elf.bin",
    ] {
        assert!(
            !diff_text.contains(forbidden),
            "forbidden artifact {forbidden} leaked into model.patch:\n{diff_text}"
        );
    }

    let cli_out = Command::new(guest_bin)
        .args([
            "export-clean-patch",
            "--workspace-root",
            repo.to_str().unwrap(),
            "--base-rev",
            &base_sha,
        ])
        .output()
        .expect("export-clean-patch CLI");
    assert!(cli_out.status.success());
    let cli_parsed: ExportedWorkspacePatch = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert_eq!(cli_parsed, exported);

    let patch_file = tmp.path().join("model.patch");
    std::fs::write(&patch_file, &exported.unified_diff).unwrap();
    run_git(&verifier_repo, &["apply", patch_file.to_str().unwrap()]);
    let ver_test = Command::new("python3")
        .args(["-m", "unittest", "discover", "-s", "tests"])
        .current_dir(&verifier_repo)
        .output()
        .expect("run verifier unittest");
    assert!(
        ver_test.status.success(),
        "verifier tests failed after applying model.patch: {}\n{}",
        String::from_utf8_lossy(&ver_test.stdout),
        String::from_utf8_lossy(&ver_test.stderr)
    );

    let _ = std::fs::remove_dir_all(exo_control_root_for_repo(&repo));
}

#[cfg(unix)]
#[tokio::test]
async fn timeout_salvage_and_owned_paths_boundaries_across_bash_python_and_unmerged_exo_bookmarks()
{
    use std::os::unix::fs::PermissionsExt as _;

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("salvage_repo");
    std::fs::create_dir_all(&repo).unwrap();
    let _ = init_sample_git_repo(&repo);
    std::fs::write(
        repo.join(".gitignore"),
        "target/\n*.egg-info/\nnode_modules/\n.venv/\n*.custom_ignored\n",
    )
    .unwrap();
    std::fs::create_dir_all(repo.join("tests")).unwrap();
    std::fs::write(
        repo.join("tests/test_smoke.py"),
        "import unittest\nclass Smoke(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n",
    )
    .unwrap();
    run_git(&repo, &["add", "."]);
    run_git(&repo, &["commit", "-m", "add smoke test and custom gitignore"]);
    let base_sha = run_git(&repo, &["rev-parse", "HEAD"]);

    let verifier_repo = tmp.path().join("verifier_salvage");
    copy_dir_recursive_preserving_symlinks(&repo, &verifier_repo).unwrap();

    let repo_sb = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox");
    let mut sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(repo_sb),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .expect("init jj");

    let verify_cmd = NonEmptyVec::from_head_tail(
        "python3".to_string(),
        ["-m", "unittest", "discover", "-s", "tests"].map(String::from),
    );

    // 1. Spawn Child A (restricted to `src/owned/`) and Child B (restricted to `src/unmerged/`).
    let child_a = ActorId::new("impl/owned").unwrap();
    let child_b = ActorId::new("impl/unmerged").unwrap();
    let spawned_a = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_a,
            WorkspaceLease {
                actor_id: child_a.clone(),
                owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                    WorkspaceRelPath::new("src/owned").unwrap(),
                ])),
                read_only: false,
            },
        )
        .await
        .expect("spawn child_a");
    let _spawned_b = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_b,
            WorkspaceLease {
                actor_id: child_b.clone(),
                owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                    WorkspaceRelPath::new("src/unmerged").unwrap(),
                ])),
                read_only: false,
            },
        )
        .await
        .expect("spawn child_b");

    // In Child A: create `src/owned/mod_a.rs` via `Bash` and `src/owned/helper_a.py` via `PythonRepl`,
    // plus out-of-lease `docs/outside_lease.txt` directly on disk + `.pytest_cache`/`.coverage`.
    sb.select_actor(&child_a).unwrap();
    exec_bash(
        &mut sb,
        &BashRequest {
            cmd: "mkdir -p src/owned .pytest_cache && printf 'pub fn mod_a() -> usize { 7 }\\n' > src/owned/mod_a.rs && printf 'x' > .coverage".to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();
    exec_python(
        &mut sb,
        &PythonRequest {
            source: "from pathlib import Path\nPath('src/owned/helper_a.py').write_text('OWNED_A = 7\\n')\n".to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();

    let ws_a_path = Path::new(&spawned_a.workspace_rel_dir);
    std::fs::create_dir_all(ws_a_path.join("docs")).unwrap();
    std::fs::write(ws_a_path.join("docs/outside_lease.txt"), "must not track\n").unwrap();

    exec_commit(
        &mut sb,
        TurnId(1),
        &CommitRequest {
            message: "seal child_a owned files".to_string(),
            verify_cmd: verify_cmd.clone(),
        },
    )
    .await
    .unwrap()
    .expect("child_a seal_checkpoint");

    // Also verify post-checkpoint untracked `Bash` dead-end file in Child A is cleaned on `Rewind`!
    exec_bash(
        &mut sb,
        &BashRequest {
            cmd: "printf 'DEAD_END = True\\n' > src/owned/dead_end.py".to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!(ws_a_path.join("src/owned/dead_end.py").is_file());
    exec_rewind(
        &mut sb,
        &RewindRequest {
            to_turn: TurnId(1),
            lesson: "drop dead_end.py".to_string(),
        },
    )
    .await
    .unwrap()
    .expect("rewind child_a to t1");
    assert!(
        !ws_a_path.join("src/owned/dead_end.py").exists(),
        "rewind must remove post-checkpoint Bash-created untracked source file"
    );

    let child_a_changed = sb
        .changed_paths_vs_comparison_base(&child_a)
        .await
        .unwrap();
    assert_eq!(
        child_a_changed,
        vec![
            WorkspaceRelPath::new("src/owned/helper_a.py").unwrap(),
            WorkspaceRelPath::new("src/owned/mod_a.rs").unwrap(),
        ]
    );
    let child_a_sha = sb.actor_effective_commit(&child_a).await.unwrap();

    // In Child B: create `src/unmerged/wip_b.py` via `Bash` and seal on `exo/impl/unmerged.__exo`,
    // leaving Child B UNMERGED when timeout hits!
    sb.select_actor(&child_b).unwrap();
    exec_bash(
        &mut sb,
        &BashRequest {
            cmd: "mkdir -p src/unmerged && printf 'WIP_B = 999\\n' > src/unmerged/wip_b.py"
                .to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();
    exec_commit(
        &mut sb,
        TurnId(2),
        &CommitRequest {
            message: "seal unmerged child_b".to_string(),
            verify_cmd: verify_cmd.clone(),
        },
    )
    .await
    .unwrap()
    .expect("child_b seal");

    // Merge ONLY Child A into root; leave Child B unmerged on its `exo/*` bookmark!
    sb.select_actor(&ActorId::root()).unwrap();
    let merged = sb
        .octo_merge_children(
            &ActorId::root(),
            &[(child_a.clone(), child_a_sha)],
            "merge child_a",
        )
        .await
        .expect("octo_merge child_a");
    assert!(!merged.has_conflicts);
    sb.cleanup_child_workspace(&child_a, None).await.unwrap();

    // 2. Simulate `max_turns` / wall-clock timeout hitting while root has uncommitted tracked edits
    //    AND uncommitted `Bash` + `PythonRepl` new files AND caches + `.gitignore` noise + `0000` dir
    //    AND Child B sits unmerged on `exo/impl/unmerged.__exo` (WITHOUT calling `seal_checkpoint` or
    //    `finalize_to_git_head` first!).
    exec_bash(
        &mut sb,
        &BashRequest {
            cmd: concat!(
                "printf 'def calc_a():\\n    return 777\\n' > src/a.py && ",
                "printf 'pub const TIMEOUT_SALVAGED: bool = true;\\n' > src/root_salvaged.rs && ",
                "mkdir -p .pytest_cache/v/cache __pycache__ && ",
                "printf '{}' > .pytest_cache/v/cache/nodeids && ",
                "printf 'pyc' > __pycache__/salvage.cpython-312.pyc && ",
                "printf 'cov' > .coverage && ",
                "printf 'ignored' > scratch.custom_ignored"
            )
            .to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();
    exec_python(
        &mut sb,
        &PythonRequest {
            source: "from pathlib import Path\nPath('src/root_salvaged.py').write_text('SALVAGED_PY = 777\\n')\n".to_string(),
            timeout_ms: Some(10_000),
        },
    )
    .await
    .unwrap()
    .unwrap();

    let locked_dir = repo.join("locked_0000_dir");
    std::fs::create_dir_all(&locked_dir).unwrap();
    std::fs::write(locked_dir.join("hidden.txt"), "secret\n").unwrap();
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

    let direct_patch_res = export_clean_workspace_patch(&repo, Some(&base_sha));
    let jj_patch_res = sb.extract_git_patch_against_base().await;

    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::remove_dir_all(&locked_dir).unwrap();

    let exported = direct_patch_res.expect("export_clean_workspace_patch on timeout");
    let jj_patch = jj_patch_res.expect("extract_git_patch_against_base on timeout");
    let diff_str = String::from_utf8(exported.unified_diff.clone()).unwrap();

    for must_contain in [
        "+    return 777",
        "b/src/owned/mod_a.rs",
        "b/src/owned/helper_a.py",
        "b/src/root_salvaged.rs",
        "b/src/root_salvaged.py",
    ] {
        assert!(
            diff_str.contains(must_contain),
            "expected {must_contain:?} in exported patch:\n{diff_str}"
        );
        assert!(
            jj_patch.contains(must_contain),
            "expected {must_contain:?} in extract_git_patch_against_base:\n{jj_patch}"
        );
    }
    for must_exclude in [
        "wip_b.py",
        "outside_lease.txt",
        "dead_end.py",
        ".pytest_cache",
        "__pycache__",
        ".coverage",
        "scratch.custom_ignored",
        "locked_0000_dir",
    ] {
        assert!(
            !diff_str.contains(must_exclude),
            "unexpected {must_exclude:?} in exported patch:\n{diff_str}"
        );
        assert!(
            !jj_patch.contains(must_exclude),
            "unexpected {must_exclude:?} in extract_git_patch_against_base:\n{jj_patch}"
        );
    }

    let salvage_patch = tmp.path().join("salvage.patch");
    std::fs::write(&salvage_patch, &exported.unified_diff).unwrap();
    run_git(&verifier_repo, &["apply", salvage_patch.to_str().unwrap()]);
    assert!(verifier_repo.join("src/owned/mod_a.rs").is_file());
    assert!(verifier_repo.join("src/owned/helper_a.py").is_file());
    assert!(verifier_repo.join("src/root_salvaged.rs").is_file());
    assert!(verifier_repo.join("src/root_salvaged.py").is_file());
    assert!(!verifier_repo.join("src/unmerged/wip_b.py").exists());

    let _ = std::fs::remove_dir_all(exo_control_root_for_repo(&repo));
}
