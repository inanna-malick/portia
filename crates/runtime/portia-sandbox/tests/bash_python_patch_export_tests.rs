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
use proptest::prelude::*;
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
async fn escaped_read_pages_return_every_advertised_line_or_a_bounded_error() {
    use portia_sandbox::{combinators::exec_read, LineSpanSpec, ReadRequest};
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("workspace");
    std::fs::create_dir(&repo).unwrap();
    let base = init_sample_git_repo(&repo);
    let dir = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    let sandbox = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(dir),
        WorkspaceLease::default(),
        Some(&base),
    )
    .await
    .unwrap();
    let request = |name: &str, lo| ReadRequest {
        spans: NonEmptyVec::singleton(LineSpanSpec {
            path: WorkspaceRelPath::new(name).unwrap(),
            lo: Some(lo),
            hi: None,
        }),
    };
    let path = format!("{}.txt", "\x1b".repeat(200));
    let lines: Vec<_> = (1..=9)
        .map(|index| format!("{}-{index:02}", "x".repeat(3997)))
        .collect();
    let source = lines.join("\n") + "\n";
    std::fs::write(repo.join(&path), &source).unwrap();
    let mut lo = 1;
    while lo <= lines.len() {
        let body = exec_read(&sandbox, &request(&path, lo))
            .await
            .unwrap()
            .unwrap()
            .rendered_wire_body;
        assert!(body.len() <= 32768);
        let (header, content) = body.split_once('\n').unwrap();
        let hi: usize = header
            .strip_prefix(&format!("# {}:{lo}-", path.escape_debug()))
            .unwrap()
            .strip_suffix(" (of 9)")
            .unwrap()
            .parse()
            .unwrap();
        assert!(hi >= lo);
        let expected = lines[lo - 1..hi].join("\n") + "\n";
        if hi < lines.len() {
            let cursor = content.strip_prefix(&expected).unwrap();
            let next: usize = cursor
                .strip_prefix(&format!(
                    "[continuation: path={} next_lo=",
                    path.escape_debug()
                ))
                .unwrap()
                .strip_suffix(" total_lines=9]")
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(next, hi + 1);
            lo = next;
        } else {
            assert_eq!(content, expected);
            break;
        }
    }
    let component = "\x1b".repeat(250);
    let deep = vec![component; 12].join("/");
    std::fs::create_dir_all(repo.join(&deep)).unwrap();
    let deep = format!("{deep}/test.txt");
    std::fs::write(repo.join(&deep), source).unwrap();
    let error = exec_read(&sandbox, &request(&deep, 1))
        .await
        .unwrap()
        .unwrap_err()
        .to_string();
    assert!(error.len() < 256 && error.contains("32 KiB") && !error.contains("continuation"));
}

#[tokio::test]
async fn wire_read_preserves_raw_bytes_and_spilled_tests_do_not_change_git_or_jj() {
    use portia_sandbox::{combinators::exec_read, GuestToolError, LineSpanSpec, ReadRequest};
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("workspace");
    std::fs::create_dir(&repo).unwrap();
    let base = init_sample_git_repo(&repo);
    let sandbox_dir = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    let mut sandbox = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(sandbox_dir),
        WorkspaceLease::default(),
        Some(&base),
    )
    .await
    .unwrap();
    let tricky_path = "a\n# fake\t\x1b.txt";
    std::fs::write(
        repo.join(tricky_path),
        format!("{}\nsecond\n", "x".repeat(5000)),
    )
    .unwrap();
    let read = exec_read(
        &sandbox,
        &ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new(tricky_path).unwrap(),
                lo: Some(1),
                hi: Some(1),
            }),
        },
    )
    .await
    .unwrap()
    .unwrap()
    .rendered_wire_body;
    assert_eq!(read, format!("# a\\n# fake\\t\\u{{1b}}.txt:1-1 (of 2)\n{}...[line truncated at 4096 of 5000 bytes]\n[continuation: path=a\\n# fake\\t\\u{{1b}}.txt next_lo=2 total_lines=2]", "x".repeat(4096)));
    std::fs::remove_file(repo.join(tricky_path)).unwrap();
    for (path, source, lo, header, expected) in [
        (
            "read.py",
            "class P:\r\n\tdef f(self) -> str:\r\n\t\tvalue = 'α'  \r\n\r\n\t\treturn value",
            3,
            " | in: class P > def f(self) -> str",
            "\t\tvalue = 'α'  \r\n\r\n\t\treturn value",
        ),
        (
            "read.rs",
            "impl Foo {\n  fn f(\n    &self,\n  ) {\n    call();\n  }\n}\n",
            5,
            " | in: impl Foo > fn f( &self, )",
            "    call();\n  }\n}\n",
        ),
        (
            "main.go",
            "package main\n\nfunc cancel(id int) {\n\tstate[id] = 0\n}\n",
            4,
            " | in: func cancel(id int)",
            "\tstate[id] = 0\n}\n",
        ),
        (
            "invalid.py",
            "class Broken:\n    def f(self)\n        return 1\n    x = (\n",
            3,
            " | in: class Broken > def f(self)",
            "        return 1\n    x = (\n",
        ),
        (
            "patch.txt",
            "<<<<<<< SEARCH\n\tbefore\n=======\n",
            1,
            "",
            "<<<<<<< SEARCH\n\tbefore\n=======\n",
        ),
        (
            "head.py",
            "class P:\n    def f(self):\n        return 1\n",
            1,
            "",
            "class P:\n    def f(self):\n        return 1\n",
        ),
        (
            "head.rs",
            "impl Foo {\n  fn f(&self) {\n    call();\n  }\n}\n",
            1,
            "",
            "impl Foo {\n  fn f(&self) {\n    call();\n  }\n}\n",
        ),
    ] {
        let total = source.lines().count();
        std::fs::write(repo.join(path), source).unwrap();
        let read = exec_read(
            &sandbox,
            &ReadRequest {
                spans: NonEmptyVec::singleton(LineSpanSpec {
                    path: WorkspaceRelPath::new(path).unwrap(),
                    lo: Some(lo),
                    hi: None,
                }),
            },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            read.rendered_wire_body,
            format!(
                "# {path}:{lo}-{total} (of {total}){header}\n{expected}{}",
                if source.ends_with('\n') {
                    ""
                } else {
                    "\n\\ No newline at end of file"
                }
            )
        );
        std::fs::remove_file(repo.join(path)).unwrap();
    }

    let summary = "41 passed, 1 failed";
    let frames = "  File \"/venv/site-packages/runner.py\", line 45\n    wrap()\n".repeat(90);
    let stdout = format!("==== test session starts ====\n{} [100%]\n==== FAILURES ====\n____ test_wire ____\n{frames}", ".".repeat(2000));
    let stderr = format!("  File \"{}/tests/test_wire.py\", line 42\n    assert actual == 5\nE   assert 4 == 5\n==== {summary} ====\n", repo.display());
    let command = format!(
        "printf '%s' '{}' ; printf '%s' '{}' >&2; exit 1",
        stdout, stderr
    );
    let before = sandbox.tracked_tree_digest().await.unwrap();
    let out = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: command.clone(),
            timeout_ms: None,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(out.exit_code, Some(1));
    let text = &out.rendered_wire_body;
    assert!(text.len() <= 1800, "{} bytes", text.len());
    for expected in [
        "exit_code=1",
        "FAILURES",
        "test_wire",
        "tests/test_wire.py",
        "assert 4 == 5",
        "90 std/site-packages frames elided",
        summary,
        "[full raw log saved to .exo_spill/last_cmd.log]",
    ] {
        assert!(text.contains(expected), "missing {expected} in {text}");
    }
    assert!(!text.contains("/venv/") && !text.contains(&repo.display().to_string()));
    assert_eq!(
        std::fs::read(repo.join(".exo_spill/last_cmd.log")).unwrap(),
        [stdout, stderr].concat().as_bytes()
    );
    assert_eq!(
        before.git_tree_sha,
        sandbox.tracked_tree_digest().await.unwrap().git_tree_sha
    );
    assert!(!out.tracked_tree_mutated);
    assert!(run_git(&repo, &["status", "--porcelain"]).is_empty());
    assert!(sandbox
        .list_untracked_workspace_files()
        .await
        .unwrap()
        .is_empty());

    let bulky_paths = (0..8).map(|index| format!("file_{index}_{}", "x".repeat(220))).collect::<Vec<_>>();
    let summaries: String = (1..=18).map(|count| format!("{count} passed, 1 failed in 0.12s\n")).collect();
    let evidence = format!("==== test session starts ====\n____ test_{} ____\n  File \"{}/tests/{}.py\", line 1\n  File \"tests/failure.py\", line 21\nE   assert actual == expected\n+ actual value\n- expected value\n+ {}\n- {}\n{}{summaries}==== {summary} ====\n", "header".repeat(38), repo.display(), "x".repeat(190), "a".repeat(230), "b".repeat(230), ".".repeat(1800) + "\n");
    let bulky = exec_bash(&mut sandbox, &BashRequest {
        cmd: format!("touch {}; printf '%s' '{evidence}'; exit 1", bulky_paths.join(" ")),
        timeout_ms: None,
    }).await.unwrap().unwrap().rendered_wire_body;
    assert!(bulky.len() <= 1800, "{bulky}");
    for fragment in ["exit_code=1", "tests/failure.py", "assert actual == expected", "+ actual value", "- expected value", summary, ".exo_spill/last_cmd.log", "[untracked new files:"] {
        assert!(bulky.contains(fragment), "missing {fragment}: {bulky}");
    }
    for path in bulky_paths {
        std::fs::remove_file(repo.join(path)).unwrap();
    }

    std::fs::write(repo.join("README.md"), "candidate\n").unwrap();
    let verify_cmd = NonEmptyVec::from_head_tail("sh".into(), ["-c".into(), command]);
    sandbox.set_configured_verification_argv(Some(verify_cmd.clone()));
    let Err(GuestToolError::CommitVerificationFailed {
        exit_code,
        output_preview,
    }) = exec_commit(
        &mut sandbox,
        TurnId(1),
        &CommitRequest {
            message: "candidate".into(),
            verify_cmd,
        },
    )
    .await
    .unwrap()
    else {
        panic!("expected failed verification")
    };
    assert_eq!(exit_code, Some(1));
    assert!(output_preview.contains(summary) && output_preview.contains(".exo_spill/last_cmd.log"));
}

#[tokio::test]
async fn tracked_test_log_is_unchanged_when_passing_check_seals() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("workspace");
    std::fs::create_dir(&repo).unwrap();
    init_sample_git_repo(&repo);
    let log = repo.join(".exo_spill/last_cmd.log");
    std::fs::create_dir(repo.join(".exo_spill")).unwrap();
    std::fs::write(&log, b"tracked original").unwrap();
    run_git(&repo, &["add", "-f", ".exo_spill/last_cmd.log"]);
    run_git(&repo, &["commit", "-m", "track test log"]);
    let base = run_git(&repo, &["rev-parse", "HEAD"]);
    let dir = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    let mut sandbox = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(dir),
        WorkspaceLease::default(),
        Some(&base),
    )
    .await
    .unwrap();
    std::fs::write(repo.join("README.md"), "candidate\n").unwrap();
    let argv = NonEmptyVec::from_head_tail(
        "sh".into(),
        [
            "-c".into(),
            "printf '%2000s\\nRan 1 test in 0.02s\\nOK\\n' ''".into(),
        ],
    );
    sandbox.set_configured_verification_argv(Some(argv.clone()));
    let sealed = exec_commit(
        &mut sandbox,
        TurnId(1),
        &CommitRequest {
            message: "verified".into(),
            verify_cmd: argv,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!(sealed.verification_passed);
    assert_eq!(std::fs::read(log).unwrap(), b"tracked original");
}

#[tokio::test]
async fn unavailable_test_log_does_not_bypass_bash_lease_or_commit_rollback() {
    use portia_sandbox::GuestToolError;
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("workspace");
    std::fs::create_dir(&repo).unwrap();
    let base = init_sample_git_repo(&repo);
    let sandbox_dir = portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    let mut sandbox = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(sandbox_dir),
        WorkspaceLease {
            owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([WorkspaceRelPath::new("src").unwrap()])),
            ..WorkspaceLease::default()
        },
        Some(&base),
    ).await.unwrap();
    std::fs::write(repo.join(".exo_spill"), "not a directory").unwrap();
    let noisy = format!("printf '%s\\n' '==== test session starts ====' '{}' '==== 1 passed ===='", ".".repeat(2000));
    let reply = exec_bash(&mut sandbox, &BashRequest {
        cmd: format!("echo outside > README.md; {noisy}"), timeout_ms: None,
    }).await.unwrap();
    assert!(matches!(reply, Err(GuestToolError::OutsideWorkspaceLease { ref path }) if path == "README.md"), "{reply:?}");
    assert_eq!(std::fs::read_to_string(repo.join("README.md")).unwrap(), "# Sample Repo\n");

    std::fs::write(repo.join("src/a.py"), "candidate\n").unwrap();
    let argv = NonEmptyVec::from_head_tail("sh".into(), ["-c".into(), format!("echo mutated > src/a.py; {noisy}")]);
    sandbox.set_configured_verification_argv(Some(argv.clone()));
    let reply = exec_commit(&mut sandbox, TurnId(1), &CommitRequest { message: "candidate".into(), verify_cmd: argv }).await.unwrap();
    assert!(matches!(reply, Err(GuestToolError::CommitVerificationFailed { exit_code: Some(0), ref output_preview }) if output_preview.contains("modified tracked")), "{reply:?}");
    assert_eq!(std::fs::read_to_string(repo.join("src/a.py")).unwrap(), "candidate\n");

    let fixture = tmp.path().join("verification");
    std::fs::create_dir(&fixture).unwrap();
    std::fs::write(
        fixture.join("Cargo.toml"),
        r#"
[package]
name = "verification"
version = "0.1.0"
edition = "2021"

[[test]]
name = "a_test"
path = "first.rs"

[[test]]
name = "z_trailer"
path = "last.rs"
harness = false
"#,
    )
    .unwrap();
    std::fs::write(
        fixture.join("first.rs"),
        r#"#[test] fn example() { println!("{}", "a".repeat(22_000)); }"#,
    )
    .unwrap();
    std::fs::write(
        fixture.join("last.rs"),
        r#"fn main() { println!("{}", "z".repeat(22_000)); }"#,
    )
    .unwrap();
    let manifest = fixture.join("Cargo.toml");
    let verify_cmd = NonEmptyVec::from_head_tail(
        "cargo".into(),
        [
            "test",
            "--offline",
            "--manifest-path",
            manifest.to_str().unwrap(),
            "--",
            "--nocapture",
        ]
        .map(String::from),
    );
    let sealed = exec_commit(
        &mut sandbox,
        TurnId(2),
        &CommitRequest {
            message: "verified".into(),
            verify_cmd,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!(sealed.verification_passed);
    assert!(!repo.join(".exo_spill/last_cmd.log").exists());

    let padding = "head -c 20480 /dev/zero | tr '\\000' z; printf '\\n'";
    let failure = format!("{padding}; printf 'FAIL: broken_case\\nAssertionError: expected violet\\nRan 1 test in 0.1s\\nFAILED (failures=1)\\n'; {padding}; exit 1");
    let verify_cmd = NonEmptyVec::from_head_tail("sh".into(), ["-c".into(), failure]);
    sandbox.set_configured_verification_argv(Some(verify_cmd.clone()));
    let result = exec_commit(
        &mut sandbox,
        TurnId(3),
        &CommitRequest {
            message: "fail".into(),
            verify_cmd,
        },
    )
    .await
    .unwrap();
    let Err(GuestToolError::CommitVerificationFailed {
        exit_code: Some(1),
        output_preview,
    }) = result
    else {
        panic!("{result:?}");
    };
    assert!(
        output_preview.contains("AssertionError: expected violet")
            && output_preview.contains("FAILED (failures=1)")
    );
    assert!(!output_preview.contains(".exo_spill/") && output_preview.len() <= 1800);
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
    assert!(
        py_out
            .rendered_wire_body
            .starts_with("exit_code=0 duration_ms="),
        "python wire header carries an integer exit code: {}",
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

// Zero-I/O `proptest` oracle for the `git diff @@`-style enclosing-scope header used by interior
// `Read` slices: whatever bytes precede `lo`, the header must stay one line, control-free, valid
// UTF-8, and inside the `MAX_ENCLOSING_SCOPE_HEADER_BYTES` budget.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn inferred_enclosing_scope_headers_stay_single_line_bounded_and_control_free(
        path in "(?:src/)?[a-z]{1,6}\\.(?:py|rs|ts|tsx|js|go|c|cpp|java|rb|sh|md|txt)",
        lines in proptest::collection::vec(
            proptest::collection::vec(any::<char>(), 0..=40),
            0..=16,
        ),
    ) {
        let owned: Vec<String> = lines
            .iter()
            .map(|chars| chars.iter().collect::<String>())
            .collect();
        let borrowed: Vec<&str> = owned.iter().map(String::as_str).collect();
        if let Some(header) =
            portia_sandbox::infer_enclosing_scope_header(&borrowed, &path)
        {
            prop_assert!(!header.is_empty(), "{path:?} produced an empty header");
            prop_assert!(
                header.len() <= portia_sandbox::MAX_ENCLOSING_SCOPE_HEADER_BYTES,
                "{header:?} is {} bytes",
                header.len()
            );
            prop_assert!(!header.contains('\n') && !header.contains('\r'), "{header:?}");
            prop_assert!(header.chars().all(|ch| !ch.is_control()), "{header:?}");
            prop_assert!(std::str::from_utf8(header.as_bytes()).is_ok(), "{header:?}");
            prop_assert!(
                header.chars().next().is_some_and(|ch| !ch.is_whitespace()),
                "{header:?}"
            );
        }
        prop_assert_eq!(
            portia_sandbox::READ_SCOPE_HEADER_PREFIX,
            " | in: ",
            "interior Read headers must announce the enclosing scope with ` | in: `"
        );
    }
}
