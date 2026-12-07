//! Integration tests for Seam `2.1` standalone pure-Rust VCS primitives, `portia-exo-guest`
//! one-shot CLI subcommands (`preinit-reset`, `export-clean-patch`, `archive-replay`), unmerged
//! child isolation across `finalize_to_git_head`, and `.tar.gz` replay archive round-trips.

use flate2::write::GzEncoder;
use flate2::Compression;
use portia_sandbox::sandbox::{
    archive_vcs_replay_tar_gz, exo_control_root_for_repo, export_clean_workspace_patch,
    list_local_jj_op_log_ids, preinit_reset_workspace, restore_local_jj_op_and_checkout,
    restore_vcs_replay_tar_gz, InProcessGuestPort, JjSandbox, EXIT_CODE_MISSING_JJ_DIR,
    TRACKED_GIT_EXCLUDE_PATTERNS,
};
use portia_sandbox::{
    ActorId, ExportedWorkspacePatch, JjOpId, OwnedPathSet, PatchExportOrigin, WorkspaceLease,
    WorkspaceRelPath,
};
use std::collections::BTreeSet;
use std::fs::File;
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
        "git {:?} failed: {}",
        args,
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
    std::fs::write(root.join("src/a.py"), "def calc_a():\n    return 1\n").expect("write a.py");
    std::fs::write(root.join("src/b.py"), "def calc_b():\n    return 2\n").expect("write b.py");
    std::fs::write(root.join("README.md"), "# Sample Repo\n").expect("write README");
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-m", "initial commit"]);
    run_git(root, &["rev-parse", "HEAD"])
}

#[tokio::test]
async fn checkpoint_does_not_verify_go_from_a_clipped_ok_line() {
    use portia_sandbox::{DisposableSandboxDir, GuestToolError, NonEmptyVec, TurnId};
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path();
    let base = init_sample_git_repo(repo);
    let dir = DisposableSandboxDir::from_tempdir(&tmp).unwrap();
    let mut sandbox = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(dir),
        WorkspaceLease::default(),
        Some(&base),
    )
    .await
    .unwrap();
    std::fs::write(repo.join("README.md"), "candidate\n").unwrap();
    let bin = repo.join("node_modules/.bin");
    std::fs::create_dir_all(&bin).unwrap();
    let go = bin.join("go");
    std::fs::write(&go, "#!/bin/sh\ncat node_modules/transcript\n").unwrap();
    std::fs::set_permissions(go, std::fs::Permissions::from_mode(0o755)).unwrap();
    let transcript = repo.join("node_modules/transcript");
    let mut text = format!("ok {} 0.01s [no tests to run]\r\n", "x".repeat(70_000));
    std::fs::write(&transcript, &text).unwrap();
    let argv = NonEmptyVec::from_head_tail("go".into(), ["test".into()]);
    let turn = TurnId(1);
    let result = sandbox
        .seal_checkpoint(turn, "verify", &argv)
        .await
        .unwrap();
    assert!(
        matches!(result, Err(GuestToolError::CommitVerificationFailed { exit_code: Some(0), ref output_preview }) if output_preview.contains("verification inconclusive")),
        "{result:?}"
    );
    assert!(!sandbox.checkpoints().contains_key(&turn));

    text.push_str("ok other 0.02s\n");
    std::fs::write(transcript, text).unwrap();
    let sealed = sandbox
        .seal_checkpoint(turn, "verify", &argv)
        .await
        .unwrap()
        .unwrap();
    assert!(sealed.verifies_current_tree());
}

#[test]
fn guest_cli_preinit_reset_preserves_gitignored_caches_and_uses_anchored_excludes() {
    let guest_bin = env!("CARGO_BIN_EXE_portia-exo-guest");
    let tmp = tempfile::tempdir().expect("tempdir");
    let _sandbox_witness = portia_sandbox::DisposableSandboxDir::from_tempdir(&tmp).expect("sandbox");
    let repo = tmp.path();
    let base_sha = init_sample_git_repo(repo);

    // Commit a later build-time commit so `--base-rev <base_sha>` tests rewinding HEAD + index too:
    std::fs::write(root_file(repo, "src/a.py"), "def calc_a():\n    return 999\n").unwrap();
    run_git(repo, &["add", "src/a.py"]);
    run_git(repo, &["commit", "-m", "build-time mutation"]);

    // Populate `.gitignore`d caches that MUST survive `preinit-reset`:
    std::fs::create_dir_all(repo.join("target/release")).unwrap();
    std::fs::write(repo.join("target/release/cached.rlib"), b"compiled-rust").unwrap();
    std::fs::create_dir_all(repo.join("demo.egg-info")).unwrap();
    std::fs::write(repo.join("demo.egg-info/PKG-INFO"), "Name: demo\n").unwrap();
    std::fs::create_dir_all(repo.join("node_modules/left-pad")).unwrap();
    std::fs::write(repo.join("node_modules/left-pad/index.js"), "module.exports = 1;\n").unwrap();
    std::fs::create_dir_all(repo.join(".venv/bin")).unwrap();
    std::fs::write(repo.join(".venv/bin/python"), "#!/bin/sh\n").unwrap();

    // Populate dirty tracked edits, deleted tracked file, untracked junk, `.jj`, and `/tmp/exo_ctl`:
    std::fs::remove_file(repo.join("README.md")).unwrap();
    std::fs::write(repo.join("untracked_junk.txt"), "delete me\n").unwrap();
    std::fs::create_dir_all(repo.join(".jj/repo")).unwrap();
    std::fs::create_dir_all(repo.join(".exo_workspaces/stale")).unwrap();
    let ctl_root = exo_control_root_for_repo(repo);
    std::fs::create_dir_all(ctl_root.join("ws/stale_child")).unwrap();

    let out = Command::new(guest_bin)
        .args([
            "preinit-reset",
            "--workspace-root",
            repo.to_str().unwrap(),
            "--base-rev",
            &base_sha,
        ])
        .output()
        .expect("run portia-exo-guest preinit-reset");
    assert!(
        out.status.success(),
        "preinit-reset failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let printed_sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(printed_sha, base_sha);

    assert_eq!(
        std::fs::read_to_string(repo.join("src/a.py")).unwrap(),
        "def calc_a():\n    return 1\n"
    );
    assert!(repo.join("README.md").is_file(), "deleted tracked file restored");
    assert!(!repo.join("untracked_junk.txt").exists(), "untracked junk removed");
    assert!(!repo.join(".jj").exists(), ".jj removed");
    assert!(!repo.join(".exo_workspaces").exists(), ".exo_workspaces removed");
    assert!(!ctl_root.exists(), "/tmp/exo_ctl/<hash16> removed");

    // Verify `.gitignore`d caches survived:
    assert!(repo.join("target/release/cached.rlib").is_file());
    assert!(repo.join("demo.egg-info/PKG-INFO").is_file());
    assert!(repo.join("node_modules/left-pad/index.js").is_file());
    assert!(repo.join(".venv/bin/python").is_file());

    // Verify `.git/info/exo_base_rev` and anchored `TRACKED_GIT_EXCLUDE_PATTERNS`:
    assert_eq!(
        std::fs::read_to_string(repo.join(".git/info/exo_base_rev"))
            .unwrap()
            .trim(),
        base_sha
    );
    let exclude_txt = std::fs::read_to_string(repo.join(".git/info/exclude")).unwrap();
    for &pat in TRACKED_GIT_EXCLUDE_PATTERNS {
        assert!(
            exclude_txt.lines().any(|l| l.trim() == pat),
            "missing pattern {pat:?} in .git/info/exclude"
        );
    }
    assert!(
        !exclude_txt.lines().any(|l| l.trim() == "coverage/" || l.trim() == "*.out"),
        "must never inject un-anchored coverage/ or *.out exclude patterns"
    );
}

fn root_file(repo: &Path, rel: &str) -> std::path::PathBuf {
    repo.join(rel)
}

#[tokio::test]
async fn guest_cli_and_rust_export_a_clean_root_even_with_unmerged_children() {
    let guest_bin = env!("CARGO_BIN_EXE_portia-exo-guest");
    let tmp = tempfile::tempdir().expect("tempdir");
    let _sandbox_witness = portia_sandbox::DisposableSandboxDir::from_tempdir(&tmp).expect("sandbox");
    let repo = tmp.path();
    let base_sha = init_sample_git_repo(repo);

    let repo_sb = portia_sandbox::DisposableSandboxDir::from_tempdir(&tmp).expect("sandbox");
    let reset_sha = preinit_reset_workspace(&repo_sb, Some(&base_sha)).expect("preinit_reset");
    assert_eq!(reset_sha.as_str(), base_sha);

    let mut sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(repo_sb),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .expect("init colocated jj sandbox");

    let child_a = ActorId::new("impl/a").unwrap();
    let child_b = ActorId::new("impl/b").unwrap();
    let spawned_a = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_a,
            WorkspaceLease {
                actor_id: child_a.clone(),
                owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                    WorkspaceRelPath::new("src/a.py").unwrap(),
                    WorkspaceRelPath::new("debug_helper.py").unwrap(),
                ])),
                read_only: false,
            },
        )
        .await
        .expect("spawn child_a");
    let spawned_b = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_b,
            WorkspaceLease {
                actor_id: child_b.clone(),
                owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                    WorkspaceRelPath::new("src/b.py").unwrap(),
                    WorkspaceRelPath::new("tests/golden.out").unwrap(),
                ])),
                read_only: false,
            },
        )
        .await
        .expect("spawn child_b");

    // Mutate inside child workspaces (`root` remains 100% clean!), including legitimate
    // `debug_helper.py` and `tests/golden.out` files plus a binary `.bin` blob that must be skipped:
    let ws_a = Path::new(&spawned_a.workspace_rel_dir);
    std::fs::write(ws_a.join("src/a.py"), "def calc_a():\n    return 42\n").unwrap();
    std::fs::write(ws_a.join("debug_helper.py"), "DEBUG_FLAG = True\n").unwrap();
    std::fs::write(ws_a.join("binary.dat"), b"has\0nul\0bytes").unwrap();
    sb.select_actor(&child_a).unwrap();
    sb.track_workspace_paths(&[
        WorkspaceRelPath::new("debug_helper.py").unwrap(),
        WorkspaceRelPath::new("binary.dat").unwrap(),
    ])
    .await
    .unwrap();

    let ws_b = Path::new(&spawned_b.workspace_rel_dir);
    std::fs::write(ws_b.join("src/b.py"), "def calc_b():\n    return 99\n").unwrap();
    std::fs::create_dir_all(ws_b.join("tests")).unwrap();
    std::fs::write(ws_b.join("tests/golden.out"), "expected=99\n").unwrap();
    sb.select_actor(&child_b).unwrap();
    sb.track_workspace_paths(&[WorkspaceRelPath::new("tests/golden.out").unwrap()])
        .await
        .unwrap();

    // Critical regression check: call `finalize_to_git_head()` while root `@` is clean!
    sb.select_actor(&ActorId::root()).unwrap();
    let finalized_head = sb
        .finalize_to_git_head()
        .await
        .expect("finalize_to_git_head on clean root");
    assert_eq!(finalized_head, base_sha);

    // A clean root stays clean while each child still owns its edits.
    let direct_export =
        export_clean_workspace_patch(repo, Some(&base_sha)).expect("export_clean_workspace_patch");
    assert_eq!(direct_export.origin, PatchExportOrigin::FinalizedRootCommit);
    assert!(direct_export.unified_diff.is_empty());
    assert!(ws_a.join("debug_helper.py").is_file());
    assert!(ws_b.join("tests/golden.out").is_file());

    // 2. CLI `portia-exo-guest export-clean-patch` returns identical JSON `ExportedWorkspacePatch`:
    let cli_out = Command::new(guest_bin)
        .args([
            "export-clean-patch",
            "--workspace-root",
            repo.to_str().unwrap(),
            "--base-rev",
            &base_sha,
        ])
        .output()
        .expect("run export-clean-patch CLI");
    assert!(
        cli_out.status.success(),
        "export-clean-patch CLI failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_parsed: ExportedWorkspacePatch =
        serde_json::from_slice(&cli_out.stdout).expect("parse ExportedWorkspacePatch JSON");
    assert_eq!(cli_parsed, direct_export);

    // Cleanup `/tmp/exo_ctl/<hash16>` for test hygiene:
    let _ = std::fs::remove_dir_all(exo_control_root_for_repo(repo));
}

#[tokio::test]
async fn guest_cli_archive_replay_roundtrip_exit_44_op_log_restore_and_tar_traversal_guards() {
    let guest_bin = env!("CARGO_BIN_EXE_portia-exo-guest");
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(&repo).unwrap();
    let base_sha = init_sample_git_repo(&repo);

    // 1. Before `.jj` exists, `portia-exo-guest archive-replay` MUST exit with code `44`:
    let missing_jj_out = Command::new(guest_bin)
        .args(["archive-replay", "--workspace-root", repo.to_str().unwrap()])
        .output()
        .expect("archive-replay without .jj");
    assert_eq!(
        missing_jj_out.status.code(),
        Some(i32::from(EXIT_CODE_MISSING_JJ_DIR))
    );

    // 2. Initialize `.jj`, record two turns of edits, and capture `list_local_jj_op_log_ids`:
    let sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(
            portia_sandbox::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .expect("init jj");

    std::fs::write(repo.join("src/a.py"), "def calc_a():\n    return 10\n").unwrap();
    let digest_t1 = sb.tracked_tree_digest().await.expect("digest t1");
    let op_t1 = JjOpId::try_new(&digest_t1.jj_op_id).expect("valid op_t1");

    std::fs::write(repo.join("src/a.py"), "def calc_a():\n    return 20\n").unwrap();
    std::fs::write(repo.join("src/new_mod.py"), "NEW_MOD = True\n").unwrap();
    sb.track_workspace_paths(&[WorkspaceRelPath::new("src/new_mod.py").unwrap()])
        .await
        .unwrap();
    let digest_t2 = sb.tracked_tree_digest().await.expect("digest t2");

    let op_ids = list_local_jj_op_log_ids(&repo);
    assert!(
        op_ids.len() >= 2,
        "expected chronological op log entries, got {op_ids:?}"
    );
    assert_eq!(op_ids.last().unwrap().as_str(), digest_t2.jj_op_id);

    // 3. `portia-exo-guest archive-replay` streams valid `.tar.gz` bytes (`exit 0`) that
    //    `restore_vcs_replay_tar_gz` materializes at the exact `head_op_id` + `@` working tree:
    let archive_cli_out = Command::new(guest_bin)
        .args(["archive-replay", "--workspace-root", repo.to_str().unwrap()])
        .output()
        .expect("archive-replay with .jj");
    assert!(
        archive_cli_out.status.success(),
        "archive-replay failed: {}",
        String::from_utf8_lossy(&archive_cli_out.stderr)
    );
    assert!(!archive_cli_out.stdout.is_empty());

    let direct_bytes = archive_vcs_replay_tar_gz(&repo).expect("direct archive_vcs_replay_tar_gz");
    assert!(!direct_bytes.is_empty());

    let archive_file = tmp.path().join("vcs_replay.jj.tar.gz");
    std::fs::write(&archive_file, &archive_cli_out.stdout).unwrap();

    let restored_ws = tmp.path().join("restored_ws");
    restore_vcs_replay_tar_gz(&archive_file, &restored_ws).expect("restore_vcs_replay_tar_gz");
    assert_eq!(
        std::fs::read_to_string(restored_ws.join("src/a.py")).unwrap(),
        "def calc_a():\n    return 20\n"
    );
    assert_eq!(
        std::fs::read_to_string(restored_ws.join("src/new_mod.py")).unwrap(),
        "NEW_MOD = True\n"
    );
    let restored_ops = list_local_jj_op_log_ids(&restored_ws);
    assert_eq!(restored_ops.last(), op_ids.last());

    // 4. `restore_local_jj_op_and_checkout` rolls `restored_ws` back to `op_t1`, removing post-t1
    //    `src/new_mod.py` and post-t1 untracked file while preserving `.gitignore`d `target/`:
    std::fs::create_dir_all(restored_ws.join("target")).unwrap();
    std::fs::write(restored_ws.join("target/keep.bin"), b"keep").unwrap();
    std::fs::write(restored_ws.join("post_t1_untracked.txt"), "remove on op restore\n").unwrap();

    restore_local_jj_op_and_checkout(&restored_ws, &op_t1)
        .expect("restore_local_jj_op_and_checkout to op_t1");
    assert_eq!(
        std::fs::read_to_string(restored_ws.join("src/a.py")).unwrap(),
        "def calc_a():\n    return 10\n"
    );
    assert!(!restored_ws.join("src/new_mod.py").exists());
    assert!(!restored_ws.join("post_t1_untracked.txt").exists());
    assert!(restored_ws.join("target/keep.bin").is_file());

    // 5. Reject malicious tar archives containing escaping symlinks or missing `.jj/`:
    let bad_symlink_tar = tmp.path().join("bad_symlink.tar.gz");
    {
        let f = File::create(&bad_symlink_tar).unwrap();
        let mut builder = tar::Builder::new(GzEncoder::new(f, Compression::fast()));
        let mut dir_hdr = tar::Header::new_gnu();
        dir_hdr.set_entry_type(tar::EntryType::Directory);
        dir_hdr.set_size(0);
        dir_hdr.set_mode(0o755);
        dir_hdr.set_cksum();
        builder
            .append_data(&mut dir_hdr, ".jj/", &b""[..])
            .unwrap();

        let mut sym_hdr = tar::Header::new_gnu();
        sym_hdr.set_entry_type(tar::EntryType::Symlink);
        sym_hdr.set_size(0);
        sym_hdr.set_mode(0o777);
        builder
            .append_link(&mut sym_hdr, "sub/escape_link", Path::new("../../etc/passwd"))
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
    }
    let bad_dest = tmp.path().join("bad_dest");
    let sym_err = restore_vcs_replay_tar_gz(&bad_symlink_tar, &bad_dest)
        .expect_err("escaping relative symlink must be rejected before unpack");
    assert!(
        sym_err.contains("escaping symlink"),
        "unexpected error: {sym_err}"
    );
    assert!(!bad_dest.exists());

    let _ = std::fs::remove_dir_all(exo_control_root_for_repo(&repo));
}

#[test]
fn disposable_sandbox_dir_clones_operator_repo_untouched_rejects_unmarked_dirs_and_anchors_none_base_rev_to_head()
{
    use portia_sandbox::{
        preinit_reset_workspace, DisposableSandboxDir, FlightWorkspaceSource,
        EXO_SANDBOX_SENTINEL_FILENAME,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let operator_repo = tmp.path().join("operator_checkout");
    std::fs::create_dir_all(&operator_repo).unwrap();
    let _ = init_sample_git_repo(&operator_repo);
    std::fs::write(operator_repo.join("src/feature.py"), "VERSION = 1\n").unwrap();
    run_git(&operator_repo, &["add", "src/feature.py"]);
    run_git(&operator_repo, &["commit", "-m", "c1 feature"]);
    let rev_c1 = run_git(&operator_repo, &["rev-parse", "HEAD"]);

    // Plant a stale `.git/info/exo_base_rev` pointing to older commit `c1`, then advance `HEAD`
    // to `c2` and leave uncommitted operator WIP in the working copy (`S-1`):
    std::fs::create_dir_all(operator_repo.join(".git/info")).unwrap();
    std::fs::write(
        operator_repo.join(".git/info/exo_base_rev"),
        format!("{rev_c1}\n"),
    )
    .unwrap();
    std::fs::write(operator_repo.join("src/feature.py"), "VERSION = 2\n").unwrap();
    run_git(&operator_repo, &["add", "src/feature.py"]);
    run_git(&operator_repo, &["commit", "-m", "advance to c2"]);
    let rev_c2 = run_git(&operator_repo, &["rev-parse", "HEAD"]);
    assert_ne!(rev_c1, rev_c2);
    std::fs::write(
        operator_repo.join("operator_uncommitted_wip.txt"),
        "precious operator notes\n",
    )
    .unwrap();

    // 1. Unmarked operator checkouts cannot be opened as `DisposableSandboxDir` or overwritten in place:
    assert!(
        DisposableSandboxDir::open_existing(&operator_repo).is_err(),
        "unmarked operator checkout must be rejected by DisposableSandboxDir::open_existing"
    );
    assert!(
        DisposableSandboxDir::clone_from_source_repo(&operator_repo, &operator_repo).is_err(),
        "in-place clone onto source repo must be rejected"
    );

    // 2. Clone into `<run_dir>/workspace` via `FlightWorkspaceSource::SourceRepoToClone` and run
    //    `preinit_reset_workspace(..., None)`:
    let run_ws = tmp.path().join("flight_run/workspace");
    let sandbox = DisposableSandboxDir::from_flight_workspace_source(
        &FlightWorkspaceSource::SourceRepoToClone(operator_repo.clone()),
        &run_ws,
    )
    .expect("clone disposable sandbox");
    let anchored_sha =
        preinit_reset_workspace(&sandbox, None).expect("preinit_reset_workspace with None base");

    // 3. `None` base rev anchors cleanly to cloned `HEAD` (`c2`), NOT stale `exo_base_rev` (`c1`):
    assert_eq!(anchored_sha.as_str(), rev_c2);
    assert_eq!(
        std::fs::read_to_string(run_ws.join("src/feature.py")).unwrap(),
        "VERSION = 2\n"
    );
    assert!(
        !run_ws.join("operator_uncommitted_wip.txt").exists(),
        "cloned disposable sandbox must clean untracked files"
    );
    assert!(run_ws.join(EXO_SANDBOX_SENTINEL_FILENAME).is_file());

    // 4. Operator's source checkout remains 100% untouched:
    assert_eq!(
        std::fs::read_to_string(operator_repo.join("operator_uncommitted_wip.txt")).unwrap(),
        "precious operator notes\n"
    );
    assert!(!operator_repo.join(EXO_SANDBOX_SENTINEL_FILENAME).exists());
    assert!(!operator_repo.join(".jj").exists());
    assert_eq!(run_git(&operator_repo, &["rev-parse", "HEAD"]), rev_c2);

    // 5. CLI `portia-exo-guest preinit-reset` rejects unmarked checkouts, forged sentinels copied
    //    from `run_ws`, and linked Git worktrees before touching host state (`[R2-01]`):
    let guest_bin = env!("CARGO_BIN_EXE_portia-exo-guest");
    let unmarked_cli = Command::new(guest_bin)
        .args([
            "preinit-reset",
            "--workspace-root",
            operator_repo.to_str().unwrap(),
        ])
        .output()
        .expect("guest preinit-reset on unmarked repo");
    assert!(!unmarked_cli.status.success());

    let forged_repo = tmp.path().join("forged_sentinel_repo");
    std::fs::create_dir_all(&forged_repo).unwrap();
    let _ = init_sample_git_repo(&forged_repo);
    std::fs::copy(
        run_ws.join(EXO_SANDBOX_SENTINEL_FILENAME),
        forged_repo.join(EXO_SANDBOX_SENTINEL_FILENAME),
    )
    .unwrap();
    let forged_cli = Command::new(guest_bin)
        .args([
            "preinit-reset",
            "--workspace-root",
            forged_repo.to_str().unwrap(),
        ])
        .output()
        .expect("guest preinit-reset on forged sentinel");
    assert!(
        !forged_cli.status.success(),
        "forged sentinel from another path must fail closed in portia-exo-guest CLI"
    );

    let linked_wt = tmp.path().join("linked_wt_cli");
    run_git(
        &operator_repo,
        &[
            "worktree",
            "add",
            "-b",
            "feat/cli-wt",
            linked_wt.to_str().unwrap(),
        ],
    );
    let wt_cli = Command::new(guest_bin)
        .args([
            "preinit-reset",
            "--workspace-root",
            linked_wt.to_str().unwrap(),
        ])
        .output()
        .expect("guest preinit-reset on linked worktree");
    assert!(!wt_cli.status.success());
    assert_eq!(run_git(&operator_repo, &["rev-parse", "HEAD"]), rev_c2);

    // 6. `jj` v0.35 CLI auto-migrates `.jj/repo/config.toml` -> `~/.config/jj/repos/<hex>/config.toml`:
    //    verify owned sandboxes heal that exact symlink back to a regular file while still rejecting
    //    arbitrary `.jj/repo/config.toml -> /etc/passwd` targets!
    #[cfg(unix)]
    {
        use portia_sandbox::{
            verify_sandbox_vcs_ownership, DisposableSandboxDir, InProcessGuestPort, JjSandbox,
            WorkspaceLease,
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let sb_port =
            InProcessGuestPort::new(DisposableSandboxDir::open_existing(&run_ws).unwrap());
        let sb = rt
            .block_on(JjSandbox::init_or_attach(sb_port, WorkspaceLease::default()))
            .expect("init jj sandbox on run_ws");
        let cfg_file = run_ws.join(".jj/repo/config.toml");
        if cfg_file.exists() || std::fs::symlink_metadata(&cfg_file).is_ok() {
            std::fs::remove_file(&cfg_file).unwrap();
        }
        std::os::unix::fs::symlink(
            "/root/.config/jj/repos/5b421360d0779dff244a/config.toml",
            &cfg_file,
        )
        .unwrap();
        rt.block_on(sb.tracked_tree_digest())
            .expect("jj-migrated config.toml symlink must heal cleanly in owned sandbox");
        let healed_meta = std::fs::symlink_metadata(&cfg_file).unwrap();
        assert!(healed_meta.file_type().is_file() && !healed_meta.file_type().is_symlink());

        std::fs::remove_file(&cfg_file).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", &cfg_file).unwrap();
        assert!(
            verify_sandbox_vcs_ownership(&run_ws).is_err(),
            "arbitrary /etc/passwd symlink at .jj/repo/config.toml must still fail closed"
        );
    }
}
