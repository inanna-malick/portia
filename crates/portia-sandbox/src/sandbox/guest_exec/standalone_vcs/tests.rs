use super::patch_export::MAX_PATCH_BLOB_BYTES;
use super::*;
use crate::sandbox::{exo_control_root_for_repo, InProcessGuestPort, JjSandbox};
use crate::types::{ActorId, NonEmptyVec, OwnedPathSet, TurnId, WorkspaceLease, WorkspaceRelPath};
use jj_lib::ref_name::WorkspaceNameBuf;
use jj_lib::workspace::default_working_copy_factory;
use portia_core::{JjOpId, PatchExportOrigin};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

fn git_cmd(repo: &Path, args: &[&str]) -> String {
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

fn add_test_for_source(root: &Path, relative_source: &str) {
    std::fs::write(root.join("test_workspace.py"), format!(
        "import unittest\nfrom pathlib import Path\nclass SourceTests(unittest.TestCase):\n    def test_source(self):\n        self.assertIn('pub fn', Path('{relative_source}').read_text())\n"
    )).unwrap();
}

fn unittest_argv() -> NonEmptyVec<String> {
    NonEmptyVec::from_head_tail("python3".to_string(), ["-m", "unittest", "test_workspace"].map(String::from))
}

fn snapshot_tree_bytes(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    if !root.exists() {
        return out;
    }
    for entry_res in walkdir::WalkDir::new(root).follow_links(false) {
        let entry = entry_res.expect("walkdir entry");
        let p = entry.path();
        if p == root {
            continue;
        }
        let rel = p
            .strip_prefix(root)
            .expect("strip_prefix")
            .to_string_lossy()
            .into_owned();
        let ft = entry.file_type();
        if ft.is_symlink() {
            let link = std::fs::read_link(p).expect("read_link");
            out.insert(
                format!("symlink:{rel}"),
                link.to_string_lossy().as_bytes().to_vec(),
            );
        } else if ft.is_file() {
            out.insert(format!("file:{rel}"), std::fs::read(p).expect("read file"));
        } else if ft.is_dir() {
            out.insert(format!("dir:{rel}"), Vec::new());
        }
    }
    out
}

#[test]
fn sanitize_unified_git_patch_allows_rst_context_underline_and_rejects_added_conflict_markers() {
    let control_patch = concat!(
        "diff --git a/docs/api.py b/docs/api.py\n",
        "index 1111111..2222222 100644\n",
        "--- a/docs/api.py\n",
        "+++ b/docs/api.py\n",
        "@@ -1,6 +1,7 @@\n",
        " def compute():\n",
        "     \"\"\"Summary\n",
        " =======\n",
        " <<<<<<< fixture_in_context\n",
        "     \"\"\"\n",
        "-    return 1\n",
        "+    return 2\n",
    );
    let kept = sanitize_unified_git_patch(control_patch.as_bytes());
    assert_eq!(String::from_utf8_lossy(&kept), control_patch);

    for (added, reject) in [
        ("+=======\n", false),
        ("+<<<<<<< HEAD\n", false),
        ("+>>>>>>> branch\n", false),
        ("+<<<<<<< HEAD\n+local\n+=======\n+remote\n+>>>>>>> branch\n", true),
        ("+<<<<<<< Conflict 1 of 1\n+%%%%%%% Changes from base to side #1\n++++++++ Contents of side #2\n+>>>>>>> Conflict 1 of 1 ends\n", true),
        ("+<<<<<<< HEAD\n@@ -22,0 +22,2 @@\n+=======\n+>>>>>>> branch\n", false),
    ] {
        let patch = format!("diff --git a/doc b/doc\n--- a/doc\n+++ b/doc\n@@ -0,0 +1,3 @@\n{added}");
        assert_eq!(sanitize_unified_git_patch(patch.as_bytes()).is_empty(), reject, "{added}");
    }

}

#[tokio::test]
async fn grading_nonempty_root_excludes_all_unmerged_child_edits() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git_cmd(&repo, &["init", "-b", "main"]);
    std::fs::write(repo.join("src/a.rs"), "pub fn a() -> i32 { 1 }\n").unwrap();
    std::fs::write(repo.join("src/b.rs"), "pub fn b() -> i32 { 2 }\n").unwrap();
    std::fs::write(repo.join("src/c.rs"), "pub fn c() -> i32 { 3 }\n").unwrap();
    add_test_for_source(&repo, "src/a.rs");
    git_cmd(&repo, &["add", "."]);
    git_cmd(&repo, &["commit", "-m", "base"]);
    let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);
    let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();

    let mut sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(repo_sb),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .unwrap();

    std::fs::write(repo.join("src/a.rs"), "pub fn a() -> i32 { 10 }\n").unwrap();
    let _ = sb
        .seal_checkpoint(
            TurnId(0),
            "@scaffold a.rs",
            &unittest_argv(),
        )
        .await
        .unwrap();

    let child_b = ActorId::new("impl/b").unwrap();
    let spawned_b = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_b,
            WorkspaceLease {
                actor_id: child_b.clone(),
                owned_paths: OwnedPathSet::Prefixes(BTreeSet::from([
                    WorkspaceRelPath::new("src/b.rs").unwrap(),
                ])),
                read_only: false,
            },
        )
        .await
        .unwrap();

    let child_c = ActorId::new("impl/c").unwrap();
    let spawned_c = sb
        .spawn_child_workspace(
            &ActorId::root(),
            &child_c,
            WorkspaceLease {
                actor_id: child_c.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .unwrap();

    std::fs::write(
        Path::new(&spawned_b.workspace_rel_dir).join("src/b.rs"),
        "pub fn b() -> i32 { 20 }\n",
    )
    .unwrap();
    std::fs::write(
        Path::new(&spawned_c.workspace_rel_dir).join("src/c.rs"),
        "pub fn c() -> i32 { 30 }\n",
    )
    .unwrap();
    std::fs::write(
        Path::new(&spawned_c.workspace_rel_dir).join("src/a.rs"),
        "pub fn a() -> i32 { 999 }\n",
    )
    .unwrap();

    sb.select_actor(&ActorId::root()).unwrap();
    let finalized_head = sb.finalize_to_git_head().await.unwrap();
    assert_ne!(finalized_head, base_sha);

    let exported = export_clean_workspace_patch(&repo, Some(&base_sha)).unwrap();
    assert_eq!(
        exported.origin,
        PatchExportOrigin::FinalizedRootCommit
    );
    let diff_str = String::from_utf8(exported.unified_diff.clone()).unwrap();
    assert!(diff_str.contains("+pub fn a() -> i32 { 10 }"));
    assert!(
        !diff_str.contains("999"),
        "conflicting child edit on root-modified src/a.rs must be skipped"
    );
    assert!(!diff_str.contains("+pub fn b() -> i32 { 20 }"));
    assert!(!diff_str.contains("+pub fn c() -> i32 { 30 }"));

    let verify_dir = tmp.path().join("verify_apply");
    copy_dir_recursive_preserving_symlinks(&repo, &verify_dir).unwrap();
    let verify_sb = DisposableSandboxDir::in_tempdir(&tmp, &verify_dir).unwrap();
    preinit_reset_workspace(&verify_sb, Some(&base_sha)).unwrap();
    let patch_path = tmp.path().join("root.patch");
    std::fs::write(&patch_path, &exported.unified_diff).unwrap();
    git_cmd(&verify_dir, &["apply", patch_path.to_str().unwrap()]);
    assert_eq!(
        std::fs::read_to_string(verify_dir.join("src/a.rs")).unwrap(),
        "pub fn a() -> i32 { 10 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(verify_dir.join("src/b.rs")).unwrap(),
        "pub fn b() -> i32 { 2 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(verify_dir.join("src/c.rs")).unwrap(),
        "pub fn c() -> i32 { 3 }\n"
    );

    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&repo));
    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&verify_dir));
}

#[cfg(unix)]
#[test]
fn preinit_reset_preserves_symlinked_venv_and_cleans_readonly_untracked_dirs_and_jj() {
    use std::os::unix::fs::PermissionsExt as _;

    let tmp = tempfile::tempdir().unwrap();
    let ext_venv = tmp.path().join("opt_venv/bin");
    let ext_nm = tmp.path().join("opt_nm/pkg");
    std::fs::create_dir_all(&ext_venv).unwrap();
    std::fs::create_dir_all(&ext_nm).unwrap();
    std::fs::write(ext_venv.join("python"), "#!/bin/sh\n").unwrap();
    std::fs::write(ext_nm.join("index.js"), "module.exports = 1;\n").unwrap();

    let repo = tmp.path().join("app");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git_cmd(&repo, &["init", "-b", "main"]);
    std::fs::write(repo.join(".gitignore"), ".venv/\nnode_modules/\n").unwrap();
    std::fs::write(repo.join("src/main.py"), "X = 1\n").unwrap();
    git_cmd(&repo, &["add", "."]);
    git_cmd(&repo, &["commit", "-m", "init"]);
    let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);

    std::os::unix::fs::symlink(tmp.path().join("opt_venv"), repo.join(".venv")).unwrap();
    std::os::unix::fs::symlink(tmp.path().join("opt_nm"), repo.join("node_modules")).unwrap();
    std::os::unix::fs::symlink("src/main.py", repo.join("untracked_link.py")).unwrap();

    let ro_dir = repo.join("readonly_untracked/sub");
    std::fs::create_dir_all(&ro_dir).unwrap();
    let ro_file = ro_dir.join("locked.txt");
    std::fs::write(&ro_file, "locked\n").unwrap();
    std::fs::set_permissions(&ro_file, std::fs::Permissions::from_mode(0o444)).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    std::fs::set_permissions(
        repo.join("readonly_untracked"),
        std::fs::Permissions::from_mode(0o555),
    )
    .unwrap();

    let jj_ro = repo.join(".jj/repo");
    std::fs::create_dir_all(&jj_ro).unwrap();
    std::fs::write(jj_ro.join("op"), "state").unwrap();
    std::fs::set_permissions(&jj_ro, std::fs::Permissions::from_mode(0o555)).unwrap();
    std::fs::set_permissions(repo.join(".jj"), std::fs::Permissions::from_mode(0o555)).unwrap();

    let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    let reset = preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();
    assert_eq!(reset.as_str(), base_sha);

    assert!(
        std::fs::symlink_metadata(repo.join(".venv"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "symlinked .venv must survive preinit_reset_workspace"
    );
    assert!(repo.join(".venv/bin/python").is_file());
    assert!(
        std::fs::symlink_metadata(repo.join("node_modules"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "symlinked node_modules must survive preinit_reset_workspace"
    );
    assert!(repo.join("node_modules/pkg/index.js").is_file());
    assert!(
        std::fs::symlink_metadata(repo.join("untracked_link.py")).is_err(),
        "non-ignored untracked symlink must be cleaned"
    );
    assert!(
        !repo.join("readonly_untracked").exists(),
        "0555/0444 untracked directory must be chmodded and removed"
    );
    assert!(!repo.join(".jj").exists(), "read-only .jj must be removed");
}

#[cfg(unix)]
#[test]
fn posix_120000_symlink_diff_typechange_and_reset_roundtrip_plus_oversized_base_guard() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("sym_repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    git_cmd(&repo, &["init", "-b", "main"]);
    std::fs::write(repo.join("src/target_a.txt"), "alpha\n").unwrap();
    std::fs::write(repo.join("src/target_b.txt"), "beta\n").unwrap();
    std::fs::write(repo.join("src/file_to_sym.txt"), "was regular file\n").unwrap();
    std::os::unix::fs::symlink("target_a.txt", repo.join("src/sym_to_file.txt")).unwrap();
    std::os::unix::fs::symlink("target_a.txt", repo.join("src/sym_retarget.txt")).unwrap();
    let huge_base = "x\n".repeat((MAX_PATCH_BLOB_BYTES / 2) + 1024);
    std::fs::write(repo.join("src/huge.txt"), &huge_base).unwrap();
    git_cmd(&repo, &["add", "."]);
    git_cmd(&repo, &["commit", "-m", "base with symlinks and huge blob"]);
    let base_sha = git_cmd(&repo, &["rev-parse", "HEAD"]);

    let apply_clone = tmp.path().join("apply_clone");
    copy_dir_recursive_preserving_symlinks(&repo, &apply_clone).unwrap();

    std::fs::remove_file(repo.join("src/file_to_sym.txt")).unwrap();
    std::os::unix::fs::symlink("target_b.txt", repo.join("src/file_to_sym.txt")).unwrap();
    std::fs::remove_file(repo.join("src/sym_to_file.txt")).unwrap();
    std::fs::write(repo.join("src/sym_to_file.txt"), "now regular file\n").unwrap();
    std::fs::remove_file(repo.join("src/sym_retarget.txt")).unwrap();
    std::os::unix::fs::symlink("target_b.txt", repo.join("src/sym_retarget.txt")).unwrap();
    std::os::unix::fs::symlink("target_a.txt", repo.join("src/added_sym.txt")).unwrap();
    std::fs::write(repo.join("src/huge.txt"), "small replacement\n").unwrap();

    let exported = export_clean_workspace_patch(&repo, Some(&base_sha)).unwrap();
    let diff_str = String::from_utf8(exported.unified_diff.clone()).unwrap();
    assert!(diff_str.contains("deleted file mode 100644"));
    assert!(diff_str.contains("new file mode 120000"));
    assert!(diff_str.contains("deleted file mode 120000"));
    assert!(diff_str.contains("new file mode 100644"));
    assert!(
        !diff_str.contains("src/huge.txt"),
        "oversized base blob must be skipped before TextDiff"
    );

    let patch_file = tmp.path().join("sym.patch");
    std::fs::write(&patch_file, &exported.unified_diff).unwrap();
    git_cmd(&apply_clone, &["apply", patch_file.to_str().unwrap()]);
    assert_eq!(
        std::fs::read_link(apply_clone.join("src/file_to_sym.txt")).unwrap(),
        Path::new("target_b.txt")
    );
    assert!(
        std::fs::symlink_metadata(apply_clone.join("src/sym_to_file.txt"))
            .unwrap()
            .file_type()
            .is_file()
    );
    assert_eq!(
        std::fs::read_to_string(apply_clone.join("src/sym_to_file.txt")).unwrap(),
        "now regular file\n"
    );
    assert_eq!(
        std::fs::read_link(apply_clone.join("src/sym_retarget.txt")).unwrap(),
        Path::new("target_b.txt")
    );
    assert_eq!(
        std::fs::read_link(apply_clone.join("src/added_sym.txt")).unwrap(),
        Path::new("target_a.txt")
    );

    let repo_sb = DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap();
    preinit_reset_workspace(&repo_sb, Some(&base_sha)).unwrap();
    assert_eq!(
        std::fs::read_to_string(repo.join("src/target_b.txt")).unwrap(),
        "beta\n",
        "preinit_reset must unlink stale symlink before restoring regular file"
    );
    assert!(
        std::fs::symlink_metadata(repo.join("src/file_to_sym.txt"))
            .unwrap()
            .file_type()
            .is_file()
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/file_to_sym.txt")).unwrap(),
        "was regular file\n"
    );
    assert_eq!(
        std::fs::read_link(repo.join("src/sym_to_file.txt")).unwrap(),
        Path::new("target_a.txt")
    );
    assert_eq!(
        std::fs::read_link(repo.join("src/sym_retarget.txt")).unwrap(),
        Path::new("target_a.txt")
    );
    assert!(std::fs::symlink_metadata(repo.join("src/added_sym.txt")).is_err());
}

#[tokio::test]
async fn restore_vcs_replay_tar_gz_clears_stale_op_heads_over_existing_jj_workspace() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    git_cmd(&repo, &["init", "-b", "main"]);
    std::fs::write(repo.join("state.txt"), "base\n").unwrap();
    git_cmd(&repo, &["add", "."]);
    git_cmd(&repo, &["commit", "-m", "base"]);

    let port = InProcessGuestPort::new(DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap());
    let sb = JjSandbox::init_or_attach(port, WorkspaceLease::default())
        .await
        .unwrap();
    std::fs::write(repo.join("state.txt"), "archived_op_a\n").unwrap();
    let dig_a = sb.tracked_tree_digest().await.unwrap();
    let archive_bytes = archive_vcs_replay_tar_gz(&repo).unwrap();
    let archive_path = tmp.path().join("vcs_replay.jj.tar.gz");
    std::fs::write(&archive_path, &archive_bytes).unwrap();

    std::fs::write(repo.join("state.txt"), "stale_op_b\n").unwrap();
    let dig_b = sb.tracked_tree_digest().await.unwrap();
    assert_ne!(dig_a.jj_op_id, dig_b.jj_op_id);
    let op_heads_dir = repo.join(".jj/repo/op_heads/heads");
    std::fs::write(op_heads_dir.join("0000000000000000"), b"").unwrap();
    std::fs::write(op_heads_dir.join("ffffffffffffffff"), b"").unwrap();

    restore_vcs_replay_tar_gz(&archive_path, &repo).unwrap();

    let heads: Vec<String> = std::fs::read_dir(&op_heads_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(
        heads,
        vec![dig_a.jj_op_id],
        "restore_vcs_replay_tar_gz must clear stale op_heads before unpacking"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("state.txt")).unwrap(),
        "archived_op_a\n"
    );
    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&repo));
}

#[cfg(unix)]
#[tokio::test]
async fn linked_git_worktree_clone_reset_jj_finalize_and_fork_preserve_host_worktree_byte_for_byte()
{
    let tmp = tempfile::tempdir().unwrap();
    let main_repo = tmp.path().join("main_repo");
    std::fs::create_dir_all(main_repo.join("src/target")).unwrap();
    std::fs::create_dir_all(main_repo.join("submod")).unwrap();
    git_cmd(&main_repo, &["init", "-b", "main"]);
    std::fs::write(main_repo.join(".gitignore"), "/target/\n").unwrap();
    std::fs::write(
        main_repo.join("src/lib.rs"),
        "pub fn answer() -> i32 { 1 }\n",
    )
    .unwrap();
    std::fs::write(
        main_repo.join("src/target/nested_src.rs"),
        "pub const NESTED: usize = 7;\n",
    )
    .unwrap();
    std::fs::write(
        main_repo.join("submod/helper.rs"),
        "pub fn helper() -> i32 { 5 }\n",
    )
    .unwrap();
    std::os::unix::fs::symlink("lib.rs", main_repo.join("src/rel_link.rs")).unwrap();
    add_test_for_source(&main_repo, "src/lib.rs");
    git_cmd(&main_repo, &["add", "."]);
    git_cmd(&main_repo, &["commit", "-m", "c1 base on main"]);
    let main_base_sha = git_cmd(&main_repo, &["rev-parse", "HEAD"]);

    // Create a linked Git worktree (`<linked_wt>/.git` is a `gitdir:` regular file!).
    let linked_wt = tmp.path().join("linked_wt");
    git_cmd(
        &main_repo,
        &[
            "worktree",
            "add",
            "-b",
            "feat/linked-branch",
            linked_wt.to_str().unwrap(),
        ],
    );
    std::fs::create_dir_all(linked_wt.join(".venv/bin")).unwrap();
    std::os::unix::fs::symlink(tmp.path(), linked_wt.join(".venv/bin/python")).unwrap();
    let dot_git_meta = std::fs::symlink_metadata(linked_wt.join(".git")).unwrap();
    assert!(
        dot_git_meta.file_type().is_file() && !dot_git_meta.file_type().is_symlink(),
        "linked worktree .git must be a regular gitdir pointer file"
    );

    // Advance linked worktree by 1 commit (`wt_head_sha`), then stage an uncommitted edit in
    // `<linked_wt>`'s Git index, make an unstaged edit on disk, add a submodule `.git` pointer
    // file, and populate a multi-KB `target/huge_dummy.bin` artifact at top level.
    std::fs::write(
        linked_wt.join("src/lib.rs"),
        "pub fn answer() -> i32 { 2 }\n",
    )
    .unwrap();
    git_cmd(&linked_wt, &["add", "src/lib.rs"]);
    git_cmd(&linked_wt, &["commit", "-m", "c2 linked branch commit"]);
    let wt_head_sha = git_cmd(&linked_wt, &["rev-parse", "HEAD"]);
    assert_ne!(main_base_sha, wt_head_sha);

    std::fs::write(
        linked_wt.join("src/lib.rs"),
        "pub fn answer() -> i32 { 300 /* staged in host index */ }\n",
    )
    .unwrap();
    git_cmd(&linked_wt, &["add", "src/lib.rs"]);
    std::fs::write(
        linked_wt.join("src/lib.rs"),
        "pub fn answer() -> i32 { 400 /* unstaged host working tree */ }\n",
    )
    .unwrap();
    std::fs::write(
        linked_wt.join("submod/.git"),
        format!(
            "gitdir: {}\n",
            main_repo.join(".git/modules/submod").display()
        ),
    )
    .unwrap();
    std::fs::create_dir_all(linked_wt.join("target/debug")).unwrap();
    std::fs::write(linked_wt.join("target/huge_dummy.bin"), vec![0xABu8; 65_536]).unwrap();

    let wt_admin_dir = main_repo.join(".git/worktrees/linked_wt");
    assert!(wt_admin_dir.is_dir());
    let before_linked_tree = snapshot_tree_bytes(&linked_wt);
    let before_wt_index = std::fs::read(wt_admin_dir.join("index")).unwrap();
    let before_wt_head = std::fs::read(wt_admin_dir.join("HEAD")).unwrap();
    let before_main_refs = snapshot_tree_bytes(&main_repo.join(".git/refs"));
    let before_packed_refs = std::fs::read(main_repo.join(".git/packed-refs")).ok();

    // Direct open/attach onto `<linked_wt>` MUST fail closed even if someone tried `in_tempdir`!
    assert!(
        DisposableSandboxDir::in_tempdir(&tmp, &linked_wt).is_err(),
        "linked worktree with `.git` pointer file must be rejected by in_tempdir"
    );
    assert!(
        verify_sandbox_vcs_ownership(&linked_wt).is_err(),
        "linked worktree must be rejected by verify_sandbox_vcs_ownership"
    );

    // Clone `<linked_wt>` into standalone `<sandbox_ws>`:
    let sandbox_ws = tmp.path().join("sandbox_ws");
    let sandbox =
        DisposableSandboxDir::clone_from_source_repo(&linked_wt, &sandbox_ws).expect("clone");
    verify_sandbox_vcs_ownership(&sandbox_ws).expect("standalone ownership verified");

    let sb_git_meta = std::fs::symlink_metadata(sandbox_ws.join(".git")).unwrap();
    assert!(sb_git_meta.file_type().is_dir() && !sb_git_meta.file_type().is_symlink());
    assert!(!sandbox_ws.join(".git/commondir").exists());
    assert!(!sandbox_ws.join(".git/objects/info/alternates").exists());
    assert!(!sandbox_ws.join("target/huge_dummy.bin").exists());
    assert!(!sandbox_ws.join(".venv").exists());
    assert!(
        sandbox_ws.join("src/target/nested_src.rs").is_file(),
        "nested non-root src/target must still be copied"
    );
    assert!(
        !sandbox_ws.join("submod/.git").exists(),
        "nested submodule `.git` pointer file must be stripped"
    );
    assert!(sandbox_ws.join("submod/helper.rs").is_file());

    let receipt: ExoSandboxSentinelV2 =
        serde_json::from_slice(&std::fs::read(sandbox_ws.join(EXO_SANDBOX_SENTINEL_FILENAME)).unwrap())
            .expect("parse v2 sentinel JSON");
    assert_eq!(receipt.schema, EXO_SANDBOX_SENTINEL_SCHEMA_V2);
    assert_eq!(
        Path::new(&receipt.canonical_sandbox_root),
        sandbox_ws.canonicalize().unwrap()
    );

    // Run `preinit_reset_workspace` -> `op_init_or_attach` -> edit + commit (`op_t1`) -> edit + commit + `FinalizeToGitHead`:
    let anchored_sha = preinit_reset_workspace(&sandbox, None).expect("preinit_reset");
    assert_eq!(anchored_sha.as_str(), wt_head_sha);
    assert_eq!(
        std::fs::read_to_string(sandbox_ws.join("src/lib.rs")).unwrap(),
        "pub fn answer() -> i32 { 2 }\n"
    );

    let mut jj_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(sandbox),
        WorkspaceLease::default(),
    )
    .await
    .expect("JjSandbox::init_or_attach");

    std::fs::write(
        sandbox_ws.join("src/lib.rs"),
        "pub fn answer() -> i32 { 42 }\n",
    )
    .unwrap();
    let _ = jj_sb
        .seal_checkpoint(
            TurnId(0),
            "set answer to 42",
            &unittest_argv(),
        )
        .await
        .unwrap();
    let dig_t1 = jj_sb.tracked_tree_digest().await.unwrap();
    let op_t1 = JjOpId::try_new(&dig_t1.jj_op_id).unwrap();

    std::fs::write(
        sandbox_ws.join("src/lib.rs"),
        "pub fn answer() -> i32 { 99 }\n",
    )
    .unwrap();
    let _ = jj_sb
        .seal_checkpoint(
            TurnId(1),
            "set answer to 99",
            &unittest_argv(),
        )
        .await
        .unwrap();
    let finalized_sha = jj_sb.finalize_to_git_head().await.unwrap();
    assert_ne!(finalized_sha, wt_head_sha);

    // Rewrite parent's `git_target` to an absolute path pointing at `<sandbox_ws>/.git` (still valid
    // for parent), then run `fork_from_sandbox` and verify child rewrites `git_target` to `"../../../.git"`
    // pointing strictly at `<child_ws>/.git` before `restore_local_jj_op_and_checkout`!
    let abs_parent_git = sandbox_ws.canonicalize().unwrap().join(".git");
    std::fs::write(
        sandbox_ws.join(".jj/repo/store/git_target"),
        abs_parent_git.to_str().unwrap().as_bytes(),
    )
    .unwrap();
    verify_sandbox_vcs_ownership(&sandbox_ws).expect("absolute self-git_target valid on parent");

    std::fs::create_dir_all(sandbox_ws.join("target")).unwrap();
    let child_ws = tmp.path().join("fork_child_ws");
    let _child_sb = DisposableSandboxDir::fork_from_sandbox(&sandbox_ws, &child_ws)
        .expect("fork_from_sandbox");
    verify_sandbox_vcs_ownership(&child_ws).expect("child ownership verified");
    assert!(!child_ws.join("target").exists());
    assert_eq!(
        std::fs::read(child_ws.join(".jj/repo/store/git_target")).unwrap(),
        b"../../../.git"
    );

    restore_local_jj_op_and_checkout(&child_ws, &op_t1)
        .expect("restore_local_jj_op_and_checkout on forked child");
    assert_eq!(
        std::fs::read_to_string(child_ws.join("src/lib.rs")).unwrap(),
        "pub fn answer() -> i32 { 42 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(sandbox_ws.join("src/lib.rs")).unwrap(),
        "pub fn answer() -> i32 { 99 }\n",
        "parent sandbox must not be mutated by child op restore"
    );

    // Also verify explicit `base_git_rev` (`main_base_sha` from `common_dir` refs/objects) works on a second clone:
    let sandbox_explicit_ws = tmp.path().join("sandbox_explicit_base");
    let sb_exp = DisposableSandboxDir::clone_from_source_repo(&linked_wt, &sandbox_explicit_ws)
        .expect("clone for explicit base");
    let exp_sha =
        preinit_reset_workspace(&sb_exp, Some(&main_base_sha)).expect("reset to main_base_sha");
    assert_eq!(exp_sha.as_str(), main_base_sha);
    assert_eq!(
        std::fs::read_to_string(sandbox_explicit_ws.join("src/lib.rs")).unwrap(),
        "pub fn answer() -> i32 { 1 }\n"
    );

    // Assert 100% byte-for-byte identity of `<linked_wt>` AND `<main_repo>/.git`!
    assert_eq!(snapshot_tree_bytes(&linked_wt), before_linked_tree);
    assert_eq!(
        std::fs::read(wt_admin_dir.join("index")).unwrap(),
        before_wt_index,
        "host linked-worktree index MUST remain byte-identical"
    );
    assert_eq!(
        std::fs::read(wt_admin_dir.join("HEAD")).unwrap(),
        before_wt_head,
        "host linked-worktree HEAD MUST remain byte-identical"
    );
    assert_eq!(
        snapshot_tree_bytes(&main_repo.join(".git/refs")),
        before_main_refs,
        "host .git/refs MUST remain byte-identical"
    );
    assert_eq!(
        std::fs::read(main_repo.join(".git/packed-refs")).ok(),
        before_packed_refs
    );

    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&sandbox_ws));
    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&child_ws));
    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&sandbox_explicit_ws));
}

#[tokio::test]
async fn standalone_operator_repo_nonempty_dest_and_forged_sentinel_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let operator_repo = tmp.path().join("standalone_operator_repo");
    std::fs::create_dir_all(operator_repo.join("src")).unwrap();
    git_cmd(&operator_repo, &["init", "-b", "main"]);
    std::fs::write(operator_repo.join("src/app.py"), "MODE = 'prod'\n").unwrap();
    git_cmd(&operator_repo, &["add", "."]);
    git_cmd(&operator_repo, &["commit", "-m", "initial"]);
    std::fs::write(operator_repo.join("src/app.py"), "MODE = 'wip'\n").unwrap();
    std::fs::write(operator_repo.join("notes.txt"), "do not touch\n").unwrap();

    let other_src = tmp.path().join("other_src");
    std::fs::create_dir_all(&other_src).unwrap();
    git_cmd(&other_src, &["init", "-b", "main"]);
    std::fs::write(other_src.join("hello.txt"), "hi\n").unwrap();
    git_cmd(&other_src, &["add", "."]);
    git_cmd(&other_src, &["commit", "-m", "init other"]);

    let operator_snapshot_before = snapshot_tree_bytes(&operator_repo);

    // 1. `clone_from_source_repo(&other_src, &operator_repo)` MUST fail closed on non-empty destination:
    let non_empty_err = DisposableSandboxDir::clone_from_source_repo(&other_src, &operator_repo)
        .expect_err("clone onto non-empty directory must fail closed");
    assert!(
        non_empty_err.contains("non-empty directory"),
        "unexpected error: {non_empty_err}"
    );
    assert_eq!(snapshot_tree_bytes(&operator_repo), operator_snapshot_before);

    // 2. `open_existing(&operator_repo)` MUST fail closed on unmarked standalone checkout:
    assert!(DisposableSandboxDir::open_existing(&operator_repo).is_err());
    assert!(verify_sandbox_vcs_ownership(&operator_repo).is_err());
    assert_eq!(snapshot_tree_bytes(&operator_repo), operator_snapshot_before);

    // 3. Construct valid `sandbox_a`, then test `preinit_reset_workspace` after removing sentinel
    //    (simulating an unmarked standalone checkout handle) and test copying `sandbox_a`'s valid
    //    v2 `.exo_sandbox_sentinel` into standalone `repo_b`!
    let sandbox_a_dir = tmp.path().join("sandbox_a");
    let sandbox_a = DisposableSandboxDir::clone_from_source_repo(&other_src, &sandbox_a_dir)
        .expect("clone sandbox_a");
    let sentinel_a_bytes =
        std::fs::read(sandbox_a_dir.join(EXO_SANDBOX_SENTINEL_FILENAME)).unwrap();

    let unmarked_dir = tmp.path().join("unmarked_standalone");
    copy_dir_recursive_preserving_symlinks(&operator_repo, &unmarked_dir).unwrap();
    let unmarked_handle = DisposableSandboxDir::in_tempdir(&tmp, &unmarked_dir).unwrap();
    std::fs::remove_file(unmarked_dir.join(EXO_SANDBOX_SENTINEL_FILENAME)).unwrap();
    let unmarked_before = snapshot_tree_bytes(&unmarked_dir);
    assert!(
        preinit_reset_workspace(&unmarked_handle, None).is_err(),
        "preinit_reset_workspace must fail closed when sentinel is missing"
    );
    assert!(
        JjSandbox::init_or_attach(
            InProcessGuestPort::new(unmarked_handle),
            WorkspaceLease::default(),
        )
        .await
        .is_err(),
        "op_init_or_attach must fail closed when sentinel is missing"
    );
    assert_eq!(snapshot_tree_bytes(&unmarked_dir), unmarked_before);

    // Copy valid v2 sentinel from `sandbox_a` into standalone `repo_b`:
    let repo_b = tmp.path().join("repo_b");
    copy_dir_recursive_preserving_symlinks(&operator_repo, &repo_b).unwrap();
    let repo_b_handle = DisposableSandboxDir::in_tempdir(&tmp, &repo_b).unwrap();
    std::fs::write(
        repo_b.join(EXO_SANDBOX_SENTINEL_FILENAME),
        &sentinel_a_bytes,
    )
    .unwrap();
    let repo_b_before = snapshot_tree_bytes(&repo_b);

    let forged_err = DisposableSandboxDir::open_existing(&repo_b)
        .expect_err("forged sentinel from sandbox_a must fail closed on repo_b");
    assert!(
        forged_err.contains("canonical_sandbox_root"),
        "expected canonical_sandbox_root mismatch error, got: {forged_err}"
    );
    assert!(preinit_reset_workspace(&repo_b_handle, None).is_err());
    assert!(
        DisposableSandboxDir::fork_from_sandbox(&repo_b, &tmp.path().join("child_from_forged"))
            .is_err()
    );
    assert!(
        JjSandbox::init_or_attach(
            InProcessGuestPort::new(repo_b_handle),
            WorkspaceLease::default(),
        )
        .await
        .is_err()
    );
    assert_eq!(snapshot_tree_bytes(&repo_b), repo_b_before);

    // Legacy v1 plaintext sentinel also fails closed:
    std::fs::write(
        repo_b.join(EXO_SANDBOX_SENTINEL_FILENAME),
        b"portia-exo-disposable-sandbox-v1\n",
    )
    .unwrap();
    assert!(DisposableSandboxDir::open_existing(&repo_b).is_err());

    // `.git/objects/info/alternates` inside an otherwise-valid sandbox also fails closed:
    std::fs::write(
        sandbox_a.as_path().join(".git/objects/info/alternates"),
        format!("{}\n", operator_repo.join(".git/objects").display()),
    )
    .unwrap();
    assert!(verify_sandbox_vcs_ownership(sandbox_a.as_path()).is_err());
    assert!(DisposableSandboxDir::open_existing(sandbox_a.as_path()).is_err());
    assert!(preinit_reset_workspace(&sandbox_a, None).is_err());
}

#[tokio::test]
async fn linked_jj_workspace_pointer_and_escaping_git_target_rejected_untouched() {
    let tmp = tempfile::tempdir().unwrap();
    let primary_jj = tmp.path().join("primary_jj");
    std::fs::create_dir_all(primary_jj.join("src")).unwrap();
    git_cmd(&primary_jj, &["init", "-b", "main"]);
    std::fs::write(primary_jj.join("src/main.rs"), "fn main() {}\n").unwrap();
    git_cmd(&primary_jj, &["add", "."]);
    git_cmd(&primary_jj, &["commit", "-m", "base"]);
    let base_sha = git_cmd(&primary_jj, &["rev-parse", "HEAD"]);

    let primary_sb = DisposableSandboxDir::in_tempdir(&tmp, &primary_jj).unwrap();
    let jj_sb = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(primary_sb),
        WorkspaceLease::default(),
        Some(&base_sha),
    )
    .await
    .unwrap();
    let dig0 = jj_sb.tracked_tree_digest().await.unwrap();
    let op0 = JjOpId::try_new(&dig0.jj_op_id).unwrap();

    // Create a linked `jj` workspace (`<linked_jj>/.jj/repo` is a regular pointer file!).
    let linked_jj = tmp.path().join("linked_jj");
    std::fs::create_dir_all(&linked_jj).unwrap();
    {
        let primary_ws = load_local_jj_workspace(&primary_jj).unwrap();
        let primary_repo = primary_ws.repo_loader().load_at_head().unwrap();
        let default_wc_cid = primary_repo
            .view()
            .get_wc_commit_id(primary_ws.workspace_name())
            .cloned()
            .unwrap();
        let default_wc_commit = primary_repo.store().get_commit(&default_wc_cid).unwrap();
        let (mut sec_ws, sec_repo) =
            jj_lib::workspace::Workspace::init_workspace_with_existing_repo(
                &linked_jj,
                &primary_jj.join(".jj/repo"),
                &primary_repo,
                &*default_working_copy_factory(),
                WorkspaceNameBuf::from("linked-ws"),
            )
            .expect("init linked jj workspace");
        sec_ws
            .check_out(sec_repo.op_id().clone(), None, &default_wc_commit)
            .expect("check out base commit in linked jj workspace");
    }
    assert!(
        std::fs::symlink_metadata(linked_jj.join(".jj/repo"))
            .unwrap()
            .file_type()
            .is_file(),
        "linked jj workspace must have a `.jj/repo` pointer file"
    );

    // Even if `<linked_jj>` also has a standalone `.git` dir AND a path-matched v2 sentinel,
    // `verify_sandbox_vcs_ownership` MUST reject the `.jj/repo` pointer file!
    copy_dir_recursive_preserving_symlinks(&primary_jj.join(".git"), &linked_jj.join(".git"))
        .unwrap();
    ownership::stamp_sandbox_sentinel(&linked_jj).unwrap();

    let primary_before = snapshot_tree_bytes(&primary_jj);

    let linked_err = verify_sandbox_vcs_ownership(&linked_jj)
        .expect_err("linked `.jj/repo` pointer file must be rejected");
    assert!(
        linked_err.contains(".jj/repo"),
        "expected `.jj/repo` error, got: {linked_err}"
    );
    assert!(DisposableSandboxDir::open_existing(&linked_jj).is_err());
    assert!(restore_local_jj_op_and_checkout(&linked_jj, &op0).is_err());
    assert_eq!(
        snapshot_tree_bytes(&primary_jj),
        primary_before,
        "primary jj repo must remain 100% untouched"
    );

    // Also test a real `.jj/repo` directory whose `.jj/repo/store/git_target` points outside to `primary_jj/.git`:
    let bad_git_target_ws = tmp.path().join("bad_git_target_ws");
    let bad_sb = DisposableSandboxDir::fork_from_sandbox(&primary_jj, &bad_git_target_ws)
        .expect("fork valid sandbox first");
    std::fs::write(
        bad_git_target_ws.join(".jj/repo/store/git_target"),
        primary_jj.canonicalize().unwrap().join(".git").to_str().unwrap().as_bytes(),
    )
    .unwrap();
    let gt_err = verify_sandbox_vcs_ownership(&bad_git_target_ws)
        .expect_err("escaping git_target must be rejected");
    assert!(
        gt_err.contains("git_target"),
        "expected git_target error, got: {gt_err}"
    );
    assert!(DisposableSandboxDir::open_existing(&bad_git_target_ws).is_err());
    assert!(preinit_reset_workspace(&bad_sb, None).is_err());
    assert!(restore_local_jj_op_and_checkout(&bad_git_target_ws, &op0).is_err());
    assert_eq!(snapshot_tree_bytes(&primary_jj), primary_before);

    // Verify `clone_from_source_repo` from a pure linked `jj` workspace (with NO `.git` in `pure_linked_jj`)
    // materializes a clean standalone `.git` sandbox without mutating `primary_jj`!
    let pure_linked_jj = tmp.path().join("pure_linked_jj");
    std::fs::create_dir_all(&pure_linked_jj).unwrap();
    copy_dir_recursive_preserving_symlinks(&linked_jj.join(".jj"), &pure_linked_jj.join(".jj"))
        .unwrap();
    std::fs::write(pure_linked_jj.join("src_note.txt"), "from linked jj\n").unwrap();
    let cloned_from_linked_jj = tmp.path().join("cloned_from_linked_jj");
    let cloned_sb =
        DisposableSandboxDir::clone_from_source_repo(&pure_linked_jj, &cloned_from_linked_jj)
            .expect("clone from pure linked jj workspace");
    verify_sandbox_vcs_ownership(cloned_sb.as_path()).expect("standalone ownership");
    let reset_sha = preinit_reset_workspace(&cloned_sb, None).expect("reset cloned jj workspace");
    assert_eq!(reset_sha.as_str(), base_sha);
    assert_eq!(
        std::fs::read_to_string(cloned_from_linked_jj.join("src/main.rs")).unwrap(),
        "fn main() {}\n"
    );
    assert_eq!(snapshot_tree_bytes(&primary_jj), primary_before);

    let _ = remove_path_or_dir_writable(&exo_control_root_for_repo(&primary_jj));
}

#[cfg(unix)]
#[tokio::test]
async fn b14_reservation_lock_staging_isolation_reset_symlink_policy_and_gitlink_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let src_repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(src_repo.join("src")).unwrap();
    std::fs::create_dir_all(src_repo.join("sub")).unwrap();
    git_cmd(&src_repo, &["init", "-b", "main"]);
    std::fs::write(src_repo.join("src/lib.rs"), "pub const X: i32 = 7;\n").unwrap();
    std::os::unix::fs::symlink("../src/lib.rs", src_repo.join("sub/rel_link.rs")).unwrap();
    git_cmd(&src_repo, &["add", "."]);
    git_cmd(&src_repo, &["commit", "-m", "base with relative symlink"]);

    // 1. Concurrent reservation lock rejects interleaving materializations cleanly with zero leftover stage dirs:
    let dst_ws = tmp.path().join("dst_ws");
    {
        let (_held_lock, parent_canon, _name) =
            materialize::DestinationMaterializeReservation::acquire(&dst_ws, "test_hold")
                .expect("acquire reservation");
        let lock_err = DisposableSandboxDir::clone_from_source_repo(&src_repo, &dst_ws)
            .expect_err("concurrent clone_from_source_repo must fail closed while lock is held");
        assert!(
            lock_err.contains("reservation already active"),
            "unexpected lock error: {lock_err}"
        );
        let stage_entries: Vec<_> = std::fs::read_dir(&parent_canon)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".exo_stage."))
            .collect();
        assert!(
            stage_entries.is_empty(),
            "no stage directories should leak on reservation rejection"
        );
    }

    // Once reservation drops, materialization succeeds and preserves in-tree symlink across reset:
    let dst_sb =
        DisposableSandboxDir::clone_from_source_repo(&src_repo, &dst_ws).expect("clone after lock");
    // Replace `sub/rel_link.rs` on disk with an absolute in-tree link inside `dst_ws`, commit it in Git,
    // and verify `preinit_reset_workspace` remaps it to a relative in-tree link instead of leaving an absolute link!
    let dst_canon = dst_ws.canonicalize().unwrap();
    std::fs::remove_file(dst_ws.join("sub/rel_link.rs")).unwrap();
    std::os::unix::fs::symlink(
        dst_canon.join("src/lib.rs"),
        dst_ws.join("sub/rel_link.rs"),
    )
    .unwrap();
    git_cmd(&dst_ws, &["add", "sub/rel_link.rs"]);
    git_cmd(&dst_ws, &["commit", "-m", "abs in-tree symlink"]);
    let _ = preinit_reset_workspace(&dst_sb, None).expect("reset remaps in-tree abs symlink");
    let link_target = std::fs::read_link(dst_ws.join("sub/rel_link.rs")).unwrap();
    assert!(
        !link_target.is_absolute(),
        "preinit_reset_workspace must relativize in-tree absolute symlink, got {link_target:?}"
    );
    assert_eq!(
        std::fs::read_to_string(dst_ws.join("sub/rel_link.rs")).unwrap(),
        "pub const X: i32 = 7;\n"
    );

    // 2. Tracked escaping `120000` symlink in Git tree is rejected fail-closed by `preinit_reset_workspace`:
    let outside_secret = tmp.path().join("outside_secret.txt");
    std::fs::write(&outside_secret, "top_secret\n").unwrap();
    let esc_sandbox_dir = tmp.path().join("esc_sandbox");
    let esc_sb = DisposableSandboxDir::clone_from_source_repo(&src_repo, &esc_sandbox_dir)
        .expect("clone esc_sandbox");
    let blob_sha = git_cmd(
        &esc_sandbox_dir,
        &[
            "hash-object",
            "-w",
            "--stdin",
        ],
    );
    let _ = blob_sha;
    let esc_target_file = tmp.path().join("esc_target_path.txt");
    std::fs::write(&esc_target_file, outside_secret.to_str().unwrap()).unwrap();
    let esc_blob = git_cmd(
        &esc_sandbox_dir,
        &["hash-object", "-w", esc_target_file.to_str().unwrap()],
    );
    git_cmd(
        &esc_sandbox_dir,
        &[
            "update-index",
            "--add",
            "--cacheinfo",
            &format!("120000,{esc_blob},sub/escape_link"),
        ],
    );
    let tree_sha = git_cmd(&esc_sandbox_dir, &["write-tree"]);
    let head_sha = git_cmd(&esc_sandbox_dir, &["rev-parse", "HEAD"]);
    let bad_commit = git_cmd(
        &esc_sandbox_dir,
        &["commit-tree", &tree_sha, "-p", &head_sha, "-m", "escaping symlink"],
    );
    let esc_err = preinit_reset_workspace(&esc_sb, Some(&bad_commit))
        .expect_err("escaping tracked symlink must fail closed in preinit_reset_workspace");
    assert!(
        esc_err.contains("escaping sandbox root"),
        "unexpected escaping symlink error: {esc_err}"
    );
    assert!(
        std::fs::symlink_metadata(esc_sandbox_dir.join("sub/escape_link")).is_err(),
        "escaping symlink must be removed from working tree on rejection"
    );

    // 3. Tracked `160000` gitlink submodule entry fails closed across `clone_from_source_repo`,
    //    `preinit_reset_workspace`, and `export_clean_workspace_patch` (`B14`):
    let gitlink_repo = tmp.path().join("gitlink_repo");
    copy_dir_recursive_preserving_symlinks(&src_repo, &gitlink_repo).unwrap();
    let sub_commit = git_cmd(&src_repo, &["rev-parse", "HEAD"]);
    git_cmd(
        &gitlink_repo,
        &[
            "update-index",
            "--add",
            "--cacheinfo",
            &format!("160000,{sub_commit},vendor/submod"),
        ],
    );
    let gl_tree = git_cmd(&gitlink_repo, &["write-tree"]);
    let gl_parent = git_cmd(&gitlink_repo, &["rev-parse", "HEAD"]);
    let gl_commit = git_cmd(
        &gitlink_repo,
        &["commit-tree", &gl_tree, "-p", &gl_parent, "-m", "add gitlink"],
    );
    git_cmd(&gitlink_repo, &["update-ref", "HEAD", &gl_commit]);

    let gl_dst = tmp.path().join("gl_dst");
    let gl_clone_err = DisposableSandboxDir::clone_from_source_repo(&gitlink_repo, &gl_dst)
        .expect_err("160000 gitlink must fail closed during clone_from_source_repo");
    assert!(
        gl_clone_err.contains("gitlink submodule"),
        "expected gitlink error, got: {gl_clone_err}"
    );
    assert!(!gl_dst.exists(), "failed gitlink clone must leave destination absent");

    // Also verify `preinit_reset_workspace` and `export_clean_workspace_patch` reject `gl_commit`:
    git_cmd(&esc_sandbox_dir, &["fetch", gitlink_repo.to_str().unwrap(), &gl_commit]);
    let gl_reset_err = preinit_reset_workspace(&esc_sb, Some(&gl_commit))
        .expect_err("preinit_reset_workspace must reject 160000 gitlink");
    assert!(gl_reset_err.contains("gitlink submodule"));
    let gl_export_err = export_clean_workspace_patch(esc_sb.as_path(), Some(&gl_commit))
        .expect_err("export_clean_workspace_patch must reject 160000 gitlink");
    assert!(gl_export_err.contains("gitlink submodule"));
}
