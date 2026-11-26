//! Offline `< 2s` stateful `proptest` oracle for `JjSandbox<InProcessGuestPort>` (`ADR-02`,
//! `ADR-04`, `ADR-07`).
//!
//! Replays generated operation sequences (`Edit -> Bash(.pytest_cache/.coverage) -> Commit ->
//! Edit -> Rewind -> Dirty Uncommitted @ Timeout`) against real colocated `jj` + `git` repositories
//! and an independent in-memory shadow file-tree model, proving:
//! 1. Scratch/cache files (`.pytest_cache/`, `.coverage*`, `__pycache__/`, `.mypy_cache/`,
//!    `.ruff_cache/`, `.exo_*`, `*.pyc`) NEVER spoof `tracked_tree_mutated` or leak into patches.
//! 2. `git apply --whitespace=nowarn` of `extract_git_patch_against_base()` onto a pristine
//!    `base_git_rev` clone matches the shadow file tree byte-for-byte — including dirty
//!    uncommitted `@` edits at timeout (`Boa` bug permanently dead).

use portia_exo::sandbox::{
    exec_bash, exec_commit, exec_edit, exec_python, exec_read, exec_respond, exec_rewind, exec_rg,
    InProcessGuestPort, JjSandbox,
};
use portia_exo::{
    ActorId, BashRequest, CommitRequest, EditRequest, ExoChannel, ExoToolOutcome, LineSpanSpec,
    ModelVisibleToolError, NonEmptyVec, OwnedPathSet, PythonRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest, SingleFileEdit, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

struct PristineTemplateRepo {
    _dir: tempfile::TempDir,
    git_only_path: PathBuf,
    colocated_path: PathBuf,
    base_git_rev: String,
    base_files: BTreeMap<String, Vec<u8>>,
}

const CHECK_SOURCE: &str = r#"import pathlib
import unittest

class CandidateTests(unittest.TestCase):
    def test_candidate_tree(self):
        self.assertTrue(any(pathlib.Path("src").iterdir()))
"#;

fn checkpoint_check() -> NonEmptyVec<String> {
    NonEmptyVec::from_head_tail(
        "python3".to_string(),
        ["-m", "unittest", "test_candidate"].map(str::to_string),
    )
}

fn template_repo() -> &'static PristineTemplateRepo {
    static TEMPLATE: OnceLock<PristineTemplateRepo> = OnceLock::new();
    TEMPLATE.get_or_init(|| {
        let dir = tempfile::tempdir().expect("create template tempdir");
        let git_only_path = dir.path().join("git_only_repo");
        std::fs::create_dir_all(git_only_path.join("src")).expect("mkdir src");

        let mut base_files = BTreeMap::new();
        base_files.insert(
            "test_candidate.py".to_string(),
            CHECK_SOURCE.as_bytes().to_vec(),
        );
        base_files.insert(
            "src/lib.rs".to_string(),
            b"pub fn compute() -> i32 {\n    1\n}\n".to_vec(),
        );
        base_files.insert(
            "src/cancel.rs".to_string(),
            b"pub fn cancel_flag() -> &'static str {\n    \"initial\"\n}\n".to_vec(),
        );
        base_files.insert(
            "win_crlf.txt".to_string(),
            b"header\r\nalpha = 10\r\nbeta = 20\r\n".to_vec(),
        );
        base_files.insert("obsolete.txt".to_string(), b"remove_on_cleanup\n".to_vec());

        for (rel, bytes) in &base_files {
            let full = git_only_path.join(rel);
            if let Some(p) = full.parent() {
                std::fs::create_dir_all(p).expect("mkdir parent");
            }
            std::fs::write(&full, bytes).expect("write base file");
        }

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&git_only_path)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@local")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@local")
                .output()
                .expect("spawn git");
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };

        run_git(&["init", "-q"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "initial base"]);
        let base_git_rev = run_git(&["rev-parse", "HEAD"]);

        let colocated_path = dir.path().join("colocated_repo");
        copy_dir_recursive(&git_only_path, &colocated_path);
        let colocated_sb =
            portia_exo::DisposableSandboxDir::in_tempdir(&dir, &colocated_path).expect("sandbox");
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("template rt");
            rt.block_on(async move {
                let _ = JjSandbox::init_or_attach(
                    InProcessGuestPort::new(colocated_sb),
                    WorkspaceLease::default(),
                )
                .await
                .expect("pre-colocate template");
            });
        })
        .join()
        .expect("join template init");

        PristineTemplateRepo {
            _dir: dir,
            git_only_path,
            colocated_path,
            base_git_rev,
            base_files,
        }
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("mkdir dst");
    for entry_res in std::fs::read_dir(src).expect("read_dir src") {
        let entry = entry_res.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else {
            std::fs::copy(entry.path(), &dst_path).expect("copy file");
        }
    }
}

fn read_non_vcs_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let mut entries: Vec<_> = std::fs::read_dir(cur)
            .expect("read_dir")
            .map(|e| e.expect("entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == ".git" || name == ".jj" {
                continue;
            }
            let path = entry.path();
            let ft = entry.file_type().expect("ft");
            if ft.is_dir() {
                walk(base, &path, out);
            } else if ft.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .expect("strip_prefix")
                    .to_string_lossy()
                    .into_owned();
                out.insert(rel, std::fs::read(&path).expect("read file"));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

#[derive(Debug, Clone)]
enum SandboxOp {
    EditTrackedLib { val: i32 },
    EditCrlfFile { beta_val: u32 },
    CreateNewSource { idx: u8, payload: String },
    BashUntrackedCachesOnly { variant: u8 },
    CommitPass { label: String },
    CommitFailVerify,
    RewindToCheckpoint { pick: usize },
    DirtyTimeoutBashMutation { tag: String, delete_obsolete: bool },
}

fn arb_sandbox_op() -> impl Strategy<Value = SandboxOp> {
    prop_oneof![
        3 => (-500i32..500i32).prop_map(|val| SandboxOp::EditTrackedLib { val }),
        2 => (1u32..999u32).prop_map(|beta_val| SandboxOp::EditCrlfFile { beta_val }),
        2 => (0u8..4u8, "[a-zA-Z0-9_ -]{1,24}").prop_map(|(idx, payload)| SandboxOp::CreateNewSource { idx, payload }),
        3 => (0u8..3u8).prop_map(|variant| SandboxOp::BashUntrackedCachesOnly { variant }),
        3 => "[a-zA-Z0-9 _:-]{3,20}".prop_map(|label| SandboxOp::CommitPass { label }),
        1 => Just(SandboxOp::CommitFailVerify),
        2 => (0usize..8usize).prop_map(|pick| SandboxOp::RewindToCheckpoint { pick }),
        3 => ("[a-zA-Z0-9_]{2,14}", any::<bool>()).prop_map(|(tag, delete_obsolete)| SandboxOp::DirtyTimeoutBashMutation { tag, delete_obsolete }),
    ]
}

#[derive(Debug, Clone)]
struct ShadowRepoState {
    base_files: BTreeMap<String, Vec<u8>>,
    files: BTreeMap<String, Vec<u8>>,
    sealed: BTreeMap<TurnId, BTreeMap<String, Vec<u8>>>,
}

impl ShadowRepoState {
    fn new(base_files: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            files: base_files.clone(),
            base_files,
            sealed: BTreeMap::new(),
        }
    }

    fn has_diff_vs_base(&self) -> bool {
        self.files != self.base_files
    }
}

fn shared_rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build test tokio runtime")
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn jj_sandbox_stateful_oplog_excludes_caches_and_salvages_dirty_patches_byte_exact(
        ops in proptest::collection::vec(arb_sandbox_op(), 3..=6)
    ) {
        let tmpl = template_repo();
        let case_tmp = tempfile::tempdir().expect("case tempdir");
        let work_repo = case_tmp.path().join("work");
        copy_dir_recursive(&tmpl.colocated_path, &work_repo);

        shared_rt().block_on(async {
            let port = InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&case_tmp, &work_repo)
                    .expect("sandbox"),
            );
            let mut sandbox = JjSandbox::init_or_attach(port, WorkspaceLease::default())
                .await
                .expect("init_or_attach");
            assert_eq!(sandbox.base_git_rev(), tmpl.base_git_rev);

            let mut shadow = ShadowRepoState::new(tmpl.base_files.clone());

            for (step_idx, op) in ops.into_iter().enumerate() {
                let turn_id = TurnId(step_idx as u32);
                match op {
                    SandboxOp::EditTrackedLib { val } => {
                        let cur_text = String::from_utf8(
                            shadow.files.get("src/lib.rs").expect("src/lib.rs").clone(),
                        )
                        .expect("utf8");
                        let new_text = format!("pub fn compute() -> i32 {{\n    {val}\n}}\n");
                        let req = EditRequest {
                            edits: NonEmptyVec::singleton(SingleFileEdit {
                                path: WorkspaceRelPath::new("src/lib.rs").expect("path"),
                                old: cur_text.clone(),
                                new: new_text.clone(),
                                replace_all: false,
                            }),
                        };
                        let res = exec_edit(&mut sandbox, &req).await.expect("exec_edit io");
                        if cur_text == new_text {
                            assert!(matches!(res, Err(ModelVisibleToolError::NoOpEdit { .. })));
                        } else {
                            shadow.files.insert("src/lib.rs".to_string(), new_text.into_bytes());
                            let out = res.expect("edit should succeed");
                            match out {
                                ExoToolOutcome::Ok {
                                    tracked_tree_mutated,
                                    tracked_diff_nonempty_vs_base,
                                    ..
                                } => {
                                    assert!(tracked_tree_mutated);
                                    assert_eq!(tracked_diff_nonempty_vs_base, shadow.has_diff_vs_base());
                                }
                                ExoToolOutcome::ModelError { error, .. } => {
                                    panic!("unexpected edit error: {error}")
                                }
                            }
                        }
                    }
                    SandboxOp::EditCrlfFile { beta_val } => {
                        let cur_bytes = shadow.files.get("win_crlf.txt").expect("win_crlf.txt").clone();
                        let cur_str = String::from_utf8(cur_bytes).expect("utf8");
                        // Supply LF-only `old`/`new` against a `\r\n` file to exercise CRLF preservation!
                        let cur_lf = cur_str.replace("\r\n", "\n");
                        let new_crlf = format!("header\r\nalpha = 10\r\nbeta = {beta_val}\r\n");
                        let new_lf = new_crlf.replace("\r\n", "\n");
                        let req = EditRequest {
                            edits: NonEmptyVec::singleton(SingleFileEdit {
                                path: WorkspaceRelPath::new("win_crlf.txt").expect("path"),
                                old: cur_lf.clone(),
                                new: new_lf.clone(),
                                replace_all: false,
                            }),
                        };
                        let res = exec_edit(&mut sandbox, &req).await.expect("exec_edit crlf");
                        if cur_lf == new_lf {
                            assert!(matches!(res, Err(ModelVisibleToolError::NoOpEdit { .. })));
                        } else {
                            shadow
                                .files
                                .insert("win_crlf.txt".to_string(), new_crlf.clone().into_bytes());
                            let out = res.expect("crlf edit ok");
                            assert!(matches!(
                                out,
                                ExoToolOutcome::Ok {
                                    tracked_tree_mutated: true,
                                    ..
                                }
                            ));
                            let disk_bytes = std::fs::read(work_repo.join("win_crlf.txt")).expect("read crlf");
                            assert_eq!(disk_bytes, new_crlf.into_bytes());
                        }
                    }
                    SandboxOp::CreateNewSource { idx, payload } => {
                        let rel_str = format!("src/extra_{idx}.rs");
                        let body = format!("pub const EXTRA: &str = {payload:?};\n");
                        let req = match shadow.files.get(&rel_str) {
                            None => EditRequest {
                                edits: NonEmptyVec::singleton(SingleFileEdit {
                                    path: WorkspaceRelPath::new(&rel_str).expect("rel"),
                                    old: String::new(),
                                    new: body.clone(),
                                    replace_all: false,
                                }),
                            },
                            Some(existing) => {
                                let old_str = String::from_utf8(existing.clone()).expect("utf8");
                                EditRequest {
                                    edits: NonEmptyVec::singleton(SingleFileEdit {
                                        path: WorkspaceRelPath::new(&rel_str).expect("rel"),
                                        old: old_str,
                                        new: body.clone(),
                                        replace_all: false,
                                    }),
                                }
                            }
                        };
                        let res = exec_edit(&mut sandbox, &req).await.expect("create/edit extra");
                        let changed = shadow.files.get(&rel_str) != Some(&body.clone().into_bytes());
                        if !changed {
                            assert!(matches!(res, Err(ModelVisibleToolError::NoOpEdit { .. })));
                        } else {
                            shadow.files.insert(rel_str, body.into_bytes());
                            assert!(res.is_ok());
                        }
                    }
                    SandboxOp::BashUntrackedCachesOnly { variant } => {
                        let cmd = match variant {
                            0 => "mkdir -p .pytest_cache/v/cache __pycache__ && echo '{}' > .pytest_cache/v/cache/nodeids && echo 'cov' > .coverage && echo 'pyc' > __pycache__/t.pyc",
                            1 => "mkdir -p .mypy_cache .ruff_cache && echo '1' > .coverage.sub && echo 'm' > .mypy_cache/state.json && echo 's' > .exo_tmp_note",
                            _ => "mkdir -p src/__pycache__ && echo 'x' > src/__pycache__/lib.cpython-313.pyc && echo 'ok' > .pytest_cache_dummy && rm -f .pytest_cache_dummy",
                        };
                        let out = exec_bash(
                            &mut sandbox,
                            &BashRequest {
                                cmd: cmd.to_string(),
                                timeout_ms: Some(10_000),
                            },
                        )
                        .await
                        .expect("exec_bash io")
                        .expect("exec_bash ok");
                        match out {
                            ExoToolOutcome::Ok {
                                channel,
                                exit_code,
                                tracked_tree_mutated,
                                tracked_diff_nonempty_vs_base,
                                verification_passed,
                                ..
                            } => {
                                assert_eq!(channel, ExoChannel::Bash);
                                assert_eq!(exit_code, Some(0));
                                assert!(
                                    !tracked_tree_mutated,
                                    "untracked cache artifacts MUST NEVER spoof tracked_tree_mutated!"
                                );
                                assert!(
                                    !verification_passed,
                                    "exploratory cache-touching shell commands must not spoof verification_passed!"
                                );
                                assert_eq!(tracked_diff_nonempty_vs_base, shadow.has_diff_vs_base());
                            }
                            ExoToolOutcome::ModelError { error, .. } => {
                                panic!("unexpected bash error: {error}")
                            }
                        }
                    }
                    SandboxOp::CommitPass { label } => {
                        let out = exec_commit(
                            &mut sandbox,
                            turn_id,
                            &CommitRequest {
                                message: label,
                                verify_cmd: checkpoint_check(),
                            },
                        )
                        .await
                        .expect("exec_commit io");
                        if !shadow.has_diff_vs_base() {
                            assert!(matches!(out, Err(ModelVisibleToolError::CommitVerificationFailed { .. })));
                            continue;
                        }
                        let out = out.expect("commit verify passed");
                        shadow.sealed.insert(turn_id, shadow.files.clone());
                        match out {
                            ExoToolOutcome::Ok {
                                verification_passed,
                                tracked_diff_nonempty_vs_base,
                                ..
                            } => {
                                assert!(verification_passed);
                                assert_eq!(tracked_diff_nonempty_vs_base, shadow.has_diff_vs_base());
                            }
                            ExoToolOutcome::ModelError { error, .. } => {
                                panic!("unexpected commit error: {error}")
                            }
                        }
                    }
                    SandboxOp::CommitFailVerify => {
                        let count_before = sandbox.checkpoints().len();
                        let res = exec_commit(
                            &mut sandbox,
                            turn_id,
                            &CommitRequest {
                                message: "must not seal".to_string(),
                                verify_cmd: NonEmptyVec::singleton("false".to_string()),
                            },
                        )
                        .await
                        .expect("exec_commit fail io");
                        assert!(matches!(
                            res,
                            Err(ModelVisibleToolError::CommitVerificationFailed { .. })
                        ));
                        assert_eq!(sandbox.checkpoints().len(), count_before);
                    }
                    SandboxOp::RewindToCheckpoint { pick } => {
                        if shadow.sealed.is_empty() {
                            let res = exec_rewind(
                                &mut sandbox,
                                &RewindRequest {
                                    to_turn: TurnId(99),
                                    lesson: "no checkpoints yet".to_string(),
                                },
                            )
                            .await
                            .expect("rewind io");
                            assert!(matches!(
                                res,
                                Err(ModelVisibleToolError::UnknownRewindTarget { .. })
                            ));
                        } else {
                            let keys: Vec<TurnId> = shadow.sealed.keys().copied().collect();
                            let target = keys[pick % keys.len()];
                            let before_files = shadow.files.clone();
                            let restored_files = shadow.sealed.get(&target).expect("target").clone();
                            let out = exec_rewind(
                                &mut sandbox,
                                &RewindRequest {
                                    to_turn: target,
                                    lesson: "revert dead end".to_string(),
                                },
                            )
                            .await
                            .expect("rewind io")
                            .expect("rewind ok");
                            shadow.files = restored_files;
                            shadow.sealed.retain(|&k, _| k <= target);
                            match out {
                                ExoToolOutcome::Ok {
                                    tracked_tree_mutated,
                                    tracked_diff_nonempty_vs_base,
                                    ..
                                } => {
                                    assert_eq!(tracked_tree_mutated, before_files != shadow.files);
                                    assert_eq!(
                                        tracked_diff_nonempty_vs_base,
                                        shadow.has_diff_vs_base()
                                    );
                                }
                                ExoToolOutcome::ModelError { error, .. } => {
                                    panic!("unexpected rewind error: {error}")
                                }
                            }
                        }
                    }
                    SandboxOp::DirtyTimeoutBashMutation {
                        tag,
                        delete_obsolete,
                    } => {
                        let new_cancel =
                            format!("pub fn cancel_flag() -> &'static str {{\n    \"{tag}\"\n}}\n");
                        let mut script = format!(
                            "printf 'pub fn cancel_flag() -> &\\x27static str {{\\n    \"%s\"\\n}}\\n' '{tag}' > src/cancel.rs && mkdir -p .pytest_cache && echo dirty > .coverage"
                        );
                        shadow
                            .files
                            .insert("src/cancel.rs".to_string(), new_cancel.into_bytes());
                        if delete_obsolete && shadow.files.remove("obsolete.txt").is_some() {
                            script.push_str(" && rm -f obsolete.txt");
                        }
                        let out = exec_bash(
                            &mut sandbox,
                            &BashRequest {
                                cmd: script,
                                timeout_ms: Some(10_000),
                            },
                        )
                        .await
                        .expect("dirty bash io")
                        .expect("dirty bash ok");
                        assert!(matches!(out, ExoToolOutcome::Ok { .. }));
                    }
                }
            }

            // Final `Boa`-killer oracle: extract git patch against `base_git_rev` (including any
            // uncommitted `@` working-copy mutations) and apply onto a pristine `base_git_rev` clone!
            let patch = sandbox
                .extract_git_patch_against_base()
                .await
                .expect("extract_git_patch_against_base");

            if !shadow.has_diff_vs_base() {
                assert!(
                    patch.trim().is_empty(),
                    "expected empty patch when shadow tree matches base, got:\n{patch}"
                );
            } else {
                assert!(
                    !patch.trim().is_empty(),
                    "non-empty shadow tree vs base MUST produce non-empty git patch even when uncommitted!"
                );
                let clone_dir = case_tmp.path().join("pristine_clone");
                copy_dir_recursive(&tmpl.git_only_path, &clone_dir);
                let patch_file = case_tmp.path().join("salvaged.patch");
                std::fs::write(&patch_file, patch.as_bytes()).expect("write patch");

                let apply_out = Command::new("git")
                    .args(["apply", "--whitespace=nowarn"])
                    .arg(&patch_file)
                    .current_dir(&clone_dir)
                    .output()
                    .expect("git apply");
                assert!(
                    apply_out.status.success(),
                    "git apply failed: {}\nPatch:\n{patch}",
                    String::from_utf8_lossy(&apply_out.stderr)
                );

                let applied_tree = read_non_vcs_tree(&clone_dir);
                assert_eq!(
                    applied_tree, shadow.files,
                    "patched pristine clone diverged from shadow file tree!"
                );
            }
        });
    }
}

#[tokio::test]
async fn workspace_lease_enforces_owned_paths_on_edit_and_rolls_back_bash_escapes() {
    let tmpl = template_repo();
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    copy_dir_recursive(&tmpl.git_only_path, &repo);

    let mut allowed = BTreeSet::new();
    allowed.insert(WorkspaceRelPath::new("src/cancel.rs").expect("rel"));
    let lease = WorkspaceLease {
        actor_id: ActorId::new("impl/cancel").expect("actor"),
        owned_paths: OwnedPathSet::Prefixes(allowed),
        read_only: false,
    };

    let mut sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        lease,
    )
        .await
        .expect("init");

    // 1. Direct `Edit` outside `owned_paths` is rejected before touching disk.
    let forbidden_edit = exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs").expect("path"),
                old: "    1".to_string(),
                new: "    99".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("exec_edit io");
    assert!(matches!(
        forbidden_edit,
        Err(ModelVisibleToolError::OutsideWorkspaceLease { .. })
    ));

    // 2. `Bash` mutating `src/lib.rs` outside `owned_paths` is detected and rolled back via `jj op restore`!
    let forbidden_bash = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "echo '// unauthorized' >> src/lib.rs".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("exec_bash io");
    assert!(matches!(
        forbidden_bash,
        Err(ModelVisibleToolError::OutsideWorkspaceLease { .. })
    ));
    assert_eq!(
        std::fs::read(repo.join("src/lib.rs")).expect("read src/lib.rs"),
        tmpl.base_files["src/lib.rs"]
    );

    // 2b. `Bash` creating a non-ASCII filename outside `owned_paths` (`git diff -c core.quotePath=false -z`)
    // MUST also be caught and rolled back rather than slipping past Git C-escaped quote paths!
    let forbidden_unicode_bash = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "printf 'pub const X: i32 = 1;\\n' > 'src/unowned_\u{03b1}.rs'".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("exec_bash unicode io");
    assert!(matches!(
        forbidden_unicode_bash,
        Err(ModelVisibleToolError::OutsideWorkspaceLease { .. })
    ));
    assert!(!repo.join("src/unowned_\u{03b1}.rs").exists());

    // 3. `Read`, `Rg`, `checkout_workspace`, and `Respond` work cleanly without mutating tracked digest.
    let read_out = exec_read(
        &sandbox,
        &ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/cancel.rs").expect("path"),
                lo: Some(1),
                hi: Some(5),
            }),
        },
    )
    .await
    .expect("read io")
    .expect("read ok");
    assert!(matches!(
        read_out,
        ExoToolOutcome::Ok {
            tracked_tree_mutated: false,
            ..
        }
    ));

    let rg_out = exec_rg(
        &sandbox,
        &RgRequest {
            pat: "cancel_flag".to_string(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: 10,
            offset: 0,
            glob: Some("*.rs".to_string()),
            case_insensitive: false,
            context_lines: 1,
        },
    )
    .await
    .expect("rg io")
    .expect("rg ok");
    assert!(matches!(
        rg_out,
        ExoToolOutcome::Ok {
            tracked_tree_mutated: false,
            ..
        }
    ));

    let sub_actor = ActorId::new("tests/verifier").expect("sub actor");
    let ws_dir = sandbox
        .checkout_workspace(&sub_actor)
        .await
        .expect("checkout_workspace");
    assert!(
        ws_dir.starts_with("/tmp/exo_ctl/") && ws_dir.ends_with("/ws/tests+verifier"),
        "expected out-of-tree /tmp/exo_ctl/.../ws/tests+verifier, got {ws_dir}"
    );
    assert!(
        !repo.join(".exo_workspaces").exists(),
        "child workspaces must never be created inside primary repo!"
    );
    assert!(!sandbox
        .tracked_tree_digest()
        .await
        .expect("digest")
        .non_empty_vs_base);
    sandbox
        .cleanup_child_workspace(&sub_actor, None)
        .await
        .expect("cleanup verifier workspace");
    assert!(!Path::new(&ws_dir).exists());

    let resp_out = exec_respond(
        &sandbox,
        &RespondRequest {
            summary: "verified".to_string(),
            changed_paths: Vec::new(),
        },
    )
    .await
    .expect("respond io")
    .expect("respond ok");
    assert!(matches!(
        resp_out,
        ExoToolOutcome::Ok {
            channel: ExoChannel::Respond,
            ..
        }
    ));

    let py_out = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "print(6 * 7)".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("python io")
    .expect("python ok");
    assert!(matches!(
        py_out,
        ExoToolOutcome::Ok {
            channel: ExoChannel::Python,
            exit_code: Some(0),
            tracked_tree_mutated: false,
            verification_passed: false,
            ..
        }
    ));

    let py_verify_out = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "assert 6 * 7 == 42".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("python verify io")
    .expect("python verify ok");
    assert!(matches!(
        py_verify_out,
        ExoToolOutcome::Ok {
            channel: ExoChannel::Python,
            exit_code: Some(0),
            tracked_tree_mutated: false,
            verification_passed: false,
            ..
        }
    ));

    // 4. Regression check: hyphen-prefixed bullet commit messages (`"- fix ..."`) seal cleanly.
    let edit_allowed = exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/cancel.rs").expect("path"),
                old: "\"initial\"".to_string(),
                new: "\"updated\"".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit allowed")
    .expect("edit ok");
    assert!(matches!(edit_allowed, ExoToolOutcome::Ok { .. }));

    let bullet_commit = exec_commit(
        &mut sandbox,
        TurnId(0),
        &CommitRequest {
            message: "- fix bullet-prefixed message".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("bullet commit io")
    .expect("bullet commit ok");
    assert!(matches!(
        bullet_commit,
        ExoToolOutcome::Ok {
            verification_passed: true,
            ..
        }
    ));

    let checkpoint = sandbox.checkpoints()[&TurnId(0)].clone();
    let receipt = checkpoint
        .verification
        .as_ref()
        .expect("exact check receipt");
    assert_eq!(
        receipt.recognized_check,
        portia_exo::sandbox::VerifiedCheckKind::Unittest
    );
    assert_eq!(receipt.argv, checkpoint_check());
    let expected = Command::new("git")
        .args([
            "rev-parse",
            &format!("{}^{{tree}}", checkpoint.sealed_commit_id),
        ])
        .current_dir(&repo)
        .output()
        .expect("resolve sealed tree");
    assert!(expected.status.success());
    assert_eq!(
        serde_json::to_value(&receipt.candidate_tree_digest).unwrap(),
        String::from_utf8(expected.stdout).unwrap().trim(),
    );
    for args in [
        vec!["pytest", "--collect-only"],
        vec!["cargo", "test", "--no-run"],
        vec!["pytest", "--version"],
        vec!["pytest --help"],
        vec!["python3", "-c", "assert True"],
    ] {
        let request = NonEmptyVec::try_new(args.into_iter().map(str::to_string).collect()).unwrap();
        assert!(matches!(
            sandbox
                .seal_checkpoint(TurnId(1), "invalid check", &request)
                .await
                .unwrap(),
            Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: None,
                ..
            })
        ));
    }
    let response = RespondRequest {
        summary: "done".into(),
        changed_paths: Vec::new(),
    };
    assert!(matches!(
        exec_respond(&sandbox, &response).await.unwrap().unwrap(),
        ExoToolOutcome::Ok {
            verification_passed: true,
            ..
        }
    ));
    let empty_suite = NonEmptyVec::from_head_tail(
        "python3".into(),
        ["-m", "unittest", "-k", "absent_case", "test_candidate"].map(str::to_string),
    );
    // unittest reports no tests with status 5 on Python 3.13; older runners can exit 0.
    assert!(matches!(
        sandbox
            .seal_checkpoint(TurnId(1), "empty suite", &empty_suite)
            .await
            .unwrap(),
        Err(ModelVisibleToolError::CommitVerificationFailed {
            exit_code: Some(0 | 5),
            ..
        })
    ));
    // Older flights have checkpoint identities but no evidence that a check ran on this tree.
    let mut historical = serde_json::to_value(checkpoint).unwrap();
    historical.as_object_mut().unwrap().remove("verification");
    historical["tree_digest"]
        .as_object_mut()
        .unwrap()
        .remove("git_tree_sha");
    sandbox.restore_checkpoints(BTreeMap::from([(
        TurnId(0),
        serde_json::from_value(historical).unwrap(),
    )]));
    assert!(!sandbox
        .rewind_workspace(TurnId(0))
        .await
        .unwrap()
        .unwrap()
        .verifies_current_tree());
    assert!(matches!(
        exec_respond(&sandbox, &response).await.unwrap().unwrap(),
        ExoToolOutcome::Ok {
            verification_passed: false,
            ..
        }
    ));
}

#[tokio::test]
async fn multi_actor_jj_workspaces_auto_rebase_octo_merge_conflicts_and_rewind_repl_reset() {
    let tmpl = template_repo();
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    copy_dir_recursive(&tmpl.git_only_path, &repo);
    std::fs::create_dir_all(repo.join("node_modules/.bin")).expect("mkdir node_modules/.bin");
    std::fs::write(repo.join("node_modules/.bin/mock_tool"), b"#!/bin/sh\necho ok\n")
        .expect("write mock_tool");

    let mut sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
        .await
        .expect("init colocated jj");

    // 1. Verify `Rewind` auto-resets the actor's persistent Python REPL session!
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/cancel.rs").expect("path"),
                old: "\"initial\"".to_string(),
                new: "\"scaffold_v1\"".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit v1")
    .expect("edit v1 ok");
    exec_commit(
        &mut sandbox,
        TurnId(0),
        &CommitRequest {
            message: "scaffold v1".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("commit t0")
    .expect("commit t0 ok");

    exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "ephemeral_state = 'mutated_after_t0'".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py bind")
    .expect("py bind ok");

    exec_rewind(
        &mut sandbox,
        &RewindRequest {
            to_turn: TurnId(0),
            lesson: "verify repl session auto-reset on rewind".to_string(),
        },
    )
    .await
    .expect("rewind t0")
    .expect("rewind t0 ok");

    let py_after_rewind = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "print('HAS_STATE=', 'ephemeral_state' in globals())".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py check")
    .expect("py check ok");
    match py_after_rewind {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => assert!(
            rendered_wire_body.contains("HAS_STATE= False"),
            "Rewind must reset persistent Python REPL state, got: {rendered_wire_body}"
        ),
        other => panic!("unexpected python outcome: {other:?}"),
    }

    // 2. Spawn 2 disjoint secondary `jj` child workspaces (`tests/spec` ⋈ `impl/lib`) off `@scaffold`.
    let spec_actor = ActorId::new("tests/spec").expect("spec_actor");
    let impl_actor = ActorId::new("impl/lib").expect("impl_actor");
    let mut spec_paths = BTreeSet::new();
    spec_paths.insert(WorkspaceRelPath::new("tests").expect("tests"));
    let mut impl_paths = BTreeSet::new();
    impl_paths.insert(WorkspaceRelPath::new("src/lib.rs").expect("src/lib.rs"));

    let spawned_spec = sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &spec_actor,
            WorkspaceLease {
                actor_id: spec_actor.clone(),
                owned_paths: OwnedPathSet::Prefixes(spec_paths),
                read_only: false,
            },
        )
        .await
        .expect("spawn spec workspace");
    let spawned_impl = sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &impl_actor,
            WorkspaceLease {
                actor_id: impl_actor.clone(),
                owned_paths: OwnedPathSet::Prefixes(impl_paths),
                read_only: false,
            },
        )
        .await
        .expect("spawn impl workspace");

    assert!(
        !spawned_spec.wired_env.contains_key("PATH"),
        "host build_actor_workspace_env must never clobber container ENV PATH"
    );
    assert!(spawned_spec.wired_env["EXO_PATH_PREPEND"].contains("/opt/exo/bin"));
    assert!(spawned_spec.wired_env["EXO_PATH_PREPEND"].contains("node_modules/.bin"));
    assert_eq!(spawned_spec.wired_env["GIT_CONFIG_COUNT"], "1");
    assert_eq!(spawned_spec.wired_env["GIT_CONFIG_KEY_0"], "safe.directory");
    assert_eq!(spawned_spec.wired_env["GIT_CONFIG_VALUE_0"], "*");
    assert!(spawned_spec.wired_env["PYTHONPATH"].contains("tests+spec"));
    assert!(
        !spawned_spec.wired_env["PYTHONPATH"].ends_with("/src"),
        "PYTHONPATH must never unconditionally inject <ws>/src: {}",
        spawned_spec.wired_env["PYTHONPATH"]
    );
    assert!(spawned_spec.wired_env["CARGO_TARGET_DIR"].starts_with("/tmp/exo_ctl/"));
    assert_eq!(spawned_spec.wired_env["CUDA_VISIBLE_DEVICES"], "");
    assert!(Path::new(&spawned_spec.workspace_rel_dir).join("node_modules").exists());

    // 3. Each child edits its owned path inside its isolated secondary workspace.
    sandbox.select_actor(&spec_actor).expect("select spec");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("tests/test_compute.rs").expect("path"),
                old: String::new(),
                new: "#[test]\nfn check_42() { assert_eq!(42, 42); }\n".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("spec edit io")
    .expect("spec edit ok");

    sandbox.select_actor(&impl_actor).expect("select impl");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs").expect("path"),
                old: "    1".to_string(),
                new: "    42".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("impl edit io")
    .expect("impl edit ok");

    // 4. Parent updates `@scaffold` (`src/cancel.rs` -> `scaffold_v2`) and auto-rebases active children!
    sandbox.select_actor(&ActorId::root()).expect("select root");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/cancel.rs").expect("path"),
                old: "\"scaffold_v1\"".to_string(),
                new: "\"scaffold_v2\"".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("root v2 edit")
    .expect("root v2 ok");
    exec_commit(
        &mut sandbox,
        TurnId(1),
        &CommitRequest {
            message: "scaffold v2".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("root v2 commit")
    .expect("root v2 commit ok");

    let parent_v2_commit = sandbox
        .actor_effective_commit(&ActorId::root())
        .await
        .expect("parent_v2_commit");
    let rebased = sandbox
        .rebase_children_onto_updated_scaffold(
            &parent_v2_commit,
            &[spec_actor.clone(), impl_actor.clone()],
        )
        .await
        .expect("rebase children");
    assert_eq!(rebased.len(), 2);
    assert!(rebased.iter().all(|r| !r.has_conflicts));

    // Both children see `scaffold_v2` in their secondary workspaces while keeping their own diffs!
    let child_cancel = std::fs::read_to_string(
        repo.join(&spawned_impl.workspace_rel_dir)
            .join("src/cancel.rs"),
    )
    .expect("read rebased cancel.rs");
    assert!(child_cancel.contains("scaffold_v2"));

    // 5. Clean `OctoMerge` integrates both child commits into `root`!
    let spec_commit = sandbox
        .actor_effective_commit(&spec_actor)
        .await
        .expect("spec commit");
    let impl_commit = sandbox
        .actor_effective_commit(&impl_actor)
        .await
        .expect("impl commit");
    let octo = sandbox
        .octo_merge_children(
            &ActorId::root(),
            &[(spec_actor.clone(), spec_commit), (impl_actor.clone(), impl_commit)],
            "octo-merge spec + impl",
        )
        .await
        .expect("octo_merge_children");
    assert!(!octo.has_conflicts, "conflicts: {:?}", octo.conflicted_paths);
    assert!(repo.join("tests/test_compute.rs").is_file());
    assert!(
        std::fs::read_to_string(repo.join("src/lib.rs"))
            .expect("read merged lib.rs")
            .contains("42")
    );

    // 6. Conflicting child commits are detected cleanly by `octo_merge_children` without panicking,
    // and restored in milliseconds via `rewind_to_op` before `finalize_to_git_head`!
    let c1 = ActorId::new("conflict/left").expect("c1");
    let c2 = ActorId::new("conflict/right").expect("c2");
    sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &c1,
            WorkspaceLease {
                actor_id: c1.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .expect("spawn c1");
    sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &c2,
            WorkspaceLease {
                actor_id: c2.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .expect("spawn c2");

    sandbox.select_actor(&c1).expect("select c1");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs").expect("path"),
                old: "    42".to_string(),
                new: "    101".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("c1 edit")
    .expect("c1 ok");

    sandbox.select_actor(&c2).expect("select c2");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs").expect("path"),
                old: "    42".to_string(),
                new: "    202".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("c2 edit")
    .expect("c2 ok");

    sandbox.select_actor(&ActorId::root()).expect("select root");
    let c1_sha = sandbox.actor_effective_commit(&c1).await.expect("c1 sha");
    let c2_sha = sandbox.actor_effective_commit(&c2).await.expect("c2 sha");
    let conflict_merge = sandbox
        .octo_merge_children(
            &ActorId::root(),
            &[(c1.clone(), c1_sha), (c2.clone(), c2_sha)],
            "conflict merge",
        )
        .await
        .expect("conflict octo_merge_children");
    assert!(conflict_merge.has_conflicts, "expected jj conflict detection");
    assert!(
        conflict_merge
            .conflicted_paths
            .contains(&WorkspaceRelPath::new("src/lib.rs").expect("path")),
        "expected src/lib.rs in {:?}",
        conflict_merge.conflicted_paths
    );

    // `octo_merge_children` already rolled back the conflict actor-locally, and global `rewind_to_op`
    // is strictly forbidden while `actors.len() > 1`!
    assert!(
        sandbox
            .rewind_to_op(&conflict_merge.pre_merge_op_id)
            .await
            .is_err(),
        "global rewind_to_op must fail closed when sibling workspaces are active!"
    );
    for child in [&spec_actor, &impl_actor, &c1, &c2] {
        sandbox
            .cleanup_child_workspace(child, None)
            .await
            .expect("cleanup child workspace");
    }
    assert_eq!(sandbox.actor_count(), 1);
    assert!(
        !std::fs::read_to_string(repo.join("src/lib.rs"))
            .expect("read lib after conflict rollback")
            .contains("<<<<<<<")
    );

    // 7. Mutating `verify_cmd` inside `Commit` (`digest_before != digest_after_verify`) MUST fail closed
    //    with `CommitVerificationFailed` and roll back the side-effect via actor-local `jj restore`!
    let before_lib = std::fs::read_to_string(repo.join("src/lib.rs")).expect("read lib before");
    let mutating_argv = NonEmptyVec::from_head_tail(
        "python3".to_string(),
        [
            "-c",
            "from pathlib import Path; Path('src/lib.rs').write_text('//verify-side-effect')",
        ]
        .map(str::to_string),
    );
    sandbox.set_configured_verification_argv(Some(mutating_argv.clone()));
    let mutating_commit = exec_commit(
        &mut sandbox,
        TurnId(90),
        &CommitRequest {
            message: "mutating verify_cmd must not seal".to_string(),
            verify_cmd: mutating_argv,
        },
    )
    .await
    .expect("mutating commit io");
    assert!(
        matches!(
            mutating_commit,
            Err(ModelVisibleToolError::CommitVerificationFailed { .. })
        ),
        "mutating verify_cmd must fail closed: {mutating_commit:?}"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/lib.rs")).expect("read lib after"),
        before_lib,
        "mutating verify_cmd side-effect must be rolled back"
    );

    // 8. Under `snapshot.auto-track = "none()"`, a `2 MiB` binary artifact created in `Bash` stays
    //    `100%` untracked by construction (emitting `[untracked new files: ...]`), AND once explicitly
    //    tracked via `track_workspace_paths` snapshots cleanly under `snapshot.max-new-file-size = "64MiB"`!
    let spill_and_bin = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "mkdir -p .exo_spill && echo spill > .exo_spill/cmd_t9.log && python3 -c \"open('.pytest_cache_bin_check', 'wb').write(b'\\\\x7fELF' + b'\\\\x00' * (2 * 1024 * 1024)); import os; os.remove('.pytest_cache_bin_check')\""
                .to_string(),
            timeout_ms: Some(15_000),
        },
    )
    .await
    .expect("spill_and_bin io")
    .expect("spill_and_bin ok");
    assert!(matches!(
        spill_and_bin,
        ExoToolOutcome::Ok {
            tracked_tree_mutated: false,
            ..
        }
    ));

    let pre_2mb_commit = sandbox
        .actor_effective_commit(&ActorId::root())
        .await
        .expect("pre_2mb_commit");
    let create_2mb = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "python3 -c \"open('big_tool.bin', 'wb').write(b'A' * (2 * 1024 * 1024))\""
                .to_string(),
            timeout_ms: Some(15_000),
        },
    )
    .await
    .expect("2 MiB bash io")
    .expect("2 MiB bash ok");
    match create_2mb {
        ExoToolOutcome::Ok {
            rendered_wire_body,
            tracked_tree_mutated,
            ..
        } => {
            assert!(
                !tracked_tree_mutated,
                "untracked Bash binary must NOT auto-track under snapshot.auto-track = none()!"
            );
            assert!(
                rendered_wire_body.contains("[untracked new files: big_tool.bin"),
                "expected untracked file hint in: {rendered_wire_body}"
            );
        }
        other => panic!("unexpected 2 MiB bash outcome: {other:?}"),
    }
    let big_rel = WorkspaceRelPath::new("big_tool.bin").expect("rel");
    sandbox
        .track_workspace_paths(std::slice::from_ref(&big_rel))
        .await
        .expect("explicit track_workspace_paths under 64MiB cap");
    assert!(
        sandbox
            .tracked_tree_digest()
            .await
            .expect("digest with 2MiB tracked")
            .non_empty_vs_base
    );
    sandbox
        .restore_active_workspace_to_commit(&pre_2mb_commit)
        .await
        .expect("restore_active_workspace_to_commit");
    assert!(!repo.join("big_tool.bin").exists());

    let original_base = sandbox.base_git_rev().to_string();
    let final_head = sandbox
        .finalize_to_git_head()
        .await
        .expect("finalize_to_git_head");
    assert_ne!(final_head, original_base);
    let git_head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&repo)
        .output()
        .expect("git rev-parse HEAD");
    assert_eq!(String::from_utf8_lossy(&git_head.stdout).trim(), final_head);

    // 9. `init_or_attach_with_base` preserves explicit `original_base` even after `HEAD` advanced!
    let reattached = JjSandbox::init_or_attach_with_base(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
        Some(&original_base),
    )
    .await
    .expect("init_or_attach_with_base");
    assert_eq!(reattached.base_git_rev(), original_base);
    let reattached_patch = reattached
        .extract_git_patch_against_base()
        .await
        .expect("patch vs original base");
    assert!(!reattached_patch.trim().is_empty());
}

#[tokio::test]
async fn root_approach_a_and_b_auto_track_none_out_of_tree_pep660_and_posix_model_errors() {
    use std::os::unix::fs::PermissionsExt;

    let tmpl = template_repo();
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    copy_dir_recursive(&tmpl.git_only_path, &repo);

    // Pre-populate `<repo>/target` (Boa warm target dir) and nested `*/*/node_modules`!
    std::fs::create_dir_all(repo.join("target/release")).expect("mkdir target");
    std::fs::create_dir_all(repo.join("frontend/node_modules/ui_kit")).expect("mkdir frontend nm");
    std::fs::write(
        repo.join("frontend/node_modules/ui_kit/index.js"),
        b"export const BTN = 'ok';\n",
    )
    .expect("write frontend nm");
    std::fs::create_dir_all(repo.join("packages/web/node_modules/dep")).expect("mkdir pkg nm");
    std::fs::write(
        repo.join("packages/web/node_modules/dep/mod.js"),
        b"export const DEP_VER = 7;\n",
    )
    .expect("write pkg nm");

    // Seed an editable Python package in `<repo>/editable_pkg` so we can verify PEP 660 redirect
    // from `<repo>` -> `<child_ws>` AND `sys.modules` eviction across `Edit`!
    std::fs::create_dir_all(repo.join("editable_pkg")).expect("mkdir editable_pkg");
    std::fs::write(repo.join("editable_pkg/__init__.py"), b"").expect("init py");
    std::fs::write(
        repo.join("editable_pkg/calc.py"),
        b"def val() -> int:\n    return 100\n",
    )
    .expect("calc py");
    for args in [&["add", "editable_pkg"][..], &["commit", "-q", "-m", "add editable_pkg"][..]] {
        let st = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@local")
            .status()
            .expect("git commit editable_pkg");
        assert!(st.success());
    }

    let mut sandbox =
        JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
            ),
            WorkspaceLease::default(),
        )
            .await
            .expect("init_or_attach");

    // 1. `.jj/repo/config.toml` sets `auto-track = "none()"` + `max-new-file-size = "64MiB"`, and
    //    `root` preserves warm `<repo>/target` instead of forcing cold `/tmp` rebuilds!
    let jj_cfg = std::fs::read_to_string(repo.join(".jj/repo/config.toml")).expect("read jj cfg");
    assert!(jj_cfg.contains("auto-track = \"none()\""));
    assert!(jj_cfg.contains("max-new-file-size = \"64MiB\""));
    assert_eq!(
        sandbox.active_wired_env()["CARGO_TARGET_DIR"],
        repo.join("target").display().to_string(),
        "root must preserve pre-existing <repo>/target instead of redirecting to /tmp!"
    );

    // 2. `Edit` creating a new file in `pkg/build/helper.rs` sets mode `0o644` (not `0o600`!),
    //    tracks it via `jj file track`, and root-anchored `/build/` does NOT hide `pkg/build/`!
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("pkg/build/helper.rs").unwrap(),
                old: String::new(),
                new: "pub const NESTED_BUILD_MARKER: u32 = 777;\n".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit pkg/build/helper.rs io")
    .expect("edit pkg/build/helper.rs ok");

    let helper_mode = std::fs::metadata(repo.join("pkg/build/helper.rs"))
        .expect("helper meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        helper_mode, 0o644,
        "Edit new file mode must be 0o644 (not NamedTempFile 0o600), got {helper_mode:#o}"
    );
    let rg_nested = exec_rg(
        &sandbox,
        &RgRequest {
            pat: "NESTED_BUILD_MARKER".to_string(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: 10,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        },
    )
    .await
    .expect("rg io")
    .expect("rg ok");
    match rg_nested {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => assert!(
            rendered_wire_body.contains("pkg/build/helper.rs"),
            "root-anchored /build/ must NOT hide pkg/build/helper.rs in rg: {rendered_wire_body}"
        ),
        other => panic!("unexpected rg outcome: {other:?}"),
    }

    // Meanwhile root `build/out.o` created in `Bash` IS ignored (`0` untracked noise, `0` mutation):
    let root_build_bash = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "mkdir -p build .gocache .vulture-cache && echo bin > build/out.o && echo c > .gocache/x"
                .to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("bash build io")
    .expect("bash build ok");
    match root_build_bash {
        ExoToolOutcome::Ok {
            rendered_wire_body,
            tracked_tree_mutated,
            ..
        } => {
            assert!(!tracked_tree_mutated);
            assert!(!rendered_wire_body.contains("[untracked new files:"));
        }
        other => panic!("unexpected bash build outcome: {other:?}"),
    }

    // Seal root checkpoint t0 so child spawns with `pkg/build/helper.rs` & `editable_pkg/calc.py`.
    exec_commit(
        &mut sandbox,
        TurnId(0),
        &CommitRequest {
            message: "seal root t0".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("commit t0 io")
    .expect("commit t0 ok");

    // 3. Out-of-tree child workspace: nested `*/node_modules` & `*/*/node_modules` readable via
    //    `Read`/`Rg`, PEP 660 finder redirect from `<repo>` -> `<child_ws>`, `sys.modules` eviction
    //    on `Edit`, and actor-local `Rewind` + monotonic `rewind_floor`!
    let child_a = ActorId::new("impl/alpha").unwrap();
    let child_b = ActorId::new("impl/beta").unwrap();
    let spawned_a = sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &child_a,
            WorkspaceLease {
                actor_id: child_a.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .expect("spawn child_a");
    let _spawned_b = sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &child_b,
            WorkspaceLease {
                actor_id: child_b.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .expect("spawn child_b");
    assert!(spawned_a.wired_env["CARGO_TARGET_DIR"].starts_with("/tmp/exo_ctl/"));

    sandbox.select_actor(&child_a).expect("select child_a");
    let nm_read = exec_read(
        &sandbox,
        &ReadRequest {
            spans: NonEmptyVec::from_head_tail(
                LineSpanSpec {
                    path: WorkspaceRelPath::new("frontend/node_modules/ui_kit/index.js").unwrap(),
                    lo: Some(1),
                    hi: Some(5),
                },
                [LineSpanSpec {
                    path: WorkspaceRelPath::new("packages/web/node_modules/dep/mod.js").unwrap(),
                    lo: Some(1),
                    hi: Some(5),
                }],
            ),
        },
    )
    .await
    .expect("nm read io")
    .expect("nm read ok");
    match nm_read {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => {
            assert!(rendered_wire_body.contains("BTN = 'ok'"));
            assert!(rendered_wire_body.contains("DEP_VER = 7"));
        }
        other => panic!("expected symlinked node_modules Read ok, got {other:?}"),
    }

    // Edit `editable_pkg/calc.py` in `child_a` to `200`, register a simulated PEP 660 meta_path
    // finder hardcoded to `<repo>/editable_pkg` (re-running `sitecustomize`), and verify import
    // resolves to `<child_a_ws>/editable_pkg/calc.py` (`200`), then after `Edit` -> `300` immediately
    // reloads `300` (`sys.modules` eviction!) while `<repo>/editable_pkg/calc.py` stays `100`!
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("editable_pkg/calc.py").unwrap(),
                old: "return 100".to_string(),
                new: "return 200".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit calc 200 io")
    .expect("edit calc 200 ok");
    exec_commit(
        &mut sandbox,
        TurnId(1),
        &CommitRequest {
            message: "child_a t1 = 200".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("child_a commit t1 io")
    .expect("child_a commit t1 ok");

    let repo_canon_str = repo.canonicalize().unwrap().display().to_string();
    let py_pep660 = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: format!(
                concat!(
                    "import importlib.machinery, importlib.util, os, sys, sitecustomize\n",
                    "REPO = {repo:?}\n",
                    "class Pep660RepoFinder:\n",
                    "    @classmethod\n",
                    "    def find_spec(cls, fullname, path=None, target=None):\n",
                    "        if fullname == 'editable_pkg':\n",
                    "            p = os.path.join(REPO, 'editable_pkg', '__init__.py')\n",
                    "            return importlib.util.spec_from_file_location(fullname, p, submodule_search_locations=[os.path.join(REPO, 'editable_pkg')])\n",
                    "        if fullname == 'editable_pkg.calc':\n",
                    "            p = os.path.join(REPO, 'editable_pkg', 'calc.py')\n",
                    "            return importlib.util.spec_from_file_location(fullname, p)\n",
                    "        return None\n",
                    "sys.meta_path.insert(0, Pep660RepoFinder)\n",
                    "import importlib; importlib.reload(sitecustomize)\n",
                    "import editable_pkg.calc as c\n",
                    "assert c.val() == 200, f'got {{c.val()}} from {{c.__file__}}'\n",
                    "print('PEP660_V1=', c.val())\n"
                ),
                repo = repo_canon_str
            ),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py pep660 io")
    .expect("py pep660 ok");
    match py_pep660 {
        ExoToolOutcome::Ok {
            rendered_wire_body,
            exit_code,
            ..
        } => {
            assert_eq!(exit_code, Some(0), "pep660 failed: {rendered_wire_body}");
            assert!(rendered_wire_body.contains("PEP660_V1= 200"));
        }
        other => panic!("unexpected py_pep660: {other:?}"),
    }

    // Edit `editable_pkg/calc.py` -> `300`: next REPL turn MUST evict cached `editable_pkg.calc`!
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("editable_pkg/calc.py").unwrap(),
                old: "return 200".to_string(),
                new: "return 300".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit calc 300 io")
    .expect("edit calc 300 ok");

    let py_evicted = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "import editable_pkg.calc as c2\nassert c2.val() == 300\nprint('PEP660_V2=', c2.val())\n"
                .to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py evicted io")
    .expect("py evicted ok");
    match py_evicted {
        ExoToolOutcome::Ok {
            rendered_wire_body,
            exit_code,
            ..
        } => {
            assert_eq!(exit_code, Some(0), "eviction failed: {rendered_wire_body}");
            assert!(rendered_wire_body.contains("PEP660_V2= 300"));
        }
        other => panic!("unexpected py_evicted: {other:?}"),
    }
    assert!(
        std::fs::read_to_string(repo.join("editable_pkg/calc.py"))
            .unwrap()
            .contains("return 100"),
        "primary <repo>/editable_pkg/calc.py must remain 100% untouched!"
    );

    // Mutate `child_b`, then actor-locally `Rewind` `child_a` to `TurnId(1)` (`200`): `child_b` MUST
    // keep its edit untouched, and `advance_actor_rewind_floor(TurnId(2))` MUST block rewinding to `t1`!
    sandbox.select_actor(&child_b).expect("select child_b");
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/cancel.rs").unwrap(),
                old: "\"initial\"".to_string(),
                new: "\"sibling_beta_intact\"".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("child_b edit io")
    .expect("child_b edit ok");

    sandbox.select_actor(&child_a).expect("select child_a");
    exec_rewind(
        &mut sandbox,
        &RewindRequest {
            to_turn: TurnId(1),
            lesson: "revert 300 -> 200 actor-locally".to_string(),
        },
    )
    .await
    .expect("actor-local rewind io")
    .expect("actor-local rewind ok");

    sandbox.select_actor(&child_b).expect("select child_b");
    let beta_read = exec_read(
        &sandbox,
        &ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/cancel.rs").unwrap(),
                lo: Some(1),
                hi: Some(5),
            }),
        },
    )
    .await
    .expect("beta read io")
    .expect("beta read ok");
    match beta_read {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => assert!(
            rendered_wire_body.contains("sibling_beta_intact"),
            "actor-local Rewind on child_a must NEVER wipe sibling child_b: {rendered_wire_body}"
        ),
        other => panic!("unexpected beta_read: {other:?}"),
    }

    sandbox.advance_actor_rewind_floor(&child_a, TurnId(2));
    sandbox.select_actor(&child_a).expect("select child_a");
    let below_floor = exec_rewind(
        &mut sandbox,
        &RewindRequest {
            to_turn: TurnId(1),
            lesson: "must fail below floor".to_string(),
        },
    )
    .await
    .expect("below_floor io");
    assert!(
        matches!(
            below_floor,
            Err(ModelVisibleToolError::SupervisionRejected { .. })
        ),
        "rewind below monotonic rewind_floor must return SupervisionRejected, got {below_floor:?}"
    );

    // 4. Root Approach B: POSIX user-space tool mistakes (`ENOENT` verify_cmd, `ENOTDIR` edit path,
    //    `0000` chmod dir) return `ModelVisibleToolError`, NEVER `HarnessInternalError`!
    sandbox.select_actor(&ActorId::root()).expect("select root");
    let missing_verify = exec_commit(
        &mut sandbox,
        TurnId(5),
        &CommitRequest {
            message: "missing pytest".to_string(),
            verify_cmd: NonEmptyVec::singleton("nonexistent_pytest_binary_xyz".to_string()),
        },
    )
    .await
    .expect("missing verify_cmd must NOT return HarnessInternalError!");
    assert!(matches!(
        missing_verify,
        Err(ModelVisibleToolError::CommitVerificationFailed { .. })
    ));

    let enotdir_edit = exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs/sub.rs").unwrap(),
                old: String::new(),
                new: "x\n".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("ENOTDIR edit must NOT return HarnessInternalError!");
    assert!(matches!(
        enotdir_edit,
        Err(ModelVisibleToolError::ToolExecutionIo { .. } | ModelVisibleToolError::PathNotFound { .. })
    ));

    let locked_dir = repo.join("locked_sub");
    std::fs::create_dir_all(&locked_dir).expect("mkdir locked_sub");
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 0000");
    let chmod_bash_res = exec_bash(
        &mut sandbox,
        &BashRequest {
            cmd: "echo ok".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await;
    std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755))
        .expect("restore chmod 0755");
    std::fs::remove_dir_all(&locked_dir).expect("rm locked_sub");
    assert!(
        chmod_bash_res.is_ok(),
        "0000 directory during JjSandbox snapshot must never abort episode with HarnessInternalError: {chmod_bash_res:?}"
    );

    sandbox
        .cleanup_child_workspace(&child_a, None)
        .await
        .expect("cleanup child_a");
    sandbox
        .cleanup_child_workspace(&child_b, None)
        .await
        .expect("cleanup child_b");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pure_rust_git_unified_patch_passes_git_apply_check_across_moves_no_eol_and_binary_skips() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("patch_repo");
    std::fs::create_dir_all(repo.join("src")).expect("mkdir src");

    let initial_files: Vec<(&str, &[u8])> = vec![
        ("src/lib.rs", b"pub fn answer() -> u32 {\n    41\n}\n"),
        ("src/move_me.rs", b"pub const MOVED_TAG: &str = \"v1\";\n"),
        ("obsolete.txt", b"delete this whole file\nline two\n"),
        ("win_crlf.txt", b"first\r\nsecond = 10\r\nthird\r\n"),
        ("had_eol.txt", b"line_a\nline_b_with_eol\n"),
        ("lacked_eol.txt", b"line_a\nline_b_without_eol"),
    ];
    for (rel, content) in &initial_files {
        let full = repo.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).expect("mkdir parent");
        }
        std::fs::write(&full, content).expect("write initial file");
    }

    let run_git = |cwd: &Path, args: &[&str]| -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@local")
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {args:?} in {} failed: {}",
            cwd.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    run_git(&repo, &["init", "-q"]);
    run_git(&repo, &["add", "."]);
    run_git(&repo, &["commit", "-q", "-m", "base commit"]);
    let base_rev = run_git(&repo, &["rev-parse", "HEAD"]);

    let apply_target = tmp.path().join("apply_target");
    copy_dir_recursive(&repo, &apply_target);

    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init_or_attach");

    // 1. Modify `src/lib.rs` and `win_crlf.txt`.
    std::fs::write(repo.join("src/lib.rs"), b"pub fn answer() -> u32 {\n    42\n}\n")
        .expect("modify src/lib.rs");
    std::fs::write(repo.join("win_crlf.txt"), b"first\r\nsecond = 99\r\nthird\r\n")
        .expect("modify win_crlf.txt");

    // 2. Delete `obsolete.txt` and move `src/move_me.rs` -> `src/moved/destination.rs`.
    std::fs::remove_file(repo.join("obsolete.txt")).expect("rm obsolete.txt");
    std::fs::remove_file(repo.join("src/move_me.rs")).expect("rm src/move_me.rs");
    std::fs::create_dir_all(repo.join("src/moved")).expect("mkdir src/moved");
    std::fs::write(
        repo.join("src/moved/destination.rs"),
        b"pub const MOVED_TAG: &str = \"v2_relocated\";\n",
    )
    .expect("write moved file");

    // 3. Exercise all 3 missing-newline-at-EOF transitions + 0-byte added file + normal added file.
    std::fs::write(repo.join("had_eol.txt"), b"line_a\nline_b_dropped_eol")
        .expect("drop trailing newline");
    std::fs::write(repo.join("lacked_eol.txt"), b"line_a\nline_b_gained_eol\n")
        .expect("add trailing newline");
    std::fs::write(repo.join("added_no_eol.txt"), b"fresh file without newline")
        .expect("write added_no_eol.txt");
    std::fs::write(repo.join("added_empty.txt"), b"").expect("write 0-byte file");
    std::fs::write(repo.join("added_normal.rs"), b"pub const OK: bool = true;\n")
        .expect("write added_normal.rs");

    // 4. Track binary blob (NUL byte) and >1 MiB blob to prove unified patch generation skips both cleanly.
    std::fs::create_dir_all(repo.join("assets")).expect("mkdir assets");
    std::fs::write(repo.join("assets/icon.bin"), b"\x00\x89PNG\r\n\x1a\n\x00\x01")
        .expect("write binary blob");
    std::fs::write(repo.join("assets/oversized.txt"), vec![b'A'; 1024 * 1024 + 256])
        .expect("write >1MiB blob");

    let tracked_new = [
        "src/moved/destination.rs",
        "added_no_eol.txt",
        "added_empty.txt",
        "added_normal.rs",
        "assets/icon.bin",
        "assets/oversized.txt",
    ]
    .into_iter()
    .map(|p| WorkspaceRelPath::new(p).expect("valid rel path"))
    .collect::<Vec<_>>();
    sandbox
        .track_workspace_paths(&tracked_new)
        .await
        .expect("track_workspace_paths");

    let patch = sandbox
        .extract_git_patch_against_base()
        .await
        .expect("extract_git_patch_against_base");
    assert!(
        !patch.contains("assets/icon.bin") && !patch.contains("assets/oversized.txt"),
        "binary NUL and >1MiB blobs must be omitted from text unified patch"
    );
    assert!(
        patch.contains("\\ No newline at end of file"),
        "missing-EOF-newline marker must be emitted: {patch}"
    );

    let patch_file = tmp.path().join("generated.patch");
    std::fs::write(&patch_file, patch.as_bytes()).expect("write generated.patch");
    let patch_arg = patch_file.to_str().expect("utf8 patch path");

    // External `git apply --check` + `git apply` oracle on pristine `base_rev` repository!
    run_git(&apply_target, &["apply", "--check", patch_arg]);
    run_git(&apply_target, &["apply", patch_arg]);

    assert_eq!(
        std::fs::read(apply_target.join("src/lib.rs")).expect("lib.rs"),
        b"pub fn answer() -> u32 {\n    42\n}\n"
    );
    assert_eq!(
        std::fs::read(apply_target.join("win_crlf.txt")).expect("win_crlf.txt"),
        b"first\r\nsecond = 99\r\nthird\r\n"
    );
    assert!(!apply_target.join("obsolete.txt").exists());
    assert!(!apply_target.join("src/move_me.rs").exists());
    assert_eq!(
        std::fs::read(apply_target.join("src/moved/destination.rs")).expect("destination.rs"),
        b"pub const MOVED_TAG: &str = \"v2_relocated\";\n"
    );
    assert_eq!(
        std::fs::read(apply_target.join("had_eol.txt")).expect("had_eol.txt"),
        b"line_a\nline_b_dropped_eol"
    );
    assert_eq!(
        std::fs::read(apply_target.join("lacked_eol.txt")).expect("lacked_eol.txt"),
        b"line_a\nline_b_gained_eol\n"
    );
    assert_eq!(
        std::fs::read(apply_target.join("added_no_eol.txt")).expect("added_no_eol.txt"),
        b"fresh file without newline"
    );
    assert_eq!(
        std::fs::read(apply_target.join("added_empty.txt")).expect("added_empty.txt"),
        b""
    );
    assert_eq!(
        std::fs::read(apply_target.join("added_normal.rs")).expect("added_normal.rs"),
        b"pub const OK: bool = true;\n"
    );

    // Also verify `diff_between_commits_filtered` excludes `OwnedPathSet` prefixes cleanly.
    let head_eff = sandbox
        .actor_effective_commit(&ActorId::root())
        .await
        .expect("actor_effective_commit");
    let excluded = OwnedPathSet::Prefixes(BTreeSet::from([
        WorkspaceRelPath::new("src/moved").expect("src/moved"),
    ]));
    let filtered_patch = sandbox
        .diff_between_commits_filtered(&base_rev, &head_eff, &[excluded])
        .await
        .expect("diff_between_commits_filtered");
    assert!(!filtered_patch.contains("src/moved/destination.rs"));
    let filtered_file = tmp.path().join("filtered.patch");
    std::fs::write(&filtered_file, filtered_patch.as_bytes()).expect("write filtered.patch");
    let apply_filtered_target = tmp.path().join("apply_filtered_target");
    copy_dir_recursive(&repo, &apply_filtered_target);
    run_git(&apply_filtered_target, &["reset", "--hard", &base_rev]);
    run_git(&apply_filtered_target, &["clean", "-fdx"]);
    run_git(
        &apply_filtered_target,
        &["apply", "--check", filtered_file.to_str().expect("utf8")],
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chmod_0000_unreadable_dir_resilience_and_finalize_to_git_head_restores_gitignore() {
    use std::os::unix::fs::PermissionsExt as _;

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("resilience_repo");
    std::fs::create_dir_all(repo.join("src")).expect("mkdir src");
    std::fs::create_dir_all(repo.join("frontend/node_modules/ui_kit")).expect("mkdir frontend nm");
    std::fs::create_dir_all(repo.join("packages/web/node_modules/dep"))
        .expect("mkdir nested packages nm");

    let gitignore_bytes = b"*.log\nnode_modules/\n";
    std::fs::write(repo.join(".gitignore"), gitignore_bytes).expect("write .gitignore");
    std::fs::write(repo.join("src/app.py"), b"VALUE = 1\n").expect("write src/app.py");
    std::fs::write(
        repo.join("frontend/node_modules/ui_kit/index.js"),
        b"export const SYMLINK_NM_HIT = 'alpha_ui';\n",
    )
    .expect("write frontend nm js");
    std::fs::write(
        repo.join("packages/web/node_modules/dep/mod.js"),
        b"export const NESTED_NM_HIT = 'beta_dep';\n",
    )
    .expect("write nested nm js");

    let run_git = |args: &[&str]| -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@local")
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    run_git(&["init", "-q"]);
    std::fs::write(repo.join("test_candidate.py"), CHECK_SOURCE).expect("write candidate check");
    run_git(&["add", ".gitignore", "src/app.py", "test_candidate.py"]);
    run_git(&["commit", "-q", "-m", "initial commit with gitignore"]);
    let base_rev = run_git(&["rev-parse", "HEAD"]);

    let mut sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init_or_attach");

    // 1. Spawn child workspace and verify in-process `exec_rg` searches symlinked `*/node_modules`
    // and `*/*/node_modules` directories cleanly (`ADR-02`).
    let child_id = ActorId::new("impl/rg_nm").expect("actor id");
    sandbox
        .spawn_child_workspace(
            &ActorId::root(),
            &child_id,
            WorkspaceLease {
                actor_id: child_id.clone(),
                owned_paths: OwnedPathSet::Unrestricted,
                read_only: false,
            },
        )
        .await
        .expect("spawn child_id");
    sandbox.select_actor(&child_id).expect("select child_id");

    for (nm_dir, needle) in [
        ("frontend/node_modules", "SYMLINK_NM_HIT"),
        ("packages/web/node_modules", "NESTED_NM_HIT"),
    ] {
        let rg_nm = exec_rg(
            &sandbox,
            &RgRequest {
                pat: needle.to_string(),
                path: WorkspaceRelPath::new(nm_dir).expect("nm path"),
                max_hits: 10,
                offset: 0,
                glob: None,
                case_insensitive: false,
                context_lines: 0,
            },
        )
        .await
        .expect("rg nm io")
        .expect("rg nm model ok");
        match rg_nm {
            ExoToolOutcome::Ok {
                rendered_wire_body, ..
            } => assert!(
                rendered_wire_body.contains(needle),
                "expected {needle} in symlinked {nm_dir}: {rendered_wire_body}"
            ),
            other => panic!("expected Rg Ok on {nm_dir}, got {other:?}"),
        }
    }
    sandbox.select_actor(&ActorId::root()).expect("select root");
    sandbox
        .cleanup_child_workspace(&child_id, None)
        .await
        .expect("cleanup child_id");

    // 2. Create a readable untracked file + an unreadable `0000` directory and verify all 4
    // workspace inspection calls succeed without `HarnessInternalError::JjFailure`.
    std::fs::write(repo.join("visible_untracked.txt"), b"hello\n")
        .expect("write visible_untracked.txt");
    let locked_vault = repo.join("unreadable_0000_vault");
    std::fs::create_dir_all(&locked_vault).expect("mkdir unreadable_0000_vault");
    std::fs::write(locked_vault.join("secret.txt"), b"locked\n").expect("write secret");
    std::fs::set_permissions(&locked_vault, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 0000 unreadable_0000_vault");

    let digest_res = sandbox.tracked_tree_digest().await;
    let changed_res = sandbox
        .changed_paths_vs_comparison_base(&ActorId::root())
        .await;
    let eff_res = sandbox.actor_effective_commit(&ActorId::root()).await;
    let untracked_res = sandbox.list_untracked_workspace_files().await;

    // Always restore permissions before assertions so tempdir cleanup succeeds even on failure.
    std::fs::set_permissions(&locked_vault, std::fs::Permissions::from_mode(0o755))
        .expect("restore chmod 0755");
    std::fs::remove_dir_all(&locked_vault).expect("remove unreadable_0000_vault");
    std::fs::remove_file(repo.join("visible_untracked.txt")).expect("remove visible_untracked.txt");

    assert!(digest_res.is_ok(), "tracked_tree_digest failed under 0000 dir: {digest_res:?}");
    assert!(
        changed_res.is_ok(),
        "changed_paths_vs_comparison_base failed under 0000 dir: {changed_res:?}"
    );
    assert!(
        eff_res.is_ok(),
        "actor_effective_commit failed under 0000 dir: {eff_res:?}"
    );
    let untracked_paths =
        untracked_res.expect("list_untracked_workspace_files failed under 0000 dir");
    assert!(
        untracked_paths
            .iter()
            .any(|p| p.as_str() == "visible_untracked.txt"),
        "visible_untracked.txt must still be listed: {untracked_paths:?}"
    );

    // 3. Edit `src/app.py`, seal a checkpoint, remove `.gitignore` on disk after snapshot/commit,
    // and verify `finalize_to_git_head` updates Git HEAD/index and restores `.gitignore`.
    exec_edit(
        &mut sandbox,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/app.py").expect("src/app.py"),
                old: "VALUE = 1".to_string(),
                new: "VALUE = 99".to_string(),
                replace_all: false,
            }),
        },
    )
    .await
    .expect("edit app.py io")
    .expect("edit app.py ok");

    exec_commit(
        &mut sandbox,
        TurnId(1),
        &CommitRequest {
            message: "bump VALUE to 99".to_string(),
            verify_cmd: checkpoint_check(),
        },
    )
    .await
    .expect("commit app.py io")
    .expect("commit app.py ok");

    let finalized_sha = sandbox
        .finalize_to_git_head()
        .await
        .expect("finalize_to_git_head");

    let git_head_sha = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(git_head_sha, finalized_sha);
    assert_ne!(git_head_sha, base_rev);
    assert_eq!(
        std::fs::read(repo.join(".gitignore")).expect("read .gitignore"),
        gitignore_bytes
    );
    let porcelain = run_git(&["status", "--porcelain"]);
    assert!(
        porcelain.is_empty(),
        "git status --porcelain must be clean after finalize_to_git_head, got: {porcelain:?}"
    );
    let git_diff = run_git(&["diff", "--binary", &base_rev, "HEAD"]);
    assert!(
        git_diff.contains("-VALUE = 1") && git_diff.contains("+VALUE = 99"),
        "git diff <base> HEAD must reflect finalized commit: {git_diff}"
    );
}

#[tokio::test]
async fn bash_and_python_timeouts_atomically_roll_back_tracked_and_untracked_mutations_and_reset_python_repl()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("timeout_rollback_repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::write(repo.join("src/app.py"), "VAL = 1\n").unwrap();
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "exo@portia.local"][..],
        &["config", "user.name", "Exo"][..],
        &["add", "."][..],
        &["commit", "-q", "-m", "base"][..],
    ] {
        assert!(std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .unwrap()
            .success());
    }

    // Verify `PayloadTruncated` wire error contains zero prompt-stuffing coaching suffix (`Q-3b`):
    let trunc_msg = ModelVisibleToolError::PayloadTruncated {
        channel: "edit".to_string(),
        max_tokens: 4096,
    }
    .to_string();
    assert!(!trunc_msg.contains("split large edits"));

    let mut sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sandbox");

    // 1. Seed Python REPL state, then trigger a `Bash` timeout that mutates `src/app.py` and creates `leak_bash.txt`:
    exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "REPL_TOKEN = 'alive_before_bash_timeout'".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py io")
    .expect("py ok");

    let bash_res = portia_exo::sandbox::exec_bash(
        &mut sandbox,
        &portia_exo::BashRequest {
            cmd: "printf 'VAL = 999\\n' > src/app.py && printf 'leak\\n' > leak_bash.txt && sleep 5"
                .to_string(),
            timeout_ms: Some(120),
        },
    )
    .await
    .expect("bash io");
    assert!(
        matches!(bash_res, Err(ModelVisibleToolError::CommandTimedOut { .. })),
        "expected CommandTimedOut on bash timeout, got: {bash_res:?}"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/app.py")).unwrap(),
        "VAL = 1\n",
        "Bash timeout must atomically restore tracked files"
    );
    assert!(
        !repo.join("leak_bash.txt").exists(),
        "Bash timeout must remove newly created untracked files"
    );

    let py_check_1 = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "print('HAS_REPL_TOKEN=', 'REPL_TOKEN' in globals())\nREPL_TOKEN_2 = 'seed2'"
                .to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py check 1 io")
    .expect("py check 1 ok");
    match py_check_1 {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => assert!(
            rendered_wire_body.contains("HAS_REPL_TOKEN= False"),
            "Bash timeout rollback must reset persistent Python REPL globals, got: {rendered_wire_body}"
        ),
        other => panic!("unexpected outcome: {other:?}"),
    }

    // 2. Trigger a `Python` timeout that mutates `src/app.py`, writes `leak_py.txt`, and poisons globals:
    let py_timeout_res = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: concat!(
                "import time\n",
                "open('src/app.py', 'w').write('VAL = 888\\n')\n",
                "open('leak_py.txt', 'w').write('leak\\n')\n",
                "REPL_TOKEN_2 = 'poisoned'\n",
                "time.sleep(5)\n",
            )
            .to_string(),
            timeout_ms: Some(120),
        },
    )
    .await
    .expect("py timeout io");
    assert!(
        matches!(
            py_timeout_res,
            Err(ModelVisibleToolError::CommandTimedOut { .. })
        ),
        "expected CommandTimedOut on python timeout, got: {py_timeout_res:?}"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/app.py")).unwrap(),
        "VAL = 1\n",
        "Python timeout must atomically restore tracked files"
    );
    assert!(
        !repo.join("leak_py.txt").exists(),
        "Python timeout must remove newly created untracked files"
    );

    let py_check_2 = exec_python(
        &mut sandbox,
        &PythonRequest {
            source: "print('HAS_REPL_TOKEN_2=', 'REPL_TOKEN_2' in globals())".to_string(),
            timeout_ms: Some(5_000),
        },
    )
    .await
    .expect("py check 2 io")
    .expect("py check 2 ok");
    match py_check_2 {
        ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } => assert!(
            rendered_wire_body.contains("HAS_REPL_TOKEN_2= False"),
            "Python timeout rollback must reset persistent Python REPL globals, got: {rendered_wire_body}"
        ),
        other => panic!("unexpected outcome: {other:?}"),
    }
}
