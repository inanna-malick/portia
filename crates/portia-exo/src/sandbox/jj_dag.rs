//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) enforcing
//! `snapshot.auto-track = "none()"`, out-of-tree `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` child
//! workspaces, PEP 660 `sitecustomize.py` redirects, actor-local `Rewind` + monotonic
//! `rewind_floor`, descendant auto-rebase, octopus merges, and Git `HEAD` finalization
//! (`ADR-02`, `ADR-04`, `ADR-07`, `ADR-09`).

use super::guest_exec::{exo_control_root_for_repo, PEP660_SITECUSTOMIZE_PY};
use super::guest_protocol::{
    ExecOutput, GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest,
};
use super::TRACKED_GIT_EXCLUDE_PATTERNS;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    ActorId, CheckpointId, NonEmptyVec, OwnedPathSet, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DEFAULT_JJ_CMD_TIMEOUT_MS: u64 = 120_000;
const DEFAULT_VERIFY_TIMEOUT_MS: u64 = 1_800_000;
const VERIFY_SPILL_LIMIT_BYTES: usize = 32 * 1024;

/// Deterministic digest of tracked/non-ignored `jj` workspace files relative to comparison base (`ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrackedTreeDigest {
    pub jj_change_id: String,
    pub jj_commit_id: String,
    pub jj_op_id: String,
    pub non_empty_vs_base: bool,
    pub diff_sha256: String,
}

/// Verified checkpoint entry stored in [`JjSandbox`]'s per-actor turn ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedCheckpoint {
    pub id: CheckpointId,
    pub message: String,
    #[serde(default)]
    pub sealed_commit_id: String,
    pub tree_digest: TrackedTreeDigest,
}

/// Receipt returned by [`JjSandbox::spawn_child_workspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpawnedChildWorkspace {
    pub child_actor: ActorId,
    pub workspace_rel_dir: String,
    pub scaffold_commit_id: String,
    pub child_wc_commit_id: String,
    pub jj_op_id: String,
    pub wired_env: BTreeMap<String, String>,
}

/// Per-child rebase status returned by [`JjSandbox::rebase_children_onto_updated_scaffold`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildRebaseOutcome {
    pub child_actor: ActorId,
    pub new_commit_id: String,
    pub jj_op_id: String,
    pub has_conflicts: bool,
    pub conflicted_paths: Vec<WorkspaceRelPath>,
}

/// Octopus merge receipt returned by [`JjSandbox::octo_merge_children`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OctoMergeOutcome {
    pub parent_actor: ActorId,
    pub merge_commit_id: String,
    pub pre_merge_op_id: String,
    pub post_merge_op_id: String,
    pub has_conflicts: bool,
    pub conflicted_paths: Vec<WorkspaceRelPath>,
}

#[derive(Debug, Clone)]
struct ActorWorkspaceEntry {
    rel_dir: String,
    lease: WorkspaceLease,
    comparison_base_rev: String,
    scaffold_commit_id: String,
    rewind_floor: TurnId,
    wired_env: BTreeMap<String, String>,
}

/// Parametric colocated `jj` repository controller over any [`GuestExecPort`] (`ADR-07`, `ADR-09`).
#[derive(Debug)]
pub struct JjSandbox<P: GuestExecPort> {
    port: P,
    base_git_rev: String,
    preserve_root_target_dir: bool,
    active_actor: ActorId,
    lease: WorkspaceLease,
    checkpoints: BTreeMap<TurnId, SealedCheckpoint>,
    actors: BTreeMap<ActorId, ActorWorkspaceEntry>,
    checkpoints_by_actor: BTreeMap<ActorId, BTreeMap<TurnId, SealedCheckpoint>>,
}

pub(super) fn default_vcs_env() -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert("JJ_USER".to_string(), "Exo".to_string());
    env.insert("JJ_EMAIL".to_string(), "exo@portia.local".to_string());
    env.insert("GIT_AUTHOR_NAME".to_string(), "Exo".to_string());
    env.insert("GIT_AUTHOR_EMAIL".to_string(), "exo@portia.local".to_string());
    env.insert("GIT_COMMITTER_NAME".to_string(), "Exo".to_string());
    env.insert(
        "GIT_COMMITTER_EMAIL".to_string(),
        "exo@portia.local".to_string(),
    );
    env.insert("GIT_CONFIG_COUNT".to_string(), "1".to_string());
    env.insert("GIT_CONFIG_KEY_0".to_string(), "safe.directory".to_string());
    env.insert("GIT_CONFIG_VALUE_0".to_string(), "*".to_string());
    env
}

fn build_actor_workspace_env_with_target(
    repo_root: &Path,
    ws_dir: &str,
    preserve_repo_target: bool,
) -> BTreeMap<String, String> {
    let repo_abs = repo_root.to_path_buf();
    let trimmed_ws = ws_dir.trim();
    let ws_abs = if trimmed_ws.is_empty() || trimmed_ws == "." {
        repo_abs.clone()
    } else if Path::new(trimmed_ws).is_absolute() {
        PathBuf::from(trimmed_ws)
    } else {
        repo_abs.join(trimmed_ws)
    };
    let repo_str = repo_abs.display().to_string();
    let ws_str = ws_abs.display().to_string();
    let ctl_root = exo_control_root_for_repo(&repo_abs);

    let slug = if ws_abs == repo_abs {
        "root".to_string()
    } else {
        ws_abs
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "root".to_string())
    };
    let shim_dir = ctl_root.join("py_shim").join(&slug);
    let tmp_dir = ctl_root.join("tmp").join(&slug);
    let spill_dir = ctl_root.join("spill").join(&slug);

    let mut prepend_parts = vec![
        "/opt/exo/bin".to_string(),
        format!("{ws_str}/node_modules/.bin"),
    ];
    if ws_str != repo_str {
        prepend_parts.push(format!("{repo_str}/node_modules/.bin"));
    }

    // Never inject `<ws>/src` unconditionally onto `PYTHONPATH` (avoids shadowing stdlib `types.py`);
    // `shim_dir/sitecustomize.py` redirects PEP 660 editable finders from `repo_str` -> `ws_str`.
    let py_path = format!("{}:{ws_str}", shim_dir.display());
    let cargo_target = if ws_abs == repo_abs && preserve_repo_target {
        repo_abs.join("target").display().to_string()
    } else {
        ctl_root.join("cargo_target").display().to_string()
    };

    let mut env = default_vcs_env();
    env.insert("EXO_PATH_PREPEND".to_string(), prepend_parts.join(":"));
    env.insert("PYTHONPATH".to_string(), py_path);
    env.insert("PYTHONSAFEPATH".to_string(), "1".to_string());
    env.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
    env.insert("EXO_PRIMARY_REPO_ROOT".to_string(), repo_str);
    env.insert("EXO_ACTOR_WS_ROOT".to_string(), ws_str);
    env.insert(
        "EXO_PY_SHIM_DIR".to_string(),
        shim_dir.display().to_string(),
    );
    env.insert("TMPDIR".to_string(), tmp_dir.display().to_string());
    env.insert("EXO_SPILL_DIR".to_string(), spill_dir.display().to_string());
    env.insert("CARGO_TARGET_DIR".to_string(), cargo_target);
    env.insert("CUDA_VISIBLE_DEVICES".to_string(), String::new());
    env
}

/// Build actor workspace environment (`EXO_PATH_PREPEND` with `/opt/exo/bin` + guest
/// `node_modules/.bin`, per-actor `TMPDIR`/`EXO_SPILL_DIR` under `/tmp/exo_ctl/<hash16>/`,
/// PEP 660 `PYTHONPATH=<py_shim>:<ws>` with `0` `<ws>/src` stdlib shadowing, preserved root
/// `<repo>/target` when present, and `CUDA_VISIBLE_DEVICES=""`).
#[must_use]
pub fn build_actor_workspace_env(repo_root: &Path, ws_rel_dir: &str) -> BTreeMap<String, String> {
    let preserve_target = (ws_rel_dir.trim().is_empty() || ws_rel_dir.trim() == ".")
        && repo_root.join("target").is_dir();
    build_actor_workspace_env_with_target(repo_root, ws_rel_dir, preserve_target)
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let half = (max_chars / 2).max(32);
    let head: String = trimmed.chars().take(half).collect();
    let total = trimmed.chars().count();
    let tail: String = trimmed.chars().skip(total.saturating_sub(half)).collect();
    format!("{head}\n...[truncated]...\n{tail}")
}

fn parse_conflict_path_lines(raw: &str) -> Vec<WorkspaceRelPath> {
    let mut paths = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate = trimmed
            .split_once("    ")
            .map_or(trimmed, |(left, _)| left.trim());
        if let Ok(rel) = WorkspaceRelPath::new(candidate) {
            if !paths.contains(&rel) {
                paths.push(rel);
            }
        }
    }
    paths
}

impl<P: GuestExecPort> JjSandbox<P> {
    fn control_root(&self) -> PathBuf {
        exo_control_root_for_repo(self.port.workspace_root())
    }

    fn child_workspace_abs_dir(&self, actor_id: &ActorId) -> String {
        self.control_root()
            .join("ws")
            .join(actor_id.to_workspace_slug())
            .display()
            .to_string()
    }

    async fn run_vcs_script(
        &self,
        op_name: &'static str,
        script: &str,
        script_args: Vec<String>,
        timeout_ms: u64,
    ) -> Result<ExecOutput, HarnessInternalError> {
        let mut args = Vec::with_capacity(3 + script_args.len());
        args.push("-c".to_string());
        args.push(script.to_string());
        args.push("exo-vcs-sh".to_string());
        args.extend(script_args);

        let reply = self
            .port
            .exec_guest_op(GuestOp::RunCommand {
                program: "sh".to_string(),
                args,
                cwd: ".".to_string(),
                env: default_vcs_env(),
                timeout_ms,
                spill_limit_bytes: 0,
            })
            .await?;

        match reply {
            GuestOpReply::CommandDone(out) => Ok(out),
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::DirModesCaptured { .. }
            | GuestOpReply::DirModesRestored
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::ModelError(_)
            | GuestOpReply::OsError { .. }) => Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed(op_name),
                detail: format!("unexpected guest reply for `{op_name}`: {other:?}"),
            }),
        }
    }

    async fn run_vcs_script_checked(
        &self,
        op_name: &'static str,
        script: &str,
        script_args: Vec<String>,
    ) -> Result<ExecOutput, HarnessInternalError> {
        let out = self
            .run_vcs_script(op_name, script, script_args, DEFAULT_JJ_CMD_TIMEOUT_MS)
            .await?;
        if out.timed_out || out.exit_code != Some(0) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed(op_name),
                detail: format!(
                    "exit={:?}, timed_out={}, stderr={}, stdout={}",
                    out.exit_code,
                    out.timed_out,
                    out.stderr.trim(),
                    out.stdout.trim()
                ),
            });
        }
        Ok(out)
    }

    /// Initialize or attach a colocated `jj git init --colocate` repo at `port.workspace_root()`,
    /// enforcing `snapshot.auto-track = "none()"` + `snapshot.max-new-file-size = "64MiB"` and
    /// anchored `.git/info/exclude` entries (`ADR-07`).
    pub async fn init_or_attach(
        port: P,
        lease: WorkspaceLease,
    ) -> Result<Self, HarnessInternalError> {
        Self::init_or_attach_with_base(port, lease, None).await
    }

    /// Initialize or attach a colocated `jj git init --colocate` repo, optionally anchoring
    /// `base_git_rev` to `explicit_base_git_rev` even when container `HEAD` has build-time commits.
    pub async fn init_or_attach_with_base(
        port: P,
        lease: WorkspaceLease,
        explicit_base_git_rev: Option<&str>,
    ) -> Result<Self, HarnessInternalError> {
        let initial_actor = lease.actor_id.clone();
        let sandbox_probe = Self {
            port,
            base_git_rev: String::new(),
            preserve_root_target_dir: false,
            active_actor: initial_actor,
            lease,
            checkpoints: BTreeMap::new(),
            actors: BTreeMap::new(),
            checkpoints_by_actor: BTreeMap::new(),
        };

        let explicit_base = explicit_base_git_rev.map(str::trim).unwrap_or("");
        let bookmark = sandbox_probe.lease.actor_id.to_jj_bookmark();
        let ctl_root = sandbox_probe.control_root().display().to_string();
        let root_slug = sandbox_probe.lease.actor_id.to_workspace_slug();

        let mut script_args = Vec::with_capacity(5 + TRACKED_GIT_EXCLUDE_PATTERNS.len());
        script_args.push(bookmark);
        script_args.push(explicit_base.to_string());
        script_args.push(ctl_root);
        script_args.push(root_slug);
        script_args.push(PEP660_SITECUSTOMIZE_PY.to_string());
        for pat in TRACKED_GIT_EXCLUDE_PATTERNS {
            script_args.push(pat.to_string());
        }

        let script = r#"
set -eu
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
GIT_DIR=$(git rev-parse --git-dir)
mkdir -p "$GIT_DIR/info"
EXCLUDE_FILE="$GIT_DIR/info/exclude"
touch "$EXCLUDE_FILE"
BOOKMARK="$1"
EXPLICIT_BASE="$2"
CTL_ROOT="$3"
ROOT_SLUG="$4"
SITECUSTOMIZE_BODY="$5"
shift 5

mkdir -p "$CTL_ROOT/ws" "$CTL_ROOT/tmp/$ROOT_SLUG" "$CTL_ROOT/spill/$ROOT_SLUG" "$CTL_ROOT/py_shim/$ROOT_SLUG" "$CTL_ROOT/tmp/root" "$CTL_ROOT/spill/root" "$CTL_ROOT/py_shim/root"
printf '%s' "$SITECUSTOMIZE_BODY" > "$CTL_ROOT/py_shim/$ROOT_SLUG/sitecustomize.py"
printf '%s' "$SITECUSTOMIZE_BODY" > "$CTL_ROOT/py_shim/root/sitecustomize.py"

for PAT in "$@"; do
  if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
    printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
  fi
done
if [ -n "$EXPLICIT_BASE" ]; then
  BASE_REV=$(git rev-parse --verify "${EXPLICIT_BASE}^{commit}")
  printf '%s\n' "$BASE_REV" > "$GIT_DIR/info/exo_base_rev"
fi
if [ ! -d .jj ]; then
  if [ -z "${BASE_REV:-}" ]; then
    BASE_REV=$(git rev-parse HEAD)
    printf '%s\n' "$BASE_REV" > "$GIT_DIR/info/exo_base_rev"
  fi
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' git init --colocate --quiet
else
  if [ -z "${BASE_REV:-}" ]; then
    if [ -f "$GIT_DIR/info/exo_base_rev" ]; then
      BASE_REV=$(tr -d ' \t\r\n' < "$GIT_DIR/info/exo_base_rev")
    else
      BASE_REV=$(git rev-parse HEAD)
      printf '%s\n' "$BASE_REV" > "$GIT_DIR/info/exo_base_rev"
    fi
  fi
fi
if [ -d .jj/repo ]; then
  JJ_CFG=".jj/repo/config.toml"
  cat > "$JJ_CFG" << 'EOF_JJ_CFG'
[snapshot]
auto-track = "none()"
max-new-file-size = "64MiB"
EOF_JJ_CFG
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
HAS_TARGET="0"
if [ -d "$PWD/target" ]; then
  HAS_TARGET="1"
fi
printf 'EXO_INIT:%s|%s\n' "$BASE_REV" "$HAS_TARGET"
"#;

        let out = sandbox_probe
            .run_vcs_script_checked("init_or_attach", script, script_args)
            .await?;
        let init_line = out
            .stdout
            .lines()
            .rev()
            .find_map(|line| line.trim().strip_prefix("EXO_INIT:"))
            .unwrap_or("");
        let (base_git_rev, preserve_root_target_dir) = match init_line.split_once('|') {
            Some((rev, flag)) => (rev.trim().to_string(), flag.trim() == "1"),
            None => (init_line.trim().to_string(), false),
        };

        if base_git_rev.is_empty() || !base_git_rev.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("init_or_attach"),
                detail: format!("invalid base_git_rev {base_git_rev:?}"),
            });
        }

        let root_env = build_actor_workspace_env_with_target(
            sandbox_probe.port.workspace_root(),
            ".",
            preserve_root_target_dir,
        );
        let active_actor = sandbox_probe.lease.actor_id.clone();
        let mut actors = BTreeMap::new();
        actors.insert(
            active_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ".".to_string(),
                lease: sandbox_probe.lease.clone(),
                comparison_base_rev: base_git_rev.clone(),
                scaffold_commit_id: base_git_rev.clone(),
                rewind_floor: TurnId(0),
                wired_env: root_env.clone(),
            },
        );
        if active_actor != ActorId::root() {
            actors.insert(
                ActorId::root(),
                ActorWorkspaceEntry {
                    rel_dir: ".".to_string(),
                    lease: WorkspaceLease::default(),
                    comparison_base_rev: base_git_rev.clone(),
                    scaffold_commit_id: base_git_rev.clone(),
                    rewind_floor: TurnId(0),
                    wired_env: root_env,
                },
            );
        }

        Ok(Self {
            port: sandbox_probe.port,
            base_git_rev,
            preserve_root_target_dir,
            active_actor,
            lease: sandbox_probe.lease,
            checkpoints: BTreeMap::new(),
            actors,
            checkpoints_by_actor: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn port(&self) -> &P {
        &self.port
    }

    #[must_use]
    pub fn into_port(self) -> P {
        self.port
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    #[must_use]
    pub fn active_actor(&self) -> &ActorId {
        &self.active_actor
    }

    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    #[must_use]
    pub fn active_rel_dir(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(".", |entry| entry.rel_dir.as_str())
    }

    #[must_use]
    pub fn active_wired_env(&self) -> BTreeMap<String, String> {
        self.actors
            .get(&self.active_actor)
            .map_or_else(default_vcs_env, |entry| entry.wired_env.clone())
    }

    #[must_use]
    pub fn active_comparison_base_rev(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(self.base_git_rev.as_str(), |entry| {
                entry.comparison_base_rev.as_str()
            })
    }

    #[must_use]
    pub fn lease(&self) -> &WorkspaceLease {
        &self.lease
    }

    #[must_use]
    pub fn checkpoints(&self) -> &BTreeMap<TurnId, SealedCheckpoint> {
        &self.checkpoints
    }

    /// Return the monotonic `rewind_floor` for `actor_id` (`TurnId(0)` initially; advances across
    /// inbound `MsgSubagent` directives and active `Fork`s so an actor cannot rewind past supervisor
    /// feedback or fork boundaries, `RC-2`).
    #[must_use]
    pub fn actor_rewind_floor(&self, actor_id: &ActorId) -> TurnId {
        self.actors
            .get(actor_id)
            .map_or(TurnId(0), |entry| entry.rewind_floor)
    }

    /// Monotonically raise `actor_id`'s `rewind_floor` to at least `min_turn` (`RC-2`).
    pub fn advance_actor_rewind_floor(&mut self, actor_id: &ActorId, min_turn: TurnId) {
        if let Some(entry) = self.actors.get_mut(actor_id) {
            if min_turn > entry.rewind_floor {
                entry.rewind_floor = min_turn;
            }
        }
    }

    /// Count sealed checkpoints in the active workspace at or above its monotonic `rewind_floor`.
    #[must_use]
    pub fn rewindable_checkpoints_count(&self) -> u32 {
        let floor = self.actor_rewind_floor(&self.active_actor);
        let eligible = self
            .checkpoints
            .keys()
            .filter(|&&turn| turn >= floor)
            .count();
        u32::try_from(eligible).unwrap_or(u32::MAX)
    }

    /// Execute `op` scoped to the currently active actor's workspace directory (`"."` for `root`,
    /// `/tmp/exo_ctl/<hash16>/ws/<slug>` for spawned child workspaces).
    pub async fn exec_active_guest_op(
        &self,
        op: GuestOp,
    ) -> Result<GuestOpReply, HarnessInternalError> {
        let dir = self.active_rel_dir();
        if dir == "." || dir.trim().is_empty() {
            self.port.exec_guest_op(op).await
        } else {
            self.port
                .exec_guest_op(GuestOp::Scoped {
                    cwd: dir.to_string(),
                    op: Box::new(op),
                })
                .await
        }
    }

    fn flush_active_actor_state(&mut self) {
        if let Some(entry) = self.actors.get_mut(&self.active_actor) {
            entry.lease = self.lease.clone();
        }
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
    }

    /// Switch active actor context (`lease`, `checkpoints`, `rel_dir`, `wired_env`) in `O(1)`.
    pub fn select_actor(&mut self, actor_id: &ActorId) -> Result<(), HarnessInternalError> {
        if &self.active_actor == actor_id {
            return Ok(());
        }
        let Some(target_entry) = self.actors.get(actor_id).cloned() else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("select_actor"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.flush_active_actor_state();
        self.active_actor = actor_id.clone();
        self.lease = target_entry.lease;
        self.checkpoints = self
            .checkpoints_by_actor
            .get(actor_id)
            .cloned()
            .unwrap_or_default();
        Ok(())
    }

    /// Update an actor's [`WorkspaceLease`] (e.g. `MsgSubagent` `grant_paths` lease widening).
    pub fn set_actor_lease(
        &mut self,
        actor_id: &ActorId,
        new_lease: WorkspaceLease,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("set_actor_lease"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.lease = new_lease.clone();
        if &self.active_actor == actor_id {
            self.lease = new_lease;
        }
        Ok(())
    }

    /// Override an actor's diff comparison base (e.g. `base_git_rev` for `Reviewer` branches).
    pub fn set_actor_comparison_base(
        &mut self,
        actor_id: &ActorId,
        comparison_base_rev: impl Into<String>,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("set_actor_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.comparison_base_rev = comparison_base_rev.into();
        Ok(())
    }

    /// Restore an actor's `scaffold_commit_id` (and optionally `comparison_base_rev`) after
    /// aborting a conflicted scaffold rebase.
    pub fn restore_actor_scaffold_rev(
        &mut self,
        actor_id: &ActorId,
        scaffold_rev: impl Into<String>,
        restore_comparison_base: bool,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("restore_actor_scaffold_rev"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let rev = scaffold_rev.into();
        entry.scaffold_commit_id = rev.clone();
        if restore_comparison_base {
            entry.comparison_base_rev = rev;
        }
        Ok(())
    }

    #[must_use]
    pub fn actor_lease(&self, actor_id: &ActorId) -> Option<&WorkspaceLease> {
        if &self.active_actor == actor_id {
            Some(&self.lease)
        } else {
            self.actors.get(actor_id).map(|e| &e.lease)
        }
    }

    #[must_use]
    pub fn actor_rel_dir(&self, actor_id: &ActorId) -> Option<&str> {
        self.actors.get(actor_id).map(|e| e.rel_dir.as_str())
    }

    /// Explicitly track newly created source files (`Edit`) inside the active actor's workspace
    /// under `snapshot.auto-track = "none()"`.
    pub async fn track_workspace_paths(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), HarnessInternalError> {
        if paths.is_empty() {
            return Ok(());
        }
        let mut args = Vec::with_capacity(1 + paths.len());
        args.push(self.active_rel_dir().to_string());
        for p in paths {
            if p.as_str() != "." {
                args.push(p.to_string());
            }
        }
        if args.len() == 1 {
            return Ok(());
        }
        let script = r#"
set -eu
WS_DIR="$1"
shift
(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' file track --quiet -- "$@"
)
"#;
        self.run_vcs_script_checked("track_workspace_paths", script, args)
            .await?;
        Ok(())
    }

    /// List untracked regular files inside the active actor's workspace (pruning VCS metadata,
    /// `node_modules`, tool caches, and root `/target`, `/dist`, `/build`, while keeping nested
    /// source paths like `pkg/build/foo.rs` visible).
    pub async fn list_untracked_workspace_files(
        &self,
    ) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
        let script = r#"
set -eu
WS_DIR="$1"
TRACKED_TMP=$(mktemp "${TMPDIR:-/tmp}/exo_tracked.XXXXXX")
trap 'rm -f "$TRACKED_TMP"' EXIT
(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy file list > "$TRACKED_TMP"
  find . \( \
    -name .git -o -name .jj -o -name '.exo*' -o -name node_modules \
    -o -name .gocache -o -name .vulture-cache -o -name .vitest -o -name .turbo \
    -o -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \
    -o -name .hypothesis -o -name .tox -o -name .nox -o -name htmlcov \
    -o -name .venv -o -name venv -o -name '*.egg-info' \
    -o -path './target' -o -path './dist' -o -path './build' \
  \) -prune -o -type f ! -name '*.pyc' ! -name '*.pyo' ! -name '.coverage*' ! -name 'coverage.out' -print0 2>/dev/null || true
) | tr '\0' '\n' | sed 's|^\./||' | while IFS= read -r cand; do
  if [ -n "$cand" ] && ! grep -Fqx "$cand" "$TRACKED_TMP" 2>/dev/null; then
    printf '%s\0' "$cand"
  fi
done
"#;
        let out = self
            .run_vcs_script_checked(
                "list_untracked_workspace_files",
                script,
                vec![self.active_rel_dir().to_string()],
            )
            .await?;
        let mut untracked = Vec::new();
        for raw in out.stdout.split('\0') {
            if raw.is_empty() {
                continue;
            }
            if let Ok(rel) = WorkspaceRelPath::new(raw) {
                untracked.push(rel);
            }
        }
        untracked.sort();
        untracked.dedup();
        Ok(untracked)
    }

    /// Delete specific untracked files inside the active actor's workspace (used when rolling back
    /// an `OutsideWorkspaceLease` or mutating `verify_cmd` violation).
    pub async fn remove_workspace_files(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), HarnessInternalError> {
        if paths.is_empty() {
            return Ok(());
        }
        let mut args = Vec::with_capacity(1 + paths.len());
        args.push(self.active_rel_dir().to_string());
        for p in paths {
            if p.as_str() != "." {
                args.push(p.to_string());
            }
        }
        if args.len() == 1 {
            return Ok(());
        }
        let script = r#"
set -eu
WS_DIR="$1"
shift
(cd "$WS_DIR" && rm -f -- "$@")
"#;
        self.run_vcs_script_checked("remove_workspace_files", script, args)
            .await?;
        Ok(())
    }

    /// Actor-locally restore the active actor's tracked working-copy tree to `commit_id` via
    /// `jj restore --from "$COMMIT_ID" --quiet` without touching any sibling workspace or global op-log.
    pub async fn restore_active_workspace_to_commit(
        &mut self,
        commit_id: &str,
    ) -> Result<(), HarnessInternalError> {
        let trimmed = commit_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("restore_active_workspace_to_commit"),
                detail: format!("invalid commit_id {commit_id:?}"),
            });
        }
        let script = r#"
set -eu
WS_DIR="$1"
COMMIT_ID="$2"
(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' restore --from "$COMMIT_ID" --quiet
)
"#;
        self.run_vcs_script_checked(
            "restore_active_workspace_to_commit",
            script,
            vec![self.active_rel_dir().to_string(), trimmed.to_string()],
        )
        .await?;
        Ok(())
    }

    /// Snapshot working-copy changes in `actor_id`'s workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn actor_tracked_tree_digest(
        &self,
        actor_id: &ActorId,
    ) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("actor_tracked_tree_digest"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.tracked_tree_digest_for_dir(&entry.comparison_base_rev, &entry.rel_dir)
            .await
    }

    /// Snapshot working-copy changes in the active actor's workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, HarnessInternalError> {
        self.tracked_tree_digest_for_dir(self.active_comparison_base_rev(), self.active_rel_dir())
            .await
    }

    async fn tracked_tree_digest_for_dir(
        &self,
        comparison_base_rev: &str,
        ws_dir: &str,
    ) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let script = r#"
set -eu
BASE_REV="$1"
WS_DIR="$2"
META=$(cd "$WS_DIR" && (jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'change_id ++ "|" ++ commit_id ++ "|" ++ if(conflict, "1", "0")' 2>/dev/null || jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'change_id ++ "|" ++ commit_id ++ "|" ++ if(conflict, "1", "0")'))
OP_ID=""
if [ -d .jj/repo/op_heads/heads ]; then
  set -- .jj/repo/op_heads/heads/*
  if [ "$#" -eq 1 ] && [ -e "$1" ]; then
    OP_ID="${1##*/}"
  fi
fi
if [ -z "$OP_ID" ]; then
  OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
fi
printf 'EXO_META:%s|%s\n' "$META" "$OP_ID"
AT_COMMIT=$(printf '%s' "$META" | cut -d'|' -f2)
IS_CONFLICT=$(printf '%s' "$META" | cut -d'|' -f3)
if [ "$IS_CONFLICT" = "0" ]; then
  if ! git cat-file -e "${AT_COMMIT}^{commit}" 2>/dev/null; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
  fi
  git diff --binary "$BASE_REV" "$AT_COMMIT"
else
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy diff --git --from="$BASE_REV" --to=@)
fi
"#;

        let out = self
            .run_vcs_script_checked(
                "tracked_tree_digest",
                script,
                vec![comparison_base_rev.to_string(), ws_dir.to_string()],
            )
            .await?;

        let Some((header_line, diff_body)) = out.stdout.split_once('\n') else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("tracked_tree_digest"),
                detail: format!("missing EXO_META header in output: {:?}", out.stdout),
            });
        };
        let Some(meta_rest) = header_line.strip_prefix("EXO_META:") else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("tracked_tree_digest"),
                detail: format!("malformed EXO_META header line: {header_line:?}"),
            });
        };
        let parts: Vec<&str> = meta_rest.trim().split('|').collect();
        if parts.len() != 4 {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("tracked_tree_digest"),
                detail: format!("expected 4 metadata fields, got {parts:?}"),
            });
        }
        let jj_change_id = parts[0].to_string();
        let jj_commit_id = parts[1].to_string();
        let jj_op_id = parts[3].to_string();

        let non_empty_vs_base = !diff_body.is_empty();
        let diff_sha256 = hex::encode(Sha256::digest(diff_body.as_bytes()));

        Ok(TrackedTreeDigest {
            jj_change_id,
            jj_commit_id,
            jj_op_id,
            non_empty_vs_base,
            diff_sha256,
        })
    }

    /// Return tracked relative paths modified between `actor_id`'s `comparison_base_rev` and `@`.
    pub async fn changed_paths_vs_comparison_base(
        &self,
        actor_id: &ActorId,
    ) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("changed_paths_vs_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let script = r#"
set -eu
BASE_REV="$1"
WS_DIR="$2"
AT_COMMIT=$(cd "$WS_DIR" && (jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id' 2>/dev/null || jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id'))
if [ "$AT_COMMIT" = "$BASE_REV" ]; then
  exit 0
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
git -c core.quotePath=false diff --name-only -z "$BASE_REV" "$AT_COMMIT"
"#;
        let out = self
            .run_vcs_script_checked(
                "changed_paths_vs_comparison_base",
                script,
                vec![entry.comparison_base_rev.clone(), entry.rel_dir.clone()],
            )
            .await?;
        let mut paths = Vec::new();
        for raw in out.stdout.split('\0') {
            if !raw.is_empty() {
                if let Ok(rel) = WorkspaceRelPath::new(raw) {
                    paths.push(rel);
                }
            }
        }
        paths.sort();
        paths.dedup();
        Ok(paths)
    }

    /// Snapshot `actor_id`'s workspace and return its effective 40-char commit ID (`@-` when `@` is
    /// an empty undescribed single-parent cursor, else `@`).
    pub async fn actor_effective_commit(
        &self,
        actor_id: &ActorId,
    ) -> Result<String, HarnessInternalError> {
        let Some(ws_dir) = self.actor_rel_dir(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("actor_effective_commit"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let script = r#"
set -eu
WS_DIR="$1"
EFF=$(cd "$WS_DIR" && (jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id)' 2>/dev/null || jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id)'))
printf '%s\n' "$EFF"
"#;
        let out = self
            .run_vcs_script_checked("actor_effective_commit", script, vec![ws_dir.to_string()])
            .await?;
        let sha = out.stdout.trim().to_string();
        if sha.is_empty() || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("actor_effective_commit"),
                detail: format!("invalid commit SHA {sha:?} for `{actor_id}`"),
            });
        }
        Ok(sha)
    }

    /// Record an unsealed per-turn `jj` snapshot (`TurnId` -> `op_id` / `change_id`).
    pub async fn snapshot_checkpoint(
        &mut self,
        turn_id: TurnId,
    ) -> Result<CheckpointId, HarnessInternalError> {
        let digest = self.tracked_tree_digest().await?;
        Ok(CheckpointId {
            turn_id,
            jj_change_id: digest.jj_change_id,
            jj_op_id: digest.jj_op_id,
        })
    }

    /// Run `verify_cmd` inside the active actor's workspace; if exit code == `0`, seal a named
    /// `jj` checkpoint for `turn_id` (`0` global `jj op restore` on verify failure).
    pub async fn seal_checkpoint(
        &mut self,
        turn_id: TurnId,
        message: &str,
        verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let digest_before = self.tracked_tree_digest().await?;
        let untracked_before = self.list_untracked_workspace_files().await?;
        let slice = verify_cmd.as_slice();
        let (program, args) = if slice.len() == 1
            && slice[0].chars().any(|c| {
                c.is_whitespace() || matches!(c, ';' | '|' | '&' | '>' | '<' | '$' | '(' | ')')
            })
        {
            ("sh".to_string(), vec!["-c".to_string(), slice[0].clone()])
        } else {
            let first = slice.first().cloned().unwrap_or_default();
            let rest = slice.get(1..).map(<[String]>::to_vec).unwrap_or_default();
            (first, rest)
        };

        let verify_reply = self
            .exec_active_guest_op(GuestOp::RunCommand {
                program,
                args,
                cwd: ".".to_string(),
                env: self.active_wired_env(),
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
                spill_limit_bytes: VERIFY_SPILL_LIMIT_BYTES,
            })
            .await?;

        let verify_out = match verify_reply {
            GuestOpReply::CommandDone(out) => out,
            GuestOpReply::ModelError(err) => {
                return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                    exit_code: None,
                    output_preview: err.to_string(),
                }));
            }
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::DirModesCaptured { .. }
            | GuestOpReply::DirModesRestored
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::OsError { .. }) => {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("seal_checkpoint_verify"),
                    detail: format!("unexpected guest reply during verify_cmd: {other:?}"),
                });
            }
        };

        if verify_out.timed_out {
            let post_timeout = self.tracked_tree_digest().await?;
            if post_timeout.diff_sha256 != digest_before.diff_sha256 {
                self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                    .await?;
            }
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
            return Ok(Err(ModelVisibleToolError::CommandTimedOut {
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
            }));
        }

        let digest_after_verify = self.tracked_tree_digest().await?;
        let verify_mutated_tracked = digest_after_verify.diff_sha256 != digest_before.diff_sha256;
        if verify_mutated_tracked {
            self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                .await?;
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
        }

        if verify_out.exit_code != Some(0) {
            let combined = if verify_out.stderr.trim().is_empty() {
                verify_out.stdout
            } else if verify_out.stdout.trim().is_empty() {
                verify_out.stderr
            } else {
                format!("{}\n{}", verify_out.stdout.trim(), verify_out.stderr.trim())
            };
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: truncate_preview(&combined, 1024),
            }));
        }

        if verify_mutated_tracked {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: "verify_cmd modified tracked workspace files during verification; apply mutations via edit/bash first, then pass a non-mutating test command to commit".to_string(),
            }));
        }

        let bookmark = self.lease.actor_id.to_jj_bookmark();
        let active_dir = self.active_rel_dir().to_string();
        let commit_script = r#"
set -eu
MSG="$1"
BOOKMARK="$2"
WS_DIR="$3"
SEALED=$(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' commit --message="$MSG" --quiet
  SEALED_SHA=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @- -T 'commit_id')
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set -B "$BOOKMARK" -r "$SEALED_SHA" --quiet
  printf '%s' "$SEALED_SHA"
)
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
printf 'EXO_SEALED:%s\n' "$SEALED"
"#;
        let commit_out = self
            .run_vcs_script_checked(
                "seal_checkpoint_commit",
                commit_script,
                vec![message.to_string(), bookmark, active_dir],
            )
            .await?;
        let sealed_commit_id = commit_out
            .stdout
            .lines()
            .rev()
            .find_map(|l| l.trim().strip_prefix("EXO_SEALED:"))
            .unwrap_or("")
            .trim()
            .to_string();
        if sealed_commit_id.is_empty()
            || !sealed_commit_id.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("seal_checkpoint_commit"),
                detail: format!("missing EXO_SEALED commit SHA in {:?}", commit_out.stdout),
            });
        }

        let tree_digest = self.tracked_tree_digest().await?;
        let sealed = SealedCheckpoint {
            id: CheckpointId {
                turn_id,
                jj_change_id: tree_digest.jj_change_id.clone(),
                jj_op_id: tree_digest.jj_op_id.clone(),
            },
            message: message.to_string(),
            sealed_commit_id,
            tree_digest,
        };
        self.checkpoints.insert(turn_id, sealed.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(sealed))
    }

    /// Actor-locally restore ONLY the active workspace to the sealed checkpoint at `to_turn`
    /// (`jj new "$TARGET_COMMIT_ID" && jj bookmark set -B "$BOOKMARK" -r @`, `0` repo-wide
    /// `jj op restore`!), enforcing monotonic `rewind_floor` (`RC-2`).
    pub async fn rewind_workspace(
        &mut self,
        to_turn: TurnId,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let floor = self.actor_rewind_floor(&self.active_actor);
        if to_turn < floor {
            return Ok(Err(ModelVisibleToolError::SupervisionRejected {
                tool: "rewind".to_string(),
                detail: format!(
                    "cannot rewind to {to_turn} below monotonic rewind_floor {floor} (supervisor directive or fork boundary)"
                ),
            }));
        }
        let Some(mut target) = self.checkpoints.get(&to_turn).cloned() else {
            return Ok(Err(ModelVisibleToolError::UnknownRewindTarget {
                target: to_turn.to_string(),
            }));
        };
        if target.sealed_commit_id.trim().is_empty() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_workspace"),
                detail: format!("checkpoint {to_turn} missing sealed_commit_id"),
            });
        }
        let ws_dir = self.active_rel_dir().to_string();
        let bookmark = self.active_actor.to_jj_bookmark();
        let script = r#"
set -eu
WS_DIR="$1"
TARGET_COMMIT_ID="$2"
BOOKMARK="$3"
(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new "$TARGET_COMMIT_ID" --quiet
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set -B "$BOOKMARK" -r @ --quiet
)
"#;
        self.run_vcs_script_checked(
            "rewind_workspace",
            script,
            vec![ws_dir, target.sealed_commit_id.clone(), bookmark],
        )
        .await?;

        let refreshed_digest = self.tracked_tree_digest().await?;
        target.id.jj_change_id = refreshed_digest.jj_change_id.clone();
        target.id.jj_op_id = refreshed_digest.jj_op_id.clone();
        target.tree_digest = refreshed_digest;

        self.checkpoints.retain(|&turn, _| turn <= to_turn);
        self.checkpoints
            .insert(to_turn, target.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(target))
    }

    /// Single-actor repository op-log restore (`~15 ms`); fails closed whenever multiple actor
    /// workspaces are active so sibling edits can never be wiped by global `jj op restore` (`ADR-02`).
    pub async fn rewind_to_op(&mut self, jj_op_id: &str) -> Result<(), HarnessInternalError> {
        if self.actors.len() > 1 {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!(
                    "global `jj op restore` is forbidden when {} actor workspaces are active; use actor-local `rewind_workspace` or `restore_active_workspace_to_commit`",
                    self.actors.len()
                ),
            });
        }
        let trimmed = jj_op_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!("invalid jj_op_id {jj_op_id:?}"),
            });
        }
        let script = r#"
set -eu
OP_ID="$1"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' op restore --quiet -- "$OP_ID"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' workspace update-stale --quiet >/dev/null 2>&1 || true
"#;
        self.run_vcs_script_checked("rewind_to_op", script, vec![trimmed.to_string()])
            .await?;
        Ok(())
    }

    /// Create an isolated out-of-tree secondary `jj workspace add` at
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` rooted at `parent_actor`'s current `@scaffold` commit,
    /// symlinking `node_modules` (`node_modules`, `*/node_modules`, `*/*/node_modules`) and writing
    /// PEP 660 `sitecustomize.py` (`ADR-02`).
    pub async fn spawn_child_workspace(
        &mut self,
        parent_actor: &ActorId,
        child_actor: &ActorId,
        mut child_lease: WorkspaceLease,
    ) -> Result<SpawnedChildWorkspace, HarnessInternalError> {
        if child_actor == &ActorId::root() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: "cannot spawn `root` as a secondary child workspace".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };

        child_lease.actor_id = child_actor.clone();
        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ctl_root = self.control_root().display().to_string();
        let ws_abs_dir = self.child_workspace_abs_dir(child_actor);

        let mut spawn_args = Vec::with_capacity(6 + TRACKED_GIT_EXCLUDE_PATTERNS.len());
        spawn_args.push(parent_dir);
        spawn_args.push(slug);
        spawn_args.push(bookmark);
        spawn_args.push(ctl_root);
        spawn_args.push(ws_abs_dir.clone());
        spawn_args.push(PEP660_SITECUSTOMIZE_PY.to_string());
        for pat in TRACKED_GIT_EXCLUDE_PATTERNS {
            spawn_args.push(pat.to_string());
        }

        let script = r#"
set -eu
PARENT_DIR="$1"
SLUG="$2"
BOOKMARK="$3"
CTL_ROOT="$4"
WS_DIR="$5"
SITECUSTOMIZE_BODY="$6"
shift 6
REPO_ROOT="$PWD"

GIT_DIR=$(git rev-parse --git-dir)
EXCLUDE_FILE="$GIT_DIR/info/exclude"
touch "$EXCLUDE_FILE"
for PAT in "$@"; do
  if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
    printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
  fi
done

SCAFFOLD_COMMIT=$(
  cd "$PARENT_DIR"
  IS_EMPTY_CURSOR=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, "1", "0")')
  if [ "$IS_EMPTY_CURSOR" = "1" ]; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @- -T 'commit_id'
  else
    PINNED=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id')
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new --quiet
    printf '%s' "$PINNED"
  fi
)

EXISTING_WS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace list -T 'name ++ "\n"')
if printf '%s\n' "$EXISTING_WS" | grep -Fqx "$SLUG"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace forget --quiet -- "$SLUG" || true
fi
rm -rf -- "$WS_DIR" "$CTL_ROOT/tmp/$SLUG" "$CTL_ROOT/spill/$SLUG" "$CTL_ROOT/py_shim/$SLUG"
mkdir -p "$CTL_ROOT/ws" "$CTL_ROOT/tmp/$SLUG" "$CTL_ROOT/spill/$SLUG" "$CTL_ROOT/py_shim/$SLUG"
printf '%s' "$SITECUSTOMIZE_BODY" > "$CTL_ROOT/py_shim/$SLUG/sitecustomize.py"

jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' workspace add --name="$SLUG" -r "$SCAFFOLD_COMMIT" --quiet -- "$WS_DIR"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set -B "$BOOKMARK" -r "$SCAFFOLD_COMMIT" --quiet

for SRC_NM in "$REPO_ROOT/node_modules" "$REPO_ROOT"/*/node_modules "$REPO_ROOT"/*/*/node_modules; do
  if [ -d "$SRC_NM" ]; then
    REL_NM="${SRC_NM#"$REPO_ROOT"/}"
    case "$REL_NM" in
      .git/*|.jj/*|.exo*) continue ;;
    esac
    DST_NM="$WS_DIR/$REL_NM"
    if [ ! -e "$DST_NM" ] && [ ! -L "$DST_NM" ]; then
      mkdir -p "$(dirname "$DST_NM")"
      ln -s "$SRC_NM" "$DST_NM"
    fi
  fi
done

CHILD_WC=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id')
OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
printf 'EXO_SPAWN:%s|%s|%s\n' "$SCAFFOLD_COMMIT" "$CHILD_WC" "$OP_ID"
"#;

        let out = self
            .run_vcs_script_checked("spawn_child_workspace", script, spawn_args)
            .await?;

        let meta_line = out
            .stdout
            .lines()
            .rev()
            .find_map(|l| l.trim().strip_prefix("EXO_SPAWN:"))
            .ok_or_else(|| HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: format!("missing EXO_SPAWN metadata in {:?}", out.stdout),
            })?;
        let parts: Vec<&str> = meta_line.split('|').collect();
        if parts.len() != 3 {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: format!("expected 3 EXO_SPAWN fields, got {parts:?}"),
            });
        }
        let scaffold_commit_id = parts[0].to_string();
        let child_wc_commit_id = parts[1].to_string();
        let jj_op_id = parts[2].to_string();

        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors.insert(
            child_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: child_lease,
                comparison_base_rev: scaffold_commit_id.clone(),
                scaffold_commit_id: scaffold_commit_id.clone(),
                rewind_floor: TurnId(0),
                wired_env: wired_env.clone(),
            },
        );
        self.checkpoints_by_actor
            .insert(child_actor.clone(), BTreeMap::new());

        Ok(SpawnedChildWorkspace {
            child_actor: child_actor.clone(),
            workspace_rel_dir: ws_abs_dir,
            scaffold_commit_id,
            child_wc_commit_id,
            jj_op_id,
            wired_env,
        })
    }

    /// Reap `child_actor`'s persistent `python3` REPL session, `jj workspace forget` its secondary
    /// workspace, abandon any empty undescribed working-copy revision (or explicit `abandon_commit_id`),
    /// and delete `/tmp/exo_ctl/<repo_hash16>/{ws,tmp,spill,py_shim}/<slug>` (`ADR-02`).
    pub async fn cleanup_child_workspace(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
    ) -> Result<(), HarnessInternalError> {
        self.cleanup_child_workspace_inner(child_actor, abandon_commit_id, true)
            .await
    }

    /// Clean up `child_actor`'s secondary workspace and `/tmp/exo_ctl` directories while keeping its
    /// `exo/<slug>` `jj` bookmark intact so a supervisor resolving a merge conflict can inspect it.
    pub async fn cleanup_child_workspace_preserving_bookmark(
        &mut self,
        child_actor: &ActorId,
    ) -> Result<(), HarnessInternalError> {
        self.cleanup_child_workspace_inner(child_actor, None, false)
            .await
    }

    async fn cleanup_child_workspace_inner(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
        delete_bookmark: bool,
    ) -> Result<(), HarnessInternalError> {
        if child_actor == &ActorId::root() {
            return Ok(());
        }
        if &self.active_actor == child_actor {
            let root = ActorId::root();
            if self.actors.contains_key(&root) {
                let _ = self.select_actor(&root);
            }
        }
        let _ = self
            .port
            .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                child_actor.clone(),
                ".",
            )))
            .await;

        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ctl_root = self.control_root().display().to_string();
        let ws_dir = self
            .actor_rel_dir(child_actor)
            .map(str::to_owned)
            .unwrap_or_else(|| self.child_workspace_abs_dir(child_actor));
        let abandon_sha = abandon_commit_id.map(str::trim).unwrap_or("").to_string();
        let del_bm = if delete_bookmark { "1" } else { "0" }.to_string();

        let script = r#"
set -eu
SLUG="$1"
BOOKMARK="$2"
CTL_ROOT="$3"
WS_DIR="$4"
ABANDON_SHA="$5"
DEL_BM="$6"

EMPTY_WC=""
if [ -d "$WS_DIR" ]; then
  EMPTY_WC=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r '@ & empty() & description(exact:"") & ~immutable()' -T 'commit_id' 2>/dev/null || true)
fi

jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace forget --quiet -- "$SLUG" >/dev/null 2>&1 || true
if [ -n "$ABANDON_SHA" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy abandon --quiet -- "$ABANDON_SHA" >/dev/null 2>&1 || true
elif [ -n "$EMPTY_WC" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy abandon --quiet -- "$EMPTY_WC" >/dev/null 2>&1 || true
fi
if [ "$DEL_BM" = "1" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark delete --quiet -- "$BOOKMARK" >/dev/null 2>&1 || true
fi
rm -rf -- "$WS_DIR" "$CTL_ROOT/tmp/$SLUG" "$CTL_ROOT/spill/$SLUG" "$CTL_ROOT/py_shim/$SLUG"
"#;
        self.run_vcs_script_checked(
            "cleanup_child_workspace",
            script,
            vec![slug, bookmark, ctl_root, ws_dir, abandon_sha, del_bm],
        )
        .await?;

        self.actors.remove(child_actor);
        self.checkpoints_by_actor.remove(child_actor);
        Ok(())
    }

    /// Write an out-of-tree spill artifact (such as oversized `scaffold.diff`) into
    /// `/tmp/exo_ctl/<repo_hash16>/spill/<slug>/<filename>`, readable via `.exo_spill/<filename>`.
    pub async fn write_actor_spill_file(
        &self,
        actor_id: &ActorId,
        filename: &str,
        content: &str,
    ) -> Result<(), HarnessInternalError> {
        let clean_name = filename.trim().trim_start_matches('/');
        if clean_name.is_empty() || clean_name.contains("..") || clean_name.contains('\0') {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("write_actor_spill_file"),
                detail: format!("invalid spill filename {filename:?}"),
            });
        }
        let slug = actor_id.to_workspace_slug();
        let target = self.control_root().join("spill").join(slug).join(clean_name);
        let script = r#"
set -eu
TARGET="$1"
BODY="$2"
mkdir -p "$(dirname "$TARGET")"
printf '%s' "$BODY" > "$TARGET"
"#;
        self.run_vcs_script_checked(
            "write_actor_spill_file",
            script,
            vec![target.display().to_string(), content.to_string()],
        )
        .await?;
        Ok(())
    }

    /// Rebase active child workspaces onto an updated parent `@scaffold` commit, pre-probing
    /// mergeability with `jj new --no-edit` + `jj abandon` first so conflicted rebases never mutate
    /// any child workspace or require `jj op restore` (`ADR-02`).
    pub async fn rebase_children_onto_updated_scaffold(
        &mut self,
        parent_commit: &str,
        child_workspaces: &[ActorId],
    ) -> Result<Vec<ChildRebaseOutcome>, HarnessInternalError> {
        let trimmed_parent = parent_commit.trim();
        if trimmed_parent.is_empty() || !trimmed_parent.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                detail: format!("invalid parent_commit SHA {parent_commit:?}"),
            });
        }

        // Pass 1: Non-mutating conflict pre-probe across all requested children.
        for child_id in child_workspaces {
            let Some(ws_dir) = self.actor_rel_dir(child_id).map(str::to_owned) else {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("unknown child workspace `{child_id}`"),
                });
            };
            let probe_script = r#"
set -eu
PARENT_COMMIT="$1"
WS_DIR="$2"
CHILD_AT=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id')
ROOTS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r "roots(${PARENT_COMMIT}..${CHILD_AT})" -T 'commit_id ++ "\n"')
if [ -z "$ROOTS" ]; then
  OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
  printf 'EXO_PROBE:%s|%s|0\n' "$CHILD_AT" "$OP_ID"
  exit 0
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy new --no-edit "$PARENT_COMMIT" "$CHILD_AT" --quiet
PROBE_META=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r "children(${PARENT_COMMIT}) & children(${CHILD_AT})" --limit 1 -T 'commit_id ++ "|" ++ if(conflict, "1", "0")')
PROBE_SHA=$(printf '%s' "$PROBE_META" | cut -d'|' -f1)
IS_CONFLICT=$(printf '%s' "$PROBE_META" | cut -d'|' -f2)
CONFLICT_TXT=""
if [ "$IS_CONFLICT" = "1" ]; then
  CONFLICT_TXT=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy resolve --list -r "$PROBE_SHA" || true)
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy abandon --quiet -- "$PROBE_SHA" >/dev/null 2>&1 || true
OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
printf 'EXO_PROBE:%s|%s|%s\n' "$CHILD_AT" "$OP_ID" "$IS_CONFLICT"
if [ "$IS_CONFLICT" = "1" ] && [ -n "$CONFLICT_TXT" ]; then
  printf '%s\n' "$CONFLICT_TXT"
fi
"#;
            let probe_out = self
                .run_vcs_script_checked(
                    "rebase_children_probe",
                    probe_script,
                    vec![trimmed_parent.to_string(), ws_dir],
                )
                .await?;
            let mut lines = probe_out.stdout.lines();
            if let Some(header) = lines.by_ref().find_map(|l| l.trim().strip_prefix("EXO_PROBE:")) {
                let fields: Vec<&str> = header.split('|').collect();
                if fields.len() == 3 && fields[2] == "1" {
                    let rest_str: String = lines.collect::<Vec<_>>().join("\n");
                    return Ok(vec![ChildRebaseOutcome {
                        child_actor: child_id.clone(),
                        new_commit_id: fields[0].to_string(),
                        jj_op_id: fields[1].to_string(),
                        has_conflicts: true,
                        conflicted_paths: parse_conflict_path_lines(&rest_str),
                    }]);
                }
            }
        }

        // Pass 2: All children merge cleanly onto `parent_commit`; perform actual rebases.
        let mut outcomes = Vec::with_capacity(child_workspaces.len());
        for child_id in child_workspaces {
            let Some(ws_dir) = self.actor_rel_dir(child_id).map(str::to_owned) else {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("unknown child workspace `{child_id}`"),
                });
            };
            let bookmark = child_id.to_jj_bookmark();
            let script = r#"
set -eu
PARENT_COMMIT="$1"
WS_DIR="$2"
BOOKMARK="$3"

CHILD_AT=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id')
ROOTS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r "roots(${PARENT_COMMIT}..${CHILD_AT})" -T 'commit_id ++ "\n"')

if [ -z "$ROOTS" ]; then
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new "$PARENT_COMMIT" --quiet)
else
  set --
  for R in $ROOTS; do
    set -- "$@" -s "$R"
  done
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy rebase "$@" -d "$PARENT_COMMIT" --quiet
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' workspace update-stale --quiet >/dev/null 2>&1 || true)
fi

NEW_META=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id ++ "|" ++ if(conflict, "1", "0")')
NEW_COMMIT=$(printf '%s' "$NEW_META" | cut -d'|' -f1)
HAS_CONFLICT="0"
if [ "$(printf '%s' "$NEW_META" | cut -d'|' -f2)" = "1" ]; then
  HAS_CONFLICT="1"
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set -B "$BOOKMARK" -r "$NEW_COMMIT" --quiet
OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
printf 'EXO_REBASE:%s|%s|%s\n' "$NEW_COMMIT" "$OP_ID" "$HAS_CONFLICT"
if [ "$HAS_CONFLICT" = "1" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy resolve --list -r "$NEW_COMMIT" || true
fi
"#;
            let out = self
                .run_vcs_script_checked(
                    "rebase_children_onto_updated_scaffold",
                    script,
                    vec![trimmed_parent.to_string(), ws_dir, bookmark],
                )
                .await?;

            let mut lines = out.stdout.lines();
            let header = lines
                .by_ref()
                .find_map(|l| l.trim().strip_prefix("EXO_REBASE:"))
                .ok_or_else(|| HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("missing EXO_REBASE header in {:?}", out.stdout),
                })?;
            let fields: Vec<&str> = header.split('|').collect();
            if fields.len() != 3 {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("expected 3 EXO_REBASE fields, got {fields:?}"),
                });
            }
            let new_commit_id = fields[0].to_string();
            let jj_op_id = fields[1].to_string();
            let has_conflicts = fields[2] == "1";
            let rest_str: String = lines.collect::<Vec<_>>().join("\n");
            let conflicted_paths = if has_conflicts {
                parse_conflict_path_lines(&rest_str)
            } else {
                Vec::new()
            };

            if let Some(entry) = self.actors.get_mut(child_id) {
                let prev_scaffold = entry.scaffold_commit_id.clone();
                entry.scaffold_commit_id = trimmed_parent.to_string();
                if entry.comparison_base_rev == prev_scaffold {
                    entry.comparison_base_rev = trimmed_parent.to_string();
                }
            }

            outcomes.push(ChildRebaseOutcome {
                child_actor: child_id.clone(),
                new_commit_id,
                jj_op_id,
                has_conflicts,
                conflicted_paths,
            });
        }
        Ok(outcomes)
    }

    /// Merge completed child commits into `parent_actor` via `jj new parent_commit child_1 child_2 ...`,
    /// rolling back conflicted merges actor-locally (`jj new "$PARENT_EFF" && jj abandon "$MERGE_COMMIT"`,
    /// `0` `jj op restore`!).
    pub async fn octo_merge_children(
        &mut self,
        parent_actor: &ActorId,
        child_commits: &[(ActorId, String)],
        message: &str,
    ) -> Result<OctoMergeOutcome, HarnessInternalError> {
        if child_commits.is_empty() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: "octo_merge_children requires at least one child commit".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };
        for (cid, sha) in child_commits {
            if sha.trim().is_empty() || !sha.trim().bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("octo_merge_children"),
                    detail: format!("invalid child commit SHA {sha:?} for `{cid}`"),
                });
            }
        }

        let parent_bookmark = parent_actor.to_jj_bookmark();
        let mut script_args = Vec::with_capacity(3 + child_commits.len());
        script_args.push(parent_dir);
        script_args.push(parent_bookmark);
        script_args.push(message.to_string());
        for (_, sha) in child_commits {
            script_args.push(sha.trim().to_string());
        }

        let script = r#"
set -eu
PARENT_DIR="$1"
PARENT_BM="$2"
MSG="$3"
shift 3

PRE_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
PARENT_EFF=$(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id)'
)

(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new "$PARENT_EFF" "$@" -m "$MSG" --quiet
)

MERGE_META=$(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id ++ "|" ++ if(conflict, "1", "0")'
)
MERGE_COMMIT=$(printf '%s' "$MERGE_META" | cut -d'|' -f1)
IS_CONFLICT=$(printf '%s' "$MERGE_META" | cut -d'|' -f2)

MARKER_CONFLICT="0"
if [ "$IS_CONFLICT" = "0" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
  if git cat-file -e "${MERGE_COMMIT}^{commit}" 2>/dev/null; then
    MARKER_OUT=$(git diff --check "$PARENT_EFF" "$MERGE_COMMIT" 2>/dev/null || true)
    if printf '%s\n' "$MARKER_OUT" | grep -Fq "leftover conflict marker"; then
      MARKER_CONFLICT="1"
    fi
  fi
fi

if [ "$IS_CONFLICT" = "0" ] && [ "$MARKER_CONFLICT" = "0" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set -B "$PARENT_BM" -r "$MERGE_COMMIT" --quiet
  (cd "$PARENT_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new "$MERGE_COMMIT" --quiet)
  POST_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
  printf 'EXO_MERGE:%s|%s|%s|0\n' "$MERGE_COMMIT" "$PRE_OP" "$POST_OP"
else
  CONFLICT_LIST=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy resolve --list -r "$MERGE_COMMIT" || true)
  (cd "$PARENT_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' new "$PARENT_EFF" --quiet)
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy abandon --quiet -- "$MERGE_COMMIT" >/dev/null 2>&1 || true
  POST_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
  printf 'EXO_MERGE:%s|%s|%s|1\n' "$MERGE_COMMIT" "$PRE_OP" "$POST_OP"
  if [ -n "$CONFLICT_LIST" ]; then
    printf '%s\n' "$CONFLICT_LIST"
  fi
fi
"#;

        let out = self
            .run_vcs_script_checked("octo_merge_children", script, script_args)
            .await?;

        let mut lines = out.stdout.lines();
        let header = lines
            .by_ref()
            .find_map(|l| l.trim().strip_prefix("EXO_MERGE:"))
            .ok_or_else(|| HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: format!("missing EXO_MERGE header in {:?}", out.stdout),
            })?;
        let parts: Vec<&str> = header.split('|').collect();
        if parts.len() != 4 {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: format!("expected 4 EXO_MERGE fields, got {parts:?}"),
            });
        }
        let merge_commit_id = parts[0].to_string();
        let pre_merge_op_id = parts[1].to_string();
        let post_merge_op_id = parts[2].to_string();
        let has_conflicts = parts[3] == "1";
        let rest_str: String = lines.collect::<Vec<_>>().join("\n");
        let conflicted_paths = if has_conflicts {
            parse_conflict_path_lines(&rest_str)
        } else {
            Vec::new()
        };

        if !has_conflicts {
            if let Some(entry) = self.actors.get_mut(parent_actor) {
                entry.scaffold_commit_id = merge_commit_id.clone();
            }
        }

        Ok(OctoMergeOutcome {
            parent_actor: parent_actor.clone(),
            merge_commit_id,
            pre_merge_op_id,
            post_merge_op_id,
            has_conflicts,
            conflicted_paths,
        })
    }

    /// Return a unified Git diff between `from_rev` and `to_rev`, filtering out any files matched by
    /// `excluded_paths` (used for double-blind `DoorwayFresh` `@scaffold` charters).
    pub async fn diff_between_commits_filtered(
        &self,
        from_rev: &str,
        to_rev: &str,
        excluded_paths: &[OwnedPathSet],
    ) -> Result<String, HarnessInternalError> {
        if from_rev == to_rev {
            return Ok(String::new());
        }
        let script = r#"
set -eu
FROM_REV="$1"
TO_REV="$2"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
git -c core.quotePath=false diff --name-only -z "$FROM_REV" "$TO_REV"
"#;
        let names_out = self
            .run_vcs_script_checked(
                "diff_between_commits_names",
                script,
                vec![from_rev.to_string(), to_rev.to_string()],
            )
            .await?;

        let mut kept_paths: Vec<String> = Vec::new();
        for raw in names_out.stdout.split('\0') {
            if raw.is_empty() {
                continue;
            }
            if let Ok(rel) = WorkspaceRelPath::new(raw) {
                let is_excluded = excluded_paths.iter().any(|ex| ex.permits_write(&rel));
                if !is_excluded {
                    kept_paths.push(rel.to_string());
                }
            }
        }
        if kept_paths.is_empty() {
            return Ok(String::new());
        }

        let mut args = vec![
            "-c".to_string(),
            "core.quotePath=false".to_string(),
            "diff".to_string(),
            "--unified=3".to_string(),
            from_rev.to_string(),
            to_rev.to_string(),
            "--".to_string(),
        ];
        args.extend(kept_paths);

        let reply = self
            .port
            .exec_guest_op(GuestOp::RunCommand {
                program: "git".to_string(),
                args,
                cwd: ".".to_string(),
                env: default_vcs_env(),
                timeout_ms: 15_000,
                spill_limit_bytes: 0,
            })
            .await?;
        match reply {
            GuestOpReply::CommandDone(out) if !out.timed_out && out.exit_code == Some(0) => {
                Ok(out.stdout)
            }
            GuestOpReply::CommandDone(out) => Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("diff_between_commits_filtered"),
                detail: format!(
                    "git diff failed (exit={:?}, timed_out={}): {}",
                    out.exit_code,
                    out.timed_out,
                    out.stderr.trim()
                ),
            }),
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::DirModesCaptured { .. }
            | GuestOpReply::DirModesRestored
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::ModelError(_)
            | GuestOpReply::OsError { .. }) => Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("diff_between_commits_filtered"),
                detail: format!("unexpected guest reply: {other:?}"),
            }),
        }
    }

    /// Export colocated `jj` root state cleanly onto Git `HEAD` (`git reset --hard <final_sha>`),
    /// forgetting secondary out-of-tree `/tmp/exo_ctl/<hash16>/ws/*` worktrees and reaping child
    /// Python REPLs so external `DeepSWE` verifiers (`git diff --binary <base> HEAD`) observe the
    /// exact finalized tree (`Spec 01 §4`, `ADR-04`).
    pub async fn finalize_to_git_head(&mut self) -> Result<String, HarnessInternalError> {
        let non_root_actors: Vec<ActorId> = self
            .actors
            .keys()
            .filter(|&id| id != &ActorId::root())
            .cloned()
            .collect();
        for cid in non_root_actors {
            let _ = self
                .port
                .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                    cid, ".",
                )))
                .await;
        }
        let ctl_root = self.control_root().display().to_string();
        let script = r#"
set -eu
CTL_ROOT="$1"
EFF_META=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id) ++ "|" ++ if(conflict, "1", "0")')
FINAL_SHA=$(printf '%s' "$EFF_META" | cut -d'|' -f1)
IS_CONFLICT=$(printf '%s' "$EFF_META" | cut -d'|' -f2)
if [ "$IS_CONFLICT" = "1" ]; then
  echo "cannot finalize_to_git_head with conflicted root working copy" >&2
  exit 12
fi

WS_LIST=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace list -T 'name ++ "\n"')
for WS in $WS_LIST; do
  if [ "$WS" != "default" ]; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace forget --quiet -- "$WS" || true
  fi
done
rm -rf -- .exo_workspaces "$CTL_ROOT/ws"

jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark delete 'glob:exo/**' --quiet 2>/dev/null || true
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
git reset --hard "$FINAL_SHA" >/dev/null
printf 'EXO_FINAL_HEAD:%s\n' "$(git rev-parse HEAD)"
"#;
        let out = self
            .run_vcs_script_checked("finalize_to_git_head", script, vec![ctl_root])
            .await?;
        let head = out
            .stdout
            .lines()
            .rev()
            .find_map(|l| l.trim().strip_prefix("EXO_FINAL_HEAD:"))
            .unwrap_or("")
            .to_string();
        if head.is_empty() || !head.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("finalize_to_git_head"),
                detail: format!("invalid finalized Git HEAD {head:?}"),
            });
        }
        let root_id = ActorId::root();
        self.actors.retain(|id, _| id == &root_id);
        self.active_actor = root_id;
        if let Some(root_entry) = self.actors.get(&self.active_actor) {
            self.lease = root_entry.lease.clone();
        }
        Ok(head)
    }

    /// Create or switch to an isolated workspace for `actor_id` (`"."` for `root`,
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` for secondary actors, `ADR-02`).
    pub async fn checkout_workspace(
        &mut self,
        actor_id: &ActorId,
    ) -> Result<String, HarnessInternalError> {
        let bookmark = actor_id.to_jj_bookmark();
        let slug = actor_id.to_workspace_slug();

        if actor_id == &ActorId::root() {
            let script = r#"
set -eu
BOOKMARK="$1"
EXISTING=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' bookmark list -T 'name ++ "\n"')
if printf '%s\n' "$EXISTING" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' edit --quiet -- "$BOOKMARK" || true
else
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' bookmark set -B "$BOOKMARK" -r @ --quiet
fi
"#;
            self.run_vcs_script_checked("checkout_root_workspace", script, vec![bookmark])
                .await?;
            self.lease.actor_id = actor_id.clone();
            if !self.actors.contains_key(actor_id) {
                self.actors.insert(
                    actor_id.clone(),
                    ActorWorkspaceEntry {
                        rel_dir: ".".to_string(),
                        lease: self.lease.clone(),
                        comparison_base_rev: self.base_git_rev.clone(),
                        scaffold_commit_id: self.base_git_rev.clone(),
                        rewind_floor: TurnId(0),
                        wired_env: build_actor_workspace_env_with_target(
                            self.port.workspace_root(),
                            ".",
                            self.preserve_root_target_dir,
                        ),
                    },
                );
            }
            let _ = self.select_actor(actor_id);
            return Ok(".".to_string());
        }

        let ctl_root = self.control_root().display().to_string();
        let ws_abs_dir = self.child_workspace_abs_dir(actor_id);
        let script = r#"
set -eu
BOOKMARK="$1"
SLUG="$2"
CTL_ROOT="$3"
WS_DIR="$4"
SITECUSTOMIZE_BODY="$5"
REPO_ROOT="$PWD"

mkdir -p "$CTL_ROOT/ws" "$CTL_ROOT/tmp/$SLUG" "$CTL_ROOT/spill/$SLUG" "$CTL_ROOT/py_shim/$SLUG"
printf '%s' "$SITECUSTOMIZE_BODY" > "$CTL_ROOT/py_shim/$SLUG/sitecustomize.py"

EXISTING_BM=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' bookmark list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_BM" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' bookmark set -B "$BOOKMARK" -r @ --quiet
fi
EXISTING_WS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_WS" | grep -Fqx "$SLUG"; then
  rm -rf -- "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' workspace add --name="$SLUG" --revision="$BOOKMARK" --quiet -- "$WS_DIR"
  for SRC_NM in "$REPO_ROOT/node_modules" "$REPO_ROOT"/*/node_modules "$REPO_ROOT"/*/*/node_modules; do
    if [ -d "$SRC_NM" ]; then
      REL_NM="${SRC_NM#"$REPO_ROOT"/}"
      case "$REL_NM" in
        .git/*|.jj/*|.exo*) continue ;;
      esac
      DST_NM="$WS_DIR/$REL_NM"
      if [ ! -e "$DST_NM" ] && [ ! -L "$DST_NM" ]; then
        mkdir -p "$(dirname "$DST_NM")"
        ln -s "$SRC_NM" "$DST_NM"
      fi
    fi
  done
fi
"#;
        self.run_vcs_script_checked(
            "checkout_workspace",
            script,
            vec![
                bookmark,
                slug,
                ctl_root,
                ws_abs_dir.clone(),
                PEP660_SITECUSTOMIZE_PY.to_string(),
            ],
        )
        .await?;
        let mut new_lease = self.lease.clone();
        new_lease.actor_id = actor_id.clone();
        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors
            .entry(actor_id.clone())
            .or_insert_with(|| ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: new_lease.clone(),
                comparison_base_rev: self.base_git_rev.clone(),
                scaffold_commit_id: self.base_git_rev.clone(),
                rewind_floor: TurnId(0),
                wired_env,
            });
        self.select_actor(actor_id)?;
        Ok(ws_abs_dir)
    }

    /// Extract a clean unified `git` patch of all root tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout, without staging untracked binaries
    /// (`0` `git add -N .`, `ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, HarnessInternalError> {
        let tier1_script = r#"
set -eu
BASE_REV="$1"
STATE=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(conflict, "CONFLICT", commit_id)')
if [ "$STATE" = "CONFLICT" ] || [ -z "$STATE" ]; then
  exit 11
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.auto-track="none()"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
git diff --binary "$BASE_REV" "$STATE"
"#;
        let tier1_res = self
            .run_vcs_script(
                "extract_git_patch_tier1",
                tier1_script,
                vec![self.base_git_rev.clone()],
                DEFAULT_JJ_CMD_TIMEOUT_MS,
            )
            .await;

        if let Ok(out) = tier1_res {
            if !out.timed_out && out.exit_code == Some(0) {
                return Ok(out.stdout);
            }
        }

        let tier2_script = r#"
set -eu
BASE_REV="$1"
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
git diff --binary "$BASE_REV"
"#;
        let tier2_out = self
            .run_vcs_script_checked(
                "extract_git_patch_tier2",
                tier2_script,
                vec![self.base_git_rev.clone()],
            )
            .await?;
        Ok(tier2_out.stdout)
    }
}
