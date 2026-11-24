//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) supporting
//! isolated multi-actor secondary workspaces (`spawn_child_workspace`), descendant auto-rebase
//! (`rebase_children_onto_updated_scaffold`), octopus merges (`octo_merge_children`), `15 ms`
//! `jj op restore`, and Git `HEAD` finalization (`ADR-02`, `ADR-04`, `ADR-07`).

use super::guest_protocol::{ExecOutput, GuestExecPort, GuestOp, GuestOpReply};
use super::TRACKED_GIT_EXCLUDE_PATTERNS;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    ActorId, CheckpointId, NonEmptyVec, OwnedPathSet, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

const DEFAULT_JJ_CMD_TIMEOUT_MS: u64 = 60_000;
const DEFAULT_VERIFY_TIMEOUT_MS: u64 = 300_000;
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
    wired_env: BTreeMap<String, String>,
}

/// Parametric colocated `jj` repository controller over any [`GuestExecPort`] (`ADR-07`, `ADR-09`).
#[derive(Debug)]
pub struct JjSandbox<P: GuestExecPort> {
    port: P,
    base_git_rev: String,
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

/// Build child/actor workspace environment (`EXO_PATH_PREPEND` with `/opt/exo/bin` + guest
/// `node_modules/.bin` resolved inside `portia-exo-guest` against the container's own `ENV PATH`,
/// `PYTHONPATH=<ws>:<ws>/src`, shared `CARGO_TARGET_DIR`, and `CUDA_VISIBLE_DEVICES=""`).
#[must_use]
pub fn build_actor_workspace_env(repo_root: &Path, ws_rel_dir: &str) -> BTreeMap<String, String> {
    let repo_abs = repo_root.to_path_buf();
    let trimmed_rel = ws_rel_dir.trim();
    let ws_abs = if trimmed_rel.is_empty() || trimmed_rel == "." {
        repo_abs.clone()
    } else {
        repo_abs.join(trimmed_rel)
    };
    let repo_str = repo_abs.display().to_string();
    let ws_str = ws_abs.display().to_string();

    let mut prepend_parts = vec![
        "/opt/exo/bin".to_string(),
        format!("{ws_str}/node_modules/.bin"),
    ];
    if ws_str != repo_str {
        prepend_parts.push(format!("{repo_str}/node_modules/.bin"));
    }

    let py_path = format!("{ws_str}:{ws_str}/src");
    let repo_hash = hex::encode(Sha256::digest(repo_str.as_bytes()));
    let cargo_target = format!("/tmp/exo-cargo-{}", &repo_hash[..16]);

    let mut env = default_vcs_env();
    env.insert("EXO_PATH_PREPEND".to_string(), prepend_parts.join(":"));
    env.insert("PYTHONPATH".to_string(), py_path);
    env.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
    env.insert("CARGO_TARGET_DIR".to_string(), cargo_target);
    env.insert("CUDA_VISIBLE_DEVICES".to_string(), String::new());
    env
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

    /// Initialize or attach a colocated `jj git init --colocate` repo at `port.workspace_root()`
    /// and seed `.git/info/exclude` with [`super::TRACKED_GIT_EXCLUDE_PATTERNS`] (`ADR-07`).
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
            active_actor: initial_actor,
            lease,
            checkpoints: BTreeMap::new(),
            actors: BTreeMap::new(),
            checkpoints_by_actor: BTreeMap::new(),
        };

        let explicit_base = explicit_base_git_rev.map(str::trim).unwrap_or("");
        let bookmark = sandbox_probe.lease.actor_id.to_jj_bookmark();
        let mut script_args = Vec::with_capacity(2 + TRACKED_GIT_EXCLUDE_PATTERNS.len());
        script_args.push(bookmark);
        script_args.push(explicit_base.to_string());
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
shift 2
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
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' git init --colocate --quiet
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
  touch "$JJ_CFG"
  if ! grep -Fq 'max-new-file-size' "$JJ_CFG" 2>/dev/null; then
    printf '\n[snapshot]\nmax-new-file-size = "64MiB"\n' >> "$JJ_CFG"
  fi
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
printf '%s\n' "$BASE_REV"
"#;

        let out = sandbox_probe
            .run_vcs_script_checked("init_or_attach", script, script_args)
            .await?;
        let base_git_rev = out
            .stdout
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("")
            .to_string();

        if base_git_rev.is_empty() || !base_git_rev.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("init_or_attach"),
                detail: format!("invalid base_git_rev {base_git_rev:?}"),
            });
        }

        let root_env = build_actor_workspace_env(sandbox_probe.port.workspace_root(), ".");
        let active_actor = sandbox_probe.lease.actor_id.clone();
        let mut actors = BTreeMap::new();
        actors.insert(
            active_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ".".to_string(),
                lease: sandbox_probe.lease.clone(),
                comparison_base_rev: base_git_rev.clone(),
                scaffold_commit_id: base_git_rev.clone(),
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
                    wired_env: root_env,
                },
            );
        }

        Ok(Self {
            port: sandbox_probe.port,
            base_git_rev,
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

    /// Execute `op` scoped to the currently active actor's workspace directory (`"."` for `root`,
    /// `".exo_workspaces/<slug>"` for spawned child workspaces).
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
    /// rewinding a conflicted scaffold rebase.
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

    /// Snapshot working-copy changes in the active actor's workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let script = r#"
set -eu
BASE_REV="$1"
WS_DIR="$2"
META=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'change_id ++ "|" ++ commit_id ++ "|" ++ if(conflict, "1", "0")')
OP_ID=""
if [ -d .jj/repo/op_heads/heads ]; then
  set -- .jj/repo/op_heads/heads/*
  if [ "$#" -eq 1 ] && [ -e "$1" ]; then
    OP_ID="${1##*/}"
  fi
fi
if [ -z "$OP_ID" ]; then
  OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
fi
printf 'EXO_META:%s|%s\n' "$META" "$OP_ID"
AT_COMMIT=$(printf '%s' "$META" | cut -d'|' -f2)
IS_CONFLICT=$(printf '%s' "$META" | cut -d'|' -f3)
if [ "$IS_CONFLICT" = "0" ]; then
  if ! git cat-file -e "${AT_COMMIT}^{commit}" 2>/dev/null; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
  fi
  git diff --binary "$BASE_REV" "$AT_COMMIT"
else
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy diff --git --from="$BASE_REV" --to=@)
fi
"#;

        let out = self
            .run_vcs_script_checked(
                "tracked_tree_digest",
                script,
                vec![
                    self.active_comparison_base_rev().to_string(),
                    self.active_rel_dir().to_string(),
                ],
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
EFF=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id)')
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
    /// `jj` checkpoint for `turn_id`.
    pub async fn seal_checkpoint(
        &mut self,
        turn_id: TurnId,
        message: &str,
        verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let digest_before = self.tracked_tree_digest().await?;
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
            GuestOpReply::ModelError(err) => return Ok(Err(err)),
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
                self.rewind_to_op(&digest_before.jj_op_id).await?;
            }
            return Ok(Err(ModelVisibleToolError::CommandTimedOut {
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
            }));
        }

        let digest_after_verify = self.tracked_tree_digest().await?;
        let verify_mutated_tracked = digest_after_verify.diff_sha256 != digest_before.diff_sha256;
        if verify_mutated_tracked {
            self.rewind_to_op(&digest_before.jj_op_id).await?;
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
(
  cd "$WS_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' commit --message="$MSG" --quiet
  SEALED=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @- -T 'commit_id')
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision="$SEALED" --allow-backwards --quiet -- "$BOOKMARK"
)
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
"#;
        self.run_vcs_script_checked(
            "seal_checkpoint_commit",
            commit_script,
            vec![message.to_string(), bookmark, active_dir],
        )
        .await?;

        let tree_digest = self.tracked_tree_digest().await?;
        let sealed = SealedCheckpoint {
            id: CheckpointId {
                turn_id,
                jj_change_id: tree_digest.jj_change_id.clone(),
                jj_op_id: tree_digest.jj_op_id.clone(),
            },
            message: message.to_string(),
            tree_digest,
        };
        self.checkpoints.insert(turn_id, sealed.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(sealed))
    }

    /// Restore the active workspace to the sealed checkpoint at `to_turn`.
    pub async fn rewind_workspace(
        &mut self,
        to_turn: TurnId,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let Some(target) = self.checkpoints.get(&to_turn).cloned() else {
            return Ok(Err(ModelVisibleToolError::UnknownRewindTarget {
                target: to_turn.to_string(),
            }));
        };
        self.rewind_to_op(&target.id.jj_op_id).await?;
        self.checkpoints.retain(|&turn, _| turn <= to_turn);
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(target))
    }

    /// Restore the repository directly to a recorded `jj` operation ID (`~15 ms`) and refresh stale workspaces.
    pub async fn rewind_to_op(&mut self, jj_op_id: &str) -> Result<(), HarnessInternalError> {
        let trimmed = jj_op_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!("invalid jj_op_id {jj_op_id:?}"),
            });
        }
        let mut args = Vec::with_capacity(1 + self.actors.len());
        args.push(trimmed.to_string());
        for entry in self.actors.values() {
            if entry.rel_dir != "." {
                args.push(entry.rel_dir.clone());
            }
        }
        let script = r#"
set -eu
OP_ID="$1"
shift
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' op restore --quiet -- "$OP_ID"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace update-stale --quiet >/dev/null 2>&1 || true
for WS in "$@"; do
  if [ -d "$WS/.jj" ]; then
    (cd "$WS" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace update-stale --quiet >/dev/null 2>&1 || true)
  fi
done
"#;
        self.run_vcs_script_checked("rewind_to_op", script, args)
            .await?;
        Ok(())
    }

    /// Create an isolated secondary `jj workspace add` rooted at `parent_actor`'s current `@scaffold`
    /// commit, symlinking `node_modules` and wiring child `PATH`, `PYTHONPATH`, and shared
    /// `CARGO_TARGET_DIR` (`Spec 01 §4`, `ADR-02`).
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
        let ws_rel_dir = format!(".exo_workspaces/{slug}");

        let mut spawn_args = Vec::with_capacity(4 + TRACKED_GIT_EXCLUDE_PATTERNS.len());
        spawn_args.push(parent_dir);
        spawn_args.push(slug);
        spawn_args.push(bookmark);
        spawn_args.push(ws_rel_dir.clone());
        for pat in TRACKED_GIT_EXCLUDE_PATTERNS {
            spawn_args.push(pat.to_string());
        }

        let script = r#"
set -eu
PARENT_DIR="$1"
SLUG="$2"
BOOKMARK="$3"
WS_DIR="$4"
shift 4
REPO_ROOT="$PWD"

GIT_DIR=$(git rev-parse --git-dir)
EXCLUDE_FILE="$GIT_DIR/info/exclude"
touch "$EXCLUDE_FILE"
for PAT in "$@"; do
  if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
    printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
  fi
done
if ! git ls-files --error-unmatch node_modules >/dev/null 2>&1; then
  for PAT in "node_modules" "**/node_modules"; do
    if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
      printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
    fi
  done
fi

SCAFFOLD_COMMIT=$(
  cd "$PARENT_DIR"
  IS_EMPTY_CURSOR=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, "1", "0")')
  if [ "$IS_EMPTY_CURSOR" = "1" ]; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @- -T 'commit_id'
  else
    PINNED=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id')
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' new --quiet
    printf '%s' "$PINNED"
  fi
)

EXISTING_WS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace list -T 'name ++ "\n"')
if printf '%s\n' "$EXISTING_WS" | grep -Fqx "$SLUG"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace forget --quiet -- "$SLUG" || true
fi
rm -rf -- "$WS_DIR"
mkdir -p .exo_workspaces

jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace add --name="$SLUG" -r "$SCAFFOLD_COMMIT" --quiet -- "$WS_DIR"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision="$SCAFFOLD_COMMIT" --allow-backwards --quiet -- "$BOOKMARK"

for SRC_NM in "$REPO_ROOT/node_modules" "$REPO_ROOT"/packages/*/node_modules; do
  if [ -d "$SRC_NM" ]; then
    REL_NM="${SRC_NM#"$REPO_ROOT"/}"
    DST_NM="$REPO_ROOT/$WS_DIR/$REL_NM"
    if [ ! -e "$DST_NM" ] && [ ! -L "$DST_NM" ]; then
      mkdir -p "$(dirname "$DST_NM")"
      ln -s "$SRC_NM" "$DST_NM"
    fi
  fi
done

CHILD_WC=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id')
OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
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

        let wired_env = build_actor_workspace_env(self.port.workspace_root(), &ws_rel_dir);
        self.actors.insert(
            child_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ws_rel_dir.clone(),
                lease: child_lease,
                comparison_base_rev: scaffold_commit_id.clone(),
                scaffold_commit_id: scaffold_commit_id.clone(),
                wired_env: wired_env.clone(),
            },
        );
        self.checkpoints_by_actor
            .insert(child_actor.clone(), BTreeMap::new());

        Ok(SpawnedChildWorkspace {
            child_actor: child_actor.clone(),
            workspace_rel_dir: ws_rel_dir,
            scaffold_commit_id,
            child_wc_commit_id,
            jj_op_id,
            wired_env,
        })
    }

    /// Rebase active child workspaces onto an updated parent `@scaffold` commit (`jj rebase -s ... -d ...` /
    /// descendant auto-rebase + `jj workspace update-stale`), returning clean vs. conflicted status per child.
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

CHILD_AT=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id')
ROOTS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r "roots(${PARENT_COMMIT}..${CHILD_AT})" -T 'commit_id ++ "\n"')

if [ -z "$ROOTS" ]; then
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' new "$PARENT_COMMIT" --quiet)
else
  set --
  for R in $ROOTS; do
    set -- "$@" -s "$R"
  done
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy rebase "$@" -d "$PARENT_COMMIT" --quiet
  (cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace update-stale --quiet >/dev/null 2>&1 || true)
fi

NEW_META=$(cd "$WS_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id ++ "|" ++ if(conflict, "1", "0")')
NEW_COMMIT=$(printf '%s' "$NEW_META" | cut -d'|' -f1)
STACK_CONFLICTS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r "(${PARENT_COMMIT}..${NEW_COMMIT}) & conflicts()" -T 'commit_id ++ "\n"')
HAS_CONFLICT="0"
if [ "$(printf '%s' "$NEW_META" | cut -d'|' -f2)" = "1" ] || [ -n "$STACK_CONFLICTS" ]; then
  HAS_CONFLICT="1"
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision="$NEW_COMMIT" --allow-backwards --quiet -- "$BOOKMARK"
OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
printf 'EXO_REBASE:%s|%s|%s\n' "$NEW_COMMIT" "$OP_ID" "$HAS_CONFLICT"
if [ "$HAS_CONFLICT" = "1" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy resolve --list -r "$NEW_COMMIT" || true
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
    /// detecting first-class `jj` conflicts (`jj resolve --list` + `git diff --check`) cleanly without panicking.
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

PRE_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
PARENT_EFF=$(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id)'
)

(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' new "$PARENT_EFF" "$@" -m "$MSG" --quiet
)

MERGE_META=$(
  cd "$PARENT_DIR"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy log --no-graph -r @ -T 'commit_id ++ "|" ++ if(conflict, "1", "0")'
)
MERGE_COMMIT=$(printf '%s' "$MERGE_META" | cut -d'|' -f1)
IS_CONFLICT=$(printf '%s' "$MERGE_META" | cut -d'|' -f2)

MARKER_CONFLICT="0"
if [ "$IS_CONFLICT" = "0" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
  if git cat-file -e "${MERGE_COMMIT}^{commit}" 2>/dev/null; then
    MARKER_OUT=$(git diff --check "$PARENT_EFF" "$MERGE_COMMIT" 2>/dev/null || true)
    if printf '%s\n' "$MARKER_OUT" | grep -Fq "leftover conflict marker"; then
      MARKER_CONFLICT="1"
    fi
  fi
fi

if [ "$IS_CONFLICT" = "0" ] && [ "$MARKER_CONFLICT" = "0" ]; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark set --revision="$MERGE_COMMIT" --allow-backwards --quiet -- "$PARENT_BM"
  (cd "$PARENT_DIR" && jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' new "$MERGE_COMMIT" --quiet)
  POST_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
  printf 'EXO_MERGE:%s|%s|%s|0\n' "$MERGE_COMMIT" "$PRE_OP" "$POST_OP"
else
  POST_OP=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
  printf 'EXO_MERGE:%s|%s|%s|1\n' "$MERGE_COMMIT" "$PRE_OP" "$POST_OP"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy resolve --list -r "$MERGE_COMMIT" || true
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
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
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
    /// forgetting temporary secondary `.exo_workspaces/*` worktrees so external `DeepSWE` verifiers
    /// (`git diff --binary <base> HEAD`) observe the exact finalized tree (`Spec 01 §4`, `ADR-04`).
    pub async fn finalize_to_git_head(&mut self) -> Result<String, HarnessInternalError> {
        let script = r#"
set -eu
EFF_META=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(empty && !description && parents.len() == 1, parents.map(|p| p.commit_id()).join(""), commit_id) ++ "|" ++ if(conflict, "1", "0")')
FINAL_SHA=$(printf '%s' "$EFF_META" | cut -d'|' -f1)
IS_CONFLICT=$(printf '%s' "$EFF_META" | cut -d'|' -f2)
if [ "$IS_CONFLICT" = "1" ]; then
  echo "cannot finalize_to_git_head with conflicted root working copy" >&2
  exit 12
fi

WS_LIST=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace list -T 'name ++ "\n"')
for WS in $WS_LIST; do
  if [ "$WS" != "default" ]; then
    jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy workspace forget --quiet -- "$WS" || true
  fi
done
rm -rf -- .exo_workspaces

jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy bookmark delete 'glob:exo/**' --quiet 2>/dev/null || true
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
git reset --hard "$FINAL_SHA" >/dev/null
printf 'EXO_FINAL_HEAD:%s\n' "$(git rev-parse HEAD)"
"#;
        let out = self
            .run_vcs_script_checked("finalize_to_git_head", script, Vec::new())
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

    /// Create or switch to an isolated workspace for `actor_id` (`ActorId::to_jj_bookmark` /
    /// `ActorId::to_workspace_slug`, `ADR-02`).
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
EXISTING=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' bookmark list -T 'name ++ "\n"')
if printf '%s\n' "$EXISTING" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' edit --quiet -- "$BOOKMARK" || true
else
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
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
                        wired_env: build_actor_workspace_env(self.port.workspace_root(), "."),
                    },
                );
            }
            let _ = self.select_actor(actor_id);
            return Ok(".".to_string());
        }

        let ws_rel_dir = format!(".exo_workspaces/{slug}");
        let script = r#"
set -eu
BOOKMARK="$1"
SLUG="$2"
WS_DIR="$3"
EXISTING_BM=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' bookmark list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_BM" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
fi
EXISTING_WS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_WS" | grep -Fqx "$SLUG"; then
  mkdir -p .exo_workspaces
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' workspace add --name="$SLUG" --revision="$BOOKMARK" --quiet -- "$WS_DIR"
fi
"#;
        self.run_vcs_script_checked(
            "checkout_workspace",
            script,
            vec![bookmark, slug, ws_rel_dir.clone()],
        )
        .await?;
        let mut new_lease = self.lease.clone();
        new_lease.actor_id = actor_id.clone();
        self.actors
            .entry(actor_id.clone())
            .or_insert_with(|| ActorWorkspaceEntry {
                rel_dir: ws_rel_dir.clone(),
                lease: new_lease.clone(),
                comparison_base_rev: self.base_git_rev.clone(),
                scaffold_commit_id: self.base_git_rev.clone(),
                wired_env: build_actor_workspace_env(self.port.workspace_root(), &ws_rel_dir),
            });
        self.select_actor(actor_id)?;
        Ok(ws_rel_dir)
    }

    /// Extract a clean unified `git` patch of all root tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout (`ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, HarnessInternalError> {
        let tier1_script = r#"
set -eu
BASE_REV="$1"
STATE=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(conflict, "CONFLICT", commit_id)')
if [ "$STATE" = "CONFLICT" ] || [ -z "$STATE" ]; then
  exit 11
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' --ignore-working-copy git export --quiet || true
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
git add -N . >/dev/null 2>&1 || true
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
