//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) over tracked
//! paths (`ADR-02`, `ADR-04`, `ADR-07`).

use super::guest_protocol::{ExecOutput, GuestExecPort, GuestOp, GuestOpReply};
use super::TRACKED_GIT_EXCLUDE_PATTERNS;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{ActorId, CheckpointId, NonEmptyVec, TurnId, WorkspaceLease};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;

const DEFAULT_JJ_CMD_TIMEOUT_MS: u64 = 60_000;
const DEFAULT_VERIFY_TIMEOUT_MS: u64 = 300_000;
const VERIFY_SPILL_LIMIT_BYTES: usize = 32 * 1024;

/// Deterministic digest of tracked/non-ignored `jj` workspace files relative to `base_rev` (`ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrackedTreeDigest {
    pub jj_change_id: String,
    pub jj_commit_id: String,
    pub jj_op_id: String,
    pub non_empty_vs_base: bool,
    pub diff_sha256: String,
}

/// Verified checkpoint entry stored in [`JjSandbox`]'s turn ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedCheckpoint {
    pub id: CheckpointId,
    pub message: String,
    pub tree_digest: TrackedTreeDigest,
}

/// Parametric colocated `jj` repository controller over any [`GuestExecPort`] (`ADR-07`, `ADR-09`).
#[derive(Debug)]
pub struct JjSandbox<P: GuestExecPort> {
    port: P,
    base_git_rev: String,
    lease: WorkspaceLease,
    checkpoints: BTreeMap<TurnId, SealedCheckpoint>,
}

fn default_vcs_env() -> BTreeMap<String, String> {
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
        let sandbox_probe = Self {
            port,
            base_git_rev: String::new(),
            lease,
            checkpoints: BTreeMap::new(),
        };

        let bookmark = sandbox_probe.lease.actor_id.to_jj_bookmark();
        let mut script_args = Vec::with_capacity(1 + TRACKED_GIT_EXCLUDE_PATTERNS.len());
        script_args.push(bookmark);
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
shift
for PAT in "$@"; do
  if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
    printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
  fi
done
if [ ! -d .jj ]; then
  BASE_REV=$(git rev-parse HEAD)
  printf '%s\n' "$BASE_REV" > "$GIT_DIR/info/exo_base_rev"
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' git init --colocate --quiet
else
  if [ -f "$GIT_DIR/info/exo_base_rev" ]; then
    BASE_REV=$(tr -d ' \t\r\n' < "$GIT_DIR/info/exo_base_rev")
  else
    BASE_REV=$(git rev-parse HEAD)
    printf '%s\n' "$BASE_REV" > "$GIT_DIR/info/exo_base_rev"
  fi
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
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

        Ok(Self {
            port: sandbox_probe.port,
            base_git_rev,
            lease: sandbox_probe.lease,
            checkpoints: BTreeMap::new(),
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
    pub fn lease(&self) -> &WorkspaceLease {
        &self.lease
    }

    #[must_use]
    pub fn checkpoints(&self) -> &BTreeMap<TurnId, SealedCheckpoint> {
        &self.checkpoints
    }

    /// Snapshot working-copy changes and compute the tracked-only [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let script = r#"
set -eu
BASE_REV="$1"
META=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' log --no-graph -r @ -T 'change_id ++ "|" ++ commit_id ++ "|" ++ if(conflict, "1", "0")')
OP_ID=""
if [ -d .jj/repo/op_heads/heads ]; then
  set -- .jj/repo/op_heads/heads/*
  if [ "$#" -eq 1 ] && [ -e "$1" ]; then
    OP_ID="${1##*/}"
  fi
fi
if [ -z "$OP_ID" ]; then
  OP_ID=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy op log --no-graph --limit 1 -T 'self.id()')
fi
printf 'EXO_META:%s|%s\n' "$META" "$OP_ID"
AT_COMMIT=$(printf '%s' "$META" | cut -d'|' -f2)
IS_CONFLICT=$(printf '%s' "$META" | cut -d'|' -f3)
if [ "$IS_CONFLICT" = "0" ]; then
  git diff --binary "$BASE_REV" "$AT_COMMIT"
else
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy diff --git --from="$BASE_REV" --to=@
fi
"#;

        let out = self
            .run_vcs_script_checked(
                "tracked_tree_digest",
                script,
                vec![self.base_git_rev.clone()],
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

    /// Run `verify_cmd`; if exit code == `0`, seal a named `jj` checkpoint for `turn_id`.
    pub async fn seal_checkpoint(
        &mut self,
        turn_id: TurnId,
        message: &str,
        verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let slice = verify_cmd.as_slice();
        let (program, args) = if slice.len() == 1
            && slice[0]
                .chars()
                .any(|c| c.is_whitespace() || matches!(c, ';' | '|' | '&' | '>' | '<' | '$' | '(' | ')'))
        {
            ("sh".to_string(), vec!["-c".to_string(), slice[0].clone()])
        } else {
            let first = slice.first().cloned().unwrap_or_default();
            let rest = slice.get(1..).map(<[String]>::to_vec).unwrap_or_default();
            (first, rest)
        };

        let verify_reply = self
            .port
            .exec_guest_op(GuestOp::RunCommand {
                program,
                args,
                cwd: ".".to_string(),
                env: default_vcs_env(),
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
                spill_limit_bytes: VERIFY_SPILL_LIMIT_BYTES,
            })
            .await?;

        let verify_out = match verify_reply {
            GuestOpReply::CommandDone(out) => out,
            GuestOpReply::ModelError(err) => return Ok(Err(err)),
            other @ (GuestOpReply::Handshaken { .. }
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
            return Ok(Err(ModelVisibleToolError::CommandTimedOut {
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
            }));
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

        let bookmark = self.lease.actor_id.to_jj_bookmark();
        let commit_script = r#"
set -eu
MSG="$1"
BOOKMARK="$2"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' commit --message="$MSG" --quiet
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet
"#;
        self.run_vcs_script_checked(
            "seal_checkpoint_commit",
            commit_script,
            vec![message.to_string(), bookmark],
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
        Ok(Ok(sealed))
    }

    /// Restore the workspace to the sealed checkpoint at `to_turn`.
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
        Ok(Ok(target))
    }

    /// Restore the repository directly to a recorded `jj` operation ID.
    pub async fn rewind_to_op(&mut self, jj_op_id: &str) -> Result<(), HarnessInternalError> {
        let trimmed = jj_op_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!("invalid jj_op_id {jj_op_id:?}"),
            });
        }
        let script = r#"
set -eu
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' op restore --quiet -- "$1"
"#;
        self.run_vcs_script_checked("rewind_to_op", script, vec![trimmed.to_string()])
            .await?;
        Ok(())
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
EXISTING=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' bookmark list -T 'name ++ "\n"')
if printf '%s\n' "$EXISTING" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' edit --quiet -- "$BOOKMARK" || true
else
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
fi
"#;
            self.run_vcs_script_checked("checkout_root_workspace", script, vec![bookmark])
                .await?;
            self.lease.actor_id = actor_id.clone();
            return Ok(".".to_string());
        }

        let ws_rel_dir = format!(".exo_workspaces/{slug}");
        let script = r#"
set -eu
BOOKMARK="$1"
SLUG="$2"
WS_DIR="$3"
EXISTING_BM=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' bookmark list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_BM" | grep -Fqx "$BOOKMARK"; then
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' bookmark set --revision=@ --allow-backwards --quiet -- "$BOOKMARK"
fi
EXISTING_WS=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' workspace list -T 'name ++ "\n"')
if ! printf '%s\n' "$EXISTING_WS" | grep -Fqx "$SLUG"; then
  mkdir -p .exo_workspaces
  jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' workspace add --name="$SLUG" --revision="$BOOKMARK" --quiet -- "$WS_DIR"
fi
"#;
        self.run_vcs_script_checked(
            "checkout_workspace",
            script,
            vec![bookmark, slug, ws_rel_dir.clone()],
        )
        .await?;
        self.lease.actor_id = actor_id.clone();
        Ok(ws_rel_dir)
    }

    /// Extract a clean unified `git` patch of all tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout (`ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, HarnessInternalError> {
        // Tier 1: Snapshot working copy `@` via `jj`, export refs to Git, and diff `base_git_rev`
        // directly against `@`'s Git commit SHA (capturing both sealed commits and dirty `@` edits
        // while strictly honoring `.git/info/exclude`).
        let tier1_script = r#"
set -eu
BASE_REV="$1"
STATE=$(jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' log --no-graph -r @ -T 'if(conflict, "CONFLICT", commit_id)')
if [ "$STATE" = "CONFLICT" ] || [ -z "$STATE" ]; then
  exit 11
fi
jj --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet || true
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

        // Tier 2 fallback: Dirty `/app` or conflicted `@` salvage via `git add -N . && git diff --binary <base>`.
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
