//! Shielded two-tier `GymEpisodeFinalizer` guaranteeing clean, non-binary `model.patch` export
//! (including unmerged `.exo_workspaces/*` child salvage on timeout/`max_turns`), pre-episode
//! dirty `HEAD` reset to `base_git_rev`, post-snapshot `vcs_replay.jj.tar.gz` archiving, and
//! strict `docker rm -f -v` container cleanup (`0` `docker rmi`, `ADR-04`).

use super::error::GymFinalizerError;
use portia_exo::{ContainerGuestClient, JjSandbox};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

const TIER1_PATCH_EXPORT_TIMEOUT: Duration = Duration::from_secs(20);
const JJ_REPLAY_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(45);
const GUEST_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const TIER2_SALVAGE_TIMEOUT: Duration = Duration::from_secs(30);
const CONTAINER_PREINIT_TIMEOUT: Duration = Duration::from_secs(30);
const CONTAINER_RM_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum per-file size (`1 MiB`) allowed inside `model.patch`.
pub const MAX_PATCH_FILE_BYTES: usize = 1_048_576;

/// Canonical `.jj` op-log + Git object replay archive filename (`D5`).
pub const JJ_REPLAY_ARCHIVE_FILENAME: &str = "vcs_replay.jj.tar.gz";

/// Defense-in-depth build/artifact exclude patterns seeded into `.git/info/exclude` during
/// workspace pre-initialization (`ADR-07`).
pub const PREINIT_GIT_EXCLUDE_PATTERNS: [&str; 17] = [
    "/.jj/",
    ".exo_*",
    ".venv/",
    "node_modules/",
    "**/node_modules/",
    ".next/",
    ".nuxt/",
    ".turbo/",
    ".parcel-cache/",
    ".cache/",
    "coverage/",
    ".nyc_output/",
    "*.test",
    "*.out",
    "__debug_bin*",
    "/target/",
    "/dist/",
];

const WORKSPACE_BASE_RESET_SCRIPT: &str = r#"
set -eu
BASE_REV="$1"
CTL_ROOT="$2"
shift 2
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
if [ -n "$BASE_REV" ]; then
  rm -rf .jj .exo_workspaces "$CTL_ROOT"
  git checkout -f "$BASE_REV" >/dev/null 2>&1
  git reset --hard "$BASE_REV" >/dev/null 2>&1
  git clean -fd -e node_modules -e '**/node_modules' -e .venv -e venv >/dev/null 2>&1
fi
GIT_DIR=$(git rev-parse --git-dir)
mkdir -p "$GIT_DIR/info"
RESOLVED_BASE=$(git rev-parse HEAD)
printf '%s\n' "$RESOLVED_BASE" > "$GIT_DIR/info/exo_base_rev"
EXCLUDE_FILE="$GIT_DIR/info/exclude"
touch "$EXCLUDE_FILE"
for PAT in "$@"; do
  if ! grep -Fqx "$PAT" "$EXCLUDE_FILE" 2>/dev/null; then
    printf '\n%s\n' "$PAT" >> "$EXCLUDE_FILE"
  fi
done
printf '%s\n' "$RESOLVED_BASE"
"#;

const JJ_REPO_CONFIG_SCRIPT: &str = r#"
set -eu
if [ -d .jj/repo ]; then
  CFG=".jj/repo/config.toml"
  touch "$CFG"
  if ! grep -Fq "max-new-file-size" "$CFG" 2>/dev/null; then
    printf '\n[snapshot]\nmax-new-file-size = "64MiB"\n' >> "$CFG"
  fi
fi
"#;

const JJ_REPLAY_TAR_SCRIPT: &str = r#"
set -eu
if [ ! -d .jj ]; then
  exit 44
fi
JJ_BIN=""
if command -v jj >/dev/null 2>&1; then
  JJ_BIN="jj"
elif [ -x /opt/exo/bin/jj ]; then
  JJ_BIN="/opt/exo/bin/jj"
fi
if [ -n "$JJ_BIN" ]; then
  "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'commit_id' >/dev/null 2>&1 || true
  "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet >/dev/null 2>&1 || true
fi
rm -f .jj/exo_head_tree.tar
set -- .jj
for P in .git/HEAD .git/config .git/info .git/refs .git/packed-refs .git/shallow; do
  if [ -e "$P" ]; then
    set -- "$@" "$P"
  fi
done
NEED_TREE_FALLBACK=0
if [ -d .git/objects ]; then
  for OBJ in .git/objects/*; do
    [ -e "$OBJ" ] || continue
    BASE="${OBJ##*/}"
    if [ "$BASE" = "pack" ]; then
      PACK_KB=$(du -sk "$OBJ" 2>/dev/null | cut -f1 || echo 9999999)
      if [ "${PACK_KB:-9999999}" -lt 524288 ]; then
        set -- "$@" "$OBJ"
      else
        NEED_TREE_FALLBACK=1
      fi
    else
      set -- "$@" "$OBJ"
    fi
  done
fi
if [ "$NEED_TREE_FALLBACK" = "1" ]; then
  git archive --format=tar HEAD > .jj/exo_head_tree.tar 2>/dev/null || true
fi
tar -czf - "$@"
rm -f .jj/exo_head_tree.tar
"#;

const CLEAN_PATCH_EXPORT_SCRIPT: &str = r#"
set -eu
BASE_REV="${1:-}"
CTL_ROOT="${2:-}"
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
GIT_DIR=$(git rev-parse --git-dir)
if [ -z "$BASE_REV" ]; then
  if [ -f "$GIT_DIR/info/exo_base_rev" ]; then
    BASE_REV=$(tr -d ' \t\r\n' < "$GIT_DIR/info/exo_base_rev")
  else
    BASE_REV=$(git rev-parse HEAD)
  fi
fi
BASE_REV=$(git rev-parse "${BASE_REV}^{commit}")
REPO_ROOT="$PWD"

JJ_BIN=""
if command -v jj >/dev/null 2>&1; then
  JJ_BIN="jj"
elif [ -x /opt/exo/bin/jj ]; then
  JJ_BIN="/opt/exo/bin/jj"
fi

is_excluded_rel_path() {
  REL="$1"
  MODE="$2"
  case "$REL" in
    .jj|.jj/*|.exo_*|*/.exo_*|node_modules|node_modules/*|*/node_modules/*|.venv|.venv/*|*.test|*.out|__debug_bin*|*/__debug_bin*|*.orig|*.rej|*.bak)
      return 0
      ;;
  esac
  if [ "$MODE" = "tier2" ]; then
    case "$REL" in
      repro*|scratch*|debug*|tmp_*|temp_*|_scratch*|test_scratch*|test_repro*|a.out|core|target/*|dist/*)
        return 0
        ;;
    esac
  fi
  return 1
}

has_conflict_markers_file() {
  grep -Eq '^(<<<<<<<|>>>>>>>|%%%%%%% )' "$1" 2>/dev/null
}

diff_commit_clean() {
  TARGET_COMMIT="$1"
  OUT_FILE="$2"
  : > "$OUT_FILE"
  TAB=$(printf '\t')
  NUMSTAT_TMP=$(mktemp)
  git -c core.quotePath=false diff --no-ext-diff --no-renames --numstat "$BASE_REV" "$TARGET_COMMIT" > "$NUMSTAT_TMP"
  while IFS="$TAB" read -r ADDED DELETED REL_PATH; do
    [ -n "$REL_PATH" ] || continue
    if [ "$ADDED" = "-" ] || [ "$DELETED" = "-" ]; then
      continue
    fi
    if is_excluded_rel_path "$REL_PATH" "tier1"; then
      continue
    fi
    if git cat-file -e "${TARGET_COMMIT}:${REL_PATH}" 2>/dev/null; then
      BLOB_SZ=$(git cat-file -s "${TARGET_COMMIT}:${REL_PATH}" 2>/dev/null || echo 9999999)
      if [ "${BLOB_SZ:-9999999}" -gt 1048576 ]; then
        continue
      fi
      if git cat-file -p "${TARGET_COMMIT}:${REL_PATH}" | grep -Eq '^(<<<<<<<|>>>>>>>|%%%%%%% )'; then
        continue
      fi
    fi
    git -c core.quotePath=false diff --no-ext-diff --no-renames "$BASE_REV" "$TARGET_COMMIT" -- "$REL_PATH" >> "$OUT_FILE"
  done < "$NUMSTAT_TMP"
  rm -f "$NUMSTAT_TMP"
}

diff_worktree_clean() {
  WS_REL="$1"
  OUT_FILE="$2"
  : > "$OUT_FILE"
  case "$WS_REL" in
    /*) ABS_WS="$WS_REL" ;;
    .)  ABS_WS="$REPO_ROOT" ;;
    *)  ABS_WS="$REPO_ROOT/$WS_REL" ;;
  esac
  TMP_IDX=$(mktemp)
  GIT_INDEX_FILE="$TMP_IDX" git read-tree "$BASE_REV"
  GIT_WORK_TREE="$ABS_WS" GIT_INDEX_FILE="$TMP_IDX" git add -u >/dev/null 2>&1 || true

  UNTRACKED_TMP=$(mktemp)
  GIT_WORK_TREE="$ABS_WS" GIT_INDEX_FILE="$TMP_IDX" git -c core.quotePath=false ls-files --others --exclude-standard > "$UNTRACKED_TMP" 2>/dev/null || true
  while IFS= read -r U_REL; do
    [ -n "$U_REL" ] || continue
    if is_excluded_rel_path "$U_REL" "tier2"; then
      continue
    fi
    FULL_P="$ABS_WS/$U_REL"
    if [ -f "$FULL_P" ] && [ ! -L "$FULL_P" ]; then
      F_SZ=$(wc -c < "$FULL_P" | tr -d ' ')
      if [ "${F_SZ:-9999999}" -le 1048576 ] && ! has_conflict_markers_file "$FULL_P"; then
        GIT_WORK_TREE="$ABS_WS" GIT_INDEX_FILE="$TMP_IDX" git add -- "$U_REL" >/dev/null 2>&1 || true
      fi
    fi
  done < "$UNTRACKED_TMP"
  rm -f "$UNTRACKED_TMP"

  TAB=$(printf '\t')
  NUMSTAT_TMP=$(mktemp)
  GIT_INDEX_FILE="$TMP_IDX" git -c core.quotePath=false diff --no-ext-diff --no-renames --cached --numstat "$BASE_REV" > "$NUMSTAT_TMP"
  while IFS="$TAB" read -r ADDED DELETED REL_PATH; do
    [ -n "$REL_PATH" ] || continue
    if [ "$ADDED" = "-" ] || [ "$DELETED" = "-" ]; then
      continue
    fi
    if is_excluded_rel_path "$REL_PATH" "tier2"; then
      continue
    fi
    FULL_P="$ABS_WS/$REL_PATH"
    if [ -f "$FULL_P" ]; then
      F_SZ=$(wc -c < "$FULL_P" | tr -d ' ')
      if [ "${F_SZ:-9999999}" -gt 1048576 ] || has_conflict_markers_file "$FULL_P"; then
        continue
      fi
    fi
    GIT_INDEX_FILE="$TMP_IDX" git -c core.quotePath=false diff --no-ext-diff --no-renames --cached "$BASE_REV" -- "$REL_PATH" >> "$OUT_FILE"
  done < "$NUMSTAT_TMP"
  rm -f "$NUMSTAT_TMP" "$TMP_IDX"
}

extract_workspace_patch() {
  WS_REL="$1"
  OUT_FILE="$2"
  USED_JJ=0
  if [ -d .jj ] && [ -n "$JJ_BIN" ] && [ -d "$WS_REL/.jj" ]; then
    STATE=$(cd "$WS_REL" && "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --config 'snapshot.max-new-file-size="64MiB"' log --no-graph -r @ -T 'if(conflict, "CONFLICT", commit_id)' 2>/dev/null || echo "")
    "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet >/dev/null 2>&1 || true
    if [ "$STATE" = "CONFLICT" ]; then
      STATE=$(cd "$WS_REL" && "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy log --no-graph -r 'heads(@- & ~conflicts())' --limit 1 -T 'commit_id' 2>/dev/null || echo "")
    fi
    if [ -n "$STATE" ] && [ "$STATE" != "CONFLICT" ] && git cat-file -e "${STATE}^{commit}" 2>/dev/null; then
      diff_commit_clean "$STATE" "$OUT_FILE"
      USED_JJ=1
    fi
  fi
  if [ "$USED_JJ" = "0" ]; then
    diff_worktree_clean "$WS_REL" "$OUT_FILE"
    return 2
  fi
  return 0
}

ROOT_PATCH=$(mktemp)
PATCH_ORIGIN="tier1_root"
if extract_workspace_patch "." "$ROOT_PATCH"; then
  PATCH_ORIGIN="tier1_root"
else
  PATCH_ORIGIN="tier2_fallback"
fi

if [ ! -s "$ROOT_PATCH" ] && { [ -d .exo_workspaces ] || { [ -n "$CTL_ROOT" ] && [ -d "$CTL_ROOT/ws" ]; }; }; then
  TMP_SALVAGE=$(mktemp -d)
  if git worktree add --detach --quiet "$TMP_SALVAGE" "$BASE_REV" >/dev/null 2>&1; then
    SALVAGED_ANY=0
    CHILD_PATCH=$(mktemp)
    for CHILD_DIR in .exo_workspaces/* ${CTL_ROOT:+"$CTL_ROOT"/ws/*}; do
      [ -d "$CHILD_DIR" ] || continue
      extract_workspace_patch "$CHILD_DIR" "$CHILD_PATCH" || true
      if [ -s "$CHILD_PATCH" ] && git -C "$TMP_SALVAGE" apply --check "$CHILD_PATCH" >/dev/null 2>&1; then
        git -C "$TMP_SALVAGE" apply "$CHILD_PATCH" >/dev/null 2>&1
        SALVAGED_ANY=1
      fi
    done
    rm -f "$CHILD_PATCH"
    if [ "$SALVAGED_ANY" = "1" ]; then
      git -C "$TMP_SALVAGE" add -A
      git -C "$TMP_SALVAGE" -c core.quotePath=false diff --no-ext-diff --no-renames --cached "$BASE_REV" > "$ROOT_PATCH"
      PATCH_ORIGIN="child_salvage"
    fi
    git worktree remove --force "$TMP_SALVAGE" >/dev/null 2>&1 || rm -rf "$TMP_SALVAGE"
  else
    rm -rf "$TMP_SALVAGE"
  fi
fi

printf 'EXO_PATCH_ORIGIN=%s\n' "$PATCH_ORIGIN" >&2
cat "$ROOT_PATCH"
rm -f "$ROOT_PATCH"
"#;

/// Patch salvage receipt emitted by [`GymEpisodeFinalizer::finalize_shielded`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedPatchReceipt {
    pub task_id: String,
    pub container_id: String,
    pub patch_path: PathBuf,
    pub patch_bytes: usize,
    pub salvaged_via_fallback: bool,
    pub container_removed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_replay_archive_path: Option<PathBuf>,
}

/// Pure-Rust belt-and-suspenders sanitizer stripping any `diff --git` file section that contains
/// binary hunks (`GIT binary patch`, `Binary files ... differ`, NUL bytes), exceeds `1 MiB`,
/// touches `.jj/` / `.exo_*`, or introduces Git/Jujutsu conflict markers (`<<<<<<<`, `%%%%%%%`, `>>>>>>>`).
#[must_use]
pub fn sanitize_unified_git_patch(raw_patch: &[u8]) -> Vec<u8> {
    if raw_patch.is_empty() {
        return Vec::new();
    }
    let Ok(text) = std::str::from_utf8(raw_patch) else {
        return Vec::new();
    };
    let mut kept = String::with_capacity(text.len());
    let mut cursor = text;
    while !cursor.is_empty() {
        let Some(rel_start) = (if cursor.starts_with("diff --git ") {
            Some(0)
        } else {
            cursor.find("\ndiff --git ").map(|i| i + 1)
        }) else {
            break;
        };
        let block_rest = &cursor[rel_start..];
        let (block, next_cursor) = match block_rest[11..].find("\ndiff --git ") {
            Some(next_rel) => {
                let split_at = 11 + next_rel + 1;
                (&block_rest[..split_at], &block_rest[split_at..])
            }
            None => (block_rest, ""),
        };
        cursor = next_cursor;

        if should_keep_diff_section(block) {
            kept.push_str(block);
            if !kept.ends_with('\n') {
                kept.push('\n');
            }
        }
    }
    kept.into_bytes()
}

fn should_keep_diff_section(section: &str) -> bool {
    if section.is_empty() || section.len() > MAX_PATCH_FILE_BYTES {
        return false;
    }
    if section.as_bytes().contains(&0u8)
        || section.contains("\nGIT binary patch\n")
        || section.contains("\nBinary files ")
    {
        return false;
    }
    let first_line = section.lines().next().unwrap_or("");
    if let Some(b_path) = first_line.rsplit_once(" b/").map(|(_, right)| right.trim()) {
        if b_path == ".jj"
            || b_path.starts_with(".jj/")
            || b_path.starts_with(".exo_")
            || b_path.contains("/.exo_")
        {
            return false;
        }
    }
    for line in section.lines().skip(1) {
        if line.starts_with("+++ ") || line.starts_with("--- ") {
            continue;
        }
        if let Some(body) = line.strip_prefix('+').or_else(|| line.strip_prefix(' ')) {
            if body.starts_with("<<<<<<<")
                || body.starts_with(">>>>>>>")
                || body.starts_with("%%%%%%% ")
            {
                return false;
            }
        }
    }
    true
}

/// Reset a local git workspace cleanly to `base_git_rev` (`git checkout -f`, `git reset --hard`,
/// `git clean -fdx` preserving `node_modules`/`.venv`, and `.git/info/exclude` seeding).
pub fn reset_local_git_workspace_to_base_rev(
    workspace_root: &Path,
    base_git_rev: &str,
) -> Result<String, GymFinalizerError> {
    let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(workspace_root);
    let mut args = Vec::with_capacity(5 + PREINIT_GIT_EXCLUDE_PATTERNS.len());
    args.push("-c".to_string());
    args.push(WORKSPACE_BASE_RESET_SCRIPT.to_string());
    args.push("exo-preinit-local".to_string());
    args.push(base_git_rev.trim().to_string());
    args.push(ctl_root.display().to_string());
    for pat in PREINIT_GIT_EXCLUDE_PATTERNS {
        args.push(pat.to_string());
    }
    let out = std::process::Command::new("sh")
        .args(&args)
        .current_dir(workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("failed running local workspace base reset: {e}"),
        })?;
    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!(
                "local workspace base reset to {base_git_rev:?} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string())
}

/// Configure `.jj/repo/config.toml` (`snapshot.max-new-file-size = "64MiB"`) idempotently on a
/// local colocated `jj` workspace.
pub fn configure_local_jj_repo_limits(workspace_root: &Path) -> Result<(), GymFinalizerError> {
    let out = std::process::Command::new("sh")
        .args(["-c", JJ_REPO_CONFIG_SCRIPT])
        .current_dir(workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("failed configuring local .jj/repo/config.toml: {e}"),
        })?;
    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(())
}

/// Reset a running task container's `workdir` cleanly to `base_git_rev` (`git checkout -f`,
/// `git reset --hard`, `git clean -fdx` preserving `node_modules`/`.venv`) and seed `.git/info/exclude`
/// before `JjSandbox::init_or_attach` so Turn 0 never inherits dirty `DeepSWE` image commits (`ADR-04`).
pub async fn reset_container_workspace_to_base_rev(
    container_id: &str,
    workdir: &str,
    base_git_rev: &str,
) -> Result<String, GymFinalizerError> {
    let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(Path::new(workdir));
    let mut cmd_args = Vec::with_capacity(8 + PREINIT_GIT_EXCLUDE_PATTERNS.len());
    cmd_args.extend([
        "exec".to_string(),
        "-w".to_string(),
        workdir.to_string(),
        container_id.to_string(),
        "sh".to_string(),
        "-c".to_string(),
        WORKSPACE_BASE_RESET_SCRIPT.to_string(),
        "exo-preinit".to_string(),
        base_git_rev.trim().to_string(),
        ctl_root.display().to_string(),
    ]);
    for pat in PREINIT_GIT_EXCLUDE_PATTERNS {
        cmd_args.push(pat.to_string());
    }
    let fut = Command::new("docker")
        .args(&cmd_args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(CONTAINER_PREINIT_TIMEOUT, fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!("failed spawning container pre-init reset: {e}"),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "container pre-init reset timed out after {}s",
                    CONTAINER_PREINIT_TIMEOUT.as_secs()
                ),
            });
        }
    };
    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "container pre-init reset to {base_git_rev:?} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string())
}

/// Configure `.jj/repo/config.toml` (`snapshot.max-new-file-size = "64MiB"`) idempotently inside a
/// running task container after `JjSandbox::init_or_attach`.
pub async fn configure_container_jj_repo_limits(
    container_id: &str,
    workdir: &str,
) -> Result<(), GymFinalizerError> {
    let fut = Command::new("docker")
        .args([
            "exec",
            "-w",
            workdir,
            container_id,
            "sh",
            "-c",
            JJ_REPO_CONFIG_SCRIPT,
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();

    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(10), fut).await else {
        return Ok(());
    };
    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(())
}

fn parse_patch_origin_salvaged(stderr_bytes: &[u8]) -> bool {
    let stderr_txt = String::from_utf8_lossy(stderr_bytes);
    stderr_txt
        .lines()
        .rev()
        .find_map(|l| l.trim().strip_prefix("EXO_PATCH_ORIGIN="))
        .is_some_and(|origin| origin != "tier1_root")
}

fn export_clean_local_patch(
    workspace_root: &Path,
    base_git_rev: &str,
) -> Result<(Vec<u8>, bool), GymFinalizerError> {
    let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(workspace_root);
    let out = std::process::Command::new("sh")
        .args([
            "-c",
            CLEAN_PATCH_EXPORT_SCRIPT,
            "exo-local-patch",
            base_git_rev,
            &ctl_root.display().to_string(),
        ])
        .current_dir(workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!("failed running local clean patch export: {e}"),
        })?;
    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail: format!(
                "local clean patch export exited with {:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }
    let used_fallback = parse_patch_origin_salvaged(&out.stderr);
    Ok((sanitize_unified_git_patch(&out.stdout), used_fallback))
}

pub(crate) async fn export_clean_container_patch(
    container_id: &str,
    workdir: &str,
    base_git_rev: &str,
) -> Result<(Vec<u8>, bool), GymFinalizerError> {
    let ctl_root = portia_exo::sandbox::exo_control_root_for_repo(Path::new(workdir));
    let ctl_str = ctl_root.display().to_string();
    let fut = Command::new("docker")
        .args([
            "exec",
            "-w",
            workdir,
            container_id,
            "sh",
            "-c",
            CLEAN_PATCH_EXPORT_SCRIPT,
            "exo-salvage",
            base_git_rev,
            &ctl_str,
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(TIER2_SALVAGE_TIMEOUT, fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!("failed spawning `docker exec` patch export: {err}"),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`docker exec` patch export timed out after {}s",
                    TIER2_SALVAGE_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "`docker exec` patch export exited with {:?}: {}",
                out.status.code(),
                stderr_txt.trim()
            ),
        });
    }
    let used_fallback = parse_patch_origin_salvaged(&out.stderr);
    Ok((sanitize_unified_git_patch(&out.stdout), used_fallback))
}

fn write_archive_atomic(archive_path: &Path, content: &[u8]) -> Result<(), GymFinalizerError> {
    let parent = archive_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_path.display().to_string(),
            detail: format!("create_dir_all({}): {e}", parent.display()),
        })?;
    }
    let tmp_path = parent.join(format!(
        ".vcs_replay.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp_path, content).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
        path: archive_path.display().to_string(),
        detail: format!("write({}): {e}", tmp_path.display()),
    })?;
    std::fs::rename(&tmp_path, archive_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        GymFinalizerError::ReplayArchiveFailed {
            path: archive_path.display().to_string(),
            detail: format!("rename({}): {e}", archive_path.display()),
        }
    })
}

async fn stream_docker_jj_replay_archive(
    container_id: &str,
    workdir: &str,
    archive_target: &Path,
) -> Result<Option<PathBuf>, GymFinalizerError> {
    let fut = Command::new("docker")
        .args([
            "exec",
            "-w",
            workdir,
            container_id,
            "sh",
            "-c",
            JJ_REPLAY_TAR_SCRIPT,
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let Ok(Ok(out)) = tokio::time::timeout(JJ_REPLAY_ARCHIVE_TIMEOUT, fut).await else {
        return Ok(None);
    };
    if out.status.code() == Some(44) || !out.status.success() || out.stdout.is_empty() {
        return Ok(None);
    }
    write_archive_atomic(archive_target, &out.stdout)?;
    Ok(Some(archive_target.to_path_buf()))
}

/// Stream a `.jj` op-log + Git object replay archive (`vcs_replay.jj.tar.gz`) out of a
/// local colocated `JjSandbox` workspace directory (`D5`).
pub fn archive_local_jj_replay(
    workspace_root: &Path,
    archive_tar_gz: &Path,
) -> Result<PathBuf, GymFinalizerError> {
    if !workspace_root.join(".jj").is_dir() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: workspace_root.display().to_string(),
            detail: "workspace does not contain a `.jj` directory".to_string(),
        });
    }
    let out = std::process::Command::new("sh")
        .args(["-c", JJ_REPLAY_TAR_SCRIPT])
        .current_dir(workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: workspace_root.display().to_string(),
            detail: format!("failed running local tar archive: {e}"),
        })?;
    if !out.status.success() || out.stdout.is_empty() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!(
                "local tar exited with {:?}: {}",
                out.status.code(),
                stderr_txt.trim()
            ),
        });
    }
    write_archive_atomic(archive_tar_gz, &out.stdout)?;
    Ok(archive_tar_gz.to_path_buf())
}

fn validate_tar_archive_entries_safe(archive_tar_gz: &Path) -> Result<(), GymFinalizerError> {
    let list_out = std::process::Command::new("tar")
        .args(["-tzf"])
        .arg(archive_tar_gz)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("failed listing tar archive: {e}"),
        })?;
    if !list_out.status.success() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: String::from_utf8_lossy(&list_out.stderr).trim().to_string(),
        });
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut has_jj = false;
    for raw_entry in listing.lines() {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        if entry.starts_with('/') || entry.split('/').any(|seg| seg == "..") {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: archive_tar_gz.display().to_string(),
                detail: format!("unsafe path traversal entry {entry:?} in replay archive"),
            });
        }
        if entry == ".jj" || entry.starts_with(".jj/") || entry.starts_with("./.jj") {
            has_jj = true;
        }
    }
    if !has_jj {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive does not contain `.jj/`".to_string(),
        });
    }
    Ok(())
}

/// Extract `archive_tar_gz` (`vcs_replay.jj.tar.gz`) into `dest_workspace` and sync the working
/// copy to the archived `jj` op-head (failing closed rather than silently returning `Ok(())` on an
/// un-materialized tree) so post-episode `jj op restore` time-travel works offline (`D5`).
pub fn restore_jj_replay_archive(
    archive_tar_gz: &Path,
    dest_workspace: &Path,
) -> Result<(), GymFinalizerError> {
    let meta =
        std::fs::metadata(archive_tar_gz).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("missing or unreadable archive: {e}"),
        })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive is empty or not a regular file".to_string(),
        });
    }
    validate_tar_archive_entries_safe(archive_tar_gz)?;

    std::fs::create_dir_all(dest_workspace).map_err(|e| {
        GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("create_dir_all failed: {e}"),
        }
    })?;

    let extract_out = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive_tar_gz)
        .arg("-C")
        .arg(dest_workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("tar extract failed: {e}"),
        })?;
    if !extract_out.status.success() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: String::from_utf8_lossy(&extract_out.stderr)
                .trim()
                .to_string(),
        });
    }

    let op_heads_dir = dest_workspace.join(".jj/repo/op_heads/heads");
    let head_op_id = std::fs::read_dir(&op_heads_dir)
        .ok()
        .and_then(|mut it| it.find_map(Result::ok))
        .and_then(|entry| entry.file_name().into_string().ok())
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()));

    let ws_static_jj = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/exo-static-bins/jj");
    let ws_static_jj_str = ws_static_jj.display().to_string();

    if let Some(op_id) = head_op_id {
        let sync_script = r#"
set -eu
OP_ID="$1"
FALLBACK_JJ="$2"
if command -v jj >/dev/null 2>&1; then
  JJ_BIN="jj"
elif [ -x /opt/exo/bin/jj ]; then
  JJ_BIN="/opt/exo/bin/jj"
elif [ -n "$FALLBACK_JJ" ] && [ -x "$FALLBACK_JJ" ]; then
  JJ_BIN="$FALLBACK_JJ"
else
  echo "jj binary not found in PATH or /opt/exo/bin/jj" >&2
  exit 127
fi
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy op restore --quiet -- "$OP_ID"
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet >/dev/null 2>&1 || true
AT_COMMIT=$("$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy log --no-graph -r @ -T 'commit_id' 2>/dev/null || true)
MATERIALIZED=0
if [ -n "$AT_COMMIT" ] && git cat-file -e "${AT_COMMIT}^{commit}" 2>/dev/null; then
  git archive "$AT_COMMIT" | tar -xf -
  MATERIALIZED=1
elif [ -f .jj/exo_head_tree.tar ]; then
  tar -xf .jj/exo_head_tree.tar
  rm -f .jj/exo_head_tree.tar
  MATERIALIZED=1
fi
if [ "$MATERIALIZED" = "0" ]; then
  echo "missing Git tree objects for restored commit ${AT_COMMIT:-<unknown>}" >&2
  exit 45
fi
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy op restore --quiet -- "$OP_ID"
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' workspace update-stale --quiet >/dev/null 2>&1 || true
"#;
        let sync_out = std::process::Command::new("sh")
            .args(["-c", sync_script, "exo-jj-restore", &op_id, &ws_static_jj_str])
            .current_dir(dest_workspace)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("failed syncing restored jj op_head: {e}"),
            })?;
        if !sync_out.status.success() {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!(
                    "jj op restore {op_id} failed: {}",
                    String::from_utf8_lossy(&sync_out.stderr).trim()
                ),
            });
        }
    }
    Ok(())
}

async fn remove_container_strict(container_id: &str) -> Result<(), GymFinalizerError> {
    let rm_fut = Command::new("docker")
        .args(["rm", "-f", "-v", container_id])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(CONTAINER_RM_TIMEOUT, rm_fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: err.to_string(),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`docker rm -f -v` timed out after {}s",
                    CONTAINER_RM_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        if !stderr_txt.to_ascii_lowercase().contains("no such container") {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: stderr_txt.trim().to_string(),
            });
        }
    }
    Ok(())
}

fn write_patch_atomic(
    container_id: &str,
    patch_path: &Path,
    content: &[u8],
) -> Result<(), GymFinalizerError> {
    use std::io::Write;

    let parent = patch_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| GymFinalizerError::PatchExportFailed {
        container_id: container_id.to_string(),
        detail: format!("create_dir_all({}): {e}", parent.display()),
    })?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| {
        GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("NamedTempFile::new_in({}): {e}", parent.display()),
        }
    })?;
    tmp.write_all(content)
        .and_then(|()| tmp.as_file().sync_all())
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("write_all({}): {e}", patch_path.display()),
        })?;
    tmp.persist(patch_path)
        .map(|_| ())
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("persist({}): {}", patch_path.display(), e.error),
        })
}

/// Episode container lifecycle & timeout-proof `model.patch` finalizer (`ADR-04`).
///
/// Runs `sb.extract_git_patch_against_base()` FIRST so final-turn `@` working-copy edits are
/// snapshotted and exported to `.git`, then applies clean non-binary / child-salvage extraction
/// and archives `vcs_replay.jj.tar.gz` BEFORE shutting down the guest and removing the container
/// (`0` `docker rmi`).
#[derive(Debug)]
pub struct GymEpisodeFinalizer {
    task_id: String,
    container_id: String,
    workdir: String,
    base_git_rev: String,
    patch_output_path: PathBuf,
    local_workspace_root: Option<PathBuf>,
    sandbox: Option<Arc<JjSandbox<ContainerGuestClient>>>,
    disarmed: bool,
}

impl GymEpisodeFinalizer {
    #[must_use]
    pub fn new(
        task_id: impl Into<String>,
        container_id: impl Into<String>,
        base_git_rev: impl Into<String>,
        patch_output_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            task_id: task_id.into(),
            container_id: container_id.into(),
            workdir: "/app".to_string(),
            base_git_rev: base_git_rev.into(),
            patch_output_path: patch_output_path.into(),
            local_workspace_root: None,
            sandbox: None,
            disarmed: false,
        }
    }

    #[must_use]
    pub fn with_workdir(mut self, workdir: impl Into<String>) -> Self {
        self.workdir = workdir.into();
        self
    }

    #[must_use]
    pub fn with_local_workspace(mut self, workspace_root: impl Into<PathBuf>) -> Self {
        self.local_workspace_root = Some(workspace_root.into());
        self
    }

    #[must_use]
    pub fn with_sandbox(mut self, sandbox: Arc<JjSandbox<ContainerGuestClient>>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    #[must_use]
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    #[must_use]
    pub fn workdir(&self) -> &str {
        &self.workdir
    }

    #[must_use]
    pub fn sandbox(&self) -> Option<&Arc<JjSandbox<ContainerGuestClient>>> {
        self.sandbox.as_ref()
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    pub fn set_base_git_rev(&mut self, base_git_rev: impl Into<String>) {
        self.base_git_rev = base_git_rev.into();
    }

    #[must_use]
    pub fn patch_output_path(&self) -> &Path {
        &self.patch_output_path
    }

    #[must_use]
    pub const fn is_finalized(&self) -> bool {
        self.disarmed
    }

    /// Export `model.patch` and `vcs_replay.jj.tar.gz` inside a detached `tokio::spawn` task
    /// shielded from an expired episode `CancellationToken`, then run `docker rm -f -v <container_id>` (`ADR-04`).
    pub async fn finalize_shielded(mut self) -> Result<FinalizedPatchReceipt, GymFinalizerError> {
        self.disarmed = true;
        let task_id = std::mem::take(&mut self.task_id);
        let container_id = std::mem::take(&mut self.container_id);
        let workdir = std::mem::take(&mut self.workdir);
        let base_git_rev = std::mem::take(&mut self.base_git_rev);
        let patch_output_path = std::mem::take(&mut self.patch_output_path);
        let local_workspace_root = self.local_workspace_root.take();
        let mut sandbox = self.sandbox.take();

        let container_id_backstop = container_id.clone();
        let join_res = tokio::spawn(async move {
            let mut tier1_err: Option<String> = None;
            let mut tier1_sanitized_patch: Option<Vec<u8>> = None;

            // 1. Finalize `@` working-copy edits to Git HEAD and snapshot before streaming `vcs_replay.jj.tar.gz`!
            if let Some(ref mut sb_arc) = sandbox {
                if let Some(sb_mut) = Arc::get_mut(sb_arc) {
                    let _ = tokio::time::timeout(
                        TIER1_PATCH_EXPORT_TIMEOUT,
                        sb_mut.finalize_to_git_head(),
                    )
                    .await;
                }
                match tokio::time::timeout(
                    TIER1_PATCH_EXPORT_TIMEOUT,
                    sb_arc.extract_git_patch_against_base(),
                )
                .await
                {
                    Ok(Ok(raw_patch)) => {
                        tier1_sanitized_patch = Some(sanitize_unified_git_patch(raw_patch.as_bytes()));
                    }
                    Ok(Err(err)) => {
                        tier1_err = Some(err.to_string());
                    }
                    Err(_) => {
                        tier1_err = Some(format!(
                            "extract_git_patch_against_base timed out after {}s",
                            TIER1_PATCH_EXPORT_TIMEOUT.as_secs()
                        ));
                    }
                }
            }

            // 2. Run clean non-binary + unmerged `.exo_workspaces/*` child salvage export on local or Docker workspace:
            let mut salvaged_via_fallback = tier1_err.is_some();
            let exported_patch: Option<Vec<u8>> = if let Some(ref local_ws) = local_workspace_root {
                match export_clean_local_patch(local_ws, &base_git_rev) {
                    Ok((bytes, used_fallback)) => {
                        if used_fallback {
                            salvaged_via_fallback = true;
                        }
                        Some(bytes)
                    }
                    Err(local_err) => {
                        if let Some(t1) = tier1_sanitized_patch.take() {
                            Some(t1)
                        } else {
                            return Err(local_err);
                        }
                    }
                }
            } else if !container_id.trim().is_empty() {
                match export_clean_container_patch(&container_id, &workdir, &base_git_rev).await {
                    Ok((bytes, used_fallback)) => {
                        if used_fallback {
                            salvaged_via_fallback = true;
                        }
                        Some(bytes)
                    }
                    Err(tier2_err) => {
                        if let Some(t1) = tier1_sanitized_patch.take() {
                            Some(t1)
                        } else {
                            if let Some(ref sb) = sandbox {
                                let _ =
                                    tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown())
                                        .await;
                            }
                            drop(sandbox);
                            let _ = remove_container_strict(&container_id).await;
                            return Err(match tier1_err {
                                Some(t1_msg) => GymFinalizerError::PatchExportFailed {
                                    container_id,
                                    detail: format!("tier1={t1_msg}; tier2={tier2_err}"),
                                },
                                None => tier2_err,
                            });
                        }
                    }
                }
            } else {
                tier1_sanitized_patch
            };

            // 3. Stream `vcs_replay.jj.tar.gz` AFTER `@` snapshot & `jj git export` have completed!
            let archive_target = patch_output_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(JJ_REPLAY_ARCHIVE_FILENAME);

            let jj_replay_archive_path = if let Some(ref local_ws) = local_workspace_root {
                archive_local_jj_replay(local_ws, &archive_target).ok()
            } else if !container_id.trim().is_empty() {
                stream_docker_jj_replay_archive(&container_id, &workdir, &archive_target)
                    .await
                    .ok()
                    .flatten()
            } else {
                let candidate_ws = Path::new(&workdir);
                if candidate_ws.join(".jj").is_dir() {
                    archive_local_jj_replay(candidate_ws, &archive_target).ok()
                } else {
                    None
                }
            };

            if let Some(ref sb) = sandbox {
                let _ = tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown()).await;
            }
            drop(sandbox);

            let patch_bytes = exported_patch.unwrap_or_default();
            if let Err(write_err) =
                write_patch_atomic(&container_id, &patch_output_path, &patch_bytes)
            {
                if !container_id.trim().is_empty() {
                    let _ = remove_container_strict(&container_id).await;
                }
                return Err(write_err);
            }

            let container_removed = if container_id.trim().is_empty() {
                false
            } else {
                remove_container_strict(&container_id).await?;
                true
            };

            Ok(FinalizedPatchReceipt {
                task_id,
                container_id,
                patch_path: patch_output_path,
                patch_bytes: patch_bytes.len(),
                salvaged_via_fallback,
                container_removed,
                jj_replay_archive_path,
            })
        })
        .await;

        match join_res {
            Ok(res) => res,
            Err(join_err) => {
                if !container_id_backstop.trim().is_empty() {
                    let _ = remove_container_strict(&container_id_backstop).await;
                }
                Err(GymFinalizerError::ContainerCleanupFailed {
                    container_id: container_id_backstop,
                    detail: format!("shielded finalizer task panicked or cancelled: {join_err}"),
                })
            }
        }
    }
}

impl Drop for GymEpisodeFinalizer {
    fn drop(&mut self) {
        if !self.disarmed && !self.container_id.trim().is_empty() {
            let cid = self.container_id.clone();
            let workdir = self.workdir.clone();
            let base_rev = self.base_git_rev.clone();
            let patch_out = self.patch_output_path.clone();

            // Spawn a synchronous OS thread so clean non-binary salvage + `docker rm -f -v`
            // executes safely even during async-task cancellation or stack unwinding (`0` `docker rmi`, `ADR-04`).
            let handle = std::thread::spawn(move || {
                if !patch_out.as_os_str().is_empty() && !patch_out.exists() {
                    if let Ok(out) = std::process::Command::new("docker")
                        .args([
                            "exec",
                            "-w",
                            &workdir,
                            &cid,
                            "sh",
                            "-c",
                            CLEAN_PATCH_EXPORT_SCRIPT,
                            "exo-drop",
                            &base_rev,
                        ])
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .output()
                    {
                        if out.status.success() {
                            let clean = sanitize_unified_git_patch(&out.stdout);
                            if let Some(parent) =
                                patch_out.parent().filter(|p| !p.as_os_str().is_empty())
                            {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(&patch_out, &clean);
                        }
                    }
                }
                let _ = std::process::Command::new("docker")
                    .args(["rm", "-f", "-v", &cid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            });
            let _ = handle.join();
        }
    }
}
