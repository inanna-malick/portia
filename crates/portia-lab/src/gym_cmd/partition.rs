//! Stratified repo-disjoint `Dev-30 ⊥ Blind-83` vault partition (`5`-fold leave-repo-out group CV
//! with `0` shared repos across folds, `--unseal-blind-83` cliff guard) and stock `DeepSWE` Git ->
//! colocated `jj` prompt rewriter (`Spec 01 §4`, `Spec 02 §1`).

use super::error::GymManifestError;
use super::manifest::CANARY_5_TASK_IDS;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Number of leave-repo-out cross-validation folds across `Dev-30` (`Spec 02 §1`).
pub const LEAVE_REPO_OUT_FOLD_COUNT: usize = 5;

/// Default deterministic seed for repo-disjoint `Dev-30 ⊥ Blind-83` partitioning.
pub const DEFAULT_VAULT_SPLIT_SEED: u64 = 42;

/// Concise colocated `jj` workspace note replacing trailing `DeepSWE` Git branch boilerplate (`Spec 01 §4`).
pub const EXO_JJ_WORKSPACE_GUIDANCE: &str = concat!(
    "Workspace VCS note: `/app` is an initialized colocated `jj` (`Jujutsu`) workspace. ",
    "Work directly in the working copy, verify changes with `bash`/`python` or seal checkpoints ",
    "with `commit`, and do not create or switch `git` branches manually."
);

/// Canonical `113` `DeepSWE v1.1` task identifiers (`30` + `83` = `113`).
pub const ALL_DEEPSWE_113_TASK_IDS: [&str; 113] = [
    "abs-module-cache-flags",
    "abs-stepped-slices",
    "actionlint-action-pinning-lint",
    "adaptix-name-mapping-aliases",
    "aiomonitor-task-snapshots-diff",
    "anko-default-function-arguments",
    "anko-typed-variable-bindings",
    "arcane-drift-detection-baselines",
    "arktype-json-schema-refs-dependencies",
    "awilix-async-container-initialization",
    "bandit-incremental-cache-control",
    "bandit-interprocedural-taint-checks",
    "bandit-structured-nosec-directives",
    "boa-hierarchical-evaluation-cancellation",
    "cattrs-partial-structuring-recovery",
    "clack-async-autocomplete-options",
    "claude-code-by-agents-recursive-delegation",
    "cliffy-config-file-parsing",
    "csstree-shorthand-expansion-compression",
    "dasel-html-document-format",
    "dateutil-rfc5545-timezone-interop",
    "drizzle-orm-window-function-builders",
    "dynamodb-toolbox-conditional-attribute-requirements",
    "dynamodb-toolbox-lazy-recursive-schemas",
    "effect-sse-httpapi-streaming",
    "eicrud-keyset-pagination-cursor",
    "etree-xml-diff-patch",
    "expr-try-catch-errors",
    "fastapi-deprecation-response-headers",
    "fastapi-implicit-head-options",
    "fd-deterministic-multi-key-sorting",
    "geo-shapeindex-serialization",
    "go-critic-doc-link-checker",
    "go-genai-streamed-function-args",
    "go-git-worktree-merge-conflicts",
    "goreleaser-retry-publish-auditing",
    "gql-incremental-graphql-delivery",
    "happy-dom-abort-pending-body-reads",
    "happy-dom-deterministic-intersectionobserver",
    "helm-array-merge-strategies",
    "helm-unified-manifest-stream",
    "httpx-deterministic-cookie-store",
    "httpx-multipart-response-parsing",
    "httpx-streaming-json-iteration",
    "igel-persist-feature-schema",
    "ink-grid-box-layout",
    "ipython-session-bundle-replay",
    "katex-multicolumn-array-spans",
    "kcp-go-multiplexed-kcp-streams",
    "kea-atomic-signal-selectors",
    "kgateway-consistent-hash-policy",
    "kombu-single-active-consumer-priority",
    "kombu-virtual-queue-dead-lettering",
    "koota-composite-trait-aspects",
    "koota-deferred-mutation-buffer",
    "koota-entity-snapshot-rollback",
    "koota-pair-relation-tracking",
    "koota-query-predicates",
    "kysely-window-grouping-helpers",
    "langchain-request-coalescing",
    "mashumaro-flattened-dataclass-fields",
    "meriyah-explicit-resource-declarations",
    "mnamer-daemon-watch-lifecycle",
    "mobly-grouped-test-barriers",
    "narwhals-rolling-window-suite",
    "numba-stencil-boundary-modes",
    "obsidian-linter-auto-table-of-contents",
    "obsidian-linter-link-format-conversion",
    "obsidian-linter-scoped-ignore-markers",
    "ofetch-per-origin-circuit-breaker",
    "onedump-dump-encryption-pipeline",
    "opa-rego-rule-profiling",
    "opa-template-string-reconstruction",
    "optique-conditional-option-dependencies",
    "oxvg-structural-selector-preservation",
    "participle-grammar-conflict-analysis",
    "pebble-durability-wait-apis",
    "pest-character-class-coalescing",
    "prometheus-transactional-reload-status",
    "prometheus-typed-label-sorting",
    "psd-tools-blend-range-api",
    "pwntools-tube-multiplexing",
    "python-statemachine-state-data-scoping",
    "query-persist-restored-query-state",
    "quill-shared-toolbar-focus",
    "returns-validated-error-accumulation",
    "scc-bounded-memory-spilling",
    "scriggo-method-declarations",
    "skrub-duration-encoding",
    "sql-formatter-bigquery-pipe-formatting",
    "sqlfmt-create-table-ddl-formatting",
    "sqlite-utils-safe-import-checkpoints",
    "superjson-error-stack-serialization",
    "task-task-graph-export",
    "tengo-callable-instance-isolation",
    "tengo-destructuring-bindings",
    "termenv-preserve-ansi-resets",
    "testem-bail-on-test-failure",
    "testem-per-launcher-reports",
    "textual-kitty-key-phases",
    "textual-richlog-follow-state",
    "tomlkit-toml-table-converters",
    "true-myth-iterable-collection-combinators",
    "ts-pattern-match-each",
    "updo-policy-alerting",
    "valibot-recursive-schema-composition",
    "vitest-duration-sharding",
    "vulture-persistent-analysis-cache",
    "wasmi-trap-coredumps",
    "wazero-multi-module-snapshots",
    "yaegi-go-embed-directives",
    "yjs-map-conflict-detection",
    "ytt-jsonpath-query-api",
];

/// Known hyphenated OSS repository prefixes inside `DeepSWE v1.1`.
const MULTI_SEGMENT_REPO_PREFIXES: [&str; 17] = [
    "claude-code-by-agents",
    "dynamodb-toolbox",
    "python-statemachine",
    "obsidian-linter",
    "drizzle-orm",
    "query-persist",
    "sql-formatter",
    "sqlite-utils",
    "effect-sse",
    "go-critic",
    "go-genai",
    "happy-dom",
    "psd-tools",
    "true-myth",
    "ts-pattern",
    "go-git",
    "kcp-go",
];

/// Extract the canonical upstream repository slug for a `DeepSWE` `task_id`
/// (e.g. `"happy-dom-abort-pending-body-reads"` -> `"happy-dom"`,
/// `"bandit-incremental-cache-control"` -> `"bandit"`).
#[must_use]
pub fn extract_repo_slug(task_id: &str) -> String {
    let trimmed = task_id.trim();
    for prefix in MULTI_SEGMENT_REPO_PREFIXES {
        if trimmed == prefix
            || trimmed
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('-'))
        {
            return prefix.to_string();
        }
    }
    match trimmed.split_once('-') {
        Some((head, _)) if !head.is_empty() => head.to_string(),
        _ => trimmed.to_string(),
    }
}

/// Ecosystem stratum used for stratified `Dev-30 ⊥ Blind-83` repo group sampling (`Spec 02 §1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepoEcosystem {
    Python,
    TypeScriptJs,
    Go,
    RustOrSystems,
}

#[must_use]
pub fn classify_repo_ecosystem(repo_slug: &str) -> RepoEcosystem {
    match repo_slug {
        "adaptix" | "aiomonitor" | "bandit" | "cattrs" | "dateutil" | "fastapi" | "gql"
        | "httpx" | "igel" | "ipython" | "kombu" | "langchain" | "mashumaro" | "mnamer"
        | "mobly" | "narwhals" | "numba" | "psd-tools" | "pwntools" | "python-statemachine"
        | "returns" | "skrub" | "sqlfmt" | "sqlite-utils" | "textual" | "tomlkit" | "vulture" => {
            RepoEcosystem::Python
        }
        "arktype" | "awilix" | "clack" | "claude-code-by-agents" | "cliffy" | "csstree"
        | "drizzle-orm" | "dynamodb-toolbox" | "effect-sse" | "eicrud" | "happy-dom" | "ink"
        | "katex" | "kea" | "koota" | "kysely" | "meriyah" | "obsidian-linter" | "ofetch"
        | "optique" | "query-persist" | "quill" | "sql-formatter" | "superjson" | "testem"
        | "true-myth" | "ts-pattern" | "valibot" | "vitest" | "yjs" => RepoEcosystem::TypeScriptJs,
        "abs" | "actionlint" | "anko" | "arcane" | "dasel" | "etree" | "expr" | "go-critic"
        | "go-genai" | "go-git" | "goreleaser" | "helm" | "kcp-go" | "kgateway" | "onedump"
        | "opa" | "participle" | "pebble" | "prometheus" | "scc" | "scriggo" | "task"
        | "tengo" | "termenv" | "updo" | "wazero" | "yaegi" | "ytt" => RepoEcosystem::Go,
        _ => RepoEcosystem::RustOrSystems,
    }
}

fn hash_repo_key(seed: u64, repo_slug: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(repo_slug.as_bytes());
    let out = h.finalize();
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&out[..8]);
    u64::from_le_bytes(buf)
}

/// Deterministic repo-disjoint `Dev ⊥ Blind` vault split paired with `5`-fold leave-repo-out CV.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoDisjointVaultPartition {
    pub seed: u64,
    pub dev_task_ids: Vec<String>,
    pub blind_vault_task_ids: Vec<String>,
    pub dev_repo_slugs: BTreeSet<String>,
    pub blind_repo_slugs: BTreeSet<String>,
    /// `dev_folds[fold_idx]` (`0..5`) holds sorted `dev_task_ids` in fold `fold_idx`;
    /// repos across distinct folds are strictly pairwise disjoint.
    pub dev_folds: [Vec<String>; LEAVE_REPO_OUT_FOLD_COUNT],
    pub repo_to_fold: BTreeMap<String, usize>,
}

impl RepoDisjointVaultPartition {
    /// Verify `Dev ⊥ Blind` repo disjointness and pairwise `5`-fold repo disjointness (`0` leaks).
    #[must_use]
    pub fn has_zero_repo_leakage(&self) -> bool {
        if !self.dev_repo_slugs.is_disjoint(&self.blind_repo_slugs) {
            return false;
        }
        let mut fold_repos: [BTreeSet<String>; LEAVE_REPO_OUT_FOLD_COUNT] = Default::default();
        for (fold_idx, fold_tasks) in self.dev_folds.iter().enumerate() {
            for tid in fold_tasks {
                fold_repos[fold_idx].insert(extract_repo_slug(tid));
            }
        }
        for i in 0..LEAVE_REPO_OUT_FOLD_COUNT {
            for j in (i + 1)..LEAVE_REPO_OUT_FOLD_COUNT {
                if !fold_repos[i].is_disjoint(&fold_repos[j]) {
                    return false;
                }
            }
        }
        true
    }

    /// Return `(train_task_ids, val_task_ids)` for leave-repo-out fold `val_fold` (`0..5`).
    #[must_use]
    pub fn leave_repo_out_split(&self, val_fold: usize) -> (Vec<String>, Vec<String>) {
        let clamped = val_fold % LEAVE_REPO_OUT_FOLD_COUNT;
        let mut train = Vec::new();
        for (idx, tasks) in self.dev_folds.iter().enumerate() {
            if idx != clamped {
                train.extend(tasks.iter().cloned());
            }
        }
        train.sort();
        (train, self.dev_folds[clamped].clone())
    }

    /// Gate access to `Blind-83` tasks behind an explicit `--unseal-blind-83` flag.
    pub fn check_blind_vault_guard(
        &self,
        target_task_or_suite: &str,
        is_blind_suite: bool,
        unseal_blind_83: bool,
    ) -> Result<(), GymManifestError> {
        if unseal_blind_83 {
            return Ok(());
        }
        if is_blind_suite
            || self
                .blind_vault_task_ids
                .iter()
                .any(|tid| tid == target_task_or_suite)
        {
            return Err(GymManifestError::BlindVaultSealed {
                target: target_task_or_suite.to_string(),
            });
        }
        Ok(())
    }
}

/// Partition arbitrary task IDs into a repo-disjoint `(Dev, Blind)` split targeting
/// `target_dev_tasks` (`30` on `DeepSWE-113`) and assign `Dev` repos across `5` balanced
/// leave-repo-out folds with zero shared repositories across folds.
#[must_use]
pub fn partition_tasks_leave_repo_out(
    task_ids: &[String],
    target_dev_tasks: usize,
    seed: u64,
) -> RepoDisjointVaultPartition {
    let mut unique_ids: Vec<String> = task_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    unique_ids.sort();
    unique_ids.dedup();

    let mut groups_by_repo: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for tid in &unique_ids {
        groups_by_repo
            .entry(extract_repo_slug(tid))
            .or_default()
            .push(tid.clone());
    }

    let canary_repos: BTreeSet<String> = CANARY_5_TASK_IDS
        .iter()
        .map(|id| extract_repo_slug(id))
        .collect();

    // Order candidate repo groups round-robin across ecosystem strata for stratified representation.
    let mut by_stratum: BTreeMap<RepoEcosystem, Vec<(u64, String, Vec<String>)>> = BTreeMap::new();
    let mut pinned_dev_repos: Vec<(String, Vec<String>)> = Vec::new();

    for (repo, tasks) in groups_by_repo {
        if canary_repos.contains(&repo) && tasks.len() <= target_dev_tasks {
            pinned_dev_repos.push((repo, tasks));
        } else {
            let eco = classify_repo_ecosystem(&repo);
            let h = hash_repo_key(seed, &repo);
            by_stratum.entry(eco).or_default().push((h, repo, tasks));
        }
    }
    for vec in by_stratum.values_mut() {
        vec.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut ordered_candidates: Vec<(String, Vec<String>)> = Vec::new();
    let strata = [
        RepoEcosystem::Python,
        RepoEcosystem::TypeScriptJs,
        RepoEcosystem::Go,
        RepoEcosystem::RustOrSystems,
    ];
    let mut cursor = 0usize;
    loop {
        let mut pushed_any = false;
        for eco in strata {
            if let Some(list) = by_stratum.get(&eco) {
                if let Some((_, repo, tasks)) = list.get(cursor) {
                    ordered_candidates.push((repo.clone(), tasks.clone()));
                    pushed_any = true;
                }
            }
        }
        if !pushed_any {
            break;
        }
        cursor += 1;
    }

    let mut dev_groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut blind_groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut current_dev_count = 0usize;

    for (repo, tasks) in pinned_dev_repos {
        if current_dev_count + tasks.len() <= target_dev_tasks {
            current_dev_count += tasks.len();
            dev_groups.push((repo, tasks));
        } else {
            blind_groups.push((repo, tasks));
        }
    }

    for (repo, tasks) in ordered_candidates {
        if current_dev_count + tasks.len() <= target_dev_tasks {
            current_dev_count += tasks.len();
            dev_groups.push((repo, tasks));
        } else {
            blind_groups.push((repo, tasks));
        }
    }

    // Assign `dev_groups` across `5` leave-repo-out folds via largest-group-first min-load packing
    // so every repo stays intact inside a single fold and fold task counts remain balanced.
    let mut fold_packing = dev_groups.clone();
    fold_packing.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    let mut dev_folds: [Vec<String>; LEAVE_REPO_OUT_FOLD_COUNT] = Default::default();
    let mut fold_loads = [0usize; LEAVE_REPO_OUT_FOLD_COUNT];
    let mut repo_to_fold = BTreeMap::new();

    for (repo, tasks) in fold_packing {
        let best_fold = (0..LEAVE_REPO_OUT_FOLD_COUNT)
            .min_by_key(|&f| (fold_loads[f], f))
            .unwrap_or(0);
        fold_loads[best_fold] += tasks.len();
        repo_to_fold.insert(repo, best_fold);
        dev_folds[best_fold].extend(tasks);
    }
    for fold_vec in &mut dev_folds {
        fold_vec.sort();
    }

    let mut dev_task_ids = Vec::new();
    let mut dev_repo_slugs = BTreeSet::new();
    for (repo, tasks) in dev_groups {
        dev_repo_slugs.insert(repo);
        dev_task_ids.extend(tasks);
    }
    dev_task_ids.sort();

    let mut blind_vault_task_ids = Vec::new();
    let mut blind_repo_slugs = BTreeSet::new();
    for (repo, tasks) in blind_groups {
        blind_repo_slugs.insert(repo);
        blind_vault_task_ids.extend(tasks);
    }
    blind_vault_task_ids.sort();

    RepoDisjointVaultPartition {
        seed,
        dev_task_ids,
        blind_vault_task_ids,
        dev_repo_slugs,
        blind_repo_slugs,
        dev_folds,
        repo_to_fold,
    }
}

/// Canonical repo-disjoint `Dev-30 ⊥ Blind-83` vault partition over all `113` `DeepSWE v1.1` tasks.
#[must_use]
pub fn canonical_deepswe_113_vault() -> RepoDisjointVaultPartition {
    let ids: Vec<String> = ALL_DEEPSWE_113_TASK_IDS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    partition_tasks_leave_repo_out(&ids, 30, DEFAULT_VAULT_SPLIT_SEED)
}

fn is_trailing_git_branch_boilerplate_line(line: &str) -> bool {
    let lower = line.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let mentions_branch = lower.contains("new branch")
        || lower.contains("git checkout -b")
        || lower.contains("git switch -c")
        || lower.contains("branch from main")
        || lower.contains("branch off main")
        || lower.contains("branch from master");
    let mentions_git_commit = (lower.contains("commit your changes")
        || lower.contains("commit all changes")
        || lower.contains("and commit"))
        && (lower.contains("branch") || lower.contains("git "));
    mentions_branch || mentions_git_commit
}

/// Strip stock `DeepSWE` trailing `"work on this in a new branch from main and commit"` Git
/// boilerplate and append concise colocated `jj` workspace guidance (`Spec 01 §4`).
///
/// Leaves all non-trailing task specifications, code blocks, and external verifier scripts untouched.
#[must_use]
pub fn rewrite_prompt_git_to_jj(instruction_markdown: &str) -> String {
    if instruction_markdown.contains(EXO_JJ_WORKSPACE_GUIDANCE) {
        return instruction_markdown.to_string();
    }

    let normalized = instruction_markdown.replace("\r\n", "\n");
    let mut lines: Vec<&str> = normalized.lines().collect();

    // Strip trailing blank lines and trailing Git branch/commit boilerplate lines outside code fences.
    let fence_count = lines
        .iter()
        .filter(|l| l.trim_start().starts_with("```"))
        .count();
    let balanced_fences = fence_count.is_multiple_of(2);

    if balanced_fences {
        loop {
            while lines.last().is_some_and(|l| l.trim().is_empty()) {
                lines.pop();
            }
            let Some(&tail) = lines.last() else {
                break;
            };
            if !tail.trim_start().starts_with("```")
                && is_trailing_git_branch_boilerplate_line(tail)
            {
                lines.pop();
                // Also drop a dangling `"Note:"` / `"Important:"` header if its single body line was stripped.
                if lines.last().is_some_and(|hdr| {
                    matches!(
                        hdr.trim().to_ascii_lowercase().as_str(),
                        "note:" | "important:" | "## git instructions" | "### git instructions"
                    )
                }) {
                    lines.pop();
                }
            } else {
                break;
            }
        }
    }

    let body = lines.join("\n");
    let trimmed = body.trim_end();
    if trimmed.is_empty() {
        format!("{EXO_JJ_WORKSPACE_GUIDANCE}\n")
    } else {
        format!("{trimmed}\n\n{EXO_JJ_WORKSPACE_GUIDANCE}\n")
    }
}
