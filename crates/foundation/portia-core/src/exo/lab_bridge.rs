//! Unified `DuckDB (Parquet) ⋈ Mmap .safetensors` bundle path couplers (`D1`), `ExoAnchorKind`
//! decision-cursor taxonomy (`D5`), and Two-Ticket Lab <-> Worker execution manifests (`D2`:
//! `CaptureSpecManifest`, `PatchEvalSpecManifest`, `HippocraticPreflightReport`).

use super::TmlReasoningEffort;
use crate::coords::{AnchorParent, VisitStepIndex};
use crate::{CoreProtocolError, ExoRoleStance};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

/// Known hyphenated OSS repository prefixes inside `DeepSWE v1.1` (`Spec 02 §1`), shared across
/// `portia-lab` partitioners and `portia-compiler` leave-repo-out conformal cross-validation so
/// `"bandit-incremental-cache-control"` and `"bandit-interprocedural-taint-checks"` never split into
/// distinct repository folds.
pub const DEEPSWE_MULTI_SEGMENT_REPO_PREFIXES: [&str; 17] = [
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

/// Validated canonical upstream repository group slug (e.g. `"bandit"`, `"happy-dom"`, `"pydata/xarray"`)
/// preserved from `DeepSWE` manifests through `anchors.parquet` into leave-repo-out CV.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RepoSlug(String);

impl RepoSlug {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, CoreProtocolError> {
        let norm = raw.as_ref().trim().to_ascii_lowercase();
        if norm.is_empty()
            || norm.len() > 160
            || !norm
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/'))
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid RepoSlug {:?}",
                raw.as_ref()
            )));
        }
        Ok(Self(norm))
    }

    /// Derive a canonical group slug from an explicit manifest `repo` (`"PyCQA/bandit"` -> `"bandit"`)
    /// when non-empty, or infer deterministically from SWE-bench `"__"` / `DeepSWE` hyphenated `task_id`s.
    #[must_use]
    pub fn from_manifest_or_task_id(manifest_repo: Option<&str>, task_id: &str) -> Self {
        if let Some(repo) = manifest_repo.map(str::trim).filter(|s| !s.is_empty()) {
            let tail = repo.rsplit('/').next().unwrap_or(repo).trim();
            if let Ok(slug) = Self::try_new(tail) {
                return slug;
            }
        }
        Self::infer_from_task_id(task_id)
    }

    /// Unified SWE-bench (`"org__repo-123"`) + `DeepSWE v1.1` (`"happy-dom-..."`, `"bandit-..."`)
    /// repository group extractor.
    #[must_use]
    pub fn infer_from_task_id(task_id: &str) -> Self {
        let trimmed = task_id.trim().to_ascii_lowercase();
        let base = trimmed
            .split_once('#')
            .map_or(trimmed.as_str(), |(b, _)| b)
            .split_once(':')
            .map_or(trimmed.as_str(), |(b, _)| b);
        if let Some((org, rest)) = base.split_once("__") {
            let repo_part = rest.rsplit_once('-').map_or(rest, |(r, _)| r);
            let candidate = format!("{org}/{repo_part}");
            if let Ok(slug) = Self::try_new(&candidate) {
                return slug;
            }
        }
        for prefix in DEEPSWE_MULTI_SEGMENT_REPO_PREFIXES {
            if base == prefix
                || base
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('-'))
            {
                return Self(prefix.to_string());
            }
        }
        let fallback = match base.split_once('-') {
            Some((head, _)) if !head.is_empty() => head,
            _ => {
                if base.is_empty() {
                    "unknown"
                } else {
                    base
                }
            }
        };
        Self::try_new(fallback).unwrap_or_else(|_| Self("unknown".to_string()))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for RepoSlug {
    type Error = CoreProtocolError;
    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<RepoSlug> for String {
    #[inline]
    fn from(s: RepoSlug) -> Self {
        s.0
    }
}

impl fmt::Display for RepoSlug {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Explicit trajectory lineage role in `anchors.parquet` (`"primary" | "cf_baseline" | "cf_sibling:<idx>"`),
/// preventing `flight deflate` counterfactual siblings from collapsing into one `(run_id, arm, task_id)`
/// chain or having their `h0_pass` overwritten by `flight stop --verify`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrajectoryRole {
    #[default]
    PrimaryEpisode,
    CounterfactualBaseline,
    CounterfactualSibling {
        sibling_idx: u32,
    },
}

impl TrajectoryRole {
    #[inline]
    #[must_use]
    pub const fn is_primary_episode(self) -> bool {
        matches!(self, Self::PrimaryEpisode)
    }

    #[must_use]
    pub fn to_wire_string(self) -> String {
        match self {
            Self::PrimaryEpisode => "primary".to_string(),
            Self::CounterfactualBaseline => "cf_baseline".to_string(),
            Self::CounterfactualSibling { sibling_idx } => format!("cf_sibling:{sibling_idx}"),
        }
    }
}

impl std::str::FromStr for TrajectoryRole {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "primary" | "primary_episode" => Ok(Self::PrimaryEpisode),
            "cf_baseline" | "counterfactual_baseline" => Ok(Self::CounterfactualBaseline),
            other => {
                if let Some(rest) = other.strip_prefix("cf_sibling:") {
                    let idx = rest.parse::<u32>().map_err(|_| {
                        CoreProtocolError::BoundaryViolation(format!(
                            "invalid sibling_idx in TrajectoryRole {raw:?}"
                        ))
                    })?;
                    Ok(Self::CounterfactualSibling { sibling_idx: idx })
                } else {
                    Err(CoreProtocolError::BoundaryViolation(format!(
                        "invalid TrajectoryRole {raw:?}; expected primary, cf_baseline, or cf_sibling:<u32>"
                    )))
                }
            }
        }
    }
}

impl fmt::Display for TrajectoryRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_wire_string())
    }
}

impl Serialize for TrajectoryRole {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_wire_string())
    }
}

impl<'de> Deserialize<'de> for TrajectoryRole {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse::<Self>().map_err(serde::de::Error::custom)
    }
}

/// Complete episode/sibling identity key grouping `D1` anchors without collapsing counterfactual branches.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EpisodeLineageKey {
    pub run_id: String,
    pub arm: D1ExperimentArm,
    pub task_id: String,
    pub parent_anchor: AnchorParent,
    pub role: TrajectoryRole,
}

/// Decision-anchor taxonomy recorded in `anchors.parquet` and indexed into `states.safetensors` (`D1`, `D5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoAnchorKind {
    TurnOpenThink,
    CotMidRealization,
    CotEndHandoff,
    CodeFenceHinge,
    CommandHead,
    SubcommandHead,
    #[serde(alias = "post_probe_turn")]
    PostProbeDigest,
}

impl ExoAnchorKind {
    pub const ALL: [Self; 7] = [
        Self::TurnOpenThink,
        Self::CotMidRealization,
        Self::CotEndHandoff,
        Self::CodeFenceHinge,
        Self::CommandHead,
        Self::SubcommandHead,
        Self::PostProbeDigest,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnOpenThink => "turn_open_think",
            Self::CotMidRealization => "cot_mid_realization",
            Self::CotEndHandoff => "cot_end_handoff",
            Self::CodeFenceHinge => "code_fence_hinge",
            Self::CommandHead => "command_head",
            Self::SubcommandHead => "subcommand_head",
            Self::PostProbeDigest => "post_probe_digest",
        }
    }
}

impl fmt::Display for ExoAnchorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ExoAnchorKind {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "turn_open_think" => Ok(Self::TurnOpenThink),
            "cot_mid_realization" => Ok(Self::CotMidRealization),
            "cot_end_handoff" => Ok(Self::CotEndHandoff),
            "code_fence_hinge" => Ok(Self::CodeFenceHinge),
            "command_head" => Ok(Self::CommandHead),
            "subcommand_head" => Ok(Self::SubcommandHead),
            "post_probe_digest" | "post_probe_turn" => Ok(Self::PostProbeDigest),
            _ => Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid ExoAnchorKind {raw:?}"
            ))),
        }
    }
}

/// Closed-universe experiment arm recorded in `anchors.parquet` (`"stock" | "sham" | "patch" | "exomonad"`),
/// failing closed on unrecognized strings instead of silently coercing to `"stock"` or `"patch"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum D1ExperimentArm {
    #[default]
    Stock,
    Sham,
    Patch,
    #[serde(rename = "exomonad", alias = "exo_monad")]
    ExoMonad,
}

impl D1ExperimentArm {
    pub const ALL: [Self; 4] = [Self::Stock, Self::Sham, Self::Patch, Self::ExoMonad];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Sham => "sham",
            Self::Patch => "patch",
            Self::ExoMonad => "exomonad",
        }
    }
}

impl std::str::FromStr for D1ExperimentArm {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stock" => Ok(Self::Stock),
            "sham" => Ok(Self::Sham),
            "patch" => Ok(Self::Patch),
            "exomonad" | "exo_monad" => Ok(Self::ExoMonad),
            _ => Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid D1ExperimentArm {raw:?}; expected stock, sham, patch, or exomonad"
            ))),
        }
    }
}

impl fmt::Display for D1ExperimentArm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete `10`-variant `D1` bundle & Phenomenon Vault anchor taxonomy, encoding the exact
/// `7 ⊂ 10` domain subtype relationship (`Hinge(ExoAnchorKind)` vs. `OpcodeCursor`, `KDivPreCursor`, & `KDiv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum D1AnchorKind {
    Hinge(ExoAnchorKind),
    OpcodeCursor,
    KDivPreCursor,
    KDiv,
}

impl D1AnchorKind {
    pub const ALL: [Self; 10] = [
        Self::Hinge(ExoAnchorKind::TurnOpenThink),
        Self::Hinge(ExoAnchorKind::CotMidRealization),
        Self::Hinge(ExoAnchorKind::CotEndHandoff),
        Self::Hinge(ExoAnchorKind::CodeFenceHinge),
        Self::Hinge(ExoAnchorKind::CommandHead),
        Self::Hinge(ExoAnchorKind::SubcommandHead),
        Self::Hinge(ExoAnchorKind::PostProbeDigest),
        Self::OpcodeCursor,
        Self::KDivPreCursor,
        Self::KDiv,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hinge(h) => h.as_str(),
            Self::OpcodeCursor => "opcode_cursor",
            Self::KDivPreCursor => "k_div_pre_cursor",
            Self::KDiv => "k_div",
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_hinge(self) -> Option<ExoAnchorKind> {
        match self {
            Self::Hinge(h) => Some(h),
            Self::OpcodeCursor | Self::KDivPreCursor | Self::KDiv => None,
        }
    }
}

impl From<ExoAnchorKind> for D1AnchorKind {
    #[inline]
    fn from(h: ExoAnchorKind) -> Self {
        Self::Hinge(h)
    }
}

impl std::str::FromStr for D1AnchorKind {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "turn_open_think" => Ok(Self::Hinge(ExoAnchorKind::TurnOpenThink)),
            "cot_mid_realization" => Ok(Self::Hinge(ExoAnchorKind::CotMidRealization)),
            "cot_end_handoff" => Ok(Self::Hinge(ExoAnchorKind::CotEndHandoff)),
            "code_fence_hinge" => Ok(Self::Hinge(ExoAnchorKind::CodeFenceHinge)),
            "command_head" => Ok(Self::Hinge(ExoAnchorKind::CommandHead)),
            "subcommand_head" => Ok(Self::Hinge(ExoAnchorKind::SubcommandHead)),
            "post_probe_digest" | "post_probe_turn" => {
                Ok(Self::Hinge(ExoAnchorKind::PostProbeDigest))
            }
            "opcode_cursor" => Ok(Self::OpcodeCursor),
            "k_div_pre_cursor" => Ok(Self::KDivPreCursor),
            "k_div" => Ok(Self::KDiv),
            _ => Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid D1AnchorKind {raw:?}"
            ))),
        }
    }
}

impl fmt::Display for D1AnchorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for D1AnchorKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for D1AnchorKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<Self>().map_err(serde::de::Error::custom)
    }
}

/// Closed logit-margin evaluation domain recorded in `anchors.parquet` (`route_score_domain`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RouteScoreDomain {
    Exo13,
    Exo13AndText,
    OrdinaryVocab,
    FullVocab,
    PostSigmoid128,
    ExplicitTokens(Vec<crate::coords::TokenId>),
}

impl RouteScoreDomain {
    #[must_use]
    pub fn to_wire_string(&self) -> String {
        match self {
            Self::Exo13 => "exo_13".to_string(),
            Self::Exo13AndText => "exo_13_and_text".to_string(),
            Self::OrdinaryVocab => "ordinary_vocab".to_string(),
            Self::FullVocab => "full_vocab".to_string(),
            Self::PostSigmoid128 => "post_sigmoid_128".to_string(),
            Self::ExplicitTokens(toks) => {
                let csv: Vec<String> = toks.iter().map(|t| t.get().to_string()).collect();
                format!("tokens:{}", csv.join(","))
            }
        }
    }
}

impl std::str::FromStr for RouteScoreDomain {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "exo_13" | "exo_isa_13" | "exo_channels" | "exo13" => Ok(Self::Exo13),
            "exo_13_and_text" | "model_open" | "exo13_and_text" => Ok(Self::Exo13AndText),
            "ordinary_vocab" | "natural_vocab" => Ok(Self::OrdinaryVocab),
            "full_vocab" => Ok(Self::FullVocab),
            "post_sigmoid_128" | "post_sigmoid128" => Ok(Self::PostSigmoid128),
            other => {
                if let Some(rest) = other.strip_prefix("tokens:") {
                    let mut out = Vec::new();
                    for part in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let id = part.parse::<u32>().map_err(|_| {
                            CoreProtocolError::BoundaryViolation(format!(
                                "invalid token ID {part:?} in RouteScoreDomain {raw:?}"
                            ))
                        })?;
                        out.push(crate::coords::TokenId::new(id));
                    }
                    if out.is_empty() {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "empty ExplicitTokens list in RouteScoreDomain {raw:?}"
                        )));
                    }
                    Ok(Self::ExplicitTokens(out))
                } else {
                    Err(CoreProtocolError::BoundaryViolation(format!(
                        "invalid RouteScoreDomain {raw:?}"
                    )))
                }
            }
        }
    }
}

impl fmt::Display for RouteScoreDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_wire_string())
    }
}

#[derive(Serialize)]
struct ExplicitTokenIdsWire<'a> {
    token_ids: &'a [crate::coords::TokenId],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawRouteScoreDomainWire {
    NamedOrTokensCsv(String),
    TokenIdsObj {
        token_ids: Vec<crate::coords::TokenId>,
    },
    LegacyExplicitObj {
        explicit_tokens: Vec<crate::coords::TokenId>,
    },
    DirectSeq(Vec<crate::coords::TokenId>),
}

impl Serialize for RouteScoreDomain {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Exo13
            | Self::Exo13AndText
            | Self::OrdinaryVocab
            | Self::FullVocab
            | Self::PostSigmoid128 => serializer.serialize_str(&self.to_wire_string()),
            Self::ExplicitTokens(toks) => {
                ExplicitTokenIdsWire { token_ids: toks }.serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for RouteScoreDomain {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let validate_non_empty =
            |toks: Vec<crate::coords::TokenId>| -> Result<Self, D::Error> {
                if toks.is_empty() {
                    return Err(serde::de::Error::custom(
                        "RouteScoreDomain::ExplicitTokens requires at least one token ID",
                    ));
                }
                Ok(Self::ExplicitTokens(toks))
            };
        match RawRouteScoreDomainWire::deserialize(deserializer)? {
            RawRouteScoreDomainWire::NamedOrTokensCsv(raw) => {
                raw.parse::<Self>().map_err(serde::de::Error::custom)
            }
            RawRouteScoreDomainWire::TokenIdsObj { token_ids } => validate_non_empty(token_ids),
            RawRouteScoreDomainWire::LegacyExplicitObj { explicit_tokens } => {
                validate_non_empty(explicit_tokens)
            }
            RawRouteScoreDomainWire::DirectSeq(toks) => validate_non_empty(toks),
        }
    }
}

/// Subprocess exit-code state for an anchor row (`1:1` bijection with nullable `exit_code: Int32`
/// in `anchors.parquet` — `Edit`/`Read`/`Rg` rows carry [`Self::NotSubprocess`] without fabricating `0`!).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessExitState {
    #[default]
    NotSubprocess,
    Exited(i32),
}

impl ProcessExitState {
    #[inline]
    #[must_use]
    pub const fn from_optional_i32(raw: Option<i32>) -> Self {
        match raw {
            None => Self::NotSubprocess,
            Some(code) => Self::Exited(code),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_optional_i32(self) -> Option<i32> {
        match self {
            Self::NotSubprocess => None,
            Self::Exited(code) => Some(code),
        }
    }
}

/// Working-tree tracked mutation state for an anchor row (`1:1` bijection with nullable
/// `mutated: Boolean` in `anchors.parquet`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceMutationState {
    #[default]
    Unknown,
    Unchanged,
    Mutated,
}

impl WorkspaceMutationState {
    #[inline]
    #[must_use]
    pub const fn from_optional_bool(raw: Option<bool>) -> Self {
        match raw {
            None => Self::Unknown,
            Some(false) => Self::Unchanged,
            Some(true) => Self::Mutated,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_optional_bool(self) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Unchanged => Some(false),
            Self::Mutated => Some(true),
        }
    }
}

/// Episode-level `H = 0` verification outcome backfilled onto `anchors.parquet` (`1:1` bijection
/// with nullable `h0_pass: Boolean` in `anchors.parquet`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeH0Verdict {
    #[default]
    Pending,
    Passed,
    Failed,
}

impl EpisodeH0Verdict {
    #[inline]
    #[must_use]
    pub const fn from_optional_bool(raw: Option<bool>) -> Self {
        match raw {
            None => Self::Pending,
            Some(true) => Self::Passed,
            Some(false) => Self::Failed,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_optional_bool(self) -> Option<bool> {
        match self {
            Self::Pending => None,
            Self::Passed => Some(true),
            Self::Failed => Some(false),
        }
    }
}

/// Cohesive execution & verification summary for an anchor row (eliminating independent
/// `(exit_code: Option<i32>, mutated: Option<bool>, h0_pass: Option<bool>)` combinations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AnchorExecVerdict {
    #[default]
    NotExecuted,
    Executed {
        exit_code: i32,
        mutated: bool,
        h0_pass: Option<bool>,
    },
}

/// Canonical filesystem layout of an immutable `Parquet ⋈ states.safetensors` run/capture bundle
/// coupled strictly by flat `anchor_id: i64` row indices (`0` `2,304`-D float vectors in Parquet/JSONL).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParquetSafetensorsBundlePaths {
    pub bundle_dir: PathBuf,
    pub anchors_parquet: PathBuf,
    pub expert_fires_parquet: PathBuf,
    pub attn_spans_parquet: PathBuf,
    pub states_safetensors: PathBuf,
}

impl ParquetSafetensorsBundlePaths {
    pub const ANCHORS_FILENAME: &'static str = "anchors.parquet";
    pub const EXPERT_FIRES_FILENAME: &'static str = "expert_fires.parquet";
    pub const ATTN_SPANS_FILENAME: &'static str = "attn_spans.parquet";
    pub const STATES_FILENAME: &'static str = "states.safetensors";

    #[must_use]
    pub fn from_bundle_dir(bundle_dir: impl Into<PathBuf>) -> Self {
        let dir = bundle_dir.into();
        Self {
            anchors_parquet: dir.join(Self::ANCHORS_FILENAME),
            expert_fires_parquet: dir.join(Self::EXPERT_FIRES_FILENAME),
            attn_spans_parquet: dir.join(Self::ATTN_SPANS_FILENAME),
            states_safetensors: dir.join(Self::STATES_FILENAME),
            bundle_dir: dir,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNamedTokenSpan {
    span_kind: String,
    start_token: usize,
    end_token: usize,
}

/// Named `[start_token, end_token)` BPE token span (`goal_clause_0`, `self_prev_edits`,
/// `live_traceback`, etc.) pre-summed into `attn_spans.parquet` at Global hubs (`L5, L11, L17, L23`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawNamedTokenSpan")]
pub struct NamedTokenSpan {
    pub span_kind: String,
    pub start_token: usize,
    pub end_token: usize,
}

impl NamedTokenSpan {
    /// Construct a validated `[start_token, end_token)` span enforcing `start_token <= end_token`.
    pub fn try_new(
        span_kind: impl Into<String>,
        start_token: usize,
        end_token: usize,
    ) -> Result<Self, CoreProtocolError> {
        let span = Self {
            span_kind: span_kind.into(),
            start_token,
            end_token,
        };
        span.validate()?;
        Ok(span)
    }

    /// Validate that `start_token <= end_token`.
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.start_token > self.end_token {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "NamedTokenSpan {:?} has start_token ({}) > end_token ({})",
                self.span_kind, self.start_token, self.end_token
            )));
        }
        Ok(())
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.end_token.saturating_sub(self.start_token)
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start_token >= self.end_token
    }
}

impl TryFrom<RawNamedTokenSpan> for NamedTokenSpan {
    type Error = CoreProtocolError;

    fn try_from(raw: RawNamedTokenSpan) -> Result<Self, Self::Error> {
        Self::try_new(raw.span_kind, raw.start_token, raw.end_token)
    }
}

/// Single prompt/trajectory harvest item inside [`CaptureSpecManifest`] (`Ticket 1: CaptureSpec`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureSpecItem {
    pub item_id: String,
    #[serde(default)]
    pub habitat: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_wire: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub named_token_spans: Vec<NamedTokenSpan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_token_offsets: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_max_tokens: Option<usize>,
    pub effort: TmlReasoningEffort,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<super::ExoSamplingParams>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_item_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_stance: Option<ExoRoleStance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_seq: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h0_pass: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_preview: Option<String>,
}

/// Ticket-1 declarative `0`-hook anchor capture manifest (`CaptureSpec`, `D2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureSpecManifest {
    pub items: Vec<CaptureSpecItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_kinds: Vec<ExoAnchorKind>,
    pub out_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub site_steps: Vec<VisitStepIndex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// Weight overlay / cartridge source mounted for one arm of [`PatchEvalSpecManifest`] (`D2`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PatchEvalArmWeights {
    /// Unmodified base checkpoint weights (`"stock"` control arm, `0` runtime forward hooks).
    #[default]
    UnpatchedStock,
    /// Stock-format `.safetensors` parameter or delta overlay shard applied directly onto
    /// in-memory weights and restored bit-exact after the arm completes (`"sham"` / `"patch"`, `0` hooks).
    SafetensorsOverlay {
        safetensors_path: PathBuf,
        #[serde(default)]
        is_delta: bool,
    },
    /// Dynamic `WireSiteCartridgeManifestJson` mounted for `Exo` multi-bank arms.
    CartridgeManifest {
        manifest_path: PathBuf,
    },
}

/// Per-arm configuration in [`PatchEvalSpecManifest`] (`"stock"`, `"sham"`, `"patch"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchEvalArmSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_profile: Option<super::ExoWireProfile>,
    #[serde(default)]
    pub weights: PatchEvalArmWeights,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Single rollout prompt evaluated under [`PatchEvalTargetSpec::Prompts`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchEvalPromptItem {
    pub item_id: String,
    #[serde(default)]
    pub habitat: String,
    pub prompt_wire: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<usize>,
    pub effort: TmlReasoningEffort,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<super::ExoSamplingParams>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_substring: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_any_substrings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbidden_substring: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub named_token_spans: Vec<NamedTokenSpan>,
}

/// Workload target specification shared across all arms of [`PatchEvalSpecManifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PatchEvalTargetSpec {
    /// Standalone rollout prompts (`0`-container fast eval / Hippocratic habitat checks).
    Prompts {
        prompts: Vec<PatchEvalPromptItem>,
    },
    /// Containerized `DeepSWE` / `gym` task subset (`Canary-5`, `Dev-30`, etc.).
    GymTasks {
        task_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_turns: Option<usize>,
    },
}

impl Default for PatchEvalTargetSpec {
    fn default() -> Self {
        Self::Prompts {
            prompts: Vec::new(),
        }
    }
}

/// Ticket-2 declarative stock-vs-sham-vs-patch evaluation manifest (`PatchEvalSpec`, `D2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchEvalSpecManifest {
    pub arms: BTreeMap<String, PatchEvalArmSpec>,
    pub tasks_or_prompts: PatchEvalTargetSpec,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub site_steps: Vec<VisitStepIndex>,
}

/// Per-habitat entropy-weighted chain-rule KL and CoT truncation metrics in [`HippocraticPreflightReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HabitatKlResult {
    pub habitat: String,
    pub num_prompts: usize,
    pub num_tokens: usize,
    pub mean_weighted_kl_nats: f64,
    pub max_weighted_kl_nats: f64,
    #[serde(default)]
    pub cot_truncated_pct: f64,
    pub passed: bool,
}

/// `10`-habitat Hippocratic preflight report gating `.safetensors` patches (`D2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippocraticPreflightReport {
    pub habitats: Vec<HabitatKlResult>,
    pub max_weighted_kl_nats: f64,
    pub cot_truncated_pct: f64,
    pub deepswe_firewall_clean: bool,
    pub passed: bool,
}

/// Authenticated weights used for a live turn or a D1 capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StoredCaptureSource", into = "StoredCaptureSource")]
pub enum CaptureCartridgeSource {
    Stock,
    Mounted(MeasuredCartridgeFile),
}

/// A worker may attest a digest without exposing its local mount path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasuredCartridgeFile {
    path: Option<PathBuf>,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
struct StoredCaptureSource {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cartridge_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cartridge_sha256: Option<String>,
}

impl TryFrom<StoredCaptureSource> for CaptureCartridgeSource {
    type Error = CoreProtocolError;

    fn try_from(raw: StoredCaptureSource) -> Result<Self, Self::Error> {
        let digest = raw.cartridge_sha256.ok_or_else(||
            CoreProtocolError::BoundaryViolation("recorded cartridge source requires its digest".into()))?;
        Self::from_columns(raw.cartridge_path, Some(digest))
    }
}

impl From<CaptureCartridgeSource> for StoredCaptureSource {
    fn from(source: CaptureCartridgeSource) -> Self {
        match source {
            CaptureCartridgeSource::Stock => Self {
                cartridge_path: Some("none".into()), cartridge_sha256: Some("none".into()),
            },
            CaptureCartridgeSource::Mounted(file) => Self {
                cartridge_path: file.path, cartridge_sha256: Some(file.sha256),
            },
        }
    }
}

impl CaptureCartridgeSource {
    pub fn from_worker(path: Option<PathBuf>, digest: Option<String>, mounted: bool) -> Result<Self, CoreProtocolError> {
        let source = Self::from_columns(path, digest)?;
        if mounted != matches!(source, Self::Mounted(_)) {
            return Err(CoreProtocolError::BoundaryViolation("worker cartridge mount and recorded digest disagree".into()));
        }
        Ok(source)
    }

    fn from_columns(path: Option<PathBuf>, digest: Option<String>) -> Result<Self, CoreProtocolError> {
        let path = path.filter(|p| !p.as_os_str().is_empty() && p != std::path::Path::new("none"));
        match digest {
            None if path.is_none() => Ok(Self::Stock),
            Some(sha) if sha == "none" && path.is_none() => Ok(Self::Stock),
            Some(sha256) if sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) =>
                Ok(Self::Mounted(MeasuredCartridgeFile { path, sha256 })),
            _ => Err(CoreProtocolError::BoundaryViolation("invalid recorded cartridge path or SHA-256".into())),
        }
    }

    pub fn path(&self) -> Option<&std::path::Path> {
        match self {
            Self::Stock => None,
            Self::Mounted(file) => file.path.as_deref(),
        }
    }

    /// Wire representation used to compare a recorded source against an X-ray mount.
    pub fn digest_marker(&self) -> &str {
        match self {
            Self::Stock => "none",
            Self::Mounted(file) => &file.sha256,
        }
    }
}

/// Historical flights omit both source fields. Reject partially recorded sources.
pub mod optional_capture_source {
    use super::{CaptureCartridgeSource, StoredCaptureSource};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(value: &Option<CaptureCartridgeSource>, s: S) -> Result<S::Ok, S::Error> {
        let raw = value.clone().map(StoredCaptureSource::from).unwrap_or(StoredCaptureSource {
            cartridge_path: None, cartridge_sha256: None,
        });
        raw.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<CaptureCartridgeSource>, D::Error> {
        let raw = StoredCaptureSource::deserialize(d)?;
        if raw.cartridge_path.is_none() && raw.cartridge_sha256.is_none() {
            Ok(None)
        } else {
            CaptureCartridgeSource::try_from(raw).map(Some).map_err(serde::de::Error::custom)
        }
    }
}

/// Measured source weights, sampling settings, and causal turn origin of a captured D1 anchor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawCaptureProvenance")]
pub struct D1CaptureProvenance {
    pub effort_milli: TmlReasoningEffort,
    pub sampling: super::ExoSamplingParams,
    #[serde(default)]
    pub turn_origin: super::ExoTurnOrigin,
    #[serde(flatten)]
    pub cartridge: CaptureCartridgeSource,
}

#[derive(Deserialize)]
struct RawCaptureProvenance {
    effort_milli: TmlReasoningEffort,
    sampling: super::ExoSamplingParams,
    #[serde(default)]
    turn_origin: super::ExoTurnOrigin,
    #[serde(flatten)]
    cartridge: CaptureCartridgeSource,
}

impl TryFrom<RawCaptureProvenance> for D1CaptureProvenance {
    type Error = CoreProtocolError;

    fn try_from(raw: RawCaptureProvenance) -> Result<Self, Self::Error> {
        if !raw.sampling.temperature.is_finite() || raw.sampling.temperature < 0.0
            || !(0.0..=1.0).contains(&raw.sampling.min_p)
        {
            return Err(CoreProtocolError::BoundaryViolation("invalid D1 sampling settings".into()));
        }
        Ok(Self {
            effort_milli: raw.effort_milli,
            sampling: raw.sampling,
            turn_origin: raw.turn_origin,
            cartridge: raw.cartridge,
        })
    }
}

impl D1CaptureProvenance {
    pub fn new(
        effort_milli: TmlReasoningEffort, sampling: super::ExoSamplingParams, cartridge: CaptureCartridgeSource,
    ) -> Result<Self, CoreProtocolError> {
        RawCaptureProvenance {
            effort_milli,
            sampling,
            turn_origin: super::ExoTurnOrigin::Stock,
            cartridge,
        }
        .try_into()
    }

    #[must_use]
    pub const fn with_turn_origin(mut self, turn_origin: super::ExoTurnOrigin) -> Self {
        self.turn_origin = turn_origin;
        self
    }

    #[inline]
    #[must_use]
    pub const fn is_autonomous_coda(&self) -> bool {
        self.turn_origin.is_autonomous_coda()
    }
}
