//! Unified `DuckDB (Parquet) ⋈ Mmap .safetensors` bundle path couplers (`D1`), `ExoAnchorKind`
//! decision-cursor taxonomy (`D5`), and Two-Ticket Lab <-> Worker execution manifests (`D2`:
//! `CaptureSpecManifest`, `PatchEvalSpecManifest`, `HippocraticPreflightReport`).

use super::TmlReasoningEffort;
use crate::coords::VisitStepIndex;
use crate::{CoreProtocolError, ExoRoleStance};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

/// Decision-anchor taxonomy recorded in `anchors.parquet` and indexed into `states.safetensors` (`D1`, `D5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoAnchorKind {
    TurnOpenThink,
    CotMidRealization,
    CotEndHandoff,
    CodeFenceHinge,
    #[serde(alias = "post_probe_turn")]
    PostProbeDigest,
}

impl ExoAnchorKind {
    pub const ALL: [Self; 5] = [
        Self::TurnOpenThink,
        Self::CotMidRealization,
        Self::CotEndHandoff,
        Self::CodeFenceHinge,
        Self::PostProbeDigest,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnOpenThink => "turn_open_think",
            Self::CotMidRealization => "cot_mid_realization",
            Self::CotEndHandoff => "cot_end_handoff",
            Self::CodeFenceHinge => "code_fence_hinge",
            Self::PostProbeDigest => "post_probe_digest",
        }
    }
}

impl fmt::Display for ExoAnchorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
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
    #[serde(default)]
    pub effort: TmlReasoningEffort,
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
#[serde(tag = "kind", rename_all = "snake_case")]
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
pub struct PatchEvalArmSpec {
    #[serde(default)]
    pub weights: PatchEvalArmWeights,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Single rollout prompt evaluated under [`PatchEvalTargetSpec::Prompts`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchEvalPromptItem {
    pub item_id: String,
    #[serde(default)]
    pub habitat: String,
    pub prompt_wire: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<usize>,
    #[serde(default)]
    pub effort: TmlReasoningEffort,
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
#[serde(tag = "kind", rename_all = "snake_case")]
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
