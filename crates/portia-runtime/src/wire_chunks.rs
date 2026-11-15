//! Canonical Pretrain-LOTL user prompt envelopes, `<schema>` segment partitioning,
//! and `ObservationWireChunk` (`#[serde(transparent)]` around `LotlNormalizedWireChunk`).

use anyhow::Result;
use portia_core::relay::BankResolutionPolicy;
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, Mode, PrefillSegmentKind,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Maximum number of `Mode::Read` rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_OBSERVATION_ROWS: usize = 50;
/// Maximum number of `Mode::Probe` metadata rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_PROBE_ROWS: usize = 500;
/// Maximum Unicode scalar values (`char`s) emitted for any single string cell in `<tool_response>`.
pub const MAX_WIRE_CELL_CHARS: usize = 512;

/// Canonicalized `<tool_response>` observation wire chunk wrapping [`LotlNormalizedWireChunk`].
///
/// Ensures PyTorch KV prefill, TUI context spans, JSONL trace logs, `beam_tree` replay, and MCP
/// forensics all share one normalized string (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationWireChunk(LotlNormalizedWireChunk);

impl ObservationWireChunk {
    /// Wrap an already-normalized [`LotlNormalizedWireChunk`].
    #[must_use]
    pub const fn from_normalized(chunk: LotlNormalizedWireChunk) -> Self {
        Self(chunk)
    }

    /// Wrap a JSON `<tool_response>` body in the canonical `<|im_start|>user\n<tool_response>\n...`
    /// envelope and normalize under `mode`.
    #[must_use]
    pub fn from_tool_response_json(mode: Mode, obs_json: &str) -> Self {
        let raw =
            format!("<|im_start|>user\n<tool_response>\n{obs_json}\n</tool_response><|im_end|>\n");
        Self(LotlNormalizedWireChunk::normalize(&raw, Some(mode)))
    }

    /// Normalize a raw `<tool_response>` wire string under `mode`.
    #[must_use]
    pub fn normalize(raw_wire: &str, mode: Mode) -> Self {
        Self(LotlNormalizedWireChunk::normalize(raw_wire, Some(mode)))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[must_use]
    pub const fn as_lotl(&self) -> &LotlNormalizedWireChunk {
        &self.0
    }

    #[must_use]
    pub fn into_lotl(self) -> LotlNormalizedWireChunk {
        self.0
    }

    #[must_use]
    pub fn into_string(self) -> String {
        self.0.into_inner()
    }
}

impl std::ops::Deref for ObservationWireChunk {
    type Target = str;

    fn deref(&self) -> &str {
        self.0.as_str()
    }
}

impl AsRef<str> for ObservationWireChunk {
    fn as_ref(&self) -> &str {
        self.0.as_str()
    }
}

impl std::fmt::Display for ObservationWireChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.as_str())
    }
}

impl From<ObservationWireChunk> for LotlNormalizedWireChunk {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0
    }
}

impl From<ObservationWireChunk> for String {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0.into_inner()
    }
}

/// Truncate oversized string cells cleanly on an exact UTF-8 `char` boundary.
#[must_use]
pub fn truncate_wire_cell_value(val: &serde_json::Value) -> serde_json::Value {
    let serde_json::Value::String(s) = val else {
        return val.clone();
    };
    if s.len() <= MAX_WIRE_CELL_CHARS {
        return val.clone();
    }
    let mut chars = s.char_indices();
    let Some((byte_cut, _)) = chars.nth(MAX_WIRE_CELL_CHARS) else {
        return val.clone();
    };
    let total_chars = MAX_WIRE_CELL_CHARS + 1 + chars.count();
    serde_json::Value::String(format!(
        "{}… [truncated, total {total_chars} chars]",
        &s[..byte_cut]
    ))
}

/// Allocate collision-free JSON object keys across `cols` (`["x", "x#3", "x"]` -> `["x", "x#3", "x#4"]`).
#[must_use]
pub fn allocate_unique_json_column_keys(cols: &[String]) -> Vec<String> {
    let literal_set: BTreeSet<&str> = cols.iter().map(String::as_str).collect();
    let mut used: BTreeSet<String> = BTreeSet::new();
    cols.iter()
        .enumerate()
        .map(|(idx, col)| {
            if used.insert(col.clone()) {
                col.clone()
            } else {
                let mut suffix = idx + 1;
                loop {
                    let cand = format!("{col}#{suffix}");
                    if !literal_set.contains(cand.as_str()) && used.insert(cand.clone()) {
                        break cand;
                    }
                    suffix += 1;
                }
            }
        })
        .collect()
}

/// Format a user prompt into the canonical Pretrain-LOTL ChatML envelope
/// (`<|im_start|>user\n{user_prompt}<|im_end|>\n`), with zero `<|im_start|>system` turn,
/// zero upfront schema/AST dump, and zero English behavioral rules.
#[must_use]
pub fn format_lotl_user_prompt_envelope(user_prompt: &str) -> String {
    format!("<|im_start|>user\n{user_prompt}<|im_end|>\n")
}

/// Build the initial Pretrain-LOTL ChatML prompt (`<|im_start|>user\n{user_prompt}<|im_end|>\n`)
/// for any domain environment.
pub fn build_lotl_initial_prompt<E: ?Sized>(_env: &E, user_prompt: &str) -> Result<String> {
    Ok(format_lotl_user_prompt_envelope(user_prompt))
}

/// Build a follow-up ChatML user prompt (`<|im_start|>user\n{user_prompt}<|im_end|>\n`)
/// for subsequent turns in a stateful multi-prompt REPL, TUI, or MCP session.
pub fn build_lotl_followup_prompt<E: ?Sized>(_env: &E, user_prompt: &str) -> Result<String> {
    Ok(format_lotl_user_prompt_envelope(user_prompt))
}

/// Planned `HarnessPen` user-prompt prefill span (`Prefill:User` vs `Prefill:Schema`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedPrefillSpan {
    pub segment: PrefillSegmentKind,
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub kv_disposition: KvPrefillDisposition,
    pub text: String,
    pub chunk: LotlNormalizedWireChunk,
}

/// Partition `<|im_start|>user\n{user_prompt}<|im_end|>\n` into `Prefill:User` and optional
/// `Prefill:Schema` (`<schema>...</schema>`) prefill segments under `bank_policy`.
///
/// When `Prefill:Schema` resolves to itself (manifest-mounted or `AllRequestedMounted`), splits
/// `<schema>...</schema>` into its own `Prefill:Schema` span; otherwise emits a single `Prefill:User`
/// span so unpatched/non-ASID runs issue one prefill RPC.
#[must_use]
pub fn partition_user_prompt_prefill_spans(
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
) -> Vec<PlannedPrefillSpan> {
    let envelope = format_lotl_user_prompt_envelope(user_prompt);
    let schema_req = CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema);
    let user_req = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
    let schema_res = bank_policy.resolve(schema_req);
    let user_res = bank_policy.resolve(user_req);

    if schema_res == schema_req {
        if let Some(s_open) = envelope.find("<schema>") {
            if let Some(s_close_rel) = envelope[s_open..].find("</schema>") {
                let s_end = s_open + s_close_rel + "</schema>".len();
                let mut cur_disp = initial_disposition;
                let mut out = Vec::with_capacity(3);
                for (seg, req_bank, res_bank, slice) in [
                    (
                        PrefillSegmentKind::User,
                        user_req,
                        user_res,
                        &envelope[..s_open],
                    ),
                    (
                        PrefillSegmentKind::Schema,
                        schema_req,
                        schema_res,
                        &envelope[s_open..s_end],
                    ),
                    (
                        PrefillSegmentKind::User,
                        user_req,
                        user_res,
                        &envelope[s_end..],
                    ),
                ] {
                    if !slice.is_empty() {
                        out.push(PlannedPrefillSpan {
                            segment: seg,
                            requested_bank: req_bank,
                            resolved_bank: res_bank,
                            kv_disposition: cur_disp,
                            text: slice.to_string(),
                            chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(slice),
                        });
                        cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
                    }
                }
                return out;
            }
        }
    }

    vec![PlannedPrefillSpan {
        segment: PrefillSegmentKind::User,
        requested_bank: user_req,
        resolved_bank: user_res,
        kv_disposition: initial_disposition,
        chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(&envelope),
        text: envelope,
    }]
}
