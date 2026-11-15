//! Canonical Pretrain-LOTL user prompt envelopes, `<schema>` segment partitioning,
//! and `ObservationWireChunk` (`#[serde(transparent)]` around `LotlNormalizedWireChunk`).

#[path = "wire_sanitize.rs"]
mod wire_sanitize;
pub use self::wire_sanitize::{
    escape_json_angle_brackets_for_wire, sanitize_user_prompt_for_chatml,
};

use anyhow::Result;
use portia_core::relay::{BankResolutionPolicy, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, Mode, PenOwner,
    PrefillSegmentKind,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Maximum number of `Mode::Read` rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_OBSERVATION_ROWS: usize = 50;
/// Maximum number of `Mode::Probe` metadata rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_PROBE_ROWS: usize = 500;
/// Maximum Unicode scalar values (`char`s) emitted for any single string cell in `<tool_response>`.
pub const MAX_WIRE_CELL_CHARS: usize = 512;

/// Canonicalized `<tool_response>` observation wire chunk wrapping [`LotlNormalizedWireChunk`]
/// across PyTorch KV prefill, TUI context spans, JSONL traces, `beam_tree` replay, and RPC logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationWireChunk(LotlNormalizedWireChunk);

impl ObservationWireChunk {
    #[must_use]
    pub const fn from_normalized(chunk: LotlNormalizedWireChunk) -> Self {
        Self(chunk)
    }

    /// Wrap a JSON `<tool_response>` body in `<|im_start|>user\n<tool_response>\n...` with `<`/`>` escaped.
    #[must_use]
    pub fn from_tool_response_json(mode: Mode, obs_json: &str) -> Self {
        let safe_json = escape_json_angle_brackets_for_wire(obs_json);
        let raw = format!("<|im_start|>user\n<tool_response>\n{safe_json}\n</tool_response><|im_end|>\n");
        Self(LotlNormalizedWireChunk::normalize(&raw, Some(mode)))
    }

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
    fn deref(&self) -> &str { self.0.as_str() }
}

impl AsRef<str> for ObservationWireChunk {
    fn as_ref(&self) -> &str { self.0.as_str() }
}

impl std::fmt::Display for ObservationWireChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.0.as_str()) }
}

impl From<ObservationWireChunk> for LotlNormalizedWireChunk {
    fn from(chunk: ObservationWireChunk) -> Self { chunk.0 }
}

impl From<ObservationWireChunk> for String {
    fn from(chunk: ObservationWireChunk) -> Self { chunk.0.into_inner() }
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

/// Format a user prompt into `<|im_start|>user\n{user_prompt}<|im_end|>\n` (neutralizing ChatML injections).
#[must_use]
pub fn format_lotl_user_prompt_envelope(user_prompt: &str) -> String {
    let safe_prompt = sanitize_user_prompt_for_chatml(user_prompt);
    format!("<|im_start|>user\n{safe_prompt}<|im_end|>\n")
}

/// Build the initial Pretrain-LOTL ChatML prompt for any domain environment.
pub fn build_lotl_initial_prompt<E: ?Sized>(_env: &E, user_prompt: &str) -> Result<String> {
    Ok(format_lotl_user_prompt_envelope(user_prompt))
}

/// Build a follow-up ChatML user prompt for stateful multi-prompt REPL, TUI, or RPC sessions.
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

fn find_schema_close_outside_sql_quotes(ddl_and_rest: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(rel) = ddl_and_rest[from..].find("</schema>") {
        let pos = from + rel;
        if !portia_core::relay::sql_has_unclosed_quote(&ddl_and_rest[..pos]) {
            return Some(pos);
        }
        from = pos + "</schema>".len();
    }
    None
}

/// Partition `<|im_start|>user\n{user_prompt}<|im_end|>\n` into `Prefill:User` and optional
/// `Prefill:Schema` (`<schema>...</schema>`) prefill segments under `bank_policy`.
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
            let body_start = s_open + "<schema>".len();
            if let Some(s_close_rel) = find_schema_close_outside_sql_quotes(&envelope[body_start..]) {
                let raw_end = body_start + s_close_rel + "</schema>".len();
                let s_end = raw_end + usize::from(&envelope[raw_end..] == "\n<|im_end|>\n");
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

/// Planned calibration prefill chunk preserving exact `Click 0` runtime parity (`PrefillSegment`
/// for `<schema>`, `<user>`, `<tool_response>`, and 4-span replay banks for prior assistant turns).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationPrefillChunk {
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub kv_disposition: KvPrefillDisposition,
    pub chunk: LotlNormalizedWireChunk,
}

/// Segment a validated ChatML `prefix_wire` into `PrefillSegment` (`Schema`, `User`, `ToolObs`)
/// and canonical 4-span assistant chunks with `initial_disposition` on chunk 0 and
/// [`KvPrefillDisposition::AppendIntraTurnKv`] on all subsequent chunks.
#[must_use]
pub fn partition_calibration_prefix_wire(
    prefix_wire: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
) -> Vec<CalibrationPrefillChunk> {
    const OPEN_TAG: &str = "<|im_start|>";
    const CLOSE_TAG: &str = "<|im_end|>\n";
    let mut out = Vec::new();
    let mut cur_disp = initial_disposition;
    let mut rest = prefix_wire;
    while let Some(after_open) = rest.strip_prefix(OPEN_TAG) {
        let Some((role, after_role)) = after_open.split_once('\n') else {
            break;
        };
        let Some((inner, tail)) = after_role.split_once(CLOSE_TAG) else {
            break;
        };
        let full_len = OPEN_TAG.len() + role.len() + 1 + inner.len() + CLOSE_TAG.len();
        let full_block = &rest[..full_len];
        rest = tail;
        if role == "user" {
            if inner.starts_with("<tool_response>\n") {
                let req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
                out.push(CalibrationPrefillChunk {
                    resolved_bank: bank_policy.resolve(req),
                    pen: PenOwner::HarnessPen,
                    kv_disposition: cur_disp,
                    chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(full_block),
                });
                cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
            } else {
                for seg in partition_user_prompt_prefill_spans(inner, cur_disp, bank_policy) {
                    out.push(CalibrationPrefillChunk {
                        resolved_bank: seg.resolved_bank,
                        pen: PenOwner::HarnessPen,
                        kv_disposition: seg.kv_disposition,
                        chunk: seg.chunk,
                    });
                    cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
                }
            }
        } else if let Some(spans) = split_canonical_assistant_block(full_block, bank_policy) {
            for (resolved_bank, pen, slice) in spans {
                out.push(CalibrationPrefillChunk {
                    resolved_bank,
                    pen,
                    kv_disposition: cur_disp,
                    chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(slice),
                });
                cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
            }
        } else {
            out.push(CalibrationPrefillChunk {
                resolved_bank: bank_policy.resolve(CartridgeBank::Base),
                pen: PenOwner::HarnessPen,
                kv_disposition: cur_disp,
                chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(full_block),
            });
            cur_disp = KvPrefillDisposition::AppendIntraTurnKv;
        }
    }
    out
}

fn split_canonical_assistant_block<'a>(
    full_block: &'a str,
    bank_policy: &BankResolutionPolicy,
) -> Option<[(CartridgeBank, PenOwner, &'a str); 4]> {
    let after_open = full_block.strip_prefix(TURN_OPEN_PREFILL)?;
    let bracket_rel = after_open.find("]\nPlan:")?;
    let mode_label = after_open[..bracket_rel].trim();
    let mode = Mode::ALL.into_iter().find(|m| m.as_str() == mode_label)?;
    let p1 = TURN_OPEN_PREFILL.len() + bracket_rel + 1;
    let think_rel = full_block[p1..].find("\n</think>\n")?;
    let p2 = p1 + think_rel + 1;
    let close_suffix = format!("{}{TURN_CLOSE_SUFFIX}", mode.route_tag().close_tag());
    if !full_block.ends_with(&close_suffix) || full_block.len() <= p2 + close_suffix.len() {
        return None;
    }
    let p3 = full_block.len() - close_suffix.len();
    Some([
        (bank_policy.resolve(CartridgeBank::OrientTrunk), PenOwner::HarnessPen, &full_block[..p1]),
        (bank_policy.resolve(CartridgeBank::ModePlan(mode)), PenOwner::PayloadPen, &full_block[p1..p2]),
        (bank_policy.resolve(CartridgeBank::ModePayload(mode)), PenOwner::PayloadPen, &full_block[p2..p3]),
        (bank_policy.resolve(CartridgeBank::Base), PenOwner::HarnessPen, &full_block[p3..]),
    ])
}
