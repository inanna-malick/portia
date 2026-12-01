//! BPE token-healing & Qwen3.5 boundary-crossing token table.
//!
//! Encodes the exact 248,320-token Qwen3.5 (0.8B / 4B / 27B) vocabulary constants at the
//! `[MODE:` commitment cursor, resolves space-prefixed (`" READ"`) vs bare (`"READ"`) mode
//! token emissions, and splits boundary-straddling tokens (such as merged `\n\n` = `271` at
//! the end of `Plan:`) cleanly without aborting the turn.

use crate::{CoreProtocolError, Mode};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, num::NonZeroU32, sync::Arc};

/// First row above all ordinary entries in an effective tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NaturalVocabCeiling(NonZeroU32);

impl NaturalVocabCeiling {
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Checkpoint row classification, including reserved holes below the natural ceiling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalVocabulary {
    effective_width: u32,
    ceiling: NaturalVocabCeiling,
    reserved: Arc<BTreeSet<u32>>,
}

impl NaturalVocabulary {
    pub fn from_effective_width(
        width: usize,
        reserved: BTreeSet<u32>,
    ) -> Result<Self, CoreProtocolError> {
        let width = u32::try_from(width).map_err(|_| {
            CoreProtocolError::BoundaryViolation(
                "effective vocabulary exceeds token ID width".into(),
            )
        })?;
        if reserved.last().is_some_and(|id| *id >= width) {
            return Err(CoreProtocolError::BoundaryViolation(
                "reserved ID outside the effective tokenizer".into(),
            ));
        }
        let ceiling = (0..width)
            .rev()
            .find(|id| !reserved.contains(id))
            .and_then(|last| NonZeroU32::new(last + 1))
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation("checkpoint has no natural vocabulary".into())
            })?;
        Ok(Self {
            effective_width: width,
            ceiling: NaturalVocabCeiling(ceiling),
            reserved: Arc::new(reserved),
        })
    }

    pub const fn effective_width(&self) -> usize {
        self.effective_width as usize
    }
    pub const fn ceiling(&self) -> NaturalVocabCeiling {
        self.ceiling
    }
    pub fn contains(&self, id: u32) -> bool {
        id < self.ceiling.get() && !self.reserved.contains(&id)
    }

    pub fn seal(&self, ids: Vec<u32>) -> Result<PlainBpeTokens, CoreProtocolError> {
        if let Some((index, id)) = ids.iter().enumerate().find(|(_, id)| !self.contains(**id)) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "plain encoding contains reserved or out-of-range ID {id} at index {index}"
            )));
        }
        Ok(PlainBpeTokens {
            ids,
            vocabulary: self.clone(),
        })
    }
}

/// Ordinary body IDs checked against the source checkpoint’s effective vocabulary.
/// Reading a body from an untrusted token stream requires a fresh vocabulary seal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlainBpeTokens {
    ids: Vec<u32>,
    vocabulary: NaturalVocabulary,
}

impl PlainBpeTokens {
    pub fn as_slice(&self) -> &[u32] {
        &self.ids
    }
    pub fn into_ids(self) -> Vec<u32> {
        self.ids
    }
    pub const fn vocabulary(&self) -> &NaturalVocabulary {
        &self.vocabulary
    }
}

/// Exact Qwen3.5 BPE token IDs for `[MODE:` (`'[' = 58`, `'MODE' = 22098`, `':' = 25`).
/// Note: `vocab[": "]` is `None` in Qwen3.5; `[MODE:` must NOT include a trailing space
/// so that single-token space-prefixed mode IDs (`5140`, `18104`, `5574`, `37272`, `27604`, `13732`)
/// fire directly at cursor `0` of `RouterPen`.
pub const TURN_PREFIX_MODE_OPEN_IDS: [u32; 3] = [58, 22098, 25];

pub const TOKEN_SPACE: u32 = 220; // " "
pub const TOKEN_CLOSE_BRACKET: u32 = 60; // "]"
pub const TOKEN_NEWLINE: u32 = 198; // "\n"
/// Qwen newline continuations excluded from sentence-final competitor readouts.
pub const PLAN_NEWLINE_FAMILY: [u32; 3] = [TOKEN_NEWLINE, 271, 695];
pub const TOKEN_DOUBLE_NEWLINE: u32 = 271; // "\n\n"

/// Qwen3.5 ChatML & `<think>` single-token boundary IDs (`tokenizer_config.json`):
pub const TOKEN_IM_START: u32 = 248045; // "<|im_start|>"
pub const TOKEN_IM_END: u32 = 248046; // "<|im_end|>"
pub const TOKEN_THINK_OPEN: u32 = 248068; // "<think>"
pub const TOKEN_THINK_CLOSE: u32 = 248069; // "</think>"

/// Qwen3 (`151,936`-token vocabulary) ChatML, stop, tool-call, and protected FIM token IDs:
pub const QWEN3_VOCAB_SIZE: usize = 151_936;
pub const QWEN3_EOS_ENDOFTEXT: u32 = 151_643; // "<|endoftext|>"
pub const QWEN3_IM_START: u32 = 151_644; // "<|im_start|>"
pub const QWEN3_IM_END: u32 = 151_645; // "<|im_end|>"
pub const QWEN3_TOOL_CALL_OPEN: u32 = 151_657; // "<tool_call>"
pub const QWEN3_TOOL_CALL_CLOSE: u32 = 151_658; // "</tool_call>"
pub const QWEN3_FIM_PROTECTED_IDS: [u32; 6] = [151_659, 151_660, 151_661, 151_662, 151_663, 151_664];
pub const QWEN3_TOOL_RESPONSE_OPEN: u32 = 151_665; // "<tool_response>"
pub const QWEN3_TOOL_RESPONSE_CLOSE: u32 = 151_666; // "</tool_response>"
pub const QWEN3_TOOL_TOKEN_IDS: [u32; 4] = [
    QWEN3_TOOL_CALL_OPEN,
    QWEN3_TOOL_CALL_CLOSE,
    QWEN3_TOOL_RESPONSE_OPEN,
    QWEN3_TOOL_RESPONSE_CLOSE,
];
pub const QWEN3_THINK_OPEN: u32 = 151_667; // "<think>"
pub const QWEN3_THINK_CLOSE: u32 = 151_668; // "</think>"

pub const QWEN35_EOS_ENDOFTEXT: u32 = 248_044;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenThinkingTokens {
    pub think_close: u32,
    pub im_end: u32,
    pub endoftext: u32,
    pub im_start: u32,
}

impl QwenThinkingTokens {
    pub const QWEN35: Self = Self {
        think_close: TOKEN_THINK_CLOSE,
        im_end: TOKEN_IM_END,
        endoftext: QWEN35_EOS_ENDOFTEXT,
        im_start: TOKEN_IM_START,
    };

    pub fn for_family(family: Option<&crate::ModelFamily>) -> Self {
        if family.is_some_and(crate::ModelFamily::is_qwen3) {
            Self {
                think_close: QWEN3_THINK_CLOSE,
                im_end: QWEN3_IM_END,
                endoftext: QWEN3_EOS_ENDOFTEXT,
                im_start: QWEN3_IM_START,
            }
        } else {
            Self::QWEN35
        }
    }

    pub fn stop_ids(self) -> Vec<u32> {
        vec![self.think_close, self.im_end, self.endoftext]
    }

    fn forbidden_in_body(self, id: u32) -> bool {
        id == self.im_end || id == self.endoftext || id == self.im_start
    }

    pub fn validate_close_piece(self, id: u32, piece: &str) -> Result<(), CoreProtocolError> {
        if id == self.think_close && piece != "</think>" {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "thinking close token {id} must decode to </think>, got {piece:?}"
            )));
        }
        Ok(())
    }

    pub fn checked_raw_body<'a>(
        self,
        text: &'a str,
        ids: &[u32],
        stop: crate::GenerationStopReason,
    ) -> Result<Option<&'a str>, CoreProtocolError> {
        let result = match stop {
            crate::GenerationStopReason::StopToken { token_id } if !self.stop_ids().contains(&token_id) =>
                Err(CoreProtocolError::BoundaryViolation(format!("unexpected raw thinking stop token {token_id}"))),
            crate::GenerationStopReason::StopDelimiter =>
                Err(CoreProtocolError::BoundaryViolation("raw thinking requested no text delimiter".into())),
            _ if !text.is_empty() && ids.is_empty() =>
                Err(CoreProtocolError::BoundaryViolation("raw thinking text without emitted IDs".into())),
            _ => self.checked_emitted_body(text, ids),
        };
        let result = result.and_then(|body| {
            if body.is_some() && stop.token_id().is_some() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "raw thinking returned both an emitted close and a separate stop token".into(),
                ));
            }
            Ok(body)
        });
        result.map_err(|err| CoreProtocolError::BoundaryViolation(format!(
            "{err}; raw batch already advanced KV: restore the pre-turn prefix or reset KV before retrying"
        )))
    }

    pub(crate) fn checked_emitted_body<'a>(self, text: &'a str, ids: &[u32]) -> Result<Option<&'a str>, CoreProtocolError> {
        if ids.contains(&self.think_close) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "thinking close token {} must be supplied separately from emitted body IDs", self.think_close
            )));
        }
        self.checked_body(text, ids)
    }

    pub fn checked_body<'a>(
        self,
        text: &'a str,
        ids: &[u32],
    ) -> Result<Option<&'a str>, CoreProtocolError> {
        if ids.iter().any(|&id| self.forbidden_in_body(id))
            || ["<|im_end|>", "<|endoftext|>", "<|im_start|>"].iter().any(|marker| text.contains(marker))
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "unclosed <think> in ThinkingBody: stop token emitted before </think>".into(),
            ));
        }
        exact_thinking_body(text)
    }
}

pub fn exact_thinking_body(text: &str) -> Result<Option<&str>, CoreProtocolError> {
    match text.split_once("</think>") {
        Some((body, "")) => Ok(Some(body)),
        Some(_) => Err(CoreProtocolError::BoundaryViolation(
            "Base thinking span contains bytes after </think>".into(),
        )),
        None => Ok(None),
    }
}

/// Return `true` iff `token_id` lies in the protected Qwen3 FIM/repo-separator span (`151659..=151664`).
#[inline]
#[must_use]
pub const fn is_qwen3_protected_fim_token(token_id: u32) -> bool {
    token_id >= 151_659 && token_id <= 151_664
}

/// Space-prefixed canonical first-token IDs in Qwen3.5 when prefill ends at `[MODE:`.
pub const TOKEN_SPACE_PRO: u32 = 5140; // " PRO"
pub const TOKEN_SPACE_READ: u32 = 18104; // " READ"
pub const TOKEN_SPACE_AS: u32 = 5574; // " AS"
pub const TOKEN_SPACE_WRITE: u32 = 37272; // " WRITE"
pub const TOKEN_SPACE_RESULT: u32 = 27604; // " RESULT"
pub const TOKEN_SPACE_AB: u32 = 13732; // " AB"

/// Bare (no-leading-space) mode first-token IDs in Qwen3.5 (emitted if model omits space
/// after `[MODE:` or if a caller accidentally prefilled `[MODE: ` with `TOKEN_SPACE = 220`).
pub const TOKEN_BARE_PRO: u32 = 8844; // "PRO"
pub const TOKEN_BARE_READ: u32 = 9277; // "READ"
pub const TOKEN_BARE_ASK: u32 = 7150; // "ASK"
pub const TOKEN_BARE_AS: u32 = 1846; // "AS"
pub const TOKEN_BARE_WRITE: u32 = 31695; // "WRITE"
pub const TOKEN_BARE_RESULT: u32 = 13694; // "RESULT"
pub const TOKEN_BARE_AB: u32 = 1803; // "AB"

/// Mode continuation token IDs in Qwen3.5.
pub const TOKEN_CONT_BE: u32 = 11261; // "BE" (completes " PRO" + "BE" -> " PROBE")
pub const TOKEN_CONT_K: u32 = 42; // "K"  (completes " AS" + "K" -> " ASK")
pub const TOKEN_CONT_ST: u32 = 759; // "ST" (completes " AB" + "ST" + "AIN")
pub const TOKEN_CONT_AIN: u32 = 6622; // "AIN"

/// Resolves a Qwen3.5 first-token ID (either canonical space-prefixed or bare no-space)
/// after `[MODE:` into its target `Mode` and whether continuation tokens are still required.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModeFirstTokenMatch {
    pub mode: Mode,
    pub had_leading_space: bool,
    pub expected_continuations: &'static [u32],
}

/// All recognized first BPEs at this Qwen cursor, including the three ASK spellings.
pub fn qwen35_mode_first_tokens() -> impl Iterator<Item = (u32, ModeFirstTokenMatch)> {
    [
        (TOKEN_SPACE_PRO, Mode::Probe, true), (TOKEN_BARE_PRO, Mode::Probe, false),
        (TOKEN_SPACE_READ, Mode::Read, true), (TOKEN_BARE_READ, Mode::Read, false),
        (TOKEN_SPACE_AS, Mode::Ask, true), (TOKEN_BARE_AS, Mode::Ask, false), (TOKEN_BARE_ASK, Mode::Ask, false),
        (TOKEN_SPACE_WRITE, Mode::Write, true), (TOKEN_BARE_WRITE, Mode::Write, false),
        (TOKEN_SPACE_RESULT, Mode::Result, true), (TOKEN_BARE_RESULT, Mode::Result, false),
        (TOKEN_SPACE_AB, Mode::Abstain, true), (TOKEN_BARE_AB, Mode::Abstain, false),
    ].into_iter().map(|(id, mode, had_leading_space)| (id, ModeFirstTokenMatch {
        mode, had_leading_space,
        expected_continuations: if id == TOKEN_BARE_ASK { &[] } else { mode.qwen35_continuation_token_ids() },
    }))
}

/// Resolve either a space-prefixed or bare Qwen3.5 token ID emitted at the `[MODE:` cursor.
pub fn resolve_qwen35_mode_first_token(token_id: u32) -> Option<ModeFirstTokenMatch> {
    qwen35_mode_first_tokens().find_map(|(id, resolved)| (id == token_id).then_some(resolved))
}

/// Complete canonical Qwen3.5 token sequence for `<space><MODE>]` (excluding `\n` = 198)
/// consumed under `CartridgeBank::OrientTrunk`.
pub fn canonical_mode_header_tokens_under_orient(mode: Mode) -> Vec<u32> {
    let mut out = Vec::with_capacity(4);
    out.push(mode.qwen35_first_token_id());
    out.extend_from_slice(mode.qwen35_continuation_token_ids());
    out.push(TOKEN_CLOSE_BRACKET);
    out
}

/// Result of healing a potentially boundary-crossing token or text fragment at a structural
/// delimiter (`']'` for mode close, or `'\n'` for plan line close).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryHealSplit {
    /// Bytes belonging to the current semantic span (up to and including the delimiter if applicable).
    pub head_before_delimiter: String,
    /// The matched delimiter itself (`"]"` or `"\n"`).
    pub delimiter: String,
    /// How many leading bytes of `upcoming_framing` were already absorbed by the tail of the emitted token,
    /// or healed via benign whitespace normalization (e.g. merged `\n\n` = `271` at the end of `Plan:`).
    pub consumed_framing_prefix_bytes: usize,
    /// Remaining suffix of `upcoming_framing` that `HarnessPen` must still prefill.
    pub remaining_framing_to_prefill: String,
    /// True if benign trailing whitespace (such as the second `\n` in token `271` `\n\n`) was absorbed.
    pub healed_double_newline: bool,
}

/// Heal a token emission that closes a delimiter (`delimiter` = `"]"` or `"\n"`) right before
/// a deterministic `HarnessPen` framing string (`upcoming_framing`, e.g. `"\nPlan:"` or `"</think>\n<sql>\n"`).
///
/// Handles two boundary-crossing BPE cases:
/// 1. If a token straddles `delimiter` and a prefix of `upcoming_framing` (e.g. `"]\n"` before `"\nPlan:"`),
///    it consumes the matching prefix of `upcoming_framing` and returns the remainder (`"Plan:"`).
/// 2. If `PayloadPen` ends the `Plan:` line by emitting Qwen3.5 token `271` (`"\n\n"`), where
///    `delimiter == "\n"` and `upcoming_framing` starts with `"</think>\n..."`, extra trailing
///    whitespace after the plan-closing `\n` is absorbed cleanly without failing boundary alignment.
pub fn heal_delimiter_crossing(
    emitted_chunk: &str,
    delimiter: &str,
    upcoming_framing: &str,
) -> Result<Option<BoundaryHealSplit>, CoreProtocolError> {
    let Some(pos) = emitted_chunk.find(delimiter) else {
        return Ok(None);
    };
    let head = &emitted_chunk[..pos];
    let tail = &emitted_chunk[pos + delimiter.len()..];

    if delimiter == "]" && !matches!(tail, "" | "\n") {
        return Err(CoreProtocolError::BoundaryViolation(format!(
            "mode label crosses into harness framing at {tail:?}"
        )));
    }
    if tail.is_empty() {
        return Ok(Some(BoundaryHealSplit {
            head_before_delimiter: head.to_string(),
            delimiter: delimiter.to_string(),
            consumed_framing_prefix_bytes: 0,
            remaining_framing_to_prefill: upcoming_framing.to_string(),
            healed_double_newline: false,
        }));
    }

    if let Some(stripped) = upcoming_framing.strip_prefix(tail) {
        return Ok(Some(BoundaryHealSplit {
            head_before_delimiter: head.to_string(),
            delimiter: delimiter.to_string(),
            consumed_framing_prefix_bytes: tail.len(),
            remaining_framing_to_prefill: stripped.to_string(),
            healed_double_newline: false,
        }));
    }

    // Special token-healing case: Qwen3.5 token 271 ("\n\n") or trailing whitespace right after
    // the newline closing `Plan: <text>\n` before `</think>\n<sql>` or `</think>\n<to_user>`.
    let trimmed_tail = tail.trim_start_matches(['\n', '\r', ' ', '\t']);
    if let Some(remainder) = upcoming_framing.strip_prefix(trimmed_tail).filter(|_| delimiter == "\n") {
        return Ok(Some(BoundaryHealSplit {
            head_before_delimiter: head.to_string(),
            delimiter: delimiter.to_string(),
            consumed_framing_prefix_bytes: trimmed_tail.len(),
            remaining_framing_to_prefill: remainder.to_string(),
            healed_double_newline: true,
        }));
    }

    Err(CoreProtocolError::BoundaryViolation(format!(
        "token tail {:?} after delimiter {:?} does not match upcoming framing {:?}",
        tail, delimiter, upcoming_framing
    )))
}

/// Heal a raw mode header buffer (between `[MODE:` and `]`) into a canonical `Mode`.
/// Accepts both canonical space-prefixed (`" READ"`, `" PROBE"`) and bare (`"READ"`, `"PROBE"`)
/// emissions without failing on missing/extra space around the mode word.
pub fn heal_mode_label_buffer(label_before_bracket: &str) -> Result<Mode, CoreProtocolError> {
    Mode::parse_flexible(label_before_bracket)
        .ok_or_else(|| CoreProtocolError::InvalidModeLabel(label_before_bracket.to_string()))
}

/// Check whether a partial text buffer after `[MODE:` (before `]` has been seen) is still a valid
/// prefix of at least one canonical 6-mode label.
pub fn is_valid_mode_label_prefix(partial: &str) -> bool {
    if partial.is_empty() || partial == " " {
        return true;
    }
    let trimmed = partial.strip_prefix(' ').unwrap_or(partial);
    const CANDIDATES: [&str; 6] = ["PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN"];
    CANDIDATES.iter().any(|cand| cand.starts_with(trimmed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_emission_cannot_close_thinking_twice() {
        let tokens = QwenThinkingTokens::QWEN35;
        for token_id in tokens.stop_ids() {
            assert!(tokens.checked_raw_body(
                "hi</think>", &[12, 13], crate::GenerationStopReason::StopToken { token_id }
            ).is_err());
        }
        assert_eq!(
            tokens.checked_raw_body("hi</think>", &[12, 13], crate::GenerationStopReason::LengthCapCensored).unwrap(),
            Some("hi")
        );
        assert_eq!(
            tokens.checked_raw_body("hi", &[12], crate::GenerationStopReason::StopToken { token_id: tokens.think_close }).unwrap(),
            None
        );
    }

    #[test]
    fn checkpoint_seal_rejects_reserved_holes_and_rows_past_the_backend() {
        let vocabulary =
            NaturalVocabulary::from_effective_width(7, BTreeSet::from([0, 3, 6])).unwrap();
        let body = vocabulary.seal(vec![1, 5]).unwrap();
        assert_eq!(body.vocabulary().effective_width(), 7);
        assert_eq!(body.vocabulary().ceiling().get(), 6);
        assert_eq!(body.as_slice(), &[1, 5]);
        for id in [0, 3, 6, 7, u32::MAX] {
            assert!(vocabulary.seal(vec![1, id]).is_err());
        }
        assert!(NaturalVocabulary::from_effective_width(0, BTreeSet::new()).is_err());
        assert!(NaturalVocabulary::from_effective_width(2, BTreeSet::from([0, 1])).is_err());
        assert!(NaturalVocabulary::from_effective_width(2, BTreeSet::from([2])).is_err());
    }

    #[test]
    fn qwen35_first_token_resolution_handles_space_and_bare_tokens() {
        for mode in Mode::ALL {
            let tid = mode.qwen35_first_token_id();
            let resolved =
                resolve_qwen35_mode_first_token(tid).expect("canonical token must resolve");
            assert_eq!(resolved.mode, mode);
            assert!(resolved.had_leading_space);
            assert_eq!(
                resolved.expected_continuations,
                mode.qwen35_continuation_token_ids()
            );
        }

        // Bare tokens (when model omits space after `[MODE:`) also heal cleanly:
        assert_eq!(
            resolve_qwen35_mode_first_token(TOKEN_BARE_READ)
                .unwrap()
                .mode,
            Mode::Read
        );
        assert_eq!(
            resolve_qwen35_mode_first_token(TOKEN_BARE_PRO)
                .unwrap()
                .mode,
            Mode::Probe
        );
        assert_eq!(
            resolve_qwen35_mode_first_token(TOKEN_BARE_RESULT)
                .unwrap()
                .mode,
            Mode::Result
        );
        assert_eq!(Mode::parse_flexible("REPORT"), None);
        assert!(!is_valid_mode_label_prefix("REP"));
    }

    #[test]
    fn boundary_healer_handles_merged_double_newline_271_after_plan() {
        let upcoming = "</think>\n<sql>\n";
        let split = heal_delimiter_crossing("Check candidate rows.\n\n", "\n", upcoming)
            .expect("must not fail on token 271 double newline")
            .expect("must find delimiter");
        assert_eq!(split.head_before_delimiter, "Check candidate rows.");
        assert!(split.healed_double_newline);
        assert_eq!(split.remaining_framing_to_prefill, upcoming);
    }

    #[test]
    fn boundary_healer_handles_straddled_bracket_newline() {
        let upcoming = crate::relay::POST_MODE_FRAMING;
        for illegal in [" READ]\nPlan:", " READ] ", " READ]\n\n"] {
            assert!(heal_delimiter_crossing(illegal, "]", upcoming).is_err());
        }
        let split = heal_delimiter_crossing(" READ]\n", "]", upcoming)
            .expect("must succeed")
            .expect("must find bracket");
        assert_eq!(split.head_before_delimiter, " READ");
        assert_eq!(split.consumed_framing_prefix_bytes, 1);
        assert_eq!(split.remaining_framing_to_prefill, "Plan:");
    }
}
