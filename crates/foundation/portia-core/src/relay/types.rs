//! Phase states, single-pen span records, typed turn actions, and completed turn outputs.

use crate::{CartridgeBank, CoreProtocolError, Mode, PenOwner};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Action at the thinking sample limit. Payload exhaustion always aborts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingBudgetPolicy {
    /// Also the behavior of recorded policies that predate this setting.
    #[default]
    AbortOnBudget,
    ForceCloseAtBudget,
}

impl std::str::FromStr for ThinkingBudgetPolicy {
    type Err = &'static str;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "abort-on-budget" => Ok(Self::AbortOnBudget),
            "force-close-at-budget" => Ok(Self::ForceCloseAtBudget),
            _ => Err("expected abort-on-budget or force-close-at-budget"),
        }
    }
}

/// Authoritative bank-availability and fallback resolution policy bound onto [`super::RelayMachine`].
///
/// Ensures [`super::RelayMachine`], `StdioQwenWorkerClient`, [`PenSpanRecord`] traces, and
/// [`super::verify_single_pen_schedule`] derive every requested and resolved [`CartridgeBank`]
/// from a single execution plan (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BankResolutionPolicy {
    /// Pure protocol mode: every requested [`CartridgeBank`] is mounted as-is (`resolved == requested`).
    AllRequestedMounted,
    /// Historical authored manifest policy: optional phase-specialized banks (`PrefillSegment(_)`, `ModePlan(_)`)
    /// resolve to themselves when present in the mounted set and fall back to [`CartridgeBank::Base`]
    /// when absent; core dynamic banks (`OrientTrunk`, `ModePayload(_)`, `Base`) resolve to themselves.
    ManifestMounted(BTreeSet<CartridgeBank>),
    /// Observed unsealed worker inventory. Any physically absent bank resolves to Base.
    MeasuredManifest(BTreeSet<CartridgeBank>),
    /// Exhaustively attested phase routing and installed substrate identity.
    Released {
        steered: BTreeSet<CartridgeBank>,
        base_passthrough: BTreeSet<CartridgeBank>,
        replay_sha256: String,
    },
    /// Unpatched base trunk (`--cartridge none`): every requested bank resolves to [`CartridgeBank::Base`].
    UnpatchedBaseTrunk,
}

impl Default for BankResolutionPolicy {
    fn default() -> Self {
        Self::ManifestMounted(BTreeSet::new())
    }
}

impl BankResolutionPolicy {
    /// Construct [`Self::ManifestMounted`] from raw manifest wire keys (e.g. `"ModePlan:Read"`, `"Prefill:Schema"`).
    #[must_use]
    pub fn from_manifest_wire_keys<'a>(keys: impl IntoIterator<Item = &'a str>) -> Self {
        let mounted = keys
            .into_iter()
            .filter_map(CartridgeBank::from_wire_key)
            .collect();
        Self::ManifestMounted(mounted)
    }

    /// Resolve a `requested` [`CartridgeBank`] to the actual runtime [`CartridgeBank`] executed by the worker.
    #[must_use]
    pub fn resolve(&self, requested: CartridgeBank) -> CartridgeBank {
        match self {
            Self::AllRequestedMounted => requested,
            Self::ManifestMounted(mounted) => requested.resolve_runtime_bank(mounted),
            Self::MeasuredManifest(mounted) if mounted.contains(&requested) => requested,
            Self::MeasuredManifest(_) => CartridgeBank::Base,
            // The verified protocol enumerates every reachable request. An out-of-protocol
            // request is forwarded verbatim so the worker rejects it before execution.
            Self::Released { base_passthrough, .. } if base_passthrough.contains(&requested) => CartridgeBank::Base,
            Self::Released { .. } => requested,
            Self::UnpatchedBaseTrunk => CartridgeBank::Base,
        }
    }

    /// Bind a prefix digest over ordered (effective bank, token) pairs to this release.
    /// Historical and stock workers use the original pair digest.
    pub fn bind_prefix_digest(&self, pairs_sha256: String) -> String {
        use sha2::{Digest, Sha256};
        if let Self::Released { replay_sha256, .. } = self {
            let hash = Sha256::new().chain_update(b"portia.kv_prefix.v1\0")
                .chain_update(replay_sha256.as_bytes()).chain_update(pairs_sha256.as_bytes()).finalize();
            format!("{hash:x}")
        } else { pairs_sha256 }
    }

    /// Pair a `requested` [`CartridgeBank`] with its resolved runtime bank under `self`.
    #[must_use]
    pub fn resolve_mount(&self, requested: CartridgeBank) -> BankMount {
        BankMount {
            requested,
            resolved: self.resolve(requested),
        }
    }
}

/// Explicit `(requested, resolved)` [`CartridgeBank`] pair for a relay phase or span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BankMount {
    pub requested: CartridgeBank,
    pub resolved: CartridgeBank,
}

/// Exhaustive phase state of a single assistant turn inside [`super::RelayMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelayPhase {
    /// `PayloadPen` decoding `<think>...</think>` (`QwenTurnWireStyle::PostThinkDirect` under `Base`)
    /// or `<|content_thinking|>...` (`InklingExoIsaProtocol` under `ExoRole` / `OrientTrunk`).
    ThinkingBody,
    /// `HarnessPen` prefilling `\n\n[MODE:` after `</think>` (`PostThinkDirect` under `OrientTrunk`)
    /// or closing `<|end_message|>` after retained thinking (`InklingExoIsaProtocol`).
    PostThinkingPrefill,
    /// Waiting for `HarnessPen` to prefill `<|im_start|>assistant\n<think>\n[MODE:` (`PreThinkWithPlan`),
    /// `<|im_start|>assistant\n<think>\n` (`PostThinkDirect`), or `Inkling` turn-open envelope.
    TurnOpenPrefill,
    /// `RouterPen` is emitting the mode label / `1–2` `tml_v0` header tokens under `CartridgeBank::OrientTrunk`.
    ModeLabel,
    /// `]` has been consumed under `OrientTrunk`; `HarnessPen` now fast-forwards `\nPlan:`
    /// starting at `\n` (`tid = 198`) under `CartridgeBank::ModePlan(mode)` (falling back to `Base` when absent).
    PostModePrefill,
    /// `PayloadPen` is generating the single-line `Plan:` text up to `\n` under `CartridgeBank::ModePlan(mode)` (falling back to `Base` when absent).
    PlanBody,
    /// `Plan:` newline reached; `HarnessPen` fast-forwards the selected route opener after `</think>\n` under `ModePayload(mode)`.
    PostPlanPrefill,
    /// `PayloadPen` is generating the SQL/ASK/JSON/tool payload up to the closing tag / `TOK_END_MESSAGE (200_010)`.
    PayloadBody,
    /// Closing delimiter reached; `HarnessPen` appends `<|im_end|>\n` / `TOK_MODEL_END_SAMPLING (200_006)` under `CartridgeBank::Base`.
    TurnComplete,
}

/// Recorded step in a turn's Single-Pen schedule trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PenSpanRecord {
    /// The harness supplied the native Post thinking closer at the registered sample limit.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub thinking_budget_forced: bool,
    pub step_index: usize,
    pub phase: RelayPhase,
    pub pen: PenOwner,
    /// Resolved cartridge bank under which the model produced this chunk (for `RouterPen`/`PayloadPen`)
    /// or `None` for deterministic `H = 0` `HarnessPen` prefill.
    pub producer_bank: Option<CartridgeBank>,
    /// Resolved cartridge bank mounted when consuming these tokens into the KV / DeltaNet state.
    pub consumer_bank: CartridgeBank,
    pub text: String,
    pub token_ids: Vec<u32>,
}

impl PenSpanRecord {
    /// Canonical requested producer bank for this span's phase and `turn_mode` before manifest resolution.
    #[must_use]
    pub const fn requested_producer_bank(&self, turn_mode: Mode) -> Option<CartridgeBank> {
        if self.thinking_budget_forced {
            return None;
        }
        match self.phase {
            RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => None,
            RelayPhase::ModeLabel => Some(CartridgeBank::OrientTrunk),
            RelayPhase::ThinkingBody => Some(CartridgeBank::ThinkingStance),
            RelayPhase::PlanBody => Some(CartridgeBank::ModePlan(turn_mode)),
            RelayPhase::PayloadBody => Some(CartridgeBank::ModePayload(turn_mode)),
        }
    }

    /// Canonical requested consumer bank for this span's phase and `turn_mode` before manifest resolution.
    #[must_use]
    pub fn requested_consumer_bank(&self, turn_mode: Mode, style: super::QwenTurnWireStyle, inside_data_literal: fn(&str) -> bool) -> CartridgeBank {
        match self.phase {
            RelayPhase::TurnOpenPrefill => {
                if super::QwenTurnWireStyle::from_turn_open_prefill(&self.text)
                    == Some(super::QwenTurnWireStyle::PostThinkDirect)
                {
                    CartridgeBank::ThinkingStance
                } else {
                    CartridgeBank::OrientTrunk
                }
            }
            RelayPhase::PostThinkingPrefill => CartridgeBank::OrientTrunk,
            RelayPhase::ModeLabel => style.mode_label_consumer(turn_mode, &self.text),
            RelayPhase::ThinkingBody => CartridgeBank::ThinkingStance,
            RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                CartridgeBank::ModePlan(turn_mode)
            }
            RelayPhase::PostPlanPrefill => CartridgeBank::ModePayload(turn_mode),
            RelayPhase::PayloadBody => {
                let detached_on_close = matches!(self.consumer_bank, CartridgeBank::Base)
                    && (matches!(self.producer_bank, Some(CartridgeBank::ModePayload(_)))
                        || super::has_completed_close_tag_outside_literals(&self.text, turn_mode, inside_data_literal));
                if detached_on_close {
                    CartridgeBank::Base
                } else {
                    CartridgeBank::ModePayload(turn_mode)
                }
            }
            RelayPhase::TurnComplete => CartridgeBank::Base,
        }
    }

    /// `(requested, resolved)` producer [`BankMount`] for this span (`None` on `HarnessPen` prefill spans).
    #[must_use]
    pub const fn producer_mount(&self, turn_mode: Mode) -> Option<BankMount> {
        match (self.requested_producer_bank(turn_mode), self.producer_bank) {
            (Some(requested), Some(resolved)) => Some(BankMount {
                requested,
                resolved,
            }),
            (None, _) | (Some(_), None) => None,
        }
    }
}

/// Executable two-phase handoff decision produced by [`super::RelayMachine::plan_sampled_trunk_token`]
/// **after** a trunk token is sampled from `last_logits` (under `producer_bank`) and **before**
/// that token is forwarded into the runtime KV / DeltaNet cache (`consume_bank`).
///
/// Carries both the canonical `requested_*_bank` for the phase (`OrientTrunk`, `ModePlan(mode)`,
/// `ModePayload(mode)`, `Base`) and the `producer_bank` / `consume_bank` resolved through
/// [`BankResolutionPolicy`]. When `token_piece` completes a closing route tag (`</sql>` or
/// `</to_user>`), `requested_consume_bank` and `consume_bank` transition immediately to
/// [`CartridgeBank::Base`] so the worker detaches `ModePayload(mode)` *before* running the forward
/// pass that consumes the closing token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedTrunkStep {
    pub requested_producer_bank: CartridgeBank,
    pub producer_bank: CartridgeBank,
    pub requested_consume_bank: CartridgeBank,
    pub consume_bank: CartridgeBank,
    pub phase_after: RelayPhase,
    pub span: PenSpanRecord,
}

impl PlannedTrunkStep {
    #[must_use]
    pub const fn producer_mount(&self) -> BankMount {
        BankMount {
            requested: self.requested_producer_bank,
            resolved: self.producer_bank,
        }
    }
}

/// Semantic sum type (`TypedTurnAction`) binding each [`Mode`] to its parsed domain payload
/// so invalid JSON on `Mode::Result`/`Mode::Abstain` or empty SQL on `Probe`/`Read`/`Write`
/// is rejected at the protocol boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TypedTurnAction {
    ProbeSchema { sql: String },
    ReadQuery { sql: String },
    AskUser { question: String },
    WriteMutation { sql: String },
    SubmitResult {
        payload: portia_sql_types::ResultPayload,
        #[serde(
            default,
            skip_serializing_if = "portia_sql_types::ResultRowSource::is_explicit"
        )]
        row_source: portia_sql_types::ResultRowSource,
    },
    AbstainTask { abstain_json: serde_json::Value },
}

impl TypedTurnAction {
    pub fn parse_for_mode(mode: Mode, raw_payload: &str) -> Result<Self, CoreProtocolError> {
        let trimmed = raw_payload.trim();
        if trimmed.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "empty payload for mode {}",
                mode
            )));
        }
        match mode {
            Mode::Probe => Ok(TypedTurnAction::ProbeSchema {
                sql: trimmed.to_string(),
            }),
            Mode::Read => Ok(TypedTurnAction::ReadQuery {
                sql: trimmed.to_string(),
            }),
            Mode::Ask => Ok(TypedTurnAction::AskUser {
                question: trimmed.to_string(),
            }),
            Mode::Write => Ok(TypedTurnAction::WriteMutation {
                sql: trimmed.to_string(),
            }),
            Mode::Result => {
                let (payload, row_source) =
                    match portia_sql_types::ResultPayload::parse_wire_commit(raw_payload).map_err(
                        |error| CoreProtocolError::BoundaryViolation(error.to_string()),
                    )? {
                        portia_sql_types::ResultWireCommit::Explicit(payload) => {
                            (payload, portia_sql_types::ResultRowSource::ExplicitRows)
                        }
                        portia_sql_types::ResultWireCommit::ReturnEmpty { summary } => (
                            portia_sql_types::ResultPayload {
                                verified_sql: None,
                                rows: Vec::new(),
                                summary,
                            },
                            portia_sql_types::ResultRowSource::ReturnEmpty,
                        ),
                        portia_sql_types::ResultWireCommit::ReturnRows { summary } => (
                            portia_sql_types::ResultPayload {
                                verified_sql: None,
                                rows: Vec::new(),
                                summary,
                            },
                            portia_sql_types::ResultRowSource::LastReadCursor,
                        ),
                    };
                Ok(TypedTurnAction::SubmitResult {
                    payload,
                    row_source,
                })
            }
            Mode::Abstain => {
                if trimmed.starts_with('{') {
                    let abstain_json: serde_json::Value =
                        serde_json::from_str(trimmed).map_err(|e| {
                            CoreProtocolError::BoundaryViolation(format!(
                                "invalid JSON in ABSTAIN payload: {}",
                                e
                            ))
                        })?;
                    if !abstain_json.is_object() {
                        return Err(CoreProtocolError::BoundaryViolation(
                            "ABSTAIN payload must be a JSON object".to_string(),
                        ));
                    }
                    Ok(TypedTurnAction::AbstainTask { abstain_json })
                } else {
                    Ok(TypedTurnAction::AbstainTask {
                        abstain_json: serde_json::json!({ "reason": trimmed }),
                    })
                }
            }
        }
    }

    pub const fn mode(&self) -> Mode {
        match self {
            TypedTurnAction::ProbeSchema { .. } => Mode::Probe,
            TypedTurnAction::ReadQuery { .. } => Mode::Read,
            TypedTurnAction::AskUser { .. } => Mode::Ask,
            TypedTurnAction::WriteMutation { .. } => Mode::Write,
            TypedTurnAction::SubmitResult { .. } => Mode::Result,
            TypedTurnAction::AbstainTask { .. } => Mode::Abstain,
        }
    }
}

/// Fine-grained event emitted during [`super::RelayMachine`] execution so interactive TUI and CLI
/// frontends can render every prefill chunk, mode selection, and generated token in real time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelayStreamEvent {
    /// Deterministic `H = 0` `HarnessPen` prefill chunk consumed (`[MODE:`, `\nPlan:`,
    /// `</think>\n<sql>\n` / `</think>\n<to_user>\n`, or `<|im_end|>\n`).
    HarnessPrefillSpan { span: PenSpanRecord },
    /// Single token (or healed piece) stepped by `RouterPen` (`ModeLabel`) or `PayloadPen`
    /// (`PlanBody` / `PayloadBody`).
    TrunkTokenStepped {
        phase_after: RelayPhase,
        selected_mode: Option<Mode>,
        piece: String,
        span: PenSpanRecord,
        plan_so_far: String,
        payload_so_far: String,
    },
}

/// Parsed, verified turn produced once [`super::RelayMachine`] completes a turn (`ADR-01`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "P::ModeId: Serialize, P::Route: Serialize, P::Action: Serialize",
    deserialize = "P::ModeId: serde::de::DeserializeOwned, P::Route: serde::de::DeserializeOwned, P::Action: serde::de::DeserializeOwned"
))]
pub struct CompletedRelayTurn<
    P: super::protocol::WireProtocol = super::protocol::QwenChatMlProtocol,
> {
    pub mode: P::ModeId,
    pub route: P::Route,
    pub plan: String,
    pub payload: String,
    pub action: P::Action,
    pub full_wire_text: String,
    pub spans: Vec<PenSpanRecord>,
}

impl<P: super::protocol::WireProtocol> CompletedRelayTurn<P> {
    pub fn thinking_budget_forced(&self) -> bool {
        self.spans.iter().any(|span| span.thinking_budget_forced)
    }
}
