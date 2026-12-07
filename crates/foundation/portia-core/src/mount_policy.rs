//! Slot mounting policies (`MountPolicy`), dynamic cartridge banks (`CartridgeBank`),
//! actor role stances (`ExoRoleStance`), prefill segment tags (`PrefillSegmentKind`), and
//! wire bank key serialization (`WireBankKey`).

use crate::exo::ExoChannel;
use crate::Mode;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Single-Pen ownership at any byte/token step.
/// Enforces `|ActivePen(t)| == 1`: deterministic `H = 0` framing belongs strictly to `HarnessPen`,
/// mode/channel selection at `[MODE:` / `<|content_invoke_tool_{op}|>` belongs to `RouterPen`, and
/// semantic thinking/plan/payload generation belongs to `PayloadPen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PenOwner {
    HarnessPen,
    RouterPen,
    PayloadPen,
}

/// Branch-level cognitive posture mounted on `<|content_thinking|>` spans (`"ExoRole:coordinator"`,
/// `"ExoRole:spec_tester"`, `"ExoRole:implementer"`, `"ExoRole:reviewer"`).
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ExoRoleStance {
    Coordinator = 0,
    SpecTester = 1,
    #[default]
    Implementer = 2,
    Reviewer = 3,
}

impl ExoRoleStance {
    pub const ALL: [Self; 4] = [
        Self::Coordinator,
        Self::SpecTester,
        Self::Implementer,
        Self::Reviewer,
    ];

    #[must_use]
    pub const fn const_eq(self, other: Self) -> bool {
        (self as u8) == (other as u8)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Coordinator => "coordinator",
            Self::SpecTester => "spec_tester",
            Self::Implementer => "implementer",
            Self::Reviewer => "reviewer",
        }
    }

    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::Coordinator => "ExoRole:coordinator",
            Self::SpecTester => "ExoRole:spec_tester",
            Self::Implementer => "ExoRole:implementer",
            Self::Reviewer => "ExoRole:reviewer",
        }
    }

    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.as_str() == label)
    }

    /// Initial [`ExoHyloPhase`] corresponding to a legacy [`ExoRoleStance`] label.
    #[must_use]
    pub const fn default_hylo_phase(self) -> ExoHyloPhase {
        match self {
            Self::Coordinator => ExoHyloPhase::Unfold,
            Self::SpecTester | Self::Implementer | Self::Reviewer => ExoHyloPhase::Solo,
        }
    }
}

impl fmt::Display for ExoRoleStance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

/// Homogeneous recursive hylomorphism lifecycle phase of an `Exo` actor node (`Unfold` triage
/// and subproblem decomposition -> `Solo` leaf execution -> `Merge` child branch integration),
/// decoupling live node capabilities from rigid 4-role job castes while preserving serde
/// compatibility with [`ExoRoleStance`] and `"ExoRole:<stance>"` cartridge manifests.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ExoHyloPhase {
    /// Coalgebraic triage, `@scaffold` interface design, `Fork` decomposition, or active child supervision.
    #[default]
    Unfold = 0,
    /// Self-contained leaf execution (`Read`, `Rg`, `Edit`, `Bash`, `Python`, `Commit`, `Rewind`, `Respond`) within the node's `WorkspaceLease`.
    Solo = 1,
    /// Algebraic post-`OctoMerge` integration (`WorktreePosture::IntegrationUnverified` or conflict resolution) verifying merged child `jj` commits.
    Merge = 2,
}

impl ExoHyloPhase {
    pub const ALL: [Self; 3] = [Self::Unfold, Self::Solo, Self::Merge];

    #[must_use]
    pub const fn const_eq(self, other: Self) -> bool {
        (self as u8) == (other as u8)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unfold => "unfold",
            Self::Solo => "solo",
            Self::Merge => "merge",
        }
    }

    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|phase| phase.as_str() == label)
    }

    /// Map this lifecycle phase onto its backward-compatible [`ExoRoleStance`] manifest carrier
    /// (`Unfold | Merge -> Coordinator`, `Solo -> Implementer`).
    #[must_use]
    pub const fn nominal_role_stance(self) -> ExoRoleStance {
        match self {
            Self::Unfold | Self::Merge => ExoRoleStance::Coordinator,
            Self::Solo => ExoRoleStance::Implementer,
        }
    }

    /// Dynamic `<|content_thinking|>` [`CartridgeBank`] corresponding to [`Self::nominal_role_stance`].
    #[must_use]
    pub const fn nominal_bank(self) -> CartridgeBank {
        CartridgeBank::ExoRole(self.nominal_role_stance())
    }
}

impl fmt::Display for ExoHyloPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic `HarnessPen` prefill segment (`H = 0` host-known context region) mounted via
/// [`CartridgeBank::PrefillSegment`] so `ASID` memory tags are stamped by bank switching with zero
/// gate-classifier false positives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrefillSegmentKind {
    /// Authoritative symbol-table bank reserved by phase-MMU manifests (`"Prefill:Schema"`).
    Schema,
    /// `<user>...</user>` untrusted prompt / presupposition prefill (`"Prefill:User"`).
    User,
    /// `<tool_response>...</tool_response>` execution-verified observation prefill (`"Prefill:ToolObs"`).
    ToolObs,
    /// `<tool_response>...</tool_response>` rejected or errored observation prefill (`"Prefill:ToolObsError"`).
    ToolObsError,
}

impl PrefillSegmentKind {
    pub const ALL: [Self; 4] = [
        Self::Schema,
        Self::User,
        Self::ToolObs,
        Self::ToolObsError,
    ];

    /// Select [`Self::ToolObs`] for accepted observations (`is_ok == true`) and
    /// [`Self::ToolObsError`] for rejected or errored observations (`is_ok == false`).
    #[inline]
    #[must_use]
    pub const fn for_tool_observation(is_ok: bool) -> Self {
        if is_ok {
            Self::ToolObs
        } else {
            Self::ToolObsError
        }
    }

    /// True iff `self` is a tool-observation prefill segment ([`Self::ToolObs`] or [`Self::ToolObsError`]).
    #[inline]
    #[must_use]
    pub const fn is_tool_observation(self) -> bool {
        matches!(self, Self::ToolObs | Self::ToolObsError)
    }

    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::Schema => "Prefill:Schema",
            Self::User => "Prefill:User",
            Self::ToolObs => "Prefill:ToolObs",
            Self::ToolObsError => "Prefill:ToolObsError",
        }
    }
}

/// Active dynamic cartridge bank mounted during a given span.
///
/// Serializes on JSON wires as its canonical colon key (`"Base"`, `"OrientTrunk"`,
/// `"ModePlan:Read"`, `"ModePayload:Read"`, `"ExoRole:implementer"`, `"ExoPlan:rg"`,
/// `"ExoPayload:rg"`, `"Prefill:Schema"`). Parsing accepts precisely the emitted spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CartridgeBank {
    Base,
    OrientTrunk,
    /// Qwen Post opening and free thinking through the closing delimiter.
    ThinkingStance,
    /// Per-mode `<think>` / `PlanBody` thinking cartridge (`"ModePlan:<Mode>"`), swapped out at
    /// `</think>` for [`CartridgeBank::ModePayload`].
    ModePlan(Mode),
    ModePayload(Mode),
    /// Branch-level `Exo` actor role stance (`"ExoRole:coordinator"`, `"ExoRole:spec_tester"`,
    /// `"ExoRole:implementer"`, `"ExoRole:reviewer"`).
    ExoRole(ExoRoleStance),
    /// Per-opcode `Exo` intra-CoT plan gear-shift cartridge (`"ExoPlan:<op>"`).
    ExoPlan(ExoChannel),
    /// Per-opcode `Exo` payload cartridge (`"ExoPayload:<op>"`, e.g. `"ExoPayload:fold"`).
    ExoPayload(ExoChannel),
    /// Deterministic `HarnessPen` prefill segment cartridge (`"Prefill:Schema"`, `"Prefill:User"`, `"Prefill:ToolObs"`, `"Prefill:ToolObsError"`).
    PrefillSegment(PrefillSegmentKind),
}

impl Serialize for CartridgeBank {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.wire_key())
    }
}

impl<'de> Deserialize<'de> for CartridgeBank {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_wire_key(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown CartridgeBank wire key: {raw:?}"))
        })
    }
}

impl CartridgeBank {
    /// Select [`PrefillSegmentKind::ToolObs`] (`is_ok == true`) or
    /// [`PrefillSegmentKind::ToolObsError`] (`is_ok == false`).
    #[inline]
    #[must_use]
    pub const fn tool_observation(is_ok: bool) -> Self {
        Self::PrefillSegment(PrefillSegmentKind::for_tool_observation(is_ok))
    }

    /// True iff `self` is `Prefill:ToolObs` or `Prefill:ToolObsError`.
    #[inline]
    #[must_use]
    pub const fn is_tool_observation_prefill(self) -> bool {
        matches!(self, Self::PrefillSegment(seg) if seg.is_tool_observation())
    }

    /// Canonical runtime wire key (`"Base"`, `"OrientTrunk"`, `"ModePlan:<Mode>"`,
    /// `"ModePayload:<Mode>"`, `"ExoRole:<stance>"`, `"ExoPlan:<op>"`, `"ExoPayload:<op>"`, `"Prefill:<Seg>"`).
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::OrientTrunk => "OrientTrunk",
            Self::ThinkingStance => "ThinkingStance",
            Self::ModePlan(Mode::Probe) => "ModePlan:Probe",
            Self::ModePlan(Mode::Read) => "ModePlan:Read",
            Self::ModePlan(Mode::Ask) => "ModePlan:Ask",
            Self::ModePlan(Mode::Write) => "ModePlan:Write",
            Self::ModePlan(Mode::Result) => "ModePlan:Result",
            Self::ModePlan(Mode::Abstain) => "ModePlan:Abstain",
            Self::ModePayload(Mode::Probe) => "ModePayload:Probe",
            Self::ModePayload(Mode::Read) => "ModePayload:Read",
            Self::ModePayload(Mode::Ask) => "ModePayload:Ask",
            Self::ModePayload(Mode::Write) => "ModePayload:Write",
            Self::ModePayload(Mode::Result) => "ModePayload:Result",
            Self::ModePayload(Mode::Abstain) => "ModePayload:Abstain",
            Self::ExoRole(role) => role.wire_key(),
            Self::ExoPlan(ExoChannel::Fork) => "ExoPlan:fork",
            Self::ExoPlan(ExoChannel::Bash) => "ExoPlan:bash",
            Self::ExoPlan(ExoChannel::Rewind) => "ExoPlan:rewind",
            Self::ExoPlan(ExoChannel::MsgSubagent) => "ExoPlan:msg_subagent",
            Self::ExoPlan(ExoChannel::MsgParent) => "ExoPlan:msg_parent",
            Self::ExoPlan(ExoChannel::Respond) => "ExoPlan:respond",
            Self::ExoPlan(ExoChannel::Read) => "ExoPlan:read",
            Self::ExoPlan(ExoChannel::Rg) => "ExoPlan:rg",
            Self::ExoPlan(ExoChannel::Edit) => "ExoPlan:edit",
            Self::ExoPlan(ExoChannel::Commit) => "ExoPlan:commit",
            Self::ExoPlan(ExoChannel::Escalate) => "ExoPlan:escalate",
            Self::ExoPlan(ExoChannel::Fold) => "ExoPlan:fold",
            Self::ExoPlan(ExoChannel::Python) => "ExoPlan:python",
            Self::ExoPayload(ExoChannel::Fork) => "ExoPayload:fork",
            Self::ExoPayload(ExoChannel::Bash) => "ExoPayload:bash",
            Self::ExoPayload(ExoChannel::Rewind) => "ExoPayload:rewind",
            Self::ExoPayload(ExoChannel::MsgSubagent) => "ExoPayload:msg_subagent",
            Self::ExoPayload(ExoChannel::MsgParent) => "ExoPayload:msg_parent",
            Self::ExoPayload(ExoChannel::Respond) => "ExoPayload:respond",
            Self::ExoPayload(ExoChannel::Read) => "ExoPayload:read",
            Self::ExoPayload(ExoChannel::Rg) => "ExoPayload:rg",
            Self::ExoPayload(ExoChannel::Edit) => "ExoPayload:edit",
            Self::ExoPayload(ExoChannel::Commit) => "ExoPayload:commit",
            Self::ExoPayload(ExoChannel::Escalate) => "ExoPayload:escalate",
            Self::ExoPayload(ExoChannel::Fold) => "ExoPayload:fold",
            Self::ExoPayload(ExoChannel::Python) => "ExoPayload:python",
            Self::PrefillSegment(seg) => seg.wire_key(),
        }
    }

    /// Default single-pen owner associated with this dynamic bank.
    #[must_use]
    pub const fn default_pen_owner(self) -> PenOwner {
        match self {
            Self::Base | Self::PrefillSegment(_) => PenOwner::HarnessPen,
            Self::OrientTrunk => PenOwner::RouterPen,
            Self::ThinkingStance
            | Self::ModePlan(_)
            | Self::ModePayload(_)
            | Self::ExoRole(_)
            | Self::ExoPlan(_)
            | Self::ExoPayload(_) => PenOwner::PayloadPen,
        }
    }

    /// Resolve `self` under the Relay/Worker runtime bank rule: optional phase-specialized banks
    /// (`ModePlan(_)`, `ExoRole(_)`, `ExoPlan(_)`, `ExoPayload(_)`, `PrefillSegment(_)`) resolve
    /// to themselves when present in `mounted_banks` and fall back to [`Self::Base`] when absent.
    #[must_use]
    pub fn resolve_runtime_bank(self, mounted_banks: &BTreeSet<Self>) -> Self {
        if mounted_banks.contains(&self) {
            return self;
        }
        match self {
            Self::ThinkingStance
            | Self::ModePlan(_)
            | Self::ExoRole(_)
            | Self::ExoPlan(_)
            | Self::ExoPayload(_)
            | Self::PrefillSegment(_) => Self::Base,
            Self::Base | Self::OrientTrunk | Self::ModePayload(_) => self,
        }
    }

    #[must_use]
    pub const fn const_eq(self, other: Self) -> bool {
        const fn mode_eq(a: Mode, b: Mode) -> bool {
            matches!(
                (a, b),
                (Mode::Probe, Mode::Probe)
                    | (Mode::Read, Mode::Read)
                    | (Mode::Ask, Mode::Ask)
                    | (Mode::Write, Mode::Write)
                    | (Mode::Result, Mode::Result)
                    | (Mode::Abstain, Mode::Abstain)
            )
        }
        match (self, other) {
            (Self::Base, Self::Base) | (Self::OrientTrunk, Self::OrientTrunk) | (Self::ThinkingStance, Self::ThinkingStance) => true,
            (Self::ModePlan(a), Self::ModePlan(b))
            | (Self::ModePayload(a), Self::ModePayload(b)) => mode_eq(a, b),
            (Self::ExoRole(a), Self::ExoRole(b)) => a.const_eq(b),
            (Self::ExoPlan(a), Self::ExoPlan(b)) | (Self::ExoPayload(a), Self::ExoPayload(b)) => {
                a.const_eq(b)
            }
            (Self::PrefillSegment(a), Self::PrefillSegment(b)) => matches!(
                (a, b),
                (PrefillSegmentKind::Schema, PrefillSegmentKind::Schema)
                    | (PrefillSegmentKind::User, PrefillSegmentKind::User)
                    | (PrefillSegmentKind::ToolObs, PrefillSegmentKind::ToolObs)
                    | (PrefillSegmentKind::ToolObsError, PrefillSegmentKind::ToolObsError)
            ),
            (Self::Base, _)
            | (Self::ThinkingStance, _)
            | (Self::OrientTrunk, _)
            | (Self::ModePlan(_), _)
            | (Self::ModePayload(_), _)
            | (Self::ExoRole(_), _)
            | (Self::ExoPlan(_), _)
            | (Self::ExoPayload(_), _)
            | (Self::PrefillSegment(_), _) => false,
        }
    }

    /// Parse a wire bank key (`"Base"`, `"OrientTrunk"`, `"ModePlan:Read"`, `"ModePayload:Read"`,
    /// `"ExoRole:implementer"`, `"ExoPayload:rg"`, `"Prefill:Schema"`, `"Prefill:ToolObsError"`) into [`CartridgeBank`].
    #[must_use]
    pub fn from_wire_key(raw: &str) -> Option<Self> {
        match raw {
            "Base" => return Some(Self::Base),
            "ThinkingStance" => return Some(Self::ThinkingStance),
            "OrientTrunk" => return Some(Self::OrientTrunk),
            _ => {}
        }
        let (namespace, _) = raw.split_once(':')?;
        let exact = |bank: &Self| bank.wire_key() == raw;
        match namespace {
            "ModePlan" => Mode::ALL.into_iter().map(Self::ModePlan).find(exact),
            "ModePayload" => Mode::ALL.into_iter().map(Self::ModePayload).find(exact),
            "ExoPlan" => ExoChannel::ALL.into_iter().map(Self::ExoPlan).find(exact),
            "ExoPayload" => ExoChannel::ALL
                .into_iter()
                .map(Self::ExoPayload)
                .find(exact),
            "ExoRole" => ExoRoleStance::ALL
                .into_iter()
                .map(Self::ExoRole)
                .find(exact),
            "Prefill" => PrefillSegmentKind::ALL
                .into_iter()
                .map(Self::PrefillSegment)
                .find(exact),
            _ => None,
        }
    }
}

/// First-class slot mounting policy (`PermanentStatic` vs `DynamicBank(CartridgeBank)`),
/// keeping permanent static MLP widening distinct from deterministic host-phase bank switching
/// across compilation, verification, serialization, and runtime execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum MountPolicy {
    /// Permanently mounted across all tokens and all dynamic banks (`"UnifiedStatic"`).
    PermanentStatic,
    /// Dynamically mounted when the given [`CartridgeBank`] is active.
    DynamicBank(CartridgeBank),
}

impl<'de> Deserialize<'de> for MountPolicy {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged, deny_unknown_fields)]
        enum Wire {
            Name(String),
            Dynamic {
                #[serde(rename = "DynamicBank")]
                bank: CartridgeBank,
            },
        }
        match Wire::deserialize(deserializer)? {
            Wire::Name(name) if name == "PermanentStatic" => Ok(Self::PermanentStatic),
            Wire::Dynamic { bank } => Ok(Self::DynamicBank(bank)),
            Wire::Name(name) => Err(serde::de::Error::custom(format!(
                "unknown mount policy {name:?}"
            ))),
        }
    }
}

impl MountPolicy {
    #[must_use]
    pub const fn mode_plan(mode: Mode) -> Self {
        Self::DynamicBank(CartridgeBank::ModePlan(mode))
    }

    #[must_use]
    pub const fn exo_role(role: ExoRoleStance) -> Self {
        Self::DynamicBank(CartridgeBank::ExoRole(role))
    }

    #[must_use]
    pub const fn prefill_segment(seg: PrefillSegmentKind) -> Self {
        Self::DynamicBank(CartridgeBank::PrefillSegment(seg))
    }

    /// Canonical runtime wire key (`"UnifiedStatic"`, `"Base"`, `"OrientTrunk"`, `"ModePlan:<Mode>"`,
    /// `"ModePayload:<Mode>"`, `"ExoRole:<stance>"`, `"Prefill:<Segment>"`).
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::PermanentStatic => "UnifiedStatic",
            Self::DynamicBank(bank) => bank.wire_key(),
        }
    }

    /// True iff two [`MountPolicy`] values can be physically co-mounted on the same token forward pass.
    #[must_use]
    pub const fn co_mounted_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::PermanentStatic, _) | (_, Self::PermanentStatic) => true,
            (Self::DynamicBank(a), Self::DynamicBank(b)) => a.const_eq(b),
        }
    }

    /// Parse a canonical wire bank/mount key into `(MountPolicy, PenOwner)`.
    pub fn from_wire_key(raw: &str) -> Option<(Self, PenOwner)> {
        if raw == Self::PermanentStatic.wire_key() {
            return Some((Self::PermanentStatic, PenOwner::HarnessPen));
        }
        let bank = CartridgeBank::from_wire_key(raw)?;
        Some((Self::DynamicBank(bank), bank.default_pen_owner()))
    }
}

impl fmt::Display for CartridgeBank {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

impl fmt::Display for MountPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

/// Wire-string serialized wrapper around [`CartridgeBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WireBankKey(pub CartridgeBank);

impl WireBankKey {
    #[inline]
    #[must_use]
    pub const fn bank(self) -> CartridgeBank {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0.wire_key()
    }
}

impl From<CartridgeBank> for WireBankKey {
    fn from(bank: CartridgeBank) -> Self {
        Self(bank)
    }
}

impl fmt::Display for WireBankKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.wire_key())
    }
}

impl std::str::FromStr for WireBankKey {
    type Err = crate::CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        CartridgeBank::from_wire_key(raw).map(Self).ok_or_else(|| {
            crate::CoreProtocolError::BoundaryViolation(format!(
                "invalid CartridgeBank wire key: {raw:?}"
            ))
        })
    }
}

/// Dynamic non-`Base` cartridge bank (`|Type| == |ValidStates| - {Base}`), making it a compile-time
/// error to target `CartridgeBank::Base` in dynamic slot compilation (`run_inkling_compile_d1_bundle`,
/// `D1BundleCompileOptions`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "CartridgeBank", into = "CartridgeBank")]
pub enum NonBaseCartridgeBank {
    OrientTrunk,
    /// Qwen Post opening and free thinking through the closing delimiter.
    ThinkingStance,
    ModePlan(Mode),
    ModePayload(Mode),
    ExoRole(ExoRoleStance),
    ExoPlan(ExoChannel),
    ExoPayload(ExoChannel),
    PrefillSegment(PrefillSegmentKind),
}

impl NonBaseCartridgeBank {
    #[inline]
    #[must_use]
    pub const fn as_cartridge_bank(self) -> CartridgeBank {
        match self {
            Self::OrientTrunk => CartridgeBank::OrientTrunk,
            Self::ThinkingStance => CartridgeBank::ThinkingStance,
            Self::ModePlan(m) => CartridgeBank::ModePlan(m),
            Self::ModePayload(m) => CartridgeBank::ModePayload(m),
            Self::ExoRole(r) => CartridgeBank::ExoRole(r),
            Self::ExoPlan(ch) => CartridgeBank::ExoPlan(ch),
            Self::ExoPayload(ch) => CartridgeBank::ExoPayload(ch),
            Self::PrefillSegment(seg) => CartridgeBank::PrefillSegment(seg),
        }
    }

    #[inline]
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        self.as_cartridge_bank().wire_key()
    }
}

impl TryFrom<CartridgeBank> for NonBaseCartridgeBank {
    type Error = crate::CoreProtocolError;

    fn try_from(bank: CartridgeBank) -> Result<Self, Self::Error> {
        match bank {
            CartridgeBank::Base => Err(crate::CoreProtocolError::BoundaryViolation(
                "CartridgeBank::Base is not a dynamic compilable bank".to_string(),
            )),
            CartridgeBank::OrientTrunk => Ok(Self::OrientTrunk),
            CartridgeBank::ThinkingStance => Ok(Self::ThinkingStance),
            CartridgeBank::ModePlan(m) => Ok(Self::ModePlan(m)),
            CartridgeBank::ModePayload(m) => Ok(Self::ModePayload(m)),
            CartridgeBank::ExoRole(r) => Ok(Self::ExoRole(r)),
            CartridgeBank::ExoPlan(ch) => Ok(Self::ExoPlan(ch)),
            CartridgeBank::ExoPayload(ch) => Ok(Self::ExoPayload(ch)),
            CartridgeBank::PrefillSegment(seg) => Ok(Self::PrefillSegment(seg)),
        }
    }
}

impl From<NonBaseCartridgeBank> for CartridgeBank {
    #[inline]
    fn from(bank: NonBaseCartridgeBank) -> Self {
        bank.as_cartridge_bank()
    }
}

impl std::str::FromStr for NonBaseCartridgeBank {
    type Err = crate::CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let bank = CartridgeBank::from_wire_key(raw).ok_or_else(|| {
            crate::CoreProtocolError::BoundaryViolation(format!(
                "unrecognized CartridgeBank wire key {raw:?}"
            ))
        })?;
        Self::try_from(bank)
    }
}

impl fmt::Display for NonBaseCartridgeBank {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn bank_and_mount_decoders_accept_only_their_emitted_keys() {
        let banks = [CartridgeBank::Base, CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk]
            .into_iter()
            .chain(
                Mode::ALL
                    .into_iter()
                    .flat_map(|m| [CartridgeBank::ModePlan(m), CartridgeBank::ModePayload(m)]),
            )
            .chain(
                ExoChannel::ALL
                    .into_iter()
                    .flat_map(|c| [CartridgeBank::ExoPlan(c), CartridgeBank::ExoPayload(c)]),
            )
            .chain(ExoRoleStance::ALL.into_iter().map(CartridgeBank::ExoRole))
            .chain(PrefillSegmentKind::ALL.map(CartridgeBank::PrefillSegment));
        for bank in banks {
            let key = json!(bank.wire_key());
            assert_eq!(to_value(bank).unwrap(), key);
            assert_eq!(from_value::<CartridgeBank>(key.clone()).unwrap(), bank);
            assert_eq!(from_value::<WireBankKey>(key.clone()).unwrap().bank(), bank);
            let dynamic = from_value::<NonBaseCartridgeBank>(key.clone());
            assert_eq!(dynamic.ok(), NonBaseCartridgeBank::try_from(bank).ok());
            let policy = MountPolicy::DynamicBank(bank);
            let encoded = json!({"DynamicBank": key});
            assert_eq!(to_value(policy).unwrap(), encoded);
            assert_eq!(from_value::<MountPolicy>(encoded).unwrap(), policy);
            assert_eq!(
                MountPolicy::from_wire_key(bank.wire_key()),
                Some((policy, bank.default_pen_owner()))
            );
        }
        let permanent = MountPolicy::PermanentStatic;
        assert_eq!(
            from_value::<MountPolicy>(to_value(permanent).unwrap()).unwrap(),
            permanent
        );
        assert_eq!(
            MountPolicy::from_wire_key(permanent.wire_key()),
            Some((permanent, PenOwner::HarnessPen))
        );
        for invalid in [
            json!(" ExoRole:reviewer"),
            json!("exo_role:reviewer"),
            json!("Role:reviewer"),
            json!("ExoRole:specTester"),
            json!("ModePlan:READ"),
            json!("exopayload:rg"),
            json!("prefill:user"),
            json!("Base "),
            json!({"ModePayload":"Read"}),
            json!({"RoleStance":"implementer"}),
            json!({"PrefillSegment":"Schema"}),
        ] {
            assert!(
                from_value::<CartridgeBank>(invalid.clone()).is_err(),
                "{invalid}"
            );
            assert!(
                from_value::<WireBankKey>(invalid.clone()).is_err(),
                "{invalid}"
            );
            assert!(
                from_value::<NonBaseCartridgeBank>(invalid.clone()).is_err(),
                "{invalid}"
            );
            assert!(
                from_value::<MountPolicy>(json!({"DynamicBank":invalid})).is_err(),
                "{invalid}"
            );
        }
        for invalid in [
            json!({"PermanentStatic":null}),
            json!({"DynamicBank":"Base","extra":false}),
            json!({"ModePlan":"Read"}),
            json!("UnifiedStatic"),
            json!("permanentstatic"),
        ] {
            assert!(
                from_value::<MountPolicy>(invalid.clone()).is_err(),
                "{invalid}"
            );
        }
    }
}
