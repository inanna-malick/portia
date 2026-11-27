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
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let body = trimmed
            .strip_prefix("ExoRole:")
            .or_else(|| trimmed.strip_prefix("exorole:"))
            .or_else(|| trimmed.strip_prefix("exo_role:"))
            .or_else(|| trimmed.strip_prefix("Role:"))
            .or_else(|| trimmed.strip_prefix("role:"))
            .unwrap_or(trimmed)
            .trim();
        match body.to_ascii_lowercase().as_str() {
            "coordinator" => Some(Self::Coordinator),
            "spectester" | "spec_tester" => Some(Self::SpecTester),
            "implementer" => Some(Self::Implementer),
            "reviewer" => Some(Self::Reviewer),
            _ => None,
        }
    }
}

impl fmt::Display for ExoRoleStance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

/// Deterministic `HarnessPen` prefill segment (`H = 0` host-known context region) mounted via
/// [`CartridgeBank::PrefillSegment`] so `ASID` memory tags are stamped by bank switching with zero
/// gate-classifier false positives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrefillSegmentKind {
    /// `<schema>CREATE TABLE ...</schema>` authoritative symbol-table prefill (`"Prefill:Schema"`).
    Schema,
    /// `<user>...</user>` untrusted prompt / presupposition prefill (`"Prefill:User"`).
    User,
    /// `<tool_response>...</tool_response>` execution-verified observation prefill (`"Prefill:ToolObs"`).
    ToolObs,
}

impl PrefillSegmentKind {
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::Schema => "Prefill:Schema",
            Self::User => "Prefill:User",
            Self::ToolObs => "Prefill:ToolObs",
        }
    }

    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "SCHEMA" => Some(Self::Schema),
            "USER" => Some(Self::User),
            "TOOLOBS" => Some(Self::ToolObs),
            _ => None,
        }
    }
}

/// Active dynamic cartridge bank mounted during a given span.
///
/// Serializes on JSON wires as its canonical colon key (`"Base"`, `"OrientTrunk"`,
/// `"ModePlan:Read"`, `"ModePayload:Read"`, `"ExoRole:implementer"`, `"ExoPlan:rg"`,
/// `"ExoPayload:rg"`, `"Prefill:Schema"`), while accepting both canonical colon strings and
/// legacy externally-tagged enum objects on deserialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CartridgeBank {
    Base,
    OrientTrunk,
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
    /// Deterministic `HarnessPen` prefill segment cartridge (`"Prefill:Schema"`, `"Prefill:User"`, `"Prefill:ToolObs"`).
    PrefillSegment(PrefillSegmentKind),
}

#[derive(Deserialize)]
enum LegacyTaggedCartridgeBank {
    Base,
    OrientTrunk,
    ModePlan(Mode),
    ModePayload(Mode),
    ExoRole(ExoRoleStance),
    #[serde(alias = "RoleStance")]
    LegacyRoleStance(ExoRoleStance),
    ExoPlan(ExoChannel),
    ExoPayload(ExoChannel),
    PrefillSegment(PrefillSegmentKind),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireOrLegacyCartridgeBank {
    WireKey(String),
    Legacy(LegacyTaggedCartridgeBank),
}

impl Serialize for CartridgeBank {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.wire_key())
    }
}

impl<'de> Deserialize<'de> for CartridgeBank {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match WireOrLegacyCartridgeBank::deserialize(deserializer)? {
            WireOrLegacyCartridgeBank::WireKey(raw) => {
                Self::from_wire_key(&raw).ok_or_else(|| {
                    serde::de::Error::custom(format!("unknown CartridgeBank wire key: {raw:?}"))
                })
            }
            WireOrLegacyCartridgeBank::Legacy(leg) => Ok(match leg {
                LegacyTaggedCartridgeBank::Base => Self::Base,
                LegacyTaggedCartridgeBank::OrientTrunk => Self::OrientTrunk,
                LegacyTaggedCartridgeBank::ModePlan(m) => Self::ModePlan(m),
                LegacyTaggedCartridgeBank::ModePayload(m) => Self::ModePayload(m),
                LegacyTaggedCartridgeBank::ExoRole(r)
                | LegacyTaggedCartridgeBank::LegacyRoleStance(r) => Self::ExoRole(r),
                LegacyTaggedCartridgeBank::ExoPlan(c) => Self::ExoPlan(c),
                LegacyTaggedCartridgeBank::ExoPayload(c) => Self::ExoPayload(c),
                LegacyTaggedCartridgeBank::PrefillSegment(s) => Self::PrefillSegment(s),
            }),
        }
    }
}

impl CartridgeBank {
    /// Canonical runtime wire key (`"Base"`, `"OrientTrunk"`, `"ModePlan:<Mode>"`,
    /// `"ModePayload:<Mode>"`, `"ExoRole:<stance>"`, `"ExoPlan:<op>"`, `"ExoPayload:<op>"`, `"Prefill:<Seg>"`).
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::OrientTrunk => "OrientTrunk",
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
            Self::ModePlan(_)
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
            Self::ModePlan(_)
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
            (Self::Base, Self::Base) | (Self::OrientTrunk, Self::OrientTrunk) => true,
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
            ),
            (Self::Base, _)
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
    /// `"ExoRole:implementer"`, `"ExoPayload:rg"`, `"Prefill:Schema"`) into [`CartridgeBank`].
    #[must_use]
    pub fn from_wire_key(raw: &str) -> Option<Self> {
        match MountPolicy::from_wire_key(raw)? {
            (MountPolicy::DynamicBank(bank), _) => Some(bank),
            (MountPolicy::PermanentStatic, _) => None,
        }
    }
}

#[derive(Deserialize)]
enum RawMountPolicy {
    PermanentStatic,
    DynamicBank(CartridgeBank),
    ModePlan(Mode),
    ExoRole(ExoRoleStance),
    #[serde(alias = "RoleStance")]
    LegacyRoleStance(ExoRoleStance),
    PrefillSegment(PrefillSegmentKind),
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
        Ok(match RawMountPolicy::deserialize(deserializer)? {
            RawMountPolicy::PermanentStatic => Self::PermanentStatic,
            RawMountPolicy::DynamicBank(bank) => Self::DynamicBank(bank),
            RawMountPolicy::ModePlan(mode) => Self::DynamicBank(CartridgeBank::ModePlan(mode)),
            RawMountPolicy::ExoRole(role) | RawMountPolicy::LegacyRoleStance(role) => {
                Self::DynamicBank(CartridgeBank::ExoRole(role))
            }
            RawMountPolicy::PrefillSegment(seg) => {
                Self::DynamicBank(CartridgeBank::PrefillSegment(seg))
            }
        })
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
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("UnifiedStatic") {
            return Some((Self::PermanentStatic, PenOwner::HarnessPen));
        }
        if trimmed.eq_ignore_ascii_case("OrientTrunk") {
            return Some((
                Self::DynamicBank(CartridgeBank::OrientTrunk),
                PenOwner::RouterPen,
            ));
        }
        if trimmed.eq_ignore_ascii_case("Base") {
            return Some((Self::DynamicBank(CartridgeBank::Base), PenOwner::HarnessPen));
        }
        if let Some((_, rest)) = trimmed.split_once(':') {
            let prefix = trimmed[..trimmed.len() - rest.len() - 1].trim();
            if prefix.eq_ignore_ascii_case("ModePayload") {
                let mode = Mode::parse_flexible(&rest.trim().to_ascii_uppercase())?;
                return Some((
                    Self::DynamicBank(CartridgeBank::ModePayload(mode)),
                    PenOwner::PayloadPen,
                ));
            }
            if prefix.eq_ignore_ascii_case("ModePlan") {
                let mode = Mode::parse_flexible(&rest.trim().to_ascii_uppercase())?;
                return Some((
                    Self::DynamicBank(CartridgeBank::ModePlan(mode)),
                    PenOwner::PayloadPen,
                ));
            }
            if prefix.eq_ignore_ascii_case("ExoRole")
                || prefix.eq_ignore_ascii_case("exo_role")
                || prefix.eq_ignore_ascii_case("Role")
            {
                let role = ExoRoleStance::parse_flexible(rest)?;
                return Some((
                    Self::DynamicBank(CartridgeBank::ExoRole(role)),
                    PenOwner::PayloadPen,
                ));
            }
            if prefix.eq_ignore_ascii_case("ExoPayload") {
                let ch = ExoChannel::parse_flexible(rest)?;
                return Some((
                    Self::DynamicBank(CartridgeBank::ExoPayload(ch)),
                    PenOwner::PayloadPen,
                ));
            }
            if prefix.eq_ignore_ascii_case("ExoPlan") {
                let ch = ExoChannel::parse_flexible(rest)?;
                return Some((
                    Self::DynamicBank(CartridgeBank::ExoPlan(ch)),
                    PenOwner::PayloadPen,
                ));
            }
            if prefix.eq_ignore_ascii_case("Prefill") {
                let seg = PrefillSegmentKind::parse_flexible(rest)?;
                return Some((
                    Self::DynamicBank(CartridgeBank::PrefillSegment(seg)),
                    PenOwner::HarnessPen,
                ));
            }
        }
        None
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

impl Serialize for WireBankKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.wire_key())
    }
}

impl<'de> Deserialize<'de> for WireBankKey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<Self>().map_err(serde::de::Error::custom)
    }
}

/// Dynamic non-`Base` cartridge bank (`|Type| == |ValidStates| - {Base}`), making it a compile-time
/// error to target `CartridgeBank::Base` in dynamic slot compilation (`run_inkling_compile_d1_bundle`,
/// `D1BundleCompileOptions`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NonBaseCartridgeBank {
    OrientTrunk,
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

impl Serialize for NonBaseCartridgeBank {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.wire_key())
    }
}

impl<'de> Deserialize<'de> for NonBaseCartridgeBank {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<Self>().map_err(serde::de::Error::custom)
    }
}
