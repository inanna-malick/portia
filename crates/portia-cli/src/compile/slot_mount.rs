//! Mount-target and slot-span newtypes parsed **once** at the JSON boundary
//! (`compile::slot_mount`).
//!
//! Two option-bags disappear here: `bank_name: String` (re-parsed into `(MountPolicy, PenOwner)`
//! at ten call sites, each of which could fail on every use) and the free `slot_lo`/`slot_hi`
//! `usize` pair (whose only legal widths — `1` and `2` — had to be re-checked at every reader).

use portia_compiler::wire::parse_mount_policy_and_pen;
use portia_core::{PenOwner, MountPolicy};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// A cartridge bank key, already resolved to its [`MountPolicy`] and [`PenOwner`].
///
/// `Serialize`s as the bare wire key, so JSON keeps `{"bank_name": "OrientTrunk"}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountTarget {
    policy: MountPolicy,
    pen_owner: PenOwner,
}

impl MountTarget {
    /// Parse a raw `bank_name` at the boundary; an unknown key is a typed error, not a later `bail!`.
    pub fn parse(bank_name: &str) -> anyhow::Result<Self> {
        let (_, policy, pen_owner) = parse_mount_policy_and_pen(bank_name)?;
        Ok(Self { policy, pen_owner })
    }

    /// Build from an already-resolved policy (derived obligations, tests).
    #[must_use]
    pub fn resolved(policy: MountPolicy) -> Self {
        let pen_owner = parse_mount_policy_and_pen(policy.wire_key())
            .map_or(PenOwner::HarnessPen, |(_, _, pen)| pen);
        Self { policy, pen_owner }
    }

    #[must_use]
    pub const fn policy(&self) -> MountPolicy {
        self.policy
    }

    #[must_use]
    pub const fn pen_owner(&self) -> PenOwner {
        self.pen_owner
    }

    /// Canonical, normalized bank key (`"ModePayload:Read"`, never `" ModePayload:read "`).
    #[must_use]
    pub const fn wire_key(&self) -> &'static str {
        self.policy.wire_key()
    }

    /// Whether this target is the given canonical bank key.
    #[must_use]
    pub fn is_bank(&self, bank_key: &str) -> bool {
        self.wire_key() == bank_key
    }
}

impl fmt::Display for MountTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.wire_key())
    }
}

impl Serialize for MountTarget {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.wire_key())
    }
}

impl<'de> Deserialize<'de> for MountTarget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = MountTarget;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a cartridge bank key (\"OrientTrunk\", \"ModePayload:Read\", …)")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<MountTarget, E> {
                MountTarget::parse(v).map_err(E::custom)
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Physical slot width of one compiled intent rule: a lone slot or a coupled `SO(d)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotSpan {
    Single,
    Pair,
}

impl SlotSpan {
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Pair => 2,
        }
    }

    /// Only `1`- and `2`-wide spans exist; anything else is unrepresentable.
    pub fn try_from_width(width: usize) -> anyhow::Result<Self> {
        match width {
            1 => Ok(Self::Single),
            2 => Ok(Self::Pair),
            other => anyhow::bail!("slot span must be 1 or 2, got {other}"),
        }
    }
}

/// `[lo, lo + span)` physical slot range whose width is a [`SlotSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRange {
    lo: usize,
    span: SlotSpan,
}

impl SlotRange {
    #[must_use]
    pub const fn new(lo: usize, span: SlotSpan) -> Self {
        Self { lo, span }
    }

    #[must_use]
    pub const fn single(lo: usize) -> Self {
        Self::new(lo, SlotSpan::Single)
    }

    #[must_use]
    pub const fn pair(lo: usize) -> Self {
        Self::new(lo, SlotSpan::Pair)
    }

    /// Parse the flat `(slot_lo, slot_hi)` pair, rejecting every width but `1` and `2`.
    pub fn try_new(lo: usize, hi: usize) -> anyhow::Result<Self> {
        if hi <= lo {
            anyhow::bail!("slot range must be non-empty, got [{lo}..{hi})");
        }
        Ok(Self::new(lo, SlotSpan::try_from_width(hi - lo)?))
    }

    #[must_use]
    pub const fn lo(self) -> usize {
        self.lo
    }

    #[must_use]
    pub const fn hi(self) -> usize {
        self.lo + self.span.width()
    }

    #[must_use]
    pub const fn span(self) -> SlotSpan {
        self.span
    }

    #[must_use]
    pub const fn width(self) -> usize {
        self.span.width()
    }

    /// Re-anchor the range at `lo`, preserving its span.
    pub const fn moved_to(self, lo: usize) -> Self {
        Self { lo, span: self.span }
    }
}

impl Serialize for SlotRange {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("slot_lo", &self.lo)?;
        map.serialize_entry("slot_hi", &self.hi())?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for SlotRange {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RangeVisitor;

        impl<'de> Visitor<'de> for RangeVisitor {
            type Value = SlotRange;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the flat {slot_lo, slot_hi} slot-range pair")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<SlotRange, A::Error> {
                let (mut lo, mut hi) = (None, None);
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "slot_lo" => lo = Some(map.next_value()?),
                        "slot_hi" => hi = Some(map.next_value()?),
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                let (lo, hi) = match (lo, hi) {
                    (Some(lo), Some(hi)) => (lo, hi),
                    _ => return Err(de::Error::custom("slot range requires `slot_lo` and `slot_hi`")),
                };
                SlotRange::try_new(lo, hi).map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_map(RangeVisitor)
    }
}
