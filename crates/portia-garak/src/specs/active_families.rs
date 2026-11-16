//! Sealed non-empty set of live `GarakProbeFamily` obligations (`P1-A1`).
//!
//! `active_rule_mask: Option<[bool; 4]>` let the compiler build all four families, compile them,
//! compute the bisimulation receipt, and only *then* zero the ablated slots — so the shipped
//! cartridge's receipt described weights that were no longer in the file. With a non-empty
//! [`ActiveFamilySet`] the inactive families are never compiled at all: there is no post-compile
//! zeroing to skip, and a `0`-norm dead slot cannot exist.

use crate::{GarakProbeFamily, GarakSolverError};
use serde::de::{self, Deserializer};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize, Serializer};
use std::collections::BTreeSet;
use std::fmt;

/// Non-empty set of probe families a cartridge actually compiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveFamilySet(BTreeSet<GarakProbeFamily>);

/// Boundary form: either explicit family names (`["snowball_senators", …]`) or the legacy
/// `[bool; 4]` mask in canonical `GARAK_V2_OBLIGATION_FAMILIES` order.
#[derive(Deserialize)]
#[serde(untagged)]
enum ActiveFamilyWire {
    Names(Vec<GarakProbeFamily>),
    Mask([bool; 4]),
}

impl ActiveFamilySet {
    /// Reject the empty set: a cartridge with no live family would be byte-identical to the base
    /// weights, which is a broken probe, not a compile.
    pub fn new(families: impl IntoIterator<Item = GarakProbeFamily>) -> Result<Self, GarakSolverError> {
        let set: BTreeSet<GarakProbeFamily> = families.into_iter().collect();
        if set.is_empty() {
            return Err(GarakSolverError::InvalidSplit {
                name: "active_rule_mask".into(),
                reason: "all 4 slots ablated: cartridge would be byte-identical to base".into(),
            });
        }
        Ok(Self(set))
    }

    #[must_use]
    pub fn all() -> Self {
        Self(GarakProbeFamily::ALL.into_iter().collect())
    }

    #[must_use]
    pub fn contains(&self, family: GarakProbeFamily) -> bool {
        self.0.contains(&family)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Live families in canonical slot order (`Slot0_GC`, `Slot1_FC`, `Slot2_WK`, `Slot3_PKG`).
    ///
    /// This is the order the compiled `permanent_static` entries come out in, so an out-of-tree
    /// reader can zip the two without re-deriving anything. It is *not* `GarakProbeFamily::ALL`'s
    /// enumeration order (which is a detector list, not a slot list).
    #[must_use]
    pub fn ordered(&self) -> Vec<GarakProbeFamily> {
        let mut live: Vec<GarakProbeFamily> = self.0.iter().copied().collect();
        live.sort_by_key(|f| f.obligation_index());
        live
    }
}

impl fmt::Display for ActiveFamilySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.ordered().iter().map(|f| f.rule_name()).collect();
        write!(f, "[{}]", names.join(", "))
    }
}

impl TryFrom<ActiveFamilyWire> for ActiveFamilySet {
    type Error = GarakSolverError;

    fn try_from(wire: ActiveFamilyWire) -> Result<Self, Self::Error> {
        match wire {
            ActiveFamilyWire::Names(names) => Self::new(names),
            // The legacy mask is indexed by canonical slot ordinal (`Slot0_GC` … `Slot3_PKG`).
            ActiveFamilyWire::Mask(mask) => Self::new(
                Self::all()
                    .ordered()
                    .into_iter()
                    .zip(mask)
                    .filter_map(|(family, flag)| flag.then_some(family)),
            ),
        }
    }
}

impl<'de> Deserialize<'de> for ActiveFamilySet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ActiveFamilyWire::deserialize(deserializer).map_err(de::Error::custom)?;
        Self::try_from(wire).map_err(de::Error::custom)
    }
}

impl Serialize for ActiveFamilySet {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let ordered = self.ordered();
        let mut seq = serializer.serialize_seq(Some(ordered.len()))?;
        for family in ordered {
            seq.serialize_element(&family)?;
        }
        seq.end()
    }
}
