//! Hygienic opaque geometric handles (`Locus`, `Axis`, `KeySpanLocus`) (`ir::handles`).
//!
//! - [`Locus`]: unipolar `0 / +θ` half-space recognition cone, able to drive any isometric [`Organ`].
//! - [`Axis`]: oriented `-θ / 0 / +θ` ternary dipole, also able to drive any isometric [`Organ`].
//! - [`KeySpanLocus`]: compile-time distinct `t_key < t_cursor` key-span handle for `AttendNaturalKeys`.

pub(crate) mod circuit_serde;
pub(crate) mod document;

pub use self::document::{IrBindings, IrDocument, PlacementSymbols};
pub use portia_arch::ir_id;

use crate::ir::gqa::{GqaWindow, PointerActuation};
use crate::ir::organ::Organ;
use crate::ir::{Circuit, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use portia_arch::ir_id::{AxisId, IrScope, KeySpanId, LocusId};
use portia_core::LayerIndex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::num::NonZeroU64;
use std::panic::Location;
pub(crate) fn short_file(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

macro_rules! impl_opaque_handle_traits {
    ($ty:ident, $id:ident) => {
        impl Default for $ty {
            #[track_caller]
            fn default() -> Self {
                Self::new()
            }
        }
        impl PartialEq for $ty {
            fn eq(&self, other: &Self) -> bool {
                self.id == other.id
            }
        }
        impl Eq for $ty {}
        impl PartialOrd for $ty {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for $ty {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.id.cmp(&other.id)
            }
        }
        impl std::hash::Hash for $ty {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.id.hash(state);
            }
        }
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($ty), "({})"), self)
            }
        }
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.id)?;
                if self.origin_line != 0 {
                    write!(f, "@{}:{}", short_file(self.origin_file), self.origin_line)?;
                }
                Ok(())
            }
        }
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.id.serialize(serializer)
            }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                $id::deserialize(deserializer).map(Self::from_id)
            }
        }
        impl $ty {
            #[track_caller]
            #[must_use]
            pub fn new() -> Self {
                let loc = Location::caller();
                Self {
                    id: $id::new_local(),
                    origin_file: loc.file(),
                    origin_line: loc.line(),
                }
            }
            pub const fn from_id(id: $id) -> Self {
                Self {
                    id,
                    origin_file: "<document>",
                    origin_line: 0,
                }
            }
            pub const fn id(self) -> $id {
                self.id
            }
            pub const fn origin(self) -> (&'static str, u32) {
                (self.origin_file, self.origin_line)
            }
        }
    };
}

/// Unipolar (`0` vs `+θ`) half-space recognition cone handle (`Copy`, zero string literals).
#[derive(Clone, Copy)]
pub struct Locus {
    id: LocusId,
    origin_file: &'static str,
    origin_line: u32,
}

impl Locus {
    pub fn deterministic_wire(symbol: NonZeroU64) -> Self {
        Self::from_id(LocusId::sql_recipe(symbol))
    }
    pub const fn in_scope(scope: IrScope, symbol: NonZeroU64) -> Self {
        Self::from_id(LocusId::recipe(scope, symbol))
    }

    /// Connect this unipolar [`Locus`] (`0 / +θ`) to any isometric 2-slot [`Organ`].
    #[must_use]
    pub fn drives(self, organ: Organ) -> Circuit {
        Circuit::wire(WireLeaf::new(TriggerHandle::Locus(self), organ))
    }

    #[must_use]
    pub fn rotates_to(
        self,
        layer: LayerIndex,
        target_dir: Vec<f64>,
        angle: ChordalAngleRad,
    ) -> Circuit {
        self.drives(Organ::ResidualRotation {
            layer,
            target_dir,
            angle,
        })
    }

    #[must_use]
    pub fn steers_pointer(
        self,
        window: GqaWindow,
        actuation: PointerActuation,
        angle: ChordalAngleRad,
    ) -> Circuit {
        self.drives(Organ::SubmergedPointer {
            window,
            actuation,
            angle,
        })
    }
}

/// Oriented (`-θ / 0 / +θ`) ternary dipole handle able to drive any isometric 2-slot [`Organ`].
#[derive(Clone, Copy)]
pub struct Axis {
    id: AxisId,
    origin_file: &'static str,
    origin_line: u32,
}

impl Axis {
    /// Connect this bipolar [`Axis`] (`-θ / 0 / +θ`) to any isometric 2-slot [`Organ`].
    #[must_use]
    pub fn drives(self, organ: Organ) -> Circuit {
        Circuit::wire(WireLeaf::new(TriggerHandle::Axis(self), organ))
    }

    #[must_use]
    pub fn forks(self, layer: LayerIndex, target_dir: Vec<f64>, angle: ChordalAngleRad) -> Circuit {
        self.drives(Organ::ResidualRotation {
            layer,
            target_dir,
            angle,
        })
    }

    #[must_use]
    pub fn steers_pointer(
        self,
        window: GqaWindow,
        actuation: PointerActuation,
        angle: ChordalAngleRad,
    ) -> Circuit {
        self.drives(Organ::SubmergedPointer {
            window,
            actuation,
            angle,
        })
    }
}

/// Compile-time distinct natural-key span handle (`t_key < t_cursor`) for `AttendNaturalKeys`.
#[derive(Clone, Copy)]
pub struct KeySpanLocus {
    id: KeySpanId,
    origin_file: &'static str,
    origin_line: u32,
}

impl_opaque_handle_traits!(Locus, LocusId);
impl_opaque_handle_traits!(Axis, AxisId);
impl_opaque_handle_traits!(KeySpanLocus, KeySpanId);

/// Unified opaque trigger handle (`Locus` or `Axis`) driving any isometric 2-slot [`Organ`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TriggerHandle {
    Locus(Locus),
    Axis(Axis),
}

impl fmt::Display for TriggerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Locus(l) => write!(f, "{l}"),
            Self::Axis(a) => write!(f, "{a}"),
        }
    }
}

impl From<Locus> for TriggerHandle {
    fn from(value: Locus) -> Self {
        Self::Locus(value)
    }
}

impl From<Axis> for TriggerHandle {
    fn from(value: Axis) -> Self {
        Self::Axis(value)
    }
}
