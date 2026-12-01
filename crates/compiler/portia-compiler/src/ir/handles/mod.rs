//! Hygienic opaque geometric handles (`Locus`, `Axis`, `KeySpanLocus`) (`ir::handles`).
//!
//! - [`Locus`]: unipolar `0 / +θ` half-space recognition cone, able to drive any isometric [`Organ`].
//! - [`Axis`]: oriented `-θ / 0 / +θ` ternary dipole, also able to drive any isometric [`Organ`].
//! - [`KeySpanLocus`]: compile-time distinct `t_key < t_cursor` key-span handle for `AttendNaturalKeys`.

mod circuit_serde;
pub(crate) mod symbol_table;

pub use self::symbol_table::WireSymbolTable;

use crate::ir::gqa::{GqaWindow, PointerActuation};
use crate::ir::organ::Organ;
use self::symbol_table::with_active_symbol_table;
use crate::ir::{Circuit, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use portia_core::LayerIndex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::num::NonZeroU64;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn mint_nonzero_id() -> NonZeroU64 {
    NonZeroU64::new(NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed)).expect("64-bit counter")
}

pub(crate) fn short_file(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

macro_rules! impl_opaque_handle_traits {
    ($ty:ident, $prefix:literal, $map_field:ident, $intern_method:ident) => {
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
                if self.origin_line == 0 {
                    write!(f, concat!($prefix, "#{}"), self.id)
                } else {
                    write!(
                        f,
                        concat!($prefix, "#{}@{}:{}"),
                        self.id(),
                        short_file(self.origin_file),
                        self.origin_line
                    )
                }
            }
        }
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let default_name = || format!(concat!($prefix, "#{}"), self.id);
                let key = with_active_symbol_table(|opt| match opt {
                    Some(tbl) => tbl.$map_field.name_for(*self, default_name),
                    None => default_name(),
                });
                serializer.serialize_str(&key)
            }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let key = String::deserialize(deserializer)?;
                Ok(with_active_symbol_table(|opt| match opt {
                    Some(tbl) => tbl.$intern_method(&key),
                    None => WireSymbolTable::new().$intern_method(&key),
                }))
            }
        }
    };
}

/// SQL scale recipes carry reproducible numbers. Scoped aliases and Rust-created
/// loci occupy the local namespace even when their numeric portions coincide.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum LocusId {
    Deterministic(NonZeroU64),
    Local(NonZeroU64),
}

impl fmt::Display for LocusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deterministic(id) => write!(f, "{id}"),
            Self::Local(id) => write!(f, "local:{id}"),
        }
    }
}

/// Unipolar (`0` vs `+θ`) half-space recognition cone handle (`Copy`, zero string literals).
#[derive(Clone, Copy)]
pub struct Locus {
    id: LocusId,
    origin_file: &'static str,
    origin_line: u32,
}

impl Locus {
    #[track_caller]
    #[must_use]
    pub fn new() -> Self {
        let loc = Location::caller();
        Self {
            id: LocusId::Local(mint_nonzero_id()),
            origin_file: loc.file(),
            origin_line: loc.line(),
        }
    }

    pub(crate) fn new_wire() -> Self {
        Self {
            id: LocusId::Local(mint_nonzero_id()),
            origin_file: "<wire>",
            origin_line: 0,
        }
    }

    /// Construct the reproducible `locus#N` identity used in scale recipes.
    pub const fn deterministic_wire(id: NonZeroU64) -> Self {
        Self {
            id: LocusId::Deterministic(id),
            origin_file: "<scale_recipe>",
            origin_line: 0,
        }
    }

    /// Diagnostic number. Use the opaque locus itself as the key for linked data.
    #[inline]
    #[must_use]
    pub const fn id(self) -> NonZeroU64 {
        match self.id {
            LocusId::Deterministic(id) | LocusId::Local(id) => id,
        }
    }

    #[inline]
    #[must_use]
    pub const fn origin(self) -> (&'static str, u32) {
        (self.origin_file, self.origin_line)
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
    id: NonZeroU64,
    origin_file: &'static str,
    origin_line: u32,
}

impl Axis {
    #[track_caller]
    #[must_use]
    pub fn new() -> Self {
        let loc = Location::caller();
        Self {
            id: mint_nonzero_id(),
            origin_file: loc.file(),
            origin_line: loc.line(),
        }
    }

    pub(crate) fn new_wire() -> Self {
        Self {
            id: mint_nonzero_id(),
            origin_file: "<wire>",
            origin_line: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn id(self) -> NonZeroU64 {
        self.id
    }

    #[inline]
    #[must_use]
    pub const fn origin(self) -> (&'static str, u32) {
        (self.origin_file, self.origin_line)
    }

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
    id: NonZeroU64,
    origin_file: &'static str,
    origin_line: u32,
}

impl KeySpanLocus {
    #[track_caller]
    #[must_use]
    pub fn new() -> Self {
        let loc = Location::caller();
        Self {
            id: mint_nonzero_id(),
            origin_file: loc.file(),
            origin_line: loc.line(),
        }
    }

    pub(crate) fn new_wire() -> Self {
        Self {
            id: mint_nonzero_id(),
            origin_file: "<wire>",
            origin_line: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn id(self) -> NonZeroU64 {
        self.id
    }

    #[inline]
    #[must_use]
    pub const fn origin(self) -> (&'static str, u32) {
        (self.origin_file, self.origin_line)
    }
}

impl_opaque_handle_traits!(Locus, "locus", loci, locus_for_key);
impl_opaque_handle_traits!(Axis, "axis", axes, axis_for_key);
impl_opaque_handle_traits!(KeySpanLocus, "keyspan", key_spans, key_span_for_key);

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
