//! First-class `EpistemicBus` handle & leaf-fusion combinators (`.stamp`, `.stamp_neg`, `.read`)
//! replacing monolithic `CircuitFrame::EpistemicBridge` (`ir::epistemic_bus`).

pub(crate) mod check;

use crate::discovery::epistemic::ops::IntoEpistemicProjection;
use crate::discovery::gqa_bus::{EpistemicAxis, EpistemicProjection};
use crate::error::V2CompilerError;
use crate::ir::gqa::{GqaWindow, NonEmptyHeads};
use crate::ir::handles::{short_file, TriggerHandle};
use portia_arch::ir_id::{EpistemicBusId, IrScope};
use crate::ir::organ::Organ;
use crate::ir::{Circuit, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use portia_core::LayerIndex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::num::NonZeroU64;
use std::panic::Location;

/// Explicit orientation sign (`+1` vs `-1`) on an [`Organ::EpistemicStamp`] leaf, enabling
/// multi-bank bipolar stamping (e.g. `+Provenance` in `Prefill:ToolObs` and `-Provenance` in `Prefill:User`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Sign {
    Pos,
    Neg,
}

impl Sign {
    #[inline]
    #[must_use]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Pos => 1.0,
            Self::Neg => -1.0,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct RawEpistemicBus {
    key: EpistemicBusId,
    window: GqaWindow,
    symbolic_copy_heads: NonEmptyHeads,
}

/// Hygienic shared codebook channel binding [`Organ::EpistemicStamp`] and [`Organ::EpistemicRead`]
/// leaves across banks, scopes, and `.inhibits(...)` trees without breaking distributive laws.
#[derive(Clone)]
pub struct EpistemicBus {
    pub(crate) id: EpistemicBusId,
    window: GqaWindow,
    symbolic_copy_heads: NonEmptyHeads,
    origin_file: &'static str,
    origin_line: u32,
}

impl EpistemicBus {
    #[track_caller]
    #[must_use]
    pub fn new(window: GqaWindow, symbolic_copy_heads: NonEmptyHeads) -> Self {
        let loc = Location::caller();
        Self {
            id: EpistemicBusId::new_local(),
            window,
            symbolic_copy_heads,
            origin_file: loc.file(),
            origin_line: loc.line(),
        }
    }

    /// Construct a call-to-call deterministic [`EpistemicBus`] for pure recipe elaboration and
    /// compact wire plan reconstruction (`origin_line == 0`).
    #[must_use]
    pub fn deterministic_bus(
        id: NonZeroU64,
        window: GqaWindow,
        symbolic_copy_heads: NonEmptyHeads,
    ) -> Self {
        Self::in_scope(IrScope::recipe("portia.sql.scale.v1"), id, window, symbolic_copy_heads)
    }

    pub const fn in_scope(scope: IrScope, symbol: NonZeroU64, window: GqaWindow, symbolic_copy_heads: NonEmptyHeads) -> Self {
        Self { id: EpistemicBusId::recipe(scope, symbol), window, symbolic_copy_heads, origin_file: "<recipe>", origin_line: 0 }
    }

    #[inline]
    #[must_use]
    pub const fn id(&self) -> EpistemicBusId {
        self.id
    }

    #[inline]
    #[must_use]
    pub const fn window(&self) -> GqaWindow {
        self.window
    }

    #[inline]
    #[must_use]
    pub const fn host_mlp_layer(&self) -> LayerIndex {
        self.window.upstream_mlp()
    }

    #[inline]
    #[must_use]
    pub fn symbolic_copy_heads(&self) -> &NonEmptyHeads {
        &self.symbolic_copy_heads
    }

    pub(crate) fn with_upstream(&self, host: LayerIndex) -> Result<Self, V2CompilerError> {
        Ok(Self { window: GqaWindow::new(host, self.window.target_gqa())?, ..self.clone() })
    }

    /// Emit a positive (`+tag`) `W_K` stamp leaf on `axis` driven by `trigger` (`Locus` or `Axis`).
    #[must_use]
    pub fn stamp(
        &self,
        axis: EpistemicAxis,
        trigger: impl Into<TriggerHandle>,
        angle: ChordalAngleRad,
    ) -> Circuit {
        Circuit::wire(WireLeaf::new(
            trigger.into(),
            Organ::EpistemicStamp {
                bus: self.clone(),
                axis,
                polarity_sign: Sign::Pos,
                angle,
            },
        ))
    }

    /// Emit a negated (`-tag`) `W_K` stamp leaf on `axis` driven by `trigger` (`Locus` or `Axis`).
    #[must_use]
    pub fn stamp_neg(
        &self,
        axis: EpistemicAxis,
        trigger: impl Into<TriggerHandle>,
        angle: ChordalAngleRad,
    ) -> Circuit {
        Circuit::wire(WireLeaf::new(
            trigger.into(),
            Organ::EpistemicStamp {
                bus: self.clone(),
                axis,
                polarity_sign: Sign::Neg,
                angle,
            },
        ))
    }

    /// Emit a `W_Q` reader leaf projecting `projection` (`EpistemicAxis` or validated `EpistemicProjection`).
    #[must_use]
    pub fn read(
        &self,
        projection: impl Into<EpistemicProjection>,
        trigger: impl Into<TriggerHandle>,
        angle: ChordalAngleRad,
    ) -> Circuit {
        Circuit::wire(WireLeaf::new(
            trigger.into(),
            Organ::EpistemicRead {
                bus: self.clone(),
                projection: projection.into(),
                angle,
            },
        ))
    }

    /// Fallible `W_Q` reader constructor validating arbitrary `EpistemicWeights` linear combinations.
    pub fn try_read(
        &self,
        weights: impl IntoEpistemicProjection,
        trigger: impl Into<TriggerHandle>,
        angle: ChordalAngleRad,
    ) -> Result<Circuit, V2CompilerError> {
        let projection = weights.into_epistemic_projection()?;
        Ok(self.read(projection, trigger, angle))
    }
}

impl PartialEq for EpistemicBus {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.window == other.window
            && self.symbolic_copy_heads == other.symbolic_copy_heads
    }
}

impl Eq for EpistemicBus {}

impl std::hash::Hash for EpistemicBus {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.window.hash(state);
        self.symbolic_copy_heads.hash(state);
    }
}

impl fmt::Display for EpistemicBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.origin_line == 0 {
            write!(
                f,
                "{}@L{}->L{}",
                self.id,
                self.window.upstream_mlp(),
                self.window.target_gqa()
            )
        } else {
            write!(
                f,
                "{}@{}:{}",
                self.id,
                short_file(self.origin_file),
                self.origin_line
            )
        }
    }
}

impl fmt::Debug for EpistemicBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EpistemicBus({self})")
    }
}

impl Serialize for EpistemicBus {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawEpistemicBus {
            key: self.id,
            window: self.window,
            symbolic_copy_heads: self.symbolic_copy_heads.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EpistemicBus {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawEpistemicBus::deserialize(deserializer)?;
        Ok(Self {
            id: raw.key,
            window: raw.window,
            symbolic_copy_heads: raw.symbolic_copy_heads,
            origin_file: "<wire>",
            origin_line: 0,
        })
    }
}

pub use portia_arch::wire::audit::bridge::EpistemicBridgeAudit;
