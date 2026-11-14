//! First-class `EpistemicBus` handle & leaf-fusion combinators (`.stamp`, `.stamp_neg`, `.read`)
//! replacing monolithic `CircuitFrame::EpistemicBridge` (`ir::epistemic_bus`).

use crate::discovery::epistemic_ops::IntoEpistemicProjection;
use crate::discovery::gqa_bus::{EpistemicAxis, EpistemicProjection};
use crate::error::V2CompilerError;
use crate::ir::gqa_window::{GqaWindow, NonEmptyHeads};
use crate::ir::handles::{mint_nonzero_id, short_file, TriggerHandle};
use crate::ir::symbol_table::{intern_or_mint_bus_id, record_bus_id_in_scope};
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
    key: String,
    window: GqaWindow,
    symbolic_copy_heads: NonEmptyHeads,
}

/// Hygienic shared codebook channel binding [`Organ::EpistemicStamp`] and [`Organ::EpistemicRead`]
/// leaves across banks, scopes, and `.inhibits(...)` trees without breaking distributive laws.
#[derive(Clone)]
pub struct EpistemicBus {
    id: NonZeroU64,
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
            id: mint_nonzero_id(),
            window,
            symbolic_copy_heads,
            origin_file: loc.file(),
            origin_line: loc.line(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn id(&self) -> NonZeroU64 {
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
                "bus#{}@L{}->L{}",
                self.id,
                self.window.upstream_mlp(),
                self.window.target_gqa()
            )
        } else {
            write!(
                f,
                "bus#{}@{}:{}",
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
        let key = format!("bus#{}", self.id);
        record_bus_id_in_scope(&key, self.id);
        RawEpistemicBus {
            key,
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
            id: intern_or_mint_bus_id(&raw.key),
            window: raw.window,
            symbolic_copy_heads: raw.symbolic_copy_heads,
            origin_file: "<wire>",
            origin_line: 0,
        })
    }
}

fn default_true() -> bool {
    true
}

/// Mathematical coupling & post-`bf16` leakage audit recorded per lowered [`EpistemicBus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicBridgeAudit {
    pub bridge_name: String,
    pub window: GqaWindow,
    pub axes_stamped: Vec<EpistemicAxis>,
    pub reader_count: usize,
    pub min_matched_qk_gain: f64,
    pub max_cross_axis_crosstalk: f64,
    pub max_wv_leakage: f64,
    #[serde(default)]
    pub max_post_bf16_wv_leakage: f64,
    #[serde(default = "default_true")]
    pub passed: bool,
}

impl EpistemicBridgeAudit {
    /// Verify that the raw post-`bf16` GQA coupling and `W_V` nullspace measurements pass.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        !self.axes_stamped.is_empty()
            && self.reader_count > 0
            && self.min_matched_qk_gain.is_finite()
            && self.min_matched_qk_gain > 0.0
            && self.max_cross_axis_crosstalk.is_finite()
            && self.max_cross_axis_crosstalk < 0.10
            && self.max_wv_leakage.is_finite()
            && self.max_wv_leakage < 0.10
            && self.max_post_bf16_wv_leakage.is_finite()
            && self.max_post_bf16_wv_leakage < 0.10
    }

    #[must_use]
    pub fn with_verdict(mut self) -> Self {
        self.passed = self.check_passed();
        self
    }
}
