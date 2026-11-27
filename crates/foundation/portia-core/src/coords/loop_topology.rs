//! Recurrent loop-visit coordinates (`VisitIndex`, `VisitStepIndex`, `LoopSiteCoord`) and
//! `const fn` `RecurrentLoopTopology::INKLING_2_MINI_3PASS` bijection (`ADR-03`, `ADR-10`).

use super::site_map::{parse_canonical_site_key, MAX_WIRE_LAYER_INDEX};
use super::slot_types::LayerIndex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// Exclusive upper bound on valid wire loop-visit indices (`0 .. MAX_WIRE_VISIT_INDEX`).
pub const MAX_WIRE_VISIT_INDEX: usize = 64;

/// Typed coordinate validation and canonical wire-key parsing error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoordError {
    #[error("empty coordinate key \"\" (expected canonical decimal layer in 0..{MAX_WIRE_LAYER_INDEX} or \"layer@visit\")")]
    EmptyKey,
    #[error("non-canonical coordinate key {raw:?}: {detail}")]
    InvalidSyntax { raw: String, detail: String },
    #[error("non-canonical leading-zero coordinate key {raw:?}")]
    LeadingZero { raw: String },
    #[error("redundant @0 visit suffix in {raw:?} (serialize visit 0 as bare layer key)")]
    RedundantZeroVisit { raw: String },
    #[error("layer key {layer} out of range (expected < {max})")]
    LayerOutOfRange { layer: usize, max: usize },
    #[error("visit index {visit} out of range (expected < {max})")]
    VisitOutOfRange { visit: usize, max: usize },
    #[error("unrolled visit step {step} out of range (expected < {total_steps})")]
    StepOutOfRange { step: usize, total_steps: usize },
    #[error("coordinate {coord} is invalid for recurrent topology ({detail})")]
    InvalidSiteForTopology { coord: LoopSiteCoord, detail: String },
    #[error("duplicate coordinate key {raw:?} for {coord}")]
    DuplicateSiteKey { raw: String, coord: LoopSiteCoord },
    #[error("duplicate bank key {bank} in banks map")]
    DuplicateBankKey { bank: String },
}

/// Zero-based loop-pass index at a physical layer (`0` on non-looped prelude/coda or pass 0;
/// `0, 1, 2` across `Inkling-2-Mini`'s 3-pass middle loop).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VisitIndex(pub usize);

impl VisitIndex {
    pub const ZERO: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for VisitIndex {
    #[inline]
    fn from(index: usize) -> Self {
        Self(index)
    }
}

impl From<VisitIndex> for usize {
    #[inline]
    fn from(index: VisitIndex) -> Self {
        index.0
    }
}

impl fmt::Display for VisitIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unrolled forward-execution visit step index (`0 .. total_visit_steps`, e.g. `0 .. 48` on
/// `Inkling-2-Mini`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VisitStepIndex(pub usize);

impl VisitStepIndex {
    #[inline]
    #[must_use]
    pub const fn new(step: usize) -> Self {
        Self(step)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for VisitStepIndex {
    #[inline]
    fn from(step: usize) -> Self {
        Self(step)
    }
}

impl From<VisitStepIndex> for usize {
    #[inline]
    fn from(step: VisitStepIndex) -> Self {
        step.0
    }
}

impl fmt::Display for VisitStepIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// First-class `(layer, visit)` coordinate (`ADR-03`).
///
/// Serializes `visit == 0` as `"22"` (100% byte-compatible with shipped Qwen `LayerMap` JSON)
/// and `visit >= 1` as `"17@2"`, rejecting `"17@0"` fail-closed on deserialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoopSiteCoord {
    pub layer: LayerIndex,
    pub visit: VisitIndex,
}

impl LoopSiteCoord {
    #[inline]
    #[must_use]
    pub const fn new(layer: LayerIndex, visit: VisitIndex) -> Self {
        Self { layer, visit }
    }

    /// Non-recurrent or first-pass site (`visit == 0`).
    #[inline]
    #[must_use]
    pub const fn from_layer(layer: LayerIndex) -> Self {
        Self {
            layer,
            visit: VisitIndex::ZERO,
        }
    }

    /// Canonical wire string (`"22"` when `visit == 0`, `"17@2"` when `visit >= 1`).
    #[must_use]
    pub fn to_wire_key(self) -> String {
        if self.visit.0 == 0 {
            self.layer.0.to_string()
        } else {
            format!("{}@{}", self.layer.0, self.visit.0)
        }
    }
}

impl From<LayerIndex> for LoopSiteCoord {
    #[inline]
    fn from(layer: LayerIndex) -> Self {
        Self::from_layer(layer)
    }
}

impl fmt::Display for LoopSiteCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.visit.0 == 0 {
            write!(f, "{}", self.layer.0)
        } else {
            write!(f, "{}@{}", self.layer.0, self.visit.0)
        }
    }
}

impl FromStr for LoopSiteCoord {
    type Err = CoordError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_canonical_site_key(s)
    }
}

impl Serialize for LoopSiteCoord {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_wire_key())
    }
}

impl<'de> Deserialize<'de> for LoopSiteCoord {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        parse_canonical_site_key(&raw).map_err(serde::de::Error::custom)
    }
}

/// Recurrent prelude + middle-loop + coda transformer topology (`ADR-03`, `ADR-10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RecurrentLoopTopology {
    pub prelude_layers: usize,
    pub loop_layers: usize,
    pub loop_passes: usize,
    pub coda_layers: usize,
}

impl RecurrentLoopTopology {
    /// `thinkingmachines/Inkling-2-Mini` (`0..6` × 1 + `6..18` × 3 + `18..24` × 1 = `48` visits).
    pub const INKLING_2_MINI_3PASS: Self = Self {
        prelude_layers: 6,
        loop_layers: 12,
        loop_passes: 3,
        coda_layers: 6,
    };

    /// Construct a feed-forward (non-looped) `num_layers`-block topology (`loop_passes = 1`).
    #[inline]
    #[must_use]
    pub const fn feed_forward(num_layers: usize) -> Self {
        Self {
            prelude_layers: num_layers,
            loop_layers: 0,
            loop_passes: 1,
            coda_layers: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn total_physical_layers(&self) -> usize {
        self.prelude_layers + self.loop_layers + self.coda_layers
    }

    #[inline]
    #[must_use]
    pub const fn total_visit_steps(&self) -> usize {
        self.prelude_layers + (self.loop_layers * self.loop_passes) + self.coda_layers
    }

    /// Map an unrolled `VisitStepIndex` (`0 .. total_visit_steps`) to `(layer, visit)`.
    #[must_use]
    pub const fn step_to_site(&self, step: VisitStepIndex) -> Option<LoopSiteCoord> {
        let s = step.0;
        let loop_span = self.loop_layers * self.loop_passes;
        let total = self.prelude_layers + loop_span + self.coda_layers;
        if s >= total {
            return None;
        }
        if s < self.prelude_layers {
            return Some(LoopSiteCoord::new(LayerIndex(s), VisitIndex(0)));
        }
        let after_prelude = s - self.prelude_layers;
        if after_prelude < loop_span && self.loop_layers > 0 {
            let visit = after_prelude / self.loop_layers;
            let layer = self.prelude_layers + (after_prelude % self.loop_layers);
            return Some(LoopSiteCoord::new(LayerIndex(layer), VisitIndex(visit)));
        }
        let coda_offset = after_prelude - loop_span;
        let layer = self.prelude_layers + self.loop_layers + coda_offset;
        Some(LoopSiteCoord::new(LayerIndex(layer), VisitIndex(0)))
    }

    /// Inverse bijection mapping `(layer, visit)` to `VisitStepIndex` (`0 .. total_visit_steps`).
    #[must_use]
    pub const fn site_to_step(&self, site: LoopSiteCoord) -> Option<VisitStepIndex> {
        let l = site.layer.0;
        let v = site.visit.0;
        let loop_end = self.prelude_layers + self.loop_layers;
        let total_layers = loop_end + self.coda_layers;
        if l >= total_layers {
            return None;
        }
        if l < self.prelude_layers {
            if v == 0 {
                Some(VisitStepIndex(l))
            } else {
                None
            }
        } else if l < loop_end {
            if v < self.loop_passes {
                let step = self.prelude_layers + (v * self.loop_layers) + (l - self.prelude_layers);
                Some(VisitStepIndex(step))
            } else {
                None
            }
        } else if v == 0 {
            let coda_offset = l - loop_end;
            let step = self.prelude_layers + (self.loop_layers * self.loop_passes) + coda_offset;
            Some(VisitStepIndex(step))
        } else {
            None
        }
    }

    /// Map an unrolled `VisitStepIndex` to the HuggingFace `DynamicCache.layers` slot index (`ADR-10`):
    /// - Pass 0 (`prelude` + pass 0 of `loop_layers`): `0 .. prelude + loop_layers` (`v0..17 -> 0..17`),
    /// - Coda (`coda_layers`): `prelude + loop_layers .. total_physical_layers` (`v42..47 -> 18..23`),
    /// - Loop passes `1 .. loop_passes`: appended starting at `total_physical_layers` (`v18..41 -> 24..47`).
    #[must_use]
    pub const fn visit_to_cache_idx(&self, step: VisitStepIndex) -> Option<usize> {
        let s = step.0;
        let loop_span = self.loop_layers * self.loop_passes;
        let total_steps = self.prelude_layers + loop_span + self.coda_layers;
        if s >= total_steps {
            return None;
        }
        let pass0_end = self.prelude_layers + self.loop_layers;
        let loop_steps_end = self.prelude_layers + loop_span;
        let n_layers = self.total_physical_layers();
        if s < pass0_end {
            Some(s)
        } else if s >= loop_steps_end {
            let coda_offset = s - loop_steps_end;
            Some(pass0_end + coda_offset)
        } else {
            let extra_loop_offset = s - pass0_end;
            Some(n_layers + extra_loop_offset)
        }
    }

    /// True on the 8 `Inkling-2-Mini` Global-attention visits (`v5, 11, 17, 23, 29, 35, 41, 47`).
    #[inline]
    #[must_use]
    pub const fn is_inkling2_global_attention_step(step: VisitStepIndex) -> bool {
        step.0 < 48 && (step.0 % 6 == 5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_3pass_bijection_and_cache_index_hold_across_all_48_steps() {
        let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        assert_eq!(topo.total_physical_layers(), 24);
        assert_eq!(topo.total_visit_steps(), 48);

        for raw in 0..48 {
            let step = VisitStepIndex(raw);
            let site = topo.step_to_site(step).expect("valid step");
            assert_eq!(topo.site_to_step(site), Some(step));
        }

        let v41: LoopSiteCoord = "17@2".parse().expect("parse 17@2");
        assert_eq!(topo.site_to_step(v41), Some(VisitStepIndex(41)));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(0)), Some(0));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(17)), Some(17));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(18)), Some(24));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(41)), Some(47));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(42)), Some(18));
        assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(47)), Some(23));
        assert!("17@0".parse::<LoopSiteCoord>().is_err());
    }
}
