//! Strongly-typed layer, loop-visit, token, and slot coordinate primitives (`ADR-03`).

mod loop_topology;
#[cfg(any(test, feature = "proptest-support"))]
pub mod proptest_support;
mod site_map;
mod slot_types;

pub use loop_topology::{
    CoordError, LoopSiteCoord, RecurrentLoopTopology, VisitIndex, VisitStepIndex,
    MAX_WIRE_VISIT_INDEX,
};
pub use site_map::{
    banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site,
    parse_canonical_layer_key, parse_canonical_site_key, CanonicalLayerMapWire,
    CanonicalSiteMapWire, LayerMap, SiteMap, MAX_WIRE_LAYER_INDEX,
};
pub use slot_types::{
    BaseIntermediateSize, CaptureValues, CapturedLayerState, LayerIndex, PhysicalSlotIndex,
    RelativeSlotOffset, TokenId,
};
