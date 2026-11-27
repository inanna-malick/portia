//! Strongly-typed layer, loop-visit, token, episode-step, anchor, expert, slot-span, and VCS
//! coordinate primitives (`ADR-03`, `|Type| == |ValidStates|`).

mod episode_coords;
mod loop_topology;
#[cfg(any(test, feature = "proptest-support"))]
pub mod proptest_support;
mod site_map;
mod slot_types;
pub mod wire_layer;

pub use episode_coords::{
    AnchorId, AnchorParent, ContainerId, ExoPatchableTokenId, ExpertIndex, GitCommitSha,
    GlobalStep, JjChangeId, JjOpId, PhysicalSlotSpan, TokenOffset, TokenSpan,
};
pub use loop_topology::{
    CoordError, LoopSiteCoord, RecurrentLoopTopology, VisitIndex, VisitStepIndex,
    MAX_WIRE_VISIT_INDEX,
};
pub use site_map::{
    banks_keyed_by_coord, banks_keyed_by_layer, banks_keyed_by_site, keyed_by_coord,
    keyed_by_layer, keyed_by_site, parse_canonical_layer_key, parse_canonical_site_key,
    CanonicalCoordMapWire, CanonicalLayerMapWire, CanonicalSiteMapWire, LayerMap,
    ManifestCoordKey, SiteMap, MAX_WIRE_LAYER_INDEX,
};
pub use slot_types::{
    BaseIntermediateSize, CaptureValues, CapturedLayerState, LayerIndex, PhysicalSlotIndex,
    RelativeSlotOffset, TokenId,
};
