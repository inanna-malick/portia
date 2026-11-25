//! Canonical string-key serde re-exports from `portia_core::coords` (`LayerMap`, `SiteMap`,
//! `ManifestCoordKey`, `keyed_by_coord`, `banks_keyed_by_coord`, `ADR-03`).

pub use portia_core::coords::{
    banks_keyed_by_coord, banks_keyed_by_layer, banks_keyed_by_site, keyed_by_coord,
    keyed_by_layer, keyed_by_site, parse_canonical_layer_key, parse_canonical_site_key,
    CanonicalCoordMapWire, CanonicalLayerMapWire, CanonicalSiteMapWire, LayerMap,
    ManifestCoordKey, SiteMap, MAX_WIRE_LAYER_INDEX,
};
