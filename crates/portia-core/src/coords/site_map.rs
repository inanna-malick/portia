//! Canonical string-key serde for `LayerMap<V>` (`{"22": ...}`) and `SiteMap<V>`
//! (`{"22": ..., "17@2": ...}`), rejecting `"17@0"`, leading zeros, and duplicate keys (`ADR-03`).

use super::loop_topology::{CoordError, LoopSiteCoord, VisitIndex, MAX_WIRE_VISIT_INDEX};
use super::slot_types::LayerIndex;
use crate::WireBankKey;
use serde::de::{Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

/// Exclusive upper bound on valid wire layer indices (`0 .. MAX_WIRE_LAYER_INDEX`).
pub const MAX_WIRE_LAYER_INDEX: usize = 1024;

/// `BTreeMap<LayerIndex, V>` in Rust, canonical `{"18": ...}` on the wire.
pub type LayerMap<V> = BTreeMap<LayerIndex, V>;

/// `BTreeMap<LoopSiteCoord, V>` in Rust, canonical `{"22": ..., "17@2": ...}` on the wire.
pub type SiteMap<V> = BTreeMap<LoopSiteCoord, V>;

fn parse_canonical_decimal(raw: &str, whole_key: &str) -> Result<usize, CoordError> {
    if raw.is_empty() {
        return Err(CoordError::InvalidSyntax {
            raw: whole_key.to_string(),
            detail: "empty decimal component".to_string(),
        });
    }
    if !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CoordError::InvalidSyntax {
            raw: whole_key.to_string(),
            detail: "expected ASCII digits without sign or whitespace".to_string(),
        });
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(CoordError::LeadingZero {
            raw: whole_key.to_string(),
        });
    }
    raw.parse::<usize>().map_err(|_| CoordError::InvalidSyntax {
        raw: whole_key.to_string(),
        detail: "decimal component overflows usize".to_string(),
    })
}

/// Parse a canonical decimal layer key (`"0"` or `[1-9][0-9]*`, `< 1024`), failing closed on
/// empty strings, leading `+`, leading zeros (`"00"`, `"022"`), whitespace, non-digits, or `>= 1024`.
pub fn parse_canonical_layer_key(raw: &str) -> Result<LayerIndex, CoordError> {
    if raw.is_empty() {
        return Err(CoordError::EmptyKey);
    }
    let idx = parse_canonical_decimal(raw, raw)?;
    if idx >= MAX_WIRE_LAYER_INDEX {
        return Err(CoordError::LayerOutOfRange {
            layer: idx,
            max: MAX_WIRE_LAYER_INDEX,
        });
    }
    Ok(LayerIndex::new(idx))
}

/// Parse a canonical `LoopSiteCoord` key (`"22"` for `visit == 0` or `"17@2"` for `visit >= 1`),
/// failing closed on `"17@0"`, leading zeros, signs, whitespace, or out-of-range components (`ADR-03`).
pub fn parse_canonical_site_key(raw: &str) -> Result<LoopSiteCoord, CoordError> {
    if raw.is_empty() {
        return Err(CoordError::EmptyKey);
    }
    if let Some((layer_str, visit_str)) = raw.split_once('@') {
        if visit_str.contains('@') {
            return Err(CoordError::InvalidSyntax {
                raw: raw.to_string(),
                detail: "multiple '@' separators".to_string(),
            });
        }
        let layer_idx = parse_canonical_decimal(layer_str, raw)?;
        if layer_idx >= MAX_WIRE_LAYER_INDEX {
            return Err(CoordError::LayerOutOfRange {
                layer: layer_idx,
                max: MAX_WIRE_LAYER_INDEX,
            });
        }
        let visit_idx = parse_canonical_decimal(visit_str, raw)?;
        if visit_idx == 0 {
            return Err(CoordError::RedundantZeroVisit {
                raw: raw.to_string(),
            });
        }
        if visit_idx >= MAX_WIRE_VISIT_INDEX {
            return Err(CoordError::VisitOutOfRange {
                visit: visit_idx,
                max: MAX_WIRE_VISIT_INDEX,
            });
        }
        Ok(LoopSiteCoord::new(
            LayerIndex::new(layer_idx),
            VisitIndex::new(visit_idx),
        ))
    } else {
        let layer = parse_canonical_layer_key(raw)?;
        Ok(LoopSiteCoord::from_layer(layer))
    }
}

/// Newtype wrapper delegating `Deserialize` to [`keyed_by_layer`] for nested `Option` / bank maps.
pub struct CanonicalLayerMapWire<V>(pub LayerMap<V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for CanonicalLayerMapWire<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        keyed_by_layer::deserialize(deserializer).map(Self)
    }
}

/// Newtype wrapper delegating `Deserialize` to [`keyed_by_site`] for nested `Option` / bank maps.
pub struct CanonicalSiteMapWire<V>(pub SiteMap<V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for CanonicalSiteMapWire<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        keyed_by_site::deserialize(deserializer).map(Self)
    }
}

/// Serde adapter for `LayerMap<V>` (`BTreeMap<LayerIndex, V>`).
pub mod keyed_by_layer {
    use super::{
        fmt, parse_canonical_layer_key, DeError, Deserialize, Deserializer, LayerMap, MapAccess,
        PhantomData, Serialize, Serializer, Visitor,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &LayerMap<V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(map.iter().map(|(k, v)| (k.get().to_string(), v)))
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LayerMap<V>, D::Error> {
        struct LayerMapVisitor<V>(PhantomData<fn() -> V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for LayerMapVisitor<V> {
            type Value = LayerMap<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map keyed by canonical decimal layer indices in 0..1024")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = LayerMap::new();
                while let Some((raw_key, val)) = map.next_entry::<String, V>()? {
                    let lk = parse_canonical_layer_key(&raw_key).map_err(A::Error::custom)?;
                    if out.insert(lk, val).is_some() {
                        return Err(A::Error::custom(format!(
                            "duplicate layer key {raw_key:?} for layer {lk}"
                        )));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(LayerMapVisitor(PhantomData))
    }
}

/// Serde adapter for `BTreeMap<WireBankKey, LayerMap<V>>`.
pub mod banks_keyed_by_layer {
    use super::{
        fmt, BTreeMap, CanonicalLayerMapWire, DeError, Deserialize, Deserializer, LayerMap,
        MapAccess, PhantomData, Serialize, Serializer, Visitor, WireBankKey,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        banks: &BTreeMap<WireBankKey, LayerMap<V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(banks.iter().map(|(bank, layers)| {
            let inner: BTreeMap<String, &V> =
                layers.iter().map(|(k, v)| (k.get().to_string(), v)).collect();
            (bank, inner)
        }))
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<WireBankKey, LayerMap<V>>, D::Error> {
        struct BanksVisitor<V>(PhantomData<fn() -> V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for BanksVisitor<V> {
            type Value = BTreeMap<WireBankKey, LayerMap<V>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of WireBankKey -> canonical LayerMap")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((bank, CanonicalLayerMapWire(layers))) =
                    map.next_entry::<WireBankKey, CanonicalLayerMapWire<V>>()?
                {
                    if out.insert(bank, layers).is_some() {
                        return Err(A::Error::custom(format!(
                            "duplicate bank key {bank} in banks map"
                        )));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(BanksVisitor(PhantomData))
    }
}

/// Serde adapter for `SiteMap<V>` (`BTreeMap<LoopSiteCoord, V>`).
pub mod keyed_by_site {
    use super::{
        fmt, parse_canonical_site_key, CoordError, DeError, Deserialize, Deserializer, MapAccess,
        PhantomData, Serialize, Serializer, SiteMap, Visitor,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &SiteMap<V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(map.iter().map(|(k, v)| (k.to_wire_key(), v)))
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SiteMap<V>, D::Error> {
        struct SiteMapVisitor<V>(PhantomData<fn() -> V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for SiteMapVisitor<V> {
            type Value = SiteMap<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map keyed by canonical LoopSiteCoord strings (\"22\" or \"17@2\")")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = SiteMap::new();
                while let Some((raw_key, val)) = map.next_entry::<String, V>()? {
                    let coord = parse_canonical_site_key(&raw_key).map_err(A::Error::custom)?;
                    if out.insert(coord, val).is_some() {
                        return Err(A::Error::custom(CoordError::DuplicateSiteKey {
                            raw: raw_key,
                            coord,
                        }));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(SiteMapVisitor(PhantomData))
    }
}

/// Serde adapter for `BTreeMap<WireBankKey, SiteMap<V>>`.
pub mod banks_keyed_by_site {
    use super::{
        fmt, BTreeMap, CanonicalSiteMapWire, CoordError, DeError, Deserialize, Deserializer,
        MapAccess, PhantomData, Serialize, Serializer, SiteMap, Visitor, WireBankKey,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        banks: &BTreeMap<WireBankKey, SiteMap<V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(banks.iter().map(|(bank, sites)| {
            let inner: BTreeMap<String, &V> =
                sites.iter().map(|(k, v)| (k.to_wire_key(), v)).collect();
            (bank, inner)
        }))
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<WireBankKey, SiteMap<V>>, D::Error> {
        struct SiteBanksVisitor<V>(PhantomData<fn() -> V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for SiteBanksVisitor<V> {
            type Value = BTreeMap<WireBankKey, SiteMap<V>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of WireBankKey -> canonical SiteMap")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((bank, CanonicalSiteMapWire(sites))) =
                    map.next_entry::<WireBankKey, CanonicalSiteMapWire<V>>()?
                {
                    if out.insert(bank, sites).is_some() {
                        return Err(A::Error::custom(CoordError::DuplicateBankKey {
                            bank: bank.to_string(),
                        }));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(SiteBanksVisitor(PhantomData))
    }
}
