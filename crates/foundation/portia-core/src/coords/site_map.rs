//! Canonical string-key serde for `LayerMap<V>` (`{"22": ...}`) and `SiteMap<V>`
//! (`{"22": ..., "17@2": ...}`), unified parametrically over [`ManifestCoordKey`] and
//! rejecting `"17@0"`, leading zeros, and duplicate keys (`ADR-03`).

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

/// Coordinate key trait parameterizing cartridge wire maps across feed-forward [`LayerIndex`]
/// (`"22"`) and recurrent [`LoopSiteCoord`] (`"22"`, `"17@2"`, rejecting `"17@0"`).
pub trait ManifestCoordKey: Copy + Ord + fmt::Display + fmt::Debug + PartialEq + Eq {
    /// Human-readable coordinate kind noun for integrity diagnostics (`"layer"` or `"site"`).
    const COORD_NOUN: &'static str;

    /// Format coordinate into its canonical wire JSON object key (`"22"` or `"17@2"`).
    fn to_canonical_wire_key(self) -> String;

    /// Parse canonical wire JSON object key fail-closed (`ADR-03`).
    fn parse_canonical_wire_key(raw: &str) -> Result<Self, CoordError>;

    /// Underlying physical base-layer coordinate (`visit == 0`) when `self` addresses a recurrent
    /// pass (`visit > 0`), used to detect `permanent_static` physical-layer slot collisions.
    fn base_layer_coord(self) -> Option<Self>;

    /// Project to [`LayerIndex`] when `self` carries no recurrent visit offset (`visit == 0`).
    fn as_layer_index(self) -> Option<LayerIndex>;
}

impl ManifestCoordKey for LayerIndex {
    const COORD_NOUN: &'static str = "layer";

    #[inline]
    fn to_canonical_wire_key(self) -> String {
        self.get().to_string()
    }

    #[inline]
    fn parse_canonical_wire_key(raw: &str) -> Result<Self, CoordError> {
        parse_canonical_layer_key(raw)
    }

    #[inline]
    fn base_layer_coord(self) -> Option<Self> {
        None
    }

    #[inline]
    fn as_layer_index(self) -> Option<LayerIndex> {
        Some(self)
    }
}

impl ManifestCoordKey for LoopSiteCoord {
    const COORD_NOUN: &'static str = "site";

    #[inline]
    fn to_canonical_wire_key(self) -> String {
        self.to_wire_key()
    }

    #[inline]
    fn parse_canonical_wire_key(raw: &str) -> Result<Self, CoordError> {
        parse_canonical_site_key(raw)
    }

    #[inline]
    fn base_layer_coord(self) -> Option<Self> {
        (self.visit.get() > 0).then(|| LoopSiteCoord::from_layer(self.layer))
    }

    #[inline]
    fn as_layer_index(self) -> Option<LayerIndex> {
        (self.visit.get() == 0).then_some(self.layer)
    }
}

/// Newtype wrapper delegating `Deserialize` to [`keyed_by_coord`] for nested `banks` maps.
pub struct CanonicalCoordMapWire<K: ManifestCoordKey, V>(pub BTreeMap<K, V>);

impl<'de, K: ManifestCoordKey, V: Deserialize<'de>> Deserialize<'de>
    for CanonicalCoordMapWire<K, V>
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        keyed_by_coord::deserialize(deserializer).map(Self)
    }
}

/// Monomorphic alias over [`CanonicalCoordMapWire<LayerIndex, V>`].
pub type CanonicalLayerMapWire<V> = CanonicalCoordMapWire<LayerIndex, V>;

/// Monomorphic alias over [`CanonicalCoordMapWire<LoopSiteCoord, V>`].
pub type CanonicalSiteMapWire<V> = CanonicalCoordMapWire<LoopSiteCoord, V>;

/// Parametric canonical string-key serde adapter for `BTreeMap<K, V>` (`K: ManifestCoordKey`).
pub mod keyed_by_coord {
    use super::{
        fmt, BTreeMap, DeError, Deserialize, Deserializer, ManifestCoordKey, MapAccess,
        PhantomData, Serialize, Serializer, Visitor,
    };

    pub fn serialize<K: ManifestCoordKey, V: Serialize, S: Serializer>(
        map: &BTreeMap<K, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(map.iter().map(|(k, v)| (k.to_canonical_wire_key(), v)))
    }

    pub fn deserialize<'de, K: ManifestCoordKey, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<K, V>, D::Error> {
        struct CoordMapVisitor<K, V>(PhantomData<fn() -> (K, V)>);

        impl<'de, K: ManifestCoordKey, V: Deserialize<'de>> Visitor<'de> for CoordMapVisitor<K, V> {
            type Value = BTreeMap<K, V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a map keyed by canonical {} coordinates",
                    K::COORD_NOUN
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((raw_key, val)) = map.next_entry::<String, V>()? {
                    let k = K::parse_canonical_wire_key(&raw_key).map_err(A::Error::custom)?;
                    if out.insert(k, val).is_some() {
                        return Err(A::Error::custom(format!(
                            "duplicate {} key {raw_key:?} for {k}",
                            K::COORD_NOUN
                        )));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(CoordMapVisitor::<K, V>(PhantomData))
    }
}

/// Parametric canonical string-key serde adapter for `BTreeMap<WireBankKey, BTreeMap<K, V>>`.
pub mod banks_keyed_by_coord {
    use super::{
        fmt, BTreeMap, CanonicalCoordMapWire, CoordError, DeError, Deserialize, Deserializer,
        ManifestCoordKey, MapAccess, PhantomData, Serialize, Serializer, Visitor, WireBankKey,
    };

    pub fn serialize<K: ManifestCoordKey, V: Serialize, S: Serializer>(
        banks: &BTreeMap<WireBankKey, BTreeMap<K, V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(banks.iter().map(|(bank, coords)| {
            let inner: BTreeMap<String, &V> = coords
                .iter()
                .map(|(k, v)| (k.to_canonical_wire_key(), v))
                .collect();
            (bank, inner)
        }))
    }

    pub fn deserialize<'de, K: ManifestCoordKey, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<WireBankKey, BTreeMap<K, V>>, D::Error> {
        struct CoordBanksVisitor<K, V>(PhantomData<fn() -> (K, V)>);

        impl<'de, K: ManifestCoordKey, V: Deserialize<'de>> Visitor<'de>
            for CoordBanksVisitor<K, V>
        {
            type Value = BTreeMap<WireBankKey, BTreeMap<K, V>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a map of WireBankKey -> canonical {}-keyed map",
                    K::COORD_NOUN
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((bank, CanonicalCoordMapWire(coords))) =
                    map.next_entry::<WireBankKey, CanonicalCoordMapWire<K, V>>()?
                {
                    if out.insert(bank, coords).is_some() {
                        return Err(A::Error::custom(CoordError::DuplicateBankKey {
                            bank: bank.to_string(),
                        }));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(CoordBanksVisitor::<K, V>(PhantomData))
    }
}

/// Monomorphic wrapper over [`keyed_by_coord`] for `LayerMap<V>`.
pub mod keyed_by_layer {
    use super::{keyed_by_coord, Deserialize, Deserializer, LayerIndex, LayerMap, Serialize, Serializer};

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &LayerMap<V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        keyed_by_coord::serialize::<LayerIndex, V, S>(map, serializer)
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LayerMap<V>, D::Error> {
        keyed_by_coord::deserialize::<LayerIndex, V, D>(deserializer)
    }
}

/// Monomorphic wrapper over [`banks_keyed_by_coord`] for `BTreeMap<WireBankKey, LayerMap<V>>`.
pub mod banks_keyed_by_layer {
    use super::{
        banks_keyed_by_coord, BTreeMap, Deserialize, Deserializer, LayerIndex, LayerMap, Serialize,
        Serializer, WireBankKey,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        banks: &BTreeMap<WireBankKey, LayerMap<V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        banks_keyed_by_coord::serialize::<LayerIndex, V, S>(banks, serializer)
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<WireBankKey, LayerMap<V>>, D::Error> {
        banks_keyed_by_coord::deserialize::<LayerIndex, V, D>(deserializer)
    }
}

/// Monomorphic wrapper over [`keyed_by_coord`] for `SiteMap<V>`.
pub mod keyed_by_site {
    use super::{keyed_by_coord, Deserialize, Deserializer, LoopSiteCoord, Serialize, Serializer, SiteMap};

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &SiteMap<V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        keyed_by_coord::serialize::<LoopSiteCoord, V, S>(map, serializer)
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SiteMap<V>, D::Error> {
        keyed_by_coord::deserialize::<LoopSiteCoord, V, D>(deserializer)
    }
}

/// Monomorphic wrapper over [`banks_keyed_by_coord`] for `BTreeMap<WireBankKey, SiteMap<V>>`.
pub mod banks_keyed_by_site {
    use super::{
        banks_keyed_by_coord, BTreeMap, Deserialize, Deserializer, LoopSiteCoord, Serialize,
        Serializer, SiteMap, WireBankKey,
    };

    pub fn serialize<V: Serialize, S: Serializer>(
        banks: &BTreeMap<WireBankKey, SiteMap<V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        banks_keyed_by_coord::serialize::<LoopSiteCoord, V, S>(banks, serializer)
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<WireBankKey, SiteMap<V>>, D::Error> {
        banks_keyed_by_coord::deserialize::<LoopSiteCoord, V, D>(deserializer)
    }
}
