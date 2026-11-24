//! Canonical string-key serde re-exports from `portia_core::coords` (`LayerMap`, `SiteMap`,
//! `keyed_by_layer`, `banks_keyed_by_layer`, `keyed_by_site`, `banks_keyed_by_site`, `ADR-03`).

pub use portia_core::coords::{
    banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site,
    parse_canonical_layer_key, parse_canonical_site_key, CanonicalLayerMapWire,
    CanonicalSiteMapWire, LayerMap, SiteMap, MAX_WIRE_LAYER_INDEX,
};
use portia_core::{CoordError, LayerIndex, LoopSiteCoord, WireBankKey};
use serde::de::{Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

/// Coordinate key trait parameterizing [`crate::wire::WireCartridgeManifest<K>`] across feed-forward
/// [`LayerIndex`] (`"22"`) and recurrent [`LoopSiteCoord`] (`"22"`, `"17@2"`, rejecting `"17@0"`).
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
                write!(f, "a map keyed by canonical {} coordinates", K::COORD_NOUN)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((raw_key, val)) = map.next_entry::<String, V>()? {
                    let coord = K::parse_canonical_wire_key(&raw_key).map_err(A::Error::custom)?;
                    if out.insert(coord, val).is_some() {
                        return Err(A::Error::custom(format!(
                            "duplicate {} key {raw_key:?} for {coord}",
                            K::COORD_NOUN
                        )));
                    }
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(CoordMapVisitor(PhantomData))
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

        impl<'de, K: ManifestCoordKey, V: Deserialize<'de>> Visitor<'de> for CoordBanksVisitor<K, V> {
            type Value = BTreeMap<WireBankKey, BTreeMap<K, V>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a map of WireBankKey -> canonical {} map",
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

        deserializer.deserialize_map(CoordBanksVisitor(PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use super::{banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site, LayerMap, SiteMap};
    use portia_core::{CartridgeBank, LayerIndex, LoopSiteCoord, VisitIndex, WireBankKey};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummyLayerDoc {
        #[serde(with = "keyed_by_layer")]
        layers: LayerMap<u32>,
        #[serde(default, with = "banks_keyed_by_layer")]
        banks: BTreeMap<WireBankKey, LayerMap<u32>>,
    }

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummySiteDoc {
        #[serde(with = "keyed_by_site")]
        sites: SiteMap<u32>,
        #[serde(default, with = "banks_keyed_by_site")]
        banks: BTreeMap<WireBankKey, SiteMap<u32>>,
    }

    #[test]
    fn canonical_layer_keys_round_trip_and_accept_zero_to_1023() {
        let raw = r#"{"layers":{"0":10,"22":220,"1023":999},"banks":{"OrientTrunk":{"22":7}}}"#;
        let parsed: DummyLayerDoc = serde_json::from_str(raw).expect("canonical keys must parse");
        assert_eq!(parsed.layers[&LayerIndex::new(0)], 10);
        assert_eq!(parsed.layers[&LayerIndex::new(22)], 220);
        assert_eq!(parsed.layers[&LayerIndex::new(1023)], 999);
        assert_eq!(
            parsed.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&LayerIndex::new(22)],
            7
        );
        let round: DummyLayerDoc =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(round, parsed);
    }

    #[test]
    fn canonical_site_keys_round_trip_and_reject_visit_zero_suffix() {
        let raw =
            r#"{"sites":{"22":220,"17@2":410},"banks":{"ExoRole:implementer":{"17@1":11}}}"#;
        let parsed: DummySiteDoc = serde_json::from_str(raw).expect("canonical site keys must parse");
        assert_eq!(parsed.sites[&LoopSiteCoord::from_layer(LayerIndex::new(22))], 220);
        assert_eq!(
            parsed.sites[&LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2))],
            410
        );
        let round_json = serde_json::to_string(&parsed).unwrap();
        assert!(round_json.contains("\"22\":220"));
        assert!(round_json.contains("\"17@2\":410"));
        let round: DummySiteDoc = serde_json::from_str(&round_json).unwrap();
        assert_eq!(round, parsed);

        assert!(serde_json::from_str::<DummySiteDoc>(r#"{"sites":{"17@0":1}}"#).is_err());
        assert!(serde_json::from_str::<DummySiteDoc>(r#"{"sites":{"17@02":1}}"#).is_err());
    }

    #[test]
    fn non_canonical_and_out_of_range_layer_keys_fail_closed() {
        let bad_keys = [
            "", "+22", "-1", "00", "022", "0022", " 22", "22 ", "\t22", "22\n", "1024", "4096",
            "999999999999999999999", "22a", "0x16",
        ];
        for bad in bad_keys {
            let doc_top = format!(r#"{{"layers":{{{bad:?}:1}}}}"#);
            assert!(
                serde_json::from_str::<DummyLayerDoc>(&doc_top).is_err(),
                "top-level LayerMap accepted non-canonical key {bad:?}"
            );
            let doc_bank = format!(r#"{{"layers":{{"0":1}},"banks":{{"OrientTrunk":{{{bad:?}:1}}}}}}"#);
            assert!(
                serde_json::from_str::<DummyLayerDoc>(&doc_bank).is_err(),
                "banks LayerMap accepted non-canonical key {bad:?}"
            );
        }
    }

    #[test]
    fn duplicate_and_aliased_layer_or_bank_keys_fail_closed() {
        let dup_cases = [
            r#"{"layers":{"22":1,"22":2}}"#,
            r#"{"layers":{"022":1,"22":2}}"#,
            r#"{"layers":{"22":1,"022":2}}"#,
            r#"{"layers":{"0":1},"banks":{"OrientTrunk":{"18":1,"18":2}}}"#,
            r#"{"layers":{"0":1},"banks":{"OrientTrunk":{"18":1},"OrientTrunk":{"22":2}}}"#,
        ];
        for raw in dup_cases {
            assert!(
                serde_json::from_str::<DummyLayerDoc>(raw).is_err(),
                "duplicate/aliased JSON key must fail closed: {raw}"
            );
        }
    }
}
