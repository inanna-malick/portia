//! Canonical string-key serde for `LayerIndex`-keyed manifest and capture maps (`{"18": [...]}`).
//!
//! `WireCartridgeManifestJson::{permanent_static, banks}` and capture DTOs are keyed by
//! [`LayerIndex`], parsed once at the deserialization boundary with [`parse_canonical_layer_key`]:
//! strictly canonical base-10 strings (`"0"` or `[1-9][0-9]*`) in `0..1024`, rejecting empty keys,
//! leading `+`, leading zeros (`"022"`), whitespace, out-of-range indices, and duplicate JSON keys.

use portia_core::{LayerIndex, WireBankKey};
use serde::de::{Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

/// Exclusive upper bound on valid wire layer indices (`0 .. MAX_WIRE_LAYER_INDEX`).
pub const MAX_WIRE_LAYER_INDEX: usize = 1024;

/// `BTreeMap<LayerIndex, V>` in Rust, canonical `{"18": …}` on the wire.
pub type LayerMap<V> = BTreeMap<LayerIndex, V>;

/// Parse a canonical decimal layer key (`"0"` or `[1-9][0-9]*`, `< 1024`), failing closed on
/// empty strings, leading `+`, leading zeros (`"00"`, `"022"`), whitespace, non-digits, or `>= 1024`.
pub(crate) fn parse_canonical_layer_key(raw: &str) -> Result<LayerIndex, String> {
    if raw.is_empty() {
        return Err("empty layer key \"\" (expected canonical decimal in 0..1024)".to_string());
    }
    if !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "non-canonical layer key {raw:?} (expected ASCII digits without sign or whitespace)"
        ));
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(format!(
            "non-canonical leading-zero layer key {raw:?} (expected {:?})",
            raw.trim_start_matches('0')
        ));
    }
    let idx = raw
        .parse::<usize>()
        .map_err(|_| format!("layer key {raw:?} overflows usize"))?;
    if idx >= MAX_WIRE_LAYER_INDEX {
        return Err(format!(
            "layer key {idx} out of range (expected < {MAX_WIRE_LAYER_INDEX})"
        ));
    }
    Ok(LayerIndex::new(idx))
}

/// Newtype wrapper delegating `Deserialize` to [`keyed_by_layer`] for nested `Option` / bank maps.
pub(crate) struct CanonicalLayerMapWire<V>(pub LayerMap<V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for CanonicalLayerMapWire<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        keyed_by_layer::deserialize(deserializer).map(Self)
    }
}

/// Adapter for a single [`LayerMap`] field (`permanent_static`, `activations`, etc.).
pub mod keyed_by_layer {
    use super::{
        parse_canonical_layer_key, fmt, DeError, Deserialize, Deserializer, LayerMap, MapAccess,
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

/// Adapter for `BTreeMap<WireBankKey, LayerMap<V>>` (`banks`), rejecting duplicate banks and layers.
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

#[cfg(test)]
mod tests {
    use super::{banks_keyed_by_layer, keyed_by_layer, LayerMap};
    use portia_core::{CartridgeBank, LayerIndex, WireBankKey};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummyLayerDoc {
        #[serde(with = "keyed_by_layer")]
        layers: LayerMap<u32>,
        #[serde(default, with = "banks_keyed_by_layer")]
        banks: BTreeMap<WireBankKey, LayerMap<u32>>,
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
