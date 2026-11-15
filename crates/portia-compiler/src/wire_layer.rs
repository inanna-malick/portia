//! String-key serde for `LayerIndex`-keyed manifest layer maps (`{"18": [...]}` on the wire).
//!
//! `WireCartridgeManifestJson::{permanent_static, banks}` are keyed by [`LayerIndex`], so no code
//! path re-parses a layer key with `str::parse::<usize>()` and a non-numeric key can no longer reach
//! a manifest at all — it is a deserialization error. The adapters keep the **decimal-string** JSON
//! key (`{"permanent_static": {"18": [...]}}`, `{"banks": {"OrientTrunk": {"22": [...]}}}`) so every
//! existing artifact and every Python consumer reads the manifest unchanged.

use portia_core::{LayerIndex, WireBankKey};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

/// `BTreeMap<LayerIndex, V>` in Rust, `{"18": …}` on the wire.
pub type LayerMap<V> = BTreeMap<LayerIndex, V>;

/// Adapter for a single [`LayerMap`] field (`permanent_static`).
pub mod keyed_by_layer {
    use super::{BTreeMap, Deserialize, Deserializer, LayerMap, Serialize, Serializer};

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &LayerMap<V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(map.iter().map(|(k, v)| (k.get().to_string(), v)))
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LayerMap<V>, D::Error> {
        crate::wire_layer::parse_layer_map(BTreeMap::<String, V>::deserialize(deserializer)?)
    }
}

/// Adapter for `BTreeMap<WireBankKey, LayerMap<V>>` (`banks`), where only the inner keys are layers.
pub mod banks_keyed_by_layer {
    use super::{
        BTreeMap, Deserialize, Deserializer, LayerMap, Serialize, Serializer, WireBankKey,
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
        BTreeMap::<WireBankKey, BTreeMap<String, V>>::deserialize(deserializer)?
            .into_iter()
            .map(|(bank, layers)| Ok((bank, crate::wire_layer::parse_layer_map(layers)?)))
            .collect()
    }
}

/// Parse decimal-string layer keys into typed indices, failing closed on anything else.
fn parse_layer_map<V, E: serde::de::Error>(
    raw: BTreeMap<String, V>,
) -> Result<LayerMap<V>, E> {
    raw.into_iter()
        .map(|(k, v)| {
            k.parse::<usize>()
                .map(|idx| (LayerIndex::new(idx), v))
                .map_err(|_| E::custom(format!("non-numeric layer key {k:?}")))
        })
        .collect()
}
