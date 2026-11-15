//! Serde adapters for `Option<LayerMap<V>>` and case-flexible `Option<BTreeMap<Mode, Vec<f64>>>`
//! (`compile::input_specs::wire_maps`).
//!
//! Parses decimal-string layer keys (`"22"`) into [`LayerIndex`] and mode labels (`"READ"`,
//! `"Read"`, `"read"`, `"REPORT"`) into [`Mode`] once at the JSON boundary (`Parse, Don't Validate`).

use portia_compiler::wire_layer::{keyed_by_layer, LayerMap};
use portia_core::{LayerIndex, Mode};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

/// Serde adapter for `Option<LayerMap<V>>` (`{"22": ...}` or `null` on the wire).
pub mod opt_keyed_by_layer {
    use super::{
        keyed_by_layer, BTreeMap, Deserialize, Deserializer, LayerIndex, LayerMap, Serialize,
        Serializer,
    };
    use serde::de::Error as _;

    pub fn serialize<V: Serialize, S: Serializer>(
        opt: &Option<LayerMap<V>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match opt {
            Some(map) => keyed_by_layer::serialize(map, serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, V: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<LayerMap<V>>, D::Error> {
        let Some(raw) = Option::<BTreeMap<String, V>>::deserialize(deserializer)? else {
            return Ok(None);
        };
        let parsed = raw
            .into_iter()
            .map(|(k, v)| {
                k.parse::<usize>()
                    .map(|idx| (LayerIndex::new(idx), v))
                    .map_err(|_| D::Error::custom(format!("non-numeric layer key {k:?}")))
            })
            .collect::<Result<LayerMap<V>, _>>()?;
        Ok(Some(parsed))
    }
}

/// Serde adapter for `Option<BTreeMap<Mode, Vec<f64>>>` accepting canonical/PascalCase/lowercase
/// mode keys on input and emitting [`Mode::as_str`] (`"PROBE"`, `"READ"`, ...) on output.
pub mod opt_mode_vec_map {
    use super::{BTreeMap, Deserialize, Deserializer, Mode, Serializer};
    use serde::de::Error as _;

    pub fn serialize<S: Serializer>(
        opt: &Option<BTreeMap<Mode, Vec<f64>>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match opt {
            Some(map) => serializer.collect_map(map.iter().map(|(m, v)| (m.as_str(), v))),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<BTreeMap<Mode, Vec<f64>>>, D::Error> {
        let Some(raw) = Option::<BTreeMap<String, Vec<f64>>>::deserialize(deserializer)? else {
            return Ok(None);
        };
        let mut out = BTreeMap::new();
        for (raw_key, vec) in raw {
            let norm = raw_key.trim().to_ascii_uppercase();
            let mode = Mode::parse_flexible(&norm).ok_or_else(|| {
                D::Error::custom(format!("unknown Mode key {raw_key:?} in mode_target_vectors"))
            })?;
            if out.insert(mode, vec).is_some() {
                return Err(D::Error::custom(format!(
                    "duplicate Mode key for {mode:?} in mode_target_vectors"
                )));
            }
        }
        Ok(Some(out))
    }
}
