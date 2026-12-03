//! Serde adapter for optional canonical layer maps.

use crate::wire::layer::{keyed_by_layer, CanonicalLayerMapWire, LayerMap};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Serde adapter for `Option<LayerMap<V>>` (`{"22": ...}` or `null` on the wire).
pub mod opt_keyed_by_layer {
    use super::{
        keyed_by_layer, CanonicalLayerMapWire, Deserialize, Deserializer, LayerMap, Serialize,
        Serializer,
    };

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
        Ok(Option::<CanonicalLayerMapWire<V>>::deserialize(deserializer)?.map(|w| w.0))
    }
}
