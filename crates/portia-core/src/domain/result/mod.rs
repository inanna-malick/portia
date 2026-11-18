//! Terminal result objects and typed relational comparisons.

mod relation;
mod scalar;
#[cfg(test)]
mod tests;

use anyhow::{ensure, Result};
pub use relation::{ProjectionMatch, TypedRelation};
pub use scalar::{format_sql_blob_cell, CanonicalF64, SqlScalar};
use serde::de::{Error, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fmt};

/// An ordered JSON object. A duplicate key is an error even when its value
/// agrees with the earlier entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResultRowObject(Vec<(String, SqlScalar)>);

impl ResultRowObject {
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &SqlScalar)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }
}

impl TryFrom<Vec<(String, SqlScalar)>> for ResultRowObject {
    type Error = anyhow::Error;

    fn try_from(mut cells: Vec<(String, SqlScalar)>) -> Result<Self> {
        let mut seen = BTreeSet::new();
        for (key, scalar) in &mut cells {
            ensure!(seen.insert(key.as_str()), "duplicate result column {key:?}");
            // Programmatically constructed result rows have exactly the same
            // visible values as a copy from the observation JSON.
            match scalar {
                SqlScalar::Blob(_) | SqlScalar::Real(_) | SqlScalar::UInt(_) => {
                    *scalar = SqlScalar::try_from(scalar.to_wire_value())?
                }
                SqlScalar::Null | SqlScalar::Bool(_) | SqlScalar::Int(_) | SqlScalar::Text(_) => {}
            }
        }
        Ok(Self(cells))
    }
}

impl Serialize for ResultRowObject {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in &self.0 {
            map.serialize_entry(key, &value.to_wire_value())?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ResultRowObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RowVisitor;
        impl<'de> Visitor<'de> for RowVisitor {
            type Value = ResultRowObject;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with unique column names and scalar values")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut cells = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    cells.push((key, SqlScalar::try_from(value).map_err(M::Error::custom)?));
                }
                ResultRowObject::try_from(cells).map_err(M::Error::custom)
            }
        }
        deserializer.deserialize_map(RowVisitor)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultPayload {
    #[serde(deserialize_with = "deserialize_rows")]
    pub rows: Vec<ResultRowObject>,
    pub summary: String,
}

fn deserialize_rows<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ResultRowObject>, D::Error> {
    let rows = Vec::<ResultRowObject>::deserialize(deserializer)?;
    validate_row_keys(&rows).map_err(D::Error::custom)?;
    Ok(rows)
}

fn validate_row_keys(rows: &[ResultRowObject]) -> Result<()> {
    if let Some((first, rest)) = rows.split_first() {
        let keys: BTreeSet<_> = first.iter().map(|(k, _)| k).collect();
        for row in rest {
            ensure!(
                row.0.len() == keys.len() && row.iter().all(|(k, _)| keys.contains(k)),
                "inconsistent result row columns"
            );
        }
    }
    Ok(())
}

impl ResultPayload {
    /// Parse a terminal completion using the same JSON and prose framing rules as the relay.
    pub fn parse_wire(raw: &str) -> Result<Self, crate::CoreProtocolError> {
        let payload: Self = serde_json::from_str(raw.trim()).map_err(|err|
            crate::CoreProtocolError::BoundaryViolation(format!("invalid RESULT payload: {err}")))?;
        crate::relay::validate_terminal_prose_wire_safety(&payload.summary)?;
        Ok(payload)
    }

    /// Payload grammar includes the exact relay detachment suffix.
    pub fn span_grammar() -> crate::GrammarCartridgeSpec {
        Self::span_grammar_with_row_limit(None)
    }

    pub fn span_grammar_with_row_limit(max_items: Option<usize>) -> crate::GrammarCartridgeSpec {
        let mut schema = Self::json_schema();
        if let Some(limit) = max_items {
            schema["properties"]["rows"]["maxItems"] = json!(limit);
        }
        crate::GrammarCartridgeSpec::LarkGrammar(format!(
            "start: result \"\\n</result>\"\nresult: %json {}",
            schema
        ))
    }

    pub fn json_schema() -> Value {
        json!({
            "type": "object",
            "required": ["rows", "summary"],
            "additionalProperties": false,
            "properties": {
                "rows": {"type":"array", "items":{
                    "type":"object",
                    "additionalProperties":{"type":["null","boolean","number","string"]}
                }},
                "summary":{"type":"string"}
            }
        })
    }
}
