//! Terminal result objects and typed relational comparisons.

mod prose;
pub use prose::validate_terminal_prose_wire_safety;
mod relation;
mod scalar;
#[cfg(test)]
mod tests;

use serde::de::{Error, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fmt};

pub use relation::{ProjectionMatch, TypedRelation};
pub use scalar::{format_sql_blob_cell, CanonicalF64, SqlScalar};

/// Typed result-payload structural validation error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResultPayloadError {
    #[error("invalid RESULT payload: {0}")]
    InvalidJson(String),
    #[error("{0}")]
    UnsafeSummary(&'static str),
    #[error("expected a flat JSON scalar")]
    NonScalarJsonValue,
    #[error("duplicate result column {column:?}")]
    DuplicateColumn { column: String },
    #[error("inconsistent result row columns")]
    InconsistentRowColumns,
}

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
    type Error = ResultPayloadError;

    fn try_from(mut cells: Vec<(String, SqlScalar)>) -> Result<Self, Self::Error> {
        let mut seen = BTreeSet::new();
        for (key, scalar) in &mut cells {
            if !seen.insert(key.as_str()) {
                return Err(ResultPayloadError::DuplicateColumn {
                    column: key.clone(),
                });
            }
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

fn validate_row_keys(rows: &[ResultRowObject]) -> Result<(), ResultPayloadError> {
    if let Some((first, rest)) = rows.split_first() {
        let keys: BTreeSet<_> = first.iter().map(|(k, _)| k).collect();
        for row in rest {
            if row.0.len() != keys.len() || !row.iter().all(|(k, _)| keys.contains(k)) {
                return Err(ResultPayloadError::InconsistentRowColumns);
            }
        }
    }
    Ok(())
}

impl ResultPayload {
    /// Parse a terminal completion using the same JSON and prose framing rules as the relay.
    pub fn parse_wire(raw: &str) -> Result<Self, ResultPayloadError> {
        let payload: Self = serde_json::from_str(raw.trim()).map_err(|err|
            ResultPayloadError::InvalidJson(err.to_string()))?;
        validate_terminal_prose_wire_safety(&payload.summary).map_err(ResultPayloadError::UnsafeSummary)?;
        Ok(payload)
    }

    /// Payload grammar includes the exact relay detachment suffix.
    pub fn lark_grammar() -> String {
        Self::lark_grammar_with_row_limit(None)
    }

    pub fn lark_grammar_with_row_limit(max_items: Option<usize>) -> String {
        Self::lark_grammar_with_row_bounds(0, max_items)
    }

    pub fn lark_grammar_with_row_bounds(
        min_items: usize,
        max_items: Option<usize>,
    ) -> String {
        let rows_tail = match (min_items, max_items) {
            (0, Some(0)) => "\"]\" summary_tail".to_string(),
            (0, Some(1)) => "\"]\" summary_tail | row_obj \"]\" summary_tail".to_string(),
            (0, Some(limit)) => format!(
                "\"]\" summary_tail | row_obj (\",\" row_obj){{0,{}}} \"]\" summary_tail",
                limit - 1
            ),
            (0, None) => "\"]\" summary_tail | row_obj (\",\" row_obj)* \"]\" summary_tail".to_string(),
            (1, None) => "row_obj (\",\" row_obj)* \"]\" summary_tail".to_string(),
            (1, Some(limit)) if limit <= 1 => "row_obj \"]\" summary_tail".to_string(),
            (1, Some(limit)) => format!(
                "row_obj (\",\" row_obj){{0,{}}} \"]\" summary_tail",
                limit - 1
            ),
            (min, None) => format!(
                "row_obj (\",\" row_obj){{{},}} \"]\" summary_tail",
                min - 1
            ),
            (min, Some(limit)) => {
                let hi = limit.max(min);
                format!(
                    "row_obj (\",\" row_obj){{{},{}}} \"]\" summary_tail",
                    min - 1,
                    hi - 1
                )
            }
        };
        format!(
            concat!(
                "start: \"{{\\\"rows\\\":[\" rows_tail \"\\n</result>\"\n",
                "rows_tail: {rows_tail}\n",
                "summary_tail: \",\\\"summary\\\":\" SUMMARY_STR \"}}\"\n",
                "SUMMARY_STR: /\"(?: |\\\\n|\\\\t|\\\\r){{0,8}}(?:[^\\s\\x00-\\x1f\"\\\\<>{{}}\\[\\]:]|\\\\[\"\\\\\\/])(?:[^\\x00-\\x1f\"\\\\<>]|\\\\[\"\\\\\\/bfnrt]){{0,399}}\"/\n",
                "row_obj: \"{{\" row_kv (\",\" row_kv)* \"}}\"\n",
                "row_kv: ROW_KEY \":\" row_scalar\n",
                "row_scalar: \"null\" | \"true\" | \"false\" | ROW_NUM | ROW_STR\n",
                "ROW_KEY: /\"(?:[^\\x00-\\x1f\"\\\\]|\\\\(?:[\"\\\\\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{{3}}|[dD][0-7][0-9a-fA-F]{{2}}))){{1,128}}\"/\n",
                "ROW_NUM: /-?(?:0|[1-9][0-9]{{0,18}})(?:\\.[0-9]{{1,12}})?(?:[eE][-+]?[0-9]{{1,2}})?/\n",
                "ROW_STR: /\"(?:[^\\x00-\\x1f\"\\\\]|\\\\(?:[\"\\\\\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{{3}}|[dD][0-7][0-9a-fA-F]{{2}}))){{0,512}}\"/\n",
            ),
            rows_tail = rows_tail,
        )
    }

    pub fn json_schema() -> Value {
        json!({
            "type": "object",
            "required": ["rows", "summary"],
            "additionalProperties": false,
            "properties": {
                "rows": {"type":"array", "items":{
                    "type":"object",
                    "minProperties": 1,
                    "additionalProperties":{"type":["null","boolean","number","string"]}
                }},
                "summary":{"type":"string","minLength":1,"maxLength":400}
            }
        })
    }
}
