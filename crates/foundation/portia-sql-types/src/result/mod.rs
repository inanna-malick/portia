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
    #[error("expected RETURN rows or RETURN empty followed by a newline")]
    InvalidCommitHeader,
    #[error("expected Summary: after RETURN commit header")]
    MissingSummaryPrefix,
    #[error("expected a flat JSON scalar")]
    NonScalarJsonValue,
    #[error("duplicate result column {column:?}")]
    DuplicateColumn { column: String },
    #[error("inconsistent result row columns")]
    InconsistentRowColumns,
    #[error("RETURN rows commit requires session last_read cursor resolution")]
    CursorRowsRequired,
}

/// Provenance of `rows` on a `Mode::Result` turn commit (`|Type| == |ValidStates|`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultRowSource {
    /// Explicit `rows` carried inline (JSON `ResultPayload` or driver-resolved cursor rows).
    #[default]
    ExplicitRows,
    /// An explicit SQL `RETURN empty` acknowledgment, checked against the session state.
    ReturnEmpty,
    /// cursor-based SQL `RETURN rows\nSummary: <summary>` referencing the verified `last_read` cursor.
    LastReadCursor,
}

impl ResultRowSource {
    #[inline]
    #[must_use]
    pub const fn is_explicit(&self) -> bool {
        matches!(self, Self::ExplicitRows)
    }

    #[inline]
    #[must_use]
    pub const fn uses_last_read_cursor(&self) -> bool {
        matches!(self, Self::LastReadCursor)
    }
}

/// Parsed wire commit from a `<result>...</result>` body before session-cursor attachment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultWireCommit {
    /// cursor-based `RETURN rows\nSummary: <summary>`: driver attaches verified `last_read` rows at `H = 0`.
    ReturnRows { summary: String },
    /// cursor-based `RETURN empty\nSummary: <summary>`: zero rows (`rows: []`) + prose summary.
    ReturnEmpty { summary: String },
    /// Explicit JSON `{"rows":[...],"summary":"..."}` (used by `rust_ast` and explicit fixtures).
    Explicit(ResultPayload),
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

#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultPayload {
    #[serde(deserialize_with = "deserialize_rows")]
    pub rows: Vec<ResultRowObject>,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_sql: Option<String>,
}

impl PartialEq for ResultPayload {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows && self.summary == other.summary
    }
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
    /// Offset of the first differing byte in a cursor-based Result directive.
    /// Explicit row JSON has no rows/empty branch.
    pub fn selector_byte(raw: &str) -> Option<usize> {
        let body = raw.trim_start();
        let line = body.lines().next()?;
        matches!(line, "RETURN rows" | "RETURN empty")
            .then_some(raw.len() - body.len() + "RETURN ".len())
    }

    pub fn validate_row_keys(&self) -> Result<(), ResultPayloadError> {
        validate_row_keys(&self.rows)
    }

    /// Parse either a cursor-based SQL commit (`RETURN rows\nSummary: <summary>` / `RETURN empty\nSummary: <summary>`)
    /// or an explicit JSON `{"rows":[...],"summary":"..."}` terminal completion.
    pub fn parse_wire_commit(raw: &str) -> Result<ResultWireCommit, ResultPayloadError> {
        let trimmed = raw.trim_start();
        if trimmed.starts_with("RETURN ") {
            let (head, summary) = trimmed.split_once('\n')
                .ok_or(ResultPayloadError::InvalidCommitHeader)?;
            let summary = summary.strip_prefix("Summary: ")
                .ok_or(ResultPayloadError::MissingSummaryPrefix)?.trim_end();
            validate_terminal_prose_wire_safety(summary)
                .map_err(ResultPayloadError::UnsafeSummary)?;
            return match head.strip_suffix('\r').unwrap_or(head) {
                "RETURN rows" => Ok(ResultWireCommit::ReturnRows { summary: summary.to_owned() }),
                "RETURN empty" => Ok(ResultWireCommit::ReturnEmpty { summary: summary.to_owned() }),
                _ => Err(ResultPayloadError::InvalidCommitHeader),
            };
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ExplicitAnswer {
            #[serde(deserialize_with = "deserialize_rows")]
            rows: Vec<ResultRowObject>,
            summary: String,
        }
        if !trimmed.starts_with('{') {
            return Err(ResultPayloadError::InvalidJson("expected an explicit result object".into()));
        }
        let ExplicitAnswer { rows, summary } = serde_json::from_str(trimmed)
            .map_err(|err| ResultPayloadError::InvalidJson(err.to_string()))?;
        validate_terminal_prose_wire_safety(&summary)
            .map_err(ResultPayloadError::UnsafeSummary)?;
        Ok(ResultWireCommit::Explicit(Self { rows, summary, verified_sql: None }))
    }

    /// Parse a self-contained terminal completion (`RETURN empty\nSummary: <summary>` or explicit JSON).
    /// Returns [`ResultPayloadError::CursorRowsRequired`] on `RETURN rows\nSummary: <summary>`.
    pub fn parse_wire(raw: &str) -> Result<Self, ResultPayloadError> {
        match Self::parse_wire_commit(raw)? {
            ResultWireCommit::Explicit(payload) => Ok(payload),
            ResultWireCommit::ReturnEmpty { summary } => Ok(Self {
                rows: Vec::new(),
                summary,
                verified_sql: None,
            }),
            ResultWireCommit::ReturnRows { .. } => Err(ResultPayloadError::CursorRowsRequired),
        }
    }

    /// cursor-based SQL `Mode::Result` grammar (`RETURN rows\n...` / `RETURN empty\n...`).
    pub fn sql_commit_lark_grammar() -> String {
        Self::sql_commit_lark_grammar_with_row_bounds(0, None)
    }

    /// cursor-based SQL `Mode::Result` grammar gated by epistemic `(min_items, max_items)` bounds:
    /// - `(0, Some(0))` -> forces `"RETURN empty\nSummary: "`,
    /// - `(min >= 1, _)` -> forces `"RETURN rows\nSummary: "`,
    /// - `(0, None | Some(>=1))` -> allows `("RETURN empty" | "RETURN rows") "\nSummary: "`.
    pub fn sql_commit_lark_grammar_with_row_bounds(
        min_items: usize,
        max_items: Option<usize>,
    ) -> String {
        let commit_head = match (min_items, max_items) {
            (0, Some(0)) => "\"RETURN empty\\nSummary: \"",
            (min, _) if min >= 1 => "\"RETURN rows\\nSummary: \"",
            _ => "(\"RETURN empty\" | \"RETURN rows\") \"\\nSummary: \"",
        };
        format!(
            concat!(
                "start: commit_head SUMMARY\n",
                "commit_head: {commit_head}\n",
                "SUMMARY: (FIRST NL_LINE{{0,3}} \"\\n</result>\") & ~(ANY_BYTES /{fragment}/ ANY_BYTES)\n",
                "ANY_BYTES: ~(\"a\" & \"b\")\n",
                "FIRST: /[^\\x00\\r\\n]+/ & /[^\\S\\r\\n]*[^\\s\\x00{{\\[<][^\\x00\\r\\n]*/ & ~/[^\\S\\r\\n]*[0-9.,:;+\\-*\\/=<>()% \\t]+/ & ~/(?:[^\\x00\\r\\n]*(?:<[a-zA-Z\\/|]|\\|>)[^\\x00\\r\\n]*)/ & ~/(?i:[ \\t]*return(?:[ \\t][^\\x00\\r\\n]*)?)/\n",
                "NL_LINE: /\\n[^\\x00\\r\\n]+/ & /\\n[^\\S\\r\\n]*[^\\s\\x00{{\\[<][^\\x00\\r\\n]*/ & ~/(?:\\n[^\\x00\\r\\n]*(?:<[a-zA-Z\\/|]|\\|>)[^\\x00\\r\\n]*)/\n",
            ),
            commit_head = commit_head,
            fragment = prose::FRAGMENT,
        )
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
        // llguidance can accept a whole vocabulary slice when its first expression
        // matches the lexeme's head. Keep the unpadded and padded starts disjoint.
        let first = r#"(?:[^\s\x00-\x1f"\\<>{}\[\]:]|\\["\\\/])"#;
        let head = format!(r"(?:{first}|(?: |\\n|\\t|\\r){{1,8}}{first})");
        let plain = r#"[^"\\\x00-\x1F\x7F<>]"#;
        format!(
            concat!(
                "start: \"{{\\\"rows\\\":[\" rows_tail \"\\n</result>\"\n",
                "rows_tail: {rows_tail}\n",
                "summary_tail: \",\\\"summary\\\":\\\"\" SUMMARY_STR \"\\\"}}\"\n",
                "SUMMARY_STR: /{head}(?:[^\\x00-\\x1f\"\\\\<>]|\\\\[\"\\\\\\/bfnrt]){{0,399}}/\n",
                "// llguidance-slice: {plain}{{1,10}}\n",
                "// llguidance-slice: {plain}{{1,30}}\n",
                "// llguidance-slice: {head}{plain}{{0,28}}\n",
                "row_obj: \"{{\" row_kv (\",\" row_kv)* \"}}\"\n",
                "row_kv: ROW_KEY \":\" row_scalar\n",
                "row_scalar: \"null\" | \"true\" | \"false\" | ROW_NUM | ROW_STR\n",
                "ROW_KEY: /\"(?:[^\\x00-\\x1f\"\\\\]|\\\\(?:[\"\\\\\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{{3}}|[dD][0-7][0-9a-fA-F]{{2}}))){{1,128}}\"/\n",
                "ROW_NUM: /-?(?:0|[1-9][0-9]{{0,18}})(?:\\.[0-9]{{1,12}})?(?:[eE][-+]?[0-9]{{1,2}})?/\n",
                "ROW_STR: /\"(?:[^\\x00-\\x1f\"\\\\]|\\\\(?:[\"\\\\\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{{3}}|[dD][0-7][0-9a-fA-F]{{2}}))){{0,512}}\"/\n",
            ),
            rows_tail = rows_tail,
            head = head,
            plain = plain,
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
