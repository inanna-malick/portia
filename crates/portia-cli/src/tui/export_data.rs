//! Result inspection helpers: CSV (RFC-4180 via `csv::Writer`) & JSON `/export` and `/rows <N|all>`.

use crate::DriverObservation;
use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;

/// Target file format for `/export <path.csv|path.json>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Csv,
    Json,
}

impl ExportFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("csv") => Ok(Self::Csv),
            Some("json") => Ok(Self::Json),
            Some(_) | None => bail!(
                "Unsupported export extension on {:?}; pass a .csv or .json file path (e.g. /export results.csv or /export results.json)",
                path
            ),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Csv => "CSV",
            Self::Json => "JSON",
        }
    }
}

/// Parse the argument to `/rows <N|all>` into `Option<usize>` (`None` = unlimited).
pub fn parse_row_display_limit_arg(raw: &str) -> Result<Option<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Usage: /rows <N|all> (e.g. /rows 25 or /rows all)");
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "all" | "unlimited" | "none" | "inf" | "*"
    ) {
        return Ok(None);
    }
    let n: usize = trimmed.parse().with_context(|| {
        format!("Invalid row limit {trimmed:?}; expected positive integer or 'all'")
    })?;
    if n == 0 {
        bail!("Row display limit must be >= 1 or 'all'");
    }
    Ok(Some(n))
}

fn csv_cell_text(val: &Value) -> String {
    match val {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn resolved_column_names(obs: &DriverObservation) -> Vec<String> {
    if !obs.columns.is_empty() {
        obs.columns.clone()
    } else {
        let width = obs.rows.first().map_or(0, Vec::len);
        (1..=width).map(|i| format!("col_{i}")).collect()
    }
}

/// Serialize `obs` as RFC-4180 CSV bytes (header row + data rows) via [`csv::WriterBuilder`].
#[must_use]
pub fn format_observation_csv(obs: &DriverObservation) -> String {
    let cols = resolved_column_names(obs);
    if cols.is_empty() {
        return String::new();
    }
    let mut wtr = csv::WriterBuilder::new()
        .terminator(csv::Terminator::Any(b'\n'))
        .from_writer(Vec::new());
    wtr.write_record(&cols).expect("in-memory CSV header write");

    for row in &obs.rows {
        let record = (0..cols.len()).map(|i| csv_cell_text(row.get(i).unwrap_or(&Value::Null)));
        wtr.write_record(record).expect("in-memory CSV row write");
    }
    let bytes = wtr.into_inner().expect("in-memory CSV flush");
    String::from_utf8(bytes).expect("UTF-8 CSV output")
}

/// Allocate collision-free JSON object keys across `cols` (`["x", "x#3", "x"]` -> `["x", "x#3", "x#4"]`).
#[must_use]
pub fn allocate_unique_json_column_keys(cols: &[String]) -> Vec<String> {
    let literal_set: BTreeSet<&str> = cols.iter().map(String::as_str).collect();
    let mut used: BTreeSet<String> = BTreeSet::new();
    cols.iter()
        .enumerate()
        .map(|(idx, col)| {
            if used.insert(col.clone()) {
                col.clone()
            } else {
                let mut suffix = idx + 1;
                loop {
                    let cand = format!("{col}#{suffix}");
                    if !literal_set.contains(cand.as_str()) && used.insert(cand.clone()) {
                        break cand;
                    }
                    suffix += 1;
                }
            }
        })
        .collect()
}

/// Serialize `obs` as a pretty JSON array of `{column: value}` row objects, disambiguating
/// duplicate column names (`SELECT 1 AS x, 2 AS x` -> `"x"`, `"x#2"`) so zero cells are lost.
pub fn format_observation_json(obs: &DriverObservation) -> Result<String> {
    let cols = resolved_column_names(obs);
    let unique_keys = allocate_unique_json_column_keys(&cols);
    let mut objects = Vec::with_capacity(obs.rows.len());
    for row in &obs.rows {
        let mut map = Map::with_capacity(unique_keys.len());
        for (idx, key) in unique_keys.iter().enumerate() {
            let val = row.get(idx).cloned().unwrap_or(Value::Null);
            map.insert(key.clone(), val);
        }
        objects.push(Value::Object(map));
    }
    Ok(serde_json::to_string_pretty(&Value::Array(objects))?)
}

/// Export `obs` to `path` (`.csv` or `.json`), creating parent directories if needed.
/// Returns `(format, row_count, column_count)`.
pub fn export_observation_to_path(
    obs: &DriverObservation,
    path: &Path,
) -> Result<(ExportFormat, usize, usize)> {
    let format = ExportFormat::from_path(path)?;
    let cols = resolved_column_names(obs);
    if cols.is_empty() && obs.rows.is_empty() {
        bail!("Latest observation contains 0 tabular columns/rows to export");
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create parent directory {:?}", parent))?;
        }
    }
    let payload = match format {
        ExportFormat::Csv => format_observation_csv(obs),
        ExportFormat::Json => format!("{}\n", format_observation_json(obs)?),
    };
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("failed to open export target {:?}", path))?;
    file.write_all(payload.as_bytes())
        .with_context(|| format!("failed writing export payload to {:?}", path))?;
    file.flush()?;
    Ok((format, obs.rows.len(), cols.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::{Mode, StewardAuthState};
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn format_observation_json_disambiguates_duplicate_column_names_without_cell_loss() {
        let obs = DriverObservation {
            event_id: "evt_1".to_string(),
            mode: Mode::Read,
            ok: true,
            db_version: 0,
            table_versions: BTreeMap::new(),
            columns: vec!["x".to_string(), "x".to_string(), "x".to_string()],
            rows: vec![vec![json!(1), json!(2), json!(3)]],
            rows_affected: 0,
            message: None,
            error: None,
            operation: None,
            ask_reply: None,
            steward_auth: StewardAuthState::NotRequired,
            is_chat_continuation: false,
            execution_limit_hit: None,
        };
        let rendered = format_observation_json(&obs).unwrap();
        let parsed: Vec<Value> = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed, vec![json!({ "x": 1, "x#2": 2, "x#3": 3 })]);

        let mut collide_after = obs.clone();
        collide_after.columns = vec!["x".to_string(), "x#3".to_string(), "x".to_string()];
        let parsed_after: Vec<Value> =
            serde_json::from_str(&format_observation_json(&collide_after).unwrap()).unwrap();
        assert_eq!(parsed_after[0].as_object().unwrap().len(), 3);
        assert_eq!(parsed_after, vec![json!({ "x": 1, "x#3": 2, "x#4": 3 })]);

        let mut collide_before = obs;
        collide_before.columns = vec!["x".to_string(), "x".to_string(), "x#2".to_string()];
        let parsed_before: Vec<Value> =
            serde_json::from_str(&format_observation_json(&collide_before).unwrap()).unwrap();
        assert_eq!(parsed_before[0].as_object().unwrap().len(), 3);
        assert_eq!(parsed_before, vec![json!({ "x": 1, "x#3": 2, "x#2": 3 })]);
    }
}
