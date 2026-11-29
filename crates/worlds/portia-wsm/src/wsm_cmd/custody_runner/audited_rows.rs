use anyhow::{ensure, Context, Result};
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{value::RawValue, Map, Value};
use std::{
    fmt, fs,
    io::{BufRead, BufReader},
    path::Path,
};

struct AuditedRow(Value);

struct RowVisitor;

impl<'de> Visitor<'de> for RowVisitor {
    type Value = AuditedRow;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a custody row object")
    }

    fn visit_map<Fields: MapAccess<'de>>(
        self,
        mut fields: Fields,
    ) -> Result<AuditedRow, Fields::Error> {
        let mut row = Map::new();
        while let Some(name) = fields.next_key::<String>()? {
            if matches!(name.as_str(), "finish" | "strict" | "loose" | "key")
                && row.contains_key(&name)
            {
                return Err(Fields::Error::custom(format!(
                    "duplicate audited field `{name}`"
                )));
            }
            row.insert(name, fields.next_value()?);
        }
        Ok(AuditedRow(Value::Object(row)))
    }
}

impl<'de> Deserialize<'de> for AuditedRow {
    fn deserialize<Reader: Deserializer<'de>>(reader: Reader) -> Result<Self, Reader::Error> {
        reader.deserialize_map(RowVisitor)
    }
}

#[derive(Deserialize)]
struct RowsEnvelope<'a> {
    #[serde(borrow)]
    rows: Option<&'a RawValue>,
}

fn parse_array(array: &str, path: &Path) -> Result<Vec<Value>> {
    let rows: Vec<&RawValue> = serde_json::from_str(array)
        .with_context(|| format!("invalid custody rows in {}", path.display()))?;
    rows.into_iter()
        .enumerate()
        .map(|(index, raw)| {
            let row: AuditedRow = serde_json::from_str(raw.get())
                .with_context(|| format!("invalid custody rows[{index}] in {}", path.display()))?;
            Ok(row.0)
        })
        .collect()
}

pub(super) fn load_scorer_rows(path: &Path) -> Result<Vec<Value>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed reading {}", path.display()))?;
    ensure!(
        text.trim_start().starts_with('{'),
        "expected scorer envelope in {}",
        path.display()
    );
    let envelope: RowsEnvelope = serde_json::from_str(&text)
        .with_context(|| format!("invalid scorer envelope in {}", path.display()))?;
    let array = envelope
        .rows
        .with_context(|| format!("missing `rows` array in {}", path.display()))?;
    parse_array(array.get(), path)
}

pub(super) fn load_json_rows_flexible(path: &Path) -> Result<Vec<Value>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed reading {}", path.display()))?;
    if text.trim_start().starts_with('[') {
        return parse_array(&text, path);
    }
    if let Ok(root) = serde_json::from_str::<&RawValue>(&text) {
        let envelope: RowsEnvelope = serde_json::from_str(root.get())
            .with_context(|| format!("invalid custody object in {}", path.display()))?;
        if let Some(array) = envelope.rows.filter(|rows| rows.get().starts_with('[')) {
            return parse_array(array.get(), path);
        }
    }
    let mut rows = Vec::new();
    visit_jsonl_rows(path, text.as_bytes(), |_, row| {
        rows.push(row);
        Ok(())
    })?;
    ensure!(
        !rows.is_empty(),
        "no custody rows found in {}",
        path.display()
    );
    Ok(rows)
}

pub(super) fn visit_generation_jsonl(
    path: &Path,
    visit: impl FnMut(&str, Value) -> Result<()>,
) -> Result<()> {
    let file =
        fs::File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    visit_jsonl_rows(path, BufReader::new(file), visit)
}

fn visit_jsonl_rows(
    path: &Path,
    input: impl BufRead,
    mut visit: impl FnMut(&str, Value) -> Result<()>,
) -> Result<()> {
    for (idx, line) in input.lines().enumerate() {
        let line =
            line.with_context(|| format!("failed reading {}:{}", path.display(), idx + 1))?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let location = || format!("invalid JSONL row at {}:{}", path.display(), idx + 1);
            let row: AuditedRow = serde_json::from_str(trimmed).with_context(location)?;
            visit(trimmed, row.0).with_context(location)?;
        }
    }
    Ok(())
}
