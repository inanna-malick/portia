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

fn is_audited_field(name: &str) -> bool {
    matches!(
        name,
        "finish" | "strict" | "loose" | "key" | "response" | "ntok" | "resp_sha256"
    )
}

fn is_row_field(name: &str) -> bool {
    is_audited_field(name) || matches!(name, "out" | "text")
}

const MIXED_ROW_ERROR: &str = "mixed custody row and rows envelope";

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
            if is_audited_field(&name) && row.contains_key(&name) {
                return Err(Fields::Error::custom(format!(
                    "duplicate audited field `{name}`"
                )));
            }
            row.insert(name, fields.next_value()?);
        }
        if row.contains_key("rows") && row.keys().any(|name| is_row_field(name)) {
            return Err(Fields::Error::custom(MIXED_ROW_ERROR));
        }
        Ok(AuditedRow(Value::Object(row)))
    }
}

impl<'de> Deserialize<'de> for AuditedRow {
    fn deserialize<Reader: Deserializer<'de>>(reader: Reader) -> Result<Self, Reader::Error> {
        reader.deserialize_map(RowVisitor)
    }
}

struct EnvelopeVisitor;

impl<'de> Visitor<'de> for EnvelopeVisitor {
    type Value = Option<&'de RawValue>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a custody row or a rows envelope")
    }

    fn visit_map<Fields: MapAccess<'de>>(
        self,
        mut fields: Fields,
    ) -> Result<Self::Value, Fields::Error> {
        let mut rows = None;
        let mut has_row_fields = false;
        while let Some(name) = fields.next_key::<String>()? {
            if name == "rows" {
                if rows.is_some() {
                    return Err(Fields::Error::duplicate_field("rows"));
                }
                rows = Some(fields.next_value::<&RawValue>()?);
            } else {
                has_row_fields |= is_row_field(&name);
                fields.next_value::<Value>()?;
            }
        }
        if has_row_fields && rows.is_some() {
            return Err(Fields::Error::custom(MIXED_ROW_ERROR));
        }
        Ok(rows)
    }
}

fn envelope_rows<'a>(text: &'a str, path: &Path) -> Result<Option<&'a RawValue>> {
    let mut reader = serde_json::Deserializer::from_str(text);
    let rows = (&mut reader)
        .deserialize_map(EnvelopeVisitor)
        .with_context(|| format!("invalid custody object in {}", path.display()))?;
    reader
        .end()
        .with_context(|| format!("invalid custody JSON in {}", path.display()))?;
    Ok(rows)
}

fn parse_row(text: &str) -> Result<Value> {
    ensure!(text.starts_with('{'), "expected a custody row object");
    Ok(serde_json::from_str::<AuditedRow>(text)?.0)
}

fn parse_array(array: &str, path: &Path) -> Result<Vec<Value>> {
    ensure!(
        array.trim_start().starts_with('['),
        "expected `rows` array in {}",
        path.display()
    );
    let rows: Vec<&RawValue> = serde_json::from_str(array)
        .with_context(|| format!("invalid custody rows in {}", path.display()))?;
    rows.into_iter()
        .enumerate()
        .map(|(index, raw)| {
            parse_row(raw.get())
                .with_context(|| format!("invalid custody rows[{index}] in {}", path.display()))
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
    let array = envelope_rows(&text, path)?
        .with_context(|| format!("missing `rows` array in {}", path.display()))?;
    parse_array(array.get(), path)
}

pub(super) fn load_json_rows_flexible(path: &Path) -> Result<Vec<Value>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed reading {}", path.display()))?;
    if text.trim_start().starts_with('[') {
        return parse_array(&text, path);
    }
    if let Some(root) = serde_json::from_str::<&RawValue>(&text)
        .ok()
        .filter(|raw| raw.get().starts_with('{'))
    {
        if let Some(array) =
            envelope_rows(root.get(), path)?.filter(|rows| rows.get().starts_with('['))
        {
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
            let row = parse_row(trimmed).with_context(location)?;
            visit(trimmed, row).with_context(location)?;
        }
    }
    Ok(())
}
