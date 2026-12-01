//! Structural SQL lexemes retain the exact bytes of quoted identifiers and the worker's BPE partition.
//! Bound identities are catalog facts; an ambiguous occurrence never gets an invented owning table.
use anyhow::{ensure, Context, Result};
use portia_sql::{
    bind_sql_for_dialect, session::LiveSqlSessionDriver, BoundSqlStatement, TableSchema,
};
use serde::{Deserialize, Serialize};
use sqlparser::{
    dialect::SQLiteDialect,
    keywords::Keyword,
    tokenizer::{Token, Tokenizer},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LexemeRange {
    bytes: [usize; 2],
    tokens: [usize; 2],
}

impl LexemeRange {
    fn new(lo: usize, hi: usize) -> Self {
        Self {
            bytes: [lo, hi],
            tokens: [0; 2],
        }
    }
    pub(super) fn project(&mut self, offsets: &[usize]) -> Result<()> {
        let [lo, hi] = self.bytes;
        ensure!(
            lo < hi && hi <= *offsets.last().context("missing token offsets")?,
            "lexeme outside its worker span"
        );
        self.tokens = [
            offsets.partition_point(|&b| b <= lo) - 1,
            offsets.partition_point(|&b| b < hi),
        ];
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct NamePosition {
    name: String,
    #[serde(flatten)]
    range: LexemeRange,
}

#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct BoundSqlTape {
    tables: Vec<String>,
    columns: Vec<(String, Option<String>)>,
    select: Vec<LexemeRange>,
    join: Vec<LexemeRange>,
    identifiers: Vec<NamePosition>,
}
impl BoundSqlTape {
    /// Only uniquely bound post-JOIN columns can select an observed DDL row.
    /// Shared column names across queried tables have no unique location here.
    pub(super) fn joined_columns(&self) -> impl Iterator<Item = (&str, &str, usize)> {
        self.identifiers.iter().filter_map(|name| {
            let first = name.range.tokens[0];
            if !self.join.iter().any(|j| j.tokens[1] <= first) {return None}
            let owners: std::collections::BTreeSet<_> = self.columns.iter()
                .filter(|(_,column)|column.as_ref().is_some_and(|column|column.eq_ignore_ascii_case(&name.name)))
                .map(|(table,_)|table.as_str()).collect();
            (owners.len()==1).then(||(*owners.first().unwrap(),name.name.as_str(),name.range.tokens[1]))
        })
    }
    pub(super) fn select_end(&self) -> Option<usize> {self.select.first().map(|r|r.tokens[1])}

    pub(super) fn project(&mut self, offsets: &[usize]) -> Result<()> {
        for r in self
            .select
            .iter_mut()
            .chain(&mut self.join)
            .chain(self.identifiers.iter_mut().map(|n| &mut n.range))
        {
            r.project(offsets)?;
        }
        Ok(())
    }
}

pub(in crate::nursery_cmd) struct BoundSource {
    tables: Vec<String>,
    columns: Vec<(String, Option<String>)>,
}

impl BoundSource {
    pub(in crate::nursery_cmd) fn read(driver: &LiveSqlSessionDriver, sql: &str) -> Result<Self> {
        let catalog = driver.inspect_schema_metadata()?;
        let BoundSqlStatement::Read(bound) =
            bind_sql_for_dialect(sql, driver.dialect(), Some(&catalog))?
        else {
            anyhow::bail!("expected a bound READ");
        };
        Ok(Self {
            tables: bound
                .referenced_tables
                .into_iter()
                .map(|t| t.into_inner())
                .collect(),
            columns: bound
                .column_refs
                .into_iter()
                .map(|(t, c)| (t.into_inner(), c))
                .collect(),
        })
    }

    pub(super) fn locate(&self, sql: &str, start: usize) -> Result<BoundSqlTape> {
        let mut result = BoundSqlTape {
            tables: self.tables.clone(),
            columns: self.columns.clone(),
            select: Vec::new(),
            join: Vec::new(),
            identifiers: Vec::new(),
        };
        for (token, lo, hi) in sql_tokens(sql)? {
            if let Token::Word(w) = token {
                let range = LexemeRange::new(start + lo, start + hi);
                match w.keyword {
                    Keyword::SELECT => result.select.push(range),
                    Keyword::JOIN => result.join.push(range),
                    _ if self.tables.iter().any(|t| t.eq_ignore_ascii_case(&w.value))
                        || self.columns.iter().any(|(_, c)| {
                            c.as_ref().is_some_and(|n| n.eq_ignore_ascii_case(&w.value))
                        }) =>
                    {
                        result.identifiers.push(NamePosition {
                            name: w.value,
                            range,
                        })
                    }
                    _ => {}
                }
            }
        }
        Ok(result)
    }
}

// sqlparser reports one-based character coordinates, while Rust strings and the checkpoint use UTF-8 bytes.
fn sql_tokens(sql: &str) -> Result<Vec<(Token, usize, usize)>> {
    let tagged = Tokenizer::new(&SQLiteDialect {}, sql).tokenize_with_location()?;
    let mut lines = vec![Vec::new()];
    for (i, c) in sql.char_indices() {
        lines.last_mut().expect("initial line").push(i);
        if c == '\n' {
            lines.push(Vec::new());
        }
    }
    let starts: Vec<_> = tagged
        .iter()
        .map(|t| {
            let l = t.location;
            lines
                .get(l.line as usize - 1)
                .and_then(|line| line.get(l.column as usize - 1))
                .copied()
                .context("SQL lexer location outside source")
        })
        .collect::<Result<_>>()?;
    let ends = starts.iter().copied().skip(1).chain([sql.len()]);
    Ok(tagged
        .into_iter()
        .zip(starts.iter().copied().zip(ends))
        .map(|(t, (lo, hi))| (t.token, lo, hi))
        .collect())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct DdlTable {
    table: String,
    #[serde(flatten)]
    declaration: LexemeRange,
    columns: Vec<NamePosition>,
}

impl DdlTable {
    pub(super) fn table(&self) -> &str {&self.table}
    pub(super) fn table_token_end(&self) -> usize {self.declaration.tokens[1]}
    pub(super) fn columns(&self) -> impl Iterator<Item = (&str,usize)> {
        self.columns.iter().map(|c|(c.name.as_str(),c.range.tokens[1]))
    }
    pub(super) fn project(&mut self, offsets: &[usize]) -> Result<()> {
        self.declaration.project(offsets)?;
        for c in &mut self.columns {
            c.range.project(offsets)?;
        }
        Ok(())
    }
}

pub(super) fn ddl_positions(
    body: &str,
    byte_start: usize,
    schemas: &[&TableSchema],
) -> Result<Vec<DdlTable>> {
    let tokens = sql_tokens(body)?
        .into_iter()
        .filter(|(t, _, _)| !matches!(t, Token::Whitespace(_)))
        .collect::<Vec<_>>();
    let mut declarations = Vec::new();
    for (i, token) in tokens.windows(4).enumerate() {
        let [(Token::Word(create), _, _), (Token::Word(table), _, _), (Token::Word(name), lo, hi), (Token::LParen, _, _)] =
            token
        else {
            continue;
        };
        if create.keyword != Keyword::CREATE || table.keyword != Keyword::TABLE {
            continue;
        }
        let Some(schema) = schemas
            .iter()
            .find(|s| s.table_name.eq_ignore_ascii_case(&name.value))
        else {
            continue;
        };
        let mut columns = Vec::new();
        let mut depth = 1;
        let mut at_declaration = true;
        for (t, lo, hi) in &tokens[i + 4..] {
            if at_declaration {
                if let Token::Word(w) = t {
                    if let Some(c) = schema
                        .columns
                        .iter()
                        .find(|c| c.name.eq_ignore_ascii_case(&w.value))
                    {
                        columns.push(NamePosition {
                            name: c.name.clone(),
                            range: LexemeRange::new(byte_start + lo, byte_start + hi),
                        });
                    }
                }
            }
            at_declaration = *t == Token::Comma && depth == 1;
            match t {
                Token::LParen => depth += 1,
                Token::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
        declarations.push(DdlTable {
            table: schema.table_name.clone(),
            declaration: LexemeRange::new(byte_start + lo, byte_start + hi),
            columns,
        });
    }
    Ok(declarations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_sql::{ColumnConstraint, ColumnSchema};

    #[test]
    fn bindings_and_quoted_ddl_positions_share_actual_span_bytes() -> Result<()> {
        let source = BoundSource {
            tables: vec!["源".into(), "other".into()],
            columns: vec![("源".into(), Some("select".into()))],
        };
        let sql = "-- JOIN lies in a comment\nSELECT x.\"select\", 'JOIN' FROM \"源\" x JOIN other y ON y.id=x.id";
        let start = 7;
        let mut measured = source.locate(sql, start)?;
        // A worker token straddles the start of SELECT after the multibyte-free header.
        let expected = sql.find("SELECT").unwrap() + start;
        let offsets: Vec<_> = (0..=start + sql.len()).filter(|&i| i != expected).collect();
        measured.project(&offsets)?;
        assert_eq!(measured.select.len(), 1);
        assert_eq!(measured.select[0].bytes, [expected, expected + 6]);
        assert_eq!(offsets[measured.select[0].tokens[0]], expected - 1);
        assert_eq!(measured.join.len(), 1);
        assert_eq!(
            measured
                .identifiers
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            ["select", "源", "other"]
        );

        let schema = TableSchema::new(
            "源",
            vec![ColumnSchema::new(
                "select",
                "TEXT",
                ColumnConstraint::default(),
            )],
        );
        let ddl = "CREATE TABLE \"源\" (\n \"select\" TEXT -- \"hidden\" is a comment\n);";
        let tables = ddl_positions(ddl, 0, &[&schema])?;
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].columns.len(), 1);
        let [lo, hi] = tables[0].columns[0].range.bytes;
        assert_eq!(&ddl[lo..hi], "\"select\"");
        Ok(())
    }
}
