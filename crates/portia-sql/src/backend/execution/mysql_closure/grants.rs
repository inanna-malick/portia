//! Quote- and column-list-aware MySQL / MariaDB `SHOW GRANTS` parser proving metadata visibility
//! (`SELECT`, `TRIGGER`, `SHOW VIEW`) across global (`*.*`), schema (`` `db`.* ``), and table
//! (`` `db`.`tbl` ``) privilege scopes, including active roles and MySQL 8 `partial_revokes`.

use std::collections::BTreeMap;

pub(crate) const MYSQL_PRIV_SELECT: u8 = 1 << 0;
pub(crate) const MYSQL_PRIV_TRIGGER: u8 = 1 << 1;
pub(crate) const MYSQL_PRIV_SHOW_VIEW: u8 = 1 << 2;
pub(crate) const MYSQL_PRIV_ALL_CLOSURE: u8 =
    MYSQL_PRIV_SELECT | MYSQL_PRIV_TRIGGER | MYSQL_PRIV_SHOW_VIEW;

/// Effective table-, schema-, and global-level MySQL/MariaDB privileges parsed from `SHOW GRANTS`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MySqlSessionGrants {
    global_grants: u8,
    schema_grants: BTreeMap<String, u8>,
    table_grants: BTreeMap<(String, String), u8>,
    global_revokes: u8,
    schema_revokes: BTreeMap<String, u8>,
    table_revokes: BTreeMap<(String, String), u8>,
}

impl MySqlSessionGrants {
    #[must_use]
    pub(crate) fn effective_table_privs(&self, schema: &str, table: &str) -> u8 {
        let granted = self.global_grants
            | self.schema_grants.get(schema).copied().unwrap_or(0)
            | self
                .table_grants
                .get(&(schema.to_string(), table.to_string()))
                .copied()
                .unwrap_or(0);
        let revoked = self.global_revokes
            | self.schema_revokes.get(schema).copied().unwrap_or(0)
            | self
                .table_revokes
                .get(&(schema.to_string(), table.to_string()))
                .copied()
                .unwrap_or(0);
        granted & !revoked
    }

    #[must_use]
    pub(crate) fn effective_schema_privs(&self, schema: &str) -> u8 {
        let granted = self.global_grants | self.schema_grants.get(schema).copied().unwrap_or(0);
        let mut revoked =
            self.global_revokes | self.schema_revokes.get(schema).copied().unwrap_or(0);
        // Fail closed if any table inside `schema` has a partial revoke removing SELECT/TRIGGER/SHOW VIEW:
        for ((rev_sch, _), &bits) in &self.table_revokes {
            if rev_sch == schema {
                revoked |= bits;
            }
        }
        granted & !revoked
    }

    /// True iff the principal provably holds full-table `SELECT` + `TRIGGER` on `(schema, table)`.
    #[must_use]
    pub(crate) fn has_table_select_and_trigger(&self, schema: &str, table: &str) -> bool {
        let req = MYSQL_PRIV_SELECT | MYSQL_PRIV_TRIGGER;
        (self.effective_table_privs(schema, table) & req) == req
    }

    /// True iff the principal provably holds schema-wide (or global) `SELECT` + `TRIGGER` on `schema.*`,
    /// guaranteeing `information_schema.REFERENTIAL_CONSTRAINTS` and `TRIGGERS` expose every
    /// incoming cascading child table in `schema`.
    #[must_use]
    pub(crate) fn has_schema_select_and_trigger(&self, schema: &str) -> bool {
        let req = MYSQL_PRIV_SELECT | MYSQL_PRIV_TRIGGER;
        (self.effective_schema_privs(schema) & req) == req
    }

    /// True iff the principal provably holds `SHOW VIEW` + `SELECT` on `(schema, view)`.
    #[must_use]
    pub(crate) fn has_show_view_and_select(&self, schema: &str, view: &str) -> bool {
        let req = MYSQL_PRIV_SHOW_VIEW | MYSQL_PRIV_SELECT;
        (self.effective_table_privs(schema, view) & req) == req
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GrantTok {
    Word(String),
    Quoted(String),
    Star,
    Dot,
    Comma,
    LParen,
    RParen,
    Other,
}

fn tokenize_grant_line(raw: &str) -> Vec<GrantTok> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'`' | b'"' | b'\'' => {
                let quote = b as char;
                i += 1;
                let mut val = String::new();
                while i < bytes.len() {
                    let ch = raw[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                    if ch == quote {
                        if i < bytes.len() && bytes[i] == b {
                            val.push(quote);
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        val.push(ch);
                    }
                }
                out.push(GrantTok::Quoted(val));
            }
            b'*' => {
                out.push(GrantTok::Star);
                i += 1;
            }
            b'.' => {
                out.push(GrantTok::Dot);
                i += 1;
            }
            b',' => {
                out.push(GrantTok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(GrantTok::LParen);
                i += 1;
            }
            b')' => {
                out.push(GrantTok::RParen);
                i += 1;
            }
            _ if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'\\' || b == b'%' => {
                let start = i;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_alphanumeric()
                        || c == b'_'
                        || c == b'$'
                        || c == b'\\'
                        || c == b'%'
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                out.push(GrantTok::Word(raw[start..i].to_string()));
            }
            _ => {
                out.push(GrantTok::Other);
                let ch = raw[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn unescape_mysql_schema_grant_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(&nxt @ ('_' | '%')) = chars.peek() {
                out.push(nxt);
                chars.next();
                continue;
            }
        }
        out.push(ch);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GrantTargetScope {
    Global,
    Schema(String),
    Table(String, String),
}

fn parse_priv_bits(priv_tokens: &[GrantTok]) -> u8 {
    let mut bits = 0u8;
    let mut depth = 0usize;
    let mut cur_words: Vec<String> = Vec::new();
    let mut had_parens = false;

    let flush_item = |words: &[String], parens: bool, acc: &mut u8| {
        if parens || words.is_empty() {
            // Column-restricted privileges such as `SELECT (id)` never satisfy whole-table closure.
            return;
        }
        let joined = words.join(" ");
        match joined.as_str() {
            "ALL" | "ALL PRIVILEGES" => *acc |= MYSQL_PRIV_ALL_CLOSURE,
            "SELECT" => *acc |= MYSQL_PRIV_SELECT,
            "TRIGGER" => *acc |= MYSQL_PRIV_TRIGGER,
            "SHOW VIEW" => *acc |= MYSQL_PRIV_SHOW_VIEW,
            _ => {}
        }
    };

    for tok in priv_tokens {
        match tok {
            GrantTok::LParen => {
                depth += 1;
                had_parens = true;
            }
            GrantTok::RParen => {
                depth = depth.saturating_sub(1);
            }
            GrantTok::Comma if depth == 0 => {
                flush_item(&cur_words, had_parens, &mut bits);
                cur_words.clear();
                had_parens = false;
            }
            GrantTok::Word(w) if depth == 0 => {
                cur_words.push(w.to_ascii_uppercase());
            }
            _ => {}
        }
    }
    flush_item(&cur_words, had_parens, &mut bits);
    bits
}

fn extract_ident(tok: &GrantTok) -> Option<String> {
    match tok {
        GrantTok::Word(w) | GrantTok::Quoted(w) => Some(w.clone()),
        _ => None,
    }
}

fn parse_target_scope(active_schema: &str, scope_tokens: &[GrantTok]) -> Option<GrantTargetScope> {
    if scope_tokens.is_empty() {
        return None;
    }
    let mut s = scope_tokens;
    if let Some(GrantTok::Word(obj_kw)) = s.first() {
        let up = obj_kw.to_ascii_uppercase();
        match up.as_str() {
            "PROCEDURE" | "FUNCTION" | "SEQUENCE" | "PACKAGE" => return None,
            "TABLE" if s.len() > 1 => {
                s = &s[1..];
            }
            _ => {}
        }
    }
    match s {
        [GrantTok::Star, GrantTok::Dot, GrantTok::Star] => Some(GrantTargetScope::Global),
        [GrantTok::Star] if !active_schema.is_empty() => {
            Some(GrantTargetScope::Schema(active_schema.to_string()))
        }
        [GrantTok::Star] => Some(GrantTargetScope::Global),
        [db_tok, GrantTok::Dot, GrantTok::Star] => {
            let db = unescape_mysql_schema_grant_ident(&extract_ident(db_tok)?);
            Some(GrantTargetScope::Schema(db))
        }
        [db_tok, GrantTok::Dot, tbl_tok] => {
            let db = extract_ident(db_tok)?;
            let tbl = extract_ident(tbl_tok)?;
            Some(GrantTargetScope::Table(db, tbl))
        }
        [tbl_tok] if !active_schema.is_empty() => {
            let tbl = extract_ident(tbl_tok)?;
            Some(GrantTargetScope::Table(active_schema.to_string(), tbl))
        }
        _ => None,
    }
}

/// Parse all rows returned by MySQL / MariaDB `SHOW GRANTS` (which includes active session roles
/// alongside direct account privileges and MySQL 8 `partial_revokes` `REVOKE` rows).
#[must_use]
pub(crate) fn parse_mysql_show_grants(
    active_schema: &str,
    grant_lines: &[String],
) -> MySqlSessionGrants {
    let mut out = MySqlSessionGrants::default();

    for line in grant_lines {
        let toks = tokenize_grant_line(line);
        let Some(GrantTok::Word(head_raw)) = toks.first() else {
            continue;
        };
        let is_revoke = match head_raw.to_ascii_uppercase().as_str() {
            "GRANT" => false,
            "REVOKE" => true,
            _ => continue,
        };
        if matches!(
            toks.get(1),
            Some(GrantTok::Word(w)) if w.eq_ignore_ascii_case("PROXY")
        ) {
            continue;
        }

        // Locate top-level `ON` and `TO`/`FROM` outside parentheses:
        let mut depth = 0usize;
        let mut on_idx = None;
        let mut tail_idx = None;
        let tail_kw = if is_revoke { "FROM" } else { "TO" };
        for (idx, tok) in toks.iter().enumerate().skip(1) {
            match tok {
                GrantTok::LParen => depth += 1,
                GrantTok::RParen => depth = depth.saturating_sub(1),
                GrantTok::Word(w) if depth == 0 => {
                    if on_idx.is_none() && w.eq_ignore_ascii_case("ON") {
                        on_idx = Some(idx);
                    } else if on_idx.is_some() && w.eq_ignore_ascii_case(tail_kw) {
                        tail_idx = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let (Some(on_pos), Some(end_pos)) = (on_idx, tail_idx) else {
            // `REVOKE ALL PRIVILEGES, GRANT OPTION FROM ...` (without `ON`) strips everything:
            if is_revoke {
                let bits = parse_priv_bits(&toks[1..]);
                out.global_revokes |= bits;
            }
            continue;
        };
        if on_pos <= 1 || end_pos <= on_pos + 1 {
            continue;
        }
        let bits = parse_priv_bits(&toks[1..on_pos]);
        if bits == 0 {
            continue;
        }
        let Some(scope) = parse_target_scope(active_schema, &toks[on_pos + 1..end_pos]) else {
            continue;
        };
        match (is_revoke, scope) {
            (false, GrantTargetScope::Global) => out.global_grants |= bits,
            (false, GrantTargetScope::Schema(sch)) => {
                *out.schema_grants.entry(sch).or_insert(0) |= bits;
            }
            (false, GrantTargetScope::Table(sch, tbl)) => {
                *out.table_grants.entry((sch, tbl)).or_insert(0) |= bits;
            }
            (true, GrantTargetScope::Global) => out.global_revokes |= bits,
            (true, GrantTargetScope::Schema(sch)) => {
                *out.schema_revokes.entry(sch).or_insert(0) |= bits;
            }
            (true, GrantTargetScope::Table(sch, tbl)) => {
                *out.table_revokes.entry((sch, tbl)).or_insert(0) |= bits;
            }
        }
    }

    out
}
