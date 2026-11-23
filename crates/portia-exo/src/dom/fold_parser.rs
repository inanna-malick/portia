//! Pure-Rust recursive-descent parser for [`super::FoldProgram`] (`MAX_FOLD_AST_NODES = 256`, `0` I/O).

use super::{FoldExpr, FoldProgram, FoldStmt, TurnSelector, MAX_FOLD_AST_NODES};
use crate::error::ModelVisibleToolError;
use crate::types::{TurnId, WorkspaceRelPath};

struct FoldParser<'a> {
    src: &'a str,
    pos: usize,
    ast_nodes: usize,
}

impl<'a> FoldParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            ast_nodes: 0,
        }
    }

    fn err(&self, detail: impl Into<String>) -> ModelVisibleToolError {
        ModelVisibleToolError::InvalidFoldScript {
            detail: format!("{} (at byte {})", detail.into(), self.pos),
        }
    }

    fn bump_node(&mut self) -> Result<(), ModelVisibleToolError> {
        self.ast_nodes = self.ast_nodes.saturating_add(1);
        if self.ast_nodes > MAX_FOLD_AST_NODES {
            return Err(self.err(format!(
                "fold script exceeded MAX_FOLD_AST_NODES ({MAX_FOLD_AST_NODES})"
            )));
        }
        Ok(())
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn skip_inline_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ' ' | '\t' | '\r') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_all_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_separators(&mut self) {
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n' | ';') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn consume_str(&mut self, lit: &str) -> bool {
        if self.rest().starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), ModelVisibleToolError> {
        self.skip_all_ws();
        match self.peek_char() {
            Some(ch) if ch == expected => {
                self.pos += ch.len_utf8();
                Ok(())
            }
            other => Err(self.err(format!("expected `{expected}`, found {other:?}"))),
        }
    }

    fn parse_ident(&mut self) -> Result<&'a str, ModelVisibleToolError> {
        self.skip_all_ws();
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected identifier"));
        }
        Ok(&self.src[start..self.pos])
    }

    fn parse_string_lit(&mut self) -> Result<String, ModelVisibleToolError> {
        self.skip_all_ws();
        let quote = match self.peek_char() {
            Some(q @ ('"' | '\'')) => {
                self.pos += 1;
                q
            }
            other => return Err(self.err(format!("expected quoted string literal, found {other:?}"))),
        };
        let mut out = String::new();
        while let Some(ch) = self.peek_char() {
            self.pos += ch.len_utf8();
            if ch == quote {
                if out.contains('\0') {
                    return Err(self.err("NUL byte forbidden in fold string literal"));
                }
                return Ok(out);
            }
            if ch == '\0' {
                return Err(self.err("NUL byte forbidden in fold string literal"));
            }
            if ch == '\\' {
                let esc = self
                    .peek_char()
                    .ok_or_else(|| self.err("unterminated escape sequence in string literal"))?;
                self.pos += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        return Err(self.err(format!("unsupported escape `\\{other}` in string")))
                    }
                }
            } else {
                out.push(ch);
            }
        }
        Err(self.err("unclosed string literal"))
    }

    fn parse_nonneg_usize(&mut self, label: &str) -> Result<usize, ModelVisibleToolError> {
        self.skip_all_ws();
        if self.peek_char() == Some('-') {
            return Err(self.err(format!("{label} must not be negative")));
        }
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err(format!("expected non-negative integer for {label}")));
        }
        self.src[start..self.pos]
            .parse::<usize>()
            .map_err(|e| self.err(format!("invalid integer for {label}: {e}")))
    }

    fn parse_line_bounds(&mut self) -> Result<(usize, usize), ModelVisibleToolError> {
        let lo = self.parse_nonneg_usize("lo")?;
        if lo == 0 {
            return Err(self.err("line bound `lo` is 1-indexed and must be >= 1"));
        }
        self.expect_char(',')?;
        let hi = self.parse_nonneg_usize("hi")?;
        if hi == 0 {
            return Err(self.err("line bound `hi` is 1-indexed and must be >= 1"));
        }
        if lo > hi {
            return Err(self.err(format!("inverted line bounds: lo ({lo}) > hi ({hi})")));
        }
        Ok((lo, hi))
    }

    fn parse_rel_path(&mut self) -> Result<WorkspaceRelPath, ModelVisibleToolError> {
        let raw = self.parse_string_lit()?;
        if raw != raw.trim() {
            return Err(self.err("workspace path must not have leading/trailing whitespace"));
        }
        WorkspaceRelPath::new(raw)
            .map_err(|e| self.err(format!("invalid workspace path in fold script: {e}")))
    }

    fn parse_turn_slug_str(&self, raw: &str) -> Result<TurnId, ModelVisibleToolError> {
        if matches!(raw, "goal" | "system") {
            return Err(self.err(format!("cannot delete or slice indestructible `ctx.{raw}`")));
        }
        TurnId::parse_slug(raw)
            .ok_or_else(|| self.err(format!("invalid turn selector {raw:?}; expected t0, t1, ...")))
    }

    fn parse_del_stmt(&mut self) -> Result<FoldStmt, ModelVisibleToolError> {
        self.bump_node()?;
        let after_del = self.pos;
        self.skip_inline_ws();
        if self.pos == after_del {
            return Err(self.err("expected whitespace after `del` keyword"));
        }
        let target_root = self.parse_ident()?;
        if target_root != "ctx" {
            return Err(self.err(format!("expected `ctx` after `del`, found {target_root:?}")));
        }
        self.skip_all_ws();
        let selector = if self.consume_str(".") {
            let member = self.parse_ident()?;
            if matches!(member, "goal" | "system") {
                return Err(self.err(format!("cannot delete indestructible `ctx.{member}`")));
            }
            if member == "before_last" {
                self.expect_char('(')?;
                let keep_last = self.parse_nonneg_usize("keep_last")?;
                self.expect_char(')')?;
                self.bump_node()?;
                TurnSelector::AllBeforeLast { keep_last }
            } else {
                let from = self.parse_turn_slug_str(member)?;
                self.skip_inline_ws();
                if self.consume_str("..=") || self.consume_str(":") {
                    let to_ident = self.parse_ident()?;
                    let to = self.parse_turn_slug_str(to_ident)?;
                    if from.0 > to.0 {
                        return Err(self.err(format!(
                            "inverted turn delete range {from}..={to}"
                        )));
                    }
                    self.bump_node()?;
                    TurnSelector::RangeInclusive { from, to }
                } else {
                    self.bump_node()?;
                    TurnSelector::Single(from)
                }
            }
        } else if self.consume_str("[") {
            self.skip_all_ws();
            if self.consume_str(":-") {
                let keep_last = self.parse_nonneg_usize("keep_last")?;
                self.expect_char(']')?;
                self.bump_node()?;
                TurnSelector::AllBeforeLast { keep_last }
            } else if matches!(self.peek_char(), Some('"' | '\'')) {
                let first = self.parse_string_lit()?;
                let from = self.parse_turn_slug_str(&first)?;
                self.skip_all_ws();
                if self.consume_str(":") {
                    let second = self.parse_string_lit()?;
                    let to = self.parse_turn_slug_str(&second)?;
                    if from.0 > to.0 {
                        return Err(self.err(format!("inverted turn range {from}:{to}")));
                    }
                    self.expect_char(']')?;
                    self.bump_node()?;
                    TurnSelector::RangeInclusive { from, to }
                } else {
                    self.expect_char(']')?;
                    self.bump_node()?;
                    TurnSelector::Single(from)
                }
            } else {
                let first = self.parse_ident()?;
                let from = self.parse_turn_slug_str(first)?;
                self.skip_all_ws();
                if self.consume_str(":") || self.consume_str("..=") {
                    let second = self.parse_ident()?;
                    let to = self.parse_turn_slug_str(second)?;
                    if from.0 > to.0 {
                        return Err(self.err(format!("inverted turn range {from}:{to}")));
                    }
                    self.expect_char(']')?;
                    self.bump_node()?;
                    TurnSelector::RangeInclusive { from, to }
                } else {
                    self.expect_char(']')?;
                    self.bump_node()?;
                    TurnSelector::Single(from)
                }
            }
        } else {
            return Err(self.err("expected `.tN` or `[...]` turn selector after `del ctx`"));
        };

        Ok(FoldStmt::DeleteTurns { selector })
    }

    fn parse_ctx_stmt(&mut self) -> Result<FoldStmt, ModelVisibleToolError> {
        self.bump_node()?;
        self.expect_char('.')?;
        let head = self.parse_ident()?;
        if matches!(head, "goal" | "system") {
            return Err(self.err(format!("cannot mutate indestructible `ctx.{head}`")));
        }

        self.skip_inline_ws();
        if self.peek_char() == Some('[') {
            let turn = self.parse_turn_slug_str(head)?;
            self.expect_char('[')?;
            let path = self.parse_rel_path()?;
            self.expect_char(']')?;
            self.expect_char('.')?;
            let op = self.parse_ident()?;
            if op != "slice" {
                return Err(self.err(format!(
                    "expected `.slice(lo, hi)` on turn file lens, found `.{op}`"
                )));
            }
            self.expect_char('(')?;
            let (lo, hi) = self.parse_line_bounds()?;
            self.expect_char(')')?;
            self.bump_node()?;
            return Ok(FoldStmt::SliceReadExcerpt { turn, path, lo, hi });
        }

        let mut steps = Vec::new();
        let mut current_method = head;
        loop {
            self.expect_char('(')?;
            match current_method {
                "keep_goal" => {
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::KeepGoal);
                }
                "h2" => {
                    let title = self.parse_string_lit()?;
                    self.expect_char(',')?;
                    let markdown_body = self.parse_string_lit()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::H2Section {
                        title,
                        markdown_body,
                    });
                }
                "pin_file" => {
                    let path = self.parse_rel_path()?;
                    self.expect_char(',')?;
                    let (lo, hi) = self.parse_line_bounds()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::PinFile { path, lo, hi });
                }
                "keep_last_turns" => {
                    let count = self.parse_nonneg_usize("keep_last_turns")?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::KeepLastTurns { count });
                }
                "build" => {
                    self.expect_char(')')?;
                    if steps.is_empty() {
                        return Err(self.err("retention chain `ctx.build()` must contain >= 1 step"));
                    }
                    return Ok(FoldStmt::RetentionChain { steps });
                }
                other => {
                    return Err(self.err(format!("unknown fold retention method `{other}`")));
                }
            }

            self.skip_all_ws();
            if !self.consume_str(".") {
                return Err(self.err("fluent `ctx` retention chain must terminate with `.build()`"));
            }
            current_method = self.parse_ident()?;
        }
    }

    fn parse_program(&mut self) -> Result<FoldProgram, ModelVisibleToolError> {
        let mut statements = Vec::new();
        self.skip_separators();
        while self.pos < self.src.len() {
            let kw = self.parse_ident()?;
            let stmt = match kw {
                "del" => self.parse_del_stmt()?,
                "ctx" => self.parse_ctx_stmt()?,
                other => {
                    return Err(self.err(format!(
                        "unexpected statement start {other:?}; expected `ctx` or `del`"
                    )))
                }
            };
            statements.push(stmt);

            self.skip_inline_ws();
            if self.pos < self.src.len() {
                match self.peek_char() {
                    Some(';' | '\n') => self.skip_separators(),
                    other => {
                        return Err(self.err(format!(
                            "expected `;` or newline after fold statement, found {other:?}"
                        )))
                    }
                }
            }
        }
        if statements.is_empty() {
            return Err(self.err("fold script must contain at least one statement"));
        }
        Ok(FoldProgram {
            statements,
            ast_node_count: self.ast_nodes,
        })
    }
}

/// Parse a `fold` retention script into a bounded [`FoldProgram`], returning [`ModelVisibleToolError`]
/// on syntax errors, unknown methods, negative/inverted line bounds, or `> MAX_FOLD_AST_NODES`.
pub fn parse_fold_program(script: &str) -> Result<FoldProgram, ModelVisibleToolError> {
    if script.contains('\0') {
        return Err(ModelVisibleToolError::InvalidFoldScript {
            detail: "fold script must not contain NUL bytes".to_string(),
        });
    }
    FoldParser::new(script).parse_program()
}
