//! Pure-Rust recursive-descent parser for [`super::FoldProgram`] (`MAX_FOLD_AST_NODES = 256`, `0` I/O).

use super::markdown_ast::{parse_py_bracket_selector, PyBracketSelector};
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
        loop {
            while let Some(ch) = self.peek_char() {
                if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            if self.rest().starts_with('#') {
                while let Some(ch) = self.peek_char() {
                    self.pos += ch.len_utf8();
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn skip_separators(&mut self) {
        loop {
            while let Some(ch) = self.peek_char() {
                if matches!(ch, ' ' | '\t' | '\r' | '\n' | ';') {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            if self.rest().starts_with('#') {
                while let Some(ch) = self.peek_char() {
                    self.pos += ch.len_utf8();
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }
            break;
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

    /// Consume an optional Python keyword argument prefix `kw =` when `kw` is in `allowed`.
    fn consume_optional_kw_arg(&mut self, allowed: &[&str]) -> Result<(), ModelVisibleToolError> {
        self.skip_all_ws();
        let saved = self.pos;
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Ok(());
        }
        let ident = &self.src[start..self.pos];
        self.skip_all_ws();
        if self.peek_char() == Some('=') && !self.rest().starts_with("==") {
            self.pos += 1;
            if allowed.contains(&ident) {
                Ok(())
            } else {
                Err(self.err(format!(
                    "unexpected keyword argument `{ident}=` (expected one of {allowed:?})"
                )))
            }
        } else {
            self.pos = saved;
            Ok(())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ModelVisibleToolError> {
        if self.rest().len() < 4 {
            return Err(self.err("truncated \\uXXXX escape in string literal"));
        }
        let hex_str = self.rest()
            .get(..4)
            .ok_or_else(|| self.err("expected four ASCII hex digits after \\u"))?;
        if !hex_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(self.err(format!("invalid hex escape `\\u{hex_str}` in string")));
        }
        let val = u16::from_str_radix(hex_str, 16)
            .map_err(|e| self.err(format!("invalid hex escape `\\u{hex_str}`: {e}")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string_lit(&mut self) -> Result<String, ModelVisibleToolError> {
        self.skip_all_ws();
        let quote = match self.peek_char() {
            Some(q @ ('"' | '\'')) => {
                self.pos += 1;
                q
            }
            other => {
                return Err(self.err(format!("expected quoted string literal, found {other:?}")))
            }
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
            if matches!(ch, '\n' | '\r') {
                return Err(self.err("unescaped newline forbidden in fold string literal"));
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
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let u = self.parse_hex4()?;
                        if u == 0 {
                            return Err(self.err("NUL \\u0000 forbidden in fold string literal"));
                        }
                        if (0xD800..=0xDBFF).contains(&u) {
                            if !self.consume_str("\\u") {
                                return Err(self.err("unpaired high UTF-16 surrogate in string"));
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low UTF-16 surrogate in string"));
                            }
                            let combined = 0x10000
                                + ((u32::from(u) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let decoded = char::from_u32(combined)
                                .ok_or_else(|| self.err("invalid surrogate scalar value"))?;
                            out.push(decoded);
                        } else if (0xDC00..=0xDFFF).contains(&u) {
                            return Err(self.err("unpaired low UTF-16 surrogate in string"));
                        } else {
                            let decoded = char::from_u32(u32::from(u))
                                .ok_or_else(|| self.err("invalid unicode scalar escape"))?;
                            out.push(decoded);
                        }
                    }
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

    fn parse_string_list(&mut self) -> Result<Vec<String>, ModelVisibleToolError> {
        self.expect_char('[')?;
        let mut items = Vec::new();
        self.skip_all_ws();
        if self.consume_str("]") {
            return Ok(items);
        }
        loop {
            self.bump_node()?;
            items.push(self.parse_string_lit()?);
            self.skip_all_ws();
            if self.consume_str(",") {
                self.skip_all_ws();
                if self.consume_str("]") {
                    break;
                }
            } else {
                self.expect_char(']')?;
                break;
            }
        }
        Ok(items)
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
        self.consume_optional_kw_arg(&["lo", "start"])?;
        let lo = self.parse_nonneg_usize("lo")?;
        if lo == 0 {
            return Err(self.err("line bound `lo` is 1-indexed and must be >= 1"));
        }
        self.expect_char(',')?;
        self.consume_optional_kw_arg(&["hi", "end"])?;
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
        crate::schema::wire_codec::strict_rel_path(&raw, "Fold")
            .map_err(|error| self.err(format!("invalid workspace path {raw:?} in fold script: {error}")))
    }

    fn parse_turn_slug_str(&self, raw: &str) -> Result<TurnId, ModelVisibleToolError> {
        if matches!(raw, "goal" | "system") {
            return Err(self.err(format!("cannot delete or slice indestructible `ctx.{raw}`")));
        }
        TurnId::parse_slug(raw)
            .ok_or_else(|| self.err(format!("invalid turn selector {raw:?}; expected t0, t1, ...")))
    }

    fn parse_turn_arg(&mut self) -> Result<TurnId, ModelVisibleToolError> {
        self.skip_all_ws();
        if matches!(self.peek_char(), Some('"' | '\'')) {
            let s = self.parse_string_lit()?;
            self.parse_turn_slug_str(&s)
        } else {
            let ident = self.parse_ident()?;
            self.parse_turn_slug_str(ident)
        }
    }

    fn consume_thinking_suffix(&mut self) -> Result<bool, ModelVisibleToolError> {
        self.skip_inline_ws();
        if self.rest().starts_with("..=") || !self.consume_str(".") {
            return Ok(false);
        }
        if self.parse_ident()? != "thinking" {
            return Err(self.err("expected `thinking` after `.`"));
        }
        Ok(true)
    }

    fn parse_thinking_del_suffix(&mut self, turn: TurnId) -> Result<TurnSelector, ModelVisibleToolError> {
        self.expect_char('[')?;
        self.skip_all_ws();
        if matches!(self.peek_char(), Some('"' | '\'')) {
            let slug = self.parse_string_lit()?;
            if slug.trim().is_empty() {
                return Err(self.err("thinking section slug in `del` must be non-empty"));
            }
            self.expect_char(']')?;
            self.bump_node()?;
            return Ok(TurnSelector::ThinkingSection { turn, slug });
        }
        let mut bracket = String::from("[");
        bracket.push_str(self.take_slice_digits());
        self.skip_all_ws();
        if self.consume_str(":") {
            bracket.push(':');
            self.skip_all_ws();
            bracket.push_str(self.take_slice_digits());
        }
        self.expect_char(']')?;
        bracket.push(']');
        let sel = parse_py_bracket_selector(&bracket)
            .ok_or_else(|| self.err(format!("invalid thinking index or slice: {bracket}")))?;
        self.bump_node()?;
        match sel {
            PyBracketSelector::Index(idx) => {
                let hi = idx.checked_add(1);
                if idx == -1 {
                    Ok(TurnSelector::ThinkingSlice {
                        turn,
                        lo: Some(-1),
                        hi: None,
                    })
                } else {
                    Ok(TurnSelector::ThinkingSlice {
                        turn,
                        lo: Some(idx),
                        hi,
                    })
                }
            }
            PyBracketSelector::Slice { lo, hi } => Ok(TurnSelector::ThinkingSlice { turn, lo, hi }),
        }
    }

    fn take_slice_digits(&mut self) -> &'a str {
        let start = self.pos;
        self.consume_str("-");
        if !self.consume_str("0") {
            while self.peek_char().is_some_and(|ch| ch.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        &self.src[start..self.pos]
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
                self.consume_optional_kw_arg(&["k", "count", "turns", "keep_last"])?;
                let keep_last = self.parse_nonneg_usize("keep_last")?;
                self.expect_char(')')?;
                self.bump_node()?;
                TurnSelector::AllBeforeLast { keep_last }
            } else {
                let from = self.parse_turn_slug_str(member)?;
                self.skip_inline_ws();
                if self.consume_thinking_suffix()? {
                    self.parse_thinking_del_suffix(from)?
                } else if self.consume_str("..=") || self.consume_str(":") {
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
                    if self.consume_thinking_suffix()? {
                        return Err(self.err("cannot combine turn range slice with `.thinking`"));
                    }
                    self.bump_node()?;
                    TurnSelector::RangeInclusive { from, to }
                } else {
                    self.expect_char(']')?;
                    if self.consume_thinking_suffix()? {
                        self.parse_thinking_del_suffix(from)?
                    } else {
                        self.bump_node()?;
                        TurnSelector::Single(from)
                    }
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
                    if self.consume_thinking_suffix()? {
                        self.parse_thinking_del_suffix(from)?
                    } else {
                        self.bump_node()?;
                        TurnSelector::Single(from)
                    }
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

        // Support standalone turn-scoped thinking lenses:
        // `ctx.t1.trim_thinking("slug", "summary")` or `ctx.t1.drop_sections_except(["a", "b"])`
        if let Ok(turn) = TurnId::parse_slug(head).ok_or(()) {
            self.expect_char('.')?;
            let op = self.parse_ident()?;
            match op {
                "trim_thinking" | "replace_section" => {
                    self.expect_char('(')?;
                    self.consume_optional_kw_arg(&["slug", "section"])?;
                    let slug = self.parse_string_lit()?;
                    if slug.trim().is_empty() {
                        return Err(self.err("thinking section slug must be non-empty"));
                    }
                    self.expect_char(',')?;
                    self.consume_optional_kw_arg(&["summary", "body"])?;
                    let summary_markdown = self.parse_string_lit()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    return Ok(FoldStmt::RetentionChain {
                        steps: vec![FoldExpr::TrimThinking {
                            turn,
                            slug,
                            summary_markdown,
                        }],
                    });
                }
                "drop_sections_except" => {
                    self.expect_char('(')?;
                    self.consume_optional_kw_arg(&["keep", "slugs", "keep_slugs"])?;
                    let keep_slugs = self.parse_string_list()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    return Ok(FoldStmt::RetentionChain {
                        steps: vec![FoldExpr::DropThinkingSectionsExcept { turn, keep_slugs }],
                    });
                }
                other => {
                    return Err(self.err(format!(
                        "unknown turn-scoped lens `.{other}` on `ctx.{turn}`"
                    )));
                }
            }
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
                "h2" | "section" => {
                    self.consume_optional_kw_arg(&["title", "heading"])?;
                    let title = self.parse_string_lit()?;
                    self.expect_char(',')?;
                    self.consume_optional_kw_arg(&["body", "markdown_body", "summary"])?;
                    let markdown_body = self.parse_string_lit()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::H2Section {
                        title,
                        markdown_body,
                    });
                }
                "pin_file" => {
                    self.consume_optional_kw_arg(&["path", "file"])?;
                    let path = self.parse_rel_path()?;
                    self.expect_char(',')?;
                    let (lo, hi) = self.parse_line_bounds()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::PinFile { path, lo, hi });
                }
                "trim_thinking" | "replace_section" => {
                    self.consume_optional_kw_arg(&["turn", "turn_id"])?;
                    let turn = self.parse_turn_arg()?;
                    self.expect_char(',')?;
                    self.consume_optional_kw_arg(&["slug", "section"])?;
                    let slug = self.parse_string_lit()?;
                    if slug.trim().is_empty() {
                        return Err(self.err("thinking section slug must be non-empty"));
                    }
                    self.expect_char(',')?;
                    self.consume_optional_kw_arg(&["summary", "body"])?;
                    let summary_markdown = self.parse_string_lit()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::TrimThinking {
                        turn,
                        slug,
                        summary_markdown,
                    });
                }
                "drop_sections_except" => {
                    self.consume_optional_kw_arg(&["turn", "turn_id"])?;
                    let turn = self.parse_turn_arg()?;
                    self.expect_char(',')?;
                    self.consume_optional_kw_arg(&["keep", "slugs", "keep_slugs"])?;
                    let keep_slugs = self.parse_string_list()?;
                    self.expect_char(')')?;
                    self.bump_node()?;
                    steps.push(FoldExpr::DropThinkingSectionsExcept { turn, keep_slugs });
                }
                "keep_last_turns" => {
                    self.consume_optional_kw_arg(&["k", "count", "turns", "keep_last"])?;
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
            let wrapped_in_parens = self.consume_str("(");
            if wrapped_in_parens {
                self.skip_all_ws();
            }
            let kw = self.parse_ident()?;
            let stmt = match kw {
                "del" => {
                    if wrapped_in_parens {
                        return Err(self.err("`del` statement cannot be wrapped in `(...)`"));
                    }
                    self.parse_del_stmt()?
                }
                "ctx" => self.parse_ctx_stmt()?,
                other => {
                    return Err(self.err(format!(
                        "unexpected statement start {other:?}; expected `ctx` or `del`"
                    )))
                }
            };
            if wrapped_in_parens {
                self.expect_char(')')?;
            }
            statements.push(stmt);

            self.skip_inline_ws();
            if self.pos < self.src.len() {
                match self.peek_char() {
                    Some(';' | '\n' | '#') => self.skip_separators(),
                    None => break,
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
