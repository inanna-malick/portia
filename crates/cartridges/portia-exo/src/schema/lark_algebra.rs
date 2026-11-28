//! Held-Karp $2^N$ subset-DFA `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`]
//! into key-order-agnostic `.lark` grammars (`ADR-06`).

use super::defs::{TURN_ID_SLUG_PATTERN, WORKSPACE_REL_PATH_PATTERN};
use super::{JsonSchemaFrame, ToolSchemaDef};
use crate::error::HarnessInternalError;
use portia_core::exo::ExoChannel;
use portia_core::GrammarCartridgeSpec;
use recursion::CollapsibleExt;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Maximum properties per object lowered via Held-Karp $2^N$ subset rules (`2^12 = 4,096`).
const MAX_HELD_KARP_OBJECT_PROPERTIES: usize = 12;

/// Single UTF-16 surrogate-safe, NUL-free JSON character unit (no `{0,N}` counter unrolling).
const JCHAR_CORE: &str = concat!(
    r#"[^\x00-\x1f"\\]"#,
    r#"|\\(?:["\\\/bfnrt]"#,
    r#"|u(?:000[1-9a-fA-F]|00[1-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#,
);

/// Path character inside a workspace-relative segment (excludes `/`, `\/`, `\u002f`, NUL, and lone surrogates).
const PCHAR_ANY: &str = concat!(
    r#"[^\x00-\x1f"\\\/]"#,
    r#"|\\(?:["\\bfnrt]"#,
    r#"|u(?:000[1-9a-fA-F]|00[13-9a-fA-F][0-9a-fA-F]|002[0-9a-eA-E]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#,
);

/// Path character excluding ASCII whitespace at segment/path boundaries.
const PCHAR_NONSPACE: &str = concat!(
    r#"[^\x00-\x20"\\\/]"#,
    r#"|\\(?:["\\b]"#,
    r#"|u(?:000[1-8bcefBCEF]|001[0-9a-fA-F]|002[1-9a-eA-E]|00[3-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#,
);

/// Path character excluding `.`, `/`, and ASCII whitespace.
const PCHAR_NO_DOT_NONSPACE: &str = concat!(
    r#"[^\x00-\x20"\\\/.]"#,
    r#"|\\(?:["\\b]"#,
    r#"|u(?:000[1-8bcefBCEF]|001[0-9a-fA-F]|002[1-9a-dA-D]|00[3-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#,
);

/// Compiled Held-Karp powerset-DFA `.lark` grammar for a single `ExoChannel` opcode's direct
/// `<unordered_args_obj>` JSON payload (`start: ws obj_0`, zero `{"name","args"}` wrapper or trailing `ws`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnorderedJsonObjectLark {
    pub channel: ExoChannel,
    pub subset_rule_count: usize,
    pub lark_source: String,
}

impl UnorderedJsonObjectLark {
    #[must_use]
    pub fn to_grammar_cartridge_spec(&self) -> GrammarCartridgeSpec {
        GrammarCartridgeSpec::LarkGrammar(self.lark_source.clone())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct NeededTerminals {
    json_str: bool,
    json_str_nonempty: bool,
    rel_path_str: bool,
    turn_id_str: bool,
    json_bool: bool,
    int_pos: bool,
    int_nonneg: bool,
    int_signed: bool,
}

impl NeededTerminals {
    fn merge(&mut self, other: Self) {
        self.json_str |= other.json_str;
        self.json_str_nonempty |= other.json_str_nonempty;
        self.rel_path_str |= other.rel_path_str;
        self.turn_id_str |= other.turn_id_str;
        self.json_bool |= other.json_bool;
        self.int_pos |= other.int_pos;
        self.int_nonneg |= other.int_nonneg;
        self.int_signed |= other.int_signed;
    }
}

struct LarkCollapsed {
    expr: String,
    rules: Vec<String>,
    subset_rule_count: usize,
    terminals: NeededTerminals,
}

fn escape_lark_double_quoted_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 4);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn json_quoted_lark_literal(val: &str) -> Result<String, HarnessInternalError> {
    let json_lit = serde_json::to_string(val)?;
    Ok(escape_lark_double_quoted_literal(&json_lit))
}

fn rel_path_lark_regex() -> String {
    let nd = format!("(?:{PCHAR_NO_DOT_NONSPACE})");
    let any = format!("(?:{PCHAR_ANY})");
    let ns = format!("(?:{PCHAR_NONSPACE})");
    let normal_seg =
        format!("(?:\\.{nd}(?:{any}*{ns})?|\\.\\.(?:{any}*{ns})|{nd}(?:{any}*{ns})?)");
    format!("/\"(?:\\.\\/)*(?:\\.\\/?|{normal_seg}(?:\\/{normal_seg})*\\/?)\"/")
}

fn fold_rel_path_lark_regex() -> String {
    let esc_nd = r#"\\(?:["'\\b]|u(?:000[1-8eEfF]|001[0-9a-fA-F]|002[1-9a-dA-D]|00[3-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[dD][0-7][0-9a-fA-F][0-9a-fA-F]|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#;
    let esc_any = r#"\\(?:["'\\bfnrt]|u(?:000[1-9a-fA-F]|00[13-9a-fA-F][0-9a-fA-F]|002[0-9a-eA-E]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[dD][0-7][0-9a-fA-F][0-9a-fA-F]|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#;
    let esc_ns = r#"\\(?:["'\\b]|u(?:000[1-8eEfF]|001[0-9a-fA-F]|002[1-9a-eA-E]|00[3-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]|[dD][0-7][0-9a-fA-F][0-9a-fA-F]|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#;

    let d_nd = format!(r#"(?:[^\x00-\x20"\\\/.]|{esc_nd})"#);
    let d_any = format!(r#"(?:[^\x00\n\r"\\\/]|{esc_any})"#);
    let d_ns = format!(r#"(?:[^\x00-\x20"\\\/]|{esc_ns})"#);
    let d_seg = format!("(?:\\.{d_nd}(?:{d_any}*{d_ns})?|\\.\\.(?:{d_any}*{d_ns})|{d_nd}(?:{d_any}*{d_ns})?)");
    let d_full = format!("\"(?:\\.\\/)*(?:\\.\\/?|{d_seg}(?:\\/{d_seg})*\\/?)\"");

    let s_nd = format!(r#"(?:[^\x00-\x20'\\\/.]|{esc_nd})"#);
    let s_any = format!(r#"(?:[^\x00\n\r'\\\/]|{esc_any})"#);
    let s_ns = format!(r#"(?:[^\x00-\x20'\\\/]|{esc_ns})"#);
    let s_seg = format!("(?:\\.{s_nd}(?:{s_any}*{s_ns})?|\\.\\.(?:{s_any}*{s_ns})|{s_nd}(?:{s_any}*{s_ns})?)");
    let s_full = format!("'(?:\\.\\/)*(?:\\.\\/?|{s_seg}(?:\\/{s_seg})*\\/?)'");
    format!("/(?:{d_full}|{s_full})/")
}

/// Compiled Kleene-`*` (`O(1)` cyclic DFA, `0` `{0,N}` counter unrolling) `.lark` grammar for
/// `ExoChannel::Fold` (`200_056`) accepting fluent `ctx` retention chains and thinking lenses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldFluentLark {
    pub lark_source: String,
}

impl FoldFluentLark {
    #[must_use]
    pub fn to_grammar_cartridge_spec(&self) -> GrammarCartridgeSpec {
        GrammarCartridgeSpec::LarkGrammar(self.lark_source.clone())
    }
}

/// Compile the `O(1)` cyclic Kleene-`*` `.lark` grammar for `ExoChannel::Fold` (`200_056`),
/// supporting optional `[kv=...]` HUD banners, optional outer `(...)` parentheses, fluent
/// `ctx.keep_goal().h2(...).pin_file(...).trim_thinking(...).drop_sections_except(...).keep_last_turns(...).build()`
/// chains (with optional Python keyword arguments), and imperative `del ctx...` / `.slice(...)` lenses.
#[must_use]
pub fn compile_fold_fluent_lark() -> FoldFluentLark {
    let rel_path_rx = fold_rel_path_lark_regex();
    let hex_uni = concat!(
        r#"u(?:000[1-9a-fA-F]|00[1-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F])"#,
    );
    let fold_dchar = format!(r#"[^\x00\n\r"\\]|\\(?:["'\\\/bfnrt]|{hex_uni})"#);
    let fold_schar = format!(r#"[^\x00\n\r'\\]|\\(?:["'\\\/bfnrt]|{hex_uni})"#);
    let fold_d_ws = r#"[ \t]|\\[fnrt]|\\u00(?:0[9a-dA-D]|20|a0|A0)"#;
    let fold_s_ws = fold_d_ws;
    let nonws_uni = concat!(
        r#"u(?:000[1-8eEfF]|001[0-9a-fA-F]|002[1-9a-fA-F]|00[3-7][0-9a-fA-F]"#,
        r#"|008[0-46-9a-fA-F]|009[0-9a-fA-F]|00[b-fB-F][0-9a-fA-F]"#,
        r#"|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F])"#,
    );
    let fold_d_nonws = format!(r#"[^\x00-\x20"\\]|\\(?:["'\\\/b]|{nonws_uni})"#);
    let fold_s_nonws = format!(r#"[^\x00-\x20'\\]|\\(?:["'\\\/b]|{nonws_uni})"#);

    let mut out = String::with_capacity(3_072);
    let _ = writeln!(out, "start: ws ( HUD_BANNER ws )? stmt_list");
    let _ = writeln!(out, "stmt_list: stmt inline_ws stmt_after");
    let _ = writeln!(
        out,
        "stmt_after: \"#\" comment_chars ( \"\\n\" post_sep )? | SEP_CHAR post_sep |"
    );
    let _ = writeln!(out, "post_sep: WS_TOK? post_sep_after");
    let _ = writeln!(
        out,
        "post_sep_after: \"#\" comment_chars ( \"\\n\" post_sep )? | \";\" post_sep | stmt_list |"
    );
    let _ = writeln!(out, "comment_chars: COMMENT_CH comment_chars |");
    let _ = writeln!(
        out,
        "stmt: ctx_expr | \"(\" ws ctx_expr ws \")\" | del_stmt"
    );
    let _ = writeln!(out, "ctx_expr: \"ctx\" ws \".\" ws ctx_after_dot");
    let _ = writeln!(
        out,
        "ctx_after_dot: chain_step ( ws \".\" ws chain_step )* ws \".\" ws \"build\" ws \"(\" ws \")\" | TURN_ID_IDENT turn_member_op"
    );
    let _ = writeln!(
        out,
        "chain_step: step_keep_goal | step_h2 | step_pin_file | step_trim_thinking | step_drop_except | step_keep_last"
    );
    let _ = writeln!(out, "step_keep_goal: \"keep_goal\" ws \"(\" ws \")\"");
    let _ = writeln!(
        out,
        "step_h2: ( \"h2\" | \"section\" ) ws \"(\" ws ( KW_TITLE ws )? FOLD_STR ws \",\" ws ( KW_BODY ws )? FOLD_STR ws \")\""
    );
    let _ = writeln!(
        out,
        "step_pin_file: \"pin_file\" ws \"(\" ws ( KW_PATH ws )? REL_PATH_STR ws \",\" ws line_bounds ws \")\""
    );
    let _ = writeln!(
        out,
        "step_trim_thinking: ( \"trim_thinking\" | \"replace_section\" ) ws \"(\" ws ( KW_TURN ws )? turn_arg ws \",\" ws ( KW_SLUG ws )? FOLD_STR_NONEMPTY ws \",\" ws ( KW_SUMMARY ws )? FOLD_STR ws \")\""
    );
    let _ = writeln!(
        out,
        "step_drop_except: \"drop_sections_except\" ws \"(\" ws ( KW_TURN ws )? turn_arg ws \",\" ws ( KW_KEEP ws )? str_list ws \")\""
    );
    let _ = writeln!(
        out,
        "step_keep_last: \"keep_last_turns\" ws \"(\" ws ( KW_COUNT ws )? INT_NONNEG ws \")\""
    );
    let _ = writeln!(
        out,
        "turn_member_op: inline_ws \"[\" ws REL_PATH_STR ws \"]\" ws \".\" ws \"slice\" ws \"(\" ws line_bounds ws \")\" | ws \".\" ws ( \"trim_thinking\" | \"replace_section\" ) ws \"(\" ws ( KW_SLUG ws )? FOLD_STR_NONEMPTY ws \",\" ws ( KW_SUMMARY ws )? FOLD_STR ws \")\" | ws \".\" ws \"drop_sections_except\" ws \"(\" ws ( KW_KEEP ws )? str_list ws \")\""
    );
    let _ = writeln!(out, "del_stmt: \"del\" req_inline_ws \"ctx\" del_target");
    let _ = writeln!(
        out,
        "del_target: ws \".\" ws del_dot_member | ws \"[\" ws del_bracket_body"
    );
    let _ = writeln!(
        out,
        "del_dot_member: \"before_last\" ws \"(\" ws ( KW_COUNT ws )? INT_NONNEG ws \")\" | TURN_ID_IDENT del_turn_tail"
    );
    let _ = writeln!(
        out,
        "del_turn_tail: ( \"..=\" | \":\" ) ws TURN_ID_IDENT | inline_ws \".\" ws \"thinking\" ws \"[\" ws thinking_del_key ws \"]\" |"
    );
    let _ = writeln!(
        out,
        "del_bracket_body: \":-\" ws INT_NONNEG ws \"]\" | TURN_ID_STR ws del_str_bracket_tail | TURN_ID_IDENT ws del_ident_bracket_tail"
    );
    let _ = writeln!(
        out,
        "del_str_bracket_tail: \":\" ws TURN_ID_STR ws \"]\" | \"]\" ( inline_ws \".\" ws \"thinking\" ws \"[\" ws thinking_del_key ws \"]\" )?"
    );
    let _ = writeln!(
        out,
        "del_ident_bracket_tail: ( \":\" | \"..=\" ) ws TURN_ID_IDENT ws \"]\" | \"]\" ( inline_ws \".\" ws \"thinking\" ws \"[\" ws thinking_del_key ws \"]\" )?"
    );
    let _ = writeln!(
        out,
        "thinking_del_key: FOLD_STR_NONEMPTY | INT_SIGNED ( ws \":\" ws INT_SIGNED? )? | \":\" ws INT_SIGNED?"
    );
    let _ = writeln!(
        out,
        "line_bounds: ( KW_LO ws )? INT_POS ws \",\" ws ( KW_HI ws )? INT_POS"
    );
    let _ = writeln!(out, "turn_arg: TURN_ID_STR | TURN_ID_IDENT");
    let _ = writeln!(
        out,
        "str_list: \"[\" ws ( FOLD_STR ( ws \",\" ws FOLD_STR )* ( ws \",\" )? ws )? \"]\""
    );
    let _ = writeln!(out, "ws: ws_step*");
    let _ = writeln!(out, "ws_step: WS_TOK | \"#\" comment_chars \"\\n\"");
    let _ = writeln!(out, "inline_ws: INLINE_WS?");
    let _ = writeln!(out, "req_inline_ws: INLINE_WS");
    let _ = writeln!(out, "WS_TOK: /[ \\t\\r\\n]+/");
    let _ = writeln!(out, "INLINE_WS: /[ \\t\\r]+/");
    let _ = writeln!(out, "SEP_CHAR: /[;\\n]/");
    let _ = writeln!(out, "COMMENT_CH: /[^\\x00\\n]/");
    let _ = writeln!(
        out,
        "HUD_BANNER: /\\[kv=(?:[^\\x00\\r\\n\\[\\]]|\\[[^\\x00\\r\\n\\[\\]]*\\])+\\]/"
    );
    let _ = writeln!(out, "KW_TITLE: /(?:title|heading)[ \\t]*=/");
    let _ = writeln!(out, "KW_BODY: /(?:body|markdown_body|summary)[ \\t]*=/");
    let _ = writeln!(out, "KW_PATH: /(?:path|file)[ \\t]*=/");
    let _ = writeln!(out, "KW_LO: /(?:lo|start)[ \\t]*=/");
    let _ = writeln!(out, "KW_HI: /(?:hi|end)[ \\t]*=/");
    let _ = writeln!(out, "KW_TURN: /(?:turn|turn_id)[ \\t]*=/");
    let _ = writeln!(out, "KW_SLUG: /(?:slug|section)[ \\t]*=/");
    let _ = writeln!(out, "KW_SUMMARY: /(?:summary|body)[ \\t]*=/");
    let _ = writeln!(out, "KW_KEEP: /(?:keep|slugs|keep_slugs)[ \\t]*=/");
    let _ = writeln!(out, "KW_COUNT: /(?:k|count|turns|keep_last)[ \\t]*=/");
    let _ = writeln!(out, "INT_POS: /[1-9][0-9]*/");
    let _ = writeln!(out, "INT_NONNEG: /(?:0|[1-9][0-9]*)/");
    let _ = writeln!(out, "INT_SIGNED: /-?(?:0|[1-9][0-9]*)/");
    let _ = writeln!(out, "TURN_ID_IDENT: /t(?:0|[1-9][0-9]*)/");
    let _ = writeln!(
        out,
        "TURN_ID_STR: /(?:\"t(?:0|[1-9][0-9]*)\"|'t(?:0|[1-9][0-9]*)')/"
    );
    let _ = writeln!(out, "REL_PATH_STR: {rel_path_rx}");
    let _ = writeln!(
        out,
        "FOLD_STR_NONEMPTY: /(?:\"(?:{fold_d_ws})*(?:{fold_d_nonws})(?:{fold_dchar})*\"|'(?:{fold_s_ws})*(?:{fold_s_nonws})(?:{fold_schar})*')/"
    );
    let _ = writeln!(
        out,
        "FOLD_STR: /(?:\"(?:{fold_dchar})*\"|'(?:{fold_schar})*')/"
    );

    FoldFluentLark { lark_source: out }
}

/// Lower `def` via `collapse_frames` into a Held-Karp $2^N$ subset-DFA [`UnorderedJsonObjectLark`].
pub fn compile_tool_unordered_lark(
    def: &ToolSchemaDef,
) -> Result<UnorderedJsonObjectLark, HarnessInternalError> {
    let mut next_id: usize = 0;

    let root = (&def.args_schema).try_collapse_frames(
        |frame: JsonSchemaFrame<LarkCollapsed>| -> Result<LarkCollapsed, HarnessInternalError> {
            match frame {
                JsonSchemaFrame::Null => Ok(LarkCollapsed {
                    expr: "\"null\"".to_string(),
                    rules: Vec::new(),
                    subset_rule_count: 0,
                    terminals: NeededTerminals::default(),
                }),
                JsonSchemaFrame::ConstString { value } => Ok(LarkCollapsed {
                    expr: json_quoted_lark_literal(&value)?,
                    rules: Vec::new(),
                    subset_rule_count: 0,
                    terminals: NeededTerminals::default(),
                }),
                JsonSchemaFrame::Boolean { .. } => Ok(LarkCollapsed {
                    expr: "JSON_BOOL".to_string(),
                    rules: Vec::new(),
                    subset_rule_count: 0,
                    terminals: NeededTerminals {
                        json_bool: true,
                        ..NeededTerminals::default()
                    },
                }),
                JsonSchemaFrame::Integer {
                    minimum, maximum, ..
                } => {
                    if let (Some(lo), Some(hi)) = (minimum, maximum) {
                        if lo > hi {
                            return Err(HarnessInternalError::SchemaLowering {
                                detail: format!("inverted integer bounds minimum={lo} > maximum={hi}"),
                            });
                        }
                    }
                    let mut terminals = NeededTerminals::default();
                    let expr = match minimum {
                        Some(lo) if lo >= 1 => {
                            terminals.int_pos = true;
                            "INT_POS".to_string()
                        }
                        Some(0) => {
                            terminals.int_nonneg = true;
                            "INT_NONNEG".to_string()
                        }
                        Some(_) | None => {
                            terminals.int_signed = true;
                            "INT_SIGNED".to_string()
                        }
                    };
                    Ok(LarkCollapsed {
                        expr,
                        rules: Vec::new(),
                        subset_rule_count: 0,
                        terminals,
                    })
                }
                JsonSchemaFrame::String {
                    min_length,
                    max_length,
                    pattern,
                    enum_values,
                    ..
                } => {
                    if let (Some(lo), Some(hi)) = (min_length, max_length) {
                        if lo > hi {
                            return Err(HarnessInternalError::SchemaLowering {
                                detail: format!(
                                    "inverted string length bounds min_length={lo} > max_length={hi}"
                                ),
                            });
                        }
                    }
                    let mut terminals = NeededTerminals::default();
                    if let Some(vals) = enum_values {
                        if vals.is_empty() {
                            return Err(HarnessInternalError::SchemaLowering {
                                detail: "empty enum_values in String schema".to_string(),
                            });
                        }
                        let mut lits = Vec::with_capacity(vals.len());
                        for v in &vals {
                            lits.push(json_quoted_lark_literal(v)?);
                        }
                        let id = next_id;
                        next_id += 1;
                        let rule_name = format!("enum_str_{id}");
                        let rule = format!("{rule_name}: {}", lits.join(" | "));
                        Ok(LarkCollapsed {
                            expr: rule_name,
                            rules: vec![rule],
                            subset_rule_count: 0,
                            terminals,
                        })
                    } else if let Some(pat) = pattern {
                        if pat == WORKSPACE_REL_PATH_PATTERN {
                            terminals.rel_path_str = true;
                            Ok(LarkCollapsed {
                                expr: "REL_PATH_STR".to_string(),
                                rules: Vec::new(),
                                subset_rule_count: 0,
                                terminals,
                            })
                        } else if pat == TURN_ID_SLUG_PATTERN {
                            terminals.turn_id_str = true;
                            Ok(LarkCollapsed {
                                expr: "TURN_ID_STR".to_string(),
                                rules: Vec::new(),
                                subset_rule_count: 0,
                                terminals,
                            })
                        } else {
                            let s = pat.strip_prefix('^').unwrap_or(&pat);
                            let core = s.strip_suffix('$').unwrap_or(s);
                            let inner = core.replace('/', "\\/");
                            let id = next_id;
                            next_id += 1;
                            let term_name = format!("CUSTOM_PAT_{id}");
                            let rule = format!("{term_name}: /\"(?:{inner})\"/");
                            Ok(LarkCollapsed {
                                expr: term_name,
                                rules: vec![rule],
                                subset_rule_count: 0,
                                terminals,
                            })
                        }
                    } else if min_length.unwrap_or(0) >= 1 {
                        terminals.json_str_nonempty = true;
                        Ok(LarkCollapsed {
                            expr: "JSON_STR_NONEMPTY".to_string(),
                            rules: Vec::new(),
                            subset_rule_count: 0,
                            terminals,
                        })
                    } else {
                        terminals.json_str = true;
                        Ok(LarkCollapsed {
                            expr: "JSON_STR".to_string(),
                            rules: Vec::new(),
                            subset_rule_count: 0,
                            terminals,
                        })
                    }
                }
                JsonSchemaFrame::Array {
                    items,
                    min_items,
                    max_items,
                    ..
                } => {
                    if let (Some(lo), Some(hi)) = (min_items, max_items) {
                        if lo > hi {
                            return Err(HarnessInternalError::SchemaLowering {
                                detail: format!("inverted array bounds min_items={lo} > max_items={hi}"),
                            });
                        }
                    }
                    if max_items.is_some() {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: "bounded max_items counter unrolling is forbidden in Lark lowering"
                                .to_string(),
                        });
                    }
                    let id = next_id;
                    next_id += 1;
                    let rule_name = format!("arr_{id}");
                    let min_n = min_items.unwrap_or(0);
                    let rule = if min_n == 0 {
                        format!(
                            "{rule_name}: \"[\" ws ( {item} ( ws \",\" ws {item} )* ws )? \"]\"",
                            item = items.expr
                        )
                    } else {
                        let mut head = Vec::with_capacity(min_n);
                        for _ in 0..min_n {
                            head.push(items.expr.as_str());
                        }
                        let required_prefix = head.join(" ws \",\" ws ");
                        format!(
                            "{rule_name}: \"[\" ws {required_prefix} ( ws \",\" ws {item} )* ws \"]\"",
                            item = items.expr
                        )
                    };
                    let mut rules = items.rules;
                    rules.push(rule);
                    Ok(LarkCollapsed {
                        expr: rule_name,
                        rules,
                        subset_rule_count: items.subset_rule_count,
                        terminals: items.terminals,
                    })
                }
                JsonSchemaFrame::Object {
                    properties,
                    min_properties,
                    additional_properties,
                    ..
                } => {
                    if additional_properties {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: "additional_properties=true is unsupported in strict Held-Karp Lark"
                                .to_string(),
                        });
                    }
                    let n = properties.len();
                    if n > MAX_HELD_KARP_OBJECT_PROPERTIES {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: format!(
                                "object has {n} properties > MAX_HELD_KARP_OBJECT_PROPERTIES ({MAX_HELD_KARP_OBJECT_PROPERTIES})"
                            ),
                        });
                    }
                    if min_properties > n {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: format!(
                                "min_properties ({min_properties}) exceeds property count ({n})"
                            ),
                        });
                    }
                    let mut seen_names = BTreeSet::new();
                    let mut req_mask: usize = 0;
                    let mut rules = Vec::new();
                    let mut subset_rule_count = 0usize;
                    let mut terminals = NeededTerminals::default();

                    let obj_id = next_id;
                    next_id += 1;

                    for (idx, prop) in properties.iter().enumerate() {
                        if !seen_names.insert(prop.name.as_str()) {
                            return Err(HarnessInternalError::SchemaLowering {
                                detail: format!("duplicate schema property {:?}", prop.name),
                            });
                        }
                        if prop.required {
                            req_mask |= 1usize << idx;
                        }
                        rules.extend(prop.schema.rules.iter().cloned());
                        subset_rule_count += prop.schema.subset_rule_count;
                        terminals.merge(prop.schema.terminals);

                        let key_lit = json_quoted_lark_literal(&prop.name)?;
                        let val_expr = if prop.required {
                            prop.schema.expr.clone()
                        } else {
                            format!("( {} | \"null\" )", prop.schema.expr)
                        };
                        rules.push(format!(
                            "prop_{obj_id}_{idx}: {key_lit} ws \":\" ws {val_expr}"
                        ));
                    }

                    let total_subsets = 1usize << n;
                    let mut entry_alts = Vec::new();
                    if req_mask == 0 && min_properties == 0 {
                        entry_alts.push("ws \"}\"".to_string());
                    }
                    for idx in 0..n {
                        entry_alts.push(format!(
                            "ws prop_{obj_id}_{idx} hk_{obj_id}_{}",
                            1usize << idx
                        ));
                    }
                    let obj_rule_name = format!("obj_{obj_id}");
                    rules.push(format!(
                        "{obj_rule_name}: \"{{\" ( {} )",
                        entry_alts.join(" | ")
                    ));

                    for mask in 1..total_subsets {
                        let mut alts = Vec::new();
                        let satisfies_required = (mask & req_mask) == req_mask;
                        let satisfies_min = (mask.count_ones() as usize) >= min_properties;
                        if satisfies_required && satisfies_min {
                            alts.push("ws \"}\"".to_string());
                        }
                        for next_idx in 0..n {
                            if (mask & (1usize << next_idx)) == 0 {
                                let next_mask = mask | (1usize << next_idx);
                                alts.push(format!(
                                    "ws \",\" ws prop_{obj_id}_{next_idx} hk_{obj_id}_{next_mask}"
                                ));
                            }
                        }
                        rules.push(format!("hk_{obj_id}_{mask}: {}", alts.join(" | ")));
                    }

                    subset_rule_count += total_subsets;

                    Ok(LarkCollapsed {
                        expr: obj_rule_name,
                        rules,
                        subset_rule_count,
                        terminals,
                    })
                }
                JsonSchemaFrame::AnyOf { variants, .. } => {
                    if variants.is_empty() {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: "empty AnyOf variants in tool schema".to_string(),
                        });
                    }
                    let id = next_id;
                    next_id += 1;
                    let rule_name = format!("anyof_{id}");
                    let mut rules = Vec::new();
                    let mut exprs = Vec::with_capacity(variants.len());
                    let mut subset_rule_count = 0usize;
                    let mut terminals = NeededTerminals::default();
                    for v in variants {
                        exprs.push(v.expr);
                        rules.extend(v.rules);
                        subset_rule_count += v.subset_rule_count;
                        terminals.merge(v.terminals);
                    }
                    rules.push(format!("{rule_name}: {}", exprs.join(" | ")));
                    Ok(LarkCollapsed {
                        expr: rule_name,
                        rules,
                        subset_rule_count,
                        terminals,
                    })
                }
            }
        },
    )?;

    let mut out = String::with_capacity(1024 + root.rules.len() * 64);
    let _ = writeln!(out, "start: ws {}", root.expr);
    for rule in &root.rules {
        let _ = writeln!(out, "{rule}");
    }
    let _ = writeln!(out, "ws: /[ \\t\\r\\n]*/");
    if root.terminals.json_bool {
        let _ = writeln!(out, "JSON_BOOL: \"true\" | \"false\"");
    }
    if root.terminals.int_pos {
        let _ = writeln!(out, "INT_POS: /[1-9][0-9]*/");
    }
    if root.terminals.int_nonneg {
        let _ = writeln!(out, "INT_NONNEG: /(?:0|[1-9][0-9]*)/");
    }
    if root.terminals.int_signed {
        let _ = writeln!(out, "INT_SIGNED: /-?(?:0|[1-9][0-9]*)/");
    }
    if root.terminals.turn_id_str {
        let _ = writeln!(out, "TURN_ID_STR: /\"t(?:0|[1-9][0-9]*)\"/");
    }
    if root.terminals.rel_path_str {
        let _ = writeln!(out, "REL_PATH_STR: {}", rel_path_lark_regex());
    }
    if root.terminals.json_str_nonempty {
        let _ = writeln!(out, "JSON_STR_NONEMPTY: /\"(?:{JCHAR_CORE})+\"/");
    }
    if root.terminals.json_str {
        let _ = writeln!(out, "JSON_STR: /\"(?:{JCHAR_CORE})*\"/");
    }

    Ok(UnorderedJsonObjectLark {
        channel: def.channel,
        subset_rule_count: root.subset_rule_count,
        lark_source: out,
    })
}
