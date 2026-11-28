//! Held-Karp $2^N$ subset-DFA `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`]
//! into key-order-agnostic `.lark` grammars (`ADR-06`).

use super::defs::{TURN_ID_SLUG_PATTERN, WORKSPACE_REL_PATH_PATTERN};
use super::{JsonSchemaFrame, ToolSchemaDef};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::WorkspaceRelPath;
use portia_core::exo::ExoChannel;
use portia_core::GrammarCartridgeSpec;
use recursion::CollapsibleExt;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Maximum properties per object lowered via Held-Karp $2^N$ subset rules (`2^12 = 4,096`).
const MAX_HELD_KARP_OBJECT_PROPERTIES: usize = 12;

pub(super) fn fold_hud_pattern() -> String {
    let atom = format!(r#"(?:[^\x00\r\n\[\]"]|"(?:{JCHAR_CORE}|\\u0000)*")"#);
    format!(r"\[kv=(?:{atom}|\[{atom}*\])+\]")
}

/// Single UTF-16 surrogate-safe, NUL-free JSON character unit (no `{0,N}` counter unrolling).
pub(super) const JCHAR_CORE: &str = concat!(
    r#"[^\x00-\x1f"\\]"#,
    r#"|\\(?:["\\\/bfnrt]"#,
    r#"|u(?:000[1-9a-fA-F]|00[1-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
    r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]))"#,
);

/// Decimal integers from one through `max`. `gap` separates digits in quoted argv words.
pub(super) fn positive_decimal(max: u64, gap: &str) -> String {
    let bound = max.to_string();
    let mut terms = Vec::new();
    let mut prefix = String::new();
    for (index, digit) in bound.bytes().enumerate() {
        let low = if index == 0 { b'1' } else { b'0' };
        if digit > low {
            let lo = char::from(low);
            let hi = char::from(digit - 1);
            let tail = bound.len() - index - 1;
            terms.push(format!("{prefix}[{lo}-{hi}](?:{gap}[0-9]){{{tail}}}"));
        }
        prefix.push(char::from(digit));
        if index + 1 < bound.len() {
            prefix.push_str(gap);
        }
    }
    terms.push(prefix);
    if bound.len() > 1 {
        let optional_digits = format!("(?:{gap}[0-9])?").repeat(bound.len() - 2);
        terms.push(format!("[1-9]{optional_digits}"));
    }
    format!("(?:{})", terms.join("|"))
}

const WIRE_SPACE: &str = r"(?:\s|\\[fnrt]|\\u(?:000[9a-dA-D]|0020|0085|00[aA]0|1680|200[0-9aA]|202[89fF]|205[fF]|3000))";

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

pub(crate) fn validate_read_pin_path(path: &WorkspaceRelPath) -> Result<(), ModelVisibleToolError> {
    super::wire_codec::strict_rel_path(path.as_str(), "path").map(|_| ())
}

fn write_rel_path_rules(out: &mut String, forms: &[(&str, char, &str)]) {
    let _ = writeln!(out, r"PATH_SLASH: /(?:\/|\\\/|\\u002[fF])/");
    let _ = writeln!(out, r"PATH_DOT: /(?:\.|\\u002[eE])/");
    let _ = writeln!(out, "PATH_SPACE: /{WIRE_SPACE}/");
    let paths = forms.iter().map(|(name, _, _)| format!("{name}_PATH")).collect::<Vec<_>>();
    let _ = writeln!(out, "REL_PATH_STR: {}", paths.join(" | "));
    for (name, quote, chars) in forms {
        let _ = writeln!(out, "{name}_CHAR: /{chars}/ & ~PATH_SLASH");
        let _ = writeln!(out, "{name}_EDGE: {name}_CHAR & ~PATH_SPACE");
        let _ = writeln!(out, "{name}_SEG: ({name}_EDGE ({name}_CHAR* {name}_EDGE)?) & ~(PATH_DOT | PATH_DOT PATH_DOT)");
        let _ = writeln!(out, "{name}_PATH: /{quote}/ (PATH_DOT PATH_SLASH)* (PATH_DOT | {name}_SEG (PATH_SLASH {name}_SEG)*) PATH_SLASH? /{quote}/");
    }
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
    let hex_uni = concat!(
        r#"u(?:000[1-9a-fA-F]|00[1-9a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[1-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][0-7][0-9a-fA-F][0-9a-fA-F]"#,
        r#"|[dD][89abAB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F])"#,
    );
    let fold_dchar = format!(r#"[^\x00\n\r"\\]|\\(?:["'\\\/bfnrt]|{hex_uni})"#);
    let fold_schar = format!(r#"[^\x00\n\r'\\]|\\(?:["'\\\/bfnrt]|{hex_uni})"#);
    let turn = format!("t(?:0|{})", positive_decimal(u64::from(u32::MAX), ""));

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
        "step_h2: ( \"h2\" | \"section\" ) ws \"(\" ws ( kw_title ws )? FOLD_STR ws \",\" ws ( kw_body ws )? FOLD_STR ws \")\""
    );
    let _ = writeln!(
        out,
        "step_pin_file: \"pin_file\" ws \"(\" ws ( kw_path ws )? REL_PATH_STR ws \",\" ws line_bounds ws \")\""
    );
    let _ = writeln!(
        out,
        "step_trim_thinking: ( \"trim_thinking\" | \"replace_section\" ) ws \"(\" ws ( kw_turn ws )? turn_arg ws \",\" ws ( kw_slug ws )? FOLD_STR_NONEMPTY ws \",\" ws ( kw_summary ws )? FOLD_STR ws \")\""
    );
    let _ = writeln!(
        out,
        "step_drop_except: \"drop_sections_except\" ws \"(\" ws ( kw_turn ws )? turn_arg ws \",\" ws ( kw_keep ws )? str_list ws \")\""
    );
    let _ = writeln!(
        out,
        "step_keep_last: \"keep_last_turns\" ws \"(\" ws ( kw_count ws )? INT_NONNEG ws \")\""
    );
    let _ = writeln!(
        out,
        "turn_member_op: inline_ws \"[\" ws REL_PATH_STR ws \"]\" ws \".\" ws \"slice\" ws \"(\" ws line_bounds ws \")\" | ws \".\" ws ( \"trim_thinking\" | \"replace_section\" ) ws \"(\" ws ( kw_slug ws )? FOLD_STR_NONEMPTY ws \",\" ws ( kw_summary ws )? FOLD_STR ws \")\" | ws \".\" ws \"drop_sections_except\" ws \"(\" ws ( kw_keep ws )? str_list ws \")\""
    );
    let _ = writeln!(out, "del_stmt: \"del\" req_inline_ws \"ctx\" del_target");
    let _ = writeln!(
        out,
        "del_target: ws \".\" ws del_dot_member | ws \"[\" ws del_bracket_body"
    );
    let _ = writeln!(
        out,
        "del_dot_member: \"before_last\" ws \"(\" ws ( kw_count ws )? INT_NONNEG ws \")\" | TURN_ID_IDENT del_turn_tail"
    );
    let _ = writeln!(
        out,
        "del_turn_tail: inline_ws ( \"..=\" | \":\" ) ws TURN_ID_IDENT | inline_ws \".\" ws \"thinking\" ws \"[\" ws thinking_del_key ws \"]\" |"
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
        "line_bounds: ( kw_lo ws )? INT_POS ws \",\" ws ( kw_hi ws )? INT_POS"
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
    let _ = writeln!(out, "HUD_BANNER: /{}/", fold_hud_pattern());
    for (rule, names) in [
        ("kw_title", "title|heading"), ("kw_body", "body|markdown_body|summary"),
        ("kw_path", "path|file"), ("kw_lo", "lo|start"), ("kw_hi", "hi|end"),
        ("kw_turn", "turn|turn_id"), ("kw_slug", "slug|section"),
        ("kw_summary", "summary|body"), ("kw_keep", "keep|slugs|keep_slugs"),
        ("kw_count", "k|count|turns|keep_last"),
    ] {
        let _ = writeln!(out, "{rule}: /(?:{names})/ ws \"=\"");
    }
    let _ = writeln!(out, "INT_POS: /{}/", positive_decimal(usize::MAX as u64, ""));
    let _ = writeln!(out, "INT_NONNEG: \"0\" | INT_POS");
    let _ = writeln!(out, "INT_SIGNED: /(?:-?0|{}|-{})/",
        positive_decimal(isize::MAX as u64, ""),
        positive_decimal(isize::MIN.unsigned_abs() as u64, ""));
    let _ = writeln!(out, "TURN_ID_IDENT: /{turn}/");
    let _ = writeln!(
        out,
        "TURN_ID_STR: /(?:\"{turn}\"|'{turn}')/"
    );
    write_rel_path_rules(&mut out, &[("DOUBLE", '"', &fold_dchar), ("SINGLE", '\'', &fold_schar)]);
    let _ = writeln!(
        out,
        "FOLD_STR_NONEMPTY: FOLD_STR & ~/(?:\"{WIRE_SPACE}*\"|'{WIRE_SPACE}*')/"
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
        write_rel_path_rules(&mut out, &[("JSON", '"', JCHAR_CORE)]);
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
