use super::body::{META, SEPARATOR};
use super::*;
use crate::schema::lark_algebra::{positive_decimal, JCHAR_CORE};
use crate::schema::{compile_fold_fluent_lark, compile_tool_unordered_lark, ToolSchemaDef};
use std::fmt::Write as _;

const ACTOR: &str = r"[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_-]+)*";

fn shell_terminals(newline: &str) -> String {
    let escaped = format!(r"\\(?:[^\n\x00]|{newline})");
    format!(
        r#"LEADING: /(?:[ \t]|{newline}|#[^\n\x00]*{newline})+/
WS: /(?:[ \t]|{newline})(?:[ \t]|{newline}|#[^\n\x00]*{newline})*/
TRAILING: WS /(?:#[^\n\x00]*)?/
WORD: /(?:[^ \t\n'"\\\x00]|{escaped}|'(?:[^'\n\x00]|{newline})*'|"(?:[^"\\\n\x00]|{newline}|{escaped})*")+/
EMPTY: /(?:''|"(?:\\{newline})*"|\\{newline})*/
ARG: WORD & ~EMPTY & ~/#[^\x00]*/
"#
    )
}

fn argv_grammar(spec: &CliFlagsSpec) -> String {
    let gap = r#"['"\\\n]*"#;
    let spelling = |key: &str| {
        format!(
            "{gap}{}{gap}",
            key.chars()
                .map(|ch| ch.to_string())
                .collect::<Vec<_>>()
                .join(gap)
        )
    };
    let end_flags = spelling("--");
    let positive = positive_decimal(usize::MAX as u64, gap);
    let shell = shell_terminals(r"\n");
    let mut out = format!(
        r#"start: LEADING? flags::0 TRAILING?
{shell}PATTERN: ARG & ~(EMPTY /(?:\\?-|'-|"(?:\\\n)*-)[^\x00]*/)
FLAG_WORD: /(?:[a-zA-Z0-9-]|\\[a-zA-Z0-9\n-]|'[a-zA-Z0-9-]*'|"(?:[a-zA-Z0-9-]|\\\n)*")+/
END_FLAGS: FLAG_WORD & /{end_flags}/
POSITIVE: FLAG_WORD & /{gap}(?:0{gap})*{positive}{gap}/
NUMBER: POSITIVE | (FLAG_WORD & /{gap}(?:0{gap})+/)
positional: ((END_FLAGS WS ARG) | PATTERN) (WS ARG)?
flags::_: positional
"#
    );
    let mut defs = String::new();
    for (index, flag) in spec.flags.iter().enumerate() {
        let long = spelling(&format!("--{}", flag.long));
        let names = flag.short.map_or_else(
            || long.clone(),
            |short| format!("{long}|{}", spelling(&format!("-{short}"))),
        );
        let _ = writeln!(defs, "FLAG_{index}: FLAG_WORD & /(?:{names})/");
        let arg = match flag.arity {
            CliFlagArity::Switch => "",
            CliFlagArity::GlobArg => " WS ARG",
            CliFlagArity::UsizeArg if flag.long == "max-count" => " WS POSITIVE",
            CliFlagArity::UsizeArg => " WS NUMBER",
        };
        let _ = writeln!(
            out,
            "    | FLAG_{index}{arg} WS flags::set_bit({index}) %if bit_clear({index})"
        );
    }
    out + &defs
}

fn fence_rules(open: char, minimum: usize, markers: &[(&str, char)], contents: &str) -> String {
    let mut out = format!(
        "opening::_: \"{open}\" opening::incr(_) | \"\\n\" {contents} %if ge(_, {minimum})\n"
    );
    let marker_chars = markers.iter().map(|(_, ch)| *ch).collect::<String>();
    let _ = write!(out, "line::_: /[^{marker_chars}\\x00\\n][^\\x00\\n]*\\n/");
    for (name, marker) in markers {
        let _ = write!(out, " | \"{marker}\" data_{name}::decr(_)");
    }
    out.push('\n');
    for (name, marker) in markers {
        let _ = writeln!(
            out,
            "{name}::_: \"\" %if eq(_, 0)\n    | \"{marker}\" {name}::decr(_) %if gt(_, 0)"
        );
        let _ = writeln!(out, "data_{name}::_: \"\\n\" %if gt(_, 0)\n    | /[^{marker}\\x00\\n][^\\x00\\n]*\\n/\n    | \"{marker}\" data_{name}::decr(_) %if gt(_, 0)\n    | /{marker}[^\\x00\\n]*\\n/ %if eq(_, 0)");
    }
    out.push_str("lines::_: (line::_ | \"\\n\") lines::_ | \"\"\n");
    out
}

fn body_grammar(headers: &str, multiline: bool, required: bool) -> GrammarCartridgeSpec {
    let chars = if multiline {
        r"[^\x00]"
    } else {
        r"[^\x00\r\n]"
    };
    let nonblank = if required { r" & ~/\s*/" } else { "" };
    GrammarCartridgeSpec::LarkGrammar(format!(
        "start: WIRE\nWIRE: /{headers}/ ((BODY & ~RESERVED) | {SEPARATOR:?} BODY)\nBODY: /{chars}*/{nonblank}\nRESERVED: {META:?} /{chars}*/\n"
    ))
}

impl WireCodecAst {
    pub(super) fn grammar(
        &self,
        channel: ExoChannel,
    ) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
        let quoted = format!(r#""(?:{JCHAR_CORE})+""#);
        let path = format!(r#"(?:[^",:\s\x00](?:[^,:\r\n\x00]*[^,:\s\x00])?|{quoted})"#);
        let value = format!(r#"(?:[^"\r\n\x00][^\r\n\x00]*|{quoted})"#);
        let timeout = || {
            format!(
                r"(?:{META}timeout_ms: 0*{}\n)?",
                positive_decimal(u64::MAX, "")
            )
        };
        let regex = match self {
            Self::Unconstrained => return Ok(GrammarCartridgeSpec::Unconstrained),
            Self::JsonObject(args_schema) => {
                return Ok(compile_tool_unordered_lark(&ToolSchemaDef {
                    channel,
                    description: "",
                    args_schema: args_schema.clone(),
                })?
                .to_grammar_cartridge_spec())
            }
            Self::FluentChain(_) => {
                return Ok(compile_fold_fluent_lark().to_grammar_cartridge_spec())
            }
            Self::FileSpanLocus(spec) => {
                let range = if spec.allow_line_range {
                    let positive = format!("0*{}", positive_decimal(usize::MAX as u64, ""));
                    format!(r"(?::(?:{positive}(?:-{positive})?|-{positive}))?")
                } else {
                    String::new()
                };
                let span = format!(r"{path}{range}");
                format!(
                    r"{span}(?:[,\n][ \t]*{span}){{0,{}}}",
                    spec.max_spans.get() - 1
                )
            }
            Self::RawCommandLine(spec) => {
                return Ok(body_grammar(&timeout(), spec.allow_multiline, true));
            }
            Self::PosixCliFlags(spec) => {
                return Ok(GrammarCartridgeSpec::LarkGrammar(argv_grammar(spec)));
            }
            Self::ConflictMarkerPatch(spec) => {
                let rules = fence_rules(
                    '<',
                    spec.marker_len.get(),
                    &[("left", '<'), ("mid", '='), ("end", '>')],
                    "body::_ mid::_ \"\\n\" body::_ end::_",
                );
                return Ok(GrammarCartridgeSpec::LarkGrammar(format!("start: hunk (\"\\n\" hunk)* \"\\n\"?\nhunk: /{path}\\n(?:# replace_all: true\\n)?/ opening::0\nbody::_: (line::_ | \"\\n\") lines::_\n{rules}")));
            }
            Self::GitTrailerBlock(spec) => {
                let trailer = spec.required_trailers.join("|");
                let shell = shell_terminals(r"\n ");
                return Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                    "start: WIRE\nWIRE: /[^\\x00]+\\n(?:{trailer}): / LEADING? ARG (WS ARG)* TRAILING?\n{shell}"
                )));
            }
            Self::MarkdownSection(_) => {
                let section =
                    format!(r"## {ACTOR} \| (?:coordinator|spec_tester|implementer|reviewer) \| ");
                let rules = fence_rules('~', 3, &[("end", '~')], "contract::_ end::_");
                return Ok(GrammarCartridgeSpec::LarkGrammar(format!(
                    r#"start: /# fork: (?:subtasks|helper|speculative)\n/ section ("\n" section)* "\n"?
section: /{section}/ (cached | fresh) opening::0
cached: "cached_clone | " (UNRESTRICTED TRIM? | PREFIXES TRIM? OWNED*)
fresh: "doorway_fresh | " (UNRESTRICTED | PREFIXES OWNED*)
UNRESTRICTED: "unrestricted\n"
PREFIXES: "prefixes\n"
TRIM: /# boot_trim_script: {value}\n/
OWNED: /# owned_path: {path}\n/
contract::_: line::_ lines::_ | "\n" (line::_ | "\n") lines::_
{rules}"#
                )));
            }
            Self::UnescapedBody(spec) => {
                let headers = match channel {
                    ExoChannel::Python => timeout(),
                    ExoChannel::Rewind => format!(
                        r"{META}to_turn: t(?:0|{})\n",
                        positive_decimal(u64::from(u32::MAX), "")
                    ),
                    ExoChannel::MsgSubagent => {
                        format!(r"(?:{META}to: {ACTOR}\n)+(?:{META}grant_path: {path}\n)*")
                    }
                    ExoChannel::MsgParent => format!(
                        r"(?:{META}symbol: {value}\n)?(?:{META}sig: {value}\n)?(?:{META}blocking: (?:true|false)\n)?"
                    ),
                    ExoChannel::Respond => format!(r"(?:{META}changed_path: {path}\n)*"),
                    ExoChannel::Escalate => format!(r"(?:{META}option: {value}\n)+"),
                    ExoChannel::Read
                    | ExoChannel::Rg
                    | ExoChannel::Bash
                    | ExoChannel::Commit
                    | ExoChannel::Edit
                    | ExoChannel::Fold
                    | ExoChannel::Fork => {
                        return Err(HarnessInternalError::SchemaLowering {
                            detail: format!("no unescaped body binding for {channel}"),
                        })
                    }
                };
                return Ok(body_grammar(&headers, true, spec.forbid_empty));
            }
        };
        Ok(GrammarCartridgeSpec::LarkGrammar(format!(
            "start: /{regex}/\n"
        )))
    }
}
