//! A Boolean operator consumes its budget before reading the following atom.
//! The continuation after a closing parenthesis retains both counters.
use super::super::{PhysicalScope, ScopedColumnTyping};
use std::fmt::Write;

/// In a wide or joined frame the native argument already contains column
/// visibility. Six free bits carry the Boolean counts when available. If the
/// frame occupies those bits, each pair of counts gets its own production.
#[derive(Clone, Copy, PartialEq)]
enum Budget {
    Native,
    Packed,
    Inherited,
}

impl Budget {
    fn for_width(width: usize) -> Self {
        if width <= 52 {
            Self::Packed
        } else {
            Self::Inherited
        }
    }

    fn for_typing(typing: &ScopedColumnTyping) -> Self {
        match typing.physical_scope {
            Some(PhysicalScope::WideFrame(width)) => Self::for_width(width),
            Some(PhysicalScope::UsingGroup) => Self::Packed,
            Some(PhysicalScope::JoinedFrame { occupied }) if occupied & (0x3f_u64 << 52) == 0 => {
                Self::Packed
            }
            Some(PhysicalScope::JoinedFrame { .. }) => Self::Inherited,
            None | Some(PhysicalScope::Visible(_) | PhysicalScope::DisclosedCatalog) => Self::Native,
        }
    }
}

const MAX_AND: u8 = 8;
const MAX_OR: u8 = 3;
const GROUP_AND: u8 = 3;

/// An exact nested frame has already chosen its comparisons and call depth.
/// Bits 0..4 and 4..6 count AND and OR across the whole predicate; bits 6..8
/// count AND inside the current group and are cleared at its closing token.
/// Each operand and each return stays in the concrete frame's production.
pub(in crate::grammar_trie::lark) fn emit_nested_predicate(
    out: &mut String,
    frame: &str,
    atom: &str,
    comparison: Option<&str>,
) {
    emit_native(out, frame, atom, comparison, false);
}

fn emit_native(
    out: &mut String,
    frame: &str,
    atom: &str,
    comparison: Option<&str>,
    projection: bool,
) {
    let _ = writeln!(out, "{frame}_leaf: K_NOT? ( {atom} )");
    let _ = writeln!(out, "{frame}: {frame}_term::0");
    let group_ops = format_args!(
        "( K_AND {frame}_group_and::incr([0:4]) ) %if and(lt([0:4], 8), lt([6:8], 3)) | \
         ( K_OR {frame}_leaf {frame}_group::incr([4:6]) ) %if lt([4:6], 3)"
    );
    let close = format_args!(r#"( ")" {frame}_tail::bit_and(63) ) %if le(_, 0xffffffffffffffff)"#);
    if let Some(test) = comparison {
        // A bare scalar in parentheses belongs to the scalar grammar. A comparator
        // can close immediately. A naked scalar needs a connector.
        let _ = writeln!(out, "{frame}_connect::_: {group_ops}");
        let _ = writeln!(out, "{frame}_group::_: {close} | {frame}_connect::_ %if le(_, 0xffffffffffffffff)");
        let _ = writeln!(
            out,
            "{frame}_term::_: ( {frame}_leaf {frame}_tail::_ | K_NOT? \"(\" \
             ( ( K_NOT ( {atom} ) | {test} ) \")\" {frame}_tail::_ | {frame}_leaf {frame}_connect::_ ) ) \
             %if le(_, 0xffffffffffffffff)"
        );
    } else {
        let _ = writeln!(out, "{frame}_group::_: {close} | {group_ops}");
        let _ = writeln!(
            out,
            "{frame}_term::_: ( {frame}_leaf {frame}_tail::_ | K_NOT? \"(\" {frame}_leaf {frame}_group::_ ) \
             %if le(_, 0xffffffffffffffff)"
        );
    }
    let _ = writeln!(
        out,
        "{frame}_tail::_: \"\" %if le(_, 0xffffffffffffffff) | \
         ( K_AND {frame}_term::incr([0:4]) ) %if lt([0:4], 8) | \
         ( K_OR {frame}_term::incr([4:6]) ) %if lt([4:6], 3)"
    );
    let _ = writeln!(out, "{frame}_group_and::_: ( {frame}_leaf {frame}_group::incr([6:8]) ) %if le(_, 0xffffffffffffffff)");
    if projection {
        let _ = writeln!(out, "{frame}_after: {frame}_tail::0");
        let _ = writeln!(out, "{frame}_and: {frame}_term::1");
        let _ = writeln!(out, "{frame}_or: {frame}_term::16");
        let _ = writeln!(out, "{frame}_group_connect: {frame}_connect::0");
    }
}

pub(in crate::grammar_trie::lark) fn emit_bounded_predicate(
    out: &mut String,
    rule: &str,
    atom: &str,
    test: &str,
) {
    emit(out, rule, atom, test, Budget::Native);
}

pub(in crate::grammar_trie::lark) fn emit_inherited_predicate(
    out: &mut String,
    rule: &str,
    atom: &str,
    test: &str,
    width: usize,
) {
    emit(out, rule, atom, test, Budget::for_width(width));
}

pub(in crate::grammar_trie::lark) fn emit_scoped_predicate(
    out: &mut String,
    rule: &str,
    atom: &str,
    test: &str,
    typing: &ScopedColumnTyping,
) {
    emit(out, rule, atom, test, Budget::for_typing(typing));
}

#[derive(Clone, Copy)]
enum BoolOp {
    And,
    Or,
}

impl BoolOp {
    fn keyword(self) -> &'static str {
        match self {
            Self::And => "K_AND",
            Self::Or => "K_OR",
        }
    }
}

#[derive(Clone, Copy)]
enum Counters {
    Packed,
    Fixed { ands: u8, ors: u8 },
}

impl Counters {
    fn current(self, rule: &str) -> String {
        match self {
            Self::Packed => format!("{rule}::_"),
            Self::Fixed { ands, ors } => format!("{rule}_{ands}_{ors}"),
        }
    }

    fn target(self, rule: &str, op: BoolOp) -> Option<String> {
        match self {
            Self::Packed => {
                let argument = match op {
                    BoolOp::And => "incr([52:56])",
                    BoolOp::Or => "incr([56:58])",
                };
                Some(format!("{rule}::{argument}"))
            }
            Self::Fixed { ands, ors } => {
                let next = match op {
                    BoolOp::And if ands < MAX_AND => Self::Fixed { ands: ands + 1, ors },
                    BoolOp::Or if ors < MAX_OR => Self::Fixed { ands, ors: ors + 1 },
                    BoolOp::And | BoolOp::Or => return None,
                };
                Some(next.current(rule))
            }
        }
    }

    fn guard(self, op: Option<BoolOp>) -> &'static str {
        match self {
            Self::Packed => match op {
                Some(BoolOp::And) => " %if lt([52:56], 8)",
                Some(BoolOp::Or) => " %if lt([56:58], 3)",
                None => " %if le(_, 0xffffffffffffffff)",
            },
            Self::Fixed { .. } => "",
        }
    }
}

fn emit(out: &mut String, rule: &str, atom: &str, test: &str, budget: Budget) {
    let states = match budget {
        Budget::Native => return emit_native(out, rule, atom, Some(test), true),
        Budget::Packed => vec![Counters::Packed],
        Budget::Inherited => (0..=MAX_AND)
            .flat_map(|ands| (0..=MAX_OR).map(move |ors| Counters::Fixed { ands, ors }))
            .collect(),
    };
    let initial = |target, ands, ors| {
        if budget == Budget::Packed {
            format!(
                "{rule}_{target}::bit_or({:#x})",
                u64::from(ands + (ors << 4)) << 52
            )
        } else {
            format!("{rule}_{target}_{ands}_{ors}")
        }
    };
    let _ = writeln!(out, "{rule}_leaf: K_NOT? ( {atom} )");
    for (alias, target, ands, ors) in [
        ("after", "tail", 0u8, 0u8),
        ("and", "head", 1, 0),
        ("or", "head", 0, 1),
        ("group_connect", "open", 0, 0),
    ] {
        let _ = writeln!(out, "{rule}_{alias}: {}", initial(target, ands, ors));
    }
    let _ = writeln!(out, "{rule}_test: K_NOT ( {atom} ) | {test}");
    let _ = writeln!(
        out,
        r#"{rule}: {rule}_leaf {rule}_after | K_NOT? "(" ( {rule}_test ")" {rule}_after | {rule}_leaf {rule}_group_connect )"#
    );
    for state in states {
        let name = |suffix: &str| format!("{rule}_{suffix}");
        let same = |stem: &str| state.current(&name(stem));
        let plain = state.guard(None);
        let mut group_rhs = format!(r#"{rule}_test ")" {}"#, same("tail"));
        if state.target(&name("head"), BoolOp::And).is_some()
            || state.target(&name("head"), BoolOp::Or).is_some()
        {
            let _ = write!(group_rhs, " | {rule}_leaf {}", same("open"));
        }
        let _ = writeln!(
            out,
            r#"{}: ( {rule}_leaf {} | K_NOT? "(" ( {group_rhs} ) ){plain}"#,
            same("head"),
            same("tail")
        );
        for group in [None, Some(0), Some(1), Some(2), Some(3)] {
            let (stem, end) = if let Some(count) = group {
                (
                    format!("inner{count}"),
                    format!(r#"( ")" {} ){plain}"#, same("tail")),
                )
            } else {
                ("tail".to_owned(), format!(r#""" {plain}"#))
            };
            let mut arms = vec![end];
            for op in [BoolOp::And, BoolOp::Or] {
                let keyword = op.keyword();
                let (next, lead) = if let Some(count) = group {
                    let next = match op {
                        BoolOp::And => count + 1,
                        BoolOp::Or => count,
                    };
                    if next > GROUP_AND {
                        continue;
                    }
                    (format!("inner{next}"), format!("{keyword} {rule}_leaf"))
                } else {
                    ("head".to_owned(), keyword.to_owned())
                };
                if let Some(target) = state.target(&name(&next), op) {
                    arms.push(format!("( {lead} {target} ){}", state.guard(Some(op))));
                }
            }
            if group == Some(0) && arms.len() > 1 {
                let _ = writeln!(out, "{}: {}", same("open"), arms[1..].join(" | "));
            }
            let _ = writeln!(out, "{}: {}", same(&stem), arms.join(" | "));
        }
    }
}
