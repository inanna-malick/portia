//! After FROM, a native rule argument carries the physical names visible at
//! this cursor. All 64 bits identify tables. Projection state and the number
//! of remaining joins stay in the source continuation's nonterminal.
use super::super::{
    analytical::joins::CatalogHops, CompiledReadRelationSpec, ScopedColumnTyping,
};
use crate::SqlDialectKind;
use std::fmt::Write;

pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    unique: [Option<&str>; 4],
    analytical: bool,
) -> ScopedColumnTyping {
    let mut leaf = |kind: usize, name: &str| {
        let mut arms = Vec::new();
        for (index, relation) in relations.iter().enumerate() {
            let column = match kind {
                0 => relation.num_term_name.as_deref(),
                1 if relation.untyped_any => Some("any_name"),
                1 => relation.non_num_term_name.as_deref(),
                2 if relation.untyped_any => Some("any_name"),
                2 => relation.text_term_name.as_deref(),
                _ => relation.bool_term_name.as_deref(),
            };
            if let Some(col) = column {
                let tbl = &relation.tbl_term_name;
                arms.push(format!(r#"( {tbl} "." {col} ) %if bit_set({index})"#));
                arms.push(format!("{col} %if eq(_, {:#x})", 1u64 << index));
            }
        }
        if let Some(col) = unique[kind] {
            arms.push(format!("{col} %if bit_count_ge(_, 2)"));
        }
        if arms.is_empty() {
            None
        } else {
            let rule = format!("pne_leaf_{name}");
            let _ = writeln!(out, "{rule}::_: {}", arms.join(" | "));
            Some(rule)
        }
    };
    let typing = ScopedColumnTyping {
        dialect,
        physical_scope: Some(super::super::PhysicalScope::WideFrame),
        num_col_ref_rhs: leaf(0, "num"),
        non_num_col_ref_rhs: leaf(1, "other"),
        text_col_ref_rhs: leaf(2, "text"),
        bool_col_ref_rhs: leaf(3, "bool"),
    };
    super::super::nested::emit_wide(out, relations, analytical);
    let seen = relations.iter().any(|r| r.unscoped_wildcard_seen);
    super::physical::emit_inherited_exprs(out, &typing, seen);
    out.push_str("wide_on::_: K_ON pne_sc_expr::_ %if le(_, 0xffffffffffffffff)\n");
    let any_allowed = relations.iter().any(|r| r.allowed_single);
    for kind in ["sc", "agg", "grp", "wsc"] {
        if kind == "wsc" && !seen {
            continue;
        }
        for end in ["core", "ord"] {
            let tail = format!("pne_f_{kind}_{end}");
            let mut single = Vec::new();
            for (i, table) in relations.iter().enumerate() {
                if any_allowed && !table.allowed_single {
                    continue;
                }
                let ending = if kind == "wsc" && !table.unscoped_wildcard_seen {
                    format!("pne_f_sc_{end}")
                } else {
                    tail.clone()
                };
                single.push(format!("{} {ending}::{:#x}", table.tbl_term_name, 1u64 << i));
            }
            let _ = writeln!(out, "w5_f_{kind}_{end}: K_FROM ( {} )", single.join(" | "));
            if kind == "wsc" {
                continue;
            }
            let name = format!("wj_{kind}_{end}");
            let arms = CatalogHops::Ordinary("wide_on").emit_with_ending(
                out, &name, relations, false, None, Some(&tail),
            );
            let _ = writeln!(out, "jn_f_{kind}_{end}: K_FROM ( {} )", arms.join(" | "));
        }
    }
    // Analytical grouped computations may finish with a bounded compound.
    out.push_str("jn_order_or_limit: ( K_ORDER K_BY jn_ordering_term ( \",\" jn_ordering_term ){0,4} )? limit_tail?\n");
    typing
}
