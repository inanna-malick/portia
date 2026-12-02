//! After FROM, a native rule argument carries the physical names visible at
//! this cursor. All 64 bits identify tables. Projection state and the number
//! of remaining joins stay in the source continuation's nonterminal.
use super::super::{
    analytical::joins::CatalogHops, AllSchemasUsing, CompiledReadRelationSpec, ScopedColumnTyping,
};
use crate::SqlDialectKind;
use std::fmt::Write;

pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    unique: [Option<&str>; 4],
    analytical: bool,
    using: Option<&AllSchemasUsing>,
    pairs: bool,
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
    let shared = match using {
        Some(AllSchemasUsing::TypedShared(shared)) => Some(shared),
        _ => None,
    };
    super::super::nested::emit_wide(out, relations, analytical, pairs || shared.is_some());
    let seen = relations.iter().any(|r| r.unscoped_wildcard_seen);
    super::physical::emit_inherited_exprs(out, "pne_", &typing, seen);
    let fallback = match using {
        Some(AllSchemasUsing::EmptySchemaFallback(clause)) if !pairs => format!(" | {clause}"),
        _ => String::new(),
    };
    let _ = writeln!(
        out,
        "wide_on::_: ( K_ON pne_sc_expr::_{fallback} ) %if le(_, 0xffffffffffffffff)"
    );
    let closed = self_sources(out, relations, &typing);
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
                single.push(format!(
                    "{} {ending}::{:#x}",
                    table.tbl_term_name,
                    1u64 << i
                ));
            }
            let _ = writeln!(out, "w5_f_{kind}_{end}: K_FROM ( {} )", single.join(" | "));
            if kind == "wsc" {
                continue;
            }
            let name = format!("wj_{kind}_{end}");
            let mut arms = CatalogHops::Ordinary("wide_on").emit_with_ending(
                out,
                &name,
                relations,
                false,
                None,
                Some(&tail),
            );
            if let Some(shared) = shared {
                arms.extend(
                    CatalogHops::Mixed {
                        using: &shared.using_clause,
                        ordinary: "wide_on",
                        composite: shared.cols.len() != 1,
                    }
                    .emit_with_ending(
                        out,
                        &format!("{name}_mixed"),
                        relations,
                        false,
                        None,
                        Some(&tail),
                    ),
                );
            }
            for (pair, unread) in &closed {
                let self_end = format!("pse_f_{kind}_{end}");
                if !any_allowed || *unread {
                    arms.push(format!("{pair} {self_end}::0"));
                }
                arms.extend(CatalogHops::Ordinary("wide_self_on").emit_with_ending(
                    out,
                    &format!("{name}_{pair}"),
                    relations,
                    false,
                    Some((pair, *unread)),
                    Some(&self_end),
                ));
            }
            let _ = writeln!(out, "jn_f_{kind}_{end}: K_FROM ( {} )", arms.join(" | "));
        }
    }
    // Analytical grouped computations may finish with a bounded compound.
    out.push_str("jn_order_or_limit: ( K_ORDER K_BY jn_ordering_term ( \",\" jn_ordering_term ){0,4} )? limit_tail?\n");
    typing
}

/// The two closed aliases hide their physical spelling. Keeping that fact in
/// the rule identity leaves the highest table bit available to later joins.
fn self_sources(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    typing: &ScopedColumnTyping,
) -> Vec<(String, bool)> {
    let selves: Vec<_> = relations.iter().filter(|r| r.has_self_fk).collect();
    if selves.is_empty() {
        return Vec::new();
    }
    let case = if typing.dialect == SqlDialectKind::MySql {
        ""
    } else {
        "i"
    };
    let aliases = format!(r#"( "self_a"{case} | "self_b"{case} ) ".""#);
    let mut local = typing.clone();
    for (slot, rule) in [
        &mut local.num_col_ref_rhs,
        &mut local.non_num_col_ref_rhs,
        &mut local.text_col_ref_rhs,
        &mut local.bool_col_ref_rhs,
    ]
    .into_iter()
    .enumerate()
    {
        let cols: Vec<_> = selves
            .iter()
            .filter_map(|r| match slot {
                0 => r.num_term_name.as_deref(),
                1 | 2 if r.untyped_any => Some("any_name"),
                1 => r.non_num_term_name.as_deref(),
                2 => r.text_term_name.as_deref(),
                _ => r.bool_term_name.as_deref(),
            })
            .collect();
        if !cols.is_empty() {
            let mut arms: Vec<_> = rule.take().into_iter().collect();
            arms.push(format!("{aliases} ( {} )", cols.join(" | ")));
            *rule = Some(arms.join(" | "));
        }
    }
    super::physical::emit_inherited_exprs(out, "pse_", &local, false);
    out.push_str("wide_self_on::_: K_ON pse_sc_expr::_ %if le(_, 0xffffffffffffffff)\n");
    let mut roots = Vec::new();
    for unread in [false, true] {
        let arms: Vec<_> = selves
            .iter()
            .filter(|r| r.allowed_single == unread)
            .map(|r| {
                let t = &r.tbl_term_name;
                format!(r#"{t} K_AS "self_a"{case} join_operator {t} K_AS "self_b"{case}"#)
            })
            .collect();
        if !arms.is_empty() {
            let pair = format!("wide_self_pair_{}", usize::from(unread));
            let _ = writeln!(out, "{pair}: ( {} ) wide_self_on::0", arms.join(" | "));
            roots.push((pair, unread));
        }
    }
    roots
}
