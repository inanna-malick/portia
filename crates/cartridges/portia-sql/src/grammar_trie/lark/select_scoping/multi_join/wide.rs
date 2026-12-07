//! After FROM, a native rule argument carries the physical names visible at
//! this cursor. All 64 bits identify tables. Projection state and the number
//! of remaining joins stay in the source continuation's nonterminal.
use super::super::{
    analytical::joins::{CatalogHops, ClosedSelfPair},
    mealy_heads::OrderedEnd,
    AllSchemasUsing, CompiledReadRelationSpec, ScopedColumnTyping,
};
use crate::SqlDialectKind;
use std::fmt::Write;

#[derive(Clone, Copy)]
enum ColumnKind {
    Numeric = 0,
    NonNumeric = 1,
    Text = 2,
    Bool = 3,
}

impl ColumnKind {
    fn term(self, relation: &CompiledReadRelationSpec) -> Option<&str> {
        match self {
            Self::Numeric => relation.num_term_name.as_deref(),
            Self::NonNumeric if relation.untyped_any => Some("any_name"),
            Self::NonNumeric => relation.non_num_term_name.as_deref(),
            Self::Text if relation.untyped_any => Some("any_name"),
            Self::Text => relation.text_term_name.as_deref(),
            Self::Bool => relation.bool_term_name.as_deref(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    unique: [Option<&str>; 4],
    analytical: bool,
    using: Option<&AllSchemasUsing>,
    pairs: bool,
    allow_open: bool,
) -> ScopedColumnTyping {
    let untyped_indices: Vec<usize> = relations
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r.untyped_any && i < u64::BITS as usize).then_some(i))
        .collect();
    let mut leaf = |kind: ColumnKind, name: &str| {
        let mut arms = Vec::new();
        for (index, relation) in relations.iter().enumerate() {
            if let Some(col) = kind.term(relation) {
                let tbl = &relation.tbl_term_name;
                arms.push(format!("( {tbl} QUALIFIER_DOT {col} ) %if bit_set({index})"));
                arms.push(format!("{col} %if eq(_, {:#x})", 1u64 << index));
            }
        }
        if let Some(col) = unique[kind as usize] {
            let guard = untyped_indices
                .iter()
                .fold("bit_count_ge(_, 2)".to_owned(), |g, &u| {
                    format!("and(bit_clear({u}), {g})")
                });
            arms.push(format!("{col} %if {guard}"));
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
        physical_scope: Some(super::super::PhysicalScope::WideFrame {
            width: relations.len(),
            allow_open,
        }),
        num_col_ref_rhs: leaf(ColumnKind::Numeric, "num"),
        non_num_col_ref_rhs: leaf(ColumnKind::NonNumeric, "other"),
        text_col_ref_rhs: leaf(ColumnKind::Text, "text"),
        bool_col_ref_rhs: leaf(ColumnKind::Bool, "bool"),
    };
    let shared = match using {
        Some(AllSchemasUsing::TypedShared(shared)) => Some(shared),
        Some(AllSchemasUsing::EmptySchemaFallback(_)) | None => None,
    };
    super::super::nested::emit_wide(out, relations, analytical, pairs || shared.is_some());
    let seen = relations.iter().any(|r| r.unscoped_wildcard_seen);
    super::physical::emit_inherited_exprs(out, "pne_", &typing, seen, OrderedEnd::OrderOrCompound);
    let fallback = match using {
        Some(AllSchemasUsing::EmptySchemaFallback(clause)) if !pairs => format!(" | {clause}"),
        Some(AllSchemasUsing::EmptySchemaFallback(_) | AllSchemasUsing::TypedShared(_)) | None => {
            String::new()
        }
    };
    let _ = writeln!(
        out,
        "wide_on::_: ( K_ON pne_sc_expr::_{fallback} ) %if le(_, 0xffffffffffffffff)"
    );
    let separate_untyped_joins = !untyped_indices.is_empty() && unique.iter().any(Option::is_some);
    let untyped_clear_guard = separate_untyped_joins.then(|| {
        let mut iter = untyped_indices.iter();
        let first = iter.next().expect("non-empty untyped_indices");
        iter.fold(format!("bit_clear({first})"), |g, &u| {
            format!("and(bit_clear({u}), {g})")
        })
    });
    let closed = self_sources(out, relations, &typing);
    let any_allowed = relations.iter().any(|r| r.allowed_single);
    for kind in ["sc", "agg", "grp", "wsc"] {
        if kind == "wsc" && !seen {
            continue;
        }
        for end in ["core", "ord"].into_iter().chain((kind == "grp").then_some("plain")) {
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
            let emit_join_from = |out: &mut String, prefix: &str, hop_tail: &str, allow_untyped_self: bool| {
                let mut arms = CatalogHops::Ordinary("wide_on").emit_with_ending(
                    out,
                    prefix,
                    relations,
                    false,
                    None,
                    Some(hop_tail),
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
                            &format!("{prefix}_mixed"),
                            relations,
                            false,
                            None,
                            Some(hop_tail),
                        ),
                    );
                }
                for pair in &closed {
                    if !allow_untyped_self && relations[pair.relation_index].untyped_any {
                        continue;
                    }
                    let source = &pair.source;
                    let self_end = if allow_untyped_self {
                        format!("pse_f_{kind}_{end}")
                    } else {
                        format!("pse_f_typed_{kind}_{end}")
                    };
                    if !any_allowed || relations[pair.relation_index].allowed_single {
                        arms.push(format!("{source} {self_end}::0"));
                    }
                    arms.extend(CatalogHops::Ordinary("wide_self_on").emit_with_ending(
                        out,
                        &format!("{prefix}_{source}"),
                        relations,
                        false,
                        Some(pair),
                        Some(&self_end),
                    ));
                }
                arms
            };
            if let Some(ref guard) = untyped_clear_guard {
                if end != "plain" {
                    let q_arms = emit_join_from(out, &format!("wjq_{kind}_{end}"), &tail, true);
                    let _ = writeln!(out, "jnq_f_{kind}_{end}: K_FROM ( {} )", q_arms.join(" | "));
                }
                if closed.iter().any(|p| !relations[p.relation_index].untyped_any) {
                    let _ = writeln!(
                        out,
                        "pse_f_typed_{kind}_{end}::_: pse_f_{kind}_{end}::_ %if {guard}"
                    );
                }
                let typed_tail = format!("pne_f_typed_{kind}_{end}");
                let _ = writeln!(out, "{typed_tail}::_: {tail}::_ %if {guard}");
                let arms = emit_join_from(out, &format!("wj_{kind}_{end}"), &typed_tail, false);
                let _ = writeln!(out, "jn_f_{kind}_{end}: K_FROM ( {} )", arms.join(" | "));
            } else {
                let arms = emit_join_from(out, &format!("wj_{kind}_{end}"), &tail, true);
                let _ = writeln!(out, "jn_f_{kind}_{end}: K_FROM ( {} )", arms.join(" | "));
            }
        }
    }
    typing
}

/// The two closed aliases hide their physical spelling. Keeping that fact in
/// the rule identity leaves the highest table bit available to later joins.
fn self_sources(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    typing: &ScopedColumnTyping,
) -> Vec<ClosedSelfPair> {
    let selves: Vec<_> = relations.iter().filter(|r| r.has_self_fk).collect();
    if selves.is_empty() {
        return Vec::new();
    }
    let case = if typing.dialect == SqlDialectKind::MySql {
        ""
    } else {
        "i"
    };
    let aliases = format!(r#"( "self_a"{case} | "self_b"{case} ) QUALIFIER_DOT"#);
    let mut local = typing.clone();
    for (kind, rule) in [
        (ColumnKind::Numeric, &mut local.num_col_ref_rhs),
        (ColumnKind::NonNumeric, &mut local.non_num_col_ref_rhs),
        (ColumnKind::Text, &mut local.text_col_ref_rhs),
        (ColumnKind::Bool, &mut local.bool_col_ref_rhs),
    ] {
        let cols: Vec<_> = selves.iter().filter_map(|r| kind.term(r)).collect();
        if !cols.is_empty() {
            let mut arms: Vec<_> = rule.take().into_iter().collect();
            arms.push(format!("{aliases} ( {} )", cols.join(" | ")));
            *rule = Some(arms.join(" | "));
        }
    }
    super::physical::emit_inherited_exprs(out, "pse_", &local, false, OrderedEnd::OrderOrCompound);
    out.push_str("wide_self_on::_: K_ON pse_sc_expr::_ %if le(_, 0xffffffffffffffff)\n");
    let mut roots = Vec::new();
    for (i, rel) in relations.iter().enumerate().filter(|(_, r)| r.has_self_fk) {
        let pair = format!("wide_self_pair_{i}");
        let t = &rel.tbl_term_name;
        let _ = writeln!(out, r#"{pair}: {t} K_AS "self_a"{case} join_operator {t} K_AS "self_b"{case} wide_self_on::0"#);
        roots.push(ClosedSelfPair {
            source: pair,
            relation_index: i,
        });
    }
    roots
}
