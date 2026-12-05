//! A nested physical SELECT inherits its enclosing names at the source cursor.
//! Its pre-FROM field list still uses the catalog projection language.
use super::super::super::scoped_rules::inherit_parameter;
use super::super::{
    analytical::joins::{
        Chain, Prefix, RequiredAlias, ScopedDeclarations, Sources, INNER_OCCURRENCE_LIMIT,
    },
    analytical::MAX_JOIN_HOPS,
    mealy_heads::emit_subquery_heads,
    CompiledReadRelationSpec, SubqueryBudget,
};
use std::fmt::Write;

pub(in super::super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    analytical: bool,
    has_using: bool,
) {
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        let name = format!("wq_{depth}");
        let predicate = format!("pne_sc_{}", budget.predicate());
        let constraint = format!("wide_{depth}nested_on");
        let _ = writeln!(
            out,
            "{constraint}::_: K_ON {predicate}::_ %if le(_, 0xffffffffffffffff)"
        );
        let (single, scalar, aggregate, any) = if budget == SubqueryBudget::Full {
            (
                "sc_select_value col_alias_opt".to_string(),
                "sc_result_column".into(),
                "agg_res_col".into(),
                "result_column".into(),
            )
        } else {
            let arg = if budget == SubqueryBudget::NoCalls {
                "sc_arg0_"
            } else {
                "sc_arg1_"
            };
            (
                format!("( {arg}projection | {arg}window ) col_alias_opt"),
                format!("{depth}sc_col"),
                format!("{depth}agg_col"),
                format!("{depth}any_col"),
            )
        };
        let mut heads = String::new();
        emit_subquery_heads(
            &mut heads,
            &name,
            &single,
            [&scalar, &aggregate, &any],
            false,
            false,
            true,
        );
        inherit_parameter(
            out,
            &heads,
            &name,
            |rule| rule.starts_with(&format!("{name}subq_from_")),
            |_| false,
        );
        // The inner frame sees only the outer visible names: any enclosing
        // projection, call or clause counter must not multiply inner states.
        let visible = match relations.len() {
            0 => "0".to_owned(),
            n if n >= u64::BITS as usize => "bit_and(0xffffffffffffffff)".to_owned(),
            n => format!("bit_and({:#x})", (1u64 << n) - 1),
        };
        // Occurrence counters fit above the visible names only while the
        // Boolean-count and clause-grade fields stay clear.
        let separate = 2 * relations.len() <= INNER_OCCURRENCE_LIMIT;
        for (kind, stem) in [
            ("scalar", "subquery_stmt"),
            ("exists", "exists_subquery_stmt"),
        ] {
            let aliases = if analytical && budget == SubqueryBudget::Full {
                format!(" | wide_anal_alias_inner_{kind}::_")
            } else {
                String::new()
            };
            let _ = writeln!(out, "pne_nested_{depth}{kind}::_: ( {name}{stem}::{visible}{aliases} ) %if le(_, 0xffffffffffffffff)");
        }

        emit_endings(out, &name, "pne_", budget);
        for kind in ["sc", "agg", "grp"] {
            let final_rule = format!("{name}end_{kind}");
            // Occurrence counters sit beside the visible names while the FROM is
            // open. Mask them off before the clause tail sees the word, so every
            // unqualified leaf keeps its exact single-bit owner.
            let chain_end = if separate {
                let masked = format!("{name}{kind}_visible");
                let _ = writeln!(out, "{masked}::_: {final_rule}::{visible}");
                masked
            } else {
                final_rule.clone()
            };
            let source = format!("{name}source_{kind}");
            let first = Sources {
                bare: true,
                aliased: false,
                other: None,
            };
            Chain {
                first,
                later: first,
                alias: RequiredAlias::None,
                constraint: &constraint,
                cross: false,
                max: MAX_JOIN_HOPS,
            }
            .emit_scoped(
                out,
                &source,
                relations,
                Prefix {
                    first_unread: None,
                    required: 0,
                    leading: 0,
                    constraint: &constraint,
                },
                Some(&chain_end),
                ScopedDeclarations {
                    inherit_outer: true,
                    inner_occurrences: separate,
                    ..Default::default()
                },
            );
            // A local source may redeclare an enclosing table. At the FROM
            // boundary, choose which outer names this inner frame shadows.
            // Every alternative is a subset of the true outer frame; each
            // material source sets its bit exactly once in the local chain.
            let mut next = source;
            if has_using {
                let options = format!("{name}{kind}_sources");
                let _ = writeln!(out, "{options}::_: {next}::_ | {name}using_{kind}::_");
                next = options;
            }
            // The first local table can always be redeclared. Only the
            // subsequent joins may need to reclaim an enclosing name.
            // Avoid exploring the power set of a deeply nested outer frame.
            // A separated frame needs no shadow walk: inherited names stay
            // visible while local occurrences count in their own bits.
            let next = if separate {
                next
            } else {
                outer_shadow_entries(out, &format!("{name}{kind}"), &next, relations.len(), MAX_JOIN_HOPS)
            };
            let _ = writeln!(
                out,
                "{name}subq_from_{kind}::_: K_FROM {next}::{visible} %if le(_, 0xffffffffffffffff)"
            );
        }
    }
}

/// Before the first local source, a later bare relation may shadow an
/// enclosing name. Clear at most one enclosing bit per remaining JOIN,
/// leaving all other outer qualifications and the caller's control bits intact.
pub(in super::super) fn outer_shadow_entries(
    out: &mut String,
    stem: &str,
    source: &str,
    count: usize,
    max_later: usize,
) -> String {
    let root = format!("{stem}_scope");
    let _ = writeln!(out, "{root}::_: {source}::_ %if le(_, 0xffffffffffffffff)");
    let mut next = root.clone();
    for hop in 1..=max_later {
        let shadow = format!("{stem}_shadow_{hop}");
        let mut arms = vec![format!("{root}::_ %if le(_, 0xffffffffffffffff)")];
        arms.extend((0..count).map(|i| format!("{next}::clear_bit({i}) %if bit_set({i})")));
        let _ = writeln!(out, "{shadow}::_: {}", arms.join(" | "));
        next = shadow;
    }
    next
}

pub(in super::super) fn emit_endings(
    out: &mut String,
    name: &str,
    expr: &str,
    budget: SubqueryBudget,
) {
    let depth = budget.prefix();
    let predicate = format!("{expr}sc_{}", budget.predicate());
    let (group, having, agg_having, order) = match budget {
        SubqueryBudget::Full => (
            format!("{expr}sc_proj_expr"),
            format!("{expr}expr"),
            format!("{expr}agg_having_expr"),
            [
                format!("{expr}sc_ord_expr"),
                format!("{expr}agg_ord_expr"),
                format!("{expr}ord_expr"),
            ],
        ),
        _ => {
            let d = if budget == SubqueryBudget::NoCalls {
                0
            } else {
                1
            };
            (
                format!("{expr}sc_arg{d}_projection"),
                format!("{expr}arg{d}_value"),
                format!("{expr}{depth}agg_predicate"),
                [
                    format!("{expr}sc_arg{d}_arith"),
                    format!("{expr}{depth}agg_measure"),
                    format!("{expr}arg{d}_arith"),
                ],
            )
        }
    };
    let _ = writeln!(out, "{name}group::_: K_GROUP K_BY {group}::_ ( \",\" {group}::_ ){{0,4}} ( K_HAVING {having}::_ )?");
    for (kind, term) in ["sc", "agg", "any"].into_iter().zip(order) {
        let _ = writeln!(out, "{name}ord_{kind}::_: ( K_ORDER K_BY {term}::_ SORT_DIR? ( \",\" {term}::_ SORT_DIR? )? )? subq_limit_opt");
    }
    for (kind, ending) in [
        ("sc", format!("( {name}group::_ {name}ord_any::_ | {name}ord_sc::_ )")),
        ("agg", format!("( {name}group::_ {name}ord_any::_ | ( K_HAVING {agg_having}::_ )? {name}ord_agg::_ )")),
        ("grp", format!("{name}group::_ {name}ord_any::_")),
    ] {
        let _ = writeln!(out, "{name}end_{kind}::_: ( ( K_WHERE {predicate}::_ )? {ending} ) %if le(_, 0xffffffffffffffff)");
    }
}
