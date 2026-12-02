//! A nested physical SELECT inherits its enclosing names at the source cursor.
//! Its pre-FROM field list still uses the catalog projection language.
use super::super::{
    analytical::joins::{Chain, Prefix, RequiredAlias, ScopedDeclarations, Sources},
    mealy_heads::emit_subquery_heads, CompiledReadRelationSpec, SubqueryBudget,
};
use super::super::super::scoped_rules::inherit_parameter;
use std::fmt::Write;

pub(in super::super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    analytical: bool,
) {
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        let name = format!("wq_{depth}");
        let predicate = format!("pne_sc_{}", budget.predicate());
        let constraint = format!("wide_{depth}nested_on");
        let _ = writeln!(out, "{constraint}::_: K_ON {predicate}::_ %if le(_, 0xffffffffffffffff)");
        let (single, scalar, aggregate, any) = if budget == SubqueryBudget::Full {
            ("sc_select_value col_alias_opt".to_string(), "sc_result_column".into(), "agg_res_col".into(), "result_column".into())
        } else {
            let arg = if budget == SubqueryBudget::NoCalls { "sc_arg0_" } else { "sc_arg1_" };
            (format!("( {arg}projection | {arg}window ) col_alias_opt"), format!("{depth}sc_col"), format!("{depth}agg_col"), format!("{depth}any_col"))
        };
        let mut heads = String::new();
        emit_subquery_heads(&mut heads, &name, &single, [&scalar, &aggregate, &any], false, false);
        inherit_parameter(out, &heads, &name, |rule| rule.starts_with(&format!("{name}subq_from_")), |_| false);
        for (kind, stem) in [("scalar", "subquery_stmt"), ("exists", "exists_subquery_stmt")] {
            let aliases = if analytical && budget == SubqueryBudget::Full {
                format!(" | wide_anal_alias_inner_{kind}::_")
            } else {
                String::new()
            };
            let _ = writeln!(out, "pne_nested_{depth}{kind}::_: ( {name}{stem}::_{aliases} ) %if le(_, 0xffffffffffffffff)");
        }

        let (group, having, agg_having, order) = match budget {
            SubqueryBudget::Full => ("pne_sc_proj_expr".into(), "pne_expr".into(), "pne_agg_having_expr".into(), ["pne_sc_ord_expr".into(), "pne_agg_ord_expr".into(), "pne_ord_expr".into()]),
            _ => {
                let d = if budget == SubqueryBudget::NoCalls { 0 } else { 1 };
                (format!("pne_sc_arg{d}_projection"), format!("pne_arg{d}_value"), format!("pne_{depth}agg_predicate"), [format!("pne_sc_arg{d}_arith"), format!("pne_{depth}agg_measure"), format!("pne_arg{d}_arith")])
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
            let final_rule = format!("{name}end_{kind}");
            let _ = writeln!(out, "{final_rule}::_: ( ( K_WHERE {predicate}::_ )? {ending} ) %if le(_, 0xffffffffffffffff)");
            let source = format!("{name}source_{kind}");
            let first = Sources { bare: true, other: None };
            Chain { first, later: first, alias: RequiredAlias::None, constraint: &constraint, cross: false, max: 3 }
                .emit_scoped(out, &source, relations, Prefix { first_unread: None, required: 0, leading: 0, constraint: &constraint }, Some(&final_rule), ScopedDeclarations { inherit_outer: true, ..Default::default() });
            // A local source may redeclare an enclosing table. At the FROM
            // boundary, choose which outer names this inner frame shadows.
            // Every alternative is a subset of the true outer frame; each
            // material source sets its bit exactly once in the local chain.
            let mut next = source;
            for i in (0..relations.len()).rev() {
                let shadow = format!("{name}{kind}_shadow_{i}");
                let _ = writeln!(out, "{shadow}::_: {next}::_ %if le(_, 0xffffffffffffffff) | {next}::clear_bit({i}) %if bit_set({i})");
                next = shadow;
            }
            let _ = writeln!(out, "{name}subq_from_{kind}::_: K_FROM {next}::_ %if le(_, 0xffffffffffffffff)");
        }
    }
}
