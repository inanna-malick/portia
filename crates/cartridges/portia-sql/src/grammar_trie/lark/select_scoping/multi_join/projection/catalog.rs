//! Five- and six-relation physical projections. Direct fields accumulate a
//! source requirement. Computations share one catalog-typed expression grammar;
//! the completed SQL binder checks their references against the actual FROM.
use super::{Operand, Sources};
use crate::grammar_trie::lark::select_scoping::{
    analytical::emit_grouped_field, mealy_heads::emit_capped_projection, CompiledReadRelationSpec,
    PhysicalScope, ScopedColumnTyping, MAX_SELECT_PROJECTION_COLS,
};
use crate::SqlDialectKind;
use std::fmt::Write;

struct Field {
    name: String,
    owner: u64,
    kind: ProjectionKind,
}

/// The field list determines whether FROM needs a GROUP BY. These are the
/// same three endings accepted by the ordinary SELECT projection grammar.
#[derive(Clone, Copy, Eq, PartialEq)]
enum ProjectionKind {
    Scalar,
    Aggregate,
    Grouped,
}

impl ProjectionKind {
    fn suffix(self) -> &'static str {
        match self {
            Self::Scalar => "sc",
            Self::Aggregate => "agg",
            Self::Grouped => "grp",
        }
    }

    fn after(self, previous: Option<Self>) -> Self {
        if previous.is_none() || previous == Some(self) {
            self
        } else {
            Self::Grouped
        }
    }
}

fn catalog_fields(
    out: &mut String,
    operands: &[Operand],
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    analytical: bool,
) {
    let columns = |kind| {
        let arms = operands
            .iter()
            .filter_map(|op| op.column(kind))
            .collect::<Vec<_>>();
        (!arms.is_empty()).then(|| arms.join(" | "))
    };
    let typing = ScopedColumnTyping {
        dialect,
        physical_scope: Some(PhysicalScope::Visible((1 << relations.len()) - 1)),
        num_col_ref_rhs: columns(0),
        non_num_col_ref_rhs: columns(1),
        text_col_ref_rhs: columns(2),
        bool_col_ref_rhs: columns(3),
    };
    let generic = [&typing.num_col_ref_rhs, &typing.non_num_col_ref_rhs]
        .into_iter()
        .flatten()
        .cloned()
        .collect::<Vec<_>>()
        .join(" | ");
    super::fields(
        out,
        "pnc_",
        "pnc_sc_",
        &typing,
        r#""*""#,
        (!generic.is_empty()).then_some(generic.as_str()),
        true,
    );
    if analytical {
        emit_grouped_field(out, "pnc_group", "pnc_");
    }
    for op in operands {
        let name = format!("pnl_col_{}", op.bit);
        let columns: Vec<_> = [0, 1, 3]
            .into_iter()
            .filter_map(|kind| op.column(kind))
            .collect();
        let _ = writeln!(out, "{name}: {}", columns.join(" | "));
        let wildcard = if op.qualifier.is_empty() {
            String::new()
        } else {
            format!(r#" | {} "." "*""#, op.qualifier)
        };
        let _ = writeln!(out, "pnl_field_{}: {name} col_alias_opt{wildcard}", op.bit);
    }
}

fn joined_from(
    out: &mut String,
    sources: &Sources<'_>,
    relations: &[CompiledReadRelationSpec],
    all: u64,
    ending: &str,
) {
    for kind in [
        ProjectionKind::Scalar,
        ProjectionKind::Aggregate,
        ProjectionKind::Grouped,
    ] {
        let kind = kind.suffix();
        let mut arms = Vec::new();
        for frame in sources
            .frames
            .keys()
            .filter(|f| f.count() >= 2 && f.eligible(relations))
        {
            let missing = all & !frame.requirements();
            let guard = (0..64)
                .filter(|i| missing & (1u64 << i) != 0)
                .map(|i| format!("bit_clear({i})"))
                .reduce(|a, b| format!("and({a}, {b})"))
                .unwrap_or_else(|| "le(_, 0xffffffffffffffff)".into());
            let after = format!("pnl_{ending}_{kind}_after_{}", frame.suffix());
            super::super::bind_constant(
                out,
                &after,
                &format!("pne_f_{kind}_{ending}"),
                frame.requirements(),
            );
            arms.push(format!("( pn_src_{} {after} ) %if {guard}", frame.suffix()));
        }
        let _ = writeln!(out, "pnl_{ending}_{kind}_from::_: {}", arms.join(" | "));
    }
}

fn list(
    out: &mut String,
    name: &str,
    ending: &str,
    operands: &[Operand],
    analytical: bool,
    cte: bool,
) {
    let mut fields: Vec<_> = operands
        .iter()
        .map(|op| Field {
            name: if cte {
                format!("pnl_col_{} col_alias_opt", op.bit)
            } else {
                format!("pnl_field_{}", op.bit)
            },
            owner: op.bit,
            kind: ProjectionKind::Scalar,
        })
        .collect();
    let alias = if cte { "OUTPUT_ALIAS" } else { "col_alias_opt" };
    fields.push(Field {
        name: format!("( pnc_sc_arg2_computed | pnc_sc_arg2_window ) {alias}"),
        owner: 0,
        kind: ProjectionKind::Scalar,
    });
    fields.push(Field {
        name: format!("pnc_agg_proj_expr {alias}"),
        owner: 0,
        kind: ProjectionKind::Aggregate,
    });
    if !cte {
        fields.push(Field {
            name: r#""*""#.into(),
            owner: 0,
            kind: ProjectionKind::Scalar,
        });
    }
    if analytical {
        fields.push(Field {
            name: format!("pnc_group_calc {alias}"),
            owner: 0,
            kind: ProjectionKind::Grouped,
        });
    }
    let start = format!("{name}_initial");
    super::super::bind_constant(out, &start, &format!("{name}_field_0"), 0);
    let _ = writeln!(out, "{name}: K_SELECT SELECT_MODIFIER? {start}");
    // The count is in the rule identity. All 64 bits of the native argument
    // remain available for disclosed relations, self aliases and USING keys.
    for count in 0..=MAX_SELECT_PROJECTION_COLS {
        let previous: &[Option<ProjectionKind>] = if count == 0 {
            &[None]
        } else {
            &[
                Some(ProjectionKind::Scalar),
                Some(ProjectionKind::Aggregate),
                Some(ProjectionKind::Grouped),
            ]
        };
        for &state in previous {
            let suffix = state.map_or("", ProjectionKind::suffix);
            let rule = format!("{name}_field_{count}{suffix}");
            let mut arms = Vec::new();
            if state.is_some() {
                arms.push(format!("K_FROM pnl_{ending}_{suffix}_from::_"));
            }
            if count < MAX_SELECT_PROJECTION_COLS {
                let mut choices = Vec::new();
                for field in &fields {
                    let next_kind = field.kind.after(state).suffix();
                    let next = format!("{name}_field_{}{next_kind}", count + 1);
                    let arg = if field.owner == 0 {
                        "_".to_owned()
                    } else {
                        format!("bit_or({})", field.owner)
                    };
                    choices.push(format!("{} {next}_bind::{arg}", field.name));
                }
                let comma = if count == 0 { "" } else { r#""," "# };
                arms.push(format!("{comma}( {} )", choices.join(" | ")));
            }
            let _ = writeln!(
                out,
                "{rule}::_: ( {} ) %if le(_, 0xffffffffffffffff)",
                arms.join(" | ")
            );
            if count > 0 {
                let _ = writeln!(
                    out,
                    "{rule}_bind::_: {rule}::_ %if le(_, 0xffffffffffffffff)"
                );
            }
        }
    }
}

pub(in super::super) fn emit(
    out: &mut String,
    sources: &Sources<'_>,
    operands: &[Operand],
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    analytical: bool,
) {
    catalog_fields(out, operands, relations, dialect, analytical);
    let all = operands.iter().fold(0, |bits, op| bits | op.bit);
    for (root, ending) in [("pn_core", "core"), ("pn_ordered", "ord")] {
        joined_from(out, sources, relations, all, ending);
        list(out, root, ending, operands, analytical, false);
    }
    if analytical {
        list(out, "pnl_join_cte", "ord", operands, true, true);
        let mut roots = vec!["pnl_join_cte".to_owned()];
        let some_allowed = relations.iter().any(|r| r.allowed_single);
        for (i, rel) in relations.iter().enumerate() {
            if some_allowed && !rel.allowed_single {
                continue;
            }
            let name = format!("pnl_single_cte_{i}");
            let mut direct = Vec::new();
            if rel.untyped_any || rel.num_term_name.is_some() || rel.non_num_term_name.is_some() {
                direct.push(format!("s{i}_sc_col_ref"));
            }
            if rel.bool_term_name.is_some() {
                direct.push(format!("s{i}_sc_bool_col_ref"));
            }
            direct.push(format!("s{i}_sc_select_value OUTPUT_ALIAS"));
            let _ = writeln!(out, "{name}_sc: {}\n{name}_agg: s{i}_agg_proj_expr OUTPUT_ALIAS\n{name}_any: {name}_sc | {name}_agg", direct.join(" | "));
            let kinds = ["sc", "agg", "any"].map(|k| format!("{name}_{k}"));
            let tails = ["sc", "agg", "grp"].map(|k| format!("s{i}_f_{k}_ord"));
            let calc = format!("{name}_group");
            emit_grouped_field(out, &calc, &format!("s{i}_"));
            emit_capped_projection(
                out,
                &name,
                &format!("{name}_"),
                MAX_SELECT_PROJECTION_COLS,
                kinds.each_ref().map(String::as_str),
                tails.each_ref().map(String::as_str),
                Some(&format!("{calc}_calc OUTPUT_ALIAS")),
                None,
            );
            roots.push(name);
        }
        let _ = writeln!(out, "pn_cte: {}", roots.join(" | "));
    }
}
