//! Typed operands of a physical JOIN source frame, including its qualified
//! columns, globally unambiguous names and coalesced USING keys.
#[path = "projection/first.rs"]
pub(super) mod first;

use super::{self_aliases, Frame, Sources};
use crate::grammar_trie::lark::{
    keywords_and_idents::compile_schema_ident_terminal,
    numeric_exprs::{column_homonym_key, partition_columns_by_homonym},
    select_scoping::CompiledReadRelationSpec,
};
use crate::{schema::TableSchema, SqlDialectKind};
use std::fmt::Write;

/// Projected fields, aggregate arguments and windows use the same bounded
/// scalar grammar. Exact projection frames use distinct native symbols.
pub(super) fn fields(
    out: &mut String,
    ns: &str,
    sc: &str,
    typing: &super::ScopedColumnTyping,
    wildcard: &str,
    generic: Option<&str>,
) {
    for (name, rhs) in [
        ("num_col_ref", &typing.num_col_ref_rhs),
        ("non_num_col_ref", &typing.non_num_col_ref_rhs),
        ("text_col_ref", &typing.text_col_ref_rhs),
        ("bool_col_ref", &typing.bool_col_ref_rhs),
    ] {
        if let Some(body) = rhs {
            let _ = writeln!(out, "{sc}{name}: {body}");
        }
    }
    if let Some(body) = generic {
        let _ = writeln!(out, "{sc}col_ref: {body}");
    }
    crate::grammar_trie::lark::scalar_args::emit_projection_args(out, sc, typing);
    let nested = typing.nested_query("subquery_stmt", "scalar");
    let _=writeln!(out,"{sc}expr: {sc}arg2_value\n{sc}proj_expr: {sc}arg2_projection\n{sc}non_bool_val: {sc}arg2_num\n{sc}query_scalar: \"(\" {nested} \")\"");
    super::super::super::expr_family::emit_agg_expr_rules(out, ns, sc, typing);
    let _ = writeln!(out, "{sc}select_value: {sc}proj_expr | {sc}arg2_window\n{sc}res_col: \"*\" | {wildcard} | {sc}select_value col_alias_opt\n{ns}res_col: {sc}res_col | {ns}agg_res_col");
}

pub(super) struct Operand {
    bit: u64,
    pub(super) untyped_mask: u64,
    pub(super) is_untyped: bool,
    qualifier: String,
    columns: [Option<String>; 4],
    bare: [Option<String>; 4],
}

/// A generic scalar accepts either numeric or other columns. Share a table's
/// qualifier across these types, and put all eligible bare spellings in one
/// lexical choice. Typed function inputs retain their separate column sets.
pub(super) fn generic_column(operands: &[Operand], frame: Frame) -> Option<String> {
    fn choice(arms: &[&str]) -> Option<String> {
        match arms {
            [] => None,
            [one] => Some((*one).to_owned()),
            many => Some(format!("( {} )", many.join(" | "))),
        }
    }
    let allow_unique_bare = operands
        .first()
        .is_none_or(|op| (u64::from(frame.tables) & op.untyped_mask) == 0);
    let single_table = frame.count() == 1;
    let mut qualified = Vec::new();
    let mut bare = Vec::new();
    for op in operands.iter().filter(|op| op.visible_in(frame)) {
        let cols: Vec<_> = op.columns[..2]
            .iter()
            .filter_map(Option::as_deref)
            .collect();
        if op.qualifier.is_empty() {
            bare.extend(cols);
        } else if let Some(cols) = choice(&cols) {
            qualified.push(format!("{} QUALIFIER_DOT {cols}", op.qualifier));
        }
        if if op.is_untyped {
            single_table
        } else {
            allow_unique_bare
        } {
            bare.extend(op.bare[..2].iter().filter_map(Option::as_deref));
        }
    }
    bare.sort_unstable();
    bare.dedup();
    qualified.extend(choice(&bare));
    (!qualified.is_empty()).then(|| qualified.join(" | "))
}

impl Operand {
    pub(super) fn visible_in(&self, frame: Frame) -> bool {
        self.bit & frame.requirements() != 0
    }

    pub(super) fn column(&self, kind: usize, allow_bare: bool) -> Option<String> {
        let col = self.columns[kind].as_deref()?;
        let mut rhs = if self.qualifier.is_empty() {
            col.to_owned()
        } else {
            format!("{} QUALIFIER_DOT {col}", self.qualifier)
        };
        if allow_bare {
            if let Some(bare) = &self.bare[kind] {
                let _ = write!(rhs, " | {bare}");
            }
        }
        Some(rhs)
    }

    pub(super) fn post_arm(&self, kind: usize) -> Option<String> {
        let bit = self.bit.trailing_zeros();
        if self.is_untyped {
            let mut arm = self
                .column(kind, false)
                .map(|rhs| format!("( {rhs} ) %if bit_set({bit})"))?;
            if let Some(bare) = &self.bare[kind] {
                let _ = write!(
                    arm,
                    " | {bare} %if eq([0:{}], {:#x})",
                    super::USING_OFFSET,
                    self.bit
                );
            }
            return Some(arm);
        }
        if self.untyped_mask == 0 {
            return self
                .column(kind, true)
                .map(|rhs| format!("( {rhs} ) %if bit_set({bit})"));
        }
        let mut arm = self
            .column(kind, false)
            .map(|rhs| format!("( {rhs} ) %if bit_set({bit})"))?;
        if let Some(bare) = &self.bare[kind] {
            let mut mask = self.untyped_mask;
            let mut guard = format!("bit_set({bit})");
            while mask != 0 {
                let u = mask.trailing_zeros();
                guard = format!("and(bit_clear({u}), {guard})");
                mask &= mask - 1;
            }
            let _ = write!(arm, " | {bare} %if {guard}");
        }
        Some(arm)
    }
}

/// A physical relation, its closed self-FK aliases, or a coalesced USING key
/// contributes one bit. Quoted spellings and type partitioning stay in the
/// existing schema identifier compiler.
pub(super) fn operands(
    sources: &Sources<'_>,
    schemas: &[&TableSchema],
    relations: &[CompiledReadRelationSpec],
    terminals: &mut Vec<String>,
    dialect: SqlDialectKind,
) -> Vec<Operand> {
    let mut result = Vec::new();
    let unique = super::super::unique_join_columns(relations);
    let untyped_mask: u64 = relations
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.untyped_any.then_some(1u64 << i))
        .fold(0, |a, b| a | b);
    for (idx, r) in relations.iter().enumerate() {
        let columns = [
            r.num_term_name.as_deref(),
            r.non_num_term_name
                .as_deref()
                .or(r.untyped_any.then_some("any_name")),
            r.text_term_name
                .as_deref()
                .or(r.untyped_any.then_some("any_name")),
            r.bool_term_name.as_deref(),
        ]
        .map(|name| name.map(str::to_owned));
        let bare = if r.untyped_any {
            [
                None,
                Some("any_name".to_owned()),
                Some("any_name".to_owned()),
                None,
            ]
        } else {
            let partition = partition_columns_by_homonym(&schemas[r.schema_idx].columns, dialect);
            let other: Vec<_> = partition
                .strictly_non_numeric
                .iter()
                .chain(&partition.homonym_mixed)
                .copied()
                .collect();
            let bare = [
                partition.strictly_numeric.as_slice(),
                other.as_slice(),
                partition.strictly_text.as_slice(),
                partition.strictly_boolean.as_slice(),
            ];
            std::array::from_fn(|kind| {
                let name = format!("PN_UNIQUE_{idx}_{kind}");
                let cols = bare[kind]
                    .iter()
                    .copied()
                    .filter(|c| unique.contains(column_homonym_key(c, dialect).as_str()));
                let decl = compile_schema_ident_terminal(cols, &name, dialect)?;
                terminals.push(decl);
                Some(name)
            })
        };
        if r.has_self_fk {
            let (a, b) = self_aliases(dialect);
            result.push(Operand {
                bit: 1 << (idx + super::MAX_SCOPED_QUALIFIER_RELATIONS),
                untyped_mask,
                is_untyped: r.untyped_any,
                qualifier: format!("( {a} | {b} )"),
                columns: columns.clone(),
                bare: Default::default(),
            });
        }
        result.push(Operand {
            bit: 1 << idx,
            untyped_mask,
            is_untyped: r.untyped_any,
            qualifier: r.tbl_term_name.clone(),
            columns,
            bare,
        });
    }
    let partition =
        partition_columns_by_homonym(schemas.iter().flat_map(|s| s.columns.iter()), dialect);
    for (&key, &flag) in &sources.keys {
        let symbol = format!("PN_KEY_{flag}");
        let matches = |name: &&str| column_homonym_key(name, dialect) == key;
        let Some(spelling) = schemas
            .iter()
            .flat_map(|s| s.columns.iter())
            .map(|col| col.name.as_str())
            .find(matches)
        else {
            continue;
        };
        let Some(def) = compile_schema_ident_terminal([spelling], &symbol, dialect) else {
            continue;
        };
        terminals.push(def);
        let in_set = |names: &[&str]| names.iter().any(matches).then(|| symbol.clone());
        result.push(Operand {
            bit: flag << super::USING_OFFSET,
            untyped_mask,
            is_untyped: false,
            qualifier: String::new(),
            columns: [
                in_set(&partition.strictly_numeric),
                in_set(&partition.strictly_non_numeric)
                    .or_else(|| in_set(&partition.homonym_mixed)),
                in_set(&partition.strictly_text),
                in_set(&partition.strictly_boolean),
            ],
            bare: Default::default(),
        });
    }
    result
}
