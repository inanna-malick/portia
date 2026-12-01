//! Carry the obligations of completed fields to FROM. An item that mentions a
//! disclosed relation or coalesced key has its own concrete Earley identity.
//! The tail can share the accumulating bitset because each completed item adds
//! its actual qualifier before any physical source witness can be selected.
use super::{self_aliases, Frame, Sources};
use crate::grammar_trie::lark::{
    keywords_and_idents::compile_schema_ident_terminal,
    numeric_exprs::{column_homonym_key, partition_columns_by_homonym},
    select_scoping::{CompiledReadRelationSpec, MAX_SELECT_PROJECTION_COLS},
};
use crate::{schema::TableSchema, SqlDialectKind};
use std::fmt::Write;

struct Item {
    bit: u64,
    scalar: String,
    aggregate: String,
}

fn item(
    out: &mut String,
    bit: u64,
    prefix: &str,
    [num, other, text, boolean]: [Option<&str>; 4],
    wildcard: bool,
    dialect: SqlDialectKind,
) -> Item {
    let name = format!("pni_{bit}");
    let mut scalar = Vec::new();
    let mut non_bool = Vec::new();
    for (kind, leaf) in [("num", num), ("other", other), ("bool", boolean)] {
        if let Some(leaf) = leaf {
            let nt = format!("{name}_{kind}");
            let _ = writeln!(out, "{nt}: {prefix}{leaf}");
            scalar.push(nt.clone());
            if kind != "bool" {
                non_bool.push(nt);
            }
        }
    }
    let mut calls = Vec::new();
    if let Some(text) = text {
        let _ = writeln!(out, "{name}_text: {prefix}{text}");
        calls.push(format!("STR_FUNC1_OPEN {name}_text \")\""));
        calls.push(format!("LENGTH_OPEN {name}_text \")\""));
    }
    let mut aggregate = vec![format!("count_open K_DISTINCT? {name}_value \")\"")];
    if !non_bool.is_empty() {
        let _ = writeln!(out, "{name}_non_bool: {}", non_bool.join(" | "));
    }
    if dialect == SqlDialectKind::Postgres {
        if !non_bool.is_empty() {
            aggregate.push(format!("agg_open K_DISTINCT? {name}_non_bool \")\""));
        }
        if other.is_some() {
            calls.push(format!("temporal_prefix {name}_other temporal_end"));
        }
    } else {
        aggregate.push(format!("agg_open K_DISTINCT? {name}_value \")\""));
        calls.push(format!("temporal_prefix {name}_leaf temporal_end"));
    }
    if num.is_some() {
        calls.push(format!("NUM_FUNC1_OPEN {name}_num \")\""));
        calls.push(format!(
            "ROUND_OPEN {name}_num ( \",\" jn_sc_arg0_num )? \")\""
        ));
        scalar.push(format!(
            "{name}_num ARITH_OP jn_sc_arg0_num | NUMERIC_LITERAL ARITH_OP {name}_num"
        ));
    }
    scalar.push(format!("\"(\" {name}_leaf \")\""));
    let _ = writeln!(out, "{name}_leaf: {}", scalar.join(" | "));
    // The established scalar argument budget allows one inner call below a
    // projection wrapper. Grouping parentheses do not consume that budget.
    calls.push(format!("{name}_leaf | CAST_OPEN {name}_leaf K_AS type_name \")\" | coalesce_open {name}_leaf ( \",\" literal_value )+ \")\" | \"(\" {name}_one_call \")\""));
    let _ = writeln!(out, "{name}_one_call: {}", calls.join(" | "));
    let _ = writeln!(out, "{name}_value: {name}_one_call | CAST_OPEN {name}_one_call K_AS type_name \")\" | coalesce_open {name}_one_call ( \",\" literal_value )+ \")\" | \"(\" {name}_value \")\"");
    let wild = if wildcard {
        format!(" | {prefix}\"*\"")
    } else {
        String::new()
    };
    let _ = writeln!(out, "{name}_scalar: {name}_value col_alias_opt{wild}");
    let _ = writeln!(out, "{name}_aggregate_leaf: {}", aggregate.join(" | "));
    for (label, operand) in [
        ("aggregate_one_call", "aggregate_leaf"),
        ("aggregate_value", "aggregate_one_call"),
    ] {
        let _ = writeln!(out, "{name}_{label}: {name}_{operand} | coalesce_open {name}_{operand} ( \",\" literal_value )+ \")\" | CAST_OPEN {name}_{operand} K_AS type_name \")\"");
    }
    let _ = writeln!(
        out,
        "{name}_aggregate: {name}_aggregate_value col_alias_opt"
    );
    Item {
        bit,
        scalar: format!("{name}_scalar"),
        aggregate: format!("{name}_aggregate"),
    }
}

pub(super) struct Operand {
    bit: u64,
    qualifier: String,
    columns: [Option<String>; 4],
    bare: [Option<String>; 4],
}

impl Operand {
    pub(super) fn visible_in(&self, frame: Frame) -> bool {
        self.bit & frame.requirements() != 0
    }

    pub(super) fn column(&self, kind: usize) -> Option<String> {
        let mut rhs = format!("{}{}", self.qualifier, self.columns[kind].as_deref()?);
        if let Some(bare) = &self.bare[kind] {
            let _ = write!(rhs, " | {bare}");
        }
        Some(rhs)
    }

    pub(super) fn post_arm(&self, kind: usize) -> Option<String> {
        self.column(kind)
            .map(|rhs| format!("( {rhs} ) %if bit_set({})", self.bit.trailing_zeros()))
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
        let bare = std::array::from_fn(|kind| {
            let name = format!("PN_UNIQUE_{idx}_{kind}");
            let cols = bare[kind]
                .iter()
                .copied()
                .filter(|c| unique.contains(column_homonym_key(c, dialect).as_str()));
            let decl = compile_schema_ident_terminal(cols, &name, dialect)?;
            terminals.push(decl);
            Some(name)
        });
        if r.has_self_fk {
            let (a, b) = self_aliases(dialect);
            result.push(Operand {
                bit: 1 << (idx + 6),
                qualifier: format!("( {a} | {b} ) \".\" "),
                columns: columns.clone(),
                bare: Default::default(),
            });
        }
        result.push(Operand {
            bit: 1 << idx,
            qualifier: format!("{} \".\" ", r.tbl_term_name),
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
            bit: u64::from(flag) << 12,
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

pub(super) fn emit(
    out: &mut String,
    sources: &Sources<'_>,
    operands: &[Operand],
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
) {
    let mut items = vec![Item {
        bit: 0,
        scalar: "jn_sc_res_col".into(),
        aggregate: "jn_agg_res_col".into(),
    }];
    for operand in operands {
        items.push(item(
            out,
            operand.bit,
            &operand.qualifier,
            operand.columns.each_ref().map(Option::as_deref),
            !operand.qualifier.is_empty(),
            dialect,
        ));
    }
    let all = items.iter().fold(0, |mask, i| mask | i.bit);
    for (root, ending) in [("pn_core", "core"), ("pn_ordered", "ord")] {
        // The low bits certify references and [48:52] counts completed fields.
        // Increments are separate guarded rules because native parameter
        // expressions perform one operation per call.
        let next_fields = |prev: &str| {
            let mut choices = Vec::new();
            for i in &items {
                for (kind, nt) in [("s", &i.scalar), ("a", &i.aggregate)] {
                    let next = if prev.is_empty() || prev == kind {
                        kind
                    } else {
                        "m"
                    };
                    let target = if i.bit == 0 {
                        format!("pnl_{ending}_{next}_step")
                    } else {
                        format!("pnl_{ending}_{next}_add_{}", i.bit)
                    };
                    choices.push(format!("{nt} {target}::_"));
                }
            }
            choices.join(" | ")
        };
        let start = format!("pnl_{ending}_initial");
        super::bind_constant(out, &start, &format!("pnl_{ending}_start"), 0);
        let _ = writeln!(out, "{root}: K_SELECT SELECT_MODIFIER? {start}");
        let _ = writeln!(
            out,
            "pnl_{ending}_start::_: ( {} ) %if le(_, 0xffffffffffffffff)",
            next_fields("")
        );
        for (state, kind) in [("s", "sc"), ("a", "agg"), ("m", "grp")] {
            let end = format!("pnl_{ending}_{kind}_from");
            let mut branches = Vec::new();
            for frame in sources.frames.keys().filter(|f| f.count() >= 2) {
                let id = frame.requirements();
                if !frame.eligible(relations) {
                    continue;
                }
                let missing = all & !frame.requirements();
                let guard = (0..64)
                    .filter(|b| missing & (1 << b) != 0)
                    .map(|b| format!("bit_clear({b})"))
                    .reduce(|a, b| format!("and({a}, {b})"))
                    .unwrap_or_else(|| "true".into());
                let after = format!("pnl_{ending}_{kind}_after_{id}");
                super::bind_constant(out, &after, &format!("pne_f_{kind}_{ending}"), id);
                branches.push(format!("( pn_src_{} {after} ) %if {guard}", frame.suffix()));
            }
            let _ = writeln!(out, "{end}::_: {}", branches.join(" | "));
            let tail = format!("pnl_{ending}_{state}_tail");
            for item in items.iter().filter(|i| i.bit != 0) {
                let bit = item.bit;
                let apply = format!("pnl_{ending}_{state}_add_{bit}");
                let _=writeln!(out, "{apply}::_: {apply}_bind::bit_or({bit}) %if le(_, 0xffffffffffffffff)\n{apply}_bind::_: pnl_{ending}_{state}_step::_ %if le(_, 0xffffffffffffffff)");
            }
            let _=writeln!(out,"pnl_{ending}_{state}_step::_: {tail}_bind::incr([48:52]) %if le(_, 0xffffffffffffffff)\n{tail}_bind::_: {tail}::_ %if le(_, 0xffffffffffffffff)");
            let _ = writeln!(out, "{tail}::_: K_FROM {end}::_ %if le(_, 0xffffffffffffffff) | ( \",\" ( {} ) ) %if lt([48:52], {MAX_SELECT_PROJECTION_COLS})", next_fields(state));
        }
    }
}
