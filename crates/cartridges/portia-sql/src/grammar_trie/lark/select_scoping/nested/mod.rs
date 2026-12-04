//! An inner SELECT may refer to a visible physical relation in its own FROM or
//! a correlated outer SELECT. The source witness and expression symbols share
//! a concrete identity until the inner FROM completes.
mod wide;
pub(super) use wide::{emit as emit_wide, emit_endings as emit_wide_endings, outer_shadow_entries};

use super::super::{
    keywords_and_idents::compile_schema_ident_terminal, numeric_exprs::column_homonym_key,
};
use super::{CompiledReadRelationSpec, SqlDialectKind, SubqueryBudget, MAX_EXACT_PROJECTION_RELATIONS};
use crate::schema::TableSchema;
use std::collections::BTreeMap;
use std::fmt::Write;

pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    schemas: &[&TableSchema],
) {
    let limit = 1u8 << relations.len();
    let has_unread = relations.iter().any(|relation| relation.allowed_single);
    let mut sources = Vec::new();
    for mask in 1..limit {
        emit_values(out, relations, Columns::Visible(mask), dialect, schemas);
        if mask.count_ones() == 1 {
            sources.push((
                mask,
                relations[mask.trailing_zeros() as usize]
                    .tbl_term_name
                    .clone(),
            ));
        } else if mask.count_ones() as usize <= super::analytical::MAX_JOIN_HOPS + 1
            && (!has_unread
                || relations
                    .iter()
                    .enumerate()
                    .any(|(i, rel)| mask & (1 << i) != 0 && rel.allowed_single))
        {
            sources.push((mask, format!("pn_from_{mask}")));
        }
    }
    // Keep the declaring relations for each spelling. Lookup in an inner
    // SELECT resolves one local owner before considering any outer owner.
    let mut owners = BTreeMap::<&str, u8>::new();
    let mut spellings = BTreeMap::<&str, u8>::new();
    for (i, relation) in relations.iter().enumerate() {
        for key in &relation.col_keys {
            *owners.entry(key).or_default() |= 1 << i;
        }
        for col in &schemas[relation.schema_idx].columns {
            *spellings.entry(col.name.trim()).or_default() |= 1 << i;
        }
    }
    let shadowed: Vec<_> = spellings
        .into_iter()
        .filter_map(|(name, exact)| {
            let mask = *owners.get(column_homonym_key(name, dialect).as_str())?;
            (mask.count_ones() > 1).then_some((name, exact, mask))
        })
        .collect();
    let mut choices = SourceChoices::new(&sources);
    // A computed field over a larger catalog has no outer FROM witness yet.
    // Keep each qualified pair and bare spelling as a candidate. The binder
    // chooses its nearest owner after it has seen both FROM clauses.
    if relations.len() > MAX_EXACT_PROJECTION_RELATIONS {
        emit_values(out, relations, Columns::Catalog, dialect, schemas);
        let frames: Vec<_> = sources.iter().map(|(mask, _)| *mask).collect();
        for budget in SubqueryBudget::ALL {
            let depth = budget.prefix();
            let tail = format!(
                "K_FROM {} nested_{depth}tail_catalog",
                choices.emit(out, &frames, depth)
            );
            let _ = writeln!(out, "nested_{depth}scalar_catalog: K_SELECT SELECT_MODIFIER? nested_scalar_item_catalog col_alias_opt {tail}");
            let _ = writeln!(out, "nested_{depth}exists_catalog: K_SELECT SELECT_MODIFIER? nested_exists_items_catalog {tail}");
        }
    }
    for mask in 1..limit {
        let _ = writeln!(out, "ns_head_{mask}: nested_scalar_item_{mask} col_alias_opt K_FROM\nne_head_{mask}: nested_exists_items_{mask} K_FROM");
    }
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        for outer in 0..limit {
            let mut scalar = Vec::new();
            let mut exists = Vec::new();
            let mut cte = Vec::new();
            let mut by_visibility = BTreeMap::<u8, Vec<u8>>::new();
            for (inner, _) in &sources {
                by_visibility.entry(inner | outer).or_default().push(*inner);
            }
            for (visible, frames) in by_visibility {
                // Keep the physical source witness beside its continuation. A
                // separate rule for every (outer, visible, depth) would exhaust
                // the native symbol table on the six-relation billing schema.
                let tail = format!(
                    "{} nested_{depth}tail_{visible}",
                    choices.emit(out, &frames, depth)
                );
                scalar.push(format!("ns_head_{visible} {tail}"));
                exists.push(format!("ne_head_{visible} {tail}"));
                if outer == 0 && budget == SubqueryBudget::Full {
                    cte.push(format!("( nested_field_{visible} | nested_scalar_item_{visible} OUTPUT_ALIAS ) K_FROM {tail}"));
                }
            }
            append_shadowed_projections(
                out,
                &mut scalar,
                outer,
                &mut choices,
                &shadowed,
                dialect,
                budget,
            );
            if !cte.is_empty() {
                let _ = writeln!(
                    out,
                    "nested_cte: K_SELECT SELECT_MODIFIER? ( {} )",
                    cte.join(" | ")
                );
            }
            if !sources.is_empty() {
                let _ = writeln!(
                    out,
                    "nested_{depth}scalar_{outer}: K_SELECT SELECT_MODIFIER? ( {} )",
                    scalar.join(" | ")
                );
                let _ = writeln!(
                    out,
                    "nested_{depth}exists_{outer}: K_SELECT SELECT_MODIFIER? ( {} )",
                    exists.join(" | ")
                );
            }
        }
    }
}

/// An inner FROM can choose any concrete mask in the witness set. Left and
/// right subranges recur in many outer frames. Intern just these unions; the
/// caller retains its concrete projection, visible mask, depth and return.
struct SourceChoices<'a> {
    names: BTreeMap<u8, &'a str>,
    unions: BTreeMap<(&'static str, u64), usize>,
}

impl<'a> SourceChoices<'a> {
    fn new(sources: &'a [(u8, String)]) -> Self {
        Self {
            names: sources.iter().map(|(mask, name)| (*mask, name.as_str())).collect(),
            unions: BTreeMap::new(),
        }
    }

    fn emit(&mut self, out: &mut String, frames: &[u8], depth: &'static str) -> String {
        let first = frames[0];
        let last = *frames.last().expect("nonempty nested source witnesses");
        if first == last {
            let name = self.names[&first];
            return if first.count_ones() == 1 { name.into() } else { format!("{depth}{name}") };
        }
        let set = frames.iter().fold(0, |set, mask| set | (1u64 << *mask));
        let key = (depth, set);
        if let Some(id) = self.unions.get(&key) {
            return format!("nq_src_{id}");
        }
        let split_bit = 1 << (first ^ last).ilog2();
        let split = frames.partition_point(|mask| mask & split_bit == 0);
        let left = self.emit(out, &frames[..split], depth);
        let right = self.emit(out, &frames[split..], depth);
        let id = self.unions.len();
        self.unions.insert(key, id);
        let rule = format!("nq_src_{id}");
        let _ = writeln!(out, "{rule}: {left} | {right}");
        rule
    }
}

// The ordinary visibility rules already cover unique bare and qualified
// columns. Add only the bare names that the visible union considers ambiguous
// and the inner FROM resolves. Share a production when several names have the
// same source witnesses, retaining the full visible frame for their predicate.
fn append_shadowed_projections(
    out: &mut String,
    scalar: &mut Vec<String>,
    outer: u8,
    choices: &mut SourceChoices<'_>,
    columns: &[(&str, u8, u8)],
    dialect: SqlDialectKind,
    budget: SubqueryBudget,
) {
    let depth = budget.prefix();
    let mut groups = BTreeMap::<BTreeMap<u8, Vec<u8>>, Vec<&str>>::new();
    for &(name, exact, owners) in columns {
        let mut frames = BTreeMap::new();
        for &inner in choices.names.keys() {
            if inner & exact != 0
                && (inner & owners).count_ones() == 1
                && outer & owners & !inner != 0
            {
                frames
                    .entry(outer | inner)
                    .or_insert_with(Vec::new)
                    .push(inner);
            }
        }
        if !frames.is_empty() {
            groups.entry(frames).or_default().push(name);
        }
    }
    for (i, (frames, names)) in groups.into_iter().enumerate() {
        let term = format!("NESTED_LOCAL_{outer}_{i}");
        if let Some(def) = compile_schema_ident_terminal(names, &term, dialect) {
            if budget == SubqueryBudget::Full {
                let _ = writeln!(out, "{def}");
            }
            let tails: Vec<_> = frames
                .into_iter()
                .map(|(visible, sources)| {
                    format!(
                        "{} nested_{depth}tail_{visible}",
                        choices.emit(out, &sources, depth)
                    )
                })
                .collect();
            scalar.push(format!(
                "{term} col_alias_opt K_FROM ( {} )",
                tails.join(" | ")
            ));
        }
    }
}

#[derive(Clone, Copy)]
enum Columns {
    Visible(u8),
    Catalog,
}

fn emit_values(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    scope: Columns,
    dialect: SqlDialectKind,
    schemas: &[&TableSchema],
) {
    let (mask, suffix) = match scope {
        Columns::Visible(mask) => (mask, mask.to_string()),
        Columns::Catalog => ((1 << relations.len()) - 1, String::from("catalog")),
    };
    let mut numbers = Vec::new();
    let mut texts = Vec::new();
    let mut booleans = Vec::new();
    let mut wildcards = Vec::new();
    let mut owners = BTreeMap::<&str, usize>::new();
    for (_, rel) in relations
        .iter()
        .enumerate()
        .filter(|(i, _)| mask & (1 << i) != 0)
    {
        for key in &rel.col_keys {
            *owners.entry(key.as_str()).or_default() += 1;
        }
    }
    for (index, relation) in relations.iter().enumerate() {
        if mask & (1 << index) == 0 {
            continue;
        }
        let table = &relation.tbl_term_name;
        wildcards.push(format!("{table} \".\" \"*\""));
        let overlaps = matches!(scope, Columns::Visible(_)) && relation
            .col_keys
            .iter()
            .any(|key| owners.get(key.as_str()) != Some(&1));
        let bare = format!("NESTED_BARE_{mask}_{index}");
        let unique = if overlaps {
            compile_schema_ident_terminal(
                schemas[relation.schema_idx]
                    .columns
                    .iter()
                    .filter_map(|col| {
                        let name = col.name.trim();
                        (owners.get(name.to_ascii_lowercase().as_str()) == Some(&1)).then_some(name)
                    }),
                &bare,
                dialect,
            )
        } else {
            None
        };
        if let Some(def) = &unique {
            let _ = writeln!(out, "{def}");
        }
        for (name, alternatives) in [
            (&relation.num_term_name, &mut numbers),
            (&relation.non_num_term_name, &mut texts),
            (&relation.bool_term_name, &mut booleans),
        ] {
            if let Some(column) = name {
                if overlaps {
                    alternatives.push(format!("{table} \".\" {column}"));
                    if unique.is_some() {
                        let term = format!("{bare}_{column}");
                        let _ = writeln!(out, "{term}: {column} & {bare}");
                        alternatives.push(term);
                    }
                } else {
                    alternatives.push(format!("( {table} \".\" )? {column}"));
                }
            }
        }
        if relation.untyped_any {
            if mask.count_ones() == 1 {
                texts.push(format!("( {table} \".\" )? any_name"));
            } else {
                texts.push(format!("{table} \".\" any_name"));
            }
        }
    }
    let mut fields = Vec::new();
    let mut measures = Vec::new();
    let mut conditions = Vec::new();
    let mut scalar_tests = Vec::new();
    for (class, choices, literal) in [
        ("num", numbers, "NUMERIC_LITERAL"),
        ("text", texts, "STRING_LITERAL"),
        ("bool", booleans, "K_TRUE | K_FALSE"),
    ] {
        if choices.is_empty() {
            continue;
        }
        let field = format!("nested_{class}_{suffix}");
        let value = format!("{field}_value");
        let _ = writeln!(
            out,
            "{field}: {}\n{value}: {field} | {literal} | K_NULL",
            choices.join(" | ")
        );
        let cmp = if class == "bool" && dialect == SqlDialectKind::Postgres {
            r#"( "=" | "!=" | "<>" )"#
        } else {
            "cmp_op"
        };
        conditions.push(format!("{field} ( {cmp} {value} | IS_PRED )"));
        if class == "num" {
            scalar_tests.push(format!("NUM_FUNC1_OPEN {field} \")\" {cmp} {value}"));
        }
        if class != "bool" || dialect != SqlDialectKind::Postgres {
            measures.push(field.clone());
        }
        fields.push(field);
    }
    // Empty-column DESCRIBEs accept open column names through the untyped branch.
    if fields.is_empty() {
        fields.push("column_name".into());
    }
    let field = format!("nested_field_{suffix}");

    let _ = writeln!(out, "{field}: {}", fields.join(" | "));
    let _ = write!(
        out,
        "nested_scalar_item_{suffix}: {field} | count_open ( \"*\" | K_DISTINCT? {field} ) \")\""
    );
    if !measures.is_empty() {
        let _ = write!(
            out,
            " | agg_open K_DISTINCT? ( {} ) \")\"",
            measures.join(" | ")
        );
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "nested_exists_item_{suffix}: {field} col_alias_opt | {} | \"*\"",
        wildcards.join(" | ")
    );
    let _ = writeln!(out, "nested_exists_items_{suffix}: \"1\" | nested_exists_item_{suffix} ( \",\" nested_exists_item_{suffix} ){{0,5}}");
    let order_term = format!("nested_order_term_{suffix}");
    let _ = writeln!(out, "{order_term}: {field} SORT_DIR?");
    let _ = writeln!(
        out,
        "nested_order_{suffix}: K_ORDER K_BY {order_term} ( \",\" {order_term} ){{0,4}}"
    );
    let any_allowed = relations.iter().any(|r| r.allowed_single);
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        let mut alternatives = conditions.clone();
        if budget != SubqueryBudget::NoCalls {
            alternatives.extend(scalar_tests.iter().cloned());
        }
        let predicate = format!("nb_{depth}{suffix}");
        alternatives.push(format!("EXISTS_OPEN nested_{depth}exists_{suffix} \")\""));
        alternatives.push(format!("{field} IN_OP nested_{depth}scalar_{suffix} \")\""));
        // A single visible relation has a complete typed expression with this
        // same remaining call budget. Recursing into a SELECT cannot reset it.
        let mut scalar_cmp = None;
        for (index, relation) in relations.iter().enumerate() {
            if mask == 1 << index && (!any_allowed || relation.allowed_single) {
                alternatives.push(format!("s{index}_sc_{depth}cmp_test"));
                scalar_cmp = Some(format!("s{index}_sc_{depth}cmp_expr"));
            }
        }
        let condition = format!("nested_{depth}condition_{suffix}");
        let _ = writeln!(out, "{condition}_test: {}", alternatives.join(" | "));
        let comparison = scalar_cmp.as_ref().map(|_| format!("{condition}_test"));
        let atom = scalar_cmp.map_or_else(|| format!("{condition}_test"), |cmp| format!("{condition}_test | {cmp}"));
        let _ = writeln!(out, "{condition}: {atom}");
        // Distinct speculative frames may read the same WHERE prefix. Keep
        // their typed leaves and their return production in the rule identity.
        super::expr_family::emit_nested_predicate(out, &predicate, &condition, comparison.as_deref());
        let _ = writeln!(out, "nested_{depth}tail_{suffix}: ( K_WHERE {predicate} )? nested_order_{suffix}? subq_limit_opt");
    }
}
