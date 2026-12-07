//! Programmatic ANSI SQL Lark assembler with per-table scoped `UPDATE`, arity- & type-matched
//! `INSERT` (supporting wide `> 32`-column tables via linear `insert_val_chain_*` rules, Kleene-`*`
//! `VALUES` lists, dialect-invariant `ColumnGenerationPolicy` PK/generated-column enforcement,
//! and Postgres `Boolean` typing), and `DELETE` rules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::{GrammarCartridgeSpec, Mode};

use crate::schema::{ColumnSchema, TableSchema};

use super::keywords_and_idents::{
    cast_type_rule_for_dialect, compile_non_reserved_identifier_terminal,
    compile_schema_ident_terminal, PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR,
};
use super::numeric_exprs::{
    classify_typed_column_partition, column_homonym_key, emit_typed_expr_rules,
    is_postgres_strict_boolean, partition_columns_by_homonym,
};
use super::select_scoping::{
    emit_bounded_predicate, emit_expr_family, emit_select_scoping_rules, EpochReadScope,
    ScopedColumnTyping,
};
use crate::backend::SqlDialectKind;
use crate::TableName;

const MAX_POSITIONAL_INSERT_ARITY: usize = 80;
const MAX_EXACT_EXPLICIT_INSERT_ARITY: usize = 80;
const MAX_TRACKED_REQUIRED_PK_BITS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionalSlotKind {
    NumericNonStr,
    PostgresBool,
    GeneralExpr,
    DefaultOnly,
}

impl PositionalSlotKind {
    const fn lark_nonterminal(self) -> &'static str {
        match self {
            Self::NumericNonStr => "insert_num_slot",
            Self::PostgresBool => "insert_bool_slot",
            Self::GeneralExpr => "insert_any_slot",
            Self::DefaultOnly => "K_DEFAULT",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct TableColTermPartition {
    num_term: Option<(String, String)>,
    non_num_term: Option<(String, String)>,
    text_term: Option<(String, String)>,
    bool_term: Option<(String, String)>,
}

impl TableColTermPartition {
    fn is_empty(&self) -> bool {
        self.num_term.is_none()
            && self.non_num_term.is_none()
            && self.text_term.is_none()
            && self.bool_term.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TableUpdateSpec {
    UntypedAny,
    Sealed,
    TypedUpdatable(TableColTermPartition),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RequiredPkInsertTerms {
    /// Distinct bitmask slots (`1..=MAX_TRACKED_REQUIRED_PK_BITS`): `(term_name, term_def)`.
    pk_bit_terms: Vec<(String, String)>,
    /// Non-required columns (`None` when every insertable column on the table is a required PK column).
    other_term: Option<(String, String)>,
    /// `true` when each bit in `pk_bit_terms` corresponds to a single required PK column
    /// (so repeating that bit's column is forbidden after the bit is set).
    exact_one_col_per_bit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TableInsertSpec {
    UntypedAny,
    Sealed,
    Typed {
        explicit_cols: Option<(String, String, usize)>,
        positional_slots: Option<Vec<PositionalSlotKind>>,
        required_pk: Option<RequiredPkInsertTerms>,
    },
}

impl TableInsertSpec {
    fn accepts_select(&self) -> bool {
        match self {
            Self::Sealed => false,
            Self::UntypedAny => true,
            Self::Typed { explicit_cols, positional_slots, .. } => {
                explicit_cols.is_some()
                    || positional_slots.as_deref().is_some_and(|slots| {
                        !slots.contains(&PositionalSlotKind::DefaultOnly)
                    })
            }
        }
    }
}

struct CompiledTableDmlSpec {
    tbl_term_name: String,
    tbl_term_def: String,
    expr_cols: TableColTermPartition,
    has_known_columns: bool,
    update_spec: TableUpdateSpec,
    insert_spec: TableInsertSpec,
}

pub(super) fn deduplicated_schemas_for_dialect<'a>(
    schemas: &'a [TableSchema],
    dialect: SqlDialectKind,
) -> Vec<&'a TableSchema> {
    let mut index_by_key: BTreeMap<TableName, usize> = BTreeMap::new();
    let mut out: Vec<&'a TableSchema> = Vec::with_capacity(schemas.len());
    for sc in schemas {
        let trimmed = sc.table_name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = TableName::for_dialect(trimmed, dialect);
        if let Some(&existing_idx) = index_by_key.get(&key) {
            if out[existing_idx].columns.is_empty() && !sc.columns.is_empty() {
                out[existing_idx] = sc;
            }
        } else {
            index_by_key.insert(key, out.len());
            out.push(sc);
        }
    }
    out
}

fn compile_col_term_partition(
    prefix: &str,
    cols: &[&ColumnSchema],
    dialect: SqlDialectKind,
) -> TableColTermPartition {
    if cols.is_empty() {
        return TableColTermPartition::default();
    }
    let col_sets = partition_columns_by_homonym(cols.iter().copied(), dialect);
    let non_num_names = col_sets
        .strictly_non_numeric
        .into_iter()
        .chain(col_sets.homonym_mixed);
    let num_term_name = format!("{prefix}_NUM_COL_IDENT");
    let non_num_term_name = format!("{prefix}_NON_NUM_COL_IDENT");
    let text_term_name = format!("{prefix}_STR_COL_IDENT");
    let bool_term_name = format!("{prefix}_BOOL_COL_IDENT");
    let num_term =
        compile_schema_ident_terminal(col_sets.strictly_numeric, &num_term_name, dialect)
            .map(|def| (num_term_name, def));
    let non_num_term = compile_schema_ident_terminal(non_num_names, &non_num_term_name, dialect)
        .map(|def| (non_num_term_name, def));
    let text_term = compile_schema_ident_terminal(col_sets.strictly_text, &text_term_name, dialect)
        .map(|def| (text_term_name, def));
    let bool_term =
        compile_schema_ident_terminal(col_sets.strictly_boolean, &bool_term_name, dialect)
            .map(|def| (bool_term_name, def));
    TableColTermPartition {
        num_term,
        non_num_term,
        text_term,
        bool_term,
    }
}

/// Compile dialect-invariant bitmask terminals for all PK columns satisfying
/// `c.generation.requires_explicit_pk_insert()` (`ColumnGenerationPolicy::None`).
fn compile_required_pk_terms(
    table_idx: usize,
    insertable_cols: &[&ColumnSchema],
    dialect: SqlDialectKind,
) -> Option<RequiredPkInsertTerms> {
    let mut seen_pk_keys = BTreeSet::new();
    let mut req_pk_cols = Vec::new();
    for col in insertable_cols {
        if col.requires_explicit_insert_key() {
            let key = column_homonym_key(col.name.trim(), dialect);
            if seen_pk_keys.insert(key) {
                req_pk_cols.push(*col);
            }
        }
    }
    if req_pk_cols.is_empty() {
        return None;
    }

    let req_keys_vec: Vec<String> = req_pk_cols
        .iter()
        .map(|c| column_homonym_key(c.name.trim(), dialect))
        .collect();
    let req_key_set: BTreeSet<&str> = req_keys_vec.iter().map(String::as_str).collect();
    let exact_one_col_per_bit = req_keys_vec.len() <= MAX_TRACKED_REQUIRED_PK_BITS;
    let bit_count = req_keys_vec.len().min(MAX_TRACKED_REQUIRED_PK_BITS);

    let mut names_by_bit: Vec<Vec<&str>> = vec![Vec::new(); bit_count];
    let mut other_names: Vec<&str> = Vec::new();
    for col in insertable_cols {
        let trimmed = col.name.trim();
        let key = column_homonym_key(trimmed, dialect);
        if req_key_set.contains(key.as_str()) {
            let pos = req_keys_vec
                .iter()
                .position(|rk| rk == &key)
                .unwrap_or(0)
                .min(bit_count - 1);
            names_by_bit[pos].push(trimmed);
        } else {
            other_names.push(trimmed);
        }
    }

    let mut pk_bit_terms = Vec::with_capacity(bit_count);
    for (b, names) in names_by_bit.into_iter().enumerate() {
        let tname = format!("SCHEMA_T{table_idx}_REQ_PK_{b}_COL_IDENT");
        let tdef = compile_schema_ident_terminal(names, &tname, dialect)?;
        pk_bit_terms.push((tname, tdef));
    }
    let other_term_name = format!("SCHEMA_T{table_idx}_OTHER_COL_IDENT");
    let other_term = compile_schema_ident_terminal(other_names, &other_term_name, dialect)
        .map(|def| (other_term_name, def));

    Some(RequiredPkInsertTerms {
        pk_bit_terms,
        other_term,
        exact_one_col_per_bit,
    })
}

fn is_simple_lowercase_ascii_sql_ident(ident: &str) -> bool {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn compile_unprobed_write_table_terminal(
    dedup: &[&TableSchema],
    excluded_write_targets: &[TableName],
    dialect: SqlDialectKind,
) -> String {
    let excluded_names = dedup
        .iter()
        .map(|sc| sc.table_name.as_str())
        .chain(excluded_write_targets.iter().map(TableName::as_str));
    let Some(excl_def) = compile_schema_ident_terminal(
        excluded_names.clone(),
        "EXCLUDED_WRITE_TBL_IDENT",
        dialect,
    ) else {
        return "UNPROBED_WRITE_TBL_IDENT: IDENTIFIER | QUOTED_IDENT".to_string();
    };
    let mut rule = format!(
        "{excl_def}\nUNPROBED_WRITE_TBL_IDENT: (IDENTIFIER | QUOTED_IDENT) & ~EXCLUDED_WRITE_TBL_IDENT"
    );
    if dialect == SqlDialectKind::Postgres {
        let pg_folded: BTreeSet<&str> = excluded_names
            .filter(|name| is_simple_lowercase_ascii_sql_ident(name))
            .collect();
        if !pg_folded.is_empty() {
            let joined = pg_folded.into_iter().collect::<Vec<_>>().join("|");
            let _ = write!(rule, " & ~/(?i-u:{joined})/");
        }
    }
    rule
}

fn compile_table_dml_specs(
    dedup: &[&TableSchema],
    dialect: SqlDialectKind,
    excluded_write_targets: &[TableName],
    allow_open_relations: bool,
) -> Vec<CompiledTableDmlSpec> {
    let mut specs = Vec::with_capacity(dedup.len() + 1);
    for (idx, sc) in dedup
        .iter()
        .copied()
        .filter(|sc| sc.relation_kind == crate::schema::RelationKind::BaseTable
            && !excluded_write_targets.contains(&TableName::for_dialect(&sc.table_name, dialect)))
        .enumerate()
    {
        let tbl_term_name = format!("SCHEMA_TBL_{idx}_IDENT");
        let Some(tbl_term_def) = compile_schema_ident_terminal(
            std::iter::once(sc.table_name.as_str()),
            &tbl_term_name,
            dialect,
        ) else {
            continue;
        };
        let valid_cols: Vec<&ColumnSchema> = sc
            .columns
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .collect();
        let has_known_columns = !valid_cols.is_empty();
        let expr_cols =
            compile_col_term_partition(&format!("SCHEMA_T{idx}_EXPR"), &valid_cols, dialect);

        let update_spec = if !has_known_columns {
            TableUpdateSpec::UntypedAny
        } else {
            let updatable_cols: Vec<&ColumnSchema> = valid_cols
                .iter()
                .copied()
                .filter(|c| c.generation.allows_update_assignment())
                .collect();
            let part =
                compile_col_term_partition(&format!("SCHEMA_T{idx}"), &updatable_cols, dialect);
            if part.is_empty() {
                TableUpdateSpec::Sealed
            } else {
                TableUpdateSpec::TypedUpdatable(part)
            }
        };

        let insert_spec = if !has_known_columns {
            TableInsertSpec::UntypedAny
        } else {
            let allow_positional = dialect != SqlDialectKind::Sqlite || !valid_cols
                .iter()
                .any(|c| c.generation.forbids_positional_insert_values());
            let positional_slots = allow_positional.then(|| {
                valid_cols
                    .iter()
                    .map(|c| {
                        if c.generation.forbids_positional_insert_values() {
                            PositionalSlotKind::DefaultOnly
                        } else if c.col_type.is_numeric() {
                            PositionalSlotKind::NumericNonStr
                        } else if is_postgres_strict_boolean(c.col_type, dialect) {
                            PositionalSlotKind::PostgresBool
                        } else {
                            PositionalSlotKind::GeneralExpr
                        }
                    })
                    .collect::<Vec<_>>()
            });
            let insertable_cols: Vec<&ColumnSchema> = valid_cols
                .iter()
                .copied()
                .filter(|c| c.generation.allows_explicit_insert_value())
                .collect();
            let col_term_name = format!("SCHEMA_T{idx}_COL_IDENT");
            let explicit_cols = compile_schema_ident_terminal(
                insertable_cols.iter().map(|c| c.name.as_str()),
                &col_term_name,
                dialect,
            )
            .map(|def| (col_term_name, def, insertable_cols.len()));
            let required_pk = compile_required_pk_terms(idx, &insertable_cols, dialect);
            if explicit_cols.is_none() && positional_slots.is_none() {
                TableInsertSpec::Sealed
            } else {
                TableInsertSpec::Typed {
                    explicit_cols,
                    positional_slots,
                    required_pk,
                }
            }
        };

        specs.push(CompiledTableDmlSpec {
            tbl_term_name,
            tbl_term_def,
            expr_cols,
            has_known_columns,
            update_spec,
            insert_spec,
        });
    }
    if allow_open_relations {
        specs.push(CompiledTableDmlSpec {
            tbl_term_name: "UNPROBED_WRITE_TBL_IDENT".to_string(),
            tbl_term_def: compile_unprobed_write_table_terminal(
                dedup,
                excluded_write_targets,
                dialect,
            ),
            expr_cols: TableColTermPartition::default(),
            has_known_columns: false,
            update_spec: TableUpdateSpec::UntypedAny,
            insert_spec: TableInsertSpec::UntypedAny,
        });
    }
    specs
}

fn emit_required_pk_insert_dfa(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    i: usize,
    col_count: usize,
    param: &str,
    col_term_name: &str,
    req_pk: &RequiredPkInsertTerms,
) -> bool {
    for (_, def) in &req_pk.pk_bit_terms {
        terminal_defs.push(def.clone());
    }
    if let Some((_, ref def)) = req_pk.other_term {
        terminal_defs.push(def.clone());
    }
    let exact_cap = col_count.min(MAX_EXACT_EXPLICIT_INSERT_ARITY);
    let k_bits = req_pk.pk_bit_terms.len();
    let all_mask: usize = (1usize << k_bits) - 1;
    let has_overflow = col_count > exact_cap;
    let has_extra_cols_beyond_bits = req_pk.other_term.is_some() || !req_pk.exact_one_col_per_bit;
    let filler_term_after_set: Option<&str> = if req_pk.exact_one_col_per_bit {
        req_pk.other_term.as_ref().map(|(n, _)| n.as_str())
    } else {
        Some(col_term_name)
    };

    let mask_reachable_at = |n: usize, mask: usize| -> bool {
        let ones = mask.count_ones() as usize;
        let rem = k_bits - ones;
        if ones > n - 1 {
            return false;
        }
        if !has_extra_cols_beyond_bits && ones != n - 1 {
            return false;
        }
        rem <= col_count.saturating_sub(n - 1)
    };
    let can_advance_to = |next_n: usize, next_mask: usize| -> bool {
        next_n <= col_count && mask_reachable_at(next_n, next_mask)
    };

    for n in 1..=exact_cap {
        let next_n = n + 1;
        for mask in 0..=all_mask {
            if !mask_reachable_at(n, mask) {
                continue;
            }
            let lhs = if n == 1 && mask == 0 {
                format!("insert_open_1_t{i}{param}")
            } else {
                format!("insert_open_m{mask}_{n}_t{i}{param}")
            };
            let mut branches = Vec::with_capacity(k_bits + 1);

            for (bit, (pk_term, _)) in req_pk.pk_bit_terms.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    continue;
                }
                let next_mask = mask | (1 << bit);
                let can_close = next_mask == all_mask;
                let can_cont = can_advance_to(next_n, next_mask);
                let next_nt = if n < exact_cap {
                    format!("insert_open_m{next_mask}_{next_n}_t{i}{param}")
                } else {
                    format!("insert_open_ov_m{next_mask}_t{i}{param}")
                };
                match (can_close, can_cont) {
                    (true, true) => branches.push(format!(
                        "{pk_term} ( \")\" insert_after_cols_{n}{param} | \",\" {next_nt} )"
                    )),
                    (true, false) => {
                        branches.push(format!("{pk_term} \")\" insert_after_cols_{n}{param}"))
                    }
                    (false, true) => branches.push(format!("{pk_term} \",\" {next_nt}")),
                    (false, false) => {}
                }
            }

            let filler_opt = if mask == all_mask {
                filler_term_after_set
            } else {
                req_pk
                    .other_term
                    .as_ref()
                    .map(|(n, _)| n.as_str())
                    .or((!req_pk.exact_one_col_per_bit).then_some(col_term_name))
            };
            if let Some(ft) = filler_opt {
                let can_close = mask == all_mask;
                let can_cont = can_advance_to(next_n, mask);
                let next_nt = if n < exact_cap {
                    format!("insert_open_m{mask}_{next_n}_t{i}{param}")
                } else {
                    format!("insert_open_ov_m{mask}_t{i}{param}")
                };
                match (can_close, can_cont) {
                    (true, true) => branches.push(format!(
                        "{ft} ( \")\" insert_after_cols_{n}{param} | \",\" {next_nt} )"
                    )),
                    (true, false) => branches.push(format!("{ft} \")\" insert_after_cols_{n}{param}")),
                    (false, true) => branches.push(format!("{ft} \",\" {next_nt}")),
                    (false, false) => {}
                }
            }

            if !branches.is_empty() {
                let _ = writeln!(out, "{lhs}\t: {}", branches.join(" | "));
            }
        }
    }

    if has_overflow {
        for mask in 0..=all_mask {
            if !can_advance_to(exact_cap + 1, mask) {
                continue;
            }
            let lhs = format!("insert_open_ov_m{mask}_t{i}{param}");
            let mut branches = Vec::with_capacity(k_bits + 1);
            for (bit, (pk_term, _)) in req_pk.pk_bit_terms.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    continue;
                }
                let next_mask = mask | (1 << bit);
                let next_nt = format!("insert_open_ov_m{next_mask}_t{i}{param}");
                if next_mask == all_mask {
                    if filler_term_after_set.is_some() {
                        branches.push(format!(
                            "{pk_term} ( \")\" insert_after_cols_overflow{param} | \",\" {next_nt} )"
                        ));
                    } else {
                        branches.push(format!("{pk_term} \")\" insert_after_cols_overflow{param}"));
                    }
                } else {
                    branches.push(format!("{pk_term} \",\" {next_nt}"));
                }
            }
            let filler_opt = if mask == all_mask {
                filler_term_after_set
            } else {
                req_pk
                    .other_term
                    .as_ref()
                    .map(|(n, _)| n.as_str())
                    .or((!req_pk.exact_one_col_per_bit).then_some(col_term_name))
            };
            if let Some(ft) = filler_opt {
                let self_nt = format!("insert_open_ov_m{mask}_t{i}{param}");
                if mask == all_mask {
                    branches.push(format!(
                        "{ft} ( \")\" insert_after_cols_overflow{param} | \",\" {self_nt} )"
                    ));
                } else {
                    branches.push(format!("{ft} \",\" {self_nt}"));
                }
            }
            if !branches.is_empty() {
                let _ = writeln!(out, "{lhs}\t: {}", branches.join(" | "));
            }
        }
    }
    has_overflow
}

fn rewrite_start_rule_for_sealed_dml(
    start_rule: &str,
    has_update: bool,
    has_insert: bool,
) -> String {
    if has_update && has_insert {
        return start_rule.to_string();
    }
    let mut allowed = Vec::with_capacity(3);
    if has_update {
        allowed.push("update_stmt");
    }
    if has_insert {
        allowed.push("insert_stmt");
    }
    allowed.push("delete_stmt");
    start_rule.replace(
        "(update_stmt | insert_stmt | delete_stmt)",
        &format!("({})", allowed.join(" | ")),
    )
}

fn emit_per_table_write_dml_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dml_specs: &[CompiledTableDmlSpec],
    dialect: SqlDialectKind,
    analytical: bool,
    has_schemas: bool,
    has_catalog_columns: bool,
    allow_open_relations: bool,
) {
    let default = if dialect == SqlDialectKind::Sqlite { "" } else { " | K_DEFAULT" };
    let numeric = if dialect == SqlDialectKind::Postgres {
        out.push_str(r#"insert_pg_num_leaf: NUMERIC_LITERAL | K_NULL | insert_func_call | CAST_OPEN insert_arg1 K_AS PG_INSERT_NUM_CAST ")"
insert_pg_num_inside: insert_pg_num_leaf | "(" ADD_OP? insert_pg_num_leaf ( ARITH_OP insert_pg_num_leaf )* ")"
insert_pg_num_atom: insert_pg_num_leaf | "(" ADD_OP? insert_pg_num_inside ( ARITH_OP insert_pg_num_inside )* ")"
insert_pg_num_val: ADD_OP? insert_pg_num_atom ( ARITH_OP insert_pg_num_atom )*
"#);
        "insert_pg_num_val"
    } else {
        "insert_num_val"
    };
    let _ = writeln!(out, "insert_num_slot: {numeric}{default}\ninsert_bool_slot: insert_pg_bool_val{default}\ninsert_any_slot: insert_any_val{default}");
    let updatable_indices: Vec<usize> = dml_specs
        .iter()
        .enumerate()
        .filter(|(_, s)| !matches!(s.update_spec, TableUpdateSpec::Sealed))
        .map(|(i, _)| i)
        .collect();
    let insertable_indices: Vec<usize> = dml_specs
        .iter()
        .enumerate()
        .filter(|(_, s)| !matches!(s.insert_spec, TableInsertSpec::Sealed))
        .map(|(i, _)| i)
        .collect();

    // Only INSERT ... SELECT reads the bit that distinguishes a WITH-bound
    // source from a standalone source. VALUES-only targets have no parameter.
    let insert_arg = |i: usize, arg: &'static str| {
        if analytical && dml_specs[i].insert_spec.accepts_select() {
            arg
        } else {
            ""
        }
    };
    let param = if analytical { "::_" } else { "" };
    if !updatable_indices.is_empty() {
        let rhs = updatable_indices
            .iter()
            .map(|i| format!("update_t{i}"))
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "update_stmt\t: {rhs}");
    }
    if !insertable_indices.is_empty() {
        let rhs = insertable_indices
            .iter()
            .map(|&i| format!("insert_t{i}{}", insert_arg(i, "::0")))
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "insert_stmt\t: {rhs}");
    }
    let delete_rhs = (0..dml_specs.len())
        .map(|i| format!("delete_t{i}"))
        .collect::<Vec<_>>()
        .join(" | ");
    let _ = writeln!(out, "delete_stmt\t: {delete_rhs}");

    let (mut max_exact_arity, mut has_arity_overflow) = (0usize, false);

    if dml_specs
        .iter()
        .any(|s| matches!(s.insert_spec, TableInsertSpec::UntypedAny))
    {
        out.push_str("untyped_val_tuple: insert_any_slot ( \",\" insert_any_slot )* \")\"\n");
    }
    let target_alias = match (analytical, dialect) {
        (false, _) => "",
        (true, SqlDialectKind::Sqlite) => " (K_AS IDENTIFIER)?",
        (true, SqlDialectKind::Postgres | SqlDialectKind::MySql) => " anal_alias?",
    };
    let select_source = if analytical {
        " | insert_select::_"
    } else {
        ""
    };
    if analytical {
        // An INSERT source can declare its own CTE only when the write has no leading WITH.
        if has_schemas && allow_open_relations {
            out.push_str(concat!(
                "insert_select::_: ( select_single_ordered | analytical_without_with | op_dml_select ) %if bit_clear(0)",
                " | ( anal_with_query | op_non_cte_with_query ) %if bit_set(0)",
                " | WITH_HEAD ( anal_first_cte ( anal_with_query | op_non_cte_with_query ) | op_first_cte op_any_with_query ) %if bit_clear(0)\n",
            ));
        } else {
            out.push_str(concat!(
                "insert_select::_: ( select_single_ordered | analytical_without_with ) %if bit_clear(0)",
                " | anal_with_query %if bit_set(0)",
                " | WITH_HEAD anal_first_cte anal_with_query %if bit_clear(0)\n",
            ));
        }
        let mut cte_targets: Vec<_> = updatable_indices
            .iter()
            .map(|i| format!("cte_update_t{i}"))
            .collect();
        if dialect != SqlDialectKind::MySql {
            cte_targets.extend(
                insertable_indices.iter().map(|&i| format!("insert_t{i}{}", insert_arg(i, "::1"))),
            );
        }
        cte_targets.extend((0..dml_specs.len()).map(|i| format!("cte_delete_t{i}")));
        let first_cte = if has_schemas && allow_open_relations {
            "( anal_first_cte | op_first_cte )"
        } else {
            "anal_first_cte"
        };
        let _ = writeln!(
            out,
            "cte_write_stmt: WITH_HEAD {first_cte} ( {} )",
            cte_targets.join(" | ")
        );
    }
    for (i, spec) in dml_specs.iter().enumerate() {
        terminal_defs.push(spec.tbl_term_def.clone());
        let tbl = &spec.tbl_term_name;
        let wp = format!("w{i}_");
        let qualifier = if analytical {
            "qualifier_dot?".to_string()
        } else {
            format!("( {tbl} QUALIFIER_DOT )?")
        };

        let dml_typing = if !spec.has_known_columns || spec.expr_cols.is_empty() {
            let any_col = format!("{qualifier} any_name");
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(any_col.clone()),
                text_col_ref_rhs: Some(any_col),
                bool_col_ref_rhs: None,
            }
        } else {
            if let Some((_, ref def)) = spec.expr_cols.num_term {
                terminal_defs.push(def.clone());
            }
            if let Some((_, ref def)) = spec.expr_cols.non_num_term {
                terminal_defs.push(def.clone());
            }
            if let Some((_, ref def)) = spec.expr_cols.text_term {
                terminal_defs.push(def.clone());
            }
            if let Some((_, ref def)) = spec.expr_cols.bool_term {
                terminal_defs.push(def.clone());
            }
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: spec
                    .expr_cols
                    .num_term
                    .as_ref()
                    .map(|(n, _)| format!("{qualifier} {n}")),
                non_num_col_ref_rhs: spec
                    .expr_cols
                    .non_num_term
                    .as_ref()
                    .map(|(nn, _)| format!("{qualifier} {nn}")),
                text_col_ref_rhs: spec
                    .expr_cols
                    .text_term
                    .as_ref()
                    .map(|(tx, _)| format!("{qualifier} {tx}")),
                bool_col_ref_rhs: spec
                    .expr_cols
                    .bool_term
                    .as_ref()
                    .map(|(b, _)| format!("{qualifier} {b}")),
            }
        };
        emit_expr_family(
            out,
            &wp,
            &dml_typing,
            false,
            false,
            analytical && has_catalog_columns,
        );

        if analytical {
            // A CTE reference may supply derived names only inside its enclosing WITH.
            let bool_column = if dml_typing.bool_col_ref_rhs.is_some() {
                format!(" | {wp}bool_col_ref")
            } else {
                String::new()
            };
            let _ = writeln!(out, r#"{wp}cte_atom: {wp}cmp_expr | {wp}cte_test
{wp}cte_operand: {wp}add_expr{bool_column}
{wp}cte_test: EXISTS_OPEN anal_body_stmt ")" | {wp}cte_operand IN_OP anal_body_stmt ")" | {wp}cte_operand cmp_op "(" anal_body_stmt ")""#);
            emit_bounded_predicate(out, &format!("{wp}cte_pred"), &format!("{wp}cte_atom"), &format!("{wp}cmp_test | {wp}cte_test"));
            let _ = writeln!(
                out,
                "cte_delete_t{i}: K_DELETE K_FROM {tbl}{target_alias} K_WHERE {wp}cte_pred"
            );
            if !matches!(spec.update_spec, TableUpdateSpec::Sealed) {
                let _ = writeln!(out, "cte_update_t{i}: K_UPDATE {tbl}{target_alias} K_SET assign_t{i} assign_tail_1_t{i} K_WHERE {wp}cte_pred");
            }
        }
        match &spec.update_spec {
            TableUpdateSpec::Sealed => {}
            TableUpdateSpec::UntypedAny => {
                let _ = writeln!(
                    out,
                    concat!(
                        "assign_tail_3_t{i}\t: ( \",\" assign_t{i} )?\n",
                        "assign_tail_2_t{i}\t: ( \",\" assign_t{i} assign_tail_3_t{i} )?\n",
                        "assign_tail_1_t{i}\t: ( \",\" assign_t{i} assign_tail_2_t{i} )?\n",
                        "update_t{i}\t: K_UPDATE {tbl}{target_alias} K_SET assign_t{i} assign_tail_1_t{i} K_WHERE {wp}expr\n",
                        "assign_t{i}\t: any_name \"=\" {wp}expr"
                    ),
                    i = i,
                    tbl = tbl,
                    wp = wp,
                    target_alias = target_alias,
                );
            }
            TableUpdateSpec::TypedUpdatable(part) => {
                let _ = writeln!(
                    out,
                    concat!(
                        "assign_tail_3_t{i}\t: ( \",\" assign_t{i} )?\n",
                        "assign_tail_2_t{i}\t: ( \",\" assign_t{i} assign_tail_3_t{i} )?\n",
                        "assign_tail_1_t{i}\t: ( \",\" assign_t{i} assign_tail_2_t{i} )?\n",
                        "update_t{i}\t: K_UPDATE {tbl}{target_alias} K_SET assign_t{i} assign_tail_1_t{i} K_WHERE {wp}expr"
                    ),
                    i = i,
                    tbl = tbl,
                    wp = wp,
                    target_alias = target_alias,
                );
                let mut assign_branches = Vec::with_capacity(3);
                if let Some((ref num_term_name, ref num_term_def)) = part.num_term {
                    assign_branches.push(format!("{num_term_name} \"=\" {wp}non_str_expr"));
                    terminal_defs.push(num_term_def.clone());
                }
                if let Some((ref non_num_term_name, ref non_num_term_def)) = part.non_num_term {
                    assign_branches.push(format!("{non_num_term_name} \"=\" {wp}expr"));
                    terminal_defs.push(non_num_term_def.clone());
                }
                if let Some((ref bool_term_name, ref bool_term_def)) = part.bool_term {
                    let _ = writeln!(
                        out,
                        "{wp}bool_assign_expr: K_NOT? ( {wp}bool_assign_atom | \"(\" K_NOT? {wp}bool_assign_atom \")\" )\n{wp}bool_assign_atom: K_TRUE | K_FALSE | K_NULL | {wp}bool_cmp_expr | CAST_OPEN {wp}arg1_value K_AS \"BOOLEAN\"i \")\" | coalesce_open {wp}arg1_bool ( \",\" {wp}arg1_bool )+ \")\""
                    );
                    assign_branches.push(format!("{bool_term_name} \"=\" {wp}bool_assign_expr"));
                    terminal_defs.push(bool_term_def.clone());
                }
                let _ = writeln!(out, "assign_t{i}\t: {}", assign_branches.join(" | "));
            }
        }

        match &spec.insert_spec {
            TableInsertSpec::Sealed => {}
            TableInsertSpec::UntypedAny => {
                let _ = writeln!(
                    out,
                    "insert_t{i}{param}\t: K_INSERT K_INTO {tbl} ( \"(\" any_name ( \",\" any_name )* \")\" )? ( K_VALUES untyped_val_tuple ( \",\" \"(\" untyped_val_tuple )*{select_source} )"
                );
            }
            TableInsertSpec::Typed {
                explicit_cols,
                positional_slots,
                required_pk,
            } => {
                let mut tail_branches = Vec::with_capacity(2);
                if let Some(slots) = positional_slots {
                    if analytical && !slots.contains(&PositionalSlotKind::DefaultOnly) {
                        tail_branches.push("insert_select::_".to_string());
                    }
                    let pos_count = slots.len();
                    if pos_count <= MAX_POSITIONAL_INSERT_ARITY {
                        let full_slots: Vec<&str> =
                            slots.iter().map(|s| s.lark_nonterminal()).collect();
                        let _ = writeln!(
                            out,
                            "tuple_full_t{i}\t: {} \")\"",
                            full_slots.join(" \",\" ")
                        );
                        tail_branches.push(format!(
                            "K_VALUES tuple_full_t{i} ( \",\" \"(\" tuple_full_t{i} )*"
                        ));
                    } else {
                        let prefix_slots: Vec<&str> = slots[..MAX_POSITIONAL_INSERT_ARITY]
                            .iter()
                            .map(|s| s.lark_nonterminal())
                            .collect();
                        let _ = writeln!(
                            out,
                            "tuple_full_t{i}\t: {} ( \",\" insert_any_slot )+ \")\"",
                            prefix_slots.join(" \",\" ")
                        );
                        tail_branches.push(format!(
                            "K_VALUES tuple_full_t{i} ( \",\" \"(\" tuple_full_t{i} )*"
                        ));
                    }
                }
                if let Some((col_term_name, col_term_def, col_count)) = explicit_cols {
                    terminal_defs.push(col_term_def.clone());
                    tail_branches.push(format!("\"(\" insert_open_1_t{i}{param}"));

                    let exact_cap = (*col_count).min(MAX_EXACT_EXPLICIT_INSERT_ARITY);
                    max_exact_arity = max_exact_arity.max(exact_cap);

                    if let Some(req_pk) = required_pk {
                        if emit_required_pk_insert_dfa(
                            out,
                            terminal_defs,
                            i,
                            *col_count,
                            param,
                            col_term_name,
                            req_pk,
                        ) {
                            has_arity_overflow = true;
                        }
                    } else {
                        for n in 1..exact_cap {
                            let next = n + 1;
                            let _ = writeln!(
                                out,
                                "insert_open_{n}_t{i}{param}\t: {col_term_name} ( \")\" insert_after_cols_{n}{param} | \",\" insert_open_{next}_t{i}{param} )"
                            );
                        }
                        if *col_count > MAX_EXACT_EXPLICIT_INSERT_ARITY {
                            has_arity_overflow = true;
                            let _ = writeln!(
                                out,
                                concat!(
                                    "insert_open_{cap}_t{i}{param}\t: {col} ( \")\" insert_after_cols_{cap}{param} | \",\" insert_open_ov_t{i}{param} )\n",
                                    "insert_open_ov_t{i}{param}\t: {col} ( \",\" insert_open_ov_t{i}{param} | \")\" insert_after_cols_overflow{param} )"
                                ),
                                cap = exact_cap,
                                param = param,
                                i = i,
                                col = col_term_name,
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "insert_open_{exact_cap}_t{i}{param}\t: {col_term_name} \")\" insert_after_cols_{exact_cap}{param}"
                            );
                        }
                    }
                }
                let param = insert_arg(i, param);
                let _ = writeln!(
                    out,
                    "insert_t{i}{param}\t: K_INSERT K_INTO {tbl} insert_tail_t{i}{param}"
                );
                let _ = writeln!(out, "insert_tail_t{i}{param}\t: {}", tail_branches.join(" | "));
            }
        }
        let _ = writeln!(
            out,
            "delete_t{i}\t: K_DELETE K_FROM {tbl}{target_alias} K_WHERE {wp}expr"
        );
    }

    if max_exact_arity >= 1 {
        let _ = writeln!(out, "insert_val_chain_1\t: insert_any_slot \")\"");
        for n in 2..=max_exact_arity {
            let prev = n - 1;
            let _ = writeln!(
                out,
                "insert_val_chain_{n}\t: insert_any_slot \",\" insert_val_chain_{prev}"
            );
        }
        for n in 1..=max_exact_arity {
            let _ = writeln!(
                out,
                concat!(
                    "insert_tuple_{n}\t: insert_val_chain_{n}\n",
                    "insert_after_cols_{n}{param}\t: K_VALUES insert_tuple_{n} ( \",\" \"(\" insert_tuple_{n} )*{select_source}"
                ),
                n = n, param = param, select_source = select_source,
            );
        }
    }
    if has_arity_overflow {
        let _ = writeln!(
            out,
            concat!(
                "insert_val_overflow_plus\t: insert_any_slot \",\" ( insert_val_chain_{cap} | insert_val_overflow_plus )\n",
                "insert_tuple_overflow\t: insert_val_overflow_plus\n",
                "insert_after_cols_overflow{param}\t: K_VALUES insert_tuple_overflow ( \",\" \"(\" insert_tuple_overflow )*{select_source}"
            ),
            cap = MAX_EXACT_EXPLICIT_INSERT_ARITY, param = param, select_source = select_source,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::grammar_trie) fn assemble_specialized_portable_lark(
    schemas: &[TableSchema],
    start_rule: &str,
    mode: Mode,
    dialect: SqlDialectKind,
    epoch_scope: &EpochReadScope,
    excluded_write_targets: &[TableName],
    tier: super::ReadGrammarTier,
    allow_open_relations: bool,
) -> GrammarCartridgeSpec {
    let dedup = deduplicated_schemas_for_dialect(schemas, dialect);
    let table_term_def = compile_schema_ident_terminal(
        schemas.iter().map(|sc| sc.table_name.as_str()),
        "SCHEMA_TABLE_IDENT",
        dialect,
    );

    if matches!(mode, Mode::Probe) {
        let ident_defs = compile_non_reserved_identifier_terminal(dialect);
        if let Some(table_term_def) = table_term_def {
            let open_qual_def = super::keywords_and_idents::open_qualifier_terminal(&dedup, dialect);
            return GrammarCartridgeSpec::lark(format!(
                "{start_rule}\ntable_name\t: SCHEMA_TABLE_IDENT | OPEN_QUALIFIER_IDENT\n{table_term_def}\n{open_qual_def}\n{ident_defs}%llguidance {{\"ignore_once\":true}}\n%ignore /[ \\n]{{1,4}}/\n"
            ));
        }
        return GrammarCartridgeSpec::lark(format!(
            "{start_rule}\ntable_name\t: IDENTIFIER | QUOTED_IDENT\n{ident_defs}%llguidance {{\"ignore_once\":true}}\n%ignore /[ \\n]{{1,4}}/\n"
        ));
    }

    let has_schemas = table_term_def.is_some();
    let col_term_def = compile_schema_ident_terminal(
        schemas
            .iter()
            .flat_map(|sc| sc.columns.iter().map(|c| c.name.as_str())),
        "SCHEMA_COLUMN_IDENT",
        dialect,
    );
    let has_catalog_columns = col_term_def.is_some();
    let column_rhs = if has_catalog_columns {
        "SCHEMA_COLUMN_IDENT"
    } else {
        "any_name"
    };

    let dml_specs = if matches!(mode, Mode::Write) {
        let specs = compile_table_dml_specs(
            &dedup,
            dialect,
            excluded_write_targets,
            allow_open_relations,
        );
        if specs.is_empty() {
            return crate::grammar_trie::sealed_mode_empty_payload_spec(mode);
        }
        Some(specs)
    } else {
        None
    };

    let effective_start_rule = match &dml_specs {
        Some(specs) => {
            let has_update = specs
                .iter()
                .any(|s| !matches!(s.update_spec, TableUpdateSpec::Sealed));
            let has_insert = specs
                .iter()
                .any(|s| !matches!(s.insert_spec, TableInsertSpec::Sealed));
            let root = if tier == super::ReadGrammarTier::AnalyticalWithCteAndAliases {
                start_rule.replace(
                    "(update_stmt | insert_stmt | delete_stmt)",
                    "((update_stmt | insert_stmt | delete_stmt) | cte_write_stmt)",
                )
            } else {
                start_rule.to_string()
            };
            rewrite_start_rule_for_sealed_dml(&root, has_update, has_insert)
        }
        None => start_rule.to_string(),
    };

    let mut out = String::with_capacity(PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR.len() + 4096);
    let _ = writeln!(out, "{effective_start_rule}\n");

    let mut terminal_defs = Vec::new();
    if let Some(t_def) = table_term_def {
        terminal_defs.push(t_def);
    }
    if let Some(c_def) = col_term_def {
        terminal_defs.push(c_def);
    }

    if let Some(specs) = &dml_specs {
        emit_per_table_write_dml_rules(
            &mut out,
            &mut terminal_defs,
            specs,
            dialect,
            tier == super::ReadGrammarTier::AnalyticalWithCteAndAliases,
            has_schemas,
            has_catalog_columns,
            allow_open_relations,
        );
        out.push('\n');
    }

    if has_schemas {
        out.push_str("table_name\t: SCHEMA_TABLE_IDENT\n");
    } else if allow_open_relations {
        out.push_str("table_name\t: any_name\n");
    } else {
        terminal_defs.push("CLOSED_EMPTY_IDENT: IDENTIFIER & ~IDENTIFIER".to_string());
        out.push_str("table_name\t: CLOSED_EMPTY_IDENT\n");
    }
    let _ = writeln!(out, "column_name\t: {column_rhs}");
    let scoped_read = mode == Mode::Read
        && has_schemas
        && dedup.len() <= super::select_scoping::MAX_SCOPED_QUALIFIER_RELATIONS;
    let wide_read = mode == Mode::Read
        && has_schemas
        && !scoped_read
        && dedup.len() <= u64::BITS as usize;
    out.push_str("QUALIFIER_DOT: \".\"\nQUALIFIED_STAR: \".*\"\n");
    if has_schemas {
        terminal_defs.push(super::keywords_and_idents::open_qualifier_terminal(&dedup, dialect));
    }
    if scoped_read || wide_read {
        out.push_str("qualifier_dot: OPEN_QUALIFIER_IDENT QUALIFIER_DOT\nqualified_star: OPEN_QUALIFIER_IDENT QUALIFIED_STAR\n");
    } else {
        out.push_str("qualifier_dot: any_name QUALIFIER_DOT\nqualified_star: any_name QUALIFIED_STAR\n");
    }
    if scoped_read {
        out.push_str("catalog_wildcard: \"*\"\n");
    } else if !has_schemas {
        out.push_str("catalog_wildcard: \"*\" | qualified_star\n");
    } else {
        out.push_str("catalog_wildcard: \"*\" | table_name QUALIFIED_STAR\n");
    }

    if has_catalog_columns && tier == super::ReadGrammarTier::AnalyticalWithCteAndAliases {
        // ORDER/GROUP BY may refer to an output alias. Catalog spellings must go
        // through the join's column scope so aliases cannot hide an ambiguous key.
        out.push_str("AJ_OUTPUT_NAME: IDENTIFIER & ~SCHEMA_COLUMN_IDENT\n");
    }
    // SQLite TOTAL takes the same argument grammar as SUM. A shared name
    // lexeme preserves the column spelling Total before the next SQL token.
    let sqlite_total = if dialect == SqlDialectKind::Sqlite { "|(?i:total)" } else { "" };
    let _ = writeln!(out, "agg_open: /(?-u:(?:sum|SUM|avg|AVG|min|MIN|max|MAX{sqlite_total}))/ CALL_LPAREN");
    let partition = classify_typed_column_partition(schemas, dialect);
    let emit_full_select = matches!(mode, Mode::Read) || effective_start_rule.contains("select_stmt");
    let qual_rules = emit_select_scoping_rules(
        &mut out,
        &mut terminal_defs,
        &dedup,
        &partition,
        dialect,
        emit_full_select,
        epoch_scope,
        tier == super::ReadGrammarTier::AnalyticalWithCteAndAliases,
        has_catalog_columns,
        scoped_read,
        wide_read,
        allow_open_relations,
    );
    let qualified = if wide_read && qual_rules.has_qual_any { " | qual_any_col" } else { "" };
    let _ = writeln!(out, "physical_col: column_name | qualifier_dot column_name{qualified}");
    emit_typed_expr_rules(
        &mut out,
        &mut terminal_defs,
        &partition,
        &qual_rules,
        dialect,
        scoped_read,
    );
    let _ = writeln!(out, "{}\n", cast_type_rule_for_dialect(dialect));
    let text_cast = if dialect == SqlDialectKind::MySql {
        "CHAR"
    } else {
        "TEXT"
    };
    if dialect == SqlDialectKind::Sqlite {
        out.push_str("temporal_end: ( \",\" STRING_LITERAL )* \")\"\n");
    } else {
        out.push_str("temporal_end: \")\"\n");
    }
    let _ = writeln!(out, "text_cast_type: \"{text_cast}\"i");
    out.push_str(match dialect {
        SqlDialectKind::Sqlite => concat!(
            "temporal_prefix: /(?i-u:date|datetime)/ CALL_LPAREN | /(?i-u:strftime)/ CALL_LPAREN STRING_LITERAL \",\"\n",
            "json_open: /(?i-u:json_extract)/ CALL_LPAREN\njson_key: JSON_FIELD_PATH\n",
        ),
        SqlDialectKind::MySql => "temporal_prefix: /(?i-u:date)/ CALL_LPAREN\njson_open: /(?i-u:json_extract)/ CALL_LPAREN\njson_key: JSON_FIELD_PATH\n",
        SqlDialectKind::Postgres => concat!(
            "temporal_prefix: /(?i-u:date)/ CALL_LPAREN | /(?i-u:date_trunc)/ CALL_LPAREN /'(?i-u:year|quarter|month|week|day|hour|minute|second)'/ \",\" | /(?i-u:extract)/ CALL_LPAREN /(?i-u:year|month|day|hour|minute|second)/ K_FROM\n",
            "json_open: /(?i-u:json_extract_path_text)/ CALL_LPAREN\njson_key: STRING_LITERAL\n",
        ),
    });
    let mut catalog = compile_non_reserved_identifier_terminal(dialect);
    catalog.push('\n');
    for term_def in terminal_defs {
        let _ = writeln!(catalog, "{term_def}");
    }
    // On small read catalogs the lexer already shares every SQL terminal; keep
    // them on prelowered bounded_read for sub-5ms cold specialization and low
    // Earley frontier counts, while compacting empty-analytical and larger graphs.
    let compact_parser = mode != Mode::Read
        || (!has_schemas && !allow_open_relations)
        || tier == super::ReadGrammarTier::AnalyticalWithCteAndAliases
        || dedup.len() > 2
        || dedup.iter().map(|schema| schema.columns.len()).sum::<usize>() > 12;
    let lark = if compact_parser {
        out.push_str(PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR);
        out.push_str(&catalog);
        if matches!(mode, Mode::Read | Mode::Write) {
            out = super::scoped_rules::reachable_rules(&out);
        }
        super::scoped_rules::share_relation_scopes(&out)
    } else {
        super::scoped_rules::bounded_read(&out, &catalog)
    };
    GrammarCartridgeSpec::lark(lark)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar_trie::ReadGrammarTier;
    use crate::schema::{ColumnConstraint, ColumnGenerationPolicy, RelationKind};
    use lark_bpe_proptest::{
        worker_parser_limits, GrammarUnderTest, GrammarVerifier, TokenizerHarness,
    };

    const MAX_OPEN_SKIN_LARK_BYTES: usize = 450_000;
    const MAX_WIDE_ANALYTICAL_LARK_BYTES: usize = 1_000_000;
    const MAX_EARLEY_STEP_ITEMS: usize = 50_000;

    fn test_tokenizer() -> TokenizerHarness {
        TokenizerHarness::synthetic_byte_bpe(
            &[
                b"SELECT ".to_vec(),
                b" FROM ".to_vec(),
                b" WHERE ".to_vec(),
                b" JOIN ".to_vec(),
                b"INSERT INTO ".to_vec(),
                b"UPDATE ".to_vec(),
                b"DELETE FROM ".to_vec(),
            ],
            b"<eos>",
        )
        .expect("synthetic BPE")
    }

    fn extract_lark(spec: GrammarCartridgeSpec) -> String {
        match spec {
            GrammarCartridgeSpec::LarkGrammar(s) => std::sync::Arc::unwrap_or_clone(s),
            other => panic!("expected LarkGrammar, got {other:?}"),
        }
    }

    fn req_pk_col(name: &str, raw_type: &str) -> ColumnSchema {
        let mut c = ColumnSchema::new(
            name,
            crate::schema::normalize_sql_type_name(raw_type),
            ColumnConstraint::PrimaryKey,
        );
        c.generation = ColumnGenerationPolicy::None;
        c
    }

    fn ordinary_col(name: &str, raw_type: &str) -> ColumnSchema {
        ColumnSchema::new(
            name,
            crate::schema::normalize_sql_type_name(raw_type),
            ColumnConstraint::NotNull,
        )
    }

    #[test]
    fn empty_schemas_open_read_and_write_across_dialects_and_tiers() {
        let tokenizer = test_tokenizer();
        for dialect in SqlDialectKind::ALL {
            for tier in [
                ReadGrammarTier::StrictContextFree,
                ReadGrammarTier::AnalyticalWithCteAndAliases,
            ] {
                let read_lark = extract_lark(assemble_specialized_portable_lark(
                    &[],
                    "start: select_stmt \";\"",
                    Mode::Read,
                    dialect,
                    &EpochReadScope::default(),
                    &[],
                    tier,
                    true,
                ));
                assert!(
                    read_lark.len() < MAX_OPEN_SKIN_LARK_BYTES,
                    "{dialect:?} {tier:?} empty-schema Read size {} >= {MAX_OPEN_SKIN_LARK_BYTES}",
                    read_lark.len()
                );
                let verifier = GrammarVerifier::with_limits(
                    tokenizer.clone(),
                    GrammarUnderTest::Lark(read_lark),
                    worker_parser_limits(),
                )
                .unwrap();

                let mut accept_reads = vec![
                    "SELECT a, b FROM unknown_tbl WHERE c = 1 ORDER BY a DESC LIMIT 10 OFFSET 5;",
                    "SELECT u.id, o.total, i.qty, s.code, p.tag FROM u JOIN o ON u.id = o.uid LEFT JOIN i ON o.id = i.oid JOIN s USING (sid) JOIN p ON s.id = p.sid WHERE o.total > 0 GROUP BY u.id, o.total, i.qty, s.code, p.tag HAVING COUNT(*) >= 1 ORDER BY u.id DESC;",
                    "SELECT name FROM accounts WHERE id IN (SELECT acct_id FROM ledger WHERE EXISTS (SELECT 1 FROM flags WHERE flags.acct_id = ledger.acct_id));",
                    "SELECT * FROM \"order\" WHERE \"select\" = 'ok';",
                ];
                if tier == ReadGrammarTier::AnalyticalWithCteAndAliases {
                    accept_reads.extend([
                        "WITH c1 AS (SELECT id, v FROM raw_events WHERE v > 0), c2(k, total) AS (SELECT id, SUM(v) FROM c1 GROUP BY id) SELECT d.k, c2.total FROM (SELECT k FROM c2 WHERE total > 10) AS d JOIN c2 ON d.k = c2.k UNION ALL SELECT id, v FROM fallback_tbl;",
                        "SELECT u.id, p.tag FROM u CROSS JOIN p ORDER BY u.id;",
                        "SELECT COUNT(*) AS cnt FROM events;",
                    ]);
                }
                for sql in accept_reads {
                    let verdict = verifier
                        .verify_str_with_item_ceiling(sql, MAX_EARLEY_STEP_ITEMS)
                        .unwrap_or_else(|e| panic!("{dialect:?} {tier:?} {sql}: {e}"));
                    assert!(
                        verdict.is_accepted(),
                        "{dialect:?} {tier:?} rejected valid open Read {sql}: {verdict:?}"
                    );
                }

                for bad_sql in [
                    "SELECT order FROM t;",
                    "SELECT * FROM select;",
                    "SELECT `a` FROM t;",
                    "SELECT 1 FROM t;",
                    "SELECT COUNT(*) AS cnt FROM events ORDER BY created_at DESC;",
                    "SELECT a FROM t0 JOIN t1 ON t0.a=t1.a JOIN t2 ON t1.a=t2.a JOIN t3 ON t2.a=t3.a JOIN t4 ON t3.a=t4.a JOIN t5 ON t4.a=t5.a;",
                ] {
                    let verdict = verifier.verify_string_greedy(bad_sql).unwrap();
                    assert!(
                        !verdict.is_accepted(),
                        "{dialect:?} {tier:?} accepted invalid Read {bad_sql}"
                    );
                }
            }

            let excluded = [TableName::for_dialect("audit_log", dialect)];
            let write_lark = extract_lark(assemble_specialized_portable_lark(
                &[],
                "start: (update_stmt | insert_stmt | delete_stmt) \";\"",
                Mode::Write,
                dialect,
                &EpochReadScope::default(),
                &excluded,
                ReadGrammarTier::AnalyticalWithCteAndAliases,
                true,
            ));
            assert!(write_lark.len() < MAX_OPEN_SKIN_LARK_BYTES);
            let w_verifier = GrammarVerifier::with_limits(
                tokenizer.clone(),
                GrammarUnderTest::Lark(write_lark),
                worker_parser_limits(),
            )
            .unwrap();
            for sql in [
                "INSERT INTO fresh_tbl (a, b) VALUES (1, 'ok'), (2, 'hi');",
                "INSERT INTO fresh_tbl VALUES (1, 'ok');",
                "INSERT INTO fresh_tbl (a, b) SELECT x, y FROM staging_tbl WHERE z > 0;",
                "UPDATE fresh_tbl SET b = 'updated', c = c + 1 WHERE a = 42;",
                "DELETE FROM fresh_tbl WHERE a IN (SELECT id FROM stale_ids);",
                "WITH victim_ids AS (SELECT id FROM archive_src) DELETE FROM fresh_tbl WHERE a IN (SELECT id FROM victim_ids);",
            ] {
                let verdict = w_verifier
                    .verify_str_with_item_ceiling(sql, MAX_EARLEY_STEP_ITEMS)
                    .unwrap_or_else(|e| panic!("{dialect:?} {sql}: {e}"));
                assert!(
                    verdict.is_accepted(),
                    "{dialect:?} rejected valid open Write {sql}: {verdict:?}"
                );
            }
            let mut bad_writes = vec![
                "INSERT INTO audit_log (a) VALUES (1);",
                "UPDATE audit_log SET a = 1 WHERE a = 0;",
                "DELETE FROM audit_log WHERE a = 1;",
            ];
            if dialect == SqlDialectKind::Postgres {
                bad_writes.push("UPDATE AuDiT_LoG SET a = 1 WHERE a = 0;");
            }
            for bad in bad_writes {
                let verdict = w_verifier.verify_string_greedy(bad).unwrap();
                assert!(
                    !verdict.is_accepted(),
                    "{dialect:?} accepted excluded Write target {bad}"
                );
            }
        }
    }

    #[test]
    fn mixed_probed_and_unprobed_schemas_preserve_typed_guards_and_earley_budget() {
        let tokenizer = test_tokenizer();
        let mut view = TableSchema::new("v_users", vec![ordinary_col("email", "TEXT")]);
        view.relation_kind = RelationKind::View;

        for extra_tables in [0usize, 2, 7] {
            let mut schemas = vec![
                TableSchema::new(
                    "users",
                    vec![
                        req_pk_col("id", "INTEGER"),
                        ordinary_col("email", "TEXT"),
                        ordinary_col("active", "BOOLEAN"),
                    ],
                ),
                view.clone(),
            ];
            for i in 0..extra_tables {
                schemas.push(TableSchema::new(
                    format!("probed_t{i}"),
                    vec![
                        req_pk_col(&format!("k{i}"), "INTEGER"),
                        ordinary_col(&format!("label{i}"), "TEXT"),
                    ],
                ));
            }

            for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres] {
                let excluded = [TableName::for_dialect("locked_tbl", dialect)];
                let write_lark = extract_lark(assemble_specialized_portable_lark(
                    &schemas,
                    "start: (update_stmt | insert_stmt | delete_stmt) \";\"",
                    Mode::Write,
                    dialect,
                    &EpochReadScope::default(),
                    &excluded,
                    ReadGrammarTier::AnalyticalWithCteAndAliases,
                    true,
                ));
                let w_verifier = GrammarVerifier::with_limits(
                    tokenizer.clone(),
                    GrammarUnderTest::Lark(write_lark),
                    worker_parser_limits(),
                )
                .unwrap();

                for good_write in [
                    "INSERT INTO users (id, email, active) VALUES (1, 'a@b', TRUE);",
                    "INSERT INTO unprobed_orders (note) VALUES ('no_pk_needed');",
                    "INSERT INTO unprobed_orders (uid, email) SELECT id, email FROM unprobed_staging;",
                    "WITH c AS (SELECT id FROM users) INSERT INTO unprobed_orders (uid, note) SELECT c.id, s.note FROM c JOIN unprobed_staging AS s ON c.id = s.uid;",
                    "UPDATE unprobed_orders SET status = 'shipped' WHERE order_id = 9;",
                    "DELETE FROM unprobed_orders WHERE order_id = 9;",
                    "WITH s AS (SELECT order_id FROM unprobed_staging) DELETE FROM unprobed_orders WHERE order_id IN (SELECT order_id FROM s);",
                ] {
                    let verdict = w_verifier
                        .verify_str_with_item_ceiling(good_write, MAX_EARLEY_STEP_ITEMS)
                        .unwrap_or_else(|e| panic!("extra={extra_tables} {dialect:?} {good_write}: {e}"));
                    assert!(
                        verdict.is_accepted(),
                        "extra={extra_tables} {dialect:?} rejected {good_write}: {verdict:?}"
                    );
                }

                let mut bad_writes = vec![
                    "INSERT INTO users (email) VALUES ('missing_pk');",
                    "UPDATE users SET id = 'not_an_int' WHERE id = 1;",
                    "INSERT INTO v_users (email) VALUES ('a@b');",
                    "UPDATE v_users SET email = 'x' WHERE email = 'y';",
                    "DELETE FROM v_users WHERE email = 'y';",
                    "INSERT INTO locked_tbl (x) VALUES (1);",
                    "DELETE FROM locked_tbl WHERE x = 1;",
                ];
                if dialect == SqlDialectKind::Postgres {
                    bad_writes.push("UPDATE users SET active = 1 WHERE id = 1;");
                    bad_writes.push("INSERT INTO UsErS (email) VALUES ('case_bypass');");
                }
                for bad_write in bad_writes {
                    let verdict = w_verifier.verify_string_greedy(bad_write).unwrap();
                    assert!(
                        !verdict.is_accepted(),
                        "extra={extra_tables} {dialect:?} accepted {bad_write}"
                    );
                }

                let strict_lark = extract_lark(assemble_specialized_portable_lark(
                    &schemas,
                    "start: select_stmt \";\"",
                    Mode::Read,
                    dialect,
                    &EpochReadScope::default(),
                    &[],
                    ReadGrammarTier::StrictContextFree,
                    true,
                ));
                let s_verifier = GrammarVerifier::with_limits(
                    tokenizer.clone(),
                    GrammarUnderTest::Lark(strict_lark),
                    worker_parser_limits(),
                )
                .unwrap();
                for strict_read in [
                    "SELECT mystery_col, id FROM unprobed_orders WHERE total > 100;",
                    "SELECT unprobed_orders.mystery_col, users.email FROM unprobed_orders JOIN users ON unprobed_orders.user_id = users.id;",
                    "SELECT id FROM users UNION ALL SELECT user_id FROM unprobed_orders;",
                ] {
                    let verdict = s_verifier
                        .verify_str_with_item_ceiling(strict_read, MAX_EARLEY_STEP_ITEMS)
                        .unwrap_or_else(|e| panic!("extra={extra_tables} {dialect:?} strict {strict_read}: {e}"));
                    assert!(verdict.is_accepted(), "{strict_read}: {verdict:?}");
                }

                let read_lark = extract_lark(assemble_specialized_portable_lark(
                    &schemas,
                    "start: select_stmt \";\"",
                    Mode::Read,
                    dialect,
                    &EpochReadScope::default(),
                    &[],
                    ReadGrammarTier::AnalyticalWithCteAndAliases,
                    true,
                ));
                if extra_tables >= 7 {
                    assert!(
                        read_lark.len() < MAX_WIDE_ANALYTICAL_LARK_BYTES,
                        "extra={extra_tables} {dialect:?} wide Read size {} >= {MAX_WIDE_ANALYTICAL_LARK_BYTES}",
                        read_lark.len()
                    );
                }
                let r_verifier = GrammarVerifier::with_limits(
                    tokenizer.clone(),
                    GrammarUnderTest::Lark(read_lark),
                    worker_parser_limits(),
                )
                .unwrap();

                for good_read in [
                    "SELECT id, email FROM users WHERE active = TRUE;",
                    "SELECT mystery_col, id FROM unprobed_orders WHERE total > 100;",
                    "SELECT u.email, o.mystery_col FROM users AS u JOIN unprobed_orders AS o ON u.id = o.user_id;",
                    "SELECT unprobed_orders.mystery_col, users.email FROM unprobed_orders JOIN users ON unprobed_orders.user_id = users.id;",
                    "SELECT email FROM users WHERE id IN (SELECT user_id FROM unprobed_orders WHERE total > 50);",
                    "SELECT CAST(EXISTS(SELECT 1 FROM unprobed_orders WHERE user_id = users.id) AS INTEGER) FROM users;",
                    "WITH recent AS (SELECT user_id, total FROM unprobed_orders) SELECT u.email, r.total FROM users AS u JOIN recent AS r ON u.id = r.user_id;",
                    "SELECT d.user_id FROM (SELECT user_id FROM unprobed_orders) AS d JOIN users AS u ON d.user_id = u.id;",
                    "SELECT id FROM users UNION ALL SELECT user_id FROM unprobed_orders;",
                    "SELECT user_id FROM unprobed_orders UNION ALL SELECT id FROM users;",
                ] {
                    let verdict = r_verifier
                        .verify_str_with_item_ceiling(good_read, MAX_EARLEY_STEP_ITEMS)
                        .unwrap_or_else(|e| panic!("extra={extra_tables} {dialect:?} {good_read}: {e}"));
                    assert!(
                        verdict.is_accepted(),
                        "extra={extra_tables} {dialect:?} rejected {good_read}: {verdict:?}"
                    );
                }

                let bad_typed = "SELECT email FROM users WHERE id = 'not_an_int';";
                assert!(
                    !r_verifier.verify_string_greedy(bad_typed).unwrap().is_accepted(),
                    "extra={extra_tables} {dialect:?} accepted untyped comparison on probed table"
                );
            }
        }
    }
}
