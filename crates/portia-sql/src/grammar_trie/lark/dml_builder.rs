//! Programmatic ANSI SQL Lark assembler with per-table scoped `UPDATE`, arity- & type-matched
//! `INSERT` (supporting wide `> 32`-column tables via linear `insert_val_chain_*` rules, Kleene-`*`
//! `VALUES` lists, bitmask tracking requiring ALL non-auto-rowid composite/non-integer PK columns,
//! and Postgres `Boolean` typing), and `DELETE` rules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::{CanonicalSqlType, ColumnSchema, GrammarCartridgeSpec, Mode, TableSchema};

use super::keywords_and_idents::{
    cast_type_rule_for_dialect, compile_non_reserved_identifier_terminal,
    compile_schema_ident_terminal, PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR,
};
use super::numeric_exprs::{
    classify_typed_column_partition, column_homonym_key, emit_typed_expr_rules,
    is_postgres_strict_boolean, partition_columns_by_homonym,
};
use super::select_scoping::{
    emit_scoped_expr_family, emit_select_scoping_rules, EpochReadScope, ScopedColumnTyping,
};
use crate::backend::SqlDialectKind;
use crate::grammar_trie::sealed_mode_empty_payload_spec;
use crate::TableName;

const MAX_POSITIONAL_INSERT_ARITY: usize = 80;
const MAX_EXACT_EXPLICIT_INSERT_ARITY: usize = 80;
const MAX_TRACKED_REQUIRED_PK_BITS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionalSlotKind {
    NumericNonStr,
    PostgresBool,
    GeneralExpr,
}

impl PositionalSlotKind {
    const fn lark_nonterminal(self) -> &'static str {
        match self {
            Self::NumericNonStr => "insert_num_val",
            Self::PostgresBool => "insert_pg_bool_val",
            Self::GeneralExpr => "insert_any_val",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct TableUpdateAssignSpec {
    num_term: Option<(String, String)>,
    non_num_term: Option<(String, String)>,
    bool_term: Option<(String, String)>,
}

impl TableUpdateAssignSpec {
    fn is_untyped(&self) -> bool {
        self.num_term.is_none() && self.non_num_term.is_none() && self.bool_term.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RequiredPkInsertTerms {
    /// Distinct bitmask slots (`1..=MAX_TRACKED_REQUIRED_PK_BITS`): `(term_name, term_def)`.
    pk_bit_terms: Vec<(String, String)>,
    /// Non-required columns (`None` when every column on the table is a required PK column).
    other_term: Option<(String, String)>,
    /// `true` when each bit in `pk_bit_terms` corresponds to a single required PK column
    /// (so repeating that bit's column is forbidden after the bit is set).
    exact_one_col_per_bit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TableInsertSpec {
    UntypedAnyColumns,
    TypedColumns {
        col_term_name: String,
        col_term_def: String,
        positional_slots: Vec<PositionalSlotKind>,
        required_pk: Option<RequiredPkInsertTerms>,
    },
}

struct CompiledTableDmlSpec {
    tbl_term_name: String,
    tbl_term_def: String,
    update_assign: TableUpdateAssignSpec,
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

fn compile_table_update_assign(
    table_idx: usize,
    cols: &[&ColumnSchema],
    dialect: SqlDialectKind,
) -> TableUpdateAssignSpec {
    if cols.is_empty() {
        return TableUpdateAssignSpec::default();
    }
    let col_sets = partition_columns_by_homonym(cols.iter().copied(), dialect);
    let non_num_names = col_sets
        .strictly_non_numeric
        .into_iter()
        .chain(col_sets.homonym_mixed);
    let num_term_name = format!("SCHEMA_T{table_idx}_NUM_COL_IDENT");
    let non_num_term_name = format!("SCHEMA_T{table_idx}_NON_NUM_COL_IDENT");
    let bool_term_name = format!("SCHEMA_T{table_idx}_BOOL_COL_IDENT");
    let num_term =
        compile_schema_ident_terminal(col_sets.strictly_numeric, &num_term_name, dialect)
            .map(|def| (num_term_name, def));
    let non_num_term = compile_schema_ident_terminal(non_num_names, &non_num_term_name, dialect)
        .map(|def| (non_num_term_name, def));
    let bool_term =
        compile_schema_ident_terminal(col_sets.strictly_boolean, &bool_term_name, dialect)
            .map(|def| (bool_term_name, def));
    TableUpdateAssignSpec {
        num_term,
        non_num_term,
        bool_term,
    }
}

/// Compile bitmask terminals for all required non-auto-rowid PK columns:
/// - Only SQLite aliases a single-column `INTEGER PRIMARY KEY` to auto-`rowid` when `!has_default`;
///   PostgreSQL and MySQL require an explicit `DEFAULT` / `SERIAL` / `IDENTITY` / `AUTO_INCREMENT`
///   (`has_default == true`) before an `INTEGER` primary key may be omitted in `INSERT`.
/// - On composite PKs (`pk_cols.len() >= 2`, e.g. `CompositeWithoutRowid` `(k1 TEXT, k2 INTEGER)`
///   or junction `link_table (left_id INTEGER, right_id INTEGER)`), SQLite/Postgres/MySQL do **not**
///   auto-generate `INTEGER` PK members without an explicit `DEFAULT`, so **all** `!has_default`
///   PK columns are required in `INSERT`.
fn compile_required_pk_terms(
    table_idx: usize,
    valid_cols: &[&ColumnSchema],
    dialect: SqlDialectKind,
) -> Option<RequiredPkInsertTerms> {
    let mut seen_pk_keys = BTreeSet::new();
    let mut unique_pk_cols = Vec::new();
    for col in valid_cols {
        if col.is_primary_key() {
            let key = column_homonym_key(col.name.trim(), dialect);
            if seen_pk_keys.insert(key) {
                unique_pk_cols.push(*col);
            }
        }
    }
    let is_composite_pk = unique_pk_cols.len() >= 2;
    let sqlite_auto_rowid_pk = dialect == SqlDialectKind::Sqlite && !is_composite_pk;
    let req_pk_cols: Vec<&ColumnSchema> = unique_pk_cols
        .into_iter()
        .filter(|c| {
            c.generation.requires_explicit_pk_insert()
                && (!sqlite_auto_rowid_pk || c.col_type != CanonicalSqlType::Integer)
        })
        .collect();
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
    for col in valid_cols {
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

fn compile_table_dml_specs(
    dedup: &[&TableSchema],
    dialect: SqlDialectKind,
) -> Vec<CompiledTableDmlSpec> {
    let mut specs = Vec::with_capacity(dedup.len());
    for (idx, sc) in dedup
        .iter()
        .copied()
        .filter(|sc| sc.relation_kind == portia_core::RelationKind::BaseTable)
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
        let update_assign = compile_table_update_assign(idx, &valid_cols, dialect);
        let col_term_name = format!("SCHEMA_T{idx}_COL_IDENT");
        let insert_spec = match compile_schema_ident_terminal(
            valid_cols.iter().map(|c| c.name.as_str()),
            &col_term_name,
            dialect,
        ) {
            Some(col_term_def) => {
                let positional_slots = valid_cols
                    .iter()
                    .map(|c| {
                        if c.col_type.is_numeric() {
                            PositionalSlotKind::NumericNonStr
                        } else if is_postgres_strict_boolean(c.col_type, dialect) {
                            PositionalSlotKind::PostgresBool
                        } else {
                            PositionalSlotKind::GeneralExpr
                        }
                    })
                    .collect();
                let required_pk = compile_required_pk_terms(idx, &valid_cols, dialect);
                TableInsertSpec::TypedColumns {
                    col_term_name,
                    col_term_def,
                    positional_slots,
                    required_pk,
                }
            }
            None => TableInsertSpec::UntypedAnyColumns,
        };
        specs.push(CompiledTableDmlSpec {
            tbl_term_name,
            tbl_term_def,
            update_assign,
            insert_spec,
        });
    }
    specs
}

fn emit_required_pk_insert_dfa(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    i: usize,
    col_count: usize,
    exact_cap: usize,
    col_term_name: &str,
    req_pk: &RequiredPkInsertTerms,
) -> bool {
    for (_, def) in &req_pk.pk_bit_terms {
        terminal_defs.push(def.clone());
    }
    if let Some((_, ref def)) = req_pk.other_term {
        terminal_defs.push(def.clone());
    }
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
                format!("insert_open_1_t{i}")
            } else {
                format!("insert_open_m{mask}_{n}_t{i}")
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
                    format!("insert_open_m{next_mask}_{next_n}_t{i}")
                } else {
                    format!("insert_open_ov_m{next_mask}_t{i}")
                };
                match (can_close, can_cont) {
                    (true, true) => branches.push(format!(
                        "{pk_term} ( \")\" insert_after_cols_{n} | \",\" {next_nt} )"
                    )),
                    (true, false) => {
                        branches.push(format!("{pk_term} \")\" insert_after_cols_{n}"))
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
                    format!("insert_open_m{mask}_{next_n}_t{i}")
                } else {
                    format!("insert_open_ov_m{mask}_t{i}")
                };
                match (can_close, can_cont) {
                    (true, true) => branches.push(format!(
                        "{ft} ( \")\" insert_after_cols_{n} | \",\" {next_nt} )"
                    )),
                    (true, false) => branches.push(format!("{ft} \")\" insert_after_cols_{n}")),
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
            let lhs = format!("insert_open_ov_m{mask}_t{i}");
            let mut branches = Vec::with_capacity(k_bits + 1);
            for (bit, (pk_term, _)) in req_pk.pk_bit_terms.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    continue;
                }
                let next_mask = mask | (1 << bit);
                let next_nt = format!("insert_open_ov_m{next_mask}_t{i}");
                if next_mask == all_mask {
                    if filler_term_after_set.is_some() {
                        branches.push(format!(
                            "{pk_term} ( \")\" insert_after_cols_overflow | \",\" {next_nt} )"
                        ));
                    } else {
                        branches.push(format!("{pk_term} \")\" insert_after_cols_overflow"));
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
                let self_nt = format!("insert_open_ov_m{mask}_t{i}");
                if mask == all_mask {
                    branches.push(format!(
                        "{ft} ( \")\" insert_after_cols_overflow | \",\" {self_nt} )"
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

fn emit_per_table_write_dml_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dml_specs: &[CompiledTableDmlSpec],
) {
    let join_idx = |prefix: &str| {
        (0..dml_specs.len())
            .map(|i| format!("{prefix}{i}"))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let _ = writeln!(out, "update_stmt\t: {}", join_idx("update_t"));
    let _ = writeln!(out, "insert_stmt\t: {}", join_idx("insert_t"));
    let _ = writeln!(out, "delete_stmt\t: {}", join_idx("delete_t"));

    let (mut max_exact_arity, mut has_arity_overflow) = (0usize, false);

    for (i, spec) in dml_specs.iter().enumerate() {
        terminal_defs.push(spec.tbl_term_def.clone());
        let tbl = &spec.tbl_term_name;
        let wp = format!("w{i}_");

        let dml_typing = if spec.update_assign.is_untyped() {
            ScopedColumnTyping {
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(format!("( {tbl} \".\" )? any_name")),
                bool_col_ref_rhs: None,
            }
        } else {
            ScopedColumnTyping {
                num_col_ref_rhs: spec
                    .update_assign
                    .num_term
                    .as_ref()
                    .map(|(n, _)| format!("( {tbl} \".\" )? {n}")),
                non_num_col_ref_rhs: spec
                    .update_assign
                    .non_num_term
                    .as_ref()
                    .map(|(nn, _)| format!("( {tbl} \".\" )? {nn}")),
                bool_col_ref_rhs: spec
                    .update_assign
                    .bool_term
                    .as_ref()
                    .map(|(b, _)| format!("( {tbl} \".\" )? {b}")),
            }
        };
        emit_scoped_expr_family(out, &wp, &dml_typing, false, false);

        let _ = writeln!(
            out,
            concat!(
                "assign_tail_3_t{i}\t: ( \",\" assign_t{i} )?\n",
                "assign_tail_2_t{i}\t: ( \",\" assign_t{i} assign_tail_3_t{i} )?\n",
                "assign_tail_1_t{i}\t: ( \",\" assign_t{i} assign_tail_2_t{i} )?\n",
                "update_t{i}\t: K_UPDATE {tbl} K_SET assign_t{i} assign_tail_1_t{i} K_WHERE {wp}expr"
            ),
            i = i,
            tbl = tbl,
            wp = wp,
        );
        if spec.update_assign.is_untyped() {
            let _ = writeln!(out, "assign_t{i}\t: any_name \"=\" {wp}expr");
        } else {
            let mut assign_branches = Vec::with_capacity(3);
            if let Some((ref num_term_name, ref num_term_def)) = spec.update_assign.num_term {
                assign_branches.push(format!("{num_term_name} \"=\" {wp}non_str_expr"));
                terminal_defs.push(num_term_def.clone());
            }
            if let Some((ref non_num_term_name, ref non_num_term_def)) =
                spec.update_assign.non_num_term
            {
                assign_branches.push(format!("{non_num_term_name} \"=\" {wp}expr"));
                terminal_defs.push(non_num_term_def.clone());
            }
            if let Some((ref bool_term_name, ref bool_term_def)) = spec.update_assign.bool_term {
                let _ = writeln!(
                    out,
                    "{wp}bool_assign_expr\t: K_NOT? ( K_TRUE | K_FALSE | K_NULL | {wp}bool_cmp_expr | \"(\" {wp}bool_assign_expr \")\" | CAST_OPEN {wp}expr K_AS \"BOOLEAN\"i \")\" | COALESCE_OPEN {wp}bool_assign_expr ( \",\" {wp}bool_assign_expr )+ \")\" )"
                );
                assign_branches.push(format!("{bool_term_name} \"=\" {wp}bool_assign_expr"));
                terminal_defs.push(bool_term_def.clone());
            }
            let _ = writeln!(out, "assign_t{i}\t: {}", assign_branches.join(" | "));
        }

        match &spec.insert_spec {
            TableInsertSpec::UntypedAnyColumns => {
                let _ = writeln!(
                    out,
                    concat!(
                        "untyped_val_tuple\t: \"(\" insert_any_val ( \",\" insert_any_val )* \")\"\n",
                        "insert_t{i}\t: K_INSERT K_INTO {tbl} ( \"(\" any_name ( \",\" any_name )* \")\" )? K_VALUES untyped_val_tuple ( \",\" untyped_val_tuple )*"
                    ),
                    i = i,
                    tbl = tbl,
                );
            }
            TableInsertSpec::TypedColumns {
                col_term_name,
                col_term_def,
                positional_slots,
                required_pk,
            } => {
                terminal_defs.push(col_term_def.clone());
                let col_count = positional_slots.len();
                let mut tail_branches = Vec::with_capacity(2);
                if col_count <= MAX_POSITIONAL_INSERT_ARITY {
                    let full_slots: Vec<&str> = positional_slots
                        .iter()
                        .map(|s| s.lark_nonterminal())
                        .collect();
                    let _ = writeln!(
                        out,
                        "tuple_full_t{i}\t: \"(\" {} \")\"",
                        full_slots.join(" \",\" ")
                    );
                    tail_branches.push(format!(
                        "K_VALUES tuple_full_t{i} ( \",\" tuple_full_t{i} )*"
                    ));
                } else {
                    let prefix_slots: Vec<&str> = positional_slots[..MAX_POSITIONAL_INSERT_ARITY]
                        .iter()
                        .map(|s| s.lark_nonterminal())
                        .collect();
                    let _ = writeln!(
                        out,
                        "tuple_full_t{i}\t: \"(\" {} ( \",\" insert_any_val )+ \")\"",
                        prefix_slots.join(" \",\" ")
                    );
                    tail_branches.push(format!(
                        "K_VALUES tuple_full_t{i} ( \",\" tuple_full_t{i} )*"
                    ));
                }
                tail_branches.push(format!("\"(\" insert_open_1_t{i}"));
                let _ = writeln!(out, "insert_t{i}\t: K_INSERT K_INTO {tbl} insert_tail_t{i}");
                let _ = writeln!(out, "insert_tail_t{i}\t: {}", tail_branches.join(" | "));

                let exact_cap = col_count.min(MAX_EXACT_EXPLICIT_INSERT_ARITY);
                max_exact_arity = max_exact_arity.max(exact_cap);

                if let Some(req_pk) = required_pk {
                    if emit_required_pk_insert_dfa(
                        out,
                        terminal_defs,
                        i,
                        col_count,
                        exact_cap,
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
                            "insert_open_{n}_t{i}\t: {col_term_name} ( \")\" insert_after_cols_{n} | \",\" insert_open_{next}_t{i} )"
                        );
                    }
                    if col_count > MAX_EXACT_EXPLICIT_INSERT_ARITY {
                        has_arity_overflow = true;
                        let _ = writeln!(
                            out,
                            concat!(
                                "insert_open_{cap}_t{i}\t: {col} ( \")\" insert_after_cols_{cap} | \",\" insert_open_ov_t{i} )\n",
                                "insert_open_ov_t{i}\t: {col} ( \")\" insert_after_cols_overflow | \",\" insert_open_ov_t{i} )"
                            ),
                            cap = exact_cap,
                            i = i,
                            col = col_term_name,
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "insert_open_{exact_cap}_t{i}\t: {col_term_name} \")\" insert_after_cols_{exact_cap}"
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "delete_t{i}\t: K_DELETE K_FROM {tbl} K_WHERE {wp}expr");
    }

    if max_exact_arity >= 1 {
        let _ = writeln!(out, "insert_val_chain_1\t: insert_any_val \")\"");
        for n in 2..=max_exact_arity {
            let prev = n - 1;
            let _ = writeln!(
                out,
                "insert_val_chain_{n}\t: insert_any_val \",\" insert_val_chain_{prev}"
            );
        }
        for n in 1..=max_exact_arity {
            let _ = writeln!(
                out,
                concat!(
                    "insert_tuple_{n}\t: \"(\" insert_val_chain_{n}\n",
                    "insert_after_cols_{n}\t: K_VALUES insert_tuple_{n} ( \",\" insert_tuple_{n} )*"
                ),
                n = n,
            );
        }
    }
    if has_arity_overflow {
        let _ = writeln!(
            out,
            concat!(
                "insert_val_overflow_plus\t: insert_any_val \",\" ( insert_val_chain_{cap} | insert_val_overflow_plus )\n",
                "insert_tuple_overflow\t: \"(\" insert_val_overflow_plus\n",
                "insert_after_cols_overflow\t: K_VALUES insert_tuple_overflow ( \",\" insert_tuple_overflow )*"
            ),
            cap = MAX_EXACT_EXPLICIT_INSERT_ARITY,
        );
    }
}

pub(super) fn assemble_specialized_portable_lark(
    schemas: &[TableSchema],
    start_rule: &str,
    mode: Mode,
    dialect: SqlDialectKind,
    executed_epoch_reads: &[String],
    required_unread_tables: Option<&BTreeSet<TableName>>,
) -> GrammarCartridgeSpec {
    let Some(table_term_def) = compile_schema_ident_terminal(
        schemas.iter().map(|sc| sc.table_name.as_str()),
        "SCHEMA_TABLE_IDENT",
        dialect,
    ) else {
        return sealed_mode_empty_payload_spec(mode);
    };

    if matches!(mode, Mode::Probe) {
        return GrammarCartridgeSpec::LarkGrammar(format!(
            "{start_rule}\ntable_name\t: SCHEMA_TABLE_IDENT\n{table_term_def}\n%ignore /[ \\n]+/\n"
        ));
    }

    let col_term_def = compile_schema_ident_terminal(
        schemas
            .iter()
            .flat_map(|sc| sc.columns.iter().map(|c| c.name.as_str())),
        "SCHEMA_COLUMN_IDENT",
        dialect,
    );
    let column_rhs = if col_term_def.is_some() {
        "SCHEMA_COLUMN_IDENT"
    } else {
        "any_name"
    };

    let mut out = String::with_capacity(PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR.len() + 4096);
    let _ = writeln!(out, "{start_rule}\n");

    let mut terminal_defs = vec![table_term_def];
    if let Some(c_def) = col_term_def {
        terminal_defs.push(c_def);
    }

    let dedup = deduplicated_schemas_for_dialect(schemas, dialect);
    if matches!(mode, Mode::Write) {
        let dml_specs = compile_table_dml_specs(&dedup, dialect);
        if dml_specs.is_empty() {
            return sealed_mode_empty_payload_spec(mode);
        }
        emit_per_table_write_dml_rules(&mut out, &mut terminal_defs, &dml_specs);
        out.push('\n');
    }

    out.push_str("table_name\t: SCHEMA_TABLE_IDENT\n");
    let _ = writeln!(out, "column_name\t: {column_rhs}");

    let partition = classify_typed_column_partition(schemas, dialect);
    let emit_full_select = matches!(mode, Mode::Read) || start_rule.contains("select_stmt");
    let qual_rules = emit_select_scoping_rules(
        &mut out,
        &mut terminal_defs,
        &dedup,
        &partition,
        dialect,
        emit_full_select,
        EpochReadScope {
            executed_reads: executed_epoch_reads,
            required_unread_tables,
        },
    );
    emit_typed_expr_rules(&mut out, &mut terminal_defs, &partition, &qual_rules);
    let _ = writeln!(out, "{}\n", cast_type_rule_for_dialect(dialect));
    out.push_str(PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR);
    let _ = writeln!(out, "{}", compile_non_reserved_identifier_terminal());
    for term_def in terminal_defs {
        let _ = writeln!(out, "{term_def}");
    }
    GrammarCartridgeSpec::LarkGrammar(out)
}
