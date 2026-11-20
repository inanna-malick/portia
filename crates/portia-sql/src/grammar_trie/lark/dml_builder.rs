//! Programmatic ANSI SQL Lark assembler with per-table scoped `UPDATE`, arity- & type-matched
//! `INSERT` (including 2-state required non-integer PK tracking and Postgres `Boolean` typing),
//! and `DELETE` rules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::{CanonicalSqlType, ColumnSchema, GrammarCartridgeSpec, Mode, TableSchema};

use super::keywords_and_idents::{
    cast_type_rule_for_dialect, compile_non_reserved_identifier_terminal,
    compile_schema_ident_terminal,
};
use super::numeric_exprs::{
    classify_typed_column_partition, column_homonym_key, emit_typed_expr_rules,
    is_postgres_strict_boolean,
};
use super::select_scoping::{
    emit_scoped_expr_family, emit_select_scoping_rules, EpochReadScope, ScopedColumnTyping,
};
use crate::backend::SqlDialectKind;
use crate::grammar_trie::sealed_mode_empty_payload_spec;
use crate::TableName;

const PORTABLE_SQL_EXPR_CORE_LARK: &str =
    include_str!("../../../../../grammars/portable_sql_expr_core.lark");
const MAX_POSITIONAL_INSERT_ARITY: usize = 32;
const MAX_EXACT_EXPLICIT_INSERT_ARITY: usize = 32;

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
    pk_term_name: String,
    pk_term_def: String,
    other_term_name: String,
    other_term_def: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TableInsertSpec {
    UntypedAnyColumns,
    TypedColumns {
        col_term_name: String,
        col_term_def: String,
        positional_slots: Vec<PositionalSlotKind>,
        required_non_int_pk: Option<RequiredPkInsertTerms>,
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
    let mut seen_num = BTreeSet::new();
    let mut seen_bool = BTreeSet::new();
    let mut seen_other = BTreeSet::new();
    for col in cols {
        let key = column_homonym_key(col.name.trim(), dialect);
        if col.col_type.is_numeric() {
            seen_num.insert(key);
        } else if is_postgres_strict_boolean(col.col_type, dialect) {
            seen_bool.insert(key);
        } else {
            seen_other.insert(key);
        }
    }
    let (mut num_names, mut non_num_names, mut bool_names) = (Vec::new(), Vec::new(), Vec::new());
    for col in cols {
        let trimmed = col.name.trim();
        let key = column_homonym_key(trimmed, dialect);
        match (
            seen_num.contains(&key),
            seen_bool.contains(&key),
            seen_other.contains(&key),
        ) {
            (true, false, false) => num_names.push(trimmed),
            (false, true, false) => bool_names.push(trimmed),
            _ => non_num_names.push(trimmed),
        }
    }
    let num_term_name = format!("SCHEMA_T{table_idx}_NUM_COL_IDENT");
    let non_num_term_name = format!("SCHEMA_T{table_idx}_NON_NUM_COL_IDENT");
    let bool_term_name = format!("SCHEMA_T{table_idx}_BOOL_COL_IDENT");
    let num_term = compile_schema_ident_terminal(num_names, &num_term_name, dialect)
        .map(|def| (num_term_name, def));
    let non_num_term = compile_schema_ident_terminal(non_num_names, &non_num_term_name, dialect)
        .map(|def| (non_num_term_name, def));
    let bool_term = compile_schema_ident_terminal(bool_names, &bool_term_name, dialect)
        .map(|def| (bool_term_name, def));
    TableUpdateAssignSpec {
        num_term,
        non_num_term,
        bool_term,
    }
}

fn compile_required_non_int_pk_terms(
    table_idx: usize,
    valid_cols: &[&ColumnSchema],
    dialect: SqlDialectKind,
) -> Option<RequiredPkInsertTerms> {
    let req_pk_keys: BTreeSet<String> = valid_cols
        .iter()
        .filter(|c| {
            c.is_primary_key() && c.col_type != CanonicalSqlType::Integer && !c.has_default
        })
        .map(|c| column_homonym_key(c.name.trim(), dialect))
        .collect();
    if req_pk_keys.is_empty() {
        return None;
    }
    let (mut pk_names, mut other_names) = (Vec::new(), Vec::new());
    for col in valid_cols {
        let trimmed = col.name.trim();
        if req_pk_keys.contains(&column_homonym_key(trimmed, dialect)) {
            pk_names.push(trimmed);
        } else {
            other_names.push(trimmed);
        }
    }
    let pk_term_name = format!("SCHEMA_T{table_idx}_REQ_PK_COL_IDENT");
    let other_term_name = format!("SCHEMA_T{table_idx}_OTHER_COL_IDENT");
    let pk_term_def = compile_schema_ident_terminal(pk_names, &pk_term_name, dialect)?;
    let other_term_def = compile_schema_ident_terminal(other_names, &other_term_name, dialect)?;
    Some(RequiredPkInsertTerms {
        pk_term_name,
        pk_term_def,
        other_term_name,
        other_term_def,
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
                let required_non_int_pk =
                    compile_required_non_int_pk_terms(idx, &valid_cols, dialect);
                TableInsertSpec::TypedColumns {
                    col_term_name,
                    col_term_def,
                    positional_slots,
                    required_non_int_pk,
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

    let (mut max_exact_arity, mut needs_nine_plus) = (0usize, false);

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
            "update_t{i}\t: K_UPDATE {tbl} K_SET assign_t{i} ( \",\" assign_t{i} ){{0,3}} K_WHERE {wp}expr"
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
                    "{wp}bool_assign_expr\t: K_NOT? ( K_TRUE | K_FALSE | K_NULL | {wp}bool_cmp_expr | \"(\" {wp}bool_assign_expr \")\" | CAST_OPEN {wp}expr K_AS \"BOOLEAN\"i \")\" | COALESCE_OPEN {wp}bool_assign_expr ( \",\" {wp}bool_assign_expr ){{1,3}} \")\" )"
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
                    "insert_t{i}\t: K_INSERT K_INTO {tbl} ( \"(\" any_name ( \",\" any_name ){{0,31}} \")\" )? K_VALUES \"(\" insert_any_val ( \",\" insert_any_val ){{0,31}} \")\" ( \",\" \"(\" insert_any_val ( \",\" insert_any_val ){{0,31}} \")\" ){{0,15}}"
                );
            }
            TableInsertSpec::TypedColumns {
                col_term_name,
                col_term_def,
                positional_slots,
                required_non_int_pk,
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
                        "K_VALUES tuple_full_t{i} ( \",\" tuple_full_t{i} ){{0,15}}"
                    ));
                }
                tail_branches.push(format!("\"(\" insert_open_1_t{i}"));
                let _ = writeln!(out, "insert_t{i}\t: K_INSERT K_INTO {tbl} insert_tail_t{i}");
                let _ = writeln!(out, "insert_tail_t{i}\t: {}", tail_branches.join(" | "));

                let exact_cap = col_count.min(MAX_EXACT_EXPLICIT_INSERT_ARITY);
                max_exact_arity = max_exact_arity.max(exact_cap);

                if let Some(req_pk) = required_non_int_pk {
                    terminal_defs.push(req_pk.pk_term_def.clone());
                    terminal_defs.push(req_pk.other_term_def.clone());
                    let pk_t = &req_pk.pk_term_name;
                    let oth_t = &req_pk.other_term_name;
                    let _ = writeln!(
                        out,
                        "insert_open_1_t{i}\t: {pk_t} ( \")\" insert_after_cols_1 | \",\" insert_open_seen_2_t{i} ) | {oth_t} \",\" insert_open_unseen_2_t{i}"
                    );
                    for n in 2..exact_cap {
                        let next = n + 1;
                        let _ = writeln!(
                            out,
                            "insert_open_unseen_{n}_t{i}\t: {pk_t} ( \")\" insert_after_cols_{n} | \",\" insert_open_seen_{next}_t{i} ) | {oth_t} \",\" insert_open_unseen_{next}_t{i}"
                        );
                        let _ = writeln!(
                            out,
                            "insert_open_seen_{n}_t{i}\t: {col_term_name} ( \")\" insert_after_cols_{n} | \",\" insert_open_seen_{next}_t{i} )"
                        );
                    }
                    if col_count > MAX_EXACT_EXPLICIT_INSERT_ARITY {
                        needs_nine_plus = true;
                        let _ = writeln!(
                            out,
                            "insert_open_unseen_{exact_cap}_t{i}\t: {pk_t} ( \")\" insert_after_cols_{exact_cap} | \",\" {col_term_name} ( \",\" {col_term_name} ){{0,15}} \")\" insert_after_cols_overflow ) | {oth_t} \",\" ( {oth_t} \",\" ){{0,15}} {pk_t} ( \",\" {col_term_name} ){{0,15}} \")\" insert_after_cols_overflow"
                        );
                        let _ = writeln!(
                            out,
                            "insert_open_seen_{exact_cap}_t{i}\t: {col_term_name} ( \")\" insert_after_cols_{exact_cap} | \",\" {col_term_name} ( \",\" {col_term_name} ){{0,15}} \")\" insert_after_cols_overflow )"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "insert_open_unseen_{exact_cap}_t{i}\t: {pk_t} \")\" insert_after_cols_{exact_cap}"
                        );
                        let _ = writeln!(
                            out,
                            "insert_open_seen_{exact_cap}_t{i}\t: {col_term_name} \")\" insert_after_cols_{exact_cap}"
                        );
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
                        needs_nine_plus = true;
                        let _ = writeln!(
                            out,
                            "insert_open_{exact_cap}_t{i}\t: {col_term_name} ( \")\" insert_after_cols_{exact_cap} | \",\" {col_term_name} ( \",\" {col_term_name} ){{0,15}} \")\" insert_after_cols_overflow )"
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
        let _ = writeln!(
            out,
            "delete_t{i}\t: K_DELETE K_FROM {tbl} K_WHERE {wp}expr"
        );
    }

    for n in 1..=max_exact_arity {
        let expr_slots = vec!["insert_any_val"; n].join(" \",\" ");
        let _ = writeln!(
            out,
            "insert_after_cols_{n}\t: K_VALUES insert_tuple_{n} ( \",\" insert_tuple_{n} ){{0,15}}"
        );
        let _ = writeln!(out, "insert_tuple_{n}\t: \"(\" {expr_slots} \")\"");
    }
    if needs_nine_plus {
        let cap_slots = ["insert_any_val"; MAX_EXACT_EXPLICIT_INSERT_ARITY].join(" \",\" ");
        let _ = writeln!(
            out,
            "insert_after_cols_overflow\t: K_VALUES insert_tuple_overflow ( \",\" insert_tuple_overflow ){{0,15}}"
        );
        let _ = writeln!(
            out,
            "insert_tuple_overflow\t: \"(\" {cap_slots} ( \",\" insert_any_val ){{1,16}} \")\""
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

    let mut out = String::with_capacity(PORTABLE_SQL_EXPR_CORE_LARK.len() + 4096);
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
    out.push_str(PORTABLE_SQL_EXPR_CORE_LARK);
    let _ = writeln!(out, "{}", compile_non_reserved_identifier_terminal());
    for term_def in terminal_defs {
        let _ = writeln!(out, "{term_def}");
    }
    GrammarCartridgeSpec::LarkGrammar(out)
}
