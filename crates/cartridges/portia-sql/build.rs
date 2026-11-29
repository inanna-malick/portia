use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    Logger,
};
use std::{env, fs, path::Path};

const CORE: &str = "../../../grammars/portable_sql_expr_core.lark";

const SCHEMA_STUBS: &str = r#"
select_stmt: K_SELECT result_column K_FROM table_name
table_name: "t"
column_name: "c"
IDENTIFIER: "name"
QUOTED_IDENT: "\"name\""
CAST_TYPE: "INTEGER" | "BOOLEAN"
expr: column_name
ord_expr: column_name
sc_ord_expr: column_name
proj_expr: column_name
sc_window: RANKING_CALL
sc_select_value: column_name
subquery_stmt: select_stmt
subq_from_sc: K_FROM table_name
subq_atom: column_name
subq_cmp: subq_add
subq_flat_atom: column_name
subq_sc_atom: column_name
subq_sc_cmp: subq_sc_add
subq_sc_flat_atom: column_name
"#;

fn main() {
    println!("cargo:rerun-if-changed={CORE}");
    let manifest = env::var_os("CARGO_MANIFEST_DIR").expect("missing Cargo manifest directory");
    let core = fs::read_to_string(Path::new(&manifest).join(CORE))
        .unwrap_or_else(|err| panic!("cannot read {CORE}: {err}"));
    let mut full_lark = format!("{core}\n{SCHEMA_STUBS}\nstart: select_stmt");
    for line in core.lines().map(str::trim) {
        if line.is_empty() || line.starts_with(['%', '|', '#']) || line.starts_with("//") {
            continue;
        }
        let (name, _) = line.split_once(':').expect("expected a core declaration");
        full_lark.push_str(" | ");
        full_lark.push_str(name.trim());
    }
    GrammarInit::Serialized(TopLevelGrammar::from_lark(full_lark))
        .to_cgrammar(
            None,
            &mut Logger::new(0, 0),
            ParserLimits::default(),
            vec![],
        )
        .unwrap_or_else(|err| panic!("invalid {CORE}: {err:#}"));
}
