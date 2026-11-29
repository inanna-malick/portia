use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    Logger,
};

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

fn declaration_name(line: &str) -> Option<&str> {
    let line = line.trim_start_matches('!').trim_start_matches('?');
    let end = line.find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-')))?;
    let (name, tail) = line.split_at(end);
    let tail = tail.trim_start();
    let has_attributes = tail.starts_with('[')
        && tail
            .match_indices(']')
            .any(|(end, _)| tail[end + 1..].trim_start().starts_with(':'));
    (!name.is_empty() && (tail.starts_with(':') || has_attributes)).then_some(name)
}

fn verify_core(core: &str) {
    let mut full_lark = format!("{core}\n{SCHEMA_STUBS}\nstart: select_stmt");
    for (index, line) in core.lines().map(str::trim).enumerate() {
        if line.is_empty() || line.starts_with(['%', '|', '#']) || line.starts_with("//") {
            continue;
        }
        let name = declaration_name(line).unwrap_or_else(|| {
            panic!(
                "{CORE}:{}: expected a one-line declaration header",
                index + 1
            )
        });
        full_lark.push_str(" | ");
        full_lark.push_str(name);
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

#[cfg(not(test))]
fn main() {
    use std::{env, fs, path::Path};
    println!("cargo:rerun-if-changed={CORE}");
    let manifest = env::var_os("CARGO_MANIFEST_DIR").expect("missing Cargo manifest directory");
    let core = fs::read_to_string(Path::new(&manifest).join(CORE))
        .unwrap_or_else(|err| panic!("cannot read {CORE}: {err}"));
    verify_core(&core);
}

#[cfg(test)]
#[test]
fn verify_unreachable_declarations_with_attributes() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    verify_core(&format!("{core}\norphan[capture] : having_expr"));
    for invalid in ["missing_symbol", "/[abc/", "(having_expr"] {
        assert!(
            std::panic::catch_unwind(|| verify_core(&format!(
                "{core}\norphan[capture]: {invalid}"
            )))
            .is_err(),
            "accepted {invalid}"
        );
    }
}
