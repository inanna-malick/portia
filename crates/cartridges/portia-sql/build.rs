use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    Logger,
};

const CORE: &str = "../../../grammars/portable_sql_expr_core.lark";

const SCHEMA_STUBS: &str = r#"
select_stmt: K_SELECT result_column K_FROM table_name
table_name: "t"
column_name: "c"
qualifier_dot: any_name "."
physical_col: column_name | qualifier_dot column_name
catalog_wildcard: "*" | table_name "." "*"
IDENTIFIER: "name"
QUOTED_IDENT: "\"name\""
CAST_TYPE: "INTEGER" | "BOOLEAN"
temporal_prefix: "date("
temporal_end: ")"
expr: column_name
ord_expr: column_name
sc_ord_expr: column_name
proj_expr: column_name
sc_window: ranking_call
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

fn after_json(source: &str) -> Option<&str> {
    let mut values = serde_json::Deserializer::from_str(source).into_iter::<serde_json::Value>();
    values.next()?.ok()?;
    Some(&source[values.byte_offset()..])
}

fn line_structure(mut source: &str) -> Option<String> {
    let mut structure = String::new();
    while let Some(index) = source.find(['%', '/', '"', '<', '#']) {
        let (plain, tail) = source.split_at(index);
        structure.push_str(plain);
        if tail.starts_with('#') || tail.starts_with("//") {
            return Some(structure);
        }
        if let Some(keyword) = ["%llguidance", "%regex", "%json"]
            .into_iter()
            .find(|keyword| tail.starts_with(keyword))
        {
            if keyword == "%llguidance" {
                structure.push_str(keyword);
            }
            source = after_json(&tail[keyword.len()..])?;
        } else if let Some(rest) = tail.strip_prefix('%') {
            structure.push('%');
            source = rest;
            continue;
        } else if tail.starts_with('<') {
            source = tail.split_once('>')?.1;
        } else {
            let mut chars = tail.chars();
            let delimiter = chars.next()?;
            loop {
                match chars.next()? {
                    ch if ch == delimiter => break,
                    '\\' => {
                        chars.next()?;
                    }
                    _ => (),
                }
            }
            source = chars.as_str();
        }
        structure.push('@');
    }
    structure.push_str(source);
    Some(structure)
}

fn item_boundaries(line: &str) -> impl Iterator<Item = usize> + '_ {
    let mut depth = 0_usize;
    line.char_indices().filter_map(move |(index, ch)| {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ':' if depth == 0 => return Some(index),
            '%' if depth == 0 && !line[index..].starts_with("%if") => return Some(index),
            _ => (),
        }
        None
    })
}

fn rooted_name(source: &str) -> Result<Option<String>, &'static str> {
    let line = source.trim();
    if line.contains("%lark") {
        return Err("nested %lark blocks are not allowed in the flat SQL core");
    }
    if line.is_empty() {
        return Ok(None);
    }
    if let Some(options) = line.strip_prefix("%llguidance") {
        return (options == "@")
            .then_some(None)
            .ok_or("expected a single directive");
    }
    if let Some(body) = line
        .strip_prefix("%import")
        .or_else(|| line.strip_prefix("%ignore"))
        .or_else(|| line.strip_prefix('|'))
    {
        return (!body.contains("::") && item_boundaries(body).next().is_none())
            .then_some(None)
            .ok_or("expected one top-level item per line");
    }
    let line = line.trim_start_matches('!').trim_start_matches('?');
    let end = line
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-')))
        .unwrap_or(line.len());
    let (name, tail) = line.split_at(end);
    if name.is_empty() {
        return Err("invalid declaration name");
    }
    let (tail, parameterized) = match tail.trim_start().strip_prefix("::") {
        Some(parameter) => (
            parameter
                .trim_start()
                .strip_prefix('_')
                .ok_or("expected name::_ parameter header")?,
            true,
        ),
        None => (tail, false),
    };
    if tail.contains("::") {
        return Err("unexpected :: outside a name::_ parameter header");
    }
    let mut boundaries = item_boundaries(tail);
    let colon = boundaries
        .next()
        .filter(|&index| tail[index..].starts_with(':'))
        .ok_or("expected a one-line declaration header")?;
    if boundaries.next().is_some() {
        return Err("expected one top-level item per line");
    }
    let header = tail[..colon].trim();
    if let Some(attrs) = header.strip_prefix('[') {
        let attrs = attrs.strip_suffix(']').ok_or("invalid rule attributes")?;
        if attrs
            .split(',')
            .filter_map(|attr| attr.split_once('='))
            .any(|(key, value)| {
                key.trim() == "max_tokens" && value.trim().parse::<usize>() == Ok(0)
            })
        {
            return Err("max_tokens=0 elides the rule body");
        }
    } else if !header.is_empty() {
        return Err("invalid declaration header");
    }
    Ok(Some(if parameterized {
        format!("{name}::0")
    } else {
        name.into()
    }))
}

fn verify_core(core: &str) {
    let mut full_lark = format!("{core}\n{SCHEMA_STUBS}\nstart: select_stmt");
    for (index, line) in core.lines().enumerate() {
        let structure = line_structure(line);
        let name = structure
            .as_deref()
            .ok_or("invalid one-line literal")
            .and_then(rooted_name)
            .unwrap_or_else(|err| panic!("{CORE}:{}: {err}: {line}", index + 1));
        if let Some(name) = name {
            full_lark.push_str(" | ");
            full_lark.push_str(&name);
        }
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
#[path = "src/grammar_trie/lark/scoped_rules/bounded_layout.rs"]
mod bounded_layout;

#[cfg(not(test))]
fn main() {
    use std::{env, fs, path::Path};
    println!("cargo:rerun-if-changed={CORE}");
    let manifest = env::var_os("CARGO_MANIFEST_DIR").expect("missing Cargo manifest directory");
    let core = fs::read_to_string(Path::new(&manifest).join(CORE))
        .unwrap_or_else(|err| panic!("cannot read {CORE}: {err}"));
    verify_core(&core);
    println!("cargo:rerun-if-changed=src/grammar_trie/lark/scoped_rules/bounded_layout.rs");
    let mut bounded = String::new();
    bounded_layout::append(&core, "core_lit_", &mut bounded);
    let out = env::var_os("OUT_DIR").expect("missing Cargo build directory");
    fs::write(Path::new(&out).join("bounded_read.lark"), bounded).expect("write bounded SQL core");
}

#[cfg(test)]
#[test]
fn parameterized_declarations_are_rooted_at_zero() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    let declaration = r#"perm::_: "X" %if is_ones([0:3])"#;
    assert_eq!(
        rooted_name(declaration).unwrap().as_deref(),
        Some("perm::0")
    );
    verify_core(&format!("{core}\n{declaration}"));
    for invalid in [
        "other::_: missing_symbol %if is_ones([0:3])",
        "other::_: /[abc/ %if is_ones([0:3])",
        r#"perm::0: "X""#,
        r#"perm::_suffix: "X""#,
        "caller: (perm::0)",
        "caller: having_expr\n | (perm::0)",
    ] {
        assert!(
            std::panic::catch_unwind(|| verify_core(&format!("{core}\n{declaration}\n{invalid}")))
                .is_err(),
            "accepted {invalid}"
        );
    }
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

#[cfg(test)]
#[test]
fn directive_must_end_before_another_top_level_item() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    verify_core(&format!("{core}\n%llguidance {{\"no_forcing\": false}} // comment: ok\n%import common.DIGIT\n%ignore /[:%]/"));
    for combined in [
        "%llguidance {} orphan: missing_symbol",
        "%import common.DIGIT tb1_orphan: missing_symbol",
        "%ignore \"%:\" -> unused orphan: missing_symbol",
        "%import common.DIGIT %llguidance {}",
    ] {
        assert!(
            std::panic::catch_unwind(|| verify_core(&format!("{core}\n{combined}"))).is_err(),
            "accepted {combined}"
        );
    }
}

#[cfg(test)]
#[test]
fn rules_and_continuations_must_end_before_another_item() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    verify_core(&format!(
        "{core}\nmarker[capture=\"x]: y\"]: \"x: y\" -> label\n | /[a:]/ -> other // ignored: here"
    ));
    for probe in [
        "marker: \"x\" -> label orphan: missing_symbol",
        "marker: \"x\"\n | \"y\" -> label orphan: missing_symbol",
        "marker: \"x\" -> label %import common.DIGIT",
    ] {
        let source = format!("{core}\n{probe}");
        let error = std::panic::catch_unwind(|| verify_core(&source)).unwrap_err();
        let line = source.lines().last().unwrap();
        assert_eq!(
            error.downcast_ref::<String>().unwrap(),
            &format!(
                "{CORE}:{}: expected one top-level item per line: {line}",
                source.lines().count()
            )
        );
    }
}

#[cfg(test)]
#[test]
fn nested_lark_is_not_a_flat_core_item() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    verify_core(&format!("{core}\nprobe: \"%lark\" | /%lark/ // %lark"));
    let line = r#"probe: %lark { start: "ok" -> label orphan: missing_symbol -> ignored }"#;
    let source = format!("{core}\n{line}");
    let error = std::panic::catch_unwind(|| verify_core(&source)).unwrap_err();
    assert_eq!(
        error.downcast_ref::<String>().unwrap(),
        &format!(
            "{CORE}:{}: nested %lark blocks are not allowed in the flat SQL core: {line}",
            source.lines().count()
        )
    );
}

#[cfg(test)]
#[test]
fn zero_token_rules_must_not_hide_invalid_bodies() {
    let core = include_str!("../../../grammars/portable_sql_expr_core.lark");
    verify_core(&format!(
        "{core}\norphan[capture=\"max_tokens=0\", max_tokens=1]: \"x\""
    ));
    for declaration in [
        "orphan[max_tokens=0]: missing_symbol",
        "orphan[max_tokens=0]: /[abc/",
        "orphan[capture, max_tokens = +00]: \"x\"",
    ] {
        let error = std::panic::catch_unwind(|| verify_core(&format!("{core}\n{declaration}")))
            .unwrap_err();
        assert!(error
            .downcast_ref::<String>()
            .unwrap()
            .contains("max_tokens=0 elides the rule body"));
    }
}
