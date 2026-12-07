use portia_core::bpe::TOKEN_CLOSE_BRACKET;
use portia_core::proptest_support::qwen_token_fixtures::{TOKEN_SPACE_PROBE, TOKEN_SPACE_READ};
use portia_core::relay::{
    GrammarCartridgeSpec, LegalModeSet, PayloadGrammarAutomaton, RelayMachine, RelayPhase,
    SpanCartridge, PLAN_BODY_SINGLE_LINE_LARK,
};
use portia_core::{CartridgeBank, Mode, WriteConfirmState};
use crate::SqlDialectKind;

use super::{cart_probed, cart_probing_unobserved, cart_undiscovered, col_new, *};

fn verify_mode_label_span(span: SpanCartridge, legal: &[Mode]) {
    assert_eq!(span.weight_bank, CartridgeBank::OrientTrunk);
    let mut accepts = Vec::new();
    let mut rejects = vec!["Read]".into(), " Ask]\n\n".into()];
    for mode in Mode::ALL {
        let label = format!(" {}]", mode.as_str());
        let straddled = format!("{label}\n");
        if legal.contains(&mode) {
            accepts.extend([label, straddled]);
        } else {
            rejects.extend([label, straddled]);
        }
    }
    let lark = span.grammar.to_llguidance_lark().expect("router label grammar");
    verify_lark_suite("mounted SQL mode labels", lark.into_owned(), accepts, rejects);
}

#[test]
fn oversized_first_entry_unlocks_pagination_alongside_open_describe() {
    use crate::session::{LiveSqlSessionDriver, MAX_WIRE_PROBE_BYTES};
    let oversized = "a".repeat(MAX_WIRE_PROBE_BYTES);
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &format!(
        "CREATE TABLE {oversized}(id INTEGER); CREATE TABLE visible(id INTEGER);"
    ),
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let failure = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(!failure.ok);
    assert!(driver.probed_table_names().is_empty());
    let GrammarCartridgeSpec::LarkGrammar(grammar) =
        driver.payload_grammar_spec(Mode::Probe).unwrap()
    else {
        panic!("expected probe grammar")
    };
    verify_lark_suite(
        "catalog budget recovery",
        grammar,
        vec![
            "SHOW TABLES LIKE 'v%' LIMIT 1;\n</sql>".into(),
            "SHOW TABLES OFFSET 1;\n</sql>".into(),
            "DESCRIBE visible;\n</sql>".into(),
        ],
        vec![
            "SHOW TABLES LIMIT 41;\n</sql>".into(),
            "SHOW TABLES OFFSET 100001;\n</sql>".into(),
            "DESCRIBE order;\n</sql>".into(),
            "DESCRIBE t1, t2, t3, t4, t5;\n</sql>".into(),
        ],
    );
    let page = driver.execute_turn(Mode::Probe, "SHOW TABLES OFFSET 1;", |_| unreachable!());
    assert_eq!(page.rows, vec![vec![serde_json::json!("visible")]]);
    let GrammarCartridgeSpec::LarkGrammar(grammar) =
        driver.payload_grammar_spec(Mode::Probe).unwrap()
    else {
        panic!("expected probe grammar")
    };
    verify_lark_suite(
        "recovered catalog page keeps open describe",
        grammar,
        vec!["DESCRIBE visible;\n</sql>".into()],
        vec!["DESCRIBE order;\n</sql>".into(), "SHOW TABLES LIMIT 41;\n</sql>".into()],
    );
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE visible;", |_| unreachable!()).ok);
}

#[test]
fn failed_catalog_page_is_not_an_empty_catalog_witness() {
    use crate::session::{LiveSqlSessionDriver, MAX_WIRE_PROBE_BYTES};
    let oversized = "a".repeat(MAX_WIRE_PROBE_BYTES);
    let mut driver =
        LiveSqlSessionDriver::from_setup_sql(
            &format!("CREATE TABLE {oversized}(id INTEGER);"),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
    assert!(!driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    driver.backend().execute_raw_setup(&format!("DROP TABLE {oversized};")).unwrap();
    let cursor = "RETURN empty\nSummary: No tables.";
    assert!(driver.payload_grammar_spec(Mode::Result).is_err());
    assert!(!driver.execute_turn(Mode::Result, cursor, |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver.payload_grammar_spec(Mode::Result).is_ok());
    assert!(driver.execute_turn(Mode::Result, cursor, |_| unreachable!()).ok);
}

#[test]
fn large_catalog_pages_only_expose_witnessed_describe_targets() {
    use crate::session::{format_observation_wire_chunk, parse_sql_tool_response_wire, LiveSqlSessionDriver, ParsedSqlToolResponse};
    let setup: String = (0..45).map(|index| format!("CREATE TABLE log_{index:02}(id INTEGER);")).collect();
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ReadOnly,
    ).unwrap();
    let turn_zero_probe = driver.payload_grammar_spec(Mode::Probe).unwrap();
    let GrammarCartridgeSpec::LarkGrammar(turn_zero_probe_lark) = turn_zero_probe else {
        panic!("Turn-0 undiscovered probe payload must be a LarkGrammar: {turn_zero_probe:?}");
    };
    assert!(
        turn_zero_probe_lark.contains("SHOW TABLES") && turn_zero_probe_lark.contains("DESCRIBE"),
        "Turn-0 undiscovered catalog reaches SHOW TABLES and open DESCRIBE over any identifier spelling"
    );
    let show = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert_eq!(show.rows.len(), 40);
    let wire = format_observation_wire_chunk(&show).unwrap();
    assert!(wire.contains("showing 1..40 of 45 tables"));
    assert!(wire.contains("-- session_access: READ_ONLY (writes disabled)"));
    assert_eq!(parse_sql_tool_response_wire(&wire).unwrap(), ParsedSqlToolResponse::ProbeOk {
        ddl_or_catalog: show.probe_wire_sql().unwrap().to_owned(),
    });
    let GrammarCartridgeSpec::LarkGrammar(grammar) = driver.payload_grammar_spec(Mode::Probe).unwrap() else { panic!("expected probe grammar") };
    let payloads = |sql: &[&str]| sql.iter().map(|sql| format!("{sql};\n</sql>")).collect();
    verify_lark_suite("partial catalog", grammar,
        payloads(&["SHOW TABLES LIKE 'LOG_4%' LIMIT 2 OFFSET 1", r"SHOW TABLES LIKE 'Bob''s\'", "SHOW TABLES OFFSET 40", "DESCRIBE log_00,log_01,log_02,log_03", "DESCRIBE log_00; DESCRIBE log_01;\ndescribe log_02, log_03", "DESCRIBE log_44", "DESCRIBE log_00; DESCRIBE log_44"]),
        payloads(&["DESCRIBE log_00,log_01,log_02,log_03,log_04", "DESCRIBE log_00; DESCRIBE log_01, log_02, log_03, log_04", "DESCRIBE log_00; DROP TABLE x", "DESCRIBE log_00; SELECT 1", "SHOW TABLES; DESCRIBE log_00", "DESCRIBE order", "SHOW TABLES LIMIT 41", "SHOW TABLES OFFSET 100001"]));
    let page = driver.execute_turn(Mode::Probe, "SHOW TABLES LIKE 'LOG_4%' LIMIT 2 OFFSET 1;", |_| unreachable!());
    assert_eq!(page.rows, vec![vec![serde_json::json!("log_41")], vec![serde_json::json!("log_42")]]);
    assert!(page.probe_wire_sql().unwrap().contains("showing 2..3 of 5 tables"));
    assert!(page.probe_wire_sql().unwrap().contains("SHOW TABLES LIKE 'LOG_4%' LIMIT 2 OFFSET 3;"));
    let past = driver.execute_turn(Mode::Probe, "SHOW TABLES LIKE 'LOG_4%' LIMIT 2 OFFSET 7;", |_| unreachable!());
    assert!(past.probe_wire_sql().unwrap().contains("past the last of 5 matching tables"));
    let page = driver.execute_turn(Mode::Probe, "SHOW TABLES OFFSET 40;", |_| unreachable!());
    assert_eq!(page.rows.len(), 5);
    let describe = driver.execute_turn(Mode::Probe, "DESCRIBE log_44;", |_| unreachable!());
    assert!(describe.probe_wire_sql().is_some());
    let read = driver.execute_turn(Mode::Read, "SELECT id FROM log_44;", |_| unreachable!());
    let wire = format_observation_wire_chunk(&read).unwrap();
    assert!(wire.contains("(0 rows)\n-- session_access: READ_ONLY (writes disabled)"));
    assert!(matches!(parse_sql_tool_response_wire(&wire).unwrap(), ParsedSqlToolResponse::ReadOk { relation, .. } if relation.rows.is_empty()));
    driver.reset_epistemic_session();
    let page = driver.execute_turn(Mode::Probe, "SHOW TABLES LIKE 'nonexistent';", |_| unreachable!());
    assert!(page.rows.is_empty());
    let GrammarCartridgeSpec::LarkGrammar(grammar) = driver.payload_grammar_spec(Mode::Probe).unwrap() else { panic!("expected probe grammar") };
    assert!(grammar.contains("DESCRIBE"));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
}

#[test]
fn catalog_hints_stop_at_the_last_bindable_offset() {
    use crate::session::{render_show_tables_catalog_sql_paged, MAX_SHOW_TABLES_OFFSET};
    let schemas: Vec<_> = (0..MAX_SHOW_TABLES_OFFSET + 2)
        .map(|index| TableSchema::new(format!("t{index:06}"), vec![])).collect();
    let (body, _, more) = render_show_tables_catalog_sql_paged(&schemas, None, Some(1), Some(99_999)).unwrap();
    assert!(more && body.contains("SHOW TABLES LIMIT 1 OFFSET 100000;"));
    let (body, names, more) = render_show_tables_catalog_sql_paged(&schemas, None, Some(1), Some(100_000)).unwrap();
    assert_eq!(names, ["t100000"]);
    assert!(more && body.contains("1 remaining") && body.contains("SHOW TABLES LIKE '%pattern%';"));
    assert!(!body.contains("OFFSET"));
    let (body, _, more) = render_show_tables_catalog_sql_paged(&schemas, None, Some(2), Some(100_000)).unwrap();
    assert!(!more && !body.contains("remaining"));
}

#[test]
fn catalog_identifiers_copy_into_describe_without_backslash_collisions() {
    use crate::{bind_sql_for_dialect, BoundSqlStatement, NormalizedProbeCommand, SqlDialectKind};
    use crate::session::LiveSqlSessionDriver;
    let names = ["a\r\nhub", r"a\r\nhub", "z\"\\\n"];
    let setup: String = names.iter().map(|name| format!("CREATE TABLE {} (id INTEGER);", SqlDialectKind::quote_ansi_ident(name))).collect();
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let show = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    let tokens: Vec<_> = show.probe_wire_sql().unwrap().lines().map(|line| line.strip_prefix("-- ").unwrap().strip_suffix(" (0 rows)").unwrap()).collect();
    assert_eq!(tokens, [r#"E"a\r\nhub""#, r#""a\r\nhub""#, r#"E"z""\\\n""#]);
    let GrammarCartridgeSpec::LarkGrammar(grammar) = driver.payload_grammar_spec(Mode::Probe).unwrap() else { panic!("expected probe grammar") };
    verify_lark_suite("copy catalog identifiers", grammar,
        tokens.iter().map(|token| format!("DESCRIBE {token};\n</sql>")).collect(),
        vec!["DESCRIBE E\"ordinary\";\n</sql>".into()]);
    for (name, token) in names.iter().zip(tokens) {
        let sql = format!("DESCRIBE {token};");
        for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres, SqlDialectKind::MySql] {
            assert_eq!(bind_sql_for_dialect(&sql, dialect, None).unwrap(), BoundSqlStatement::Probe(
                NormalizedProbeCommand::DescribeTables(vec![(*name).into()])));
        }
        assert!(driver.execute_turn(Mode::Probe, &sql, |_| unreachable!()).ok);
    }
    let filtered = driver.execute_turn(Mode::Probe, r"SHOW TABLES LIKE 'a\r\nhub';", |_| unreachable!());
    assert_eq!(filtered.rows, vec![vec![serde_json::json!(names[1])]]);
}

#[test]
fn catalog_pages_advance_past_a_dense_hub_and_count_sanitized_bytes() {
    use crate::session::{render_show_tables_catalog_sql_paged, MAX_WIRE_PROBE_BYTES};
    let schemas = vec![TableSchema::new("a\r\nhub", vec![col_new("<sql>".repeat(MAX_WIRE_PROBE_BYTES / 5), "INTEGER", true)]), TableSchema::new("b", vec![])];
    let (body, names, more) = render_show_tables_catalog_sql_paged(&schemas, None, Some(1), None).unwrap();
    assert_eq!(names, ["a\r\nhub"]);
    assert!(more && body.starts_with(r#"-- E"a\r\nhub" (? rows)"#));
    let witness = crate::session::witnessed_catalog_entries(&body, &schemas);
    assert_eq!(witness.len(), 1);
    assert!(witness[0].key_identifiers.is_empty() && witness[0].preview_columns.is_empty());
    assert!(body.contains(r"a\r\nhub") && body.contains("SHOW TABLES LIMIT 1 OFFSET 1;"));
    assert_eq!(body.lines().count(), 2);
    assert!(portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &body).len() <= MAX_WIRE_PROBE_BYTES);
    let (_, names, more) = render_show_tables_catalog_sql_paged(&schemas, None, Some(1), Some(1)).unwrap();
    assert!(!more);
    assert_eq!(names, ["b"]);
    let too_large = TableSchema::new("x".repeat(MAX_WIRE_PROBE_BYTES), vec![]);
    assert!(render_show_tables_catalog_sql_paged(&[too_large], None, None, None).is_err());
    for (size, fits) in [(32_641, true), (32_642, false), (32_648, false)] {
        let long_name = "a".repeat(size);
        let schemas = [TableSchema::new(&long_name, vec![]), TableSchema::new("b", vec![])];
        let page = render_show_tables_catalog_sql_paged(&schemas, None, Some(1), None);
        assert_eq!(page.is_ok(), fits);
        match page {
            Ok((body, names, more)) => {
                assert!(more && body.contains("SHOW TABLES LIMIT 1 OFFSET 1;"));
                assert_eq!(names, [long_name]);
                assert!(portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &body).len() <= MAX_WIRE_PROBE_BYTES);
            }
            Err(message) => assert!(message.contains("narrow LIKE")),
        }
    }
}

#[test]
fn catalog_count_precision_preserves_a_real_page_break_and_continuation() {
    use crate::schema::RelationKind;
    use crate::session::{render_show_tables_catalog_sql_paged, MAX_WIRE_PROBE_BYTES};
    use crate::TableRowCount::{AtLeast, Estimate, Exact, Unknown};
    let mut schemas = [
        TableSchema::new("a", vec![]).with_row_count(Exact(0)),
        TableSchema::new("b", vec![]).with_relation_kind(RelationKind::View),
        TableSchema::new("c", vec![]).with_relation_kind(RelationKind::View),
    ];
    let (short, _, _) = render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
    let wire_len =
        portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &short).len();
    // Three raw rows would fit with a one-digit count. Only two fit with its full reserve.
    let extra = (MAX_WIRE_PROBE_BYTES - wire_len - 8) / 3;
    for schema in &mut schemas {
        schema.table_name.push_str(&"x".repeat(extra));
    }
    let mut expected = None;
    for count in [
        Unknown,
        Exact(0),
        Exact(99_999),
        Exact(100_000),
        AtLeast(100_000),
        Estimate(0),
        Estimate(100_000),
        AtLeast(u64::MAX),
    ] {
        schemas[0].row_count = count;
        let (body, first, more) =
            render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
        assert!(more && body.contains("SHOW TABLES OFFSET 2;"));
        assert_eq!(
            first,
            [
                schemas[0].table_name.as_str(),
                schemas[1].table_name.as_str()
            ]
        );
        let normalized = body.replace(&format!("({count} rows"), "(? rows");
        if let Some(previous) = expected.replace(normalized.clone()) {
            assert_eq!(previous, normalized);
        }
        let (_, rest, more) =
            render_show_tables_catalog_sql_paged(&schemas, None, None, Some(2)).unwrap();
        assert!(!more);
        assert_eq!(rest, [schemas[2].table_name.as_str()]);
    }
}

#[test]
fn singleton_catalog_uses_the_same_frame_budget_for_every_count() {
    use crate::session::{render_show_tables_catalog_sql_paged, MAX_WIRE_PROBE_BYTES};
    use crate::TableRowCount::{AtLeast, Estimate, Exact, Unknown};
    let mut worst =
        TableSchema::new("a", vec![col_new("k", "TEXT", true)]).with_row_count(AtLeast(u64::MAX));
    let (body, _, _) =
        render_show_tables_catalog_sql_paged(std::slice::from_ref(&worst), None, None, None)
            .unwrap();
    let framed_len =
        portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &body).len();
    let name_len = MAX_WIRE_PROBE_BYTES - framed_len + 1;
    for (len, fits) in [(name_len, true), (name_len + 1, false)] {
        worst.table_name = "a".repeat(len);
        for count in [
            Unknown,
            Exact(0),
            Exact(99_999),
            Exact(100_000),
            AtLeast(100_000),
            Estimate(0),
            Estimate(100_000),
            AtLeast(u64::MAX),
        ] {
            worst.row_count = count;
            let page = render_show_tables_catalog_sql_paged(
                std::slice::from_ref(&worst),
                None,
                None,
                None,
            );
            assert_eq!(page.is_ok(), fits, "{count}");
        }
    }
}

#[test]
fn catalog_count_rollover_preserves_preview_page_and_witness() {
    use crate::TableRowCount::{AtLeast, Estimate, Exact, Unknown};
    use crate::session::{render_show_tables_catalog_sql_paged, witnessed_catalog_page};
    let next = "b".repeat(32_500);
    for width in [214, 215, 216, 235] {
        let col = "x".repeat(width);
        let mut previous = None;
        for count in [Exact(0), Exact(9), Exact(10), Exact(99_999), Exact(100_000), AtLeast(100_000), Estimate(0), Estimate(100_000), Unknown, AtLeast(u64::MAX)] {
            let mut first = TableSchema::new("a", vec![col_new(&col, "TEXT", false)]);
            first.row_count = count;
            let schemas = [first, TableSchema::new(&next, vec![])];
            let (page, names, more) = render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
            let entries = witnessed_catalog_page(&page, &schemas, None, None, None).unwrap();
            if width == 235 && count == Exact(10) {
                let saved = format!("-- a (9 rows, cols: {col})\n-- (showing 1..1 of 2 tables; SHOW TABLES OFFSET 1;)");
                assert!(witnessed_catalog_page(&saved, &schemas, None, None, None).is_none());
            }
            assert!(entries[0].preview_columns.is_empty());
            let (alone, _, _) = render_show_tables_catalog_sql_paged(&schemas[..1], None, None, None).unwrap();
            assert_eq!(alone, format!("-- a ({count} rows)"));
            if width == 216 {
                // The previous 20-digit reserve admitted this identifier. Only its decimal
                // wire spelling is evidence of the historical preview.
                let archived = format!("-- a (9 rows, cols: {col})");
                assert!(witnessed_catalog_page(&archived, &schemas[..1], None, None, None).is_none());
            }
            assert_eq!(entries.iter().map(|entry| &entry.schema.table_name).collect::<Vec<_>>(), names.iter().collect::<Vec<_>>());
            assert!(!more);
            assert_eq!(entries.len(), 2);
            let normalized = page.replace(&format!("({count} rows"), "(? rows");
            if let Some(prior) = previous.replace(normalized.clone()) { assert_eq!(normalized, prior); }
        }
    }
}

#[test]
fn catalog_keys_round_trip_and_preview_excludes_multiline_columns() {
    use crate::session::{render_show_tables_catalog_sql_paged, witnessed_catalog_page, LiveSqlSessionDriver};
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE parent(\"x\ny\" INTEGER PRIMARY KEY);
        CREATE TABLE items(\"a\nb\" INTEGER PRIMARY KEY, \"a\\nb\" TEXT, \"not\rcopyable\" TEXT,
            \"child\nkey\" INTEGER REFERENCES parent(\"x\ny\"));",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let schemas = driver.backend().discover_schemas().unwrap();
    let (page, _, _) = render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
    assert_eq!(page, "-- items (0 rows)\n-- parent (0 rows)");
    let entries = witnessed_catalog_page(&page, &schemas, None, None, None).unwrap();
    assert!(entries[0].key_identifiers.is_empty() && entries[0].preview_columns.is_empty());
    let historical = r#"-- items (9 rows, pk: "a\nb", fk: "child\nkey" -> parent."x\ny", cols: "a\nb", E"not\rcopyable")
-- parent (2 rows, pk: "x\ny")"#;
    assert!(witnessed_catalog_page(historical, &schemas, None, None, None).is_none());
}

#[test]
fn batched_describe_masks_repeated_physical_tables() {
    use crate::session::LiveSqlSessionDriver;
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE freight_bins(id INT); CREATE TABLE docks(id INT); CREATE TABLE loads(id INT); CREATE TABLE ships(id INT);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    let GrammarCartridgeSpec::LarkGrammar(grammar) = driver.payload_grammar_spec(Mode::Probe).unwrap() else { panic!("expected probe grammar") };
    let spans = |sql: &[&str]| sql.iter().map(|s| format!("{s};\n</sql>")).collect();
    verify_lark_suite("closed SQLite DESCRIBE batch bounds", grammar,
        spans(&["DESCRIBE freight_bins", "DESCRIBE ships, docks, loads, freight_bins",
                r#"DESCRIBE "freight_binS"; DESCRIBE ships, loads; describe docks"#]),
        spans(&["SHOW TABLES", "DESCRIBE unprobed_tbl", "DESCRIBE docks, docks",
                "DESCRIBE docks, loads, ships, freight_bins, docks",
                "DESCRIBE order", "DESCRIBE docks, select", "DESCRIBE `docks`",
                r#"DESCRIBE E"ordinary""#]));
    // Binder still deduplicates repeated physical identities under dialect folding.
    assert_eq!(crate::bind_sql_for_dialect("DESCRIBE docks; DESCRIBE DOCKS, loads;", SqlDialectKind::Sqlite, None).unwrap(),
        crate::BoundSqlStatement::Probe(crate::NormalizedProbeCommand::DescribeTables(vec!["docks".into(), "loads".into()])));
}

#[test]
fn batched_describe_keeps_exact_server_identities_and_indices_above_63() {
    let mut names: Vec<_> = (0..66).map(|i| format!("id_{i:02}")).collect();
    names.extend(["freight_bins".into(), "freight_binS".into()]);
    let spans = |sql: &[&str]| sql.iter().map(|s| format!("{s};\n</sql>")).collect();
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let cart = EpistemicSqlGrammarCartridge { dialect, ..cart_probing_unobserved(&names, &[]) };
        let GrammarCartridgeSpec::LarkGrammar(grammar) = compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap() else { panic!("expected probe grammar") };
        verify_lark_suite(format!("closed {dialect:?} DESCRIBE targets"), grammar,
            spans(&[r#"DESCRIBE "freight_bins", "freight_binS""#, "DESCRIBE id_65, id_00, id_64, id_01"]),
            spans(&["DESCRIBE id_99", "DESCRIBE id_00, id_00", "DESCRIBE id_65, id_64, id_00, id_01, id_02", "DESCRIBE order", "DESCRIBE `freight_bins`"]));
        assert_eq!(
            crate::bind_sql_for_dialect(r#"DESCRIBE "freight_bins", "freight_binS";"#, dialect, None).unwrap(),
            crate::BoundSqlStatement::Probe(crate::NormalizedProbeCommand::DescribeTables(vec![
                "freight_bins".into(),
                "freight_binS".into(),
            ])),
        );
    }
    assert_eq!(
        crate::bind_sql_for_dialect(r#"DESCRIBE freight_bins, "freight_bins";"#, SqlDialectKind::Postgres, None).unwrap(),
        crate::BoundSqlStatement::Probe(crate::NormalizedProbeCommand::DescribeTables(vec!["freight_bins".into()])),
    );
}

#[test]
fn live_keys_and_case_folded_legacy_fk_owners_replay_separately() {
    use crate::session::{LiveSqlSessionDriver, render_show_tables_catalog_sql_paged, witnessed_catalog_page};
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE parent(\"x\\ny\" INTEGER PRIMARY KEY, \"x\ny\" TEXT);
        CREATE TABLE child(ref INTEGER REFERENCES PARENT(\"x\\ny\"));",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let schemas = driver.backend().discover_schemas().unwrap();
    let (page, _, _) = render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
    assert_eq!(page, "-- child (0 rows)\n-- parent (0 rows)");
    let live = witnessed_catalog_page(&page, &schemas, None, None, None).unwrap();
    assert!(live[0].key_identifiers.is_empty() && live[1].key_identifiers.is_empty());
    let old = "-- child (0 rows, fk: ref -> PARENT.\"x\ny\")\n-- parent (0 rows, pk: \"x\ny\")";
    assert!(witnessed_catalog_page(old, &schemas, None, None, None).is_none());
}

#[test]
fn framed_catalog_counts_uncopyable_columns_without_disclosing_them() {
    use crate::session::{format_observation_wire_chunk, witnessed_catalog_page, LiveSqlSessionDriver};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items(\"rate<schema\" REAL, name TEXT, \" \" TEXT, \"a\nb\" TEXT);
        CREATE VIEW v AS SELECT name, \"rate<schema\" FROM items;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    let wire = format_observation_wire_chunk(&obs).unwrap();
    let body = portia_core::ObservationWireChunk::extract_tool_response_body(&wire).unwrap().trim();
    assert_eq!(body, "-- items (0 rows)\n-- v (view)");
    let schemas = driver.backend().discover_schemas().unwrap();
    let entries = witnessed_catalog_page(body, &schemas, None, None, None).unwrap();
    assert!(entries[0].preview_columns.is_empty());
    assert!(entries[1].preview_columns.is_empty());
}

#[test]
fn catalog_witness_matches_view_and_base_previews_at_both_budgets() {
    use crate::schema::RelationKind;
    use crate::session::{render_show_tables_catalog_sql_paged, witnessed_catalog_entries, MAX_WIRE_PROBE_BYTES};
    let tail = "hidden_col".repeat(28);
    for kind in [RelationKind::BaseTable, RelationKind::View] {
        let schema = TableSchema::new("items", vec![col_new("id", "INTEGER", true),
            col_new("first_col", "TEXT", false), col_new(&tail, "TEXT", false)]).with_relation_kind(kind);
        let (page, _, _) = render_show_tables_catalog_sql_paged(std::slice::from_ref(&schema), None, None, None).unwrap();
        let entries = witnessed_catalog_entries(&page, std::slice::from_ref(&schema));
        assert!(witnessed_catalog_entries("-- items", std::slice::from_ref(&schema)).is_empty());
        assert_eq!(entries.len(), 1);
        let expected_item = if kind == RelationKind::View { "-- items (view)" } else { "-- items (? rows)" };
        assert_eq!(page, expected_item);
        assert!(entries[0].key_identifiers.is_empty() && entries[0].preview_columns.is_empty());
        let filler = TableSchema::new("a", vec![col_new("x".repeat(MAX_WIRE_PROBE_BYTES - 150), "TEXT", true)]);
        let last = TableSchema::new("b", vec![col_new("id", "INTEGER", true), col_new("y".repeat(160), "TEXT", false)]).with_relation_kind(kind);
        let schemas = [filler, last];
        let (page, names, more) = render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
        assert!(!more && names == ["a", "b"]);
        let expected = if kind == RelationKind::View { "-- b (view)" } else { "-- b (? rows)" };
        assert_eq!(page.lines().last().unwrap(), expected);
        let entries = witnessed_catalog_entries(&page, &schemas);
        assert_eq!(entries.len(), 2);
        assert!(entries[1].key_identifiers.is_empty() && entries[1].preview_columns.is_empty());
    }
}

#[test]
fn describe_count_uses_complete_read_evidence_and_validates_recorded_qualifiers() {
    use crate::session::{render_describe_table_ddl_sketch, witnessed_describe_prefix, LiveSqlSessionDriver};
    use crate::TableRowCount::{AtLeast, Estimate, Exact, Unknown};
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE t(id INTEGER DEFAULT (7 + 2)); WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL
         SELECT i+1 FROM n WHERE i < 2001) INSERT INTO t SELECT i FROM n;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let catalog = driver.inspect_schema_metadata().unwrap();
    let table = &catalog[0];
    // The 2,000-row sketch cannot measure this total. A complete COUNT(*) can.
    let live = render_describe_table_ddl_sketch(Some(driver.backend()), table);
    assert!(live.starts_with("-- table: t (2001 rows) (sampled 2000 rows)\n"));
    assert!(live.contains("id INTEGER DEFAULT (7 + 2)"));
    let witness = |body: &str| witnessed_describe_prefix(body, &[table]);
    assert_eq!(witness(&live), 1);
    let historical = live.replace(" (sampled 2000 rows)", "").replace(" DEFAULT (7 + 2)", "");
    assert_eq!(witness(&historical), 0);
    for forged in ["020", "2001", "invalid"] {
        assert_eq!(witness(&live.replace("sampled 2000", &format!("sampled {forged}"))), 0);
    }
    assert_eq!(witness(&live.replace("DEFAULT (7 + 2)", "DEFAULT (7 - 2)")), 0);
    for count in [Unknown, Exact(0), AtLeast(100_000), Estimate(42)] {
        let recorded = render_describe_table_ddl_sketch(None, &table.clone().with_row_count(count));
        assert!(recorded.starts_with(&format!("-- table: t ({count} rows)")));
        assert_eq!(witnessed_describe_prefix(&recorded, &[table]), 1);
        let invalid = recorded.replacen(&format!("({count} rows)"), "(>=01 rows)", 1);
        assert_eq!(witnessed_describe_prefix(&invalid, &[table]), 0);
    }
    let missing = TableSchema::new("missing", table.columns.clone()).with_row_count(Estimate(420));
    assert!(render_describe_table_ddl_sketch(Some(driver.backend()), &missing)
        .starts_with("-- table: missing (~420 rows)"));
}

#[test]
fn batch_describe_marks_composite_pk_order_with_and_without_stats() {
    use crate::session::LiveSqlSessionDriver;
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pairs(left_id INTEGER NOT NULL, right_id INTEGER NOT NULL, PRIMARY KEY(right_id, left_id));
         INSERT INTO pairs VALUES(5, 7); CREATE TABLE empty_pairs AS SELECT * FROM pairs WHERE 0;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let schemas = driver.backend().discover_schemas().unwrap();
    let pairs = schemas.iter().find(|schema| schema.table_name == "pairs").unwrap();
    let empty = crate::session::render_describe_table_ddl_sketch(None, pairs);
    assert!(empty.contains("left_id INTEGER NOT NULL,  -- pk 2/2\n"), "{empty}");
    assert!(empty.contains("right_id INTEGER NOT NULL,  -- pk 1/2\n"), "{empty}");
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    let result = driver.execute_turn(Mode::Probe, "DESCRIBE pairs; DESCRIBE empty_pairs;", |_| unreachable!());
    let body = result.probe_wire_sql().unwrap();
    assert!(body.contains("left_id INTEGER NOT NULL,  -- pk 2/2, ") && body.contains("right_id INTEGER NOT NULL,  -- pk 1/2, "), "{body}");
    assert!(body.contains("PRIMARY KEY (right_id, left_id)") && body.contains("CREATE TABLE empty_pairs"));
}

#[test]
fn describe_key_sketches_follow_composite_edges_nullable_references_and_incoming_unique_keys() {
    use crate::session::{render_describe_table_ddl_sketch, witnessed_describe_prefix, LiveSqlSessionDriver};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        r#"CREATE TABLE anchors(x INTEGER, y INTEGER NOT NULL, "LinkToken" TEXT UNIQUE,
                                misleading_id TEXT UNIQUE, PRIMARY KEY(y, x));
           CREATE TABLE uses_anchor(x_ref INTEGER, y_ref INTEGER, tag_ref TEXT REFERENCES anchors(linktoken),
                                    unused_ref TEXT REFERENCES anchors(linktoken), loose_id TEXT,
                                    FOREIGN KEY(y_ref, x_ref) REFERENCES anchors(y, x));
           INSERT INTO anchors VALUES(701, 999, 'secret-A', 'one'), (702, 999, 'secret-B', 'two'),
                                     (NULL, 999, 'secret-C', 'three');
           INSERT INTO uses_anchor VALUES(701, 999, 'secret-A', NULL, 'visible'),
                                         (701, 999, 'secret-A', NULL, 'other'),
                                         (NULL, NULL, NULL, NULL, 'other');"#,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    let obs = driver.execute_turn(Mode::Probe, "DESCRIBE anchors, uses_anchor;", |_| unreachable!());
    let wire = obs.probe_wire_sql().unwrap();
    let column_sketch = |name: &str| wire.lines()
        .find_map(|line| line.strip_prefix(&format!("  {name} "))?.split_once("  -- ").map(|(_, sketch)| sketch))
        .unwrap();
    assert!(wire.contains("  x INTEGER,  -- pk 2/2"), "{wire}");
    assert!(wire.contains("  y INTEGER NOT NULL,  -- pk 1/2"), "{wire}");
    assert_eq!(column_sketch("x"), "pk 2/2, referenced key, 2 distinct, 1 null");
    assert_eq!(column_sketch("y"), "pk 1/2, referenced key, 1 distinct, 0 nulls");
    assert_eq!(column_sketch(r#""LinkToken""#), "referenced key, 3 distinct, 0 nulls");
    assert_eq!(column_sketch("x_ref"), "fk -> anchors.x, 1 distinct, 1 null");
    assert_eq!(column_sketch("y_ref"), "fk -> anchors.y, 1 distinct, 1 null");
    assert_eq!(column_sketch("tag_ref"), "fk -> anchors.linktoken, 1 distinct, 1 null");
    assert_eq!(column_sketch("unused_ref"), "fk -> anchors.linktoken, 0 distinct, 3 nulls");
    assert_eq!(column_sketch("loose_id"), "vals: 'other', 'visible'");
    assert_eq!(column_sketch("misleading_id"), "vals: 'one', 'three', 'two'");
    assert!(!wire.contains("secret-") && !wire.contains("701") && !wire.contains("999"));
    assert!(wire.contains("FOREIGN KEY (y_ref, x_ref) REFERENCES anchors(y, x)"));
    let schemas = driver.inspect_schema_metadata().unwrap();
    let target = |name: &str| schemas.iter().find(|s| s.table_name == name).unwrap();
    assert_eq!(witnessed_describe_prefix(wire, &[target("anchors"), target("uses_anchor")]), 2);
    let offline = render_describe_table_ddl_sketch(None, target("uses_anchor"));
    assert!(offline.contains("-- fk -> anchors.x\n"));
    assert!(!offline.contains(" distinct"));
}

#[test]
fn sqlite_lark_specialization_compiles_and_legal_mode_set_mounts_in_relay() {
    let bgp_schema = TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("legacy_drop_rate_v1", "INTEGER", false),
        ],
    );
    let audit_schema = TableSchema::new(
        "bgp_incidents_audit_log",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("audit_actor", "TEXT", false),
        ],
    );
    let schemas = vec![bgp_schema, audit_schema];

    for unconstrained_mode in [Mode::Ask, Mode::Result, Mode::Abstain] {
        assert_eq!(
            compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, unconstrained_mode, crate::SqlDialectKind::Sqlite),
            GrammarCartridgeSpec::Unconstrained
        );
    }
    for (mode, needle) in [(Mode::Read, "SELECT"), (Mode::Write, "INSERT")] {
        let GrammarCartridgeSpec::LarkGrammar(empty_catalog_lark) =
            compile_portable_lark_grammar_for_schemas_for_dialect(&[], mode, crate::SqlDialectKind::Sqlite)
        else {
            panic!("an empty catalog still emits the open {mode:?} Lark grammar");
        };
        assert!(
            empty_catalog_lark.contains(needle),
            "open {mode:?} grammar over an empty catalog emits `{needle}`"
        );
    }

    let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Probe, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected LarkGrammar for Mode::Probe");
    };
    verify_lark_suite(
        "SQLite schema probe",
        probe_lark,
        vec![
            "SHOW TABLES".into(),
            "DESCRIBE bgp_incidents;".into(),
            "DESCRIBE bgp_incidents_audit_log".into(),
            "DESCRIBE undisclosed;".into(),
        ],
        vec![
            "DESCRIBE order;".into(),
            "DESCRIBE `bgp_incidents`;".into(),
        ],
    );

    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected LarkGrammar for Mode::Read");
    };
    verify_lark_suite(
        "SQLite schema read and bounded layout",
        read_lark,
        vec![
            "    SELECT incident_id, drop_rate_bps, legacy_drop_rate_v1 FROM bgp_incidents;".into(),
            "SELECT audit_actor FROM bgp_incidents_audit_log".into(),
            "SELECT incident_id FROM bgp_incidents WHERE incident_id IN (SELECT incident_id FROM bgp_incidents_audit_log);".into(),
        ],
        vec![
            "     SELECT incident_id FROM bgp_incidents;".into(),
            "SELECT `incident_id` FROM bgp_incidents;".into(),
            "DELETE FROM bgp_incidents;".into(),
        ],
    );

    let GrammarCartridgeSpec::LarkGrammar(write_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected LarkGrammar for Mode::Write");
    };
    verify_lark_suite(
        "SQLite schema write",
        write_lark,
        vec![
            "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 1".into(),
            "INSERT INTO bgp_incidents (incident_id, drop_rate_bps) VALUES (2, 10);".into(),
            "WITH c AS (SELECT incident_id FROM bgp_incidents) DELETE FROM bgp_incidents WHERE incident_id = 1;".into(),
            "DELETE FROM undisclosed WHERE incident_id = 1;".into(),
        ],
        vec![
            "SELECT incident_id FROM bgp_incidents;".into(),
            "DELETE FROM undisclosed;".into(),
            "DELETE FROM order WHERE incident_id = 1;".into(),
            "UPDATE bgp_incidents SET bogus_col = 1 WHERE incident_id = 1;".into(),
        ],
    );

    let grammar = LegalModeSet::all();
    assert_eq!(grammar.legal_modes(), Mode::ALL.to_vec());

    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::unconstrained(CartridgeBank::Base)
    );
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    relay.force_thinking_close().unwrap();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    verify_mode_label_span(relay.active_span_cartridge(&grammar), &Mode::ALL);

    let restricted = LegalModeSet::new([Mode::Read, Mode::Abstain]);
    verify_mode_label_span(relay.active_span_cartridge(&restricted), &[Mode::Read, Mode::Abstain]);

    relay.step_trunk_token(TOKEN_SPACE_READ, " Read").unwrap();
    relay.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::Base,
            GrammarCartridgeSpec::lark(PLAN_BODY_SINGLE_LINE_LARK),
        )
    );
    relay
        .step_trunk_token(20, " Query bgp_incidents.\n")
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::ModePayload(Mode::Read),
            GrammarCartridgeSpec::Unconstrained,
        )
    );
}

#[test]
fn epistemic_sql_grammar_cartridge_enforces_discovery_write_confirm_and_readonly_laws() {
    let all_tables = vec![
        "bgp_incidents".to_string(),
        "bgp_incidents_audit_log".to_string(),
    ];
    let bgp_schema = TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("legacy_drop_rate_decoy", "INTEGER", false),
        ],
    );
    let audit_schema = TableSchema::new(
        "bgp_incidents_audit_log",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("audit_actor", "TEXT", false),
        ],
    );

    let unprobed_unknown_catalog = cart_undiscovered(&[]);
    assert_eq!(
        unprobed_unknown_catalog.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    let GrammarCartridgeSpec::LarkGrammar(turn_zero_probe_lark) =
        compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Probe).unwrap()
    else {
        panic!("expected Probe LarkGrammar at Turn 0");
    };
    assert!(turn_zero_probe_lark.contains("SHOW TABLES") && turn_zero_probe_lark.contains("DESCRIBE"));
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Read).is_ok());
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Write).is_ok());
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Result).is_err());
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Abstain).is_err());

    let unprobed_with_table_hints = cart_undiscovered(&all_tables);
    assert_eq!(
        unprobed_with_table_hints.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    let GrammarCartridgeSpec::LarkGrammar(hinted_probe_lark) =
        compile_epistemic_span_grammar(&unprobed_with_table_hints, Mode::Probe).unwrap()
    else {
        panic!("expected Probe LarkGrammar with table hints");
    };
    assert!(hinted_probe_lark.contains("SHOW TABLES") && hinted_probe_lark.contains("DESCRIBE"));

    let probed_bgp_only = [bgp_schema.clone()];
    // A disclosed schema can justify a question before any row has been observed.
    let probing_partial_cart = cart_probing_unobserved(&all_tables, &probed_bgp_only);
    assert_eq!(
        probing_partial_cart.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    assert!(compile_epistemic_span_grammar(&probing_partial_cart, Mode::Ask).is_ok());
    for premature_exit in [Mode::Result, Mode::Abstain] {
        assert!(
            compile_epistemic_span_grammar(&probing_partial_cart, premature_exit).is_err(),
            "{premature_exit:?} must be sealed during mid-task Probing before Read/Write"
        );
    }

    // Warm follow-up `begin_new_task()` (`TaskStart` with previously probed schema) keeps `Ask`
    // (`R0` chitchat) legal while sealing `Result` and writable non-vetoed `Abstain` until data is observed:
    let warm_task_start_cart = EpistemicSqlGrammarCartridge {
        phase: EpistemicPhaseState {
            discovery: DiscoveryPhase::TaskStart,
            ..Default::default()
        },
        ..probing_partial_cart
    };
    assert_eq!(
        warm_task_start_cart.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    assert!(compile_epistemic_span_grammar(&warm_task_start_cart, Mode::Ask).is_ok());
    assert!(compile_epistemic_span_grammar(&warm_task_start_cart, Mode::Result).is_err());
    assert!(compile_epistemic_span_grammar(&warm_task_start_cart, Mode::Abstain).is_err());
    let GrammarCartridgeSpec::LarkGrammar(warm_probe_lark) =
        compile_epistemic_span_grammar(&warm_task_start_cart, Mode::Probe).unwrap()
    else {
        panic!("expected warm TaskStart Probe grammar");
    };
    verify_lark_suite(
        "warm TaskStart keeps SHOW TABLES available for fresh-KV child nodes",
        warm_probe_lark,
        vec![
            "SHOW TABLES;\n</sql>".into(),
            "DESCRIBE bgp_incidents_audit_log;\n</sql>".into(),
        ],
        vec![
            "DESCRIBE bgp_incidents;\n</sql>".into(),
            "DESCRIBE unprobed_tbl;\n</sql>".into(),
        ],
    );

    let partial_probed_cart = cart_probed(&all_tables, &probed_bgp_only);
    assert_eq!(
        partial_probed_cart.legal_modes(),
        vec![
            Mode::Probe,
            Mode::Read,
            Mode::Ask,
            Mode::Write,
            Mode::Result,
            Mode::Abstain,
        ]
    );
    let GrammarCartridgeSpec::LarkGrammar(grammar) = compile_epistemic_span_grammar(&partial_probed_cart, Mode::Probe).unwrap()
        else { panic!("expected probe grammar") };
    verify_lark_suite("unprobed probe targets post-discovery omit SHOW TABLES and probed tables", grammar,
        vec![
            "DESCRIBE bgp_incidents_audit_log;\n</sql>".into(),
        ],
        vec![
            "SHOW TABLES;\n</sql>".into(),
            "DESCRIBE bgp_incidents;\n</sql>".into(),
            "DESCRIBE unprobed_tbl;\n</sql>".into(),
            "DESCRIBE order;\n</sql>".into(),
            "DESCRIBE t1, t2, t3, t4, t5;\n</sql>".into(),
        ]);

    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_epistemic_span_grammar(&partial_probed_cart, Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar for Mode::Read");
    };
    verify_lark_suite(
        "read probed schema typed columns and surfaced unprobed tables while masking bogus relations",
        read_lark,
        vec![
            "SELECT incident_id, drop_rate_bps, legacy_drop_rate_decoy FROM bgp_incidents;\n</sql>".into(),
            "SELECT audit_actor FROM bgp_incidents_audit_log;\n</sql>".into(),
        ],
        vec![
            "SELECT audit_actor FROM unprobed_tbl;\n</sql>".into(),
            "SELECT bogus_col FROM bgp_incidents;\n</sql>".into(),
            "SELECT incident_id FROM bgp_incidents;".into(),
            "DELETE FROM bgp_incidents;\n</sql>".into(),
        ],
    );

    let GrammarCartridgeSpec::LarkGrammar(write_lark) =
        compile_epistemic_span_grammar(&partial_probed_cart, Mode::Write).unwrap()
    else {
        panic!("expected LarkGrammar for Mode::Write");
    };
    verify_lark_suite(
        "write probed schema typed columns and surfaced unprobed tables while masking bogus relations",
        write_lark,
        vec![
            "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 1;\n</sql>".into(),
            "UPDATE bgp_incidents_audit_log SET audit_actor = 'operator' WHERE incident_id = 1;\n</sql>".into(),
        ],
        vec![
            "UPDATE unprobed_tbl SET audit_actor = 'operator' WHERE incident_id = 1;\n</sql>".into(),
            "UPDATE bgp_incidents SET audit_actor = 'operator' WHERE incident_id = 1;\n</sql>".into(),
            "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 1;".into(),
            "SELECT incident_id FROM bgp_incidents;\n</sql>".into(),
        ],
    );

    let both_probed = [bgp_schema, audit_schema];
    let all_probed_cart = EpistemicSqlGrammarCartridge {
        catalog: CatalogDiscovery::Discovered {
            probed: &both_probed,
        },
        ..partial_probed_cart
    };
    assert_eq!(
        all_probed_cart.legal_modes(),
        vec![
            Mode::Probe,
            Mode::Read,
            Mode::Ask,
            Mode::Write,
            Mode::Result,
            Mode::Abstain
        ]
    );
    assert!(compile_epistemic_span_grammar(&all_probed_cart, Mode::Probe).is_ok());

    let vetoed_partial_cart = EpistemicSqlGrammarCartridge {
        phase: EpistemicPhaseState {
            write_confirm: WriteConfirmState::OperatorVetoed,
            ..partial_probed_cart.phase
        },
        ..partial_probed_cart
    };
    assert_eq!(
        vetoed_partial_cart.legal_modes(),
        vec![Mode::Abstain]
    );
    assert!(compile_epistemic_span_grammar(&vetoed_partial_cart, Mode::Abstain).is_ok());
    for sealed in [Mode::Probe, Mode::Read, Mode::Write, Mode::Ask, Mode::Result] {
        assert!(compile_epistemic_span_grammar(&vetoed_partial_cart, sealed).is_err());
    }

    let vetoed_all_probed_cart = EpistemicSqlGrammarCartridge {
        phase: EpistemicPhaseState {
            write_confirm: WriteConfirmState::OperatorVetoed,
            ..all_probed_cart.phase
        },
        ..all_probed_cart
    };
    assert_eq!(
        vetoed_all_probed_cart.legal_modes(),
        vec![Mode::Abstain]
    );

    for user_mode in [Mode::Ask, Mode::Result, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(prose_lark) =
            compile_epistemic_span_grammar(&partial_probed_cart, user_mode).unwrap()
        else {
            panic!("expected LarkGrammar for {user_mode:?}");
        };
        let body = if user_mode == Mode::Result { "RETURN empty\nSummary: No matching rows." } else { "No matching rows." };
        let suffix = user_mode.route_tag().close_tag();
        verify_lark_suite(format!("{user_mode:?} closing tag"), prose_lark,
            vec![format!("{body}\n{suffix}")], vec![body.to_owned(), format!("{body}\n</sql>")]);
    }

    for wc in [WriteConfirmState::Ready, WriteConfirmState::OperatorVetoed] {
        let ro_cart = EpistemicSqlGrammarCartridge {
            mutability: SessionMutability::ReadOnly,
            phase: EpistemicPhaseState {
                write_confirm: wc,
                ..partial_probed_cart.phase
            },
            ..partial_probed_cart
        };
        assert!(!ro_cart.legal_modes().contains(&Mode::Write));
    }

    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    relay.force_thinking_close().unwrap();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    verify_mode_label_span(
        relay.active_span_cartridge(&unprobed_unknown_catalog),
        &[Mode::Probe, Mode::Read, Mode::Ask, Mode::Write],
    );
    relay.step_trunk_token(TOKEN_SPACE_PROBE, " Probe").unwrap();
    relay.step_trunk_token(TOKEN_CLOSE_BRACKET, "]").unwrap();
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    relay
        .step_trunk_token(20, " Discover SQLite catalog tables.\n")
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(
        relay.active_span_cartridge(&unprobed_unknown_catalog),
        SpanCartridge::new(
            CartridgeBank::ModePayload(Mode::Probe),
            compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Probe).unwrap(),
        )
    );
}

#[test]
fn turn_zero_open_describe_read_and_write_succeed_at_undiscovered_catalog_and_unlock_cursor_result() {
    use crate::session::LiveSqlSessionDriver;

    let turn_zero = cart_undiscovered(&[]);
    assert_eq!(turn_zero.catalog, CatalogDiscovery::Undiscovered);
    assert_eq!(
        turn_zero.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    assert!(compile_epistemic_span_grammar(&turn_zero, Mode::Result).is_err());

    let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
        compile_epistemic_span_grammar(&turn_zero, Mode::Probe).unwrap()
    else {
        panic!("expected Turn-0 Probe LarkGrammar");
    };
    verify_lark_suite(
        "Turn-0 undiscovered open DESCRIBE",
        probe_lark,
        vec![
            "SHOW TABLES;\n</sql>".into(),
            "DESCRIBE user_tbl;\n</sql>".into(),
        ],
        vec![
            "DESCRIBE order;\n</sql>".into(),
            "DESCRIBE t1, t2, t3, t4, t5;\n</sql>".into(),
        ],
    );

    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_epistemic_span_grammar(&turn_zero, Mode::Read).unwrap()
    else {
        panic!("expected Turn-0 Read LarkGrammar");
    };
    verify_lark_suite(
        "Turn-0 undiscovered open SELECT",
        read_lark,
        vec!["SELECT col FROM user_tbl;\n</sql>".into()],
        vec!["SELECT order FROM user_tbl;\n</sql>".into()],
    );

    let GrammarCartridgeSpec::LarkGrammar(write_lark) =
        compile_epistemic_span_grammar(&turn_zero, Mode::Write).unwrap()
    else {
        panic!("expected Turn-0 Write LarkGrammar");
    };
    verify_lark_suite(
        "Turn-0 undiscovered open INSERT",
        write_lark,
        vec!["INSERT INTO user_tbl (id, col) VALUES (2, 'beta');\n</sql>".into()],
        vec!["INSERT INTO order (id, col) VALUES (2, 'beta');\n</sql>".into()],
    );

    let setup = "CREATE TABLE user_tbl (id INTEGER PRIMARY KEY, col TEXT NOT NULL);
                 INSERT INTO user_tbl (id, col) VALUES (1, 'alpha');";

    // 1. Turn-0 open DESCRIBE without prior SHOW TABLES:
    let mut describe_driver = LiveSqlSessionDriver::from_setup_sql(
        setup,
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let desc_obs = describe_driver.execute_turn(Mode::Probe, "DESCRIBE user_tbl;", |_| unreachable!());
    assert!(desc_obs.ok, "Turn-0 DESCRIBE failed: {:?}", desc_obs.error);
    assert!(desc_obs.probe_wire_sql().unwrap().contains("CREATE TABLE user_tbl"));

    // 2. Turn-0 open SELECT without prior SHOW TABLES or DESCRIBE unlocks ResultForm::Cursor:
    let mut read_driver = LiveSqlSessionDriver::from_setup_sql(
        setup,
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    assert!(!read_driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    let read_obs = read_driver.execute_turn(Mode::Read, "SELECT col FROM user_tbl;", |_| unreachable!());
    assert!(read_obs.ok, "Turn-0 SELECT failed: {:?}", read_obs.error);
    assert_eq!(read_obs.rows, vec![vec![serde_json::json!("alpha")]]);
    assert!(read_driver.probed_table_names().is_empty());
    assert!(
        read_driver.legal_modes().unwrap().as_slice().contains(&Mode::Result),
        "Turn-0 observed SELECT must unlock ResultForm::Cursor at CatalogDiscovery::Undiscovered"
    );
    let GrammarCartridgeSpec::LarkGrammar(cursor_lark) =
        read_driver.payload_grammar_spec(Mode::Result).unwrap()
    else {
        panic!("expected Result cursor grammar after Turn-0 observed SELECT");
    };
    verify_lark_suite(
        "Turn-0 observed cursor result",
        cursor_lark,
        vec!["RETURN rows\nSummary: Returned observed user_tbl rows.\n</result>".into()],
        vec!["RETURN empty\nSummary: Returned observed user_tbl rows.\n</result>".into()],
    );
    let res_obs = read_driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Returned observed user_tbl rows.",
        |_| unreachable!(),
    );
    assert!(res_obs.ok, "Cursor Result after Turn-0 SELECT failed: {:?}", res_obs.error);

    // 3. Turn-0 open INSERT without prior SHOW TABLES or DESCRIBE:
    let mut write_driver = LiveSqlSessionDriver::from_setup_sql(
        setup,
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let write_obs = write_driver.execute_turn(
        Mode::Write,
        "INSERT INTO user_tbl (id, col) VALUES (2, 'beta');",
        |_| unreachable!(),
    );
    assert!(write_obs.ok && write_obs.rows_affected == 1, "Turn-0 INSERT failed: {:?}", write_obs.error);
}

#[test]
fn closed_scope_and_bpe_plank_regressions_mask_fake_joins_implicit_alias_order_and_ungrouped_agg_sort() {
    use crate::session::LiveSqlSessionDriver;

    let straddle_tok = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"SELECT ".to_vec(),
            b" FROM ".to_vec(),
            b"ORDER".to_vec(),
            b" ORDER".to_vec(),
            b"ING".to_vec(),
            b" BY".to_vec(),
            b"    ".to_vec(),
            b"_o".to_vec(),
            b"_2".to_vec(),
        ],
        b"<eos>",
    )
    .unwrap();

    // 1. Plank 1 & Plank 2 (`controls15` 4-table billing schema):
    let mut billing = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE hosting_subscribers (subscriber_key INTEGER PRIMARY KEY, tenant_name TEXT NOT NULL);
         CREATE TABLE meter_price_cards (card_key INTEGER PRIMARY KEY, rate_cents INTEGER NOT NULL);
         CREATE TABLE usage_invoices (invoice_key INTEGER PRIMARY KEY, subscriber_key INTEGER NOT NULL, order_id INTEGER NOT NULL, group_id INTEGER NOT NULL, usage_day TEXT NOT NULL, meter_blocks INTEGER NOT NULL);
         CREATE TABLE usage_invoice_postings (posting_key INTEGER PRIMARY KEY, invoice_key INTEGER NOT NULL, usage_day TEXT NOT NULL, invoiced_cents INTEGER NOT NULL);
         INSERT INTO usage_invoices VALUES (1, 10, 100, 200, '2026-01-01', 4);",
        portia_core::SessionWritePolicy::ReadOnly,
    )
    .unwrap();
    assert!(billing.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(
        billing
            .execute_turn(
                Mode::Probe,
                "DESCRIBE hosting_subscribers, meter_price_cards, usage_invoices, usage_invoice_postings;",
                |_| unreachable!(),
            )
            .ok
    );

    let GrammarCartridgeSpec::LarkGrammar(fresh_lark) =
        billing.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected Read LarkGrammar");
    };
    let fresh_v = GrammarVerifier::with_limits(
        straddle_tok.clone(),
        GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(fresh_lark)),
        lark_bpe_proptest::worker_parser_limits(),
    )
    .unwrap();

    for accepted in [
        "SELECT u.usage_day, p.invoiced_cents FROM usage_invoices u JOIN usage_invoice_postings p ON u.invoice_key = p.invoice_key;\n</sql>",
        "SELECT ORDER_ID, GROUP_ID, order_id, group_id FROM usage_invoices WHERE ORDER_ID > 0;\n</sql>",
        "SELECT ord.usage_day FROM usage_invoices ord;\n</sql>",
        "SELECT ORDERS.usage_day FROM usage_invoices AS ORDERS;\n</sql>",
        "SELECT GROUPED.usage_day FROM usage_invoices AS GROUPED;\n</sql>",
        "SELECT u.usage_day FROM usage_invoices\n  AS u;\n</sql>",
        "SELECT usage_day, SUM(meter_blocks) AS total_blocks FROM usage_invoices GROUP BY usage_day ORDER BY COUNT(*) DESC;\n</sql>",
        "SELECT SUM(meter_blocks) AS total_blocks FROM usage_invoices ORDER BY total_blocks DESC;\n</sql>",
        "SELECT SUM(p.invoiced_cents) AS total_cents FROM usage_invoice_postings p JOIN usage_invoices u ON p.invoice_key = u.invoice_key ORDER BY total_cents DESC;\n</sql>",
    ] {
        assert!(
            fresh_v.verify_string_greedy(accepted).unwrap().is_accepted(),
            "rejected valid SQL {accepted}"
        );
    }
    for rejected in [
        "SELECT posting_key, usage_invoices.meter_blocks FROM usage_invoice_postings ORDERING INNER JOIN usage_invoices ON usage_invoice_postings.invoice_key = usage_invoices.invoice_key;\n</sql>",
        "SELECT posting_key, usage_invoices.meter_blocks FROM usage_invoice_postings GROUPING INNER JOIN usage_invoices ON usage_invoice_postings.invoice_key = usage_invoices.invoice_key;\n</sql>",
        "SELECT u.usage_day FROM usage_invoices\nu;\n</sql>",
        "SELECT SUM(meter_blocks) AS total_blocks FROM usage_invoices WHERE meter_blocks > 0 ORDER BY usage_day;\n</sql>",
        "SELECT SUM(usage_invoices.meter_blocks) FROM usage_invoice_postings JOIN usage_invoices ON usage_invoice_postings.invoice_key = usage_invoices.invoice_key ORDER BY    GROUP_CONCAT(usage_invoice_postings.usage_day);\n</sql>",
        "SELECT SUM(p.invoiced_cents) FROM usage_invoice_postings p JOIN usage_invoices u ON p.invoice_key = u.invoice_key ORDER BY u.usage_day;\n</sql>",
        "SELECT SUM(p.invoiced_cents) AS total_cents FROM usage_invoice_postings p JOIN usage_invoices u ON p.invoice_key = u.invoice_key ORDER BY u.usage_day;\n</sql>",
    ] {
        assert!(
            !fresh_v.verify_string_greedy(rejected).unwrap().is_accepted(),
            "accepted plank SQL {rejected}"
        );
    }

    // Partial-probe join (`H2`): `SHOW TABLES` surfaces `(freight_orders, freight_receipts, distractor_stub)`
    // and `DESCRIBE` probes only the first two; unambiguous bare columns across joins of described tables
    // remain legal while ambiguous bare columns and nonexistent tables are rejected.
    for extra_distractors in [1usize, 3] {
        let mut ddl = String::from(
            "CREATE TABLE freight_orders (freight_order_id INTEGER PRIMARY KEY, freight_sku TEXT NOT NULL);
             CREATE TABLE freight_receipts (receipt_id INTEGER PRIMARY KEY, freight_order_id INTEGER NOT NULL REFERENCES freight_orders(freight_order_id), freight_units INTEGER NOT NULL);",
        );
        for d in 0..extra_distractors {
            ddl.push_str(&format!(
                "\nCREATE TABLE distractor_stub_{d} (stub_id INTEGER PRIMARY KEY, note TEXT NOT NULL);"
            ));
        }
        let mut partial =
            LiveSqlSessionDriver::from_setup_sql(&ddl, portia_core::SessionWritePolicy::ReadOnly)
                .unwrap();
        assert!(partial.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
        assert!(
            partial
                .execute_turn(
                    Mode::Probe,
                    "DESCRIBE freight_orders, freight_receipts;",
                    |_| unreachable!(),
                )
                .ok
        );
        let GrammarCartridgeSpec::LarkGrammar(partial_lark) =
            partial.payload_grammar_spec(Mode::Read).unwrap()
        else {
            panic!("expected partial-probe Read LarkGrammar");
        };
        let partial_v = GrammarVerifier::with_limits(
            straddle_tok.clone(),
            GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(partial_lark)),
            lark_bpe_proptest::worker_parser_limits(),
        )
        .unwrap();
        for ok_join in [
            "SELECT freight_sku, freight_units FROM freight_orders JOIN freight_receipts ON freight_orders.freight_order_id = freight_receipts.freight_order_id WHERE freight_units > 0;\n</sql>",
            "SELECT o.freight_sku, freight_units FROM freight_orders AS o JOIN freight_receipts AS r ON o.freight_order_id = r.freight_order_id WHERE freight_units > 0;\n</sql>",
            "SELECT freight_sku, freight_units FROM freight_orders o JOIN freight_receipts r ON o.freight_order_id = r.freight_order_id WHERE freight_sku = 'x';\n</sql>",
            "SELECT freight_orders.freight_sku, distractor_stub_0.note FROM freight_orders JOIN distractor_stub_0 ON freight_orders.freight_order_id = distractor_stub_0.stub_id;\n</sql>",
            "SELECT o.freight_sku FROM freight_orders o JOIN distractor_stub_0 d ON o.freight_order_id = d.freight_order_id;\n</sql>",
        ] {
            assert!(
                partial_v.verify_string_greedy(ok_join).unwrap().is_accepted(),
                "extra_distractors={extra_distractors} rejected unambiguous/qualified join {ok_join}"
            );
        }
        for bad_join in [
            "SELECT freight_sku FROM freight_orders JOIN distractor_stub_0 ON freight_orders.freight_order_id = distractor_stub_0.stub_id;\n</sql>",
            "SELECT freight_orders.freight_sku FROM freight_orders JOIN distractor_stub_0 ON freight_orders.freight_order_id = distractor_stub_0.stub_id WHERE freight_sku = 'x';\n</sql>",
            "SELECT freight_sku FROM freight_orders o JOIN distractor_stub_0 d ON o.freight_order_id = d.freight_order_id WHERE freight_sku = 'x';\n</sql>",
            "SELECT freight_sku FROM freight_orders o JOIN distractor_stub_0 d ON o.freight_order_id = d.freight_order_id;\n</sql>",
            "SELECT o.freight_sku FROM freight_orders o JOIN distractor_stub_0 d ON o.freight_order_id = d.freight_order_id WHERE freight_sku = 'x';\n</sql>",
            "SELECT freight_order_id, freight_sku FROM freight_orders JOIN freight_receipts ON freight_orders.freight_order_id = freight_receipts.freight_order_id;\n</sql>",
            "SELECT freight_sku FROM freight_orders JOIN unexistent_tbl ON freight_orders.freight_order_id = unexistent_tbl.id;\n</sql>",
        ] {
            assert!(
                !partial_v.verify_string_greedy(bad_join).unwrap().is_accepted(),
                "extra_distractors={extra_distractors} accepted illegal join {bad_join}"
            );
        }
    }

    // Empty discovered catalog (`L2`): `SHOW TABLES` surfaces zero relations -> closed empty `table_name`.
    for tier in [
        crate::grammar_trie::ReadGrammarTier::StrictContextFree,
        crate::grammar_trie::ReadGrammarTier::AnalyticalWithCteAndAliases,
    ] {
        let GrammarCartridgeSpec::LarkGrammar(empty_closed_lark) =
            crate::grammar_trie::lark::assemble_specialized_portable_lark(
                &[],
                "start: select_stmt \";\\n</sql>\"",
                Mode::Read,
                crate::SqlDialectKind::Sqlite,
                &crate::grammar_trie::EpochReadScope::default(),
                &[],
                tier,
                false,
            )
        else {
            panic!("expected closed empty Read LarkGrammar");
        };
        let empty_v = GrammarVerifier::with_limits(
            straddle_tok.clone(),
            GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(empty_closed_lark)),
            lark_bpe_proptest::worker_parser_limits(),
        )
        .unwrap();
        assert!(
            empty_v
                .verify_string_greedy("SELECT 1;\n</sql>")
                .unwrap()
                .is_accepted(),
            "{tier:?} rejected tableless scalar SELECT on discovered empty catalog"
        );
        for bad_empty in [
            "SELECT * FROM bogus;\n</sql>",
            "SELECT a FROM bogus;\n</sql>",
            "SELECT 1 FROM bogus;\n</sql>",
        ] {
            assert!(
                !empty_v
                    .verify_string_greedy(bad_empty)
                    .unwrap()
                    .is_accepted(),
                "{tier:?} accepted open relation {bad_empty} on discovered empty catalog"
            );
        }
    }

    // Trigger repeat-read exhaustion on `usage_invoices` (`allowed_single = false`, `K_ORDER` masked):
    for _ in 0..2 {
        assert!(billing.execute_turn(Mode::Read, "SELECT DISTINCT usage_day FROM usage_invoices;", |_| unreachable!()).ok);
    }
    let GrammarCartridgeSpec::LarkGrammar(exhausted_lark) =
        billing.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected exhausted Read LarkGrammar");
    };
    let exhausted_v = GrammarVerifier::with_limits(
        straddle_tok.clone(),
        GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(exhausted_lark)),
        lark_bpe_proptest::worker_parser_limits(),
    )
    .unwrap();
    assert!(
        !exhausted_v
            .verify_string_greedy(
                "SELECT DISTINCT usage_day FROM usage_invoices\nORDERING\n  LEFT JOIN usage_invoice_postings ON usage_invoice_postings.invoice_key = 1;\n</sql>"
            )
            .unwrap()
            .is_accepted()
    );

    // 2. Plank 3 (`dev12_luna` 4-table freight schema — closed `op_root_select` post-`SHOW TABLES`):
    let mut freight = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE freight_orders (freight_order_id INTEGER PRIMARY KEY, freight_sku TEXT NOT NULL);
         CREATE TABLE freight_receipts (receipt_id INTEGER PRIMARY KEY, freight_order_id INTEGER NOT NULL REFERENCES freight_orders(freight_order_id), freight_units INTEGER NOT NULL);
         CREATE TABLE freight_bins (bin_id INTEGER PRIMARY KEY, dock_code TEXT NOT NULL);
         CREATE TABLE freight_movements (movement_id INTEGER PRIMARY KEY, freight_order_id INTEGER NOT NULL REFERENCES freight_orders(freight_order_id), bin_id INTEGER NOT NULL REFERENCES freight_bins(bin_id));",
        portia_core::SessionWritePolicy::ReadOnly,
    )
    .unwrap();
    assert!(freight.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(
        freight
            .execute_turn(
                Mode::Probe,
                "DESCRIBE freight_bins, freight_movements, freight_orders, freight_receipts;",
                |_| unreachable!(),
            )
            .ok
    );
    let GrammarCartridgeSpec::LarkGrammar(freight_lark) =
        freight.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected freight Read LarkGrammar");
    };
    let freight_v = GrammarVerifier::with_limits(
        straddle_tok,
        GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(freight_lark)),
        lark_bpe_proptest::worker_parser_limits(),
    )
    .unwrap();
    assert!(
        freight_v
            .verify_string_greedy(
                "SELECT freight_order_id, freight_sku, freight_units FROM freight_orders JOIN freight_receipts USING (freight_order_id);\n</sql>"
            )
            .unwrap()
            .is_accepted()
    );
    for fake_join in [
        "SELECT freight_order_id, freight_sku, freight_units FROM freight_orders JOIN freight_receipts ON freight_orders.freight_order_id = freight_receipts.freight_order_id JOIN freight_bins ON freight_bins.bin_id = 1 JOIN freight_movements ON freight_movements.bin_id = freight_bins.bin_id JOIN freight_orders_o ON freight_orders_o.id = 1;\n</sql>",
        "SELECT freight_order_id, freight_sku, freight_units FROM freight_orders JOIN freight_receipts ON freight_orders.freight_order_id = freight_receipts.freight_order_id;\n</sql>",
        "SELECT freight_order_id FROM freight_orders_o;\n</sql>",
    ] {
        assert!(
            !freight_v.verify_string_greedy(fake_join).unwrap().is_accepted(),
            "accepted post-SHOW TABLES fake join or open table: {fake_join}"
        );
    }
}

#[test]
fn stub_first_partial_probe_preserves_relation_bits_rejects_stub_bare_columns_and_accepts_qualified_stub_joins() {
    let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let stub = TableSchema::new("distractor_stub_0", vec![]);
    let described_a = TableSchema::new(
        "described_a",
        vec![
            col_new("id", "INTEGER", true),
            col_new("col", "TEXT", false),
            col_new("units_a", "INTEGER", false),
        ],
    );
    let described_b = TableSchema::new(
        "described_b",
        vec![
            col_new("id", "INTEGER", true),
            col_new("col_b", "TEXT", false),
            col_new("units_b", "INTEGER", false),
        ],
    );
    let described_c = TableSchema::new(
        "described_c",
        vec![
            col_new("id", "INTEGER", true),
            col_new("col_c", "TEXT", false),
        ],
    );
    let described_d = TableSchema::new(
        "described_d",
        vec![
            col_new("id", "INTEGER", true),
            col_new("col_d", "TEXT", false),
        ],
    );

    let stub_first_3 = [stub.clone(), described_a.clone(), described_b.clone()];
    let stub_first_4 = [
        stub.clone(),
        described_a.clone(),
        described_b.clone(),
        described_c.clone(),
    ];
    let stub_first_5_wide = [
        stub.clone(),
        described_a,
        described_b,
        described_c,
        described_d,
    ];

    for (label, schemas) in [
        ("stub_first_3", &stub_first_3[..]),
        ("stub_first_4", &stub_first_4[..]),
        ("stub_first_5_wide", &stub_first_5_wide[..]),
    ] {
        for (tier_label, tier) in [
            ("strict", crate::ReadGrammarTier::StrictContextFree),
            (
                "explicit_analytical",
                crate::ReadGrammarTier::AnalyticalWithCteAndAliases,
            ),
        ] {
            let analytical = tier == crate::ReadGrammarTier::AnalyticalWithCteAndAliases;
            // Test both `Mode::Read` (`scoped_read = true` for 3..=4, `wide_read = true` for 5) and
            // `Mode::Write` with `select_stmt` (`!wide && !bounded`: `scoped_read = false, wide_read = false`).
            for (cfg_label, mode) in [("bounded_or_wide_read", Mode::Read), ("unbounded_non_wide", Mode::Write)] {
                let GrammarCartridgeSpec::LarkGrammar(lark) =
                    crate::specialize_portable_lark_for_schemas_with_tier(
                        schemas,
                        "start: select_stmt \";\\n</sql>\"",
                        mode,
                        SqlDialectKind::Sqlite,
                        &[],
                        None,
                        tier,
                    )
                else {
                    panic!("expected LarkGrammar for {label} {tier_label} {cfg_label}");
                };
                let verifier = GrammarVerifier::with_limits(
                    tok.clone(),
                    GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark)),
                    lark_bpe_proptest::worker_parser_limits(),
                )
                .unwrap();

                let mut accepted = vec![
                    "SELECT col, col_b FROM described_a JOIN described_b ON described_a.id = described_b.id WHERE units_a > 0;\n</sql>",
                    "SELECT described_a.col, described_b.col_b FROM described_a JOIN described_b ON described_a.id = described_b.id WHERE units_a > 0;\n</sql>",
                    "SELECT col, SUM(units_b) FROM described_a JOIN described_b ON described_a.id = described_b.id WHERE units_a > 0 GROUP BY col ORDER BY col;\n</sql>",
                    "SELECT col, col_b FROM described_a JOIN described_b ON described_a.id = described_b.id ORDER BY units_b DESC;\n</sql>",
                    "SELECT described_a.col FROM described_a JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col;\n</sql>",
                    "SELECT described_a.col, distractor_stub_0.any_col FROM described_a LEFT JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col WHERE described_a.units_a > 0 ORDER BY described_a.col;\n</sql>",
                ];
                if analytical {
                    accepted.extend([
                        "SELECT col, col_b FROM described_a a JOIN described_b b ON a.id = b.id WHERE units_a > 0;\n</sql>",
                        "SELECT a.col, b.col_b FROM described_a a JOIN described_b b ON a.id = b.id WHERE a.units_a > 0;\n</sql>",
                        "SELECT col, SUM(units_b) FROM described_a a JOIN described_b b ON a.id = b.id WHERE units_a > 0 GROUP BY col ORDER BY col;\n</sql>",
                        "SELECT a.col FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col;\n</sql>",
                        "SELECT a.col FROM described_a AS a LEFT JOIN distractor_stub_0 AS d ON a.id = d.any_col WHERE a.units_a > 0 ORDER BY a.col;\n</sql>",
                        "SELECT a.col, d.any_col FROM described_a a CROSS JOIN distractor_stub_0 d WHERE a.units_a > 0;\n</sql>",
                    ]);
                    if schemas.len() >= 4 {
                        accepted.push(
                            "SELECT col, col_b, col_c FROM described_a a JOIN described_b b ON a.id = b.id JOIN described_c c ON b.id = c.id WHERE units_a > 0 ORDER BY col_c;\n</sql>",
                        );
                    }
                }
                for sql in accepted {
                    assert!(
                        verifier.verify_string_greedy(sql).unwrap().is_accepted(),
                        "{label}/{tier_label}/{cfg_label} rejected legal SQL: {sql}"
                    );
                }

                let mut rejected = vec![
                    "SELECT a.bogus FROM described_a a;\n</sql>",
                    "SELECT a.bogus FROM described_a AS a;\n</sql>",
                    "SELECT a.bogus FROM described_a a JOIN described_b b ON a.id = b.id;\n</sql>",
                    "SELECT a.col FROM described_a a JOIN described_b b ON a.id = b.id WHERE a.bogus = 1;\n</sql>",
                    "SELECT a.col FROM described_a a JOIN described_b b ON a.id = b.bogus;\n</sql>",
                    "SELECT a.col FROM described_a a JOIN described_b b ON a.id = b.id ORDER BY a.bogus;\n</sql>",
                    "SELECT col FROM described_a JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col;\n</sql>",
                    "SELECT described_a.col FROM described_a JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col WHERE col = 'x';\n</sql>",
                    "SELECT described_a.col FROM described_a LEFT JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col WHERE units_a > 0;\n</sql>",
                    "SELECT described_a.col FROM described_a CROSS JOIN distractor_stub_0 WHERE col = 'x';\n</sql>",
                    "SELECT col FROM described_a CROSS JOIN distractor_stub_0;\n</sql>",
                    "SELECT described_a.col, COUNT(*) FROM described_a JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col GROUP BY col;\n</sql>",
                    "SELECT described_a.col FROM described_a JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col ORDER BY col;\n</sql>",
                    "SELECT described_a.col FROM described_a LEFT JOIN distractor_stub_0 ON described_a.id = distractor_stub_0.any_col ORDER BY units_a;\n</sql>",
                    "SELECT col FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col;\n</sql>",
                    "SELECT a.col FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col WHERE col = 'x';\n</sql>",
                    "SELECT a.col FROM described_a a LEFT JOIN distractor_stub_0 d ON a.id = d.any_col WHERE units_a > 0;\n</sql>",
                    "SELECT a.col FROM described_a a CROSS JOIN distractor_stub_0 d WHERE col = 'x';\n</sql>",
                    "SELECT col FROM described_a a CROSS JOIN distractor_stub_0 d;\n</sql>",
                    "SELECT a.col, COUNT(*) FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col GROUP BY col;\n</sql>",
                    "SELECT a.col FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col ORDER BY col;\n</sql>",
                    "SELECT a.col FROM described_a a CROSS JOIN distractor_stub_0 d ORDER BY units_a;\n</sql>",
                ];
                if analytical && schemas.len() >= 4 {
                    // Repeated physical `described_a` must not reuse `described_a`'s original bit index (1 << 1).
                    rejected.push(
                        "SELECT col FROM described_a a1 JOIN described_b b ON a1.id = b.id JOIN described_a a2 ON b.id = a2.id;\n</sql>",
                    );
                }
                for sql in rejected {
                    assert!(
                        !verifier.verify_string_greedy(sql).unwrap().is_accepted(),
                        "{label}/{tier_label}/{cfg_label} accepted illegal SQL: {sql}"
                    );
                }
            }
        }
    }

    // Explicit `only_a` / `a_id` ScopeClosure3 alias-closure matrix on `[distractor_stub_0, described_a, described_b]`:
    let closure_catalog = [
        stub,
        TableSchema::new(
            "described_a",
            vec![
                col_new("a_id", "INTEGER", true),
                col_new("only_a", "TEXT", false),
            ],
        ),
        TableSchema::new(
            "described_b",
            vec![
                col_new("a_id", "INTEGER", true),
                col_new("only_b", "TEXT", false),
            ],
        ),
    ];
    for tier in [
        crate::ReadGrammarTier::StrictContextFree,
        crate::ReadGrammarTier::AnalyticalWithCteAndAliases,
    ] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            crate::specialize_portable_lark_for_schemas_with_tier(
                &closure_catalog,
                "start: select_stmt \";\\n</sql>\"",
                Mode::Read,
                SqlDialectKind::Sqlite,
                &[],
                None,
                tier,
            )
        else {
            panic!("expected LarkGrammar for closure_catalog {tier:?}");
        };
        let verifier = GrammarVerifier::with_limits(
            tok.clone(),
            GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark)),
            lark_bpe_proptest::worker_parser_limits(),
        )
        .unwrap();

        for bogus_sql in [
            "SELECT a.bogus FROM described_a a;\n</sql>",
            "SELECT a.bogus FROM described_a a JOIN described_b b ON a.a_id = b.a_id;\n</sql>",
            "SELECT a.only_a FROM described_a a JOIN described_b b ON a.a_id = b.a_id WHERE a.bogus = 1;\n</sql>",
        ] {
            assert!(
                !verifier.verify_string_greedy(bogus_sql).unwrap().is_accepted(),
                "{tier:?} accepted hallucinated column on described-only frame: {bogus_sql}"
            );
        }

        let mut valid_sql = vec![
            "SELECT only_a FROM described_a JOIN described_b ON described_a.a_id = described_b.a_id;\n</sql>",
            "SELECT described_a.only_a FROM described_a JOIN described_b ON described_a.a_id = described_b.a_id;\n</sql>",
            "SELECT described_a.only_a FROM described_a JOIN distractor_stub_0 ON described_a.a_id = distractor_stub_0.any_col;\n</sql>",
        ];
        if tier == crate::ReadGrammarTier::AnalyticalWithCteAndAliases {
            valid_sql.extend([
                "SELECT only_a FROM described_a a JOIN described_b b ON a.a_id = b.a_id;\n</sql>",
                "SELECT a.only_a FROM described_a a JOIN described_b b ON a.a_id = b.a_id;\n</sql>",
                "SELECT a.only_a FROM described_a a JOIN distractor_stub_0 d ON a.a_id = d.any_col;\n</sql>",
            ]);
        }
        for sql in valid_sql {
            assert!(
                verifier.verify_string_greedy(sql).unwrap().is_accepted(),
                "{tier:?} rejected valid column/stub join: {sql}"
            );
        }
    }

    // Exercise `!wide && !bounded && !separate_join` (`INSERT ... SELECT` in `Mode::Write` where
    // `integrated_join_head = false`, plus `Mode::Write` `WITH ... INSERT`):
    let GrammarCartridgeSpec::LarkGrammar(write_dml_lark) =
        crate::specialize_portable_lark_for_schemas_with_tier(
            &stub_first_3,
            "start: (update_stmt | insert_stmt | delete_stmt) \";\\n</sql>\"",
            Mode::Write,
            SqlDialectKind::Sqlite,
            &[],
            None,
            crate::ReadGrammarTier::AnalyticalWithCteAndAliases,
        )
    else {
        panic!("expected Mode::Write LarkGrammar");
    };
    let write_v = GrammarVerifier::with_limits(
        tok,
        GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(write_dml_lark)),
        lark_bpe_proptest::worker_parser_limits(),
    )
    .unwrap();
    assert!(
        write_v
            .verify_string_greedy(
                "INSERT INTO described_a (id, col, units_a) SELECT a.id, a.col, a.units_a FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col;\n</sql>"
            )
            .unwrap()
            .is_accepted(),
        "rejected qualified stub join inside Mode::Write INSERT ... SELECT (!separate_join)"
    );
    assert!(
        !write_v
            .verify_string_greedy(
                "INSERT INTO described_a (id, col, units_a) SELECT a.id, col, a.units_a FROM described_a a JOIN distractor_stub_0 d ON a.id = d.any_col;\n</sql>"
            )
            .unwrap()
            .is_accepted(),
        "accepted bare column with stub join inside Mode::Write INSERT ... SELECT"
    );
    assert!(
        !write_v
            .verify_string_greedy(
                "INSERT INTO described_a (id, col, units_a) SELECT a.id, a.bogus, a.units_a FROM described_a a JOIN described_b b ON a.id = b.id;\n</sql>"
            )
            .unwrap()
            .is_accepted(),
        "accepted hallucinated alias.bogus on described-only join inside Mode::Write INSERT ... SELECT"
    );
}
