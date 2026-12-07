use portia_core::relay::TypedTurnAction;
use portia_core::{GrammarCartridgeSpec, Mode};

use crate::backend::SqlDialectKind;

use super::{cart_probed, cart_undiscovered, col_new, verify_lark_suite, *};

#[test]
fn llguidance_batch_fuzzer_validates_24_diverse_keyword_50_table_and_prose_grammars() {
    let keyword_names = [
        "order", "group", "select", "where", "key", "table", "index", "limit", "values",
    ];
    let mut verified_suites = 0usize;

    for (idx, kw) in keyword_names.iter().enumerate() {
        let other_kw = keyword_names[(idx + 3) % keyword_names.len()];
        let extra_kw = if *kw != "key" && other_kw != "key" {
            "key"
        } else {
            "user"
        };
        let tbl_a = (*kw).to_string();
        let tbl_b = format!("ledger_{idx}");
        let all_tables = vec![tbl_a.clone(), tbl_b.clone()];
        let schemas = vec![
            TableSchema::new(
                tbl_a.clone(),
                vec![
                    col_new("id", "INTEGER", true),
                    col_new(*kw, "TEXT", false),
                    col_new(other_kw, "INTEGER", false),
                    col_new(extra_kw, "TEXT", false),
                    col_new("view", "TEXT", false),
                ],
            ),
            TableSchema::new(
                tbl_b.clone(),
                vec![
                    col_new("id", "INTEGER", true),
                    col_new("note_text", "TEXT", false),
                ],
            ),
        ];

        let catalog_discovered = idx % 2 == 0;
        let probe_cart = EpistemicSqlGrammarCartridge {
            catalog: if catalog_discovered {
                CatalogDiscovery::Discovered { probed: &[] }
            } else {
                CatalogDiscovery::Undiscovered
            },
            ..cart_undiscovered(&all_tables)
        };
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_epistemic_span_grammar(&probe_cart, Mode::Probe).unwrap()
        else {
            panic!("expected Probe LarkGrammar");
        };
        let mut probe_valid = vec![
            "SHOW TABLES;\n</sql>".into(),
            "show tables;\n</sql>".into(),
            format!("DESCRIBE \"{tbl_a}\";\n</sql>"),
            format!("DESCRIBE {tbl_b};\n</sql>"),
        ];
        let mut probe_invalid = vec![
            format!("DESCRIBE `{tbl_a}`;\n</sql>"),
            format!("PRAGMA table_info(\"{tbl_a}\");\n</sql>"),
            "DESCRIBE t1, t2, t3, t4, t5;\n</sql>".into(),
        ];
        if catalog_discovered {
            probe_invalid.push("DESCRIBE unprobed_tbl;\n</sql>".into());
        } else {
            probe_valid.push("DESCRIBE unprobed_tbl;\n</sql>".into());
        }
        if is_portable_sql_reserved_keyword(&tbl_a) {
            probe_invalid.push(format!("DESCRIBE {tbl_a};\n</sql>"));
        }
        verify_lark_suite(
            format!("kw_probe_{idx}_{kw}"),
            probe_lark,
            probe_valid,
            probe_invalid,
        );
        verified_suites += 1;

        let sql_mode = if idx % 2 == 0 { Mode::Read } else { Mode::Write };
        let rw_cart = cart_probed(&all_tables, &schemas);
        let GrammarCartridgeSpec::LarkGrammar(rw_lark) =
            compile_epistemic_span_grammar(&rw_cart, sql_mode).unwrap()
        else {
            panic!("expected Read/Write LarkGrammar");
        };
        let (rw_valid, rw_invalid) = if sql_mode == Mode::Read {
            let mut inv = vec![
                "SELECT id FROM bogus_table;\n</sql>".to_string(),
                format!("SELECT bogus_col FROM \"{tbl_a}\";\n</sql>"),
                format!("SELECT id FROM `{tbl_a}`;\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" WHERE id == 1;\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" WHERE id = ?1;\n</sql>"),
                "VALUES (1);\n</sql>".to_string(),
                format!("PRAGMA table_info(\"{tbl_a}\");\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" LIMIT 5, 10;\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\"; SELECT id FROM {tbl_b};\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\"; DELETE FROM {tbl_b};\n</sql>"),
                format!("SELECT view FROM \"{tbl_a}\";\n</sql>"),
            ];
            if is_portable_sql_reserved_keyword(kw) {
                inv.push(format!("SELECT {kw} FROM \"{tbl_a}\";\n</sql>"));
                inv.push(format!("SELECT id FROM {tbl_a};\n</sql>"));
            }
            (
                vec![
                    format!("SELECT IFNULL(\"view\", 'x') FROM \"{tbl_a}\";\n</sql>"),
                    format!(
                        "SELECT id, \"{kw}\", \"{other_kw}\", \"{extra_kw}\", \"view\" FROM \"{tbl_a}\" WHERE \"{other_kw}\" >= 1 AND \"view\" IS NOT NULL ORDER BY \"{kw}\" DESC LIMIT 5;\n</sql>"
                    ),
                    format!(
                        "SELECT \"{tbl_a}\".id, {tbl_b}.note_text FROM \"{tbl_a}\" JOIN {tbl_b} ON \"{tbl_a}\".id = {tbl_b}.id WHERE TRUE;\n</sql>"
                    ),
                ],
                inv,
            )
        } else {
            let mut inv = vec![
                "DELETE FROM bogus_table WHERE id = 1;\n</sql>".to_string(),
                format!("UPDATE \"{tbl_a}\" SET bogus_col = 1 WHERE id = 1;\n</sql>"),
                format!("UPDATE `{tbl_a}` SET \"{extra_kw}\" = 'x' WHERE id = 1;\n</sql>"),
                format!("INSERT OR REPLACE INTO \"{tbl_a}\" (id) VALUES (1);\n</sql>"),
                format!("UPDATE \"{tbl_a}\" SET \"{extra_kw}\" = X'ABCD' WHERE id = 1;\n</sql>"),
                format!("DELETE FROM \"{tbl_a}\" WHERE id = 1; DELETE FROM {tbl_b} WHERE id = 2;\n</sql>"),
                format!("DELETE FROM \"{tbl_a}\" WHERE id = 1; SELECT id FROM {tbl_b};\n</sql>"),
            ];
            if is_portable_sql_reserved_keyword(kw) {
                inv.push(format!(
                    "UPDATE {tbl_a} SET \"{extra_kw}\" = 'x' WHERE id = 1;\n</sql>"
                ));
            }
            (
                vec![
                    format!(
                        "UPDATE \"{tbl_a}\" SET \"{kw}\" = 'updated', \"{extra_kw}\" = 'ok' WHERE id = 1;\n</sql>"
                    ),
                    format!("UPDATE \"{tbl_a}\" SET \"{extra_kw}\" = 'literal; SELECT is data' WHERE id = 1;\n</sql>"),
                    format!(
                        "INSERT INTO \"{tbl_a}\" (id, \"{kw}\", \"{other_kw}\", \"{extra_kw}\", \"view\") VALUES (2, 'v', 7, 'k', 'vw');\n</sql>"
                    ),
                    format!("WITH c AS (SELECT id FROM {tbl_b}) DELETE FROM {tbl_b} WHERE id = 2;\n</sql>"),
                    format!("DELETE FROM {tbl_b} WHERE id = 2 AND FALSE = FALSE;\n</sql>"),
                ],
                inv,
            )
        };
        for valid_span in &rw_valid {
            let raw_sql = valid_span.strip_suffix("\n</sql>").unwrap();
            for dialect in SqlDialectKind::ALL {
                validate_completed_sql_against_schemas_for_dialect(dialect, raw_sql, &schemas)
                    .unwrap_or_else(|e| panic!("3-dialect validator rejected {raw_sql} on {dialect}: {e}"));
            }
        }
        verify_lark_suite(
            format!("kw_{sql_mode:?}_{idx}_{kw}"),
            rw_lark,
            rw_valid,
            rw_invalid,
        );
        verified_suites += 1;
    }

    let mut wide_names = Vec::with_capacity(50);
    let mut wide_schemas = Vec::with_capacity(50);
    for t in 0..50 {
        let tname = match t {
            0 => "order".to_string(),
            1 => "group".to_string(),
            2 => "Accounts_Ledger_2".to_string(),
            _ => format!("domain_table_{t:02}"),
        };
        wide_names.push(tname.clone());
        let mut cols = vec![
            col_new("record_id", "INTEGER", true),
            col_new("order", "INTEGER", false),
            col_new("select", "TEXT", false),
            col_new("key", "TEXT", false),
        ];
        for c in 4..15 {
            cols.push(col_new(format!("field_t{t:02}_c{c:02}"), "INTEGER", false));
        }
        wide_schemas.push(TableSchema::new(tname, cols));
    }

    let wide_probe_cart = cart_probed(&wide_names, &wide_schemas[..20]);
    let GrammarCartridgeSpec::LarkGrammar(wide_probe_lark) =
        compile_epistemic_span_grammar(&wide_probe_cart, Mode::Probe).unwrap()
    else {
        panic!("expected wide Probe LarkGrammar");
    };
    verify_lark_suite(
        "wide_50_tables_probe",
        wide_probe_lark,
        vec![
            "SHOW TABLES;\n</sql>".into(),
            "SHOW TABLES LIKE 'domain_%' LIMIT 10 OFFSET 5;\n</sql>".into(),
            "DESCRIBE domain_table_25;\n</sql>".into(),
            "DESCRIBE \"domain_table_49\";\n</sql>".into(),
        ],
        vec![
            "DESCRIBE domain_table_05;\n</sql>".into(),
            "DESCRIBE nonexistent_table;\n</sql>".into(),
            "DESCRIBE order;\n</sql>".into(),
            "DESCRIBE `order`;\n</sql>".into(),
            "DESCRIBE t1, t2, t3, t4, t5;\n</sql>".into(),
            "SHOW TABLES LIMIT 41;\n</sql>".into(),
        ],
    );
    verified_suites += 1;

    let wide_full_cart = cart_probed(&wide_names, &wide_schemas);
    let GrammarCartridgeSpec::LarkGrammar(wide_read_lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Read).unwrap()
    else {
        panic!("expected wide Read LarkGrammar");
    };
    let folded_sql = "SELECT Accounts_Ledger_2.record_id FROM accounts_ledger_2;";
    let absent_sql = "SELECT Accounts_Ledger_2.record_id FROM accounts_ledger_3;";
    validate_completed_sql_against_schemas_for_dialect(SqlDialectKind::Sqlite, folded_sql, &wide_schemas)
        .unwrap();
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Sqlite, absent_sql, &wide_schemas,
    ).is_err());
    verify_lark_suite(
        "wide_50x15_read",
        wide_read_lark,
        vec![
            format!("{folded_sql}\n</sql>"),
            "SELECT a.record_id FROM domain_table_49 a;\n</sql>".into(),
            "SELECT record_id, \"order\", \"select\", \"key\", field_t49_c14 FROM domain_table_49 WHERE field_t49_c10 >= 42 ORDER BY \"order\" DESC LIMIT 10;\n</sql>".into(),
            "SELECT \"Accounts_Ledger_2\".record_id, \"group\".field_t01_c05 FROM \"Accounts_Ledger_2\" JOIN \"group\" ON \"Accounts_Ledger_2\".record_id = \"group\".record_id;\n</sql>".into(),
            "SELECT domain_table_49.record_id FROM domain_table_49;\n</sql>".into(),
        ],
        vec![
            "SELECT unprobed_col FROM accounts_ledger_3;\n</sql>".into(),
            "SELECT order FROM domain_table_49;\n</sql>".into(),
            "SELECT `order` FROM domain_table_49;\n</sql>".into(),
            "SELECT a.missing_col FROM domain_table_49 a;\n</sql>".into(),
            "SELECT field_t99_c99 FROM domain_table_49;\n</sql>".into(),
            "SELECT domain_table_03.record_id FROM domain_table_03 WHERE Accounts_Ledger_2.record_id = 1;\n</sql>".into(),
        ],
    );
    verified_suites += 1;

    let GrammarCartridgeSpec::LarkGrammar(wide_write_lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Write).unwrap()
    else {
        panic!("expected wide Write LarkGrammar");
    };
    verify_lark_suite(
        "wide_50x15_write",
        wide_write_lark,
        vec![
            "UPDATE \"order\" SET \"select\" = 'approved', field_t00_c14 = 99 WHERE record_id = 1;\n</sql>".into(),
            "DELETE FROM domain_table_33 WHERE record_id = 7;\n</sql>".into(),
        ],
        vec![
            "UPDATE order SET key = 'bad' WHERE record_id = 1;\n</sql>".into(),
            "UPDATE domain_table_33 SET missing_col = 1 WHERE record_id = 7;\n</sql>".into(),
        ],
    );
    verified_suites += 1;

    let GrammarCartridgeSpec::LarkGrammar(ask_lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Ask).unwrap()
    else {
        panic!("expected Ask LarkGrammar");
    };
    let ask_valid = vec![
        "Which account slug would you like to inspect?\n</to_user>".to_string(),
        "Please clarify {which} account applies.\n</to_user>".to_string(),
    ];
    for text in &ask_valid {
        let body = text.strip_suffix("\n</to_user>").unwrap();
        portia_core::relay::validate_terminal_prose_wire_safety(body).unwrap();
        TypedTurnAction::parse_for_mode(Mode::Ask, body).unwrap();
    }
    verify_lark_suite(
        "ask_chitchat_prose",
        ask_lark,
        ask_valid,
        vec![
            "\n</to_user>".into(),
            "   \n</to_user>".into(),
            "\u{00a0}\n</to_user>".into(),
            "{a:1}\n</to_user>".into(),
            "\0\n</to_user>".into(),
            "<tag>\n</to_user>".into(),
            "a|>b\n</to_user>".into(),
            "inject <xml> tag\n</to_user>".into(),
        ],
    );
    verified_suites += 1;

    for mode in [Mode::Result, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_epistemic_span_grammar(&wide_full_cart, mode).unwrap()
        else {
            panic!("expected terminal grammar for {mode}");
        };
        if mode == Mode::Result {
            verify_lark_suite(
                "result_without_completed_read",
                lark,
                vec![
                    "RETURN empty\nSummary: Done.\n</result>".into(),
                ],
                vec![
                    "RETURN rows\nSummary: Matched 2 rows.\n</result>".into(),
                    "Done.\n</result>".into(),
                    "{\"rows\":[],\"summary\":\"Done.\"}\n</result>".into(),
                    "RETURN empty\nSummary: {raw:1}\n</result>".into(),
                ],
            );
            verified_suites += 1;
            continue;
        }
        let valid_inputs: Vec<String> = vec![
            "0\n</to_user>".into(),
            "7\n</to_user>".into(),
            "The operation completed.\n</to_user>".into(),
            "No matching row was found.\nNo changes were made.\n</to_user>".into(),
            "[These brackets begin plain prose.]\n</to_user>".into(),
            "First line.\nSecond line.\nThird line.\n</to_user>".into(),
            "First\nSecond\nThird\nFourth\n</to_user>".into(),
            "First line.\n7\n</to_user>".into(),
            "  A visible answer.  \n</to_user>".into(),
            "éé\n答复\n</to_user>".into(),
            format!("{}\n</to_user>", "x".repeat(400)),
        ];
        for text in &valid_inputs {
            let body = text.strip_suffix("\n</to_user>").unwrap();
            portia_core::relay::validate_terminal_prose_wire_safety(body).unwrap();
            TypedTurnAction::parse_for_mode(mode, body).unwrap();
        }
        verify_lark_suite(
            format!("{}_bounded_prose", mode.as_str()),
            lark,
            valid_inputs,
            vec![
                "\n</to_user>".into(),
                "   \n</to_user>".into(),
                "\u{00a0}\n</to_user>".into(),
                "{a:1}\n</to_user>".into(),
                "\0\n</to_user>".into(),
                "<tag>\n</to_user>".into(),
                "a|>b\n</to_user>".into(),
                "bad </to_user> inline <tag>\n</to_user>".into(),
                "{\"summary\":\"A valid JSON object is not terminal prose.\"}\n</to_user>".into(),
                "  {\"reason\":\"No rows.\"}\n</to_user>".into(),
                "{\n</to_user>".into(),
                "  \nPlain prose after a blank line.\n</to_user>".into(),
                "First line.\n \t\nThird line.\n</to_user>".into(),
                "  \n</to_user>".into(),
                "{\"reason\":\"First line.\nSecond line.\"}\n</to_user>".into(),
                "  {\"reason\":\"First line.\nSecond line.\"}\n</to_user>".into(),
                " \t\n {malformed JSON}\n</to_user>".into(),
                "{\"value\":true,}\n</to_user>".into(),
                "{\"value\":true} trailing prose\n</to_user>".into(),
            ],
        );
        verified_suites += 1;
    }

    assert_eq!(verified_suites, 24);
}
