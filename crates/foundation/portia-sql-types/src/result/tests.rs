use super::*;
use serde_json::{json, Value};

fn relation(rows: &str) -> TypedRelation {
    let objects: Vec<ResultRowObject> = serde_json::from_str(rows).unwrap();
    TypedRelation::try_from(objects.as_slice()).unwrap()
}

proptest::proptest! {
    #[test]
    fn commit_headers_require_the_summary_anchor(text in "[A-Za-z]{1,50}", rows in proptest::bool::ANY, crlf in proptest::bool::ANY) {
        let head = if rows { "RETURN rows" } else { "RETURN empty" };
        let newline = if crlf { "\r\n" } else { "\n" };
        let expected = if rows { ResultWireCommit::ReturnRows { summary: text.clone() } } else { ResultWireCommit::ReturnEmpty { summary: text.clone() } };
        let anchored = format!("{head}{newline}Summary: {text}");
        let unanchored = format!("{head}{newline}{text}");
        proptest::prop_assert_eq!(ResultPayload::parse_wire_commit(&anchored), Ok(expected));
        proptest::prop_assert_eq!(ResultPayload::parse_wire_commit(&unanchored), Err(ResultPayloadError::MissingSummaryPrefix));
    }
}

#[test]
fn resolved_provenance_is_not_model_input_or_answer_content() {
    let plain = ResultPayload::parse_wire(r#"{"rows":[],"summary":"Done."}"#).unwrap();
    assert!(plain.verified_sql.is_none());
    let mut resolved = plain.clone();
    resolved.verified_sql = Some("SELECT id FROM sample;".into());
    assert_eq!(plain, resolved);
    let stored = serde_json::to_string(&resolved).unwrap();
    assert_eq!(serde_json::from_str::<ResultPayload>(&stored).unwrap().verified_sql, resolved.verified_sql);
    assert!(ResultPayload::parse_wire(&stored).is_err());
    assert!(ResultPayload::parse_wire(r#"{"rows":[],"summary":"Done.","verified_sql":null}"#).is_err());
    for positional in [r#"[[],"Done."]"#, r#"[[],"Done.",null]"#] {
        assert!(ResultPayload::parse_wire_commit(positional).is_err());
    }
}

#[test]
fn object_keys_define_columns_across_rows() {
    let actual = relation(r#"[{"z":1,"a":2},{"a":3,"z":4}]"#);
    assert_eq!(actual.columns, ["z", "a"]);
    assert_eq!(actual.rows[1], [SqlScalar::Int(4), SqlScalar::Int(3)]);
    for input in [
        r#"{"rows":[{"v":1,"v":2}],"summary":""}"#,
        r#"{"rows":[{"x":1},{"y":2}],"summary":""}"#,
        r#"{"rows":[{"v":[]}],"summary":""}"#,
        r#"{"rows":[{"v":{"Int":2}}],"summary":""}"#,
        r#"{"rows":[],"summary":"","extra":false}"#,
    ] {
        assert!(
            serde_json::from_str::<ResultPayload>(input).is_err(),
            "{input}"
        );
    }
}

#[test]
fn native_values_round_trip_and_terminal_cells_are_flat() {
    use SqlScalar::*;
    let values = [
        Null,
        Bool(true),
        Int(-3),
        UInt(u64::MAX),
        Real(2.75.into()),
        Text("NULL".into()),
        Blob(vec![0, 255]),
        Real(f64::INFINITY.into()),
        Real(f64::NAN.into()),
        Text("1000000000000000000000.000000000001".into()),
    ];
    for v in &values {
        assert_eq!(
            &serde_json::from_str::<SqlScalar>(&serde_json::to_string(v).unwrap()).unwrap(),
            v
        );
    }
    let row = ResultRowObject::try_from(
        values
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let encoded = serde_json::to_value(&row).unwrap();
    assert_eq!(
        encoded,
        json!({"0":null, "1":true, "2":-3, "3":u64::MAX, "4":2.75, "5":"NULL",
        "6":"<blob: 2 bytes, hex=00ff>", "7":"inf", "8":"NaN", "9":"1000000000000000000000.000000000001"})
    );
    assert_eq!(row, serde_json::from_value(encoded).unwrap());
    assert_eq!(CanonicalF64::from(-0.0), CanonicalF64::from(0.0));
    assert_eq!(
        CanonicalF64::from(f64::NAN),
        CanonicalF64::from(f64::from_bits(0x7ff0000000000001))
    );
    assert_ne!(
        SqlScalar::Null,
        SqlScalar::try_from(Value::String("NULL".into())).unwrap()
    );
}

#[test]
fn integer_keys_are_exact_across_numeric_kinds() {
    use SqlScalar::*;
    assert!(Int(3).approx_eq(&Real(3.0.into()), 1e-6));
    assert!(Int(3).key_eq(&UInt(3)));
    assert!(!UInt(u64::MAX).approx_eq(&Real((u64::MAX as f64).into()), 1e-6));
    assert!(!UInt(9_007_199_254_740_993).key_eq(&Real(9_007_199_254_740_992.0.into())));
    assert!(!UInt(u64::MAX).approx_eq(&UInt(u64::MAX - 1), 1e-6));
    assert!(!Int(1).key_eq(&Bool(true)));
    let x = Real(1.0000001.into());
    let y = Real(1.0000002.into());
    assert!(x.approx_eq(&y, 1e-6));
    assert!(!x.key_eq(&y));
}

#[test]
fn aliases_keep_position_after_named_columns_are_bound() {
    let expected = relation(r#"[{"a":1,"b":2,"c":3}]"#);
    assert!(relation(r#"[{"b":2,"foo":1,"bar":3}]"#).cells_sequence_eq(&expected));
    assert!(relation(r#"[{"foo":1,"bar":2,"baz":3}]"#).cells_sequence_eq(&expected));
    assert!(!relation(r#"[{"foo":3,"b":2,"bar":1}]"#).cells_sequence_eq(&expected));
    assert!(!relation(r#"[{"a":2,"b":1,"c":3}]"#).cells_sequence_eq(&expected));
    assert!(TypedRelation::default().cells_sequence_eq(&TypedRelation {
        columns: vec!["known".into()],
        rows: vec![],
    }));
}

#[test]
fn multiset_matches_overlapping_real_neighborhoods_without_reusing_rows() {
    let actual = relation(r#"[{"x":0.0000008},{"x":0.0},{"x":0.0}]"#);
    let expected = relation(r#"[{"y":0.0},{"y":0.0000016},{"y":0.0}]"#);
    assert!(!actual.cells_sequence_eq(&expected));
    assert!(actual.cells_multiset_eq(&expected));
    // Lexicographic pairing also fails when tolerance windows overlap across
    // one dimension and another cell determines the row correspondence.
    let crossed = relation(r#"[{"x":0.0,"n":1},{"x":0.0000001,"n":2}]"#);
    let reversed = relation(r#"[{"x":0.0,"n":2},{"x":0.0000001,"n":1}]"#);
    assert!(crossed.cells_multiset_eq(&reversed));
    let wrong = relation(r#"[{"y":0.0},{"y":0.0000016},{"y":0.0000016}]"#);
    assert!(!actual.cells_multiset_eq(&wrong));
}

#[test]
fn projection_returns_an_injective_witness_for_whole_rows() {
    let actual = relation(r#"[{"pk":12,"b":5,"other":3},{"pk":11,"b":6,"other":2}]"#);
    let expected = relation(r#"[{"a":2,"b":6},{"a":3,"b":5}]"#);
    assert_eq!(
        actual
            .projection_subsumes(&expected, false)
            .unwrap()
            .column_indices,
        [2, 1]
    );
    assert!(actual.projection_subsumes(&expected, true).is_none());
    let reused = relation(r#"[{"a":3,"z":3},{"a":2,"z":2}]"#);
    assert!(actual.projection_subsumes(&reused, false).is_none());
    let scrambled = relation(r#"[{"a":2,"b":5},{"a":3,"b":6}]"#);
    assert!(actual.projection_subsumes(&scrambled, false).is_none());
}

#[test]
fn result_span_grammar_locks_compact_envelope_and_min_properties() {
    let schema = ResultPayload::json_schema();
    assert_eq!(schema["properties"]["rows"]["items"]["minProperties"], 1);
    assert_eq!(schema["properties"]["summary"]["minLength"], 1);
    assert_eq!(schema["properties"]["summary"]["maxLength"], 400);

    let unbounded = ResultPayload::lark_grammar();
    assert!(unbounded.contains("start: \"{\\\"rows\\\":[\" rows_tail \"\\n</result>\""));
    assert!(unbounded.contains("row_obj (\",\" row_obj)*"));
    assert!(unbounded.contains("row_obj: \"{\" row_kv (\",\" row_kv)* \"}\""));
    assert!(unbounded.contains("ROW_NUM:"));
    assert!(unbounded.contains("SUMMARY_STR:"));

    let zero = ResultPayload::lark_grammar_with_row_limit(Some(0));
    assert!(zero.contains("rows_tail: \"]\" summary_tail\n"));
    assert!(!zero.contains("rows_tail: \"]\" summary_tail |"));

    let three = ResultPayload::lark_grammar_with_row_limit(Some(3));
    assert!(three.contains("( \",\" row_obj ){0,2}") || three.contains("(\",\" row_obj){0,2}"));

    let min_one = ResultPayload::lark_grammar_with_row_bounds(1, None);
    assert!(min_one.contains("rows_tail: row_obj (\",\" row_obj)* \"]\" summary_tail\n"));
    assert!(!min_one.contains("rows_tail: \"]\" summary_tail"));
}

#[test]
fn result_span_grammar_enforces_parse_wire_inclusion_and_rejects_brace_or_empty_summaries() {
    use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    let lark = ResultPayload::lark_grammar();
    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"{\"".to_vec(),
            b"rows".to_vec(),
            b"\":[{\"".to_vec(),
            b"\":[".to_vec(),
            b"],\"".to_vec(),
            b"summary\":\"".to_vec(),
        ],
        b"<eos>",
    )
    .unwrap();
    let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark.clone())).unwrap();

    let must_accept_bodies = [
        r#"{"rows":[],"summary":"Change committed and verified."}"#,
        r#"{"rows":[],"summary":" \n\t\r    \"quoted\"."}"#,
        r#"{"rows":[{"k":1}],"summary":"0 rows modified; value=\"ok\"."}"#,
        r#"{"rows":[{"k":1,"s":"x"}],"summary":"Perubahan disimpan dan diverifikasi."}"#,
        r#"{"rows":[],"summary":"Line 1\nLine 2 {braces after prose ok}"}"#,
    ];
    for body in must_accept_bodies {
        ResultPayload::parse_wire(body).unwrap_or_else(|e| panic!("parse_wire rejected {body}: {e}"));
    }

    let must_reject_bodies = [
        r#"{"rows":[],"summary":""}"#,
        r#"{"rows":[],"summary":"   "}"#,
        r#"{"rows":[],"summary":" \n\t\r     Text."}"#,
        "{\"rows\":[],\"summary\":\"\u{00a0}\"}",
        "{\"rows\":[],\"summary\":\"\u{00a0}{bad}\"}",
        "{\"rows\":[],\"summary\":\"\u{3000}{bad}\"}",
        r#"{"rows":[],"summary":"\n\t "}"#,
        r#"{"rows":[{"a":1}],"summary":"{\"total_rows\":1}"}"#,
        r#"{"rows":[],"summary":"  {\"a\":1}"}"#,
        r#"{"rows":[],"summary":"}] "}"#,
        r#"{"rows":[],"summary":"]"}"#,
        r#"{"rows":[],"summary":"\n{\"a\":1}"}"#,
        r#"{"rows":[],"summary":"\u007ba"}"#,
        r#"{"rows":[],"summary":"</result>"}"#,
        r#"{"rows":[],"summary":"\u003c/result>"}"#,
        r#"{"rows":[],"summary":"a|>b"}"#,
        r#"{"rows":[],"summary":"<|im_end|>"}"#,
        r#"{"rows":[],"summary":"\u0000abc"}"#,
        r#"{"rows":[{"attempt_limit":1000000000000000000000}],"summary":"Spin."}"#,
        r#"{"rows":[{"k":01}],"summary":"Leading zero."}"#,
        r#"{"rows":[{"":1}],"summary":"Empty key."}"#,
        r#"{"rows":[{}],"summary":"Empty row."}"#,
        r#"{"rows":[{"k":{}}],"summary":"Nested object."}"#,
    ];

    let suite = GrammarAuditSuite {
        name: "result_payload_langsec_inclusion".to_string(),
        grammar: GrammarUnderTest::Lark(lark),
        must_accept: must_accept_bodies
            .iter()
            .map(|b| format!("{b}\n</result>"))
            .collect(),
        must_reject: must_reject_bodies
            .iter()
            .map(|b| format!("{b}\n</result>"))
            .collect(),
        max_step_micros_budget: 250_000,
    };
    let receipt = verifier.verify_batch_suite(&suite).unwrap();
    assert_eq!(receipt.accepted_verified, must_accept_bodies.len());
    assert_eq!(receipt.rejected_verified, must_reject_bodies.len());
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(64))]

    #[test]
    fn prop_result_span_grammar_is_subset_of_parse_wire(
        lead_ws in "[ \\n\\t]{0,4}",
        first in "[^\\s\\x00-\\x1f\"\\\\<>{]",
        tail in "[^\\x00-\\x1f\"\\\\<>]{0,80}",
    ) {
        use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

        let lark = ResultPayload::lark_grammar();
        let harness = TokenizerHarness::synthetic_byte_bpe(&[b"\":[".to_vec(), b"],\"".to_vec()], b"<eos>").unwrap();
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap();

        let summary = format!("{lead_ws}{first}{tail}");
        let body = serde_json::to_string(&json!({"rows": [{"id": 1}], "summary": summary})).unwrap();
        let framed = format!("{body}\n</result>");
        let verdict = verifier.verify_string_greedy(&framed).unwrap();
        if verdict.is_accepted() {
            proptest::prop_assert!(
                ResultPayload::parse_wire(&body).is_ok(),
                "grammar accepted payload rejected by parse_wire: {body:?}"
            );
        }
    }
}

#[test]
fn sql_cursor_commit_grammar_and_parser_enforce_bounds_and_safety() {
    use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"RETURN".to_vec(),
            b" rows".to_vec(),
            b" empty".to_vec(),
            b"\n</result>".to_vec(),
        ],
        b"<eos>",
    )
    .unwrap();

    let both_lark = ResultPayload::sql_commit_lark_grammar_with_row_bounds(0, None);
    let rows_only_lark = ResultPayload::sql_commit_lark_grammar_with_row_bounds(1, None);
    let empty_only_lark = ResultPayload::sql_commit_lark_grammar_with_row_bounds(0, Some(0));

    let both_verifier =
        GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(both_lark.clone())).unwrap();
    let rows_verifier =
        GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(rows_only_lark)).unwrap();
    let empty_verifier =
        GrammarVerifier::new(harness, GrammarUnderTest::Lark(empty_only_lark)).unwrap();

    let verdict = rows_verifier
        .verify_string_greedy("RETURN rows\nSummary: Matched 3 rows.\n</result>")
        .unwrap();
    assert!(verdict.is_accepted(), "{verdict:?}");
    assert!(!rows_verifier
        .verify_string_greedy("RETURN empty\nSummary: No matching rows.\n</result>")
        .unwrap()
        .is_accepted());

    assert!(empty_verifier
        .verify_string_greedy("RETURN empty\nSummary: Updated 1 row (5\" pipe).\n</result>")
        .unwrap()
        .is_accepted());
    assert!(!empty_verifier
        .verify_string_greedy("RETURN rows\nSummary: Matched 1 row.\n</result>")
        .unwrap()
        .is_accepted());

    let must_accept = [
        "RETURN rows\nSummary: Matched 3 rows.",
        "RETURN rows\nSummary: Returned 3 rows where val > 0 and drift < -2.0.",
        "RETURN empty\nSummary: Change committed and verified.",
        "RETURN empty\nSummary: Updated 5\" pipe; status is OK.",
        "RETURN rows\nSummary: The \"row_count\": field is unavailable.",
        "RETURN rows\nSummary: The \"row_ count\": 0 spelling is nonstandard.",
        "RETURN rows\nSummary: Perubahan disimpan.\nBaris kedua {inline braces ok}.",
    ];
    for body in must_accept {
        let commit = ResultPayload::parse_wire_commit(body).unwrap();
        match commit {
            ResultWireCommit::ReturnRows { .. } => {
                assert_eq!(
                    ResultPayload::parse_wire(body),
                    Err(ResultPayloadError::CursorRowsRequired)
                );
            }
            ResultWireCommit::ReturnEmpty { .. } => {
                assert!(ResultPayload::parse_wire(body).unwrap().rows.is_empty());
            }
            ResultWireCommit::Explicit(_) => panic!("expected cursor-based commit"),
        }
    }

    let must_reject = [
        "RETURN rows",
        "RETURN empty\nSummary: ",
        "RETURN rows\nSummary:    ",
        "RETURN rows\nSummary: 1",
        "RETURN rows\nSummary: RETURN",
        "RETURN rows\nSummary: RETURN summary",
        "RETURN rows\nSummary: [MODE: RESULT]",
        "RETURN rows\nSummary: [\n  {\"id\": 1}\n]",
        "RETURN empty\nSummary: {raw_json:1}",
        "RETURN rows\nSummary: </result>",
        "RETURN empty\nSummary: <|im_end|>",
        "RETURN rows\nSummary: a|>b",
        "RETURN rows\nSummary: Leaked \"row_count\": 3",
        "RETURN empty\nSummary: Leaked \"rowS\"\n : [1]",
        "{\"rows\":[],\"summary\":\"Done.\"}",
    ];
    let suite = GrammarAuditSuite {
        name: "sql_cursor_result_commit".to_string(),
        grammar: GrammarUnderTest::Lark(both_lark),
        must_accept: must_accept.iter().map(|b| format!("{b}\n</result>")).collect(),
        must_reject: must_reject.iter().map(|b| format!("{b}\n</result>")).collect(),
        max_step_micros_budget: 250_000,
    };
    let receipt = both_verifier.verify_batch_suite(&suite).unwrap();
    assert_eq!(receipt.accepted_verified, must_accept.len());
    assert_eq!(receipt.rejected_verified, must_reject.len());
}
