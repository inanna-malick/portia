//! Straddled-BPE `llguidance` proptests & suites for Unicode `PlanBody` single-line Lark
//! and schema-typed numeric vs. string SQL column Lark (`<= 350` LOC).

use crate::strategies::arb_token_partition_for_bytes;
use crate::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use proptest::prelude::*;

const UNICODE_PLAN_LARK: &str = "start: / [^\\r\\n]*[^ \\t\\r\\n][^\\r\\n]{2,}\\n/";

const TYPED_SQL_MINI_LARK: &str = r#"
start: ( select_stmt | update_stmt ) ";"?
select_stmt: "SELECT"i " " ( "*" | col_ref ) " FROM " table_name ( " WHERE " cmp_expr )?
update_stmt: "UPDATE"i " " table_name " SET " update_assign ( " WHERE " cmp_expr )?
update_assign: num_column_name " = " NUM_LIT | non_num_column_name " = " ( STR_LIT | NUM_LIT )
cmp_expr: num_col_ref " " CMP_OP " " ( NUM_LIT | col_ref )
        | STR_LIT " " CMP_OP " " ( STR_LIT | non_num_col_ref )
        | non_num_col_ref " " ( CMP_OP " " ( STR_LIT | NUM_LIT | col_ref ) | "LIKE "i STR_LIT )
col_ref: num_col_ref | non_num_col_ref
num_col_ref: ( table_name "." )? num_column_name
non_num_col_ref: ( table_name "." )? non_num_column_name
table_name: /(?i:t)/
num_column_name: /(?i:record_id|balance_credits)/
non_num_column_name: /(?i:entity_slug)/
CMP_OP: "=" | "!="
NUM_LIT: /[0-9]+/
STR_LIT: /'[^'\r\n]*'/
"#;

#[test]
fn unicode_plan_and_typed_numeric_sql_suites_enforce_exact_bpe_masking() {
    let merges = [
        b" \xd0\x9f\xd1\x80\xd0\xbe\xd0\xb2".to_vec(),
        b"\xe5\x85\x88\xe6\xa3\x80\xe6\x9f\xa5".to_vec(),
        b"\xe5\xaf\xbe\xe8\xb1\xa1\xe3\x81\xae".to_vec(),
        b" = '".to_vec(),
        b"record_id = '".to_vec(),
        b"entity_slug = '".to_vec(),
    ];
    let tok = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();

    let plan_verifier =
        GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(UNICODE_PLAN_LARK.into()))
            .unwrap();
    let plan_suite = GrammarAuditSuite {
        name: "unicode_plan_lark".into(),
        grammar: GrammarUnderTest::Lark(UNICODE_PLAN_LARK.into()),
        must_accept: vec![
            " Inspect table schema.\n".into(),
            " Проверить таблицу...\n".into(),
            " 対象のテーブルを確認する。\n".into(),
            " 先检查表结构。\n".into(),
        ],
        must_reject: vec![
            "   \n".into(),
            " \t \n".into(),
            "\n".into(),
            " x\n".into(),
        ],
        max_step_micros_budget: 50_000,
    };
    plan_verifier.verify_batch_suite(&plan_suite).unwrap();

    let sql_verifier =
        GrammarVerifier::new(tok, GrammarUnderTest::Lark(TYPED_SQL_MINI_LARK.into())).unwrap();
    let sql_suite = GrammarAuditSuite {
        name: "typed_numeric_sql_lark".into(),
        grammar: GrammarUnderTest::Lark(TYPED_SQL_MINI_LARK.into()),
        must_accept: vec![
            "SELECT * FROM t WHERE entity_slug = 'levain-rye-01a';".into(),
            "SELECT * FROM t WHERE record_id = 42;".into(),
            "UPDATE t SET balance_credits = 1750 WHERE entity_slug = 'levain-rye-01a';".into(),
        ],
        must_reject: vec![
            "SELECT * FROM t WHERE record_id = 'levain-rye-01a';".into(),
            "SELECT * FROM t WHERE 'levain-rye-01a' = record_id;".into(),
            "SELECT * FROM t WHERE record_id LIKE '1%';".into(),
            "UPDATE t SET record_id = 'abc';".into(),
        ],
        max_step_micros_budget: 50_000,
    };
    sql_verifier.verify_batch_suite(&sql_suite).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_unicode_plan_accepts_under_arbitrary_straddled_bpe_partitions(
        plan in prop::sample::select(vec![
            " Проверить таблицу перед запросом.\n",
            " 対象のテーブルを確認する。\n",
            " 先检查表结构。\n",
            " Inspect primary table schema.\n",
        ])
        .prop_flat_map(|s| {
            let tok = TokenizerHarness::synthetic_byte_bpe(
                &[b".\n".to_vec(), b"\xe3\x80\x82\n".to_vec()],
                b"<eos>",
            ).unwrap();
            arb_token_partition_for_bytes(tok, s.as_bytes().to_vec())
                .prop_map(move |part| (s, part))
        })
    ) {
        let (s, part) = plan;
        let tok = TokenizerHarness::synthetic_byte_bpe(
            &[b".\n".to_vec(), b"\xe3\x80\x82\n".to_vec()],
            b"<eos>",
        ).unwrap();
        let verifier = GrammarVerifier::new(tok, GrammarUnderTest::Lark(UNICODE_PLAN_LARK.into())).unwrap();
        prop_assert!(verifier.verify_string_under_partition(s, &part).unwrap().is_accepted());
    }
}
