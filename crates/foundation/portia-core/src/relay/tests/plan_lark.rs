//! `llguidance` + `toktrie` BPE verification for [`super::PLAN_BODY_SINGLE_LINE_LARK`]
//! across English, Russian Cyrillic, Japanese Kana/Kanji, and Chinese plans (`<= 350` LOC).

use super::{
    advance_to_mode, BankResolutionPolicy, GrammarCartridgeSpec, RelayMachine, RelayPhase,
    UnconstrainedGrammarCartridge, PLAN_BODY_SINGLE_LINE_LARK,
};
use crate::{CartridgeBank, Mode};
use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};

#[test]
fn plan_body_single_line_lark_accepts_unicode_scripts_and_rejects_whitespace_only() {
    let merges = [
        b" \xd0\x9f\xd1\x80\xd0\xbe".to_vec(),
        b"\xe5\x85\x88\xe6\xa3\x80".to_vec(),
        b"\xe3\x83\x86\xe3\x83\xbc\xe3\x83\x96\xe3\x83\xab".to_vec(),
        b".\n".to_vec(),
        b"\xe3\x80\x82\n".to_vec(),
        b"   \n".to_vec(),
    ];
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&merges, b"<|im_end|>")
        .expect("build synthetic byte+UTF8 BPE tokenizer");
    let mut relay = RelayMachine::with_bank_resolution(
        BankResolutionPolicy::AllRequestedMounted,
        portia_sql_types::lexer::sql_has_unclosed_quote,
    );
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    advance_to_mode(&mut relay);
    relay.step_trunk_token(50, " Read]\n").unwrap();
    assert_eq!(relay.phase(), RelayPhase::PostModePrefill);
    let header = relay.flush_harness_prefill(|text| {
        assert_eq!(text, "Plan:");
        vec![80, 108, 97, 110, 58]
    }).unwrap().unwrap();
    assert_eq!(header.consumer_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    let mounted = relay.active_span_cartridge(&UnconstrainedGrammarCartridge);
    assert_eq!(mounted, super::SpanCartridge::new(
        CartridgeBank::ModePlan(Mode::Read),
        GrammarCartridgeSpec::lark(PLAN_BODY_SINGLE_LINE_LARK),
    ));
    let lark = mounted.grammar.to_llguidance_lark().unwrap().into_owned();
    let verifier = GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(lark))
    .expect("compile PLAN_BODY_SINGLE_LINE_LARK in llguidance");

    let suite = GrammarAuditSuite {
        name: "unicode_plan_body_single_line".to_string(),
        grammar: GrammarUnderTest::Lark(PLAN_BODY_SINGLE_LINE_LARK.to_string()),
        must_accept: vec![
            " Inspect schema before querying.\n".to_string(),
            " Insert a new row into orders.\n".to_string(),
            " Update status in invoices for target row.\n".to_string(),
            " Delete expired sessions from auth_tokens.\n".to_string(),
            " Return zero matching rows in the query result to the user.\n".to_string(),
            " Проверить таблицу перед запросом.\n".to_string(),
            " 対象のテーブルを確認する。\n".to_string(),
            " 先检查表结构。\n".to_string(),
            " 查表结构\n".to_string(),
        ],
        must_reject: vec![
            "\n".to_string(),
            " \n".to_string(),
            "   \n".to_string(),
            " \t  \n".to_string(),
            "     \t   \n".to_string(),
            "ab\n".to_string(),
            " a\n".to_string(),
            " ab\n".to_string(),
            " First line\nSecond line\n".to_string(),
            " Проверить\r\n".to_string(),
            " SELECT * FROM billing WHERE date = '2023-10-31';\n".to_string(),
            "   SELECT id FROM users\n".to_string(),
            " SHOW TABLES;\n".to_string(),
            " DESCRIBE hosting_subscribers;\n".to_string(),
            " INSERT INTO t1 VALUES (1);\n".to_string(),
            " UPDATE t1 SET qty = 2;\n".to_string(),
            " DELETE FROM t1 WHERE id = 1;\n".to_string(),
            " WITH cte AS (SELECT 1) SELECT * FROM cte;\n".to_string(),
            " RETURN rows\n".to_string(),
            " Connect to SQLite3, query `SELECT * FROM billing WHERE date = '2024-10-31'`.\n".to_string(),
            " Inspect `usage_invoices` columns.\n".to_string(),
        ],
        max_step_micros_budget: 50_000,
    };

    let receipt = verifier
        .verify_batch_suite(&suite)
        .expect("Unicode plan-body suite must pass llguidance token masking");
    assert_eq!(receipt.accepted_verified, 9);
    assert_eq!(receipt.rejected_verified, 21);

    for plan in &suite.must_accept {
        let byte_partition: Vec<u32> = plan.as_bytes().iter().map(|&b| u32::from(b)).collect();
        assert!(
            verifier
                .verify_string_under_partition(plan, &byte_partition)
                .expect("byte-level UTF-8 partition check")
                .is_accepted(),
            "byte-split UTF-8 plan {plan:?} must accept newline cleanly"
        );
    }
}
