//! `llguidance` + `toktrie` BPE verification for [`super::PLAN_BODY_SINGLE_LINE_LARK`]
//! across English, Russian Cyrillic, Japanese Kana/Kanji, and Chinese plans (`<= 350` LOC).

use super::PLAN_BODY_SINGLE_LINE_LARK;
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
    let verifier = GrammarVerifier::new(
        tokenizer,
        GrammarUnderTest::Lark(PLAN_BODY_SINGLE_LINE_LARK.to_string()),
    )
    .expect("compile PLAN_BODY_SINGLE_LINE_LARK in llguidance");

    let suite = GrammarAuditSuite {
        name: "unicode_plan_body_single_line".to_string(),
        grammar: GrammarUnderTest::Lark(PLAN_BODY_SINGLE_LINE_LARK.to_string()),
        must_accept: vec![
            " Inspect schema before querying.\n".to_string(),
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
        ],
        max_step_micros_budget: 50_000,
    };

    let receipt = verifier
        .verify_batch_suite(&suite)
        .expect("Unicode plan-body suite must pass llguidance token masking");
    assert_eq!(receipt.accepted_verified, 5);
    assert_eq!(receipt.rejected_verified, 10);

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
