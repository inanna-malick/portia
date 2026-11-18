//! Deterministic cross-seam regressions for prompt `<schema>` partitioning, SQL backslash-quote
//! termination, `<tool_response>` assistant literal preservation, and `{` prose in `Mode::Ask`
//! (`<= 350` LOC).

use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_CONT_K, TOKEN_NEWLINE, TOKEN_SPACE_AS};
use portia_core::relay::{
    has_completed_close_tag_outside_literals, normalize_lotl_wire_chunk, sql_has_unclosed_quote,
    BankResolutionPolicy, RelayMachine, RelayPhase, TypedTurnAction, UnconstrainedGrammarCartridge,
};
use portia_core::{KvPrefillDisposition, LotlNormalizedWireChunk, Mode};
use portia_runtime::{format_lotl_user_prompt_envelope, partition_user_prompt_prefill_spans};

#[test]
fn deterministic_regressions_schema_trailing_newline_ask_brace_prose_and_sql_backslash_quote() {
    // 1. SQLite `'abc\'` closes the single-quoted literal (backslash does NOT escape `'` in SQL!):
    assert!(!sql_has_unclosed_quote("SELECT 'abc\\'"));
    assert!(has_completed_close_tag_outside_literals(
        "SELECT 'abc\\';\n</sql>",
        Mode::Read
    ));

    // 2. Seam A1a: `<schema>...</schema>\n` prompt partition preserves `\n` across JSON-RPC serde:
    let policy = BankResolutionPolicy::AllRequestedMounted;
    let prompt = "<schema>CREATE TABLE t(id INT);</schema>\n";
    let parts =
        partition_user_prompt_prefill_spans(prompt, KvPrefillDisposition::ResetSessionKv, &policy);
    let rebuilt: String = parts
        .iter()
        .map(|p| {
            let j = serde_json::to_string(&p.chunk).unwrap();
            serde_json::from_str::<LotlNormalizedWireChunk>(&j)
                .unwrap()
                .into_inner()
        })
        .collect();
    assert_eq!(rebuilt, format_lotl_user_prompt_envelope(prompt));

    // 3. Seam A1b: `<tool_response>` inside assistant SQL/prose is NEVER rewritten by `normalize_lotl_wire_chunk`:
    let sql_chunk = "</think>\n<sql>\nSELECT '<tool_response>\n{\"b\": 1, \"a\": 2}\n</tool_response>';\n";
    assert_eq!(normalize_lotl_wire_chunk(sql_chunk, Some(Mode::Read)), sql_chunk);

    // 4. Seam A1c: `Mode::Ask` prose starting with `{` + inch-mark `"` closes and parses cleanly,
    //    while non-JSON `{...` in `Mode::Result`/`Mode::Abstain` closes at `</to_user>` without
    //    hanging and fails closed at `TypedTurnAction::parse_for_mode`:
    let ask_prose = "{Context}: 24\" rack — proceed?\n</to_user>";
    assert!(has_completed_close_tag_outside_literals(ask_prose, Mode::Ask));
    assert!(!has_completed_close_tag_outside_literals(ask_prose, Mode::Result));
    assert!(TypedTurnAction::parse_for_mode(Mode::Result, "{Summary}: 24\" rack offline").is_err());

    // 5. Actual JSON in `Mode::Ask` with `\"</to_user>\"` inside a string literal stays masked:
    let mut m = RelayMachine::with_bank_resolution(policy);
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    m.step_trunk_token_under_grammar(TOKEN_SPACE_AS, " AS", &UnconstrainedGrammarCartridge)
        .unwrap();
    m.step_trunk_token_under_grammar(TOKEN_CONT_K, "K", &UnconstrainedGrammarCartridge)
        .unwrap();
    m.step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &UnconstrainedGrammarCartridge)
        .unwrap();
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    m.step_trunk_token_under_grammar(3100, " Ask operator. ", &UnconstrainedGrammarCartridge)
        .unwrap();
    m.step_trunk_token_under_grammar(TOKEN_NEWLINE, "\n", &UnconstrainedGrammarCartridge)
        .unwrap();
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    assert_eq!(m.phase(), RelayPhase::PayloadBody);

    let json_payload = "{\"question\":\"Confirm \\\"</to_user>\\\" rack id?\"}";
    m.step_trunk_token_under_grammar(4100, &json_payload[..20], &UnconstrainedGrammarCartridge)
        .unwrap();
    assert_eq!(m.phase(), RelayPhase::PayloadBody);
    m.step_trunk_token_under_grammar(
        4101,
        &format!("{}\n</to_user>", &json_payload[20..]),
        &UnconstrainedGrammarCartridge,
    )
    .unwrap();
    assert_eq!(m.phase(), RelayPhase::TurnComplete);
    let completed = m.into_completed_turn(|t| vec![t.len() as u32]).unwrap();
    assert_eq!(completed.payload, json_payload);
    assert_eq!(completed.plan, "Ask operator. ");
}
