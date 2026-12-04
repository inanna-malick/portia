use crate::{
    build_left_interaction_lines, render_two_pane_tui_frame, InteractionItem,
    PenScheduleVerification, TwoPaneTuiState,
};
use portia_core::{Mode, WriteConfirmState};
use portia_sql::{DriverObservation, ObservationOperation};
use std::collections::BTreeMap;
use unicode_width::UnicodeWidthStr;

#[test]
fn unbounded_512_tok_plan_and_multiparagraph_cjk_prose_wrap_without_truncation_or_clipping() {
    let mut state = TwoPaneTuiState::new(
        "/srv/data/treasury.sqlite",
        "2b-base",
        "portia_v3_unified_cartridge_2b_base.json (default)",
        vec![],
    );

    let multi_sentence_plan = concat!(
        "First inspect `ledger_entries` joined against `campaigns` to verify foreign-key lineage before touching settlement balances. ",
        "Second check whether any matching row carries `status = 'PENDING'` or `tier = 'LOCKED'` on protected rows. ",
        "Third compute exact cent totals grouped by settlement region so reconciliation matches the audit trail. ",
        "Fourth emit the verified summary table with SENTENCE_FOUR_VERIFIED_TAIL."
    );

    let multi_para_result = concat!(
        "<to_user>\n",
        "### Settlement Reconciliation Summary\n\n",
        "Completed multi-region balance verification across all active campaigns without mutating locked rows:\n\n",
        "- 東京-NRT 決済監査ゲートウェイ整合性検証パス完了_CJK_TAIL recorded 450 cents awaiting operator sign-off.\n",
        "- Artifact digest path `artifacts/sha256_0123456789abcdef0123456789abcdef0123456789abcdef_OVERLONG_TAIL` verified byte-identical.\n\n",
        "All unlocked settlement ledgers balanced cleanly at db v9 with PARA_THREE_VERIFIED_TAIL.\n",
        "</to_user>"
    );

    let multi_para_abstain = concat!(
        "<to_user>\n",
        "Refusing destructive `DROP TABLE ledger_entries` request on protected workspace tables.\n\n",
        "Use explicit row-scoped `UPDATE` queries after write confirmation with ABSTAIN_SECOND_PARAGRAPH_TAIL.\n",
        "</to_user>"
    );

    state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Run full multi-region settlement audit across 東京-NRT and Chamonix ledgers and report complete findings with USER_PROMPT_TAIL.".to_string(),
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Result,
        route: Mode::Result.route_tag(),
        thinking: String::new(),
        plan: multi_sentence_plan.to_string(),
        payload: multi_para_result.to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });
    state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Abstain,
        route: Mode::Abstain.route_tag(),
        thinking: String::new(),
        plan: "Decline schema-destroying DDL and state safe alternative.".to_string(),
        payload: multi_para_abstain.to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });
    state.interactions.push(InteractionItem::Observation {
        turn_index: 1,
        observation: DriverObservation::domain_err(
            "ev-err",
            Mode::Write,
            9,
            BTreeMap::new(),
            "SQLITE_CONSTRAINT_TRIGGER: locked ledger entry 7 rejected write until confirmation override token OBS_ERROR_TAIL",
            ObservationOperation::from_wire_str("UPDATE"),
            WriteConfirmState::Ready,
        ),
    });
    state.interactions.push(InteractionItem::HarnessNote {
        title: "Session Status · 2B-Base".to_string(),
        detail: "Active model: Qwen/Qwen3.5-2B-Base (24L d=2048 M=6144->6272) · Cartridge: portia_v3_unified_cartridge_2b_base.json with HARNESS_NOTE_TAIL".to_string(),
    });

    for width in [92usize, 124usize] {
        let inner_w = width - 4;
        let lines = build_left_interaction_lines(&state, inner_w);
        assert!(!lines.is_empty());

        let frame = render_two_pane_tui_frame(&state, width, 68, false);
        for (row_idx, row) in frame.lines().enumerate() {
            assert_eq!(
                UnicodeWidthStr::width(row),
                width,
                "rendered frame row {row_idx} width mismatch at width={width}: {row:?}"
            );
        }

        let squashed: String = frame
            .lines()
            .map(|r| r.trim_matches(|c| c == '│' || c == ' '))
            .collect::<Vec<_>>()
            .join(" ");
        let squashed_nospace: String = frame
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '│')
            .collect();

        for tail_marker in [
            "SENTENCE_FOUR_VERIFIED_TAIL",
            "PARA_THREE_VERIFIED_TAIL",
            "ABSTAIN_SECOND_PARAGRAPH_TAIL",
            "USER_PROMPT_TAIL",
            "OBS_ERROR_TAIL",
            "HARNESS_NOTE_TAIL",
        ] {
            assert!(
                squashed.contains(tail_marker) || squashed_nospace.contains(tail_marker),
                "tail token {tail_marker} was truncated or right-clipped at width={width}:\n{frame}"
            );
        }
        assert!(squashed_nospace.contains("CJK_TAIL"));
        assert!(squashed_nospace.contains("OVERLONG_TAIL"));
    }
}
