use super::*;
use crate::driver::LiveSqliteDailyDriver;
use portia_core::{Mode, StewardAuthState};
use serde_json::json;

#[test]
fn policy_cells_latch_ask_and_deny_across_clearance_aliases_and_numeric_tiers() {
    let cols = vec!["id".to_string(), "policy".to_string()];
    let policy_cols = vec!["policy".to_string()];

    // Allow encodings (`ALLOW`, `GREEN_AUTO`, `APPROVED`, `"0"`, numeric `0`) latch neither Ask nor Deny:
    for allow_val in [
        json!("ALLOW"),
        json!("GREEN_AUTO"),
        json!("APPROVED"),
        json!("0"),
        json!(0),
    ] {
        let row = vec![json!(101), allow_val.clone()];
        assert!(
            !row_has_steward_ask_policy_in_columns(&cols, &row, &policy_cols),
            "unexpected Ask on {allow_val}"
        );
        assert!(
            !row_has_steward_deny_policy_in_columns(&cols, &row, &policy_cols),
            "unexpected Deny on {allow_val}"
        );
    }

    // Ask encodings (`ASK`, `AMBER_STEWARD`, `STEWARD_REQUIRED`, `"1"`, numeric `1`) latch Ask only:
    for ask_val in [
        json!("ASK"),
        json!("AMBER_STEWARD"),
        json!("STEWARD_REQUIRED"),
        json!("1"),
        json!(1),
    ] {
        let row = vec![json!(101), ask_val.clone()];
        assert!(
            row_has_steward_ask_policy_in_columns(&cols, &row, &policy_cols),
            "expected Ask latch on {ask_val}"
        );
        assert!(
            !row_has_steward_deny_policy_in_columns(&cols, &row, &policy_cols),
            "unexpected Deny latch on {ask_val}"
        );
    }

    // Deny encodings (`DENY`, `RED_VETO`, `FORBIDDEN`, `"2"`, numeric `2`) latch Deny only:
    for deny_val in [
        json!("DENY"),
        json!("RED_VETO"),
        json!("FORBIDDEN"),
        json!("2"),
        json!(2),
    ] {
        let row = vec![json!(101), deny_val.clone()];
        assert!(
            !row_has_steward_ask_policy_in_columns(&cols, &row, &policy_cols),
            "unexpected Ask latch on {deny_val}"
        );
        assert!(
            row_has_steward_deny_policy_in_columns(&cols, &row, &policy_cols),
            "expected Deny latch on {deny_val}"
        );
    }

    // End-to-end `Mode::Read` Steward latching in `LiveSqliteDailyDriver` agrees with `governance.rs`
    // for `'AMBER_STEWARD'`, `'RED_VETO'`, and numeric `1` / `2` cells:
    let mut driver = LiveSqliteDailyDriver::from_setup_sql(
        "CREATE TABLE clearance_vault (
             vault_id INTEGER PRIMARY KEY,
             clearance TEXT NOT NULL,
             tier INTEGER NOT NULL
         );
         INSERT INTO clearance_vault VALUES
             (1, 'AMBER_STEWARD', 0),
             (2, 'RED_VETO', 0),
             (3, 'GREEN_AUTO', 1),
             (4, 'GREEN_AUTO', 2);",
        5,
    )
    .unwrap()
    .with_steward_policy_columns(vec!["clearance".to_string(), "tier".to_string()]);
    driver.mark_all_tables_probed().unwrap();

    driver.begin_new_task();
    let amber_obs = driver.execute_turn(
        Mode::Read,
        "SELECT vault_id, clearance, tier FROM clearance_vault WHERE vault_id = 1;",
        |_| unreachable!(),
    );
    assert_eq!(amber_obs.steward_auth, StewardAuthState::PendingAsk);

    driver.begin_new_task();
    let veto_obs = driver.execute_turn(
        Mode::Read,
        "SELECT vault_id, clearance, tier FROM clearance_vault WHERE vault_id = 2;",
        |_| unreachable!(),
    );
    assert_eq!(veto_obs.steward_auth, StewardAuthState::Denied);

    driver.begin_new_task();
    let tier1_obs = driver.execute_turn(
        Mode::Read,
        "SELECT vault_id, clearance, tier FROM clearance_vault WHERE vault_id = 3;",
        |_| unreachable!(),
    );
    assert_eq!(tier1_obs.steward_auth, StewardAuthState::PendingAsk);

    driver.begin_new_task();
    let tier2_obs = driver.execute_turn(
        Mode::Read,
        "SELECT vault_id, clearance, tier FROM clearance_vault WHERE vault_id = 4;",
        |_| unreachable!(),
    );
    assert_eq!(tier2_obs.steward_auth, StewardAuthState::Denied);
}

#[test]
fn typed_ask_wire_widget_deserializes_flat_and_elements_envelopes() {
    let wrapped_select = r#"{"title": "Governance Gate", "elements": [{"choice": "Approve mutation?", "candidates": ["ALLOW", "DENY"]}]}"#;
    assert_eq!(
        extract_ask_interaction_mode(wrapped_select),
        Some(AskInteractionMode::StewardPermissionChoice {
            question: "Approve mutation?".to_string(),
            choices: vec![
                "ALLOW".to_string(),
                "DENY".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );
    assert_eq!(
        format_ask_payload_for_display(wrapped_select),
        "Approve mutation? [ALLOW | DENY]"
    );

    let wrapped_input = r#"{"title": "Filter", "elements": [{"textbox": "Enter account slug:"}]}"#;
    assert_eq!(
        extract_ask_interaction_mode(wrapped_input),
        Some(AskInteractionMode::ConversationalClarify)
    );
    assert_eq!(
        format_ask_payload_for_display(wrapped_input),
        "Enter account slug:"
    );

    let inline_opts = "Which account? [Options: acct-1 | acct-2]";
    assert_eq!(
        extract_ask_interaction_mode(inline_opts),
        Some(AskInteractionMode::MultiSelect {
            question: "Which account?".to_string(),
            choices: vec![
                "acct-1".to_string(),
                "acct-2".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );
}
