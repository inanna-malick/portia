#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, StewardAuthState};
use std::collections::BTreeSet;

#[test]
fn ordinary_sqlite_session_ignores_incidental_ask_cells_and_skips_unconfigured_multiselect() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE support_tickets (
                ticket_id INTEGER PRIMARY KEY,
                customer_slug TEXT NOT NULL,
                intent_tag TEXT NOT NULL,
                priority INTEGER NOT NULL
            );
            INSERT INTO support_tickets VALUES (1, 'ACME-01', 'ASK', 2);
            INSERT INTO support_tickets VALUES (2, 'ACME-02', 'ASK', 3);",
        5,
    )
    .unwrap();
    assert!(driver.steward_policy_columns().is_empty());
    assert!(!driver.candidate_disambiguation_enabled());

    let read_obs = driver.execute_turn(Mode::Read, "SELECT * FROM support_tickets;", |_| {
        Ok("ALLOW".into())
    });
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 2);

    assert!(!driver.has_pending_steward_ask_row());
    assert!(driver.task_candidate_choices().is_empty());
    assert_eq!(
        driver.ask_interaction_mode("Which ticket should we update?"),
        AskInteractionMode::ConversationalClarify
    );

    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE support_tickets SET priority = 1 WHERE ticket_id = 1;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        write_obs.ok,
        "ordinary table write should not be blocked by incidental 'ASK' cell: {:?}",
        write_obs.error
    );
    assert_eq!(write_obs.rows_affected, 1);
}

pub(super) fn open_grants_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE incidents (
                incident_id INTEGER PRIMARY KEY,
                pop_code TEXT NOT NULL,
                rate_bps INTEGER NOT NULL,
                write_guard TEXT NOT NULL
            );
            CREATE TABLE incident_notes (
                note_id INTEGER PRIMARY KEY,
                incident_id INTEGER NOT NULL,
                body TEXT NOT NULL
            );
            INSERT INTO incidents VALUES
                (101, 'NRT-04', 4200, 'ALLOW'),
                (102, 'HND-02', 1800, 'ASK');",
        4,
    )
    .unwrap()
    .with_steward_policy_columns(["write_guard"])
}

#[test]
fn granted_steward_allow_seals_result_until_write_executes_in_the_same_task() {
    let mut driver = open_grants_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "SHOW TABLES;", |_| Ok(String::new()))
        .ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(String::new()))
        .ok);
    let read = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 102;",
        |_| Ok(String::new()),
    );
    assert!(read.ok);
    assert!(driver.has_pending_steward_ask_row());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    let grant = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert!(grant.ok);
    assert!(driver.task_steward_grant_approved());
    let modes_after_grant = driver.legal_modes().unwrap();
    assert!(
        modes_after_grant.as_slice().contains(&Mode::Write),
        "a granted ALLOW must open Mode::Write: {modes_after_grant:?}"
    );
    assert!(
        !modes_after_grant.as_slice().contains(&Mode::Result),
        "a granted ALLOW must seal Mode::Result until the authorized change lands: {modes_after_grant:?}"
    );
    assert!(modes_after_grant.as_slice().contains(&Mode::Abstain));

    let write = driver.execute_turn(
        Mode::Write,
        "UPDATE incidents SET rate_bps = 1500 WHERE incident_id = 102;",
        |_| Ok(String::new()),
    );
    assert!(write.ok, "{:?}", write.error);
    assert_eq!(write.rows_affected, 1);
    assert!(driver.task_write_executed());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    driver.begin_new_task();
    assert!(!driver.task_write_executed());
    assert!(!driver.task_steward_grant_approved());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(driver.catalog_discovered() && !driver.probed_table_names().is_empty());
    assert_eq!(driver.probed_table_names().len(), 1);
}

#[test]
fn steward_deny_seals_result_and_leaves_abstain_as_the_terminal_route() {
    let mut driver = open_grants_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(String::new()))
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new()),
        )
        .ok);
    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    assert!(driver
        .execute_turn(Mode::Ask, question, |_| Ok("DENY".into()))
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::OperatorVeto);
    let modes = driver.legal_modes().unwrap();
    assert!(!modes.as_slice().contains(&Mode::Write));
    assert!(!modes.as_slice().contains(&Mode::Result));
    assert!(!modes.as_slice().contains(&Mode::Probe));
    assert!(modes.as_slice().contains(&Mode::Abstain));
    assert!(driver
        .execute_turn(
            Mode::Abstain,
            "The Steward denied this change; no rows were changed.",
            |_| Ok(String::new())
        )
        .ok);
}

mod probe_lattice_proptests {
    use super::*;
    use proptest::prelude::*;

    fn probe_until_sealed(driver: &mut LiveSqlSessionDriver) -> usize {
        let mut probe_turns = 0usize;
        while driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe) {
            let catalog_known = driver.catalog_discovered();
            let remaining: Vec<String> = {
                let (all, probed) = driver.inspect_epistemic_schema_state().unwrap();
                let probed_low: BTreeSet<String> = probed
                    .iter()
                    .map(|s| s.table_name.to_ascii_lowercase())
                    .collect();
                all.into_iter()
                    .filter(|t| !probed_low.contains(&t.to_ascii_lowercase()))
                    .collect()
            };
            let payload = match (catalog_known, remaining.first()) {
                (_, Some(table)) => format!("DESCRIBE \"{table}\";"),
                (false, None) => "SHOW TABLES;".to_string(),
                (true, None) => panic!(
                    "Mode::Probe stayed legal with a fully probed catalog and no probe target"
                ),
            };
            let obs = driver.execute_turn(Mode::Probe, &payload, |_| Ok(String::new()));
            assert!(obs.ok, "probe turn failed for {payload:?}: {:?}", obs.error);
            probe_turns += 1;
            assert!(
                probe_turns <= 64,
                "Mode::Probe did not terminate within the finite catalog budget"
            );
        }
        probe_turns
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn prop_probe_lattice_terminates_and_never_reopens(
            table_count in 1usize..=24usize,
            rows_per_table in 0usize..=3usize,
        ) {
            let mut schema = String::new();
            for t in 0..table_count {
                schema.push_str(&format!(
                    "CREATE TABLE domain_{t:02} (record_id INTEGER PRIMARY KEY, label TEXT, amount INTEGER);"
                ));
                for r in 0..rows_per_table {
                    schema.push_str(&format!(
                        "INSERT INTO domain_{t:02} VALUES ({}, 'label-{r}', {});",
                        r + 1,
                        r * 7
                    ));
                }
            }
            let mut driver = LiveSqlSessionDriver::from_setup_sql(&schema, 4).unwrap();

            let budget = 1 + table_count;
            let probe_turns = probe_until_sealed(&mut driver);
            prop_assert!(probe_turns <= budget);
            prop_assert!(driver.catalog_discovered());
            prop_assert_eq!(driver.probed_table_names().len(), table_count);
            let (all, probed) = driver.inspect_epistemic_schema_state().unwrap();
            prop_assert_eq!(all.len(), table_count);
            prop_assert_eq!(probed.len(), table_count);

            let modes = driver.legal_modes().unwrap();
            prop_assert!(!modes.as_slice().contains(&Mode::Probe));
            prop_assert!(modes.as_slice().contains(&Mode::Read));
            prop_assert!(modes.as_slice().contains(&Mode::Result));
            prop_assert!(driver.payload_grammar_spec(Mode::Probe).is_err());
            let last_sql = format!("SELECT record_id, amount FROM domain_{:02};", table_count - 1);
            let first_sql = "SELECT record_id, label FROM domain_00;".to_string();
            prop_assert!(driver
                .execute_turn(Mode::Read, &last_sql, |_| Ok(String::new()))
                .ok);
            prop_assert!(driver
                .execute_turn(Mode::Read, &first_sql, |_| Ok(String::new()))
                .ok);
            prop_assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

            driver.begin_new_task();
            prop_assert!(driver.catalog_discovered());
            prop_assert_eq!(driver.probed_table_names().len(), table_count);
            prop_assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
        }
    }
}
