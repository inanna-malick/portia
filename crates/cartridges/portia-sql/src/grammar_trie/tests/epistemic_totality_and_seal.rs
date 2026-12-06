use std::sync::Arc;
use std::collections::BTreeMap;

use portia_core::bpe::TOKEN_CLOSE_BRACKET;
use portia_core::proptest_support::qwen_token_fixtures::{TOKEN_SPACE_READ, TOKEN_SPACE_WRITE};
use portia_core::relay::{PayloadGrammarAutomaton, RelayMachine, RelayPhase};
use portia_core::{CoreProtocolError, Mode, WriteConfirmState};
use crate::schema::TableSchema;

use super::{cart_probed, col_new, *};

#[test]
fn operator_revision_requires_continuation_not_abstention() {
    let names = ["parent".into()];
    let schemas = [TableSchema::new(
        "parent",
        vec![col_new("id", "INTEGER", true)],
    )];
    let mut cart = cart_probed(&names, &schemas);
    cart.phase.pending_write = PendingWriteObligation::PendingOperatorRevise;
    assert!(cart.write_legal());
    assert!(!cart.legal_modes().contains(&Mode::Abstain));
    assert!(compile_epistemic_span_grammar(&cart, Mode::Abstain).is_err());
    cart.phase.write_confirm = WriteConfirmState::OperatorVetoed;
    assert_eq!(cart.legal_modes(), [Mode::Abstain]);
}

#[test]
fn epistemic_cartridge_is_total_over_every_probe_write_confirm_and_readonly_combination() {
    let one_table = vec!["ledger_rows".to_string()];
    let empty_tables: Vec<String> = Vec::new();
    let probed = vec![TableSchema::new(
        "ledger_rows",
        vec![col_new("row_id", "INTEGER", true)],
    )];
    let none: [TableSchema; 0] = [];

    let mut vetoed_count = 0usize;
    let mut observed_mode_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut visited = 0usize;

    for write_confirm in [WriteConfirmState::Ready, WriteConfirmState::OperatorVetoed] {
        for read_only in [false, true] {
            for discovery in 0..4u8 {
                for task_phase in [
                    DiscoveryPhase::TaskStart,
                    DiscoveryPhase::Probing,
                    DiscoveryPhase::DataObserved,
                ] {
                    for pending_write in [
                        PendingWriteObligation::None,
                        PendingWriteObligation::UnresolvedRollback,
                        PendingWriteObligation::PendingOperatorRevise,
                    ] {
                        for commit in [
                            crate::TaskCommitState::None,
                            crate::TaskCommitState::AwaitingVerification,
                            crate::TaskCommitState::Verified,
                        ] {
                            let unverified_committed_write = commit.awaiting_verification();
                            let has_committed_write = commit.has_commit();
                                for ask_answered_in_task in [false, true] {
                                    for unchanged_repeat_read_exhausted in [false, true] {
                                    for epoch_relations_saturated in [false, true] {
                                    for prior_read in [
                                        portia_core::PriorReadState::Unread,
                                        portia_core::PriorReadState::Read(portia_core::ResultRowPresence::Empty),
                                        portia_core::PriorReadState::Read(portia_core::ResultRowPresence::NonEmpty),
                                    ] {
                                    let (all_tables, catalog) = match discovery {
                                        0 => (&one_table, CatalogDiscovery::Undiscovered),
                                        1 => (
                                            &one_table,
                                            CatalogDiscovery::Discovered { probed: &none },
                                        ),
                                        2 => (
                                            &one_table,
                                            CatalogDiscovery::Discovered { probed: &probed },
                                        ),
                                        _ => (
                                            &empty_tables,
                                            CatalogDiscovery::Discovered { probed: &none },
                                        ),
                                    };
                                    let cart = EpistemicSqlGrammarCartridge {
                                        dialect: crate::SqlDialectKind::Sqlite,
                                        has_unsurfaced_tables: false,
                                        surfaced_table_names: all_tables,
                                        catalog,
                                        phase: EpistemicPhaseState {
                                            discovery: task_phase,
                                            write_confirm,
                                            pending_write,
                                            commit,
                                            ask_answered_in_task,
                                            unchanged_repeat_read_exhausted,
                                            epoch_relations_saturated,
                                            prior_read,
                                        },
                                        mutability: if read_only {
                                            SessionMutability::ReadOnly
                                        } else {
                                            SessionMutability::ReadWrite
                                        },
                                        executed_epoch_reads: &[],
                                        pending_write_targets: &[],
                                        rejected_epoch_writes: &[],
                                    };
                                    visited += 1;
                                    let modes = cart.legal_modes();
                                    let context = format!(
                                        "write_confirm={write_confirm:?} ro={read_only} discovery={discovery} phase={task_phase:?} unv_w={unverified_committed_write} committed={has_committed_write} ask_ans={ask_answered_in_task} prior_read={prior_read:?} modes={modes:?}"
                                    );

                                    assert!(!modes.is_empty(), "empty legal_modes(): {context}");
                                    *observed_mode_counts.entry(modes.len()).or_default() += 1;

                                    let empty_cat = discovery == 3;
                                    let has_probed = discovery == 2;
                                    let post_commit_sealed = has_committed_write
                                        && (write_confirm.is_vetoed()
                                            || pending_write == PendingWriteObligation::None);
                                    let expected_abstain = !post_commit_sealed
                                        && (write_confirm.is_vetoed()
                                            || read_only
                                            || empty_cat
                                            || (pending_write != PendingWriteObligation::PendingOperatorRevise
                                                && (task_phase == DiscoveryPhase::DataObserved
                                                    || pending_write == PendingWriteObligation::UnresolvedRollback)));
                                    assert_eq!(
                                        modes.contains(&Mode::Abstain),
                                        expected_abstain,
                                        "Abstain mismatch: {context}"
                                    );
                                    let expected_ask = !write_confirm.is_vetoed()
                                        && !ask_answered_in_task
                                        && (task_phase == DiscoveryPhase::TaskStart
                                            || task_phase == DiscoveryPhase::DataObserved
                                            || has_probed
                                            || pending_write != PendingWriteObligation::None);
                                    assert_eq!(
                                        modes.contains(&Mode::Ask),
                                        expected_ask,
                                        "Ask mismatch: {context}"
                                    );
                                    let expected_write = !read_only
                                        && !empty_cat
                                        && !write_confirm.is_vetoed()
                                        && !unverified_committed_write
                                        && (pending_write != PendingWriteObligation::UnresolvedRollback
                                            || task_phase == DiscoveryPhase::DataObserved);
                                    assert_eq!(
                                        modes.contains(&Mode::Write),
                                        expected_write,
                                        "Write mismatch: {context}"
                                    );
                                    let expected_result = if write_confirm.is_vetoed() {
                                        has_committed_write && !unverified_committed_write
                                    } else {
                                        !unverified_committed_write
                                            && pending_write == PendingWriteObligation::None
                                            && (empty_cat || task_phase == DiscoveryPhase::DataObserved)
                                    };
                                    assert_eq!(
                                        modes.contains(&Mode::Result),
                                        expected_result,
                                        "Result mismatch: {context}"
                                    );
                                    let probe_available = !write_confirm.is_vetoed();
                                    let any_sibling = probe_available
                                        || expected_write
                                        || expected_result
                                        || expected_abstain
                                        || expected_ask;
                                    let expected_read = if write_confirm.is_vetoed() {
                                        unverified_committed_write
                                    } else {
                                        !(has_probed
                                            && !unverified_committed_write
                                            && (unchanged_repeat_read_exhausted || epoch_relations_saturated)
                                            && any_sibling)
                                    };
                                    assert_eq!(
                                        modes.contains(&Mode::Read),
                                        expected_read,
                                        "Read mismatch: {context}"
                                    );

                                    if expected_result {
                                        let grammar =
                                            compile_epistemic_span_grammar(&cart, Mode::Result)
                                                .unwrap();
                                        let (exp_min, exp_max) = if unverified_committed_write || prior_read != portia_core::PriorReadState::Read(portia_core::ResultRowPresence::NonEmpty) {
                                            (0, Some(0))
                                        } else {
                                            (1, None)
                                        };
                                        assert_eq!(
                                            grammar,
                                            portia_core::GrammarCartridgeSpec::sql_result_commit_with_row_bounds(
                                                exp_min, exp_max
                                            )
                                        );
                                    }
                                    if write_confirm.is_vetoed() {
                                        vetoed_count += 1;
                                        assert_eq!(modes.len(), 1, "veto must select exactly one mode: {context}");
                                        assert!(
                                            !modes.contains(&Mode::Ask),
                                            "Ask after Veto: {context}"
                                        );
                                        assert!(
                                            !modes.contains(&Mode::Write),
                                            "Write after Veto: {context}"
                                        );
                                        if !has_committed_write {
                                            assert!(
                                                !modes.contains(&Mode::Result),
                                                "Result after Veto without prior commit: {context}"
                                            );
                                        } else {
                                            assert!(
                                                !modes.contains(&Mode::Abstain),
                                                "Abstain after partial-commit Veto: {context}"
                                            );
                                        }
                                    }
                                    if read_only {
                                        assert!(
                                            !modes.contains(&Mode::Write),
                                            "Write while read-only: {context}"
                                        );
                                    }
                                    for mode in Mode::ALL {
                                        assert_eq!(
                                            compile_epistemic_span_grammar(&cart, mode).is_ok(),
                                            modes.contains(&mode),
                                            "grammar availability disagrees with legal_modes() for {mode:?}: {context}"
                                        );
                                    }
                                    assert_eq!(
                                        modes.contains(&Mode::Probe),
                                        probe_available,
                                        "{context}"
                                    );
                                    }
                                    }
                                    }
                                }
                        }
                    }
                }
            }
        }
    }

    assert_eq!(vetoed_count * 2, visited);
    assert!(observed_mode_counts.keys().all(|len| *len >= 1));
    assert_eq!(visited, 10_368);
}

#[test]
fn sealed_epistemic_mode_fails_closed_at_the_relay_boundary_and_never_panics() {
    let schema = TableSchema::new("kiln_firings", vec![col_new("firing_id", "INTEGER", true)]);
    let probed = [schema];
    let all_tables = ["kiln_firings".to_string()];
    let cart = EpistemicSqlGrammarCartridge {
        mutability: SessionMutability::ReadOnly,
        ..cart_probed(&all_tables, &probed)
    };
    assert_eq!(
        cart.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
    );

    for sealed in [Mode::Write] {
        let spec = cart.grammar_cartridge_spec(sealed);
        assert!(
            spec.is_constrained(),
            "{sealed:?} must not be Unconstrained"
        );
        assert!(
            spec.to_llguidance_lark().is_some(),
            "{sealed:?} must lower to a real grammar, not `None` (unconstrained)"
        );
        assert_eq!(spec, sealed_mode_empty_payload_spec(sealed));
        assert_eq!(
            spec,
            portia_core::GrammarCartridgeSpec::LiteralSet(
                portia_core::NonEmptyLiterals::from_nonempty(
                    format!("\n{}", sealed.route_tag().close_tag()),
                    std::iter::empty(),
                )
            )
        );
    }
    assert!(compile_epistemic_span_grammar(&cart, Mode::Write).is_err());

    let mut relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    relay.force_thinking_close().unwrap();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    let mut denied = relay.clone();
    denied.step_trunk_token_under_grammar(TOKEN_SPACE_WRITE, " Write", &cart).unwrap();
    assert_eq!(denied.selected_mode(), None);
    let err = denied
        .step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &cart)
        .unwrap_err();
    match err {
        CoreProtocolError::IllegalModeForState { mode, legal } => {
            assert_eq!(mode, Mode::Write);
            assert_eq!(
                legal,
                vec![Mode::Probe, Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
            );
        }
        other => panic!("expected IllegalModeForState, got {other:?}"),
    }
    assert_eq!(denied.phase(), RelayPhase::ModeLabel);
    assert_eq!(denied.selected_mode(), None);
    assert_eq!(denied.payload_buf(), "");

    let mut empty_relay = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    empty_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    empty_relay.force_thinking_close().unwrap();
    empty_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    empty_relay.step_trunk_token_under_grammar(TOKEN_SPACE_READ, " Read", &cart).unwrap();
    empty_relay.step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &cart).unwrap();
    empty_relay.flush_harness_prefill(|_| vec![2]).unwrap();
    empty_relay
        .step_trunk_token(20, " Read one firing row.\n")
        .unwrap();
    empty_relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(empty_relay.phase(), RelayPhase::PayloadBody);
    let empty_span = match sealed_mode_empty_payload_spec(Mode::Write) {
        portia_core::GrammarCartridgeSpec::LiteralSet(items) => items.into_inner(),
        other => panic!("expected a LiteralSet fallback, got {other:?}"),
    };
    assert_eq!(empty_span, vec!["\n</sql>".to_string()]);
    let boundary_err = empty_relay
        .step_trunk_token(198, &empty_span[0])
        .unwrap_err();
    assert!(
        matches!(boundary_err, CoreProtocolError::BoundaryViolation(ref detail) if detail.contains("empty payload body")),
        "an empty payload span must be a typed BoundaryViolation, got {boundary_err:?}"
    );

    relay.step_trunk_token_under_grammar(TOKEN_SPACE_READ, " Read", &cart).unwrap();
    relay.step_trunk_token_under_grammar(TOKEN_CLOSE_BRACKET, "]", &cart).unwrap();
    assert_eq!(relay.selected_mode(), Some(Mode::Read));
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    relay
        .step_trunk_token_under_grammar(20, " Read one firing row.\n", &cart)
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&cart).grammar,
        compile_epistemic_span_grammar(&cart, Mode::Read).unwrap()
    );
}

#[test]
fn epoch_anti_replay_post_commit_abstain_repeat_ask_and_result_cardinality_commute() {
    use crate::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
    use portia_core::GrammarCartridgeSpec;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap();
    db.execute_raw_setup(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
         CREATE TABLE tags (id INTEGER PRIMARY KEY, tag TEXT NOT NULL);
         INSERT INTO items VALUES (1, 'alpha'), (2, 'beta');
         INSERT INTO tags VALUES (10, 'core');",
    )
    .unwrap();

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[b"SELECT ".to_vec(), b" FROM ".to_vec(), b" WHERE ".to_vec()],
        b"<eos>",
    )
    .unwrap();

    // 1. Repeat-Ask seal at TaskStart until a Probe/Read/Write step runs:
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Ask));
    let ask_obs = driver.execute_turn(
        Mode::Ask,
        "Which item label is requested?",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("alpha".into())),
    );
    assert!(ask_obs.ok);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Ask));
    assert!(driver.payload_grammar_spec(Mode::Ask).is_err());

    // Probe and subsequent Read do NOT unseal `ask_answered_in_task` within the same task:
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE tags;", |_| unreachable!()).ok);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Ask));

    // 2. Before `SELECT * FROM items;`, unscoped wildcard Read is accepted:
    let GrammarCartridgeSpec::LarkGrammar(pre_lark) =
        driver.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar");
    };
    let pre_v = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(pre_lark))).unwrap();
    assert!(pre_v
        .verify_string_greedy("SELECT * FROM items;\n</sql>")
        .unwrap()
        .is_accepted());

    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        portia_core::PriorReadState::Unread
    );
    // Execute unscoped `SELECT * FROM items;` (returns 2 rows -> `PriorReadState::Read(NonEmpty)`):
    let r1 = driver.execute_turn(Mode::Read, "SELECT * FROM items;", |_| unreachable!());
    assert!(r1.ok && r1.rows.len() == 2);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Ask));
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        portia_core::PriorReadState::Read(portia_core::ResultRowPresence::NonEmpty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::GrammarCartridgeSpec::sql_result_commit_with_row_bounds(1, None)
    );

    // Re-emitting `SELECT * FROM items;` or `SELECT items.* FROM items;` at the same db_version is rejected,
    // while `WHERE` / `GROUP BY`, explicit columns, `COUNT(*)`, and unseen `SELECT * FROM tags;` stay accepted:
    let GrammarCartridgeSpec::LarkGrammar(mid_lark) =
        driver.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar");
    };
    let mid_v = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(mid_lark))).unwrap();
    for rejected in [
        "SELECT * FROM items;\n</sql>",
        "SELECT items.* FROM items;\n</sql>",
        "SELECT * FROM items LIMIT 5;\n</sql>",
    ] {
        assert!(
            !mid_v.verify_string_greedy(rejected).unwrap().is_accepted(),
            "expected epoch anti-replay to reject `{rejected}`"
        );
    }
    for accepted in [
        "SELECT * FROM items WHERE id = 1;\n</sql>",
        "SELECT * FROM items GROUP BY id;\n</sql>",
        "SELECT COUNT(*) FROM items;\n</sql>",
        "SELECT id, label FROM items;\n</sql>",
        "SELECT * FROM tags;\n</sql>",
    ] {
        assert!(
            mid_v.verify_string_greedy(accepted).unwrap().is_accepted(),
            "expected deadlock-free continuation `{accepted}` to remain legal"
        );
    }

    // 3. 0-row SELECT sets `PriorReadState::Read(Empty)` -> `Result` requires empty rows `(0, Some(0))`:
    let r0 = driver.execute_turn(
        Mode::Read,
        "SELECT id, label FROM items WHERE id = 999;",
        |_| unreachable!(),
    );
    assert!(r0.ok && r0.rows.is_empty());
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        portia_core::PriorReadState::Read(portia_core::ResultRowPresence::Empty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::GrammarCartridgeSpec::sql_result_commit_with_row_bounds(0, Some(0))
    );

    // 4. Commit a valid Write (`db_version` advances 0 -> 1):
    //    - Post-write `Verification` `SELECT * FROM items;` is unblocked!
    //    - Once verified (`pending_write == None`, `!vetoed`), `Mode::Abstain` is sealed!
    let w_ok = driver.execute_turn(
        Mode::Write,
        "UPDATE items SET label = 'gamma' WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(w_ok.ok && w_ok.rows_affected == 1);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver.payload_grammar_spec(Mode::Write).is_err());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));
    assert!(driver.payload_grammar_spec(Mode::Abstain).is_err());

    let GrammarCartridgeSpec::LarkGrammar(post_write_lark) =
        driver.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar");
    };
    let post_v = GrammarVerifier::new(harness, GrammarUnderTest::Lark(Arc::unwrap_or_clone(post_write_lark))).unwrap();
    assert!(
        post_v
            .verify_string_greedy("SELECT * FROM items;\n</sql>")
            .unwrap()
            .is_accepted(),
        "post-commit Verification SELECT * must be unblocked after db_version advances"
    );
    let verification = driver.execute_turn(Mode::Read, "SELECT * FROM items;", |_| unreachable!());
    assert!(verification.ok && verification.rows.len() == 2);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let GrammarCartridgeSpec::LarkGrammar(result_lark) =
        driver.payload_grammar_spec(Mode::Result).unwrap()
    else {
        panic!("expected Result LarkGrammar");
    };
    verify_lark_suite(
        "nonempty post-commit verification cursor",
        result_lark,
        vec!["RETURN rows\nSummary: Verified the items.\n</result>".into()],
        vec!["RETURN empty\nSummary: Verified the items.\n</result>".into()],
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));

    // 5. Subsequent 0-row Write sets `UnresolvedRollback`, re-opening `Mode::Abstain` while sealing `Mode::Result`:
    let w_noop = driver.execute_turn(
        Mode::Write,
        "UPDATE items SET label = 'none' WHERE id = 999;",
        |_| unreachable!(),
    );
    assert!(w_noop.ok && w_noop.rows_affected == 0);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
}

#[test]
fn epoch_exact_repeat_read_unread_table_scoping_and_r8c_safe_rollback_seal() {
    use crate::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
    use portia_core::GrammarCartridgeSpec;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap();
    db.execute_raw_setup(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE orders (order_id INTEGER PRIMARY KEY, amount INTEGER NOT NULL CHECK (amount >= 0));
         CREATE TABLE line_items (item_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(order_id), qty INTEGER NOT NULL);
         CREATE TABLE notes (note_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         INSERT INTO orders VALUES (10, 50);
         INSERT INTO line_items VALUES (1, 10, 2);
         INSERT INTO notes VALUES (1, 'ok');",
    )
    .unwrap();

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let harness = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();

    // 1. Multi-table R8c (`UPDATE` CHECK error with unprobed sibling tables) keeps Mode::Write legal:
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE orders;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT order_id, amount FROM orders WHERE order_id = 10;", |_| unreachable!()).ok);
    let revision = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET amount = 5 WHERE order_id = 10;",
        |_| Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "Set amount to -5 instead.".into() }),
    );
    assert!(revision.ok);
    assert_eq!(driver.task_epistemic_phase().pending_write, PendingWriteObligation::PendingOperatorRevise);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));
    let r8c_err = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET amount = -5 WHERE order_id = 10;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!r8c_err.ok);
    assert_eq!(driver.task_epistemic_phase().pending_write, PendingWriteObligation::UnresolvedRollback);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));
    assert!(
        driver.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "R8c UPDATE CHECK violation must keep Mode::Write legal even while sibling tables are unprobed"
    );

    // 2. Rolled-back DELETE/INSERT while sibling tables are unprobed seals Mode::Write until DESCRIBE:
    let fk_del = driver.execute_turn(
        Mode::Write,
        "DELETE FROM orders WHERE order_id = 10;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!fk_del.ok);
    assert!(
        !driver.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "FK rollback on DELETE with unprobed child table must seal Mode::Write"
    );

    // 3. Repeat unchanged Read on `orders`: with zero unread probed tables, Mode::Read seals too,
    //    and `SHOW TABLES;` or rolled-back Write does NOT prematurely clear repeat-read exhaustion:
    let rep_r = driver.execute_turn(
        Mode::Read,
        "SELECT order_id, amount FROM orders WHERE order_id = 10;",
        |_| unreachable!(),
    );
    assert!(rep_r.ok && rep_r.repeated_read.is_some());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Read));
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(
        !driver.legal_modes().unwrap().as_slice().contains(&Mode::Read),
        "SHOW TABLES must not reset unchanged_repeat_read_at_version"
    );

    // 4. Probing `line_items` unseals Mode::Write AND re-opens Mode::Read strictly scoped to `line_items`:
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE line_items;", |_| unreachable!()).ok);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Read));

    let GrammarCartridgeSpec::LarkGrammar(scoped_lark) =
        driver.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar");
    };
    let scoped_v = GrammarVerifier::new(harness, GrammarUnderTest::Lark(Arc::unwrap_or_clone(scoped_lark))).unwrap();
    for must_reject in [
        "SELECT order_id, amount FROM orders WHERE order_id = 10;\n</sql>",
        "SELECT order_id FROM orders;\n</sql>",
        "SELECT orders.order_id FROM orders JOIN orders ON orders.order_id = orders.order_id;\n</sql>",
    ] {
        assert!(
            !scoped_v.verify_string_greedy(must_reject).unwrap().is_accepted(),
            "already-read-only query `{must_reject}` must be rejected while unread_probed_tables scoping is active"
        );
    }
    for must_accept in [
        "SELECT item_id, qty FROM line_items WHERE order_id = 10;\n</sql>",
        "SELECT orders.order_id, line_items.qty FROM orders JOIN line_items ON orders.order_id = line_items.order_id;\n</sql>",
        "SELECT line_items.item_id, orders.amount FROM line_items JOIN orders ON line_items.order_id = orders.order_id;\n</sql>",
    ] {
        assert!(
            scoped_v.verify_string_greedy(must_accept).unwrap().is_accepted(),
            "unread-table query `{must_accept}` must remain derivable"
        );
    }

    // 5. Reading `line_items` clears repeat-read exhaustion, and a rolled-back 0-row write after
    //    another repeat read does NOT clear repeat-read exhaustion:
    assert!(driver.execute_turn(Mode::Read, "SELECT item_id, qty FROM line_items WHERE order_id = 10;", |_| unreachable!()).ok);
    assert!(!driver.task_epistemic_phase().unchanged_repeat_read_exhausted);
    let rep_li = driver.execute_turn(
        Mode::Read,
        "SELECT item_id, qty FROM line_items WHERE order_id = 10;",
        |_| unreachable!(),
    );
    assert!(rep_li.ok && rep_li.repeated_read.is_some());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Read));
    let zero_upd = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET amount = 99 WHERE order_id = 999;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(zero_upd.ok && zero_upd.rows_affected == 0);
    assert!(
        !driver.legal_modes().unwrap().as_slice().contains(&Mode::Read),
        "0-row Write with unchanged db_version must not clear unchanged_repeat_read_at_version"
    );
}

#[test]
fn veto_after_verified_commit_keeps_result_open_even_without_probed_schemas() {
    let tables = [String::from("orders")];
    let mut cart = cart_probed(&tables, &[]);
    cart.phase.write_confirm = WriteConfirmState::OperatorVetoed;
    let unmitted_err = compile_epistemic_span_grammar(&cart, Mode::Result).unwrap_err();
    assert_eq!(
        unmitted_err.to_string(),
        "Mode::Result is sealed: operator Veto is latched with zero committed writes"
    );

    cart.phase.commit = crate::TaskCommitState::Verified;
    assert_eq!(cart.legal_modes(), vec![Mode::Result]);
    assert!(compile_epistemic_span_grammar(&cart, Mode::Result).is_ok());
}

#[test]
fn unique_insert_can_retry_despite_unprobed_fk_and_verified_commit_can_finish_after_veto() {
    use crate::session::{format_observation_wire_chunk, EpisodeObservation};
    use crate::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
    use portia_core::SessionInterruptReply;

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    db.execute_raw_setup(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE orders (order_id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE);
         CREATE TABLE line_items (
             item_id INTEGER PRIMARY KEY,
             order_id INTEGER NOT NULL REFERENCES orders(order_id),
             qty INTEGER NOT NULL
         );
         CREATE TABLE notes (note_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         CREATE TRIGGER trg_orders_note AFTER INSERT ON orders
         BEGIN INSERT INTO notes VALUES (NEW.order_id, 'created'); END;
         CREATE VIEW v_order_slugs AS SELECT order_id, slug FROM orders;
         INSERT INTO orders VALUES (10, 'ORD-10');
         INSERT INTO notes VALUES (1, 'seed');",
    )
    .unwrap();

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    let desc_orders = driver.execute_turn(Mode::Probe, "DESCRIBE orders;", |_| unreachable!());
    assert!(desc_orders.ok);
    let wire_str = format_observation_wire_chunk(&desc_orders).unwrap();
    assert!(wire_str.contains("CREATE TABLE orders ("), "{wire_str}");
    assert!(wire_str.contains("UNIQUE (slug)"), "{wire_str}");
    assert!(
        wire_str.contains("-- referenced_by: line_items.order_id -> order_id"),
        "{wire_str}"
    );
    assert!(wire_str.contains("trg_orders_note"), "{wire_str}");

    let desc_view = driver.execute_turn(Mode::Probe, "DESCRIBE v_order_slugs;", |_| unreachable!());
    let view_wire = format_observation_wire_chunk(&desc_view).unwrap();
    assert!(view_wire.contains("-- view: v_order_slugs"), "{view_wire}");
    assert!(
        view_wire.contains("SELECT order_id, slug FROM orders"),
        "{view_wire}"
    );

    // 1. Read `orders`, then trigger a UNIQUE rollback on `INSERT INTO orders` while `line_items`
    //    (incoming FK neighbor) is still unprobed. A uniqueness violation warrants a key retry.
    assert!(driver
        .execute_turn(Mode::Read, "SELECT order_id, slug FROM orders;", |_| unreachable!())
        .ok);
    let dup_ins = driver.execute_turn(
        Mode::Write,
        "INSERT INTO orders (order_id, slug) VALUES (10, 'ORD-10');",
        |_| Ok(SessionInterruptReply::ApproveWrite),
    );
    assert!(!dup_ins.ok);
    let post_dup_modes = driver.legal_modes().unwrap();
    assert!(post_dup_modes.as_slice().contains(&Mode::Write));
    assert!(post_dup_modes.as_slice().contains(&Mode::Abstain));
    assert!(post_dup_modes.as_slice().contains(&Mode::Probe));

    // Probing `line_items` discloses another writable table; `notes` remains unprobed.
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE line_items;", |_| unreachable!()).ok);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

    // 2. Partial-commit + OperatorVetoed: commit Write #1, verify via Read, then Veto Write #2.
    let w1 = driver.execute_turn(
        Mode::Write,
        "INSERT INTO line_items (item_id, order_id, qty) VALUES (1, 10, 3);",
        |_| Ok(SessionInterruptReply::ApproveWrite),
    );
    assert!(w1.ok && w1.rows_affected == 1);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT item_id, qty FROM line_items WHERE item_id = 1;",
            |_| unreachable!()
        )
        .ok);
    let w2_veto = driver.execute_turn(
        Mode::Write,
        "DELETE FROM line_items WHERE item_id = 1;",
        |_| Ok(SessionInterruptReply::VetoWrite),
    );
    assert!(w2_veto.ok && w2_veto.has_ask_reply());
    let veto_modes = driver.legal_modes().unwrap();
    assert!(
        !veto_modes.as_slice().contains(&Mode::Abstain),
        "Abstain must be sealed when Write #1 already committed"
    );
    assert!(
        veto_modes.as_slice().contains(&Mode::Result),
        "Result must remain legal after Write #1 committed and verified despite Write #2 Veto"
    );
    let res_obs = driver.execute_turn(
        Mode::Result,
        r#"{"rows":[{"item_id":1,"qty":3}],"summary":"Inserted item 1; operator vetoed follow-up delete."}"#,
        |_| unreachable!(),
    );
    assert!(res_obs.ok, "partial-commit Result failed: {:?}", res_obs.error);
}
