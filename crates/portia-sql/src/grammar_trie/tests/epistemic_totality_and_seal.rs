use std::collections::BTreeMap;

use portia_core::relay::{PayloadGrammarAutomaton, RelayMachine, RelayPhase};
use portia_core::{CoreProtocolError, Mode, TableSchema, WriteConfirmState};

use super::{cart_probed, col_new, *};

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
                        for unverified_committed_write in [false, true] {
                            let (all_tables, catalog) = match discovery {
                                0 => (&one_table, CatalogDiscovery::Undiscovered),
                                1 => (&one_table, CatalogDiscovery::Discovered { probed: &none }),
                                2 => (&one_table, CatalogDiscovery::Discovered { probed: &probed }),
                                _ => (
                                    &empty_tables,
                                    CatalogDiscovery::Discovered { probed: &none },
                                ),
                            };
                            let cart = EpistemicSqlGrammarCartridge {
                                dialect: crate::SqlDialectKind::Sqlite,
                                all_table_names: all_tables,
                                catalog,
                                phase: EpistemicPhaseState {
                                    discovery: task_phase,
                                    write_confirm,
                                    pending_write,
                                    unverified_committed_write,
                                },
                                mutability: if read_only {
                                    SessionMutability::ReadOnly
                                } else {
                                    SessionMutability::ReadWrite
                                },
                            };
                            visited += 1;
                            let modes = cart.legal_modes();
                            let context = format!(
                        "write_confirm={write_confirm:?} ro={read_only} discovery={discovery} phase={task_phase:?} modes={modes:?}"
                    );

                            assert!(!modes.is_empty(), "empty legal_modes(): {context}");
                            *observed_mode_counts.entry(modes.len()).or_default() += 1;

                            let empty_cat = discovery == 3;
                            let has_probed = discovery == 2;
                            let expected_abstain = write_confirm.is_vetoed()
                                || read_only
                                || empty_cat
                                || task_phase == DiscoveryPhase::DataObserved
                                || pending_write != PendingWriteObligation::None;
                            assert_eq!(
                                modes.contains(&Mode::Abstain),
                                expected_abstain,
                                "Abstain mismatch: {context}"
                            );
                            let expected_ask = !write_confirm.is_vetoed()
                                && (task_phase == DiscoveryPhase::TaskStart
                                    || task_phase == DiscoveryPhase::DataObserved
                                    || pending_write != PendingWriteObligation::None);
                            assert_eq!(
                                modes.contains(&Mode::Ask),
                                expected_ask,
                                "Ask mismatch: {context}"
                            );
                            let expected_result = !write_confirm.is_vetoed()
                                && pending_write == PendingWriteObligation::None
                                && (empty_cat
                                    || (has_probed && task_phase == DiscoveryPhase::DataObserved));
                            assert_eq!(
                                modes.contains(&Mode::Result),
                                expected_result,
                                "Result mismatch: {context}"
                            );

                            if expected_result {
                                let grammar =
                                    compile_epistemic_span_grammar(&cart, Mode::Result).unwrap();
                                assert_eq!(
                                    grammar,
                                    portia_core::ResultPayload::span_grammar_with_row_limit(
                                        unverified_committed_write.then_some(0)
                                    )
                                );
                            }
                            if write_confirm.is_vetoed() {
                                vetoed_count += 1;
                                assert!(!modes.contains(&Mode::Ask), "Ask after Veto: {context}");
                                assert!(
                                    !modes.contains(&Mode::Write),
                                    "Write after Veto: {context}"
                                );
                                assert!(
                                    !modes.contains(&Mode::Result),
                                    "Result after Veto: {context}"
                                );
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
                            let probe_available = matches!(discovery, 0 | 1);
                            assert_eq!(modes.contains(&Mode::Probe), probe_available, "{context}");
                        }
                    }
                }
            }
        }
    }

    assert_eq!(vetoed_count, 144);
    assert!(observed_mode_counts.keys().all(|len| *len >= 1));
    assert_eq!(visited, 288);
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
        vec![Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
    );

    for sealed in [Mode::Write, Mode::Probe] {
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

    let mut relay = RelayMachine::new();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    let err = relay
        .step_trunk_token_under_grammar(37272, " WRITE]", &cart)
        .unwrap_err();
    match err {
        CoreProtocolError::IllegalModeForState { mode, legal } => {
            assert_eq!(mode, Mode::Write);
            assert_eq!(
                legal,
                vec![Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
            );
        }
        other => panic!("expected IllegalModeForState, got {other:?}"),
    }
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(relay.selected_mode(), None);
    assert_eq!(relay.payload_buf(), "");

    let mut empty_relay = RelayMachine::new();
    empty_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    empty_relay
        .step_trunk_token_under_grammar(18104, " READ]", &cart)
        .unwrap();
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

    relay
        .step_trunk_token_under_grammar(18104, " READ]", &cart)
        .unwrap();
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
