use portia_core::relay::PayloadGrammarAutomaton;
use portia_core::{GrammarCartridgeSpec, Mode, WriteConfirmState};
use proptest::prelude::*;

use super::{cart_probed, col_new, *};

proptest! {
    #[test]
    fn prop_completed_sql_and_cartridge_share_the_discovered_columns(
        t1_name in "t1_[a-z]{4,9}",
        t2_name in "t2_[a-z]{4,9}",
        pk_col in "id_[a-z]{3,7}",
        text_col in "code_[a-z]{3,7}",
        int_col in "val_[a-z]{3,7}",
        t2_col in "cap_[a-z]{3,7}",
        unknown_col in "unknown_[a-z]{3,6}",
        row_id in 1i64..1000i64,
        int_val in 0i64..5000i64,
    ) {
        let s1 = TableSchema::new(
            t1_name.clone(),
            vec![
                col_new(pk_col.clone(), "INTEGER", true),
                col_new(text_col.clone(), "TEXT", false),
                col_new(int_col.clone(), "INTEGER", false),
            ],
        );

        let s2 = TableSchema::new(
            t2_name.clone(),
            vec![
                col_new(pk_col.clone(), "INTEGER", true),
                col_new(t2_col.clone(), "INTEGER", false),
            ],
        );
        let schemas = vec![s1, s2];

        for valid_sql in [
            "SHOW TABLES;".to_string(),
            format!("DESCRIBE {t1_name};"),
            format!("SELECT {pk_col}, {text_col}, {int_col} FROM {t1_name} WHERE {pk_col} = {row_id} AND {int_col} >= {int_val};"),
            format!("SELECT {t1_name}.{text_col}, SUM({t2_name}.{t2_col}) FROM {t1_name} JOIN {t2_name} ON {t1_name}.{pk_col} = {t2_name}.{pk_col} WHERE {t1_name}.{text_col} = ' FROM {t2_name} JOIN ' GROUP BY {t1_name}.{text_col} ORDER BY {t1_name}.{text_col} ASC LIMIT 5;"),
            format!("UPDATE {t1_name} SET {int_col} = {int_val} WHERE {pk_col} = {row_id};"),
            format!("INSERT INTO {t1_name} ({pk_col}, {text_col}, {int_col}) VALUES ({row_id}, 'OK', {int_val});"),
            format!("DELETE FROM {t1_name} WHERE {pk_col} = {row_id};"),
        ] {
            for dialect in crate::backend::SqlDialectKind::ALL {
                prop_assert!(
                    validate_completed_sql_against_schemas_for_dialect(dialect, &valid_sql, &schemas).is_ok(),
                    "valid SQL rejected on {dialect}: {valid_sql}"
                );
            }
        }

        for open_sql in [
            format!("DESCRIBE unknown_{t1_name};"),
            format!("SELECT * FROM unknown_{t1_name} WHERE {pk_col} = {row_id};"),
        ] {
            for dialect in crate::backend::SqlDialectKind::ALL {
                prop_assert!(
                    validate_completed_sql_against_schemas_for_dialect(dialect, &open_sql, &schemas).is_ok(),
                    "open dialect-valid identifier rejected on {dialect}: {open_sql}"
                );
            }
        }
        for invalid_sql in [
            format!("PRAGMA table_info({t1_name});"),
            format!("PRAGMA table_info(unknown_{t1_name});"),
            format!("SELECT {unknown_col} FROM {t1_name} WHERE {pk_col} = {row_id};"),
            format!("SELECT {pk_col} FROM {t1_name} UNION SELECT bogus_col FROM {t1_name};"),
            format!("SELECT * FROM {t1_name} WHERE {pk_col} = {row_id}; DROP TABLE {t1_name};"),
            format!("UPDATE {t1_name} SET bogus_col = {int_val} WHERE {pk_col} = {row_id};"),
        ] {
            for dialect in crate::backend::SqlDialectKind::ALL {
                prop_assert!(
                    validate_completed_sql_against_schemas_for_dialect(dialect, &invalid_sql, &schemas).is_err(),
                    "invalid SQL accepted on {dialect}: {invalid_sql}"
                );
            }
        }

        let cartridge = cart_probed(&[], &schemas);
        let read_spec = cartridge.grammar_cartridge_spec(Mode::Read);
        prop_assert!(matches!(
            read_spec,
            GrammarCartridgeSpec::LarkGrammar(ref lark)
                if lark.contains(&t1_name)
                    && lark.contains(&t2_name)
                    && lark.contains(&pk_col)
                    && lark.contains(&t2_col)
                    && !lark.contains(&unknown_col)
        ));
    }

    #[test]
    fn prop_epistemic_sql_grammar_cartridge_monotonic_and_provenance_invariants(
        table_suffixes in proptest::collection::btree_set("[a-z]{3,8}", 2..=8),
        probed_mask in proptest::collection::vec(any::<bool>(), 8),
        col_stem in "col_[a-z]{3,7}",
        decoy_col in "shadow_[a-z]{3,6}_decoy",
        catalog_discovered in any::<bool>(),
        task_phase in prop::sample::select(vec![DiscoveryPhase::TaskStart, DiscoveryPhase::Probing, DiscoveryPhase::DataObserved]),
        pending_write in prop::sample::select(vec![PendingWriteObligation::None, PendingWriteObligation::UnresolvedRollback, PendingWriteObligation::PendingOperatorRevise]),
        vetoed in any::<bool>(),
        read_only in any::<bool>(),
        commit in prop::sample::select(vec![crate::TaskCommitState::None, crate::TaskCommitState::AwaitingVerification, crate::TaskCommitState::Verified]),
        ask_answered in any::<bool>(),
        unchanged_repeat_read_exhausted in any::<bool>(),
        epoch_relations_saturated in any::<bool>(),
        prior_read in prop::sample::select(vec![
            portia_core::PriorReadState::Unread,
            portia_core::PriorReadState::Read(portia_core::ResultRowPresence::Empty),
            portia_core::PriorReadState::Read(portia_core::ResultRowPresence::NonEmpty),
        ]),
    ) {
        let all_table_names: Vec<String> = table_suffixes
            .into_iter()
            .enumerate()
            .map(|(i, suf)| format!("tbl_{i}_{suf}"))
            .collect();

        let mut probed_schemas = Vec::new();
        let mut unprobed_names = Vec::new();
        for (idx, tbl_name) in all_table_names.iter().enumerate() {
            if probed_mask[idx % probed_mask.len()] {
                probed_schemas.push(TableSchema::new(
                    tbl_name.clone(),
                    vec![
                        col_new("id", "INTEGER", true),
                        col_new(format!("{col_stem}_{idx}"), "INTEGER", false),
                        col_new(format!("{decoy_col}_{idx}"), "TEXT", false),
                    ],
                ));
            } else {
                unprobed_names.push(tbl_name.clone());
            }
        }

        let catalog = if catalog_discovered {
            CatalogDiscovery::Discovered { probed: &probed_schemas }
        } else {
            CatalogDiscovery::Undiscovered
        };
        let write_confirm = if vetoed {
            WriteConfirmState::OperatorVetoed
        } else {
            WriteConfirmState::Ready
        };
        let cart = EpistemicSqlGrammarCartridge {
            dialect: crate::SqlDialectKind::Sqlite,
            has_unsurfaced_tables: false,
            surfaced_table_names: &all_table_names,
            catalog,
            phase: EpistemicPhaseState {
                discovery: task_phase,
                write_confirm,
                pending_write,
                commit,
                ask_answered_in_task: ask_answered,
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
        let probed_view: &[TableSchema] = cart.probed_schemas();
        let unprobed_empty = unprobed_names.is_empty();
        let probe_available = !vetoed && (!catalog_discovered || !unprobed_empty);
        let empty_discovered_cat = catalog_discovered && probed_view.is_empty() && unprobed_empty;
        let ask_ok = !vetoed
            && !ask_answered
            && (task_phase == DiscoveryPhase::TaskStart
                || !probed_view.is_empty()
                || task_phase == DiscoveryPhase::DataObserved
                || pending_write != PendingWriteObligation::None);
        let committed_on_probed = commit.has_commit() && !probed_view.is_empty();
        let post_commit_sealed =
            committed_on_probed && (vetoed || pending_write == PendingWriteObligation::None);
        let abstain_ok = !post_commit_sealed
            && (vetoed
                || read_only
                || empty_discovered_cat
                || (pending_write != PendingWriteObligation::PendingOperatorRevise
                    && (task_phase == DiscoveryPhase::DataObserved
                        || pending_write == PendingWriteObligation::UnresolvedRollback)));
        let modes = cart.legal_modes();
        prop_assert!(!modes.is_empty());

        if probed_view.is_empty() {
            prop_assert_eq!(modes.contains(&Mode::Read), !vetoed);
            prop_assert_eq!(modes.contains(&Mode::Write), !vetoed && !read_only);
            prop_assert_eq!(modes.contains(&Mode::Probe), probe_available);
            prop_assert_eq!(modes.contains(&Mode::Ask), ask_ok);
            prop_assert_eq!(modes.contains(&Mode::Result), empty_discovered_cat && !vetoed && !commit.awaiting_verification() && pending_write == PendingWriteObligation::None);
            prop_assert_eq!(modes.contains(&Mode::Abstain), abstain_ok);
        } else {
            let exp_res = if vetoed {
                committed_on_probed && !commit.awaiting_verification()
            } else {
                !commit.awaiting_verification() && pending_write == PendingWriteObligation::None
                    && task_phase == DiscoveryPhase::DataObserved
            };
            let exp_write = !read_only
                && !vetoed
                && !commit.awaiting_verification()
                && (pending_write != PendingWriteObligation::UnresolvedRollback
                    || task_phase == DiscoveryPhase::DataObserved);
            let exp_read = if vetoed { committed_on_probed && commit.awaiting_verification() } else {
                !((unchanged_repeat_read_exhausted || epoch_relations_saturated)
                && (probe_available || exp_write || exp_res || abstain_ok || ask_ok))
            };
            prop_assert_eq!(modes.contains(&Mode::Read), exp_read);
            prop_assert_eq!(modes.contains(&Mode::Probe), probe_available);
            prop_assert_eq!(modes.contains(&Mode::Ask), ask_ok);
            prop_assert_eq!(modes.contains(&Mode::Result), exp_res);
            prop_assert_eq!(modes.contains(&Mode::Write), exp_write);
            prop_assert_eq!(modes.contains(&Mode::Abstain), abstain_ok);
            if abstain_ok {
                prop_assert!(modes.last().is_some_and(|m| *m == Mode::Abstain));
            }
        }

        for m in Mode::ALL {
            prop_assert_eq!(
                compile_epistemic_span_grammar(&cart, m).is_ok(),
                modes.contains(&m),
                "payload grammar availability disagrees with legal_modes() for {:?}",
                m
            );
        }

        if probe_available {
            let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
                compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap()
            else {
                prop_assert!(false, "expected Probe LarkGrammar");
                unreachable!()
            };
            prop_assert!(probe_lark.contains("\";\\n</sql>\""));
            if !catalog_discovered {
                prop_assert!(probe_lark.contains("\"SHOW TABLES\""));
            } else {
                prop_assert!(!probe_lark.contains("SHOW TABLES"));
                for unprobed in &unprobed_names {
                    prop_assert!(probe_lark.contains(unprobed));
                }
                for probed in probed_view {
                    prop_assert!(!probe_lark.contains(&probed.table_name));
                }
            }
        }

        if !probed_view.is_empty() {
            for sql_mode in [Mode::Read, Mode::Write] {
                if !modes.contains(&sql_mode) {
                    continue;
                }
                let GrammarCartridgeSpec::LarkGrammar(sql_lark) =
                    compile_epistemic_span_grammar(&cart, sql_mode).unwrap()
                else {
                    prop_assert!(false, "expected SQL LarkGrammar");
                    unreachable!()
                };
                prop_assert!(sql_lark.contains("\";\\n</sql>\""));
                for probed in probed_view {
                    prop_assert!(sql_lark.contains(&probed.table_name));
                    for col in &probed.columns {
                        prop_assert!(sql_lark.contains(&col.name));
                    }
                }
                for unprobed in &unprobed_names {
                    prop_assert!(!sql_lark.contains(unprobed));
                }
            }
        }
    }

    #[test]
    fn prop_wide_50_table_and_sql_keyword_schemas_preserve_grammar_and_ast_invariants(
        table_count in 1usize..=50usize,
        cols_per_table in 3usize..=15usize,
        kw_table_idx in 0usize..9usize,
        kw_col_idx in 0usize..9usize,
        mixed_case in any::<bool>(),
        catalog_discovered in any::<bool>(),
    ) {
        const KW_POOL: [&str; 9] = [
            "order", "group", "select", "where", "key", "table", "index", "limit", "values",
        ];
        let kw_table = KW_POOL[kw_table_idx];
        let kw_col = KW_POOL[kw_col_idx];
        let mut all_table_names = Vec::with_capacity(table_count);
        let mut schemas = Vec::with_capacity(table_count);

        for t_idx in 0..table_count {
            let tbl_name = if t_idx == 0 {
                if mixed_case {
                    let mut chars = kw_table.chars();
                    match chars.next() {
                        Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                        None => kw_table.to_string(),
                    }
                } else {
                    kw_table.to_string()
                }
            } else if mixed_case && t_idx % 2 == 1 {
                format!("Acct_Table_{t_idx}")
            } else {
                format!("acct_table_{t_idx}")
            };
            all_table_names.push(tbl_name.clone());
            let mut cols = vec![col_new("id", "INTEGER", true), col_new(kw_col, "TEXT", false)];
            for c_idx in 2..cols_per_table {
                let cname = if mixed_case && c_idx % 2 == 0 {
                    format!("Metric_{t_idx}_{c_idx}")
                } else {
                    format!("metric_{t_idx}_{c_idx}")
                };
                cols.push(col_new(cname, "INTEGER", false));
            }
            schemas.push(TableSchema::new(tbl_name, cols));
        }

        let cart = EpistemicSqlGrammarCartridge {
            catalog: if catalog_discovered {
                CatalogDiscovery::Discovered { probed: &schemas }
            } else {
                CatalogDiscovery::Undiscovered
            },
            ..cart_probed(&all_table_names, &schemas)
        };
        let legal = cart.legal_modes();
        prop_assert_eq!(legal.contains(&Mode::Probe), !catalog_discovered);
        for mode in Mode::ALL {
            if !legal.contains(&mode) {
                prop_assert!(compile_epistemic_span_grammar(&cart, mode).is_err());
                continue;
            }
            let GrammarCartridgeSpec::LarkGrammar(lark) =
                compile_epistemic_span_grammar(&cart, mode).unwrap()
            else {
                prop_assert!(false, "expected LarkGrammar for {mode:?}");
                unreachable!()
            };
            if matches!(mode, Mode::Read | Mode::Write) {
                prop_assert!(
                    lark.contains("any_name")
                        || (lark.contains("SCHEMA_TABLE_IDENT") && lark.contains("SCHEMA_COLUMN_IDENT")),
                    "open identifier rules must stay reachable in {mode:?}"
                );
                prop_assert!(!lark.contains('`'));
                for kw in [kw_table, kw_col] {
                    if is_portable_sql_reserved_keyword(kw) {
                        let bare = format!("\"{kw}\"i");
                        prop_assert!(!lark.contains(&bare));
                    }
                }
            }
        }

        let first_tbl = &schemas[0].table_name;
        let dq_tbl = format!("\"{}\"", first_tbl.replace('"', "\"\""));
        let dq_col = format!("\"{}\"", kw_col.replace('"', "\"\""));
        let pragma_sql = format!("PRAGMA table_info({dq_tbl});");
        let desc_dq_sql = format!("DESCRIBE {dq_tbl};");
        prop_assert!(validate_completed_sql_against_schemas(&pragma_sql, &schemas).is_err());
        prop_assert!(validate_completed_sql_against_schemas(&desc_dq_sql, &schemas).is_ok());
        if is_sqlite_reserved_keyword(first_tbl) {
            let desc_raw_sql = format!("DESCRIBE {first_tbl};");
            prop_assert!(validate_completed_sql_against_schemas(&desc_raw_sql, &schemas).is_err());
        }

        let adv_select = format!(
            "SELECT id, {dq_col} FROM {dq_tbl} WHERE {dq_col} = 'SELECT * FROM bogus;</sql></to_user>' ORDER BY {dq_col} ASC LIMIT 3;"
        );
        for dialect in crate::backend::SqlDialectKind::ALL {
            prop_assert!(validate_completed_sql_against_schemas_for_dialect(dialect, &adv_select, &schemas).is_ok());
        }
    }

    #[test]
    fn prop_write_spin_epoch_seal_preserves_totality_and_single_retry_r8c(
        catalog_discovered in any::<bool>(),
        extra_unprobed in any::<bool>(),
        unchanged_repeat_read_exhausted in any::<bool>(),
        epoch_relations_saturated in any::<bool>(),
        rejected_count in 0usize..=3usize,
        vetoed in any::<bool>(),
        ask_answered in any::<bool>(),
        commit in prop::sample::select(vec![crate::TaskCommitState::None, crate::TaskCommitState::AwaitingVerification, crate::TaskCommitState::Verified]),
    ) {
        let probed_schemas = vec![TableSchema::new(
            "orders",
            vec![
                col_new("order_id", "INTEGER", true),
                col_new("amount", "INTEGER", false),
            ],
        )];
        let mut all_table_names = vec!["orders".to_string()];
        if extra_unprobed {
            all_table_names.push("audit_notes".to_string());
        }
        let rejected_vec = vec![crate::WriteRejection::Statement; rejected_count];
        let pending_write = if rejected_count > 0 {
            PendingWriteObligation::UnresolvedRollback
        } else {
            PendingWriteObligation::None
        };
        let cart = EpistemicSqlGrammarCartridge {
            dialect: crate::SqlDialectKind::Sqlite,
            has_unsurfaced_tables: false,
            surfaced_table_names: &all_table_names,
            catalog: if catalog_discovered {
                CatalogDiscovery::Discovered { probed: &probed_schemas }
            } else {
                CatalogDiscovery::Undiscovered
            },
            phase: EpistemicPhaseState {
                discovery: DiscoveryPhase::DataObserved,
                write_confirm: if vetoed {
                    WriteConfirmState::OperatorVetoed
                } else {
                    WriteConfirmState::Ready
                },
                pending_write,
                commit,
                ask_answered_in_task: ask_answered,
                unchanged_repeat_read_exhausted,
                epoch_relations_saturated,
                prior_read: portia_core::PriorReadState::Read(
                    portia_core::ResultRowPresence::NonEmpty,
                ),
            },
            mutability: SessionMutability::ReadWrite,
            executed_epoch_reads: &["SELECT order_id, amount FROM orders;".to_string()],
            pending_write_targets: &[],
            rejected_epoch_writes: &rejected_vec,
        };
        let modes = cart.legal_modes();
        prop_assert!(!modes.is_empty(), "legal_modes() must never be empty under write-spin seal");
        for m in Mode::ALL {
            prop_assert_eq!(
                compile_epistemic_span_grammar(&cart, m).is_ok(),
                modes.contains(&m)
            );
        }
        if catalog_discovered && !vetoed && !commit.awaiting_verification() {
            if rejected_count == 1 && !unchanged_repeat_read_exhausted && !epoch_relations_saturated {
                prop_assert!(
                    modes.contains(&Mode::Write),
                    "single R8c UPDATE CHECK failure on unsaturated epoch must keep Mode::Write legal"
                );
            } else if rejected_count >= 2
                || (rejected_count >= 1 && (unchanged_repeat_read_exhausted || epoch_relations_saturated))
            {
                prop_assert!(
                    !modes.contains(&Mode::Write),
                    "saturated or repeated failed Write in fully-probed/unread-empty epoch must seal Mode::Write"
                );
            }
        }
    }
}

#[test]
fn fully_probed_write_spin_seals_on_saturated_or_double_failure_and_binder_dup_set_while_preserving_r8c() {
    use crate::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap();
    db.execute_raw_setup(
        "CREATE TABLE vaults (
            vault_id INTEGER PRIMARY KEY,
            quota INTEGER NOT NULL CHECK (quota > 0)
        );
        INSERT INTO vaults VALUES (1, 50);",
    )
    .unwrap();

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE vaults;", |_| unreachable!()).ok);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

    // 1. Single-table R8c (`!probe_available()`, 1 Read, 1 CHECK error): Mode::Write stays open for repair!
    assert!(driver.execute_turn(Mode::Read, "SELECT vault_id, quota FROM vaults WHERE vault_id = 1;", |_| unreachable!()).ok);
    let chk_fail = driver.execute_turn(
        Mode::Write,
        "UPDATE vaults SET quota = 0 WHERE vault_id = 1;",
        |_| unreachable!(),
    );
    assert!(!chk_fail.ok);
    assert!(
        driver.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "1-table R8c must keep Mode::Write open after 1st CHECK error when reads are unsaturated"
    );

    // 2. Second failed/binder-rejected Write in the same epoch seals Mode::Write (`ep7.n4` / `ep1.n0` spin guard):
    let dup_set = driver.execute_turn(
        Mode::Write,
        "UPDATE vaults SET quota = 10, quota = 10 WHERE vault_id = 1;",
        |_| unreachable!(),
    );
    assert!(!dup_set.ok);
    let post_spin_modes = driver.legal_modes().unwrap();
    assert!(!post_spin_modes.as_slice().contains(&Mode::Write));
    assert!(post_spin_modes.as_slice().contains(&Mode::Abstain));

    // 3. New task on fully-probed 1-table DB: saturated reads + 1 zero-row Write seals Mode::Write immediately (`ep4.n0`/`ep12.n0`):
    driver.begin_new_task();
    assert!(driver.execute_turn(Mode::Read, "SELECT vault_id, quota FROM vaults WHERE vault_id = 999;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT vault_id, quota FROM vaults WHERE vault_id = 999;", |_| unreachable!()).ok);
    let zero_w = driver.execute_turn(
        Mode::Write,
        "UPDATE vaults SET quota = 99 WHERE vault_id = 999;",
        |_| unreachable!(),
    );
    assert!(zero_w.ok && zero_w.rows_affected == 0);
    let post_zero_modes = driver.legal_modes().unwrap();
    assert!(!post_zero_modes.as_slice().contains(&Mode::Write));
    assert!(post_zero_modes.as_slice().contains(&Mode::Abstain));
}
