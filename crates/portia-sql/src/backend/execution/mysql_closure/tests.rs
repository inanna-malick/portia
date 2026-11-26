use super::*;
use proptest::prelude::*;

fn full_global_grants() -> MySqlSessionGrants {
    parse_mysql_show_grants(
        "app",
        &["GRANT ALL PRIVILEGES ON *.* TO `root`@`localhost` WITH GRANT OPTION".to_string()],
    )
}

#[test]
fn mysql_show_grants_parser_handles_global_schema_table_roles_column_restrictions_and_partial_revokes() {
    // 1. DML-only principal (`SELECT, INSERT, UPDATE, DELETE ON app.orders` — lacks TRIGGER & schema SELECT):
    let dml_only = parse_mysql_show_grants(
        "app",
        &[
            "GRANT USAGE ON *.* TO `dml_only`@`%`".to_string(),
            "GRANT SELECT, INSERT, UPDATE, DELETE ON `app`.`orders` TO `dml_only`@`%`".to_string(),
        ],
    );
    assert!(!dml_only.has_table_select_and_trigger("app", "orders"));
    assert!(!dml_only.has_schema_select_and_trigger("app"));

    // 2. Column-restricted `SELECT (id)` must NEVER count as whole-table `SELECT`:
    let col_restricted = parse_mysql_show_grants(
        "app",
        &["GRANT SELECT (`id`, `qty`), TRIGGER ON `app`.`orders` TO `u`@`%`".to_string()],
    );
    assert!(!col_restricted.has_table_select_and_trigger("app", "orders"));

    // 3. Schema-wide `SELECT, INSERT, UPDATE, DELETE, TRIGGER, SHOW VIEW ON app.*` (including ANSI_QUOTES & active role):
    let role_grants = parse_mysql_show_grants(
        "app",
        &[
            "GRANT `r_full` TO `role_user`@`%`".to_string(),
            "GRANT USAGE ON *.* TO `role_user`@`%`".to_string(),
            "GRANT INSERT, UPDATE, DELETE ON \"app\".\"orders\" TO \"role_user\"@\"%\"".to_string(),
            "GRANT SELECT, SHOW VIEW, TRIGGER ON `app`.* TO `r_full`".to_string(),
            "SET DEFAULT ROLE `r_full` FOR `role_user`@`%`".to_string(),
        ],
    );
    assert!(role_grants.has_table_select_and_trigger("app", "orders"));
    assert!(role_grants.has_schema_select_and_trigger("app"));
    assert!(role_grants.has_show_view_and_select("app", "v_audit"));
    assert!(!role_grants.has_schema_select_and_trigger("other_db"));

    // 4. Escaped underscore in schema grant (`GRANT ... ON \`app\_prod\`.*`) unescapes cleanly:
    let escaped_db = parse_mysql_show_grants(
        "app_prod",
        &["GRANT SELECT, TRIGGER, SHOW VIEW ON `app\\_prod`.* TO `svc`@`%`".to_string()],
    );
    assert!(escaped_db.has_schema_select_and_trigger("app_prod"));
    assert!(escaped_db.has_table_select_and_trigger("app_prod", "orders"));

    // 5. MySQL 8 `partial_revokes` (`REVOKE TRIGGER ON \`app\`.* FROM ...`) strips revoked privilege fail-closed:
    let partial_revoked = parse_mysql_show_grants(
        "app",
        &[
            "GRANT ALL PRIVILEGES ON *.* TO `svc`@`%`".to_string(),
            "REVOKE TRIGGER ON `app`.* FROM `svc`@`%`".to_string(),
        ],
    );
    assert!(!partial_revoked.has_table_select_and_trigger("app", "orders"));
    assert!(!partial_revoked.has_schema_select_and_trigger("app"));
    assert!(partial_revoked.has_schema_select_and_trigger("audit_db"));
}

#[test]
fn mysql_write_closure_fails_closed_on_missing_privileges_missing_meta_null_trigger_or_hidden_view() {
    let root = QualifiedTableRef {
        schema: None,
        table: "orders".to_string(),
    };
    let base_meta = BTreeMap::from([
        (
            ("app".to_string(), "orders".to_string()),
            ("BASE TABLE".to_string(), Some("InnoDB".to_string())),
        ),
        (
            ("app".to_string(), "v_audit".to_string()),
            ("VIEW".to_string(), None),
        ),
        (
            ("app".to_string(), "audit_log".to_string()),
            ("BASE TABLE".to_string(), Some("InnoDB".to_string())),
        ),
    ]);
    let view_defs = BTreeMap::from([(
        ("app".to_string(), "v_audit".to_string()),
        Some(
            "select `app`.`audit_log`.`id` AS `id` from `app`.`audit_log`".to_string(),
        ),
    )]);

    // (a) DML principal lacking TRIGGER fails closed with UnverifiableWriteClosure:
    let dml_grants = parse_mysql_show_grants(
        "app",
        &["GRANT SELECT, INSERT, UPDATE, DELETE ON `app`.* TO `u`@`%`".to_string()],
    );
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &dml_grants,
        &[],
        &[],
        &base_meta,
        &view_defs,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "orders"
    ));

    // (b) Table-only TRIGGER without schema-wide SELECT on `app.*` fails closed (hidden child FK cascade hazard):
    let table_only_grants = parse_mysql_show_grants(
        "app",
        &["GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER ON `app`.`orders` TO `u`@`%`".to_string()],
    );
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &table_only_grants,
        &[],
        &[],
        &base_meta,
        &view_defs,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "orders"
    ));

    // (c) Missing secondary table metadata (previously skipped by `continue`) fails closed:
    let partial_meta = BTreeMap::from([(
        ("app".to_string(), "orders".to_string()),
        ("BASE TABLE".to_string(), Some("InnoDB".to_string())),
    )]);
    let trig_to_hidden = vec![MySqlTriggerDef {
        event_schema: "app".into(),
        event_table: "orders".into(),
        trigger_name: "trg_hidden".into(),
        action_statement: Some("INSERT INTO secret_db.hidden_tbl(id) VALUES (NEW.id)".into()),
    }];
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_global_grants(),
        &[],
        &trig_to_hidden,
        &partial_meta,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::UnverifiableWriteClosure { ref table, .. }
            if table == "secret_db.hidden_tbl"
    ));

    // (d) Trigger mutating VIEW without SHOW VIEW fails closed, and with SHOW VIEW expands backing base table:
    let trig_via_view = vec![MySqlTriggerDef {
        event_schema: "app".into(),
        event_table: "orders".into(),
        trigger_name: "trg_view".into(),
        action_statement: Some("BEGIN INSERT INTO v_audit(id) VALUES (NEW.id); END".into()),
    }];
    let no_show_view = parse_mysql_show_grants(
        "app",
        &["GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER ON `app`.* TO `u`@`%`".to_string()],
    );
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &no_show_view,
        &[],
        &trig_via_view,
        &base_meta,
        &view_defs,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "v_audit"
    ));

    let full_db_grants = parse_mysql_show_grants(
        "app",
        &["GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER, SHOW VIEW ON `app`.* TO `u`@`%`".to_string()],
    );
    let verified = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_db_grants,
        &[],
        &trig_via_view,
        &base_meta,
        &view_defs,
    )
    .unwrap();
    assert_eq!(
        verified.reachable,
        BTreeSet::from([
            ("app".to_string(), "orders".to_string()),
            ("app".to_string(), "audit_log".to_string()),
        ])
    );
    assert_eq!(
        verified.cascade_or_trigger_targets,
        BTreeSet::from([("app".to_string(), "audit_log".to_string())])
    );

    // And if the backing table behind `v_audit` uses MyISAM, it fails closed with `NonTransactionalEngine`!
    let mut myisam_backing_meta = base_meta;
    myisam_backing_meta.insert(
        ("app".to_string(), "audit_log".to_string()),
        ("BASE TABLE".to_string(), Some("MyISAM".to_string())),
    );
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_db_grants,
        &[],
        &trig_via_view,
        &myisam_backing_meta,
        &view_defs,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::NonTransactionalEngine { ref table, ref engine }
            if table == "audit_log" && engine == "MyISAM"
    ));
}

#[test]
fn mysql_write_closure_walks_cascading_fks_and_compound_triggers_and_rejects_myisam() {
    let root = QualifiedTableRef {
        schema: None,
        table: "orders".to_string(),
    };
    let fks = vec![
        MySqlCascadingFkEdge {
            parent_schema: "app".into(),
            parent_table: "orders".into(),
            child_schema: "app".into(),
            child_table: "order_items".into(),
            update_rule: "RESTRICT".into(),
            delete_rule: "CASCADE".into(),
        },
        MySqlCascadingFkEdge {
            parent_schema: "app".into(),
            parent_table: "orders".into(),
            child_schema: "app".into(),
            child_table: "invoices_restrict".into(),
            update_rule: "NO ACTION".into(),
            delete_rule: "RESTRICT".into(),
        },
    ];
    let triggers = vec![MySqlTriggerDef {
        event_schema: "app".into(),
        event_table: "order_items".into(),
        trigger_name: "trg_items".into(),
        action_statement: Some(
            "BEGIN IF OLD.qty > 0 THEN INSERT INTO audit_db.item_events(id) VALUES (OLD.id); UPDATE stock_summary SET n = n - 1 WHERE sku = OLD.sku; END IF; END"
                .into(),
        ),
    }];

    let mut engines = BTreeMap::new();
    engines.insert(("app".into(), "orders".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
    engines.insert(("app".into(), "order_items".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
    engines.insert(("app".into(), "stock_summary".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
    engines.insert(("audit_db".into(), "item_events".into()), ("BASE TABLE".into(), Some("InnoDB".into())));

    let closure = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_global_grants(),
        &fks,
        &triggers,
        &engines,
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(
        closure.reachable,
        BTreeSet::from([
            ("app".to_string(), "orders".to_string()),
            ("app".to_string(), "order_items".to_string()),
            ("app".to_string(), "stock_summary".to_string()),
            ("audit_db".to_string(), "item_events".to_string()),
        ])
    );

    engines.insert(
        ("audit_db".into(), "item_events".into()),
        ("BASE TABLE".into(), Some("MyISAM".into())),
    );
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_global_grants(),
        &fks,
        &triggers,
        &engines,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::NonTransactionalEngine { ref table, ref engine }
            if table == "audit_db.item_events" && engine == "MyISAM"
    ));
}

#[test]
fn mysql_multiset_delta_exact_across_cascade_delete_update_set_null_and_oversized_fast_fail() {
    let pair = ("app".to_string(), "order_items".to_string());
    let pre_hashes = BTreeMap::from([
        ("h_row1".to_string(), 1),
        ("h_row2".to_string(), 2),
        ("h_row3".to_string(), 1),
    ]);
    let pre = MySqlTableSnapshot {
        digest: MySqlTableMultisetDigest {
            count: 4,
            xor_hi: "111".to_string(),
            sum_lo: "222".to_string(),
        },
        row_hashes: Some(pre_hashes.clone()),
    };

    assert_eq!(
        evaluate_mysql_snapshot_delta(&pair, &pre, &pre.digest, None, 2, 1).unwrap(),
        0
    );

    let post_upd_hashes = BTreeMap::from([
        ("h_row1".to_string(), 1),
        ("h_row2_null".to_string(), 2),
        ("h_row3".to_string(), 1),
    ]);
    let post_upd_digest = MySqlTableMultisetDigest {
        count: 4,
        xor_hi: "333".to_string(),
        sum_lo: "444".to_string(),
    };
    assert_eq!(
        compute_mysql_multiset_changed_rows(&pre_hashes, &post_upd_hashes),
        2
    );
    assert_eq!(
        evaluate_mysql_snapshot_delta(&pair, &pre, &post_upd_digest, Some(&post_upd_hashes), 5, 1)
            .unwrap(),
        2
    );

    let post_del1_hashes = BTreeMap::from([("h_row2".to_string(), 2), ("h_row3".to_string(), 1)]);
    let post_del1_digest = MySqlTableMultisetDigest {
        count: 3,
        xor_hi: "555".to_string(),
        sum_lo: "666".to_string(),
    };
    assert_eq!(
        evaluate_mysql_snapshot_delta(
            &pair,
            &pre,
            &post_del1_digest,
            Some(&post_del1_hashes),
            5,
            1,
        )
        .unwrap(),
        1
    );

    let big_pre = MySqlTableSnapshot {
        digest: MySqlTableMultisetDigest {
            count: 100_000,
            xor_hi: "10".to_string(),
            sum_lo: "20".to_string(),
        },
        row_hashes: None,
    };
    let big_post_del = MySqlTableMultisetDigest {
        count: 99_995,
        xor_hi: "30".to_string(),
        sum_lo: "40".to_string(),
    };
    let err =
        evaluate_mysql_snapshot_delta(&pair, &big_pre, &big_post_del, None, 3, 1).unwrap_err();
    assert!(matches!(
        err,
        GuardedWriteError::WriteRowCapExceeded {
            affected: 6,
            max_write_rows: 3
        }
    ));

    let big_post_in_place = MySqlTableMultisetDigest {
        count: 100_000,
        xor_hi: "99".to_string(),
        sum_lo: "88".to_string(),
    };
    assert!(
        evaluate_mysql_snapshot_delta(&pair, &big_pre, &big_post_in_place, None, 3, 1).is_err()
    );
}

const TABLE_UNIVERSE: [(&str, &str); 6] = [
    ("app", "t0"),
    ("app", "t1"),
    ("app", "t2"),
    ("app", "t3"),
    ("audit", "t4"),
    ("audit", "t5"),
];

#[derive(Debug, Clone)]
enum EdgeSpec {
    Fk {
        from: usize,
        to: usize,
        cascading: bool,
    },
    Trigger {
        from: usize,
        to: usize,
        compound: bool,
    },
}

fn arb_edge() -> impl Strategy<Value = EdgeSpec> {
    prop_oneof![
        (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, cascading)| EdgeSpec::Fk {
            from,
            to,
            cascading,
        }),
        (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, compound)| EdgeSpec::Trigger {
            from,
            to,
            compound,
        }),
    ]
}

proptest! {
    #[test]
    fn mysql_closure_matches_boolean_matrix_reachability_and_fails_closed_on_non_innodb(
        root_idx in 0usize..6,
        edges in proptest::collection::vec(arb_edge(), 0..14),
        non_innodb_mask in 0u8..64,
        missing_app_priv in any::<bool>(),
    ) {
        let mut adj = [[false; 6]; 6];
        for (i, row) in adj.iter_mut().enumerate() {
            row[i] = true;
        }
        let mut fks = Vec::new();
        let mut triggers = Vec::new();

        for (eidx, edge) in edges.into_iter().enumerate() {
            match edge {
                EdgeSpec::Fk { from, to, cascading } => {
                    let (ps, pt) = TABLE_UNIVERSE[from];
                    let (cs, ct) = TABLE_UNIVERSE[to];
                    let rule = if cascading { "CASCADE" } else { "RESTRICT" };
                    if cascading {
                        adj[from][to] = true;
                    }
                    fks.push(MySqlCascadingFkEdge {
                        parent_schema: ps.into(),
                        parent_table: pt.into(),
                        child_schema: cs.into(),
                        child_table: ct.into(),
                        update_rule: "NO ACTION".into(),
                        delete_rule: rule.into(),
                    });
                }
                EdgeSpec::Trigger { from, to, compound } => {
                    adj[from][to] = true;
                    let (es, et) = TABLE_UNIVERSE[from];
                    let (ts, tt) = TABLE_UNIVERSE[to];
                    let stmt = if compound {
                        format!("BEGIN IF 1 = 1 THEN INSERT INTO `{ts}`.`{tt}` (id) VALUES (1); END IF; END")
                    } else {
                        format!("UPDATE `{ts}`.`{tt}` SET v = v + 1 WHERE id = NEW.id")
                    };
                    triggers.push(MySqlTriggerDef {
                        event_schema: es.into(),
                        event_table: et.into(),
                        trigger_name: format!("trg_{eidx}"),
                        action_statement: Some(stmt),
                    });
                }
            }
        }

        for k in 0..6 {
            for i in 0..6 {
                for j in 0..6 {
                    if adj[i][k] && adj[k][j] {
                        adj[i][j] = true;
                    }
                }
            }
        }
        let expected_closure: BTreeSet<(String, String)> = (0..6)
            .filter(|&j| adj[root_idx][j])
            .map(|j| (TABLE_UNIVERSE[j].0.to_string(), TABLE_UNIVERSE[j].1.to_string()))
            .collect();

        let (rs, rt) = TABLE_UNIVERSE[root_idx];
        let root_ref = QualifiedTableRef {
            schema: (rs != "app").then(|| rs.to_string()),
            table: rt.to_string(),
        };

        let mut meta = BTreeMap::new();
        let mut any_reachable_bad = false;
        let mut touches_app = false;
        for (idx, &(s, t)) in TABLE_UNIVERSE.iter().enumerate() {
            let is_bad = (non_innodb_mask & (1 << idx)) != 0;
            if adj[root_idx][idx] {
                if is_bad {
                    any_reachable_bad = true;
                }
                if s == "app" {
                    touches_app = true;
                }
            }
            let eng = if is_bad { "MEMORY" } else { "InnoDB" };
            meta.insert(
                (s.to_string(), t.to_string()),
                ("BASE TABLE".to_string(), Some(eng.to_string())),
            );
        }

        let grants = if missing_app_priv {
            parse_mysql_show_grants(
                "app",
                &[
                    "GRANT SELECT, INSERT, UPDATE, DELETE ON `app`.* TO `u`@`%`".to_string(),
                    "GRANT SELECT, TRIGGER, SHOW VIEW ON `audit`.* TO `u`@`%`".to_string(),
                ],
            )
        } else {
            full_global_grants()
        };

        let res = verify_and_expand_mysql_write_closure(
            "app",
            &root_ref,
            &grants,
            &fks,
            &triggers,
            &meta,
            &BTreeMap::new(),
        );
        if missing_app_priv && touches_app {
            prop_assert!(
                matches!(res, Err(GuardedWriteError::UnverifiableWriteClosure { .. }) | Err(GuardedWriteError::NonTransactionalEngine { .. })),
                "expected fail-closed error when app lacks TRIGGER privilege, got {res:?}"
            );
        } else if any_reachable_bad {
            let is_memory_err = matches!(
                res,
                Err(GuardedWriteError::NonTransactionalEngine { ref engine, .. })
                    if engine == "MEMORY"
            );
            prop_assert!(is_memory_err, "unexpected closure engine result: {res:?}");
        } else {
            let verified = res.unwrap();
            prop_assert_eq!(&verified.reachable, &expected_closure);
        }
    }
}

#[test]
fn mysql_trigger_with_call_fails_closed_before_execution() {
    let root = QualifiedTableRef {
        schema: None,
        table: "orders".to_string(),
    };
    let triggers = vec![MySqlTriggerDef {
        event_schema: "app".into(),
        event_table: "orders".into(),
        trigger_name: "trg_call".into(),
        action_statement: Some("BEGIN CALL sync_legacy_myisam(NEW.id); END".into()),
    }];
    let meta = BTreeMap::from([(
        ("app".to_string(), "orders".to_string()),
        ("BASE TABLE".to_string(), Some("InnoDB".to_string())),
    )]);
    let err = verify_and_expand_mysql_write_closure(
        "app",
        &root,
        &full_global_grants(),
        &[],
        &triggers,
        &meta,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(matches!(err, GuardedWriteError::InvalidWriteSql(_)));
}
