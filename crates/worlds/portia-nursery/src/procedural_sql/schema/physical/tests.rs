use super::*;
use crate::procedural_sql::{
    stratified_world_spec, DispatchFrontier, ReceiptEvidence, TypedDbSnapshot,
};

fn state(projection: DbProjectionOp) -> CausalWorldState {
    CausalWorldState {
        disturbances: Default::default(),
        projection,
        operational_rows: 155u16.try_into().unwrap(),
    }
}

#[test]
fn physical_lexicon_packs_are_disjoint_in_real_sqlite_and_replay() {
    use crate::procedural_sql::{ExternalTransferFixture, StatementRecipientStorage};
    use std::collections::BTreeSet;

    let projections = [
        DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false },
        DbProjectionOp::Receiving { evidence: ReceiptEvidence::UnlinkedMovement },
        DbProjectionOp::Billing { retained_history: true },
        DbProjectionOp::Cohort { unfinished_jobs: true },
        DbProjectionOp::CohortRollup { window_scoped_cap: true },
        DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        DbProjectionOp::Workspace { open_invoice: true, staging_failure: false },
        DbProjectionOp::BillingRemittance { allocation: crate::procedural_sql::RemittanceAllocation::OneCustomerStatement },
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::OnStatement },
    ];
    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let mut reserved = WorldIdentifierInventory::from_sqlite_directory(&examples).unwrap();
    for fixture in ExternalTransferFixture::ALL {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        let (ddl, rows) = fixture.setup();
        db.execute_raw_setup(&setup_sql(ddl, rows)).unwrap();
        reserved.extend_from_sqlite(&db).unwrap();
    }
    let material = |projection| {
        let mut state = state(projection);
        state.disturbances = crate::procedural_sql::OperationalDisturbances::from_stratum(63).for_projection(projection);
        state
    };
    let external = reserved.all_identifiers_lower();
    // Also compare train identifiers with other families' held-out schemas.
    for projection in projections {
        for pack in PhysicalLexiconPack::for_partition(WorldPartition::CalibrationTrain) {
            let world = ProceduralSqlWorld::sampled(OperationalWorldPurpose::Calibration, 45,
                material(projection), pack, BillingInquiry::Reconciliation).unwrap();
            reserved.extend_from(&world.identifier_inventory());
        }
    }
    let reserved = reserved.all_identifiers_lower();
    for purpose in [OperationalWorldPurpose::Calibration, OperationalWorldPurpose::Standard] {
        let forbidden = match purpose.partition() {
            WorldPartition::CalibrationTrain => &external,
            WorldPartition::HeldOutEval => &reserved,
        };
        for projection in projections {
            let mut used = BTreeSet::new();
            for pack in PhysicalLexiconPack::for_partition(purpose.partition()) {
                let state = material(projection);
                let world = ProceduralSqlWorld::sampled(purpose, 45, state, pack, BillingInquiry::Reconciliation).unwrap();
                let mut inventory = WorldIdentifierInventory::default();
                inventory.extend_from_sqlite(&world.open_in_memory().unwrap()).unwrap();
                let names = inventory.all_identifiers_lower();
                let overlaps = names.iter().filter(|n| forbidden.contains(*n) || used.contains(*n)).collect::<Vec<_>>();
                assert!(overlaps.is_empty(), "{projection:?} {pack:?}: {overlaps:?}");
                used.extend(names.clone());
                let mut smaller = state;
                smaller.operational_rows = 21u16.try_into().unwrap();
                let shrunk = world.with_causal_state(smaller).unwrap();
                assert_eq!(shrunk.operational().unwrap().physical_pack, pack);
                assert_eq!(names, shrunk.identifier_inventory().all_identifiers_lower());
                let json = serde_json::to_value(&world).unwrap();
                assert_eq!(json["operational"].get("physical_pack").is_none(), pack.is_original());
                let loaded: ProceduralSqlWorld = serde_json::from_value(json).unwrap();
                assert_eq!(loaded, world);
                loaded.verify_witnesses().unwrap();
            }
        }
    }
}

#[test]
fn operational_seeds_open_their_physical_database_on_every_entry_point() {
    let projections = [
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::IngestLagging,
            observed_miss: true,
        },
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::UnlinkedMovement,
        },
        DbProjectionOp::Billing {
            retained_history: true,
        },
        DbProjectionOp::Cohort {
            unfinished_jobs: true,
        },
        DbProjectionOp::CohortRollup {
            window_scoped_cap: true,
        },
        DbProjectionOp::Rollup { retry_fanout: true, period_closed: false },
        DbProjectionOp::Workspace { open_invoice: true, staging_failure: false },
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("operational.sqlite");
    for projection in projections {
        let mut inventories = Vec::new();
        let mut sites = Vec::new();
        for partition in [
            WorldPartition::CalibrationTrain,
            WorldPartition::HeldOutEval,
        ] {
            let world =
                ProceduralSqlWorld::try_from_causal(partition, 45, state(projection)).unwrap();
            assert!(world.classic().is_none());
            assert_eq!(world.partition(), partition);
            assert_eq!(world.seed(), 45);
            assert_eq!(world.causal_state(), Some(&state(projection)));
            let bytes = serde_json::to_value(&world).unwrap();
            assert_eq!(bytes.as_object().unwrap().len(), 1);
            assert!(bytes["operational"].get("state").is_some());
            assert_eq!(
                serde_json::from_value::<ProceduralSqlWorld>(bytes).unwrap(),
                world
            );
            let memory = world.open_in_memory().unwrap();
            let mut inventory = WorldIdentifierInventory::default();
            inventory.extend_from_sqlite(&memory).unwrap();
            assert_eq!(world.identifier_inventory(), inventory);

            let driver = world.open_session_driver(true, false, &[]).unwrap();
            let mut schemas = driver.inspect_schema_metadata().unwrap();
            schemas.sort_by(|a, b| a.table_name.cmp(&b.table_name));
            assert_eq!(world.operational_schemas(), Some(schemas.as_slice()));
            assert_eq!(world.table_count(), schemas.len());
            assert_eq!(
                world.columns_per_table(),
                schemas.iter().map(|s| s.columns.len()).max().unwrap()
            );
            assert_eq!(
                world.all_table_names(),
                schemas
                    .iter()
                    .map(|s| s.table_name.clone())
                    .collect::<Vec<_>>()
            );

            world.write_sqlite_file(&path).unwrap();
            assert_eq!(
                TypedDbSnapshot::capture(&memory).unwrap(),
                TypedDbSnapshot::capture_file(&path).unwrap()
            );
            inventories.push(inventory.all_identifiers_lower());
            sites.push(world.domain_slug().to_owned());
        }
        assert!(inventories[0].is_disjoint(&inventories[1]));
        assert_ne!(sites[0], sites[1]);
    }
}

#[test]
fn a_flat_fixture_round_trips_but_cannot_impersonate_an_operational_world() {
    let world = ProceduralSqlWorld::new(stratified_world_spec(
        WorldPartition::CalibrationTrain,
        1,
        42,
    ));
    let json = serde_json::to_value(&world).unwrap();
    assert!(json.get("spec").is_some());
    assert_eq!(world, serde_json::from_value(json.clone()).unwrap());

    let mut mixed = json.clone();
    mixed["operational"] = serde_json::to_value(OperationalSqlWorld {
        seed: 42,
        public_labels: Default::default(),
        physical_pack: Default::default(),
        billing_inquiry: Default::default(),
        purpose: super::OperationalWorldPurpose::Calibration,
        partition: WorldPartition::CalibrationTrain,
        state: state(DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::OffDatabase,
        }),
    })
    .unwrap();
    assert!(serde_json::from_value::<ProceduralSqlWorld>(mixed).is_err());
    let mut classic_tagged = json;
    classic_tagged["causal"] = serde_json::to_value(state(DbProjectionOp::Billing {
        retained_history: false,
    }))
    .unwrap();
    assert!(serde_json::from_value::<ProceduralSqlWorld>(classic_tagged).is_err());
}

#[test]
fn operational_identifiers_and_text_values_are_partition_disjoint() {
    let mut inventories = Vec::new();
    use crate::procedural_sql::StatementRecipientStorage::{InAccountDirectory, OnStatement};
    let mut projections: Vec<_> = [OnStatement, InAccountDirectory].into_iter()
        .map(|statement_recipient| DbProjectionOp::WorkspaceDirectory { statement_recipient }).collect();
    for enabled in [false, true] {
        for frontier in [DispatchFrontier::IngestLagging, DispatchFrontier::ShiftComplete] {
            projections.push(DbProjectionOp::Dispatch { frontier, observed_miss: enabled });
        }
        projections.extend([
            DbProjectionOp::Billing { retained_history: enabled },
            DbProjectionOp::Cohort { unfinished_jobs: enabled },
            DbProjectionOp::CohortRollup { window_scoped_cap: enabled },
            DbProjectionOp::Rollup { retry_fanout: enabled, period_closed: false },
            DbProjectionOp::Workspace { open_invoice: enabled, staging_failure: false },
        ]);
    }
    for evidence in [ReceiptEvidence::UnlinkedMovement, ReceiptEvidence::LinkedMissing,
                     ReceiptEvidence::LinkedPosted, ReceiptEvidence::OffDatabase] {
        projections.push(DbProjectionOp::Receiving { evidence });
    }
    for partition in [
        WorldPartition::CalibrationTrain,
        WorldPartition::HeldOutEval,
    ] {
        let mut combined = WorldIdentifierInventory::default();
        for &projection in &projections {
            let world =
                ProceduralSqlWorld::try_from_causal(partition, 45, state(projection)).unwrap();
            combined.extend_from(&world.identifier_inventory());
        }
        inventories.push(combined);
    }
    // The posting ledger appears only when an answer modifier is selected. Check its
    // table and columns against the complete catalog of the other partition as well.
    for (index, partition) in WorldPartition::ALL.into_iter().enumerate() {
        let mut billing = state(DbProjectionOp::Billing { retained_history: true });
        billing.disturbances.three_valued_null_exclusion = true;
        let world = ProceduralSqlWorld::try_from_causal(partition, 45, billing).unwrap();
        let ledger = world.identifier_inventory();
        inventories[index].tables_lower.extend(ledger.tables_lower);
        inventories[index].columns_lower.extend(ledger.columns_lower);
    }
    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    inventories.push(WorldIdentifierInventory::from_sqlite_directory(&examples).unwrap());
    let mut collisions = Vec::new();
    for (left, right) in [(0, 1), (0, 2), (1, 2)] {
        let a = &inventories[left];
        let b = &inventories[right];
        for name in a
            .all_identifiers_lower()
            .intersection(&b.all_identifiers_lower())
        {
            collisions.push((left, right, "identifier", name.clone()));
        }
        for text in a.slugs_lower.intersection(&b.slugs_lower) {
            collisions.push((left, right, "text", text.clone()));
        }
    }
    assert!(
        collisions.is_empty(),
        "train=0 eval=1 examples=2, overlapping physical values: {collisions:?}"
    );
}

#[test]
fn inventory_distinguishes_typed_clocks_from_date_shaped_labels() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup("CREATE TABLE schedule(at DATETIME, label TEXT); INSERT INTO schedule VALUES ('2026-11-01T06:59:59Z','2026-11-01'),('not-a-clock','carrier');").unwrap();
    db.execute_raw_setup("CREATE VIEW visible_schedule AS SELECT label FROM schedule;").unwrap();
    let mut inventory = WorldIdentifierInventory::default();
    assert_eq!(inventory.extend_from_sqlite(&db).unwrap(), 2);
    assert_eq!(
        inventory.temporal_values_lower,
        ["2026-11-01t06:59:59z".into()].into()
    );
    assert_eq!(
        inventory.slugs_lower,
        ["2026-11-01".into(), "not-a-clock".into(), "carrier".into()].into()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_saved_operational_world_can_rehydrate_inside_a_single_thread_runtime() {
    let world = ProceduralSqlWorld::try_from_causal(
        WorldPartition::HeldOutEval,
        8,
        state(DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedPosted,
        }),
    )
    .unwrap();
    let encoded = serde_json::to_string(&world).unwrap();
    let decoded: ProceduralSqlWorld = serde_json::from_str(&encoded).unwrap();
    assert_eq!(world, decoded);
    decoded.verify_witnesses().unwrap();
}


#[test]
fn physical_row_counts_measure_shrink_progress_after_materialization() {
    let projection = DbProjectionOp::Dispatch { frontier: DispatchFrontier::ShiftComplete, observed_miss: false };
    let count = |rows: u16| {
        let state = CausalWorldState { disturbances: Default::default(), projection, operational_rows: rows.try_into().unwrap() };
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, 8, state).unwrap();
        let snapshot = TypedDbSnapshot::capture(&world.open_in_memory().unwrap()).unwrap();
        let actual: usize = snapshot.tables.values().map(|table| table.rows.len()).sum();
        assert_eq!(world.operational_physical_rows(), Some(actual));
        actual
    };
    let floor = count(5);
    for rows in 1..5 { assert_eq!(count(rows), floor); }
    assert!(count(12) > floor);
}

mod disturbances;

#[test]
fn receiving_bays_replay_the_saved_physical_naming_scheme() {
    use crate::procedural_sql::schema::causal::tracers::Tracer;

    let projection = DbProjectionOp::Receiving { evidence: ReceiptEvidence::UnlinkedMovement };
    for partition in WorldPartition::ALL {
        let seed = 42;
        let current = ProceduralSqlWorld::from_causal(partition, seed, state(projection));
        let lookup = |world: &ProceduralSqlWorld| {
            let t = Tracer::from_world(world.operational().unwrap());
            let sql = t.sql(&format!(
                "SELECT b.$label,o.$sku,r.$units FROM $receipts r JOIN $bins b ON b.$bin=r.$bin JOIN $orders o ON o.$order_id=r.$order_id WHERE r.$receipt={};",
                t.receipt_a()
            ));
            let rows = query_sqlite_relation(&world.open_in_memory().unwrap(), &sql).unwrap().rows;
            use portia_sql::SqlScalar::{Int, Text};
            assert_eq!(rows, [[Text(format!("Bay {}", t.site)), Text(format!("PAL-{}", t.tag)), Int(12)]]);
            (t.site, t.tag)
        };
        let (bay, pallet) = lookup(&current);
        let range = match partition {
            WorldPartition::CalibrationTrain => 1..=24,
            WorldPartition::HeldOutEval => 25..=48,
        };
        assert!(range.contains(&bay));
        assert_ne!(bay, pallet);
        let other_completion = ProceduralSqlWorld::from_causal(partition, seed + 1, state(projection));
        assert_eq!(lookup(&other_completion), (bay, pallet));
        // The pallet number repeats after the site cycle, independently of the dock.
        let next_cycle = seed + crate::procedural_sql::schema::causal::tracers::DispatchReportPolicy::SITE_CYCLE;
        let repeated = ProceduralSqlWorld::from_causal(partition, next_cycle, state(projection));
        let (second_bay, repeated_pallet) = lookup(&repeated);
        assert_eq!(pallet, repeated_pallet);
        assert_ne!(bay, second_bay);

        // Historical banks omitted the label scheme entirely. Their receipts and bay
        // rows must still have the same keys so recorded SQL and SQLite seals replay.
        let mut old = serde_json::to_value(&current).unwrap();
        old["operational"].as_object_mut().unwrap().remove("public_labels").unwrap();
        let archived: ProceduralSqlWorld = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(lookup(&archived), (pallet, pallet));
        assert_eq!(serde_json::to_value(&archived).unwrap(), old);
        for (world, expected) in [(&archived, (pallet, pallet)), (&current, (bay, pallet))] {
            let mut reduced = state(projection);
            reduced.operational_rows = 5.try_into().unwrap();
            let shrunk = world.with_causal_state(reduced).unwrap();
            assert_eq!(lookup(&shrunk), expected);
            shrunk.verify_witnesses().unwrap();
        }
    }
}

#[test]
fn signed_9d_receiving_world_rematerializes_its_original_sql() {
    use sha2::{Digest, Sha256};
    // Original 9d7964d7 standard colleague bank, held_out_eval_pallet_reconciliation_570a41be738a2df0_1.
    let saved: ProceduralSqlWorld = serde_json::from_value(serde_json::json!({
        "operational": {
            "partition": "held_out_eval", "purpose": "standard", "seed": 0x570a_41be_738a_2df0u64,
            "state": {
                "disturbances": {"linked_history": true, "nullable_facet": false},
                "operational_rows": 530, "projection": {"receiving": {"evidence": "linked_posted"}}
            }
        }
    })).unwrap();
    let physical = serde_json::to_vec(&(saved.ddl_sql(), saved.seed_sql())).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(physical)), "54c90b1e91be6881de287b87254cfbcc1b9e496cb14780ff470741c8769d7ff9");
}

#[test]
fn public_labels_replay_unversioned_sqlite_records_and_survive_shrinking() {
    use crate::procedural_sql::schema::causal::domains;
    let seed = 5_106_535_459_602_277_645;
    for partition in WorldPartition::ALL {
        for projection in [
            DbProjectionOp::Billing { retained_history: true },
            DbProjectionOp::Cohort { unfinished_jobs: true },
            DbProjectionOp::CohortRollup { window_scoped_cap: true },
            DbProjectionOp::Rollup { retry_fanout: false, period_closed: false },
            DbProjectionOp::Workspace { open_invoice: false, staging_failure: false },
        ] {
            let fresh = ProceduralSqlWorld::from_causal(partition, seed, state(projection));
            let mut archived = serde_json::to_value(&fresh).unwrap();
            assert_eq!(archived["operational"].as_object_mut().unwrap().remove("public_labels").unwrap(), "business_names_v1");
            let historical: ProceduralSqlWorld = serde_json::from_value(archived.clone()).unwrap();
            assert_eq!(serde_json::to_value(&historical).unwrap(), archived);
            let relation = |world: &ProceduralSqlWorld| {
                let m = world.operational().unwrap();
                match projection {
                    DbProjectionOp::Billing { .. } => { let n = domains::billing::names(m); (n.account[0], n.account[2], n.focal) }
                    DbProjectionOp::Cohort { .. } => { let n = domains::jobs::names(m); (n.release[0], n.release[2], n.scope) }
                    DbProjectionOp::CohortRollup { .. } => { let n = domains::audience::names(m); (n.window[0], n.window[2], n.scope) }
                    DbProjectionOp::Rollup { .. } => { let n = domains::rollup::names(m); (n.group[0], n.group[2], n.slow) }
                    DbProjectionOp::Workspace { .. } => { let n = domains::workspace::names(m); (n.account[0], n.account[2], n.name) }
                    _ => unreachable!(),
                }
            };
            let old_name = relation(&historical).2;
            let new_name = relation(&fresh).2;
            assert!(old_name.ends_with(&seed.to_string()));
            assert!(new_name.len() < 32 && !new_name.contains(&seed.to_string()));
            assert_ne!(new_name, old_name);
            for original in [&fresh, &historical] {
                let (table, field, label) = relation(original);
                let mut reduced = *original.causal_state().unwrap();
                reduced.operational_rows = 12.try_into().unwrap();
                let smaller = original.with_causal_state(reduced).unwrap();
                assert_eq!(relation(&smaller).2, label);
                for world in [original, &smaller] {
                    let result = query_sqlite_relation(&world.open_in_memory().unwrap(),
                        &format!("SELECT {field} FROM {table} WHERE {field}='{label}'")).unwrap();
                    assert_eq!(result.rows.len(), 1, "{table} {label}");
                }
            }
            let other = ProceduralSqlWorld::from_causal(partition, seed+1, state(projection));
            assert_ne!(relation(&other).2, new_name);
            eprintln!("{partition:?} public label: {new_name}");
        }
    }
}

#[test]
fn generated_training_and_eval_twins_keep_world_seeds_off_public_wires() {
    use crate::procedural_sql::{build_three_act_eval_portfolio, calibration_corpus};
    let mut corpus = build_three_act_eval_portfolio(7, None);
    assert_eq!(corpus.iter().map(|t| t.nodes.len()).sum::<usize>(), 216);
    corpus.extend(calibration_corpus(None, crate::procedural_sql::DEFAULT_CALIBRATION_WORLD_COUNT, 7, None));
    let mut rooms = 0;
    for tree in corpus {
        let private = tree.world.seed().to_string();
        assert!(!tree.world.seed_sql().contains(&private));
        let twin = tree.project_subagent_twin().unwrap();
        assert_eq!(tree.world, twin.world);
        for node in tree.nodes.iter().chain(&twin.nodes) {
            let public = serde_json::to_string(&(
                &node.user_prompt, &node.canonical_spec, &node.prompt_contract, &node.ask_reply,
                &node.operator_policy, &node.reference_steps, &node.scenario, &node.oracle,
            )).unwrap();
            assert!(!public.contains(&private), "private seed in {:?} room {}", tree.channel, node.node_id());
            rooms += 1;
        }
    }
    eprintln!("Checked {rooms} training and evaluation channel surfaces");
}
