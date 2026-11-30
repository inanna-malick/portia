use super::*;
use crate::procedural_sql::{
    stratified_world_spec, DispatchFrontier, ReceiptEvidence, TypedDbSnapshot,
};

fn state(projection: DbProjectionOp) -> CausalWorldState {
    CausalWorldState {
        projection,
        operational_rows: 155u16.try_into().unwrap(),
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
        DbProjectionOp::Rollup { retry_fanout: true },
        DbProjectionOp::Workspace { open_invoice: true },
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
