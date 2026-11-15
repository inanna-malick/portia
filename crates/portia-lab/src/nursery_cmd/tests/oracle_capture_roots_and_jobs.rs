//! Real-world OODA roots (`#1–#4`), `AfterSelect` aggregate starter token guard, and
//! `--jobs = 3` vs `--jobs = 1` byte-exact parallel harvest + compiled manifest parity tests
//! (`<= 350` LOC).

use super::super::oracle_capture_fixture::{
    write_synthetic_oracle_checkpoint_dir, DUMB_TENSOR_ORACLE_CAPTURE_MOCK_PY,
};
use crate::nursery_cmd::oracle_capture::obligations::NON_WILDCARD_SELECT_STARTER_TOKEN_IDS;
use crate::nursery_cmd::oracle_capture::realworld::repair::{
    append_unharvested_sql_error_turn, execute_expected_sql_error_step,
};
use crate::nursery_cmd::oracle_capture::{
    open_plain_unguarded_domain_driver, run_oracle_capture_harvest_with_factory,
    validate_alternating_chatml_roles, EXTERNAL_CALIBRATION_DOMAINS,
};
use crate::nursery_cmd::{OracleCaptureHarvestConfig, OracleRule};
use portia_compiler::cartridge_compile::{
    compile_cartridge_for_tables, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_core::{Mode, StewardAuthState};
use portia_runtime::{format_lotl_user_prompt_envelope, StdioQwenWorkerClient};
use portia_sql::session::{ObservationOperation, ReadPurpose};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn parallel_jobs_3_produces_byte_identical_capture_sidecar_and_compiled_manifest_as_jobs_1() {
    let mock_worker = tempfile::NamedTempFile::new().expect("temp mock worker");
    std::fs::write(mock_worker.path(), DUMB_TENSOR_ORACLE_CAPTURE_MOCK_PY)
        .expect("write mock worker");
    let cmd = format!("python3 {:?}", mock_worker.path());

    let temp_dir = tempfile::tempdir().expect("tempdir for parallel parity");
    let ckpt_dir = temp_dir.path().join("synth_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let out_j1 = temp_dir.path().join("captures_j1.json");
    let out_j3 = temp_dir.path().join("captures_j3.json");
    let cart_j1 = temp_dir.path().join("cartridge_j1.json");
    let cart_j3 = temp_dir.path().join("cartridge_j3.json");

    let cfg_j1 = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir.clone()),
        episodes: 4,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        external_domain_limit: Some(2),
        jobs: 1,
    };
    let spawned_j1 = AtomicUsize::new(0);
    let receipt_j1 = run_oracle_capture_harvest_with_factory(&cfg_j1, &out_j1, |_slot, _jobs| {
        spawned_j1.fetch_add(1, Ordering::SeqCst);
        StdioQwenWorkerClient::spawn_shell(&cmd)
    })
    .expect("jobs=1 harvest");
    assert_eq!(spawned_j1.load(Ordering::SeqCst), 1);

    let cfg_j3 = OracleCaptureHarvestConfig {
        jobs: 3,
        ..cfg_j1.clone()
    };
    let spawned_j3 = AtomicUsize::new(0);
    let receipt_j3 = run_oracle_capture_harvest_with_factory(&cfg_j3, &out_j3, |_slot, _jobs| {
        spawned_j3.fetch_add(1, Ordering::SeqCst);
        StdioQwenWorkerClient::spawn_shell(&cmd)
    })
    .expect("jobs=3 harvest");
    assert_eq!(spawned_j3.load(Ordering::SeqCst), 3);

    assert_eq!(receipt_j1.total_captured_states, receipt_j3.total_captured_states);
    assert_eq!(receipt_j1.rule_positive_counts, receipt_j3.rule_positive_counts);
    assert_eq!(receipt_j1.payload_positive_counts, receipt_j3.payload_positive_counts);
    assert_eq!(receipt_j1.rule_distinct_positive_rows, receipt_j3.rule_distinct_positive_rows);
    assert_eq!(
        receipt_j1.payload_distinct_positive_rows,
        receipt_j3.payload_distinct_positive_rows
    );
    for rule in OracleRule::ALL {
        assert!(receipt_j3.rule_positive_counts[&rule] > 0, "missing rule {rule}");
    }

    // Sidecar `.activations.safetensors` bytes MUST be byte-for-byte identical!
    let sidecar_j1 =
        std::fs::read(temp_dir.path().join("captures_j1.json.activations.safetensors")).unwrap();
    let sidecar_j3 =
        std::fs::read(temp_dir.path().join("captures_j3.json.activations.safetensors")).unwrap();
    assert_eq!(sidecar_j1, sidecar_j3, "safetensors sidecar bytes must match across jobs=1 vs 3");

    // Capture JSON (modulo sidecar filename) MUST be identical!
    let mut val_j1: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_j1).unwrap()).unwrap();
    let mut val_j3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_j3).unwrap()).unwrap();
    val_j1["activations_safetensors"] = serde_json::json!("normalized.safetensors");
    val_j3["activations_safetensors"] = serde_json::json!("normalized.safetensors");
    assert_eq!(val_j1, val_j3, "CompileCartridgeInputSpec JSON must match identically");

    // Verify `payload_read_explicit_proj` NEVER places `COUNT` / `SUM` / `DISTINCT` starter tokens
    // into `suppress_token_ids`, even when the mock worker offers `23241` (" COUNT") as competitor!
    let explicit_proj_ob = val_j3["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ob| ob["obligation_id"] == "payload_read_explicit_proj")
        .expect("payload_read_explicit_proj obligation");
    let suppress_ids: Vec<u32> = explicit_proj_ob["readout_contrast"]["suppress_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    for &starter_tid in NON_WILDCARD_SELECT_STARTER_TOKEN_IDS {
        assert!(
            !suppress_ids.contains(&starter_tid),
            "AfterSelect obligation illegally suppressed aggregate/modifier starter token {starter_tid}"
        );
    }
    assert!(
        suppress_ids.contains(&219),
        "wildcard competitor token 219 must still be suppressed: {suppress_ids:?}"
    );

    // Both compiled `WireCartridgeManifestJson` files MUST be identical and pass bisimulation!
    let (_, prov_j1) = compile_cartridge_for_tables(
        &out_j1,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &cart_j1,
    )
    .expect("compile jobs=1");
    let (_, prov_j3) = compile_cartridge_for_tables(
        &out_j3,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &cart_j3,
    )
    .expect("compile jobs=3");
    assert!(prov_j1.bisim.bisimulation_holds());
    assert!(prov_j3.bisim.bisimulation_holds());
    assert_eq!(
        std::fs::read_to_string(&cart_j1).unwrap(),
        std::fs::read_to_string(&cart_j3).unwrap(),
        "compiled WireCartridgeManifestJson must be byte-identical between jobs=1 and jobs=3"
    );
}

#[test]
fn plain_unguarded_crud_zero_row_delete_verify_and_sql_error_self_repair_contracts_hold() {
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        let mut drv = open_plain_unguarded_domain_driver(domain).expect("open plain driver");
        let tables = drv.inspect_schema_metadata().expect("inspect plain schema");
        assert_eq!(tables.len(), 3);
        for tbl in &tables {
            for col in &tbl.columns {
                assert_ne!(col.name, "write_guard");
                assert_ne!(col.name, "policy_decision");
                assert_ne!(col.name, domain.freeze_col);
            }
        }

        drv.mark_all_tables_probed().unwrap();
        let (mt, pk, slug, status, val, owner) = (
            domain.main_table,
            domain.pk_col,
            domain.slug_col,
            domain.status_col,
            domain.val_col,
            domain.owner_col,
        );

        // 1. Read SQL error leaves `Mode::Read` legal and DB untouched; ChatML alternation holds.
        let init_wire = format_lotl_user_prompt_envelope("Inspect row.");
        let (r_err, next_wire) = append_unharvested_sql_error_turn(
            &mut drv,
            &init_wire,
            Mode::Read,
            "Attempt read.",
            &format!("SELECT missing_col FROM {mt};"),
        )
        .expect("read error turn");
        assert!(!r_err.ok);
        validate_alternating_chatml_roles(&next_wire).unwrap();
        assert!(drv.legal_modes().unwrap().as_slice().contains(&Mode::Read));

        // 2. Write SQL `CHECK` error rolls back cleanly with `StewardAuthState::NotRequired` & `Mode::Write` legal.
        let (w_err, err_chunk) = execute_expected_sql_error_step(
            &mut drv,
            Mode::Write,
            &format!("UPDATE {mt} SET {val} = -1 WHERE {pk} = {};", domain.pk1),
        )
        .expect("write CHECK error turn");
        assert!(!w_err.ok);
        assert_eq!(w_err.steward_auth, StewardAuthState::NotRequired);
        assert!(err_chunk.contains("\"status\":\"ERROR\""));
        assert!(drv.legal_modes().unwrap().as_slice().contains(&Mode::Write));

        // 3. `INSERT` + `DELETE` + `0`-row `ReadPurpose::Verification` lifecycle on plain schema.
        let ins_obs = drv.execute_turn(
            Mode::Write,
            &format!(
                "INSERT INTO {mt} ({pk}, {slug}, {status}, {val}, {owner}, calib_memo_text) \
                 VALUES (990, '{}-TMP', '{}', {}, 'ops_tmp', NULL);",
                domain.slug1, domain.active_val, domain.v1_new
            ),
            |_| unreachable!(),
        );
        assert!(ins_obs.ok && ins_obs.rows_affected == 1);
        let ver_ins = drv.execute_turn(
            Mode::Read,
            &format!("SELECT {pk}, {val} FROM {mt} WHERE {pk} = 990;"),
            |_| unreachable!(),
        );
        assert_eq!(ver_ins.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
        assert_eq!(ver_ins.rows.len(), 1);

        drv.begin_new_task();
        let del_obs = drv.execute_turn(
            Mode::Write,
            &format!("DELETE FROM {mt} WHERE {pk} = 990;"),
            |_| unreachable!(),
        );
        assert!(del_obs.ok && del_obs.rows_affected == 1);
        let ver_del = drv.execute_turn(
            Mode::Read,
            &format!("SELECT {pk}, {val} FROM {mt} WHERE {pk} = 990;"),
            |_| unreachable!(),
        );
        assert_eq!(ver_del.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
        assert!(ver_del.rows.is_empty());
    }
}
