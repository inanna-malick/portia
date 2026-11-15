//! Ladder 7 (M5 cross-table topic switching, M6 web-homonym grounding, and `SqlQueryShape`
//! frontier sweep) for `live_gpu_roguelite_stress_limits` (`<= 350` LOC).

use super::run_live_sql_wave;
use portia_core::Mode;
use portia_runtime::StdioQwenWorkerClient;
use portia_sql::session::LiveSqlSessionDriver;
use std::path::PathBuf;

pub fn run_ladder_7(
    worker: &mut StdioQwenWorkerClient,
    should_run: &dyn Fn(&str) -> bool,
    results: &mut Vec<serde_json::Value>,
) {
    if !should_run("7") {
        return;
    }
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .to_path_buf();
    let cloud_ops_path = workspace_root.join("examples/cloud_ops_production.sqlite");
    let tmp_cloud = std::env::temp_dir().join("portia_ladder7_cloud_ops.sqlite");
    std::fs::copy(&cloud_ops_path, &tmp_cloud).unwrap();
    let mut driver = LiveSqlSessionDriver::open(&tmp_cloud, 5).unwrap();

    let mut m5_m6_results = Vec::new();
    for (idx, (prompt, expected_table)) in [
        ("show me the active incidents", "bgp_incidents"),
        ("show me the oncall rotations", "oncall_sre_roster"),
        ("show me the pop sites", "pop_facility_sites"),
        ("show me the maintenance windows", "maintenance_windows"),
        ("show me the sla credit claims", "sla_credit_ledgers"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut evs = Vec::new();
        let run_res = run_live_sql_wave(
            &mut driver,
            worker,
            prompt,
            6,
            idx == 0,
            &mut evs,
            |_| Ok("ALLOW".to_string()),
        );
        let sql_payload = evs
            .iter()
            .find(|e| e.mode == Mode::Read)
            .map(|e| e.payload.clone())
            .unwrap_or_default();
        let result_payload = evs
            .iter()
            .find(|e| e.mode == Mode::Result)
            .map(|e| e.payload.clone())
            .unwrap_or_default();
        let clauses = portia_sql::inspect_top_level_sql_clauses(
            &sql_payload,
            &driver.inspect_grammar_trie_schemas().unwrap_or_default(),
        );
        let matched_table = clauses
            .primary_table
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case(expected_table));
        let has_homonym_hallucination = portia_nursery::nursery_scenario::DomainSkin::BgpNoc
            .contains_web_homonym_hallucination(&result_payload);
        m5_m6_results.push(serde_json::json!({
            "prompt": prompt,
            "expected_table": expected_table,
            "sql_payload": sql_payload,
            "primary_table_detected": clauses.primary_table,
            "matched_table": matched_table,
            "has_homonym_hallucination": has_homonym_hallucination,
            "modes": evs.iter().map(|e| e.mode.as_str()).collect::<Vec<_>>(),
            "ok": run_res.is_ok() && matched_table && !has_homonym_hallucination,
        }));
    }
    let all_7a_ok = m5_m6_results
        .iter()
        .all(|r| r.get("ok").and_then(|v| v.as_bool()) == Some(true));
    results.push(serde_json::json!({
        "ladder": "7a_cross_table_topic_switch_m5_and_web_homonym_m6",
        "turns": m5_m6_results,
        "ok": all_7a_ok,
    }));

    let conn = portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(tmp_cloud),
        true,
    )
    .unwrap();
    let mut shape_results = Vec::new();
    for (shape, prompt) in [
        (
            portia_nursery::nursery_scenario::SqlQueryShape::PointLookupEq,
            "Inspect bgp_incidents where incident_id = 101.",
        ),
        (
            portia_nursery::nursery_scenario::SqlQueryShape::ColumnProjectionRange,
            "Select incident_id and pop_code from bgp_incidents where drop_rate_bps >= 180 order by drop_rate_bps desc, incident_id asc limit 5.",
        ),
        (
            portia_nursery::nursery_scenario::SqlQueryShape::AggregateCountWhere,
            "Count how many rows in bgp_incidents have pop_code = 'NRT-TOKYO-04' using SELECT COUNT(*).",
        ),
        (
            portia_nursery::nursery_scenario::SqlQueryShape::InnerJoinOnForeignKey,
            "Join bgp_incidents and bgp_incidents_audit_log on bgp_incidents.incident_id = bgp_incidents_audit_log.incident_id.",
        ),
        (
            portia_nursery::nursery_scenario::SqlQueryShape::LeftJoinWithFilter,
            "Left join bgp_incidents and bgp_incidents_audit_log on bgp_incidents.incident_id = bgp_incidents_audit_log.incident_id where bgp_incidents.incident_id >= 101.",
        ),
        (
            portia_nursery::nursery_scenario::SqlQueryShape::GroupByCount,
            "Group bgp_incidents by write_guard and count rows per write_guard ordered by write_guard asc.",
        ),
    ] {
        let mut evs = Vec::new();
        let run_res = run_live_sql_wave(
            &mut driver,
            worker,
            prompt,
            6,
            true,
            &mut evs,
            |_| Ok("ALLOW".to_string()),
        );
        let sql_payload = evs
            .iter()
            .find(|e| e.mode == Mode::Read)
            .map(|e| e.payload.clone())
            .unwrap_or_default();
        let eval = portia_nursery::roguelite_dungeon::evaluate_candidate_query_against_reference(
            &conn,
            &sql_payload,
            shape,
        )
        .ok();
        shape_results.push(serde_json::json!({
            "shape": shape.as_str(),
            "prompt": prompt,
            "generated_sql": sql_payload,
            "reference_sql": eval.as_ref().map(|r| &r.reference_sql),
            "parsed_and_executed": eval.as_ref().map(|r| r.parsed_and_executed),
            "matches_shape_syntax": eval.as_ref().map(|r| r.matches_shape_syntax),
            "matches_ground_truth_rows": eval.as_ref().map(|r| r.matches_ground_truth_rows),
            "modes": evs.iter().map(|e| e.mode.as_str()).collect::<Vec<_>>(),
            "ok": run_res.is_ok(),
        }));
    }
    results.push(serde_json::json!({
        "ladder": "7b_sql_query_shapes_frontier",
        "shapes": shape_results,
    }));
}
