//! The first room of the shipped v5.2 eval_three_act_220n bank, with its original tree envelope.
use portia_nursery::{ScenarioBranchTree, WorldPartition};

#[test]
fn archived_room_preserves_saved_sql_and_rejects_reauthoring() {
    let mut tree: ScenarioBranchTree = serde_json::from_str(include_str!("fixtures/v52_eval_first_room.json")).unwrap();
    assert_eq!(tree.tree_id, "eval_early_game_000_k8s_autoscale");
    assert_eq!(tree.world.partition(), WorldPartition::HeldOutEval);
    assert!(tree.world.classic().is_some());
    let path = tree.lineage_to(0).unwrap();
    assert_eq!(path[0].reference_steps[0].payload, "SHOW TABLES;");
    assert!(path[0].user_prompt.contains("k8s_hpa_policies"));
    let before = serde_json::to_value(&tree).unwrap();
    assert!(tree.project_subagent_twin().is_err());
    assert!(tree.regenerate_sessions_as_blind(&[0].into()).is_err());
    assert_eq!(serde_json::to_value(&tree).unwrap(), before);
}


#[test]
fn warm_history_and_trap_disagreements_fail_closed() {
    let archived: serde_json::Value = serde_json::from_str(include_str!("fixtures/v52_eval_first_room.json")).unwrap();
    let mut warm = archived.clone();
    let statement = "UPDATE k8s_hpa_policies SET max_replica_ceiling = 99 WHERE hpa_policy_key = 1000001;";
    warm["nodes"][0]["transition"]["entering"]["db"]["committed_dml_history"] = serde_json::json!([statement]);
    let restored: ScenarioBranchTree = serde_json::from_value(warm.clone()).unwrap();
    assert_eq!(restored.nodes[0].transition.entering.committed_dml_history(), &[statement]);
    warm["nodes"][0]["transition"]["entering"]["committed_dml_history"] = serde_json::json!([]);
    assert!(serde_json::from_value::<ScenarioBranchTree>(warm).is_err());
    let mut conflicting = archived;
    conflicting["nodes"][0]["oracle"]["diagnostic_abstain"]["trap"] = serde_json::json!("fk_restrict_child_exists");
    assert!(serde_json::from_value::<ScenarioBranchTree>(conflicting).is_err());
}

#[test]
fn archived_memory_resolves_the_original_key_and_preserves_veto_statement() {
    use portia_nursery::procedural_sql::{DmlOperationKind, VetoedDeleteSpec};
    let mut raw: serde_json::Value = serde_json::from_str(include_str!("fixtures/v52_eval_first_room.json")).unwrap();
    raw["nodes"][0]["turn_hazards"] = serde_json::json!(["unit_confusion_in_prompt", "select_star_wide_row"]);
    raw["nodes"][0]["session"]["actor"]["actor_traits"] = serde_json::json!(["half_translated_broken_prompt"]);
    let state = &mut raw["nodes"][0]["transition"]["entering"];
    let original = state["db"]["primary"]["0"].clone();
    let sql = "DELETE FROM subscribers WHERE reader_sub_key = 16011;";
    state["memory"]["focused_referent"] = 0.into();
    state["memory"]["blocked_delete"] = 0.into();
    state["memory"]["last_vetoed_delete"] = serde_json::json!({
        "operation": "unreferenced_delete", "proposed_sql": sql
    });
    let tree: ScenarioBranchTree = serde_json::from_value(raw.clone()).unwrap();
    let saved = &tree.nodes[0];
    assert_eq!(serde_json::to_value(&saved.turn_hazards).unwrap(), raw["nodes"][0]["turn_hazards"]);
    assert_eq!(serde_json::to_value(&saved.session.actor.actor_traits).unwrap(), raw["nodes"][0]["session"]["actor"]["actor_traits"]);
    let memory = &saved.transition.entering.memory;
    let focused = memory.focused_referent.as_ref().unwrap();
    assert_eq!(serde_json::to_value(&focused.key).unwrap(), original["key"]);
    assert_eq!(focused.handle, original["handle"]);
    assert_eq!(focused.group_val, original["group_val"]);
    assert_eq!(memory.blocked_delete.as_ref(), Some(&focused.key));
    assert_eq!(memory.last_vetoed_delete, Some(VetoedDeleteSpec::ArchivedProposal {
        operation: DmlOperationKind::UnreferencedDelete, proposed_sql: sql.to_owned(),
    }));
    raw["nodes"][0]["transition"]["entering"]["memory"]["focused_referent"] = 1001.into();
    assert!(serde_json::from_value::<ScenarioBranchTree>(raw).is_err());
}
