//! Verify witnessed cold/warm FK memory and permission evidence across on-wire captures.
use lark_bpe_proptest::TokenizerHarness;
use portia_lab::test_support::{verify_pairs, CaptureEntry};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn generated_calibration_folds_verify_fk_memory_and_cold_session_access() -> anyhow::Result<()> {
    use portia_lab::build_calibration_scenario_bank;
    use portia_lab::test_support::{OnPolicyOracleHarvester, harvest_single_procedural_node};
    use crate::fixture::write_procedural_oracle_worker_for_rooms;
    use portia_nursery::procedural_sql::ObservationForkFamily::{RestrictedMutation, SessionAccess};
    use portia_runtime::StdioQwenWorkerClient;

    for (worlds, seed) in [(4, 17), (6, 0xCA11_B000_2026_1116)] {
        let bank = build_calibration_scenario_bank(None, worlds, seed, None, 1, false)?;
        let mut selected = Vec::new();
        for tree in &bank.trees {
            // Each receiving seed owns its own foreign-key and permission interventions.
            // Keep coordinates untouched, including parents preceding the nominated read.
            if !tree.nodes.iter().any(|node| node.scenario.observation_fork
                .is_some_and(|fork| fork.family == RestrictedMutation)) {
                continue;
            }
            let mut nodes = BTreeSet::new();
            for node in &tree.nodes {
                if node.scenario.observation_fork.is_some_and(|fork|
                    matches!(fork.family, RestrictedMutation | SessionAccess)) {
                    nodes.extend(tree.lineage_to(node.node_id())?.into_iter().map(|n| n.node_id()));
                }
            }
            selected.push((tree, nodes));
        }

        let scratch = tempfile::tempdir()?;
        let rooms = selected.iter().flat_map(|(tree, ids)|
            ids.iter().map(move |id| (*tree, &tree.nodes[*id])));
        let cmd = write_procedural_oracle_worker_for_rooms(scratch.path(), scratch.path(), rooms);
        let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&scratch.path().join("tokenizer.json"))?;
        let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)?;
        worker.handshake_runtime_metadata("Qwen/Qwen3.5-0.8B-Base")?;
        let mut sink = OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 22, 80, 16)?;
        for (tree, ids) in selected {
            sink.reset_world_prefix_cache()?;
            for id in ids {
                harvest_single_procedural_node(&mut sink, tree, id)?;
            }
        }
        let pairs = verify_pairs(&sink.evidence.candidates, &tokenizer)?;
        assert_eq!(pairs.unmatched_families, 0, "{worlds}-world bank");
        assert!(pairs.rejected.is_empty(), "{worlds}-world bank: {}", serde_json::to_string(&pairs.rejected)?);
        let mut fk = BTreeMap::new();
        let mut access = BTreeSet::new();
        for pair in &pairs.records {
            let [left, right] = &pair.original_arms;
            assert_eq!((left.seed, left.world_id), (right.seed, right.world_id));
            let world = (left.world_id % 2, left.seed);
            match pair.family {
                RestrictedMutation => {
                    assert_eq!(left.node_id, right.node_id);
                    assert_ne!(left.episode_index, right.episode_index);
                    fk.entry(world).or_insert_with(BTreeSet::new).insert(left.entry == CaptureEntry::Warm);
                }
                SessionAccess => {
                    assert_eq!(left.episode_index, right.episode_index);
                    assert_ne!(left.node_id, right.node_id);
                    assert_eq!((left.entry, right.entry), (CaptureEntry::Cold, CaptureEntry::Cold));
                    let [a, b] = [left, right].map(|arm| arm.access.as_ref().unwrap().current);
                    assert_ne!(a, b);
                    access.insert(world);
                }
                _ => panic!("unexpected calibration pair"),
            }
        }
        for fold in 0..2 {
            let both = BTreeSet::from([false, true]);
            assert!(fk.iter().any(|(world, entries)|
                world.0 == fold && *entries == both && access.contains(world)),
                "{worlds}-world bank lacks cold/warm FK evidence or both immutable permissions on fold {fold}");
        }
    }
    Ok(())
}
