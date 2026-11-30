use super::*;

#[test]
fn act_slices_and_development_use_complete_stories_at_three_turn_boundaries() {
    for act in [NurseryAct::EarlyGame, NurseryAct::MainGame] {
        let trees = build_act_eval_suite(act, 12, 0x1234, None);
        assert_eq!(trees.len(), 4);
        let small = build_act_eval_suite(act, 5, 0x1234, None);
        assert_eq!(small, trees[..1]);
        assert!(build_act_eval_suite(act, 2, 0x1234, None).is_empty());
        for tree in trees {
            assert_eq!(tree.act, act);
            assert_eq!(tree.nodes.len(), 3);
            assert_eq!(tree.lineage_to(2).unwrap().len(), 3);
        }
    }
}
