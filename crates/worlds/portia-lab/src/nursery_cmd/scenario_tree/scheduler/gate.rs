use super::*;
use crate::nursery_cmd::canary_gate::{
    evaluate_canary_evidence, CanaryGateMode, CanaryGateReceipt, CanaryRoomEvidence,
    CanarySlicePlan, CanaryThresholds,
};

pub(super) fn required_lineage(
    tree: &ScenarioBranchTree,
    plan: &CanarySlicePlan,
) -> Result<BTreeSet<usize>> {
    let mut ids = BTreeSet::new();
    for (_, target) in plan
        .targets
        .keys()
        .filter(|(ep, _)| *ep == tree.episode_index)
    {
        ids.extend(
            tree.lineage_to(*target)?
                .into_iter()
                .map(|node| node.node_id()),
        );
    }
    Ok(ids)
}

/// The deferred queue owns the same parent frontier (including a shared KV snapshot)
/// that would have been immediately dispatched in an ungated run.
pub(super) struct CanaryFrontier<'a> {
    plan: &'a CanarySlicePlan,
    thresholds: CanaryThresholds,
    before_full: bool,
    lineage: BTreeSet<(usize, usize)>,
    deferred: VecDeque<ReadyNode>,
    targets: Vec<CanaryRoomEvidence>,
    pub(super) receipt: Option<CanaryGateReceipt>,
}

impl<'a> CanaryFrontier<'a> {
    pub(super) fn new(
        mode: CanaryGateMode,
        plan: &'a CanarySlicePlan,
        trees: &[ScheduledTreeEntry],
    ) -> Result<Self> {
        let (thresholds, before_full) = match mode {
            CanaryGateMode::GateOnly(thresholds) => (thresholds, false),
            CanaryGateMode::BeforeFullSweep(thresholds) => (thresholds, true),
            CanaryGateMode::Disabled => anyhow::bail!("a canary plan requires an active gate"),
        };
        let mut lineage = BTreeSet::new();
        for (index, entry) in trees.iter().enumerate() {
            lineage.extend(
                required_lineage(&entry.tree, plan)?
                    .into_iter()
                    .map(|id| (index, id)),
            );
        }
        Ok(Self {
            plan,
            thresholds,
            before_full,
            lineage,
            deferred: VecDeque::new(),
            targets: Vec::new(),
            receipt: None,
        })
    }

    pub(super) fn enqueue(&mut self, work: ReadyNode, ready: &mut VecDeque<ReadyNode>) {
        match &self.receipt {
            Some(receipt) if receipt.passed && self.before_full => ready.push_back(work),
            Some(_) => (),
            None if self.lineage.contains(&(work.tree_index, work.node_id)) => {
                ready.push_back(work)
            }
            None if self.before_full => self.deferred.push_back(work),
            None => (),
        }
    }

    pub(super) fn completed(
        &mut self,
        room: &ScenarioNodeReceipt,
        ready: &mut VecDeque<ReadyNode>,
    ) -> bool {
        if self.receipt.is_some()
            || !self
                .plan
                .targets
                .contains_key(&(room.episode_index, room.node_id))
        {
            return false;
        }
        self.targets.push(CanaryRoomEvidence::from(room));
        if self.targets.len() == self.plan.targets.len() {
            let gate = evaluate_canary_evidence(self.plan, &self.targets, self.thresholds);
            let activate = gate.passed && self.before_full;
            if activate {
                ready.append(&mut self.deferred);
            } else {
                self.deferred.clear();
            }
            self.receipt = Some(gate);
            self.targets.clear();
            return activate;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn deferred_rooms_run_once_only_after_six_targets_pass_without_forced_closes() {
        for force_close in [true, false] {
            let config = ProceduralTreeRunConfig {
                act_filter: Some(crate::nursery_cmd::NurseryActFilter::Development),
                self_check: true,
                canary_gate_mode: CanaryGateMode::BeforeFullSweep(Default::default()),
                ..Default::default()
            };
            let ScheduledSweep {
                trees, canary_plan, ..
            } = build_scheduled_trees(&config).unwrap();
            let plan = canary_plan.unwrap();
            let mut gate = CanaryFrontier::new(config.canary_gate_mode, &plan, &trees).unwrap();
            let lineage = gate.lineage.clone();
            let all_rooms: BTreeSet<_> = trees
                .iter()
                .enumerate()
                .flat_map(|(index, tree)| {
                    tree.tree
                        .nodes
                        .iter()
                        .map(move |node| (index, node.node_id()))
                })
                .collect();
            assert!(all_rooms.len() > lineage.len());
            let forced_room = *plan.targets.keys().next().unwrap();
            let mut frontiers: Vec<_> = trees
                .iter()
                .map(|tree| TreeFrontier::new(tree, None))
                .collect();
            let roots = frontiers
                .iter_mut()
                .enumerate()
                .flat_map(|(i, f)| f.roots(i))
                .collect();
            let database = NurseryDatabaseSweep::start(config.dialect).unwrap();
            let dispatches = Arc::new(Mutex::new(Vec::new()));
            let observed = Arc::clone(&dispatches);
            let first_phase = lineage.clone();
            let completed_targets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let completed_at_dispatch = Arc::clone(&completed_targets);
            run_on_lab_runtime(run_ready_trees(
                vec![(0, ()), (1, ()), (2, ())],
                frontiers,
                roots,
                Some(&mut gate),
                || Ok(()),
                move |_, slot, work| {
                    if !first_phase.contains(&(work.tree_index, work.node_id)) {
                        assert_eq!(
                            completed_at_dispatch.load(std::sync::atomic::Ordering::SeqCst),
                            6
                        );
                    }
                    observed
                        .lock()
                        .unwrap()
                        .push((work.tree_index, work.node_id));
                    let entry = &trees[work.tree_index];
                    let node = &entry.tree.nodes[work.node_id];
                    let mut outcome = execute_single_scenario_node(
                        &entry.tree,
                        node,
                        entry.canonical_intents.get(&work.node_id).cloned(),
                        &work.parent,
                        &database,
                        &config,
                        None,
                        slot,
                        None,
                    )?;
                    if force_close && (entry.tree.episode_index, node.node_id()) == forced_room {
                        outcome.receipt.unfinished_thinking_budget_forced = true;
                    }
                    Ok(outcome)
                },
                |_, room, _, _| {
                    if plan
                        .targets
                        .contains_key(&(room.episode_index, room.node_id))
                    {
                        completed_targets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    Ok(())
                },
            ))
            .unwrap();
            let gate = gate.receipt.unwrap();
            assert_eq!((gate.scored_rooms, gate.passed_rooms), (6, 6));
            assert_eq!(gate.forced_close_turns, usize::from(force_close));
            assert_eq!(gate.passed, !force_close);
            let visits = dispatches.lock().unwrap();
            assert_eq!(
                visits[..lineage.len()]
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>(),
                lineage
            );
            let expected = if force_close { lineage } else { all_rooms };
            assert_eq!(visits.len(), expected.len(), "one dispatch per room");
            assert_eq!(visits.iter().copied().collect::<BTreeSet<_>>(), expected);
        }
    }
}
