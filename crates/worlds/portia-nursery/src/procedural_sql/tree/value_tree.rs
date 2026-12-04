//! Fixed-anchor shrinkers shared by property tests and recorded SQL failure replay.
use super::{operational::try_tree_with_training_language, ScenarioBranchNode, ScenarioBranchTree};
use crate::procedural_sql::{
    CausalWorldState, OperationalDisturbances, ProceduralSqlWorld, ShrinkCoordinate,
};
use proptest::{num::u16::BinarySearch, strategy::ValueTree};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowShrinkPolicy {
    #[default]
    PreserveRows,
    BinarySearchToFloor {
        floor: NonZeroU16,
    },
}

impl RowShrinkPolicy {
    fn floor(self, initial: NonZeroU16) -> NonZeroU16 {
        match self {
            Self::PreserveRows => initial,
            Self::BinarySearchToFloor { floor } => floor.min(initial),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CausalStateValueTree {
    state: CausalWorldState,
    previous: Option<CausalWorldState>,
    axis: usize,
    removable: OperationalDisturbances,
    rows: BinarySearch,
}

impl CausalStateValueTree {
    pub fn new(state: CausalWorldState, policy: RowShrinkPolicy) -> Self {
        Self::with_removable(state, policy, state.disturbances)
    }

    fn with_removable(
        state: CausalWorldState,
        policy: RowShrinkPolicy,
        removable: OperationalDisturbances,
    ) -> Self {
        Self {
            removable,
            state,
            previous: None,
            axis: 0,
            rows: BinarySearch::new_above(
                policy.floor(state.operational_rows).get(),
                state.operational_rows.get(),
            ),
        }
    }
}

impl ValueTree for CausalStateValueTree {
    type Value = CausalWorldState;
    fn current(&self) -> Self::Value {
        self.state
    }
    fn simplify(&mut self) -> bool {
        self.previous = None;
        while let Some(&axis) = OperationalDisturbances::ALL_AXES.get(self.axis) {
            self.axis += 1;
            if self.removable.get_axis(axis) {
                self.previous = Some(self.state);
                self.state.disturbances = self.state.disturbances.with_axis(axis, false);
                return true;
            }
        }
        // BinarySearch::complicate computes the next probe immediately. Expose the
        // restored failing state first, and offer that probe on the next simplify.
        if self.rows.current() == self.state.operational_rows.get() && !self.rows.simplify() {
            return false;
        }
        self.previous = Some(self.state);
        self.state.operational_rows = NonZeroU16::new(self.rows.current())
            .expect("the native row search is clamped to a positive floor");
        true
    }
    fn complicate(&mut self) -> bool {
        let Some(previous) = self.previous.take() else {
            return false;
        };
        if previous.operational_rows != self.state.operational_rows {
            self.rows.complicate();
        }
        self.state = previous;
        true
    }
}

#[derive(Debug)]
pub struct ScenarioTreeValueTree {
    anchor: ScenarioBranchTree,
    retained_surfaces: BTreeSet<usize>,
    row_policy: RowShrinkPolicy,
    inner: CausalStateValueTree,
    current: ScenarioBranchTree,
    previous: Option<ScenarioBranchTree>,
}

impl ScenarioTreeValueTree {
    pub fn from_tree(
        tree: &ScenarioBranchTree,
        target: Option<usize>,
        policy: RowShrinkPolicy,
    ) -> anyhow::Result<Self> {
        tree.validate_topology()?;
        tree.world.verify_witnesses()?;
        let mut retained_surfaces = BTreeSet::new();
        if let Some(id) = target {
            retained_surfaces.extend(
                tree.lineage_to(id)?
                    .into_iter()
                    .map(ScenarioBranchNode::node_id),
            );
        }
        // Compare the recorded bank to the canonical reconstruction on the *source* world.
        // A rewritten task can replace both prompt fields with the same new wording.
        let original = rebuild(tree, tree.world.clone());
        for displayed in &tree.nodes {
            let canonical = original
                .as_ref()
                .and_then(|t| t.nodes.get(displayed.node_id()));
            if canonical.is_none_or(|n| {
                n.user_prompt != displayed.user_prompt
                    || n.canonical_spec != displayed.canonical_spec
                    || n.reference_steps != displayed.reference_steps
                    || n.session != displayed.session
            }) || displayed.public_commission_source.is_some()
            {
                retained_surfaces.insert(displayed.node_id());
            }
        }
        for &id in &retained_surfaces {
            let displayed = &tree.nodes[id];
            validate_surfaces(displayed, &tree.world)?;
        }
        Ok(Self::new(tree.clone(), retained_surfaces, policy))
    }

    pub(crate) fn sampled(tree: ScenarioBranchTree) -> Self {
        Self::new(tree, BTreeSet::new(), RowShrinkPolicy::PreserveRows)
    }

    fn new(
        tree: ScenarioBranchTree,
        retained_surfaces: BTreeSet<usize>,
        row_policy: RowShrinkPolicy,
    ) -> Self {
        let state = *tree.world.causal_state();
        let removable = state.disturbances.for_projection(state.projection);
        Self {
            inner: CausalStateValueTree::with_removable(state, row_policy, removable),
            current: tree.clone(),
            anchor: tree,
            retained_surfaces,
            row_policy,
            previous: None,
        }
    }

    pub fn current_causal_state(&self) -> CausalWorldState {
        self.inner.current()
    }

    pub fn one_step_simplifications(
        &self,
        state: CausalWorldState,
    ) -> Vec<(ShrinkCoordinate, CausalWorldState)> {
        let mut steps = Vec::new();
        for axis in OperationalDisturbances::ALL_AXES {
            if self.inner.removable.get_axis(axis) && state.disturbances.get_axis(axis) {
                steps.push((
                    axis,
                    CausalWorldState {
                        disturbances: state.disturbances.with_axis(axis, false),
                        ..state
                    },
                ));
            }
        }
        if state.operational_rows
            > self
                .row_policy
                .floor(self.anchor.world.causal_state().operational_rows)
        {
            let from = state.operational_rows.get();
            let to = from - 1;
            steps.push((
                ShrinkCoordinate::OperationalRows { from, to },
                CausalWorldState {
                    operational_rows: NonZeroU16::new(to).expect("adjacent row budget above floor"),
                    ..state
                },
            ));
        }
        steps
    }

    pub fn try_materialize_state(&self, state: CausalWorldState) -> Option<ScenarioBranchTree> {
        let source = &self.anchor;
        let root = *source.world.causal_state();
        if state == root {
            return Some(source.clone());
        }
        if state.projection != root.projection
            || state.operational_rows > root.operational_rows
            || state.operational_rows < self.row_policy.floor(root.operational_rows)
            || OperationalDisturbances::ALL_AXES.into_iter().any(|axis| {
                state.disturbances.get_axis(axis) != root.disturbances.get_axis(axis)
                    && !self.inner.removable.get_axis(axis)
            })
        {
            return None;
        }
        let world = source.world.with_causal_state(state).ok()?;
        world.verify_witnesses().ok()?;
        let tables = world.all_table_names();
        let removed: Vec<_> = source
            .world
            .all_table_names()
            .into_iter()
            .filter(|t| !tables.contains(t))
            .collect();
        let mut tree = rebuild(source, world)?;
        for &id in &self.retained_surfaces {
            let displayed = &source.nodes[id];
            let node = &mut tree.nodes[id];
            if node.channel() != displayed.channel()
                || node.session.access_mode != displayed.session.access_mode
                || node.session.actor.schema_visibility != displayed.session.actor.schema_visibility
                || node.language() != displayed.language()
                || node.scenario.observation_fork.map(|f| f.family)
                    != displayed.scenario.observation_fork.map(|f| f.family)
                || node.prompt_contract != displayed.prompt_contract
                || std::mem::discriminant(&node.oracle) != std::mem::discriminant(&displayed.oracle)
            {
                return None;
            }
            let steps = displayed.project_discovery_after_table_removal(&source.world, &removed);
            if !node.retain_displayed_surfaces(displayed, &steps) {
                return None;
            }
            validate_surfaces(displayed, &tree.world).ok()?;
            node.session.actor.clone_from(&displayed.session.actor);
            node.english_opening = displayed.english_opening;
            node.subagent_brief_style = displayed.subagent_brief_style;
            node.opening_hint = displayed.opening_hint;
            node.diagnostic_style = displayed.diagnostic_style;
            node.turn_hazards.clone_from(&displayed.turn_hazards);
            node.floor_relics.clone_from(&displayed.floor_relics);
            node.ask_reply.clone_from(&displayed.ask_reply);
            node.canonical_spec.clone_from(&displayed.canonical_spec);
            node.public_commission_source
                .clone_from(&displayed.public_commission_source);
        }
        tree.validate_topology().ok()?;
        Some(tree)
    }
}

fn validate_surfaces(node: &ScenarioBranchNode, world: &ProceduralSqlWorld) -> anyhow::Result<()> {
    node.validate_disclosure(world, &node.user_prompt)?;
    if let Some(spec) = &node.canonical_spec {
        node.validate_disclosure(world, spec)?;
    }
    if let Some(source) = &node.public_commission_source {
        node.validate_disclosure(world, &source.prompt)?;
        if let Some(spec) = &source.task_spec {
            node.validate_disclosure(world, spec)?;
        }
    }
    Ok(())
}

fn rebuild(source: &ScenarioBranchTree, world: ProceduralSqlWorld) -> Option<ScenarioBranchTree> {
    let language = source
        .nodes
        .first()
        .map(|n| n.language())
        .filter(|l| *l != Default::default());
    let mut tree = try_tree_with_training_language(
        world,
        source.channel,
        source.source_episode_index(),
        language,
    )
    .ok()?;
    // BranchTreeConfig can prune and densely renumber the full generated topology.
    let mut branches = BTreeMap::new();
    for node in std::mem::take(&mut tree.nodes) {
        let key = (node.parent_node_id(), node.branch_slot());
        if branches.insert(key, node).is_some() {
            return None;
        }
    }
    let mut indices = Vec::with_capacity(source.nodes.len());
    for displayed in &source.nodes {
        let parent = displayed.parent_node_id().map(|p| indices[p]);
        let mut node = branches.remove(&(parent, displayed.branch_slot()))?;
        if node.scenario.beat != displayed.scenario.beat
            || node.scenario.calibration_exercise != displayed.scenario.calibration_exercise
        {
            return None;
        }
        indices.push(node.node_id());
        node.coord = displayed.coord;
        if !node.is_blind_schema() && displayed.is_blind_schema() {
            node = node
                .operational_blind_twin(&tree.world, source.channel)
                .ok()?;
        }
        if node.language() != displayed.language() {
            use crate::procedural_sql::prompts::{
                apply_operational_node_overlay, OperationalPromptFlavor,
            };
            apply_operational_node_overlay(
                &tree.world,
                &mut node,
                source.channel,
                displayed.language(),
                OperationalPromptFlavor::Plain,
            )
            .ok()?;
        }
        tree.nodes.push(node);
    }
    tree.tree_id.clone_from(&source.tree_id);
    tree.episode_index = source.episode_index;
    tree.source_episode_index = source.source_episode_index;
    tree.branch_factor = source.branch_factor;
    tree.max_depth = source.max_depth;
    tree.act = source.act;
    tree.schema_archetype = source.schema_archetype;
    Some(tree)
}

impl ValueTree for ScenarioTreeValueTree {
    type Value = ScenarioBranchTree;
    fn current(&self) -> Self::Value {
        self.current.clone()
    }
    fn simplify(&mut self) -> bool {
        self.previous = None;
        while self.inner.simplify() {
            if let Some(tree) = self.try_materialize_state(self.inner.current()) {
                self.previous = Some(std::mem::replace(&mut self.current, tree));
                return true;
            }
            self.inner.complicate();
        }
        false
    }
    fn complicate(&mut self) -> bool {
        let Some(tree) = self.previous.take() else {
            return false;
        };
        let restored = self.inner.complicate();
        debug_assert!(restored);
        self.current = tree;
        true
    }
}
