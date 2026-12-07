//! Fixed-anchor shrinkers shared by property tests and recorded SQL failure replay.
use super::{operational::try_tree_with_training_language, ScenarioBranchNode, ScenarioBranchTree};
use crate::procedural_sql::{
    CausalWorldState, EntityNameStyle, OperationalDisturbances, ProceduralSqlWorld,
    ShrinkCoordinate, SqlPromptLexemeScanner,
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
    can_shrink_entity_names: bool,
    shrank_entity_names: bool,
    rows: BinarySearch,
}

impl CausalStateValueTree {
    pub fn new(state: CausalWorldState, policy: RowShrinkPolicy) -> Self {
        let can_shrink_entity_names =
            state.projection.uses_entity_names() && state.entity_names.is_realistic();
        Self::with_removable(state, policy, state.disturbances, can_shrink_entity_names)
    }

    fn with_removable(
        state: CausalWorldState,
        policy: RowShrinkPolicy,
        removable: OperationalDisturbances,
        can_shrink_entity_names: bool,
    ) -> Self {
        Self {
            removable,
            can_shrink_entity_names,
            shrank_entity_names: false,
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
        if self.can_shrink_entity_names && !self.shrank_entity_names {
            self.shrank_entity_names = true;
            if self.state.entity_names.is_realistic() {
                self.previous = Some(self.state);
                self.state.entity_names = EntityNameStyle::AnodyneFixture;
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
    unrebindable_surfaces: BTreeSet<usize>,
    shift_handoff: bool,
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
        let mut unrebindable_surfaces = BTreeSet::new();
        let mut shift_handoff = false;
        for displayed in &tree.nodes {
            let id = displayed.node_id();
            let canonical = original.as_ref().and_then(|t| t.nodes.get(id));
            let differs_from_canonical = canonical.is_none_or(|n| {
                n.user_prompt != displayed.user_prompt
                    || n.canonical_spec != displayed.canonical_spec
                    || n.reference_steps != displayed.reference_steps
                    || n.session != displayed.session
            });
            if differs_from_canonical || displayed.public_commission_source.is_some() {
                retained_surfaces.insert(id);
            }
            let shifted_overlay = canonical.and_then(|n| {
                use crate::procedural_sql::prompts::{
                    apply_operational_node_overlay, OperationalPromptFlavor,
                };
                let mut shifted = n.clone();
                apply_operational_node_overlay(
                    &tree.world,
                    &mut shifted,
                    tree.channel,
                    displayed.language(),
                    OperationalPromptFlavor::ShiftHandoff,
                )
                .ok()?;
                Some(shifted)
            });
            match &displayed.public_commission_source {
                Some(src) => {
                    if displayed.canonical_spec.as_ref() != Some(&displayed.user_prompt)
                        || canonical.is_none_or(|n| n.reference_steps != displayed.reference_steps)
                    {
                        unrebindable_surfaces.insert(id);
                    } else if canonical.is_some_and(|n| {
                        n.user_prompt == src.prompt && n.canonical_spec == src.task_spec
                    }) {
                    } else if shifted_overlay.as_ref().is_some_and(|s| {
                        s.user_prompt == src.prompt && s.canonical_spec == src.task_spec
                    }) {
                        shift_handoff = true;
                    } else {
                        unrebindable_surfaces.insert(id);
                    }
                }
                None if differs_from_canonical => {
                    if shifted_overlay.as_ref().is_some_and(|s| {
                        s.user_prompt == displayed.user_prompt
                            && s.canonical_spec == displayed.canonical_spec
                            && s.reference_steps == displayed.reference_steps
                    }) {
                        shift_handoff = true;
                    } else {
                        unrebindable_surfaces.insert(id);
                    }
                }
                None => {}
            }
        }
        for &id in &retained_surfaces {
            let displayed = &tree.nodes[id];
            validate_surfaces(displayed, &tree.world)?;
        }
        Ok(Self::new(
            tree.clone(),
            retained_surfaces,
            unrebindable_surfaces,
            shift_handoff,
            policy,
        ))
    }

    pub(crate) fn sampled(tree: ScenarioBranchTree) -> Self {
        Self::new(
            tree,
            BTreeSet::new(),
            BTreeSet::new(),
            false,
            RowShrinkPolicy::PreserveRows,
        )
    }

    fn new(
        tree: ScenarioBranchTree,
        retained_surfaces: BTreeSet<usize>,
        unrebindable_surfaces: BTreeSet<usize>,
        shift_handoff: bool,
        row_policy: RowShrinkPolicy,
    ) -> Self {
        let state = *tree.world.causal_state();
        let removable = state.disturbances.for_projection(state.projection);
        let can_shrink_entity_names = state.projection.uses_entity_names()
            && tree.world.operational().uses_business_names()
            && state.entity_names.is_realistic();
        Self {
            inner: CausalStateValueTree::with_removable(
                state,
                row_policy,
                removable,
                can_shrink_entity_names,
            ),
            current: tree.clone(),
            anchor: tree,
            retained_surfaces,
            unrebindable_surfaces,
            shift_handoff,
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
        if self.inner.can_shrink_entity_names && state.entity_names.is_realistic() {
            steps.push((
                ShrinkCoordinate::EntityNames,
                CausalWorldState {
                    entity_names: EntityNameStyle::AnodyneFixture,
                    ..state
                },
            ));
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
            || (state.entity_names != root.entity_names
                && (!self.inner.can_shrink_entity_names
                    || state.entity_names != EntityNameStyle::AnodyneFixture))
            || OperationalDisturbances::ALL_AXES.into_iter().any(|axis| {
                state.disturbances.get_axis(axis) != root.disturbances.get_axis(axis)
                    && !self.inner.removable.get_axis(axis)
            })
        {
            return None;
        }
        if state.entity_names != root.entity_names && !self.unrebindable_surfaces.is_empty() {
            return None;
        }
        if state.entity_names != root.entity_names
            && (state.disturbances != root.disturbances
                || state.operational_rows != root.operational_rows)
        {
            self.try_materialize_state(CausalWorldState {
                entity_names: root.entity_names,
                ..state
            })?;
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
        if state.entity_names != root.entity_names {
            for displayed in &source.nodes {
                let id = displayed.node_id();
                let node = &mut tree.nodes[id];
                if node.channel() != displayed.channel()
                    || node.session.access_mode != displayed.session.access_mode
                    || node.session.actor.schema_visibility
                        != displayed.session.actor.schema_visibility
                    || node.language() != displayed.language()
                    || node.scenario.observation_fork.map(|f| f.family)
                        != displayed.scenario.observation_fork.map(|f| f.family)
                    || std::mem::discriminant(&node.oracle)
                        != std::mem::discriminant(&displayed.oracle)
                {
                    return None;
                }
                if self.shift_handoff {
                    use crate::procedural_sql::prompts::{
                        apply_operational_node_overlay, OperationalPromptFlavor,
                    };
                    apply_operational_node_overlay(
                        &tree.world,
                        node,
                        source.channel,
                        displayed.language(),
                        OperationalPromptFlavor::ShiftHandoff,
                    )
                    .ok()?;
                }
                node.session.actor.clone_from(&displayed.session.actor);
                node.english_opening = displayed.english_opening;
                node.subagent_brief_style = displayed.subagent_brief_style;
                node.opening_hint = displayed.opening_hint;
                node.diagnostic_style = displayed.diagnostic_style;
                node.turn_hazards.clone_from(&displayed.turn_hazards);
                node.floor_relics.clone_from(&displayed.floor_relics);
                if let Some(src) = &displayed.public_commission_source {
                    let rebound_prompt = node.user_prompt.clone();
                    let rebound_task_spec = node.canonical_spec.take();
                    let variants =
                        crate::procedural_sql::prompts::operational_commission_variants(
                            &tree.world,
                            node,
                            src.address_form,
                        )
                        .ok()?;
                    if variants.len() != src.available_bodies {
                        return None;
                    }
                    let chosen = variants.get(src.canonical_body)?;
                    node.public_commission_source = Some(super::PublicCommissionSource {
                        prompt: rebound_prompt,
                        task_spec: rebound_task_spec,
                        treatment: src.treatment,
                        address_form: src.address_form,
                        available_bodies: variants.len(),
                        canonical_body: src.canonical_body,
                    });
                    node.user_prompt.clone_from(chosen);
                    node.canonical_spec = Some(chosen.clone());
                }
                validate_surfaces(node, &tree.world).ok()?;
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &node.prompt_contract,
                    &node.user_prompt,
                )
                .ok()?;
            }
            tree.validate_topology().ok()?;
            return Some(tree);
        }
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
    let language = (world.partition() == crate::procedural_sql::WorldPartition::CalibrationTrain)
        .then(|| source.nodes.first().map(|n| n.language()))
        .flatten()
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
