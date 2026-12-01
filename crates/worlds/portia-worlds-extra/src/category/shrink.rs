//! Two-phase shrinker for Category I & II worlds and `Hamming-1` `TwinPair`s:
//! - **Phase A (`Container` pruning):** Removes distractors, redundant premises, context padding,
//!   few-shot exemplars, and non-essential contract clauses while preserving semantic validity,
//!   exact `Certificate` kind, `TwinMorphism` invariants, tape synchronization, and the failing
//!   predicate.
//! - **Phase B (`Leaf` binary search):** Shrinks operand magnitudes, entity/clause/query indices,
//!   and surface permutation choices monotonically toward `ChoiceDomain::shrink_floor()` on
//!   synchronized `ChoiceTape`s, consuming evaluation budget and counting reductions strictly when
//!   a candidate actually differs from the current state.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::discourse::generate::generate_discourse_twin_from_tapes;
use super::discourse::{generate_discourse_world, OutputContract};
use super::morphism::{
    compute_held_constant_digest, DiscourseTwinKind, ReductionTwinKind, TwinMorphism, TwinPair,
};
use super::reduction::generate::generate_reduction_twin_from_tapes;
use super::reduction::{generate_reduction_world, solve_reduction_certificate, Certificate};
use super::tape::{CategoryDomainKind, ChoiceDomain, ChoiceRecord, ChoiceTape, ShrinkStage};
use super::world::{CategoryWorldSpec, RenderedPrompt, RenderedTwinPrompts, WorldRenderer};

const WORLD_RENDER_SUBTAPE_SALT: u64 = 0x4E4D_0001;
const TWIN_LEFT_RENDER_SUBTAPE_SALT: u64 = 0x7714_0001;
const TWIN_RIGHT_RENDER_SUBTAPE_SALT: u64 = 0x7714_0002;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShrinkBudget {
    pub max_evaluations: usize,
}

impl Default for ShrinkBudget {
    fn default() -> Self {
        Self {
            max_evaluations: 256,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShrinkReport<T> {
    pub minimized: T,
    pub evaluations_used: usize,
    pub phase_a_reductions: usize,
    pub phase_b_reductions: usize,
    pub budget_exhausted: bool,
    pub locally_minimal_1step: bool,
}

fn leaf_priority_tier(rec: &ChoiceRecord) -> (u8, u32) {
    match rec.domain_bound {
        ChoiceDomain::InclusiveRange { .. } => (0, rec.occurrence),
        ChoiceDomain::Index { .. } | ChoiceDomain::Bool => {
            if rec.node_path.ends_with("/entity_perm") {
                (3, rec.occurrence)
            } else {
                (1, rec.occurrence)
            }
        }
        ChoiceDomain::PermutationSlot { .. } => {
            if rec.node_path.ends_with("/entity_perm") {
                if rec.occurrence < 6 {
                    (2, rec.occurrence)
                } else {
                    (3, rec.occurrence)
                }
            } else {
                (2, rec.occurrence)
            }
        }
    }
}

/// Two-phase shrinker for a single `(CategoryWorldSpec, ChoiceTape)` against an arbitrary
/// deterministic failure predicate `fails(&CategoryWorldSpec, &RenderedPrompt) -> bool`.
pub fn shrink_category_world(
    initial_world: CategoryWorldSpec,
    initial_tape: ChoiceTape,
    renderer: &dyn WorldRenderer,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&CategoryWorldSpec, &RenderedPrompt) -> bool,
) -> ShrinkReport<(CategoryWorldSpec, ChoiceTape)> {
    if initial_tape.forced_overrides.contains_key("quant/domain") {
        return super::reduction::quantitative::shrink_world(initial_world, initial_tape, budget, fails);
    }
    let mut cur_world = initial_world;
    let mut cur_tape = initial_tape;
    let mut evals = 0usize;
    let mut phase_a = 0usize;
    let mut phase_b = 0usize;

    // Phase A: Shrink `Container` choices on the tape toward `shrink_floor`.
    let container_keys: Vec<(String, u32)> = cur_tape
        .records
        .iter()
        .filter(|r| r.stage == ShrinkStage::Container)
        .map(|r| (r.node_path.clone(), r.occurrence))
        .collect();

    for (node_path, occurrence) in container_keys {
        if evals >= budget.max_evaluations {
            break;
        }
        shrink_single_world_coord(
            &node_path,
            occurrence,
            &mut cur_world,
            &mut cur_tape,
            renderer,
            budget.max_evaluations,
            &mut evals,
            &mut phase_a,
            &mut fails,
        );
    }

    // Phase B: Shrink `Leaf` choices (prioritizing numeric magnitudes & active indices) toward `shrink_floor`.
    let mut leaf_records: Vec<ChoiceRecord> = cur_tape
        .records
        .iter()
        .filter(|r| r.stage == ShrinkStage::Leaf)
        .cloned()
        .collect();
    leaf_records.sort_by_key(leaf_priority_tier);

    for rec in leaf_records {
        if evals >= budget.max_evaluations {
            break;
        }
        shrink_single_world_coord(
            &rec.node_path,
            rec.occurrence,
            &mut cur_world,
            &mut cur_tape,
            renderer,
            budget.max_evaluations,
            &mut evals,
            &mut phase_b,
            &mut fails,
        );
    }

    let budget_exhausted = evals >= budget.max_evaluations;
    ShrinkReport {
        minimized: (cur_world, cur_tape),
        evaluations_used: evals,
        phase_a_reductions: phase_a,
        phase_b_reductions: phase_b,
        budget_exhausted,
        locally_minimal_1step: !budget_exhausted,
    }
}

#[allow(clippy::too_many_arguments)]
fn shrink_single_world_coord(
    node_path: &str,
    occurrence: u32,
    cur_world: &mut CategoryWorldSpec,
    cur_tape: &mut ChoiceTape,
    renderer: &dyn WorldRenderer,
    max_evaluations: usize,
    evals: &mut usize,
    reductions: &mut usize,
    fails: &mut impl FnMut(&CategoryWorldSpec, &RenderedPrompt) -> bool,
) {
    let Some(live_rec) = cur_tape
        .records
        .iter()
        .find(|r| r.node_path == node_path && r.occurrence == occurrence)
        .cloned()
    else {
        return;
    };
    let floor = live_rec.domain_bound.shrink_floor();
    let cur_val = live_rec.chosen_value;
    if cur_val <= floor || *evals >= max_evaluations {
        return;
    }
    let key = live_rec.override_key();

    // Fast-path probe at `floor`: skips dead/unused tape slots in 0 evaluations and jumps straight
    // to minimal value in 1 evaluation when valid.
    {
        let mut overrides = cur_tape.forced_overrides.clone();
        overrides.insert(key.clone(), floor);
        let mut cand_tape = ChoiceTape::with_overrides(cur_tape.root_id.clone(), overrides);
        let cand_world = rebuild_world_from_tape(&mut cand_tape);
        if &cand_world == cur_world {
            return;
        }
        if same_world_certificate_kind(cur_world, &cand_world) {
            let mut r_tape = cand_tape.sub_tape(WORLD_RENDER_SUBTAPE_SALT);
            let prompt = renderer.render_world(&cand_world, &mut r_tape);
            *evals += 1;
            if fails(&cand_world, &prompt) {
                *cur_world = cand_world;
                *cur_tape = cand_tape;
                *reductions += 1;
                return;
            }
        }
    }

    let mut lo = floor.saturating_add(1);
    let mut hi = cur_val;
    while lo < hi && *evals < max_evaluations {
        let mid = lo + (hi - lo) / 2;
        let mut overrides = cur_tape.forced_overrides.clone();
        overrides.insert(key.clone(), mid);
        let mut cand_tape = ChoiceTape::with_overrides(cur_tape.root_id.clone(), overrides);
        let cand_world = rebuild_world_from_tape(&mut cand_tape);
        if &cand_world == cur_world {
            hi = mid;
            continue;
        }
        if same_world_certificate_kind(cur_world, &cand_world) {
            let mut r_tape = cand_tape.sub_tape(WORLD_RENDER_SUBTAPE_SALT);
            let prompt = renderer.render_world(&cand_world, &mut r_tape);
            *evals += 1;
            if fails(&cand_world, &prompt) {
                *cur_world = cand_world;
                *cur_tape = cand_tape;
                hi = mid;
                *reductions += 1;
                continue;
            }
        }
        lo = mid + 1;
    }
}

/// Two-phase shrinker for a `TwinPair`:
/// - Phase A prunes distractors, redundant premises, few-shot exemplars, context padding, and
///   non-essential contract clauses across both arms on synchronized `ChoiceTape`s while
///   verifying certificate preservation and `ScopeFlip` shared-span equality;
/// - Phase B binary-searches leaf numeric magnitudes, entity/clause/query indices, and surface
///   permutations toward `shrink_floor()`, keeping `left_tape` and `right_tape` synchronized with
///   `left` and `right` and counting reductions strictly when the candidate differs from `cur`.
pub fn shrink_category_twin(
    initial: TwinPair,
    renderer: &dyn WorldRenderer,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&TwinPair, &RenderedTwinPrompts) -> bool,
) -> ShrinkReport<TwinPair> {
    if matches!(initial.morphism, TwinMorphism::Reduction(ReductionTwinKind::Quantitative { .. })) {
        return super::reduction::quantitative::shrink_pair(initial, budget, fails);
    }
    let mut cur = initial;
    let mut evals = 0usize;
    let mut phase_a = 0usize;
    let mut phase_b = 0usize;

    let protect_shots = cand_is_skin_or_shot(&cur.morphism);

    // Phase A0: Fast-path bulk strip of all `Container` choices to `shrink_floor()` on synced tapes.
    if evals < budget.max_evaluations {
        let mut left_ov = cur.left_tape.forced_overrides.clone();
        let mut right_ov = cur.right_tape.forced_overrides.clone();
        for rec in &cur.left_tape.records {
            if rec.stage == ShrinkStage::Container
                && !(protect_shots && rec.node_path == "world/container/shots")
            {
                let floor = rec.domain_bound.shrink_floor();
                left_ov.insert(rec.override_key(), floor);
                right_ov.insert(rec.override_key(), floor);
            }
        }
        for rec in &cur.right_tape.records {
            if rec.stage == ShrinkStage::Container
                && !(protect_shots && rec.node_path == "world/container/shots")
            {
                right_ov.insert(rec.override_key(), rec.domain_bound.shrink_floor());
            }
        }
        let bulk_cand = rebuild_twin_from_overrides(
            &cur.root_id,
            left_ov,
            right_ov,
            cur.action_assignment_reversed,
        );
        if (bulk_cand.left != cur.left || bulk_cand.right != cur.right)
            && twin_invariants_hold(&cur, &bulk_cand, renderer)
        {
            let mut lt = bulk_cand.left_tape.sub_tape(TWIN_LEFT_RENDER_SUBTAPE_SALT);
            let mut rt = bulk_cand
                .right_tape
                .sub_tape(TWIN_RIGHT_RENDER_SUBTAPE_SALT);
            let prompts = renderer.render_twin(&bulk_cand, &mut lt, &mut rt);
            evals += 1;
            if fails(&bulk_cand, &prompts) {
                cur = bulk_cand;
                phase_a += 1;
            }
        }
    }

    // Phase A1: Per-coordinate binary search over `Container` choices on synced tapes.
    let container_coords = collect_twin_stage_coords(&cur, ShrinkStage::Container, protect_shots);
    for (node_path, occurrence) in container_coords {
        if evals >= budget.max_evaluations {
            break;
        }
        shrink_twin_coord(
            &node_path,
            occurrence,
            &mut cur,
            renderer,
            budget.max_evaluations,
            &mut evals,
            &mut phase_a,
            &mut fails,
        );
    }

    // Phase A2: Fallback single-element drops only when caller supplied out-of-tape AST mutations
    // that resisted full tape synchronization in Phase A0.
    if cur.replay_from_tapes() != cur {
        loop {
            if evals >= budget.max_evaluations {
                break;
            }
            let mut improved = false;
            for step_cand in single_element_container_drops(&cur) {
                if evals >= budget.max_evaluations {
                    break;
                }
                if step_cand.left == cur.left && step_cand.right == cur.right {
                    continue;
                }
                if !twin_invariants_hold(&cur, &step_cand, renderer) {
                    continue;
                }
                let mut lt = step_cand.left_tape.sub_tape(TWIN_LEFT_RENDER_SUBTAPE_SALT);
                let mut rt = step_cand
                    .right_tape
                    .sub_tape(TWIN_RIGHT_RENDER_SUBTAPE_SALT);
                let prompts = renderer.render_twin(&step_cand, &mut lt, &mut rt);
                evals += 1;
                if fails(&step_cand, &prompts) {
                    cur = step_cand;
                    phase_a += 1;
                    improved = true;
                    break;
                }
            }
            if !improved {
                break;
            }
        }
    }

    // Phase B: Genuine leaf binary search over numeric magnitudes, entity/clause/query indices,
    // and surface permutations on synchronized `(left_tape, right_tape)`.
    let leaf_coords = collect_twin_stage_coords(&cur, ShrinkStage::Leaf, false);
    for (node_path, occurrence) in leaf_coords {
        if evals >= budget.max_evaluations {
            break;
        }
        shrink_twin_coord(
            &node_path,
            occurrence,
            &mut cur,
            renderer,
            budget.max_evaluations,
            &mut evals,
            &mut phase_b,
            &mut fails,
        );
    }

    let budget_exhausted = evals >= budget.max_evaluations;
    ShrinkReport {
        minimized: cur,
        evaluations_used: evals,
        phase_a_reductions: phase_a,
        phase_b_reductions: phase_b,
        budget_exhausted,
        locally_minimal_1step: !budget_exhausted,
    }
}

fn collect_twin_stage_coords(
    cur: &TwinPair,
    stage: ShrinkStage,
    protect_shots: bool,
) -> Vec<(String, u32)> {
    let mut seen = BTreeSet::new();
    let mut recs = Vec::new();
    for rec in cur
        .left_tape
        .records
        .iter()
        .chain(cur.right_tape.records.iter())
    {
        if rec.stage != stage {
            continue;
        }
        if protect_shots && rec.node_path == "world/container/shots" {
            continue;
        }
        if seen.insert((rec.node_path.clone(), rec.occurrence)) {
            recs.push(rec.clone());
        }
    }
    if stage == ShrinkStage::Leaf {
        recs.sort_by_key(leaf_priority_tier);
    }
    recs.into_iter()
        .map(|r| (r.node_path, r.occurrence))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn shrink_twin_coord(
    node_path: &str,
    occurrence: u32,
    cur: &mut TwinPair,
    renderer: &dyn WorldRenderer,
    max_evaluations: usize,
    evals: &mut usize,
    reductions: &mut usize,
    fails: &mut impl FnMut(&TwinPair, &RenderedTwinPrompts) -> bool,
) {
    let left_rec = cur
        .left_tape
        .records
        .iter()
        .find(|r| r.node_path == node_path && r.occurrence == occurrence)
        .cloned();
    let right_rec = cur
        .right_tape
        .records
        .iter()
        .find(|r| r.node_path == node_path && r.occurrence == occurrence)
        .cloned();

    let Some(primary_rec) = left_rec.as_ref().or(right_rec.as_ref()).cloned() else {
        return;
    };
    let floor = primary_rec.domain_bound.shrink_floor();
    let cur_val = primary_rec.chosen_value;
    if cur_val <= floor || *evals >= max_evaluations {
        return;
    }

    let key = primary_rec.override_key();
    let in_left = left_rec.is_some();
    let in_right = right_rec.is_some();

    let build_cand = |base: &TwinPair, target_val: i64| -> TwinPair {
        let mut left_ov = base.left_tape.forced_overrides.clone();
        let mut right_ov = base.right_tape.forced_overrides.clone();
        if in_left {
            left_ov.insert(key.clone(), target_val);
            if in_right || !base.right_tape.forced_overrides.contains_key(&key) {
                right_ov.insert(key.clone(), target_val);
            }
        } else if in_right {
            right_ov.insert(key.clone(), target_val);
        }
        rebuild_twin_from_overrides(
            &base.root_id,
            left_ov,
            right_ov,
            base.action_assignment_reversed,
        )
    };

    // Fast-path probe at `floor`: 0 evaluations consumed on dead/unused slots!
    {
        let cand = build_cand(cur, floor);
        if cand.left == cur.left && cand.right == cur.right {
            return;
        }
        if twin_invariants_hold(cur, &cand, renderer) {
            let mut lt = cand.left_tape.sub_tape(TWIN_LEFT_RENDER_SUBTAPE_SALT);
            let mut rt = cand.right_tape.sub_tape(TWIN_RIGHT_RENDER_SUBTAPE_SALT);
            let prompts = renderer.render_twin(&cand, &mut lt, &mut rt);
            *evals += 1;
            if fails(&cand, &prompts) {
                *cur = cand;
                *reductions += 1;
                return;
            }
        }
    }

    let mut lo = floor.saturating_add(1);
    let mut hi = cur_val;
    while lo < hi && *evals < max_evaluations {
        let mid = lo + (hi - lo) / 2;
        let cand = build_cand(cur, mid);
        if cand.left == cur.left && cand.right == cur.right {
            hi = mid;
            continue;
        }
        if twin_invariants_hold(cur, &cand, renderer) {
            let mut lt = cand.left_tape.sub_tape(TWIN_LEFT_RENDER_SUBTAPE_SALT);
            let mut rt = cand.right_tape.sub_tape(TWIN_RIGHT_RENDER_SUBTAPE_SALT);
            let prompts = renderer.render_twin(&cand, &mut lt, &mut rt);
            *evals += 1;
            if fails(&cand, &prompts) {
                *cur = cand;
                hi = mid;
                *reductions += 1;
                continue;
            }
        }
        lo = mid + 1;
    }
}

fn rebuild_twin_from_overrides(
    root_id: &super::tape::LatentRootId,
    left_overrides: BTreeMap<String, i64>,
    right_overrides: BTreeMap<String, i64>,
    reversed: bool,
) -> TwinPair {
    let lt = ChoiceTape::with_overrides(root_id.clone(), left_overrides);
    let base = match root_id.domain {
        CategoryDomainKind::Discourse => {
            generate_discourse_twin_from_tapes(lt, Some(&right_overrides))
        }
        CategoryDomainKind::Reduction => {
            generate_reduction_twin_from_tapes(lt, Some(&right_overrides))
        }
    };
    if reversed {
        base.reverse_action_assignment()
    } else {
        base
    }
}

fn rebuild_world_from_tape(tape: &mut ChoiceTape) -> CategoryWorldSpec {
    match tape.root_id.domain {
        CategoryDomainKind::Discourse => {
            CategoryWorldSpec::Discourse(Box::new(generate_discourse_world(tape)))
        }
        CategoryDomainKind::Reduction => {
            CategoryWorldSpec::Reduction(Box::new(generate_reduction_world(tape)))
        }
    }
}

fn same_world_certificate_kind(orig: &CategoryWorldSpec, cand: &CategoryWorldSpec) -> bool {
    match (orig, cand) {
        (CategoryWorldSpec::Discourse(a), CategoryWorldSpec::Discourse(b)) => {
            a.expected_route == b.expected_route
                && a.output_contract.is_conflicting() == b.output_contract.is_conflicting()
        }
        (CategoryWorldSpec::Reduction(a), CategoryWorldSpec::Reduction(b)) => {
            a.algebra == b.algebra
                && a.expected_route == b.expected_route
                && same_certificate_variant(&a.certificate, &b.certificate)
                && b.premise_dag.verify_structure().is_ok()
        }
        _ => false,
    }
}

fn same_certificate_variant(a: &Certificate, b: &Certificate) -> bool {
    match (a, b) {
        (Certificate::Unique { .. }, Certificate::Unique { .. })
        | (Certificate::Inconsistent { .. }, Certificate::Inconsistent { .. })
        | (Certificate::OpenRoute { .. }, Certificate::OpenRoute { .. }) => true,
        (
            Certificate::Underdetermined {
                model_a: ma1,
                model_b: mb1,
            },
            Certificate::Underdetermined {
                model_a: ma2,
                model_b: mb2,
            },
        ) => {
            ma1.projected_answer != mb1.projected_answer
                && ma2.projected_answer != mb2.projected_answer
        }
        _ => false,
    }
}

fn twin_invariants_hold(orig: &TwinPair, cand: &TwinPair, renderer: &dyn WorldRenderer) -> bool {
    if cand.root_id != orig.root_id
        || cand.action_assignment_reversed != orig.action_assignment_reversed
    {
        return false;
    }
    if !same_world_certificate_kind(&orig.left, &cand.left)
        || !same_world_certificate_kind(&orig.right, &cand.right)
    {
        return false;
    }
    if let (CategoryWorldSpec::Reduction(rl), CategoryWorldSpec::Reduction(rr)) =
        (&cand.left, &cand.right)
    {
        let check_l =
            solve_reduction_certificate(rl.algebra, &rl.entities, &rl.premise_dag, &rl.options);
        let check_r =
            solve_reduction_certificate(rr.algebra, &rr.entities, &rr.premise_dag, &rr.options);
        if !same_certificate_variant(&rl.certificate, &check_l)
            || !same_certificate_variant(&rr.certificate, &check_r)
        {
            return false;
        }
    }
    if let TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { .. }) = &cand.morphism {
        let mut lt = cand.left_tape.sub_tape(TWIN_LEFT_RENDER_SUBTAPE_SALT);
        let mut rt = cand.right_tape.sub_tape(TWIN_RIGHT_RENDER_SUBTAPE_SALT);
        let rendered = renderer.render_twin(cand, &mut lt, &mut rt);
        if rendered.left.focal_substring().is_none()
            || rendered.left.focal_substring() != rendered.right.focal_substring()
        {
            return false;
        }
    }
    true
}

fn cand_is_skin_or_shot(m: &TwinMorphism) -> bool {
    matches!(
        m,
        TwinMorphism::Reduction(ReductionTwinKind::SkinOrShotFlip { .. })
    )
}

fn single_element_container_drops(cur: &TwinPair) -> Vec<TwinPair> {
    let mut cands = Vec::new();
    match (&cur.left, &cur.right) {
        (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r)) => {
            if !l.frame.context_padding_facts.is_empty()
                && l.frame.context_padding_facts.len() == r.frame.context_padding_facts.len()
            {
                for idx in 0..l.frame.context_padding_facts.len() {
                    let mut next = cur.clone();
                    if let (CategoryWorldSpec::Discourse(nl), CategoryWorldSpec::Discourse(nr)) =
                        (&mut next.left, &mut next.right)
                    {
                        nl.frame.context_padding_facts.remove(idx);
                        nr.frame.context_padding_facts.remove(idx);
                        let rem = nl.frame.context_padding_facts.len() as i64;
                        next.left_tape
                            .forced_overrides
                            .insert("world/container/padding_facts".to_owned(), rem);
                        next.right_tape
                            .forced_overrides
                            .insert("world/container/padding_facts".to_owned(), rem);
                        if nl.frame.context_padding_facts.is_empty() {
                            nl.frame.length_band = super::discourse::PromptLengthBand::Terse;
                            nr.frame.length_band = super::discourse::PromptLengthBand::Terse;
                        }
                    }
                    next.held_constant_digest =
                        compute_held_constant_digest(&next.left, &next.right, &next.morphism);
                    cands.push(next);
                }
            }
            for clause in l.output_contract.clauses.iter().filter(|c| !c.essential) {
                let cid = clause.clause_id;
                let mut next = cur.clone();
                if let (CategoryWorldSpec::Discourse(nl), CategoryWorldSpec::Discourse(nr)) =
                    (&mut next.left, &mut next.right)
                {
                    let mut lc = nl.output_contract.clauses.clone();
                    lc.retain(|c| c.clause_id != cid);
                    nl.output_contract =
                        OutputContract::from_clauses(nl.output_contract.normalization, lc);

                    let mut rc = nr.output_contract.clauses.clone();
                    rc.retain(|c| c.clause_id != cid);
                    nr.output_contract =
                        OutputContract::from_clauses(nr.output_contract.normalization, rc);

                    let non_ess = nl
                        .output_contract
                        .clauses
                        .iter()
                        .filter(|c| !c.essential)
                        .count() as i64;
                    next.left_tape
                        .forced_overrides
                        .insert("world/container/contract_clauses".to_owned(), non_ess);
                    next.right_tape
                        .forced_overrides
                        .insert("world/container/contract_clauses".to_owned(), non_ess);
                }
                next.held_constant_digest =
                    compute_held_constant_digest(&next.left, &next.right, &next.morphism);
                cands.push(next);
            }
        }
        (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r))
            if !l.premise_dag.distractors.is_empty()
                && l.premise_dag.distractors.len() == r.premise_dag.distractors.len() =>
        {
            for idx in 0..l.premise_dag.distractors.len() {
                let mut next = cur.clone();
                if let (CategoryWorldSpec::Reduction(nl), CategoryWorldSpec::Reduction(nr)) =
                    (&mut next.left, &mut next.right)
                {
                    nl.premise_dag.distractors.remove(idx);
                    nr.premise_dag.distractors.remove(idx);
                    let rem = nl.premise_dag.distractors.len() as i64;
                    next.left_tape
                        .forced_overrides
                        .insert("world/container/distractors".to_owned(), rem);
                    next.right_tape
                        .forced_overrides
                        .insert("world/container/distractors".to_owned(), rem);
                }
                next.held_constant_digest =
                    compute_held_constant_digest(&next.left, &next.right, &next.morphism);
                cands.push(next);
            }
        }
        _ => {}
    }
    cands
}
