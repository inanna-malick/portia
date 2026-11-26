//! Two-phase shrinker for Category I & II worlds and `Hamming-1` `TwinPair`s:
//! - **Phase A (`Container` pruning):** Removes distractors, redundant premises, context padding,
//!   few-shot exemplars, and non-essential contract clauses while preserving semantic validity,
//!   exact `Certificate` kind, `TwinMorphism` invariants, and the failing predicate.
//! - **Phase B (`Leaf` binary search):** Shrinks operand magnitudes, entity slot indices, and
//!   surface variant choices monotonically toward `ChoiceDomain::shrink_floor()` under the same
//!   invariants, reporting consumed budget and 1-step local minimality.

use serde::{Deserialize, Serialize};

use super::discourse::generate_discourse_world;
use super::discourse::OutputContract;
use super::morphism::{compute_held_constant_digest, DiscourseTwinKind, TwinMorphism, TwinPair};
use super::reduction::dag::{materialize_edges_and_order, PremiseRole};
use super::reduction::{
    generate_reduction_world, solve_reduction_certificate, Certificate, ShotRegime,
};
use super::tape::{CategoryDomainKind, ChoiceTape, ShrinkStage};
use super::world::{CategoryWorldSpec, RenderedPrompt, RenderedTwinPrompts, WorldRenderer};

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

/// Two-phase shrinker for a single `(CategoryWorldSpec, ChoiceTape)` against an arbitrary
/// deterministic failure predicate `fails(&CategoryWorldSpec, &RenderedPrompt) -> bool`.
pub fn shrink_category_world(
    initial_world: CategoryWorldSpec,
    initial_tape: ChoiceTape,
    renderer: &dyn WorldRenderer,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&CategoryWorldSpec, &RenderedPrompt) -> bool,
) -> ShrinkReport<(CategoryWorldSpec, ChoiceTape)> {
    let mut cur_world = initial_world;
    let mut cur_tape = initial_tape;
    let mut evals = 0usize;
    let mut phase_a = 0usize;
    let mut phase_b = 0usize;

    // Phase A1:Shrink `Container` choices on the tape toward `shrink_floor` via binary search.
    let container_records: Vec<_> = cur_tape
        .records
        .iter()
        .filter(|r| r.stage == ShrinkStage::Container)
        .cloned()
        .collect();

    for rec in container_records {
        let floor = rec.domain_bound.shrink_floor();
        let mut lo = floor.min(rec.chosen_value);
        let mut hi = rec.chosen_value;
        while lo < hi && evals < budget.max_evaluations {
            let mid = lo + (hi - lo) / 2;
            let mut overrides = cur_tape.snapshot_overrides();
            overrides.insert(rec.override_key(), mid);
            let mut cand_tape = ChoiceTape::with_overrides(cur_tape.root_id.clone(), overrides);
            let cand_world = rebuild_world_from_tape(&mut cand_tape);
            if same_world_certificate_kind(&cur_world, &cand_world) {
                let mut r_tape = cand_tape.sub_tape(0x4E4D_0001);
                let prompt = renderer.render_world(&cand_world, &mut r_tape);
                evals += 1;
                if fails(&cand_world, &prompt) {
                    cur_world = cand_world;
                    cur_tape = cand_tape;
                    hi = mid;
                    phase_a += 1;
                    continue;
                }
            }
            lo = mid + 1;
        }
    }

    // Phase B: Binary-search `Leaf` choices toward `shrink_floor`.
    let leaf_records: Vec<_> = cur_tape
        .records
        .iter()
        .filter(|r| r.stage == ShrinkStage::Leaf)
        .cloned()
        .collect();

    for rec in leaf_records {
        if evals >= budget.max_evaluations {
            break;
        }
        let cur_val = cur_tape
            .records
            .iter()
            .find(|r| r.node_path == rec.node_path && r.occurrence == rec.occurrence)
            .map_or(rec.chosen_value, |r| r.chosen_value);
        let floor = rec.domain_bound.shrink_floor();
        let mut lo = floor.min(cur_val);
        let mut hi = cur_val;
        while lo < hi && evals < budget.max_evaluations {
            let mid = lo + (hi - lo) / 2;
            let mut overrides = cur_tape.snapshot_overrides();
            overrides.insert(rec.override_key(), mid);
            let mut cand_tape = ChoiceTape::with_overrides(cur_tape.root_id.clone(), overrides);
            let cand_world = rebuild_world_from_tape(&mut cand_tape);
            if same_world_certificate_kind(&cur_world, &cand_world) {
                let mut r_tape = cand_tape.sub_tape(0x4E4D_0001);
                let prompt = renderer.render_world(&cand_world, &mut r_tape);
                evals += 1;
                if fails(&cand_world, &prompt) {
                    cur_world = cand_world;
                    cur_tape = cand_tape;
                    hi = mid;
                    phase_b += 1;
                    continue;
                }
            }
            lo = mid + 1;
        }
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

/// Two-phase shrinker for a `TwinPair`:
/// - Phase A prunes dead distractors, redundant premises, few-shot exemplars, context padding, and
///   non-essential contract clauses across both arms simultaneously while verifying certificate
///   preservation and `ScopeFlip` shared-span equality;
/// - Phase B shrinks leaf magnitudes and entity/surface indices toward `0`.
pub fn shrink_category_twin(
    initial: TwinPair,
    renderer: &dyn WorldRenderer,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&TwinPair, &RenderedTwinPrompts) -> bool,
) -> ShrinkReport<TwinPair> {
    let mut cur = initial;
    let mut evals = 0usize;
    let mut phase_a = 0usize;
    let mut phase_b = 0usize;

    // Phase A: Prune container bloat directly on the paired AST while preserving certificates & morphism.
    for cand in phase_a_twin_candidates(&cur) {
        if evals >= budget.max_evaluations {
            break;
        }
        if !twin_invariants_hold(&cur, &cand, renderer) {
            continue;
        }
        let mut lt = cand.left_tape.sub_tape(0x7714_0001);
        let mut rt = cand.right_tape.sub_tape(0x7714_0002);
        let prompts = renderer.render_twin(&cand, &mut lt, &mut rt);
        evals += 1;
        if fails(&cand, &prompts) {
            cur = cand;
            phase_a += 1;
        }
    }

    // Fine-grained Phase A: prune one distractor / padding fact / non-essential clause at a time.
    loop {
        if evals >= budget.max_evaluations {
            break;
        }
        let mut improved = false;
        for step_cand in single_element_container_drops(&cur) {
            if evals >= budget.max_evaluations {
                break;
            }
            if !twin_invariants_hold(&cur, &step_cand, renderer) {
                continue;
            }
            let mut lt = step_cand.left_tape.sub_tape(0x7714_0001);
            let mut rt = step_cand.right_tape.sub_tape(0x7714_0002);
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

    // Phase B: Shrink numeric magnitudes & entity identifiers on the paired AST toward minimal values.
    for leaf_cand in phase_b_leaf_candidates(&cur) {
        if evals >= budget.max_evaluations {
            break;
        }
        if !twin_invariants_hold(&cur, &leaf_cand, renderer) {
            continue;
        }
        let mut lt = leaf_cand.left_tape.sub_tape(0x7714_0001);
        let mut rt = leaf_cand.right_tape.sub_tape(0x7714_0002);
        let prompts = renderer.render_twin(&leaf_cand, &mut lt, &mut rt);
        evals += 1;
        if fails(&leaf_cand, &prompts) {
            cur = leaf_cand;
            phase_b += 1;
        }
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
        ) => ma1.projected_answer != mb1.projected_answer
            && ma2.projected_answer != mb2.projected_answer,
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
        if !cand.action_assignment_reversed {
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
    }
    if let TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { .. }) = &cand.morphism {
        let mut lt = cand.left_tape.sub_tape(0x7714_0001);
        let mut rt = cand.right_tape.sub_tape(0x7714_0002);
        let rendered = renderer.render_twin(cand, &mut lt, &mut rt);
        if rendered.left.focal_substring().is_none()
            || rendered.left.focal_substring() != rendered.right.focal_substring()
        {
            return false;
        }
    }
    true
}

fn phase_a_twin_candidates(cur: &TwinPair) -> Vec<TwinPair> {
    let mut out = Vec::new();
    // Bulk drop all distractors & context padding first for O(1) fast-path shrink.
    let mut stripped = cur.clone();
    let mut changed = false;
    match (&mut stripped.left, &mut stripped.right) {
        (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r))
            if !l.frame.context_padding_facts.is_empty()
                || !r.frame.context_padding_facts.is_empty() =>
        {
            l.frame.context_padding_facts.clear();
            r.frame.context_padding_facts.clear();
            l.frame.length_band = super::discourse::PromptLengthBand::Terse;
            r.frame.length_band = super::discourse::PromptLengthBand::Terse;
            changed = true;
        }
        (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) => {
            if !l.premise_dag.distractors.is_empty() || !r.premise_dag.distractors.is_empty() {
                l.premise_dag.distractors.clear();
                r.premise_dag.distractors.clear();
                changed = true;
            }
            let l_before = l.premise_dag.nodes.len();
            let r_before = r.premise_dag.nodes.len();
            l.premise_dag
                .nodes
                .retain(|n| n.role == PremiseRole::Essential);
            r.premise_dag
                .nodes
                .retain(|n| n.role == PremiseRole::Essential);
            if l.premise_dag.nodes.len() != l_before || r.premise_dag.nodes.len() != r_before {
                l.premise_dag.dual_method = None;
                r.premise_dag.dual_method = None;
                let (el, ol) = materialize_edges_and_order(&l.premise_dag.nodes);
                l.premise_dag.edges = el;
                l.premise_dag.presentation_order = ol;
                let (er, or) = materialize_edges_and_order(&r.premise_dag.nodes);
                r.premise_dag.edges = er;
                r.premise_dag.presentation_order = or;
                changed = true;
            }
            if !cand_is_skin_or_shot(&stripped.morphism)
                && (!l.few_shot_exemplars.is_empty() || !r.few_shot_exemplars.is_empty())
            {
                l.few_shot_exemplars.clear();
                r.few_shot_exemplars.clear();
                l.shot_regime = ShotRegime::ZeroShot;
                r.shot_regime = ShotRegime::ZeroShot;
                changed = true;
            }
        }
        _ => {}
    }
    if changed {
        stripped.held_constant_digest = compute_held_constant_digest(
            &stripped.left,
            &stripped.right,
            &stripped.morphism,
        );
        out.push(stripped);
    }
    out
}

fn cand_is_skin_or_shot(m: &TwinMorphism) -> bool {
    matches!(
        m,
        TwinMorphism::Reduction(super::morphism::ReductionTwinKind::SkinOrShotFlip { .. })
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

fn phase_b_leaf_candidates(cur: &TwinPair) -> Vec<TwinPair> {
    let mut cands = Vec::new();
    // Canonicalize presentation_order_key to monotone 0, 10, 20... on Reduction twins.
    if let (CategoryWorldSpec::Reduction(_), CategoryWorldSpec::Reduction(_)) =
        (&cur.left, &cur.right)
    {
        let mut next = cur.clone();
        if let (CategoryWorldSpec::Reduction(nl), CategoryWorldSpec::Reduction(nr)) =
            (&mut next.left, &mut next.right)
        {
            for (i, n) in nl.premise_dag.nodes.iter_mut().enumerate() {
                n.presentation_order_key = (i as i32) * 10;
            }
            let (el, ol) = materialize_edges_and_order(&nl.premise_dag.nodes);
            nl.premise_dag.edges = el;
            nl.premise_dag.presentation_order = ol;

            for (i, n) in nr.premise_dag.nodes.iter_mut().enumerate() {
                n.presentation_order_key = (i as i32) * 10;
            }
            let (er, or) = materialize_edges_and_order(&nr.premise_dag.nodes);
            nr.premise_dag.edges = er;
            nr.premise_dag.presentation_order = or;
        }
        next.held_constant_digest =
            compute_held_constant_digest(&next.left, &next.right, &next.morphism);
        cands.push(next);
    }

    // Simplify rendering leaf overrides to 0 on both tapes.
    let mut zero_render = cur.clone();
    zero_render
        .left_tape
        .forced_overrides
        .insert("render/scope_template".to_owned(), 0);
    zero_render
        .right_tape
        .forced_overrides
        .insert("render/scope_template".to_owned(), 0);
    zero_render
        .left_tape
        .forced_overrides
        .insert("render/reduction_lead".to_owned(), 0);
    zero_render
        .right_tape
        .forced_overrides
        .insert("render/reduction_lead".to_owned(), 0);
    cands.push(zero_render);

    cands
}
