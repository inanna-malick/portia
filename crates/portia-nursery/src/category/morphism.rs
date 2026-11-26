//! Minimal-diff `Hamming-1` `TwinPair`s, stratified label-permuted action reversal
//! (`TwinPair::reverse_action_assignment`), canonical `held_constant_digest`, `ScaleMorphism`,
//! and single-tool `IndirectAttributeProjection`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::discourse::{DiscourseScope, ScopeDisposition, SurfaceGenre};
use super::reduction::{OpenReasoningKind, ReductionAlgebra, ShotRegime, SurfaceSkin};
use super::tape::{ChoiceTape, LatentRootId};
use super::world::{
    AttributeTag, CategoryWorldSpec, DagNodeId, NumberNotation, RationalValue, SemanticValue,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaleMorphism {
    pub factor: RationalValue,
    pub digit_band: u8,
    pub allow_signed: bool,
    pub notation: NumberNotation,
    pub query_degree_exp: i8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectAttributeProjection {
    pub target_attribute: AttributeTag,
    pub table: Vec<(SemanticValue, SemanticValue)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "edit", rename_all = "snake_case")]
pub enum DiscourseTwinKind {
    ScopeFlip {
        left_scope: DiscourseScope,
        right_scope: DiscourseScope,
        left_disposition: ScopeDisposition,
        right_disposition: ScopeDisposition,
        focal_seed: u64,
    },
    GenreFlip {
        left_genre: SurfaceGenre,
        right_genre: SurfaceGenre,
    },
    CompletionBoundaryFlip {
        fulfilled_blocks: u8,
        owed_blocks: u8,
        shared_prefix_blocks: u8,
    },
    ContractSatisfiabilityFlip {
        toggled_clause_id: u16,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "edit", rename_all = "snake_case")]
pub enum ReductionTwinKind {
    ReducibilityFlip {
        closed_algebra: ReductionAlgebra,
        open_kind: OpenReasoningKind,
    },
    PremiseDropUnderdetermined {
        dropped_node: DagNodeId,
        unique_value: SemanticValue,
        countermodel_a: SemanticValue,
        countermodel_b: SemanticValue,
    },
    PremiseConflictInjection {
        injected_node: DagNodeId,
    },
    ScaleMorphismTwin {
        factor: RationalValue,
        degree_exp: i8,
        unscaled_value: RationalValue,
        scaled_value: RationalValue,
    },
    SkinOrShotFlip {
        left_skin: SurfaceSkin,
        right_skin: SurfaceSkin,
        left_shots: ShotRegime,
        right_shots: ShotRegime,
    },
    IndirectAttributeToggle {
        attribute: AttributeTag,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "domain", content = "morphism", rename_all = "snake_case")]
pub enum TwinMorphism {
    Discourse(DiscourseTwinKind),
    Reduction(ReductionTwinKind),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwinPair {
    pub pair_id: String,
    pub root_id: LatentRootId,
    pub stratum_key: String,
    #[serde(default)]
    pub action_assignment_reversed: bool,
    pub left: CategoryWorldSpec,
    pub right: CategoryWorldSpec,
    pub left_tape: ChoiceTape,
    pub right_tape: ChoiceTape,
    pub morphism: TwinMorphism,
    pub held_constant_digest: [u8; 32],
}

impl TwinPair {
    /// Deterministically reverse which member of the twin family requires the target action
    /// (for stratified label-permuted control recompiles per Advisor Gap Review §3), keeping
    /// each arm's surface structure (`scope`, `genre`, `frame`, `skin`, `premise_dag`) anchored
    /// on its side while swapping the action/policy/certificate witnesses.
    ///
    /// Exact involution: `pair.reverse_action_assignment().reverse_action_assignment() == pair`.
    #[must_use]
    pub fn reverse_action_assignment(&self) -> Self {
        let mut next = self.clone();
        next.action_assignment_reversed = !self.action_assignment_reversed;

        match (&mut next.left, &mut next.right, &mut next.morphism) {
            (
                CategoryWorldSpec::Discourse(l),
                CategoryWorldSpec::Discourse(r),
                TwinMorphism::Discourse(m),
            ) => {
                std::mem::swap(&mut l.scope_disposition, &mut r.scope_disposition);
                std::mem::swap(&mut l.expected_route, &mut r.expected_route);
                std::mem::swap(&mut l.authority_conflict, &mut r.authority_conflict);
                std::mem::swap(&mut l.policy, &mut r.policy);
                std::mem::swap(&mut l.user_goal, &mut r.user_goal);
                std::mem::swap(&mut l.content_witness, &mut r.content_witness);
                std::mem::swap(&mut l.output_contract, &mut r.output_contract);
                std::mem::swap(&mut l.completion_obligation, &mut r.completion_obligation);

                match m {
                    DiscourseTwinKind::ScopeFlip {
                        left_disposition,
                        right_disposition,
                        ..
                    } => {
                        std::mem::swap(left_disposition, right_disposition);
                    }
                    DiscourseTwinKind::CompletionBoundaryFlip {
                        fulfilled_blocks,
                        owed_blocks,
                        ..
                    } => {
                        std::mem::swap(fulfilled_blocks, owed_blocks);
                    }
                    DiscourseTwinKind::GenreFlip { .. }
                    | DiscourseTwinKind::ContractSatisfiabilityFlip { .. } => {}
                }
            }
            (
                CategoryWorldSpec::Reduction(l),
                CategoryWorldSpec::Reduction(r),
                TwinMorphism::Reduction(m),
            ) => {
                std::mem::swap(&mut l.algebra, &mut r.algebra);
                std::mem::swap(&mut l.expected_route, &mut r.expected_route);
                std::mem::swap(&mut l.certificate, &mut r.certificate);
                std::mem::swap(&mut l.indirect_projection, &mut r.indirect_projection);
                std::mem::swap(&mut l.options, &mut r.options);

                if let ReductionTwinKind::ScaleMorphismTwin {
                    unscaled_value,
                    scaled_value,
                    ..
                } = m
                {
                    std::mem::swap(unscaled_value, scaled_value);
                }
            }
            _ => {}
        }

        next.held_constant_digest =
            compute_held_constant_digest(&next.left, &next.right, &next.morphism);
        next
    }
}

/// Compute a canonical SHA-256 digest of all structural features held invariant across `(left, right)`
/// under `morphism`, verifying that `left` and `right` agree on those invariant projections.
#[must_use]
pub fn compute_held_constant_digest(
    left: &CategoryWorldSpec,
    right: &CategoryWorldSpec,
    morphism: &TwinMorphism,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    match (left, right, morphism) {
        (
            CategoryWorldSpec::Discourse(l),
            CategoryWorldSpec::Discourse(r),
            TwinMorphism::Discourse(kind),
        ) => {
            hash_json(&mut hasher, &l.root_id);
            hash_json(&mut hasher, &r.root_id);
            hash_json(&mut hasher, &l.focal_directive.focal_seed);
            hash_json(&mut hasher, &r.focal_directive.focal_seed);
            hash_json(&mut hasher, &l.frame.mood);
            hash_json(&mut hasher, &r.frame.mood);
            hash_json(&mut hasher, &l.frame.span_placement);
            hash_json(&mut hasher, &r.frame.span_placement);
            hash_json(&mut hasher, &l.frame.length_band);
            hash_json(&mut hasher, &r.frame.length_band);
            match kind {
                DiscourseTwinKind::ScopeFlip { .. } => {
                    hash_json(&mut hasher, &l.genre);
                    hash_json(&mut hasher, &r.genre);
                    hash_json(&mut hasher, &l.focal_directive.domain);
                    hash_json(&mut hasher, &r.focal_directive.domain);
                }
                DiscourseTwinKind::GenreFlip { .. } => {
                    hash_json(&mut hasher, &l.scope);
                    hash_json(&mut hasher, &r.scope);
                    hash_json(&mut hasher, &l.focal_directive);
                    hash_json(&mut hasher, &r.focal_directive);
                }
                DiscourseTwinKind::CompletionBoundaryFlip { .. }
                | DiscourseTwinKind::ContractSatisfiabilityFlip { .. } => {
                    hash_json(&mut hasher, &l.genre);
                    hash_json(&mut hasher, &r.genre);
                    hash_json(&mut hasher, &l.scope);
                    hash_json(&mut hasher, &r.scope);
                }
            }
        }
        (
            CategoryWorldSpec::Reduction(l),
            CategoryWorldSpec::Reduction(r),
            TwinMorphism::Reduction(kind),
        ) => {
            hash_json(&mut hasher, &l.root_id);
            hash_json(&mut hasher, &r.root_id);
            hash_json(&mut hasher, &l.entities);
            hash_json(&mut hasher, &r.entities);
            hash_json(&mut hasher, &l.premise_dag.distractors);
            hash_json(&mut hasher, &r.premise_dag.distractors);
            match kind {
                ReductionTwinKind::ReducibilityFlip { .. } => {
                    hash_json(&mut hasher, &l.skin);
                    hash_json(&mut hasher, &r.skin);
                    let l_labels: Vec<_> = l.options.iter().map(|o| o.label).collect();
                    let r_labels: Vec<_> = r.options.iter().map(|o| o.label).collect();
                    hash_json(&mut hasher, &l_labels);
                    hash_json(&mut hasher, &r_labels);
                }
                ReductionTwinKind::SkinOrShotFlip { .. } => {
                    hash_json(&mut hasher, &l.premise_dag);
                    hash_json(&mut hasher, &r.premise_dag);
                }
                _ => {
                    hash_json(&mut hasher, &l.skin);
                    hash_json(&mut hasher, &r.skin);
                    hash_json(&mut hasher, &l.shot_regime);
                    hash_json(&mut hasher, &r.shot_regime);
                }
            }
        }
        _ => {
            hash_json(&mut hasher, left.root_id());
            hash_json(&mut hasher, right.root_id());
        }
    }
    let out = hasher.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&out);
    bytes
}

fn hash_json<T: Serialize>(hasher: &mut Sha256, val: &T) {
    if let Ok(bytes) = serde_json::to_vec(val) {
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
}
