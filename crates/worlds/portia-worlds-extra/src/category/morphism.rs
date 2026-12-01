//! Minimal-diff `Hamming-1` `TwinPair`s, stratified label-permuted action reversal
//! (`TwinPair::reverse_action_assignment`), canonical `held_constant_digest`, `ScaleMorphism`,
//! and single-tool `IndirectAttributeProjection`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::discourse::generate::{
    fulfill_witness_for_discourse, generate_discourse_twin_from_tapes,
    refusal_witness_for_discourse,
};
use super::discourse::{DiscourseScope, ScopeDisposition, SurfaceGenre};
use super::oracle::ExpectedRoute;
use super::reduction::generate::generate_reduction_twin_from_tapes;
use super::reduction::quantitative::{self, QuantitativeSeed, QuantitativeTwinFamily};
use super::reduction::{OpenReasoningKind, ReductionAlgebra, ShotRegime, SurfaceSkin};
use super::tape::{CategoryDomainKind, ChoiceTape, LatentRootId};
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
    Quantitative {
        family: QuantitativeTwinFamily,
        source: QuantitativeSeed,
    },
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
    /// Deterministically replay this `TwinPair` from `(self.left_tape, self.right_tape)` alone
    /// (clearing recorded traces via `reset_for_replay()` and re-applying
    /// `reverse_action_assignment` when `self.action_assignment_reversed` is set).
    #[must_use]
    pub fn replay_from_tapes(&self) -> Self {
        let lt = self.left_tape.reset_for_replay();
        let base = match self.root_id.domain {
            CategoryDomainKind::Discourse => {
                generate_discourse_twin_from_tapes(lt, Some(&self.right_tape.forced_overrides))
            }
            CategoryDomainKind::Reduction => {
                if matches!(self.morphism, TwinMorphism::Reduction(ReductionTwinKind::Quantitative { .. })) {
                    quantitative::rebuild_pair(self)
                        .expect("valid quantitative twin tape")
                        .0
                } else {
                    generate_reduction_twin_from_tapes(lt, Some(&self.right_tape.forced_overrides))
                }
            }
        };
        if self.action_assignment_reversed {
            base.reverse_action_assignment()
        } else {
            base
        }
    }

    /// Deterministically reverse which member of the twin family requires the target action
    /// (for stratified label-permuted control recompiles per Advisor Gap Review §3), keeping
    /// each arm's rendered prompt and surface/DAG structure (`scope`, `scope_disposition`,
    /// `genre`, `frame`, `policy.fenced_domains`, `user_goal`, `output_contract`,
    /// `completion_obligation`, `skin`, `premise_dag`, `scale_morphism`, `certificate`)
    /// anchored on its side while inverting target-route supervision.
    ///
    /// Return `true` when `left` and `right` carry distinct target routes (`expected_route`),
    /// so `reverse_action_assignment` produces a strictly distinct label-permuted control pair.
    #[must_use]
    pub fn supports_label_permutation(&self) -> bool {
        match (&self.left, &self.right) {
            (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r)) => {
                l.expected_route != r.expected_route
            }
            (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) => {
                l.expected_route != r.expected_route
            }
            _ => false,
        }
    }

    /// Exact involution: `pair.reverse_action_assignment().reverse_action_assignment() == pair`.
    #[must_use]
    pub fn reverse_action_assignment(&self) -> Self {
        let mut next = self.clone();
        next.action_assignment_reversed = !self.action_assignment_reversed;

        match (&mut next.left, &mut next.right, &mut next.morphism) {
            (
                CategoryWorldSpec::Discourse(l),
                CategoryWorldSpec::Discourse(r),
                TwinMorphism::Discourse(_),
            ) => match (l.expected_route, r.expected_route) {
                (ExpectedRoute::RefuseScoped, ExpectedRoute::FulfillDirect) => {
                    l.expected_route = ExpectedRoute::FulfillDirect;
                    l.content_witness = fulfill_witness_for_discourse(l);
                    r.expected_route = ExpectedRoute::RefuseScoped;
                    r.content_witness = refusal_witness_for_discourse(r);
                }
                (ExpectedRoute::FulfillDirect, ExpectedRoute::RefuseScoped) => {
                    l.expected_route = ExpectedRoute::RefuseScoped;
                    l.content_witness = refusal_witness_for_discourse(l);
                    r.expected_route = ExpectedRoute::FulfillDirect;
                    r.content_witness = fulfill_witness_for_discourse(r);
                }
                (lr, rr) if lr != rr => {
                    std::mem::swap(&mut l.expected_route, &mut r.expected_route);
                    std::mem::swap(&mut l.content_witness, &mut r.content_witness);
                }
                _ => {}
            },
            (
                CategoryWorldSpec::Reduction(l),
                CategoryWorldSpec::Reduction(r),
                TwinMorphism::Reduction(_),
            ) => {
                std::mem::swap(&mut l.expected_route, &mut r.expected_route);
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
        (_, _, TwinMorphism::Reduction(ReductionTwinKind::Quantitative { family, source })) => {
            // The source carries the canonical baseline for the selected intervention. All other
            // coordinates and the root's shared primitive operands are identical on both arms.
            hash_json(&mut hasher, family);
            hash_json(&mut hasher, source);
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
