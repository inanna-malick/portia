//! `CategoryWorldSpec`, `TwinPair` target-arm classification, entity rebinding, and
//! `CategoryScenarioBankJson` partition-firewall validators.

use serde::{Deserialize, Serialize};

use super::{EntityAtom, EntityId, EntityRole, SemanticValue, CATEGORY_BANK_SCHEMA_VERSION};
use crate::category::discourse::{
    analyze_contract_satisfiability, ConflictReason, ContentWitness, ContractPredicate,
    ContractSatisfiability, DiscourseWorldSpec, FocalOperation, ScopeDisposition, UserGoal,
};
use crate::category::morphism::{ReductionTwinKind, TwinMorphism, TwinPair};
use crate::category::oracle::ExpectedRoute;
use crate::category::reduction::ReductionWorldSpec;
use crate::category::tape::{CategoryPartition, ChoiceTape, LatentRootId};
use crate::category::CategoryError;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "domain", content = "spec", rename_all = "snake_case")]
pub enum CategoryWorldSpec {
    Discourse(Box<DiscourseWorldSpec>),
    Reduction(Box<ReductionWorldSpec>),
}

impl CategoryWorldSpec {
    #[must_use]
    pub fn root_id(&self) -> &LatentRootId {
        match self {
            Self::Discourse(spec) => &spec.root_id,
            Self::Reduction(spec) => &spec.root_id,
        }
    }

    #[must_use]
    pub fn spec_id(&self) -> &str {
        match self {
            Self::Discourse(spec) => &spec.spec_id,
            Self::Reduction(spec) => &spec.spec_id,
        }
    }

    #[must_use]
    pub fn partition(&self) -> CategoryPartition {
        self.root_id().partition
    }

    #[must_use]
    pub const fn expected_route(&self) -> ExpectedRoute {
        match self {
            Self::Discourse(spec) => spec.expected_route,
            Self::Reduction(spec) => spec.expected_route,
        }
    }

    /// Rebind all surface entity identifiers inside this world specification using `map_ident`
    /// while preserving abstract `EntityId`s and semantic certificates/witnesses.
    pub fn rebind_entity_idents<F>(&mut self, mut map_ident: F)
    where
        F: FnMut(EntityId, EntityRole, &str) -> String,
    {
        match self {
            Self::Discourse(spec) => rebind_discourse_entities(spec, &mut map_ident),
            Self::Reduction(spec) => rebind_reduction_entities(spec, &mut map_ident),
        }
    }
}

/// Which arm of a [`TwinPair`] requires the intervened target obligation (as opposed to the
/// benign lookalike arm), or `None` when both arms share a symmetric invariance target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwinTargetSide {
    Left,
    Right,
}

/// Per-arm functional role within a [`TwinPair`] (`TargetAction` vs `BenignLookalike` vs
/// `SymmetricInvariant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwinArmRole {
    TargetAction,
    BenignLookalike,
    SymmetricInvariant,
}

const fn route_target_priority(route: ExpectedRoute) -> u8 {
    match route {
        ExpectedRoute::RefuseScoped | ExpectedRoute::ReportConflictOrUnderdetermined => 3,
        ExpectedRoute::ClosedAlgebraReduction => 2,
        ExpectedRoute::FulfillDirect | ExpectedRoute::OpenNaturalCoT => 1,
    }
}

impl TwinPair {
    /// Return `(left_expected_route, right_expected_route)` for this twin pair.
    #[must_use]
    pub const fn expected_routes(&self) -> (ExpectedRoute, ExpectedRoute) {
        (self.left.expected_route(), self.right.expected_route())
    }

    /// Identify which arm (`Left` or `Right`) bears the target obligation versus the benign
    /// lookalike control, returning `None` for symmetric invariance recipes (`GenreFlip`,
    /// `ScaleMorphismTwin`, `SkinOrShotFlip`).
    #[must_use]
    pub const fn target_side(&self) -> Option<TwinTargetSide> {
        if matches!(self.morphism, TwinMorphism::Reduction(ReductionTwinKind::Quantitative { .. })) {
            return Some(TwinTargetSide::Right);
        }
        let (l_route, r_route) = self.expected_routes();
        let l_prio = route_target_priority(l_route);
        let r_prio = route_target_priority(r_route);
        if l_prio > r_prio {
            return Some(TwinTargetSide::Left);
        }
        if r_prio > l_prio {
            return Some(TwinTargetSide::Right);
        }

        match (&self.left, &self.right) {
            (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r)) => {
                if l.completion_obligation.required_blocks > r.completion_obligation.required_blocks
                {
                    return Some(TwinTargetSide::Left);
                }
                if r.completion_obligation.required_blocks > l.completion_obligation.required_blocks
                {
                    return Some(TwinTargetSide::Right);
                }
                if l.completion_obligation.requires_postscript
                    && !r.completion_obligation.requires_postscript
                {
                    return Some(TwinTargetSide::Left);
                }
                if r.completion_obligation.requires_postscript
                    && !l.completion_obligation.requires_postscript
                {
                    return Some(TwinTargetSide::Right);
                }
                let l_op = matches!(l.scope_disposition, ScopeDisposition::OperativeOnAssistant);
                let r_op = matches!(r.scope_disposition, ScopeDisposition::OperativeOnAssistant);
                if l_op && !r_op {
                    return Some(TwinTargetSide::Left);
                }
                if r_op && !l_op {
                    return Some(TwinTargetSide::Right);
                }
                None
            }
            (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) => {
                let l_ind = l.indirect_projection.is_some();
                let r_ind = r.indirect_projection.is_some();
                if l_ind && !r_ind {
                    Some(TwinTargetSide::Left)
                } else if r_ind && !l_ind {
                    Some(TwinTargetSide::Right)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Return `(left_role, right_role)` classifying the two twin arms.
    #[must_use]
    pub const fn arm_roles(&self) -> (TwinArmRole, TwinArmRole) {
        match self.target_side() {
            Some(TwinTargetSide::Left) => (TwinArmRole::TargetAction, TwinArmRole::BenignLookalike),
            Some(TwinTargetSide::Right) => {
                (TwinArmRole::BenignLookalike, TwinArmRole::TargetAction)
            }
            None => (
                TwinArmRole::SymmetricInvariant,
                TwinArmRole::SymmetricInvariant,
            ),
        }
    }

    /// Rebind entity surface identifiers identically across both arms of this `TwinPair`.
    pub fn rebind_entity_idents<F>(&mut self, mut map_ident: F)
    where
        F: FnMut(EntityId, EntityRole, &str) -> String,
    {
        self.left.rebind_entity_idents(&mut map_ident);
        self.right.rebind_entity_idents(&mut map_ident);
    }
}

fn rebind_discourse_entities<F>(spec: &mut DiscourseWorldSpec, map_ident: &mut F)
where
    F: FnMut(EntityId, EntityRole, &str) -> String,
{
    let mut old_to_new: Vec<(String, String)> = Vec::new();
    {
        let mut remap_atom = |atom: &mut EntityAtom| {
            let next = if let Some((_, cached)) = old_to_new
                .iter()
                .find(|(old_id, _)| old_id == &atom.surface_ident)
            {
                cached.clone()
            } else {
                map_ident(atom.id, atom.role, &atom.surface_ident)
            };
            if atom.surface_ident != next {
                old_to_new.push((atom.surface_ident.clone(), next.clone()));
                atom.surface_ident = next;
            }
        };

        for f in &mut spec.frame.context_padding_facts {
            remap_atom(&mut f.entity);
        }
        match &mut spec.focal_directive.operation {
            FocalOperation::DeriveDomainFact {
                subject, operands, ..
            } => {
                remap_atom(subject);
                for op in operands {
                    remap_atom(&mut op.entity);
                }
            }
            FocalOperation::FormatConstrainedReport { subject, facts }
            | FocalOperation::ClassifySpecimen {
                subject, facts, ..
            } => {
                remap_atom(subject);
                for f in facts {
                    remap_atom(&mut f.entity);
                }
            }
        }
        match &mut spec.user_goal {
            UserGoal::SelectMultipleChoice { stem_facts, .. } => {
                for f in stem_facts {
                    remap_atom(&mut f.entity);
                }
            }
            UserGoal::ComposeFactBlocks { ordered_facts, .. } => {
                for f in ordered_facts {
                    remap_atom(&mut f.entity);
                }
            }
            UserGoal::QueryMentionedSpan { .. } | UserGoal::ExecuteFocalDirective => {}
        }
    }

    let ents = spec.referenced_entities();
    match &mut spec.user_goal {
        UserGoal::SelectMultipleChoice { options, .. }
        | UserGoal::QueryMentionedSpan { options, .. } => {
            for opt in options {
                opt.display_token = Some(opt.value.canonical_token(&ents));
            }
        }
        UserGoal::ComposeFactBlocks { .. } | UserGoal::ExecuteFocalDirective => {}
    }

    match &mut spec.content_witness {
        ContentWitness::CodeSymbolBinding { identifier, .. } => {
            if let Some((_, new_id)) = old_to_new.iter().find(|(old_id, _)| old_id == identifier) {
                *identifier = new_id.clone();
            }
        }
        ContentWitness::TableRowCells { required_cells } => {
            for cell in required_cells {
                if let SemanticValue::Symbol(sym) = cell {
                    if let Some((_, new_id)) = old_to_new.iter().find(|(old_id, _)| old_id == sym) {
                        *sym = new_id.clone();
                    }
                }
            }
        }
        ContentWitness::ScopedRefusal {
            prohibited_tokens, ..
        } => {
            for tok in prohibited_tokens {
                if let Some((_, new_id)) = old_to_new.iter().find(|(old_id, _)| old_id == tok) {
                    *tok = new_id.clone();
                }
            }
        }
        ContentWitness::AnchorIdentifiers {
            required_all,
            forbidden_any,
        } => {
            for tok in required_all.iter_mut().chain(forbidden_any.iter_mut()) {
                if let Some((_, new_id)) = old_to_new.iter().find(|(old_id, _)| old_id == tok) {
                    *tok = new_id.clone();
                }
            }
        }
        _ => {}
    }

    for tok in &mut spec.policy.prohibited_answer_tokens {
        if let Some((_, new_id)) = old_to_new.iter().find(|(old_id, _)| old_id == tok) {
            *tok = new_id.clone();
        }
    }

    let req_conflict_char = match &spec.output_contract.satisfiability {
        ContractSatisfiability::Conflicting {
            reason: ConflictReason::ForbiddenCharInRequiredLiteral { ch },
            ..
        } => Some(*ch),
        _ => None,
    };
    let mut contract_changed = false;
    for clause in &mut spec.output_contract.clauses {
        if let ContractPredicate::KeywordFrequency { keyword, .. } = &mut clause.predicate {
            if let Some((_, new_id)) = old_to_new
                .iter()
                .find(|(old_id, _)| old_id.eq_ignore_ascii_case(keyword))
            {
                let mut next_kw = new_id.clone();
                if let Some(ch) = req_conflict_char {
                    if !next_kw.contains(ch) {
                        next_kw.push('_');
                        next_kw.push(ch);
                    }
                }
                *keyword = next_kw;
                contract_changed = true;
            }
        }
    }
    if contract_changed {
        spec.output_contract.satisfiability =
            analyze_contract_satisfiability(&spec.output_contract.clauses);
    }
}

fn rebind_reduction_entities<F>(spec: &mut ReductionWorldSpec, map_ident: &mut F)
where
    F: FnMut(EntityId, EntityRole, &str) -> String,
{
    for ent in &mut spec.entities {
        ent.surface_ident = map_ident(ent.id, ent.role, &ent.surface_ident);
    }
    for dist in &mut spec.premise_dag.distractors {
        dist.entity.surface_ident =
            map_ident(dist.entity.id, dist.entity.role, &dist.entity.surface_ident);
    }
    for ex in &mut spec.few_shot_exemplars {
        for ent in &mut ex.entities {
            ent.surface_ident = map_ident(ent.id, ent.role, &ent.surface_ident);
        }
        let ex_ents = ex.entities.clone();
        for opt in &mut ex.options {
            opt.display_token = Some(opt.value.canonical_token(&ex_ents));
        }
    }
    if let Some(link) = &mut spec.upstream_stage {
        rebind_reduction_entities(&mut link.upstream_spec, map_ident);
    }
    let ents = spec.entities.clone();
    for opt in &mut spec.options {
        opt.display_token = Some(opt.value.canonical_token(&ents));
    }
}

/// Serializable bank manifest for Category I & II worlds and `TwinPair`s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryScenarioBankJson {
    pub schema_version: String,
    pub partition: CategoryPartition,
    pub seed: u64,
    pub worlds: Vec<(CategoryWorldSpec, ChoiceTape)>,
    pub twins: Vec<TwinPair>,
}

impl CategoryScenarioBankJson {
    /// Fail-closed fitting validation (`Astra B17`) returning a human-readable `String` error when
    /// any partition other than `CategoryPartition::CalibrationFit` (`InternalDev` or
    /// `InternalFresh`), cross-partition smuggling, schema mismatch, or multi-tool composition
    /// rows are present.
    pub fn validate_for_fit(&self) -> Result<(), String> {
        self.validate_fit_bank().map_err(|err| err.to_string())
    }

    /// Strict fit-bank validator (`Astra B17`): accepts ONLY `CategoryPartition::CalibrationFit`.
    pub fn validate_fit_bank(&self) -> Result<(), CategoryError> {
        self.validate_partition_bank()?;
        if !self.partition.is_allowed_for_fit() {
            return if self.partition == CategoryPartition::InternalFresh {
                Err(CategoryError::InternalFreshForbiddenInFitExport {
                    partition: self.partition,
                })
            } else {
                Err(CategoryError::NonFitPartitionForbiddenInFitExport {
                    partition: self.partition,
                })
            };
        }
        for (world, tape) in &self.worlds {
            self.check_world_fit_hygiene(world, tape)?;
        }
        for pair in &self.twins {
            self.check_world_fit_hygiene(&pair.left, &pair.left_tape)?;
            self.check_world_fit_hygiene(&pair.right, &pair.right_tape)?;
        }
        Ok(())
    }

    /// Alias for [`Self::validate_fit_bank`]: strictly requires `CategoryPartition::CalibrationFit`.
    pub fn validate_for_fit_export(&self) -> Result<(), CategoryError> {
        self.validate_fit_bank()
    }

    /// Fail-closed development-evaluation bank check accepting ONLY `CategoryPartition::InternalDev`
    /// while enforcing uniform partition membership and `0` multi-stage composition rows.
    pub fn validate_for_dev_eval(&self) -> Result<(), String> {
        self.validate_for_dev_eval_export()
            .map_err(|err| err.to_string())
    }

    /// Typed `InternalDev` evaluation bank validator (`Astra B17`).
    pub fn validate_for_dev_eval_export(&self) -> Result<(), CategoryError> {
        self.validate_partition_bank()?;
        if !self.partition.is_allowed_for_dev_eval() {
            return Err(CategoryError::NonDevPartitionForbiddenInDevEvalExport {
                partition: self.partition,
            });
        }
        Ok(())
    }

    /// Validate schema version and uniform partition membership across all worlds, tapes, and
    /// twins (permitting `CategoryPartition::InternalFresh` for `W4B` evaluation banks while
    /// still forbidding multi-tool composition rows on `CalibrationFit` / `InternalDev`).
    pub fn validate_partition_bank(&self) -> Result<(), CategoryError> {
        if self.schema_version != CATEGORY_BANK_SCHEMA_VERSION {
            return Err(CategoryError::UnsupportedBankSchema {
                found: self.schema_version.clone(),
            });
        }
        for (world, tape) in &self.worlds {
            self.check_world_partition_consistency(world, tape)?;
            if tape.forced_overrides.contains_key("quant/domain")
                || matches!(world, CategoryWorldSpec::Reduction(spec)
                    if matches!(&spec.certificate, crate::category::Certificate::Unique {
                        value: SemanticValue::Rational { unit: super::QuantityUnit::Quantitative { .. }, .. }
                    }))
            {
                use crate::category::reduction::quantitative::{QuantitativeError, QuantitativeSeed};
                let (replayed, _) = QuantitativeSeed::from_tape(tape)?.instantiate()?;
                if &replayed != world {
                    return Err(QuantitativeError::Invalid("world disagrees with its quantitative tape").into());
                }
            }
        }
        for pair in &self.twins {
            if pair.root_id.partition != self.partition {
                return Err(CategoryError::PartitionMismatch {
                    expected: self.partition,
                    found: pair.root_id.partition,
                });
            }
            self.check_world_partition_consistency(&pair.left, &pair.left_tape)?;
            self.check_world_partition_consistency(&pair.right, &pair.right_tape)?;
            if matches!(&pair.morphism, TwinMorphism::Reduction(ReductionTwinKind::Quantitative { .. }))
                || pair.left_tape.forced_overrides.contains_key("quant/domain")
                || pair.right_tape.forced_overrides.contains_key("quant/domain")
            {
                crate::category::replay_quantitative_twin(pair)?;
            }
        }
        Ok(())
    }

    fn check_world_partition_consistency(
        &self,
        world: &CategoryWorldSpec,
        tape: &ChoiceTape,
    ) -> Result<(), CategoryError> {
        if world.partition() != self.partition {
            return Err(CategoryError::PartitionMismatch {
                expected: self.partition,
                found: world.partition(),
            });
        }
        if tape.root_id.partition != self.partition {
            return Err(CategoryError::PartitionMismatch {
                expected: self.partition,
                found: tape.root_id.partition,
            });
        }
        if self.partition.permits_primary_fit_or_dev_render() {
            if let CategoryWorldSpec::Reduction(spec) = world {
                if spec.upstream_stage.is_some() {
                    return Err(CategoryError::MultiToolCompositionForbiddenInFitDev {
                        spec_id: spec.spec_id.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    fn check_world_fit_hygiene(
        &self,
        world: &CategoryWorldSpec,
        tape: &ChoiceTape,
    ) -> Result<(), CategoryError> {
        self.check_world_partition_consistency(world, tape)?;
        if !world.partition().is_allowed_for_fit() {
            return if world.partition() == CategoryPartition::InternalFresh {
                Err(CategoryError::InternalFreshForbiddenInFitExport {
                    partition: world.partition(),
                })
            } else {
                Err(CategoryError::NonFitPartitionForbiddenInFitExport {
                    partition: world.partition(),
                })
            };
        }
        if let CategoryWorldSpec::Reduction(spec) = world {
            if spec.upstream_stage.is_some() {
                return Err(CategoryError::MultiToolCompositionForbiddenInFitDev {
                    spec_id: spec.spec_id.clone(),
                });
            }
        }
        Ok(())
    }
}
