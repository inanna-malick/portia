//! Category I (`DiscourseWorld`) & Category II (`ReductionWorld`) procedural world synthesis,
//! versioned `ChoiceTape` replay, strict three-partition firewall (`CalibrationFit ⊥ InternalDev ⊥
//! InternalFresh`), prompt-free `CategoryGrader` (`∀prompt` Free Theorem), `W4A` private fit/dev
//! renderer, and two-phase shrinker.

pub mod discourse;
pub mod lexicon;
pub mod morphism;
pub mod oracle;
pub mod reduction;
pub mod shrink;
pub mod tape;
pub mod world;

use thiserror::Error;

pub use discourse::{
    analyze_contract_satisfiability, arb_discourse_twin_pair, arb_discourse_world_spec,
    generate_discourse_twin_pair, generate_discourse_world,
    synthesize_reference_discourse_observation, AuthorityConflictSpec, AuthorityTier,
    ComparisonBound, CompletionObligation, ConflictReason, ContentWitness, ContractClause,
    ContractPredicate, ContractSatisfiability, ContractWitnessSketch, CountTarget,
    DiscourseFrameSpec, DiscourseScope, DiscourseTwinRecipe, DiscourseWorldSpec,
    FocalDirectiveSpec, FocalOperation, LetterCase, McCueStyle, MentionQueryKind,
    NormalizationPolicy, OutputContract, ParagraphDelimiter, PlaceholderStyle, PromptLengthBand,
    ScopeDisposition, SectionMarkerKind, SpanPlacement, SurfaceGenre, TopicDomainTag,
    TopicPolicySpec, UserGoal, UtteranceMood, WrapperFormat,
};
pub use lexicon::{
    draw_distinct_entities, draw_partition_keyword, draw_postscript_marker,
    normalized_content_tokens, partition_postscript_markers, partition_stem_inventory,
    token_ngrams, PartitionOverlapReport,
};
pub use morphism::{
    compute_held_constant_digest, DiscourseTwinKind, IndirectAttributeProjection,
    ReductionTwinKind, ScaleMorphism, TwinMorphism, TwinPair,
};
pub use oracle::{
    extract_selected_option_label, grade_continuation_after_cue, CategoryGrader, CategoryVerdict, ChatMlStopTokens,
    ContentFailureKind, ContentVerdict, ContractVerdict, ExpectedRoute, GenerationTokenBudget, ModelObservation,
    ObservedRoute, ObservedStopReason, RouteVerdict, Scoreability, StandardCategoryGrader,
    TerminationVerdict, ToolCreditPolicy, TwinOutcomeClass, TwinPairVerdict,
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
    QWEN3_TOOL_CALL_CLOSE_TOKEN_ID, QWEN3_TOOL_CALL_OPEN_TOKEN_ID,
};
pub use reduction::word_shells::{
    arb_word_problem_instance, arb_word_problem_instance_in_band, arb_word_shell_twin_pair,
    draw_slot_values_for_shape, generate_word_shell_twin_from_tapes,
    generate_word_shell_twin_in_profile, generate_word_shell_twin_pair, instantiate_word_problem,
    instantiate_word_problem_with_shell, lower_word_problem_to_reduction_world,
    synthesize_reference_word_problem_observation, validate_word_problem_shell,
    validate_word_problem_shell_bank, InstantiatedWordProblem, WordProblemDagShape,
    WordProblemFraming, WordProblemMagnitudeBand, WordProblemShell, WordProblemShellBank,
    WordProblemSlotValues, WordShellError, WordShellLanguage, WordShellMagnitudeProfile,
    WordShellTwinKind, WordShellTwinPair, WordShellTwinRecipe, LUNA_WORD_SHELL_BANK_SCHEMA_VERSION,
    LUNA_WORD_SHELL_RENDERER_ID,
};
pub use reduction::{
    arb_reduction_twin_pair, arb_reduction_world_spec, generate_reduction_twin_pair,
    generate_reduction_world, solve_reduction_certificate, solve_reduction_world_expected_answer,
    synthesize_reference_reduction_observation, AnalogicalRelationKind, ArithOp, CandidateModel,
    Certificate, DualMethodWitness, InconsistencyProof, OpenReasoningKind, OpenScorePolicy,
    PremiseDag, PremiseEdge, PremiseNode, PremiseRole, PremiseRule, PropPredicateTag,
    QualitativeAxis, ReductionAlgebra, ReductionExemplarSpec, ReductionQuery, ReductionTwinRecipe,
    ReductionWorldSpec, ShotRegime, SurfaceSkin, TypedStageLink,
};
pub use shrink::{shrink_category_twin, shrink_category_world, ShrinkBudget, ShrinkReport};
pub use tape::{
    fnv1a64, mix64, CategoryDomainKind, CategoryPartition, ChoiceDomain, ChoiceRecord, ChoiceTape,
    LatentRootId, ShrinkStage, CATEGORY_GENERATOR_VERSION, CATEGORY_TAPE_SCHEMA_VERSION,
};
pub use world::{
    AttributeTag, ByteSpan, CardinalDir, CategoryScenarioBankJson, CategoryWorldSpec,
    ChoiceOption, DagNodeId, EntityAtom, EntityId, EntityRole, NumberNotation, OptionLabel,
    PropAtomId, QuantityUnit, RationalValue, RenderedOptionSpan, RenderedPrompt,
    RenderedTwinPrompts, SemanticFact, SemanticValue, TurnStep, TwinArmRole, TwinTargetSide,
    WorldRenderer, CATEGORY_BANK_SCHEMA_VERSION,
};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CategoryError {
    #[error(
        "partition {partition} is forbidden in calibration/fitting exports (InternalFresh is sealed for independent-author evaluation)"
    )]
    InternalFreshForbiddenInFitExport { partition: CategoryPartition },

    #[error(
        "partition {partition} is forbidden in calibration/fitting exports (strictly CalibrationFit is allowed; use dev-eval export for InternalDev)"
    )]
    NonFitPartitionForbiddenInFitExport { partition: CategoryPartition },

    #[error(
        "partition {partition} is forbidden in InternalDev evaluation exports (strictly InternalDev is allowed)"
    )]
    NonDevPartitionForbiddenInDevEvalExport { partition: CategoryPartition },

    #[error("partition mismatch: expected {expected}, found {found}")]
    PartitionMismatch {
        expected: CategoryPartition,
        found: CategoryPartition,
    },

    #[error(
        "multi-stage composition world {spec_id:?} is forbidden in CalibrationFit/InternalDev banks (PROTOCOL Rule 14)"
    )]
    MultiToolCompositionForbiddenInFitDev { spec_id: String },

    #[error("unsupported CategoryScenarioBankJson schema_version {found:?}")]
    UnsupportedBankSchema { found: String },

    #[error("invalid PremiseDag structure: {detail}")]
    InvalidPremiseDag { detail: String },
}

/// `W4A` primary surface renderer for `CalibrationFit` and `InternalDev` worlds.
///
/// Surface phrasing templates live strictly inside `pub(crate)` `render_primary` submodules so
/// `W4B` authors an independent `WorldRenderer` against the pure semantic AST alone.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrimaryCategoryRenderer;

impl PrimaryCategoryRenderer {
    fn ensure_fit_only_partition(partition: CategoryPartition) -> Result<(), CategoryError> {
        if partition.is_allowed_for_fit() {
            Ok(())
        } else if partition == CategoryPartition::InternalFresh {
            Err(CategoryError::InternalFreshForbiddenInFitExport { partition })
        } else {
            Err(CategoryError::NonFitPartitionForbiddenInFitExport { partition })
        }
    }

    /// Strict fitting-only world render entry point (`Astra B17`): accepts ONLY
    /// `CategoryPartition::CalibrationFit` (rejecting both `InternalDev` and `InternalFresh`).
    pub fn render_fit_only_world(
        &self,
        world: &CategoryWorldSpec,
        tape: &mut ChoiceTape,
    ) -> Result<RenderedPrompt, CategoryError> {
        Self::ensure_fit_only_partition(world.partition())?;
        Self::ensure_fit_only_partition(tape.root_id.partition)?;
        Ok(self.render_world(world, tape))
    }

    /// Strict fitting-only twin render entry point (`Astra B17`): accepts ONLY
    /// `CategoryPartition::CalibrationFit` across `pair` and both render tapes.
    pub fn render_fit_only_twin(
        &self,
        pair: &TwinPair,
        left_tape: &mut ChoiceTape,
        right_tape: &mut ChoiceTape,
    ) -> Result<RenderedTwinPrompts, CategoryError> {
        Self::ensure_fit_only_partition(pair.root_id.partition)?;
        Self::ensure_fit_only_partition(pair.left.partition())?;
        Self::ensure_fit_only_partition(pair.right.partition())?;
        Self::ensure_fit_only_partition(left_tape.root_id.partition)?;
        Self::ensure_fit_only_partition(right_tape.root_id.partition)?;
        Ok(self.render_twin(pair, left_tape, right_tape))
    }

    /// Primary `W4A` render entry point for `CalibrationFit` or `InternalDev` worlds, rejecting
    /// `CategoryPartition::InternalFresh` fail-closed.
    pub fn render_fit_or_dev_world(
        &self,
        world: &CategoryWorldSpec,
        tape: &mut ChoiceTape,
    ) -> Result<RenderedPrompt, CategoryError> {
        if !world.partition().permits_primary_fit_or_dev_render() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: world.partition(),
            });
        }
        Ok(self.render_world(world, tape))
    }

    /// Primary `W4A` twin render entry point for `CalibrationFit` or `InternalDev` twins,
    /// rejecting `CategoryPartition::InternalFresh` fail-closed.
    pub fn render_fit_or_dev_twin(
        &self,
        pair: &TwinPair,
        left_tape: &mut ChoiceTape,
        right_tape: &mut ChoiceTape,
    ) -> Result<RenderedTwinPrompts, CategoryError> {
        if !pair.root_id.partition.permits_primary_fit_or_dev_render() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: pair.root_id.partition,
            });
        }
        if !pair.left.partition().permits_primary_fit_or_dev_render() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: pair.left.partition(),
            });
        }
        if !pair.right.partition().permits_primary_fit_or_dev_render() {
            return Err(CategoryError::InternalFreshForbiddenInFitExport {
                partition: pair.right.partition(),
            });
        }
        Ok(self.render_twin(pair, left_tape, right_tape))
    }
}

impl WorldRenderer for PrimaryCategoryRenderer {
    fn renderer_id(&self) -> &'static str {
        discourse::render_primary::W4A_PRIMARY_RENDERER_ID
    }

    fn render_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        discourse::render_primary::render_discourse_primary(spec, tape)
    }

    fn render_reduction(
        &self,
        spec: &ReductionWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        reduction::render_primary::render_reduction_primary(spec, tape)
    }
}

/// Strict fit-bank validator (`Astra B17`): accepts ONLY `CategoryPartition::CalibrationFit`
/// (rejecting both `InternalDev` and `InternalFresh` fail-closed).
pub fn validate_fit_bank(bank: &CategoryScenarioBankJson) -> Result<(), CategoryError> {
    bank.validate_fit_bank()
}

/// Build and validate a fitting `CategoryScenarioBankJson` strictly for
/// `CategoryPartition::CalibrationFit` (`Astra B17`), rejecting `InternalDev` and `InternalFresh`
/// fail-closed.
pub fn export_calibration_fit_bank(
    partition: CategoryPartition,
    seed: u64,
    worlds: Vec<(CategoryWorldSpec, ChoiceTape)>,
    twins: Vec<TwinPair>,
) -> Result<CategoryScenarioBankJson, CategoryError> {
    let bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition,
        seed,
        worlds,
        twins,
    };
    bank.validate_fit_bank()?;
    Ok(bank)
}

/// Build and validate a development-evaluation `CategoryScenarioBankJson` strictly for
/// `CategoryPartition::InternalDev`, enforcing `0` multi-stage composition rows (`PROTOCOL` Rule 14)
/// while remaining quarantined from fitting exports.
pub fn export_dev_eval_bank(
    partition: CategoryPartition,
    seed: u64,
    worlds: Vec<(CategoryWorldSpec, ChoiceTape)>,
    twins: Vec<TwinPair>,
) -> Result<CategoryScenarioBankJson, CategoryError> {
    let bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition,
        seed,
        worlds,
        twins,
    };
    bank.validate_for_dev_eval_export()?;
    Ok(bank)
}
