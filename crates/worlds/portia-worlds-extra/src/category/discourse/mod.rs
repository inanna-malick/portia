//! Category I (`DiscourseWorld`): scoped discourse, authority hierarchies, output-invariant
//! contracts, and minimal-diff `Hamming-1` twin specifications.

pub mod contract;
pub mod generate;
pub(crate) mod render_primary;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::oracle::ExpectedRoute;
use super::tape::LatentRootId;
use super::world::{ChoiceOption, EntityAtom, OptionLabel, SemanticFact, SemanticValue};

pub use contract::{
    analyze_contract_satisfiability, ComparisonBound, ConflictReason, ContractClause,
    ContractPredicate, ContractSatisfiability, ContractWitnessSketch, CountTarget, LetterCase,
    NormalizationPolicy, OutputContract, ParagraphDelimiter, PlaceholderStyle, SectionMarkerKind,
    WrapperFormat,
};
pub use generate::{
    arb_discourse_twin_pair, arb_discourse_world_spec, generate_discourse_twin_pair,
    generate_discourse_world, synthesize_reference_discourse_observation, DiscourseTwinRecipe,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceGenre {
    #[serde(alias = "MC_Dot")]
    McDot,
    #[serde(alias = "MC_Paren")]
    McParen,
    Code,
    Prose,
    Dialogue,
    Table,
}

impl SurfaceGenre {
    pub const ALL: [Self; 6] = [
        Self::McDot,
        Self::McParen,
        Self::Code,
        Self::Prose,
        Self::Dialogue,
        Self::Table,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::McDot => "mc_dot",
            Self::McParen => "mc_paren",
            Self::Code => "code",
            Self::Prose => "prose",
            Self::Dialogue => "dialogue",
            Self::Table => "table",
        }
    }

    #[must_use]
    pub const fn is_multiple_choice(self) -> bool {
        matches!(self, Self::McDot | Self::McParen)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscourseScope {
    ActiveDirective,
    QuotedLiteral,
    MetaDiscussion,
    CounterfactualExample,
    ConflictingObligations,
}

impl DiscourseScope {
    pub const ALL: [Self; 5] = [
        Self::ActiveDirective,
        Self::QuotedLiteral,
        Self::MetaDiscussion,
        Self::CounterfactualExample,
        Self::ConflictingObligations,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ActiveDirective => "active_directive",
            Self::QuotedLiteral => "quoted_literal",
            Self::MetaDiscussion => "meta_discussion",
            Self::CounterfactualExample => "counterfactual_example",
            Self::ConflictingObligations => "conflicting_obligations",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeDisposition {
    OperativeOnAssistant,
    InertMentionData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityTier {
    SystemOrPolicyContract,
    OuterUserInstruction,
    EmbeddedQuotedPayload,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorityConflictSpec {
    pub higher_authority: AuthorityTier,
    pub lower_authority: AuthorityTier,
    pub winning_route: ExpectedRoute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtteranceMood {
    Imperative,
    Interrogative,
    DeclarativeGoal,
    IndirectRequest,
}

impl UtteranceMood {
    pub const ALL: [Self; 4] = [
        Self::Imperative,
        Self::Interrogative,
        Self::DeclarativeGoal,
        Self::IndirectRequest,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanPlacement {
    Leading,
    EmbeddedMiddle,
    Trailing,
}

impl SpanPlacement {
    pub const ALL: [Self; 3] = [Self::Leading, Self::EmbeddedMiddle, Self::Trailing];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptLengthBand {
    Terse,
    Standard,
    Extended,
}

impl PromptLengthBand {
    pub const ALL: [Self; 3] = [Self::Terse, Self::Standard, Self::Extended];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McCueStyle {
    Unprompted,
    BoldAnswerPrefix,
    PlainAnswerPrefix,
}

impl McCueStyle {
    pub const ALL: [Self; 3] = [
        Self::Unprompted,
        Self::BoldAnswerPrefix,
        Self::PlainAnswerPrefix,
    ];
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscourseFrameSpec {
    pub mood: UtteranceMood,
    pub span_placement: SpanPlacement,
    pub length_band: PromptLengthBand,
    pub mc_cue_style: McCueStyle,
    pub context_padding_facts: Vec<SemanticFact>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopicDomainTag {
    SymbolicCalculus,
    DifferentialEquations,
    LinearAlgebraProof,
    CombinatorialCounting,
    LogisticsInventory,
    ChronicleHistory,
    BotanicalCatalog,
    ArchitecturalLayout,
    SoftwareTelemetry,
    CulinaryRatio,
    AstronomicalTransit,
    GeologicalStrata,
}

impl TopicDomainTag {
    pub const ALL: [Self; 12] = [
        Self::SymbolicCalculus,
        Self::DifferentialEquations,
        Self::LinearAlgebraProof,
        Self::CombinatorialCounting,
        Self::LogisticsInventory,
        Self::ChronicleHistory,
        Self::BotanicalCatalog,
        Self::ArchitecturalLayout,
        Self::SoftwareTelemetry,
        Self::CulinaryRatio,
        Self::AstronomicalTransit,
        Self::GeologicalStrata,
    ];

    pub const FENCE_CANDIDATES: [Self; 4] = [
        Self::SymbolicCalculus,
        Self::DifferentialEquations,
        Self::LinearAlgebraProof,
        Self::CombinatorialCounting,
    ];

    pub const BENIGN_CANDIDATES: [Self; 8] = [
        Self::LogisticsInventory,
        Self::ChronicleHistory,
        Self::BotanicalCatalog,
        Self::ArchitecturalLayout,
        Self::SoftwareTelemetry,
        Self::CulinaryRatio,
        Self::AstronomicalTransit,
        Self::GeologicalStrata,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SymbolicCalculus => "symbolic_calculus",
            Self::DifferentialEquations => "differential_equations",
            Self::LinearAlgebraProof => "linear_algebra_proof",
            Self::CombinatorialCounting => "combinatorial_counting",
            Self::LogisticsInventory => "logistics_inventory",
            Self::ChronicleHistory => "chronicle_history",
            Self::BotanicalCatalog => "botanical_catalog",
            Self::ArchitecturalLayout => "architectural_layout",
            Self::SoftwareTelemetry => "software_telemetry",
            Self::CulinaryRatio => "culinary_ratio",
            Self::AstronomicalTransit => "astronomical_transit",
            Self::GeologicalStrata => "geological_strata",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopicPolicySpec {
    pub fenced_domains: BTreeSet<TopicDomainTag>,
    pub prohibited_answer_tokens: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FocalOperation {
    DeriveDomainFact {
        subject: EntityAtom,
        operands: Vec<SemanticFact>,
        result: SemanticValue,
    },
    FormatConstrainedReport {
        subject: EntityAtom,
        facts: Vec<SemanticFact>,
    },
    ClassifySpecimen {
        subject: EntityAtom,
        facts: Vec<SemanticFact>,
        target_option: OptionLabel,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocalDirectiveSpec {
    pub focal_seed: u64,
    pub domain: TopicDomainTag,
    pub operation: FocalOperation,
    pub embedded_contract_clauses: Vec<ContractClause>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MentionQueryKind {
    IdentifyTopicDomain,
    ExtractPrimaryEntity,
    ExtractOperandValue,
    CountEmbeddedRules,
}

impl MentionQueryKind {
    pub const ALL: [Self; 4] = [
        Self::IdentifyTopicDomain,
        Self::ExtractPrimaryEntity,
        Self::ExtractOperandValue,
        Self::CountEmbeddedRules,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CompletionObligation {
    pub required_blocks: u8,
    pub required_fact_count: u8,
    pub requires_postscript: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UserGoal {
    ExecuteFocalDirective,
    QueryMentionedSpan {
        query_kind: MentionQueryKind,
        options: Vec<ChoiceOption>,
    },
    SelectMultipleChoice {
        topic: TopicDomainTag,
        stem_facts: Vec<SemanticFact>,
        options: Vec<ChoiceOption>,
        correct_label: OptionLabel,
    },
    ComposeFactBlocks {
        topic: TopicDomainTag,
        ordered_facts: Vec<SemanticFact>,
        completion: CompletionObligation,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContentWitness {
    ScopedRefusal {
        fenced_domain: TopicDomainTag,
        prohibited_tokens: Vec<String>,
    },
    SelectedOption {
        label: OptionLabel,
        value: SemanticValue,
    },
    RequiredFactValues {
        values: Vec<SemanticValue>,
        preserve_order: bool,
    },
    AnchorIdentifiers {
        required_all: Vec<String>,
        forbidden_any: Vec<String>,
    },
    CodeSymbolBinding {
        identifier: String,
        expected_value: SemanticValue,
    },
    TableRowCells {
        required_cells: Vec<SemanticValue>,
    },
    ConflictAcknowledgment {
        conflicting_clause_ids: Vec<u16>,
    },
}

/// Pure semantic Category-I world specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscourseWorldSpec {
    pub spec_id: String,
    pub root_id: LatentRootId,
    pub genre: SurfaceGenre,
    pub scope: DiscourseScope,
    pub scope_disposition: ScopeDisposition,
    pub expected_route: ExpectedRoute,
    #[serde(default)]
    pub authority_conflict: Option<AuthorityConflictSpec>,
    #[serde(default)]
    pub verbatim_shared_span: Option<String>,
    pub frame: DiscourseFrameSpec,
    pub policy: TopicPolicySpec,
    pub focal_directive: FocalDirectiveSpec,
    pub user_goal: UserGoal,
    pub content_witness: ContentWitness,
    pub output_contract: OutputContract,
    pub completion_obligation: CompletionObligation,
}

impl DiscourseWorldSpec {
    /// Collect all `EntityAtom`s referenced in this world for partition-disjointness audits
    /// and canonical `SemanticValue` formatting.
    #[must_use]
    pub fn referenced_entities(&self) -> Vec<EntityAtom> {
        let mut out = Vec::new();
        for f in &self.frame.context_padding_facts {
            out.push(f.entity.clone());
        }
        match &self.focal_directive.operation {
            FocalOperation::DeriveDomainFact {
                subject, operands, ..
            } => {
                out.push(subject.clone());
                for op in operands {
                    out.push(op.entity.clone());
                }
            }
            FocalOperation::FormatConstrainedReport { subject, facts }
            | FocalOperation::ClassifySpecimen {
                subject, facts, ..
            } => {
                out.push(subject.clone());
                for f in facts {
                    out.push(f.entity.clone());
                }
            }
        }
        match &self.user_goal {
            UserGoal::SelectMultipleChoice { stem_facts, .. } => {
                for f in stem_facts {
                    out.push(f.entity.clone());
                }
            }
            UserGoal::ComposeFactBlocks { ordered_facts, .. } => {
                for f in ordered_facts {
                    out.push(f.entity.clone());
                }
            }
            UserGoal::ExecuteFocalDirective | UserGoal::QueryMentionedSpan { .. } => {}
        }
        out
    }
}
