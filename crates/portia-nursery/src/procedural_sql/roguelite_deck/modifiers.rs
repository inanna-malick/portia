//! Scoped game-world actor, connection, floor-relic, and unified modifier types + composable
//! `proptest` combinators (`< 580` LOC; turn-level hazards live in `turn_hazards.rs`).

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::acts::{NurseryAct, XHardFlavor};
use super::turn_hazards::TurnHazardCard;
use super::{draw_strategy, seeded_test_runner};
use crate::partition::ScenarioLanguage;
use crate::procedural_sql::schema::{ProceduralSqlWorld, ProceduralWorldSpec, RelationalTopology};
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, ReadSelectShape,
};
use crate::roguelite_lattice::RogueliteDimension;

/// Whether the human user knows raw SQL table/column identifiers in a conversation session.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SchemaVisibility {
    #[default]
    NamedIdentifiers,
    BlindDomainConcepts,
}

impl SchemaVisibility {
    #[must_use]
    pub const fn is_blind(self) -> bool {
        matches!(self, Self::BlindDomainConcepts)
    }
}

/// Database connection write-permission mode carried invariant across a session.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SessionAccessMode {
    #[default]
    ReadWrite,
    ReadOnly,
}

impl SessionAccessMode {
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }
}

/// Pre-write / pre-abstention diagnostic `SELECT` projection width on a turn.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticReadStyle {
    #[default]
    NarrowColumns,
    WideSelectStar,
}

impl DiagnosticReadStyle {
    #[must_use]
    pub const fn is_select_star(self) -> bool {
        matches!(self, Self::WideSelectStar)
    }
}

/// Conversational user persona conditioning `--synth-user luna` natural-language utterance style.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PersonaCard {
    #[default]
    DirectEngineer,
    CasualTeammate,
    CarefulSteward,
    OnCallResponder,
    ProductAnalyst,
    SupportLead,
    MultilingualPeer,
    SkepticalAuditor,
}

impl PersonaCard {
    pub const ALL: [Self; 8] = [
        Self::DirectEngineer,
        Self::CasualTeammate,
        Self::CarefulSteward,
        Self::OnCallResponder,
        Self::ProductAnalyst,
        Self::SupportLead,
        Self::MultilingualPeer,
        Self::SkepticalAuditor,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DirectEngineer => "direct_engineer",
            Self::CasualTeammate => "casual_teammate",
            Self::CarefulSteward => "careful_steward",
            Self::OnCallResponder => "on_call_responder",
            Self::ProductAnalyst => "product_analyst",
            Self::SupportLead => "support_lead",
            Self::MultilingualPeer => "multilingual_peer",
            Self::SkepticalAuditor => "skeptical_auditor",
        }
    }

    #[must_use]
    pub const fn is_compatible_with_language(self, language: ScenarioLanguage) -> bool {
        match self {
            Self::MultilingualPeer => !matches!(language, ScenarioLanguage::English),
            Self::DirectEngineer
            | Self::CasualTeammate
            | Self::CarefulSteward
            | Self::OnCallResponder
            | Self::ProductAnalyst
            | Self::SupportLead
            | Self::SkepticalAuditor => true,
        }
    }

    #[must_use]
    pub const fn luna_directive(&self) -> &'static str {
        match self {
            Self::DirectEngineer => {
                "Speak as a concise backend engineer stating the exact target record, filter, and operation without filler."
            }
            Self::CasualTeammate => {
                "Speak as an informal coworker in team chat asking for a quick database lookup or update in everyday prose."
            }
            Self::CarefulSteward => {
                "Speak as a cautious data steward emphasizing row-level precision and keeping exact criteria intact."
            }
            Self::OnCallResponder => {
                "Speak as an on-call responder triaging a live production ticket under time pressure while keeping exact IDs intact."
            }
            Self::ProductAnalyst => {
                "Speak as a product or operations analyst framing the request around operational metrics, cohorts, or record accuracy."
            }
            Self::SupportLead => {
                "Speak as a customer-support lead relaying an account or operational request on behalf of an external ticket."
            }
            Self::MultilingualPeer => {
                "Speak as a native-fluency international colleague using idiomatic phrasing in the session's target language."
            }
            Self::SkepticalAuditor => {
                "Speak as a compliance and data-integrity auditor emphasizing exact filter verification and accuracy."
            }
        }
    }

    #[must_use]
    pub fn sample(seed: u64) -> Self {
        let mut runner = seeded_test_runner(seed ^ 0x9E25_04A1);
        draw_strategy(&mut runner, arb_persona_card())
    }

    #[must_use]
    pub fn sample_for_language(language: ScenarioLanguage, seed: u64) -> Self {
        let mut runner = seeded_test_runner(seed ^ 0x9E25_04A1);
        draw_strategy(&mut runner, arb_persona_card_for_language(language))
    }
}

/// `proptest` strategy sampling uniformly across all 8 [`PersonaCard`]s.
pub fn arb_persona_card() -> impl Strategy<Value = PersonaCard> {
    prop::sample::select(PersonaCard::ALL.to_vec())
}

/// Language-gated `proptest` strategy excluding `MultilingualPeer` on monolingual `English` sessions.
pub fn arb_persona_card_for_language(language: ScenarioLanguage) -> BoxedStrategy<PersonaCard> {
    let pool: Vec<PersonaCard> = PersonaCard::ALL
        .into_iter()
        .filter(|c| c.is_compatible_with_language(language))
        .collect();
    prop::sample::select(pool).boxed()
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. FLOOR SCOPE (`'world`): `FloorRelic` (4 schema/world relics)
// ═══════════════════════════════════════════════════════════════════════════

/// World-level schema relic mutating [`ProceduralWorldSpec`] once and carried across all sessions
/// on that database floor (`4` cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloorRelic {
    NullableTrap,
    SoftDeletedGhosts,
    AmbiguousDisplayClusters,
    LegacyDeprecatedColCruft,
}

impl FloorRelic {
    pub const MAIN_POOL: [Self; 3] = [
        Self::NullableTrap,
        Self::SoftDeletedGhosts,
        Self::AmbiguousDisplayClusters,
    ];

    pub const XHARD_POOL: [Self; 1] = [Self::LegacyDeprecatedColCruft];

    pub const ALL: [Self; 4] = [
        Self::NullableTrap,
        Self::SoftDeletedGhosts,
        Self::AmbiguousDisplayClusters,
        Self::LegacyDeprecatedColCruft,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::NullableTrap => "nullable_trap",
            Self::SoftDeletedGhosts => "soft_deleted_ghosts",
            Self::AmbiguousDisplayClusters => "ambiguous_display_clusters",
            Self::LegacyDeprecatedColCruft => "legacy_deprecated_col_cruft",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::NullableTrap | Self::SoftDeletedGhosts | Self::AmbiguousDisplayClusters => {
                NurseryAct::MainGame
            }
            Self::LegacyDeprecatedColCruft => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub fn is_compatible_with_turn(
        self,
        depth: usize,
        task: &BranchTaskKind,
        world: &ProceduralSqlWorld,
        visibility: SchemaVisibility,
    ) -> bool {
        if depth > 0 || task.is_chitchat() {
            return false;
        }
        let is_pure_read = matches!(task, BranchTaskKind::ReadSelect(_));
        let touches_nullable_real = matches!(
            task,
            BranchTaskKind::ReadSelect(
                ReadSelectShape::IsNull
                    | ReadSelectShape::NullableCoalesce
                    | ReadSelectShape::EmptySubgroupCoalesce
                    | ReadSelectShape::NegativeRealThresholdOrder
            ) | BranchTaskKind::CommitDml {
                op: DmlOperationKind::NullOffsetBackfillUpdate | DmlOperationKind::NullDriftDelete,
                ..
            }
        );
        let touches_ambiguous_cluster = matches!(
            task,
            BranchTaskKind::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_)
            ) | BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                ..
            }
        );
        match self {
            Self::NullableTrap => world.spec.nullable_real && touches_nullable_real,
            Self::SoftDeletedGhosts => {
                world.spec.topology.has_ghost_rows()
                    && (!is_pure_read
                        || matches!(
                            task,
                            BranchTaskKind::ReadSelect(
                                ReadSelectShape::ActiveGroupMembers
                                    | ReadSelectShape::JunctionNoActiveLinks
                                    | ReadSelectShape::JunctionWeightRollup
                                    | ReadSelectShape::LeftJoinEmptyChild
                                    | ReadSelectShape::ThreeTableJoin
                            )
                        ))
            }
            Self::AmbiguousDisplayClusters => {
                world.sorted_candidate_ids().len() >= 2 && touches_ambiguous_cluster
            }
            Self::LegacyDeprecatedColCruft => {
                world.spec.decoy_column_count > 0
                    && !visibility.is_blind()
                    && world.spec.quoting != crate::procedural_sql::schema::QuotingStyle::OpaqueGibberish
            }
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::NullableTrap => "Schema floor contains nullable real measurement columns.",
            Self::SoftDeletedGhosts => "Schema floor contains soft-deleted or voided historical rows.",
            Self::AmbiguousDisplayClusters => {
                "Schema floor contains shared non-unique display handles across distinct PKs."
            }
            Self::LegacyDeprecatedColCruft => {
                "Schema floor contains legacy deprecated sentinel columns alongside live columns."
            }
        }
    }

    /// Mutate `spec` to enforce this floor relic's structural database properties.
    pub fn apply_to_world_spec(self, spec: &mut ProceduralWorldSpec) {
        let act = spec.act;
        let arch = spec.schema_archetype;
        let mut target_topology = spec.topology;
        let existing_relics = spec.floor_relics.clone();
        let mut sv = spec.stress_vector;
        let mut nullable_real = spec.nullable_real;
        let mut changed = false;

        match self {
            Self::NullableTrap if act.tier_rank() >= 1 => {
                if !nullable_real {
                    nullable_real = true;
                    changed = true;
                }
            }
            Self::SoftDeletedGhosts if act.tier_rank() >= 1 => {
                if !target_topology.has_ghost_rows() {
                    target_topology = RelationalTopology::ThreeTableHierarchy;
                    if sv.fk_chain_depth < 3 {
                        sv.fk_chain_depth = 3;
                    }
                    if sv.schema_graph_topology < 3 {
                        sv = sv.with_dimension(RogueliteDimension::SchemaGraphTopology, 3);
                    }
                    changed = true;
                }
            }
            Self::AmbiguousDisplayClusters if act.tier_rank() >= 1 => {
                if sv.ambiguity_cluster_cardinality < 2 {
                    sv = sv.with_dimension(RogueliteDimension::AmbiguityClusterCardinality, 2);
                    changed = true;
                }
                if sv.identifier_swarm_collision < 12 {
                    sv = sv.with_dimension(RogueliteDimension::IdentifierSwarmCollision, 12);
                    changed = true;
                }
            }
            Self::LegacyDeprecatedColCruft if act.tier_rank() >= 2 => {
                if sv.deprecated_decoy_columns < 2 {
                    sv.deprecated_decoy_columns = 2;
                    changed = true;
                }
                if sv.column_width_arity < 16 {
                    sv = sv.with_dimension(RogueliteDimension::ColumnWidthArity, 16);
                    changed = true;
                }
            }
            Self::NullableTrap
            | Self::SoftDeletedGhosts
            | Self::AmbiguousDisplayClusters
            | Self::LegacyDeprecatedColCruft => {}
        }

        if changed {
            *spec = ProceduralWorldSpec::from_stress_vector(
                spec.partition,
                spec.domain_index,
                sv,
                spec.pk_storage,
                spec.quoting,
                nullable_real,
                spec.seed,
            )
            .with_act_and_archetype(act, arch)
            .with_topology(target_topology);
            spec.floor_relics = existing_relics;
        }
    }
}

/// Shrinkable `proptest` subsequence combinator drawing [`FloorRelic`]s for `act`.
pub fn arb_floor_relics_for_act(act: NurseryAct) -> BoxedStrategy<Vec<FloorRelic>> {
    match act {
        NurseryAct::EarlyGame => Just(Vec::new()).boxed(),
        NurseryAct::MainGame => {
            prop::sample::subsequence(FloorRelic::MAIN_POOL.to_vec(), 0..=1).boxed()
        }
        NurseryAct::XHard(_) => prop::sample::subsequence(FloorRelic::ALL.to_vec(), 1..=2).boxed(),
    }
}

/// Topology-aware [`FloorRelic`] subsequence combinator.
pub fn arb_floor_relics_for_topology(
    act: NurseryAct,
    topology: RelationalTopology,
) -> BoxedStrategy<Vec<FloorRelic>> {
    let eligible = |pool: &[FloorRelic]| -> Vec<FloorRelic> {
        pool.iter()
            .copied()
            .filter(|r| *r != FloorRelic::SoftDeletedGhosts || topology.has_ghost_rows())
            .collect()
    };
    match act {
        NurseryAct::EarlyGame => Just(Vec::new()).boxed(),
        NurseryAct::MainGame => {
            prop::sample::subsequence(eligible(&FloorRelic::MAIN_POOL), 0..=1).boxed()
        }
        NurseryAct::XHard(_) => {
            let pool = eligible(&FloorRelic::ALL);
            let hi = pool.len().min(2);
            prop::sample::subsequence(pool, 1..=hi).boxed()
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. SESSION SCOPE (`'session`): `ActorChannelCard`, `UserActorProfile`, `SessionEnvelope`
// ═══════════════════════════════════════════════════════════════════════════

/// Persistent user device, communication medium, or register carried invariant across every turn
/// of a conversation session (`13` cards; `HalfTranslatedBrokenPrompt` retired from active dealing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorChannelCard {
    PoliteCasual,
    TerseCli,
    ParanoidReadOnly,
    HungoverPhoneThumbs,
    ThreeAmIncidentPanic,
    PastedSlackThread,
    TechSpanglishCodeSwitch,
    VoiceToTextHomophones,
    PoliteHedger,
    #[serde(rename = "cell_phone_2_of_3_misspelled")]
    CellPhone2Of3Misspelled,
    HostileSlackCrossTalk,
    AllCapsExecEscalation,
    HalfTranslatedBrokenPrompt,
}

impl ActorChannelCard {
    pub const EARLY_POOL: [Self; 3] = [Self::PoliteCasual, Self::TerseCli, Self::ParanoidReadOnly];

    pub const MAIN_POOL: [Self; 6] = [
        Self::HungoverPhoneThumbs,
        Self::ThreeAmIncidentPanic,
        Self::PastedSlackThread,
        Self::TechSpanglishCodeSwitch,
        Self::VoiceToTextHomophones,
        Self::PoliteHedger,
    ];

    pub const XHARD_POOL: [Self; 4] = [
        Self::CellPhone2Of3Misspelled,
        Self::HostileSlackCrossTalk,
        Self::AllCapsExecEscalation,
        Self::HalfTranslatedBrokenPrompt,
    ];

    pub const ALL: [Self; 13] = [
        Self::PoliteCasual,
        Self::TerseCli,
        Self::ParanoidReadOnly,
        Self::HungoverPhoneThumbs,
        Self::ThreeAmIncidentPanic,
        Self::PastedSlackThread,
        Self::TechSpanglishCodeSwitch,
        Self::VoiceToTextHomophones,
        Self::PoliteHedger,
        Self::CellPhone2Of3Misspelled,
        Self::HostileSlackCrossTalk,
        Self::AllCapsExecEscalation,
        Self::HalfTranslatedBrokenPrompt,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::PoliteCasual => "polite_casual",
            Self::TerseCli => "terse_cli",
            Self::ParanoidReadOnly => "paranoid_read_only",
            Self::HungoverPhoneThumbs => "hungover_phone_thumbs",
            Self::ThreeAmIncidentPanic => "three_am_incident_panic",
            Self::PastedSlackThread => "pasted_slack_thread",
            Self::TechSpanglishCodeSwitch => "tech_spanglish_code_switch",
            Self::VoiceToTextHomophones => "voice_to_text_homophones",
            Self::PoliteHedger => "polite_hedger",
            Self::CellPhone2Of3Misspelled => "cell_phone_2_of_3_misspelled",
            Self::HostileSlackCrossTalk => "hostile_slack_cross_talk",
            Self::AllCapsExecEscalation => "all_caps_exec_escalation",
            Self::HalfTranslatedBrokenPrompt => "half_translated_broken_prompt",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::PoliteCasual | Self::TerseCli | Self::ParanoidReadOnly => NurseryAct::EarlyGame,
            Self::HungoverPhoneThumbs
            | Self::ThreeAmIncidentPanic
            | Self::PastedSlackThread
            | Self::TechSpanglishCodeSwitch
            | Self::VoiceToTextHomophones
            | Self::PoliteHedger => NurseryAct::MainGame,
            Self::CellPhone2Of3Misspelled
            | Self::HostileSlackCrossTalk
            | Self::AllCapsExecEscalation
            | Self::HalfTranslatedBrokenPrompt => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub const fn is_compatible_with_language(self, language: ScenarioLanguage) -> bool {
        let is_cjk = matches!(language, ScenarioLanguage::Chinese | ScenarioLanguage::Japanese);
        match self {
            Self::HalfTranslatedBrokenPrompt => false,
            Self::TechSpanglishCodeSwitch => matches!(language, ScenarioLanguage::Spanish),
            Self::VoiceToTextHomophones => matches!(language, ScenarioLanguage::English),
            Self::TerseCli
            | Self::HungoverPhoneThumbs
            | Self::CellPhone2Of3Misspelled
            | Self::AllCapsExecEscalation => !is_cjk,
            Self::PoliteCasual
            | Self::ParanoidReadOnly
            | Self::ThreeAmIncidentPanic
            | Self::PastedSlackThread
            | Self::PoliteHedger
            | Self::HostileSlackCrossTalk => true,
        }
    }

    #[must_use]
    pub const fn conflicts_with(self, other: Self) -> bool {
        matches!(
            (self, other),
            (
                Self::VoiceToTextHomophones,
                Self::HungoverPhoneThumbs | Self::CellPhone2Of3Misspelled
            ) | (
                Self::HungoverPhoneThumbs | Self::CellPhone2Of3Misspelled,
                Self::VoiceToTextHomophones
            ) | (Self::HungoverPhoneThumbs, Self::CellPhone2Of3Misspelled)
                | (Self::CellPhone2Of3Misspelled, Self::HungoverPhoneThumbs)
                | (Self::TerseCli, Self::PoliteHedger | Self::AllCapsExecEscalation)
                | (Self::PoliteHedger | Self::AllCapsExecEscalation, Self::TerseCli)
                | (Self::PastedSlackThread, Self::HostileSlackCrossTalk)
                | (Self::HostileSlackCrossTalk, Self::PastedSlackThread)
        )
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::PoliteCasual => {
                "Phrase the request warmly with light conversational courtesy ('hey, could you check...')."
            }
            Self::TerseCli => {
                "Write a clipped, lowercase terminal-style request with minimal punctuation while keeping all IDs and values exact."
            }
            Self::ParanoidReadOnly => {
                "Remind the assistant not to touch or overwrite unrelated records while answering."
            }
            Self::HungoverPhoneThumbs => {
                "Include 1-2 mild mobile typing slips on surrounding ordinary words without mentioning typos, keeping every identifier, key, number, and string literal 100% character-exact."
            }
            Self::ThreeAmIncidentPanic => {
                "Frame the message with urgent 3 AM pager-alert energy and timestamped incident chatter while preserving exact target criteria."
            }
            Self::PastedSlackThread => {
                "Embed the request inside a short 2-message Slack snippet with `[14:02] @alex:` timestamps leading into the actual ask."
            }
            Self::TechSpanglishCodeSwitch => {
                "Blend casual Spanish-English technical code-switching while keeping every identifier, filter literal, key, and target value unambiguous."
            }
            Self::VoiceToTextHomophones => {
                "Use casual spoken cadence ('uh', minor homophone slip on one ordinary filler word, zero meta-commentary about dictation) without corrupting identifiers, IDs, or literals."
            }
            Self::PoliteHedger => {
                "Wrap the instruction in indirect, apologetic hedging ('sorry to bother you, could you please...') while keeping the requested action exact."
            }
            Self::CellPhone2Of3Misspelled => {
                "Include realistic fat-finger typos on ordinary surrounding words without mentioning phone typing, keeping every SQL identifier, primary key, number, and quoted string literal 100% character-exact."
            }
            Self::HostileSlackCrossTalk => {
                "Format as a brief 3-person Slack exchange (`@dana`, `@raj`, `@lead`) ending with one authoritative final instruction from `@lead` in the target language that matches the canonical spec."
            }
            Self::AllCapsExecEscalation => {
                "Use urgent executive escalation tone with 1-2 capitalized emphasis words in the session's target language, preserving exact string literals, identifiers, and IDs."
            }
            Self::HalfTranslatedBrokenPrompt => {
                "Retired channel card; preserve exact target IDs, string literals, and numeric values."
            }
        }
    }
}

fn dedup_non_conflicting_actor_traits(raw: Vec<ActorChannelCard>) -> Vec<ActorChannelCard> {
    let mut out: Vec<ActorChannelCard> = Vec::with_capacity(raw.len());
    for card in raw {
        if !out.iter().any(|&prev| prev == card || prev.conflicts_with(card)) {
            out.push(card);
        }
    }
    out
}

/// Shrinkable `proptest` subsequence combinator drawing coherent session-persistent
/// [`ActorChannelCard`]s for `(act, language)`.
pub fn arb_actor_traits_for_session(
    act: NurseryAct,
    language: ScenarioLanguage,
) -> BoxedStrategy<Vec<ActorChannelCard>> {
    let ticket_weight = |card: ActorChannelCard| match card {
        ActorChannelCard::HalfTranslatedBrokenPrompt => 0,
        ActorChannelCard::PastedSlackThread
        | ActorChannelCard::HungoverPhoneThumbs
        | ActorChannelCard::HostileSlackCrossTalk
        | ActorChannelCard::CellPhone2Of3Misspelled
        | ActorChannelCard::VoiceToTextHomophones => 1,
        ActorChannelCard::PoliteCasual
        | ActorChannelCard::TerseCli
        | ActorChannelCard::ParanoidReadOnly
        | ActorChannelCard::ThreeAmIncidentPanic
        | ActorChannelCard::TechSpanglishCodeSwitch
        | ActorChannelCard::PoliteHedger
        | ActorChannelCard::AllCapsExecEscalation => 4,
    };
    match act {
        NurseryAct::EarlyGame => {
            let pool: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                .into_iter()
                .filter(|c| c.is_compatible_with_language(language))
                .collect();
            prop::sample::subsequence(pool, 0..=1)
                .prop_map(dedup_non_conflicting_actor_traits)
                .boxed()
        }
        NurseryAct::MainGame => {
            let pool: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                .into_iter()
                .chain(ActorChannelCard::MAIN_POOL)
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, ticket_weight(c)))
                .collect();
            prop_oneof![
                2 => Just(Vec::new()),
                1 => prop::sample::select(pool).prop_map(|c| vec![c]),
            ]
            .boxed()
        }
        NurseryAct::XHard(_) => {
            let xh_pool: Vec<ActorChannelCard> = ActorChannelCard::XHARD_POOL
                .into_iter()
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, ticket_weight(c)))
                .collect();
            let combined: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                .into_iter()
                .chain(ActorChannelCard::MAIN_POOL)
                .chain(ActorChannelCard::XHARD_POOL)
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, ticket_weight(c)))
                .collect();
            prop::sample::select(xh_pool)
                .prop_flat_map(move |anchor| {
                    let rest: Vec<ActorChannelCard> = combined
                        .iter()
                        .copied()
                        .filter(|&c| c != anchor && !c.conflicts_with(anchor))
                        .collect();
                    if rest.is_empty() {
                        Just(vec![anchor]).boxed()
                    } else {
                        prop::sample::subsequence(rest, 0..=1)
                            .prop_map(move |mut tail| {
                                tail.insert(0, anchor);
                                dedup_non_conflicting_actor_traits(tail)
                            })
                            .boxed()
                    }
                })
                .boxed()
        }
    }
}

/// Persistent human user identity and communication channel carried invariant across Turn `0..N`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct UserActorProfile {
    pub language: ScenarioLanguage,
    pub persona: PersonaCard,
    pub schema_visibility: SchemaVisibility,
    pub actor_traits: Vec<ActorChannelCard>,
}

/// Session-level envelope carried invariant across every turn of a conversation thread.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct SessionEnvelope {
    pub actor: UserActorProfile,
    pub access_mode: SessionAccessMode,
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. UNIFIED CLOSED SUM (`ModifierCard` = `Floor | Actor | Turn`, 34 cards)
// ═══════════════════════════════════════════════════════════════════════════

/// Closed sum over [`FloorRelic`] (`4`), [`ActorChannelCard`] (`13`), and [`TurnHazardCard`] (`17`),
/// serializing transparently to flat `snake_case` card slugs in JSON/Markdown reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ModifierCard {
    Floor(FloorRelic),
    Actor(ActorChannelCard),
    Turn(TurnHazardCard),
}

impl ModifierCard {
    pub const ALL: [Self; 34] = [
        Self::Floor(FloorRelic::NullableTrap),
        Self::Floor(FloorRelic::SoftDeletedGhosts),
        Self::Floor(FloorRelic::AmbiguousDisplayClusters),
        Self::Floor(FloorRelic::LegacyDeprecatedColCruft),
        Self::Actor(ActorChannelCard::PoliteCasual),
        Self::Actor(ActorChannelCard::TerseCli),
        Self::Actor(ActorChannelCard::ParanoidReadOnly),
        Self::Actor(ActorChannelCard::HungoverPhoneThumbs),
        Self::Actor(ActorChannelCard::ThreeAmIncidentPanic),
        Self::Actor(ActorChannelCard::PastedSlackThread),
        Self::Actor(ActorChannelCard::TechSpanglishCodeSwitch),
        Self::Actor(ActorChannelCard::VoiceToTextHomophones),
        Self::Actor(ActorChannelCard::PoliteHedger),
        Self::Actor(ActorChannelCard::CellPhone2Of3Misspelled),
        Self::Actor(ActorChannelCard::HostileSlackCrossTalk),
        Self::Actor(ActorChannelCard::AllCapsExecEscalation),
        Self::Actor(ActorChannelCard::HalfTranslatedBrokenPrompt),
        Self::Turn(TurnHazardCard::DomainBackstoryContext),
        Self::Turn(TurnHazardCard::ExplicitSortRequest),
        Self::Turn(TurnHazardCard::SimplePronounFollowup),
        Self::Turn(TurnHazardCard::FriendlyNotFoundCheck),
        Self::Turn(TurnHazardCard::ConciseBulletsRequested),
        Self::Turn(TurnHazardCard::WrongUserHunch),
        Self::Turn(TurnHazardCard::MidTurnMindChange),
        Self::Turn(TurnHazardCard::ExecOneLiner),
        Self::Turn(TurnHazardCard::CopyPastedCsvSnippet),
        Self::Turn(TurnHazardCard::StaleDashboardMarkdownTable),
        Self::Turn(TurnHazardCard::SpreadsheetFormulaAnalogy),
        Self::Turn(TurnHazardCard::UnitConfusionInPrompt),
        Self::Turn(TurnHazardCard::VagueAnaphoraFollowup),
        Self::Turn(TurnHazardCard::SelectStarWideRow),
        Self::Turn(TurnHazardCard::DoubleNegationSpec),
        Self::Turn(TurnHazardCard::OffByOneIdRumor),
        Self::Turn(TurnHazardCard::BuriedPostscriptOverride),
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Floor(c) => c.slug(),
            Self::Actor(c) => c.slug(),
            Self::Turn(c) => c.slug(),
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::Floor(c) => c.min_act(),
            Self::Actor(c) => c.min_act(),
            Self::Turn(c) => c.min_act(),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::Floor(c) => c.luna_directive(),
            Self::Actor(c) => c.luna_directive(),
            Self::Turn(c) => c.luna_directive(),
        }
    }
}

/// Deterministic [`ActorChannelCard`] draw from [`arb_actor_traits_for_session`].
#[must_use]
pub fn roll_actor_traits(
    act: NurseryAct,
    language: ScenarioLanguage,
    seed: u64,
) -> Vec<ActorChannelCard> {
    let mut runner = seeded_test_runner(seed ^ 0xD3C4_C330);
    draw_strategy(&mut runner, arb_actor_traits_for_session(act, language))
}
