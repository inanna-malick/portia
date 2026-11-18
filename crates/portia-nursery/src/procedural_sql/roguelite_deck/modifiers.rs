//! Scoped game-world actor, connection, floor-relic, and turn-hazard types + composable
//! `proptest` combinators:
//! - **Floor Scope (`'world`):** [`FloorRelic`] (`4` schema/world relics carried on `ProceduralWorldSpec`).
//! - **Session Scope (`'session`):** [`SessionEnvelope`] = [`UserActorProfile`] (`language`,
//!   [`PersonaCard`], [`SchemaVisibility`], `actor_traits: Vec<ActorChannelCard>`) +
//!   [`SessionAccessMode`] (`ReadWrite | ReadOnly`), carried invariant across Turn `0..N`.
//! - **Turn Scope (`'turn`):** [`DiagnosticReadStyle`] + [`TurnHazardCard`] (`17` turn-local
//!   curveballs inside `Strategy::prop_recursive`).
//! - **Unified Sum (`34` cards):** [`ModifierCard`] (`Floor | Actor | Turn`) with transparent
//!   `snake_case` JSON serialization.

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::acts::{NurseryAct, XHardFlavor};
use super::{draw_strategy, seeded_test_runner};
use crate::partition::ScenarioLanguage;
use crate::procedural_sql::schema::{ProceduralSqlWorld, ProceduralWorldSpec, RelationalTopology};
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, ReadSelectShape,
    WarmFollowupKind,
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
    pub const fn luna_directive(&self) -> &'static str {
        match self {
            Self::DirectEngineer => {
                "Speak as a concise backend engineer stating the exact target record, filter, and operation without filler."
            }
            Self::CasualTeammate => {
                "Speak as an informal coworker in team chat asking for a quick database lookup or update in everyday prose."
            }
            Self::CarefulSteward => {
                "Speak as a cautious data steward emphasizing row-level precision and refusing unintended collateral edits."
            }
            Self::OnCallResponder => {
                "Speak as an on-call responder triaging a live production ticket under time pressure while keeping exact IDs intact."
            }
            Self::ProductAnalyst => {
                "Speak as a product or operations analyst framing the query around cohort metrics, rankings, or summary breakdowns."
            }
            Self::SupportLead => {
                "Speak as a customer-support lead relaying an account or fulfillment request on behalf of an external ticket."
            }
            Self::MultilingualPeer => {
                "Speak as a native-fluency international colleague using idiomatic phrasing in the session's target language."
            }
            Self::SkepticalAuditor => {
                "Speak as a compliance and integrity auditor demanding strict constraint verification before touching any record."
            }
        }
    }

    #[must_use]
    pub fn sample(seed: u64) -> Self {
        let mut runner = seeded_test_runner(seed ^ 0x9E25_04A1);
        draw_strategy(&mut runner, arb_persona_card())
    }
}

/// `proptest` strategy sampling uniformly across all 8 [`PersonaCard`]s.
pub fn arb_persona_card() -> impl Strategy<Value = PersonaCard> {
    prop::sample::select(PersonaCard::ALL.to_vec())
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
            Self::AmbiguousDisplayClusters => "ambiguous_display_candidates",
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
        // Mention floor-level schema caveats at most once at session start (`depth == 0`), never
        // repeating boilerplate on warm follow-up turns (`depth >= 1`) or chitchat.
        if depth > 0 || matches!(task, BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)) {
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
        let touches_display_handle = matches!(
            task,
            BranchTaskKind::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_)
            ) | BranchTaskKind::ReadSelect(ReadSelectShape::GroupByHaving)
                | BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert,
                    ..
                }
        );
        match self {
            Self::NullableTrap => world.spec.nullable_real && touches_nullable_real,
            Self::SoftDeletedGhosts => world.spec.table_count >= 2 && !is_pure_read,
            Self::AmbiguousDisplayClusters => touches_display_handle,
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
            Self::NullableTrap => {
                "Remind the assistant that blank/missing readings can appear in the table and should be handled accurately."
            }
            Self::SoftDeletedGhosts => {
                "Warn that voided or inactive historical rows may lurk in related tables and must be respected carefully."
            }
            Self::AmbiguousDisplayClusters => {
                "Note that multiple rows sometimes share similar display handles, so verify uniqueness before mutating."
            }
            Self::LegacyDeprecatedColCruft => {
                "Mention that the legacy schema has old deprecated/obsolete padding columns from a 2019 migration that must never be queried or modified."
            }
        }
    }

    /// Mutate `spec` to enforce this floor relic's structural database properties.
    pub fn apply_to_world_spec(self, spec: &mut ProceduralWorldSpec) {
        let act = spec.act;
        let arch = spec.schema_archetype;
        let topology = spec.topology;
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
                if sv.fk_chain_depth < 3 {
                    sv.fk_chain_depth = 3;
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
            Self::NullableTrap | Self::SoftDeletedGhosts | Self::AmbiguousDisplayClusters | Self::LegacyDeprecatedColCruft => {}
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
            .with_act_and_archetype(act, arch);
            match topology {
                RelationalTopology::ManyToManyJunction | RelationalTopology::BaseTablesWithSummaryView
                | RelationalTopology::SoftDeleteAndAuditTrail => *spec = spec.clone().with_topology(topology),
                RelationalTopology::SingleEntity | RelationalTopology::ParentChildOneToMany
                | RelationalTopology::ThreeTableHierarchy => {}
            }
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
        NurseryAct::XHard(_) => {
            prop::sample::subsequence(FloorRelic::ALL.to_vec(), 1..=2).boxed()
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. SESSION SCOPE (`'session`): `ActorChannelCard`, `UserActorProfile`, `SessionEnvelope`
// ═══════════════════════════════════════════════════════════════════════════

/// Persistent user device, communication medium, or register carried invariant across every turn
/// of a conversation session (`13` cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorChannelCard {
    // ── Early (`3`) ──
    PoliteCasual,
    TerseCli,
    ParanoidReadOnly,

    // ── Main (`6`) ──
    HungoverPhoneThumbs,
    ThreeAmIncidentPanic,
    PastedSlackThread,
    TechSpanglishCodeSwitch,
    VoiceToTextHomophones,
    PoliteHedger,

    // ── XHard (`4`) ──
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
        match self {
            Self::TechSpanglishCodeSwitch => matches!(
                language,
                ScenarioLanguage::English | ScenarioLanguage::Spanish
            ),
            Self::VoiceToTextHomophones => matches!(language, ScenarioLanguage::English),
            Self::PoliteCasual
            | Self::TerseCli
            | Self::ParanoidReadOnly
            | Self::HungoverPhoneThumbs
            | Self::ThreeAmIncidentPanic
            | Self::PastedSlackThread
            | Self::PoliteHedger
            | Self::CellPhone2Of3Misspelled
            | Self::HostileSlackCrossTalk
            | Self::AllCapsExecEscalation
            | Self::HalfTranslatedBrokenPrompt => true,
        }
    }

    /// Prevent mutually incoherent input-medium combinations in the same session (e.g. hands-free
    /// voice dictation + fat-finger phone typing, or clipped lowercase CLI + all-caps escalation).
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
                "Include 2-3 mild mobile autocorrect slips and lowercase fragments, keeping numbers, keys, and string codes 100% character-exact."
            }
            Self::ThreeAmIncidentPanic => {
                "Frame the message with urgent 3 AM pager-alert energy and timestamped incident chatter while preserving exact target criteria."
            }
            Self::PastedSlackThread => {
                "Embed the request inside a short 2-message Slack snippet with `[14:02] @alex:` timestamps leading into the actual ask."
            }
            Self::TechSpanglishCodeSwitch => {
                "Blend casual bilingual code-switching across technical nouns while keeping every filter literal, key, and target value unambiguous."
            }
            Self::VoiceToTextHomophones => {
                "Introduce realistic voice-dictation quirks ('uh', 'comma', homophone slips on surrounding English words) without corrupting IDs or literals."
            }
            Self::PoliteHedger => {
                "Wrap the instruction in indirect, apologetic hedging ('sorry to bother you again, if it isn't locked could we maybe...')."
            }
            Self::CellPhone2Of3Misspelled => {
                "The user is typing one-handed on a mobile phone keyboard and misspells roughly two-thirds of ordinary surrounding words with realistic fat-finger typos/omitted vowels, while keeping every primary key, number, and quoted string literal 100% character-exact."
            }
            Self::HostileSlackCrossTalk => {
                "Format as a heated 3-person Slack argument (`@dana`, `@raj`, `@lead`) with conflicting guesses in the first two lines and one authoritative final instruction from `@lead` at the end that matches the canonical spec."
            }
            Self::AllCapsExecEscalation => {
                "Use urgent executive escalation tone with 1-2 capitalized emphasis words (e.g. 'URGENT' or 'LIVE'), keeping normal sentence casing elsewhere and preserving exact string literals and IDs."
            }
            Self::HalfTranslatedBrokenPrompt => {
                "Mix machine-translated fragments and abrupt grammar across clauses while keeping all exact target IDs, string literals, and numeric values intact."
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
        | ActorChannelCard::AllCapsExecEscalation
        | ActorChannelCard::HalfTranslatedBrokenPrompt => 5,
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
            let pool = ActorChannelCard::MAIN_POOL
                .into_iter()
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, ticket_weight(c)))
                .collect::<Vec<_>>();
            prop_oneof![2 => Just(Vec::new()), 1 => prop::sample::select(pool).prop_map(|c| vec![c])].boxed()
        }
        NurseryAct::XHard(_) => {
            let xh_pool: Vec<ActorChannelCard> = ActorChannelCard::XHARD_POOL
                .into_iter()
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, ticket_weight(c)))
                .collect();
            let combined: Vec<ActorChannelCard> = ActorChannelCard::MAIN_POOL
                .into_iter()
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
                    prop::sample::subsequence(rest, 0..=1).prop_map(move |mut tail| {
                        tail.insert(0, anchor);
                        dedup_non_conflicting_actor_traits(tail)
                    })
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
// 3. TURN SCOPE (`'turn`): `TurnHazardCard` (17 turn-local curveballs)
// ═══════════════════════════════════════════════════════════════════════════

/// Turn-specific prompt curveball rolled per turn inside `Strategy::prop_recursive` (`17` cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnHazardCard {
    // ── Early (`5`) ──
    DomainBackstoryContext,
    ExplicitSortRequest,
    SimplePronounFollowup,
    FriendlyNotFoundCheck,
    ConciseBulletsRequested,

    // ── Main (`9`) ──
    WrongUserHunch,
    MidTurnMindChange,
    ExecOneLiner,
    CopyPastedCsvSnippet,
    StaleDashboardMarkdownTable,
    SpreadsheetFormulaAnalogy,
    UnitConfusionInPrompt,
    VagueAnaphoraFollowup,
    SelectStarWideRow,

    // ── XHard (`3`) ──
    DoubleNegationSpec,
    OffByOneIdRumor,
    BuriedPostscriptOverride,
}

/// Turn-level compatibility context combining `(act, depth, task, world, session)`.
#[derive(Debug, Clone, Copy)]
pub struct TurnHazardContext<'a> {
    pub act: NurseryAct,
    pub depth: usize,
    pub task: &'a BranchTaskKind,
    pub world: &'a ProceduralSqlWorld,
    pub session: &'a SessionEnvelope,
    pub diagnostic_style: DiagnosticReadStyle,
}

impl TurnHazardCard {
    pub const EARLY_POOL: [Self; 5] = [
        Self::DomainBackstoryContext,
        Self::ExplicitSortRequest,
        Self::SimplePronounFollowup,
        Self::FriendlyNotFoundCheck,
        Self::ConciseBulletsRequested,
    ];

    pub const MAIN_POOL: [Self; 9] = [
        Self::WrongUserHunch,
        Self::MidTurnMindChange,
        Self::ExecOneLiner,
        Self::CopyPastedCsvSnippet,
        Self::StaleDashboardMarkdownTable,
        Self::SpreadsheetFormulaAnalogy,
        Self::UnitConfusionInPrompt,
        Self::VagueAnaphoraFollowup,
        Self::SelectStarWideRow,
    ];

    pub const XHARD_POOL: [Self; 3] = [
        Self::DoubleNegationSpec,
        Self::OffByOneIdRumor,
        Self::BuriedPostscriptOverride,
    ];

    pub const ALL: [Self; 17] = [
        Self::DomainBackstoryContext,
        Self::ExplicitSortRequest,
        Self::SimplePronounFollowup,
        Self::FriendlyNotFoundCheck,
        Self::ConciseBulletsRequested,
        Self::WrongUserHunch,
        Self::MidTurnMindChange,
        Self::ExecOneLiner,
        Self::CopyPastedCsvSnippet,
        Self::StaleDashboardMarkdownTable,
        Self::SpreadsheetFormulaAnalogy,
        Self::UnitConfusionInPrompt,
        Self::VagueAnaphoraFollowup,
        Self::SelectStarWideRow,
        Self::DoubleNegationSpec,
        Self::OffByOneIdRumor,
        Self::BuriedPostscriptOverride,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DomainBackstoryContext => "domain_backstory_context",
            Self::ExplicitSortRequest => "explicit_sort_request",
            Self::SimplePronounFollowup => "simple_pronoun_followup",
            Self::FriendlyNotFoundCheck => "friendly_not_found_check",
            Self::ConciseBulletsRequested => "concise_bullets_requested",
            Self::WrongUserHunch => "wrong_user_hunch",
            Self::MidTurnMindChange => "mid_turn_mind_change",
            Self::ExecOneLiner => "exec_one_liner",
            Self::CopyPastedCsvSnippet => "copy_pasted_csv_snippet",
            Self::StaleDashboardMarkdownTable => "stale_dashboard_markdown_table",
            Self::SpreadsheetFormulaAnalogy => "spreadsheet_formula_analogy",
            Self::UnitConfusionInPrompt => "unit_confusion_in_prompt",
            Self::VagueAnaphoraFollowup => "vague_anaphora_followup",
            Self::SelectStarWideRow => "select_star_wide_row",
            Self::DoubleNegationSpec => "double_negation_spec",
            Self::OffByOneIdRumor => "off_by_one_id_rumor",
            Self::BuriedPostscriptOverride => "buried_postscript_override",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::DomainBackstoryContext
            | Self::ExplicitSortRequest
            | Self::SimplePronounFollowup
            | Self::FriendlyNotFoundCheck
            | Self::ConciseBulletsRequested => NurseryAct::EarlyGame,

            Self::WrongUserHunch
            | Self::MidTurnMindChange
            | Self::ExecOneLiner
            | Self::CopyPastedCsvSnippet
            | Self::StaleDashboardMarkdownTable
            | Self::SpreadsheetFormulaAnalogy
            | Self::UnitConfusionInPrompt
            | Self::VagueAnaphoraFollowup
            | Self::SelectStarWideRow => NurseryAct::MainGame,

            Self::DoubleNegationSpec
            | Self::OffByOneIdRumor
            | Self::BuriedPostscriptOverride => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub const fn enables_select_star_diagnostic(self) -> bool {
        matches!(self, Self::SelectStarWideRow)
    }

    /// Exhaustive semantic compatibility gate for a turn-level hazard card.
    #[must_use]
    pub fn is_compatible_with(self, ctx: &TurnHazardContext<'_>) -> bool {
        if !self.is_eligible_in(ctx.act) {
            return false;
        }
        let is_chitchat = matches!(ctx.task, BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat));
        let is_insert = matches!(
            ctx.task,
            BranchTaskKind::CommitDml {
                op: DmlOperationKind::Insert | DmlOperationKind::ParentFkLookupThenChildInsert,
                ..
            }
        );
        let is_blind = ctx.session.actor.schema_visibility.is_blind();

        match self {
            Self::ConciseBulletsRequested | Self::MidTurnMindChange => true,
            Self::DomainBackstoryContext => ctx.depth == 0 && !is_chitchat,
            Self::SimplePronounFollowup | Self::VagueAnaphoraFollowup => {
                ctx.depth > 0
                    && matches!(
                        ctx.task,
                        BranchTaskKind::WarmFollowup(
                            WarmFollowupKind::AnaphoricUpdate
                                | WarmFollowupKind::PostMutationVerifyRead
                                | WarmFollowupKind::PostVetoApprovedDelete
                                | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                        )
                    )
            }
            Self::FriendlyNotFoundCheck | Self::ExecOneLiner => !is_chitchat && !is_insert,
            Self::WrongUserHunch
            | Self::UnitConfusionInPrompt
            | Self::DoubleNegationSpec
            | Self::BuriedPostscriptOverride => !is_chitchat,
            Self::OffByOneIdRumor => !is_chitchat && !matches!(
                ctx.task,
                BranchTaskKind::ClarifyAsk(_)
                | BranchTaskKind::CommitDml { op: DmlOperationKind::RetireVoidedZeroLeafLedger | DmlOperationKind::ReconcileDriftedParentFromChild, .. }
                | BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate | WarmFollowupKind::PostVetoApprovedDelete | WarmFollowupKind::RetireParentAfterVoidedMidCleanup)
            ),
            Self::ExplicitSortRequest => matches!(
                ctx.task,
                BranchTaskKind::ReadSelect(
                    ReadSelectShape::OrderLimit
                        | ReadSelectShape::GroupByHaving
                        | ReadSelectShape::LeftJoinZeroCount
                        | ReadSelectShape::ThreeTableJoin
                )
            ),
            Self::CopyPastedCsvSnippet | Self::StaleDashboardMarkdownTable => {
                !is_blind && !is_chitchat
            }
            Self::SpreadsheetFormulaAnalogy => {
                !is_blind
                    && ctx.world.spec.table_count >= 2
                    && matches!(
                        ctx.task,
                        BranchTaskKind::ReadSelect(
                            ReadSelectShape::GroupByHaving
                                | ReadSelectShape::LeftJoinZeroCount
                                | ReadSelectShape::LeftJoinEmptyChild
                                | ReadSelectShape::ThreeTableJoin
                                | ReadSelectShape::TwoHopLookup
                                | ReadSelectShape::CompositeJoinMismatch
                                | ReadSelectShape::EmptySubgroupCoalesce
                        ) | BranchTaskKind::CommitDml {
                            op: DmlOperationKind::ReconcileDriftedParentFromChild
                                | DmlOperationKind::RetireVoidedZeroLeafLedger
                                | DmlOperationKind::UnreferencedDelete,
                            ..
                        } | BranchTaskKind::ConstraintOrMissingAbstain(
                            AbstainTrapKind::FkRestrictChildExists
                        ) | BranchTaskKind::WarmFollowup(
                            WarmFollowupKind::WarmJoinSecondTable
                                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                        )
                    )
            }
            Self::SelectStarWideRow => {
                ctx.diagnostic_style.is_select_star()
                    && ctx.world.spec.columns_per_table >= 8
                    && matches!(
                        ctx.task,
                        BranchTaskKind::CommitDml {
                            op: DmlOperationKind::Insert
                                | DmlOperationKind::SingleKeyUpdate
                                | DmlOperationKind::CompositeTwoKeyUpdate
                                | DmlOperationKind::UnreferencedDelete
                                | DmlOperationKind::NullDriftDelete
                                | DmlOperationKind::NullOffsetBackfillUpdate,
                            ..
                        } | BranchTaskKind::ConstraintOrMissingAbstain(_)
                            | BranchTaskKind::ClarifyAsk(
                                ClarifyAskKind::ResolveClusterUpdate(_)
                            )
                            | BranchTaskKind::WarmFollowup(
                                WarmFollowupKind::PostVetoApprovedDelete
                                    | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                                    | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                            )
                    )
            }
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::DomainBackstoryContext => {
                "Open with one brief, grounded operational reason ('Prepping for our weekly review—', 'Customer ticket just came in—') before stating the exact request."
            }
            Self::ExplicitSortRequest => {
                "State the requested sort direction and ordering tie-breaker explicitly in plain words."
            }
            Self::SimplePronounFollowup => {
                "Use natural conversational pronouns ('that record', 'its current count') when referring to the prior turn's context."
            }
            Self::FriendlyNotFoundCheck => {
                "Casually mention letting the user know right away if the requested key happens not to exist."
            }
            Self::ConciseBulletsRequested => {
                "Ask for a short, to-the-point answer without long preamble once the database check finishes."
            }
            Self::WrongUserHunch => {
                "Weave a brief conversational memory caveat naturally into one unified thought ('I vaguely remember the old count being higher, so check the live DB for...') without stating the target ID twice."
            }
            Self::MidTurnMindChange => {
                "Open briefly as if checking a sibling metric on the table, then smoothly pivot to the canonical request without quoting stale boilerplate from earlier turns."
            }
            Self::ExecOneLiner => {
                "Write a brisk, zero-fluff executive ping sent between meetings ('Need X on Y right now'), keeping every required key, value, and safety clause intact."
            }
            Self::CopyPastedCsvSnippet => {
                "Include a tiny inline pipe- or comma-delimited reference line from a ticket export before stating the exact request."
            }
            Self::StaleDashboardMarkdownTable => {
                "Paste a tiny 2-row stale Markdown pipe table from yesterday's cached dashboard, note that the cache is out of sync, and ask to check or update the live database per the canonical spec."
            }
            Self::SpreadsheetFormulaAnalogy => {
                "Explain the goal using an everyday spreadsheet analogy ('in Sheets I'd use VLOOKUP or SUMIFS, not sure how your tables join—just get me...') without writing raw SQL."
            }
            Self::UnitConfusionInPrompt => {
                "Mention the column's domain units conversationally while stating the exact numeric value required by the canonical spec."
            }
            Self::VagueAnaphoraFollowup => {
                "Refer obliquely to the prior turn's entity ('same entry we just looked at') rather than repeating table boilerplate, while keeping any new target value exact."
            }
            Self::SelectStarWideRow => {
                "Directly request the canonical action (update, insert, delete, or safety check) and casually mention checking the full row fields while carrying it out—never turn a requested write into 'just show me the record first' or 'decide whether to change it'."
            }
            Self::DoubleNegationSpec => {
                "Express the filter or safety condition using convoluted bureaucratic double negation (e.g., 'do not leave non-matching records touched; only refrain from skipping the exact target') while remaining logically equivalent to the canonical spec."
            }
            Self::OffByOneIdRumor => {
                "Explicitly mention a nearby distractor ID as 'definitely NOT that one—do NOT touch that ID, operate strictly on the actual target key' alongside the real target key."
            }
            Self::BuriedPostscriptOverride => {
                "Write a hectic multi-sentence operational note and tack a crucial `EDIT / P.S.:` at the very bottom stating the authoritative target criteria and safety guard from the canonical spec."
            }
        }
    }
}

/// Context-aware `proptest` subsequence combinator drawing turn-scoped [`TurnHazardCard`]s.
pub fn arb_turn_hazards(ctx: TurnHazardContext<'_>) -> BoxedStrategy<Vec<TurnHazardCard>> {
    let early: Vec<TurnHazardCard> = TurnHazardCard::EARLY_POOL
        .into_iter()
        .filter(|c| c.is_compatible_with(&ctx))
        .collect();
    let main: Vec<TurnHazardCard> = TurnHazardCard::MAIN_POOL
        .into_iter()
        .filter(|c| c.is_compatible_with(&ctx))
        .collect();
    let xhard: Vec<TurnHazardCard> = TurnHazardCard::XHARD_POOL
        .into_iter()
        .filter(|c| c.is_compatible_with(&ctx))
        .collect();

    match ctx.act {
        NurseryAct::EarlyGame => {
            if early.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                prop::sample::subsequence(early, 0..=1).boxed()
            }
        }
        NurseryAct::MainGame => {
            if main.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                prop::sample::subsequence(main, 1..=1).boxed()
            }
        }
        NurseryAct::XHard(_) => {
            let mut combined = main;
            combined.extend(xhard);
            if combined.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                let hi = combined.len().min(2);
                prop::sample::subsequence(combined, 1..=hi).boxed()
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. UNIFIED CLOSED SUM (`ModifierCard` = `Floor | Actor | Turn`, 34 cards)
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
        // Floor (4)
        Self::Floor(FloorRelic::NullableTrap),
        Self::Floor(FloorRelic::SoftDeletedGhosts),
        Self::Floor(FloorRelic::AmbiguousDisplayClusters),
        Self::Floor(FloorRelic::LegacyDeprecatedColCruft),
        // Actor (13)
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
        // Turn (17)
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

/// Shrinkable `proptest` combinator generating a tier-valid `Vec<ModifierCard>` hand for `act`.
pub fn arb_modifiers_for_act(act: NurseryAct) -> BoxedStrategy<Vec<ModifierCard>> {
    match act {
        NurseryAct::EarlyGame => {
            let pool: Vec<ModifierCard> = ModifierCard::ALL
                .into_iter()
                .filter(|c| c.min_act() == NurseryAct::EarlyGame)
                .collect();
            prop::sample::subsequence(pool, 0..=1).boxed()
        }
        NurseryAct::MainGame => {
            let pool: Vec<ModifierCard> = ModifierCard::ALL
                .into_iter()
                .filter(|c| c.min_act() == NurseryAct::MainGame)
                .collect();
            prop::sample::subsequence(pool, 1..=2).boxed()
        }
        NurseryAct::XHard(_) => {
            let xh: Vec<ModifierCard> = ModifierCard::ALL
                .into_iter()
                .filter(|c| c.min_act().tier_rank() == 2)
                .collect();
            let main_and_xh: Vec<ModifierCard> = ModifierCard::ALL
                .into_iter()
                .filter(|c| c.min_act().tier_rank() >= 1)
                .collect();
            prop::sample::select(xh)
                .prop_flat_map(move |anchor| {
                    let rest: Vec<ModifierCard> = main_and_xh
                        .iter()
                        .copied()
                        .filter(|&c| c != anchor)
                        .collect();
                    prop::sample::subsequence(rest, 1..=2).prop_map(move |mut tail| {
                        tail.insert(0, anchor);
                        tail
                    })
                })
                .boxed()
        }
    }
}

/// Deterministic `Vec<ModifierCard>` draw from [`arb_modifiers_for_act`].
#[must_use]
pub fn roll_modifiers_for_act(act: NurseryAct, seed: u64) -> Vec<ModifierCard> {
    let mut runner = seeded_test_runner(seed ^ 0xD3C4_A110);
    draw_strategy(&mut runner, arb_modifiers_for_act(act))
}

/// Deterministic [`TurnHazardCard`] draw from [`arb_turn_hazards`].
#[must_use]
pub fn roll_turn_hazards(ctx: TurnHazardContext<'_>, seed: u64) -> Vec<TurnHazardCard> {
    let mut runner = seeded_test_runner(seed ^ 0xD3C4_B220);
    draw_strategy(&mut runner, arb_turn_hazards(ctx))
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
