//! Scoped game-world actor, connection, floor-relic (`relics.rs`), and unified modifier types
//! + composable `proptest` combinators (`< 570` LOC; turn-level hazards live in `turn_hazards.rs`).

mod relics;

pub use relics::*;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::acts::{NurseryAct, XHardFlavor};
use super::turn_hazards::TurnHazardCard;
use super::{draw_strategy, seeded_test_runner};
pub use crate::partition::InteractionChannel;
use crate::partition::ScenarioLanguage;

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
            Self::DirectEngineer => "Speak as a concise backend engineer stating the exact target record, filter, and operation without filler.",
            Self::CasualTeammate => "Speak as an informal coworker in team chat asking for a quick database lookup or update in everyday prose.",
            Self::CarefulSteward => "Speak as a cautious data steward emphasizing row-level precision and keeping exact criteria intact.",
            Self::OnCallResponder => "Speak as an on-call responder triaging a live production ticket under time pressure while keeping exact IDs intact.",
            Self::ProductAnalyst => "Speak as a product or operations analyst framing the request around operational metrics, cohorts, or record accuracy.",
            Self::SupportLead => "Speak as a customer-support lead relaying an account or operational request on behalf of an external ticket.",
            Self::MultilingualPeer => "Speak as a native-fluency international colleague using idiomatic phrasing in the session's target language.",
            Self::SkepticalAuditor => "Speak as a compliance and data-integrity auditor emphasizing exact filter verification and accuracy.",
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

pub fn arb_persona_card() -> impl Strategy<Value = PersonaCard> {
    prop::sample::select(PersonaCard::ALL.to_vec())
}

pub fn arb_persona_card_for_language(language: ScenarioLanguage) -> BoxedStrategy<PersonaCard> {
    let pool: Vec<PersonaCard> = PersonaCard::ALL
        .into_iter()
        .filter(|c| c.is_compatible_with_language(language))
        .collect();
    prop::sample::select(pool).boxed()
}

/// Persistent user device, communication medium, or register carried invariant across every turn
/// of a conversation session (`12` active cards).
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
    pub const XHARD_POOL: [Self; 3] = [
        Self::CellPhone2Of3Misspelled,
        Self::HostileSlackCrossTalk,
        Self::AllCapsExecEscalation,
    ];
    pub const ALL: [Self; 12] = [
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
            | Self::AllCapsExecEscalation => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        match self {
            Self::PoliteCasual | Self::TerseCli | Self::ParanoidReadOnly => true,
            Self::PastedSlackThread => {
                matches!(
                    act,
                    NurseryAct::MainGame | NurseryAct::XHard(XHardFlavor::CursedEnterprise)
                )
            }
            Self::HungoverPhoneThumbs
            | Self::ThreeAmIncidentPanic
            | Self::TechSpanglishCodeSwitch
            | Self::VoiceToTextHomophones
            | Self::PoliteHedger => act.tier_rank() >= 1,
            Self::HostileSlackCrossTalk => {
                matches!(act, NurseryAct::XHard(XHardFlavor::CursedEnterprise))
            }
            Self::CellPhone2Of3Misspelled | Self::AllCapsExecEscalation => act.tier_rank() >= 2,
        }
    }

    #[must_use]
    pub const fn is_compatible_with_language(self, language: ScenarioLanguage) -> bool {
        let is_cjk = matches!(language, ScenarioLanguage::Chinese | ScenarioLanguage::Japanese);
        match self {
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
                | (
                    Self::TerseCli,
                    Self::PoliteHedger
                        | Self::AllCapsExecEscalation
                        | Self::HostileSlackCrossTalk
                )
                | (
                    Self::PoliteHedger
                        | Self::AllCapsExecEscalation
                        | Self::HostileSlackCrossTalk,
                    Self::TerseCli
                )
                | (
                    Self::AllCapsExecEscalation,
                    Self::PoliteHedger | Self::PoliteCasual
                )
                | (
                    Self::PoliteHedger | Self::PoliteCasual,
                    Self::AllCapsExecEscalation
                )
                | (Self::PastedSlackThread, Self::HostileSlackCrossTalk)
                | (Self::HostileSlackCrossTalk, Self::PastedSlackThread)
        )
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::PoliteCasual => "Phrase the request warmly with light conversational courtesy ('hey, could you check...').",
            Self::TerseCli => "Write a clipped, lowercase terminal-style request with minimal punctuation while keeping all IDs and values exact.",
            Self::ParanoidReadOnly => "Remind the assistant not to touch or overwrite unrelated records while answering.",
            Self::HungoverPhoneThumbs => "Include 1-2 mild mobile typing slips on surrounding ordinary words without mentioning typos, keeping every identifier, key, number, and string literal 100% character-exact.",
            Self::ThreeAmIncidentPanic => "Frame the message with urgent 3 AM pager-alert energy and timestamped incident chatter while preserving exact target criteria.",
            Self::PastedSlackThread => "Embed the request inside a short 2-message Slack snippet with `[14:02] @alex:` timestamps leading into the actual ask.",
            Self::TechSpanglishCodeSwitch => "Blend casual Spanish-English technical code-switching while keeping every identifier, filter literal, key, and target value unambiguous.",
            Self::VoiceToTextHomophones => "Use casual spoken cadence ('uh', minor homophone slip on one ordinary filler word, zero meta-commentary about dictation) without corrupting identifiers, IDs, or literals.",
            Self::PoliteHedger => "Wrap the instruction in indirect, apologetic hedging ('sorry to bother you, could you please...') while keeping the requested action exact.",
            Self::CellPhone2Of3Misspelled => "Include realistic fat-finger typos on ordinary surrounding words without mentioning phone typing, keeping every SQL identifier, primary key, number, and quoted string literal 100% character-exact.",
            Self::HostileSlackCrossTalk => "Format as a brief 3-person Slack exchange (`@dana`, `@raj`, `@lead`) ending with one authoritative final instruction from `@lead` in the target language that matches the canonical spec.",
            Self::AllCapsExecEscalation => "Use urgent executive escalation tone with 1-2 capitalized emphasis words in the session's target language, preserving exact string literals, identifiers, and IDs.",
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

/// Balanced session-persistent [`ActorChannelCard`] draw keeping every actor card `<= 30%` in `XHard`,
/// preserving `~35-40%` plain / `MAIN_POOL` sessions in `XHard`, and inhabiting all `MAIN_POOL` traits in `MainGame`.
pub fn arb_actor_traits_for_session(
    act: NurseryAct,
    language: ScenarioLanguage,
) -> BoxedStrategy<Vec<ActorChannelCard>> {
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
            let main_weight = |card: ActorChannelCard| match card {
                ActorChannelCard::TechSpanglishCodeSwitch => 12,
                ActorChannelCard::HungoverPhoneThumbs
                | ActorChannelCard::ThreeAmIncidentPanic
                | ActorChannelCard::VoiceToTextHomophones => 4,
                ActorChannelCard::PastedSlackThread | ActorChannelCard::PoliteHedger => 2,
                ActorChannelCard::PoliteCasual
                | ActorChannelCard::TerseCli
                | ActorChannelCard::ParanoidReadOnly => 1,
                ActorChannelCard::CellPhone2Of3Misspelled
                | ActorChannelCard::HostileSlackCrossTalk
                | ActorChannelCard::AllCapsExecEscalation => 0,
            };
            let pool: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                .into_iter()
                .chain(ActorChannelCard::MAIN_POOL)
                .filter(|c| c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, main_weight(c)))
                .collect();
            prop_oneof![
                1 => Just(Vec::new()),
                2 => prop::sample::select(pool).prop_map(|c| vec![c]),
            ]
            .boxed()
        }
        NurseryAct::XHard(_) => {
            let xh_weight = |card: ActorChannelCard| match card {
                ActorChannelCard::HostileSlackCrossTalk => 2,
                _ => 1,
            };
            let xh_pool: Vec<ActorChannelCard> = ActorChannelCard::XHARD_POOL
                .into_iter()
                .filter(|c| c.is_eligible_in(act) && c.is_compatible_with_language(language))
                .flat_map(|c| std::iter::repeat_n(c, xh_weight(c)))
                .collect();
            let lower_pool: Vec<ActorChannelCard> = ActorChannelCard::EARLY_POOL
                .into_iter()
                .chain(ActorChannelCard::MAIN_POOL)
                .filter(|c| c.is_eligible_in(act) && c.is_compatible_with_language(language))
                .collect();

            let plain = Just(Vec::new()).boxed();
            let single_lower = if lower_pool.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                prop::sample::select(lower_pool.clone())
                    .prop_map(|c| vec![c])
                    .boxed()
            };

            if xh_pool.is_empty() {
                return prop_oneof![1 => plain, 2 => single_lower].boxed();
            }

            let xh_branch = prop::sample::select(xh_pool)
                .prop_flat_map(move |anchor| {
                    let rest: Vec<ActorChannelCard> = lower_pool
                        .iter()
                        .copied()
                        .filter(|&c| c != anchor && !c.conflicts_with(anchor))
                        .collect();
                    if rest.is_empty() {
                        Just(vec![anchor]).boxed()
                    } else {
                        prop_oneof![
                            2 => Just(vec![anchor]),
                            1 => prop::sample::select(rest).prop_map(move |sec| vec![anchor, sec]),
                        ]
                        .boxed()
                    }
                })
                .boxed();

            prop_oneof![
                1 => plain,
                2 => single_lower,
                5 => xh_branch,
            ]
            .boxed()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct UserActorProfile {
    pub language: ScenarioLanguage,
    pub persona: PersonaCard,
    pub schema_visibility: SchemaVisibility,
    pub actor_traits: Vec<ActorChannelCard>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct SessionEnvelope {
    #[serde(default)]
    pub channel: InteractionChannel,
    pub actor: UserActorProfile,
    pub access_mode: SessionAccessMode,
}

/// Closed sum over [`FloorRelic`] (`4`), [`ActorChannelCard`] (`12`), and [`TurnHazardCard`] (`15`) (`31` total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ModifierCard {
    Floor(FloorRelic),
    Actor(ActorChannelCard),
    Turn(TurnHazardCard),
}

impl ModifierCard {
    pub const ALL: [Self; 31] = [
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
        Self::Turn(TurnHazardCard::VagueAnaphoraFollowup),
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
        match self {
            Self::Floor(c) => c.is_eligible_in(act),
            Self::Actor(c) => c.is_eligible_in(act),
            Self::Turn(c) => c.is_eligible_in(act),
        }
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

#[must_use]
pub fn roll_actor_traits(
    act: NurseryAct,
    language: ScenarioLanguage,
    seed: u64,
) -> Vec<ActorChannelCard> {
    let mut runner = seeded_test_runner(seed ^ 0xD3C4_C330);
    draw_strategy(&mut runner, arb_actor_traits_for_session(act, language))
}
