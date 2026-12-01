//! Session metadata carried by authored scenarios and archived banks.

use serde::{Deserialize, Serialize};
use crate::partition::{InteractionChannel, ScenarioLanguage};
use super::{FloorRelic, TurnHazardCard};
use crate::procedural_sql::tree::{NurseryAct, XHardFlavor};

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

pub use portia_sql_types::SessionAccessMode;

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

/// Grammatical address for languages that distinguish a familiar singular and a polite form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddressForm { Familiar, Formal }

impl PersonaCard {
    pub const fn address_form(self) -> AddressForm {
        match self {
            Self::DirectEngineer | Self::CasualTeammate | Self::OnCallResponder | Self::MultilingualPeer => AddressForm::Familiar,
            Self::CarefulSteward | Self::ProductAnalyst | Self::SupportLead | Self::SkepticalAuditor => AddressForm::Formal,
        }
    }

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
    /// Read-only label in released v5.2 banks.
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
            | Self::HalfTranslatedBrokenPrompt
            | Self::AllCapsExecEscalation => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        match self {
            Self::HalfTranslatedBrokenPrompt => false,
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
            Self::HalfTranslatedBrokenPrompt => "",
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
