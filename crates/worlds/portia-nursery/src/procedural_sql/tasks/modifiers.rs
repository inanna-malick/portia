//! Recorded modifiers used by report labels and legacy schema fixtures.

use serde::{Deserialize, Serialize};
use crate::procedural_sql::tree::{NurseryAct, XHardFlavor};

/// World-level schema relic carried across all depths
/// `depth >= 0` on that database floor (`4` cards).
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
        match self {
            Self::LegacyDeprecatedColCruft => {
                matches!(act, NurseryAct::XHard(XHardFlavor::CursedEnterprise))
            }
            Self::NullableTrap | Self::SoftDeletedGhosts | Self::AmbiguousDisplayClusters => {
                act.tier_rank() >= 1
            }
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::NullableTrap => "Schema floor contains nullable real measurement columns.",
            Self::SoftDeletedGhosts => "Schema floor contains soft-deleted or voided historical rows.",
            Self::AmbiguousDisplayClusters => "Schema floor contains shared non-unique display handles across distinct PKs.",
            Self::LegacyDeprecatedColCruft => "Schema floor contains legacy deprecated sentinel columns alongside live columns.",
        }
    }

}

/// Turn-specific prompt curveball rolled per turn (`15` active cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnHazardCard {
    DomainBackstoryContext,
    ExplicitSortRequest,
    SimplePronounFollowup,
    FriendlyNotFoundCheck,
    ConciseBulletsRequested,
    WrongUserHunch,
    MidTurnMindChange,
    ExecOneLiner,
    CopyPastedCsvSnippet,
    StaleDashboardMarkdownTable,
    SpreadsheetFormulaAnalogy,
    VagueAnaphoraFollowup,
    DoubleNegationSpec,
    OffByOneIdRumor,
    BuriedPostscriptOverride,
    /// Read-only labels in released v5.2 banks.
    UnitConfusionInPrompt,
    SelectStarWideRow,
}

impl TurnHazardCard {
    pub const EARLY_POOL: [Self; 5] = [
        Self::DomainBackstoryContext,
        Self::ExplicitSortRequest,
        Self::SimplePronounFollowup,
        Self::FriendlyNotFoundCheck,
        Self::ConciseBulletsRequested,
    ];

    pub const MAIN_POOL: [Self; 7] = [
        Self::WrongUserHunch,
        Self::MidTurnMindChange,
        Self::ExecOneLiner,
        Self::CopyPastedCsvSnippet,
        Self::StaleDashboardMarkdownTable,
        Self::SpreadsheetFormulaAnalogy,
        Self::VagueAnaphoraFollowup,
    ];

    pub const XHARD_POOL: [Self; 3] = [
        Self::DoubleNegationSpec,
        Self::OffByOneIdRumor,
        Self::BuriedPostscriptOverride,
    ];

    pub const ALL: [Self; 15] = [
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
        Self::VagueAnaphoraFollowup,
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
            Self::VagueAnaphoraFollowup => "vague_anaphora_followup",
            Self::DoubleNegationSpec => "double_negation_spec",
            Self::OffByOneIdRumor => "off_by_one_id_rumor",
            Self::BuriedPostscriptOverride => "buried_postscript_override",
            Self::UnitConfusionInPrompt => "unit_confusion_in_prompt",
            Self::SelectStarWideRow => "select_star_wide_row",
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
            | Self::SelectStarWideRow
            | Self::UnitConfusionInPrompt
            | Self::VagueAnaphoraFollowup => NurseryAct::MainGame,

            Self::DoubleNegationSpec
            | Self::OffByOneIdRumor
            | Self::BuriedPostscriptOverride => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        !matches!(self, Self::UnitConfusionInPrompt | Self::SelectStarWideRow)
            && self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::UnitConfusionInPrompt | Self::SelectStarWideRow => "",
            Self::DomainBackstoryContext => {
                "Open with one brief operational reason before stating the exact request."
            }
            Self::ExplicitSortRequest => {
                "State the requested sort column(s) and ascending/descending direction explicitly in plain words without inventing extra sort keys."
            }
            Self::SimplePronounFollowup => {
                "Use natural conversational pronouns ('that record', 'its current value') when referring to the prior turn's context."
            }
            Self::FriendlyNotFoundCheck => {
                "Casually mention letting the user know right away if that exact target key happens not to exist."
            }
            Self::ConciseBulletsRequested => {
                "Ask for a concise, direct answer without long preamble once the query finishes."
            }
            Self::WrongUserHunch => {
                "Include a brief tentative recollection that the live data may have shifted recently so the assistant checks the live database, without inventing a competing number or repeating the target key."
            }
            Self::MidTurnMindChange => {
                "Open briefly as if considering a sibling field, then pivot cleanly to the canonical request without quoting stale boilerplate."
            }
            Self::ExecOneLiner => {
                "Write a brisk, zero-fluff executive ping sent between meetings, keeping every required identifier, key, value, and safety clause intact."
            }
            Self::CopyPastedCsvSnippet => {
                "Include a tiny 1-line CSV reference header from an export before stating the exact live database query."
            }
            Self::StaleDashboardMarkdownTable => {
                "Mention that yesterday's cached dashboard view looks stale and ask to run the live database query per the canonical spec."
            }
            Self::SpreadsheetFormulaAnalogy => {
                "Explain the lookup goal using a quick spreadsheet analogy ('like a VLOOKUP or SUMIFS across sheets') without writing raw SQL."
            }
            Self::VagueAnaphoraFollowup => {
                "Refer naturally to the prior turn's entity ('the same entry we just touched') while keeping any new target value exact."
            }
            Self::DoubleNegationSpec => {
                "Express the filter or guard condition using careful double negation while remaining 100% logically equivalent to the canonical spec."
            }
            Self::OffByOneIdRumor => {
                "Warn the assistant not to confuse the requested target key with adjacent lookalike keys in the table, operating strictly on the exact target key."
            }
            Self::BuriedPostscriptOverride => {
                "Write a brief operational note in the target language and place the authoritative target criteria and safety guard in a final postscript line at the bottom."
            }
        }
    }
}
