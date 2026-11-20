//! Turn-scoped [`TurnHazardCard`] curveballs (`17` enum variants; `SelectStarWideRow` &
//! `UnitConfusionInPrompt` retired from active dealing) with strict task/key/script compatibility.

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::acts::{NurseryAct, XHardFlavor};
use super::modifiers::{DiagnosticReadStyle, SessionEnvelope};
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, DmlOperationKind, ReadSelectShape, WarmFollowupKind,
};

/// Turn-specific prompt curveball rolled per turn inside `Strategy::prop_recursive` (`17` cards).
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
    UnitConfusionInPrompt,
    VagueAnaphoraFollowup,
    SelectStarWideRow,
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

    /// Exhaustive semantic compatibility gate (`0` hazards on `Chitchat`; `SelectStarWideRow` &
    /// `UnitConfusionInPrompt` retired; `FriendlyNotFoundCheck` & `OffByOneIdRumor` strictly on
    /// explicit single-target-key tasks!).
    #[must_use]
    pub fn is_compatible_with(self, ctx: &TurnHazardContext<'_>) -> bool {
        if !self.is_eligible_in(ctx.act) || ctx.task.is_chitchat() {
            return false;
        }
        let is_insert = matches!(
            ctx.task,
            BranchTaskKind::CommitDml {
                op: DmlOperationKind::Insert | DmlOperationKind::ParentFkLookupThenChildInsert,
                ..
            }
        );
        let is_blind = ctx.session.actor.schema_visibility.is_blind();

        match self {
            Self::SelectStarWideRow | Self::UnitConfusionInPrompt => false,
            Self::DomainBackstoryContext => ctx.depth == 0,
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
            Self::FriendlyNotFoundCheck | Self::OffByOneIdRumor => {
                ctx.task.has_explicit_single_target_key(ctx.world)
            }
            Self::ConciseBulletsRequested => matches!(
                ctx.task,
                BranchTaskKind::ReadSelect(_)
                    | BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostMutationVerifyRead
                            | WarmFollowupKind::WarmJoinSecondTable
                    )
            ),
            Self::ExecOneLiner => !is_insert,
            Self::WrongUserHunch => {
                ctx.depth == 0 && matches!(ctx.task, BranchTaskKind::ReadSelect(_))
            }
            Self::MidTurnMindChange
            | Self::DoubleNegationSpec
            | Self::BuriedPostscriptOverride => true,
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
                !is_blind && matches!(ctx.task, BranchTaskKind::ReadSelect(_))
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
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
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
            Self::UnitConfusionInPrompt => {
                "Retired hazard card; state the exact numeric value required by the canonical spec."
            }
            Self::VagueAnaphoraFollowup => {
                "Refer naturally to the prior turn's entity ('the same entry we just touched') while keeping any new target value exact."
            }
            Self::SelectStarWideRow => {
                "Retired hazard card; state the canonical request directly."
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
            let mut combined = early;
            combined.extend(main);
            if combined.is_empty() {
                Just(Vec::new()).boxed()
            } else {
                prop::sample::subsequence(combined, 0..=1).boxed()
            }
        }
        NurseryAct::XHard(_) => {
            let mut combined = early;
            combined.extend(main);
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

/// Deterministic [`TurnHazardCard`] draw from [`arb_turn_hazards`].
#[must_use]
pub fn roll_turn_hazards(ctx: TurnHazardContext<'_>, seed: u64) -> Vec<TurnHazardCard> {
    let mut runner = seeded_test_runner(seed ^ 0xD3C4_B220);
    draw_strategy(&mut runner, arb_turn_hazards(ctx))
}
