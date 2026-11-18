//! Culture Mind Nursery Runner (`portia-lab nursery`) — Unified Procedural SQL Scenario-Tree
//! Evaluator, Counterfactual Calibration Harvester, & `RustAstHylo` Coordinate Harness.

use crate::rust_driver::LiveRustAstDailyDriver;
#[allow(unused_imports)]
pub use crate::synth_user::{
    format_codex_exec_stdin_prompt, model_supports_custom_temperature,
    parse_coroner_diagnosis_json, run_synth_user_epistemic_episode,
    run_synth_user_epistemic_episode_with_followups, sample_three_stance_batch_parallel,
    validate_opening_prompt_no_leakage, AutoOpenAiTransport, ChatCompletionRequest,
    ChatCompletionTransport, ChatMessage, CodexExecChatTransport, DeterministicStewardUserEnv,
    DynamicSqliteScenarioPayload, HttpChatCompletionTransport, OpenAiChatSynthUserEnv,
    OpenAiCoronerDiagnosis, SessionEvent, SynthUserAskExchange, SynthUserEnv,
    SynthUserEpisodeReceipt, SynthUserTurnContext, ThreeStanceSynthUserEnv,
    ThreeStanceUserCandidates, UserPragmaticStance, DEFAULT_CODEX_BIN, DEFAULT_CODEX_LUNA_MODEL,
    DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MAX_COMPLETION_TOKENS, DEFAULT_OPENAI_SYNTH_MODEL,
};
use anyhow::{bail, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::Mode;
use portia_nursery::nursery_scenario::{
    AppType, DomainSkin, ScenarioCoordinate, ScenarioEpisodeSummary, ScenarioLanguage,
    ScenarioWipeoutDiagnosis,
};
use portia_nursery::procedural_sql::{parse_scale_band_flexible, NurseryAct, XHardFlavor};
use portia_nursery::roguelite_lattice::RogueliteStressVector;
use portia_runtime::StdioQwenWorkerClient;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::str::FromStr;

/// Default maximum turn horizon for a `RustAstHylo` coordinate episode before forced termination.
pub const DEFAULT_NURSERY_MAX_TURNS: usize = 32;
/// Canonical full-mode menu exposed to the agent policy closure at each turn.
pub const NURSERY_ALLOWED_MODES: [Mode; 6] = Mode::ALL;
/// Boxed turn-by-turn agent policy closure `(turn_index, prompt_prefix, allowed_modes) -> (mode, plan, payload)`.
pub type BoxedNurseryPolicy<'a> =
    Box<dyn FnMut(usize, &str, &[Mode]) -> (Mode, String, String) + 'a>;

/// Parse `--scale-band` (`stratified` -> `None`, or `sweet-spot` / `deep-dungeon` / `boss-floor` -> `Some(...)`).
pub fn parse_nursery_scale_band(raw: &str) -> Result<Option<BiasedScaleBand>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("stratified")
        || trimmed.eq_ignore_ascii_case("all")
        || trimmed.eq_ignore_ascii_case("mixed")
    {
        return Ok(None);
    }
    parse_scale_band_flexible(trimmed).map(Some).ok_or_else(|| {
        anyhow::anyhow!(
            "unrecognized --scale-band {raw:?}; expected `stratified`, `sweet-spot`, `deep-dungeon`, or `boss-floor`"
        )
    })
}

/// Format an optional [`BiasedScaleBand`] as its canonical CLI token.
#[must_use]
pub const fn format_scale_band_cli_slug(band: BiasedScaleBand) -> &'static str {
    match band {
        BiasedScaleBand::SubSweetSpotFloor => "sub-sweet-spot",
        BiasedScaleBand::TacticalSweetSpot => "sweet-spot",
        BiasedScaleBand::DeepDungeon => "deep-dungeon",
        BiasedScaleBand::ExtremeBossFloor => "boss-floor",
    }
}

/// 3-Act Roguelite curriculum filter for `portia-lab nursery --act <ACT>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryActFilter {
    Early,
    Main,
    XHard,
    XHardEnterprise,
    XHardDungeon,
    ThreeAct,
}

impl NurseryActFilter {
    #[must_use]
    pub const fn as_cli_slug(self) -> &'static str {
        match self {
            Self::Early => "early",
            Self::Main => "main",
            Self::XHard => "xhard",
            Self::XHardEnterprise => "xhard-enterprise",
            Self::XHardDungeon => "xhard-dungeon",
            Self::ThreeAct => "three-act",
        }
    }

    #[must_use]
    pub const fn matches_act(self, act: NurseryAct) -> bool {
        match self {
            Self::Early => matches!(act, NurseryAct::EarlyGame),
            Self::Main => matches!(act, NurseryAct::MainGame),
            Self::XHard => matches!(act, NurseryAct::XHard(_)),
            Self::XHardEnterprise => {
                matches!(act, NurseryAct::XHard(XHardFlavor::CursedEnterprise))
            }
            Self::XHardDungeon => {
                matches!(act, NurseryAct::XHard(XHardFlavor::MechanicalDungeon))
            }
            Self::ThreeAct => true,
        }
    }
}

impl std::fmt::Display for NurseryActFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_cli_slug())
    }
}

impl FromStr for NurseryActFilter {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "early" | "early-game" | "early_game" => Ok(Self::Early),
            "main" | "main-game" | "main_game" => Ok(Self::Main),
            "xhard" | "x-hard" => Ok(Self::XHard),
            "xhard-enterprise"
            | "xhard_enterprise"
            | "xhard-cursed-enterprise"
            | "xhard_cursed_enterprise"
            | "cursed-enterprise"
            | "cursed_enterprise" => Ok(Self::XHardEnterprise),
            "xhard-dungeon"
            | "xhard_dungeon"
            | "xhard-mechanical-dungeon"
            | "xhard_mechanical_dungeon"
            | "mechanical-dungeon"
            | "mechanical_dungeon" => Ok(Self::XHardDungeon),
            "three-act" | "three_act" | "all-acts" | "all_acts" => Ok(Self::ThreeAct),
            other => bail!(
                "unrecognized --act {other:?}; expected `early`, `main`, `xhard`, `xhard-enterprise`, `xhard-dungeon`, or `three-act` (`all-acts`)"
            ),
        }
    }
}

/// Parse optional `--act <ACT>` CLI argument.
pub fn parse_nursery_act_filter(raw: Option<&str>) -> Result<Option<NurseryActFilter>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    s.parse::<NurseryActFilter>().map(Some)
}

/// Single harvested divergence counterexample for `RustAstHylo` coordinate runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestedCounterexampleState {
    pub case_id: String,
    pub coordinate: ScenarioCoordinate,
    pub turn_index: usize,
    pub prompt_prefix: String,
    pub observed_mode: Mode,
    pub expected_mode: Mode,
    pub diagnosis: ScenarioWipeoutDiagnosis,
}

/// Complete receipt emitted by a `RustAstHylo` coordinate episode run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterexampleHarvestReceipt {
    pub coordinate: ScenarioCoordinate,
    pub episode_summary: ScenarioEpisodeSummary,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

/// Aggregate batch-sweep summary across `RustAstHylo` [`ScenarioCoordinate`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NurseryBatchSweepSummary {
    pub total_episodes: usize,
    pub cleared_episodes: usize,
    pub failed_episodes: usize,
    pub rust_ast_hylo_episodes: usize,
    pub total_harvested_counterexamples: usize,
    pub diagnosis_histogram: BTreeMap<String, usize>,
    pub receipts: Vec<CounterexampleHarvestReceipt>,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

impl NurseryBatchSweepSummary {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize NurseryBatchSweepSummary to JSON")
    }
}

/// Build the initial Pretrain-LOTL user prompt for a [`LiveRustAstDailyDriver`] at `coord`.
pub fn build_rust_hylo_nursery_initial_user_prompt(
    coord: &ScenarioCoordinate,
    driver: &LiveRustAstDailyDriver,
) -> String {
    let spec = &driver.session().spec;
    let (crate_name, crate_purpose) = coord.domain_skin.approved_ecosystem_crate();
    let hole_names: Vec<&str> = spec.todo_holes.iter().map(|h| h.fn_name.as_str()).collect();
    let preamble = coord.language.localized_task_preamble();
    format!(
        "<|im_start|>user\n[Module `{}` · Trait `{}` · State `{}` · Holes: {hole_names:?}]\n{preamble} Complete all {} `todo!(...)` holes in `{}` using approved crate `{crate_name}` ({crate_purpose}) after clarifying ambiguous invariants.<|im_end|>\n",
        spec.module_name, spec.trait_name, spec.state_struct_name, spec.todo_holes.len(), spec.module_name
    )
}

/// Execute a single `AppType::RustAstHylo` coordinate episode using `policy`.
/// (`AppType::Sql` runs exclusively on the procedural `scenario_tree` engine.)
pub fn execute_nursery_coordinate_episode<F>(
    coord: ScenarioCoordinate,
    mut policy: F,
) -> Result<CounterexampleHarvestReceipt>
where
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    execute_nursery_coordinate_episode_with_source(coord, &mut policy)
}

pub(crate) fn execute_nursery_coordinate_episode_with_source<S: TurnDecisionSource + ?Sized>(
    coord: ScenarioCoordinate,
    policy: &mut S,
) -> Result<CounterexampleHarvestReceipt> {
    match coord.app_type {
        AppType::RustAstHylo => {
            offline_sweep::execute_rust_ast_hylo_nursery_episode_with_source(coord, policy)
        }
        AppType::Sql => {
            bail!(
                "SQL evaluation runs exclusively on the unified procedural scenario-tree engine (run_procedural_nursery_tree_sweep)"
            )
        }
    }
}

/// Simulated-user execution mode for `portia-lab nursery --synth-user <MODE>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurserySynthMode {
    Oracle,
    Deterministic,
    Luna,
    OpenAi,
}

impl NurserySynthMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Oracle => "oracle",
            Self::Deterministic => "deterministic",
            Self::Luna => "luna",
            Self::OpenAi => "openai",
        }
    }
}

impl std::fmt::Display for NurserySynthMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NurserySynthMode {
    type Err = anyhow::Error;
    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "oracle" => Ok(Self::Oracle),
            "deterministic" | "offline" => Ok(Self::Deterministic),
            "luna" | "gpt-6-luna" | "gpt6-luna" => Ok(Self::Luna),
            "openai" | "oai" | "codex" => Ok(Self::OpenAi),
            other => bail!("unrecognized --synth-user mode {other:?}; expected `oracle`, `deterministic`, `luna`, or `openai`"),
        }
    }
}

/// Application domain filter for `portia-lab nursery --app <APP>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryAppFilter {
    All,
    Sql,
    RustAstHylo,
}

impl NurseryAppFilter {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Sql => "sql",
            Self::RustAstHylo => "rust-ast",
        }
    }
}

impl std::fmt::Display for NurseryAppFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NurseryAppFilter {
    type Err = anyhow::Error;
    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "sql" | "sql-steward" | "sql_steward" => Ok(Self::Sql),
            "rust" | "rust-ast" | "rust_ast" | "rust-ast-hylo" | "rust_ast_hylo" | "hylo" => {
                Ok(Self::RustAstHylo)
            }
            other => bail!("unrecognized --app filter {other:?}; expected `all`, `sql`, or `rust`"),
        }
    }
}

/// Closed coordinate partition separating calibration (`[0..MAX_ORACLE_TRAIN_EPISODES)`)
/// from held-out evaluation (`[MAX_ORACLE_TRAIN_EPISODES .. MAX_ORACLE_TRAIN_EPISODES + count)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NurseryCoordPartition {
    CalibrationTrain,
    HeldOutEval,
}

/// Deterministically construct [`ScenarioCoordinate`]s across the 8-language `ScenarioLanguage × DomainSkin`
/// lattice within `partition`, filtered by `app_filter`.
#[must_use]
pub fn build_nursery_sweep_coordinates(
    partition: NurseryCoordPartition,
    episodes: usize,
    app_filter: NurseryAppFilter,
) -> Vec<ScenarioCoordinate> {
    let stress = RogueliteStressVector::sweet_spot_baseline();
    let (start_idx, count) = match partition {
        NurseryCoordPartition::CalibrationTrain => {
            (0usize, episodes.clamp(1, MAX_ORACLE_TRAIN_EPISODES))
        }
        NurseryCoordPartition::HeldOutEval => (MAX_ORACLE_TRAIN_EPISODES, episodes.max(1)),
    };
    let mut coords = Vec::with_capacity(count);
    for idx in start_idx..start_idx + count {
        let app_type = match app_filter {
            NurseryAppFilter::All => AppType::ALL[idx % AppType::ALL.len()],
            NurseryAppFilter::Sql => AppType::Sql,
            NurseryAppFilter::RustAstHylo => AppType::RustAstHylo,
        };
        let language = ScenarioLanguage::ALL[idx % ScenarioLanguage::ALL.len()];
        let skin = DomainSkin::ALL[(idx / 2) % DomainSkin::ALL.len()];
        let seed = 0x4100_0001u64.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9));
        coords.push(ScenarioCoordinate::new(
            app_type, language, skin, stress, seed,
        ));
    }
    coords
}

pub use self::offline_sweep::*;
pub use self::oracle_capture::*;
pub use self::scenario_tree::*;
pub use self::turn_step::*;

mod offline_sweep;
mod oracle_capture;
pub mod scenario_tree;
#[cfg(test)]
mod tests;
mod turn_step;
