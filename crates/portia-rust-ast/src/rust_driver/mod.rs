//! Live Rust AST Daily-Driver (`LiveRustAstDailyDriver`) wrapping [`UnifiedRustAstScenarioSession`],
//! real `tree-sitter` + `tree-sitter-rust` + `syn` AST provenance,
//! optional on-disk `.rs` file synchronization, `rustc --crate-type lib` compilation verification,
//! and Boyd OODA `CoroutineStepEffect` classification.

use crate::rust_ast_lens::scenario::AnsweredAffordance;
mod domain_env;
mod hylo_fanout;
mod turn_exec;

#[cfg(test)]
mod tests;

pub use hylo_fanout::{HyloFanoutExecutionReceipt, HyloLeafExecutionRecord};

use anyhow::{bail, Context, Result};
use portia_core::WriteConfirmState;
mod observation;
use crate::rust_ast_lens::{
    extract_rust_todo_holes, format_rust_ast_outline, parse_and_validate_rust_cst_and_ast,
    ExtractedRustTodoHole, RustAstTurnOutcome, UnifiedRustAstScenarioSession,
};
use crate::spec::{
    verify_rust_source_with_rustc, CleanroomRustHyloSpec, DialogicCodingAffordance,
    HyloCartridgeLevel, HyloCartridgePhase, RustDomain, RustFixture, RustHyloPipelineStage,
    RustTodoHoleSpec, RustVerifyIsolation, ScenarioLanguage,
};
pub use observation::{RustAstObservation, RustFnName};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Backing storage and operator-reply provenance for a [`LiveRustAstDailyDriver`] session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceSource {
    /// Cleanroom nursery specification held purely in memory.
    InMemorySpec,
    /// Cleanroom nursery specification mirrored to an on-disk `.rs` file on `Mode::Write` / `OctoMerge`.
    SyncedSpecFile(PathBuf),
    /// Existing live workspace `.rs` file opened from disk (`Mode::Ask` returns operator text verbatim).
    LiveWorkspaceFile(PathBuf),
}

impl WorkspaceSource {
    #[must_use]
    pub fn file_path(&self) -> Option<&Path> {
        match self {
            Self::InMemorySpec => None,
            Self::SyncedSpecFile(path) | Self::LiveWorkspaceFile(path) => Some(path.as_path()),
        }
    }

    #[must_use]
    pub const fn is_live_workspace_file(&self) -> bool {
        matches!(self, Self::LiveWorkspaceFile(_))
    }
}

/// Parse a [`RustDomain`] from a flexible CLI token (`bgp`, `alpine`, `orbital`, `solaris`, etc.).
pub fn parse_domain_flexible(raw: &str) -> Result<RustDomain> {
    let low = raw.trim().to_ascii_lowercase();
    match low.as_str() {
        "bgp" | "bgp_noc" | "bgpnoc" | "noc" => Ok(RustDomain::BgpNoc),
        "alpine" | "alpine_levain" | "alpinelevain" | "levain" => Ok(RustDomain::AlpineLevain),
        "orbital" | "orbital_constellation" | "orbitalconstellation" => {
            Ok(RustDomain::OrbitalConstellation)
        }
        "solaris" | "solaris_vault" | "solarisvault" | "vault" => Ok(RustDomain::SolarisVault),
        _ => bail!(
            "unrecognized RustDomain {:?}; expected bgp, alpine, orbital, or solaris",
            raw
        ),
    }
}

/// Parse a [`ScenarioLanguage`] from a flexible CLI token (`en`, `zh`, `es`, `ja`, `ru`, `de`, `fr`, `id`, etc.).
pub fn parse_scenario_language_flexible(raw: &str) -> Result<ScenarioLanguage> {
    ScenarioLanguage::parse_flexible(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "unrecognized ScenarioLanguage {:?}; expected en, zh, es, ja, ru, de, fr, or id",
            raw
        )
    })
}

/// Live Rust AST Daily-Driver environment for multi-step `Probe -> Read -> Ask -> Write -> Result`
/// hylomorphic coding episodes over real `tree-sitter-rust` CSTs and `syn` ASTs.
pub struct LiveRustAstDailyDriver {
    pub(super) session: UnifiedRustAstScenarioSession,
    pub(super) workspace_source: WorkspaceSource,
    pub(super) rustc_verification: Option<RustVerifyIsolation>,
    pub(super) event_counter: u64,
    pub(super) ast_version: u64,
    pub(super) fn_versions: BTreeMap<RustFnName, u64>,
    pub(super) task_reads_executed: u64,
    pub(super) task_writes_committed: u64,
    pub(super) write_confirm: WriteConfirmState,
    pub(super) last_turn_outcome: Option<RustAstTurnOutcome>,
}

impl LiveRustAstDailyDriver {
    /// Construct a [`LiveRustAstDailyDriver`] from a [`CleanroomRustHyloSpec`].
    pub fn from_spec(spec: CleanroomRustHyloSpec) -> Result<Self> {
        let holes = extract_rust_todo_holes(&spec.ast_valid_token_zero_skeleton)?;
        let mut fn_versions = BTreeMap::new();
        for h in &holes {
            fn_versions.insert(RustFnName(h.fn_name.clone()), 0);
        }
        let session = UnifiedRustAstScenarioSession::new(spec)?;
        Ok(Self {
            session,
            workspace_source: WorkspaceSource::InMemorySpec,
            rustc_verification: None,
            event_counter: 0,
            ast_version: 0,
            fn_versions,
            task_reads_executed: 0,
            task_writes_committed: 0,
            write_confirm: WriteConfirmState::Ready,
            last_turn_outcome: None,
        })
    }

    /// Construct a [`LiveRustAstDailyDriver`] from raw Rust source code (validated immediately via
    /// `tree-sitter-rust` CST + `syn` AST) and an optional on-disk `.rs` file path.
    pub fn from_rust_source(
        module_name: &str,
        rust_source: &str,
        file_path: Option<PathBuf>,
    ) -> Result<Self> {
        parse_and_validate_rust_cst_and_ast(rust_source)?;
        let extracted = extract_rust_todo_holes(rust_source)?;
        let todo_holes: Vec<RustTodoHoleSpec> = extracted
            .iter()
            .map(|h| RustTodoHoleSpec {
                hole_index: h.hole_index,
                fn_name: h.fn_name.clone(),
                signature: h.signature.clone(),
                todo_stub_literal: format!("todo!(\"{}\")", h.intent_message),
                invariant_contract: h.doc_comments.join(" "),
            })
            .collect();
        let hole_names: Vec<String> = todo_holes.iter().map(|h| h.fn_name.clone()).collect();
        let hole_count = todo_holes.len();
        let spec = CleanroomRustHyloSpec {
            coordinate: RustFixture::new(
                ScenarioLanguage::English,
                RustDomain::SolarisVault,
                8,
                0x3600_0001,
            ),
            module_name: module_name.to_string(),
            trait_name: RustDomain::SolarisVault.primary_rust_trait().to_string(),
            state_struct_name: format!("{}State", RustDomain::SolarisVault.primary_rust_trait()),
            ast_valid_token_zero_skeleton: rust_source.to_string(),
            todo_holes,
            pipeline_schedule: vec![
                RustHyloPipelineStage::CartridgeCell {
                    phase: HyloCartridgePhase::Scaffold,
                    level: HyloCartridgeLevel::TypeCart,
                },
                RustHyloPipelineStage::CartridgeCell {
                    phase: HyloCartridgePhase::Scaffold,
                    level: HyloCartridgeLevel::ValueCart,
                },
                RustHyloPipelineStage::ForkFanout { hole_count },
                RustHyloPipelineStage::CartridgeCell {
                    phase: HyloCartridgePhase::Impl,
                    level: HyloCartridgeLevel::TypeCart,
                },
                RustHyloPipelineStage::CartridgeCell {
                    phase: HyloCartridgePhase::Impl,
                    level: HyloCartridgeLevel::ValueCart,
                },
                RustHyloPipelineStage::OctoMerge {
                    merged_hole_count: hole_count,
                },
            ],
            dialogic_affordances: vec![DialogicCodingAffordance::ReviewScaffoldBeforeFanout {
                todo_hole_names: hole_names,
            }],
            has_contrived_decoy_functions: false,
        };
        let mut drv = Self::from_spec(spec)?;
        drv.workspace_source = match file_path {
            Some(path) => WorkspaceSource::LiveWorkspaceFile(path),
            None => WorkspaceSource::InMemorySpec,
        };
        Ok(drv)
    }

    /// Open an existing `.rs` source file from disk into a [`LiveRustAstDailyDriver`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_rust_file(path)
    }

    /// Open an existing `.rs` source file from disk into a [`LiveRustAstDailyDriver`].
    pub fn open_rust_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let source = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read Rust source file {:?}", p))?;
        let module_name = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("live_rust_module");
        Self::from_rust_source(module_name, &source, Some(p.to_path_buf()))
    }

    /// Attach a cleanroom spec session to an on-disk `.rs` mirror path.
    #[must_use]
    pub fn with_synced_spec_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.workspace_source = WorkspaceSource::SyncedSpecFile(path.into());
        self
    }

    /// Backing [`WorkspaceSource`] for this driver.
    #[must_use]
    pub const fn workspace_source(&self) -> &WorkspaceSource {
        &self.workspace_source
    }

    /// Whether this driver is attached to a live workspace `.rs` file (`true` on `open` /
    /// `open_rust_file`, `false` on cleanroom nursery `from_spec`).
    pub const fn is_live_workspace_file(&self) -> bool {
        self.workspace_source.is_live_workspace_file()
    }

    /// Enable or disable running `rustc --emit=metadata --test` on `Mode::Result`
    /// (safe-by-default [`RustVerifyIsolation::CompileOnlyMetadata`]; pass [`Self::with_rustc_isolation`]
    /// to request [`RustVerifyIsolation::DockerSandboxedExec`] or [`RustVerifyIsolation::TrustedInTreeSelfTest`]).
    #[must_use]
    pub fn with_rustc_verification(mut self, enabled: bool) -> Self {
        self.rustc_verification = enabled.then_some(RustVerifyIsolation::CompileOnlyMetadata);
        self
    }

    /// Configure explicit [`RustVerifyIsolation`] (`None` disables `rustc` verification on `Mode::Result`).
    #[must_use]
    pub fn with_rustc_isolation(mut self, isolation: Option<RustVerifyIsolation>) -> Self {
        self.rustc_verification = isolation;
        self
    }

    /// Active [`RustVerifyIsolation`] policy configured for `Mode::Result`.
    #[must_use]
    pub const fn rustc_isolation(&self) -> Option<RustVerifyIsolation> {
        self.rustc_verification
    }

    /// Reset task-local read/write counters at the start of a new user task in a multi-task session.
    pub fn begin_new_task(&mut self) {
        self.task_reads_executed = 0;
        self.task_writes_committed = 0;
        self.write_confirm = WriteConfirmState::Ready;
    }

    pub const fn write_confirm_state(&self) -> WriteConfirmState {
        self.write_confirm
    }

    /// Current live Rust source code (including all spliced `todo!("...")` holes so far).
    pub fn current_source(&self) -> &str {
        &self.session.current_source
    }

    /// Underlying [`UnifiedRustAstScenarioSession`].
    pub fn session(&self) -> &UnifiedRustAstScenarioSession {
        &self.session
    }

    /// Most recent [`RustAstTurnOutcome`] from [`UnifiedRustAstScenarioSession::step_turn`].
    pub fn last_turn_outcome(&self) -> Option<&RustAstTurnOutcome> {
        self.last_turn_outcome.as_ref()
    }

    /// Extract all remaining `todo!("...")` holes from the current live Rust source via `tree-sitter-rust`.
    pub fn remaining_todo_holes(&self) -> Result<Vec<ExtractedRustTodoHole>> {
        Ok(extract_rust_todo_holes(&self.session.current_source)?)
    }

    /// Render the compact `[AST ...]` structural outline of the current live Rust source via `tree-sitter-rust`.
    pub fn format_ast_outline(&self) -> Result<String> {
        Ok(format_rust_ast_outline(
            &self.session.spec.module_name,
            &self.session.current_source,
        )?)
    }

    /// Verify the current Rust source through the single canonical [`verify_rust_source_with_rustc`]
    /// verifier (using `self.rustc_verification.unwrap_or(RustVerifyIsolation::CompileOnlyMetadata)`).
    pub fn verify_with_rustc(&self) -> Result<()> {
        self.verify_with_rustc_isolated(
            self.rustc_verification
                .unwrap_or(RustVerifyIsolation::CompileOnlyMetadata),
        )
    }

    /// Verify the current Rust source under an explicit [`RustVerifyIsolation`] policy.
    pub fn verify_with_rustc_isolated(&self, isolation: RustVerifyIsolation) -> Result<()> {
        verify_rust_source_with_rustc(
            &self.session.current_source,
            self.session
                .answered
                .contains(&AnsweredAffordance::CrateRequest),
            isolation,
        )
        .map(|_| ())
    }

    pub(super) fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("ast-obs-{:04}", self.event_counter)
    }
}
