//! Live Rust AST Daily-Driver (`LiveRustAstDailyDriver`) wrapping [`UnifiedRustAstScenarioSession`],
//! real `tree-sitter` + `tree-sitter-rust` + `syn` AST provenance,
//! optional on-disk `.rs` file synchronization, `rustc --crate-type lib` compilation verification,
//! and Boyd OODA `CoroutineStepEffect` classification.

mod domain_env;
mod hylo_fanout;
mod turn_exec;

#[cfg(test)]
mod tests;

pub use hylo_fanout::{HyloFanoutExecutionReceipt, HyloLeafExecutionRecord};

use anyhow::{bail, Context, Result};
use portia_core::WriteConfirmState;
use portia_sql::session::TableName;
use portia_nursery::nursery_scenario::{
    AppType, CleanroomRustHyloSpec, DialogicCodingAffordance, DomainSkin, HyloCartridgeLevel,
    HyloCartridgePhase, RustHyloPipelineStage, RustTodoHoleSpec, ScenarioCoordinate,
    ScenarioLanguage,
};
use portia_nursery::roguelite_lattice::RogueliteStressVector;
use portia_nursery::rust_ast_lens::{
    extract_rust_todo_holes, format_rust_ast_outline, parse_and_validate_rust_cst_and_ast,
    ExtractedRustTodoHole, RustAstTurnOutcome, UnifiedRustAstScenarioSession,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Parse a [`DomainSkin`] from a flexible CLI token (`bgp`, `alpine`, `orbital`, `solaris`, etc.).
pub fn parse_domain_skin_flexible(raw: &str) -> Result<DomainSkin> {
    let low = raw.trim().to_ascii_lowercase();
    match low.as_str() {
        "bgp" | "bgp_noc" | "bgpnoc" | "noc" => Ok(DomainSkin::BgpNoc),
        "alpine" | "alpine_levain" | "alpinelevain" | "levain" => Ok(DomainSkin::AlpineLevain),
        "orbital" | "orbital_constellation" | "orbitalconstellation" => {
            Ok(DomainSkin::OrbitalConstellation)
        }
        "solaris" | "solaris_vault" | "solarisvault" | "vault" => Ok(DomainSkin::SolarisVault),
        _ => bail!(
            "unrecognized DomainSkin {:?}; expected bgp, alpine, orbital, or solaris",
            raw
        ),
    }
}

/// Parse a [`ScenarioLanguage`] from a flexible CLI token (`en`, `ja`, `ru`, `es`, `de`, `id`, etc.).
pub fn parse_scenario_language_flexible(raw: &str) -> Result<ScenarioLanguage> {
    let low = raw.trim().to_ascii_lowercase();
    match low.as_str() {
        "en" | "eng" | "english" => Ok(ScenarioLanguage::English),
        "ja" | "jp" | "japanese" => Ok(ScenarioLanguage::Japanese),
        "ru" | "rus" | "russian" => Ok(ScenarioLanguage::Russian),
        "es" | "spa" | "spanish" => Ok(ScenarioLanguage::Spanish),
        "de" | "deu" | "ger" | "german" => Ok(ScenarioLanguage::German),
        "id" | "ind" | "indonesian" => Ok(ScenarioLanguage::Indonesian),
        _ => bail!(
            "unrecognized ScenarioLanguage {:?}; expected en, ja, ru, es, de, or id",
            raw
        ),
    }
}

/// Live Rust AST Daily-Driver environment for multi-step `Probe -> Read -> Ask -> Write -> Result`
/// hylomorphic coding episodes over real `tree-sitter-rust` CSTs and `syn` ASTs.
pub struct LiveRustAstDailyDriver {
    pub(super) session: UnifiedRustAstScenarioSession,
    pub(super) file_path: Option<PathBuf>,
    pub(super) is_live_workspace_file: bool,
    pub(super) verify_rustc_on_result: bool,
    pub(super) event_counter: u64,
    pub(super) ast_version: u64,
    pub(super) fn_versions: BTreeMap<TableName, u64>,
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
            fn_versions.insert(TableName::new(h.fn_name.clone()), 0);
        }
        let session = UnifiedRustAstScenarioSession::new(spec)?;
        Ok(Self {
            session,
            file_path: None,
            is_live_workspace_file: false,
            verify_rustc_on_result: false,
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
            coordinate: ScenarioCoordinate::new(
                AppType::RustAstHylo,
                ScenarioLanguage::English,
                DomainSkin::SolarisVault,
                RogueliteStressVector::sweet_spot_baseline(),
                0x3600_0001,
            ),
            module_name: module_name.to_string(),
            trait_name: DomainSkin::SolarisVault.primary_rust_trait().to_string(),
            state_struct_name: format!("{}State", DomainSkin::SolarisVault.primary_rust_trait()),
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
        drv.is_live_workspace_file = file_path.is_some();
        drv.file_path = file_path;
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
        let mut drv = Self::from_rust_source(module_name, &source, Some(p.to_path_buf()))?;
        drv.is_live_workspace_file = true;
        Ok(drv)
    }

    /// Whether this driver is attached to a live workspace `.rs` file (`true` on `open` /
    /// `open_rust_file`, `false` on cleanroom nursery `from_spec`).
    pub const fn is_live_workspace_file(&self) -> bool {
        self.is_live_workspace_file
    }

    /// Enable or disable running `rustc --crate-type lib --edition 2021` on `Mode::Result`.
    pub fn with_rustc_verification(mut self, enabled: bool) -> Self {
        self.verify_rustc_on_result = enabled;
        self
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

    /// Compile the current Rust source with `rustc --test --edition 2021` (passing `--cfg approved_crate`
    /// only when `self.session.requested_ecosystem_crate` is `true`, enforcing Wadler's
    /// Free Theorem via the sealed `VerifiedDomainOutput` witness type) and execute the compiled
    /// test binary on the cleanroom invariant test suite.
    pub fn verify_with_rustc(&self) -> Result<()> {
        let tmp_dir = tempfile::tempdir().context("failed to create tempdir for rustc check")?;
        let src_path = tmp_dir.path().join("lib.rs");
        let bin_path = tmp_dir.path().join("cleanroom_test_bin");
        std::fs::write(&src_path, &self.session.current_source)
            .context("failed to write temporary lib.rs for rustc check")?;
        let mut cmd = Command::new("rustc");
        cmd.arg("--test")
            .arg("--edition")
            .arg("2021")
            .arg("-A")
            .arg("dead_code")
            .arg("-A")
            .arg("unused_variables");
        if self.session.requested_ecosystem_crate {
            cmd.arg("--cfg").arg("approved_crate");
        }
        let output = cmd
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .context("failed to invoke `rustc --test` for AST/type verification")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("rustc --test type/borrow check failed:\n{}", stderr.trim());
        }
        let test_run = Command::new(&bin_path)
            .output()
            .context("failed to execute compiled `rustc --test` binary")?;
        if !test_run.status.success() {
            let stdout = String::from_utf8_lossy(&test_run.stdout);
            let stderr = String::from_utf8_lossy(&test_run.stderr);
            bail!(
                "cleanroom `rustc --test` suite failed:\n{}\n{}",
                stdout.trim(),
                stderr.trim()
            );
        }
        Ok(())
    }

    pub(super) fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("ast-obs-{:04}", self.event_counter)
    }
}
