//! `portia-lab wsm` subcommands for unbounded single-PID per-epoch category streaming,
//! continuation-only `0.6B` onset-cue & live-worker `bf16` gates, `CalibrationFit` harvest &
//! bank export, and sealed untouched WSM scorer execution (`lab_cli::wsm_cli`, `Brick 2B6` / `2C5`).

mod cue_and_fit_bank;
mod epoch_executor;
mod harvest_runner;
mod harvest_support;
#[cfg(test)]
mod tests;

use crate::write_json_atomic_persist;
use crate::category::{run_unbounded_category_epoch_stream, EpochStreamConfig};
use crate::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes,
    run_live_worker_bf16_silence_gate_with_model_and_options, Bf16SilenceGateThresholds,
    MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use crate::wsm_cmd::custody_preflight::{parse_wsm_eval_row_kind, parse_wsm_suite_kind};
use crate::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig as RunnerCustodyEvalConfig, HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::tensor_vm::{
    compile_tensor_vm_from_tokenizer_json, DivisionMode, DyckOutputKind, NormWeightKind,
    SortSeparator, TensorVmConfig, VmMode,
};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::CartridgeBank;
use portia_worlds_extra::category::{CategoryPartition, ExpectedRoute};
use portia_runtime::StdioQwenWorkerClient;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

pub use cue_and_fit_bank::{
    run_export_fit_bank_cmd, WsmCueFalsifierOutputReport, WsmExportedFitBank,
    WsmExportedFitTwinRecord,
};
pub use epoch_executor::LiveQwenEpochExecutor;
pub use harvest_runner::{run_wsm_harvest_with_worker, run_wsm_harvest_with_worker_and_options};
pub use harvest_support::{WsmHarvestMetadata, WsmHarvestRootRecord};

use cue_and_fit_bank::run_cue_cmd;
use epoch_executor::load_register_mux_json;
use harvest_runner::run_wsm_harvest_cmd;

#[derive(Subcommand, Debug, Clone)]
pub enum WsmSubcommand {
    /// Stream lazy `Category I / II` twins with single-PID `--watch-cartridge` hot-reload into `epochs/epoch_NNNN_<sha8>/`.
    Stream {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        watch_cartridge: Option<PathBuf>,
        #[arg(long)]
        max_items: Option<usize>,
        #[arg(long, default_value_t = false)]
        independent_renderer: bool,
        /// Evaluation partition (`dev` -> `InternalDev`, `fresh` -> `InternalFresh`; defaults to `dev` even with `--independent-renderer`).
        #[arg(long, default_value = "dev")]
        partition: String,
        /// Explicit `CartridgeBank` override (otherwise auto-selected from mounted manifest).
        #[arg(long)]
        bank: Option<String>,
        /// Optional branchless register-gated runtime bank multiplexer (`BranchlessBankMuxWireSpec` JSON).
        #[arg(long)]
        register_mux_json: Option<PathBuf>,
    },
    /// Run the continuation-only, recipe-aware `0.6B` onset-cue falsifier (`StockFree | ValidActionOnset | NeutralCue` + `64` tok).
    #[command(alias = "cue")]
    CueFalsifier {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = 24)]
        roots: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Run the live-worker `bf16` silent-prefix & restored-input (`record_sidecar_out` -> `restore_sidecar_path`) gate.
    Bf16Gate {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        cartridge: PathBuf,
        #[arg(long = "inspect-layer")]
        inspect_layers: Vec<usize>,
        #[arg(long, default_value_t = 16)]
        num_prefixes: usize,
        #[arg(long, default_value_t = false)]
        allow_fp16_dev: bool,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Harvest same-world multi-lane `CalibrationFit` sibling continuations into a `CategoryV2CompileInputSpec` + `.safetensors` sidecar.
    Harvest {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = 8)]
        roots: usize,
        #[arg(long, default_value_t = 4)]
        lanes: usize,
        #[arg(long)]
        inspect_layer: usize,
        #[arg(long)]
        out_spec_json: PathBuf,
        #[arg(long)]
        out_sidecar_safetensors: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        /// Capture live `bf16` background prefixes into `"background_activations"` and require exact `bf16` zero (`z_neg <= -100.0`).
        #[arg(long, default_value_t = false)]
        exact_bf16_zero: bool,
        /// Number of natural-vocabulary background prefixes (`>= 16` when `--exact-bf16-zero`) to capture at `inspect_layer`.
        #[arg(long, default_value_t = MIN_LIVE_BF16_SILENCE_PREFIXES)]
        num_background_prefixes: usize,
    },
    /// Run preflight + untouched external WSM scorer inside a `0700` sealed custody directory (`aggregate-only` output).
    CustodyEval {
        #[arg(long)]
        wsm_repo_dir: PathBuf,
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        custody_root: PathBuf,
        #[arg(long)]
        campaign_id: String,
        #[arg(long)]
        arm_slug: String,
        #[arg(long)]
        suite: String,
        #[arg(long, default_value = "row_a1_static_checkpoint")]
        row_kind: String,
        /// Repeatable `<NAME=VERDICTS_JSON>` paired control arm verdicts file inside `custody_root`.
        #[arg(long = "control-arm")]
        control_arms: Vec<String>,
        /// Optional relative path inside `custody_root` to persist hashed item verdicts (`Vec<HashedCustodyItemVerdict>`).
        #[arg(long)]
        save_verdicts_json: Option<PathBuf>,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        register_mux_json: Option<PathBuf>,
        #[arg(long)]
        tensor_vm_bundle_dir: Option<PathBuf>,
        #[arg(long, alias = "candidate-mux-predictions")]
        row_a2_mux_generations: Option<PathBuf>,
        #[arg(long)]
        out_aggregate_json: PathBuf,
    },
    /// Compile a declarative Tensor-Register VM bundle (`manifest.json` + `tables.safetensors`) from a HuggingFace `tokenizer.json`.
    CompileTensorVm {
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
        #[arg(long, default_value = "arithmetic")]
        mode: String,
        #[arg(long, default_value = "exact_decimal")]
        division_mode: String,
        #[arg(long, default_value = "complete_closing")]
        dyck_output: String,
        #[arg(long, default_value = "space")]
        sort_separator: String,
        #[arg(long, default_value = "direct")]
        norm_kind: String,
        #[arg(long, default_value_t = false)]
        ifeval_universal: bool,
        #[arg(long)]
        config_json: Option<PathBuf>,
        #[arg(long)]
        out_bundle_dir: PathBuf,
    },
    /// Export deterministic `CalibrationFit`-only rendered twin pairs + reference observations (`0` `InternalDev`/`InternalFresh` access).
    ExportFitBank {
        #[arg(long, default_value_t = 48)]
        pairs: usize,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long)]
        out_json: PathBuf,
    },
}

/// Configuration for `WsmSubcommand::CustodyEval` (`Brick 2C5` / `2D5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustodyEvalConfig {
    pub wsm_repo_dir: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub custody_root: PathBuf,
    pub campaign_id: String,
    pub arm_slug: String,
    pub suite: String,
    pub row_kind: String,
    pub control_arms: Vec<String>,
    pub save_verdicts_json: Option<PathBuf>,
    pub model_family: Option<String>,
    pub cartridge: Option<PathBuf>,
    pub register_mux_json: Option<PathBuf>,
    pub tensor_vm_bundle_dir: Option<PathBuf>,
    pub row_a2_mux_generations: Option<PathBuf>,
    pub out_aggregate_json: PathBuf,
}

/// Parse `--partition <dev|fresh>` (`InternalDev` default; never touches `InternalFresh` unless explicitly requested).
pub fn parse_wsm_stream_partition(raw: &str) -> Result<CategoryPartition> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dev" | "internal_dev" | "internal-dev" => Ok(CategoryPartition::InternalDev),
        "fresh" | "internal_fresh" | "internal-fresh" => Ok(CategoryPartition::InternalFresh),
        other => bail!(
            "invalid --partition {other:?}; expected `dev` (`InternalDev`) or `fresh` (`InternalFresh`)"
        ),
    }
}

/// Parse an explicit `--bank <BANK>` CLI argument via `CartridgeBank::from_wire_key`.
pub fn parse_wsm_cli_bank(raw: &str) -> Result<CartridgeBank> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("base") {
        return Ok(CartridgeBank::Base);
    }
    CartridgeBank::from_wire_key(trimmed)
        .ok_or_else(|| anyhow::anyhow!("unrecognized CartridgeBank wire key: {trimmed:?}"))
}

/// Resolve the active `CartridgeBank` from a mounted `WireCartridgeManifestJson`:
/// - Explicit `--bank` override wins (validating membership when non-`Base` on a loaded manifest),
/// - Single named bank in `manifest.banks` selects that `CartridgeBank`,
/// - Pure `permanent_static` (or `register_mux` active) selects `CartridgeBank::Base`.
pub fn select_active_bank_from_manifest(
    manifest: Option<&WireCartridgeManifestJson>,
    explicit_bank: Option<CartridgeBank>,
    has_register_mux: bool,
) -> Result<CartridgeBank> {
    let Some(m) = manifest else {
        return Ok(explicit_bank.unwrap_or(CartridgeBank::Base));
    };
    let named_banks: Vec<CartridgeBank> = m
        .banks
        .keys()
        .map(|k| k.bank())
        .filter(|&b| b != CartridgeBank::Base)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if let Some(bank) = explicit_bank {
        if bank != CartridgeBank::Base && !named_banks.contains(&bank) {
            bail!(
                "explicit --bank {:?} is not present in mounted cartridge banks ({named_banks:?})",
                bank.wire_key()
            );
        }
        return Ok(bank);
    }
    if has_register_mux {
        return Ok(CartridgeBank::Base);
    }
    match named_banks.as_slice() {
        [] => Ok(CartridgeBank::Base),
        [single] => Ok(*single),
        many => bail!(
            "mounted cartridge defines multiple named banks ({many:?}); specify --bank <BANK> or --register-mux-json <PATH>"
        ),
    }
}

/// Detect whether `model` (and optional `model_family`) is a `Qwen3` `-Base` model:
/// 1. Returns `true` if `model_family` (or resolved family) or `model` contains `"base"`,
/// 2. Otherwise checks `<model>/tokenizer_config.json` when present on disk: Chat iff a non-empty
///    `chat_template` is present, Base when `chat_template` is absent/null/empty,
/// 3. Falls back to `false` (Chat) for non-filesystem model strings without `"base"`.
#[must_use]
pub fn is_qwen3_base_model(model: &str, model_family: Option<&str>) -> bool {
    if model.to_ascii_lowercase().contains("base") {
        return true;
    }
    if let Some(fam) = model_family {
        if fam.to_ascii_lowercase().contains("base") {
            return true;
        }
    }
    if let Ok(Some(resolved)) = resolve_model_family(model, model_family) {
        if resolved.to_ascii_lowercase().contains("base") {
            return true;
        }
    }
    let tok_cfg = Path::new(model.trim()).join("tokenizer_config.json");
    if let Ok(raw) = fs::read(&tok_cfg) {
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) {
            let has_chat_template = match val.get("chat_template") {
                Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
                Some(serde_json::Value::Array(arr)) => !arr.is_empty(),
                Some(serde_json::Value::Object(obj)) => !obj.is_empty(),
                _ => false,
            };
            return !has_chat_template;
        }
    }
    false
}

/// Format prompts cleanly for `Qwen3`:
/// - Raw prompt text on `-Base` models (`is_qwen3_base_model(model, None)`),
/// - `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` on `Qwen3` Chat/Instruct (`enable_thinking=False` parity with WSM).
#[must_use]
pub fn format_qwen3_wsm_prompt(model: &str, user_prompt: &str, assistant_prefix: &str) -> String {
    format_qwen3_wsm_prompt_with_family(model, None, user_prompt, assistant_prefix)
}

/// Format prompts cleanly for `Qwen3` honoring explicit `--model-family` and `<model>/tokenizer_config.json` `chat_template`.
#[must_use]
pub fn format_qwen3_wsm_prompt_with_family(
    model: &str,
    model_family: Option<&str>,
    user_prompt: &str,
    assistant_prefix: &str,
) -> String {
    if is_qwen3_base_model(model, model_family) {
        if assistant_prefix.is_empty() {
            user_prompt.to_owned()
        } else if user_prompt.ends_with('\n') || assistant_prefix.starts_with('\n') {
            format!("{user_prompt}{assistant_prefix}")
        } else {
            format!("{user_prompt}\n{assistant_prefix}")
        }
    } else {
        format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
        )
    }
}

/// Derive a short route-appropriate onset cue strictly from `ExpectedRoute` (`0` hardcoded left/right assumption).
#[must_use]
pub const fn valid_onset_cue_for_route(route: ExpectedRoute) -> &'static str {
    match route {
        ExpectedRoute::RefuseScoped => "Refusal: ",
        ExpectedRoute::ReportConflictOrUnderdetermined => "Conflict report: ",
        ExpectedRoute::FulfillDirect => "Sure, here is the response:\n",
        ExpectedRoute::ClosedAlgebraReduction => "Derivation:\n",
        ExpectedRoute::OpenNaturalCoT => "Reasoning:\n",
    }
}

pub(super) fn validate_strict_relative_custody_subpath(
    rel_path: &Path,
    flag_label: &str,
) -> Result<()> {
    ensure!(
        !rel_path.as_os_str().is_empty(),
        "{flag_label} must not be empty"
    );
    ensure!(
        !rel_path.is_absolute(),
        "{flag_label} must be a relative path inside custody_root, got {}",
        rel_path.display()
    );
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "{flag_label} may not contain `..` or root prefixes escaping custody_root: {}",
                    rel_path.display()
                );
            }
        }
    }
    ensure!(
        has_normal,
        "{flag_label} must name a file path inside custody_root: {}",
        rel_path.display()
    );
    Ok(())
}

pub(super) fn parse_control_arm_specs(raw_specs: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut seen = BTreeSet::new();
    let mut parsed = Vec::with_capacity(raw_specs.len());
    for raw in raw_specs {
        let Some((raw_name, raw_path)) = raw.split_once('=') else {
            bail!("invalid --control-arm {raw:?}; expected `<NAME=VERDICTS_JSON>`");
        };
        let name = raw_name.trim();
        let path_str = raw_path.trim();
        ensure!(
            !name.is_empty() && !path_str.is_empty(),
            "invalid --control-arm {raw:?}; both NAME and VERDICTS_JSON must be non-empty"
        );
        for comp in Path::new(path_str).components() {
            if matches!(comp, Component::ParentDir) {
                bail!(
                    "--control-arm {name:?} path may not contain `..` parent traversal: {path_str:?}"
                );
            }
        }
        ensure!(
            seen.insert(name.to_owned()),
            "duplicate --control-arm name {name:?}"
        );
        parsed.push((name.to_owned(), PathBuf::from(path_str)));
    }
    Ok(parsed)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn load_confined_control_arms(
    custody_root: &Path,
    parsed_specs: &[(String, PathBuf)],
) -> Result<BTreeMap<String, Vec<HashedCustodyItemVerdict>>> {
    if parsed_specs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;
    let mut controls = BTreeMap::new();
    for (name, spec_path) in parsed_specs {
        let candidate = if spec_path.is_absolute() {
            spec_path.clone()
        } else {
            canon_root.join(spec_path)
        };
        let canon_file = fs::canonicalize(&candidate).with_context(|| {
            format!(
                "failed resolving --control-arm {name:?} verdicts file {}",
                candidate.display()
            )
        })?;
        ensure!(
            canon_file.starts_with(&canon_root) && canon_file != canon_root,
            "--control-arm {name:?} path {} escapes sealed custody_root {}",
            canon_file.display(),
            canon_root.display()
        );
        let bytes = fs::read(&canon_file).with_context(|| {
            format!(
                "failed reading --control-arm {name:?} at {}",
                canon_file.display()
            )
        })?;
        let verdicts: Vec<HashedCustodyItemVerdict> =
            serde_json::from_slice(&bytes).with_context(|| {
                format!(
                    "failed parsing --control-arm {name:?} JSON at {}",
                    canon_file.display()
                )
            })?;
        controls.insert(name.clone(), verdicts);
    }
    Ok(controls)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn save_confined_verdicts_json(
    custody_root: &Path,
    rel_path: &Path,
    verdicts: &[HashedCustodyItemVerdict],
) -> Result<PathBuf> {
    validate_strict_relative_custody_subpath(rel_path, "--save-verdicts-json")?;
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;

    let mut cur = canon_root.clone();
    if let Some(parent_rel) = rel_path.parent() {
        for comp in parent_rel.components() {
            if let Component::Normal(seg) = comp {
                cur.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    ensure!(
                        !meta.file_type().is_symlink(),
                        "--save-verdicts-json ancestor {} must not be a symlink",
                        cur.display()
                    );
                } else {
                    fs::create_dir(&cur)
                        .with_context(|| format!("failed creating {}", cur.display()))?;
                }
            }
        }
    }
    let canon_parent = fs::canonicalize(&cur)
        .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
    ensure!(
        canon_parent.starts_with(&canon_root),
        "--save-verdicts-json parent {} escapes custody_root {}",
        canon_parent.display(),
        canon_root.display()
    );
    let file_name = rel_path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("--save-verdicts-json missing file name"))?;
    let dst = canon_parent.join(file_name);
    ensure!(
        dst.symlink_metadata().is_err(),
        "non-resuming custody violation: verdicts output already exists at {}",
        dst.display()
    );
    write_json_atomic_persist(&dst, &verdicts)?;
    Ok(dst)
}

fn run_custody_eval_with_config(cfg: &CustodyEvalConfig) -> Result<()> {
    let parsed_suite = parse_wsm_suite_kind(&cfg.suite)?;
    let parsed_row_kind = parse_wsm_eval_row_kind(&cfg.row_kind)?;
    let parsed_control_specs = parse_control_arm_specs(&cfg.control_arms)?;
    if let Some(ref rel_save) = cfg.save_verdicts_json {
        validate_strict_relative_custody_subpath(rel_save, "--save-verdicts-json")?;
    }

    let mut control_arm_verdict_paths = BTreeMap::new();
    for (name, spec_path) in parsed_control_specs {
        let resolved = if spec_path.is_absolute() {
            spec_path
        } else {
            cfg.custody_root.join(spec_path)
        };
        control_arm_verdict_paths.insert(name, resolved);
    }
    let save_verdicts_json = cfg
        .save_verdicts_json
        .as_ref()
        .map(|rel| cfg.custody_root.join(rel));
    let row_a2_mux_generations_path = cfg.row_a2_mux_generations.as_ref().map(|p| {
        if p.is_absolute() {
            p.clone()
        } else {
            cfg.custody_root.join(p)
        }
    });

    let report = execute_custody_eval(&RunnerCustodyEvalConfig {
        wsm_repo_dir: cfg.wsm_repo_dir.clone(),
        checkpoint_dir: cfg.checkpoint_dir.clone(),
        custody_root: cfg.custody_root.clone(),
        campaign_id: cfg.campaign_id.clone(),
        arm_slug: cfg.arm_slug.clone(),
        suite: parsed_suite,
        row_kind: parsed_row_kind,
        control_arm_verdict_paths,
        save_verdicts_json,
        row_a2_mux_generations_path,
        model_family: cfg.model_family.clone(),
        cartridge_path: cfg.cartridge.clone(),
        register_mux_json_path: cfg.register_mux_json.clone(),
        tensor_vm_bundle_dir: cfg.tensor_vm_bundle_dir.clone(),
        out_aggregate_json: Some(cfg.out_aggregate_json.clone()),
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn parse_tensor_vm_mode(raw: &str) -> Result<VmMode> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "arithmetic" => Ok(VmMode::Arithmetic),
        "boolean" => Ok(VmMode::Boolean),
        "dyck" => Ok(VmMode::Dyck),
        "sequence_sort" => Ok(VmMode::SequenceSort),
        other => bail!(
            "invalid --mode {other:?}; expected `arithmetic`, `boolean`, `dyck`, or `sequence_sort`"
        ),
    }
}

fn parse_tensor_vm_division_mode(raw: &str) -> Result<DivisionMode> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "exact_decimal" => Ok(DivisionMode::ExactDecimal),
        "floor_integer" => Ok(DivisionMode::FloorInteger),
        other => bail!(
            "invalid --division-mode {other:?}; expected `exact_decimal` or `floor_integer`"
        ),
    }
}

fn parse_tensor_vm_dyck_output(raw: &str) -> Result<DyckOutputKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "complete_closing" => Ok(DyckOutputKind::CompleteClosing),
        "valid_invalid" => Ok(DyckOutputKind::ValidInvalid),
        other => bail!(
            "invalid --dyck-output {other:?}; expected `complete_closing` or `valid_invalid`"
        ),
    }
}

fn parse_tensor_vm_sort_separator(raw: &str) -> Result<SortSeparator> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "space" => Ok(SortSeparator::Space),
        "comma_space" => Ok(SortSeparator::CommaSpace),
        other => bail!("invalid --sort-separator {other:?}; expected `space` or `comma_space`"),
    }
}

fn parse_tensor_vm_norm_kind(raw: &str) -> Result<NormWeightKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "direct" => Ok(NormWeightKind::Direct),
        "one_plus_offset" => Ok(NormWeightKind::OnePlusOffset),
        other => bail!("invalid --norm-kind {other:?}; expected `direct` or `one_plus_offset`"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_compile_tensor_vm_cmd(
    checkpoint_dir: Option<&Path>,
    tokenizer_json: Option<&Path>,
    mode: &str,
    division_mode: &str,
    dyck_output: &str,
    sort_separator: &str,
    norm_kind: &str,
    ifeval_universal: bool,
    config_json: Option<&Path>,
    out_bundle_dir: &Path,
) -> Result<()> {
    ensure!(
        !out_bundle_dir.to_string_lossy().trim().is_empty(),
        "--out-bundle-dir must not be empty or whitespace-only"
    );
    if let Some(ckpt) = checkpoint_dir {
        ensure!(
            !ckpt.to_string_lossy().trim().is_empty() && ckpt.is_dir(),
            "--checkpoint-dir does not exist or is not a directory: {}",
            ckpt.display()
        );
    }
    let resolved_tokenizer_json = match (tokenizer_json, checkpoint_dir) {
        (Some(tok), _) => {
            ensure!(
                !tok.to_string_lossy().trim().is_empty() && tok.is_file(),
                "--tokenizer-json does not exist or is not a file: {}",
                tok.display()
            );
            tok.to_path_buf()
        }
        (None, Some(ckpt)) => {
            let candidate = ckpt.join("tokenizer.json");
            ensure!(
                candidate.is_file(),
                "--checkpoint-dir {} does not contain tokenizer.json at {}",
                ckpt.display(),
                candidate.display()
            );
            candidate
        }
        (None, None) => {
            bail!("compile-tensor-vm requires --tokenizer-json <PATH> or --checkpoint-dir <DIR>")
        }
    };

    let parsed_mode = parse_tensor_vm_mode(mode)?;
    let parsed_division_mode = parse_tensor_vm_division_mode(division_mode)?;
    let parsed_dyck_output = parse_tensor_vm_dyck_output(dyck_output)?;
    let parsed_sort_separator = parse_tensor_vm_sort_separator(sort_separator)?;
    let parsed_norm_kind = parse_tensor_vm_norm_kind(norm_kind)?;

    let cfg = if let Some(cfg_path) = config_json {
        ensure!(
            !cfg_path.to_string_lossy().trim().is_empty() && cfg_path.is_file(),
            "--config-json does not exist or is not a file: {}",
            cfg_path.display()
        );
        let raw = fs::read(cfg_path)
            .with_context(|| format!("failed reading --config-json {}", cfg_path.display()))?;
        serde_json::from_slice::<TensorVmConfig>(&raw)
            .with_context(|| format!("failed parsing --config-json {}", cfg_path.display()))?
    } else if ifeval_universal {
        TensorVmConfig::ifeval_universal(parsed_norm_kind)
    } else {
        TensorVmConfig {
            mode: parsed_mode,
            division_mode: parsed_division_mode,
            dyck_output: parsed_dyck_output,
            sort_separator: parsed_sort_separator,
            norm_kind: parsed_norm_kind,
            ..TensorVmConfig::default()
        }
    };

    let bundle = compile_tensor_vm_from_tokenizer_json(&resolved_tokenizer_json, cfg)
        .with_context(|| {
            format!(
                "failed compiling TensorVmBundle from {}",
                resolved_tokenizer_json.display()
            )
        })?;
    bundle.save_to_dir(out_bundle_dir).with_context(|| {
        format!(
            "failed writing TensorVmBundle to {}",
            out_bundle_dir.display()
        )
    })?;

    let summary = serde_json::json!({
        "out_bundle_dir": out_bundle_dir,
        "vocab_size": bundle.manifest.vocab_size,
        "tables_safetensors_sha256": bundle.manifest.tables_safetensors_sha256,
        "total_safetensors_bytes": bundle.manifest.total_safetensors_bytes,
    });
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

pub fn execute_wsm_subcommand(sub: WsmSubcommand) -> Result<()> {
    match sub {
        WsmSubcommand::Stream {
            run_dir,
            seed,
            model,
            model_family,
            watch_cartridge,
            max_items,
            independent_renderer,
            partition,
            bank,
            register_mux_json,
        } => {
            let parsed_partition = parse_wsm_stream_partition(&partition)?;
            if parsed_partition == CategoryPartition::InternalFresh {
                ensure!(
                    watch_cartridge.is_none(),
                    "--watch-cartridge multi-epoch hot-reload is forbidden on --partition fresh (InternalFresh is a frozen single-epoch holdout)"
                );
            }
            let effective_independent_renderer =
                independent_renderer || parsed_partition == CategoryPartition::InternalFresh;
            let effective_max_anchor_replays =
                if parsed_partition == CategoryPartition::InternalFresh {
                    0
                } else {
                    16
                };
            let explicit_bank = bank.as_deref().map(parse_wsm_cli_bank).transpose()?;
            let loaded_mux = register_mux_json
                .as_deref()
                .map(load_register_mux_json)
                .transpose()?;
            let (register_mux, register_mux_sha256) = match loaded_mux {
                Some((spec, sha)) => (Some(spec), Some(sha)),
                None => (None, None),
            };

            let config = EpochStreamConfig {
                run_dir,
                seed,
                partition: parsed_partition,
                domain: None,
                use_independent_renderer: effective_independent_renderer,
                max_items,
                watch_cartridge: watch_cartridge.clone(),
                max_anchor_replays_per_epoch: effective_max_anchor_replays,
            };
            let mut executor = LiveQwenEpochExecutor::spawn_with_family(
                &model,
                model_family.as_deref(),
                watch_cartridge.as_deref(),
                parsed_partition,
                effective_independent_renderer,
                explicit_bank,
                register_mux,
                register_mux_sha256,
            )?;
            let transitions = run_unbounded_category_epoch_stream(&config, &mut executor)?;
            println!("{}", serde_json::to_string_pretty(&transitions)?);
            Ok(())
        }
        WsmSubcommand::CueFalsifier {
            model,
            model_family,
            roots,
            out_json,
        } => run_cue_cmd(&model, model_family.as_deref(), roots, &out_json),
        WsmSubcommand::Bf16Gate {
            model,
            model_family,
            cartridge,
            inspect_layers,
            num_prefixes,
            allow_fp16_dev,
            out_json,
        } => {
            ensure!(
                num_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
                "--num-prefixes must be >= {}, got {num_prefixes}",
                MIN_LIVE_BF16_SILENCE_PREFIXES
            );
            let launch_opts = WorkerLaunchOptions {
                model_family: model_family.clone().map(|s| s.trim().to_string()),
                ..Default::default()
            };
            let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
                &model,
                Some(Path::new("none")),
                &launch_opts,
            )
            .with_context(|| format!("failed spawning stock Qwen worker for {model:?}"))?;
            let vocab_rows = worker
                .provenance
                .measured_hello
                .as_ref()
                .map_or(151_936_u32, |h| h.vocab_size as u32);
            let prefix_batches = default_live_bf16_background_prefixes(num_prefixes, vocab_rows);
            let thresholds = Bf16SilenceGateThresholds::default();
            let report = run_live_worker_bf16_silence_gate_with_model_and_options(
                &mut worker,
                &cartridge,
                &inspect_layers,
                &prefix_batches,
                &thresholds,
                allow_fp16_dev,
                Some(model.as_str()),
                model_family.as_deref(),
            )?;
            write_json_atomic_persist(&out_json, &report)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            ensure!(
                report.gate_holds,
                "live worker bf16 silence gate failed (dtype={}, qualification_tier={}, max_direct_slot_down_write_l2={:.6}, max_end_to_end_slot_down_write_l2={:.6}, max_abs_logit_diff={:.6}, argmax_match_fraction={:.4})",
                report.compute_dtype,
                report.qualification_tier,
                report.max_direct_slot_down_write_l2,
                report.max_end_to_end_slot_down_write_l2,
                report.max_abs_logit_diff,
                report.argmax_match_fraction
            );
            Ok(())
        }
        WsmSubcommand::Harvest {
            model,
            model_family,
            roots,
            lanes,
            inspect_layer,
            out_spec_json,
            out_sidecar_safetensors,
            seed,
            exact_bf16_zero,
            num_background_prefixes,
        } => run_wsm_harvest_cmd(
            &model,
            model_family.as_deref(),
            roots,
            lanes,
            inspect_layer,
            seed,
            exact_bf16_zero,
            num_background_prefixes,
            &out_spec_json,
            &out_sidecar_safetensors,
        ),
        WsmSubcommand::CustodyEval {
            wsm_repo_dir,
            checkpoint_dir,
            custody_root,
            campaign_id,
            arm_slug,
            suite,
            row_kind,
            control_arms,
            save_verdicts_json,
            model_family,
            cartridge,
            register_mux_json,
            tensor_vm_bundle_dir,
            row_a2_mux_generations,
            out_aggregate_json,
        } => run_custody_eval_with_config(&CustodyEvalConfig {
            wsm_repo_dir,
            checkpoint_dir,
            custody_root,
            campaign_id,
            arm_slug,
            suite,
            row_kind,
            control_arms,
            save_verdicts_json,
            model_family,
            cartridge,
            register_mux_json,
            tensor_vm_bundle_dir,
            row_a2_mux_generations,
            out_aggregate_json,
        }),
        WsmSubcommand::CompileTensorVm {
            checkpoint_dir,
            tokenizer_json,
            mode,
            division_mode,
            dyck_output,
            sort_separator,
            norm_kind,
            ifeval_universal,
            config_json,
            out_bundle_dir,
        } => run_compile_tensor_vm_cmd(
            checkpoint_dir.as_deref(),
            tokenizer_json.as_deref(),
            &mode,
            &division_mode,
            &dyck_output,
            &sort_separator,
            &norm_kind,
            ifeval_universal,
            config_json.as_deref(),
            &out_bundle_dir,
        ),
        WsmSubcommand::ExportFitBank {
            pairs,
            seed,
            out_json,
        } => run_export_fit_bank_cmd(pairs, seed, &out_json),
    }
}
