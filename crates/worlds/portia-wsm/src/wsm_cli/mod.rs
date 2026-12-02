//! `portia-lab wsm` subcommands for unbounded single-PID per-epoch category streaming,
//! continuation-only onset-cue & live-worker `bf16` gates, `CalibrationFit` harvest &
//! bank export, and sealed untouched WSM scorer execution (`lab_cli::wsm_cli`, `Brick 2B6` / `2C5`).

mod cue_and_fit_bank;
mod epoch_executor;
pub(crate) mod prompt;
mod harvest_runner;
mod harvest_support;
mod tensor_vm_and_custody;
#[cfg(test)]
mod tests;

use crate::category::{
    run_unbounded_category_epoch_stream_with_source, EpochStreamConfig, StreamCartridge, StreamRenderer, WsmWorldSource,
};
use crate::write_json_atomic_persist;
use crate::wsm_cmd::bf16_gate::{
    run_live_worker_bf16_silence_gate, Bf16BackgroundPrefixes, Bf16GateOptions, Bf16SilenceGateThresholds,
    MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::CartridgeBank;
use portia_runtime::StdioQwenWorkerClient;
use portia_worlds_extra::category::reduction::quantitative::MagnitudeProfile;
use portia_worlds_extra::category::{CategoryPartition, ExpectedRoute};
use std::collections::BTreeSet;
use std::path::PathBuf;

pub use cue_and_fit_bank::{
    run_export_fit_bank_cmd, run_export_fit_bank_with_options, WsmCueFalsifierOutputReport,
    WsmExportedFitBank, WsmExportedFitTwinRecord,
};
pub(crate) use portia_arch::model_identity::RoleBoundaryRequirement;
pub(crate) use epoch_executor::worker_tokenizer;
pub use epoch_executor::LiveQwenEpochExecutor;
pub use harvest_support::{WsmHarvestMetadata, WsmHarvestRootRecord};

use cue_and_fit_bank::run_cue_cmd;
use epoch_executor::load_register_mux_json;
use harvest_runner::{run_wsm_harvest, WsmHarvestConfig};
use tensor_vm_and_custody::*;

#[derive(Subcommand, Debug, Clone)]
pub enum WsmSubcommand {
    /// Stream lazy `Category I / II` or quantitative twins with single-PID `--watch-cartridge` hot-reload into `epochs/epoch_NNNN_<sha8>/`.
    Stream {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        /// Mount one immutable candidate for the entire stream, including a frozen holdout.
        #[arg(long, conflicts_with = "watch_cartridge")]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        watch_cartridge: Option<PathBuf>,
        #[arg(long)]
        max_items: Option<usize>,
        #[arg(long, default_value_t = false)]
        independent_renderer: bool,
        /// Evaluation partition (`dev` -> `InternalDev`, `fresh` -> `InternalFresh`; defaults to `dev` even with `--independent-renderer`).
        #[arg(long, default_value = "dev")]
        partition: String,
        /// Procedural world generator source (`category` | `quantitative`).
        #[arg(long, default_value = "category", value_parser = parse_wsm_world_source)]
        world_source: WsmWorldSource,
        /// Operand magnitude profile when `--world-source quantitative` (`standard` | `gsm-hard` | `mixed`).
        #[arg(long, default_value = "mixed", value_parser = parse_wsm_magnitude_band)]
        magnitude_band: MagnitudeProfile,
        /// Explicit `CartridgeBank` override (otherwise auto-selected from mounted manifest).
        #[arg(long)]
        bank: Option<String>,
        /// Optional branchless register-gated runtime bank multiplexer (`BranchlessBankMuxWireSpec` JSON).
        #[arg(long)]
        register_mux_json: Option<PathBuf>,
        /// Optional compiled `TorchTensorVm` bundle directory (`manifest.json` + `tables.safetensors`) for `Row A2` decode-time evaluation.
        #[arg(long)]
        tensor_vm_bundle_dir: Option<PathBuf>,
    },
    /// Run the continuation-only, recipe-aware onset-cue falsifier (`StockFree | ValidActionOnset | NeutralCue` + `64` tok).
    #[command(alias = "cue")]
    CueFalsifier {
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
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
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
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
        /// Independent InternalDev roots to capture solely for guard evaluation.
        #[arg(long, default_value_t = 0)]
        guard_roots: usize,
        /// Consecutive four-degree motor turns (2..=4). Quantitative worlds default to two.
        #[arg(long, value_parser = clap::value_parser!(u8).range(2..=4))]
        motor_turns: Option<u8>,
        /// Optional compile-time stance probe config for the quantitative calibration harvest.
        #[arg(long)]
        stance_probe: Option<PathBuf>,
        /// Cross-domain calibrated fragments for banked Post thinking duties.
        #[arg(long)]
        precommitment_files: Option<PathBuf>,
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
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
        /// Procedural world generator source (`category` | `quantitative`).
        #[arg(long, default_value = "category", value_parser = parse_wsm_world_source)]
        world_source: WsmWorldSource,
        /// Operand magnitude profile when `--world-source quantitative` (`standard` | `gsm-hard` | `mixed`).
        #[arg(long, default_value = "mixed", value_parser = parse_wsm_magnitude_band)]
        magnitude_band: MagnitudeProfile,
        /// Capture live `bf16` background prefixes into `"background_activations"` and require exact `bf16` zero (`z_neg <= -100.0`).
        #[arg(long, default_value_t = false)]
        exact_bf16_zero: bool,
        /// Number of natural-vocabulary background prefixes (`>= 16` when `--exact-bf16-zero`) to capture at `inspect_layer`.
        #[arg(long, default_value_t = MIN_LIVE_BF16_SILENCE_PREFIXES)]
        num_background_prefixes: usize,
        /// Include unperturbed Stock (`lane 0`) reference and place `Stock-PASS` stems into `stock_pass_off_activations` (`X_off`).
        #[arg(long, default_value_t = false)]
        protect_stock_pass_stems: bool,
        /// Unblend `<num> ... <num> -> '='` equation triggers from prose-only computations (`3 packs of 12 is 36` -> `X_off`).
        #[arg(long, default_value_t = false)]
        equation_trigger_cursor: bool,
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
        /// Optional path to emit plain-text `eval_transcript.jsonl` (`CustodyTranscriptRow`) for Cell-1 Spot-Checking.
        #[arg(long)]
        save_transcript_jsonl: Option<PathBuf>,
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
        /// Procedural world generator source (`category` | `quantitative`).
        #[arg(long, default_value = "category", value_parser = parse_wsm_world_source)]
        world_source: WsmWorldSource,
        /// Operand magnitude profile when `--world-source quantitative` (`standard` | `gsm-hard` | `mixed`).
        #[arg(long, default_value = "mixed", value_parser = parse_wsm_magnitude_band)]
        magnitude_band: MagnitudeProfile,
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
    pub save_transcript_jsonl: Option<PathBuf>,
    pub model_family: Option<String>,
    pub cartridge: Option<PathBuf>,
    pub register_mux_json: Option<PathBuf>,
    pub tensor_vm_bundle_dir: Option<PathBuf>,
    pub row_a2_mux_generations: Option<PathBuf>,
    pub out_aggregate_json: PathBuf,
}

/// Parse `--world-source <category|quantitative>`.
fn parse_wsm_world_source(raw: &str) -> Result<WsmWorldSource> {
    WsmWorldSource::from_cli_slug(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "invalid --world-source {raw:?}; expected `category` or `quantitative`"
        )
    })
}

/// Parse `--magnitude-band <standard|gsm-hard|mixed>`.
fn parse_wsm_magnitude_band(raw: &str) -> Result<MagnitudeProfile> {
    MagnitudeProfile::from_cli_slug(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "invalid --magnitude-band {raw:?}; expected `standard`, `gsm-hard`, or `mixed`"
        )
    })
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

pub fn execute_wsm_subcommand(sub: WsmSubcommand) -> Result<()> {
    match sub {
        WsmSubcommand::Stream {
            run_dir,
            seed,
            model,
            model_family,
            cartridge,
            watch_cartridge,
            max_items,
            independent_renderer,
            partition,
            world_source,
            magnitude_band,
            bank,
            register_mux_json,
            tensor_vm_bundle_dir,
        } => {
            let parsed_partition = parse_wsm_stream_partition(&partition)?;
            let cartridge = match (cartridge, watch_cartridge) {
                (None, None) => StreamCartridge::Stock,
                (Some(path), None) => StreamCartridge::Pinned(path),
                (None, Some(path)) => StreamCartridge::Watch(path),
                (Some(_), Some(_)) => bail!("--cartridge and --watch-cartridge are mutually exclusive"),
            };
            if parsed_partition == CategoryPartition::InternalFresh {
                ensure!(
                    !matches!(cartridge, StreamCartridge::Watch(_)),
                    "--watch-cartridge multi-epoch hot-reload is forbidden on --partition fresh (InternalFresh is a frozen single-epoch holdout)"
                );
            }
            let effective_independent_renderer =
                independent_renderer || (world_source == WsmWorldSource::Category && parsed_partition == CategoryPartition::InternalFresh);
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
                cartridge,
                max_anchor_replays_per_epoch: effective_max_anchor_replays,
            };
            world_source.validate_stream(&config)?;
            let renderer = StreamRenderer::for_stream(world_source, &config);
            let mut executor = LiveQwenEpochExecutor::spawn_with_family(
                &model,
                model_family.as_deref(),
                config.cartridge.initial_path(),
                parsed_partition,
                renderer,
                explicit_bank,
                register_mux,
                register_mux_sha256,
            )?
            .with_tensor_vm_bundle_dir(tensor_vm_bundle_dir)?;
            let transitions = run_unbounded_category_epoch_stream_with_source(
                &config,
                world_source,
                magnitude_band,
                &mut executor,
            )?;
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
                &portia_core::CartridgeRequestSpec::UnpatchedBase,
                &launch_opts,
            )
            .with_context(|| format!("failed spawning stock Qwen worker for {model:?}"))?;
            let thresholds = Bf16SilenceGateThresholds::default();
            let report = run_live_worker_bf16_silence_gate(
                &mut worker,
                &cartridge,
                &inspect_layers,
                Bf16BackgroundPrefixes::Deterministic { count: num_prefixes },
                &thresholds,
                Bf16GateOptions {
                    allow_fp16_dev,
                    model_hint: Some(&model),
                    model_family_hint: model_family.as_deref(),
                    ..Default::default()
                },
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
            guard_roots,
            motor_turns,
            stance_probe,
            precommitment_files,
            model,
            model_family,
            roots,
            lanes,
            inspect_layer,
            out_spec_json,
            out_sidecar_safetensors,
            seed,
            world_source,
            magnitude_band,
            exact_bf16_zero,
            num_background_prefixes,
            protect_stock_pass_stems,
            equation_trigger_cursor,
        } => {
            let metadata = run_wsm_harvest(WsmHarvestConfig {
                guard_roots,
                motor_turns,
                stance_probe: stance_probe.as_deref(),
                precommitment_files: precommitment_files.as_deref(),
                model: &model,
                model_family: model_family.as_deref(),
                roots,
                lanes,
                inspect_layer,
                seed,
                world_source,
                magnitude_band,
                bf16_background_prefixes: exact_bf16_zero.then_some(num_background_prefixes),
                protect_stock_pass_stems,
                equation_trigger_cursor,
                out_spec_json: &out_spec_json,
                out_sidecar_safetensors: &out_sidecar_safetensors,
            })?;
            println!("{}", serde_json::to_string_pretty(&metadata)?);
            Ok(())
        }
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
            save_transcript_jsonl,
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
            save_transcript_jsonl,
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
            world_source,
            magnitude_band,
            out_json,
        } => {
            run_export_fit_bank_with_options(
                pairs,
                seed,
                world_source,
                magnitude_band,
                &out_json,
            )
        }
    }
}
