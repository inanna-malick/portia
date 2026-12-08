//! `portia-wsm` and `portia-lab wsm` subcommands for per-epoch category/quantitative streaming,
//! `CalibrationFit` sibling continuation harvesting, and Tensor-VM compilation.

mod epoch_executor;
mod harvest_runner;
mod harvest_support;
pub(crate) mod prompt;
mod tensor_vm;
#[cfg(test)]
mod tests;

use crate::category::{
    run_unbounded_category_epoch_stream_with_source, EpochStreamConfig, StreamCartridge,
    StreamRenderer, WsmWorldSource,
};
use anyhow::{bail, ensure, Result};
use clap::Subcommand;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::CartridgeBank;
use portia_worlds_extra::category::reduction::quantitative::MagnitudeProfile;
use portia_worlds_extra::category::CategoryPartition;
use std::collections::BTreeSet;
use std::path::PathBuf;

pub(crate) use epoch_executor::worker_tokenizer;
pub use epoch_executor::LiveQwenEpochExecutor;
pub use harvest_support::{
    WsmHarvestMetadata, WsmHarvestRootRecord, MIN_LIVE_BF16_SILENCE_PREFIXES,
};
pub(crate) use portia_arch::model_identity::RoleBoundaryRequirement;

use epoch_executor::load_register_mux_json;
use harvest_runner::{run_wsm_harvest, WsmHarvestConfig};
use tensor_vm::run_compile_tensor_vm_cmd;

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
        /// Optional compiled `TorchTensorVm` bundle directory (`manifest.json` + `tables.safetensors`) for decode-time evaluation.
        #[arg(long)]
        tensor_vm_bundle_dir: Option<PathBuf>,
        /// Custom stdio worker launch command.
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Connect streaming evaluation to a resident Qwen HTTP worker (e.g. `http://127.0.0.1:18882`).
        #[arg(long)]
        worker_url: Option<String>,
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
        /// Optional compile-time coding stance guard probe config (`StanceDomain::Coding`).
        #[arg(long)]
        coding_stance_probe: Option<PathBuf>,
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
            worker_cmd,
            worker_url,
        } => {
            for (flag, value) in [("--worker-url", &worker_url), ("--worker-cmd", &worker_cmd)] {
                if let Some(raw) = value {
                    ensure!(!raw.trim().is_empty(), "{flag} requires a nonblank value");
                }
            }
            let worker_endpoint = portia_core::WorkerEndpointSpec::try_from_cli(
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let parsed_partition = parse_wsm_stream_partition(&partition)?;
            let cartridge = match (cartridge, watch_cartridge) {
                (None, None) => StreamCartridge::Stock,
                (Some(path), None) => StreamCartridge::Pinned(path),
                (None, Some(path)) => StreamCartridge::Watch(path),
                (Some(_), Some(_)) => {
                    bail!("--cartridge and --watch-cartridge are mutually exclusive")
                }
            };
            if parsed_partition == CategoryPartition::InternalFresh {
                ensure!(
                    !matches!(cartridge, StreamCartridge::Watch(_)),
                    "--watch-cartridge multi-epoch hot-reload is forbidden on --partition fresh (InternalFresh is a frozen single-epoch holdout)"
                );
            }
            let effective_independent_renderer = independent_renderer
                || (world_source == WsmWorldSource::Category
                    && parsed_partition == CategoryPartition::InternalFresh);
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
            let mut executor = LiveQwenEpochExecutor::spawn_with_endpoint(
                &model,
                model_family.as_deref(),
                config.cartridge.initial_path(),
                parsed_partition,
                renderer,
                explicit_bank,
                register_mux,
                register_mux_sha256,
                &worker_endpoint,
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
        WsmSubcommand::Harvest {
            guard_roots,
            motor_turns,
            stance_probe,
            coding_stance_probe,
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
                coding_stance_probe: coding_stance_probe.as_deref(),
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
    }
}
