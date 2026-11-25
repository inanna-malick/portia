//! Builder, provenance fingerprint, and plain `JSON-RPC 2.0` session server subcommands.

use crate::compile::{compile_cartridge_for_target, TargetReadoutPolicy};
use crate::model_identity::compute_snapshot_compatibility_key;
use crate::{compile_garak, export_safetensors};
use anyhow::{bail, Result};
use portia_core::relay::{verify_single_pen_schedule, PenSpanRecord};
use portia_core::ComputeDtype;
use portia_rpc::{run_rpc_stdio_server, serve_unix_socket, RpcServerCliArgs};
use portia_sql::SessionMutability;
use std::path::{Path, PathBuf};

/// Parse `--dtype` CLI strings (`bfloat16`/`bf16`, `float16`/`fp16`, `float32`/`fp32`) into [`ComputeDtype`].
pub fn parse_fingerprint_dtype(raw: &str) -> Result<ComputeDtype> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => Ok(ComputeDtype::Bfloat16),
        "float16" | "fp16" => Ok(ComputeDtype::Float16),
        "float32" | "fp32" => Ok(ComputeDtype::Float32),
        other => bail!(
            "unsupported --dtype {other:?}; expected bfloat16/bf16, float16/fp16, or float32/fp32"
        ),
    }
}

pub fn compile_subcommand(
    input_json: &Path,
    db: Option<&str>,
    read_only: bool,
    allow_synthetic_fixture_targets: bool,
    emit_circuit_plan: bool,
    compiler_engine: &str,
    out_json: &Path,
) -> Result<()> {
    let t0 = std::time::Instant::now();
    compile_garak::ensure_v2_compiler_engine_flag(compiler_engine)?;
    if emit_circuit_plan {
        let plan =
            portia_compiler::cartridge_compile::emit_sql_circuit_plan_from_capture_json(
                input_json, out_json,
            )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "out_json": out_json,
                "schema_version": plan.schema_version,
                "scale_tier": plan.scale_tier,
                "d_model": plan.d_model,
                "width_scale": plan.width_scale,
                "aux_layer": plan.aux_layer,
                "target_layer": plan.target_layer,
                "causal_stage_count": plan.causal_stage_count,
                "elapsed_ms": elapsed_ms,
            }))?
        );
        return Ok(());
    }
    let mutability = if read_only {
        SessionMutability::ReadOnly
    } else {
        SessionMutability::ReadWrite
    };
    let readout_mode =
        TargetReadoutPolicy::from_allow_synthetic(allow_synthetic_fixture_targets);
    let (cartridge, provenance) = compile_cartridge_for_target(
        input_json,
        db.map(Path::new),
        mutability,
        readout_mode,
        out_json,
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model_family = cartridge
        .header
        .as_ref()
        .map(|h| h.model_family.as_str())
        .or(cartridge.model_id.as_deref());
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "ok": true,
            "out_json": out_json,
            "schema_version": "portia-wire-v2",
            "model_family": model_family,
            "widened_slots": cartridge.widened_slots,
            "capture_source": provenance.capture_source,
            "obligation_source": provenance.obligation_source,
            "hidden_dim": provenance.hidden_dim,
            "read_only": provenance.read_only,
            "active_modes": provenance.active_modes,
            "bisimulation_holds": provenance.bisim.bisimulation_holds(),
            "min_positive_gate_pre_silu": provenance.bisim.min_positive_gate_pre_silu,
            "max_negative_gate_pre_silu": provenance.bisim.max_negative_gate_pre_silu,
            "min_positive_chordal_cosine": provenance.bisim.min_positive_chordal_cosine,
            "max_negative_swiglu_leak_l2": provenance.bisim.max_negative_swiglu_leak_l2,
            "decoded_mode_matches": provenance.bisim.mode_decode.matches(),
            "mode_decode_checked": provenance.bisim.mode_decode.checked(),
            "residual_source": provenance.bisim.residual_source,
            "banks": cartridge.banks.keys().collect::<Vec<_>>(),
            "elapsed_ms": elapsed_ms,
        }))?
    );
    Ok(())
}

pub fn compile_garak_subcommand(
    input_json: &Path,
    out_json: Option<&Path>,
    slot_offset: Option<usize>,
    widened_slots: Option<usize>,
    max_bg_leakage: Option<f64>,
    readout_only: bool,
    compiler_engine: &str,
) -> Result<()> {
    compile_garak::ensure_v2_compiler_engine_flag(compiler_engine)?;
    compile_garak::run_compile_garak_subcommand(
        input_json,
        out_json,
        &compile_garak::CompileGarakCliOverrides {
            slot_offset,
            widened_slots,
            max_bg_leakage,
        },
        readout_only,
        std::io::stdout().lock(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_safetensors_subcommand(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    static_only: bool,
    patch_exo_tokenizer: bool,
    skeleton_safetensors: Option<PathBuf>,
    pad_experts_to_multiple: Option<usize>,
    model_family: Option<String>,
    allow_cartridge_model_mismatch: bool,
) -> Result<()> {
    let options = export_safetensors::ExportSafetensorsOptions {
        static_only,
        patch_exo_tokenizer,
        skeleton_safetensors,
        pad_experts_to_multiple,
        launch_options: crate::model_identity::WorkerLaunchOptions {
            model_family,
            allow_cartridge_model_mismatch,
            trace_jsonl: None,
        },
    };
    let receipt = export_safetensors::export_cartridge_to_safetensors_dir_with_options(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        &options,
    )?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(())
}

pub fn verify_schedule_subcommand(schedule_json: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(schedule_json)?;
    let spans: Vec<PenSpanRecord> = serde_json::from_str(&raw)?;
    verify_single_pen_schedule(&spans)?;
    println!("{{\"ok\":true,\"verified_spans\":{}}}", spans.len());
    Ok(())
}

pub fn fingerprint_subcommand(
    model: &Path,
    dtype: &str,
    model_family: Option<&str>,
) -> Result<()> {
    let compute_dtype = parse_fingerprint_dtype(dtype)?;
    let key = compute_snapshot_compatibility_key(model, model_family, compute_dtype, None)?;
    println!("{}", serde_json::to_string(&key)?);
    Ok(())
}

pub fn rpc_subcommand(
    stdio: bool,
    unix_socket: Option<PathBuf>,
    default_model: String,
    default_cartridge: Option<PathBuf>,
    worker_cmd: Option<String>,
    model_family: Option<String>,
    allow_cartridge_model_mismatch: bool,
) -> Result<()> {
    if stdio && unix_socket.is_some() {
        bail!("--stdio and --unix-socket are mutually exclusive");
    }
    let args = RpcServerCliArgs {
        default_model,
        default_cartridge,
        worker_cmd,
        model_family,
        allow_cartridge_model_mismatch,
    };
    if let Some(sock_path) = unix_socket {
        serve_unix_socket(&sock_path, args)
    } else {
        run_rpc_stdio_server(args)
    }
}
