//! `portia-cli` binary entrypoint dispatching user-facing subcommands into [`portia_cli::cli_commands`].

use anyhow::Result;
use clap::Parser;
use portia_cli::cli_commands::{
    compile_garak_subcommand, compile_subcommand, export_safetensors_subcommand,
    fingerprint_subcommand, inkling_subcommand, inspect_subcommand, repl_subcommand,
    rpc_subcommand, run_subcommand, session_subcommand, tui_subcommand, verify_schedule_subcommand,
    ExportBankSelection,
};
use portia_cli::{batch_cmd, Cli, Commands};

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { db } => inspect_subcommand(&db),
        Commands::Run {
            db,
            prompt,
            runtime,
            summary_only,
            tui,
        } => run_subcommand(&db, &prompt, runtime, summary_only, tui),
        Commands::Batch {
            tasks_jsonl,
            out_jsonl,
            runtime,
        } => {
            batch_cmd::run_batch_command(&tasks_jsonl, out_jsonl.as_deref(), runtime)?;
            Ok(())
        }
        Commands::Repl { db, runtime, tui } => repl_subcommand(&db, runtime, tui),
        Commands::Tui {
            db,
            prompt,
            runtime,
            inline,
            width,
            height,
        } => tui_subcommand(&db, prompt, runtime, inline, width, height),
        Commands::Compile(args) => compile_subcommand(&args),
        Commands::CompileGarak {
            input_json,
            out_json,
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
        } => compile_garak_subcommand(
            &input_json,
            out_json.as_deref(),
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
        ),
        Commands::ExportSafetensors {
            checkpoint_dir,
            cartridge_json,
            out_dir,
            include_banks,
            copy_unmodified_shards,
            placement_diagnostic,
            placement_evidence,
            placement_evidence_sha256,
            static_only,
            patch_exo_tokenizer,
            skeleton_safetensors,
            pad_experts_to_multiple,
            zero_widen_slots,
            native_slot_replace,
            model_family,
            allow_cartridge_model_mismatch,
        } => export_safetensors_subcommand(
            &checkpoint_dir,
            cartridge_json.as_deref(),
            &out_dir,
            ExportBankSelection::try_from_cli(static_only, &include_banks)?,
            copy_unmodified_shards,
            placement_diagnostic,
            placement_evidence,
            placement_evidence_sha256,
            patch_exo_tokenizer,
            skeleton_safetensors,
            pad_experts_to_multiple,
            zero_widen_slots,
            native_slot_replace,
            model_family,
            allow_cartridge_model_mismatch,
        ),
        Commands::VerifySchedule { schedule_json } => verify_schedule_subcommand(&schedule_json),
        Commands::FingerprintWorker { model, dtype } => {
            portia_cli::cli_commands::compile_cmds::fingerprint_worker(&model, &dtype)
        }
        Commands::Fingerprint { stage_executable: Some(manifest), .. } => {
            let digest = portia_compiler::export_safetensors::verify_stage_executable(&manifest)?;
            println!("{}", serde_json::to_string(&digest)?);
            Ok(())
        }
        Commands::Fingerprint { stage_forward_checkpoint: Some(source), stage_forward_manifest, stage_forward_native_checkpoint, .. } => {
            let fingerprint=portia_cli::cli_commands::compile_cmds::verify_stage_forward(&source,stage_forward_manifest.as_deref(),stage_forward_native_checkpoint.as_deref())?;
            println!("{}",serde_json::to_string(&fingerprint)?);
            Ok(())
        }
        Commands::Fingerprint {
            stage_executable: None,
            stage_forward_checkpoint: None,
            stage_forward_manifest: _,
            stage_forward_native_checkpoint: _,
            model,
            cartridge,
            dtype,
            model_family,
            allow_cartridge_model_mismatch,
            topology,
            placement_evidence,
            placement_evidence_sha256,
        } => fingerprint_subcommand(
            model.as_deref(),
            cartridge.as_deref(),
            &dtype,
            model_family.as_deref(),
            allow_cartridge_model_mismatch,
            topology,
            placement_evidence.as_deref().zip(placement_evidence_sha256.as_deref()),
        ),
        Commands::Rpc {
            stdio,
            unix_socket,
            default_model,
            resolved_default_model,
            default_cartridge,
            worker,
        } => rpc_subcommand(
            stdio,
            unix_socket,
            default_model,
            resolved_default_model,
            default_cartridge,
            worker,
        ),
        Commands::Session { socket, action } => session_subcommand(socket, action),
        Commands::Inkling { action } => inkling_subcommand(action),
    }
}
