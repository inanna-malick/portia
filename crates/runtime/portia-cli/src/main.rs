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
        Commands::Compile {
            input_json,
            db,
            read_only,
            allow_synthetic_fixture_targets,
            emit_circuit_plan,
            out_json,
        } => compile_subcommand(
            &input_json,
            db.as_deref(),
            read_only,
            allow_synthetic_fixture_targets,
            emit_circuit_plan,
            &out_json,
        ),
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
            patch_exo_tokenizer,
            skeleton_safetensors,
            pad_experts_to_multiple,
            zero_widen_slots,
            native_slot_replace,
            model_family,
            allow_cartridge_model_mismatch,
        ),
        Commands::VerifySchedule { schedule_json } => verify_schedule_subcommand(&schedule_json),
        Commands::Fingerprint {
            model,
            cartridge,
            dtype,
            model_family,
            allow_cartridge_model_mismatch,
        } => fingerprint_subcommand(
            model.as_deref(),
            cartridge.as_deref(),
            &dtype,
            model_family.as_deref(),
            allow_cartridge_model_mismatch,
        ),
        Commands::Rpc {
            stdio,
            unix_socket,
            default_model,
            default_cartridge,
            worker_cmd,
            model_family,
            allow_cartridge_model_mismatch,
        } => rpc_subcommand(
            stdio,
            unix_socket,
            default_model,
            default_cartridge,
            worker_cmd,
            model_family,
            allow_cartridge_model_mismatch,
        ),
        Commands::Session { socket, action } => session_subcommand(socket, action),
        Commands::Inkling { action } => inkling_subcommand(action),
    }
}
