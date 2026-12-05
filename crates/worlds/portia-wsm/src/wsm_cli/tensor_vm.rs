//! `WsmSubcommand::CompileTensorVm` option validation and bundle compilation (`wsm_cli`).

use anyhow::{bail, ensure, Context, Result};
use portia_compiler::tensor_vm::{
    compile_tensor_vm_from_tokenizer_json, DivisionMode, DyckOutputKind, NormWeightKind,
    SortSeparator, TensorVmConfig, VmMode,
};
use std::fs;
use std::path::Path;

fn parse_tensor_vm_mode(raw: &str) -> Result<VmMode> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "arithmetic" => Ok(VmMode::Arithmetic),
        "boolean" => Ok(VmMode::Boolean),
        "dyck" => Ok(VmMode::Dyck),
        "sequence_sort" => Ok(VmMode::SequenceSort),
        "auto" => Ok(VmMode::Auto),
        other => bail!(
            "invalid --mode {other:?}; expected `arithmetic`, `boolean`, `dyck`, `sequence_sort`, or `auto`"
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
        "complete_closing_spaced" | "spaced" => Ok(DyckOutputKind::CompleteClosingSpaced),
        "valid_invalid" => Ok(DyckOutputKind::ValidInvalid),
        other => bail!(
            "invalid --dyck-output {other:?}; expected `complete_closing`, `complete_closing_spaced`, or `valid_invalid`"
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
pub(super) fn run_compile_tensor_vm_cmd(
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
    } else if parsed_mode == VmMode::Auto {
        let auto_dyck_out = if dyck_output.trim().eq_ignore_ascii_case("complete_closing") {
            DyckOutputKind::CompleteClosingSpaced
        } else {
            parsed_dyck_output
        };
        TensorVmConfig {
            mode: VmMode::Auto,
            division_mode: parsed_division_mode,
            dyck_output: auto_dyck_out,
            sort_separator: parsed_sort_separator,
            norm_kind: parsed_norm_kind,
            step_prompt_tokens: true,
            ..TensorVmConfig::default()
        }
    } else {
        TensorVmConfig {
            mode: parsed_mode,
            division_mode: parsed_division_mode,
            dyck_output: parsed_dyck_output,
            sort_separator: parsed_sort_separator,
            norm_kind: parsed_norm_kind,
            step_prompt_tokens: parsed_mode == VmMode::Dyck,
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
