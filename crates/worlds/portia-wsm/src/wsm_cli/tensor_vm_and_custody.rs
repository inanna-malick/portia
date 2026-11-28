//! `WsmSubcommand::{CustodyEval, CompileTensorVm}` option validation, confined path helpers,
//! and execution bridges (`lab_cli::wsm_cli`).

use super::CustodyEvalConfig;
use crate::write_json_atomic_persist;
use crate::wsm_cmd::custody_preflight::{parse_wsm_eval_row_kind, parse_wsm_suite_kind};
use crate::wsm_cmd::custody_runner::{
    execute_custody_eval_with_transcript, CustodyEvalConfig as RunnerCustodyEvalConfig,
    HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::tensor_vm::{
    compile_tensor_vm_from_tokenizer_json, DivisionMode, DyckOutputKind, NormWeightKind,
    SortSeparator, TensorVmConfig, VmMode,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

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

pub(super) fn run_custody_eval_with_config(cfg: &CustodyEvalConfig) -> Result<()> {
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

    let report = execute_custody_eval_with_transcript(
        &RunnerCustodyEvalConfig {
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
        },
        cfg.save_transcript_jsonl.as_deref(),
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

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
