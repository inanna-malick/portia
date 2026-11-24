//! `portia-cli inkling` subcommands driving `U1`'s pure-Rust `Inkling-2-Mini` ISA verifier,
//! zero-resize special-token `tokenizer.json` patcher, two-tier `WireSiteCartridgeManifestJson`
//! compiler, and zero-widening native MoE alcove `.safetensors` surgeon.

use anyhow::{Context, Result};
use clap::Subcommand;
use portia_compiler::inkling::vocab_isa::verify_exo_isa_in_bounds_with_limit;
use portia_compiler::inkling::{
    build_inkling_alcove_patch_plan, compile_inkling_full_stack_exo_manifest,
    verify_exo_isa_in_bounds, DiodeTargets, FullStackSiteDisposition, InklingCheckpointConfig,
    InklingFullStackExoRecipe, InklingFullStackSiteObligation, INKLING_HIDDEN_SIZE,
    INKLING_MOE_INTERMEDIATE_SIZE,
};
use portia_compiler::model_identity::INKLING_2_MINI_MODEL_ID;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::WireVocabChannelPatchJson;
use portia_core::coords::LoopSiteCoord;
use portia_core::exo::{ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE};
use portia_core::CartridgeBank;
use safetensors_surgeon::inkling::{
    patch_inkling_tokenizer_dir, AlcoveRouterBiasGate, InklingDormantAlcoveSpec,
    RewrittenSpecialTokens, SpecialTokenRewriteSpec,
};
use safetensors_surgeon::{apply_checkpoint_patch, OutputStrategy, PatchReceipt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Sub-actions under `portia-cli inkling`.
#[derive(Debug, Clone, Subcommand)]
pub enum InklingSubcommand {
    /// Verify the `15`-token `Exo` Parent-Hub ISA (`12` cloned opcodes + native `Python` + `2` cloned roles `< 200_058`, skipping `200_054`).
    #[command(name = "verify-isa")]
    VerifyIsa {
        /// Optional override for the unpadded vocabulary bound (defaults to `200_058`).
        #[arg(long)]
        unpadded_limit: Option<u32>,
    },
    /// Rewrite `<|unused_...|>` special tokens in `tokenizer.json` and `tokenizer_config.json` with strict zero-resize and `200_054` guards.
    #[command(name = "patch-tokenizer")]
    PatchTokenizer {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        /// Optional JSON array of `SpecialTokenRewriteSpec` entries; defaults to the canonical `14` rewritten `Exo` ISA special tokens.
        #[arg(long)]
        specs_json: Option<PathBuf>,
    },
    /// Furnish dormant native MoE alcoves (`L18..L23`) and Modula-projected `vocab_patches` in-place (`tensor_byte_delta == 0`).
    #[command(name = "patch-alcoves")]
    PatchAlcoves {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        spec_json: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        copy_unmodified_shards: bool,
        /// Also rewrite the `14` `Exo` ISA special tokens inside `<out_dir>/tokenizer.json` when present.
        #[arg(long, default_value_t = false)]
        patch_exo_tokenizer: bool,
    },
    /// Compile a two-tier `Inkling-2-Mini` `WireSiteCartridgeManifestJson` from a serialized `InklingFullStackManifestSpec` JSON file.
    #[command(name = "compile-manifest")]
    CompileManifest {
        #[arg(long)]
        spec_json: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
    },
}

/// JSON specification consumed by `portia-cli inkling patch-alcoves --spec-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingAlcoveCliSpec {
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub expected_moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub alcoves: Vec<InklingDormantAlcoveSpec>,
    #[serde(default)]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default)]
    pub router_bias_gate: Option<AlcoveRouterBiasGate>,
}

/// Serializable site obligation entry inside [`InklingFullStackManifestSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingManifestObligationSpec {
    pub obligation_id: String,
    pub bank: CartridgeBank,
    pub site: LoopSiteCoord,
    pub disposition: FullStackSiteDisposition,
    #[serde(default)]
    pub diode: DiodeTargets,
    pub x_pos_rows: Vec<Vec<f64>>,
    pub x_neg_rows: Vec<Vec<f64>>,
    pub x_bg_rows: Vec<Vec<f64>>,
    #[serde(default)]
    pub x_pos_other_passes_rows: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub pos_group_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub pair_midpoints_rows: Option<Vec<Vec<f64>>>,
    pub readout_w_down: Vec<f64>,
    #[serde(default)]
    pub dynamic_outlier_k: Option<usize>,
    #[serde(default = "default_true")]
    pub post_conv_calibrated: bool,
}

const fn default_true() -> bool {
    true
}

fn default_inkling_model_id() -> String {
    INKLING_2_MINI_MODEL_ID.to_string()
}

const fn default_inkling_hidden_size() -> usize {
    INKLING_HIDDEN_SIZE
}

const fn default_inkling_moe_inter() -> usize {
    INKLING_MOE_INTERMEDIATE_SIZE
}

/// Serializable layer router entry (`router_weight` rows `[E, d]` + `router_bias` `[E]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingLayerRouterSpec {
    pub router_weight_rows: Vec<Vec<f64>>,
    pub router_bias: Vec<f64>,
}

/// JSON specification consumed by `portia-cli inkling compile-manifest --spec-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingFullStackManifestSpec {
    #[serde(default = "default_inkling_model_id")]
    pub model_id: String,
    #[serde(default = "default_inkling_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_inkling_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub obligations: Vec<InklingManifestObligationSpec>,
    #[serde(default)]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default)]
    pub routers_by_layer: BTreeMap<usize, InklingLayerRouterSpec>,
}

/// Build the canonical `14` zero-resize `SpecialTokenRewriteSpec` entries for the `15`-token
/// `Exo` Parent-Hub ISA (`12` cloned `ExoChannel` opcodes + `2` cloned `ExoRoleEnvelope` tokens).
pub fn canonical_exo_isa_rewrite_specs() -> Result<Vec<SpecialTokenRewriteSpec>> {
    let report = verify_exo_isa_in_bounds()
        .context("Exo Parent-Hub ISA bounds verification failed")?;
    let mut specs = Vec::with_capacity(report.cloned_channels.len() + report.cloned_roles.len());
    for ch in ExoChannel::ALL {
        if let Some(expected_old) = ch.original_unused_str() {
            specs.push(SpecialTokenRewriteSpec {
                token_id: ch.token_id() as usize,
                expected_old_token: expected_old.to_string(),
                new_token: ch.token_str().to_string(),
            });
        }
    }
    for role in ExoRoleEnvelope::ALL {
        if let Some(expected_old) = role.original_unused_str() {
            specs.push(SpecialTokenRewriteSpec {
                token_id: role.token_id() as usize,
                expected_old_token: expected_old.to_string(),
                new_token: role.token_str().to_string(),
            });
        }
    }
    Ok(specs)
}

/// Execute `portia-cli inkling patch-alcoves` programmatically and return the `(PatchReceipt, Option<RewrittenSpecialTokens>)`.
pub fn run_inkling_patch_alcoves(
    checkpoint_dir: &Path,
    spec_json: &Path,
    out_dir: &Path,
    copy_unmodified_shards: bool,
    patch_exo_tokenizer: bool,
) -> Result<(PatchReceipt, Option<RewrittenSpecialTokens>)> {
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let spec: InklingAlcoveCliSpec = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid InklingAlcoveCliSpec JSON in {}", spec_json.display()))?;

    let hidden_size = match spec.hidden_size {
        Some(d) => d,
        None => InklingCheckpointConfig::from_checkpoint_dir(checkpoint_dir)
            .context("failed resolving hidden_size from checkpoint config.json")?
            .hidden_size,
    };

    let mut alcove_plan =
        build_inkling_alcove_patch_plan(hidden_size, spec.alcoves, &spec.vocab_patches)
            .context("build_inkling_alcove_patch_plan failed")?;
    alcove_plan.expected_moe_intermediate_size = spec.expected_moe_intermediate_size;
    if let Some(gate) = spec.router_bias_gate {
        alcove_plan.router_bias_gate = Some(gate);
    }
    alcove_plan.output_strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let patch_plan = alcove_plan
        .into_patch_plan(checkpoint_dir)
        .context("InklingAlcovePatchPlan::into_patch_plan failed")?;
    let receipt = apply_checkpoint_patch(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    let rewritten_toks = if patch_exo_tokenizer {
        let specs = canonical_exo_isa_rewrite_specs()?;
        Some(
            patch_inkling_tokenizer_dir(out_dir, out_dir, &specs)
                .context("patch_inkling_tokenizer_dir on exported checkpoint failed")?,
        )
    } else {
        None
    };

    Ok((receipt, rewritten_toks))
}

/// Dispatch `portia-cli inkling <sub-action>`.
pub fn inkling_subcommand(action: InklingSubcommand) -> Result<()> {
    match action {
        InklingSubcommand::VerifyIsa { unpadded_limit } => {
            let limit = unpadded_limit.unwrap_or(INKLING_UNPADDED_VOCAB_SIZE as u32);
            let report = verify_exo_isa_in_bounds_with_limit(limit)
                .context("verify_exo_isa_in_bounds failed")?;
            let rewritten_count = report.cloned_channels.len() + report.cloned_roles.len();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "unpadded_vocab_limit": limit,
                    "native_channel": report.native_channel,
                    "cloned_channels": report.cloned_channels,
                    "cloned_roles": report.cloned_roles,
                    "rewritten_token_count": rewritten_count,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchTokenizer {
            input_dir,
            output_dir,
            specs_json,
        } => {
            let specs: Vec<SpecialTokenRewriteSpec> = match specs_json {
                Some(ref p) => {
                    let raw = std::fs::read_to_string(p)
                        .with_context(|| format!("failed reading {}", p.display()))?;
                    serde_json::from_str(&raw)
                        .with_context(|| format!("invalid SpecialTokenRewriteSpec JSON in {}", p.display()))?
                }
                None => canonical_exo_isa_rewrite_specs()?,
            };
            let rewritten = patch_inkling_tokenizer_dir(&input_dir, &output_dir, &specs)
                .context("patch_inkling_tokenizer_dir failed")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "output_dir": output_dir,
                    "rewritten_count": rewritten.len(),
                    "rewritten_tokens": rewritten,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchAlcoves {
            checkpoint_dir,
            spec_json,
            out_dir,
            copy_unmodified_shards,
            patch_exo_tokenizer,
        } => {
            let (receipt, rewritten_toks) = run_inkling_patch_alcoves(
                &checkpoint_dir,
                &spec_json,
                &out_dir,
                copy_unmodified_shards,
                patch_exo_tokenizer,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_dir": out_dir,
                    "patch_receipt": receipt,
                    "rewritten_tokens": rewritten_toks,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::CompileManifest {
            spec_json,
            out_json,
        } => {
            verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
            let raw = std::fs::read_to_string(&spec_json)
                .with_context(|| format!("failed reading {}", spec_json.display()))?;
            let spec: InklingFullStackManifestSpec = serde_json::from_str(&raw).with_context(|| {
                format!(
                    "invalid InklingFullStackManifestSpec JSON in {}",
                    spec_json.display()
                )
            })?;

            let mut obligations = Vec::with_capacity(spec.obligations.len());
            for ob in spec.obligations {
                let x_pos = StateMatrix::from_rows("inkling_cli::x_pos", &ob.x_pos_rows)?;
                let x_neg = StateMatrix::from_rows("inkling_cli::x_neg", &ob.x_neg_rows)?;
                let x_bg = StateMatrix::from_rows("inkling_cli::x_bg", &ob.x_bg_rows)?;
                let x_pos_other_passes = match ob.x_pos_other_passes_rows {
                    Some(ref rows) => Some(StateMatrix::from_rows(
                        "inkling_cli::x_pos_other_passes",
                        rows,
                    )?),
                    None => None,
                };
                let pair_midpoints = match ob.pair_midpoints_rows {
                    Some(ref rows) => {
                        Some(StateMatrix::from_rows("inkling_cli::pair_midpoints", rows)?)
                    }
                    None => None,
                };
                obligations.push(InklingFullStackSiteObligation {
                    obligation_id: ob.obligation_id,
                    bank: ob.bank,
                    site: ob.site,
                    disposition: ob.disposition,
                    diode: ob.diode,
                    x_pos,
                    x_neg,
                    x_bg,
                    x_pos_other_passes,
                    pos_group_ids: ob.pos_group_ids,
                    pair_midpoints,
                    readout_w_down: ob.readout_w_down,
                    dynamic_outlier_k: ob.dynamic_outlier_k,
                    post_conv_calibrated: ob.post_conv_calibrated,
                });
            }

            let mut routers_map: BTreeMap<usize, (StateMatrix, Vec<f64>)> = BTreeMap::new();
            for (layer_idx, r_spec) in spec.routers_by_layer {
                let rw = StateMatrix::from_rows(
                    "inkling_cli::router_weight",
                    &r_spec.router_weight_rows,
                )?;
                routers_map.insert(layer_idx, (rw, r_spec.router_bias));
            }

            let mut recipe = InklingFullStackExoRecipe::new(
                spec.hidden_size,
                spec.moe_intermediate_size,
                obligations,
            );
            recipe.model_id = spec.model_id;

            let routers_ref = (!routers_map.is_empty()).then_some(&routers_map);
            let compiled =
                compile_inkling_full_stack_exo_manifest(&recipe, spec.vocab_patches, routers_ref)
                    .context("compile_inkling_full_stack_exo_manifest failed")?;

            if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let manifest_json = serde_json::to_string_pretty(&compiled.manifest)?;
            std::fs::write(&out_json, format!("{manifest_json}\n"))?;

            let bank_keys: Vec<String> = compiled
                .manifest
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_json": out_json,
                    "widened_slots": compiled.manifest.widened_slots,
                    "banks": bank_keys,
                    "vocab_patches_count": compiled.manifest.vocab_patches.len(),
                    "obligations_compiled": compiled.slot_bundles.len(),
                }))?
            );
            Ok(())
        }
    }
}
